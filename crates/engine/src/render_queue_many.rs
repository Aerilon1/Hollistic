//! A Render Queue item's Output Modules through one render
//! ([`Exporter::export_many_staged`]): the comp's frames render once and feed every module's
//! encoder. Every module runs to its end (a failing one stops only itself); the item is Done when
//! all of them succeeded, stopped when cancelled, else Failed naming the failing modules. An item
//! with one module, or modules that can't share a render (other Render Settings or segments, an
//! exporter without the hook), goes the usual way, one module after another.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use effectcraft_project::render_queue::RenderQueueItem;

use super::{AiFailWatch, CANCELLED, ExportJob, ExportResult, ItemNotes, JobShared, RunCaches, Work, lock};

/// The item's result (the first module's file is its output) and notes, or `None` when the
/// modules go one by one. `caches`, `renderer`: the run's layer caches and the
/// item's compositor choice, as each module's own export has them.
pub(super) async fn export_shared(
    w: &Work,
    modules: &[(RenderQueueItem, String)],
    item_id: u64,
    shared: &Arc<JobShared>,
    notify: &mut dyn FnMut(&JobShared),
    (t0, t1): (super::RunClock, super::RunClock),
    (caches, renderer): (&RunCaches, &std::sync::Mutex<Option<effectcraft_render::Backend>>),
) -> Option<(Result<ExportResult, String>, ItemNotes)> {
    if modules.len() < 2 {
        return None;
    }
    let jobs: Vec<ExportJob> = modules
        .iter()
        .enumerate()
        .map(|(mi, (mitem, path))| {
            let name = w.project.item(mitem.comp).map(|i| i.name.clone()).unwrap_or_default();
            let index = w.project.render_queue.iter().position(|i| i.id == mitem.id).map_or(0, |i| i + 1);
            ExportJob {
                project: &w.project,
                footage: w.footage.as_ref(),
                expr: w.expr.as_deref(),
                accel: w.accel.as_deref(),
                item: mitem,
                path,
                storage: w.storage.as_deref(),
                label: format!("#{index} {name} (output module {})", mi + 1),
                nested_switches: w.nested_switches,
                disk: w.disk.clone(),
                caches: Some(caches),
                renderer: Some(renderer),
                gpu_frames: w.gpu_frames,
            }
        })
        .collect();
    // The export's AI ticket, as for one module.
    let ticket = {
        let sh = shared.clone();
        effectcraft_render::ai::Ticket::linked(effectcraft_render::ai::RANK_UNTAGGED, move || sh.cancel.load(Ordering::Relaxed))
    };
    let mut ai = AiFailWatch::for_ticket(ticket.clone());
    let entered = effectcraft_render::ai::enter(Some(ticket));
    let results = {
        let mut eta = super::Eta::default();
        let mut progress = |done: u64, total: u64, stage: Option<&'static str>| {
            {
                let mut s = lock(&shared.state);
                s.done = done;
                s.total = total;
                s.elapsed = t0.seconds(shared);
                s.item_elapsed = t1.seconds(shared);
                s.remaining = eta.remaining_without(shared.paused_for(), done, total);
                s.stage = stage.map(str::to_string);
            }
            notify(shared);
            ai.ok() && shared.go_on()
        };
        let Some(run) = w.exporter.export_many_staged(&jobs, &mut progress) else {
            drop(entered);
            return None;
        };
        run.await
    };
    drop(entered);
    let mut notes = ItemNotes::default();
    let mut first = None;
    let (mut failed, mut stopped) = (vec![], false);
    for (mi, rr) in results.into_iter().enumerate() {
        let rr = ai.result(rr);
        // Each output module's timings, for `render --timings`.
        if let Ok(ExportResult { timings: Some(t), .. }) = &rr {
            let mut t = t.clone();
            if let Some(o) = t.as_object_mut() {
                o.insert("item".into(), serde_json::json!(item_id));
                o.insert("outputModule".into(), serde_json::json!(mi + 1));
            }
            lock(&shared.state).timings.push(t);
        }
        match rr {
            Ok(res) => {
                notes.add(&res);
                if mi == 0 {
                    first = Some(res);
                }
            }
            Err(e) if e == CANCELLED => stopped = true,
            Err(e) => failed.push(format!("output module {}: {e}", mi + 1)),
        }
    }
    let r = if stopped {
        Err(CANCELLED.to_string())
    } else if !failed.is_empty() {
        Err(failed.join("; "))
    } else {
        first.ok_or_else(|| "no output module".to_string())
    };
    Some((r, notes))
}

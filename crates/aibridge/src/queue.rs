//! The AI queue view's data and the worker info the engine's commands
//! (`ai.queue`, `ai.cancelJob`, `ai.freeGpuMemory`) and the AI Engine panel read.
//!
//! [`MlHost::queue_view`] / [`MlHost::queue_now`] ask the worker's `queue` quietly (like
//! [`MlHost::vitals`]: no worker is started, nothing counts as activity) and [`view`] merges the
//! answer with what only this side knows: the labels of the requests in flight
//! ([`MlHost::labels`]), who keeps the worker loaded ([`MlHost::keepers`]) and what waits inside
//! Hollistic before a request reaches the worker (the interpolation bridge's queue, the
//! processor's slot gate). [`install`] puts it all behind
//! [`effectcraft_render::ai::WorkerInfo`] over the process-wide host.

use std::sync::Arc;
use std::time::Duration;

use effectcraft_ml_protocol::{Class, JobId, MemoryReply, QueueEntry, QueueReply};
use effectcraft_render::ai::{
    AiFolder, MemoryCost, MemoryModel, MemoryPeak, MemoryView, OomRetryView, PinView, QueueRow, QueueView, WorkerInfo, set_worker_info,
};

use crate::worker::MlHost;

/// How often the panel's poll asks the worker.
pub const POLL_EVERY: Duration = Duration::from_secs(1);
/// The longest `Free GPU Memory` waits for the worker's answer (it answers at once).
pub const UNLOAD_TIMEOUT: Duration = Duration::from_secs(10);

/// What a worker command is, in words, when the host has no label for the request.
pub fn command_label(cmd: &str) -> String {
    match cmd {
        "recognise" | "transcribe" => "Speech recognition",
        "align" => "Word alignment",
        "similarity" | "speakerEmbed" => "Voice matching",
        "interp" => "AI frames",
        "upscale" => "AI upscaling",
        "restore" => "AI restoration",
        "cuts" => "Scene-cut detection",
        "dedup" => "Duplicate-frame detection",
        "depth" => "Depth estimation",
        "segment" => "AI matte",
        "detect" => "Object detection",
        "preload" => "Model preloading",
        other => other,
    }
    .to_string()
}

/// The class's word on the wire.
fn class_word(class: Class) -> &'static str {
    match class {
        Class::Viewer => "viewer",
        Class::Export => "export",
        Class::User | Class::Unknown => "user",
        Class::Prefetch => "prefetch",
    }
}

fn row(e: &QueueEntry, labels: &[(JobId, String)]) -> QueueRow {
    let label = labels.iter().find(|(id, _)| *id == e.id).map_or_else(|| command_label(&e.cmd), |(_, l)| l.clone());
    QueueRow {
        id: e.id,
        label,
        command: e.cmd.clone(),
        class: class_word(e.class).to_string(),
        rank: e.rank,
        waited_ms: e.waited_ms,
        elapsed_ms: e.elapsed_ms,
        fraction: e.fraction,
        message: e.message.clone(),
    }
}

/// The worker's `reply` (`None`: not asked yet, or an old worker) with the host's labels,
/// keepers and waiting counts. `unsupported`: the worker answered `queue` with `bad_request`.
pub fn view(
    reply: Option<&QueueReply>,
    labels: &[(JobId, String)],
    unsupported: bool,
    scheduler: bool,
    kept_by: Vec<String>,
    interp_waiting: usize,
    gate_waiting: usize,
) -> QueueView {
    QueueView {
        running: reply.and_then(|r| r.running.as_ref()).map(|e| row(e, labels)),
        waiting: reply.map(|r| r.waiting.iter().map(|e| row(e, labels)).collect()).unwrap_or_default(),
        interp_waiting,
        gate_waiting,
        kept_by,
        scheduler,
        unsupported,
        outer: reply.and_then(|r| r.outer.as_ref()).map(|e| row(e, labels)),
    }
}

/// The worker's `memory` reply (`None`: not asked yet, an old worker, or none
/// running) as plain types. `running`: a worker runs; `unsupported`: it answered `bad_request`.
pub fn memory_view(reply: Option<&MemoryReply>, running: bool, unsupported: bool) -> MemoryView {
    let Some(r) = reply else { return MemoryView { running, unsupported, ..MemoryView::default() } };
    MemoryView {
        budget: r.budget,
        reserve: r.reserve,
        free: r.free,
        total: r.total,
        loaded: r.loaded.iter().map(|m| MemoryModel { id: m.id.clone(), cost: m.cost }).collect(),
        costs: r
            .costs
            .iter()
            .map(|c| MemoryCost {
                id: c.id.clone(),
                weights: c.weights,
                load_ms: c.load_ms,
                resident: c.resident,
                peaks: c
                    .peaks
                    .iter()
                    .map(|p| MemoryPeak { bucket: p.bucket.clone(), bytes: p.bytes, run_ms: p.run_ms, runs: p.runs, level: p.level })
                    .collect(),
            })
            .collect(),
        costs_file: r.costs_file.clone(),
        running,
        unsupported,
        reserve_why: r.reserve_why.clone(),
        spill: r.spill.clone(),
        others_peak: r.others_peak,
        oom_retries: r.oom_retries,
        last_oom_retry: r.last_oom_retry.as_ref().map(|l| OomRetryView {
            cmd: l.cmd.clone(),
            level: l.level,
            detail: l.detail.clone(),
            ok: l.ok,
            ago_secs: l.ago_secs,
        }),
        pins: r.pins.iter().map(|p| PinView { model: p.model.clone(), reasons: p.reasons.clone() }).collect(),
        profile: r.profile.as_ref().map(|p| p.label.clone()),
        ai_memory: r.profile.as_ref().map(|p| p.setting.clone()),
        over_budget: r.over_budget.clone(),
    }
}

/// `primary`'s view with the second card's worker's rows: their labels name the card
/// (`Auto Captions · RTX 2080 Ti`) and their ids are offset by [`crate::route::SECOND_HOST`] `<<`
/// [`crate::route::OFFSET_SHIFT`] (what `ai.cancelJob` takes back). The second's running row is the
/// view's running one when the primary runs nothing, else the first waiting one (both run). What
/// waits inside Hollistic and who keeps the workers stay the primary's (one count for both).
pub fn merge_second(mut primary: QueueView, second: QueueView, card: &str) -> QueueView {
    let offset = crate::route::SECOND_HOST << crate::route::OFFSET_SHIFT;
    let tag = |mut r: QueueRow| {
        r.id = r.id.saturating_add(offset);
        r.label = format!("{} · {card}", r.label);
        r
    };
    let mut rows: Vec<QueueRow> = Vec::new();
    match (primary.running.is_none(), second.running.map(tag)) {
        (true, Some(r)) => primary.running = Some(r),
        (false, Some(r)) => rows.push(r),
        (_, None) => {}
    }
    rows.extend(second.waiting.into_iter().map(tag));
    primary.waiting.extend(rows);
    primary.scheduler |= second.scheduler;
    primary
}

/// The worker info over the process-wide host.
struct Info;

impl Info {
    fn host() -> Result<Arc<MlHost>, String> {
        MlHost::global().ok_or_else(|| "The AI runtime is not initialised in this session.".to_string())
    }
}

impl WorkerInfo for Info {
    fn queue_view(&self) -> Option<QueueView> {
        MlHost::global()?.queue_view(POLL_EVERY)
    }

    fn queue(&self, timeout: Duration) -> Result<QueueView, String> {
        Info::host()?.queue_now(timeout).map_err(|e| e.to_string())
    }

    fn free_gpu_memory(&self) -> Result<Vec<String>, String> {
        Info::host()?.unload_all(UNLOAD_TIMEOUT).map_err(|e| e.to_string())
    }

    fn cancel_job(&self, id: u64) -> Result<bool, String> {
        Ok(Info::host()?.cancel_job(id))
    }

    fn memory(&self, timeout: Duration) -> Result<MemoryView, String> {
        Info::host()?.memory_now(timeout).map_err(|e| e.to_string())
    }

    // The AI Engine panel's Memory section.
    fn memory_view(&self) -> Option<MemoryView> {
        MlHost::global()?.memory_view(POLL_EVERY)
    }

    // The precision of the worker Auto Captions would run on.
    fn whisper_precision(&self) -> String {
        MlHost::global().map(|h| h.whisper_precision_guess(crate::speech::RECOGNISE_LABEL)).unwrap_or_default()
    }

    fn gpus(&self) -> Option<effectcraft_render::ai::GpusView> {
        MlHost::global()?.gpus()
    }

    fn set_folder(&self, config_dir: &std::path::Path, which: AiFolder, folder: &std::path::Path) -> Result<std::path::PathBuf, String> {
        crate::runtime::set_folder(config_dir, which, folder)
    }
}

/// Install the worker info for the engine's commands and the AI Engine panel.
pub fn install() {
    set_worker_info(Some(Arc::new(Info)));
}

pub fn uninstall() {
    set_worker_info(None);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(id: JobId, cmd: &str, class: Class) -> QueueEntry {
        QueueEntry { id, cmd: cmd.into(), class, ..QueueEntry::default() }
    }

    /// The host's label wins; a request without one is named by its command; the order, the
    /// classes and the host-side counts come through.
    #[test]
    fn a_view_merges_labels_keepers_and_waiting_counts() {
        let reply = QueueReply {
            running: Some(QueueEntry {
                elapsed_ms: Some(2500),
                fraction: Some(0.5),
                message: Some("Transcribing".into()),
                ..entry(3, "recognise", Class::User)
            }),
            waiting: vec![entry(9, "interp", Class::Viewer), entry(7, "cuts", Class::Prefetch), entry(8, "mystery", Class::Unknown)],
            outer: None,
        };
        let labels = vec![(3, "Auto Captions".to_string()), (9, "AI frames".to_string())];
        let v = view(Some(&reply), &labels, false, true, vec!["Speech Studio".into()], 4, 2);
        let running = v.running.expect("running");
        assert_eq!((running.id, running.label.as_str(), running.class.as_str()), (3, "Auto Captions", "user"));
        assert_eq!((running.elapsed_ms, running.fraction, running.message.as_deref()), (Some(2500), Some(0.5), Some("Transcribing")));
        assert_eq!(
            v.waiting.iter().map(|w| (w.id, w.label.as_str(), w.class.as_str())).collect::<Vec<_>>(),
            [(9, "AI frames", "viewer"), (7, "Scene-cut detection", "prefetch"), (8, "mystery", "user")],
            "the worker's order is kept"
        );
        assert_eq!((v.interp_waiting, v.gate_waiting, v.scheduler, v.unsupported), (4, 2, true, false));
        assert_eq!(v.kept_by, ["Speech Studio"]);
        // Nothing answered (an old worker, or not asked yet): an empty line with the host's side.
        let v = view(None, &[], true, false, vec![], 0, 1);
        assert!(v.running.is_none() && v.waiting.is_empty() && v.unsupported && v.gate_waiting == 1);
        assert!(v.outer.is_none());
    }

    /// A job paused for a nested one comes through as `outer`, with its label.
    #[test]
    fn a_view_names_the_paused_job() {
        let reply = QueueReply { running: Some(entry(9, "upscale", Class::Viewer)), waiting: vec![], outer: Some(entry(3, "speak", Class::User)) };
        let v = view(Some(&reply), &[(3, "Speech Studio".to_string())], false, true, vec![], 0, 0);
        assert_eq!(v.outer.map(|o| (o.id, o.label)), Some((3, "Speech Studio".to_string())));
        assert_eq!(v.running.map(|r| (r.id, r.label)), Some((9, "AI upscaling".to_string())));
    }

    /// The worker's `memory` reply comes through as plain types; no reply is an
    /// empty view that still says whether a worker runs and whether it is too old.
    #[test]
    fn a_memory_view_carries_the_plan_and_the_table() {
        use effectcraft_ml_protocol::{MemoryCost as Cost, MemoryModel as Model, MemoryPeak as Peak};
        let reply = MemoryReply {
            budget: Some(13),
            reserve: Some(3),
            free: Some(9),
            total: Some(16),
            loaded: vec![Model { id: "rife".into(), cost: 4 }],
            costs: vec![Cost {
                id: "rife".into(),
                weights: 1,
                load_ms: 700,
                resident: 4,
                peaks: vec![Peak { bucket: "1080p".into(), bytes: 2, run_ms: 30, runs: 5, level: 0 }],
            }],
            costs_file: Some("C:/x/ml-costs.json".into()),
            ..MemoryReply::default()
        };
        let v = memory_view(Some(&reply), true, false);
        assert_eq!((v.budget, v.reserve, v.free, v.total), (Some(13), Some(3), Some(9), Some(16)));
        assert_eq!(v.loaded, [MemoryModel { id: "rife".into(), cost: 4 }]);
        assert_eq!(v.costs[0].peaks, [MemoryPeak { bucket: "1080p".into(), bytes: 2, run_ms: 30, runs: 5, level: 0 }]);
        assert_eq!((v.costs[0].weights, v.costs[0].load_ms, v.costs[0].resident), (1, 700, 4));
        assert_eq!(v.costs_file.as_deref(), Some("C:/x/ml-costs.json"));
        assert!(v.running && !v.unsupported);
        let old = memory_view(None, true, true);
        assert!(old.running && old.unsupported && old.loaded.is_empty() && old.free.is_none());
        assert_eq!(memory_view(None, false, false), MemoryView::default());
    }

    /// The reserve's reason, the spill warning, the other programs' peak and the
    /// last retry come through; a reply without them leaves them empty.
    #[test]
    fn a_memory_view_carries_the_reserve_spill_and_retries() {
        use effectcraft_ml_protocol::{MemoryCost as Cost, MemoryPeak as Peak, OomRetry};
        let reply = MemoryReply {
            reserve: Some(3_400_000_000),
            reserve_why: Some("editor peak 3.1 GB".into()),
            spill: Some("GPU memory is overcommitted: rife ran 6.0x slower".into()),
            others_peak: Some(3_100_000_000),
            oom_retries: 1,
            last_oom_retry: Some(OomRetry { cmd: "upscale".into(), level: 2, detail: "512 px tiles".into(), ok: true, ago_secs: 120 }),
            costs: vec![Cost { id: "compact-fp16".into(), peaks: vec![Peak { bucket: "2160p".into(), level: 2, ..Peak::default() }], ..Cost::default() }],
            ..MemoryReply::default()
        };
        let v = memory_view(Some(&reply), true, false);
        assert_eq!((v.reserve, v.reserve_why.as_deref()), (Some(3_400_000_000), Some("editor peak 3.1 GB")));
        assert!(v.spill.as_deref().is_some_and(|s| s.contains("overcommitted")));
        assert_eq!((v.others_peak, v.oom_retries), (Some(3_100_000_000), 1));
        assert_eq!(v.last_oom_retry, Some(OomRetryView { cmd: "upscale".into(), level: 2, detail: "512 px tiles".into(), ok: true, ago_secs: 120 }));
        assert_eq!(v.costs[0].peaks[0].level, 2);
        let plain = memory_view(Some(&MemoryReply::default()), true, false);
        assert!(plain.reserve_why.is_none() && plain.spill.is_none() && plain.last_oom_retry.is_none() && plain.oom_retries == 0);
    }

    /// The worker's pins come through with their reasons; preloading has a label.
    #[test]
    fn a_memory_view_carries_the_pins() {
        use effectcraft_ml_protocol::PinEntry;
        let pins = vec![PinEntry { model: "qwen3-tts-1.7b-base".into(), reasons: vec!["Speech Studio".into()] }];
        let v = memory_view(Some(&MemoryReply { pins, ..MemoryReply::default() }), true, false);
        assert_eq!(v.pins, [PinView { model: "qwen3-tts-1.7b-base".into(), reasons: vec!["Speech Studio".into()] }]);
        assert!(memory_view(Some(&MemoryReply::default()), true, false).pins.is_empty());
        assert_eq!(command_label("preload"), "Model preloading");
    }
}

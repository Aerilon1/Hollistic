//! The Render Queue's running bottleneck word (`renderQueue.list` ▸
//! `progress.stage`) and the finished items' timings (`Session::last_render`), against a mock
//! exporter; the render offload's `JobState` with and without the new fields.

use std::sync::Arc;

use effectcraft_project::render_queue::OutputFormat;
use serde_json::json;

use effectcraft_engine::render_queue::{CANCELLED, JobState, LocalFuture};
use effectcraft_engine::{ExportJob, ExportResult, Exporter, Session};

/// Reports `render-bound` after a few frames, slowly enough to be seen; its result carries
/// timings.
struct Staged;

impl Exporter for Staged {
    fn formats(&self) -> Vec<OutputFormat> {
        OutputFormat::ALL.to_vec()
    }
    fn export(&self, _: &ExportJob, progress: &mut dyn FnMut(u64, u64) -> bool) -> Result<ExportResult, String> {
        // Only `export_staged` should be called by the render job.
        if progress(0, 1) { Err("export_staged was not used".into()) } else { Err(CANCELLED.into()) }
    }
    fn export_staged<'a>(
        &'a self,
        job: &'a ExportJob<'a>,
        progress: &'a mut dyn FnMut(u64, u64, Option<&'static str>) -> bool,
    ) -> LocalFuture<'a, Result<ExportResult, String>> {
        Box::pin(async move {
            let n = 400;
            for k in 0..=n {
                std::thread::sleep(std::time::Duration::from_millis(5));
                if !progress(k, n, (k >= 3).then_some("render-bound")) {
                    return Err(CANCELLED.into());
                }
            }
            Ok(ExportResult {
                path: job.path.to_string(),
                frames: n,
                timings: Some(json!({"encode": 1.5, "bottleneck": "render-bound"})),
                ..Default::default()
            })
        })
    }
}

fn session() -> Session {
    let mut s = Session::default();
    s.execute("file.openDemoProject", json!({})).unwrap();
    s.exporter = Some(Arc::new(Staged));
    s
}

#[test]
fn the_render_queue_list_shows_the_running_bottleneck() {
    let _ai = effectcraft_engine::test_support::ai_failure_lock();
    let mut s = session();
    s.execute("renderQueue.add", json!({"output": effectcraft_engine::test_support::tmp_out("stage/a.mp4")})).unwrap();
    s.execute("renderQueue.render", json!({"wait": false})).unwrap();
    let t0 = std::time::Instant::now();
    let mut seen = None;
    while s.is_rendering() && seen.is_none() {
        assert!(t0.elapsed().as_secs() < 20, "no stage reported");
        let l = s.execute("renderQueue.list", json!({})).unwrap();
        if let Some(stage) = l["progress"]["stage"].as_str() {
            seen = Some(stage.to_string());
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert_eq!(seen.as_deref(), Some("render-bound"));
    // Let it finish: the item's timings come back with its id.
    while s.is_rendering() {
        assert!(t0.elapsed().as_secs() < 30);
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    s.poll_render();
    assert!(s.render_job.is_none());
    let id = s.project.render_queue[0].id;
    let last = s.last_render.clone().expect("the finished render's state");
    assert_eq!(last.timings.len(), 1, "{:?}", last.timings);
    assert_eq!(last.timings[0]["item"], json!(id));
    assert_eq!(last.timings[0]["outputModule"], json!(1));
    assert_eq!(last.timings[0]["encode"], json!(1.5));
}

#[test]
fn exporters_without_stages_report_none() {
    // The default `export_staged` runs `export_async` with no stage.
    struct Plain;
    impl Exporter for Plain {
        fn formats(&self) -> Vec<OutputFormat> {
            OutputFormat::ALL.to_vec()
        }
        fn export(&self, job: &ExportJob, progress: &mut dyn FnMut(u64, u64) -> bool) -> Result<ExportResult, String> {
            for k in 0..=3 {
                if !progress(k, 3) {
                    return Err(CANCELLED.into());
                }
            }
            Ok(ExportResult { path: job.path.to_string(), frames: 3, ..Default::default() })
        }
    }
    let mut s = Session::default();
    s.execute("file.openDemoProject", json!({})).unwrap();
    s.exporter = Some(Arc::new(Plain));
    s.execute("renderQueue.add", json!({"output": effectcraft_engine::test_support::tmp_out("stage/plain.mp4")})).unwrap();
    s.execute("renderQueue.render", json!({"wait": true})).unwrap();
    s.poll_render();
    let last = s.last_render.clone().expect("state");
    assert_eq!(last.stage, None);
    assert!(last.timings.is_empty());
    let l = s.execute("renderQueue.list", json!({})).unwrap();
    assert_eq!(s.project.render_queue[0].status.label(), "Done", "{l}");
}

#[test]
fn job_state_round_trips_with_and_without_the_stage() {
    // The render offload sends `JobState` between processes: old workers leave the new fields
    // out, and an unset stage isn't written.
    let with = JobState { current: Some(2), done: 5, total: 9, stage: Some("encode-bound".into()), timings: vec![json!({"item": 2})], ..Default::default() };
    let v = serde_json::to_value(&with).unwrap();
    assert_eq!(v["stage"], "encode-bound");
    let back: JobState = serde_json::from_value(v).unwrap();
    assert_eq!(back.stage.as_deref(), Some("encode-bound"));
    assert_eq!(back.timings, vec![json!({"item": 2})]);
    let without = serde_json::to_value(JobState { done: 1, ..Default::default() }).unwrap();
    assert!(without.get("stage").is_none() && without.get("timings").is_none(), "{without}");
    let old = json!({"current": 3, "done": 4, "total": 10, "elapsed": 1.0, "item_elapsed": 1.0, "remaining": null, "items_done": 0, "items_total": 1, "finished": false});
    let parsed: JobState = serde_json::from_value(old).unwrap();
    assert_eq!((parsed.done, parsed.stage, parsed.timings.len()), (4, None, 0));
    // Through the offload's reply too.
    let reply = effectcraft_engine::offload::WorkerReply::Render { state: with };
    let text = serde_json::to_string(&reply).unwrap();
    match serde_json::from_str::<effectcraft_engine::offload::WorkerReply>(&text).unwrap() {
        effectcraft_engine::offload::WorkerReply::Render { state } => assert_eq!(state.stage.as_deref(), Some("encode-bound")),
        other => panic!("{other:?}"),
    }
}

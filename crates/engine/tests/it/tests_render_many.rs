//! A Render Queue item with several Output Modules goes through
//! `Exporter::export_many_staged` (one render), against mock exporters: the item is Done only when
//! every module succeeded, Failed naming the failing module otherwise (the others still ran), and
//! an exporter without the hook keeps the one-by-one loop.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use effectcraft_project::render_queue::{OutputFormat, OutputModule, RenderStatus};
use serde_json::json;

use effectcraft_engine::render_queue::{CANCELLED, LocalFuture};
use effectcraft_engine::{ExportJob, ExportResult, Exporter, Session};

/// Shares a render: records the modules it was handed, fails the ones whose path names `bad`.
#[derive(Default)]
struct Sharing {
    calls: Mutex<Vec<Vec<String>>>,
    one_by_one: AtomicUsize,
}

impl Exporter for Sharing {
    fn formats(&self) -> Vec<OutputFormat> {
        OutputFormat::ALL.to_vec()
    }
    fn export(&self, job: &ExportJob, _: &mut dyn FnMut(u64, u64) -> bool) -> Result<ExportResult, String> {
        self.one_by_one.fetch_add(1, Ordering::Relaxed);
        Ok(ExportResult { path: job.path.to_string(), ..Default::default() })
    }
    fn export_many_staged<'a>(
        &'a self,
        jobs: &'a [ExportJob<'a>],
        progress: &'a mut dyn FnMut(u64, u64, Option<&'static str>) -> bool,
    ) -> Option<LocalFuture<'a, Vec<Result<ExportResult, String>>>> {
        self.calls.lock().unwrap_or_else(|e| e.into_inner()).push(jobs.iter().map(|j| j.path.to_string()).collect());
        Some(Box::pin(async move {
            if !progress(0, 10, None) {
                return jobs.iter().map(|_| Err(CANCELLED.to_string())).collect();
            }
            jobs.iter()
                .map(|j| {
                    if j.path.contains("bad") {
                        Err("disk full".to_string())
                    } else {
                        Ok(ExportResult { path: j.path.to_string(), frames: 10, ..Default::default() })
                    }
                })
                .collect()
        }))
    }
}

fn session(exporter: Arc<dyn Exporter>, second: &str) -> Session {
    let mut s = Session::default();
    s.execute("file.openDemoProject", json!({})).unwrap();
    s.exporter = Some(exporter);
    s.execute("renderQueue.add", json!({"output": effectcraft_engine::test_support::tmp_out("many/a.mp4")})).unwrap();
    let mut om = OutputModule::for_format(OutputFormat::PngSequence);
    om.output = effectcraft_engine::test_support::tmp_out(&format!("many/{second}_[#####].png"));
    Arc::make_mut(&mut s.project).render_queue[0].extra_outputs.push(om);
    s
}

#[test]
fn two_modules_render_once_and_the_item_is_done() {
    let ex = Arc::new(Sharing::default());
    let mut s = session(ex.clone(), "good");
    s.execute("renderQueue.render", json!({"wait": true})).unwrap();
    s.poll_render();
    let calls = ex.calls.lock().unwrap_or_else(|e| e.into_inner()).clone();
    assert_eq!(calls.len(), 1, "one shared render: {calls:?}");
    assert_eq!(calls[0].len(), 2);
    assert_eq!(ex.one_by_one.load(Ordering::Relaxed), 0);
    assert_eq!(s.project.render_queue[0].status, RenderStatus::Done);
}

#[test]
fn a_failing_module_fails_the_item_by_name() {
    let ex = Arc::new(Sharing::default());
    let mut s = session(ex.clone(), "bad");
    s.execute("renderQueue.render", json!({"wait": true})).unwrap();
    s.poll_render();
    match &s.project.render_queue[0].status {
        RenderStatus::Failed(e) => assert_eq!(e, "output module 2: disk full"),
        other => panic!("{other:?}"),
    }
}

#[test]
fn without_the_hook_modules_export_one_by_one() {
    struct Plain(AtomicUsize);
    impl Exporter for Plain {
        fn formats(&self) -> Vec<OutputFormat> {
            OutputFormat::ALL.to_vec()
        }
        fn export(&self, job: &ExportJob, _: &mut dyn FnMut(u64, u64) -> bool) -> Result<ExportResult, String> {
            self.0.fetch_add(1, Ordering::Relaxed);
            Ok(ExportResult { path: job.path.to_string(), ..Default::default() })
        }
    }
    let ex = Arc::new(Plain(AtomicUsize::new(0)));
    let mut s = session(ex.clone(), "plain");
    s.execute("renderQueue.render", json!({"wait": true})).unwrap();
    s.poll_render();
    assert_eq!(ex.0.load(Ordering::Relaxed), 2);
    assert_eq!(s.project.render_queue[0].status, RenderStatus::Done);
}

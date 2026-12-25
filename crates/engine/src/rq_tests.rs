//! Render Queue commands against mock exporters (real encoding is tested in `effectcraft-export`
//! and end to end in `effectcraft-host`).

use std::sync::{Arc, Mutex};

use effectcraft_project::render_queue::{OutputFormat, RenderQuality, RenderStatus};
use serde_json::json;

use crate::render_queue::CANCELLED;
use crate::{Event, ExportJob, ExportResult, Exporter, Session};

fn demo() -> Session {
    let mut s = Session::default();
    s.execute("file.openDemoProject", json!({})).unwrap();
    s
}

/// Records exports; fails items whose path contains "fail"; honours cancellation.
pub(crate) struct MockExporter {
    pub(crate) log: Mutex<Vec<String>>,
}

impl Exporter for MockExporter {
    fn formats(&self) -> Vec<OutputFormat> {
        OutputFormat::ALL.to_vec()
    }
    fn export(&self, job: &ExportJob, progress: &mut dyn FnMut(u64, u64) -> bool) -> Result<ExportResult, String> {
        self.log.lock().unwrap().push(job.path.to_string());
        if job.path.contains("fail") {
            return Err("boom".into());
        }
        let comp = job.project.comp(job.item.comp).ok_or("no comp")?;
        let n = job.item.settings.frame_count(comp);
        for k in 0..=n {
            if !progress(k, n) {
                return Err(CANCELLED.into());
            }
        }
        Ok(ExportResult { path: job.path.to_string(), frames: n, ..Default::default() })
    }
}

fn rq_session() -> (Session, Arc<MockExporter>) {
    let mut s = demo();
    let ex = Arc::new(MockExporter { log: Default::default() });
    s.exporter = Some(ex.clone());
    (s, ex)
}

#[test]
fn add_configure_render() {
    let (mut s, ex) = rq_session();
    assert!(s.is_enabled("renderQueue.add"));
    assert!(!s.is_enabled("renderQueue.render"));
    let a = s.execute("renderQueue.add", json!({})).unwrap();
    let name = s.project.item(s.active_comp_id().unwrap()).unwrap().name.clone();
    assert_eq!(a["index"], 1);
    assert_eq!(a["statusLabel"], "Queued");
    assert!(a["outputPath"].as_str().unwrap().ends_with(&format!("{name}.mp4")), "{a}");
    let id = a["item"].as_u64().unwrap();
    // Render Settings / Output Module / Output To.
    let r = s
        .execute("renderQueue.setRenderSettings", json!({"item": id, "resolution": "half", "timeSpan": "custom", "start": 1.0, "end": 2.0, "frameRate": 10}))
        .unwrap();
    assert_eq!(r["frames"], 10);
    assert_eq!(r["width"], 960);
    let r = s.execute("renderQueue.setOutputModule", json!({"item": id, "format": "png", "channels": "rgba"})).unwrap();
    assert!(r["outputPath"].as_str().unwrap().ends_with("_[#####].png"), "{r}");
    assert!(s.execute("renderQueue.setOutputModule", json!({"item": id, "format": "jpeg", "channels": "rgba"})).is_err());
    let r = s.execute("renderQueue.setOutput", json!({"item": id, "path": crate::tests::stubs::tmp_out("rq/out.mov")})).unwrap();
    assert_eq!(r["output"]["format"], "ProRes", "Output To with .mov switches to ProRes");
    assert_eq!(std::path::Path::new(r["outputPath"].as_str().unwrap()), std::path::PathBuf::from(crate::tests::stubs::tmp_out("rq/out.mov")));
    // A second item that fails, a third that is unqueued.
    let b = s.execute("renderQueue.add", json!({"format": "gif", "output": crate::tests::stubs::tmp_out("rq/fail.gif")})).unwrap();
    let c = s.execute("renderQueue.add", json!({"output": "/tmp/rq/skip.mp4"})).unwrap();
    s.execute("renderQueue.setRender", json!({"item": c["item"], "render": false})).unwrap();
    assert_eq!(s.project.render_queue[2].status.label(), "Unqueued");
    let r = s.execute("renderQueue.render", json!({})).unwrap();
    assert_eq!(r["items"].as_array().unwrap().len(), 2);
    assert_eq!(
        ex.log.lock().unwrap().iter().map(std::path::PathBuf::from).collect::<Vec<_>>(),
        [std::path::PathBuf::from(crate::tests::stubs::tmp_out("rq/out.mov")), std::path::PathBuf::from(crate::tests::stubs::tmp_out("rq/fail.gif"))]
    );
    let q = &s.project.render_queue;
    assert_eq!(q[0].status.label(), "Done");
    assert!(q[0].started.is_some() && q[0].render_time.is_some());
    assert_eq!(std::path::Path::new(q[0].last_output.as_deref().unwrap()), std::path::PathBuf::from(crate::tests::stubs::tmp_out("rq/out.mov")));
    assert_eq!(q[1].status, RenderStatus::Failed("boom".into()));
    assert_eq!(q[2].status.label(), "Unqueued");
    let events = s.drain_events();
    let toast = events.iter().find_map(|e| if let Event::Toast { message, error: true } = e { Some(message.as_str()) } else { None });
    assert_eq!(toast, Some("Render finished with 1 failed item(s): boom"), "the toast says why (#568)");
    // Reorder, duplicate, remove, undo.
    s.execute("renderQueue.move", json!({"item": b["item"], "to": 1})).unwrap();
    assert_eq!(s.project.render_queue[0].id, b["item"].as_u64().unwrap());
    let d = s.execute("renderQueue.duplicate", json!({"index": 2})).unwrap();
    assert_eq!(s.project.render_queue.len(), 4);
    assert_eq!(s.project.render_queue[2].id, d["item"].as_u64().unwrap());
    assert_eq!(s.project.render_queue[2].status.label(), "Queued");
    s.execute("renderQueue.remove", json!({"index": 3})).unwrap();
    assert_eq!(s.project.render_queue.len(), 3);
    s.undo();
    assert_eq!(s.project.render_queue.len(), 4);
}

#[test]
fn persists_in_project_file() {
    let (mut s, _) = rq_session();
    s.execute("renderQueue.add", json!({"format": "tiff", "output": "[compName]/[compName]_[####].tif", "quality": "draft"})).unwrap();
    let json = s.project.to_json();
    let p = effectcraft_project::Project::from_json(&json).unwrap();
    assert_eq!(p.render_queue, s.project.render_queue);
    assert_eq!(p.render_queue[0].settings.quality, RenderQuality::Draft);
    // Projects without a queue still load.
    let old = json.replace("\"render_queue\"", "\"_ignored\"");
    assert!(effectcraft_project::Project::from_json(&old).unwrap().render_queue.is_empty());
}

#[test]
fn targa_sequence_output_module() {
    let (mut s, _) = rq_session();
    let a = s.execute("renderQueue.add", json!({"format": "tga", "output": "/out/[compName]_[#####].tga", "channels": "rgba"})).unwrap();
    let om = &s.project.render_queue[0].output;
    assert_eq!((format!("{:?}", om.format), om.channels.label()), ("TargaSequence".to_string(), "RGB + Alpha"));
    assert!(a["outputPath"].as_str().unwrap().ends_with("_[#####].tga"), "{a}");
    // Uncompressed: an 18-byte header and 4 bytes a pixel with alpha, 3 without.
    assert_eq!(crate::render_queue::bytes_per_frame(om, 7, 4, 10.0), 18.0 + 7.0 * 4.0 * 4.0);
    s.execute("renderQueue.setOutputModule", json!({"index": 1, "channels": "rgb"})).unwrap();
    assert_eq!(crate::render_queue::bytes_per_frame(&s.project.render_queue[0].output, 7, 4, 10.0), 18.0 + 7.0 * 4.0 * 3.0);
    let f = s.execute("renderQueue.formats", json!({})).unwrap();
    let tga = f["formats"].as_array().unwrap().iter().find(|f| f["id"] == "TargaSequence").cloned();
    assert_eq!(
        tga,
        Some(json!({"id": "TargaSequence", "label": "Targa Sequence", "extension": "tga", "sequence": true, "alpha": true, "audio": false, "available": true}))
    );
}

#[test]
fn failure_toast_names_the_first_reason() {
    struct Failing;
    impl Exporter for Failing {
        fn formats(&self) -> Vec<OutputFormat> {
            OutputFormat::ALL.to_vec()
        }
        fn export(&self, job: &ExportJob, _: &mut dyn FnMut(u64, u64) -> bool) -> Result<ExportResult, String> {
            let name = std::path::Path::new(job.path).file_name().unwrap().to_string_lossy().into_owned();
            Err(format!("cannot write {name}"))
        }
    }
    let mut s = demo();
    s.exporter = Some(Arc::new(Failing));
    s.execute("renderQueue.add", json!({"format": "gif", "output": crate::tests::stubs::tmp_out("rq/first.gif")})).unwrap();
    s.execute("renderQueue.add", json!({"format": "gif", "output": crate::tests::stubs::tmp_out("rq/second.gif")})).unwrap();
    s.execute("renderQueue.render", json!({})).unwrap();
    let events = s.drain_events();
    let toast = events.iter().find_map(|e| if let Event::Toast { message, error: true } = e { Some(message.as_str()) } else { None });
    assert_eq!(toast, Some("Render finished with 2 failed item(s), first: cannot write first.gif"));
}

#[test]
fn background_render_and_stop() {
    struct Slow;
    impl Exporter for Slow {
        fn formats(&self) -> Vec<OutputFormat> {
            OutputFormat::ALL.to_vec()
        }
        fn export(&self, _: &ExportJob, progress: &mut dyn FnMut(u64, u64) -> bool) -> Result<ExportResult, String> {
            for k in 0..10_000 {
                std::thread::sleep(std::time::Duration::from_millis(2));
                if !progress(k, 10_000) {
                    return Err(CANCELLED.into());
                }
            }
            Ok(Default::default())
        }
    }
    let mut s = demo();
    s.exporter = Some(Arc::new(Slow));
    s.execute("renderQueue.add", json!({"output": "/tmp/a.mp4"})).unwrap();
    s.execute("renderQueue.add", json!({"output": "/tmp/b.mp4"})).unwrap();
    s.execute("renderQueue.render", json!({"wait": false})).unwrap();
    assert!(s.is_rendering());
    assert!(!s.is_enabled("renderQueue.add"), "queue is locked while rendering");
    let t0 = std::time::Instant::now();
    while s.render_progress().is_some_and(|p| p.done < 3) {
        assert!(t0.elapsed().as_secs() < 20);
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    s.poll_render();
    assert_eq!(s.project.render_queue[0].status.label(), "Rendering");
    s.execute("renderQueue.stop", json!({})).unwrap();
    while s.is_rendering() {
        assert!(t0.elapsed().as_secs() < 20);
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    s.poll_render();
    assert!(s.render_job.is_none());
    assert_eq!(s.project.render_queue[0].status.label(), "User Stopped");
    // Stop ends the item it interrupts; the ones after it stay queued.
    let second = &s.project.render_queue[1];
    assert_eq!((second.status.label(), second.render_time), ("Queued", None));
    s.exporter = Some(Arc::new(Quick));
    s.execute("renderQueue.render", json!({})).unwrap();
    let labels: Vec<&str> = s.project.render_queue.iter().map(|i| i.status.label()).collect();
    assert_eq!(labels, ["User Stopped", "Done"], "Render goes on with what Stop left");
}

/// An exporter that is done at once.
struct Quick;
impl Exporter for Quick {
    fn formats(&self) -> Vec<OutputFormat> {
        OutputFormat::ALL.to_vec()
    }
    fn export(&self, _: &ExportJob, _: &mut dyn FnMut(u64, u64) -> bool) -> Result<ExportResult, String> {
        Ok(Default::default())
    }
}

/// The Render Queue could only be stopped, which throws the file
/// away. Pause holds the same export between frames, Continue goes on with it, Stop ends it.
#[test]
fn a_paused_render_holds_and_goes_on() {
    use std::sync::atomic::{AtomicU64, Ordering};
    static FRAMES: AtomicU64 = AtomicU64::new(0);
    static EXPORTS: AtomicU64 = AtomicU64::new(0);
    struct Slow;
    impl Exporter for Slow {
        fn formats(&self) -> Vec<OutputFormat> {
            OutputFormat::ALL.to_vec()
        }
        fn export(&self, _: &ExportJob, progress: &mut dyn FnMut(u64, u64) -> bool) -> Result<ExportResult, String> {
            EXPORTS.fetch_add(1, Ordering::SeqCst);
            for k in 1..=60 {
                std::thread::sleep(std::time::Duration::from_millis(2));
                FRAMES.store(k, Ordering::SeqCst);
                if !progress(k, 60) {
                    return Err(CANCELLED.into());
                }
            }
            Ok(Default::default())
        }
    }
    let mut s = demo();
    s.exporter = Some(Arc::new(Slow));
    assert!(s.execute("renderQueue.pause", json!({})).is_err(), "nothing renders");
    s.execute("renderQueue.add", json!({"output": crate::tests::stubs::tmp_out("rq/pause.mp4")})).unwrap();
    s.execute("renderQueue.render", json!({"wait": false})).unwrap();
    let t0 = std::time::Instant::now();
    let until = |what: &str, done: &mut dyn FnMut() -> bool| {
        while !done() {
            assert!(t0.elapsed().as_secs() < 20, "{what}");
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
    };
    until("the first frames", &mut || FRAMES.load(Ordering::SeqCst) >= 3);
    assert_eq!(s.execute("renderQueue.pause", json!({})).unwrap()["paused"], true);
    std::thread::sleep(std::time::Duration::from_millis(50));
    let (held, at) = (FRAMES.load(Ordering::SeqCst), s.render_progress().unwrap().item_elapsed);
    std::thread::sleep(std::time::Duration::from_millis(400));
    assert_eq!(FRAMES.load(Ordering::SeqCst), held, "no frame renders while paused");
    assert!(s.is_rendering() && s.render_progress().unwrap().paused);
    assert_eq!(s.execute("renderQueue.list", json!({})).unwrap()["progress"]["paused"], true);
    assert_eq!(s.execute("renderQueue.pause", json!({"paused": false})).unwrap()["paused"], false);
    until("the rest", &mut || !s.is_rendering());
    let spent = s.render_progress().unwrap().elapsed;
    assert!(spent < at + 0.35 + t0.elapsed().as_secs_f64() - 0.4, "the pause is not render time: {spent}");
    s.poll_render();
    assert_eq!((s.project.render_queue[0].status.label(), EXPORTS.load(Ordering::SeqCst)), ("Done", 1), "one export, carried on");
    // Stop ends a paused render.
    s.execute("renderQueue.add", json!({"output": crate::tests::stubs::tmp_out("rq/pause2.mp4")})).unwrap();
    FRAMES.store(0, Ordering::SeqCst);
    s.execute("renderQueue.render", json!({"wait": false})).unwrap();
    until("the second item", &mut || FRAMES.load(Ordering::SeqCst) >= 3);
    s.execute("renderQueue.pause", json!({"paused": true})).unwrap();
    s.execute("renderQueue.stop", json!({})).unwrap();
    until("the stop", &mut || !s.is_rendering());
    s.poll_render();
    assert_eq!(s.project.render_queue[1].status.label(), "User Stopped");
}

/// Hollistic: while an export runs on a 16 GB machine the RAM preview and the editor's layer
/// cache are parked at a quarter (the footage cache stays: the export reads through it), and the
/// budgets come back once the finished job is polled; 24 GB and up keep them.
#[test]
fn an_export_parks_the_editors_caches_and_gives_them_back() {
    use std::sync::atomic::{AtomicBool, Ordering};
    struct Gate(Arc<AtomicBool>);
    impl Exporter for Gate {
        fn formats(&self) -> Vec<OutputFormat> {
            OutputFormat::ALL.to_vec()
        }
        fn export(&self, _: &ExportJob, progress: &mut dyn FnMut(u64, u64) -> bool) -> Result<ExportResult, String> {
            while !self.0.load(Ordering::SeqCst) {
                std::thread::sleep(std::time::Duration::from_millis(2));
                if !progress(0, 1) {
                    return Err(CANCELLED.into());
                }
            }
            Ok(Default::default())
        }
    }
    let gb = |n: u64| Some(crate::sysinfo::SysMemory { total: n << 30, available: (n << 30) / 2 });
    let release = Arc::new(AtomicBool::new(false));
    let mut s = demo();
    s.exporter = Some(Arc::new(Gate(release.clone())));
    s.sys_memory = gb(16);
    s.apply_cache_budgets();
    let full = s.cache_budgets();
    assert_eq!(full, s.prefs.cache_budgets(s.sys_memory), "nothing parked without an export");
    assert_eq!(s.layer_cache.budget(), full.layer);
    s.execute("renderQueue.add", json!({"output": "/tmp/park.mp4"})).unwrap();
    s.execute("renderQueue.render", json!({"wait": false})).unwrap();
    assert!(s.exporting());
    let parked = s.cache_budgets();
    assert_eq!((parked.preview, parked.layer, parked.media), (full.preview / 4, full.layer / 4, full.media));
    assert_eq!(s.layer_cache.budget(), parked.layer, "the layer cache shrinks at once");
    assert_eq!(s.prefs.cache_budgets(s.sys_memory), full, "the unparked budgets (the frame budget's) stay");
    // A 32 GB machine keeps its caches during an export.
    assert_eq!(s.prefs.cache_budgets_parked(gb(32), false, true), s.prefs.cache_budgets(gb(32)));
    release.store(true, Ordering::SeqCst);
    let t0 = std::time::Instant::now();
    while s.is_rendering() {
        assert!(t0.elapsed().as_secs() < 20);
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    s.poll_render();
    assert!(!s.exporting());
    assert_eq!(s.cache_budgets(), full, "back after the export");
    assert_eq!(s.layer_cache.budget(), full.layer);
    // A blocking render parks and restores too (headless sessions without a memory reading never park).
    s.execute("renderQueue.add", json!({"output": "/tmp/park2.mp4"})).unwrap();
    s.execute("renderQueue.render", json!({"wait": true})).unwrap();
    assert!(!s.exporting());
    assert_eq!(s.layer_cache.budget(), full.layer);
    s.sys_memory = None;
    assert_eq!(s.prefs.cache_budgets_parked(None, false, true), s.prefs.cache_budgets(None));
}

#[test]
fn without_exporter() {
    let mut s = demo();
    s.execute("renderQueue.add", json!({})).unwrap();
    assert!(!s.is_enabled("renderQueue.render"));
    let f = s.execute("renderQueue.formats", json!({})).unwrap();
    assert_eq!(f["formats"].as_array().unwrap().len(), 14);
    assert_eq!(f["formats"][0]["available"], false);
}

#[test]
fn queue_add_accepts_render_settings_templates_without_output_module_namesakes() {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name":"C","width":64,"height":64,"duration":1})).unwrap();
    let all = s.execute("renderQueue.templates", json!({})).unwrap();
    let names = all["renderSettings"].as_array().unwrap();
    assert!(!names.is_empty());
    for row in names {
        let name = row["name"].as_str().unwrap();
        let expected = s.project.render_templates.render_settings(name).unwrap();
        s.execute("renderQueue.add", json!({"comp":"C","template":name})).unwrap();
        assert_eq!(s.project.render_queue.last().unwrap().settings, expected);
    }
    let count = s.project.render_queue.len();
    assert!(s.execute("renderQueue.add", json!({"comp":"C","template":"Unknown Settings"})).is_err());
    assert_eq!(s.project.render_queue.len(), count);
}

#[test]
fn locked_resize_uses_height_for_height_only_output_module_updates() {
    for change in [json!({"resizeHeight": 32}), json!({"resize": {"height": 32, "lockAspect": true}})] {
        let mut s = Session::default();
        s.execute("comp.new", json!({"name":"Square","width":64,"height":64,"frameRate":10,"duration":1})).unwrap();
        s.execute("renderQueue.add", json!({})).unwrap();
        s.execute("renderQueue.setOutputModule", json!({"resize": {"width": 64, "lockAspect": true}})).unwrap();
        s.execute("renderQueue.setOutputModule", change).unwrap();
        let item = &s.project.render_queue[0];
        let comp = s.project.comp(item.comp).unwrap();
        assert_eq!(item.output.output_size(comp, &item.settings), (32, 32));
        assert_eq!(item.output.resize.height, 32);
    }
    let mut s = Session::default();
    s.execute("comp.new", json!({"name":"Square","width":64,"height":64,"duration":1})).unwrap();
    s.execute("renderQueue.add", json!({})).unwrap();
    s.execute("renderQueue.setOutputModule", json!({"resize": {"width": 32, "height": 54, "lockAspect": true}})).unwrap();
    let item = &s.project.render_queue[0];
    let comp = s.project.comp(item.comp).unwrap();
    assert_eq!(item.output.output_size(comp, &item.settings), (32, 32), "explicit width retains precedence");
}

/// With no active comp and nothing selected, Add to Render Queue takes the master
/// sequence (Export from a project that opened with the Project panel in front).
#[test]
fn add_falls_back_to_the_master_sequence() {
    let mut s = Session::default();
    s.execute("project.setup", json!({"name": "Master", "width": 64, "height": 36, "frameRate": 30, "duration": 10})).unwrap();
    let master = s.project.settings.master.expect("Project Setup makes a master sequence");
    s.state.active_comp = None;
    s.state.project_selection.clear();
    assert!(s.is_enabled("renderQueue.add"), "the master is enough to add");
    s.execute("renderQueue.add", json!({})).unwrap();
    assert_eq!(s.project.render_queue.len(), 1);
    assert_eq!(s.project.render_queue[0].comp, master);
    // An active comp still wins over the master.
    s.execute("comp.new", json!({"name": "Other", "width": 64, "height": 36, "duration": 1})).unwrap();
    let other = s.active_comp_id().unwrap();
    assert_ne!(other, master);
    s.execute("renderQueue.add", json!({})).unwrap();
    assert_eq!(s.project.render_queue[1].comp, other);
    // No master and nothing else: nothing to add.
    let mut t = Session::default();
    t.execute("project.setup", json!({"name": "Master", "width": 64, "height": 36, "frameRate": 30, "duration": 10})).unwrap();
    std::sync::Arc::make_mut(&mut t.project).settings.master = None;
    t.state.active_comp = None;
    t.state.project_selection.clear();
    assert!(!t.is_enabled("renderQueue.add"));
}

#[test]
fn a_queue_run_keeps_its_jobs_warm() {
    // Every job started with a fresh layer cache and trimmed the GPU's texture pool when
    // it ended, so each item's first frames were cold. A run's jobs share its caches; the pool is
    // trimmed once, when the run ends; an item's output modules share one compositor choice.
    use std::sync::atomic::{AtomicUsize, Ordering};
    struct Recorder(Mutex<Vec<(Option<usize>, Option<usize>)>>);
    impl Exporter for Recorder {
        fn formats(&self) -> Vec<OutputFormat> {
            OutputFormat::ALL.to_vec()
        }
        fn export(&self, job: &ExportJob, _: &mut dyn FnMut(u64, u64) -> bool) -> Result<ExportResult, String> {
            let caches = job.caches.map(|c| c as *const _ as usize);
            let slot = job.renderer.map(|r| {
                // The first module chooses; the second sees its choice.
                r.lock().unwrap().get_or_insert(effectcraft_render::Backend::Cpu);
                r as *const _ as usize
            });
            self.0.lock().unwrap().push((caches, slot));
            Ok(ExportResult { path: job.path.to_string(), ..Default::default() })
        }
    }
    #[derive(Default)]
    struct Ends(AtomicUsize);
    impl effectcraft_render::Accelerator for Ends {
        fn name(&self) -> String {
            "ends".into()
        }
        fn comp_frame(&self, _: &effectcraft_render::Renderer, _: effectcraft_project::ItemId, _: effectcraft_time::Tick) -> Option<effectcraft_raster::Image> {
            None
        }
        fn supports_effect(&self, _: &str) -> bool {
            false
        }
        fn effects(&self, _: &[effectcraft_render::FxStep], _: &effectcraft_effects::Buf, _: Option<f32>) -> Option<effectcraft_effects::Buf> {
            None
        }
        fn render_end(&self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }
    let mut s = demo();
    let ex = Arc::new(Recorder(Mutex::new(vec![])));
    s.exporter = Some(ex.clone());
    let ends = Arc::new(Ends::default());
    s.accel = Some(ends.clone());
    s.execute("renderQueue.add", json!({"output": crate::tests::stubs::tmp_out("rq/warm_a.mp4")})).unwrap();
    s.execute("render.addOutputModule", json!({"format": "png"})).unwrap();
    s.execute("renderQueue.add", json!({"output": crate::tests::stubs::tmp_out("rq/warm_b.mp4")})).unwrap();
    s.execute("renderQueue.render", json!({})).unwrap();
    let jobs = ex.0.lock().unwrap().clone();
    assert_eq!(jobs.len(), 3, "{jobs:?}");
    assert!(jobs.iter().all(|(c, r)| c.is_some() && r.is_some()), "{jobs:?}");
    assert!(jobs.iter().all(|(c, _)| *c == jobs[0].0), "every job of the run shares its caches");
    assert_eq!(jobs[0].1, jobs[1].1, "an item's output modules share one choice");
    assert_eq!(ends.0.load(Ordering::SeqCst), 1, "the pool is trimmed once, after the run");
}

#[test]
fn the_gpu_frames_setting_reaches_every_render_queue_job() {
    // Settings ▸ Memory & CPU ▸ GPU Frames Rendered at Once is Auto (`None`) or 1–3.
    struct Seen(Mutex<Vec<Option<usize>>>);
    impl Exporter for Seen {
        fn formats(&self) -> Vec<OutputFormat> {
            OutputFormat::ALL.to_vec()
        }
        fn export(&self, job: &ExportJob, _: &mut dyn FnMut(u64, u64) -> bool) -> Result<ExportResult, String> {
            self.0.lock().unwrap().push(job.gpu_frames);
            Ok(ExportResult { path: job.path.to_string(), ..Default::default() })
        }
    }
    let mut s = demo();
    let ex = Arc::new(Seen(Mutex::new(vec![])));
    s.exporter = Some(ex.clone());
    assert_eq!(s.prefs.memory.gpu_frames_in_flight, "auto");
    let pages = crate::settings::prefs::pages_json();
    assert!(pages.to_string().contains("memory.gpuFramesInFlight"), "the Memory & CPU page lists it");
    for (value, want) in [("auto", None), ("1", Some(1)), ("2", Some(2)), ("3", Some(3))] {
        s.execute("prefs.set", json!({"key": "memory.gpuFramesInFlight", "value": value})).unwrap();
        assert_eq!(s.prefs.memory.gpu_frames(), want, "{value}");
        s.execute("renderQueue.add", json!({"output": crate::tests::stubs::tmp_out(&format!("rq/frames_{value}.mp4"))})).unwrap();
        s.execute("renderQueue.render", json!({})).unwrap();
        assert_eq!(ex.0.lock().unwrap().last().copied(), Some(want), "{value}");
    }
    // A hand-edited settings file's nonsense is Auto.
    s.prefs.memory.gpu_frames_in_flight = "9".into();
    assert_eq!(s.prefs.memory.gpu_frames(), None);
}

/// Hollistic: an export over offline footage names the files before it starts (`warning`) and
/// finishes "with warnings" naming them, instead of a silent black "Done".
#[test]
fn offline_footage_is_named_before_and_after_an_export() {
    struct Gone;
    impl crate::Importer for Gone {
        fn probe(&self, path: &str) -> Result<effectcraft_project::Footage, String> {
            Ok(effectcraft_project::Footage {
                path: path.to_string(),
                kind: effectcraft_project::FootageKind::Video,
                width: 64,
                height: 36,
                frame_rate: effectcraft_time::FrameRate::FPS_30,
                duration: effectcraft_time::Tick::from_seconds_f64(2.0),
                has_video: true,
                loop_count: 1,
                ..Default::default()
            })
        }
    }
    let mut s = Session { importer: Some(Arc::new(Gone)), ..Default::default() };
    s.exporter = Some(Arc::new(MockExporter { log: Default::default() }));
    s.execute("project.setup", json!({"name": "Cut", "width": 64, "height": 36, "frameRate": 30, "duration": 4})).unwrap();
    let item = s.execute("file.import", json!({"paths": ["/nowhere/hollistic-gone.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    s.execute("clip.add", json!({"item": item, "lane": 0, "time": 0.0})).unwrap();
    s.execute("renderQueue.add", json!({"output": crate::tests::stubs::tmp_out("rq/missing.mp4")})).unwrap();
    let r = s.execute("renderQueue.render", json!({})).unwrap();
    assert_eq!(r["missingFootage"], json!(["hollistic-gone.mp4"]), "{r}");
    assert!(r["warning"].as_str().unwrap().contains("hollistic-gone.mp4"), "{r}");
    let id = s.project.render_queue[0].id;
    assert_eq!(s.project.render_queue[0].status.label(), "Done");
    let notes = s.render_notes.get(&id).cloned().unwrap_or_default();
    assert!(notes.warning && notes.notes.iter().any(|n| n.contains("hollistic-gone.mp4")), "{notes:?}");
    let toasts: Vec<String> = s.drain_events().into_iter().filter_map(|e| if let Event::Toast { message, .. } = e { Some(message) } else { None }).collect();
    assert!(toasts.iter().any(|t| t.starts_with("Done with warnings") && t.contains("hollistic-gone.mp4")), "{toasts:?}");
    // The same words in the reply and in `renderQueue.list` (they said "Done").
    let row = &r["items"][0];
    assert_eq!(row["statusLabel"], "Done with warnings", "{row}");
    assert!(row["notes"][0].as_str().is_some_and(|n| n.contains("hollistic-gone.mp4")), "{row}");
    let list = s.execute("renderQueue.list", json!({})).unwrap();
    assert_eq!(list["items"][0]["statusLabel"], "Done with warnings", "{list}");
    // A waiting control request (the desktop app's `renderQueue.render {wait}`) gets them too:
    // its items are updated before the notes were added.
    Arc::make_mut(&mut s.project).render_queue[0].status = effectcraft_project::render_queue::RenderStatus::Queued;
    s.execute("renderQueue.render", json!({"wait": false})).unwrap();
    if let Some(job) = &s.render_job {
        job.shared.retain_reply_items(vec![json!({"id": id})]);
    }
    let shared = s.render_job.as_ref().map(|j| j.shared.clone()).unwrap();
    for _ in 0..500 {
        s.poll_render();
        if shared.reply_finished() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    let items = shared.completed_items().expect("finished");
    assert_eq!(items[0]["statusLabel"], "Done with warnings", "{items:?}");
    assert_eq!(items[0]["warning"], true, "{items:?}");
}

/// Hollistic: opening, importing and saving a missing or unwritable path say so in plain words
/// with the path ("the file wasn't found", "the folder doesn't exist"), not "(os error 2)".
#[test]
fn file_errors_are_said_plainly() {
    let dir = std::env::temp_dir().join(format!("hollistic-plain-errors-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let missing = dir.join("nope.ecproj").to_string_lossy().to_string();
    let mut s = Session::default();
    let e = s.execute("file.open", json!({"path": missing})).unwrap_err().to_string();
    assert!(!e.contains("os error") && e.contains("wasn't found") && e.contains("nope.ecproj"), "{e}");
    // One wording when nothing is open, naming what users have (a sequence).
    for cmd in ["clip.split", "layer.newSolid", "comp.settings"] {
        let e = s.execute(cmd, json!({})).unwrap_err().to_string();
        assert!(e.contains("no sequence or composition is open"), "{cmd}: {e}");
    }
    s.execute("comp.new", json!({"name": "C", "width": 64, "height": 64, "duration": 2, "frameRate": 30})).unwrap();
    let into = dir.join("no folder").join("x.ecproj").to_string_lossy().to_string();
    let e = s.execute("file.saveAs", json!({"path": into})).unwrap_err().to_string();
    assert!(!e.contains("os error") && e.contains("folder doesn't exist") && e.contains("x.ecproj"), "{e}");
    let _ = std::fs::remove_dir_all(&dir);
}

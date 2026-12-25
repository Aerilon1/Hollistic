//! An export's Remove Background pre-stage and the editor's Propagate never run one
//! instance's passes at once: the pre-stage stops the editor's job and waits for it to end, and a
//! Propagate started during the pre-stage waits for it. A mock model tells the two runs apart by
//! thread (the editor's job runs on `task-cutout`): its masks are full there and half elsewhere,
//! its IoU estimates 0.9 and 0.8. The model slot is process-wide: every test takes
//! `tests_cutout`'s turn.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use effectcraft_effects::autocutout as ac;
use effectcraft_project::{ItemId, LayerId};
use effectcraft_raster::Image;
use effectcraft_render::cutout_model::{CutoutModel, Decode, Decoded};
use effectcraft_render::cutout_prop::{PassError, PassFrame, PassReq, PassSource};
use effectcraft_render::cutout_store::{self, Embedding};
use serde_json::json;

use effectcraft_engine::Session;

use crate::tests_cutout::{setup_named, turn};
use crate::tests_cutout_prop::Hashing;

/// The mock: records the pass keys being propagated (two at once of one key is an overlap) and
/// holds the editor's (`hold_editor`) or the export's (`hold_export`) thread after `hold_after`
/// of its frames until released or cancelled.
#[derive(Default)]
struct Paced {
    active: Mutex<Vec<u64>>,
    overlap: AtomicBool,
    hold_editor: AtomicBool,
    hold_export: AtomicBool,
    hold_after: AtomicUsize,
    editor_frames: AtomicUsize,
    export_frames: AtomicUsize,
    /// The editor's next pass panics.
    panic_editor: AtomicBool,
    /// A held thread ignores its cancel until released (a frame in flight).
    stubborn: AtomicBool,
}

fn editor() -> bool {
    std::thread::current().name() == Some("task-cutout")
}

fn mask(w: u32, h: u32, full: bool) -> ac::Mask {
    let n = (w * h) as usize;
    ac::Mask { w: w as usize, h: h as usize, matte: (0..n).map(|i| if full || i < n / 2 { 255 } else { 0 }).collect(), ..Default::default() }
}

impl Paced {
    fn frames(&self, pass: &PassReq, src: &PassSource, out: &mut dyn FnMut(PassFrame) -> bool) -> Result<(), PassError> {
        let ed = editor();
        let (hold, made) = if ed { (&self.hold_editor, &self.editor_frames) } else { (&self.hold_export, &self.export_frames) };
        for f in &pass.frames {
            while hold.load(Ordering::SeqCst) && made.load(Ordering::SeqCst) >= self.hold_after.load(Ordering::SeqCst) {
                if (src.cancel)() && !self.stubborn.load(Ordering::SeqCst) {
                    return Err(PassError::Cancelled);
                }
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
            (src.pixels)(*f).ok_or_else(|| PassError::Failed("no pixels".into()))?;
            made.fetch_add(1, Ordering::SeqCst);
            let frame = PassFrame { index: *f, mask: mask(pass.size.0, pass.size.1, ed), iou: if ed { 0.9 } else { 0.8 }, occluded: false, embedding: None };
            if !out(frame) {
                return Err(PassError::Cancelled);
            }
        }
        Ok(())
    }
}

impl CutoutModel for Paced {
    fn embed(&self, _: &str, _: &Image, _: u64, _: bool) -> Result<Embedding, String> {
        Ok(Embedding { top: vec![1.0], ..Default::default() })
    }
    fn decode(&self, _: &str, _: &Embedding, _: u64, (w, h): (u32, u32), _: &Decode, _: bool) -> Result<Decoded, String> {
        Ok(Decoded { mask: mask(w, h, true), logits: vec![1.0; 256 * 256], iou: 0.95 })
    }
    fn propagate(&self, pass: &PassReq, src: &PassSource, out: &mut dyn FnMut(PassFrame) -> bool) -> Result<(), PassError> {
        assert!(!(editor() && self.panic_editor.swap(false, Ordering::SeqCst)), "the mock's editor pass panics");
        {
            let mut a = self.active.lock().unwrap();
            if a.contains(&pass.key) {
                self.overlap.store(true, Ordering::SeqCst);
            }
            a.push(pass.key);
        }
        let r = self.frames(pass, src, out);
        let mut a = self.active.lock().unwrap();
        if let Some(i) = a.iter().position(|k| *k == pass.key) {
            a.remove(i);
        }
        r
    }
}

/// Releases both holds when dropped (a failed assert leaves no thread held).
struct Release(Arc<Paced>);

impl Drop for Release {
    fn drop(&mut self) {
        self.0.hold_editor.store(false, Ordering::SeqCst);
        self.0.hold_export.store(false, Ordering::SeqCst);
    }
}

struct Installed;

fn install(m: Arc<Paced>) -> Installed {
    effectcraft_render::cutout_model::set_model(Some(m));
    Installed
}

impl Drop for Installed {
    fn drop(&mut self) {
        effectcraft_render::cutout_model::set_model(None);
    }
}

/// A clip with anchors on source frames 5 and 15 (each decoded), an exporter that renders.
fn two_anchors(path: &str) -> (Session, ItemId, LayerId, u64) {
    let (mut s, cid, lid) = setup_named(path);
    let r = s.execute_checked("cutout.pick", json!({"layer": lid.0, "time": 0.5, "point": [10, 8], "wait": true})).unwrap();
    s.execute_checked("cutout.pick", json!({"layer": lid.0, "time": 1.5, "point": [12, 8], "wait": true})).unwrap();
    s.exporter = Some(Arc::new(Hashing(Arc::new(Mutex::new(vec![])))));
    (s, cid, lid, r["effect"].as_u64().unwrap())
}

/// Per source frame the layer shows: (its mask is full, its IoU estimate).
fn shown(s: &Session, cid: ItemId, lid: LayerId, uid: u64) -> Vec<(i64, Option<bool>, Option<f32>)> {
    let inp = effectcraft_engine::cutout_job::inputs(&s.project, s.footage.as_ref(), s.expr.as_deref(), cid, lid, uid, s.time_of(cid), None).unwrap();
    (inp.span[0]..=inp.span[1])
        .map(|f| {
            let req = ac::requests(&inp.data, inp.stamp, f, inp.model).into_iter().next().unwrap();
            (f, cutout_store::mask(&req).map(|m| m.matte.iter().all(|v| *v == 255)), cutout_store::iou(&req))
        })
        .collect()
}

/// Every frame's mask and IoU estimate are one run's: the editor's (full, 0.9; an anchor's own
/// decode 0.95) or the export's (half, 0.8).
fn one_runs_each(frames: &[(i64, Option<bool>, Option<f32>)]) {
    for (f, full, iou) in frames {
        match full {
            Some(true) => assert!(*iou == Some(0.9) || *iou == Some(0.95), "frame {f}: the editor's mask, IoU {iou:?}"),
            Some(false) => assert_eq!(*iou, Some(0.8), "frame {f}: the export's mask"),
            None => panic!("frame {f} has no mask"),
        }
    }
}

fn wait_for(cond: impl Fn() -> bool) {
    let t0 = std::time::Instant::now();
    while !cond() {
        assert!(t0.elapsed().as_secs() < 30, "timed out");
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
}

/// The editor's Propagate runs (held in its second pass) when an export starts: the pre-stage
/// stops it and waits for it to end before its own passes. The masks the job finished stay (its
/// finished pass isn't sent again), its row says why it stopped, and no pass key is sent twice
/// at once.
#[test]
fn cutout_an_exports_pre_stage_stops_the_editors_propagate_and_waits_for_it() {
    let _ai = effectcraft_engine::test_support::ai_failure_lock();
    let _turn = turn();
    let m = Arc::new(Paced::default());
    m.hold_editor.store(true, Ordering::SeqCst);
    m.hold_after.store(6, Ordering::SeqCst);
    let _m = install(m.clone());
    let (mut s, cid, lid, uid) = two_anchors("cutout-2968-stop.mov");
    let _release = Release(m.clone());
    s.execute_checked("cutout.propagate", json!({"layer": lid.0})).unwrap();
    wait_for(|| m.editor_frames.load(Ordering::SeqCst) >= 6);
    s.execute_checked("renderQueue.add", json!({"output": effectcraft_engine::test_support::tmp_out("cutout2968/a.mov")})).unwrap();
    let r = s.execute("renderQueue.render", json!({"wait": true}));
    m.hold_editor.store(false, Ordering::SeqCst);
    s.wait_jobs();
    assert!(!m.overlap.load(Ordering::SeqCst), "a pass key was sent twice at once");
    r.unwrap();
    assert_eq!(s.project.render_queue[0].status.label(), "Done");
    let job = s.job_log.iter().rfind(|j| j.kind == "cutout").expect("the editor's job");
    assert_eq!(job.status, "cancelled");
    assert!(job.message.contains("an export is making this layer's masks"), "{job:?}");
    let frames = shown(&s, cid, lid, uid);
    one_runs_each(&frames);
    let editors = frames.iter().filter(|(f, full, _)| *full == Some(true) && *f != 5 && *f != 15).count();
    assert!(editors >= 5, "the editor's finished pass is kept: {frames:?}");
    assert!(frames.iter().any(|(_, full, _)| *full == Some(false)), "the export made the rest: {frames:?}");
}

/// A Propagate started while an export's pre-stage propagates the layer waits for it, then finds
/// nothing left to send.
#[test]
fn cutout_a_propagate_during_an_exports_pre_stage_waits_for_it() {
    let _ai = effectcraft_engine::test_support::ai_failure_lock();
    let _turn = turn();
    let m = Arc::new(Paced::default());
    m.hold_export.store(true, Ordering::SeqCst);
    m.hold_after.store(4, Ordering::SeqCst);
    let _m = install(m.clone());
    let (mut s, cid, lid, uid) = two_anchors("cutout-2968-wait.mov");
    let _release = Release(m.clone());
    s.execute_checked("renderQueue.add", json!({"output": effectcraft_engine::test_support::tmp_out("cutout2968/b.mov")})).unwrap();
    s.execute_checked("renderQueue.render", json!({"wait": false})).unwrap();
    wait_for(|| m.export_frames.load(Ordering::SeqCst) >= 4);
    s.execute_checked("cutout.propagate", json!({"layer": lid.0})).unwrap();
    std::thread::sleep(std::time::Duration::from_millis(100));
    assert_eq!(m.editor_frames.load(Ordering::SeqCst), 0, "the editor's job waits");
    // And says so (the effect header read "Tracking… 0 / 0 frames").
    let st = s.execute_checked("cutout.status", json!({"layer": lid.0})).unwrap();
    assert_eq!((st["job"].as_str(), st["waiting"].as_bool()), (Some("propagating"), Some(true)), "{st}");
    m.hold_export.store(false, Ordering::SeqCst);
    wait_for(|| !s.is_rendering());
    s.poll_render();
    s.wait_jobs();
    assert!(!m.overlap.load(Ordering::SeqCst), "a pass key was sent twice at once");
    assert_eq!(s.project.render_queue[0].status.label(), "Done");
    assert_eq!(m.editor_frames.load(Ordering::SeqCst), 0, "nothing was left for the editor's job");
    assert_eq!(s.job_log.iter().rfind(|j| j.kind == "cutout").map(|j| j.status.as_str()), Some("done"));
    one_runs_each(&shown(&s, cid, lid, uid));
}

/// A Propagate whose pass panics leaves no run of the instance behind:
/// before, its entry stayed, so the instance read as propagating for ever, every later
/// Propagate waited for "the stopped run" and an export's pre-stage never got its turn (a
/// `wait: true` Propagate hung its caller).
#[test]
fn cutout_a_propagate_that_panics_leaves_the_instance_free() {
    let _ai = effectcraft_engine::test_support::ai_failure_lock();
    let _turn = turn();
    let m = Arc::new(Paced::default());
    m.panic_editor.store(true, Ordering::SeqCst);
    let _m = install(m.clone());
    let (mut s, cid, lid, uid) = two_anchors("cutout-2968-panic.mov");
    s.execute_checked("cutout.propagate", json!({"layer": lid.0})).unwrap();
    s.wait_jobs();
    assert!(!m.panic_editor.load(Ordering::SeqCst), "the editor's pass ran (and panicked)");
    // The panicked run finished as failed: no Progress row is left running.
    assert!(s.tasks.is_empty(), "the panicked run left the task list");
    let rec = s.job_log.last().expect("a job-log row");
    assert!(rec.status == "failed" && rec.message.contains("internal error") && !rec.message.contains("`cutout`"), "{rec:?}");
    assert_eq!(effectcraft_engine::cutout_job::progress(uid), None, "no run of the instance is left");
    let t0 = std::time::Instant::now();
    let n = effectcraft_engine::cutout_job::prepare(&s.project, s.footage.as_ref(), None, &[cid], &mut |_| {}, &|| t0.elapsed().as_secs() >= 10);
    assert!(n.as_ref().is_ok_and(|n| *n > 0), "the export's pre-stage got its turn: {n:?}");
    one_runs_each(&shown(&s, cid, lid, uid));
}

/// A restarted Propagate waits for the run it stopped to end (that run
/// still has a frame in flight: it ignores its cancel while held), so no pass key is sent twice
/// at once; then it sends what is still missing.
#[test]
fn cutout_a_restarted_propagate_waits_for_the_run_it_stopped() {
    let _ai = effectcraft_engine::test_support::ai_failure_lock();
    let _turn = turn();
    let m = Arc::new(Paced::default());
    m.hold_editor.store(true, Ordering::SeqCst);
    m.hold_after.store(6, Ordering::SeqCst);
    m.stubborn.store(true, Ordering::SeqCst);
    let _m = install(m.clone());
    let (mut s, cid, lid, uid) = two_anchors("cutout-2968-restart.mov");
    let _release = Release(m.clone());
    s.execute_checked("cutout.propagate", json!({"layer": lid.0})).unwrap();
    wait_for(|| m.editor_frames.load(Ordering::SeqCst) >= 6);
    s.execute_checked("cutout.propagate", json!({"layer": lid.0})).unwrap();
    std::thread::sleep(std::time::Duration::from_millis(150));
    assert!(!m.overlap.load(Ordering::SeqCst), "the new run sent the stopped run's pass at once");
    assert_eq!(m.editor_frames.load(Ordering::SeqCst), 6, "the new run waits");
    m.stubborn.store(false, Ordering::SeqCst);
    m.hold_editor.store(false, Ordering::SeqCst);
    s.wait_jobs();
    assert!(!m.overlap.load(Ordering::SeqCst), "a pass key was sent twice at once");
    let statuses: Vec<&str> = s.job_log.iter().filter(|j| j.kind == "cutout").map(|j| j.status.as_str()).collect();
    assert!(statuses.contains(&"cancelled") && statuses.contains(&"done"), "{statuses:?}");
    assert_eq!(effectcraft_engine::cutout_job::progress(uid), None);
    one_runs_each(&shown(&s, cid, lid, uid));
}

//! Remove Background propagation through the engine (`cutout.propagate`, `cutout.cancel`,
//! the Render Queue's pre-stage) with a mock model that propagates. The model slot is
//! process-wide: every test takes `tests_cutout`'s turn.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use effectcraft_effects::autocutout as ac;
use effectcraft_project::render_queue::{EffectsMode, OutputFormat, RenderSettings, RenderStatus};
use effectcraft_project::{ItemId, LayerId};
use effectcraft_raster::Image;
use effectcraft_render::cutout_model::{CutoutModel, Decode, Decoded};
use effectcraft_render::cutout_prop::{PassError, PassFrame, PassReq, PassSource};
use effectcraft_render::cutout_store::Embedding;
use effectcraft_render::{RenderOpts, Renderer};
use serde_json::json;

use effectcraft_engine::{ExportJob, ExportResult, Exporter, Session};

use crate::tests_cutout::{setup_named, turn};

/// A mock that propagates: full masks; it records its passes (seed, backward) and, while `hold`
/// is set, stops after `hold_after` frames until it is released.
#[derive(Default)]
struct Prop {
    passes: Mutex<Vec<(i64, bool)>>,
    frames: AtomicUsize,
    hold: AtomicBool,
    hold_after: AtomicUsize,
}

fn full(w: u32, h: u32) -> ac::Mask {
    ac::Mask { w: w as usize, h: h as usize, matte: vec![255; (w * h) as usize], ..Default::default() }
}

impl CutoutModel for Prop {
    fn embed(&self, _: &str, _: &Image, _: u64, _: bool) -> Result<Embedding, String> {
        Ok(Embedding { top: vec![1.0], ..Default::default() })
    }
    fn decode(&self, _: &str, _: &Embedding, _: u64, (w, h): (u32, u32), _: &Decode, _: bool) -> Result<Decoded, String> {
        Ok(Decoded { mask: full(w, h), logits: vec![1.0; 256 * 256], iou: 0.95 })
    }
    fn propagate(&self, pass: &PassReq, src: &PassSource, out: &mut dyn FnMut(PassFrame) -> bool) -> Result<(), PassError> {
        self.passes.lock().unwrap().push((pass.seed, pass.backward));
        for f in &pass.frames {
            while self.hold.load(Ordering::SeqCst) && self.frames.load(Ordering::SeqCst) >= self.hold_after.load(Ordering::SeqCst) {
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
            (src.pixels)(*f).ok_or_else(|| PassError::Failed("no pixels".into()))?;
            self.frames.fetch_add(1, Ordering::SeqCst);
            if !out(PassFrame { index: *f, mask: full(pass.size.0, pass.size.1), iou: 0.9, occluded: false, embedding: None }) {
                return Err(PassError::Cancelled);
            }
        }
        Ok(())
    }
}

struct Installed;

fn install(m: Arc<Prop>) -> Installed {
    effectcraft_render::cutout_model::set_model(Some(m));
    Installed
}

impl Drop for Installed {
    fn drop(&mut self) {
        effectcraft_render::cutout_model::set_model(None);
    }
}

/// A clip with anchors on source frames 5 and 15 (each decoded).
fn two_anchors(path: &str) -> (Session, ItemId, LayerId, u64) {
    let (mut s, cid, lid) = setup_named(path);
    let r = s.execute_checked("cutout.pick", json!({"layer": lid.0, "time": 0.5, "point": [10, 8], "wait": true})).unwrap();
    s.execute_checked("cutout.pick", json!({"layer": lid.0, "time": 1.5, "point": [12, 8], "wait": true})).unwrap();
    let uid = r["effect"].as_u64().unwrap();
    (s, cid, lid, uid)
}

/// (frames with their mask, frames covered) of the clip's Remove Background.
fn counts(s: &Session, cid: ItemId, lid: LayerId, uid: u64) -> (usize, usize) {
    let inp = effectcraft_engine::cutout_job::inputs(&s.project, s.footage.as_ref(), s.expr.as_deref(), cid, lid, uid, s.time_of(cid), None).unwrap();
    let (total, ready) = effectcraft_render::cutout_prop::counts(&inp.data, inp.span, inp.stamp, inp.model, false);
    (ready, total)
}

/// `wait: true` answers the frame count; every source frame the layer shows gets its mask; the
/// project and its undo history are untouched.
#[test]
fn cutout_propagate_fills_the_layers_frames_and_edits_nothing() {
    let _turn = turn();
    let m = Arc::new(Prop::default());
    let _m = install(m.clone());
    let (mut s, cid, lid, uid) = two_anchors("cutout-1510-fill.mov");
    let steps = (s.history.undo.len(), s.history.redo.len());
    let before = serde_json::to_string(&s.project).unwrap();
    assert_eq!(counts(&s, cid, lid, uid), (2, 20));
    let r = s.execute_checked("cutout.propagate", json!({"layer": lid.0, "wait": true})).unwrap();
    assert_eq!((r["frames"].as_u64(), r["total"].as_u64()), (Some(20), Some(20)), "{r}");
    assert_eq!(r["passes"], 4);
    assert_eq!((s.history.undo.len(), s.history.redo.len()), steps, "no undo step");
    assert_eq!(serde_json::to_string(&s.project).unwrap(), before, "the project is untouched");
    assert_eq!(counts(&s, cid, lid, uid), (20, 20));
    let st = s.execute_checked("cutout.status", json!({"layer": lid.0})).unwrap();
    assert_eq!(st["job"], "idle");
    // A range narrows the frames.
    let r = s.execute_checked("cutout.propagate", json!({"layer": lid.0, "range": [3, 8], "wait": true})).unwrap();
    assert_eq!(r["total"], 6);
    assert!(s.execute("cutout.propagate", json!({"layer": lid.0, "range": [3]})).is_err());
}

/// After a prompt edit on the anchor at 15, a new run sends the passes next to it only.
#[test]
fn cutout_an_edit_reruns_only_the_dirty_segments() {
    let _turn = turn();
    let m = Arc::new(Prop::default());
    let _m = install(m.clone());
    let (mut s, _, lid, _) = two_anchors("cutout-1510-dirty.mov");
    s.execute_checked("cutout.propagate", json!({"layer": lid.0, "wait": true})).unwrap();
    m.passes.lock().unwrap().clear();
    s.execute_checked("cutout.point", json!({"layer": lid.0, "time": 1.5, "x": 2, "y": 2, "positive": false, "wait": true})).unwrap();
    let r = s.execute_checked("cutout.propagate", json!({"layer": lid.0, "wait": true})).unwrap();
    let mut ran = m.passes.lock().unwrap().clone();
    ran.sort();
    assert_eq!(ran, [(5, false), (15, false), (15, true)], "{r}");
    assert_eq!(r["skipped"], 1);
}

fn wait_for(cond: impl Fn() -> bool) {
    let t0 = std::time::Instant::now();
    while !cond() {
        assert!(t0.elapsed().as_secs() < 30, "timed out");
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
}

/// `cutout.cancel` stops the job; the masks finished before it stay.
#[test]
fn cutout_cancel_keeps_the_finished_frames() {
    let _turn = turn();
    let m = Arc::new(Prop::default());
    m.hold.store(true, Ordering::SeqCst);
    m.hold_after.store(3, Ordering::SeqCst);
    let _m = install(m.clone());
    let (mut s, cid, lid, uid) = two_anchors("cutout-1510-cancel.mov");
    let r = s.execute_checked("cutout.propagate", json!({"layer": lid.0})).unwrap();
    assert_eq!(r["started"], true);
    wait_for(|| m.frames.load(Ordering::SeqCst) >= 3);
    assert_eq!(s.execute_checked("cutout.status", json!({"layer": lid.0})).unwrap()["job"], "propagating");
    assert_eq!(s.execute_checked("cutout.cancel", json!({"layer": lid.0})).unwrap()["stopped"], 1);
    m.hold.store(false, Ordering::SeqCst);
    s.wait_jobs();
    assert_eq!(s.job_log.last().map(|j| j.status.as_str()), Some("cancelled"));
    let (ready, total) = counts(&s, cid, lid, uid);
    assert_eq!(ready, 2 + 3, "the anchors and the three frames made before the cancel");
    assert!(ready < total);
}

/// A second `cutout.propagate` while one runs (an edit) stops the first and runs the rest.
#[test]
fn cutout_a_second_run_stops_the_first() {
    let _turn = turn();
    let m = Arc::new(Prop::default());
    m.hold.store(true, Ordering::SeqCst);
    m.hold_after.store(2, Ordering::SeqCst);
    let _m = install(m.clone());
    let (mut s, cid, lid, uid) = two_anchors("cutout-1510-restart.mov");
    s.execute_checked("cutout.propagate", json!({"layer": lid.0})).unwrap();
    wait_for(|| m.frames.load(Ordering::SeqCst) >= 2);
    // The edit's run: it stops the first (held mid-pass) and starts over on what is missing.
    s.execute_checked("cutout.propagate", json!({"layer": lid.0})).unwrap();
    m.hold.store(false, Ordering::SeqCst);
    s.wait_jobs();
    let statuses: Vec<&str> = s.job_log.iter().filter(|j| j.kind == "cutout").map(|j| j.status.as_str()).collect();
    assert!(statuses.contains(&"cancelled") && statuses.contains(&"done"), "{statuses:?}");
    assert_eq!(counts(&s, cid, lid, uid), (20, 20));
}

/// `cutout.propagate` lists its run before it answers (it was listed once the
/// task's thread ran): the running list names it at once, and a stop right then (a test's
/// `stop_layer`, an export's claim) stops it although its thread may not have run yet.
#[test]
fn cutout_a_run_is_listed_before_propagate_answers() {
    let _turn = turn();
    let m = Arc::new(Prop::default());
    let _m = install(m.clone());
    let (mut s, _, lid, uid) = two_anchors("cutout-3418-listed.mov");
    for i in 0..20 {
        s.execute_checked("cutout.propagate", json!({"layer": lid.0})).unwrap();
        assert!(effectcraft_engine::cutout_job::progress(uid).is_some(), "run {i}: listed at once");
        assert!(effectcraft_engine::cutout_job::stop(uid), "run {i}: the stop finds it");
        s.wait_jobs();
        assert_eq!(effectcraft_engine::cutout_job::progress(uid), None, "run {i}: gone when it ends");
        assert_eq!(s.job_log.last().map(|j| j.status.as_str()), Some("cancelled"), "run {i}");
    }
}

/// Records a hash of every frame it renders (as an export does: no frame job).
pub(crate) struct Hashing(pub(crate) Arc<Mutex<Vec<Vec<u64>>>>);

impl Exporter for Hashing {
    fn formats(&self) -> Vec<OutputFormat> {
        OutputFormat::ALL.to_vec()
    }
    fn export(&self, job: &ExportJob, progress: &mut dyn FnMut(u64, u64) -> bool) -> std::result::Result<ExportResult, String> {
        let comp = job.project.comp(job.item.comp).ok_or("no comp")?;
        let n = job.item.settings.frame_count(comp);
        let r = Renderer::new(job.project, job.footage, RenderOpts::default());
        let mut hashes = vec![];
        for k in 0..n {
            let img = r.comp_frame(job.item.comp, job.item.settings.frame_time(comp, k));
            hashes.push(img.data.iter().flatten().fold(0xcbf2_9ce4_8422_2325u64, |h, v| (h ^ u64::from(v.to_bits())).wrapping_mul(0x0100_0000_01b3)));
            if !progress(k + 1, n) {
                return Err(effectcraft_engine::render_queue::CANCELLED.into());
            }
        }
        self.0.lock().unwrap().push(hashes);
        Ok(ExportResult { path: job.path.to_string(), frames: n, ..Default::default() })
    }
}

/// An export started with masks missing propagates them first (the pre-stage) and equals an
/// export started after propagation, frame by frame.
#[test]
fn cutout_an_export_with_masks_missing_equals_one_after_propagation() {
    // The AI-failure lock before the turn (tests_depth::the_ai_failure_lock_is_taken_before_the_depth_turn).
    let _ai = effectcraft_engine::test_support::ai_failure_lock();
    let _turn = turn();
    let m = Arc::new(Prop::default());
    let _m = install(m.clone());
    let (mut s, cid, lid, uid) = two_anchors("cutout-1510-export.mov");
    let hashes = Arc::new(Mutex::new(vec![]));
    s.exporter = Some(Arc::new(Hashing(hashes.clone())));
    assert!(counts(&s, cid, lid, uid).0 < 20);
    s.execute_checked("renderQueue.add", json!({"output": effectcraft_engine::test_support::tmp_out("cutout1510/a.mov")})).unwrap();
    s.execute_checked("renderQueue.render", json!({"wait": true})).unwrap();
    assert_eq!(counts(&s, cid, lid, uid), (20, 20), "the pre-stage made every mask");
    let passes = m.passes.lock().unwrap().len();
    assert_eq!(passes, 4);
    s.execute_checked("renderQueue.add", json!({"output": effectcraft_engine::test_support::tmp_out("cutout1510/b.mov")})).unwrap();
    s.execute_checked("renderQueue.render", json!({"wait": true})).unwrap();
    assert_eq!(m.passes.lock().unwrap().len(), passes, "nothing left to propagate");
    let h = hashes.lock().unwrap();
    assert_eq!(h.len(), 2, "both exports ran");
    assert_eq!(h[0], h[1]);
}

/// Without the model an export of a prompted Remove Background stops, naming the layer.
#[test]
fn cutout_an_export_without_the_model_stops_naming_the_layer() {
    // The AI-failure lock before the turn (tests_depth::the_ai_failure_lock_is_taken_before_the_depth_turn).
    let _ai = effectcraft_engine::test_support::ai_failure_lock();
    let _turn = turn();
    let m = Arc::new(Prop::default());
    let (mut s, _, _, _) = {
        let _m = install(m);
        two_anchors("cutout-1510-nomodel.mov")
    };
    let hashes = Arc::new(Mutex::new(vec![]));
    s.exporter = Some(Arc::new(Hashing(hashes.clone())));
    s.execute_checked("renderQueue.add", json!({"output": effectcraft_engine::test_support::tmp_out("cutout1510/c.mov")})).unwrap();
    let _ = s.execute("renderQueue.render", json!({"wait": true}));
    let l = s.execute_checked("renderQueue.list", json!({})).unwrap();
    let text = l.to_string();
    assert!(text.contains("Remove Background on") && text.contains("Clip"), "{text}");
    assert!(hashes.lock().unwrap().is_empty(), "no frame was rendered");
}

/// Effects ▸ All On / All Off as the export applies them (`export::apply_render_settings`,
/// which this test binary can't reach).
fn effects_override(p: &mut effectcraft_project::Project, s: &RenderSettings) {
    let ids: Vec<ItemId> = p.comps().map(|(i, _)| *i).collect();
    for id in ids {
        let Some(c) = p.comp_mut(id) else { continue };
        for l in c.layers.iter_mut() {
            match s.effects {
                EffectsMode::Current => {}
                EffectsMode::AllOn => l.switches.effects = true,
                EffectsMode::AllOff => l.switches.effects = false,
            }
        }
    }
}

/// [`Hashing`] on the project as the item's Render Settings render it (as the
/// export's `Cx::new`), with the Render Queue's hook for its pre-stages.
struct Overriding(Arc<Mutex<Vec<Vec<u64>>>>);

impl Exporter for Overriding {
    fn formats(&self) -> Vec<OutputFormat> {
        OutputFormat::ALL.to_vec()
    }
    fn export(&self, job: &ExportJob, progress: &mut dyn FnMut(u64, u64) -> bool) -> std::result::Result<ExportResult, String> {
        let mut project = job.project.clone();
        effects_override(&mut project, &job.item.settings);
        let comp = project.comp(job.item.comp).ok_or("no comp")?;
        let n = job.item.settings.frame_count(comp);
        let r = Renderer::new(&project, job.footage, RenderOpts::default());
        let mut hashes = vec![];
        for k in 0..n {
            let img = r.comp_frame(job.item.comp, job.item.settings.frame_time(comp, k));
            hashes.push(img.data.iter().flatten().fold(0xcbf2_9ce4_8422_2325u64, |h, v| (h ^ u64::from(v.to_bits())).wrapping_mul(0x0100_0000_01b3)));
            if !progress(k + 1, n) {
                return Err(effectcraft_engine::render_queue::CANCELLED.into());
            }
        }
        self.0.lock().unwrap().push(hashes);
        Ok(ExportResult { path: job.path.to_string(), frames: n, ..Default::default() })
    }
    fn apply_render_settings(&self, project: &mut effectcraft_project::Project, settings: &RenderSettings) {
        effects_override(project, settings);
    }
}

/// Render Settings ▸ Effects ▸ All On renders the Remove Background of a layer whose
/// Effects switch is off: the pre-stage read the saved project, skipped the layer, and the export
/// stopped on the missing masks ("source frame … isn't ready"). Now it propagates them first.
/// An item without the override renders the layer without its effects and propagates nothing.
#[test]
fn cutout_effects_all_on_prepares_a_layer_whose_effects_switch_is_off() {
    let _ai = effectcraft_engine::test_support::ai_failure_lock();
    let _turn = turn();
    let m = Arc::new(Prop::default());
    let _m = install(m.clone());
    let (mut s, cid, lid, uid) = two_anchors("cutout-2694-all-on.mov");
    Arc::make_mut(&mut s.project).comp_mut(cid).unwrap().layer_mut(lid).unwrap().switches.effects = false;
    s.bump();
    let hashes = Arc::new(Mutex::new(vec![]));
    s.exporter = Some(Arc::new(Overriding(hashes.clone())));
    s.execute_checked("renderQueue.add", json!({"output": effectcraft_engine::test_support::tmp_out("cutout2694/plain.mov")})).unwrap();
    s.execute_checked("renderQueue.render", json!({"wait": true})).unwrap();
    assert!(matches!(s.project.render_queue[0].status, RenderStatus::Done), "{:?}", s.project.render_queue[0].status);
    assert!(m.passes.lock().unwrap().is_empty(), "no override: the layer's effects are off, nothing propagated");
    s.execute_checked("renderQueue.add", json!({"output": effectcraft_engine::test_support::tmp_out("cutout2694/all-on.mov")})).unwrap();
    Arc::make_mut(&mut s.project).render_queue[1].settings.effects = EffectsMode::AllOn;
    s.bump();
    s.execute_checked("renderQueue.render", json!({"wait": true})).unwrap();
    assert!(matches!(s.project.render_queue[1].status, RenderStatus::Done), "{:?}", s.project.render_queue[1].status);
    assert_eq!(m.passes.lock().unwrap().len(), 4, "the pre-stage propagated the layer");
    let mut on = (*s.project).clone();
    effects_override(&mut on, &s.project.render_queue[1].settings);
    let inp = effectcraft_engine::cutout_job::inputs(&on, s.footage.as_ref(), s.expr.as_deref(), cid, lid, uid, s.time_of(cid), None).unwrap();
    let (total, ready) = effectcraft_render::cutout_prop::counts(&inp.data, inp.span, inp.stamp, inp.model, false);
    assert_eq!((ready, total), (20, 20), "every frame the export renders has its mask");
    assert_eq!(hashes.lock().unwrap().len(), 2, "both exports ran");
}

/// Releases the mock's hold when a test ends, a failed one too (a run left
/// held never ends, and the next test that waits for runs would hang).
struct Unhold(Arc<Prop>);

impl Drop for Unhold {
    fn drop(&mut self) {
        self.0.hold.store(false, Ordering::SeqCst);
    }
}

/// A run held after one more frame than the mock has made so far.
fn held_run(s: &mut Session, m: &Prop, lid: LayerId) {
    m.hold_after.store(m.frames.load(Ordering::SeqCst) + 1, Ordering::SeqCst);
    m.hold.store(true, Ordering::SeqCst);
    s.execute_checked("cutout.propagate", json!({"layer": lid.0})).unwrap();
    wait_for(|| m.frames.load(Ordering::SeqCst) >= m.hold_after.load(Ordering::SeqCst));
}

/// Release the held run; how the last cutout job ended.
fn ended(s: &mut Session, m: &Prop) -> String {
    m.hold.store(false, Ordering::SeqCst);
    s.wait_jobs();
    s.job_log.iter().rev().find(|j| j.kind == "cutout").map(|j| j.status.clone()).unwrap_or_default()
}

/// A headless Undo (CLI, control channel) stops the run of the instance whose
/// last pick it undid; an Undo that leaves it a pick doesn't.
#[test]
fn cutout_a_headless_undo_of_the_last_pick_stops_its_run() {
    let _turn = turn();
    let m = Arc::new(Prop::default());
    let _m = install(m.clone());
    let _u = Unhold(m.clone());
    let (mut s, _, lid, uid) = two_anchors("cutout-2978-undo.mov");
    held_run(&mut s, &m, lid);
    s.execute_checked("edit.undo", json!({})).unwrap(); // the second pick: one is left
    assert_eq!(ended(&mut s, &m), "done", "a pick is left: the run goes on");
    held_run(&mut s, &m, lid);
    s.execute_checked("edit.undo", json!({})).unwrap(); // the first pick, and the effect with it
    assert_eq!(ended(&mut s, &m), "cancelled", "the undone pick's run stops");
    assert_eq!(effectcraft_engine::cutout_job::progress(uid), None);
}

/// So does an edit that removes the instance, a Redo of it and a History jump
/// past it.
#[test]
fn cutout_a_removal_its_redo_and_a_history_jump_stop_the_run() {
    let _turn = turn();
    let m = Arc::new(Prop::default());
    let _m = install(m.clone());
    let _u = Unhold(m.clone());
    let (mut s, _, lid) = setup_named("cutout-2978-remove.mov");
    let uid = s.execute_checked("cutout.pick", json!({"layer": lid.0, "time": 0.5, "point": [10, 8], "wait": true})).unwrap()["effect"].as_u64().unwrap();
    held_run(&mut s, &m, lid);
    s.execute_checked("effect.remove", json!({"layer": lid.0, "effect": uid})).unwrap();
    assert_eq!(ended(&mut s, &m), "cancelled", "effect.remove");
    s.execute_checked("edit.undo", json!({})).unwrap();
    held_run(&mut s, &m, lid);
    s.execute_checked("edit.redo", json!({})).unwrap();
    assert_eq!(ended(&mut s, &m), "cancelled", "edit.redo");
    s.execute_checked("edit.undo", json!({})).unwrap();
    held_run(&mut s, &m, lid);
    let list = s.execute_checked("edit.history.list", json!({})).unwrap();
    let future = list["states"].as_array().unwrap().iter().find(|n| n["future"] == true).unwrap()["id"].as_str().unwrap().to_string();
    s.execute_checked("edit.history.goto", json!({"id": future})).unwrap();
    assert_eq!(ended(&mut s, &m), "cancelled", "edit.history.goto");
}

/// `cutout.cancel {effect}` stops just that instance's run; an `effect` that
/// isn't a uid is refused (it stopped every run).
#[test]
fn cutout_cancel_by_effect_stops_only_that_instance() {
    let _turn = turn();
    let m = Arc::new(Prop::default());
    let _m = install(m.clone());
    let _u = Unhold(m.clone());
    let (mut s, _, lid, uid) = two_anchors("cutout-2978-cancel.mov");
    held_run(&mut s, &m, lid);
    assert!(s.execute_checked("cutout.cancel", json!({"effect": "Remove Background"})).is_err());
    assert_eq!(s.execute_checked("cutout.cancel", json!({"effect": uid + 1000})).unwrap()["stopped"], 0);
    assert_eq!(effectcraft_engine::cutout_job::progress(uid).map(|_| ()), Some(()), "still listed");
    assert_eq!(s.execute_checked("cutout.cancel", json!({"effect": uid})).unwrap()["stopped"], 1);
    assert_eq!(ended(&mut s, &m), "cancelled");
}

//! Remove Background's editing commands (commands/cutout.rs). the
//! masks they decode through a mock model, and `cutout.auto` with a mock detector. The model
//! slot is process-wide: every test here takes [`TURN`] (and the earlier ones run with no model).

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use effectcraft_color::Label;
use effectcraft_effects::autocutout::{self as ac, CutoutData};
use effectcraft_keyframe::Value as KV;
use effectcraft_project::{Footage, FootageKind, ItemId, ItemKind, LayerId, LayerSource, build};
use effectcraft_raster::Image;
use effectcraft_render::FootageSource;
use effectcraft_time::{FrameRate, Tick};
use serde_json::json;

use effectcraft_engine::Session;

const FPS: i64 = 10;

pub(crate) struct Grey;

impl FootageSource for Grey {
    fn frame(&self, _: ItemId, ft: &Footage, _: Tick) -> Option<Arc<Image>> {
        let mut img = Image::new(ft.width, ft.height);
        img.data.iter_mut().for_each(|p| *p = [0.5, 0.5, 0.5, 1.0]);
        Some(Arc::new(img))
    }
}

/// The model slot is process-wide: the tests here take turns.
pub(crate) static TURN: Mutex<()> = Mutex::new(());

pub(crate) fn turn() -> MutexGuard<'static, ()> {
    let t = TURN.lock().unwrap_or_else(|p| p.into_inner());
    effectcraft_render::cutout_model::set_model(None);
    t
}

/// A 32 × 16 comp at 10 fps with a 2 s clip (selected) and a solid.
fn setup() -> (Session, ItemId, LayerId) {
    setup_named("cutout-cmds.mov")
}

/// [`setup`] with the clip's file `path` (each test its own: masks are keyed by the source).
pub(crate) fn setup_named(path: &str) -> (Session, ItemId, LayerId) {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Cutout", "width": 32, "height": 16, "frameRate": FPS, "duration": 2})).unwrap();
    s.execute("layer.newSolid", json!({"name": "Plate", "color": "#406080", "width": 32, "height": 16})).unwrap();
    let cid = s.active_comp_id().unwrap();
    let lid = s
        .edit("clip", None, |p, _| {
            let footage = Footage {
                path: path.into(),
                kind: FootageKind::Video,
                width: 32,
                height: 16,
                frame_rate: FrameRate::new(FPS, 1),
                duration: Tick::from_seconds_f64(2.0),
                has_video: true,
                codec: "SYN".into(),
                ..Default::default()
            };
            let item = p.add_item("clip", Label::Aqua, None, ItemKind::Footage(footage));
            let comp = p.comp(cid).unwrap().clone();
            let l = build::layer(p, &comp, "Clip", LayerSource::Footage { item }, (32, 16), None);
            let id = l.id;
            p.comp_mut(cid).unwrap().layers.insert(0, l);
            Ok(id)
        })
        .unwrap();
    s.footage = Arc::new(Grey);
    s.execute("layer.select", json!({"layers": [lid.0]})).unwrap();
    (s, cid, lid)
}

/// The clip's effects (match ids, top first) and its Remove Background data.
fn effects(s: &Session, cid: ItemId, lid: LayerId) -> (Vec<String>, CutoutData) {
    let l = s.project.comp(cid).unwrap().layer(lid).unwrap();
    let fx = l.effects().unwrap();
    let ids = fx.groups().map(|g| g.match_id.clone()).collect();
    let d = fx
        .groups()
        .find(|g| g.match_id == ac::ID)
        .and_then(|g| match g.get(ac::DATA).map(|p| &p.value) {
            Some(KV::Str(j)) => Some(CutoutData::from_json(j)),
            _ => None,
        })
        .unwrap_or_default();
    (ids, d)
}

#[test]
fn cutout_pick_applies_the_effect_and_object_1_in_one_undo_step() {
    let _turn = turn();
    let (mut s, cid, lid) = setup();
    s.execute_checked("effect.apply", json!({"layer": lid.0, "effect": "ec.blur.gaussian"})).unwrap();
    let before = effects(&s, cid, lid).0;
    assert_eq!(before.len(), 1);
    let steps = s.history.undo.len();
    let r = s.execute_checked("cutout.pick", json!({"layer": lid.0, "time": 0.5, "point": [10, 8]})).unwrap();
    assert_eq!(s.history.undo.len(), steps + 1, "one undo step");
    assert_eq!(r["applied"], true);
    assert_eq!(r["frame"], 5, "comp 0.5 s = source frame 5");
    let (ids, d) = effects(&s, cid, lid);
    assert_eq!(ids.len(), before.len() + 1);
    assert_eq!(ids[0], ac::ID, "at the top of the effects");
    assert_eq!(d.objects.len(), 1);
    assert_eq!(d.objects[0].name, "Object 1");
    assert_eq!(d.anchors.len(), 1);
    assert_eq!((d.anchors[0].frame, d.anchors[0].points.len()), (5, 1));
    // Undo removes both.
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(effects(&s, cid, lid).0, before);
    // A second pick on the same frame replaces that frame's prompt; on another frame it adds an
    // anchor; "new" adds an object.
    s.execute_checked("cutout.pick", json!({"time": 0.5, "point": [10, 8]})).unwrap();
    s.execute_checked("cutout.pick", json!({"time": 0.5, "box": [20, 12, 2, 1]})).unwrap();
    let d = effects(&s, cid, lid).1;
    assert_eq!(d.anchors.len(), 1);
    assert!(d.anchors[0].points.is_empty());
    assert_eq!(d.anchors[0].boxes, [[2.0, 1.0, 20.0, 12.0]]);
    let r = s.execute_checked("cutout.pick", json!({"time": 1.0, "point": [3, 3], "object": "new"})).unwrap();
    assert_eq!(r["object"], 2);
    assert_eq!(effects(&s, cid, lid).0.iter().filter(|i| *i == ac::ID).count(), 1, "still one Remove Background");
}

#[test]
fn cutout_a_point_on_an_anchor_frame_extends_it() {
    let _turn = turn();
    let (mut s, cid, lid) = setup();
    s.execute_checked("cutout.pick", json!({"time": 0.2, "point": [10, 8]})).unwrap();
    let steps = s.history.undo.len();
    let r = s.execute_checked("cutout.point", json!({"time": 0.2, "x": 20, "y": 4, "positive": false})).unwrap();
    assert_eq!(r["points"], 2);
    assert_eq!(s.history.undo.len(), steps + 1);
    let d = effects(&s, cid, lid).1;
    assert_eq!(d.anchors.len(), 1);
    assert!(!d.anchors[0].points[1].positive);
    // A stroke joins the same anchor; another frame makes a new one.
    s.execute_checked("cutout.stroke", json!({"time": 0.2, "radius": 3, "points": [[1, 1], [5, 5]]})).unwrap();
    s.execute_checked("cutout.point", json!({"time": 1.5, "x": 1, "y": 1})).unwrap();
    let d = effects(&s, cid, lid).1;
    assert_eq!(d.anchors.len(), 2);
    assert_eq!(d.anchors[0].strokes.len(), 1);
    // Bad input is refused.
    for bad in [json!({"x": 1}), json!({"x": "a", "y": 1}), json!({"x": 1, "y": 1, "object": 9})] {
        assert!(s.execute_checked("cutout.point", bad.clone()).is_err(), "{bad}");
    }
    assert!(s.execute_checked("cutout.stroke", json!({"radius": 0, "points": [[1, 1]]})).is_err());
}

#[test]
fn cutout_frames_are_source_frames_so_moving_the_layer_keeps_them() {
    let _turn = turn();
    let (mut s, cid, lid) = setup();
    // The layer starts 0.5 s into the comp: comp 0.8 s shows source frame 3.
    s.edit("move", None, |p, _| {
        let l = p.comp_mut(cid).unwrap().layers.iter_mut().find(|l| l.id == lid).unwrap();
        l.start_time = Tick::from_seconds_f64(0.5);
        l.in_point = Tick::from_seconds_f64(0.5);
        Ok(())
    })
    .unwrap();
    let r = s.execute_checked("cutout.pick", json!({"time": 0.8, "point": [10, 8]})).unwrap();
    assert_eq!(r["frame"], 3);
}

#[test]
fn cutout_status_and_objects() {
    let _turn = turn();
    let (mut s, cid, lid) = setup();
    // Status on a layer without the effect names the layer.
    let e = s.execute_checked("cutout.status", json!({"layer": lid.0})).unwrap_err().to_string();
    assert!(e.contains("Clip"), "{e}");
    // A solid has no source frames.
    let e = s.execute_checked("cutout.pick", json!({"layer": "Plate", "point": [1, 1]})).unwrap_err().to_string();
    assert!(e.contains("footage and composition layers"), "{e}");
    s.execute_checked("cutout.pick", json!({"layer": lid.0, "time": 0.0, "point": [10, 8]})).unwrap();
    let st = s.execute_checked("cutout.status", json!({})).unwrap();
    assert_eq!(st["objects"][0]["name"], "Object 1");
    assert_eq!(st["anchors"][0]["frame"], 0);
    assert_eq!(st["anchors"][0]["ready"], false);
    assert_eq!(st["frames"]["pending"], 1);
    assert_eq!(st["job"], "idle");
    // Objects: add, rename, colour, hide, remove (with its anchors).
    s.execute_checked("cutout.objects", json!({"action": "add", "name": "Dog"})).unwrap();
    s.execute_checked("cutout.objects", json!({"action": "rename", "object": 1, "name": "Cat"})).unwrap();
    s.execute_checked("cutout.objects", json!({"action": "colour", "object": 2, "colour": [1, 2, 300]})).unwrap();
    s.execute_checked("cutout.objects", json!({"action": "visible", "object": 2, "visible": false})).unwrap();
    let d = effects(&s, cid, lid).1;
    assert_eq!(
        d.objects.iter().map(|o| (o.name.as_str(), o.colour, o.visible)).collect::<Vec<_>>(),
        [("Cat", [255, 64, 64], true), ("Dog", [1, 2, 255], false)]
    );
    s.execute_checked("cutout.objects", json!({"action": "remove", "object": 1})).unwrap();
    let d = effects(&s, cid, lid).1;
    assert_eq!(d.objects.len(), 1);
    assert!(d.anchors.is_empty());
    assert!(s.execute_checked("cutout.objects", json!({"action": "explode"})).is_err());
    assert!(s.execute_checked("cutout.objects", json!({"action": "remove", "object": 7})).is_err());
}

use effectcraft_effects::ai_detect::{self, Detector, Obj};
use effectcraft_render::cutout_model::{CutoutModel, Decode, Decoded};
use effectcraft_render::cutout_store::Embedding;

/// A mock SAM: the mask is everything left of the first positive point (a box: inside it).
#[derive(Default)]
struct Sam {
    embeds: AtomicUsize,
    decodes: AtomicUsize,
    last: Mutex<Option<Decode>>,
}

impl CutoutModel for Sam {
    fn embed(&self, _: &str, _: &Image, _: u64, _: bool) -> Result<Embedding, String> {
        self.embeds.fetch_add(1, Ordering::SeqCst);
        Ok(Embedding { top: vec![1.0], ..Default::default() })
    }
    fn decode(&self, _: &str, _: &Embedding, _: u64, (w, h): (u32, u32), d: &Decode, _: bool) -> Result<Decoded, String> {
        self.decodes.fetch_add(1, Ordering::SeqCst);
        *self.last.lock().unwrap() = Some(d.clone());
        let (w, h) = (w as usize, h as usize);
        let inside = |x: f32, y: f32| match (d.points.iter().find(|p| p.positive), d.boxes.first()) {
            (Some(p), _) => x < p.x,
            (None, Some(b)) => x >= b[0] && x < b[2] && y >= b[1] && y < b[3],
            _ => false,
        };
        let matte = (0..w * h).map(|i| if inside((i % w) as f32 + 0.5, (i / w) as f32 + 0.5) { 255 } else { 0 }).collect();
        Ok(Decoded { mask: ac::Mask { w, h, matte, ..Default::default() }, logits: vec![1.0; 256 * 256], iou: 0.95 })
    }
}

/// Installs `m` as the model; removes it when dropped.
struct Installed;

fn install(m: Arc<Sam>) -> Installed {
    effectcraft_render::cutout_model::set_model(Some(m));
    Installed
}

impl Drop for Installed {
    fn drop(&mut self) {
        effectcraft_render::cutout_model::set_model(None);
    }
}

#[test]
fn cutout_pick_decodes_the_frame_and_a_correction_reuses_its_embedding() {
    let _turn = turn();
    let (mut s, _, lid) = setup_named("cutout-1500-pick.mov");
    // No model: the pick still edits the data and says why there's no mask.
    let r = s.execute_checked("cutout.pick", json!({"layer": lid.0, "time": 0.3, "point": [10, 8], "wait": true})).unwrap();
    assert_eq!(r["mask"]["state"], "unavailable");
    let m = Arc::new(Sam::default());
    let _m = install(m.clone());
    let steps = s.history.undo.len();
    let r = s.execute_checked("cutout.pick", json!({"time": 0.3, "point": [12, 8], "wait": true})).unwrap();
    assert_eq!(s.history.undo.len(), steps + 1, "the mask is cache, not an undo step");
    assert_eq!((r["mask"]["state"].as_str(), r["mask"]["embedding"].as_str()), (Some("ready"), Some("computing")));
    let st = s.execute_checked("cutout.status", json!({})).unwrap();
    assert_eq!((st["anchors"][0]["ready"].as_bool(), st["frames"]["ready"].as_i64()), (Some(true), Some(1)));
    // A fresh pick sends no mask prompt.
    assert!(m.last.lock().unwrap().as_ref().unwrap().mask_input.is_none());
    // A correction on the frame: the stored embedding (no encoder run), the previous logits.
    let r = s.execute_checked("cutout.point", json!({"time": 0.3, "x": 4, "y": 4, "positive": false, "wait": true})).unwrap();
    assert_eq!((r["mask"]["state"].as_str(), r["mask"]["embedding"].as_str()), (Some("ready"), Some("cached")));
    assert_eq!((m.embeds.load(Ordering::SeqCst), m.decodes.load(Ordering::SeqCst)), (1, 2));
    let last = m.last.lock().unwrap().clone().unwrap();
    assert_eq!(last.mask_input.map(|v| v.len()), Some(256 * 256));
    assert_eq!(last.points.iter().map(|p| p.positive).collect::<Vec<_>>(), [true, false]);
    // Another frame: its own embedding.
    s.execute_checked("cutout.stroke", json!({"time": 1.2, "radius": 2, "points": [[2, 2], [9, 2]], "wait": true})).unwrap();
    assert_eq!(m.embeds.load(Ordering::SeqCst), 2);
}

#[test]
fn cutout_decodes_in_the_background_without_wait() {
    let _turn = turn();
    let (mut s, _, lid) = setup_named("cutout-1500-background.mov");
    let _m = install(Arc::new(Sam::default()));
    let r = s.execute_checked("cutout.pick", json!({"layer": lid.0, "time": 0.0, "point": [16, 8]})).unwrap();
    assert_eq!(r["mask"]["state"], "queued");
    let t0 = std::time::Instant::now();
    loop {
        let st = s.execute_checked("cutout.status", json!({})).unwrap();
        if st["anchors"][0]["ready"] == true && st["job"] == "idle" {
            break;
        }
        assert!(t0.elapsed().as_secs() < 20, "the background decode never landed: {st}");
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
}

/// Two people (one off-centre and larger), a small person and a dog.
struct People(AtomicUsize);

impl Detector for People {
    fn detect(&self, _: &str, _: f32, frames: &[&Image]) -> Option<Vec<Vec<Obj>>> {
        self.0.fetch_add(1, Ordering::SeqCst);
        let v = vec![
            Obj { c: 0, s: 0.9, b: [0.40, 0.2, 0.60, 0.9] },
            Obj { c: 0, s: 0.8, b: [0.0, 0.0, 0.30, 1.0] },
            Obj { c: 0, s: 0.7, b: [0.90, 0.9, 0.95, 0.95] },
            Obj { c: 16, s: 0.9, b: [0.6, 0.5, 0.9, 1.0] },
        ];
        Some(frames.iter().map(|_| v.clone()).collect())
    }
}

#[test]
fn cutout_auto_adds_one_object_per_person_in_one_undo_step() {
    let _turn = turn();
    let _detect = crate::tests_detect::TURN.lock().unwrap_or_else(|p| p.into_inner());
    let (mut s, cid, lid) = setup_named("cutout-1500-auto.mov");
    ai_detect::set_detector(None);
    assert!(s.execute_checked("cutout.auto", json!({"layer": lid.0, "kind": "allPeople"})).is_err(), "no detector");
    ai_detect::set_detector(Some(Arc::new(People(AtomicUsize::new(0)))));
    let _m = install(Arc::new(Sam::default()));
    assert!(s.execute_checked("cutout.auto", json!({"kind": "everyone"})).is_err());
    let steps = s.history.undo.len();
    let r = s.execute_checked("cutout.auto", json!({"layer": lid.0, "time": 0.5, "kind": "allPeople", "wait": true})).unwrap();
    assert_eq!(s.history.undo.len(), steps + 1, "effect + objects: one undo step");
    assert_eq!(r["objects"], json!([1, 2]));
    assert_eq!(r["mask"]["state"], "ready");
    let d = effects(&s, cid, lid).1;
    assert_eq!(d.objects.len(), 2, "the small person and the dog aren't picked");
    // Boxes in source pixels (32 × 16).
    assert_eq!(
        d.anchors.iter().map(|a| (a.frame, a.boxes.clone())).collect::<Vec<_>>(),
        [(5, vec![[12.8, 3.2, 19.2, 14.4]]), (5, vec![[0.0, 0.0, 9.6, 16.0]])]
    );
    let st = s.execute_checked("cutout.status", json!({})).unwrap();
    assert_eq!(st["frames"]["ready"], 2);
    // Main Subject: the one near the centre wins over the larger one at the edge.
    let r = s.execute_checked("cutout.auto", json!({"time": 1.0, "kind": "mainSubject", "wait": true})).unwrap();
    assert_eq!(r["objects"], json!([3]));
    let d = effects(&s, cid, lid).1;
    assert_eq!(d.objects[2].name, "Main Subject");
    assert_eq!(d.anchors.last().map(|a| a.boxes.clone()), Some(vec![[12.8, 3.2, 19.2, 14.4]]));
    ai_detect::set_detector(None);
}

/// [`Grey`] whose frames, while `fail` is set, are read with a failed AI step under the layer
/// (as a viewer frame of a layer whose AI effect couldn't run).
struct Failing(Arc<std::sync::atomic::AtomicBool>);

impl FootageSource for Failing {
    fn frame(&self, id: ItemId, ft: &Footage, t: Tick) -> Option<Arc<Image>> {
        if self.0.load(Ordering::SeqCst) {
            effectcraft_render::ai::note_unkept_step_failure();
        }
        Grey.frame(id, ft, t)
    }
}

/// The source stamp and model of `lid`'s Remove Background `uid`.
fn stamp_model(s: &Session, cid: ItemId, lid: LayerId, uid: u64) -> (u64, &'static str) {
    let inp = effectcraft_engine::cutout_job::inputs(&s.project, s.footage.as_ref(), s.expr.as_deref(), cid, lid, uid, s.time_of(cid), None).unwrap();
    (inp.stamp, inp.model)
}

/// On a click: `cutout.pick` decodes under a ticket
/// of its own, so when an AI step under the layer fails while the anchor frame is read, neither
/// the mask, the embedding nor the logits are kept, and the reply says the failed step (the
/// runner's `a_degraded_anchor_keeps_no_embedding_or_logits`, through the command). Wait path.
#[test]
fn cutout_a_degraded_anchor_keeps_no_embedding_or_logits() {
    let _turn = turn();
    let (mut s, cid, lid) = setup_named("cutout-2940-degraded.mov");
    let fail = Arc::new(std::sync::atomic::AtomicBool::new(true));
    s.footage = Arc::new(Failing(fail.clone()));
    let m = Arc::new(Sam::default());
    let _m = install(m.clone());
    let r = s.execute_checked("cutout.pick", json!({"layer": lid.0, "time": 0.4, "point": [12, 8], "wait": true})).unwrap();
    let uid = r["effect"].as_u64().unwrap();
    assert_eq!(r["mask"]["state"], "failed", "{r}");
    assert!(r["mask"]["step"].as_str().is_some_and(|w| !w.is_empty()), "{r}");
    assert!(r["mask"]["error"].as_str().unwrap().contains("was kept"), "{r}");
    assert_eq!(m.decodes.load(Ordering::SeqCst), 1, "the decode ran");
    let (stamp, model) = stamp_model(&s, cid, lid, uid);
    let st = s.execute_checked("cutout.status", json!({})).unwrap();
    assert_eq!(st["anchors"][0]["ready"], false, "no mask kept: {st}");
    assert!(effectcraft_render::cutout_store::embedding(stamp, 4, model).is_none(), "no embedding kept");
    let d = effects(&s, cid, lid).1;
    let h = d.anchors[0].prompt_hash();
    assert!(effectcraft_render::cutout_model::logits(stamp, 1, 4, model, h).is_none(), "no logits kept");
    // The AI step runs again: the same click keeps everything.
    fail.store(false, Ordering::SeqCst);
    let r = s.execute_checked("cutout.pick", json!({"layer": lid.0, "time": 0.4, "point": [12, 8], "wait": true})).unwrap();
    assert_eq!(r["mask"]["state"], "ready", "{r}");
    assert!(effectcraft_render::cutout_store::embedding(stamp, 4, model).is_some());
    assert!(effectcraft_render::cutout_model::logits(stamp, 1, 4, model, h).is_some());
    assert_eq!(s.execute_checked("cutout.status", json!({})).unwrap()["anchors"][0]["ready"], true);
}

/// The same without `wait`: the background decode keeps nothing either and names
/// the failed step in `cutout.status`'s `lastError`.
#[test]
fn cutout_a_degraded_background_decode_keeps_nothing() {
    let _turn = turn();
    let (mut s, cid, lid) = setup_named("cutout-2940-degraded-bg.mov");
    s.footage = Arc::new(Failing(Arc::new(std::sync::atomic::AtomicBool::new(true))));
    let _m = install(Arc::new(Sam::default()));
    let r = s.execute_checked("cutout.pick", json!({"layer": lid.0, "time": 0.4, "point": [12, 8]})).unwrap();
    assert_eq!(r["mask"]["state"], "queued");
    let uid = r["effect"].as_u64().unwrap();
    let t0 = std::time::Instant::now();
    let st = loop {
        let st = s.execute_checked("cutout.status", json!({})).unwrap();
        if st["job"] == "idle" {
            break st;
        }
        assert!(t0.elapsed().as_secs() < 20, "the background decode never ended: {st}");
        std::thread::sleep(std::time::Duration::from_millis(20));
    };
    assert_eq!(st["anchors"][0]["ready"], false, "{st}");
    assert!(st["lastError"].as_str().unwrap().contains("was kept"), "{st}");
    let (stamp, model) = stamp_model(&s, cid, lid, uid);
    assert!(effectcraft_render::cutout_store::embedding(stamp, 4, model).is_none());
}

/// A model whose encoder runs but whose decoder fails.
struct DecodeFails;

impl CutoutModel for DecodeFails {
    fn embed(&self, _: &str, _: &Image, _: u64, _: bool) -> Result<Embedding, String> {
        Ok(Embedding { top: vec![1.0], ..Default::default() })
    }
    fn decode(&self, _: &str, _: &Embedding, _: u64, _: (u32, u32), _: &Decode, _: bool) -> Result<Decoded, String> {
        Err("the decoder failed".into())
    }
}

/// A click whose decode fails after its frame was read with a failed AI
/// step keeps no embedding of that read (the next click would decode from it without reading the
/// frame again, and keep its mask).
#[test]
fn cutout_a_failed_decode_of_a_degraded_frame_keeps_no_embedding() {
    let _turn = turn();
    let (mut s, cid, lid) = setup_named("cutout-2940r-decode-fails.mov");
    s.footage = Arc::new(Failing(Arc::new(std::sync::atomic::AtomicBool::new(true))));
    effectcraft_render::cutout_model::set_model(Some(Arc::new(DecodeFails)));
    let _m = Installed;
    let r = s.execute_checked("cutout.pick", json!({"layer": lid.0, "time": 0.4, "point": [12, 8], "wait": true})).unwrap();
    assert_eq!(r["mask"]["state"], "failed", "{r}");
    let (stamp, model) = stamp_model(&s, cid, lid, r["effect"].as_u64().unwrap());
    assert!(effectcraft_render::cutout_store::embedding(stamp, 4, model).is_none(), "the degraded read's embedding isn't kept");
}

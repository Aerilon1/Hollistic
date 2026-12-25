//! Layer ▸ Detect Objects (`detect.run`), its hidden boxes and invalidation, Auto
//! Reframe's "Detected Object" subject, Add Markers per Detected Class, and Roto Brush's "Animation
//! matte" model.

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use effectcraft_color::Label;
use effectcraft_effects::ai_detect::{self, DETECT_ID, DETECT_KEY, DETECTIONS, Detections, Detector, Obj};
use effectcraft_effects::ai_matte::{self, Matte, Matter};
use effectcraft_effects::autoreframe;
use effectcraft_keyframe::Value as KV;
use effectcraft_project::{Footage, FootageKind, GroupKind, ItemId, ItemKind, LayerId, LayerSource, PropGroup, build};
use effectcraft_raster::Image;
use effectcraft_render::FootageSource;
use effectcraft_time::{FrameRate, Tick};
use serde_json::json;

use effectcraft_engine::Session;

const FPS: u32 = 10;
const SECS: f64 = 2.0;

/// The detector and matter slots are process-wide: these tests take turns (
/// `tests_cutout`'s Auto picks too).
pub static TURN: Mutex<()> = Mutex::new(());

/// Frame `f`: green = f / 100 (the fake detector reads the frame number from it).
struct Frames {
    cache: Mutex<HashMap<u32, Arc<Image>>>,
}

impl FootageSource for Frames {
    fn frame(&self, _: ItemId, ft: &Footage, t: Tick) -> Option<Arc<Image>> {
        let f = (t.seconds() * FPS as f64).round().max(0.0) as u32;
        let mut c = self.cache.lock().unwrap();
        Some(
            c.entry(f)
                .or_insert_with(|| {
                    let mut img = Image::new(ft.width, ft.height);
                    for (i, p) in img.data.iter_mut().enumerate() {
                        let x = (i as u32 % ft.width) as f32 / (ft.width - 1) as f32;
                        *p = [x, f as f32 / 100.0, 0.2, 1.0];
                    }
                    Arc::new(img)
                })
                .clone(),
        )
    }
}

/// A dog (class 16) walking from 15 % to 85 % across the frame over the clip, a small dog
/// standing at 5 % and a person in the middle; no dog in frames 8–10. Records request sizes.
struct Fake {
    requests: Mutex<Vec<usize>>,
    calls: AtomicUsize,
}

impl Detector for Fake {
    fn detect(&self, _model: &str, _confidence: f32, frames: &[&Image]) -> Option<Vec<Vec<Obj>>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.requests.lock().unwrap().push(frames.len());
        Some(
            frames
                .iter()
                .map(|img| {
                    let f = (img.data[0][1] * 100.0).round() as u32;
                    let x = 0.15 + 0.7 * f as f32 / (SECS * FPS as f64 - 1.0) as f32;
                    let mut v = vec![Obj { c: 0, s: 0.9, b: [0.45, 0.1, 0.55, 0.9] }, Obj { c: 16, s: 0.7, b: [0.02, 0.6, 0.08, 0.7] }];
                    if !(8..=10).contains(&f) {
                        v.push(Obj { c: 16, s: 0.8, b: [x - 0.1, 0.5, x + 0.1, 0.9] });
                    }
                    v
                })
                .collect(),
        )
    }
}

fn fake() -> Arc<Fake> {
    Arc::new(Fake { requests: Mutex::new(vec![]), calls: AtomicUsize::new(0) })
}

fn setup(w: u32, h: u32) -> (Session, ItemId, LayerId) {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Detect", "width": w, "height": h, "frameRate": FPS, "duration": SECS})).unwrap();
    let cid = s.active_comp_id().unwrap();
    let lid = s
        .edit("clip", None, |p, _| {
            let footage = Footage {
                path: "synthetic.mov".into(),
                kind: FootageKind::Video,
                width: w,
                height: h,
                frame_rate: FrameRate::new(FPS as i64, 1),
                duration: Tick::from_seconds_f64(SECS),
                has_video: true,
                codec: "SYN".into(),
                ..Default::default()
            };
            let item = p.add_item("clip", Label::Aqua, None, ItemKind::Footage(footage));
            let comp = p.comp(cid).unwrap().clone();
            let l = build::layer(p, &comp, "Clip", LayerSource::Footage { item }, (w, h), None);
            let id = l.id;
            p.comp_mut(cid).unwrap().layers.insert(0, l);
            Ok(id)
        })
        .unwrap();
    s.footage = Arc::new(Frames { cache: Mutex::default() });
    s.execute("layer.select", json!({"layers": [lid.0]})).unwrap();
    (s, cid, lid)
}

fn group<'a>(s: &'a Session, cid: ItemId, lid: LayerId, id: &str) -> Option<&'a PropGroup> {
    s.project.comp(cid)?.layer(lid)?.effects()?.groups().find(|g| matches!(&g.kind, GroupKind::Effect { effect } if effect == id))
}

fn str_param(g: &PropGroup, m: &str) -> String {
    match g.get(m).map(|p| &p.value) {
        Some(KV::Str(s)) => s.clone(),
        _ => String::new(),
    }
}

/// `detect.run` analyses every frame of the layer in batches, stores the boxes in the AI Object
/// Detection effect it adds (one undo step), and they read back; the key marks them stale when
/// the source changes; a run whose layer changed meanwhile isn't applied.
#[test]
fn detect_run_stores_bounded_boxes_in_one_undo_step_and_tracks_the_source() {
    let _turn = TURN.lock().unwrap_or_else(|p| p.into_inner());
    let (mut s, cid, clip) = setup(64, 36);
    // Without a detector: refused.
    ai_detect::set_detector(None);
    assert!(s.execute("detect.run", json!({"wait": true})).is_err());
    let f = fake();
    ai_detect::set_detector(Some(f.clone()));
    for p in [json!({"model": "yolo"}), json!({"confidence": 2.0}), json!({"range": "nope"}), json!({"maxRate": -1})] {
        assert!(s.execute("detect.run", p.clone()).is_err(), "{p}");
    }
    let steps = s.history.undo.len();
    let r = s.execute("detect.run", json!({"wait": true})).unwrap();
    assert_eq!(s.history.undo.len(), steps + 1, "one undo step: {r}");
    assert_eq!(*f.requests.lock().unwrap(), [16, 4], "20 frames in batches of 16");
    let g = group(&s, cid, clip, DETECT_ID).expect("the effect was added");
    let d = Detections::decode(&str_param(g, DETECTIONS)).unwrap();
    assert_eq!(d.frames.len(), 20);
    assert!((d.rate - FPS as f64).abs() < 1e-9);
    assert_eq!(d.frames[&0].len(), 3);
    assert_eq!(d.frames[&9].len(), 2, "no walking dog at frame 9");
    let dog = d.largest(0.0, 16).unwrap();
    assert!((dog.b[0] - 0.05).abs() < 1e-3, "{dog:?}");
    let info = s.execute("detect.info", json!({})).unwrap();
    assert_eq!((info["analyzed"].as_bool(), info["frames"].as_u64(), info["stale"].as_bool()), (Some(true), Some(20), Some(false)), "{info}");
    assert_eq!(info["framesWithClass"]["dog"], 20);
    // Undo removes the effect and its boxes in one step; redo brings them back.
    s.execute("edit.undo", json!({})).unwrap();
    assert!(group(&s, cid, clip, DETECT_ID).is_none());
    s.execute("edit.redo", json!({})).unwrap();
    assert!(group(&s, cid, clip, DETECT_ID).is_some());
    // A second run reuses the effect (no second instance).
    s.execute("detect.run", json!({"wait": true, "maxRate": 5})).unwrap();
    let n = s
        .project
        .comp(cid)
        .unwrap()
        .layer(clip)
        .unwrap()
        .effects()
        .unwrap()
        .groups()
        .filter(|g| matches!(&g.kind, GroupKind::Effect { effect } if effect == DETECT_ID))
        .count();
    assert_eq!(n, 1);
    let d = Detections::decode(&str_param(group(&s, cid, clip, DETECT_ID).unwrap(), DETECTIONS)).unwrap();
    assert_eq!((d.frames.len(), d.rate), (10, 5.0), "maxRate 5: every other frame");
    // The source changes (another file): the boxes are stale.
    let item = s.project.comp(cid).unwrap().layer(clip).unwrap().source.item().unwrap();
    s.edit("swap", None, |p, _| {
        if let Some(ItemKind::Footage(f)) = p.items.get_mut(&item).map(|i| &mut i.kind) {
            f.path = "other.mov".into();
        }
        Ok(())
    })
    .unwrap();
    assert_eq!(s.execute("detect.info", json!({})).unwrap()["stale"], true);
    // A finished run whose layer changed while it ran is not applied.
    let key = str_param(group(&s, cid, clip, DETECT_ID).unwrap(), DETECT_KEY);
    let e = effectcraft_engine::commands::detect::store(&mut s, cid, clip, &d, key).unwrap_err().to_string();
    assert!(e.contains("changed"), "{e}");
    ai_detect::set_detector(None);
}

/// Auto Reframe's "Detected Object" subject follows the largest dog: from the left of the
/// 16:9 clip to the right in a 9:16 comp; boxes detected after the reframe analysis reach it too.
#[test]
fn auto_reframe_follows_the_detected_object() {
    let _turn = TURN.lock().unwrap_or_else(|p| p.into_inner());
    let (mut s, cid, clip) = setup(64, 36);
    ai_detect::set_detector(Some(fake()));
    s.execute("detect.run", json!({"wait": true})).unwrap();
    // A 9:16 comp with the clip in it.
    s.edit("portrait", None, |p, _| {
        let c = p.comp_mut(cid).unwrap();
        c.width = 18;
        c.height = 32;
        Ok(())
    })
    .unwrap();
    assert!(s.execute("layer.autoReframe", json!({"subject": "object", "objectClass": "dragon"})).is_err());
    s.execute("layer.autoReframe", json!({"subject": "object", "objectClass": "dog", "aspect": "9:16", "wait": true})).unwrap();
    let info = s.execute("reframe.info", json!({})).unwrap();
    assert!(info["framesWithObjects"].as_u64().unwrap() > 10, "{info}");
    let g = group(&s, cid, clip, autoreframe::ID).unwrap();
    let params = effectcraft_effects::flatten_params(g, &mut |p| p.value.clone());
    assert_eq!(params.e("subject"), 4);
    assert_eq!(params.e(autoreframe::OBJECT_CLASS), 16);
    let size = [64.0, 36.0];
    let a = autoreframe::shift(&params, size, 0.0).unwrap();
    let b = autoreframe::shift(&params, size, SECS - 0.1).unwrap();
    // The image moves left as the window follows the dog to the right (at Auto Reframe's
    // capped pan speed).
    assert!(a[0] > 10.0 && b[0] < a[0] - 10.0, "{a:?} {b:?}");
    // Boxes found after the analysis are merged into it (one undo step for both).
    let (mut s2, cid2, clip2) = setup(64, 36);
    s2.edit("portrait", None, |p, _| {
        let c = p.comp_mut(cid2).unwrap();
        c.width = 18;
        c.height = 32;
        Ok(())
    })
    .unwrap();
    s2.execute("layer.autoReframe", json!({"aspect": "9:16", "wait": true})).unwrap();
    assert_eq!(s2.execute("reframe.info", json!({})).unwrap()["framesWithObjects"], 0);
    let r = s2.execute("detect.run", json!({"wait": true})).unwrap();
    assert!(group(&s2, cid2, clip2, DETECT_ID).is_some(), "{r}");
    assert_eq!(s2.execute("reframe.info", json!({})).unwrap()["framesWithObjects"].as_u64(), Some(20));
    ai_detect::set_detector(None);
}

/// Detecting objects on a reframed layer feeds Auto Reframe: the AI Object
/// Detection effect it adds is switched off (no boxes and labels over the picture) and an
/// Analyze with the "Detected Object" subject keeps it so. A layer without Auto Reframe still
/// shows its boxes.
#[test]
fn detection_for_auto_reframe_is_added_switched_off() {
    let _turn = TURN.lock().unwrap_or_else(|p| p.into_inner());
    let (mut s, cid, clip) = setup(64, 36);
    ai_detect::set_detector(Some(fake()));
    s.edit("portrait", None, |p, _| {
        let c = p.comp_mut(cid).unwrap();
        c.width = 18;
        c.height = 32;
        Ok(())
    })
    .unwrap();
    s.execute("layer.autoReframe", json!({"subject": "object", "aspect": "9:16", "analyze": false})).unwrap();
    let r = s.execute("detect.run", json!({"wait": true})).unwrap();
    assert_eq!(r["shown"], false, "{r}");
    assert!(!group(&s, cid, clip, DETECT_ID).unwrap().enabled);
    s.execute("reframe.analyze", json!({"wait": true})).unwrap();
    assert!(s.execute("reframe.info", json!({})).unwrap()["framesWithObjects"].as_u64().unwrap() > 10);
    assert!(!group(&s, cid, clip, DETECT_ID).unwrap().enabled, "Analyze leaves it off");
    assert!(group(&s, cid, clip, autoreframe::ID).unwrap().enabled);
    // Switched on by hand, a second run keeps it on.
    let uid = group(&s, cid, clip, DETECT_ID).unwrap().uid;
    s.execute("effect.toggle", json!({"layer": clip.0, "effect": uid, "value": true})).unwrap();
    assert_eq!(s.execute("detect.run", json!({"wait": true})).unwrap()["shown"], true);
    assert!(group(&s, cid, clip, DETECT_ID).unwrap().enabled);
    // Without Auto Reframe the boxes show.
    let (mut s2, cid2, clip2) = setup(64, 36);
    assert_eq!(s2.execute("detect.run", json!({"wait": true})).unwrap()["shown"], true);
    assert!(group(&s2, cid2, clip2, DETECT_ID).unwrap().enabled);
    // Switched off by hand, a second run keeps it off and says so.
    let uid2 = group(&s2, cid2, clip2, DETECT_ID).unwrap().uid;
    s2.execute("effect.toggle", json!({"layer": clip2.0, "effect": uid2, "value": false})).unwrap();
    assert_eq!(s2.execute("detect.run", json!({"wait": true})).unwrap()["shown"], false);
    assert!(!group(&s2, cid2, clip2, DETECT_ID).unwrap().enabled);
    ai_detect::set_detector(None);
}

/// A marker per appearance of each class (short gaps bridged), replaced on a second run; one
/// undo step.
#[test]
fn markers_per_detected_class() {
    let _turn = TURN.lock().unwrap_or_else(|p| p.into_inner());
    let (mut s, cid, clip) = setup(32, 18);
    ai_detect::set_detector(Some(fake()));
    assert!(s.execute("detect.addMarkers", json!({})).is_err(), "no detections yet");
    s.execute("detect.run", json!({"wait": true})).unwrap();
    let markers = |s: &Session| s.project.comp(cid).unwrap().layer(clip).unwrap().markers.clone();
    // Dogs at 0.6 or more: the walking dog, gone at frames 8–10 (0.3 s, longer than gap 0.1 s).
    let r = s.execute("detect.addMarkers", json!({"classes": ["dog"], "minScore": 0.75, "gap": 0.1})).unwrap();
    assert_eq!(r["markers"], 2, "{r}");
    let m = markers(&s);
    assert_eq!(m.len(), 2);
    assert_eq!(m[0].time, Tick::ZERO);
    assert_eq!(m[0].comment, "Detected: dog");
    assert!((m[0].duration.seconds() - 0.8).abs() < 1e-6, "{:?}", m[0].duration.seconds());
    assert!((m[1].time.seconds() - 1.1).abs() < 1e-6);
    // Bridged with a wider gap; all classes by default; earlier markers replaced; one undo step.
    let steps = s.history.undo.len();
    let r = s.execute("detect.addMarkers", json!({"gap": 1.0})).unwrap();
    assert_eq!(s.history.undo.len(), steps + 1);
    assert_eq!(r["classes"], json!(["person", "dog"]));
    assert_eq!(markers(&s).len(), 2, "one run each for person and dog");
    assert!(s.execute("detect.addMarkers", json!({"classes": ["unicorn"]})).is_err());
    ai_detect::set_detector(None);
}

/// Roto Brush's "Animation matte" model: listed (AI runtime, no file), selectable, used by Roto
/// Brush 2.0/3.0 through the installed matter.
#[test]
fn roto_brush_animation_matte_model() {
    let _turn = TURN.lock().unwrap_or_else(|p| p.into_inner());
    // Roto Brush's model slot is process-wide too.
    effectcraft_engine::test_support::hold_roto_cache_test_lock();
    struct Half;
    impl Matter for Half {
        fn fingerprint(&self) -> u64 {
            7
        }
        fn matte(&self, _m: &str, frames: &[&Image]) -> Option<Vec<Matte>> {
            Some(frames.iter().map(|f| Matte { width: f.width, height: f.height, data: f.data.iter().map(|p| p[0]).collect() }).collect())
        }
    }
    let mut s = Session::default();
    ai_matte::set_matter(None);
    let list = s.execute("roto.models", json!({})).unwrap();
    let m = list["models"].as_array().unwrap().iter().find(|m| m["id"] == "anime-matte").cloned().unwrap();
    assert_eq!((m["worker"].as_bool(), m["installed"].as_bool(), m["licence"].as_str()), (Some(true), Some(false), Some("Apache-2.0")));
    s.execute_checked("roto.model.select", json!({"id": "anime-matte", "wait": true})).unwrap();
    assert_eq!(s.models.status(effectcraft_segment::Task::Mask).active.as_deref(), Some("anime-matte"));
    let params = effectcraft_engine::effects::Params { values: [("version".to_string(), KV::Enum(2))].into_iter().collect() };
    let model = effectcraft_engine::effects::roto::model_for(&params).unwrap();
    assert_eq!(model.info().id, "anime-matte");
    // No AI runtime: the model fails (Roto Brush then uses the classic engine for the frame).
    let rgb = vec![[0.75f32, 0.0, 0.0]; 4];
    assert!(model.segment(&rgb, 2, 2, &Default::default()).is_err());
    ai_matte::set_matter(Some(Arc::new(Half)));
    assert_eq!(model.segment(&rgb, 2, 2, &Default::default()).unwrap(), vec![0.75; 4]);
    assert_eq!(
        s.execute("roto.models", json!({})).unwrap()["models"].as_array().unwrap().iter().find(|m| m["id"] == "anime-matte").unwrap()["installed"],
        true
    );
    // Frames cut without the runtime (the classic fallback) aren't reused
    // once it is there: the chain seed follows the matter, and the renderer's keys do too.
    assert!(effectcraft_engine::effects::roto::model_uses_matter());
    let with = effectcraft_engine::effects::roto::seed(&params, [2.0, 2.0], 24.0);
    ai_matte::set_matter(None);
    let without = effectcraft_engine::effects::roto::seed(&params, [2.0, 2.0], 24.0);
    assert_ne!(with, without);
    ai_matte::set_matter(Some(Arc::new(Half)));
    // Download / install / remove aren't for it (Window ▸ AI Engine manages the model).
    assert!(s.execute_checked("roto.model.download", json!({"id": "anime-matte"})).is_err());
    s.execute_checked("roto.model.select", json!({"id": "classical"})).unwrap();
    assert!(effectcraft_engine::effects::roto::model_for(&params).is_none());
    assert!(!effectcraft_engine::effects::roto::model_uses_matter());
    ai_matte::set_matter(None);
}

/// Add Markers per Detected Class respects Lock Markers, and on a stretched
/// layer a marker's duration (comp time) spans its run as the Timeline shows it.
#[test]
fn markers_respect_the_lock_and_stretch() {
    let _turn = TURN.lock().unwrap_or_else(|p| p.into_inner());
    let (mut s, cid, clip) = setup(32, 18);
    ai_detect::set_detector(Some(fake()));
    s.execute("detect.run", json!({"wait": true})).unwrap();
    s.edit("lock", None, |p, _| {
        p.comp_mut(cid).unwrap().layers.iter_mut().find(|l| l.id == clip).unwrap().markers_locked = true;
        Ok(())
    })
    .unwrap();
    assert!(s.execute("detect.addMarkers", json!({"classes": ["dog"]})).is_err(), "locked markers stay");
    s.edit("unlock, stretch", None, |p, _| {
        let l = p.comp_mut(cid).unwrap().layers.iter_mut().find(|l| l.id == clip).unwrap();
        l.markers_locked = false;
        l.stretch = 200.0;
        Ok(())
    })
    .unwrap();
    s.execute("detect.addMarkers", json!({"classes": ["dog"], "minScore": 0.75, "gap": 0.1})).unwrap();
    let m = s.project.comp(cid).unwrap().layer(clip).unwrap().markers.clone();
    // The first run: layer time 0–0.8 s, twice as long in the comp.
    assert_eq!(m[0].time, Tick::ZERO);
    assert!((m[0].duration.seconds() - 1.6).abs() < 1e-6, "{}", m[0].duration.seconds());
    ai_detect::set_detector(None);
}

// `bounds_of_a_run` (sampling, detector frames, Auto Reframe's boxes) moved to
// `crates/cuts/tests/it/detect.rs` with the code it tests.

/// A still 320 × 180 shot: dark, with a bright 24 px square centred at (80, 90).
struct Square;

impl FootageSource for Square {
    fn frame(&self, _: ItemId, ft: &Footage, _: Tick) -> Option<Arc<Image>> {
        let mut img = Image::new(ft.width, ft.height);
        for (i, p) in img.data.iter_mut().enumerate() {
            let (x, y) = ((i as u32 % ft.width) as i64, (i as u32 / ft.width) as i64);
            let v = if (x - 80).abs() < 12 && (y - 90).abs() < 12 { 0.95 } else { 0.1 };
            *p = [v, v, v, 1.0];
        }
        Some(Arc::new(img))
    }
}

/// Finds the square: one person box around it.
struct SquareFinder;

impl Detector for SquareFinder {
    fn detect(&self, _model: &str, _confidence: f32, frames: &[&Image]) -> Option<Vec<Vec<Obj>>> {
        Some(frames.iter().map(|_| vec![Obj { c: 0, s: 0.9, b: [68.0 / 320.0, 78.0 / 180.0, 92.0 / 320.0, 102.0 / 180.0] }]).collect())
    }
}

/// The centre (x, y) of the pixels `pick` chooses in `img`.
fn centre_of(img: &Image, pick: impl Fn(&[f32; 4]) -> bool) -> Option<(f64, f64)> {
    let (mut x0, mut y0, mut x1, mut y1) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
    for (i, p) in img.data.iter().enumerate() {
        if pick(p) {
            let (x, y) = ((i % img.width as usize) as f64, (i / img.width as usize) as f64);
            (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x + 1.0), y1.max(y + 1.0));
        }
    }
    (x1 > x0).then(|| ((x0 + x1) / 2.0, (y0 + y1) / 2.0))
}

/// Detect Objects on a layer that already has Auto Reframe: the boxes (switched
/// on) draw on the subject in the reframed picture. The AI Object Detection effect goes above
/// Auto Reframe (its boxes are in the source's place; after the reframe's shift they drew 80
/// layer pixels away), and an instance left below it by an older run moves up on the next run.
#[test]
fn detection_boxes_sit_on_the_subject_after_auto_reframe() {
    let _turn = TURN.lock().unwrap_or_else(|p| p.into_inner());
    let (mut s, cid, clip) = setup(320, 180);
    s.footage = Arc::new(Square);
    ai_detect::set_detector(Some(Arc::new(SquareFinder)));
    s.edit("portrait", None, |p, _| {
        let c = p.comp_mut(cid).unwrap();
        c.width = 90;
        c.height = 160;
        Ok(())
    })
    .unwrap();
    s.execute("layer.autoReframe", json!({"subject": "object", "objectClass": "person", "aspect": "9:16", "analyze": false})).unwrap();
    s.execute("detect.run", json!({"wait": true})).unwrap();
    s.execute("reframe.analyze", json!({"wait": true})).unwrap();
    let order =
        |s: &Session| -> Vec<String> { s.project.comp(cid).unwrap().layer(clip).unwrap().effects().unwrap().groups().map(|g| g.match_id.clone()).collect() };
    assert_eq!(order(&s), [DETECT_ID, autoreframe::ID], "the detection goes above Auto Reframe");
    let uid = group(&s, cid, clip, DETECT_ID).unwrap().uid;
    s.execute("effect.toggle", json!({"layer": clip.0, "effect": uid, "value": true})).unwrap();
    s.edit("no labels", None, |p, _| {
        let l = effectcraft_engine::test_support::layer_mut(p, cid, clip)?;
        l.props.find_group_mut(uid).unwrap().prop_mut("showLabels").unwrap().value = KV::Bool(false);
        Ok(())
    })
    .unwrap();
    let check = |s: &Session| {
        let img = s.render(cid, Tick::from_seconds_f64(0.5), Default::default());
        let square = centre_of(&img, |p| p[0] > 0.8 && p[1] > 0.8 && p[2] > 0.8).expect("the square is in the frame");
        // The person box: (1, 0.25, 0.25).
        let boxed = centre_of(&img, |p| p[0] > 0.8 && p[1] < 0.5 && p[2] < 0.5).expect("the box is in the frame");
        assert!((square.0 - boxed.0).abs() <= 2.0 && (square.1 - boxed.1).abs() <= 2.0, "square {square:?}, box {boxed:?}");
        // The window followed the square (it isn't simply where it was in the source).
        assert!((square.0 - 45.0).abs() < 10.0, "{square:?}");
    };
    check(&s);
    // An instance below Auto Reframe (an older run): the next run moves it up.
    s.edit("below", None, |p, _| {
        let fx = effectcraft_engine::test_support::layer_mut(p, cid, clip)?.props.sub_mut("effects").unwrap();
        fx.children.swap(0, 1);
        Ok(())
    })
    .unwrap();
    assert_eq!(order(&s), [autoreframe::ID, DETECT_ID]);
    s.execute("detect.run", json!({"wait": true})).unwrap();
    assert_eq!(order(&s), [DETECT_ID, autoreframe::ID]);
    check(&s);
    // Applied by hand, it goes above too.
    s.execute("effect.apply", json!({"layers": [clip.0], "effect": DETECT_ID})).unwrap();
    assert_eq!(order(&s), [DETECT_ID, DETECT_ID, autoreframe::ID]);
    ai_detect::set_detector(None);
}

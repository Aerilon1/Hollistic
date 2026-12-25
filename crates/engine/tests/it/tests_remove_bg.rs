//! Hollistic: Remove Background (the Auto Cutout tool made the one cutout tool): the model a card
//! starts on, `cutout.fixFrame`, the first + stroke applying it, the automatic Freeze after a run
//! and its end on the next edit, and the hidden Roto Brush / Object Matte. A mock model that
//! propagates full masks; the model slot is process-wide, so every test takes `tests_cutout`'s turn.

use std::sync::{Arc, Mutex};

use effectcraft_effects::autocutout::{self as ac, frozen};
use effectcraft_keyframe::Value as KV;
use effectcraft_project::{ItemId, LayerId};
use effectcraft_raster::Image;
use effectcraft_render::cutout_model::{CutoutModel, Decode, Decoded};
use effectcraft_render::cutout_prop::{PassError, PassFrame, PassReq, PassSource};
use effectcraft_render::cutout_store::Embedding;
use serde_json::json;

use effectcraft_engine::Session;
use effectcraft_engine::commands::cutout::{TINY_VRAM, default_quality, fix_range};

use crate::tests_cutout::{setup_named, turn};

const GB: u64 = 1 << 30;

/// A model that makes full masks and records its passes (seed, backward).
#[derive(Default)]
struct Full {
    passes: Mutex<Vec<(i64, bool)>>,
}

fn full(w: u32, h: u32) -> ac::Mask {
    ac::Mask { w: w as usize, h: h as usize, matte: vec![255; (w * h) as usize], ..Default::default() }
}

impl CutoutModel for Full {
    fn embed(&self, _: &str, _: &Image, _: u64, _: bool) -> Result<Embedding, String> {
        Ok(Embedding { top: vec![1.0], ..Default::default() })
    }
    fn decode(&self, _: &str, _: &Embedding, _: u64, (w, h): (u32, u32), _: &Decode, _: bool) -> Result<Decoded, String> {
        Ok(Decoded { mask: full(w, h), logits: vec![1.0; 256 * 256], iou: 0.95 })
    }
    fn propagate(&self, pass: &PassReq, src: &PassSource, out: &mut dyn FnMut(PassFrame) -> bool) -> Result<(), PassError> {
        self.passes.lock().unwrap().push((pass.seed, pass.backward));
        for f in &pass.frames {
            (src.pixels)(*f).ok_or_else(|| PassError::Failed("no pixels".into()))?;
            if !out(PassFrame { index: *f, mask: full(pass.size.0, pass.size.1), iou: 0.9, occluded: false, embedding: None }) {
                return Err(PassError::Cancelled);
            }
        }
        Ok(())
    }
}

struct Installed;

fn install(m: Arc<Full>) -> Installed {
    effectcraft_render::cutout_model::set_model(Some(m));
    Installed
}

impl Drop for Installed {
    fn drop(&mut self) {
        effectcraft_render::cutout_model::set_model(None);
    }
}

fn group(s: &Session, cid: ItemId, lid: LayerId, uid: u64) -> effectcraft_project::PropGroup {
    s.project.comp(cid).unwrap().layer(lid).unwrap().props.find_group(uid).unwrap().clone()
}

fn data(s: &Session, cid: ItemId, lid: LayerId, uid: u64) -> ac::CutoutData {
    match &group(s, cid, lid, uid).get(ac::DATA).unwrap().value {
        KV::Str(v) => ac::CutoutData::from_json(v),
        _ => ac::CutoutData::default(),
    }
}

fn frozen_of(s: &Session, cid: ItemId, lid: LayerId, uid: u64) -> Option<frozen::Frozen> {
    match &group(s, cid, lid, uid).get(frozen::FROZEN).unwrap().value {
        KV::Str(v) => frozen::Frozen::from_json(v),
        _ => None,
    }
}

/// A session with a cache folder of its own (the automatic Freeze writes there).
fn with_cache(s: &mut Session, name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("hollistic-remove-bg-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    s.prefs.disk.disk_cache_folder = dir.to_string_lossy().to_string();
    dir
}

/// Cards with 6 GB or less start on SAM 2.1 Tiny (a 6 GB card as `EFFECTCRAFT_EMULATE`'s
/// `vram=6` reports it, and a GTX 1660's own 6 GiB); a larger one on Base+ when it is installed.
#[test]
fn remove_bg_tiny_is_the_default_on_6_gb_cards() {
    assert_eq!(ac::MODELS[default_quality(Some(6 * GB), true) as usize], "sam2.1-tiny");
    assert_eq!(ac::MODELS[default_quality(Some(6_442_450_944), true) as usize], "sam2.1-tiny");
    assert_eq!(ac::MODELS[default_quality(Some(4 * GB), true) as usize], "sam2.1-tiny");
    assert_eq!(ac::MODELS[default_quality(Some(8 * GB), true) as usize], "sam2.1-base-plus");
    assert_eq!(ac::MODELS[default_quality(Some(12 * GB), false) as usize], "sam2.1-tiny", "Base+ isn't installed");
    assert_eq!(ac::MODELS[default_quality(None, true) as usize], "sam2.1-tiny", "no card known");
    const { assert!(TINY_VRAM > 6 * GB && TINY_VRAM < 7 * GB) };
    assert_eq!(effectcraft_ml_protocol::DEFAULT_CUTOUT_MODEL, "sam2.1-tiny");
    // A pick in a session that knows no card applies it on Tiny.
    let _turn = turn();
    let (mut s, cid, lid) = setup_named("remove-bg-quality.mov");
    let uid = s.execute_checked("cutout.pick", json!({"layer": lid.0, "point": [4, 4]})).unwrap()["effect"].as_u64().unwrap();
    assert_eq!(group(&s, cid, lid, uid).get("quality").unwrap().value, KV::Enum(1));
}

/// The + Brush is the first gesture: a + stroke on a clip without the effect applies it (one
/// undo step) with the stroke as Object 1's prompt; a − stroke there is refused.
#[test]
fn remove_bg_a_first_plus_stroke_applies_it() {
    let _turn = turn();
    let (mut s, cid, lid) = setup_named("remove-bg-first-stroke.mov");
    let stroke = json!({"layer": lid.0, "time": 0.5, "positive": false, "radius": 3, "points": [[4, 4], [8, 6]]});
    assert!(s.execute("cutout.stroke", stroke).is_err(), "a − stroke needs a subject");
    let steps = s.history.undo.len();
    let r = s.execute_checked("cutout.stroke", json!({"layer": lid.0, "time": 0.5, "radius": 3, "points": [[4, 4], [8, 6]]})).unwrap();
    assert_eq!(r["applied"], true, "{r}");
    assert_eq!(s.history.undo.len(), steps + 1, "one undo step");
    let uid = r["effect"].as_u64().unwrap();
    let d = data(&s, cid, lid, uid);
    assert_eq!(d.objects.len(), 1);
    assert_eq!((d.anchors.len(), d.anchors[0].frame, d.anchors[0].strokes.len()), (1, 5, 1));
    assert!(d.anchors[0].strokes[0].positive);
}

/// `cutout.fixFrame`: the frame's Force In / Out paint becomes + / − strokes of its anchor in one
/// undo step, then tracking runs from it in the chosen way first and the rest of the clip after.
#[test]
fn remove_bg_fix_frame_makes_an_anchor_and_retracks() {
    let _turn = turn();
    let m = Arc::new(Full::default());
    let _m = install(m.clone());
    let (mut s, cid, lid) = setup_named("remove-bg-fix.mov");
    let uid = s.execute_checked("cutout.pick", json!({"layer": lid.0, "time": 0.5, "point": [10, 8], "wait": true})).unwrap()["effect"].as_u64().unwrap();
    s.execute_checked("cutout.propagate", json!({"layer": lid.0, "wait": true})).unwrap();
    // Nothing to fix on a frame without paint or prompts.
    let err = s.execute("cutout.fixFrame", json!({"layer": lid.0, "time": 1.2})).unwrap_err().to_string();
    assert!(err.contains("Nothing to fix"), "{err}");
    assert!(s.execute("cutout.fixFrame", json!({"layer": lid.0, "time": 0.5, "direction": "sideways"})).is_err());
    // Force In and Force Out on source frame 12.
    for kind in ["in", "out"] {
        let add = json!({"kind": kind, "radius": 2, "points": [[3, 3], [5, 5]]});
        s.execute_checked("cutout.override", json!({"layer": lid.0, "time": 1.2, "add": add})).unwrap();
    }
    m.passes.lock().unwrap().clear();
    let steps = s.history.undo.len();
    let r = s.execute_checked("cutout.fixFrame", json!({"layer": lid.0, "time": 1.2, "direction": "forward", "wait": true})).unwrap();
    assert_eq!((r["moved"].as_u64(), r["frame"].as_i64()), (Some(2), Some(12)), "{r}");
    assert_eq!(s.history.undo.len(), steps + 1, "one undo step");
    let d = data(&s, cid, lid, uid);
    assert!(d.overrides.is_empty(), "the paint became prompts");
    let a = d.anchors.iter().find(|a| a.frame == 12).expect("an anchor on the fixed frame");
    assert_eq!(a.strokes.iter().map(|s| s.positive).collect::<Vec<_>>(), [true, false]);
    // Forward first (from 12 on), then the rest of the clip (the stretch before 12).
    let passes = m.passes.lock().unwrap().clone();
    assert_eq!(passes.first(), Some(&(12, false)), "{passes:?}");
    assert!(passes.iter().skip(1).any(|p| p.1), "the rest followed: {passes:?}");
    let st = s.execute_checked("cutout.status", json!({"layer": lid.0})).unwrap();
    assert_eq!(st["job"], "idle", "{st}");
    // The viewer's own run leaves that data to the fix's runs.
    let g = group(&s, cid, lid, uid);
    let KV::Str(text) = &g.get(ac::DATA).unwrap().value else { panic!("data") };
    assert!(effectcraft_engine::cutout_job::is_fixed(uid, text));
    // Undo puts the paint back.
    s.execute_checked("edit.undo", json!({})).unwrap();
    let d = data(&s, cid, lid, uid);
    assert_eq!(d.overrides.len(), 2);
    // Backward: tracking from 12 to the clip's start first.
    s.execute_checked("cutout.stroke", json!({"layer": lid.0, "time": 1.2, "radius": 2, "points": [[6, 6]], "wait": true})).unwrap();
    m.passes.lock().unwrap().clear();
    s.execute_checked("cutout.fixFrame", json!({"layer": lid.0, "time": 1.2, "direction": "backward", "wait": true})).unwrap();
    // The stretch before 12 (both of its passes) runs before the tail after 12.
    let passes = m.passes.lock().unwrap().clone();
    let at = |p: (i64, bool)| passes.iter().position(|q| *q == p).unwrap_or_else(|| panic!("{p:?} in {passes:?}"));
    assert!(at((12, true)) < at((12, false)) && at((5, false)) < at((12, false)), "{passes:?}");
    assert_eq!(fix_range("forward", 12), Some(Some([12, i64::MAX])));
    assert_eq!(fix_range("both", 12), Some(None));
}

/// A whole-clip run that made every frame's mask freezes the matte by itself (in the cache
/// folder, no undo step); the next prompt edit ends that Freeze in its own undo step; a Freeze
/// the user made stays.
#[test]
fn remove_bg_freezes_after_a_run_and_thaws_on_an_edit() {
    let _turn = turn();
    let m = Arc::new(Full::default());
    let _m = install(m);
    let (mut s, cid, lid) = setup_named("remove-bg-auto-freeze.mov");
    let uid = s.execute_checked("cutout.pick", json!({"layer": lid.0, "time": 0.5, "point": [10, 8], "wait": true})).unwrap()["effect"].as_u64().unwrap();
    // No cache folder (a headless session): no automatic Freeze.
    s.execute_checked("cutout.propagate", json!({"layer": lid.0, "wait": true})).unwrap();
    assert!(frozen_of(&s, cid, lid, uid).is_none());
    let cache = with_cache(&mut s, "freeze");
    let steps = s.history.undo.len();
    s.execute_checked("cutout.propagate", json!({"layer": lid.0, "wait": true})).unwrap();
    let fz = frozen_of(&s, cid, lid, uid).expect("frozen after the run");
    assert!(fz.auto && std::path::Path::new(&fz.folder).starts_with(cache.join("AutoCutout")), "{fz:?}");
    assert!(std::path::Path::new(&fz.folder).join(frozen::INDEX).exists());
    assert_eq!(s.history.undo.len(), steps, "no undo step");
    // Playback reads the frozen frames.
    let comp = s.project.comp(cid).unwrap();
    let r = effectcraft_render::Renderer::new(&s.project, s.footage.as_ref(), effectcraft_render::RenderOpts::default());
    let layer = comp.layer(lid).unwrap();
    effectcraft_engine::effect_frame::effect_frame(&r, &s.project, cid, comp, layer, effectcraft_time::Tick::from_seconds_f64(0.3), 1, None).unwrap();
    assert_eq!(ac::last_status(uid as u32), Some(ac::Status::Frozen));
    // An edit of the prompts ends it, in the edit's own undo step.
    s.execute_checked("cutout.point", json!({"layer": lid.0, "time": 0.5, "x": 3, "y": 3, "positive": false, "wait": true})).unwrap();
    assert!(frozen_of(&s, cid, lid, uid).is_none(), "thawed by the edit");
    assert_eq!(s.history.undo.len(), steps + 1);
    // The next run freezes again, into the same folder (nothing piles up).
    s.execute_checked("cutout.propagate", json!({"layer": lid.0, "wait": true})).unwrap();
    let again = frozen_of(&s, cid, lid, uid).expect("frozen again");
    assert_eq!(again.folder, fz.folder);
    // A ranged run leaves frames without masks: no Freeze over them.
    s.execute_checked("cutout.point", json!({"layer": lid.0, "time": 1.5, "x": 3, "y": 3, "wait": true})).unwrap();
    s.execute_checked("cutout.propagate", json!({"layer": lid.0, "range": [15, 19], "wait": true})).unwrap();
    assert!(frozen_of(&s, cid, lid, uid).is_none(), "frames 6-14 have no masks yet");
    // A Freeze the user made isn't ended by an edit.
    s.execute_checked("cutout.propagate", json!({"layer": lid.0, "wait": true})).unwrap();
    s.execute_checked("cutout.unfreeze", json!({"layer": lid.0})).unwrap();
    s.path = Some(cache.join("shot.ecp").to_string_lossy().to_string());
    s.execute_checked("cutout.freeze", json!({"layer": lid.0, "wait": true})).unwrap();
    assert!(frozen_of(&s, cid, lid, uid).is_some_and(|f| !f.auto));
    s.execute_checked("cutout.point", json!({"layer": lid.0, "time": 0.5, "x": 5, "y": 5, "wait": true})).unwrap();
    assert!(frozen_of(&s, cid, lid, uid).is_some_and(|f| !f.auto), "the user's Freeze stays");
    let _ = std::fs::remove_dir_all(cache);
}

/// Roto Brush and Object Matte are gone from the menus (their effects and commands stay for old
/// projects); AI ▸ Cut Out has Fix This Frame and Re-track.
#[test]
fn remove_bg_roto_brush_and_object_matte_have_no_menu_rows() {
    let rows = effectcraft_engine::menus::entries();
    for (path, e) in &rows {
        let all = format!("{} {} {}", path.join(" ▸ "), e.label, e.command);
        for gone in ["Roto Brush", "Object Matte", "Auto Cutout", "roto.", "objectMatte."] {
            assert!(!all.contains(gone), "{all}");
        }
    }
    assert!(rows.iter().any(|(p, e)| p == &["AI".to_string(), "Cut Out".to_string()] && e.command == "cutout.fixFrame"));
    for id in ["roto.propagate", "objectMatte.freeze", "cutout.fixFrame"] {
        assert!(effectcraft_engine::commands::find(id).is_some(), "{id} is still a command");
    }
    for id in [ac::ID, effectcraft_effects::roto::ID, effectcraft_effects::object_matte::ID] {
        assert!(effectcraft_effects::find(id).is_some(), "{id} still loads");
    }
    assert_eq!(effectcraft_effects::find(ac::ID).unwrap().name, "Remove Background");
}

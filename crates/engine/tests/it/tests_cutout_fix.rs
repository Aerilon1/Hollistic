//! Remove Background corrections and overrides through the engine: a correction on a
//! propagated frame becomes an anchor seeded with the frame's mask, brush strokes, the override
//! commands, the span and the problem frames, with a mock model whose masks follow its prompts.
//! The model slot is process-wide: every test takes `tests_cutout`'s turn.

use std::sync::{Arc, Mutex};

use effectcraft_color::Label;
use effectcraft_effects::autocutout::{self as ac, CutoutData};
use effectcraft_keyframe::Value as KV;
use effectcraft_project::{Footage, FootageKind, ItemId, ItemKind, LayerId, LayerSource, build};
use effectcraft_raster::Image;
use effectcraft_render::cutout_model::{CutoutModel, Decode, Decoded};
use effectcraft_render::cutout_prop::{PassError, PassFrame, PassReq, PassSource};
use effectcraft_render::cutout_store::Embedding;
use effectcraft_time::{FrameRate, Tick};
use serde_json::json;

use effectcraft_engine::Session;

use crate::tests_cutout::{Grey, turn};

const FPS: i64 = 10;
const W: usize = 32;
const H: usize = 16;

/// A mock SAM whose mask follows its prompt: the mask prompt thresholded at 0 when given, else
/// everything left of the first positive point; minus a 4 px disc around each negative point.
/// Propagation copies the seed's decode to every frame, except the frames in `jump` (all in).
#[derive(Default)]
struct Fix {
    jump: Mutex<Vec<i64>>,
}

fn decode_of(d: &Decode) -> ac::Mask {
    let x0 = d.points.iter().find(|p| p.positive).map_or(0.0, |p| p.x);
    let matte = (0..W * H)
        .map(|i| {
            let (x, y) = ((i % W) as f32 + 0.5, (i / W) as f32 + 0.5);
            let inside = match &d.mask_input {
                Some(m) => m[((y / H as f32 * 256.0) as usize).min(255) * 256 + ((x / W as f32 * 256.0) as usize).min(255)] > 0.0,
                None => x < x0,
            };
            let cut = d.points.iter().any(|p| !p.positive && (x - p.x).hypot(y - p.y) < 4.0);
            if inside && !cut { 255 } else { 0 }
        })
        .collect();
    ac::Mask { w: W, h: H, matte, ..Default::default() }
}

fn logits_of(m: &ac::Mask) -> Vec<f32> {
    (0..256 * 256).map(|i| if m.matte[(i / 256 * H / 256) * W + (i % 256) * W / 256] >= 128 { 10.0 } else { -10.0 }).collect()
}

impl CutoutModel for Fix {
    fn embed(&self, _: &str, _: &Image, _: u64, _: bool) -> Result<Embedding, String> {
        Ok(Embedding { top: vec![1.0], ..Default::default() })
    }
    fn decode(&self, _: &str, _: &Embedding, _: u64, _: (u32, u32), d: &Decode, _: bool) -> Result<Decoded, String> {
        let mask = decode_of(d);
        Ok(Decoded { logits: logits_of(&mask), mask, iou: 0.95 })
    }
    fn propagate(&self, pass: &PassReq, src: &PassSource, out: &mut dyn FnMut(PassFrame) -> bool) -> Result<(), PassError> {
        let seed = decode_of(&pass.prompt);
        let jump = self.jump.lock().unwrap().clone();
        for f in &pass.frames {
            (src.pixels)(*f).ok_or_else(|| PassError::Failed("no pixels".into()))?;
            let mask = if jump.contains(f) { ac::Mask { w: W, h: H, matte: vec![255; W * H], ..Default::default() } } else { seed.clone() };
            if !out(PassFrame { index: *f, mask, iou: 0.9, occluded: false, embedding: None }) {
                return Err(PassError::Cancelled);
            }
        }
        Ok(())
    }
}

struct Installed;

impl Drop for Installed {
    fn drop(&mut self) {
        effectcraft_render::cutout_model::set_model(None);
    }
}

fn install(m: Arc<Fix>) -> Installed {
    effectcraft_render::cutout_model::set_model(Some(m));
    Installed
}

/// A 32 × 16 comp at 10 fps with a 5 s clip of file `path` (50 source frames, selected).
fn setup(path: &str) -> (Session, ItemId, LayerId) {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Cutout", "width": 32, "height": 16, "frameRate": FPS, "duration": 5})).unwrap();
    let cid = s.active_comp_id().unwrap();
    let lid = s
        .edit("clip", None, |p, _| {
            let footage = Footage {
                path: path.into(),
                kind: FootageKind::Video,
                width: 32,
                height: 16,
                frame_rate: FrameRate::new(FPS, 1),
                duration: Tick::from_seconds_f64(5.0),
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

fn data(s: &Session, cid: ItemId, lid: LayerId) -> CutoutData {
    let l = s.project.comp(cid).unwrap().layer(lid).unwrap();
    let g = l.effects().unwrap().groups().find(|g| g.match_id == ac::ID).unwrap();
    match g.get(ac::DATA).map(|p| &p.value) {
        Some(KV::Str(j)) => CutoutData::from_json(j),
        _ => CutoutData::default(),
    }
}

/// Object 1's mask on source frame `f` (its own), if made.
fn mask_at(s: &Session, cid: ItemId, lid: LayerId, uid: u64, f: i64) -> Option<Arc<ac::Mask>> {
    let inp = effectcraft_engine::cutout_job::inputs(&s.project, s.footage.as_ref(), s.expr.as_deref(), cid, lid, uid, s.time_of(cid), None).unwrap();
    let r = ac::requests(&inp.data, inp.stamp, f, inp.model).into_iter().find(|r| r.object == 1)?;
    effectcraft_render::cutout_store::mask(&r)
}

fn px(m: &ac::Mask, x: usize, y: usize) -> u8 {
    m.matte[y * m.w + x]
}

/// Item 1 (the plan's case): an anchor at 10 and a correction at 30 change frames 25-40; frame 5
/// keeps its mask byte for byte.
#[test]
fn cutout_a_correction_at_30_changes_25_to_40_and_not_5() {
    let _turn = turn();
    let _m = install(Arc::new(Fix::default()));
    let (mut s, cid, lid) = setup("cutout-1520-correct.mov");
    let r = s.execute_checked("cutout.pick", json!({"layer": lid.0, "time": 1.0, "point": [20, 8], "wait": true})).unwrap();
    let uid = r["effect"].as_u64().unwrap();
    s.execute_checked("cutout.propagate", json!({"layer": lid.0, "wait": true})).unwrap();
    let before: Vec<Arc<ac::Mask>> = (0..50).map(|f| mask_at(&s, cid, lid, uid, f).unwrap()).collect();
    assert_eq!(px(&before[30], 6, 8), 255, "propagated: the whole left part");
    // Alt-click (a negative point) on frame 30, which isn't an anchor.
    let undo = s.history.undo.len();
    let r = s.execute_checked("cutout.point", json!({"layer": lid.0, "time": 3.0, "x": 6, "y": 8, "positive": false, "wait": true})).unwrap();
    assert_eq!(r["mask"]["state"], "ready", "{r}");
    assert_eq!(s.history.undo.len(), undo + 1);
    let d = data(&s, cid, lid);
    assert_eq!(d.anchors.iter().map(|a| a.frame).collect::<Vec<_>>(), [10, 30], "the corrected frame is an anchor");
    // Its decode started from the frame's mask: the left part minus the click's disc (a negative
    // point alone would cut nothing out).
    let m30 = mask_at(&s, cid, lid, uid, 30).unwrap();
    assert_eq!((px(&m30, 6, 8), px(&m30, 15, 8), px(&m30, 25, 8)), (0, 255, 0));
    s.execute_checked("cutout.propagate", json!({"layer": lid.0, "wait": true})).unwrap();
    for f in 25..=40 {
        let m = mask_at(&s, cid, lid, uid, f).unwrap();
        assert_ne!(m.matte, before[f as usize].matte, "frame {f} changed");
        assert_eq!(px(&m, 6, 8), 0, "frame {f} carries the correction");
    }
    assert_eq!(mask_at(&s, cid, lid, uid, 5).unwrap().matte, before[5].matte, "frame 5 is untouched");
    // Before 21 the anchor at 10 still governs.
    assert_eq!(px(&mask_at(&s, cid, lid, uid, 15).unwrap(), 6, 8), 255);
}

/// Item 2: a − brush stroke across the "arm" removes it on the anchor frame; undo restores it.
#[test]
fn cutout_a_minus_stroke_removes_an_arm_and_undo_restores_it() {
    let _turn = turn();
    let _m = install(Arc::new(Fix::default()));
    let (mut s, cid, lid) = setup("cutout-1520-stroke.mov");
    let r = s.execute_checked("cutout.pick", json!({"layer": lid.0, "time": 1.0, "point": [20, 8], "wait": true})).unwrap();
    let uid = r["effect"].as_u64().unwrap();
    assert_eq!(px(&mask_at(&s, cid, lid, uid, 10).unwrap(), 10, 2), 255);
    s.execute_checked("cutout.stroke", json!({"layer": lid.0, "time": 1.0, "positive": false, "radius": 2, "points": [[1, 2], [18, 2]], "wait": true}))
        .unwrap();
    let m = mask_at(&s, cid, lid, uid, 10).unwrap();
    assert_eq!((px(&m, 10, 2), px(&m, 10, 12)), (0, 255), "the arm (row 2) goes, the body stays");
    s.execute_checked("edit.undo", json!({})).unwrap();
    assert!(data(&s, cid, lid).anchors[0].strokes.is_empty());
    assert_eq!(px(&mask_at(&s, cid, lid, uid, 10).unwrap(), 10, 2), 255, "undo restores it");
}

/// A − stroke, undone, then a click on the anchor: the
/// refine starts from the logits of the prompts before the stroke, so the mask equals a click made
/// without the stroke (the undone stroke's hole doesn't come back).
#[test]
fn cutout_an_undone_stroke_doesnt_steer_the_next_click() {
    let _turn = turn();
    let _m = install(Arc::new(Fix::default()));
    let click = |s: &mut Session, lid: LayerId| {
        s.execute_checked("cutout.point", json!({"layer": lid.0, "time": 1.0, "x": 25, "y": 8, "positive": true, "wait": true})).unwrap();
    };
    // Without the stroke.
    let (mut s, cid, lid) = setup("cutout-2940-undo-a.mov");
    let uid = s.execute_checked("cutout.pick", json!({"layer": lid.0, "time": 1.0, "point": [20, 8], "wait": true})).unwrap()["effect"].as_u64().unwrap();
    click(&mut s, lid);
    let want = mask_at(&s, cid, lid, uid, 10).unwrap();
    // With a stroke, undone.
    let (mut s, cid, lid) = setup("cutout-2940-undo-b.mov");
    let uid = s.execute_checked("cutout.pick", json!({"layer": lid.0, "time": 1.0, "point": [20, 8], "wait": true})).unwrap()["effect"].as_u64().unwrap();
    s.execute_checked("cutout.stroke", json!({"layer": lid.0, "time": 1.0, "positive": false, "radius": 2, "points": [[1, 2], [18, 2]], "wait": true}))
        .unwrap();
    assert_eq!(px(&mask_at(&s, cid, lid, uid, 10).unwrap(), 10, 2), 0, "the stroke cut the arm");
    s.execute_checked("edit.undo", json!({})).unwrap();
    click(&mut s, lid);
    let got = mask_at(&s, cid, lid, uid, 10).unwrap();
    assert_eq!(px(&got, 10, 2), 255, "the undone stroke's hole isn't back");
    assert_eq!(got.matte, want.matte);
}

/// Item 8: add / update / remove, one undo step each; bad input is refused.
#[test]
fn cutout_override_add_update_remove_round_trip() {
    let _turn = turn();
    let _m = install(Arc::new(Fix::default()));
    let (mut s, cid, lid) = setup("cutout-1520-override.mov");
    s.execute_checked("cutout.pick", json!({"layer": lid.0, "time": 1.0, "point": [20, 8], "wait": true})).unwrap();
    let undo = s.history.undo.len();
    let r = s
        .execute_checked(
            "cutout.override",
            json!({"layer": lid.0, "time": 1.5, "add": {"kind": "out", "radius": 3, "points": [[5, 5], [9, 5]], "duration": {"frames": 3}, "follow": true}}),
        )
        .unwrap();
    let id = r["id"].as_u64().unwrap();
    let d = data(&s, cid, lid);
    let o = &d.overrides[0];
    assert_eq!((o.id as u64, o.object, o.frame, o.kind, o.follow, o.points.len()), (id, 1, 15, ac::OverrideKind::Out, true, 2));
    assert_eq!(o.duration, effectcraft_track::cutout::overrides::Duration::Frames(3));
    // A stroke's updates merge into one step.
    let merge = format!("cutout.{}.override.{id}", r["effect"]);
    for n in 3..6 {
        let pts: Vec<[i64; 2]> = (0..n).map(|k| [5 + k, 5]).collect();
        s.execute_checked("cutout.override", json!({"layer": lid.0, "update": {"id": id, "points": pts, "duration": "untilNextAnchor"}, "merge": merge}))
            .unwrap();
    }
    assert_eq!(s.history.undo.len(), undo + 2, "add, then one merged update");
    let d = data(&s, cid, lid);
    assert_eq!((d.overrides[0].points.len(), d.overrides[0].duration), (5, effectcraft_track::cutout::overrides::Duration::UntilNextAnchor));
    s.execute_checked("cutout.override", json!({"layer": lid.0, "remove": id})).unwrap();
    assert!(data(&s, cid, lid).overrides.is_empty());
    assert_eq!(s.history.undo.len(), undo + 3);
    s.execute_checked("edit.undo", json!({})).unwrap();
    assert_eq!(data(&s, cid, lid).overrides.len(), 1);
    for bad in [
        json!({"layer": lid.0}),
        json!({"layer": lid.0, "add": {"kind": "sideways", "radius": 3, "points": [[1, 1]]}}),
        json!({"layer": lid.0, "add": {"radius": 3, "points": []}}),
        json!({"layer": lid.0, "add": {"radius": 0, "points": [[1, 1]]}}),
        json!({"layer": lid.0, "update": {"id": 99}}),
        json!({"layer": lid.0, "remove": 99}),
        json!({"layer": lid.0, "add": {"radius": 3, "points": [[1, 1]], "duration": {"frames": 0}}}),
    ] {
        assert!(s.execute("cutout.override", bad.clone()).is_err(), "{bad}");
    }
}

/// Item 6: the span's end moved is one undo step and the propagation stops at it.
#[test]
fn cutout_set_span_is_one_undo_step_and_propagation_stops_at_it() {
    let _turn = turn();
    let _m = install(Arc::new(Fix::default()));
    let (mut s, cid, lid) = setup("cutout-1520-span.mov");
    let r = s.execute_checked("cutout.pick", json!({"layer": lid.0, "time": 1.0, "point": [20, 8], "wait": true})).unwrap();
    let uid = r["effect"].as_u64().unwrap();
    let undo = s.history.undo.len();
    s.execute_checked("cutout.setSpan", json!({"layer": lid.0, "from": 0, "to": 20})).unwrap();
    assert_eq!(s.history.undo.len(), undo + 1);
    assert_eq!(data(&s, cid, lid).span, Some([0, 20]));
    let r = s.execute_checked("cutout.propagate", json!({"layer": lid.0, "wait": true})).unwrap();
    assert_eq!(r["total"], 21, "{r}");
    assert!(mask_at(&s, cid, lid, uid, 20).is_some() && mask_at(&s, cid, lid, uid, 21).is_none());
    let st = effectcraft_engine::cutout_job::span_state(&s.project, s.footage.as_ref(), s.expr.as_deref(), cid, lid, uid, s.time_of(cid)).unwrap();
    assert_eq!((st.frames, st.span, st.anchors.clone()), ([0, 49], Some([0, 20]), vec![10]));
    assert_eq!(st.ready.iter().filter(|r| **r).count(), 21);
    // Neither end: every frame again.
    s.execute_checked("cutout.setSpan", json!({"layer": lid.0})).unwrap();
    assert_eq!(data(&s, cid, lid).span, None);
}

/// Item 5: a synthetic area jump is listed with reason "area"; next / previous stop at the ends
/// with a notice as the marker jumps do; no problems: an error.
#[test]
fn cutout_problem_frames_are_listed_and_stepped_through() {
    let _turn = turn();
    let m = Arc::new(Fix::default());
    let _m = install(m.clone());
    let (mut s, _, lid) = setup("cutout-1520-problems.mov");
    s.execute_checked("cutout.pick", json!({"layer": lid.0, "time": 1.0, "point": [20, 8], "wait": true})).unwrap();
    s.execute_checked("cutout.propagate", json!({"layer": lid.0, "wait": true})).unwrap();
    assert!(s.execute("cutout.nextProblem", json!({"layer": lid.0})).unwrap_err().to_string().contains("No problem frames"));
    // A second clip whose frames 12 and 33 jump to the whole frame.
    *m.jump.lock().unwrap() = vec![12, 33];
    let (mut s, _, lid) = setup("cutout-1520-problems-2.mov");
    s.execute_checked("cutout.pick", json!({"layer": lid.0, "time": 1.0, "point": [20, 8], "wait": true})).unwrap();
    s.execute_checked("cutout.propagate", json!({"layer": lid.0, "wait": true})).unwrap();
    let r = s.execute_checked("cutout.problems", json!({"layer": lid.0})).unwrap();
    let frames: Vec<(i64, Vec<String>)> = r["frames"]
        .as_array()
        .unwrap()
        .iter()
        .map(|f| (f["frame"].as_i64().unwrap(), f["reasons"].as_array().unwrap().iter().map(|r| r.as_str().unwrap().to_string()).collect()))
        .collect();
    assert_eq!(frames, [(12, vec!["area".to_string()]), (33, vec!["area".to_string()])], "{r}");
    assert!((r["frames"][0]["time"].as_f64().unwrap() - 1.2).abs() < 1e-6);
    let t = |s: &Session| s.time_of(cid_of(s)).seconds();
    s.execute_checked("time.set", json!({"time": 0.0})).unwrap();
    let mut seen = vec![];
    for _ in 0..3 {
        s.execute_checked("cutout.nextProblem", json!({"layer": lid.0})).unwrap();
        seen.push((t(&s) * 10.0).round() as i64);
    }
    assert_eq!(seen, [12, 33, 33], "stops at the last");
    s.drain_events();
    s.execute_checked("cutout.nextProblem", json!({"layer": lid.0})).unwrap();
    assert!(s.drain_events().iter().any(|e| matches!(e, effectcraft_engine::Event::Toast { message, .. } if message == "No next problem frame")));
    let mut seen = vec![];
    for _ in 0..2 {
        s.execute_checked("cutout.previousProblem", json!({"layer": lid.0})).unwrap();
        seen.push((t(&s) * 10.0).round() as i64);
    }
    assert_eq!(seen, [12, 12]);
}

fn cid_of(s: &Session) -> ItemId {
    s.active_comp_id().unwrap()
}

/// A correction anchor gives the same mask once everything derived is gone
/// (a restart without the disk cache, a purge, a moved source): its base travels with the anchor.
#[test]
fn cutout_a_correction_gives_the_same_mask_after_a_restart_without_the_disk_cache() {
    let _turn = turn();
    let _m = install(Arc::new(Fix::default()));
    let (mut s, cid, lid) = setup("cutout-2950-base.mov");
    let r = s.execute_checked("cutout.pick", json!({"layer": lid.0, "time": 1.0, "point": [20, 8], "wait": true})).unwrap();
    let uid = r["effect"].as_u64().unwrap();
    s.execute_checked("cutout.propagate", json!({"layer": lid.0, "wait": true})).unwrap();
    s.execute_checked("cutout.point", json!({"layer": lid.0, "time": 3.0, "x": 6, "y": 8, "positive": false, "wait": true})).unwrap();
    let first = mask_at(&s, cid, lid, uid, 30).unwrap();
    assert_eq!((px(&first, 6, 8), px(&first, 15, 8)), (0, 255), "the left part minus the click");
    // A restart: masks, logits and the base in Roto Brush's cache are all gone.
    let inp = effectcraft_engine::cutout_job::inputs(&s.project, s.footage.as_ref(), s.expr.as_deref(), cid, lid, uid, s.time_of(cid), None).unwrap();
    let keys: Vec<u64> = (inp.span[0]..=inp.span[1])
        .flat_map(|f| ac::requests(&inp.data, inp.stamp, f, inp.model))
        .map(|r| effectcraft_render::cutout_store::mask_key(&r))
        .collect();
    effectcraft_render::cutout_store::forget_masks(keys);
    for f in [10, 30] {
        effectcraft_render::cutout_model::forget_logits(inp.stamp, 1, f, inp.model);
        effectcraft_render::cutout_model::forget_base(inp.stamp, 1, f, inp.model);
    }
    s.execute_checked("cutout.propagate", json!({"layer": lid.0, "wait": true})).unwrap();
    assert_eq!(mask_at(&s, cid, lid, uid, 30).unwrap().matte, first.matte, "the same mask as the first run");
    // A pick starts the frame over: no base left.
    s.execute_checked("cutout.pick", json!({"layer": lid.0, "time": 3.0, "point": [20, 8], "object": 1, "wait": true})).unwrap();
    assert!(data(&s, cid, lid).anchors.iter().find(|a| a.frame == 30).unwrap().base.is_none());
}

/// Hollistic: an anchor refined with a stroke and a click decodes to the same mask once its
/// cached logits are gone (a purge, an emptied cache folder, a restart): the refine's mask prompt
/// (the earlier prompts' logits) is kept in the anchor. Before, the decode started from no mask
/// prompt then and gave another mask (backdrop strips on two studio portraits).
#[test]
fn cutout_a_refined_anchor_gives_the_same_mask_after_its_cached_logits_are_gone() {
    let _turn = turn();
    let _m = install(Arc::new(Fix::default()));
    let (mut s, cid, lid) = setup("cutout-refine-kept.mov");
    let uid = s.execute_checked("cutout.pick", json!({"layer": lid.0, "time": 1.0, "point": [20, 8], "wait": true})).unwrap()["effect"].as_u64().unwrap();
    assert!(data(&s, cid, lid).anchors[0].base.is_none(), "a pick has no mask prompt");
    // A + stroke right of the picked part: the refine keeps the left part (the pick's logits).
    s.execute_checked("cutout.stroke", json!({"layer": lid.0, "time": 1.0, "positive": true, "radius": 2, "points": [[26, 8], [28, 8]], "wait": true}))
        .unwrap();
    assert!(data(&s, cid, lid).anchors[0].base.is_some(), "the refine's mask prompt is in the anchor");
    s.execute_checked("cutout.point", json!({"layer": lid.0, "time": 1.0, "x": 6, "y": 8, "positive": false, "wait": true})).unwrap();
    let first = mask_at(&s, cid, lid, uid, 10).unwrap();
    assert_eq!((px(&first, 10, 2), px(&first, 27, 8), px(&first, 6, 8)), (255, 255, 0), "the left part, the stroke, minus the click");
    // Everything derived is gone: the masks, the logits (RAM and disk) and Roto Brush's bases.
    let inp = effectcraft_engine::cutout_job::inputs(&s.project, s.footage.as_ref(), s.expr.as_deref(), cid, lid, uid, s.time_of(cid), None).unwrap();
    let keys: Vec<u64> = (inp.span[0]..=inp.span[1])
        .flat_map(|f| ac::requests(&inp.data, inp.stamp, f, inp.model))
        .map(|r| effectcraft_render::cutout_store::mask_key(&r))
        .collect();
    effectcraft_render::cutout_store::forget_masks(keys);
    effectcraft_render::cutout_model::forget_logits(inp.stamp, 1, 10, inp.model);
    effectcraft_render::cutout_model::forget_base(inp.stamp, 1, 10, inp.model);
    s.execute_checked("cutout.propagate", json!({"layer": lid.0, "wait": true})).unwrap();
    assert_eq!(mask_at(&s, cid, lid, uid, 10).unwrap().matte, first.matte, "the same mask as the viewer showed");
}

/// A second-level store that counts its mask reads.
#[derive(Default)]
struct CountingSegs {
    map: Mutex<std::collections::HashMap<u64, effectcraft_effects::roto::FrameSeg>>,
    gets: std::sync::atomic::AtomicUsize,
}

impl effectcraft_effects::roto::SegStore for CountingSegs {
    fn get_seg(&self, key: u64, _: f64) -> Option<effectcraft_effects::roto::FrameSeg> {
        self.gets.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        self.map.lock().unwrap().get(&key).cloned()
    }
    fn put_seg(&self, key: u64, _: f64, seg: &effectcraft_effects::roto::FrameSeg) {
        self.map.lock().unwrap().insert(key, seg.clone());
    }
    fn has_seg(&self, key: u64, _: f64) -> bool {
        self.map.lock().unwrap().contains_key(&key)
    }
}

/// The span bar's recompute over masks on disk and out of memory (a clip
/// longer than the memory cache holds) reads none of them, and says the same.
#[test]
fn cutout_the_span_bar_recomputes_without_reading_a_mask() {
    let _turn = turn();
    let _depth = effectcraft_engine::test_support::depth_turn(); // the depth tests set the store too
    let _m = install(Arc::new(Fix::default()));
    let segs = Arc::new(CountingSegs::default());
    let store: Arc<dyn effectcraft_effects::roto::SegStore> = segs.clone();
    effectcraft_effects::roto::set_seg_store(Some(Arc::downgrade(&store)));
    let (mut s, cid, lid) = setup("cutout-2956-span.mov");
    let r = s.execute_checked("cutout.pick", json!({"layer": lid.0, "time": 1.0, "point": [20, 8], "wait": true})).unwrap();
    let uid = r["effect"].as_u64().unwrap();
    s.execute_checked("cutout.setSpan", json!({"layer": lid.0, "from": 0, "to": 20})).unwrap();
    s.execute_checked("cutout.propagate", json!({"layer": lid.0, "wait": true})).unwrap();
    let state =
        |s: &Session| effectcraft_engine::cutout_job::span_state(&s.project, s.footage.as_ref(), s.expr.as_deref(), cid, lid, uid, s.time_of(cid)).unwrap();
    let first = state(&s);
    let inp = effectcraft_engine::cutout_job::inputs(&s.project, s.footage.as_ref(), s.expr.as_deref(), cid, lid, uid, s.time_of(cid), None).unwrap();
    let reqs: Vec<ac::CutoutReq> = (0..=20).flat_map(|f| ac::requests(&inp.data, inp.stamp, f, inp.model)).collect();
    effectcraft_effects::roto::forget(
        reqs.iter().flat_map(|r| [effectcraft_render::cutout_store::mask_key(r), effectcraft_render::cutout_store::fallback_key(r)]),
    );
    let before = segs.gets.load(std::sync::atomic::Ordering::SeqCst);
    let again = state(&s);
    let reads = segs.gets.load(std::sync::atomic::Ordering::SeqCst) - before;
    effectcraft_effects::roto::set_seg_store(None);
    assert_eq!(first.ready.iter().filter(|r| **r).count(), 21);
    assert_eq!(again, first);
    assert_eq!(reads, 0, "no mask read");
}

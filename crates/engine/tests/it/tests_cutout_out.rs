//! Remove Background's outputs (commands/cutout_out.rs, effect_frame.rs, Auto-trace's
//! `input`, the Layer ▸ Remove Background rows). Masks are put in the store directly (no model); the
//! store and the model slot are process-wide, so every test takes `tests_cutout`'s turn.

use std::sync::Arc;

use effectcraft_color::Label;
use effectcraft_effects::autocutout::{self as ac, frozen};
use effectcraft_keyframe::Value as KV;
use effectcraft_project::render_queue::OutputFormat;
use effectcraft_project::{Footage, FootageKind, GroupKind, ItemId, ItemKind, LayerId, LayerSource, MaskMode, build};
use effectcraft_raster::Image;
use effectcraft_render::{RenderOpts, Renderer};
use effectcraft_time::{FrameRate, Tick};
use serde_json::json;

use effectcraft_engine::{ExportJob, ExportResult, Exporter, Session};

use crate::tests_cutout::{Grey, turn};

const FPS: i64 = 10;

/// A `w × h` comp at 10 fps, `secs` long, with a solid ("Plate") under a clip of that size
/// (selected) whose file is `path` (each test its own: masks are keyed by the source).
fn setup(path: &str, w: u32, h: u32, secs: f64) -> (Session, ItemId, LayerId) {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Cutout", "width": w, "height": h, "frameRate": FPS, "duration": secs})).unwrap();
    s.execute("layer.newSolid", json!({"name": "Plate", "color": "#ff0000", "width": w, "height": h})).unwrap();
    let cid = s.active_comp_id().unwrap();
    let lid = s
        .edit("clip", None, |p, _| {
            let footage = Footage {
                path: path.into(),
                kind: FootageKind::Video,
                width: w,
                height: h,
                frame_rate: FrameRate::new(FPS, 1),
                duration: Tick::from_seconds_f64(secs),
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
    s.footage = Arc::new(Grey);
    s.execute("layer.select", json!({"layers": [lid.0]})).unwrap();
    (s, cid, lid)
}

/// Pick at comp time 0 (anchor on source frame 0; no model, so no mask is made): the effect uid.
fn pick(s: &mut Session, lid: LayerId) -> u64 {
    let r = s.execute_checked("cutout.pick", json!({"layer": lid.0, "time": 0.0, "point": [4, 4]})).unwrap();
    r["effect"].as_u64().unwrap()
}

/// Put `mask(frame)` as every visible object's mask on every source frame the layer shows.
fn fill(s: &Session, cid: ItemId, lid: LayerId, uid: u64, mask: impl Fn(i64) -> ac::Mask) {
    let inp = effectcraft_engine::cutout_job::inputs(&s.project, s.footage.as_ref(), s.expr.as_deref(), cid, lid, uid, s.time_of(cid), None).unwrap();
    for f in inp.span[0]..=inp.span[1] {
        for r in ac::requests(&inp.data, inp.stamp, f, inp.model) {
            effectcraft_render::cutout_store::put_mask(&r, mask(f)).unwrap();
        }
    }
}

/// A `w × h` mask with `inside(x, y)` at 255.
fn mask(w: usize, h: usize, inside: impl Fn(usize, usize) -> bool) -> ac::Mask {
    ac::Mask { w, h, matte: (0..w * h).map(|i| if inside(i % w, i / w) { 255 } else { 0 }).collect(), ..Default::default() }
}

/// The layer at comp time `t` through its first `upto` effects (alpha plane, layer pixels).
fn through(s: &Session, cid: ItemId, lid: LayerId, t: f64, upto: usize) -> Image {
    let comp = s.project.comp(cid).unwrap();
    let layer = comp.layer(lid).unwrap();
    let r = Renderer::new(&s.project, s.footage.as_ref(), RenderOpts::default());
    let (img, shift) = effectcraft_engine::effect_frame::effect_frame(&r, &s.project, cid, comp, layer, Tick::from_seconds_f64(t), upto, None).unwrap();
    assert_eq!(shift, [0.0, 0.0], "a footage layer's frame sits at its origin");
    (*img).clone()
}

/// Set the Remove Background's parameter `id` (one undo step).
fn set(s: &mut Session, cid: ItemId, lid: LayerId, uid: u64, id: &str, v: KV) {
    s.edit("set", None, |p, _| {
        let g = p.comp_mut(cid).unwrap().layer_mut(lid).unwrap().props.find_group_mut(uid).unwrap();
        g.get_mut(id).unwrap().value = v;
        Ok(())
    })
    .unwrap();
}

fn a(img: &Image, x: u32, y: u32) -> f32 {
    img.data[(y * img.width + x) as usize][3]
}

/// Item 1: `cutout.useMasks` sets the slots and the masks' mode to None in one undo step, and a
/// mode-None mask reaches the effect (`EffectEnv.masks`) without cutting the layer first.
#[test]
fn cutout_use_masks_reads_mode_none_masks_after_the_model() {
    let _turn = turn();
    let (mut s, cid, lid) = setup("cutout-1540-masks.mov", 32, 16, 1.0);
    let uid = pick(&mut s, lid);
    fill(&s, cid, lid, uid, |_| mask(32, 16, |_, _| true));
    s.edit("mask", None, |p, _| {
        let mut next = p.next_id;
        let path = effectcraft_keyframe::ShapePath {
            vertices: vec![[16.0, 0.0], [32.0, 0.0], [32.0, 16.0], [16.0, 16.0]],
            in_tangents: vec![[0.0; 2]; 4],
            out_tangents: vec![[0.0; 2]; 4],
            closed: true,
            ..Default::default()
        };
        let g = build::mask(&mut build::Ids(&mut next), "Right", path, MaskMode::Add, [255, 0, 0]);
        p.comp_mut(cid).unwrap().layer_mut(lid).unwrap().props.sub_mut("masks").unwrap().children.push(g.into());
        p.next_id = next;
        Ok(())
    })
    .unwrap();
    let steps = s.history.undo.len();
    let r = s.execute_checked("cutout.useMasks", json!({"layer": lid.0, "exclude": [1]})).unwrap();
    assert_eq!(r["exclude"], json!([1]));
    assert_eq!(s.history.undo.len(), steps + 1, "one undo step");
    let l = s.project.comp(cid).unwrap().layer(lid).unwrap();
    let m = l.masks().unwrap().groups().next().unwrap();
    assert!(matches!(m.kind, GroupKind::Mask { mode: MaskMode::None, .. }), "the mask's mode is None");
    let g = l.props.find_group(uid).unwrap();
    assert!(matches!(g.sub("exclude").and_then(|x| x.get("mask1")).map(|p| &p.value), Some(KV::Scalar(v)) if *v == 1.0));
    // The full mask less the (mode None) right half: the left half stays, so the mask didn't cut
    // the layer before the effect, and the effect saw it.
    let img = through(&s, cid, lid, 0.0, 1);
    assert!(a(&img, 4, 8) > 0.99, "left: the model's mask");
    assert!(a(&img, 28, 8) < 0.01, "right: excluded");
    // Undo restores the mode and the slot.
    s.execute("edit.undo", json!({})).unwrap();
    let l = s.project.comp(cid).unwrap().layer(lid).unwrap();
    assert!(matches!(l.masks().unwrap().groups().next().unwrap().kind, GroupKind::Mask { mode: MaskMode::Add, .. }));
    assert!(s.execute("cutout.useMasks", json!({"layer": lid.0, "include": [3]})).is_err(), "no mask 3");
}

/// Item 2: with Replace Alpha the layer is a track matte for the layer below.
#[test]
fn cutout_replace_alpha_works_as_a_track_matte() {
    let _turn = turn();
    let (mut s, cid, lid) = setup("cutout-1540-matte.mov", 32, 16, 1.0);
    let uid = pick(&mut s, lid);
    fill(&s, cid, lid, uid, |_| mask(32, 16, |x, _| x < 16));
    let plate = s.project.comp(cid).unwrap().layers.iter().find(|l| l.name == "Plate").unwrap().id;
    s.execute_checked("layer.setTrackMatte", json!({"layer": plate.0, "matte": lid.0, "kind": "alpha"})).unwrap();
    let img = Renderer::new(&s.project, s.footage.as_ref(), RenderOpts::default()).comp_frame(cid, Tick::ZERO);
    let px = |x: u32| img.data[(8 * img.width + x) as usize];
    assert!(px(4)[0] > 0.9 && px(4)[3] > 0.99, "the plate shows inside the cutout: {:?}", px(4));
    assert!(px(28)[3] < 0.01, "and nowhere else: {:?}", px(28));
}

/// Item 3: Cut Out to New Layer: the copy directly above with the cutout (Replace Alpha), the
/// original without it, one undo step, and the copy uses the same masks (nothing to propagate).
#[test]
fn cutout_to_layer_puts_the_cutout_above_the_full_shot() {
    let _turn = turn();
    let (mut s, cid, lid) = setup("cutout-1540-layer.mov", 32, 16, 1.0);
    let uid = pick(&mut s, lid);
    fill(&s, cid, lid, uid, |_| mask(32, 16, |x, _| x < 16));
    set(&mut s, cid, lid, uid, "output", KV::Enum(1)); // Show Matte on the original
    let before = {
        let mut p = (*s.project).clone();
        let g = p.comp_mut(cid).unwrap().layer_mut(lid).unwrap().props.find_group_mut(uid).unwrap();
        g.get_mut("output").unwrap().value = KV::Enum(0);
        let comp = p.comp(cid).unwrap();
        let r = Renderer::new(&p, s.footage.as_ref(), RenderOpts::default());
        effectcraft_engine::effect_frame::effect_frame(&r, &p, cid, comp, comp.layer(lid).unwrap(), Tick::ZERO, 1, None).unwrap().0
    };
    let steps = s.history.undo.len();
    let r = s.execute_checked("cutout.toLayer", json!({"layer": lid.0})).unwrap();
    assert_eq!(s.history.undo.len(), steps + 1, "one undo step");
    let copy = LayerId(r["layer"].as_u64().unwrap());
    let cuid = r["effect"].as_u64().unwrap();
    let comp = s.project.comp(cid).unwrap();
    let names: Vec<&str> = comp.layers.iter().map(|l| l.name.as_str()).collect();
    assert_eq!(names, ["Clip Cutout", "Clip", "Plate"], "the copy directly above");
    let orig = comp.layer(lid).unwrap();
    assert!(orig.effects().unwrap().groups().all(|g| g.match_id != ac::ID), "the original has no cutout");
    let g = comp.layer(copy).unwrap().props.find_group(cuid).unwrap();
    assert_eq!(g.get("output").map(|p| &p.value), Some(&KV::Enum(0)), "Replace Alpha on the copy");
    // The copy's masks are the original's entries: every frame is ready without a run.
    let inp = effectcraft_engine::cutout_job::inputs(&s.project, s.footage.as_ref(), None, cid, copy, cuid, Tick::ZERO, None).unwrap();
    let (total, ready) = effectcraft_render::cutout_prop::counts(&inp.data, inp.span, inp.stamp, inp.model, false);
    assert_eq!(ready, total, "no propagation to re-run");
    let after = through(&s, cid, copy, 0.0, 1);
    assert_eq!(after.data, before.data, "the copy's alpha is the cutout");
    let full = through(&s, cid, lid, 0.0, 1);
    assert!(a(&full, 28, 8) > 0.99, "the original shows the full shot");
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(s.project.comp(cid).unwrap().layers.len(), 2);
}

/// Item 4: `layer.autoTrace {input: {effect}}` traces the effect's matte; without `input` (or
/// with "source") it traces the source as before.
#[test]
fn cutout_auto_trace_reads_the_effect_output() {
    let _turn = turn();
    let (mut s, cid, lid) = setup("cutout-1540-trace.mov", 32, 16, 1.0);
    let uid = pick(&mut s, lid);
    fill(&s, cid, lid, uid, |_| mask(32, 16, |x, _| x < 16));
    let bounds = |s: &Session| -> (f64, f64) {
        let l = s.project.comp(cid).unwrap().layer(lid).unwrap();
        let m = l.masks().unwrap().groups().last().unwrap();
        let Some(KV::Path(p)) = m.get("path").map(|p| p.value.clone()) else { panic!("no path") };
        let xs: Vec<f64> = p.vertices.iter().map(|v| v[0]).collect();
        (xs.iter().cloned().fold(f64::MAX, f64::min), xs.iter().cloned().fold(f64::MIN, f64::max))
    };
    s.execute_checked("layer.autoTrace", json!({"layer": lid.0, "input": {"effect": uid}})).unwrap();
    let (x0, x1) = bounds(&s);
    assert!(x0 < 2.0 && (14.0..18.0).contains(&x1), "follows the matte: {x0}..{x1}");
    s.execute("edit.undo", json!({})).unwrap();
    let r1 = s.execute_checked("layer.autoTrace", json!({"layer": lid.0})).unwrap();
    let plain = serde_json::to_string(s.project.comp(cid).unwrap().layer(lid).unwrap().masks().unwrap()).unwrap();
    let (_, x1) = bounds(&s);
    assert!(x1 > 30.0, "the source: the whole frame ({x1})");
    s.execute("edit.undo", json!({})).unwrap();
    let r2 = s.execute_checked("layer.autoTrace", json!({"layer": lid.0, "input": "source"})).unwrap();
    let source = serde_json::to_string(s.project.comp(cid).unwrap().layer(lid).unwrap().masks().unwrap()).unwrap();
    assert_eq!((r1, plain), (r2, source), "`input: source` is the default");
    assert!(s.execute("layer.autoTrace", json!({"layer": lid.0, "input": {"effect": 999_999}})).is_err());
}

/// Item 5: a moving disc's cutout becomes one mask whose area matches the disc within 2 % on
/// every frame; the Remove Background is turned off, in one undo step.
#[test]
fn cutout_to_masks_traces_a_moving_disc() {
    let _turn = turn();
    let (w, h, r) = (96usize, 48usize, 14.0f64);
    let (mut s, cid, lid) = setup("cutout-1540-disc.mov", w as u32, h as u32, 1.0);
    let uid = pick(&mut s, lid);
    let centre = |f: i64| (24.0 + 5.0 * f as f64, 24.0);
    let inside = move |f: i64, x: usize, y: usize| {
        let (cx, cy) = centre(f);
        (x as f64 + 0.5 - cx).hypot(y as f64 + 0.5 - cy) <= r
    };
    fill(&s, cid, lid, uid, |f| mask(w, h, |x, y| inside(f, x, y)));
    let steps = s.history.undo.len();
    let out = s.execute_checked("cutout.toMasks", json!({"layer": lid.0, "wait": true})).unwrap();
    assert_eq!((out["masks"].as_u64(), out["frames"].as_u64()), (Some(1), Some(10)), "{out}");
    assert_eq!(s.history.undo.len(), steps + 1, "one undo step");
    let l = s.project.comp(cid).unwrap().layer(lid).unwrap();
    assert_eq!(l.masks().unwrap().groups().count(), 1, "one mask per object");
    assert!(!l.props.find_group(uid).unwrap().enabled, "Remove Background is off");
    // The layer (the mask cuts it now) against the disc, frame by frame.
    for f in 0..10 {
        let img = through(&s, cid, lid, f as f64 / FPS as f64, 0);
        let area: f64 = img.data.iter().map(|p| f64::from(p[3])).sum();
        let disc = (0..w * h).filter(|i| inside(f, i % w, i / w)).count() as f64;
        assert!((area - disc).abs() <= 0.02 * disc, "frame {f}: mask area {area}, disc {disc}");
    }
    s.execute("edit.undo", json!({})).unwrap();
    let l = s.project.comp(cid).unwrap().layer(lid).unwrap();
    assert!(l.masks().is_none_or(|m| m.groups().count() == 0) && l.props.find_group(uid).unwrap().enabled);
}

fn project_dir(name: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("ec-1540-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Item 6: Freeze refuses an unsaved project and a frame still without its mask (keeping
/// nothing); a frozen render equals the live one at freeze time (8-bit equal, within
/// 1/65535), ignores prompt edits until Unfreeze, needs no model in an export's pre-stage, and a
/// deleted sidecar frame renders live with a warning.
#[test]
fn cutout_freeze_renders_the_sidecar_until_unfreeze() {
    let _turn = turn();
    let (mut s, cid, lid) = setup("cutout-1540-freeze.mov", 32, 16, 1.0);
    let uid = pick(&mut s, lid);
    let err = s.execute("cutout.freeze", json!({"layer": lid.0, "wait": true})).unwrap_err().to_string();
    assert!(err.contains("Save the project first"), "{err}");
    let dir = project_dir("freeze");
    s.path = Some(dir.join("shot.ecp").to_string_lossy().to_string());
    // No masks yet: refused, nothing kept.
    let err = s.execute("cutout.freeze", json!({"layer": lid.0, "wait": true})).unwrap_err().to_string();
    assert!(err.contains("nothing was frozen"), "{err}");
    assert!(!dir.join("Cutout").join("Clip_Cutout_1").exists(), "the folder is gone");
    fill(&s, cid, lid, uid, |f| mask(32, 16, move |x, _| x < 10 + f as usize));
    set(&mut s, cid, lid, uid, "feather", KV::Scalar(2.0)); // soft edges
    let live: Vec<Image> = (0..10).map(|f| through(&s, cid, lid, f as f64 / 10.0, 1)).collect();
    let steps = s.history.undo.len();
    let r = s.execute_checked("cutout.freeze", json!({"layer": lid.0, "wait": true})).unwrap();
    assert_eq!(s.history.undo.len(), steps + 1, "one undo step");
    assert_eq!(r["frames"], 10);
    let folder = dir.join("Cutout").join("Clip_Cutout_1");
    assert!(folder.join(frozen::INDEX).exists() && folder.join(frozen::file_name(3)).exists(), "{r}");
    let mut frozen_frames = vec![];
    for (f, lv) in live.iter().enumerate() {
        let fz = through(&s, cid, lid, f as f64 / 10.0, 1);
        assert_eq!(ac::last_status(uid as u32), Some(ac::Status::Frozen), "frame {f} came from the sidecar");
        let a8 = |i: &Image| i.data.iter().map(|p| (p[3] * 255.0).round() as u8).collect::<Vec<_>>();
        assert_eq!(a8(&fz), a8(lv), "frame {f}: 8-bit equal");
        let worst = fz.data.iter().zip(&lv.data).flat_map(|(a, b)| (0..4).map(move |c| (a[c] - b[c]).abs())).fold(0.0f32, f32::max);
        assert!(worst <= 1.0 / 65535.0 + 1e-6, "frame {f}: {worst}");
        frozen_frames.push(fz);
    }
    // A prompt edit changes nothing while frozen…
    s.execute_checked("cutout.point", json!({"layer": lid.0, "time": 0.3, "x": 30, "y": 8, "positive": false})).unwrap();
    let after = through(&s, cid, lid, 0.3, 1);
    assert_eq!(after.data, frozen_frames[3].data, "frozen: the edit shows nothing");
    // …the export's pre-stage has nothing to propagate (no model is installed)…
    let comps = [cid];
    let n = effectcraft_engine::cutout_job::prepare(&s.project, s.footage.as_ref(), None, &comps, &mut |_| {}, &|| false);
    assert_eq!(n, Ok(0), "frozen: no pre-stage");
    // …until Unfreeze (the files stay).
    s.execute_checked("cutout.unfreeze", json!({"layer": lid.0})).unwrap();
    assert!(folder.join(frozen::INDEX).exists(), "the files stay");
    let unfrozen = through(&s, cid, lid, 0.3, 1);
    assert_ne!(unfrozen.data, live[3].data, "live again: the edit counts");
    // Redo the freeze state (undo the unfreeze), then delete a frame: live, with the warning.
    s.execute("edit.undo", json!({})).unwrap();
    std::fs::remove_file(folder.join(frozen::file_name(5))).unwrap();
    frozen::forget(&folder.to_string_lossy());
    let _ = through(&s, cid, lid, 0.5, 1);
    assert_eq!(ac::last_status(uid as u32), Some(ac::Status::FrozenLive), "a missing frame renders live");
    let st = s.execute_checked("cutout.status", json!({"layer": lid.0})).unwrap();
    assert_eq!(st["frozen"]["intact"], true, "the index itself is fine");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Item 7: AI ▸ Cut Out holds the rows, disabled without
/// a Remove Background on the selected layer (Unfreeze also needs a frozen one).
#[test]
fn cutout_the_layer_menu_has_the_auto_cutout_rows() {
    let _turn = turn();
    let rows: Vec<String> = effectcraft_engine::menus::entries()
        .into_iter()
        .filter(|(path, e)| path == &["AI".to_string(), "Cut Out".to_string()] && e.command.starts_with("cutout."))
        .map(|(_, e)| format!("{} | {}", e.label, e.command))
        .collect();
    assert_eq!(
        rows,
        [
            "Fix This Frame and Re-track | cutout.fixFrame",
            "Cut Out to New Layer | cutout.toLayer",
            "Convert to Masks | cutout.toMasks",
            "Freeze | cutout.freeze",
            "Unfreeze | cutout.unfreeze",
            "Previous Problem Frame | cutout.previousProblem",
            "Next Problem Frame | cutout.nextProblem",
        ]
    );
    let ids = ["cutout.toLayer", "cutout.toMasks", "cutout.freeze", "cutout.previousProblem", "cutout.nextProblem", "cutout.useMasks", "cutout.fixFrame"];
    let (mut s, _, lid) = setup("cutout-1540-menu.mov", 32, 16, 1.0);
    for id in ids.iter().chain(&["cutout.unfreeze"]) {
        assert!(!s.is_enabled(id), "{id} without Remove Background");
    }
    pick(&mut s, lid);
    for id in ids {
        assert!(s.is_enabled(id), "{id} with one");
    }
    assert!(!s.is_enabled("cutout.unfreeze"), "not frozen");
    for id in ids.iter().chain(&["cutout.unfreeze"]) {
        let c = effectcraft_engine::commands::find(id).unwrap();
        assert!(c.alt_shortcuts.is_empty() && c.shortcut.is_none(), "{id} has no default key");
    }
}

/// Grey frames, held on every thread but the test's while the gate is shut
/// (a long shot's Freeze, still running).
struct Gated {
    open: Arc<std::sync::atomic::AtomicBool>,
    test: std::thread::ThreadId,
}

impl effectcraft_render::FootageSource for Gated {
    fn frame(&self, item: ItemId, ft: &Footage, t: Tick) -> Option<Arc<Image>> {
        while std::thread::current().id() != self.test && !self.open.load(std::sync::atomic::Ordering::SeqCst) {
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        effectcraft_render::FootageSource::frame(&Grey, item, ft, t)
    }
}

/// Freeze and Convert to Masks run as background jobs: the command answers
/// at once (the app stays responsive), Window ▸ Progress lists the job, and a cancelled Freeze
/// keeps nothing (no Frozen parameter, its folder removed); without a cancel the job's apply
/// freezes in one undo step.
#[test]
fn cutout_freeze_and_convert_to_masks_run_in_the_background() {
    let _turn = turn();
    let (mut s, cid, lid) = setup("cutout-1540-background.mov", 32, 16, 1.0);
    let uid = pick(&mut s, lid);
    fill(&s, cid, lid, uid, |f| mask(32, 16, move |x, _| x < 10 + f as usize));
    let dir = project_dir("background");
    s.path = Some(dir.join("shot.ecp").to_string_lossy().to_string());
    let open = Arc::new(std::sync::atomic::AtomicBool::new(false));
    s.footage = Arc::new(Gated { open: open.clone(), test: std::thread::current().id() });
    let is_frozen = |s: &mut Session| !s.execute_checked("cutout.status", json!({"layer": lid.0})).unwrap()["frozen"].is_null();
    // Started, not finished: the frames are held.
    let r = s.execute_checked("cutout.freeze", json!({"layer": lid.0})).unwrap();
    assert_eq!(r["started"], true, "{r}");
    let job = r["job"].as_str().unwrap().to_string();
    assert!(s.jobs().iter().any(|j| j.id == job), "Window ▸ Progress lists the Freeze");
    assert!(!is_frozen(&mut s), "nothing frozen while it runs");
    let folder = dir.join("Cutout").join("Clip_Cutout_1");
    assert!(folder.exists(), "the folder is taken at the start");
    // Cancelled: nothing kept.
    assert!(s.cancel_job(&job));
    open.store(true, std::sync::atomic::Ordering::SeqCst);
    s.wait_jobs();
    assert!(!is_frozen(&mut s), "a cancelled Freeze freezes nothing");
    assert!(!folder.exists(), "a cancelled Freeze removes its folder");
    assert_eq!(s.job_log.last().map(|j| j.status.as_str()), Some("cancelled"));
    // Not cancelled: the apply freezes, one undo step.
    let steps = s.history.undo.len();
    let r = s.execute_checked("cutout.freeze", json!({"layer": lid.0})).unwrap();
    assert_eq!(r["started"], true, "{r}");
    s.wait_jobs();
    assert!(is_frozen(&mut s) && s.history.undo.len() == steps + 1, "{:?}", s.job_log.last());
    // Convert to Masks too.
    let r = s.execute_checked("cutout.toMasks", json!({"layer": lid.0})).unwrap();
    assert_eq!(r["started"], true, "{r}");
    s.wait_jobs();
    let l = s.project.comp(cid).unwrap().layer(lid).unwrap();
    assert_eq!(l.masks().map_or(0, |m| m.groups().count()), 1, "{:?}", s.job_log.last());
    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------- Refine Edges

/// A stand-in matting model: the unknown band at 100 / 255 (or a failure).
struct Matte {
    refines: std::sync::atomic::AtomicUsize,
    /// `matte_release` calls (a pass ended: the network goes).
    released: std::sync::atomic::AtomicUsize,
    fail: bool,
}

impl effectcraft_render::cutout_model::CutoutModel for Matte {
    fn embed(&self, _: &str, _: &Image, _: u64, _: bool) -> Result<effectcraft_render::cutout_store::Embedding, String> {
        Err("no SAM here".into())
    }
    fn decode(
        &self,
        _: &str,
        _: &effectcraft_render::cutout_store::Embedding,
        _: u64,
        _: (u32, u32),
        _: &effectcraft_render::cutout_model::Decode,
        _: bool,
    ) -> Result<effectcraft_render::cutout_model::Decoded, String> {
        Err("no SAM here".into())
    }
    fn matte_refine(&self, model: &str, _: &Image, trimap: &[u8]) -> Result<Vec<u8>, String> {
        if self.fail {
            return Err(format!("the matting model {model} isn't installed"));
        }
        self.refines.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Ok(trimap.iter().map(|t| if *t == 128 { 100 } else { *t }).collect())
    }
    fn matte_installed(&self, _: &str) -> bool {
        true
    }
    fn matte_release(&self, _: &str) {
        self.released.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }
}

struct NoModel;

impl Drop for NoModel {
    fn drop(&mut self) {
        effectcraft_render::cutout_model::set_model(None);
    }
}

/// The layer as the viewer draws it (a viewer's AI ticket: no AI work runs in the render).
fn viewed(s: &Session, cid: ItemId, lid: LayerId, t: f64) -> Image {
    use effectcraft_render::ai;
    ai::with_ticket(ai::Ticket::new(ai::RANK_VIEWER), || through(s, cid, lid, t, 1))
}

/// Item 5: Edge Mode Soft shows the Hard edge ("Refining edges…") until `cutout.refineEdges`, a
/// background job (Window ▸ Progress, no undo step), makes every frame's soft alpha; the viewer
/// then draws it. A matting model that fails fails the job naming the step and keeps nothing.
#[test]
fn cutout_refine_edges_makes_the_soft_alphas_in_the_background() {
    let _turn = turn();
    let _none = NoModel;
    let m = Arc::new(Matte { refines: Default::default(), released: Default::default(), fail: false });
    effectcraft_render::cutout_model::set_model(Some(m.clone()));
    let (mut s, cid, lid) = setup("cutout-1550-refine.mov", 32, 16, 1.0);
    let uid = pick(&mut s, lid);
    fill(&s, cid, lid, uid, |_| mask(32, 16, |x, _| x < 16));
    set(&mut s, cid, lid, uid, "edgeMode", KV::Enum(2));
    let before = viewed(&s, cid, lid, 0.3);
    assert_eq!(ac::last_status(uid as u32), Some(ac::Status::RefiningEdges));
    assert!(before.data.iter().all(|p| p[3] < 0.01 || p[3] > 0.99), "the Hard edge meanwhile");
    let steps = s.history.undo.len();
    let r = s.execute_checked("cutout.refineEdges", json!({"layer": lid.0})).unwrap();
    assert_eq!(r["started"], true, "{r}");
    assert!(s.jobs().iter().any(|j| j.id == r["job"].as_str().unwrap()), "Window ▸ Progress lists it");
    s.wait_jobs();
    let last = s.job_log.last().unwrap();
    assert_eq!(last.status, "done", "{}", last.message);
    assert_eq!(m.refines.load(std::sync::atomic::Ordering::SeqCst), 10, "one per source frame");
    assert_eq!(s.history.undo.len(), steps, "no undo step");
    let after = viewed(&s, cid, lid, 0.3);
    assert!(after.data.iter().any(|p| (p[3] - 100.0 / 255.0).abs() < 0.02), "the soft alpha is drawn");
    assert_eq!(ac::last_status(uid as u32), Some(ac::Status::Ready));
    // A failing model: the job fails naming the step and keeps nothing.
    effectcraft_render::cutout_model::set_model(Some(Arc::new(Matte { refines: Default::default(), released: Default::default(), fail: true })));
    let (mut s2, cid2, lid2) = setup("cutout-1550-refine-fails.mov", 32, 16, 1.0);
    let uid2 = pick(&mut s2, lid2);
    fill(&s2, cid2, lid2, uid2, |_| mask(32, 16, |x, _| x < 16));
    set(&mut s2, cid2, lid2, uid2, "edgeMode", KV::Enum(2));
    let r = s2.execute_checked("cutout.refineEdges", json!({"layer": lid2.0, "wait": true}));
    s2.wait_jobs();
    let why = match r {
        Err(e) => e.to_string(),
        Ok(_) => s2.job_log.last().map(|j| format!("{}: {}", j.status, j.message)).unwrap_or_default(),
    };
    assert!(why.contains("refining the edges") && why.contains("matting model") && !why.starts_with("done"), "{why}");
    let again = viewed(&s2, cid2, lid2, 0.3);
    assert!(again.data.iter().all(|p| p[3] < 0.01 || p[3] > 0.99), "nothing soft kept");
}

/// An intact frozen instance skips the pre-stage only while the layer shows
/// frozen frames alone: lengthened after Freeze, its new frames need the propagation.
#[test]
fn cutout_a_layer_lengthened_after_freeze_goes_through_the_pre_stage() {
    let _turn = turn();
    let (mut s, cid, lid) = setup("cutout-2950-long.mov", 32, 16, 2.0);
    let out = |s: &mut Session, secs: f64| {
        s.edit("out", None, |p, _| {
            p.comp_mut(cid).unwrap().layer_mut(lid).unwrap().out_point = Tick::from_seconds_f64(secs);
            Ok(())
        })
        .unwrap();
    };
    out(&mut s, 1.0);
    let uid = pick(&mut s, lid);
    s.path = Some(project_dir("freeze-long").join("shot.ecp").to_string_lossy().to_string());
    fill(&s, cid, lid, uid, |_| mask(32, 16, |x, _| x < 10));
    s.execute_checked("cutout.freeze", json!({"layer": lid.0, "wait": true})).unwrap();
    let prepare = |s: &Session| effectcraft_engine::cutout_job::prepare(&s.project, s.footage.as_ref(), None, &[cid], &mut |_| {}, &|| false);
    assert_eq!(prepare(&s), Ok(0), "only frozen frames: nothing to propagate");
    out(&mut s, 2.0);
    let err = prepare(&s).expect_err("the new frames need the model (none is installed here)");
    assert!(err.contains("isn't installed"), "{err}");
}

/// Auto-trace of a text layer lands on the glyphs (its source buffer has an
/// offset: a point p sits at pixel p + offset).
#[test]
fn cutout_auto_trace_of_a_text_layer_lands_on_the_glyphs() {
    let _turn = turn();
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Text", "width": 400, "height": 200, "frameRate": FPS, "duration": 1})).unwrap();
    let cid = s.active_comp_id().unwrap();
    s.execute_checked("layer.newText", json!({"text": "HI", "size": 80})).unwrap();
    let lid = s.project.comp(cid).unwrap().layers[0].id;
    let comp = s.project.comp(cid).unwrap();
    let layer = comp.layer(lid).unwrap();
    let rend = Renderer::new(&s.project, s.footage.as_ref(), RenderOpts::default());
    let ctx = effectcraft_render::EvalCtx::new(&s.project, cid, comp, Tick::ZERO);
    let buf = rend.layer_source(&ctx, layer).unwrap();
    let (mut x0, mut y0, mut x1, mut y1) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
    for (i, p) in buf.img.data.iter().enumerate() {
        if p[3] >= 0.5 {
            let (x, y) = ((i as u32 % buf.img.width) as f64, (i as u32 / buf.img.width) as f64);
            let (lx, ly) = ((x - buf.offset[0]) / buf.scale, (y - buf.offset[1]) / buf.scale);
            (x0, y0, x1, y1) = (x0.min(lx), y0.min(ly), x1.max(lx + 1.0), y1.max(ly + 1.0));
        }
    }
    assert!(x0 < x1, "the text draws");
    s.execute_checked("layer.autoTrace", json!({"layer": lid.0, "channel": "alpha", "blur": 0})).unwrap();
    let l = s.project.comp(cid).unwrap().layer(lid).unwrap();
    let (mut a0, mut b0, mut a1, mut b1) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
    for m in l.masks().unwrap().groups() {
        let Some(KV::Path(p)) = m.get("path").map(|p| p.value.clone()) else { panic!("no path") };
        for v in &p.vertices {
            (a0, b0, a1, b1) = (a0.min(v[0]), b0.min(v[1]), a1.max(v[0]), b1.max(v[1]));
        }
    }
    let near = |a: f64, b: f64| (a - b).abs() <= 3.0;
    assert!(near(a0, x0) && near(b0, y0) && near(a1, x1) && near(b1, y1), "mask {a0},{b0}..{a1},{b1}, glyphs {x0},{y0}..{x1},{y1} (offset {:?})", buf.offset);
}

/// The Include / Exclude popups number every mask, `EffectEnv.masks` lists
/// the enabled ones: with mask 1 disabled, a slot on mask 2 still reads mask 2.
#[test]
fn cutout_a_disabled_mask_before_the_chosen_one_doesnt_shift_the_slot() {
    let _turn = turn();
    let (mut s, cid, lid) = setup("cutout-2950-slots.mov", 32, 16, 1.0);
    let uid = pick(&mut s, lid);
    fill(&s, cid, lid, uid, |_| mask(32, 16, |_, _| true));
    let quad = |x0: f64, x1: f64| effectcraft_keyframe::ShapePath {
        vertices: vec![[x0, 0.0], [x1, 0.0], [x1, 16.0], [x0, 16.0]],
        in_tangents: vec![[0.0; 2]; 4],
        out_tangents: vec![[0.0; 2]; 4],
        closed: true,
        ..Default::default()
    };
    s.edit("masks", None, |p, _| {
        let mut next = p.next_id;
        let left = build::mask(&mut build::Ids(&mut next), "Left", quad(0.0, 16.0), MaskMode::None, [255, 0, 0]);
        let right = build::mask(&mut build::Ids(&mut next), "Right", quad(16.0, 32.0), MaskMode::Add, [255, 0, 0]);
        let masks = p.comp_mut(cid).unwrap().layer_mut(lid).unwrap().props.sub_mut("masks").unwrap();
        masks.children.push(left.into());
        masks.children.push(right.into());
        p.next_id = next;
        Ok(())
    })
    .unwrap();
    s.execute_checked("cutout.useMasks", json!({"layer": lid.0, "exclude": [2]})).unwrap();
    let img = through(&s, cid, lid, 0.0, 1);
    assert!(a(&img, 4, 8) > 0.99 && a(&img, 28, 8) < 0.01, "mask 2 (the right half) is excluded");
    s.edit("disable", None, |p, _| {
        let masks = p.comp_mut(cid).unwrap().layer_mut(lid).unwrap().props.sub_mut("masks").unwrap();
        let first = masks.children.iter_mut().find_map(|c| if let effectcraft_project::Node::Group(g) = c { Some(g) } else { None }).unwrap();
        first.enabled = false;
        Ok(())
    })
    .unwrap();
    let img = through(&s, cid, lid, 0.0, 1);
    assert!(a(&img, 4, 8) > 0.99 && a(&img, 28, 8) < 0.01, "still mask 2, with mask 1 disabled");
    // The chosen mask itself disabled: it does nothing, and no other mask takes its place.
    s.execute_checked("cutout.useMasks", json!({"layer": lid.0, "exclude": [1]})).unwrap();
    let img = through(&s, cid, lid, 0.0, 1);
    assert!(a(&img, 4, 8) > 0.99 && a(&img, 28, 8) > 0.99, "a disabled mask excludes nothing");
}

/// A precomp layer's content key moves when the nested comp is redrawn.
#[test]
fn cutout_a_precomp_layers_content_key_follows_the_nested_comp() {
    use effectcraft_effects::EffectHost;
    let _turn = turn();
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Inner", "width": 32, "height": 16, "frameRate": FPS, "duration": 1})).unwrap();
    let inner = s.active_comp_id().unwrap();
    s.execute_checked("layer.newSolid", json!({"name": "Paint", "color": "#ff0000", "width": 32, "height": 16})).unwrap();
    let paint = s.project.comp(inner).unwrap().layers[0].id;
    s.execute("comp.new", json!({"name": "Outer", "width": 32, "height": 16, "frameRate": FPS, "duration": 1})).unwrap();
    let outer = s.active_comp_id().unwrap();
    let lid = s
        .edit("nest", None, |p, _| {
            let comp = p.comp(outer).unwrap().clone();
            let l = build::layer(p, &comp, "Nested", LayerSource::Comp { item: inner }, (32, 16), None);
            let id = l.id;
            p.comp_mut(outer).unwrap().layers.insert(0, l);
            Ok(id)
        })
        .unwrap();
    let key = |s: &Session| {
        let comp = s.project.comp(outer).unwrap();
        let r = Renderer::new(&s.project, s.footage.as_ref(), RenderOpts::default());
        let ctx = effectcraft_render::EvalCtx::new(&s.project, outer, comp, Tick::ZERO);
        effectcraft_render::LayerDepthHost::new(&r, ctx, comp.layer(lid).unwrap()).source_content()
    };
    let before = key(&s);
    assert_ne!(before, 0, "a precomp has a content key");
    assert_eq!(key(&s), before, "stable while nothing changes");
    s.edit("redraw", None, |p, _| {
        p.comp_mut(inner).unwrap().layer_mut(paint).unwrap().in_point = Tick::from_seconds_f64(0.5);
        Ok(())
    })
    .unwrap();
    assert_ne!(key(&s), before, "the nested comp was redrawn");
}

/// Freeze writes the frames the layer shows, not their min..max: a sped-up
/// layer (gaps between them) or a cutout span shorter than the layer is all frozen, so with the
/// masks gone (a restart) the export asks no model for it.
#[test]
fn cutout_a_frozen_sped_up_or_span_limited_layer_skips_the_pre_stage() {
    let _turn = turn();
    for (name, stretch, span) in [("speed", 50.0, None), ("span", 100.0, Some([2i64, 5i64]))] {
        let (mut s, cid, lid) = setup(&format!("cutout-2950r-{name}.mov"), 32, 16, 1.0);
        s.edit("retime", None, |p, _| {
            p.comp_mut(cid).unwrap().layer_mut(lid).unwrap().stretch = stretch;
            Ok(())
        })
        .unwrap();
        let uid = pick(&mut s, lid);
        if let Some(sp) = span {
            s.execute_checked("cutout.setSpan", json!({"layer": lid.0, "effect": uid, "from": sp[0], "to": sp[1]})).unwrap();
        }
        s.path = Some(project_dir(&format!("freeze-{name}")).join("shot.ecp").to_string_lossy().to_string());
        fill(&s, cid, lid, uid, |_| mask(32, 16, |x, _| x < 10));
        s.execute_checked("cutout.freeze", json!({"layer": lid.0, "wait": true})).unwrap();
        // A restart: no mask is left.
        let inp = effectcraft_engine::cutout_job::inputs(&s.project, s.footage.as_ref(), s.expr.as_deref(), cid, lid, uid, s.time_of(cid), None).unwrap();
        let keys: Vec<u64> = (inp.span[0]..=inp.span[1])
            .flat_map(|f| ac::requests(&inp.data, inp.stamp, f, inp.model))
            .map(|r| effectcraft_render::cutout_store::mask_key(&r))
            .collect();
        effectcraft_render::cutout_store::forget_masks(keys);
        let prepare = effectcraft_engine::cutout_job::prepare(&s.project, s.footage.as_ref(), None, &[cid], &mut |_| {}, &|| false);
        assert_eq!(prepare, Ok(0), "{name}: every frame it shows is frozen");
    }
}

/// A precomp layer with a keyed Essential Properties override: the content
/// key is the same at every time (else Edge Mode Auto re-reads its frames on every frame), and
/// moves when the override is edited.
#[test]
fn cutout_a_keyed_override_doesnt_move_the_content_key_per_frame() {
    use effectcraft_effects::EffectHost;
    use effectcraft_keyframe::Keyframe;
    use effectcraft_project::essential;
    let _turn = turn();
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Inner", "width": 32, "height": 16, "frameRate": FPS, "duration": 1})).unwrap();
    let inner = s.active_comp_id().unwrap();
    s.execute_checked("layer.newSolid", json!({"name": "Paint", "color": "#ff0000", "width": 32, "height": 16})).unwrap();
    let paint = s.project.comp(inner).unwrap().layers[0].id;
    let r = s.execute_checked("essential.addProperty", json!({"layer": paint.0, "path": "transform/opacity", "name": "Fade"})).unwrap();
    let control = r["controls"][0].clone();
    s.execute("comp.new", json!({"name": "Outer", "width": 32, "height": 16, "frameRate": FPS, "duration": 1})).unwrap();
    let outer = s.active_comp_id().unwrap();
    let lid = LayerId(s.execute_checked("layer.addItem", json!({"item": inner.0})).unwrap()["layer"].as_u64().unwrap());
    s.execute_checked("essential.set", json!({"layer": lid.0, "control": control, "value": 50.0})).unwrap();
    let key = |s: &Session, t: f64| {
        let comp = s.project.comp(outer).unwrap();
        let r = Renderer::new(&s.project, s.footage.as_ref(), RenderOpts::default());
        let ctx = effectcraft_render::EvalCtx::new(&s.project, outer, comp, Tick::from_seconds_f64(t));
        effectcraft_render::LayerDepthHost::new(&r, ctx, comp.layer(lid).unwrap()).source_content()
    };
    let key_override = |s: &mut Session, end: f64| {
        s.edit("keys", None, |p, _| {
            let l = p.comp_mut(outer).unwrap().layer_mut(lid).unwrap();
            let over = essential::overridden(l);
            let g = l.props.sub_mut(essential::GROUP).unwrap();
            let pr = g
                .children
                .iter_mut()
                .find_map(|c| if let effectcraft_project::Node::Prop(pr) = c { over.contains(&pr.uid).then_some(pr) } else { None })
                .unwrap();
            pr.keys = vec![Keyframe::new(Tick::ZERO, KV::Scalar(0.0)), Keyframe::new(Tick::from_seconds_f64(1.0), KV::Scalar(end))];
            Ok(())
        })
        .unwrap();
    };
    let flat = key(&s, 0.0);
    key_override(&mut s, 100.0);
    let keyed = key(&s, 0.0);
    assert_ne!(keyed, flat, "the override was edited");
    assert_eq!(key(&s, 0.5), keyed, "a keyed override: the same at every time");
    key_override(&mut s, 80.0);
    assert_ne!(key(&s, 0.5), keyed, "its keys were edited");
}

/// A project folder that moved after Freeze (the Frozen parameter stores an
/// absolute sidecar folder) still renders its frozen frames: the relative folder is resolved when
/// the project opens.
#[test]
fn cutout_a_frozen_cutout_survives_a_moved_project_folder() {
    let _turn = turn();
    let (mut s, cid, lid) = setup("cutout-2952-moved.mov", 32, 16, 1.0);
    let uid = pick(&mut s, lid);
    let dir = project_dir("moved");
    let old = dir.join("old");
    std::fs::create_dir_all(&old).unwrap();
    let file = old.join("shot.ecproj");
    s.execute("file.saveAs", json!({"path": file.to_string_lossy()})).unwrap();
    fill(&s, cid, lid, uid, |f| mask(32, 16, move |x, _| x < 10 + f as usize));
    s.execute_checked("cutout.freeze", json!({"layer": lid.0, "wait": true})).unwrap();
    s.execute("file.save", json!({})).unwrap();
    let _ = through(&s, cid, lid, 0.3, 1);
    assert_eq!(ac::last_status(uid as u32), Some(ac::Status::Frozen));
    // Move the whole project folder (the project file and its Cutout folder) and open it there.
    let new = dir.join("new");
    std::fs::rename(&old, &new).unwrap();
    s.execute("file.open", json!({"path": new.join("shot.ecproj").to_string_lossy()})).unwrap();
    let st = s.execute_checked("cutout.status", json!({"layer": lid.0})).unwrap();
    let folder = st["frozen"]["folder"].as_str().unwrap().to_string();
    assert!(std::path::Path::new(&folder).starts_with(&new), "{folder}");
    let _ = through(&s, cid, lid, 0.3, 1);
    assert_eq!(ac::last_status(uid as u32), Some(ac::Status::Frozen), "the moved frames are used");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Hollistic: a render of a frozen Remove Background whose frozen frames are gone (an emptied
/// cache folder holds the automatic Freeze's) is "Done with warnings", naming the clip: the model
/// cut it again, and an older project's cut can come out different.
#[test]
fn cutout_a_render_that_cuts_a_frozen_clip_again_says_so() {
    let _turn = turn();
    let (mut s, cid, lid) = setup("cutout-cut-again.mov", 32, 16, 1.0);
    let uid = pick(&mut s, lid);
    let dir = project_dir("cut-again");
    s.path = Some(dir.join("shot.ecp").to_string_lossy().to_string());
    fill(&s, cid, lid, uid, |f| mask(32, 16, move |x, _| x < 10 + f as usize));
    s.execute_checked("cutout.freeze", json!({"layer": lid.0, "wait": true})).unwrap();
    s.exporter = Some(Arc::new(Rendering));
    let notes = |s: &mut Session, name: &str| {
        s.execute_checked("renderQueue.add", json!({"comp": cid.0, "output": effectcraft_engine::test_support::tmp_out(&format!("cut-again/{name}.mp4"))}))
            .unwrap();
        let r = s.execute_checked("renderQueue.render", json!({"wait": true})).unwrap();
        let item = r["items"].as_array().unwrap().last().unwrap().clone();
        let notes: Vec<String> = item["notes"].as_array().map(|a| a.iter().filter_map(|n| n.as_str().map(String::from)).collect()).unwrap_or_default();
        (item["statusLabel"].as_str().unwrap_or_default().to_string(), notes)
    };
    let (_, frozen_notes) = notes(&mut s, "frozen");
    assert!(!frozen_notes.iter().any(|n| n.starts_with(effectcraft_engine::render_queue::CUT_AGAIN)), "{frozen_notes:?}");
    // The frozen frames are gone.
    let folder = dir.join("Cutout").join("Clip_Cutout_1");
    std::fs::remove_dir_all(&folder).unwrap();
    frozen::forget(&folder.to_string_lossy());
    let (label, notes) = notes(&mut s, "live");
    assert_eq!(label, "Done with warnings");
    let note = notes.iter().find(|n| n.starts_with(effectcraft_engine::render_queue::CUT_AGAIN)).unwrap_or_else(|| panic!("{notes:?}"));
    assert!(note.contains("“Clip”"), "{note}");
    // With the layer's effects switched off nothing is cut: no warning.
    let all = (Tick(i64::MIN), Tick(i64::MAX));
    assert_eq!(s.cut_again_in(cid, all.0, all.1), ["Clip"]);
    s.execute_checked("layer.setSwitch", json!({"layers": [lid.0], "switch": "effects", "value": false})).unwrap();
    assert!(s.cut_again_in(cid, all.0, all.1).is_empty());
    let _ = std::fs::remove_dir_all(&dir);
}

/// Exclude masks with no prompt and no Include mask leave the layer
/// untouched (they used to draw an empty cutout), and the status says why.
#[test]
fn cutout_exclude_alone_passes_the_layer_through() {
    let _turn = turn();
    let (mut s, cid, lid) = setup("cutout-2952-exclude.mov", 32, 16, 1.0);
    let uid = pick(&mut s, lid);
    set(&mut s, cid, lid, uid, ac::DATA, KV::Str(String::new())); // nothing picked
    s.edit("mask", None, |p, _| {
        let mut next = p.next_id;
        let path = effectcraft_keyframe::ShapePath {
            vertices: vec![[16.0, 0.0], [32.0, 0.0], [32.0, 16.0], [16.0, 16.0]],
            in_tangents: vec![[0.0; 2]; 4],
            out_tangents: vec![[0.0; 2]; 4],
            closed: true,
            ..Default::default()
        };
        let g = build::mask(&mut build::Ids(&mut next), "Right", path, MaskMode::Add, [255, 0, 0]);
        p.comp_mut(cid).unwrap().layer_mut(lid).unwrap().props.sub_mut("masks").unwrap().children.push(g.into());
        p.next_id = next;
        Ok(())
    })
    .unwrap();
    s.execute_checked("cutout.useMasks", json!({"layer": lid.0, "exclude": [1]})).unwrap();
    let before = through(&s, cid, lid, 0.0, 0);
    let img = through(&s, cid, lid, 0.0, 1);
    assert_eq!(img.data, before.data, "the layer is untouched");
    assert_eq!(ac::last_status(uid as u32), Some(ac::Status::ExcludeNeedsSubject));
}

/// Convert to Masks on a frozen cutout traces the frozen matte (all objects
/// together) whatever the prompts say now, says so, and doesn't need the masks any more.
#[test]
fn cutout_to_masks_on_a_frozen_cutout_traces_the_frozen_matte() {
    let _turn = turn();
    let (w, h) = (32usize, 16usize);
    let (mut s, cid, lid) = setup("cutout-2952-tomasks.mov", w as u32, h as u32, 1.0);
    let uid = pick(&mut s, lid);
    let dir = project_dir("tomasks");
    s.path = Some(dir.join("shot.ecp").to_string_lossy().to_string());
    fill(&s, cid, lid, uid, |f| mask(w, h, move |x, _| x < 10 + f as usize));
    s.execute_checked("cutout.freeze", json!({"layer": lid.0, "wait": true})).unwrap();
    // A prompt edit (ignored while frozen), after which the live masks are gone for good.
    s.execute_checked("cutout.point", json!({"layer": lid.0, "time": 0.3, "x": 30, "y": 8, "positive": false})).unwrap();
    let out = s.execute_checked("cutout.toMasks", json!({"layer": lid.0, "wait": true})).unwrap();
    assert_eq!((out["masks"].as_u64(), out["frozen"].as_bool()), (Some(1), Some(true)), "{out}");
    assert!(out["toast"].as_str().unwrap().contains("frozen matte"), "{out}");
    let l = s.project.comp(cid).unwrap().layer(lid).unwrap();
    assert_eq!(l.masks().unwrap().groups().count(), 1);
    for f in 0..10usize {
        let img = through(&s, cid, lid, f as f64 / FPS as f64, 0);
        let area: f64 = img.data.iter().map(|p| f64::from(p[3])).sum();
        let want = ((10 + f) * h) as f64;
        assert!((area - want).abs() <= 0.03 * want, "frame {f}: mask area {area}, frozen matte {want}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// A Render Queue export that refined soft edges inline releases the
/// matting network when the job ends; one that made none doesn't ask again.
struct Rendering;

impl Exporter for Rendering {
    fn formats(&self) -> Vec<OutputFormat> {
        OutputFormat::ALL.to_vec()
    }
    fn export(&self, job: &ExportJob, progress: &mut dyn FnMut(u64, u64) -> bool) -> std::result::Result<ExportResult, String> {
        let comp = job.project.comp(job.item.comp).ok_or("no comp")?;
        let n = job.item.settings.frame_count(comp);
        let r = Renderer::new(job.project, job.footage, RenderOpts::default());
        for k in 0..n {
            let _ = r.comp_frame(job.item.comp, job.item.settings.frame_time(comp, k));
            if !progress(k + 1, n) {
                return Err(effectcraft_engine::render_queue::CANCELLED.into());
            }
        }
        Ok(ExportResult { path: job.path.to_string(), frames: n, ..Default::default() })
    }
}

#[test]
fn cutout_an_export_that_refined_edges_releases_the_matting_model() {
    let _ai = effectcraft_engine::test_support::ai_failure_lock(); // before the turn, as everywhere
    let _turn = turn();
    let _none = NoModel;
    let m = Arc::new(Matte { refines: Default::default(), released: Default::default(), fail: false });
    effectcraft_render::cutout_model::set_model(Some(m.clone()));
    let (mut s, cid, lid) = setup("cutout-2952-release.mov", 32, 16, 1.0);
    let uid = pick(&mut s, lid);
    fill(&s, cid, lid, uid, |_| mask(32, 16, |x, _| x < 16));
    set(&mut s, cid, lid, uid, "edgeMode", KV::Enum(2));
    s.exporter = Some(Arc::new(Rendering));
    s.execute("renderQueue.add", json!({"output": effectcraft_engine::test_support::tmp_out("cutout2952/out.mp4")})).unwrap();
    s.execute("renderQueue.render", json!({})).unwrap();
    let refined = m.refines.load(std::sync::atomic::Ordering::SeqCst);
    assert!(refined > 0, "the export made the soft alphas inline");
    assert_eq!(m.released.load(std::sync::atomic::Ordering::SeqCst), 1, "the network was released once, when the job ended");
    // Everything is cached now: a second export refines nothing and releases nothing.
    s.execute("renderQueue.add", json!({"output": effectcraft_engine::test_support::tmp_out("cutout2952/out2.mp4")})).unwrap();
    s.execute("renderQueue.render", json!({})).unwrap();
    assert_eq!(m.refines.load(std::sync::atomic::Ordering::SeqCst), refined);
    assert_eq!(m.released.load(std::sync::atomic::Ordering::SeqCst), 1);
}

/// A failed refine job keeps its reason for the header ("Soft edges failed:
/// …"), until the next job starts.
#[test]
fn cutout_a_failed_refine_job_keeps_its_reason() {
    let _turn = turn();
    let _none = NoModel;
    effectcraft_render::cutout_model::set_model(Some(Arc::new(Matte { refines: Default::default(), released: Default::default(), fail: true })));
    let (mut s, cid, lid) = setup("cutout-2952-refine-fails.mov", 32, 16, 1.0);
    let uid = pick(&mut s, lid);
    fill(&s, cid, lid, uid, |_| mask(32, 16, |x, _| x < 16));
    set(&mut s, cid, lid, uid, "edgeMode", KV::Enum(2));
    effectcraft_engine::cutout_job::forget_refine_failures(); // uids repeat from test to test
    assert!(effectcraft_engine::cutout_job::refine_failure(uid).is_none());
    let _ = s.execute("cutout.refineEdges", json!({"layer": lid.0, "wait": true}));
    s.wait_jobs();
    let why = effectcraft_engine::cutout_job::refine_failure(uid).expect("the failure is kept");
    assert!(why.contains("matting model"), "{why}");
    // A new job clears it.
    effectcraft_render::cutout_model::set_model(Some(Arc::new(Matte { refines: Default::default(), released: Default::default(), fail: false })));
    let _ = viewed(&s, cid, lid, 0.3);
    s.execute_checked("cutout.refineEdges", json!({"layer": lid.0, "wait": true})).unwrap();
    s.wait_jobs();
    assert!(effectcraft_engine::cutout_job::refine_failure(uid).is_none(), "a job that works clears the reason");
}

/// Save As into a folder where the relative path holds another project's
/// sidecar keeps the cutout's own frames (the index is checked), and reopening an unmoved project
/// leaves the Frozen parameter as it was (no mixed separators, no new render key).
#[test]
fn cutout_a_frozen_cutout_keeps_its_sidecar_when_the_relative_one_is_anothers() {
    let _turn = turn();
    let (mut s, cid, lid) = setup("cutout-2952-others.mov", 32, 16, 1.0);
    let uid = pick(&mut s, lid);
    let dir = project_dir("others");
    let a = dir.join("a");
    std::fs::create_dir_all(&a).unwrap();
    let file = a.join("shot.ecproj");
    s.execute("file.saveAs", json!({"path": file.to_string_lossy()})).unwrap();
    fill(&s, cid, lid, uid, |f| mask(32, 16, move |x, _| x < 10 + f as usize));
    s.execute_checked("cutout.freeze", json!({"layer": lid.0, "wait": true})).unwrap();
    s.execute("file.save", json!({})).unwrap();
    let folder = |s: &mut Session| s.execute_checked("cutout.status", json!({"layer": lid.0})).unwrap()["frozen"]["folder"].as_str().unwrap().to_string();
    let own = folder(&mut s);
    s.execute("file.open", json!({"path": file.to_string_lossy()})).unwrap();
    assert_eq!(folder(&mut s), own, "an unmoved project keeps its folder string");
    // Another project's Freeze at the same relative path; this project saved next to it.
    let b = dir.join("b");
    let other = b.join("Cutout").join("Clip_Cutout_1");
    std::fs::create_dir_all(&other).unwrap();
    std::fs::write(other.join(frozen::INDEX), b"{}").unwrap();
    let copy = b.join("shot.ecproj");
    s.execute("file.saveAs", json!({"path": copy.to_string_lossy()})).unwrap();
    s.execute("file.open", json!({"path": copy.to_string_lossy()})).unwrap();
    assert_eq!(folder(&mut s), own, "the other project's sidecar isn't taken");
    let _ = through(&s, cid, lid, 0.3, 1);
    assert_eq!(ac::last_status(uid as u32), Some(ac::Status::Frozen), "its own frames render");
    // The relative path stays inside the project folder.
    let fz = frozen::Frozen { folder: own, rel: "../b/Cutout/Clip_Cutout_1".into(), frames: [0, 9], checksum: frozen::checksum(b"{}"), auto: false };
    assert_eq!(fz.moved(&a), None);
    assert!(frozen::Frozen { rel: "Cutout/Clip_Cutout_1".into(), ..fz }.moved(&b).is_some());
    let _ = std::fs::remove_dir_all(&dir);
}

/// The frozen matte of two objects apart converts to both shapes (the largest
/// alone dropped the second object).
#[test]
fn cutout_to_masks_on_a_frozen_cutout_keeps_every_objects_shape() {
    let _turn = turn();
    let (w, h) = (32usize, 16usize);
    let (mut s, cid, lid) = setup("cutout-2952-twoshapes.mov", w as u32, h as u32, 1.0);
    let uid = pick(&mut s, lid);
    s.execute_checked("cutout.pick", json!({"layer": lid.0, "time": 0.0, "point": [28, 4], "object": "new"})).unwrap();
    let dir = project_dir("twoshapes");
    s.path = Some(dir.join("shot.ecp").to_string_lossy().to_string());
    fill(&s, cid, lid, uid, |_| mask(w, h, |x, _| !(8..24).contains(&x)));
    s.execute_checked("cutout.freeze", json!({"layer": lid.0, "wait": true})).unwrap();
    let out = s.execute_checked("cutout.toMasks", json!({"layer": lid.0, "wait": true})).unwrap();
    assert_eq!((out["masks"].as_u64(), out["frozen"].as_bool()), (Some(2), Some(true)), "{out}");
    let img = through(&s, cid, lid, 0.3, 0);
    let area: f64 = img.data.iter().map(|p| f64::from(p[3])).sum();
    let want = (16 * h) as f64;
    assert!((area - want).abs() <= 0.03 * want, "mask area {area}, frozen matte {want}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// A setting changed since Freeze renders live, so Convert to Masks traces
/// the live cutout and doesn't say "frozen".
#[test]
fn cutout_to_masks_after_a_setting_changed_since_freeze_is_not_frozen() {
    let _turn = turn();
    let (w, h) = (32usize, 16usize);
    let (mut s, cid, lid) = setup("cutout-2952-changed.mov", w as u32, h as u32, 1.0);
    let uid = pick(&mut s, lid);
    let dir = project_dir("changed");
    s.path = Some(dir.join("shot.ecp").to_string_lossy().to_string());
    fill(&s, cid, lid, uid, |_| mask(w, h, |x, _| x < 16));
    s.execute_checked("cutout.freeze", json!({"layer": lid.0, "wait": true})).unwrap();
    set(&mut s, cid, lid, uid, "feather", KV::Scalar(1.0));
    let out = s.execute_checked("cutout.toMasks", json!({"layer": lid.0, "wait": true})).unwrap();
    assert!(out["frozen"].is_null(), "{out}");
    assert_eq!(out["masks"].as_u64(), Some(1), "{out}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// A cancelled refine job leaves no "Refining edges…" behind either.
#[test]
fn cutout_a_cancelled_refine_job_keeps_a_reason() {
    let _turn = turn();
    let _none = NoModel;
    effectcraft_render::cutout_model::set_model(Some(Arc::new(Matte { refines: Default::default(), released: Default::default(), fail: false })));
    let (mut s, cid, lid) = setup("cutout-2952-refine-cancel.mov", 32, 16, 1.0);
    let uid = pick(&mut s, lid);
    fill(&s, cid, lid, uid, |_| mask(32, 16, |x, _| x < 16));
    set(&mut s, cid, lid, uid, "edgeMode", KV::Enum(2));
    effectcraft_engine::cutout_job::forget_refine_failures();
    let open = Arc::new(std::sync::atomic::AtomicBool::new(false));
    s.footage = Arc::new(Gated { open: open.clone(), test: std::thread::current().id() });
    let r = s.execute_checked("cutout.refineEdges", json!({"layer": lid.0})).unwrap();
    assert!(s.cancel_job(r["job"].as_str().unwrap()), "{r}");
    open.store(true, std::sync::atomic::Ordering::SeqCst);
    s.wait_jobs();
    assert_eq!(effectcraft_engine::cutout_job::refine_failure(uid).as_deref(), Some("cancelled"));
}

/// Set the clip's out point (comp seconds), no checks.
fn set_out(s: &mut Session, cid: ItemId, lid: LayerId, secs: f64) {
    s.edit("out", None, |p, _| {
        p.comp_mut(cid).unwrap().layer_mut(lid).unwrap().out_point = Tick::from_seconds_f64(secs);
        Ok(())
    })
    .unwrap();
}

/// A 2 s clip whose first second (source frames 0-9) is frozen, then lengthened to 2 s: it shows
/// ten frames Freeze didn't make.
fn lengthened_after_freeze(name: &str) -> (Session, ItemId, LayerId, u64, std::path::PathBuf) {
    let (mut s, cid, lid) = setup(&format!("cutout-{name}.mov"), 32, 16, 2.0);
    set_out(&mut s, cid, lid, 1.0);
    let uid = pick(&mut s, lid);
    let dir = project_dir(&format!("cutout-{name}"));
    s.path = Some(dir.join("shot.ecp").to_string_lossy().to_string());
    fill(&s, cid, lid, uid, |f| mask(32, 16, move |x, _| x < 10 + f as usize));
    s.execute_checked("cutout.freeze", json!({"layer": lid.0, "wait": true})).unwrap();
    let st = s.execute_checked("cutout.status", json!({"layer": lid.0})).unwrap();
    assert_eq!(st["frozen"]["frames"], json!([0, 9]), "{st}");
    set_out(&mut s, cid, lid, 2.0);
    (s, cid, lid, uid, dir)
}

#[test]
fn a_frozen_clip_lengthened_past_its_frozen_frames_warns_when_rendered() {
    let _turn = turn();
    let (mut s, cid, lid, uid, dir) = lengthened_after_freeze("longer");
    assert!(s.cut_again_in(cid, Tick::from_seconds_f64(0.0), Tick::from_seconds_f64(0.9)).is_empty(), "the frozen frames alone: nothing is cut again");
    assert_eq!(s.cut_again_in(cid, Tick::from_seconds_f64(0.0), Tick::from_seconds_f64(2.0)), ["Clip"]);
    assert_eq!(s.cut_again_in(cid, Tick::from_seconds_f64(1.5), Tick::from_seconds_f64(2.0)), ["Clip"]);
    fill(&s, cid, lid, uid, |f| mask(32, 16, move |x, _| x < 10 + f as usize));
    s.exporter = Some(Arc::new(Rendering));
    s.events.clear();
    let out = effectcraft_engine::test_support::tmp_out("cutout/longer.mp4");
    s.execute_checked("renderQueue.add", json!({"comp": cid.0, "output": out})).unwrap();
    let r = s.execute_checked("renderQueue.render", json!({"wait": true})).unwrap();
    let item = r["items"].as_array().unwrap().last().unwrap().clone();
    assert_eq!(item["statusLabel"], "Done with warnings", "{item}");
    assert!(item["warning"].as_bool().unwrap_or(false), "{item}");
    let notes: Vec<String> = item["notes"].as_array().map(|a| a.iter().filter_map(|n| n.as_str().map(String::from)).collect()).unwrap_or_default();
    let note = notes.iter().find(|n| n.starts_with(effectcraft_engine::render_queue::CUT_AGAIN)).unwrap_or_else(|| panic!("{notes:?}"));
    assert!(note.contains("“Clip”") && note.contains("Freeze didn't make"), "{note}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_frozen_folder_removed_while_open_is_not_intact_and_warns() {
    let _turn = turn();
    let (mut s, cid, lid) = setup("cutout-gone.mov", 32, 16, 1.0);
    let uid = pick(&mut s, lid);
    let dir = project_dir("cutout-gone");
    s.path = Some(dir.join("shot.ecp").to_string_lossy().to_string());
    fill(&s, cid, lid, uid, |f| mask(32, 16, move |x, _| x < 10 + f as usize));
    s.execute_checked("cutout.freeze", json!({"layer": lid.0, "wait": true})).unwrap();
    let intact = |s: &mut Session| s.execute_checked("cutout.status", json!({"layer": lid.0})).unwrap()["frozen"]["intact"].clone();
    assert_eq!(intact(&mut s), true);
    assert!(s.cut_again_in(cid, Tick::from_seconds_f64(0.0), Tick::from_seconds_f64(1.0)).is_empty());
    std::fs::rename(dir.join("Cutout"), dir.join("Cutout moved")).unwrap();
    assert_eq!(intact(&mut s), false, "the index is gone");
    assert_eq!(s.cut_again_in(cid, Tick::from_seconds_f64(0.0), Tick::from_seconds_f64(1.0)), ["Clip"]);
    std::fs::rename(dir.join("Cutout moved"), dir.join("Cutout")).unwrap();
    assert_eq!(intact(&mut s), true);
    let folder = s.execute_checked("cutout.status", json!({"layer": lid.0})).unwrap()["frozen"]["folder"].as_str().unwrap().to_string();
    frozen::forget(&folder);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_export_pre_stage_cuts_only_the_frames_the_range_needs() {
    let _turn = turn();
    let (s, cid, _lid, _uid, dir) = lengthened_after_freeze("prestage");
    let run = |within: Option<(Tick, Tick)>| {
        let mut notes: Vec<String> = vec![];
        let r =
            effectcraft_engine::cutout_job::prepare_within(&s.project, s.footage.as_ref(), None, &[cid], within, &mut |n| notes.push(n.to_string()), &|| false);
        (r, notes)
    };
    for within in [(Tick::from_seconds_f64(0.0), Tick::from_seconds_f64(0.9)), (Tick::from_seconds_f64(2.0), Tick::from_seconds_f64(5.0))] {
        let (r, notes) = run(Some(within));
        assert_eq!(r, Ok(0), "{within:?}: {notes:?}");
        assert!(notes.is_empty(), "{within:?}: {notes:?}");
    }
    for within in [None, Some((Tick::from_seconds_f64(0.0), Tick::from_seconds_f64(2.0)))] {
        let (r, notes) = run(within);
        assert!(r.as_ref().is_err_and(|e| e.contains("“Clip”")), "{within:?}: {r:?}");
        assert_eq!(notes, ["Following the cutout on Clip (10 frames)"], "{within:?}");
    }
    let (r, notes) = run(Some((Tick::from_seconds_f64(1.5), Tick::from_seconds_f64(2.0))));
    assert!(r.is_err() && notes == ["Following the cutout on Clip (5 frames)"], "{r:?} {notes:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn undo_back_to_the_saved_point_after_the_footage_check_is_clean() {
    let dir = project_dir("cutout-dirty");
    let clip = dir.join("clip.mov");
    std::fs::write(&clip, b"x").unwrap();
    let (mut s, _, _) = setup(&clip.to_string_lossy(), 32, 16, 2.0);
    let path = dir.join("w3.ecproj").to_string_lossy().to_string();
    s.execute_checked("file.saveAs", json!({"path": path})).unwrap();
    let mut o = Session { check_footage_on_open: true, ..Default::default() };
    o.execute_checked("file.open", json!({"path": path})).unwrap();
    let t0 = std::time::Instant::now();
    while !o.tasks.is_empty() && t0.elapsed().as_secs() < 20 {
        o.poll_jobs();
        std::thread::yield_now();
    }
    assert!(o.tasks.is_empty(), "the footage check ended");
    assert!(!o.is_dirty(), "opened: not modified");
    let cid = o.active_comp_id().or_else(|| o.project.comps().map(|(id, _)| *id).next()).unwrap();
    let lid = o.project.comp(cid).unwrap().layers[0].id;
    o.edit("Move Clip", None, |p, _| {
        let l = p.comp_mut(cid).unwrap().layer_mut(lid).unwrap();
        l.start_time += Tick::from_seconds_f64(0.5);
        Ok(())
    })
    .unwrap();
    assert!(o.is_dirty());
    o.execute_checked("edit.undo", json!({})).unwrap();
    assert!(!o.is_dirty(), "undone back to the saved state: not modified");
    let _ = std::fs::remove_dir_all(&dir);
}

//! Remove Dead Frames, Ease Preset and AI Slow Motion (commands/ai_retime.rs).

use std::sync::Arc;

use effectcraft_color::Label;
#[allow(unused_imports)]
use effectcraft_keyframe::{Interp, Value as KV};
use effectcraft_project::{Footage, FootageKind, FrameBlend, ItemId, ItemKind, LayerId, LayerSource, build};
use effectcraft_time::{FrameRate, Tick};
use serde_json::json;

use effectcraft_engine::Session;
use effectcraft_engine::render::{FootageSource, Image};

/// 24 fps animation on twos: file frame i shows drawing i / 2 (a bar at x = 10 + 25·drawing).
struct OnTwos;

impl FootageSource for OnTwos {
    fn frame(&self, _: ItemId, f: &Footage, t: Tick) -> Option<Arc<Image>> {
        let drawing = f.frame_rate.frame_at(t) / 2;
        let mut img = Image::filled(320, 180, [0.2, 0.2, 0.2, 1.0]);
        let x0 = 10 + 25 * drawing as u32;
        for y in 40..140 {
            for x in x0..(x0 + 24).min(320) {
                img.data[(y * 320 + x) as usize] = [0.9, 0.7, 0.3, 1.0];
            }
        }
        Some(Arc::new(img))
    }
}

/// A comp with a 1 s, 24 fps clip on twos (24 frames, 12 drawings).
fn setup() -> (Session, ItemId, LayerId, ItemId) {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Main", "width": 320, "height": 180, "frameRate": 24, "duration": 10})).unwrap();
    let cid = s.active_comp_id().unwrap();
    let (lid, item) = s
        .edit("clip", None, |p, _| {
            let f = Footage {
                path: "twos.mov".into(),
                kind: FootageKind::Video,
                width: 320,
                height: 180,
                frame_rate: FrameRate::FPS_24,
                duration: Tick::from_seconds_f64(1.0),
                has_video: true,
                ..Default::default()
            };
            let item = p.add_item("twos", Label::Aqua, None, ItemKind::Footage(f));
            let comp = p.comp(cid).unwrap().clone();
            let l = build::layer(p, &comp, "twos", LayerSource::Footage { item }, (320, 180), Some(Tick::from_seconds_f64(1.0)));
            let id = l.id;
            p.comp_mut(cid).unwrap().layers.insert(0, l);
            Ok((id, item))
        })
        .unwrap();
    s.footage = Arc::new(OnTwos);
    s.execute("layer.select", json!({"layers": [lid.0]})).unwrap();
    (s, cid, lid, item)
}

fn footage(s: &Session, item: ItemId) -> Footage {
    match &s.project.item(item).unwrap().kind {
        ItemKind::Footage(f) => f.clone(),
        _ => panic!("not footage"),
    }
}

#[test]
fn remove_dead_frames_keeps_one_frame_per_drawing_and_restores() {
    let (mut s, cid, lid, item) = setup();
    let r = s.execute("footage.removeDeadFrames", json!({"wait": true})).unwrap();
    assert_eq!(r["items"][0]["kept"], 12, "{r}");
    let f = footage(&s, item);
    let m = f.dedup.as_ref().unwrap();
    assert_eq!(m.kept, (0..12).map(|i| i * 2).collect::<Vec<u32>>());
    assert_eq!(f.play_duration(), FrameRate::FPS_24.tick_of(12));
    // The layer ran to the clip's end, so it still does.
    assert_eq!(s.project.comp(cid).unwrap().layer(lid).unwrap().out_point, FrameRate::FPS_24.tick_of(12));
    s.execute("footage.restoreDeadFrames", json!({})).unwrap();
    assert!(footage(&s, item).dedup.is_none());
    assert_eq!(s.project.comp(cid).unwrap().layer(lid).unwrap().out_point, Tick::from_seconds_f64(1.0));
    // One undo step each.
    s.execute("edit.undo", json!({})).unwrap();
    assert!(footage(&s, item).dedup.is_some());
}

#[test]
fn ease_preset_applies_to_neighbouring_selected_keys() {
    let (mut s, cid, lid, _) = setup();
    s.execute("layer.enableTimeRemap", json!({})).unwrap();
    let uid = s.project.comp(cid).unwrap().layer(lid).unwrap().props.get("timeRemap").unwrap().uid;
    let times: Vec<Tick> = s.project.comp(cid).unwrap().layer(lid).unwrap().props.get("timeRemap").unwrap().keys.iter().map(|k| k.time).collect();
    s.state.selected_keys = times.iter().map(|t| effectcraft_engine::KeyRef { layer: lid, prop: uid, time: *t }).collect();
    s.execute("keys.easePreset", json!({"bezier": "cubic-bezier(0.4, 0, 0.2, 1)"})).unwrap();
    let pr = s.project.comp(cid).unwrap().layer(lid).unwrap().props.get("timeRemap").unwrap().clone();
    assert!((pr.keys[0].out_ease[0].influence - 0.4).abs() < 1e-9);
    assert!((pr.keys[1].in_ease[0].influence - 0.8).abs() < 1e-9);
    // Halfway in time is past halfway in value (fast start, slow end).
    let v = effectcraft_keyframe::evaluate(&pr.keys, pr.keys[0].time + Tick((pr.keys[1].time - pr.keys[0].time).0 / 2), false).unwrap().components()[0];
    assert!(v > 0.5 * 23.0 / 24.0 + 0.1, "{v}");
    assert!(s.execute("keys.easePreset", json!({"preset": "nope"})).is_err());
}

/// A dead-frame map isn't applied to footage replaced while it was analysed (its
/// frame numbers belong to the old file).
#[test]
fn dead_frames_found_in_a_replaced_file_are_not_applied() {
    let (mut s, _, _, item) = setup();
    s.execute("footage.removeDeadFrames", json!({})).unwrap();
    s.edit("Replace Footage", None, |p, _| {
        if let Some(ItemKind::Footage(f)) = p.item_mut(item).map(|i| &mut i.kind) {
            f.path = "other.mov".into();
            f.duration = Tick::from_seconds_f64(2.0);
        }
        Ok(())
    })
    .unwrap();
    s.wait_jobs();
    assert!(footage(&s, item).dedup.is_none());
}

// ---------------------------------------------------------------- dedup variants

#[test]
fn remove_dead_frames_with_vmaf_lite_keeps_one_frame_per_drawing() {
    let (mut s, _, _, item) = setup();
    let r = s.execute("footage.removeDeadFrames", json!({"method": "vmaf", "wait": true})).unwrap();
    assert_eq!(r["items"][0]["kept"], 12, "{r}");
    let m = footage(&s, item).dedup.unwrap();
    assert_eq!((m.method.as_str(), m.sensitivity), ("vmaf", 2.0));
    assert_eq!(m.kept, (0..12).map(|i| i * 2).collect::<Vec<u32>>());
    assert!(s.execute("footage.removeDeadFrames", json!({"method": "psnr", "wait": true})).is_err());
}

#[test]
fn a_project_saved_with_ssim_or_mse_maps_loads_unchanged() {
    let (mut s, _, _, item) = setup();
    s.execute("footage.removeDeadFrames", json!({"method": "mse", "wait": true})).unwrap();
    let before = footage(&s, item).dedup.unwrap();
    let text = serde_json::to_string(&*s.project).unwrap();
    let back: effectcraft_project::Project = serde_json::from_str(&text).unwrap();
    let ItemKind::Footage(f) = &back.item(item).unwrap().kind else { panic!() };
    assert_eq!(f.dedup.as_ref(), Some(&before));
    assert_eq!(effectcraft_raster::dedup::Method::parse(&before.method), Some(effectcraft_raster::dedup::Method::Mse));
}

/// A stand-in for the ML worker's FlowNetS: the "flow" is ten times the mean colour difference.
struct FakeFlow(std::sync::Mutex<Vec<(usize, f32)>>);
impl effectcraft_render::ai::FrameAnalyser for FakeFlow {
    fn cut_scores(&self, _: Option<&str>, _: &[Image], _: &dyn Fn(usize, usize) -> bool) -> Result<Vec<f32>, String> {
        Err("not here".into())
    }
    fn motion_dedup(&self, model: Option<&str>, frames: &[Image], threshold: f32) -> Result<(Vec<usize>, Vec<f32>), String> {
        assert_eq!(model, Some("flownets"));
        self.0.lock().unwrap().push((frames.len(), threshold));
        let diff = |a: &Image, b: &Image| a.data.iter().zip(&b.data).map(|(p, q)| (p[0] - q[0]).abs()).sum::<f32>() / a.data.len() as f32 * 10.0;
        let mut r = frames[0].clone();
        let (mut kept, mut scores) = (vec![], vec![]);
        for (i, f) in frames.iter().enumerate().skip(1) {
            let d = diff(&r, f);
            scores.push(d);
            if d >= threshold {
                kept.push(i);
                r = f.clone();
            }
        }
        Ok((kept, scores))
    }
}

#[test]
fn remove_dead_frames_with_flownets_asks_the_analyser_in_batches() {
    let _slot = crate::tests_auto_clip::analyser_slot();
    let (mut s, _, _, item) = setup();
    effectcraft_render::ai::set_analyser(None);
    let e = s.execute("footage.removeDeadFrames", json!({"method": "flownets", "wait": true})).unwrap_err().to_string();
    assert!(e.contains("AI runtime"), "{e}");
    let fake = Arc::new(FakeFlow(Default::default()));
    effectcraft_render::ai::set_analyser(Some(fake.clone()));
    let r = s.execute("footage.removeDeadFrames", json!({"method": "flownets", "sensitivity": 20, "wait": true})).unwrap();
    effectcraft_render::ai::set_analyser(None);
    assert_eq!(r["items"][0]["kept"], 12, "{r}");
    let m = footage(&s, item).dedup.unwrap();
    assert_eq!(m.method, "flownets");
    assert_eq!(m.kept, (0..12).map(|i| i * 2).collect::<Vec<u32>>());
    // 23 frames after the first: a batch of 16 and one of 7, each led by the reference; the
    // frames are under 512 px, so the threshold is the file's s/100.
    let calls = fake.0.lock().unwrap().clone();
    assert_eq!(calls.iter().map(|c| c.0).collect::<Vec<_>>(), [17, 8]);
    assert!(calls.iter().all(|c| (c.1 - 0.2).abs() < 1e-6), "{calls:?}");
}

#[test]
fn ai_protected_regions_are_one_step_saved_and_named_in_the_save_note() {
    let (mut s, cid, lid, _) = setup();
    s.execute("layer.newSolid", json!({"name": "HUD"})).unwrap();
    let hud = s.project.comp(cid).unwrap().layers.iter().find(|l| l.name == "HUD").unwrap().id;
    s.execute("layer.frameBlending", json!({"layers": [lid.0], "mode": "ai"})).unwrap();
    let steps = s.history.undo.len();
    let r = s.execute("layer.aiProtect", json!({"layers": [lid.0], "mask": "HUD"})).unwrap();
    assert_eq!(r["mask"], hud.0);
    assert_eq!(r["aiLayers"], 1);
    assert_eq!(s.history.undo.len(), steps + 1);
    let l = s.project.comp(cid).unwrap().layer(lid).unwrap().clone();
    assert_eq!(l.switches.ai_protect, Some(hud));
    // Saved and loaded with the project; upstream would drop it (named when saving a copy).
    let back: effectcraft_project::Project = serde_json::from_str(&serde_json::to_string(&*s.project).unwrap()).unwrap();
    assert_eq!(back.comp(cid).unwrap().layer(lid).unwrap().switches.ai_protect, Some(hud));
    assert!(effectcraft_engine::fork_compat::features(&s.project).1.contains(&"Smooth Motion ▸ AI Protected Regions"));
    // Files without the field load as "nothing protected", and it's left out when unset.
    assert!(!serde_json::to_string(&effectcraft_project::Switches::default()).unwrap().contains("ai_protect"));
    // Not with itself; a missing mask is an error; null clears it.
    assert!(s.execute("layer.aiProtect", json!({"layers": [lid.0], "mask": lid.0})).is_err());
    assert!(s.execute("layer.aiProtect", json!({"layers": [lid.0]})).is_err());
    assert!(s.execute("layer.aiProtect", json!({"layers": [lid.0], "mask": "nope"})).is_err());
    s.execute("layer.aiProtect", json!({"layers": [lid.0], "mask": null})).unwrap();
    assert_eq!(s.project.comp(cid).unwrap().layer(lid).unwrap().switches.ai_protect, None);
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(s.project.comp(cid).unwrap().layer(lid).unwrap().switches.ai_protect, Some(hud));
}

/// The protect mask reference follows its layer like a track matte: a
/// duplicated comp protects with its own copy of the mask, duplicating both layers pairs the
/// copies, and deleting the mask clears it.
#[test]
fn ai_protect_follows_duplicates_and_clears_with_its_mask() {
    let (mut s, cid, lid, _) = setup();
    s.execute("layer.newSolid", json!({"name": "HUD"})).unwrap();
    let hud = s.project.comp(cid).unwrap().layers.iter().find(|l| l.name == "HUD").unwrap().id;
    s.execute("layer.frameBlending", json!({"layers": [lid.0], "mode": "ai"})).unwrap();
    s.execute("layer.aiProtect", json!({"layers": [lid.0], "mask": hud.0})).unwrap();
    // Project ▸ Duplicate of the comp: its footage layer protects with the copy's HUD.
    let r = s.execute("project.duplicate", json!({"items": [cid.0]})).unwrap();
    let copy = effectcraft_project::ItemId(r["items"][0].as_u64().unwrap());
    let c2 = s.project.comp(copy).unwrap();
    let hud2 = c2.layers.iter().find(|l| l.name == "HUD").unwrap().id;
    let l2 = c2.layers.iter().find(|l| l.switches.frame_blend == effectcraft_project::FrameBlend::Ai).unwrap();
    assert_ne!(hud2, hud);
    assert_eq!(l2.switches.ai_protect, Some(hud2));
    // Edit ▸ Duplicate of both layers: the copy of the footage uses the copy of the HUD.
    let before: Vec<LayerId> = s.project.comp(cid).unwrap().layers.iter().map(|l| l.id).collect();
    s.execute("edit.duplicate", json!({"layers": [lid.0, hud.0]})).unwrap();
    let c = s.project.comp(cid).unwrap();
    let new: Vec<&effectcraft_project::Layer> = c.layers.iter().filter(|l| !before.contains(&l.id)).collect();
    let new_hud = new.iter().find(|l| l.name.starts_with("HUD")).unwrap().id;
    let new_clip = new.iter().find(|l| l.switches.frame_blend == effectcraft_project::FrameBlend::Ai).unwrap().id;
    assert_eq!(c.layer(new_clip).unwrap().switches.ai_protect, Some(new_hud));
    // Deleting the original HUD clears the original layer's reference (not the copy's).
    s.execute("edit.clear", json!({"layers": [hud.0]})).unwrap();
    let c = s.project.comp(cid).unwrap();
    assert_eq!(c.layer(lid).unwrap().switches.ai_protect, None);
    assert_eq!(c.layer(new_clip).unwrap().switches.ai_protect, Some(new_hud));
}

/// Without a sensitivity, FlowNetS starts at its own default (20; 35 dropped
/// real drawings) and the other methods at 35; a stored map keeps the value it was made with.
#[test]
fn remove_dead_frames_defaults_depend_on_the_method() {
    let _slot = crate::tests_auto_clip::analyser_slot();
    let (mut s, _, _, item) = setup();
    let fake = Arc::new(FakeFlow(Default::default()));
    effectcraft_render::ai::set_analyser(Some(fake.clone()));
    s.execute("footage.removeDeadFrames", json!({"method": "flownets", "wait": true})).unwrap();
    effectcraft_render::ai::set_analyser(None);
    assert_eq!(footage(&s, item).dedup.unwrap().sensitivity, 20.0);
    assert!(fake.0.lock().unwrap().iter().all(|c| (c.1 - 0.2).abs() < 1e-6));
    s.execute("footage.removeDeadFrames", json!({"method": "ssim", "wait": true})).unwrap();
    assert_eq!(footage(&s, item).dedup.unwrap().sensitivity, 1.0);
    // And with no method: VMAF-lite at 2.
    s.execute("footage.removeDeadFrames", json!({"wait": true})).unwrap();
    let m = footage(&s, item).dedup.unwrap();
    assert_eq!((m.method.as_str(), m.sensitivity), ("vmaf", 2.0));
}

/// Cel-style talking on twos: a face with texture and a small mouth that changes every drawing.
struct Talking;

impl FootageSource for Talking {
    fn frame(&self, _: ItemId, f: &Footage, t: Tick) -> Option<Arc<Image>> {
        let drawing = f.frame_rate.frame_at(t) / 2;
        let mut img = Image::filled(320, 180, [0.8, 0.7, 0.6, 1.0]);
        for y in 0..180u32 {
            for x in 0..320u32 {
                let v = 0.5 + 0.2 * (((x / 8) + (y / 8)) % 2) as f32;
                img.data[(y * 320 + x) as usize] = [v, v * 0.9, v * 0.8, 1.0];
            }
        }
        // The mouth: a dark box whose height cycles 3 / 7 / 11 / 5 px.
        let h = [3u32, 7, 11, 5][(drawing % 4) as usize];
        for y in 120..120 + h {
            for x in 150..170u32 {
                img.data[(y * 320 + x) as usize] = [0.1, 0.0, 0.0, 1.0];
            }
        }
        Some(Arc::new(img))
    }
}

/// At the frame engine's sensitivity 35, SSIM reduced a talking cel clip to a few
/// frames (the mouth is a small part of the picture); a new run now starts with VMAF-lite at 2 and
/// keeps every drawing (12), still dropping the repeats.
#[test]
fn the_default_dead_frame_detection_keeps_a_talking_clips_mouth_movement() {
    let (mut s, _, _, item) = setup();
    s.footage = Arc::new(Talking);
    s.execute("footage.removeDeadFrames", json!({"method": "ssim", "sensitivity": 35, "wait": true})).unwrap();
    let old = footage(&s, item).dedup.unwrap().kept.len();
    assert!(old < 12, "the old default lost drawings: kept {old}");
    s.execute("footage.removeDeadFrames", json!({"wait": true})).unwrap();
    let m = footage(&s, item).dedup.unwrap();
    assert_eq!((m.method.as_str(), m.kept.len()), ("vmaf", 12), "{:?}", m.kept);
}

/// Animation on twos whose drawings change on odd frames, over a background (a light
/// stripe) that moves on every frame, as in a pan with characters on twos.
struct TwosOverPan;

impl FootageSource for TwosOverPan {
    fn frame(&self, _: ItemId, f: &Footage, t: Tick) -> Option<Arc<Image>> {
        let i = f.frame_rate.frame_at(t);
        let drawing = (i + 1) / 2;
        let mut img = Image::filled(320, 180, [0.2, 0.2, 0.2, 1.0]);
        let sx = (i as u32 * 6) % 300;
        for y in 0..180 {
            for x in sx..sx + 20 {
                img.data[(y * 320 + x) as usize] = [0.35, 0.35, 0.35, 1.0];
            }
        }
        let x0 = 10 + 25 * drawing as u32;
        for y in 40..140 {
            for x in x0..(x0 + 24).min(320) {
                img.data[(y * 320 + x) as usize] = [0.9, 0.7, 0.3, 1.0];
            }
        }
        Some(Arc::new(img))
    }
}

#[test]
fn remove_dead_frames_on_twos_keeps_drawings_and_timing_over_a_moving_background() {
    let (mut s, cid, lid, item) = setup();
    s.footage = Arc::new(TwosOverPan);
    let out = s.project.comp(cid).unwrap().layer(lid).unwrap().out_point;
    // Similarity sees every frame change (the background moves) and keeps them all.
    let r = s.execute("footage.removeDeadFrames", json!({"method": "vmaf", "wait": true})).unwrap();
    assert_eq!(r["items"][0]["kept"], 24, "{r}");
    s.execute("footage.restoreDeadFrames", json!({})).unwrap();
    // The cadence keeps the first frame and each drawing's first frame, at their times.
    let r = s.execute("footage.removeDeadFrames", json!({"method": "cadence", "wait": true})).unwrap();
    assert_eq!((r["items"][0]["step"].clone(), r["items"][0]["keepTiming"].clone()), (json!(2), json!(true)), "{r}");
    let f = footage(&s, item);
    let m = f.dedup.as_ref().unwrap();
    let mut want = vec![0u32];
    want.extend((1..24).step_by(2));
    assert_eq!((m.kept.clone(), m.method.as_str(), m.timed), (want, "cadence", true));
    assert_eq!(f.play_duration(), Tick::from_seconds_f64(1.0), "the clip keeps its length");
    assert_eq!(s.project.comp(cid).unwrap().layer(lid).unwrap().out_point, out);
    // Saved and loaded unchanged; one undo removes it.
    let text = serde_json::to_string(&*s.project).unwrap();
    let back: effectcraft_project::Project = serde_json::from_str(&text).unwrap();
    let ItemKind::Footage(bf) = &back.item(item).unwrap().kind else { panic!() };
    assert_eq!(bf.dedup.as_ref(), Some(m));
    s.execute("edit.undo", json!({})).unwrap();
    assert!(footage(&s, item).dedup.is_none());
    // Keep Timing on a similarity run: a timed map, the clip keeps its length too.
    s.footage = Arc::new(OnTwos);
    s.execute("footage.removeDeadFrames", json!({"method": "vmaf", "keepTiming": true, "wait": true})).unwrap();
    let f = footage(&s, item);
    assert!(f.dedup.as_ref().unwrap().timed);
    assert_eq!(f.play_duration(), Tick::from_seconds_f64(1.0));
    // Unknown methods still fail.
    assert!(s.execute("footage.removeDeadFrames", json!({"method": "twos", "wait": true})).is_err());
}

/// "on threes" set for a layer counts from the layer's first frame (a shot starts on a
/// drawing), whatever the footage's own changes say.
#[test]
fn a_set_step_counts_from_the_layers_first_frame() {
    let (mut s, cid, lid, item) = setup();
    s.footage = Arc::new(TwosOverPan);
    s.execute("layer.timing", json!({"layers": [lid.0], "in": 5.0 / 24.0, "out": 20.0 / 24.0})).unwrap();
    let l = s.project.comp(cid).unwrap().layer(lid).unwrap().clone();
    assert_eq!((l.in_point, l.out_point), (FrameRate::FPS_24.tick_of(5), FrameRate::FPS_24.tick_of(20)), "trimmed");
    s.execute("footage.removeDeadFrames", json!({"method": "cadence", "step": 3, "layers": [lid.0], "wait": true})).unwrap();
    let kept = footage(&s, item).dedup.unwrap().kept;
    let inside: Vec<u32> = kept.iter().copied().filter(|i| (5..20).contains(i)).collect();
    assert_eq!(inside, [5, 8, 11, 14, 17, 19], "{kept:?} (and the last frame, so the last drawing holds)");
    // `layers` is a documented parameter (the CLI and MCP reject unknown ones).
    let spec = effectcraft_engine::commands::find("footage.removeDeadFrames").unwrap();
    assert!(effectcraft_engine::commands::check_params(spec, &json!({"method": "cadence", "step": 3, "layers": [1]})).is_ok());
}

// ---------------------------------------------------------------- drawings only

/// Hollistic: Fill Gaps Between Drawings keeps only Pixel Motion (the Flow Retime modes went with
/// Flow Retime): it sets the layer's switch and the composition's; any other mode is refused.
#[test]
fn fill_gaps_sets_pixel_motion_and_refuses_the_flow_retime_modes() {
    let (mut s, cid, lid, _) = setup();
    for mode in ["ai", "frameMix", "hold"] {
        assert!(s.execute("layer.fillGaps", json!({"layers": [lid.0], "mode": mode})).is_err(), "{mode}");
    }
    let r = s.execute("layer.fillGaps", json!({"layers": [lid.0], "mode": "pixelMotion"})).unwrap();
    let comp = s.project.comp(cid).unwrap();
    assert_eq!(
        (comp.layer(lid).unwrap().switches.frame_blend, comp.enable_frame_blending, r["compFrameBlending"].clone()),
        (FrameBlend::PixelMotion, true, json!(true))
    );
    assert!(effectcraft_engine::commands::find("layer.flowRetime").is_none());
    assert!(effectcraft_engine::commands::find("layer.aiSlowMotion").is_none());
}

/// A project saved before this package (Frame Blending ▸ AI on a layer whose
/// footage has a timed cadence map) loads with exactly that and renders as it did: nothing
/// migrates to Flow Retime.
#[test]
fn old_projects_with_frame_blending_ai_load_and_render_unchanged() {
    let (mut s, cid, lid, item) = setup();
    s.footage = Arc::new(TwosOverPan);
    s.execute("footage.removeDeadFrames", json!({"method": "cadence", "wait": true})).unwrap();
    s.execute("layer.frameBlending", json!({"layers": [lid.0], "mode": "ai"})).unwrap();
    let json = serde_json::to_string(&*s.project).unwrap();
    let back: effectcraft_project::Project = serde_json::from_str(&json).unwrap();
    let l = back.comp(cid).unwrap().layer(lid).unwrap();
    assert_eq!(l.switches.frame_blend, FrameBlend::Ai);
    assert!(l.effects().is_none_or(|fx| fx.groups().count() == 0), "no Flow Retime appears");
    assert!(matches!(&back.item(item).unwrap().kind, ItemKind::Footage(f) if f.dedup.as_ref().is_some_and(|m| m.timed)));
    let mut s2 = Session { project: Arc::new(back), footage: Arc::new(TwosOverPan), ..Default::default() };
    s2.footage = Arc::new(TwosOverPan);
    for i in [0i64, 1, 2, 5, 11, 20] {
        let t = FrameRate::FPS_24.tick_of(i);
        let a = s.render(cid, t, effectcraft_render::RenderOpts::default());
        let b = s2.render(cid, t, effectcraft_render::RenderOpts::default());
        assert_eq!(a.data, b.data, "frame {i}");
    }
}

/// New Composition from Kept Frames: one frame per drawing at the drawing rate (24 fps on
/// twos → 12 fps), lasting as long as the clip; the original is untouched; one undo step.
#[test]
fn kept_frames_comp_plays_one_frame_per_drawing_in_real_time() {
    let (mut s, cid, lid, item) = setup();
    // Without a dead-frame map it says what to do.
    let e = s.execute("footage.keptFramesComp", json!({})).unwrap_err().to_string();
    assert!(e.contains("run Remove Dead Frames first"), "{e}");
    s.execute("footage.removeDeadFrames", json!({"method": "cadence", "wait": true})).unwrap();
    let orig = footage(&s, item);
    assert_eq!(orig.dedup.as_ref().unwrap().kept, (0..12).map(|i| i * 2).collect::<Vec<u32>>());
    let before = s.project.clone();
    let main = s.project.comp(cid).unwrap().clone();
    let r = s.execute("footage.keptFramesComp", json!({"layer": lid.0})).unwrap();
    assert_eq!((r["frameRate"].as_f64(), r["frames"].as_u64(), r["step"].as_u64()), (Some(12.0), Some(12), Some(2)), "{r}");
    assert!(r.get("approximate").is_none(), "{r}");
    assert!((r["duration"].as_f64().unwrap() - 1.0).abs() < 1e-9, "real-time length: {r}");
    let (kc, copy) = (ItemId(r["comp"].as_u64().unwrap()), ItemId(r["item"].as_u64().unwrap()));
    let comp = s.project.comp(kc).unwrap().clone();
    assert_eq!((comp.frame_rate, comp.duration, comp.enable_frame_blending), (FrameRate::new(12, 1), Tick::from_seconds_f64(1.0), false));
    assert_eq!(comp.layers.len(), 1);
    let l = &comp.layers[0];
    assert_eq!((l.switches.audio, l.switches.frame_blend, l.out_point), (false, FrameBlend::Off, Tick::from_seconds_f64(1.0)));
    let f = footage(&s, copy);
    let m = f.dedup.as_ref().unwrap();
    assert!(!m.timed);
    assert_eq!((m.kept.clone(), f.frame_rate, f.native_rate), (orig.dedup.as_ref().unwrap().kept.clone(), FrameRate::new(12, 1), Some(FrameRate::FPS_24)));
    assert_eq!(f.play_duration(), Tick::from_seconds_f64(1.0));
    // Frame k of the new comp is drawing k (the bar at x = 10 + 25·k), each shown once.
    for k in 0..12u32 {
        let img = s.render(kc, FrameRate::new(12, 1).tick_of(i64::from(k)), effectcraft_render::RenderOpts::default());
        let px = |x: u32| img.data[(90 * 320 + x) as usize];
        assert!((px(10 + 25 * k + 12)[0] - 0.9).abs() < 2e-3, "frame {k}: {:?}", px(10 + 25 * k + 12));
        if k < 11 {
            assert!((px(10 + 25 * (k + 1) + 12)[0] - 0.2).abs() < 2e-3, "frame {k} shows only drawing {k}");
        }
    }
    // The original footage and composition are untouched.
    assert_eq!(footage(&s, item), orig);
    assert_eq!(*s.project.comp(cid).unwrap(), main);
    // One undo step removes the copy and the composition.
    assert_eq!(s.history.undo.last().map(|(n, _)| n.as_str()), Some("New Timeline from Kept Frames"));
    s.execute("edit.undo", json!({})).unwrap();
    assert!(Arc::ptr_eq(&s.project, &before) || *s.project == *before);
    assert!(s.project.item(kc).is_none() && s.project.item(copy).is_none());
}

/// Drawings that don't all last the map's step (some threes among twos): the map's step
/// sets the rate and the result says the timing is approximate; the Project panel's selection
/// picks the footage.
#[test]
fn kept_frames_comp_of_mixed_cadence_is_approximate() {
    let (mut s, _, _, item) = setup();
    s.edit("Remove Dead Frames", None, |p, _| {
        if let Some(ItemKind::Footage(f)) = p.item_mut(item).map(|i| &mut i.kind) {
            let kept = vec![0, 2, 5, 7, 9, 12, 14, 16, 19, 21];
            f.dedup = Some(effectcraft_project::DedupMap { kept, total: 24, method: "cadence".into(), sensitivity: 2.0, timed: true, packed_from: None });
        }
        Ok(())
    })
    .unwrap();
    s.state.selected_layers.clear();
    s.state.project_selection = vec![item];
    let r = s.execute("footage.keptFramesComp", json!({})).unwrap();
    assert_eq!((r["frameRate"].as_f64(), r["frames"].as_u64(), r["approximate"].as_bool()), (Some(12.0), Some(10), Some(true)), "{r}");
    assert!(r["note"].as_str().unwrap().contains("approximate"), "{r}");
    // A similarity map without a step uses its commonest gap.
    let m = effectcraft_project::DedupMap { kept: vec![0, 3, 6, 9], total: 12, method: "vmaf".into(), sensitivity: 2.0, timed: false, packed_from: None };
    assert_eq!(effectcraft_engine::commands::ai_retime::drawing_step(&m), (3, true));
}

/// Review — Layer ▸ Time ▸ New Composition from Kept Frames copies the selected layer's
/// footage, not footage the Project panel selected earlier (an import leaves the new item
/// selected there); without the Layer menu's `from` the Project panel's selection still comes
/// first.
#[test]
fn kept_frames_comp_from_the_layer_menu_uses_the_selected_layer() {
    let (mut s, cid, lid, item) = setup();
    let other = s
        .edit("other", None, |p, _| {
            let f = Footage { path: "other.mov".into(), ..footage_of(p, item) };
            Ok(p.add_item("other", Label::Aqua, None, ItemKind::Footage(f)))
        })
        .unwrap();
    s.execute("footage.removeDeadFrames", json!({"items": [item.0, other.0], "method": "cadence", "wait": true})).unwrap();
    // The main comp open, its layer of `item` selected, `other` selected in the Project panel.
    let reset = |s: &mut Session| {
        s.execute("edit.undo", json!({})).unwrap();
        s.open_comp(cid);
        s.state.selected_layers = vec![lid];
        s.state.project_selection = vec![other];
    };
    s.state.project_selection = vec![other];
    let entries = effectcraft_engine::menus::entries();
    let (path, e) = entries.iter().find(|(_, e)| e.command == "footage.keptFramesComp").unwrap();
    assert_eq!(path.join(" > "), "Clip > Speed");
    let copied = |s: &Session, r: &serde_json::Value| footage(s, ItemId(r["item"].as_u64().unwrap())).path;
    let r = s.execute("footage.keptFramesComp", e.params_or_empty()).unwrap();
    assert_eq!(copied(&s, &r), "twos.mov", "{r}");
    reset(&mut s);
    let r = s.execute("footage.keptFramesComp", json!({})).unwrap();
    assert_eq!(copied(&s, &r), "other.mov", "{r}");
    // No layer of video selected: the Layer menu's run says so.
    reset(&mut s);
    s.state.selected_layers.clear();
    let e = s.execute("footage.keptFramesComp", e.params_or_empty()).unwrap_err().to_string();
    assert!(e.contains("select a layer of video footage"), "{e}");
}

fn footage_of(p: &effectcraft_project::Project, item: ItemId) -> Footage {
    match &p.item(item).unwrap().kind {
        ItemKind::Footage(f) => f.clone(),
        _ => panic!("not footage"),
    }
}

/// Review — the kept-frames copy is marked (saved and loaded; older projects load
/// without it). New Composition from Kept Frames on the copy reuses it at its rate (not halved
/// again), Remove Dead Frames refuses it, and Restore Dead Frames puts it back at its own rate:
/// every file frame at real speed, the layers refitted, a user's own conform kept.
#[test]
fn a_kept_frames_copy_is_marked_and_restores_to_real_speed() {
    let (mut s, _, lid, item) = setup();
    // The user conformed the file (30 fps) to 24 fps before removing the dead frames.
    s.edit("conform", None, |p, _| {
        if let Some(ItemKind::Footage(f)) = p.item_mut(item).map(|i| &mut i.kind) {
            f.native_rate = Some(FrameRate::FPS_30);
        }
        Ok(())
    })
    .unwrap();
    s.execute("footage.removeDeadFrames", json!({"method": "cadence", "wait": true})).unwrap();
    let r = s.execute("footage.keptFramesComp", json!({"layer": lid.0})).unwrap();
    let (kc, copy) = (ItemId(r["comp"].as_u64().unwrap()), ItemId(r["item"].as_u64().unwrap()));
    let f = footage(&s, copy);
    assert_eq!(f.dedup.as_ref().unwrap().packed_from, Some(FrameRate::FPS_24));
    assert_eq!((f.frame_rate, f.native_rate), (FrameRate::new(12, 1), Some(FrameRate::FPS_30)));
    // Saved and loaded with the marker; a map saved without one loads unmarked.
    let text = serde_json::to_string(&*s.project).unwrap();
    assert!(text.contains("\"packedFrom\""));
    let back: effectcraft_project::Project = serde_json::from_str(&text).unwrap();
    assert_eq!(back, *s.project);
    let old: effectcraft_project::DedupMap = serde_json::from_str(r#"{"kept":[0,2],"total":4,"method":"cadence","sensitivity":2.0,"timed":true}"#).unwrap();
    assert_eq!(old.packed_from, None);
    // On the copy: a composition holding the copy as it is, at its 12 fps and 1 s.
    let items = s.project.items.len();
    let r = s.execute("footage.keptFramesComp", json!({"item": copy.0})).unwrap();
    assert_eq!((r["item"].as_u64(), r["frameRate"].as_f64(), r["duration"].as_f64()), (Some(copy.0), Some(12.0), Some(1.0)), "{r}");
    assert_eq!(s.project.items.len(), items + 1, "a composition, no second copy");
    assert_eq!(s.project.item(ItemId(r["comp"].as_u64().unwrap())).unwrap().name, "twos Kept Frames");
    s.execute("edit.undo", json!({})).unwrap();
    // Remove Dead Frames refuses it.
    let e = s.execute("footage.removeDeadFrames", json!({"items": [copy.0], "wait": true})).unwrap_err().to_string();
    assert!(e.contains("is a kept-frames copy: Remove Dead Frames on the original"), "{e}");
    // Restore Dead Frames: back at 24 fps (the user's 30 fps conform kept), every file frame for
    // 1 s, its layer refitted.
    s.execute("footage.restoreDeadFrames", json!({"items": [copy.0]})).unwrap();
    let f = footage(&s, copy);
    assert_eq!((f.dedup.clone(), f.frame_rate, f.native_rate), (None, FrameRate::FPS_24, Some(FrameRate::FPS_30)));
    assert_eq!((f.duration, f.play_duration()), (Tick::from_seconds_f64(1.0), Tick::from_seconds_f64(1.0)));
    assert_eq!(s.project.comp(kc).unwrap().layers[0].out_point, Tick::from_seconds_f64(1.0));
}

/// Review — a copy of footage that wasn't conformed restores to no conform at all.
#[test]
fn restoring_a_kept_frames_copy_clears_its_own_conform() {
    let (mut s, _, lid, _) = setup();
    s.execute("footage.removeDeadFrames", json!({"method": "cadence", "wait": true})).unwrap();
    let r = s.execute("footage.keptFramesComp", json!({"layer": lid.0})).unwrap();
    let copy = ItemId(r["item"].as_u64().unwrap());
    s.execute("footage.restoreDeadFrames", json!({"items": [copy.0]})).unwrap();
    let f = footage(&s, copy);
    assert_eq!((f.dedup, f.frame_rate, f.native_rate, f.duration), (None, FrameRate::FPS_24, None, Tick::from_seconds_f64(1.0)));
    // Its Remove Dead Frames works again, at the file's rate.
    let r = s.execute("footage.removeDeadFrames", json!({"items": [copy.0], "method": "cadence", "wait": true})).unwrap();
    assert_eq!(r["items"][0]["kept"], 12, "{r}");
}

/// `effectcraft_retime`'s analyses end with the text the render queue treats as a
/// user cancel.
#[test]
fn the_retime_crates_cancel_text_is_the_render_queues() {
    assert_eq!(effectcraft_retime::CANCELLED, effectcraft_engine::render_queue::CANCELLED);
}

//! Flow Retime's effect-level tests (a host stub; the renderer's side is
//! `effectcraft-render`'s `tests_flow_host` and `tests_flow_retime`).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::sync::Mutex;

use effectcraft_keyframe::Value;
use effectcraft_raster::Image;

use super::*;
use crate::{EffectEnv, EffectHost, LayerPixels, run_fx};

/// Implements only the required methods.
struct Bare;

impl EffectHost for Bare {
    fn layer(&self, _: u64, _: bool) -> Option<LayerPixels> {
        None
    }
    fn audio(&self, _: u64, _: f64, _: usize, _: u32) -> Option<Vec<f32>> {
        None
    }
}

#[test]
fn host_defaults_are_none() {
    let _turn = crate::flow_lib::tests::turn(); // fix-flaky 18 — the flow library's tiers and counters are shared
    let h = Bare;
    assert!(h.source_position(0.5).is_none());
    assert!(h.self_frame(3, 0).is_none());
    assert!(h.ai_inbetween(3, 4, 0.5, &InbetweenOpts::default()).is_none());
    assert_eq!(h.drawings(), DrawingsState::EveryFrame);
    assert!(h.source_frame_at_seconds(1.0).is_none());
}

/// A layer of 48 frames at 24 fps whose timing lands at `frame`; source frame `k` is a flat red
/// of `k / 100`, an in-between `a → b` at `w` a red of `a / 100 + w / 1000` (green 1 marks it).
/// Records what the effect asked.
struct Stub {
    frame: f64,
    frames: i64,
    /// `ai_inbetween` answers (false: `None`, as a host without frame access).
    ai: bool,
    asked: Mutex<Vec<String>>,
    /// What `drawings()` answers.
    drawings: DrawingsState,
}

impl Stub {
    fn at(frame: f64) -> Stub {
        Stub { frame, frames: 48, ai: true, asked: Mutex::new(vec![]), drawings: DrawingsState::EveryFrame }
    }
    fn asked(&self) -> Vec<String> {
        self.asked.lock().unwrap().clone()
    }
}

fn flat(r: f32, g: f32) -> Buf {
    Buf { img: Image::filled(4, 2, [r, g, 0.0, 1.0]), offset: [0.0; 2], scale: 1.0, draw_scale: 1.0 }
}

impl EffectHost for Stub {
    fn layer(&self, _: u64, _: bool) -> Option<LayerPixels> {
        None
    }
    fn audio(&self, _: u64, _: f64, _: usize, _: u32) -> Option<Vec<f32>> {
        None
    }
    fn source_position(&self, _: f64) -> Option<SourcePos> {
        Some(SourcePos { frame: self.frame, rate: 24.0, frames: self.frames, id: 7, precomp: false })
    }
    fn self_frame(&self, frame: i64, effects: usize) -> Option<Buf> {
        self.asked.lock().unwrap().push(format!("frame {frame} {effects}"));
        Some(flat(frame as f32 / 100.0, 0.0))
    }
    fn ai_inbetween(&self, a: i64, b: i64, w: f32, opts: &InbetweenOpts) -> Option<Buf> {
        let near = if opts.near == [None, None] { String::new() } else { format!(" near {:?}", opts.near) };
        self.asked.lock().unwrap().push(format!("ai {a} {b} {w} {:?} {:?}{near}", opts.model, opts.cut_guard));
        self.ai.then(|| flat(a as f32 / 100.0 + w / 1000.0, 1.0))
    }
    fn drawings(&self) -> DrawingsState {
        self.drawings.clone()
    }
}

fn defaults() -> Params {
    let s = crate::find(ID).unwrap();
    Params { values: s.params.iter().map(|p| (p.id.to_string(), p.default.clone())).collect() }
}

fn with(vals: &[(&str, Value)]) -> Settings {
    let mut pr = defaults();
    for (k, v) in vals {
        assert!(pr.values.contains_key(*k), "unknown param {k}");
        pr.values.insert(k.to_string(), v.clone());
    }
    settings(&pr)
}

fn red(b: &Buf) -> f32 {
    b.img.get(0, 0)[0]
}

/// Saved instances store popup indices: the lists only grow at the end (except the Neural Model list, remapped by label).
#[test]
fn enum_lists_are_append_only() {
    let _turn = crate::flow_lib::tests::turn(); // fix-flaky 18 — the flow library's tiers and counters are shared
    const TIME: [&str; 3] = ["Layer timing", "Speed", "Source Frame"];
    const INTERP: [&str; 5] = ["Hold", "Blend", "Neural", "Motion Weighted", "Cel Synth"]; // The last two
    const QUALITY: [&str; 3] = ["Draft", "Good", "Best"]; // Best appended
    const NFLOWS: [&str; 2] = ["Model's own", "Fused"];
    const MODELS: [&str; 3] = ["rife4.22", "rife4.25", "gmfss-union"]; // Ten RIFE versions deleted (migrate remaps old saves)
    const CUTS: [&str; 3] = ["Auto", "On", "Off"];
    const DRAW: [&str; 6] = ["Every frame", "Auto", "On 2's", "On 3's", "On 4's", "Per region"]; // Per region
    const FOLLOWS: [&str; 3] = ["Whole frame", "Box", "Matte layer"];
    const SHOWS: [&str; 7] = ["Result", "Drawings Only", "Lines", "Segments", "Warp", "Confidence", "Flow"]; // Lines, Segments; through Flow
    const PREPS: [&str; 3] = ["None", "Edge", "Lines"];
    assert_eq!(&TRACKING_PREPS[..PREPS.len()], PREPS);
    assert_eq!(&SHOW[..2], ["Result", "Drawings Only"], "0500's list is a prefix");
    assert_eq!(&DRAWINGS[..DRAW.len()], DRAW);
    assert_eq!(&FOLLOW[..FOLLOWS.len()], FOLLOWS);
    assert_eq!(&SHOW[..SHOWS.len()], SHOWS);
    assert_eq!(&TIME_MODES[..TIME.len()], TIME);
    assert_eq!(&INTERPS[..INTERP.len()], INTERP);
    assert_eq!(&QUALITIES[..QUALITY.len()], QUALITY);
    assert_eq!(&NEURAL_FLOWS[..NFLOWS.len()], NFLOWS);
    let ids: Vec<&str> = NEURAL_MODELS.iter().map(|m| m.0).collect();
    assert_eq!(&ids[..MODELS.len()], MODELS);
    assert_eq!(&HOLD_AT_CUTS[..CUTS.len()], CUTS);
    // The spec's popups are those lists (the model popup with Auto first).
    let spec = crate::find(ID).unwrap();
    let options = |id: &str| match &spec.params.iter().find(|p| p.id == id).unwrap().ui {
        effectcraft_project::ParamUi::Popup { options } => options.clone(),
        ui => panic!("{id}: {ui:?}"),
    };
    assert_eq!(options("time"), TIME_MODES);
    assert_eq!(options("interp"), INTERPS);
    assert_eq!(options("holdAtCuts"), HOLD_AT_CUTS);
    assert_eq!(options("drawings"), DRAWINGS);
    assert_eq!(options("follow"), FOLLOW);
    assert_eq!(options("show"), SHOW);
    assert_eq!(options("quality"), QUALITIES);
    assert_eq!(options("neuralFlow"), NEURAL_FLOWS);
    assert_eq!(options("smears"), SMEARS);
    assert_eq!(&TIMINGS[..2], ["Smooth", "Keep drawn feel"]);
    assert_eq!(options("timing"), TIMINGS);
    // Override.
    assert_eq!(&OVERRIDES[..6], ["Auto", "Hold", "Blend", "Motion Weighted", "Cel Synth", "Neural"]);
    assert_eq!(options("override"), OVERRIDES);
    let models = options("neuralModel");
    assert_eq!(models[0], "Auto");
    assert_eq!(models[1..], NEURAL_MODELS.iter().map(|m| m.1.to_string()).collect::<Vec<_>>());
    // New instances: Layer timing, Neural, Auto, Auto.
    assert_eq!(
        settings(&defaults()),
        Settings {
            time: TimeMode::Layer,
            speed: 100.0,
            source_frame: 0.0,
            interp: Interp::Neural,
            model: None,
            cut_guard: None,
            drawings_only: false,
            quality: Quality::Good,
            hold_below: 0.35,
            fused_flow: false,
            prep: effectcraft_flow::Prep::LinesAnchored, // Lines
            cel_view: None,
            line_layer: true,
            palette_snap: 12.0,
            auto_rigidity: 50.0,
            show_warp: false,
            smear_blend: false,
            protect_overlays: true,
            keep_drawn: false,
            fixes: None,
            guides: None,
            layers: Default::default(),
            show_confidence: false,
            overridden: false,
            motion_blur: None,
            show_flow: false,
        }
    );
    assert_eq!(spec.category, "Time");
    // Motion Weighted / Cel Synth run on the GPU compositor (the badge).
    assert!(spec.gpu, "in GPU_EFFECTS");
}

#[test]
fn settings_read_the_popups() {
    let _turn = crate::flow_lib::tests::turn(); // fix-flaky 18 — the flow library's tiers and counters are shared
    let s = with(&[("neuralModel", Value::Enum(2)), ("holdAtCuts", Value::Enum(1)), ("interp", Value::Enum(1)), ("time", Value::Enum(2))]);
    assert_eq!((s.model, s.cut_guard, s.interp, s.time), (Some("rife4.25"), Some(true), Interp::Blend, TimeMode::SourceFrame));
    assert_eq!(with(&[("holdAtCuts", Value::Enum(2))]).cut_guard, Some(false));
    // Indices from a later version (appended entries) take the defaults.
    let s = with(&[("neuralModel", Value::Enum(99)), ("interp", Value::Enum(7)), ("time", Value::Enum(9)), ("holdAtCuts", Value::Enum(9))]);
    assert_eq!((s.model, s.interp, s.time, s.cut_guard), (None, Interp::Neural, TimeMode::Layer, None));
    // The new modes, Quality and Hold Below Confidence; an old instance without
    // them reads the defaults, and Neural (index 2) stays Neural.
    let s = with(&[("interp", Value::Enum(3)), ("quality", Value::Enum(0)), ("holdBelow", Value::Scalar(0.5))]);
    assert_eq!((s.interp, s.quality, s.hold_below), (Interp::MotionWeighted, Quality::Draft, 0.5));
    assert_eq!(with(&[("interp", Value::Enum(4))]).interp, Interp::CelSynth);
    let mut old = defaults();
    old.values.remove("quality");
    old.values.remove("holdBelow");
    old.values.insert("interp".into(), Value::Enum(2));
    let s = settings(&old);
    assert_eq!((s.interp, s.quality, s.hold_below), (Interp::Neural, Quality::Good, 0.35));
    assert_eq!(with(&[("holdBelow", Value::Scalar(7.0))]).hold_below, 1.0, "clamped");
    // Best (index 2) and Neural Flow ▸ Fused; an old instance has neither.
    assert_eq!(with(&[("quality", Value::Enum(2))]).quality, Quality::Best);
    assert_eq!(with(&[("quality", Value::Enum(9))]).quality, Quality::Good);
    assert!(with(&[("neuralFlow", Value::Enum(1))]).inbetween_opts().fused);
    old.values.remove("neuralFlow");
    assert!(!settings(&old).fused_flow);
    let o = with(&[("neuralModel", Value::Enum(3)), ("holdAtCuts", Value::Enum(2))]).inbetween_opts();
    assert_eq!(o, InbetweenOpts { model: Some("gmfss-union".into()), cut_guard: Some(false), near: [None, None], fused: false, guides: None });
}

#[test]
fn positions_follow_the_time_mode_and_clamp() {
    let _turn = crate::flow_lib::tests::turn(); // fix-flaky 18 — the flow library's tiers and counters are shared
    let sp = |frame: f64| SourcePos { frame, rate: 24.0, frames: 48, id: 1, precomp: false };
    let layer = with(&[]);
    let close = |got: Option<(i64, f64)>, want: (i64, f64)| {
        let (i, w) = got.unwrap();
        assert!(i == want.0 && (w - want.1).abs() < 1e-9, "{got:?} vs {want:?}");
    };
    // Layer timing: where the layer's timing lands.
    close(position(0.3, &layer, &sp(3.25), 60.0), (3, 0.25));
    close(position(0.3, &layer, &sp(12.0), 60.0), (12, 0.0));
    // Float noise next to a whole frame is that frame.
    close(position(0.3, &layer, &sp(3.0 - 1e-9), 60.0), (3, 0.0));
    // Clamped: before the start the first frame, past the end the last one (no pair).
    close(position(0.3, &layer, &sp(-2.5), 60.0), (0, 0.0));
    close(position(0.3, &layer, &sp(47.5), 60.0), (47, 0.0));
    close(position(0.3, &layer, &sp(99.0), 60.0), (47, 0.0));
    // Speed 50 %: layer time 1.02 s shows source 0.51 s = frame 12.24 (Time Remap ignored).
    let half = with(&[("time", Value::Enum(1)), ("speed", Value::Scalar(50.0))]);
    close(position(1.02, &half, &sp(30.0), 60.0), (12, 0.24));
    // Speed −100 %: before the start, so the first frame holds.
    let back = with(&[("time", Value::Enum(1)), ("speed", Value::Scalar(-100.0))]);
    close(position(1.0, &back, &sp(30.0), 60.0), (0, 0.0));
    // Source Frame 30 in a 60 fps comp: source 0.5 s = frame 12, whatever the time.
    let src = with(&[("time", Value::Enum(2)), ("sourceFrame", Value::Scalar(30.0))]);
    close(position(1.7, &src, &sp(30.0), 60.0), (12, 0.0));
    let src = with(&[("time", Value::Enum(2)), ("sourceFrame", Value::Scalar(35.0))]);
    close(position(0.0, &src, &sp(30.0), 60.0), (14, 0.0));
    // No frames, or not a number: nothing.
    assert!(position(0.3, &layer, &SourcePos { frames: 0, ..sp(1.0) }, 60.0).is_none());
    assert!(position(0.3, &layer, &sp(f64::NAN), 60.0).is_none());
}

#[test]
fn layers_without_source_frames_pass_through() {
    let _turn = crate::flow_lib::tests::turn(); // fix-flaky 18 — the flow library's tiers and counters are shared
    let img = Image::filled(4, 2, [0.3, 0.2, 0.1, 1.0]);
    let out = run_fx(ID, &[], img.clone(), 0.5, EffectEnv { host: Some(&Bare), ..Default::default() });
    assert_eq!(out.img.data, img.data, "no source position: the input");
    let out = run_fx(ID, &[], img.clone(), 0.5, EffectEnv::default());
    assert_eq!(out.img.data, img.data, "no host: the input");
}

#[test]
fn each_interp_mode_asks_the_host_for_its_frames() {
    let _turn = crate::flow_lib::tests::turn(); // fix-flaky 18 — the flow library's tiers and counters are shared
    let img = Image::filled(4, 2, [0.9, 0.9, 0.9, 1.0]);
    let run = |h: &Stub, interp: u32, model: u32| {
        run_fx(ID, &[("interp", Value::Enum(interp)), ("neuralModel", Value::Enum(model))], img.clone(), 0.5, EffectEnv { host: Some(h), ..Default::default() })
    };
    // Hold: the frame at or before the position, read with no effects.
    let h = Stub::at(5.75);
    assert!((red(&run(&h, 0, 0)) - 0.05).abs() < 1e-6);
    assert_eq!(h.asked(), ["frame 5 0"]);
    // Blend: the two frames cross-faded.
    let h = Stub::at(5.75);
    assert!((red(&run(&h, 1, 0)) - (0.05 + 0.75 * 0.01)).abs() < 1e-6);
    assert_eq!(h.asked(), ["frame 5 0", "frame 6 0"]);
    // Neural: the in-between of (5, 6), Auto = no model of its own.
    let h = Stub::at(5.75);
    let out = run(&h, 2, 0);
    assert!((red(&out) - (0.05 + 0.75 / 1000.0)).abs() < 1e-6 && out.img.get(0, 0)[1] == 1.0);
    assert_eq!(h.asked(), ["ai 5 6 0.75 None None"]);
    // An explicit model goes with the request.
    let h = Stub::at(5.75);
    run(&h, 2, 2);
    assert_eq!(h.asked(), ["ai 5 6 0.75 Some(\"rife4.25\") None"]);
    // On a whole frame every mode holds it: no in-between, no pair.
    for interp in 0..5 {
        // Motion Weighted and Cel Synth too
        let h = Stub::at(9.0);
        assert!((red(&run(&h, interp, 0)) - 0.09).abs() < 1e-6);
        assert_eq!(h.asked(), ["frame 9 0"], "interp {interp}");
    }
    // A host that can't make the in-between: the frame holds.
    let h = Stub { ai: false, ..Stub::at(5.75) };
    assert!((red(&run(&h, 2, 0)) - 0.05).abs() < 1e-6);
    assert_eq!(h.asked(), ["ai 5 6 0.75 None None", "frame 5 0"]);
}

/// Playing backwards asks for the same pairs as playing forwards (lower frame first).
#[test]
fn pairs_put_the_lower_frame_first() {
    let _turn = crate::flow_lib::tests::turn(); // fix-flaky 18 — the flow library's tiers and counters are shared
    let img = Image::filled(4, 2, [0.0; 4]);
    let mut seen = vec![];
    for frame in [7.25, 6.5, 5.75] {
        let h = Stub::at(frame);
        run_fx(ID, &[], img.clone(), 0.0, EffectEnv { host: Some(&h), ..Default::default() });
        seen.extend(h.asked());
    }
    assert_eq!(seen, ["ai 7 8 0.25 None None", "ai 6 7 0.5 None None", "ai 5 6 0.75 None None"]);
}

#[test]
fn flow_retime_is_also_listed_under_ai() {
    let _turn = crate::flow_lib::tests::turn(); // fix-flaky 18 — the flow library's tiers and counters are shared
    assert_eq!(also_listed("AI").collect::<Vec<_>>(), [ID]);
    assert_eq!(also_listed("Time").count(), 0, "its own category lists it already");
    assert_eq!(crate::find(ID).unwrap().category, "Time");
}

// ---------------------------------------------------------------- Drawings

/// The Drawings group's settings: Auto, First Drawing automatic, Keep Extra on, Whole frame by
/// default; the popups and First Drawing read as set.
#[test]
fn drawings_settings_read_the_group() {
    let _turn = crate::flow_lib::tests::turn(); // fix-flaky 18 — the flow library's tiers and counters are shared
    let d = drawings_settings(&defaults());
    assert_eq!(d, DrawingsSettings { mode: DrawingsMode::Auto, first: None, keep_extra: true, follow: Follow::Whole, matte: None, regions: false });
    let mut pr = defaults();
    for (k, v) in [("drawings", Value::Enum(3)), ("firstDrawing", Value::Scalar(7.4)), ("keepExtra", Value::Bool(false)), ("follow", Value::Enum(1))] {
        pr.values.insert(k.into(), v);
    }
    let d = drawings_settings(&pr);
    assert_eq!(d, DrawingsSettings { mode: DrawingsMode::Step(3), first: Some(7), keep_extra: false, follow: Follow::Box, matte: None, regions: false });
    assert_eq!(d.step(), Some(3));
    pr.values.insert("drawings".into(), Value::Enum(0));
    assert_eq!(drawings_settings(&pr).mode, DrawingsMode::EveryFrame);
    pr.values.insert("drawings".into(), Value::Enum(9));
    assert_eq!(drawings_settings(&pr).mode, DrawingsMode::Auto, "a later version's entry");
    // Per region: found like Auto (no set step).
    pr.values.insert("drawings".into(), Value::Enum(DRAWINGS_PER_REGION));
    assert_eq!((drawings_settings(&pr).mode, drawings_settings(&pr).step()), (DrawingsMode::PerRegion, None));
    // The box params exist, keyed by their group path.
    let spec = crate::find(ID).unwrap();
    for id in ["followBox/center", "followBox/size"] {
        assert!(spec.params.iter().any(|p| p.id == id), "{id}");
    }
}

/// Between kept drawings: the pair, the weight over the drawing gap and the drawings on each
/// side; a drawing itself holds; past the last one it holds; before the first, nothing.
#[test]
fn drawing_pairs_span_the_gap_between_drawings() {
    let _turn = crate::flow_lib::tests::turn(); // fix-flaky 18 — the flow library's tiers and counters are shared
    let kept = [2u32, 4, 6, 9];
    assert_eq!(drawing_pair(&kept, 1.5), None, "before the first drawing");
    assert_eq!(drawing_pair(&kept, 4.0), Some(Shown::Frame(4)));
    assert_eq!(drawing_pair(&kept, 5.0), Some(Shown::Pair { a: 4, b: 6, w: 0.5, near: [Some(2), Some(9)] }));
    assert_eq!(drawing_pair(&kept, 2.5), Some(Shown::Pair { a: 2, b: 4, w: 0.25, near: [None, Some(6)] }));
    assert_eq!(drawing_pair(&kept, 7.5), Some(Shown::Pair { a: 6, b: 9, w: 0.5, near: [Some(4), None] }));
    assert_eq!(drawing_pair(&kept, 12.0), Some(Shown::Frame(9)), "after the last drawing it holds");
    assert_eq!(drawing_pair(&[], 3.0), None);
    assert_eq!(drawing_pair(&kept, f64::NAN), None);
    // Exact: every inner gap equals the step.
    assert!(Drawings::new(vec![0, 1, 3, 5, 7, 8], 2).exact);
    assert!(!Drawings::new(vec![0, 2, 5, 7], 2).exact);
}

/// With the drawings ready, every mode works between drawings: Hold shows the drawing at or
/// before the position, Blend mixes the two drawings, Neural asks for the (drawing, next drawing)
/// pair with the drawings on each side; inside a drawing nothing is asked. Pending and Every
/// frame work between frames.
#[test]
fn each_interp_mode_works_between_drawings() {
    let _turn = crate::flow_lib::tests::turn(); // fix-flaky 18 — the flow library's tiers and counters are shared
    let img = Image::filled(4, 2, [0.9, 0.9, 0.9, 1.0]);
    let twos = DrawingsState::Ready(std::sync::Arc::new(Drawings::new((0..48).step_by(2).collect(), 2)));
    let run = |h: &Stub, interp: u32| run_fx(ID, &[("interp", Value::Enum(interp))], img.clone(), 0.5, EffectEnv { host: Some(h), ..Default::default() });
    let at = |frame: f64| Stub { drawings: twos.clone(), ..Stub::at(frame) };
    // Position 5.5 lies between drawings 4 and 6: 3/4 of the way.
    let h = at(5.5);
    assert!((red(&run(&h, 0)) - 0.04).abs() < 1e-6);
    assert_eq!(h.asked(), ["frame 4 0"]);
    let h = at(5.5);
    assert!((red(&run(&h, 1)) - (0.04 + 0.75 * 0.02)).abs() < 1e-6);
    assert_eq!(h.asked(), ["frame 4 0", "frame 6 0"]);
    let h = at(5.5);
    run(&h, 2);
    assert_eq!(h.asked(), ["ai 4 6 0.75 None None near [Some(2), Some(8)]"]);
    // On a drawing: held, no request.
    for interp in 0..5 {
        // Motion Weighted and Cel Synth too
        let h = at(6.0);
        run(&h, interp);
        assert_eq!(h.asked(), ["frame 6 0"], "interp {interp}");
    }
    // Pending: between frames, as Every frame.
    let h = Stub { drawings: DrawingsState::Pending, ..Stub::at(5.5) };
    run(&h, 2);
    assert_eq!(h.asked(), ["ai 5 6 0.5 None None"]);
    // Drawings ▸ Every frame never asks the host for drawings.
    let h = at(5.5);
    run_fx(ID, &[("interp", Value::Enum(2)), ("drawings", Value::Enum(0))], img.clone(), 0.5, EffectEnv { host: Some(&h), ..Default::default() });
    assert_eq!(h.asked(), ["ai 5 6 0.5 None None"]);
}

/// Speed / Source Frame count in the frames the host maps source seconds to (a timed
/// duplicate-frame map's drawings), not seconds × rate.
#[test]
fn speed_mode_asks_the_host_for_its_frame_position() {
    let _turn = crate::flow_lib::tests::turn(); // fix-flaky 18 — the flow library's tiers and counters are shared
    let s = with(&[("time", Value::Enum(1)), ("speed", Value::Scalar(50.0))]);
    let sp = SourcePos { frame: 0.0, rate: 24.0, frames: 48, id: 1, precomp: false };
    // 1 s of layer time at 50 %: 0.5 source seconds = frame 12 at 24 fps, or 3.5 through the host.
    let (i, w) = position(1.0, &s, &sp, 24.0).unwrap();
    assert_eq!((i, w), (12, 0.0));
    let (i, w) = position_at(1.0, &s, &sp, 24.0, |secs| Some(secs * 7.0)).unwrap();
    assert!(i == 3 && (w - 0.5).abs() < 1e-9, "{i} {w}");
}

// ---------------------------------------------------------------- drawings controls

/// Follow ▸ Matte layer reads the layer parameter; Show reads its popup (and a later version's
/// entry shows the result).
#[test]
fn follow_matte_and_show_read_their_params() {
    let _turn = crate::flow_lib::tests::turn(); // fix-flaky 18 — the flow library's tiers and counters are shared
    let mut pr = defaults();
    pr.values.insert("follow".into(), Value::Enum(2));
    pr.values.insert("followMatte".into(), Value::Layer(Some(7)));
    let d = drawings_settings(&pr);
    assert_eq!((d.follow, d.matte), (Follow::Matte, Some(7)));
    pr.values.insert("followMatte".into(), Value::Layer(None));
    assert_eq!(drawings_settings(&pr).matte, None);
    assert!(!settings(&defaults()).drawings_only, "Result by default");
    assert!(with(&[("show", Value::Enum(1))]).drawings_only);
    assert!(!with(&[("show", Value::Enum(9))]).drawings_only);
}

/// Show ▸ Drawings Only shows the kept drawing at or before the position whatever Interp says,
/// asks the host for nothing but that frame, and shows the first drawing before the first one.
#[test]
fn drawings_only_shows_kept_drawings_and_makes_no_requests() {
    let _turn = crate::flow_lib::tests::turn(); // fix-flaky 18 — the flow library's tiers and counters are shared
    let img = Image::filled(4, 2, [0.9, 0.9, 0.9, 1.0]);
    let kept = DrawingsState::Ready(std::sync::Arc::new(Drawings::new(vec![2, 4, 6, 9], 2)));
    let run = |h: &Stub, interp: u32| {
        run_fx(ID, &[("interp", Value::Enum(interp)), ("show", Value::Enum(1))], img.clone(), 0.5, EffectEnv { host: Some(h), ..Default::default() })
    };
    let at = |frame: f64| Stub { drawings: kept.clone(), ..Stub::at(frame) };
    for interp in 0..5 {
        // Motion Weighted and Cel Synth too
        // Between drawings 4 and 6: drawing 4.
        let h = at(5.5);
        assert!((red(&run(&h, interp)) - 0.04).abs() < 1e-6, "interp {interp}");
        assert_eq!(h.asked(), ["frame 4 0"], "interp {interp}");
        // On a drawing, past the last one, before the first one.
        for (frame, shown) in [(6.0, 6), (30.5, 9), (0.5, 2)] {
            let h = at(frame);
            run(&h, interp);
            assert_eq!(h.asked(), [format!("frame {shown} 0")], "interp {interp} at {frame}");
        }
    }
    // While the drawings are pending (or Every frame), the frame at or before the position.
    let h = Stub { drawings: DrawingsState::Pending, ..Stub::at(5.5) };
    run(&h, 2);
    assert_eq!(h.asked(), ["frame 5 0"]);
}

/// Effect Controls hides the Follow rows the Follow popup doesn't use.
#[test]
fn the_follow_rows_follow_the_popup() {
    let _turn = crate::flow_lib::tests::turn(); // fix-flaky 18 — the flow library's tiers and counters are shared
    let shown = |param: &str, follow: u32| crate::catalog::param_shown(ID, param, &|id| (id == "follow").then_some(Value::Enum(follow)));
    // Whole frame: neither.
    assert!(shown("follow", 0), "the popup itself always shows");
    assert!(!shown("followMatte", 0) && !shown("followBox", 0) && !shown("followBox/center", 0) && !shown("followBox/size", 0));
    // Box: its rows, not the matte.
    assert!(shown("followBox", 1) && shown("followBox/center", 1) && shown("followBox/size", 1));
    assert!(!shown("followMatte", 1));
    // Matte layer: the matte, not the box.
    assert!(shown("followMatte", 2));
    assert!(!shown("followBox", 2) && !shown("followBox/center", 2));
    // Everything else is always shown.
    for p in ["time", "speed", "interp", "drawings", "firstDrawing", "keepExtra", "show"] {
        for f in 0..3 {
            assert!(shown(p, f), "{p} with Follow {f}");
        }
    }
    // The spec's own paths.
    for ps in specs()[0].params.iter().filter(|p| p.id.starts_with("followBox/")) {
        assert!(shown(ps.id, 1) && !shown(ps.id, 0), "{}", ps.id);
    }
}

/// Tracking Prep: each choice reads back. Lines for new instances
/// (the retime bench's sweeps), None for instances saved in earlier versions (`migrate::legacy_default`).
#[test]
fn tracking_prep_reads_its_popup() {
    let _turn = crate::flow_lib::tests::turn(); // fix-flaky 18 — the flow library's tiers and counters are shared
    use effectcraft_flow::Prep;
    // `base()`: Segment Anchors (on for new instances) is folded into `prep`.
    assert_eq!(settings(&defaults()).prep.base(), Prep::Lines, "new instances");
    let mut old = defaults();
    old.values.remove("trackingPrep");
    assert_eq!(settings(&old).prep.base(), Prep::None, "instances saved before 1250");
    assert_eq!(crate::migrate::legacy_default(ID, "trackingPrep"), Some(Value::Enum(0)), "and opening one writes None");
    assert_eq!(with(&[("trackingPrep", Value::Enum(1))]).prep.base(), Prep::Edge);
    assert_eq!(with(&[("trackingPrep", Value::Enum(2))]).prep.base(), Prep::Lines);
    assert_eq!(with(&[("trackingPrep", Value::Enum(9))]).prep.base(), Prep::None, "a later index");
    assert_eq!(with(&[("show", Value::Enum(2))]).cel_view, Some(CelView::Lines));
    assert_eq!(with(&[("show", Value::Enum(3))]).cel_view, Some(CelView::Segments));
    assert!(!with(&[("show", Value::Enum(3))]).drawings_only);
}

/// Segment Anchors: on for new instances (Good and Best: `Prep::with_anchors`),
/// off for an instance saved before it (the parameter missing, and `migrate::upgrade_instance`
/// writes off), so an old project's Flow Retime keeps its flow key; Draft has none; shown for
/// Motion Weighted and Cel Synth.
#[test]
fn segment_anchors_are_on_for_new_instances_only() {
    let _turn = crate::flow_lib::tests::turn();
    use crate::flow_lib::FlowReq;
    use effectcraft_flow::Prep;
    let size = Some((1920, 1080));
    let new = settings(&defaults());
    assert_eq!(new.prep, Prep::LinesAnchored, "new instances (Tracking Prep ▸ Lines)");
    assert!(effectcraft_flow::FlowOpts::prepped(new.prep).matching.enabled);
    assert_ne!(FlowReq::prepped(Quality::Good, new.prep, size), FlowReq::new(Quality::Good, size), "a new instance's flow is another flow");
    assert_eq!(with(&[("trackingPrep", Value::Enum(2))]).prep, Prep::LinesAnchored);
    assert_eq!(with(&[("quality", Value::Enum(2))]).prep, Prep::LinesAnchored, "Best");
    assert_eq!(with(&[("quality", Value::Enum(0))]).prep, Prep::Lines, "Draft has no anchors");
    assert_eq!(with(&[(SEGMENT_ANCHORS, Value::Bool(false))]).prep, Prep::Lines);
    // An instance saved in earlier versions: the parameter missing reads off; opening it writes off.
    // (and it has Tracking Prep None, saved before the default.)
    let mut old = defaults();
    old.values.remove(SEGMENT_ANCHORS);
    old.values.insert("trackingPrep".into(), Value::Enum(0));
    let o = settings(&old);
    assert_eq!(o.prep, Prep::None, "instances saved before 2120");
    assert_eq!(FlowReq::prepped(Quality::Good, o.prep, size), FlowReq::new(Quality::Good, size), "the key it had");
    let spec = crate::find(ID).unwrap();
    let mut next = 1;
    let mut g = crate::instantiate(spec, &mut effectcraft_project::build::Ids(&mut next), spec.name, [64.0, 48.0]);
    assert_eq!(g.get(SEGMENT_ANCHORS).map(|p| p.value.clone()), Some(Value::Bool(true)), "a new instance");
    g.children.retain(|c| c.match_id() != SEGMENT_ANCHORS);
    assert!(crate::migrate::upgrade_instance(spec, &mut g, &mut effectcraft_project::build::Ids(&mut next), [64.0, 48.0]));
    assert_eq!(g.get(SEGMENT_ANCHORS).map(|p| p.value.clone()), Some(Value::Bool(false)), "upgraded: off");
    let shown = |interp: u32| crate::catalog::param_shown(ID, SEGMENT_ANCHORS, &|id| (id == "interp").then_some(Value::Enum(interp)));
    assert!(shown(CEL_SYNTH) && shown(MOTION_WEIGHTED));
    assert!(!shown(0) && !shown(2), "Hold, Neural");
}

/// Line Layer and Palette Snap: on and 6 for new instances and for instances saved
/// before them (accepted: their pixels change, A26), clamped to 0…20; shown for Cel Synth only.
/// The snap's default is ΔE 12 (an instance saved with 6 keeps it).
#[test]
fn line_layer_and_palette_snap_read_their_params() {
    let _turn = crate::flow_lib::tests::turn(); // fix-flaky 18 — the flow library's tiers and counters are shared
    let s = settings(&defaults());
    assert!(s.line_layer && s.palette_snap == 12.0, "new instances");
    let mut old = defaults();
    old.values.remove("lineLayer");
    old.values.remove("paletteSnap");
    let o = settings(&old);
    assert!(o.line_layer && o.palette_snap == 12.0, "instances saved before 1270 (the new default)");
    assert!(!with(&[("lineLayer", Value::Bool(false))]).line_layer);
    assert_eq!(with(&[("paletteSnap", Value::Scalar(25.0))]).palette_snap, 20.0);
    assert_eq!(with(&[("paletteSnap", Value::Scalar(-3.0))]).palette_snap, 0.0);
    assert_eq!(with(&[("paletteSnap", Value::Scalar(f64::NAN))]).palette_snap, 12.0);
    let shown = |param: &str, interp: u32| crate::catalog::param_shown(ID, param, &|id| (id == "interp").then_some(Value::Enum(interp)));
    for p in ["lineLayer", "paletteSnap"] {
        assert!(shown(p, CEL_SYNTH), "{p} with Cel Synth");
        for i in [0, 1, 2, 3] {
            assert!(!shown(p, i), "{p} with Interp {i}");
        }
    }
}

/// Auto Rigidity: 50 for new instances and for instances saved before it (A26),
/// clamped to 0…100; shown for Motion Weighted and Cel Synth. Show ▸ Warp is index 4.
#[test]
fn auto_rigidity_and_show_warp_read_their_params() {
    let _turn = crate::flow_lib::tests::turn(); // fix-flaky 18 — the flow library's tiers and counters are shared
    assert_eq!(settings(&defaults()).auto_rigidity, 50.0);
    let mut old = defaults();
    old.values.remove("autoRigidity");
    assert_eq!(settings(&old).auto_rigidity, 50.0, "instances saved before 1280");
    assert_eq!(with(&[("autoRigidity", Value::Scalar(140.0))]).auto_rigidity, 100.0);
    assert_eq!(with(&[("autoRigidity", Value::Scalar(0.0))]).auto_rigidity, 0.0);
    assert_eq!(with(&[("autoRigidity", Value::Scalar(f64::NAN))]).auto_rigidity, 50.0);
    let shown = |param: &str, interp: u32| crate::catalog::param_shown(ID, param, &|id| (id == "interp").then_some(Value::Enum(interp)));
    assert!(shown("autoRigidity", CEL_SYNTH) && shown("autoRigidity", MOTION_WEIGHTED));
    for i in [0, 1, 2] {
        assert!(!shown("autoRigidity", i), "Interp {i}");
    }
    assert_eq!(SHOW[SHOW_WARP as usize], "Warp");
    let s = with(&[("show", Value::Enum(SHOW_WARP))]);
    assert!(s.show_warp && s.cel_view.is_none() && !s.drawings_only);
    assert!(!settings(&defaults()).show_warp);
}

/// A 40 × 20 drawing split by a 2 px dark line at x 20-21, its left half blue and
/// right half green; the host has its full-resolution pixels but no worker.
struct CelStub {
    frame: f64,
    asked: Mutex<Vec<String>>,
}

fn cel_drawing() -> Image {
    let mut img = Image::filled(40, 20, [0.2, 0.3, 0.9, 1.0]);
    for y in 0..20 {
        for x in 22..40 {
            img.set(x, y, [0.2, 0.8, 0.3, 1.0]);
        }
        for x in 20..22 {
            img.set(x, y, [0.05, 0.05, 0.05, 1.0]);
        }
    }
    img
}

impl EffectHost for CelStub {
    fn layer(&self, _: u64, _: bool) -> Option<LayerPixels> {
        None
    }
    fn audio(&self, _: u64, _: f64, _: usize, _: u32) -> Option<Vec<f32>> {
        None
    }
    fn source_position(&self, _: f64) -> Option<SourcePos> {
        Some(SourcePos { frame: self.frame, rate: 24.0, frames: 48, id: 0x1250_0002, precomp: false })
    }
    fn self_frame(&self, frame: i64, effects: usize) -> Option<Buf> {
        self.asked.lock().unwrap().push(format!("frame {frame} {effects}"));
        Some(Buf { img: cel_drawing(), offset: [0.0; 2], scale: 1.0, draw_scale: 1.0 })
    }
    fn flow_pixels(&self, _frame: i64) -> Option<std::sync::Arc<Image>> {
        Some(std::sync::Arc::new(cel_drawing()))
    }
    fn ai_inbetween(&self, a: i64, b: i64, _: f32, _: &InbetweenOpts) -> Option<Buf> {
        self.asked.lock().unwrap().push(format!("ai {a} {b}"));
        None
    }
}

/// Show ▸ Lines draws the nearer drawing's line map red over it, Show ▸ Segments
/// its segments in pseudo-colours with the lines black; neither asks for an in-between (no worker
/// needed), whatever Interp says.
#[test]
fn show_lines_and_segments_render_the_nearer_drawing() {
    let _turn = crate::flow_lib::tests::turn(); // fix-flaky 18 — the flow library's tiers and counters are shared
    for interp in [2u32, 4] {
        let h = CelStub { frame: 5.7, asked: Mutex::new(vec![]) };
        let run = |show: u32| {
            run_fx(
                ID,
                &[("interp", Value::Enum(interp)), ("show", Value::Enum(show)), ("drawings", Value::Enum(0))],
                Image::new(40, 20),
                0.2,
                EffectEnv { host: Some(&h), ..Default::default() },
            )
        };
        let lines = run(SHOW_LINES);
        assert_eq!(h.asked.lock().unwrap().clone(), ["frame 6 0"], "the nearer drawing only (interp {interp})");
        assert_eq!(lines.img.get(20, 10), [1.0, 0.0, 0.0, 1.0], "the line in red");
        assert_eq!(lines.img.get(5, 10), cel_drawing().get(5, 10), "the drawing elsewhere");
        let seg = run(SHOW_SEGMENTS);
        assert_eq!(seg.img.get(21, 3), [0.0, 0.0, 0.0, 1.0], "lines black");
        let (l, r) = (seg.img.get(5, 5), seg.img.get(35, 5));
        assert_ne!(l, r, "two segments, two colours");
        assert_eq!(l, seg.img.get(10, 15), "one segment, one colour");
        assert_eq!([l[0], l[1], l[2]], segment_colour(0), "stable by id");
        assert!(h.asked.lock().unwrap().iter().all(|a| !a.starts_with("ai")));
    }
}

/// Show ▸ Warp renders the pair's evidence as a tint over the in-between (the nearer
/// drawing for Neural) without asking the interpolator.
#[test]
fn show_warp_renders_without_an_interpolator_request() {
    let _turn = crate::flow_lib::tests::turn(); // fix-flaky 18 — the flow library's tiers and counters are shared
    for interp in [2u32, 4] {
        let h = CelStub { frame: 5.7, asked: Mutex::new(vec![]) };
        let out = run_fx(
            ID,
            &[("interp", Value::Enum(interp)), ("show", Value::Enum(SHOW_WARP)), ("drawings", Value::Enum(0))],
            Image::new(40, 20),
            0.2,
            EffectEnv { host: Some(&h), ..Default::default() },
        );
        assert!(h.asked.lock().unwrap().iter().all(|a| !a.starts_with("ai")), "interp {interp}: {:?}", h.asked.lock().unwrap());
        assert_eq!((out.img.width, out.img.height), (40, 20));
        // A still pair: no evidence, the whole frame tinted green.
        let (p, d) = (out.img.get(5, 5), cel_drawing().get(5, 5));
        assert!(p != d && p[1] >= p[0], "interp {interp}: {p:?} over {d:?}");
    }
}

// ---------------------------------------------------------------- shot events

/// Drawings on twos with a cut at 10, a flash at 20, a dissolve over 28..=34 and a smeared pair
/// 36 → 38.
fn eventful() -> DrawingsState {
    use effectcraft_flow::{Event, EventKind};
    let ev = vec![
        Event { kind: EventKind::Cut, from: 10, to: 10 },
        Event { kind: EventKind::Flash, from: 20, to: 20 },
        Event { kind: EventKind::Dissolve { alpha: vec![1.0, 0.8, 0.6, 0.4, 0.3, 0.1, 0.0] }, from: 28, to: 34 },
        Event { kind: EventKind::Smear, from: 36, to: 38 },
    ];
    DrawingsState::Ready(std::sync::Arc::new(Drawings::new((0..48).step_by(2).collect(), 2).with_events(ev)))
}

/// Neural, Motion Weighted and Cel Synth hold across a cut and a flash (a flash frame shows as
/// drawn), cross-fade through a dissolve and hold (or, Smears ▸ Blend, cross-fade) a smear; Neural
/// asks the model nothing there, and pairs without an event are made as before. Hold and Blend
/// show what they always did.
#[test]
fn shot_events_hold_or_cross_fade_and_ask_no_model() {
    let _turn = crate::flow_lib::tests::turn(); // fix-flaky 18 — the flow library's tiers and counters are shared
    let img = Image::filled(4, 2, [0.9, 0.9, 0.9, 1.0]);
    let run = |h: &Stub, vals: &[(&str, Value)]| run_fx(ID, vals, img.clone(), 0.5, EffectEnv { host: Some(h), ..Default::default() });
    let at = |frame: f64| Stub { drawings: eventful(), ..Stub::at(frame) };
    for interp in 2..5 {
        let vals = [("interp", Value::Enum(interp))];
        // (position, the frames asked for, the red shown)
        for (pos, asked, shown) in [
            (9.0, vec!["frame 8 0"], 0.08),                  // before the cut: the drawing before it
            (19.0, vec!["frame 18 0"], 0.18),                // before the flash
            (20.5, vec!["frame 20 0"], 0.20),                // the flash frame as drawn
            (21.0, vec!["frame 22 0"], 0.22),                // after it: the drawing after it
            (30.5, vec!["frame 30 0", "frame 32 0"], 0.305), // a dissolve: the cross-fade
            (36.5, vec!["frame 36 0"], 0.36),                // a smear (Hold): the nearer drawing
            (37.5, vec!["frame 38 0"], 0.38),
        ] {
            let h = at(pos);
            let out = run(&h, &vals);
            assert_eq!(h.asked(), asked, "interp {interp} at {pos}");
            assert!((red(&out) - shown).abs() < 1e-6, "interp {interp} at {pos}: {}", red(&out));
        }
    }
    // Neural between drawings without an event asks as before; Hold at Cuts ▸ Off ignores the cut.
    let h = at(11.0);
    run(&h, &[]);
    assert_eq!(h.asked(), ["ai 10 12 0.5 None None near [Some(8), Some(14)]"]);
    let h = at(9.0);
    run(&h, &[("holdAtCuts", Value::Enum(2))]);
    assert_eq!(h.asked(), ["ai 8 10 0.5 None Some(false) near [Some(6), Some(12)]"]);
    // Hold and Blend: as before (a cross-fade across the cut).
    let h = at(9.0);
    assert!((red(&run(&h, &[("interp", Value::Enum(1))])) - 0.09).abs() < 1e-6);
    assert_eq!(h.asked(), ["frame 8 0", "frame 10 0"]);
    // Smears ▸ Blend: the smeared pair cross-fades.
    let h = at(36.5);
    let out = run(&h, &[("smears", Value::Enum(1))]);
    assert_eq!(h.asked(), ["frame 36 0", "frame 38 0"]);
    assert!((red(&out) - 0.365).abs() < 1e-6);
    // Without events (or drawings) nothing changes.
    let h = Stub { drawings: DrawingsState::Ready(std::sync::Arc::new(Drawings::new((0..48).step_by(2).collect(), 2))), ..Stub::at(9.0) };
    run(&h, &[]);
    assert_eq!(h.asked(), ["ai 8 10 0.5 None None near [Some(6), Some(12)]"]);
    // The settings: Hold and on by default, read from their params.
    assert!(!with(&[]).smear_blend && with(&[]).protect_overlays);
    assert!(with(&[("smears", Value::Enum(1))]).smear_blend && !with(&[("protectOverlays", Value::Bool(false))]).protect_overlays);
}

/// A list saved with events reads back with them; a malformed event is no list.
#[test]
fn drawings_keep_their_events_through_json() {
    let _turn = crate::flow_lib::tests::turn(); // fix-flaky 18 — the flow library's tiers and counters are shared
    let DrawingsState::Ready(d) = eventful() else { panic!() };
    assert_eq!(Drawings::from_json(&d.to_json()).as_ref(), Some(&*d));
    let old = br#"{"kept":[0,2,4],"step":2,"exact":true}"#;
    assert_eq!(Drawings::from_json(old).map(|d| d.events.len()), Some(0), "lists saved before 1290 read without events");
    let bad = br#"{"kept":[0,2],"step":2,"exact":true,"events":[{"kind":"Cut","from":5,"to":3}]}"#;
    assert!(Drawings::from_json(bad).is_none());
}

/// A 64 × 32 pan (the texture moves 3 px a frame) under a hard subtitle: a white bar over
/// x 10..54, y 24..28 that stays put. Neural's in-between is a flat grey (as a model that smeared
/// the subtitle with the picture would).
struct Subtitled {
    frame: f64,
    drawings: DrawingsState,
}

const BAR: (std::ops::Range<u32>, std::ops::Range<u32>) = (10..54, 24..28);

fn subtitled(k: i64) -> Buf {
    let mut img = Image::new(64, 32);
    for y in 0..32 {
        for x in 0..64 {
            let v = if BAR.0.contains(&x) && BAR.1.contains(&y) { 1.0 } else { ((x as i64 + 3 * k) * 7 % 13) as f32 / 26.0 };
            img.set(x, y, [v, v, v, 1.0]);
        }
    }
    Buf { img, offset: [0.0; 2], scale: 1.0, draw_scale: 1.0 }
}

impl EffectHost for Subtitled {
    fn layer(&self, _: u64, _: bool) -> Option<LayerPixels> {
        None
    }
    fn audio(&self, _: u64, _: f64, _: usize, _: u32) -> Option<Vec<f32>> {
        None
    }
    fn source_position(&self, _: f64) -> Option<SourcePos> {
        Some(SourcePos { frame: self.frame, rate: 24.0, frames: 48, id: 9, precomp: false })
    }
    fn self_frame(&self, frame: i64, _: usize) -> Option<Buf> {
        Some(subtitled(frame))
    }
    fn ai_inbetween(&self, _: i64, _: i64, _: f32, _: &InbetweenOpts) -> Option<Buf> {
        Some(Buf { img: Image::filled(64, 32, [0.5, 0.5, 0.5, 1.0]), offset: [0.0; 2], scale: 1.0, draw_scale: 1.0 })
    }
    fn drawings(&self) -> DrawingsState {
        self.drawings.clone()
    }
}

/// The analysis' overlay over drawings 0..=46: the bar in thumb space, dilated by a thumb pixel.
fn subtitle_overlay() -> DrawingsState {
    use effectcraft_flow::{Event, EventKind, OverlayMask};
    let side = effectcraft_raster::dedup::SIDE;
    let mut mask = OverlayMask::new(side);
    for i in 0..side * side {
        let (u, v) = (((i % side) as f64 + 0.5) / side as f64 * 64.0, ((i / side) as f64 + 0.5) / side as f64 * 32.0);
        if (9.8..54.2).contains(&u) && (23.8..28.2).contains(&v) {
            mask.set(i);
        }
    }
    let ev = vec![Event { kind: EventKind::Overlay { mask }, from: 0, to: 46 }];
    DrawingsState::Ready(std::sync::Arc::new(Drawings::new((0..48).step_by(2).collect(), 2).with_events(ev)))
}

/// Protect Overlays keeps a hard subtitle over a pan pixel-exact in every in-between (whatever
/// the model made of it), leaves the picture away from it to the model, and off shows the model's
/// frame as it was.
#[test]
fn protect_overlays_keeps_a_hard_subtitle_exact() {
    let _turn = crate::flow_lib::tests::turn(); // fix-flaky 18 — the flow library's tiers and counters are shared
    let img = Image::filled(64, 32, [0.0; 4]);
    for (frame, nearer) in [(4.5, 4), (5.5, 6), (7.0, 8)] {
        let h = Subtitled { frame, drawings: subtitle_overlay() };
        let out = run_fx(ID, &[], img.clone(), 0.5, EffectEnv { host: Some(&h), ..Default::default() });
        let drawn = subtitled(nearer).img;
        for y in BAR.1.clone() {
            for x in BAR.0.clone() {
                assert_eq!(out.img.get(i64::from(x), i64::from(y)), drawn.get(i64::from(x), i64::from(y)), "at {frame}: ({x}, {y})");
            }
        }
        // Away from the subtitle (past the feather), the model's in-between.
        assert_eq!(out.img.get(30, 10), [0.5, 0.5, 0.5, 1.0]);
        assert_eq!(out.img.get(5, 26), [0.5, 0.5, 0.5, 1.0]);
        // Off: the model's frame.
        let off = run_fx(ID, &[("protectOverlays", Value::Bool(false))], img.clone(), 0.5, EffectEnv { host: Some(&h), ..Default::default() });
        assert!(off.img.data.iter().all(|p| *p == [0.5, 0.5, 0.5, 1.0]));
    }
    // Pixels the two drawings disagree on inside the thumb mask are the model's (the picture moves
    // there), and the feather mixes 2 px around the bar.
    let h = Subtitled { frame: 5.0, drawings: subtitle_overlay() };
    let out = run_fx(ID, &[], img, 0.5, EffectEnv { host: Some(&h), ..Default::default() });
    let edge = out.img.get(9, 26)[0];
    assert!(edge != 0.5 || subtitled(4).img.get(9, 26) == subtitled(6).img.get(9, 26), "feathered next to the bar: {edge}");
    assert_eq!(out.img.get(6, 26), [0.5, 0.5, 0.5, 1.0], "3 px away: the model's");
}

// ---------------------------------------------------------------- Per region

/// Two regions of frames 0..=47: the left half (a background on 1's) and the right half (a
/// character on 2's), unfeathered so the frame's first and last columns are each one region's.
fn two_regions() -> DrawingsState {
    use effectcraft_flow::{Region, RegionMask};
    let half = |w: [u8; 2]| RegionMask { cols: 2, rows: 1, weights: w.to_vec() };
    let regions = vec![
        Region { from: 0, to: 47, mask: half([255, 0]), kept: (0..48).collect(), role: effectcraft_flow::Role::Camera, ..Region::default() },
        Region { from: 0, to: 47, mask: half([0, 255]), kept: (0..48).step_by(2).collect(), ..Region::default() },
    ];
    DrawingsState::Ready(std::sync::Arc::new(Drawings::new((0..48).collect(), 1).with_regions(regions)))
}

/// Per region: each region's in-between goes between its own drawings, composited by the masks;
/// where the regions share a plan it is made once; Show ▸ Drawings Only and a list without
/// regions show the whole frame's drawings.
#[test]
fn each_region_is_made_between_its_own_drawings() {
    let _turn = crate::flow_lib::tests::turn(); // fix-flaky 18 — the flow library's tiers and counters are shared
    let img = Image::filled(4, 2, [0.9, 0.9, 0.9, 1.0]);
    let run = |h: &Stub, vals: &[(&str, Value)]| run_fx(ID, vals, img.clone(), 0.5, EffectEnv { host: Some(h), ..Default::default() });
    let at = |frame: f64| Stub { drawings: two_regions(), ..Stub::at(frame) };
    // Neural at 5.5: the background 5 → 6 (w 0.5), the character 4 → 6 (w 0.75).
    let h = at(5.5);
    let out = run(&h, &[]);
    assert_eq!(h.asked(), ["ai 5 6 0.5 None None near [Some(4), Some(7)]", "ai 4 6 0.75 None None near [Some(2), Some(8)]"]);
    assert!((out.img.get(0, 0)[0] - 0.0505).abs() < 1e-6, "{}", out.img.get(0, 0)[0]);
    assert!((out.img.get(3, 1)[0] - 0.04075).abs() < 1e-6, "{}", out.img.get(3, 1)[0]);
    let mid = out.img.get(1, 0)[0];
    assert!(mid > 0.04075 && mid < 0.0505, "feathered between the tiles: {mid}");
    // On a drawing of both: one frame, asked once.
    let h = at(4.0);
    let out = run(&h, &[]);
    assert_eq!(h.asked(), ["frame 4 0"]);
    assert!((red(&out) - 0.04).abs() < 1e-6);
    // Hold: each region holds its own drawing (5 and 4).
    let h = at(5.5);
    let out = run(&h, &[("interp", Value::Enum(0))]);
    assert!((out.img.get(0, 0)[0] - 0.05).abs() < 1e-6 && (out.img.get(3, 0)[0] - 0.04).abs() < 1e-6);
    // Drawings Only: the whole frame's drawing.
    let h = at(5.5);
    let out = run(&h, &[("show", Value::Enum(SHOW_DRAWINGS_ONLY))]);
    assert_eq!(h.asked(), ["frame 5 0"]);
    assert!((out.img.get(3, 0)[0] - 0.05).abs() < 1e-6);
    // The same list without regions: the whole frame's pair.
    let h = Stub { drawings: DrawingsState::Ready(std::sync::Arc::new(Drawings::new((0..48).collect(), 1))), ..Stub::at(5.5) };
    run(&h, &[]);
    assert_eq!(h.asked(), ["ai 5 6 0.5 None None near [Some(4), Some(7)]"]);
    // Outside the regions' shot: the whole frame's pair too.
    let DrawingsState::Ready(d) = two_regions() else { panic!() };
    assert!(region_plans(&d, &with(&[]), 48.5).is_none() && region_plans(&d, &with(&[]), f64::NAN).is_none());
    assert_eq!(region_plans(&d, &with(&[]), 4.0).map(|p| p.len()), Some(1));
}

/// A list saved with regions reads back with them; one saved in earlier versions reads without; a
/// malformed region is no list.
#[test]
fn drawings_keep_their_regions_through_json() {
    let _turn = crate::flow_lib::tests::turn(); // fix-flaky 18 — the flow library's tiers and counters are shared
    let DrawingsState::Ready(d) = two_regions() else { panic!() };
    assert_eq!(Drawings::from_json(&d.to_json()).as_ref(), Some(&*d));
    let old = br#"{"kept":[0,2,4],"step":2,"exact":true,"events":[]}"#;
    assert_eq!(Drawings::from_json(old).map(|d| d.regions.len()), Some(0));
    let bad = br#"{"kept":[0,2],"step":2,"exact":true,"regions":[{"from":0,"to":9,"mask":{"cols":2,"rows":1,"weights":[1]},"kept":[0]}]}"#;
    assert!(Drawings::from_json(bad).is_none());
}

/// Frames placed differently can't be blended: the part whose regions weigh most.
#[test]
fn regions_placed_differently_take_the_heavier_part() {
    let _turn = crate::flow_lib::tests::turn(); // fix-flaky 18 — the flow library's tiers and counters are shared
    use effectcraft_flow::RegionMask;
    let (a, b) = (flat(0.1, 0.0), Buf { img: Image::filled(2, 2, [0.7, 0.0, 0.0, 1.0]), offset: [0.0; 2], scale: 1.0, draw_scale: 1.0 });
    let light = RegionMask { cols: 2, rows: 1, weights: vec![255, 0] };
    let heavy = RegionMask { cols: 2, rows: 1, weights: vec![255, 255] };
    let out = composite_regions(vec![(a, vec![&light]), (b, vec![&heavy])]).unwrap();
    assert_eq!(out.img.width, 2);
    assert!(composite_regions(vec![]).is_none());
}

// ---------------------------------------------------------------- Timing

/// Timing applies with Drawings ▸ Per region, or with Follow ▸ Box / Matte layer outside Every
/// frame: only there does Keep drawn feel reach the settings, show in Effect Controls and (with
/// Follow outside Per region) have the analysis find the regions; old instances are Smooth.
#[test]
fn timing_applies_where_there_are_regions() {
    let _turn = crate::flow_lib::tests::turn(); // fix-flaky 18 — the flow library's tiers and counters are shared
    let keep = ("timing", Value::Enum(TIMING_KEEP));
    let per = ("drawings", Value::Enum(DRAWINGS_PER_REGION));
    assert!(with(&[keep.clone(), per.clone()]).keep_drawn);
    assert!(with(&[keep.clone(), ("follow", Value::Enum(1))]).keep_drawn, "Follow ▸ Box with Auto");
    assert!(!with(std::slice::from_ref(&keep)).keep_drawn, "Auto, Whole frame");
    assert!(!with(&[keep.clone(), ("follow", Value::Enum(1)), ("drawings", Value::Enum(0))]).keep_drawn, "Every frame");
    assert!(!with(std::slice::from_ref(&per)).keep_drawn, "Smooth by default");
    let mut old = defaults();
    old.values.remove("timing");
    old.values.insert("drawings".into(), Value::Enum(DRAWINGS_PER_REGION));
    assert!(!settings(&old).keep_drawn, "saved before 1310: Smooth");
    let ds = |vals: &[(&str, Value)]| {
        let mut pr = defaults();
        for (k, v) in vals {
            pr.values.insert(k.to_string(), v.clone());
        }
        drawings_settings(&pr)
    };
    assert!(ds(std::slice::from_ref(&per)).regions && ds(&[per.clone(), keep.clone()]).regions, "Per region finds them either way");
    assert!(ds(&[keep.clone(), ("follow", Value::Enum(2))]).regions, "Keep with Follow ▸ Matte layer");
    assert!(!ds(&[("follow", Value::Enum(2))]).regions && !ds(std::slice::from_ref(&keep)).regions);
    let shown = |drawings: u32, follow: u32| {
        crate::catalog::param_shown(ID, "timing", &|id| match id {
            "drawings" => Some(Value::Enum(drawings)),
            "follow" => Some(Value::Enum(follow)),
            _ => None,
        })
    };
    assert!(shown(DRAWINGS_PER_REGION, 0) && shown(1, 1) && shown(2, 2));
    assert!(!shown(1, 0) && !shown(0, 1));
}

/// The two regions of [`two_regions`] with the character (the right half) drawn and carried by a
/// camera panning 0.01 of the frame width to the left per frame.
fn keep_regions() -> DrawingsState {
    let DrawingsState::Ready(d) = two_regions() else { panic!() };
    let mut d = (*d).clone();
    d.regions[1].camera = (0..48).map(|k| [1.0, 0.0, -0.01 * f64::from(k), 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]).collect();
    assert!(d.regions.iter().all(effectcraft_flow::Region::valid));
    DrawingsState::Ready(std::sync::Arc::new(d))
}

/// Keep drawn feel: the camera region's plan as Smooth's, the drawn region held at its drawing at
/// or before the position with the camera's move since it; without Keep, or without a drawn
/// region with a camera there, no plans (Smooth).
#[test]
fn keep_holds_the_drawn_regions_and_plans_the_camera_ones() {
    let _turn = crate::flow_lib::tests::turn(); // fix-flaky 18 — the flow library's tiers and counters are shared
    let DrawingsState::Ready(d) = keep_regions() else { panic!() };
    let keep = with(&[("timing", Value::Enum(TIMING_KEEP)), ("drawings", Value::Enum(DRAWINGS_PER_REGION))]);
    let (parts, held) = keep_plans(&d, &keep, 5.5).unwrap();
    assert_eq!(parts.len(), 1);
    assert_eq!(parts[0].0, region_plans(&d, &keep, 5.5).unwrap()[0].0, "the background's plan is Smooth's");
    assert!(std::ptr::eq(parts[0].1[0], &d.regions[0].mask));
    assert_eq!(held.len(), 1);
    assert_eq!(held[0].frame, 4, "the character's drawing at or before 5.5");
    // 1.5 frames of the pan since drawing 4: a pixel was 0.015 to the right in it.
    let back = held[0].back.apply([0.5, 0.5]);
    assert!((back[0] - 0.515).abs() < 1e-9 && (back[1] - 0.5).abs() < 1e-9, "{back:?}");
    // Interp ▸ Hold holds the background at frame 5: the character moves with it to 5, not 5.5.
    let hold = with(&[("timing", Value::Enum(TIMING_KEEP)), ("drawings", Value::Enum(DRAWINGS_PER_REGION)), ("interp", Value::Enum(0))]);
    let back = keep_plans(&d, &hold, 5.5).unwrap().1[0].back.apply([0.5, 0.5]);
    assert!((back[0] - 0.51).abs() < 1e-9, "{back:?}");
    assert!(keep_plans(&d, &with(&[("drawings", Value::Enum(DRAWINGS_PER_REGION))]), 5.5).is_none(), "Smooth");
    assert!(keep_plans(&d, &keep, 48.5).is_none() && keep_plans(&d, &keep, f64::NAN).is_none(), "outside the shot");
    let DrawingsState::Ready(no_camera) = two_regions() else { panic!() };
    assert!(keep_plans(&no_camera, &keep, 5.5).is_none(), "a drawn region without a camera plays as Smooth");
}

/// Where a shot event holds the camera region at a frame (a flash, a `hold`
/// marker), the drawn region is moved by the camera to that frame, not to the position: it stays
/// on the background the camera region shows.
#[test]
fn keep_moves_the_drawn_region_to_the_frame_an_event_holds() {
    let _turn = crate::flow_lib::tests::turn(); // fix-flaky 18 — the flow library's tiers and counters are shared
    use effectcraft_flow::{Event, EventKind};
    let DrawingsState::Ready(d) = keep_regions() else { panic!() };
    let keep = with(&[("timing", Value::Enum(TIMING_KEEP)), ("drawings", Value::Enum(DRAWINGS_PER_REGION))]);
    for kind in [EventKind::Flash, EventKind::Hold] {
        let d = (*d).clone().with_events(vec![Event { kind: kind.clone(), from: 5, to: 5 }]);
        let (parts, held) = keep_plans(&d, &keep, 5.5).unwrap();
        assert_eq!(parts[0].0, Plan::Frame(5), "{kind:?}: the background holds frame 5");
        let back = held[0].back.apply([0.5, 0.5]);
        assert!((back[0] - 0.51).abs() < 1e-9, "{kind:?}: the character moves with the background to 5: {back:?}");
    }
    // A cross-fade (a dissolve) shows the position: the camera there.
    let alpha = vec![1.0, 0.5, 0.0];
    let d = (*d).clone().with_events(vec![Event { kind: EventKind::Dissolve { alpha }, from: 4, to: 6 }]);
    let back = keep_plans(&d, &keep, 5.5).unwrap().1[0].back.apply([0.5, 0.5]);
    assert!((back[0] - 0.515).abs() < 1e-9, "{back:?}");
}

/// The held drawing is sampled where the camera says its pixels were (bilinear), weighed by its
/// mask against the camera parts; where its mask is zero the result is exactly
/// `composite_regions` of the camera parts; frames placed differently can't be blended.
#[test]
fn composite_keep_samples_the_held_drawing_through_the_camera() {
    let _turn = crate::flow_lib::tests::turn(); // fix-flaky 18 — the flow library's tiers and counters are shared
    use effectcraft_flow::RegionMask;
    use effectcraft_track::solve::Homography;
    let ramp = |w: u32| {
        let mut img = Image::new(w, 2);
        for y in 0..2 {
            for x in 0..w {
                img.set(x, y, [x as f32 / 10.0, 0.0, 0.0, 1.0]);
            }
        }
        Buf { img, offset: [0.0; 2], scale: 1.0, draw_scale: 1.0 }
    };
    // One mask column per pixel: the left two the camera part's, the right two the held one's.
    let left = RegionMask { cols: 4, rows: 1, weights: vec![255, 255, 0, 0] };
    let right = RegionMask { cols: 4, rows: 1, weights: vec![0, 0, 255, 255] };
    let bg = flat(0.9, 0.0);
    // Shown half a pixel of a 4-pixel frame to the left: pixel x shows the drawing at x + 0.5.
    let half = Homography::translation([0.5 / 4.0, 0.0]);
    let out = composite_keep(vec![(bg.clone(), vec![&left])], vec![(ramp(4), Held { frame: 3, back: half, mask: &right })]).unwrap();
    assert_eq!(out.img.get(1, 0), [0.9, 0.0, 0.0, 1.0], "the camera part where only it weighs");
    assert!((out.img.get(2, 0)[0] - 0.25).abs() < 1e-6, "x 2 shows the drawing at 2.5: {}", out.img.get(2, 0)[0]);
    assert!((out.img.get(3, 0)[0] - 0.3).abs() < 1e-6, "x 3 shows 3.5: the edge pixel: {}", out.img.get(3, 0)[0]);
    // 1.5 pixels: x 3 shows 4.5, more than half a pixel out: nothing weighs, the first frame stays.
    let back = Homography::translation([1.5 / 4.0, 0.0]);
    let out = composite_keep(vec![(bg.clone(), vec![&left])], vec![(ramp(4), Held { frame: 3, back, mask: &right })]).unwrap();
    assert_eq!(out.img.get(3, 0), [0.9, 0.0, 0.0, 1.0]);
    let smooth = composite_regions(vec![(bg.clone(), vec![&left])]).unwrap();
    assert_eq!(out.img.get(0, 1), smooth.img.get(0, 1));
    // Only held drawings: an identity camera shows the drawing as it is.
    let alone = composite_keep(vec![], vec![(ramp(4), Held { frame: 3, back: Homography::IDENTITY, mask: &right })]).unwrap();
    assert_eq!(alone.img.get(3, 1), ramp(4).img.get(3, 1));
    assert!(composite_keep(vec![(bg, vec![&left])], vec![(ramp(3), Held { frame: 3, back, mask: &right })]).is_none(), "placed differently");
    assert!(composite_keep(vec![], vec![]).is_none());
}

/// Rendered: Keep holds the character's drawing (its region's pixels come from drawing 4 at 5.5,
/// moved by the pan) and makes the background as Smooth does; Smooth asks for both pairs.
#[test]
fn keep_renders_the_held_drawing_over_the_camera_region() {
    let _turn = crate::flow_lib::tests::turn(); // fix-flaky 18 — the flow library's tiers and counters are shared
    let img = Image::filled(4, 2, [0.9, 0.9, 0.9, 1.0]);
    let run = |h: &Stub, vals: &[(&str, Value)]| run_fx(ID, vals, img.clone(), 0.5, EffectEnv { host: Some(h), ..Default::default() });
    let per = ("drawings", Value::Enum(DRAWINGS_PER_REGION));
    let h = Stub { drawings: keep_regions(), ..Stub::at(5.5) };
    let out = run(&h, &[per.clone(), ("timing", Value::Enum(TIMING_KEEP))]);
    assert_eq!(h.asked(), ["ai 5 6 0.5 None None near [Some(4), Some(7)]", "frame 4 0"], "the character makes no in-between");
    assert!((out.img.get(0, 0)[0] - 0.0505).abs() < 1e-6, "the background's in-between: {}", out.img.get(0, 0)[0]);
    assert!((out.img.get(3, 1)[0] - 0.04).abs() < 1e-6, "the character's held drawing: {}", out.img.get(3, 1)[0]);
    let h = Stub { drawings: keep_regions(), ..Stub::at(5.5) };
    run(&h, &[per]);
    assert_eq!(h.asked().len(), 2);
    assert!(h.asked()[1].starts_with("ai 4 6"), "Smooth: {:?}", h.asked());
}

/// The header's Timing line: none for Smooth; with Keep the drawn regions' steps.
#[test]
fn the_timing_line_says_what_keep_keeps() {
    let _turn = crate::flow_lib::tests::turn(); // fix-flaky 18 — the flow library's tiers and counters are shared
    let DrawingsState::Ready(d) = keep_regions() else { panic!() };
    let all: Vec<&effectcraft_flow::Region> = d.regions.iter().collect();
    assert_eq!(timing_text(false, &all), None);
    assert_eq!(timing_text(true, &all).as_deref(), Some("Keep drawn feel: 1 region on 2's kept, camera smoothed"));
    let mut threes = d.regions[1].clone();
    threes.kept = (0..48).step_by(3).collect();
    let held = effectcraft_flow::Region { kept: vec![0], ..d.regions[1].clone() };
    assert_eq!(
        timing_text(true, &[&d.regions[0], &d.regions[1], &threes, &held]).as_deref(),
        Some("Keep drawn feel: 2 regions on 2's and 3's kept, 1 region held, camera smoothed")
    );
    assert_eq!(timing_text(true, &[&d.regions[0]]).as_deref(), Some("Keep drawn feel: no drawn region here, it plays as Smooth"));
}

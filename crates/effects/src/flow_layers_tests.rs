//! Flow Retime's layers and vectors through a host stub: Vectors In, Track Layer,
//! Auto FG's mattes (asked once per drawing, a failure stops an export, a draft notes "pending"),
//! FG mattes and Show ▸ Confidence.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::sync::atomic::{AtomicUsize, Ordering};

use effectcraft_keyframe::Value;

use super::*;
use crate::flow_retime::{DrawingsState, ID, Interp};
use crate::{EffectEnv, LayerPixels, run_fx};

const W: u32 = 128;
const H: u32 = 96;
const FPS: f64 = 24.0;
const VECTORS: u64 = 9;
const COPY: u64 = 8;
const MATTE: u64 = 7;
/// A float vectors layer of 0.75 px per frame to the right.
const SLOW: u64 = 6;

fn texture(x: f64, y: f64) -> f32 {
    (0.5 + 0.2 * (x * 0.21 + y * 0.07).sin() + 0.15 * (x * 0.05 - y * 0.19).cos() + 0.1 * (x * 0.11 + y * 0.13).sin()) as f32
}

/// Source frame `k`: a pan of 3 px per frame.
fn frame(k: i64) -> Image {
    let mut img = Image::new(W, H);
    for y in 0..H {
        for x in 0..W {
            let v = texture(x as f64 + 0.5 - 3.0 * k as f64, y as f64 + 0.5);
            img.set(x, y, [v, v * 0.8, 1.0 - v, 1.0]);
        }
    }
    img
}

/// A 48-frame layer at layer time `t` (its source position `t · 24`).
struct Host {
    t: f64,
    id: u64,
    draft: bool,
    layers: AtomicUsize,
    failed: std::sync::Mutex<Vec<String>>,
    /// The working space `flow_pixels` gives its frames in.
    ms: crate::ai_matte::ModelSpace,
}

impl Host {
    fn new(t: f64, id: u64) -> Host {
        Host { t, id, draft: false, layers: AtomicUsize::new(0), failed: Default::default(), ms: Default::default() }
    }
}

impl EffectHost for Host {
    fn layer(&self, _: u64, _: bool) -> Option<LayerPixels> {
        None
    }
    fn audio(&self, _: u64, _: f64, _: usize, _: u32) -> Option<Vec<f32>> {
        None
    }
    fn source_position(&self, lt: f64) -> Option<SourcePos> {
        Some(SourcePos { frame: lt * FPS, rate: FPS, frames: 48, id: self.id, precomp: false })
    }
    fn self_frame(&self, k: i64, _: usize) -> Option<Buf> {
        Some(Buf { img: frame(k), offset: [0.0; 2], scale: 1.0, draw_scale: 1.0 })
    }
    fn drawings(&self) -> DrawingsState {
        DrawingsState::EveryFrame
    }
    fn draft(&self) -> bool {
        self.draft
    }
    fn flow_pixels(&self, k: i64) -> Option<Arc<Image>> {
        Some(Arc::new(in_space(&frame(k), self.ms)))
    }
    fn model_space(&self) -> crate::ai_matte::ModelSpace {
        self.ms
    }
    fn ai_step_failed(&self, why: &str) {
        self.failed.lock().unwrap().push(why.to_string());
    }
    fn layer_time(&self) -> Option<(f64, f64)> {
        Some((self.t, FPS))
    }
    fn flow_layer(&self, id: u64, lt: f64, w: u32, h: u32) -> Option<(Arc<Image>, [f64; 2])> {
        self.layers.fetch_add(1, Ordering::SeqCst);
        assert_eq!((w, h), (W, H), "the working size");
        let k = (lt * FPS + 1e-6).floor() as i64;
        let img = match id {
            // 3 px a frame to the right, float pixels.
            VECTORS => Image::filled(W, H, [3.0, 0.0, 0.0, 1.0]),
            SLOW => Image::filled(W, H, [0.75, 0.0, 0.0, 1.0]),
            COPY => frame(k),
            // The right half is the foreground.
            MATTE => {
                let mut m = Image::new(W, H);
                for (i, p) in m.data.iter_mut().enumerate() {
                    if i as u32 % W >= W / 2 {
                        *p = [1.0; 4];
                    }
                }
                m
            }
            _ => return None,
        };
        Some((Arc::new(img), [W as f64, H as f64]))
    }
}

fn run(h: &Host, vals: &[(&str, Value)]) -> Buf {
    let mut all = vec![("drawings", Value::Enum(0)), ("interp", Value::Enum(4))];
    all.extend(vals.iter().cloned());
    run_fx(ID, &all, Image::filled(W, H, [0.0; 4]), h.t, EffectEnv { host: Some(h), ..Default::default() })
}

fn params_with(vals: &[(&str, Value)]) -> Params {
    let spec = crate::find(ID).unwrap();
    let mut pr = Params { values: spec.params.iter().map(|p| (p.id.to_string(), p.default.clone())).collect() };
    for (k, v) in vals {
        pr.values.insert(k.to_string(), v.clone());
    }
    pr
}

const MID: f64 = 0.5 / FPS;

#[test]
fn the_params_are_registered_and_old_instances_have_none() {
    let _t = crate::flow_lib::tests::turn();
    let spec = crate::find(ID).unwrap();
    for id in [FG_MATTE_1, FG_MATTE_2, AUTO_FG, TRACK_LAYER, VECTORS_IN, VECTORS_SCALE] {
        assert!(spec.params.iter().any(|p| p.id == id), "{id}");
    }
    let mut old = params_with(&[]);
    for id in [FG_MATTE_1, FG_MATTE_2, AUTO_FG, TRACK_LAYER, VECTORS_IN, VECTORS_SCALE] {
        old.values.remove(id);
    }
    assert_eq!(settings(&old), LayerSettings::default());
    assert!(!settings(&old).any());
    assert_eq!(crate::flow_retime::settings(&old).layers, LayerSettings::default());
    let on = settings(&params_with(&[(FG_MATTE_2, Value::Layer(Some(3))), (VECTORS_SCALE, Value::Scalar(2.0))]));
    assert_eq!((on.fg, on.vectors_scale), ([None, Some(3)], 2.0));
    // Shown for Motion Weighted and Cel Synth only.
    let e = |interp: u32| move |k: &str| if k == "interp" { interp } else { 0 };
    assert!(crate::flow_retime::shown(FG_MATTE_1, &e(4)) && crate::flow_retime::shown(VECTORS_IN, &e(3)));
    assert!(!crate::flow_retime::shown(AUTO_FG, &e(2)));
    // No layer set: the plain in-between (no layer asked for).
    let h = Host::new(MID, 136_061);
    let _ = run(&h, &[]);
    assert_eq!(h.layers.load(Ordering::SeqCst), 0);
}

/// Vectors In with a layer holding the pan's true motion makes exactly Cel Synth's in-between on
/// that motion.
#[test]
fn vectors_in_reproduces_cel_synth_with_the_true_flow() {
    let _t = crate::flow_lib::tests::turn();
    let h = Host::new(MID, 136_062);
    let out = run(&h, &[(VECTORS_IN, Value::Layer(Some(VECTORS)))]);
    let mut gt = FlowField::zero(W as usize, H as usize);
    gt.fw = vec![[3.0, 0.0]; gt.fw.len()];
    gt.bw = vec![[-3.0, 0.0]; gt.bw.len()];
    let s = crate::flow_retime::settings(&params_with(&[("interp", Value::Enum(4))]));
    assert_eq!(s.interp, Interp::CelSynth);
    let want = classic::synthesize_with(&frame(0), &frame(1), &gt, 0.5, &s, None);
    assert_eq!(out.img, want);
    // 8-bit vectors: 0.5 grey is no motion, the range ±128 px; the scale multiplies.
    let (a, b) = (Image::filled(2, 1, [0.5 + 3.0 / 256.0, 0.5, 0.0, 1.0]), Image::filled(2, 1, [0.5, 0.25, 0.0, 1.0]));
    let f = vectors_from(&a, [2.0, 1.0], &b, [1.0, 1.0], 2.0);
    assert!((f.fw[0][0] - 6.0).abs() < 1e-4 && f.fw[0][1] == 0.0, "{:?}", f.fw[0]);
    assert_eq!(f.bw[0], [-0.0, 2.0 * 64.0], "B's layer is the working height");
}

/// Track Layer on an identical copy measures the same flow as the layer's own.
#[test]
fn track_layer_on_an_identical_copy_gives_the_same_flow() {
    let _t = crate::flow_lib::tests::turn();
    crate::flow_retime::classic::clear_cache();
    let h = Host::new(MID, 136_063);
    // Tracking Prep None: the flow `pair_flow` measures (new instances: Lines).
    let s =
        crate::flow_retime::settings(&params_with(&[("interp", Value::Enum(4)), (TRACK_LAYER, Value::Layer(Some(COPY))), ("trackingPrep", Value::Enum(0))]));
    let sp = h.source_position(MID).unwrap();
    let est = crate::flow_lib::CpuEstimator;
    let (fa, fb) = (h.self_frame(0, 0).unwrap(), h.self_frame(1, 0).unwrap());
    let Some(Prepared::Synth { flow, .. }) = prepare(&h, &s, &sp, 0, 1, 0.5, &fa, &fb, &est) else { panic!("a synthesis") };
    let own = classic::pair_flow(&classic::HostFrames { h: &h, source: sp.id }, 0, 1, crate::flow_retime::Quality::Good, &est, false).unwrap();
    assert!(!own.1);
    assert_eq!(flow.field, own.0.field);
    // A draft without the track flow cached falls back to the unlayered path.
    let mut d = Host::new(MID, 136_064);
    d.draft = true;
    crate::flow_retime::classic::clear_cache();
    assert!(prepare(&d, &s, &d.source_position(MID).unwrap(), 0, 1, 0.5, &fa, &fb, &est).is_none());
}

/// An Auto FG matter: the bright half of each frame is the foreground; `fail`: no answer.
struct Matter {
    calls: AtomicUsize,
    fail: bool,
}

impl crate::ai_matte::Matter for Matter {
    fn fingerprint(&self) -> u64 {
        if self.fail { 41 } else { 42 }
    }
    fn matte(&self, _: &str, frames: &[&Image]) -> Option<Vec<crate::ai_matte::Matte>> {
        self.calls.fetch_add(frames.len(), Ordering::SeqCst);
        if self.fail {
            return None;
        }
        Some(
            frames
                .iter()
                .map(|f| crate::ai_matte::Matte { width: f.width, height: f.height, data: f.data.iter().map(|p| if p[0] > 0.5 { 1.0 } else { 0.0 }).collect() })
                .collect(),
        )
    }
}

fn with_matter(m: Option<Arc<Matter>>) {
    crate::ai_matte::purge();
    crate::ai_matte::set_matter(m.map(|m| m as Arc<dyn crate::ai_matte::Matter>));
}

/// Auto FG's matte runs once per drawing (a pair's frames reuse it); a draft before it shows the
/// unseparated result and notes the pending matte; a failing matter stops an export naming the
/// step and shows the unseparated result.
#[test]
fn auto_fg_mattes_once_per_drawing_and_a_failure_stops_an_export() {
    let _t = crate::flow_lib::tests::turn();
    let _m = crate::ai_matte::tests::serial();
    crate::flow_retime::classic::clear_cache();
    let auto = [(AUTO_FG, Value::Bool(true))];
    // A draft first: nothing matted yet.
    let m = Arc::new(Matter { calls: AtomicUsize::new(0), fail: false });
    with_matter(Some(m.clone()));
    let mut d = Host::new(MID, 136_065);
    d.draft = true;
    let mut plain = Host::new(MID, 136_066);
    plain.draft = true;
    assert_eq!(run(&d, &auto).img, run(&plain, &[]).img, "the unseparated result");
    assert!(matte_pending(136_065));
    assert_eq!(m.calls.load(Ordering::SeqCst), 0, "a draft runs no model");
    // Final renders of three in-betweens of the pair: two mattes.
    let mut last = None;
    for k in 1..4 {
        let h = Host::new(k as f64 * 0.25 / FPS, 136_065);
        last = Some(run(&h, &auto));
        assert!(h.failed.lock().unwrap().is_empty());
    }
    assert_eq!(m.calls.load(Ordering::SeqCst), 2, "once per drawing");
    assert!(!matte_pending(136_065));
    let _ = last;
    // A failing matter: the export stops naming the step; the frame is the unseparated one.
    with_matter(Some(Arc::new(Matter { calls: AtomicUsize::new(0), fail: true })));
    crate::flow_retime::classic::clear_cache();
    let h = Host::new(MID, 136_067);
    let out = run(&h, &auto);
    let failed = h.failed.lock().unwrap().clone();
    assert!(failed.iter().any(|f| f.starts_with("An AI step failed: Auto FG matte (")), "{failed:?}");
    assert_eq!(out.img, run(&Host::new(MID, 136_067), &[]).img);
    with_matter(None);
    let h = Host::new(MID, 136_068);
    let _ = run(&h, &auto);
    assert!(h.failed.lock().unwrap().iter().any(|f| f.contains(NO_MATTE_MODEL)));
}

/// FG Matte 1 separates the pair (a layered in-between, the matte asked per drawing); a pair
/// without motion inside a layer still shows its drawing there.
#[test]
fn an_fg_matte_makes_a_layered_inbetween() {
    let _t = crate::flow_lib::tests::turn();
    crate::flow_retime::classic::clear_cache();
    let h = Host::new(MID, 136_069);
    let out = run(&h, &[(FG_MATTE_1, Value::Layer(Some(MATTE)))]);
    assert_eq!(h.layers.load(Ordering::SeqCst), 2, "the matte at each drawing");
    let plain = run(&Host::new(MID, 136_070), &[]);
    assert_eq!((out.img.width, out.img.height), (W, H));
    // Both are the pan's in-between: close everywhere (one rigid motion, split in two).
    let diff = out.img.data.iter().zip(&plain.img.data).map(|(a, b)| (a[0] - b[0]).abs()).fold(0.0f32, f32::max);
    assert!(diff < 0.2, "{diff}");
    // The second render reuses the layered field.
    let again = run(&Host::new(MID, 136_069), &[(FG_MATTE_1, Value::Layer(Some(MATTE)))]);
    assert_eq!(again.img, out.img);
}

/// Show ▸ Confidence renders with no worker and no model: the in-between tinted.
#[test]
fn show_confidence_renders_without_a_worker() {
    let _t = crate::flow_lib::tests::turn();
    let h = Host::new(MID, 136_071);
    let out = run(&h, &[("show", Value::Enum(crate::flow_retime::SHOW_CONFIDENCE))]);
    let plain = run(&Host::new(MID, 136_071), &[]);
    assert_ne!(out.img, plain.img, "tinted");
    assert_eq!((out.img.width, out.img.height), (W, H));
    assert_eq!(crate::flow_retime::SHOW[crate::flow_retime::SHOW_CONFIDENCE as usize], "Confidence");
    // A drawing is shown as it is.
    let at = Host::new(0.0, 136_071);
    assert_eq!(run(&at, &[("show", Value::Enum(crate::flow_retime::SHOW_CONFIDENCE))]).img, frame(0));
}

/// A float Vectors In layer without motion (R = G = 0) is no motion, not
/// 8-bit's −128 px; an 8-bit layer with a transparent pixel is still read as 8-bit.
#[test]
fn a_still_float_vectors_layer_is_no_motion() {
    let still = Image::filled(4, 2, [0.0, 0.0, 0.0, 1.0]);
    let f = vectors_from(&still, [4.0, 2.0], &still, [4.0, 2.0], 1.0);
    assert!(f.fw.iter().chain(&f.bw).all(|v| v[0] == 0.0 && v[1] == 0.0), "{:?}", f.fw[0]);
    // Slow motion right in a still background: float, 0.5 px.
    let mut slow = still.clone();
    slow.data[1] = [0.5, 0.0, 0.0, 1.0];
    let f = vectors_from(&slow, [4.0, 2.0], &slow, [4.0, 2.0], 1.0);
    assert_eq!((f.fw[0], f.fw[1]), ([0.0, 0.0], [0.5, 0.0]));
    // 8-bit: 0.5 grey is no motion, a transparent pixel doesn't make it float.
    let mut eight = Image::filled(4, 2, [0.5, 0.5, 0.0, 1.0]);
    eight.data[0] = [0.0; 4];
    let f = vectors_from(&eight, [4.0, 2.0], &eight, [4.0, 2.0], 1.0);
    assert_eq!(f.fw[1], [0.0, 0.0]);
}

/// Vectors Encoding: a float layer of a pan under 1 px per frame (R in
/// 0..1, G = 0 everywhere) read as Float is its true motion, as 8-bit ±128 px, and Auto still
/// guesses 8-bit (today's rule: old projects render as before); an all-zero layer read as Float is
/// no motion. The choice reaches the in-between; an instance saved before it reads Auto.
#[test]
fn vectors_encoding_forces_the_decode() {
    let _t = crate::flow_lib::tests::turn();
    let mut slow = Image::filled(4, 2, [0.25, 0.0, 0.0, 1.0]);
    slow.data[3] = [0.75, 0.0, 0.0, 1.0];
    let read = |img: &Image, enc: Encoding| vectors_from_as(img, [4.0, 2.0], img, [4.0, 2.0], 1.0, enc);
    let float = read(&slow, Encoding::Float);
    assert_eq!((float.fw[0], float.fw[3], float.bw[3]), ([0.25, 0.0], [0.75, 0.0], [-0.75, -0.0]));
    let eight = read(&slow, Encoding::EightBit);
    assert_eq!((eight.fw[0], eight.fw[3]), ([-64.0, -128.0], [64.0, -128.0]));
    let auto = read(&slow, Encoding::Auto);
    assert_eq!((auto.fw.clone(), auto.bw.clone()), (eight.fw.clone(), eight.bw.clone()), "Auto: the 8-bit guess");
    assert_eq!(auto, vectors_from(&slow, [4.0, 2.0], &slow, [4.0, 2.0], 1.0));
    let zero = read(&Image::filled(4, 2, [0.0; 4]), Encoding::Float);
    assert!(zero.fw.iter().chain(&zero.bw).all(|v| v[0] == 0.0 && v[1] == 0.0));
    // The parameter: appended, Auto by default and when missing or unknown.
    let spec = crate::find(ID).unwrap();
    let i = spec.params.iter().position(|p| p.id == VECTORS_ENCODING).unwrap();
    assert_eq!(spec.params[i - 1].id, VECTORS_SCALE, "after Vectors Scale");
    assert_eq!(ENCODINGS, ["Auto", "Float", "8-bit"]);
    let enc = |v: Option<u32>| {
        let mut pr = params_with(&[]);
        match v {
            Some(v) => pr.values.insert(VECTORS_ENCODING.to_string(), Value::Enum(v)),
            None => pr.values.remove(VECTORS_ENCODING),
        };
        crate::flow_retime::settings(&pr).layers.vectors_encoding
    };
    assert_eq!(
        [enc(None), enc(Some(0)), enc(Some(1)), enc(Some(2)), enc(Some(9))],
        [Encoding::Auto, Encoding::Auto, Encoding::Float, Encoding::EightBit, Encoding::Auto]
    );
    assert!(crate::flow_retime::shown(VECTORS_ENCODING, &|k: &str| if k == "interp" { 4 } else { 0 }));
    // Through the render: the host's float layer (3 px) as Float is Auto's; forced 8-bit isn't.
    let vectors = (VECTORS_IN, Value::Layer(Some(VECTORS)));
    let with = |e: u32| run(&Host::new(MID, 136_080 + u64::from(e)), &[vectors.clone(), (VECTORS_ENCODING, Value::Enum(e))]).img;
    let (auto, float, eight) = (with(0), with(1), with(2));
    assert_eq!(float, auto);
    assert_ne!(eight, auto);
}

/// Through the render: a float vectors layer of slow motion (0.75 px per
/// frame: every R and G in 0..1, no pixel at R = G = 0) with Vectors Encoding ▸ Float is the
/// in-between of that motion (the 3 px layer × Vectors Scale 0.25, the same field), while Auto's
/// guess reads it as 8-bit and warps elsewhere.
#[test]
fn a_slow_float_vectors_layer_renders_its_motion_with_float() {
    let _t = crate::flow_lib::tests::turn();
    let with = |id: u64, enc: u32, scale: f64, host: u64| {
        let vals = [(VECTORS_IN, Value::Layer(Some(id))), (VECTORS_ENCODING, Value::Enum(enc)), (VECTORS_SCALE, Value::Scalar(scale))];
        run(&Host::new(MID, host), &vals).img
    };
    let truth = with(VECTORS, 0, 0.25, 136_090);
    assert_eq!(with(SLOW, 1, 1.0, 136_091), truth, "Float: the layer's own motion");
    assert_ne!(with(SLOW, 0, 1.0, 136_092), truth, "Auto: read as 8-bit");
}

/// Show ▸ Confidence over a Vectors In pair shows the field the in-between
/// was made on (confidence 1, nothing occluded), not the pair's own measured flow.
#[test]
fn show_confidence_reads_the_vectors_in_field() {
    let _t = crate::flow_lib::tests::turn();
    crate::flow_retime::classic::clear_cache();
    let vectors = (VECTORS_IN, Value::Layer(Some(VECTORS)));
    let shown = run(&Host::new(MID, 136_072), &[vectors.clone(), ("show", Value::Enum(crate::flow_retime::SHOW_CONFIDENCE))]);
    let inbetween = run(&Host::new(MID, 136_072), std::slice::from_ref(&vectors));
    let v = Image::filled(W, H, [3.0, 0.0, 0.0, 1.0]);
    let field = vectors_from(&v, [W as f64, H as f64], &v, [W as f64, H as f64], 1.0);
    assert_eq!(shown.img, confidence_over(inbetween, &field, 0.5).img);
}

// ---------------------------------------------------------------- Override, marker events

/// Override keyed Auto at 0 s, Hold at 2 s and Auto at 3 s (a hold-keyed popup)
/// holds exactly 2 … 3 s; Hold there is the drawing before, Auto the Cel Synth in-between.
#[test]
fn an_override_keyed_hold_holds_exactly_its_span() {
    use effectcraft_keyframe::{Keyframe, evaluate};
    let _t = crate::flow_lib::tests::turn();
    // A time `secs` in (the effects crate has no `effectcraft_time`: the tick count of a key).
    let key = |secs: f64, v: u32| {
        let mut k = Keyframe::new(Default::default(), Value::Enum(v));
        k.time.0 = (secs * 254_016_000_000.0).round() as i64;
        k
    };
    let keys = vec![key(0.0, 0), key(2.0, 1), key(3.0, 0)];
    let at = |secs: f64| evaluate(&keys, key(secs, 0).time, false).unwrap();
    for (secs, held) in [(1.99, false), (2.0, true), (2.5, true), (2.99, true), (3.0, false), (4.0, false)] {
        // The value at `secs` renders the in-between halfway from frame 0 to 1.
        let h = Host::new(MID, 136_080);
        let out = run(&h, &[("override", at(secs))]);
        if held {
            assert_eq!(out.img, frame(0), "{secs} s: held");
        } else {
            assert_ne!(out.img, frame(0), "{secs} s: Cel Synth");
        }
    }
    let s = crate::flow_retime::settings(&params_with(&[("override", Value::Enum(4)), ("interp", Value::Enum(1))]));
    assert!(s.overridden && s.interp == Interp::CelSynth);
    assert!(!crate::flow_retime::settings(&params_with(&[("override", Value::Enum(9))])).overridden, "an unknown index is Auto");
}

/// A `hold` marker event holds the in-betweens over its frames; an Override
/// ignores the events.
#[test]
fn a_hold_event_holds_its_span_and_an_override_ignores_it() {
    use crate::flow_retime::{MarkerEvent, Plan, event_plan, marker_event};
    use effectcraft_flow::{Event, EventKind};
    let s = crate::flow_retime::settings(&params_with(&[("interp", Value::Enum(4))]));
    let hold = [Event { kind: EventKind::Hold, from: 10, to: 11 }];
    assert_eq!(event_plan(&hold, &s, 10, 12, 0.25), Some(Plan::Frame(10)));
    assert_eq!(event_plan(&hold, &s, 10, 12, 0.75), Some(Plan::Frame(10)), "frame 11.5 is in 10 ..= 11");
    assert_eq!(event_plan(&hold, &s, 12, 14, 0.5), None);
    assert_eq!(EventKind::Hold.name(), "hold");
    assert_eq!((marker_event(" Cut "), marker_event("HOLD"), marker_event("cut here")), (Some(MarkerEvent::Cut), Some(MarkerEvent::Hold), None));
    // An Override ignores every event wherever the plan is asked for: a cut
    // in a Per region shot holds without one and is interpolated through with one.
    let forced = crate::flow_retime::settings(&params_with(&[("interp", Value::Enum(4)), ("override", Value::Enum(4))]));
    assert!(forced.overridden);
    assert_eq!(event_plan(&hold, &forced, 10, 12, 0.25), None);
    let region = effectcraft_flow::Region { from: 0, to: 47, kept: (0..48).step_by(2).collect(), ..effectcraft_flow::Region::default() };
    let dr = crate::flow_retime::Drawings::new((0..48).step_by(2).collect(), 2)
        .with_events(vec![Event { kind: EventKind::Cut, from: 12, to: 12 }])
        .with_regions(vec![region]);
    let plans = |s: &crate::flow_retime::Settings| crate::flow_retime::region_plans(&dr, s, 10.5).map(|p| p.into_iter().map(|(p, _)| p).collect::<Vec<_>>());
    assert_eq!(plans(&s), Some(vec![Plan::Frame(10)]), "Auto: held before the cut");
    assert!(matches!(plans(&forced).as_deref(), Some([Plan::Pair { a: 10, b: 12, .. }])), "Override: {:?}", plans(&forced));
}

/// The sRGB picture `img` in working space `ms` (opaque), as the renderer's footage
/// conversion makes it.
fn in_space(img: &Image, ms: crate::ai_matte::ModelSpace) -> Image {
    use effectcraft_color::{ColorSpace, Conversion};
    let Some(c) = Conversion::new(ColorSpace::Srgb, false, ms.space.unwrap_or(ColorSpace::Srgb), ms.linear) else { return img.clone() };
    let mut o = img.clone();
    o.data.iter_mut().for_each(|p| {
        let s = c.apply([p[0], p[1], p[2]]);
        p[..3].copy_from_slice(&s);
    });
    o
}

/// An Auto FG matter that keeps the frames it is given (the bright half matted).
#[derive(Default)]
struct SeenMatter(std::sync::Mutex<Vec<Image>>);

impl crate::ai_matte::Matter for SeenMatter {
    fn fingerprint(&self) -> u64 {
        2704
    }
    fn matte(&self, _: &str, frames: &[&Image]) -> Option<Vec<crate::ai_matte::Matte>> {
        self.0.lock().unwrap().extend(frames.iter().map(|f| (*f).clone()));
        Some(
            frames
                .iter()
                .map(|f| crate::ai_matte::Matte { width: f.width, height: f.height, data: f.data.iter().map(|p| if p[0] > 0.5 { 1.0 } else { 0.0 }).collect() })
                .collect(),
        )
    }
}

/// The same drawings in sRGB, linear sRGB, ACEScg, Rec. 2020 and Display P3: Auto
/// FG's matter sees the same encoded sRGB frames (within the conversions' round trip), and a draft
/// afterwards finds the matte under the same frame (no "pending").
#[test]
fn auto_fg_matter_sees_srgb_in_every_working_space() {
    use crate::ai_matte::ModelSpace;
    use effectcraft_color::ColorSpace;
    let _t = crate::flow_lib::tests::turn();
    let _m = crate::ai_matte::tests::serial();
    let auto = [(AUTO_FG, Value::Bool(true))];
    let spaces = [
        ModelSpace::default(),
        ModelSpace { space: Some(ColorSpace::Srgb), linear: true },
        ModelSpace { space: Some(ColorSpace::AcesCg), linear: true },
        ModelSpace { space: Some(ColorSpace::Rec2020), linear: false },
        ModelSpace { space: Some(ColorSpace::DisplayP3), linear: true },
    ];
    for (n, ms) in spaces.into_iter().enumerate() {
        crate::flow_retime::classic::clear_cache();
        let m = Arc::new(SeenMatter::default());
        crate::ai_matte::purge();
        crate::ai_matte::set_matter(Some(m.clone() as Arc<dyn crate::ai_matte::Matter>));
        let id = 270_400 + n as u64;
        let mut h = Host::new(MID, id);
        h.ms = ms;
        let _ = run(&h, &auto);
        assert!(h.failed.lock().unwrap().is_empty(), "{ms:?}");
        let seen = m.0.lock().unwrap().clone();
        assert_eq!(seen.len(), 2, "{ms:?}: the pair's two drawings");
        for (k, f) in seen.iter().enumerate() {
            let want = frame(k as i64);
            let off = f.data.iter().zip(&want.data).flat_map(|(p, q)| p.iter().zip(q).map(|(x, y)| (x - y).abs())).fold(0.0f32, f32::max);
            assert!(off < 2e-3, "{ms:?}, drawing {k}: the matter saw sRGB (off by {off})");
        }
        let mut d = Host::new(MID, id);
        (d.ms, d.draft) = (ms, true);
        let _ = run(&d, &auto);
        assert!(!matte_pending(id), "{ms:?}: the draft finds the matte");
    }
    crate::ai_matte::set_matter(None);
    crate::ai_matte::purge();
}

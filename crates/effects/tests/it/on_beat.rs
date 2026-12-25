//! Effects on the beat: Flicker and
//! Jolt count their rate from the clip's in point (new instances; saved ones keep Layer Start),
//! and Trigger ▸ Sequence Markers hits on the comp's markers inside the layer's span only.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use effectcraft_effects::{EffectCtx, EffectEnv, EffectHost, LayerPixels, Params, flicker as fl, migrate, on_beat};
use effectcraft_keyframe::Value;

/// A host that knows the layer's in point and the span's markers (layer times).
struct Clip {
    in_point: f64,
    marks: Vec<f64>,
}

impl EffectHost for Clip {
    fn layer(&self, _: u64, _: bool) -> Option<LayerPixels> {
        None
    }
    fn audio(&self, _: u64, _: f64, _: usize, _: u32) -> Option<Vec<f32>> {
        None
    }
    fn in_point(&self) -> Option<f64> {
        Some(self.in_point)
    }
    fn span_markers(&self) -> Option<Vec<f64>> {
        Some(self.marks.clone())
    }
}

fn params(id: &str, vals: &[(&str, Value)]) -> Params {
    let spec = effectcraft_effects::find(id).expect("registered");
    let mut pr = Params { values: spec.params.iter().map(|ps| (ps.id.to_string(), ps.default.clone())).collect() };
    for (k, v) in vals {
        assert!(pr.values.contains_key(*k), "unknown param {k}");
        pr.values.insert(k.to_string(), v.clone());
    }
    pr
}

/// Strobe Hit's look at 2 Hz with every flash kept (Randomness 0): brightness only.
fn strobe(extra: &[(&str, Value)]) -> Params {
    let mut v = vec![
        ("mode", Value::Enum(4)),
        ("rate", Value::Scalar(2.0)),
        ("smoothness", Value::Scalar(0.0)),
        ("randomness", Value::Scalar(0.0)),
        ("targets/brightness", Value::Scalar(1.8)),
    ];
    v.extend_from_slice(extra);
    params(fl::ID, &v)
}

/// Whether Flicker flashes at layer time `t` (its brightness gain is up).
fn lit(pr: &Params, host: Option<&dyn EffectHost>, t: f64) -> bool {
    let env = EffectEnv { frame_rate: 60.0, host, ..Default::default() };
    let ctx = EffectCtx { params: pr, time: t, layer_size: [16.0, 16.0], seed: 3, adjustment: false, env };
    fl::frame(&ctx, 1.0, [0.0, 0.0]).is_some_and(|f| f.m[0][0] > 1.5)
}

/// The layer times in `from..to` (steps of 1/240 s) where a flash starts.
fn onsets(pr: &Params, host: Option<&dyn EffectHost>, from: f64, to: f64) -> Vec<f64> {
    let n = ((to - from) * 240.0).round() as i64;
    let mut out = Vec::new();
    let mut was = lit(pr, host, from - 1.0 / 240.0);
    for i in 0..n {
        let t = from + i as f64 / 240.0;
        let now = lit(pr, host, t);
        if now && !was {
            out.push(t);
        }
        was = now;
    }
    out
}

fn near(a: &[f64], b: &[f64]) -> bool {
    // Within one 1/240 s sample (a boundary that rounds to just under the cell edge).
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1.5 / 240.0)
}

/// The plan's case: a clip whose layer starts at comp 10.3 s, cut in at comp 12.0 s. Strobe Hit at
/// 2 Hz flashes at comp 12.0, 12.5 and 13.0 (Clip In Point); Layer Start was off the beat.
#[test]
fn a_strobe_on_a_clip_cut_on_the_beat_flashes_on_the_beat() {
    let start = 10.3;
    let host = Clip { in_point: 12.0 - start, marks: Vec::new() };
    let comp = |ts: Vec<f64>| ts.into_iter().map(|t| ((t + start) * 1e6).round() / 1e6).collect::<Vec<_>>();
    let pr = strobe(&[]);
    assert_eq!(pr.e(fl::PHASE_FROM), on_beat::PHASE_IN_POINT, "a new instance counts from the clip's in point");
    let hits = comp(onsets(&pr, Some(&host), 12.0 - start, 13.2 - start));
    assert!(near(&hits, &[12.0, 12.5, 13.0]), "Clip In Point: {hits:?}");
    let old = strobe(&[(fl::PHASE_FROM, Value::Enum(on_beat::PHASE_LAYER_START))]);
    let hits = comp(onsets(&old, Some(&host), 12.0 - start, 13.2 - start));
    assert!(near(&hits, &[12.3, 12.8]), "Layer Start counts from comp 10.3 s: {hits:?}");
}

/// Saved instances open on Layer Start (their renders don't move); without a host (or an in point
/// it doesn't know) Clip In Point is Layer Start, bit for bit.
#[test]
fn saved_instances_keep_layer_start_and_no_host_is_layer_start() {
    assert_eq!(migrate::legacy_default(fl::ID, fl::PHASE_FROM), Some(Value::Enum(on_beat::PHASE_LAYER_START)));
    let pr = strobe(&[("smoothness", Value::Scalar(60.0)), ("randomness", Value::Scalar(40.0)), ("targets/jitter", Value::Scalar(5.0))]);
    for i in 0..40 {
        let t = 0.037 * f64::from(i);
        let env = EffectEnv { frame_rate: 60.0, ..Default::default() };
        let ctx = EffectCtx { params: &pr, time: t, layer_size: [16.0, 16.0], seed: 3, adjustment: false, env };
        let curve = effectcraft_effects::radiant_glow::curve(&ctx);
        assert_eq!(fl::frame(&ctx, 1.0, [0.0, 0.0]), fl::frame_from(&pr, 3, t, 60.0, curve, 1.0, [0.0, 0.0]), "t = {t}");
    }
}

/// Trigger ▸ Sequence Markers: markers at 1, 2, 3 s hit there and nowhere else, in Flicker (any
/// Mode).
#[test]
fn sequence_markers_hit_at_the_markers_only() {
    let host = Clip { in_point: 0.0, marks: vec![1.0, 2.0, 3.0] };
    let markers = ("trigger", Value::Enum(on_beat::FLICKER_TRIGGER_MARKERS));
    for mode in 0..5 {
        let pr = strobe(&[markers.clone(), ("mode", Value::Enum(mode)), ("rate", Value::Scalar(8.0))]);
        let hits = onsets(&pr, Some(&host), 0.0, 4.0);
        assert!(near(&hits, &[1.0, 2.0, 3.0]), "mode {mode}: {hits:?}");
        assert!(!lit(&pr, Some(&host), 1.5) && !lit(&pr, Some(&host), 0.5), "mode {mode}: dark between the markers");
    }
    // No host (no markers): no hits.
    assert!(onsets(&strobe(&[markers]), None, 0.0, 4.0).is_empty());
}

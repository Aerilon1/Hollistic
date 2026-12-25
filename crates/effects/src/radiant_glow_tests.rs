//! Radiant Glow on the CPU (the GPU's oracle; the GPU side is
//! `effectcraft-gpu` `tests_fx_sig_glow`).

use super::*;
use crate::{EffectEnv, run_fx};

fn linear() -> EffectEnv<'static> {
    EffectEnv { working_linear: true, ..Default::default() }
}

/// An opaque black `n` × `n` image with a grey Gaussian blob (σ `sigma`, peak `peak`) in the
/// middle.
fn blob(n: u32, sigma: f32, peak: f32) -> Image {
    let mut img = Image::filled(n, n, [0.0, 0.0, 0.0, 1.0]);
    let c = n as f32 / 2.0;
    for y in 0..n {
        for x in 0..n {
            let d2 = (x as f32 + 0.5 - c).powi(2) + (y as f32 + 0.5 - c).powi(2);
            let v = peak * (-d2 / (2.0 * sigma * sigma)).exp();
            img.set(x, y, [v, v, v, 1.0]);
        }
    }
    img
}

/// Per-channel sums of `out − src` (the added light), RGB.
fn added(src: &Image, out: &Image) -> [f64; 3] {
    assert_eq!((src.width, src.height), (out.width, out.height));
    let mut s = [0.0f64; 3];
    for (a, b) in src.data.iter().zip(&out.data) {
        for c in 0..3 {
            s[c] += f64::from(b[c] - a[c]);
        }
    }
    s
}

fn energy(img: &Image) -> f64 {
    img.data.iter().map(|p| f64::from(p[0] + p[1] + p[2])).sum()
}

/// The glow alone, one channel, with its centre and its variances along x and y.
fn moments(src: &Image, out: &Image, c: usize) -> (f64, f64) {
    let w = src.width as usize;
    let g: Vec<f64> = src.data.iter().zip(&out.data).map(|(a, b)| f64::from(b[c] - a[c]).max(0.0)).collect();
    let sum: f64 = g.iter().sum();
    let (mut cx, mut cy) = (0.0, 0.0);
    for (i, v) in g.iter().enumerate() {
        cx += v * (i % w) as f64;
        cy += v * (i / w) as f64;
    }
    let (cx, cy) = (cx / sum, cy / sum);
    let (mut vx, mut vy) = (0.0, 0.0);
    for (i, v) in g.iter().enumerate() {
        vx += v * ((i % w) as f64 - cx).powi(2);
        vy += v * ((i / w) as f64 - cy).powi(2);
    }
    (vx / sum, vy / sum)
}

const WHOLE: (&str, Value) = ("advanced/source", Value::Enum(1));
const NO_PAD: (&str, Value) = ("advanced/padEdges", Value::Enum(1));

#[test]
fn radiant_glow_popups_are_append_only() {
    // Saved projects store the index: never reorder or remove, only append.
    assert_eq!(COLORS, ["Source", "Tint"]);
    assert_eq!(SOURCES, ["Highlights", "Whole Layer", "Layer Matte"]);
    assert_eq!(COMPOSITES, ["Add", "Screen", "Glow Only"]);
    assert_eq!(PAD_EDGES, ["To Comp Size", "None"]);
    assert_eq!(ALPHAS, ["Extend", "Keep"]);
    let spec = crate::find(ID).expect("registered");
    assert_eq!(spec.category, "Stylize");
    assert!(spec.gpu && spec.float);
    assert!(crate::GPU_EFFECTS.contains(&ID));
    assert!(!crate::is_time_dependent(ID), "a pure function of the frame");
}

#[test]
fn energy_is_exposure() {
    let src = blob(512, 10.0, 0.5);
    let e = energy(&src);
    for (exposure, want) in [(0.0, 1.0), (1.0, 2.0), (-1.0, 0.5)] {
        for radius in [8.0, 32.0] {
            let vals = [WHOLE, NO_PAD, ("radius", Value::Scalar(radius)), ("exposure", Value::Scalar(exposure))];
            let out = run_fx(ID, &vals, src.clone(), 0.0, linear());
            let a = added(&src, &out.img);
            let ratio = (a[0] + a[1] + a[2]) / e;
            assert!((ratio / want - 1.0).abs() < 0.05, "exposure {exposure} radius {radius}: added / source = {ratio}, want {want}");
        }
    }
    // Amount scales it.
    let vals = [WHOLE, NO_PAD, ("amount", Value::Scalar(25.0))];
    let out = run_fx(ID, &vals, src.clone(), 0.0, linear());
    let a = added(&src, &out.img);
    assert!(((a[0] + a[1] + a[2]) / e / 0.25 - 1.0).abs() < 0.05);
}

#[test]
fn radius_animates_smoothly() {
    let src = blob(256, 6.0, 0.5);
    let mut prev: Option<f64> = None;
    let mut r = 4.0;
    while r < 400.0 {
        let vals = [WHOLE, NO_PAD, ("radius", Value::Scalar(r))];
        let out = run_fx(ID, &vals, src.clone(), 0.0, linear());
        let e = energy(&out.img);
        if let Some(p) = prev {
            assert!(((e - p) / p).abs() <= 0.02, "radius {r}: output energy {e} after {p}");
        }
        prev = Some(e);
        r *= 1.07;
    }
    // Below 2 px the glow fades in instead of jumping.
    let e = |r: f64| {
        let out = run_fx(ID, &[WHOLE, NO_PAD, ("radius", Value::Scalar(r))], src.clone(), 0.0, linear());
        let a = added(&src, &out.img);
        a[0] + a[1] + a[2]
    };
    assert!(e(0.0).abs() < 1e-6);
    assert!(e(1.2) < e(1.6) && e(1.6) < e(2.0));
}

#[test]
fn hdr_1000_has_no_nan() {
    let mut img = Image::filled(48, 32, [0.1, 0.1, 0.1, 1.0]);
    for y in 10..20 {
        for x in 12..30 {
            img.set(x, y, [1000.0, 1000.0, 1000.0, 1.0]);
        }
    }
    img.set(2, 2, [1000.0, 0.0, -5.0, 0.5]);
    let looks: [&[(&str, Value)]; 5] = [
        &[],
        &[("advanced/rollOff", Value::Scalar(50.0))],
        &[("advanced/composite", Value::Enum(1)), ("advanced/chromaticSpread", Value::Scalar(1.5))],
        &[("advanced/composite", Value::Enum(2)), ("color", Value::Enum(1)), ("exposure", Value::Scalar(10.0))],
        &[WHOLE, ("advanced/aspect", Value::Scalar(10.0)), ("advanced/angle", Value::Scalar(30.0))],
    ];
    for env in [EffectEnv::default(), linear()] {
        for vals in looks {
            let out = run_fx(ID, vals, img.clone(), 0.0, env);
            assert!(out.img.data.iter().flatten().all(|v| v.is_finite()), "{vals:?}: a NaN or infinity");
        }
    }
}

#[test]
fn halo_over_transparency() {
    let mut img = Image::new(64, 64);
    for y in 30..34 {
        for x in 30..34 {
            img.set(x, y, [1.0, 1.0, 1.0, 1.0]);
        }
    }
    let base = [WHOLE, NO_PAD, ("radius", Value::Scalar(16.0)), ("exposure", Value::Scalar(2.0))];
    let out = run_fx(ID, &base, img.clone(), 0.0, EffectEnv::default());
    assert!(out.img.get(24, 32)[3] > 0.01, "Extend: the halo shows over transparency: {:?}", out.img.get(24, 32));
    assert!(out.img.get(24, 32)[0] > 0.0);
    let mut keep = base.to_vec();
    keep.push(("advanced/alpha", Value::Enum(1)));
    let out = run_fx(ID, &keep, img.clone(), 0.0, EffectEnv::default());
    for (a, b) in img.data.iter().zip(&out.img.data) {
        assert_eq!(a[3], b[3], "Keep leaves alpha alone");
        assert!(b[3] > 0.0 || b[..3] == [0.0; 3], "no colour without alpha: {b:?}");
    }
}

#[test]
fn spread_shifts_the_channels_and_keeps_their_energy() {
    // A dim blob (peak 0.05, was 1.0): the first level's Karis weights
    // (1 / (1 + luma)) drop ~5 % of a peak-1 blob's light at its edges, while the level-0 term
    // (`Plan::w0`, the source itself) doesn't go through them. Blue's spread moves part of its
    // weight onto that term, so at peak 1 it came out 1.8 % brighter than green and red, which is
    // Karis' cost (`energy_is_exposure` allows 5 %), not the per-channel normalisation this checks.
    let src = blob(512, 3.0, 0.05);
    for spread in [0.0, 1.0] {
        let vals = [WHOLE, NO_PAD, ("radius", Value::Scalar(8.0)), ("advanced/chromaticSpread", Value::Scalar(spread))];
        let out = run_fx(ID, &vals, src.clone(), 0.0, linear());
        let a = added(&src, &out.img);
        // Spread 0: the same weights on a grey source; spread 1: normalised per channel (the
        // wider red reaches the edges a little).
        let tol = if spread == 0.0 { 1e-5 } else { 1e-2 };
        for c in [0, 2] {
            assert!((a[c] / a[1] - 1.0).abs() < tol, "spread {spread}: channel energies {a:?}");
        }
        let (r, b) = (moments(&src, &out.img, 0).0, moments(&src, &out.img, 2).0);
        if spread == 0.0 {
            assert!((r / b - 1.0).abs() < 1e-3, "spread 0: the same shape ({r} vs {b})");
        } else {
            assert!(r > b * 1.5, "spread 1: red reaches further than blue ({r} vs {b})");
        }
    }
}

#[test]
fn aspect_4_widens_horizontally() {
    let src = blob(512, 1.5, 1.0);
    let vals = [WHOLE, NO_PAD, ("radius", Value::Scalar(16.0)), ("advanced/aspect", Value::Scalar(4.0))];
    let out = run_fx(ID, &vals, src.clone(), 0.0, linear());
    let (vx, vy) = moments(&src, &out.img, 1);
    assert!((vx / vy).sqrt() >= 3.0, "aspect 4: {} times as wide as tall", (vx / vy).sqrt());
    // Angle 90 turns it.
    let vals = [WHOLE, NO_PAD, ("radius", Value::Scalar(16.0)), ("advanced/aspect", Value::Scalar(4.0)), ("advanced/angle", Value::Scalar(90.0))];
    let out = run_fx(ID, &vals, src.clone(), 0.0, linear());
    let (vx, vy) = moments(&src, &out.img, 1);
    assert!((vy / vx).sqrt() >= 3.0, "angle 90: {} times as tall as wide", (vy / vx).sqrt());
}

#[test]
fn aspect_1_is_the_plain_tent() {
    let t = tent_shape(1.0, 0.0);
    assert_eq!((t.n, t.inv), (1, 0.25));
    assert!((t.along[0] - 1.0).abs() < 1e-6 && t.along[1].abs() < 1e-6);
    let t = tent_shape(10.0, 0.0);
    assert!(t.n > 1 && t.n <= MAX_TENT_N);
    let t = tent_shape(f64::NAN, f64::INFINITY);
    assert_eq!(t.n, 1);
}

#[test]
fn half_scale_shifts_the_octaves() {
    let params = |vals: &[(&str, Value)]| {
        let spec = crate::find(ID).expect("registered");
        let mut p = Params { values: spec.params.iter().map(|ps| (ps.id.to_string(), crate::default_value(ps, [512.0, 512.0]))).collect() };
        for (k, v) in vals {
            p.values.insert(k.to_string(), v.clone());
        }
        p
    };
    let pr = params(&[("radius", Value::Scalar(40.0))]);
    let full = plan_from(&pr, 0, 1.0, 512, 512);
    let half = plan_from(&pr, 0, 0.5, 256, 256);
    assert_eq!(full.w0, [0.0; 4], "at full resolution the source itself has no weight");
    assert_eq!(half.levels + 1, full.levels);
    let close = |a: [f32; 4], b: [f32; 4]| a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-6);
    assert!(close(half.w0, full.weights[0]), "Half's level 0 is Full's level 1");
    for k in 0..half.levels {
        assert!(close(half.weights[k], full.weights[k + 1]), "level {k}");
    }
    // Each channel's weights add up to Amount × 2^Exposure.
    for c in 0..4 {
        let s: f32 = full.w0[c] + full.weights.iter().map(|w| w[c]).sum::<f32>();
        assert!((s - 1.0).abs() < 1e-5, "channel {c}: {s}");
    }
}

#[test]
fn pads_are_capped_and_skipped() {
    let spec = crate::find(ID).expect("registered");
    let size = [3840.0, 2160.0];
    let mut pr = Params { values: spec.params.iter().map(|ps| (ps.id.to_string(), crate::default_value(ps, size))).collect() };
    pr.values.insert("radius".into(), Value::Scalar(4000.0));
    let ctx = |pr: &Params, adjustment: bool| {
        let pr: &'static Params = Box::leak(Box::new(pr.clone()));
        EffectCtx { params: pr, time: 0.0, layer_size: size, seed: 1, adjustment, env: Default::default() }
    };
    let d = pad_px(&ctx(&pr, false), 1.0, 3840, 2160);
    let area = (3840.0 + 2.0 * d as f64) * (2160.0 + 2.0 * d as f64);
    assert!(d > 0 && area <= PAD_BUDGET_PX, "pad {d}: {area} px");
    assert_eq!(pad_px(&ctx(&pr, true), 1.0, 3840, 2160), 0, "adjustment layers don't pad");
    // A small title gets the radius, capped by its diagonal.
    let small = EffectCtx { layer_size: [400.0, 100.0], ..ctx(&pr, false) };
    assert_eq!(pad_px(&small, 1.0, 400, 100), 412);
    assert_eq!(pad_px(&small, 0.5, 200, 50), 206);
    pr.values.insert("advanced/padEdges".into(), Value::Enum(1));
    assert_eq!(pad_px(&ctx(&pr, false), 1.0, 3840, 2160), 0);
}

#[test]
fn whole_layer_on_a_transparent_layer_keeps_premultiplied_colour() {
    // A layer fading to 50 % alpha: the glow's light is premultiplied, so no dark fringe and no
    // colour above alpha where nothing glows.
    let mut img = Image::new(32, 8);
    for y in 0..8 {
        for x in 0..32 {
            let a = 0.5 * x as f32 / 31.0;
            img.set(x, y, [a, a, a, a]);
        }
    }
    let out = run_fx(ID, &[WHOLE, NO_PAD, ("radius", Value::Scalar(4.0))], img, 0.0, EffectEnv::default());
    for p in &out.img.data {
        assert!(p[3] >= 0.0 && p[3] <= 1.0 && p.iter().all(|v| v.is_finite()), "{p:?}");
    }
}

// Control visibility.

#[test]
fn radiant_glow_hides_controls_its_switches_turn_off() {
    let shown = |param: &str, color: u32, source: u32| {
        crate::catalog::param_shown(ID, param, &|id| match id {
            "color" => Some(Value::Enum(color)),
            "advanced/source" => Some(Value::Enum(source)),
            _ => None,
        })
    };
    assert!(!shown("tint", 0, SOURCE_HIGHLIGHTS), "Tint with Color ▸ Source");
    assert!(shown("tint", 1, SOURCE_HIGHLIGHTS), "Tint with Color ▸ Tint");
    for param in ["threshold", "knee"] {
        assert!(shown(param, 0, SOURCE_HIGHLIGHTS), "{param} with Highlights");
        assert!(!shown(param, 0, SOURCE_WHOLE), "{param} with Whole Layer");
        assert!(!shown(param, 0, SOURCE_MATTE), "{param} with Layer Matte");
    }
    assert!(!shown(MATTE_LAYER, 0, SOURCE_HIGHLIGHTS), "matte layer with Highlights");
    assert!(shown(MATTE_LAYER, 0, SOURCE_MATTE), "matte layer with Layer Matte");
    assert!(shown("radius", 0, SOURCE_WHOLE) && shown("advanced/aspect", 0, SOURCE_WHOLE));
    let spec = crate::find(ID).expect("Radiant Glow is registered");
    let mut next = 1;
    let g = crate::instantiate(spec, &mut effectcraft_project::build::Ids(&mut next), spec.name, [64.0, 64.0]);
    assert_eq!(g.sub("advanced").map(|s| s.name.as_str()), Some("Advanced"));
}

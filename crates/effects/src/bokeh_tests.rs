//! Bokeh Blur on the CPU (the GPU's oracle; the GPU side is `effectcraft-gpu`
//! `tests_fx_sig_bokeh`).

use super::*;
use crate::{EffectEnv, run_fx};

fn linear() -> EffectEnv<'static> {
    EffectEnv { working_linear: true, ..Default::default() }
}

fn n(v: f64) -> Value {
    num(v)
}

fn e(i: u32) -> Value {
    Value::Enum(i)
}

/// The effect's parameters: defaults, then `vals`.
fn params(vals: &[(&str, Value)]) -> Params {
    let spec = crate::find(ID).expect("registered");
    let mut pr = Params { values: spec.params.iter().map(|ps| (ps.id.to_string(), crate::default_value(ps, [100.0, 100.0]))).collect() };
    for (k, v) in vals {
        pr.values.insert(k.to_string(), v.clone());
    }
    pr
}

/// A transparent `size` × `size` image with one opaque pixel of value `v` in the middle.
fn dot(size: u32, v: f32) -> Image {
    let mut img = Image::new(size, size);
    img.set(size / 2, size / 2, [v, v, v, 1.0]);
    img
}

/// Where `dot`'s pixel sits in `out` (the buffer was padded).
fn centre(size: u32, out: &Buf) -> (i64, i64) {
    ((size / 2) as i64 + out.offset[0] as i64, (size / 2) as i64 + out.offset[1] as i64)
}

/// A deterministic pseudo-random value in 0..1.
fn rnd(i: u64) -> f32 {
    let h = hash32((i as u32) ^ hash32((i >> 32) as u32 ^ 0x2545_f491));
    (h >> 8) as f32 / 16_777_216.0
}

/// Random opaque-ish colours, some HDR.
fn noise_image(w: u32, h: u32) -> Image {
    let mut img = Image::new(w, h);
    for (i, p) in img.data.iter_mut().enumerate() {
        let k = i as u64 * 4;
        let a = 0.25 + 0.75 * rnd(k + 3);
        let hot = if rnd(k + 7) > 0.95 { 30.0 } else { 1.0 };
        *p = [rnd(k) * a * hot, rnd(k + 1) * a, rnd(k + 2) * a, a];
    }
    img
}

/// A dark ground with a few small HDR point lights (opaque).
fn point_lights(w: u32, h: u32) -> Image {
    let mut img = Image::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let g = 0.05 + 0.1 * x as f32 / w as f32;
            img.set(x, y, [g, g, g, 1.0]);
        }
    }
    for (i, (fx, fy)) in [(0.2, 0.3), (0.7, 0.6), (0.5, 0.9), (0.9, 0.1), (0.35, 0.65)].into_iter().enumerate() {
        let (x, y) = ((fx * w as f32) as u32, (fy * h as f32) as u32);
        let v = [8.0, 30.0, 2.0, 120.0, 15.0][i];
        img.set(x.min(w - 1), y.min(h - 1), [v, v * 0.7, v * 0.4, 1.0]);
    }
    img
}

fn sum(img: &Image) -> [f64; 4] {
    let mut s = [0.0f64; 4];
    for p in &img.data {
        for c in 0..4 {
            s[c] += f64::from(p[c]);
        }
    }
    s
}

#[test]
fn bokeh_popups_are_append_only() {
    // Saved projects store the index: never reorder or remove, only append.
    assert_eq!(SHAPES, ["Circle", "Triangle", "Square", "Pentagon", "Hexagon", "Heptagon", "Octagon", "Nonagon", "Decagon"]);
    assert_eq!(BUBBLES, ["Off", "Rim", "Onion Ring"]);
    assert_eq!(QUALITIES, ["Auto", "Exact"]);
    assert_eq!(EDGES, ["Transparent", "Repeat"]);
    let spec = crate::find(ID).expect("registered");
    assert_eq!(spec.category, "Blur & Sharpen");
    assert!(spec.gpu && spec.float);
    assert!(crate::GPU_EFFECTS.contains(&ID));
    // Noise's grain changes every frame (the layer cache must not keep a frame's grain).
    assert!(crate::is_time_dependent(ID), "the grain moves with the layer time");
}

#[test]
fn radius_0_is_identity() {
    // No blur, no grain: the buffer is untouched.
    let img = noise_image(23, 17);
    let out = run_fx(ID, &[("radius", n(0.0)), ("boost", n(300.0))], img.clone(), 0.0, EffectEnv::default());
    assert_eq!((out.img.width, out.img.height), (23, 17));
    assert!(out.img.data == img.data);
    // The steps themselves (decode, boost, unboost, encode) round-trip within 1e-5 in linear light,
    // relative to the larger of the channel and the pixel's luminance (`boost_round_trips`'
    // contract). not relative to each encoded channel: the chroma lift
    // cancels in f32 at the pixel's luminance, so a channel far below a hot pixel's luminance (G
    // 0.66 next to R 20.2, sRGB) comes back within 1e-5 of the luminance, which the encode then
    // magnifies to 5e-5 of that small channel.
    for curve in [0, 1, 2] {
        let pr = params(&[("radius", n(0.0)), ("boost", n(250.0)), ("threshold", n(0.3)), ("highlights/saturation", n(80.0))]);
        let pl = plan_from(&pr, curve, 1.0, false, 0, 0.0);
        assert!(pl.gain > 0.0);
        let back = process(&pl, &img, [0, 0]);
        for (a, b) in img.data.iter().zip(&back.data) {
            assert_eq!(a[3], b[3], "curve {curve}: alpha");
            let (la, lb) = (rg::lin(curve, *a), rg::lin(curve, *b));
            let scale = crate::bokeh_core::lum(la).abs();
            for c in 0..3 {
                assert!((la[c] - lb[c]).abs() <= 1e-5 * la[c].abs().max(scale).max(1e-3), "curve {curve}: {a:?} → {b:?}");
            }
        }
    }
}

/// A single bright pixel (boost off, Exact, no smoothing) becomes the polygon: its area within
/// 2 % of the regular polygon's and its vertices within 2° of Rotation + k · 360° / sides.
#[test]
fn a_bright_pixel_becomes_the_polygon() {
    let (size, r) = (161u32, 60.0f64);
    for sides in [5u32, 6, 8] {
        for rot in [0.0f64, 30.0] {
            let vals = [("radius", n(r)), ("shape", e(sides - 2)), ("rotation", n(rot)), ("boost", n(0.0)), ("smoothness", n(0.0)), ("extras/quality", e(1))];
            let out = run_fx(ID, &vals, dot(size, 1.0), 0.0, linear());
            let (cx, cy) = centre(size, &out);
            let alpha: Vec<f32> = out.img.data.iter().map(|p| p[3]).collect();
            let max = alpha.iter().copied().fold(0.0f32, f32::max);
            let area = alpha.iter().map(|a| f64::from(*a)).sum::<f64>() / f64::from(max);
            let k = sides as f64;
            let want = k / 2.0 * r * r * (std::f64::consts::TAU / k).sin();
            assert!((area - want).abs() / want < 0.02, "{sides} sides at {rot}°: area {area:.1} vs {want:.1}");

            let w = out.img.width as i64;
            let lit: Vec<(f64, f64)> = alpha
                .iter()
                .enumerate()
                .filter(|(_, a)| **a > 0.5 * max)
                .map(|(i, _)| {
                    let (dx, dy) = ((i as i64 % w - cx) as f64, (i as i64 / w - cy) as f64);
                    (dy.atan2(dx).to_degrees(), dx.hypot(dy))
                })
                .collect();
            let seg = 360.0 / k;
            for v in 0..sides {
                let want = rot + seg * v as f64;
                let rel = |a: f64| (a - want + 540.0).rem_euclid(360.0) - 180.0;
                let mut near: Vec<(f64, f64)> = lit.iter().filter(|(a, _)| rel(*a).abs() < seg / 2.0).map(|&(a, d)| (rel(a), d)).collect();
                near.sort_by(|a, b| b.1.total_cmp(&a.1));
                let top = &near[..near.len().min(5)];
                let mean = top.iter().map(|t| t.0).sum::<f64>() / top.len().max(1) as f64;
                assert!(mean.abs() < 2.0, "{sides} sides at {rot}°: vertex {v} is {mean:.2}° off");
            }
        }
    }
}

#[test]
fn energy_is_preserved_with_boost_off() {
    let mut img = Image::new(64, 64);
    for y in 29..35 {
        for x in 29..35 {
            img.set(x, y, [0.3, 0.6, 0.9, 1.0]);
        }
    }
    let want = sum(&img);
    for bubble in [BUBBLE_OFF, BUBBLE_RIM, BUBBLE_ONION] {
        for shape in [0u32, 1, 4] {
            let vals = [("radius", n(10.0)), ("shape", e(shape)), ("boost", n(0.0)), ("aperture/bubble", e(bubble)), ("aperture/rim", n(0.6))];
            let got = sum(&run_fx(ID, &vals, img.clone(), 0.0, linear()).img);
            for c in 0..4 {
                assert!((got[c] - want[c]).abs() <= 1e-4 * want[c], "bubble {bubble} shape {shape} c {c}: {} vs {}", got[c], want[c]);
            }
        }
    }
    // The ladder (radius 40 runs at half size) keeps it within 1 %.
    let got = sum(&run_fx(ID, &[("radius", n(40.0)), ("boost", n(0.0))], img.clone(), 0.0, linear()).img);
    for c in 0..4 {
        assert!((got[c] - want[c]).abs() <= 1e-2 * want[c], "ladder c {c}: {} vs {}", got[c], want[c]);
    }
}

/// PSNR (dB) of `b` against `a` over RGB, peak max(1, the largest value of `a`).
fn psnr(a: &Image, b: &Image) -> f64 {
    assert_eq!((a.width, a.height), (b.width, b.height));
    let mut peak = 1.0f64;
    let mut se = 0.0f64;
    for (p, q) in a.data.iter().zip(&b.data) {
        for c in 0..3 {
            peak = peak.max(f64::from(p[c]));
            se += (f64::from(p[c]) - f64::from(q[c])).powi(2);
        }
    }
    let mse = se / (a.data.len() * 3).max(1) as f64;
    10.0 * (peak * peak / mse.max(1e-30)).log10()
}

#[test]
fn ladder_matches_exact_within_tolerance() {
    let img = point_lights(200, 140);
    let base = [("radius", n(100.0)), ("shape", e(4)), ("boost", n(50.0)), ("smoothness", n(0.0))];
    let auto = run_fx(ID, &base, img.clone(), 0.0, EffectEnv::default());
    let mut exact_vals = base.to_vec();
    exact_vals.push(("extras/quality", e(1)));
    let exact = run_fx(ID, &exact_vals, img, 0.0, EffectEnv::default());
    assert_eq!(auto.offset, exact.offset, "Auto and Exact pad alike");
    let p = psnr(&exact.img, &auto.img);
    eprintln!("ladder vs Exact at radius 100: {p:.1} dB");
    // 30 dB, not the plan's never-run 38: Smoothness 0 gives crisp disc
    // edges, which the ⅛-size level can only return bilinearly spread over ~8 px. Measured
    // 2026-10-16 on this plate: 30.7 dB at r = 100 (r = 30 at ½ size: 32.3; Smoothness 100:
    // 34–35). A 2 × 2 box down instead of the 13-tap pyramid (the plan's first remedy) reached
    // only 32.7 dB at r = 100, not worth a second set of GPU down kernels.
    assert!(p >= 30.0, "the ladder is {p:.1} dB from Exact (needs 30)");
}

/// The gather's work (working pixels × spans) at 4K with Quality ▸ Auto never exceeds that of
/// the largest full-size radius by more than 10 %, whatever the radius.
#[test]
fn cost_follows_the_ladder() {
    let (w, h) = (3840u32, 2160u32);
    let cost = |radius: f64| {
        let pl = plan_from(&params(&[("radius", n(radius)), ("shape", e(4))]), 1, 1.0, false, 0, 0.0);
        let lvl = pl.work_level(w, h);
        let (lw, lh) = if lvl == 0 { (w, h) } else { level_sizes(w, h, lvl)[lvl - 1] };
        let k = kernel(&pl, pl.radius * (lw as f64 / w as f64)).expect("a kernel");
        (lvl, lw as f64 * lh as f64 * k.spans(1).len() as f64)
    };
    let (_, top) = cost(LADDER_RADIUS);
    for radius in [30.0, 50.0, 100.0, 200.0, 400.0, 1000.0] {
        let (lvl, c) = cost(radius);
        assert!(lvl > 0, "radius {radius} uses the ladder");
        assert!(c <= top * 1.1, "radius {radius}: {c:e} span sums vs {top:e} at {LADDER_RADIUS}");
    }
    assert_eq!(ladder_level(100.0, false), 3);
    assert_eq!(ladder_level(48.0, false), 1);
    assert_eq!(ladder_level(500.0, true), 0);
}

/// The second moment of channel `c` around `(cx, cy)`.
fn spread(img: &Image, cx: i64, cy: i64, c: usize) -> f64 {
    let w = img.width as i64;
    let (mut m, mut s) = (0.0f64, 0.0f64);
    for (i, p) in img.data.iter().enumerate() {
        let (dx, dy) = ((i as i64 % w - cx) as f64, (i as i64 / w - cy) as f64);
        m += f64::from(p[c]) * (dx * dx + dy * dy);
        s += f64::from(p[c]);
    }
    m / s
}

#[test]
fn chromatic_fringe_widens_red_and_narrows_blue() {
    let size = 61;
    let run = |fringe: f64| {
        let out = run_fx(
            ID,
            &[("radius", n(12.0)), ("boost", n(0.0)), ("extras/chromaticFringe", n(fringe)), ("extras/quality", e(1))],
            dot(size, 1.0),
            0.0,
            linear(),
        );
        let (cx, cy) = centre(size, &out);
        [0, 1, 2].map(|c| spread(&out.img, cx, cy, c))
    };
    let plain = run(0.0);
    assert!((plain[0] - plain[1]).abs() < 1e-3 && (plain[2] - plain[1]).abs() < 1e-3, "fringe 0 is a plain blur: {plain:?}");
    let f = run(10.0);
    assert!(f[0] > f[1] * 1.15 && f[2] < f[1] * 0.87, "{f:?}");
    assert!((f[1] - plain[1]).abs() < 1e-3, "green keeps its aperture");
}

#[test]
fn rims_brighten_the_edge() {
    let size = 91u32;
    let profile = |vals: &[(&str, Value)]| {
        let mut all = vec![("radius", n(30.0)), ("boost", n(0.0)), ("smoothness", n(0.0)), ("extras/quality", e(1))];
        all.extend(vals.iter().cloned());
        let out = run_fx(ID, &all, dot(size, 1.0), 0.0, linear());
        let (cx, cy) = centre(size, &out);
        (0..=30).map(|d| out.img.get(cx + d, cy)[3]).collect::<Vec<f32>>()
    };
    let flat = profile(&[]);
    assert!((flat[0] - flat[24]).abs() < 1e-6, "a flat disc: {flat:?}");
    let rim = profile(&[("aperture/rim", n(1.0))]);
    assert!(rim[28] > rim[0] * 1.5, "Rim brightens the edge: {rim:?}");
    let bubble = profile(&[("aperture/bubble", e(BUBBLE_RIM)), ("aperture/rim", n(0.5))]);
    assert!(bubble[0] < bubble[28] * 0.35, "a soap bubble is dim inside: {bubble:?}");
    let onion = profile(&[("aperture/bubble", e(BUBBLE_ONION))]);
    // Count the rings as runs brighter than the disc's centre: a ring is 2–3
    // pixels wide, so its brightest pixel need not be 5 % above the one before it (the old
    // single-sample peak test found none of the three rings at 0.4 r, 0.7 r and r).
    let base = onion[0] * 1.2;
    let rings = (1..onion.len()).filter(|&i| onion[i] > base && onion[i - 1] <= base).count();
    assert!(rings >= 3, "onion rings: {onion:?}");
}

#[test]
fn noise_is_deterministic_and_luminance_matched() {
    let mut img = Image::filled(40, 30, [0.5, 0.5, 0.5, 1.0]);
    for y in 0..30 {
        for x in 0..10 {
            img.set(x, y, [0.0, 0.0, 0.0, 1.0]);
        }
    }
    let vals = [("radius", n(0.0)), ("extras/noise", n(50.0))];
    let a = run_fx(ID, &vals, img.clone(), 0.5, linear());
    let b = run_fx(ID, &vals, img.clone(), 0.5, linear());
    let c = run_fx(ID, &vals, img.clone(), 0.54, linear());
    assert!(a.img.data == b.img.data, "same frame, same grain");
    assert!(a.img.data != c.img.data, "another frame, another grain");
    let (mut mean, mut var, mut count) = (0.0f64, 0.0f64, 0.0f64);
    for y in 0..30 {
        for x in 0..40 {
            let p = a.img.get(x, y);
            if x < 10 {
                assert_eq!(p, [0.0, 0.0, 0.0, 1.0], "black stays black");
            } else {
                let d = f64::from(p[0]) - 0.5;
                mean += d;
                var += d * d;
                count += 1.0;
            }
        }
    }
    let (mean, sd) = (mean / count, (var / count).sqrt());
    assert!(mean.abs() < 0.01 && sd > 0.02, "grain mean {mean}, sd {sd}");
}

#[test]
fn repeat_edges_keep_a_flat_field_flat() {
    let img = Image::filled(50, 40, [0.4, 0.4, 0.4, 1.0]);
    for radius in [8.0, 60.0] {
        let out = run_fx(ID, &[("radius", n(radius)), ("extras/edges", e(1))], img.clone(), 0.0, EffectEnv::default());
        assert_eq!((out.img.width, out.img.height, out.offset), (50, 40, [0.0, 0.0]), "Repeat doesn't pad");
        for p in &out.img.data {
            assert!(p.iter().zip([0.4, 0.4, 0.4, 1.0]).all(|(a, b)| (a - b).abs() < 1e-4), "radius {radius}: {p:?}");
        }
        let t = run_fx(ID, &[("radius", n(radius))], img.clone(), 0.0, EffectEnv::default());
        assert!(t.img.width > 50 && t.img.get(0, 0)[3] < 0.5, "Transparent pads and fades the edges");
    }
}

#[test]
fn odd_inputs_do_not_panic() {
    let nan = n(f64::NAN);
    let cases: Vec<Vec<(&str, Value)>> = vec![
        vec![],
        vec![("radius", n(300.0))],
        vec![("radius", nan.clone()), ("boost", nan.clone()), ("threshold", nan.clone()), ("rotation", nan.clone())],
        vec![("radius", n(-5.0)), ("aperture/aspect", n(0.0)), ("aperture/bladeCurvature", n(-9.0))],
        vec![("radius", n(0.4)), ("aperture/bubble", e(2)), ("extras/chromaticFringe", n(-20.0)), ("smoothness", n(100.0))],
        vec![("radius", n(5.0)), ("shape", e(99)), ("aperture/bubble", e(99)), ("extras/edges", e(1)), ("extras/noise", n(100.0))],
        vec![("radius", n(30.0)), ("aperture/aspect", n(10.0)), ("aperture/rim", n(1.0)), ("aperture/bubble", e(1))],
    ];
    for vals in &cases {
        for (w, h) in [(1u32, 1u32), (1, 300), (300, 1), (10, 10)] {
            let out = run_fx(ID, vals, noise_image(w, h), 0.25, EffectEnv::default());
            assert!(out.img.data.iter().flatten().all(|v| v.is_finite()), "{vals:?} on {w}×{h}: NaN");
        }
        let empty = run_fx(ID, vals, Image::new(0, 0), 0.0, EffectEnv::default());
        assert!(empty.img.is_empty());
    }
}

// Group names, control visibility and time dependence.

#[test]
fn bokeh_groups_have_display_names() {
    let spec = crate::find(ID).expect("Bokeh Blur is registered");
    let mut next = 1;
    let g = crate::instantiate(spec, &mut effectcraft_project::build::Ids(&mut next), spec.name, [64.0, 64.0]);
    for (m, name) in [("aperture", "Aperture"), ("highlights", "Highlights"), ("extras", "Extras")] {
        assert_eq!(g.sub(m).map(|s| s.name.as_str()), Some(name), "group {m}");
    }
}

/// Circle hides Blade Curvature, a polygon shows it.
#[test]
fn circle_hides_blade_curvature() {
    let shown = |param: &str, shape: u32| crate::catalog::param_shown(ID, param, &|id| (id == "shape").then_some(Value::Enum(shape)));
    assert!(!shown("aperture/bladeCurvature", 0), "Circle");
    assert!(shown("aperture/bladeCurvature", 4), "Hexagon");
    assert!(shown("aperture/aspect", 0), "Aspect stays with Circle");
}

/// Only the Noise grain reads the clock (the layer cache keys the instance by time only then).
#[test]
fn time_dependent_only_with_noise() {
    let with = |noise: Option<f64>| time_dependent(&|id| (id == "extras/noise").then_some(()).and(noise).map(num));
    assert!(!with(Some(0.0)), "Noise 0");
    assert!(with(Some(10.0)), "Noise 10");
    assert!(!with(Some(f64::NAN)), "a NaN Noise adds no grain");
    assert!(with(None), "unreadable: time dependent");
    assert!(crate::is_time_dependent(ID), "the id stays listed (the GPU run split, the declared-time test)");
    assert!(!crate::instance_time_dependent(ID, &|id| (id == "extras/noise").then_some(num(0.0))));
    assert!(crate::instance_time_dependent(crate::flicker::ID, &|_| None), "other effects by id");
}

/// The row gather is the earlier per-pixel gather bit for bit: one `gather_px` per
/// channel list at every live pixel, 0 elsewhere (a split kernel, both edge modes, rows crossing
/// prefix blocks, a sparse live mask, negative and zero pixels).
#[test]
fn row_gather_is_the_per_pixel_gather_bit_for_bit() {
    let (w, h) = (300u32, 37u32);
    let mut img = noise_image(w, h);
    for (i, p) in img.data.iter_mut().enumerate() {
        if i % 7 == 0 {
            *p = [-p[0], p[1], -0.0, p[3]];
        } else if (i / w as usize) % 5 == 2 {
            *p = [0.0; 4];
        }
    }
    // A row with an infinite edge pixel, one with a NaN one (their repeat terms stay).
    img.set(w - 1, 3, [f32::INFINITY, 1.0, 1.0, 1.0]);
    img.set(0, 11, [f32::NAN, 1.0, 1.0, 1.0]);
    let live = |x: u32, y: u32| (x / 16 + y / 9) % 3 != 1 && y != 20;
    for fringe in [0.0, 8.0] {
        for edges in [0, 1] {
            let pr = params(&[("radius", n(9.5)), ("shape", e(3)), ("extras/chromaticFringe", n(fringe)), ("extras/edges", e(edges))]);
            let pl = plan_from(&pr, 0, 1.0, false, 0, 0.0);
            let k = kernel(&pl, pl.radius).expect("blurs");
            assert_eq!(k.split, fringe > 0.0);
            let got = gather_image_where(&img, &k, pl.repeat, &live);
            let pre = core::block_prefix(&img);
            let inv = |c: usize| k.lists[c].2;
            for y in 0..h {
                for x in 0..w {
                    let want = if !live(x, y) {
                        [0.0; 4]
                    } else {
                        let list = |c: usize| core::gather_px(&pre, &img, k.spans(c), x, y, pl.repeat).map(|v| v * inv(c));
                        let g = list(1);
                        if k.split { [list(0)[0], g[1], list(2)[2], g[3]] } else { g }
                    };
                    let px = got.get(x as i64, y as i64);
                    // NaN payloads aren't kept by the compiler (it may swap an addition's operands).
                    let same = |(a, b): (&f32, &f32)| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan());
                    assert!(px.iter().zip(&want).all(same), "fringe {fringe} edges {edges} at ({x}, {y}): {px:?} vs {want:?}");
                }
            }
        }
    }
}

/// The row gather is the per-pixel gather bit for bit on the sizes the
/// 300 × 37 test doesn't reach: 1-pixel images, one row or column, and radii larger than the
/// image (every span's row clamped or skipped, every span past both edges), with −0 edge pixels.
#[test]
fn row_gather_matches_on_tiny_images_and_radii_past_them() {
    for (w, h) in [(1u32, 1u32), (1, 6), (7, 1), (3, 2), (17, 5)] {
        let mut img = noise_image(w, h);
        for (i, p) in img.data.iter_mut().enumerate() {
            if i % 2 == 0 {
                *p = [-0.0, -p[1], 0.0, p[3]];
            }
        }
        for radius in [2.5, 9.5, 40.0] {
            for fringe in [0.0, 8.0] {
                for edges in [0, 1] {
                    let pr = params(&[("radius", n(radius)), ("shape", e(3)), ("extras/chromaticFringe", n(fringe)), ("extras/edges", e(edges))]);
                    let pl = plan_from(&pr, 0, 1.0, false, 0, 0.0);
                    let Some(k) = kernel(&pl, pl.radius) else { continue };
                    for sparse in [false, true] {
                        let live = |x: u32, y: u32| !sparse || (x + y).is_multiple_of(2);
                        let got = gather_image_where(&img, &k, pl.repeat, &live);
                        let pre = core::block_prefix(&img);
                        for y in 0..h {
                            for x in 0..w {
                                let want = if !live(x, y) {
                                    [0.0; 4]
                                } else {
                                    let list = |c: usize| core::gather_px(&pre, &img, k.spans(c), x, y, pl.repeat).map(|v| v * k.lists[c].2);
                                    let g = list(1);
                                    if k.split { [list(0)[0], g[1], list(2)[2], g[3]] } else { g }
                                };
                                let px = got.get(x as i64, y as i64);
                                let same = |(a, b): (&f32, &f32)| a.to_bits() == b.to_bits();
                                assert!(
                                    px.iter().zip(&want).all(same),
                                    "{w}x{h} r {radius} fringe {fringe} edges {edges} sparse {sparse} at ({x}, {y}): {px:?} vs {want:?}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

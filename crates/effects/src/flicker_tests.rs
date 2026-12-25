//! Flicker on the CPU (the GPU's oracle; the GPU side is `effectcraft-gpu`
//! `tests_fx_sig_flicker`).

use super::*;
use crate::EffectEnv;

fn n(v: f64) -> Value {
    Value::Scalar(v)
}

fn e(i: u32) -> Value {
    Value::Enum(i)
}

fn params(vals: &[(&str, Value)]) -> Params {
    let spec = crate::find(ID).expect("registered");
    let mut pr = Params { values: spec.params.iter().map(|ps| (ps.id.to_string(), ps.default.clone())).collect() };
    for (k, v) in vals {
        pr.values.insert(k.to_string(), v.clone());
    }
    pr
}

/// The effect on `img` at layer time `t`, comp rate `fps`, in `env`'s working space.
fn run_env(vals: &[(&str, Value)], img: &Image, t: f64, fps: f64, linear: bool) -> Buf {
    let pr = params(vals);
    let env = EffectEnv { frame_rate: fps, working_linear: linear, ..Default::default() };
    let ctx = EffectCtx { params: &pr, time: t, layer_size: [img.width as f64, img.height as f64], seed: 5, adjustment: false, env };
    render(&ctx, Buf { img: img.clone(), offset: [0.0, 0.0], scale: 1.0, draw_scale: 1.0 })
}

fn run(vals: &[(&str, Value)], img: &Image, t: f64) -> Buf {
    run_env(vals, img, t, 30.0, false)
}

/// Smooth colours with a soft alpha edge on the right (premultiplied).
fn colours(w: u32, h: u32) -> Image {
    let mut img = Image::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let (u, v) = ((x as f32 + 0.5) / w as f32, (y as f32 + 0.5) / h as f32);
            let a = ((1.0 - u) * 4.0).clamp(0.1, 1.0);
            let c = [0.2 + 0.7 * u, 0.15 + 0.6 * v, 0.9 - 0.5 * u * v];
            img.set(x, y, [c[0] * a, c[1] * a, c[2] * a, a]);
        }
    }
    img
}

/// A detailed opaque image (hashed grey levels): a lot of high frequencies.
fn detail(w: u32, h: u32) -> Image {
    let mut img = Image::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let v = (hash32(x * 7919 + y * 104_729) >> 8) as f32 / 16_777_216.0;
            img.set(x, y, [v, v * 0.8, 1.0 - v, 1.0]);
        }
    }
    img
}

/// Every target off (Brightness defaults to 0.5 stops).
fn none() -> Vec<(&'static str, Value)> {
    vec![("targets/brightness", n(0.0))]
}

fn with(mut base: Vec<(&'static str, Value)>, more: &[(&'static str, Value)]) -> Vec<(&'static str, Value)> {
    base.extend(more.iter().cloned());
    base
}

fn bits_equal(a: &Image, b: &Image) -> bool {
    a.width == b.width && a.height == b.height && a.data.iter().zip(&b.data).all(|(p, q)| p.iter().zip(q).all(|(x, y)| x.to_bits() == y.to_bits()))
}

/// Looks reaching every part of the effect.
fn looks() -> Vec<Vec<(&'static str, Value)>> {
    vec![
        vec![],
        vec![
            ("targets/contrast", n(60.0)),
            ("targets/saturation", n(-50.0)),
            ("targets/hue", n(40.0)),
            ("targets/rgbGain", n(70.0)),
            ("targets/hueLag", n(0.2)),
        ],
        vec![
            ("mode", e(2)),
            ("targets/blur", n(6.0)),
            ("targets/jitter", n(2.5)),
            ("targets/opacity", n(60.0)),
            ("spatial/variation", e(1)),
            ("spatial/regionScale", n(20.0)),
        ],
        vec![("mode", e(3)), ("targets/glowKick", n(1.5)), ("spatial/variation", e(2)), ("targets/blur", n(1.5))],
        vec![("mode", e(4)), ("rate", n(3.0)), ("targets/decorrelate", n(100.0)), ("targets/rgbGain", n(100.0)), ("targets/brightnessLag", n(-0.3))],
        vec![("mode", e(1)), ("dropouts/probability", n(40.0)), ("dropouts/color", e(1)), ("dropouts/length", n(2.0))],
    ]
}

#[test]
fn flicker_popups_are_append_only() {
    // Saved projects store the index: never reorder or remove, only append.
    assert_eq!(MODES, ["Smooth Noise", "Random Hold", "Burst", "Periodic", "Strobe"]);
    assert_eq!(VARIATIONS, ["Uniform", "Noise Regions", "Luminance-Weighted"]);
    assert_eq!(DROPOUT_COLORS, ["Black", "White"]);
    let spec = crate::find(ID).expect("registered");
    assert_eq!(spec.category, "Stylize");
    assert!(spec.gpu && spec.float);
    assert!(crate::GPU_EFFECTS.contains(&ID));
    assert!(crate::is_time_dependent(ID), "the signal moves with the layer time");
    assert!(!crate::READS_OTHER_TIMES.contains(&ID), "it reads only its own frame");
}

#[test]
fn amount_zero_is_bit_exact() {
    let img = colours(40, 24);
    for look in looks() {
        let vals = with(look.clone(), &[("amount", n(0.0)), ("dropouts/probability", n(100.0))]);
        for t in [0.0, 0.37, 2.5] {
            let out = run(&vals, &img, t);
            assert!(bits_equal(&out.img, &img), "{look:?} at {t}: Amount 0 changed the pixels");
            assert_eq!((out.offset, out.scale), ([0.0, 0.0], 1.0));
        }
    }
}

/// HSV hue (0..6) and saturation of a straight colour.
fn hue_sat(c: [f32; 3]) -> (f32, f32) {
    let max = c[0].max(c[1]).max(c[2]);
    let min = c[0].min(c[1]).min(c[2]);
    let d = max - min;
    let sat = if max > 0.0 { d / max } else { 0.0 };
    let hue = if d <= 0.0 {
        0.0
    } else if max == c[0] {
        ((c[1] - c[2]) / d).rem_euclid(6.0)
    } else if max == c[1] {
        (c[2] - c[0]) / d + 2.0
    } else {
        (c[0] - c[1]) / d + 4.0
    };
    (hue, sat)
}

fn straight_of(p: Px) -> [f32; 3] {
    [p[0] / p[3], p[1] / p[3], p[2] / p[3]]
}

fn luma_of(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

#[test]
fn each_target_alone_changes_only_its_property() {
    let img = colours(32, 20);
    let t = 0.37;
    // (target, what must stay: hue, saturation, luma, straight colour; alpha always unless opacity)
    let cases: [(&str, f64, [bool; 4]); 6] = [
        ("targets/brightness", 1.5, [true, true, false, false]),
        ("targets/contrast", 80.0, [true, true, false, false]),
        ("targets/saturation", 80.0, [true, false, true, false]),
        ("targets/hue", 60.0, [false, false, true, false]),
        ("targets/opacity", 80.0, [true, true, true, true]),
        ("targets/rgbGain", 80.0, [true, true, false, false]),
    ];
    for (target, amount, keep) in cases {
        // Decorrelate 0: every channel's gain reads the shared signal (a brightness change).
        let vals = with(none(), &[(target, n(amount)), ("targets/decorrelate", n(0.0))]);
        let out = run_env(&vals, &img, t, 30.0, true);
        let mut changed = false;
        for (p, q) in img.data.iter().zip(&out.img.data) {
            if target != "targets/opacity" {
                assert_eq!(p[3].to_bits(), q[3].to_bits(), "{target}: alpha changed");
            }
            let (a, b) = (straight_of(*p), straight_of(*q));
            changed |= a.iter().zip(&b).any(|(x, y)| (x - y).abs() > 1e-3) || (p[3] - q[3]).abs() > 1e-3;
            let (ha, sa) = hue_sat(a);
            let (hb, sb) = hue_sat(b);
            if keep[0] {
                let dh = (ha - hb).abs().min(6.0 - (ha - hb).abs());
                assert!(dh <= 1e-4, "{target}: hue {ha} → {hb}");
            }
            if keep[1] {
                assert!((sa - sb).abs() <= 1e-5, "{target}: saturation {sa} → {sb}");
            }
            if keep[2] {
                let (la, lb) = (luma_of(a), luma_of(b));
                assert!((la - lb).abs() <= 1e-5 * la.abs().max(1.0), "{target}: luma {la} → {lb}");
            }
            if keep[3] {
                assert!(a.iter().zip(&b).all(|(x, y)| (x - y).abs() <= 1e-5), "{target}: colour {a:?} → {b:?}");
            }
        }
        assert!(changed, "{target}: the target changed nothing at {t}");
    }
}

#[test]
fn random_order_equals_in_order() {
    let img = colours(24, 16);
    for look in looks() {
        let times: Vec<f64> = (0..24).map(|f| f as f64 / 24.0).collect();
        let seq: Vec<Image> = times.iter().map(|t| run(&look, &img, *t).img).collect();
        let order: Vec<usize> = (0..24).rev().step_by(2).chain((0..24).step_by(2)).collect();
        std::thread::scope(|s| {
            for chunk in order.chunks(6) {
                let (look, img, seq, times) = (&look, &img, &seq, &times);
                s.spawn(move || {
                    for &f in chunk {
                        assert!(bits_equal(&run(look, img, times[f]).img, &seq[f]), "{look:?} frame {f} differs out of order");
                    }
                });
            }
        });
    }
}

#[test]
fn fps_independent() {
    // 24 and 60 fps share every 12th of a second: frame 2k at 24 fps and 5k at 60 fps.
    let img = colours(24, 16);
    for look in looks().into_iter().filter(|l| !l.iter().any(|(k, _)| k.starts_with("dropouts/"))) {
        for k in 0..12 {
            let a = run_env(&look, &img, (2 * k) as f64 / 24.0, 24.0, false);
            let b = run_env(&look, &img, (5 * k) as f64 / 60.0, 60.0, false);
            assert!(bits_equal(&a.img, &b.img), "{look:?} at {k}/12 s");
        }
    }
}

#[test]
fn uniform_is_spatially_constant() {
    let img = Image::filled(30, 20, [0.3, 0.2, 0.1, 0.8]);
    let look = vec![
        ("targets/contrast", n(50.0)),
        ("targets/saturation", n(40.0)),
        ("targets/hue", n(30.0)),
        ("targets/rgbGain", n(50.0)),
        ("targets/opacity", n(50.0)),
    ];
    for t in [0.1, 0.77] {
        let out = run(&look, &img, t);
        let first = out.img.data[0];
        assert!(out.img.data.iter().all(|p| *p == first), "Uniform varies across a flat frame at {t}");
        // Noise Regions (small regions) does vary.
        let noisy = run(&with(look.clone(), &[("spatial/variation", e(1)), ("spatial/regionScale", n(4.0))]), &img, t);
        assert!(noisy.img.data.iter().any(|p| *p != noisy.img.data[0]), "Noise Regions is flat at {t}");
    }
}

#[test]
fn region_noise_is_continuous_and_in_range() {
    let pr = params(&[("spatial/variation", e(1)), ("spatial/regionSpeed", n(1.3))]);
    let fr = frame_from(&pr, 3, 0.8, 30.0, 0, 1.0, [0.0, 0.0]).expect("a frame");
    for i in 0..2000 {
        let (x, y) = (i as f32 * 0.037 - 20.0, i as f32 * 0.011 - 5.0);
        let v = region_noise(&fr, x, y);
        assert!((0.0..=1.0).contains(&v), "{v} at ({x}, {y})");
    }
    // Across cell edges (x = 2, y = −1) the value doesn't jump.
    for (x, y) in [(2.0f32, 0.5f32), (0.3, -1.0), (-3.0, 4.0)] {
        let a = region_noise(&fr, x - 1e-4, y - 1e-4);
        let b = region_noise(&fr, x + 1e-4, y + 1e-4);
        assert!((a - b).abs() < 1e-3, "a jump {a} → {b} at ({x}, {y})");
    }
    // And over time (the time lattice's cells).
    let at = |t: f64| region_noise(&frame_from(&pr, 3, t, 30.0, 0, 1.0, [0.0, 0.0]).expect("a frame"), 1.7, 2.2);
    let edge = 2.0 / 1.3;
    assert!((at(edge - 1e-6) - at(edge + 1e-6)).abs() < 1e-3);
}

/// Sum of the squared Laplacian over the interior (the image's high-frequency energy).
fn hf_energy(img: &Image) -> f64 {
    let mut e = 0.0f64;
    for y in 1..img.height as i64 - 1 {
        for x in 1..img.width as i64 - 1 {
            let c = img.get(x, y);
            let s = [img.get(x - 1, y), img.get(x + 1, y), img.get(x, y - 1), img.get(x, y + 1)];
            for ch in 0..3 {
                let l = s.iter().map(|p| p[ch]).sum::<f32>() - 4.0 * c[ch];
                e += f64::from(l) * f64::from(l);
            }
        }
    }
    e
}

#[test]
fn blur_sweep_has_no_steps() {
    // A regular strobe (Randomness 0: every cell flashes) at t = 0.25 s: the blur target's signal
    // is exactly 1, so Blur is the radius.
    let img = detail(64, 64);
    let blur = |r: f64| {
        let vals = with(none(), &[("mode", e(4)), ("rate", n(1.0)), ("randomness", n(0.0)), ("targets/blur", n(r))]);
        run_env(&vals, &img, 0.25, 30.0, true).img
    };
    let mut last = hf_energy(&img);
    for i in 1..=160 {
        let r = i as f64 * 0.25;
        let now = hf_energy(&blur(r));
        // Within 5 %, not the 0.1 % written blind: the energy of a two-level
        // mix, ‖(1 − f)·A + f·B‖², is a parabola in f whose minimum can sit just before f = 1
        // (the two upsampled levels' kinks are anti-correlated), so it rises a little over the
        // last few per cent of a level. Measured 2026-10-16: one rise, 2.7 % at r = 15 (level 4),
        // where the energy is 1e-8 of the source's. The steps themselves are checked below.
        assert!(now <= last * 1.05, "blur {r}: high frequencies rose {last} → {now}");
        last = now;
    }
    assert!(last < hf_energy(&img) * 0.01, "a 40 px blur leaves {last}");
    // No step where the mix moves to the next pair of levels (r = 2^k − 1).
    for r in [1.0, 3.0, 7.0, 15.0, 31.0] {
        let (a, b) = (blur(r - 1e-3), blur(r));
        let d = a.data.iter().zip(&b.data).flat_map(|(p, q)| (0..4).map(move |c| (p[c] - q[c]).abs())).fold(0.0f32, f32::max);
        assert!(d < 2e-3, "blur {r}: a step of {d} at the level change");
    }
}

#[test]
fn dropout_rate_matches_probability() {
    let fps = 30.0;
    for (prob, len) in [(10.0, 1.0), (25.0, 3.0)] {
        let pr = params(&[("dropouts/probability", n(prob)), ("dropouts/length", n(len))]);
        let sig = Signal::new(&pr, 9);
        let frames = (10_000.0 * fps) as usize;
        let drops: Vec<bool> = (0..frames).map(|f| dropout_at(&sig, &pr, f as f64 / fps, fps)).collect();
        let frac = drops.iter().filter(|d| **d).count() as f64 / frames as f64;
        assert!((frac - prob / 100.0).abs() <= 0.005, "probability {prob} length {len}: {frac}");
        // A dropout lasts whole cells of Length frames.
        let l = len as usize;
        for c in drops.chunks(l) {
            assert!(c.iter().all(|d| *d == c[0]), "a dropout cell of {len} frames is split");
        }
    }
    // Amount scales the probability; Amount 0 never drops.
    let pr = params(&[("dropouts/probability", n(100.0)), ("amount", n(0.0))]);
    let sig = Signal::new(&pr, 9);
    assert!((0..300).all(|f| !dropout_at(&sig, &pr, f as f64 / fps, fps)));
}

#[test]
fn a_dropout_frame_is_exactly_black_or_white() {
    let img = colours(20, 12);
    for (color, linear) in [(0, false), (1, false), (0, true), (1, true)] {
        let vals = [("dropouts/probability", n(100.0)), ("dropouts/color", e(color)), ("targets/contrast", n(50.0))];
        let out = run_env(&vals, &img, 0.4, 30.0, linear);
        for (p, q) in img.data.iter().zip(&out.img.data) {
            assert_eq!(q[3].to_bits(), p[3].to_bits(), "alpha kept");
            let want = if color == 1 { p[3] } else { 0.0 };
            assert!(q[..3].iter().all(|v| v.to_bits() == want.to_bits()), "colour {color}: {q:?}");
        }
    }
}

#[test]
fn glow_kick_follows_the_signal() {
    let mut img = Image::filled(64, 64, [0.02, 0.02, 0.02, 1.0]);
    for y in 28..36 {
        for x in 28..36 {
            img.set(x, y, [4.0, 3.0, 2.0, 1.0]);
        }
    }
    // Kick 0: no glow pass.
    let pr = params(&none());
    assert_eq!(frame_from(&pr, 5, 0.3, 30.0, 0, 1.0, [0.0, 0.0]).expect("a frame").glow, 0.0);
    // A sine (Periodic, Randomness 0) at 1 Hz: 0.5 at 0.25 s, 1 at 0.5 s.
    let vals = with(none(), &[("mode", e(3)), ("rate", n(1.0)), ("randomness", n(0.0)), ("targets/glowKick", n(2.0))]);
    let pr = params(&vals);
    let off = with(vals.clone(), &[("targets/glowKick", n(0.0))]);
    let mut per_gain = vec![];
    for t in [0.25, 0.5, 0.4] {
        let fr = frame_from(&pr, 5, t, 30.0, 0, 1.0, [0.0, 0.0]).expect("a frame");
        assert!(fr.glow > 0.0, "a kick at {t}");
        let lit = run_env(&vals, &img, t, 30.0, true);
        let base = run_env(&off, &img, t, 30.0, true);
        let added: f64 = lit.img.data.iter().zip(&base.img.data).map(|(p, q)| f64::from(p[0] + p[1] + p[2] - q[0] - q[1] - q[2])).sum();
        assert!(added > 0.0, "the kick adds light at {t}");
        per_gain.push(added / f64::from(fr.glow));
    }
    for v in &per_gain[1..] {
        assert!((v / per_gain[0] - 1.0).abs() < 0.01, "added light per unit of gain: {per_gain:?}");
    }
}

#[test]
fn jitter_moves_the_picture_by_its_offset() {
    let mut img = Image::filled(40, 40, [0.0; 4]);
    img.set(20, 20, [1.0, 1.0, 1.0, 1.0]);
    let vals = with(none(), &[("targets/jitter", n(3.0))]);
    let pr = params(&vals);
    for t in [0.1, 0.45, 0.9] {
        let fr = frame_from(&pr, 5, t, 30.0, 1, 1.0, [0.0, 0.0]).expect("a frame");
        assert!(fr.jitter[0].abs() <= 3.0 && fr.jitter[1].abs() <= 3.0, "{:?}", fr.jitter);
        let out = run(&vals, &img, t);
        let (mut sx, mut sy, mut sa) = (0.0f64, 0.0f64, 0.0f64);
        for (i, p) in out.img.data.iter().enumerate() {
            let a = f64::from(p[3]);
            sx += a * (i % 40) as f64;
            sy += a * (i / 40) as f64;
            sa += a;
        }
        assert!((sx / sa - 20.0 - f64::from(fr.jitter[0])).abs() < 1e-3, "x at {t}: {}", sx / sa);
        assert!((sy / sa - 20.0 - f64::from(fr.jitter[1])).abs() < 1e-3, "y at {t}: {}", sy / sa);
    }
}

#[test]
fn targets_lag_behind_the_shared_signal() {
    // Decorrelate 0: a target lagging 0.3 s shows at t what the shared signal was at t − 0.3.
    let lagged = params(&[("targets/brightnessLag", n(0.3)), ("targets/decorrelate", n(0.0))]);
    let plain = params(&[("targets/decorrelate", n(0.0))]);
    for t in [0.5, 1.1, 3.0] {
        let a = frame_from(&lagged, 2, t, 30.0, 0, 1.0, [0.0, 0.0]).expect("a frame");
        let b = frame_from(&plain, 2, t - 0.3, 30.0, 0, 1.0, [0.0, 0.0]).expect("a frame");
        assert_eq!(a.m, b.m, "at {t}");
    }
}

#[test]
fn half_scale_halves_the_pixel_targets() {
    let pr = params(&[("targets/jitter", n(4.0)), ("targets/blur", n(10.0)), ("spatial/variation", e(1))]);
    let full = frame_from(&pr, 2, 0.6, 30.0, 0, 1.0, [8.0, 4.0]).expect("a frame");
    let half = frame_from(&pr, 2, 0.6, 30.0, 0, 0.5, [4.0, 2.0]).expect("a frame");
    assert!((half.jitter[0] * 2.0 - full.jitter[0]).abs() < 1e-5 && (half.jitter[1] * 2.0 - full.jitter[1]).abs() < 1e-5);
    assert!((half.inv - full.inv * 2.0).abs() < 1e-9);
    assert!(half.blur < full.blur);
}

#[test]
fn hue_matrix_keeps_luma_and_turns_full_circles() {
    for deg in [0.0, 30.0, -75.0, 180.0] {
        let m = hue_matrix(deg);
        for c in 0..3 {
            let y: f64 = (0..3).map(|r| LUMA[r] * m[r][c]).sum();
            assert!((y - LUMA[c]).abs() < 1e-12, "{deg}°: luma of channel {c}");
        }
    }
    let full = hue_matrix(360.0);
    assert!(full.iter().flatten().zip(IDENTITY.iter().flatten()).all(|(a, b)| (a - b).abs() < 1e-9));
}

#[test]
fn odd_inputs_do_not_panic() {
    for (w, h) in [(0, 0), (1, 1), (3, 1), (8, 8)] {
        let img = colours(w, h);
        for look in looks() {
            let out = run(&look, &img, 0.5);
            assert_eq!((out.img.width, out.img.height), (w, h));
        }
    }
    let img = colours(6, 6);
    for (k, v) in [("rate", f64::NAN), ("targets/blur", f64::INFINITY), ("targets/jitter", 1e30), ("spatial/regionScale", 0.0), ("dropouts/length", f64::NAN)] {
        let out = run(&[(k, n(v)), ("spatial/variation", e(1))], &img, 0.5);
        assert!(out.img.data.iter().flatten().all(|x| !x.is_nan()), "{k} = {v}");
    }
}

// Group names and control visibility.

#[test]
fn flicker_hides_controls_that_do_nothing() {
    let spec = crate::find(ID).expect("Flicker is registered");
    let defaults: Vec<(String, Value)> = spec.params.iter().map(|p| (p.id.to_string(), p.default.clone())).collect();
    let shown = |param: &str, over: &[(&str, Value)]| {
        crate::catalog::param_shown(ID, param, &|id| {
            over.iter().find(|(k, _)| *k == id).map(|(_, v)| v.clone()).or_else(|| defaults.iter().find(|(k, _)| k == id).map(|(_, v)| v.clone()))
        })
    };
    assert!(shown("targets/brightnessLag", &[]), "Brightness is on by default");
    assert!(!shown("targets/contrastLag", &[]), "Contrast is 0 by default");
    assert!(shown("targets/contrastLag", &[("targets/contrast", num(-20.0))]), "a negative Contrast shows its Lag");
    assert!(!shown("targets/opacityLag", &[]) && shown("targets/opacityLag", &[("targets/opacity", num(0.5))]));
    assert!(shown("targets/decorrelate", &[]), "Decorrelate has no Lag and stays");
    assert!(!shown("spatial/regionScale", &[]) && !shown("spatial/regionSpeed", &[]), "Uniform");
    assert!(shown("spatial/regionScale", &[("spatial/variation", Value::Enum(1))]), "Noise Regions");
    assert!(!shown("spatial/regionSpeed", &[("spatial/variation", Value::Enum(2))]), "Luminance-Weighted");
    assert!(!shown("dropouts/color", &[]) && !shown("dropouts/length", &[]), "Probability 0");
    assert!(shown("dropouts/length", &[("dropouts/probability", num(0.5))]), "Probability above 0");
    assert!(shown("dropouts/probability", &[]));
    let mut next = 1;
    let g = crate::instantiate(spec, &mut effectcraft_project::build::Ids(&mut next), spec.name, [64.0, 64.0]);
    for (m, name) in [("targets", "Targets"), ("spatial", "Spatial"), ("dropouts", "Dropouts")] {
        assert_eq!(g.sub(m).map(|s| s.name.as_str()), Some(name), "group {m}");
    }
}

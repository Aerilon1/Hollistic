use super::*;
use crate::{EffectEnv, EffectHost, Image, LayerPixels, run_fx};

fn close(a: M3, b: M3, tol: f64) {
    for i in 0..3 {
        for j in 0..3 {
            assert!((a[i][j] - b[i][j]).abs() < tol, "{a:?} vs {b:?}");
        }
    }
}

#[test]
fn aces_matrices_match_published_values() {
    let ap0 = &ACES2065_1;
    let ap1 = &ACES_CG;
    // Academy S-2014-004 AP0 → AP1.
    close(
        matrix(ap0, ap1),
        [
            [1.451_439_316_1, -0.236_510_746_9, -0.214_928_569_3],
            [-0.076_553_773_4, 1.176_229_699_8, -0.099_675_926_4],
            [0.008_316_148_4, -0.006_032_449_8, 0.997_716_301_4],
        ],
        2e-4,
    );
    // ACEScg → linear Rec.709 with Bradford adaptation (published ACES config value).
    let lin = &sp("Linear Rec.709 (sRGB)", REC709, D65, Tf::Linear);
    close(matrix(ap1, lin), [[1.705_05, -0.621_79, -0.083_26], [-0.130_26, 1.140_80, -0.010_55], [-0.024_00, -0.128_97, 1.152_97]], 2e-3);
    // White maps to white.
    let w = mul_vec(&matrix(ap1, lin), [1.0, 1.0, 1.0]);
    assert!(w.iter().all(|v| (v - 1.0).abs() < 1e-3), "{w:?}");
}

#[test]
fn transfer_functions_round_trip() {
    for tf in [Tf::Srgb, Tf::Gamma(2.4), Tf::AcesCct, Tf::Pq] {
        for v in [0.0, 0.001, 0.18, 0.5, 1.0, 4.0] {
            let r = tf.decode(tf.encode(v));
            assert!((r - v).abs() < 1e-6 * v.max(1.0), "{tf:?} {v} {r}");
        }
    }
    // ACEScct of 18 % grey (S-2016-001).
    assert!((Tf::AcesCct.encode(0.18) - 0.413_588).abs() < 1e-5);
    // PQ: 100 nits (1.0) encodes to ≈ 0.508.
    assert!((Tf::Pq.encode(1.0) - 0.508).abs() < 1e-3);
}

#[test]
fn profile_converter_converts_and_round_trips() {
    let img = Image::filled(2, 2, [0.8, 0.4, 0.1, 1.0]);
    // sRGB → Rec. 2020 (relative), then back.
    let a = run_fx(
        "ec.utility.colorprofileconverter",
        &[("inputProfile", Value::Enum(1)), ("outputProfile", Value::Enum(3))],
        img.clone(),
        0.0,
        EffectEnv::default(),
    );
    assert_ne!(a.img.data, img.data);
    let b =
        run_fx("ec.utility.colorprofileconverter", &[("inputProfile", Value::Enum(3)), ("outputProfile", Value::Enum(1))], a.img, 0.0, EffectEnv::default());
    assert!((0..3).all(|k| (b.img.get(0, 0)[k] - img.get(0, 0)[k]).abs() < 1e-4));
    // Same profile both sides: identity. Working space defaults to sRGB.
    let c = run_fx(
        "ec.utility.colorprofileconverter",
        &[("inputProfile", Value::Enum(0)), ("outputProfile", Value::Enum(1))],
        img.clone(),
        0.0,
        EffectEnv::default(),
    );
    assert_eq!(c.img.data, img.data);
    // Perceptual pulls out-of-gamut colours inside: saturated Rec.2020 green into sRGB.
    let g = Image::filled(1, 1, [0.0, 1.0, 0.0, 1.0]);
    let rel = run_fx(
        "ec.utility.colorprofileconverter",
        &[("inputProfile", Value::Enum(3)), ("outputProfile", Value::Enum(1))],
        g.clone(),
        0.0,
        EffectEnv::default(),
    );
    assert!(rel.img.get(0, 0)[0] < 0.0);
    let per = run_fx(
        "ec.utility.colorprofileconverter",
        &[("inputProfile", Value::Enum(3)), ("outputProfile", Value::Enum(1)), ("intent", Value::Enum(0))],
        g,
        0.0,
        EffectEnv::default(),
    );
    assert!(per.img.get(0, 0).iter().all(|v| *v >= -1e-6));
}

struct RefHost(Image);
impl EffectHost for RefHost {
    fn layer(&self, _: u64, _: bool) -> Option<LayerPixels> {
        None
    }
    fn audio(&self, _: u64, _: f64, _: usize, _: u32) -> Option<Vec<f32>> {
        None
    }
    fn self_at(&self, _: f64, _: usize) -> Option<Buf> {
        Some(Buf { img: self.0.clone(), offset: [0.0; 2], scale: 1.0, draw_scale: 1.0 })
    }
}

#[test]
fn color_stabilizer_matches_the_reference_frame() {
    let mk = |k: f32, o: f32| {
        let mut img = Image::new(40, 40);
        for y in 0..40 {
            for x in 0..40 {
                let v = (x as f32 / 40.0) * k + o;
                img.set(x, y, [v, v * 0.9, v * 0.8, 1.0]);
            }
        }
        img
    };
    let reference = mk(1.0, 0.0);
    let flicker = mk(0.8, 0.1);
    let host = RefHost(reference.clone());
    let env = EffectEnv { host: Some(&host), ..Default::default() };
    let pts = [("blackPoint", Value::Vec2([5.0, 20.0])), ("midPoint", Value::Vec2([20.0, 20.0])), ("whitePoint", Value::Vec2([35.0, 20.0]))];
    let mut vals: Vec<(&str, Value)> = pts.to_vec();
    vals.push(("stabilize", Value::Enum(1)));
    vals.push(("sampleSize", num(1.0)));
    let out = run_fx("ec.color.colorstabilizer", &vals, flicker.clone(), 0.0, env);
    for x in [5i64, 20, 35] {
        let (o, r) = (out.img.get(x, 20), reference.get(x, 20));
        assert!((o[0] - r[0]).abs() < 0.01, "x {x}: {o:?} vs {r:?}");
    }
    // Deterministic, and a no-op without a host.
    let again = run_fx("ec.color.colorstabilizer", &vals, flicker.clone(), 0.0, env);
    assert_eq!(out.img.data, again.img.data);
    let none = run_fx("ec.color.colorstabilizer", &vals, flicker.clone(), 0.0, EffectEnv::default());
    assert_eq!(none.img.data, flicker.data);
    // Brightness mode corrects an offset at the black point.
    let lifted = mk(1.0, 0.1);
    let mut vals2: Vec<(&str, Value)> = pts.to_vec();
    vals2.push(("sampleSize", num(1.0)));
    let b = run_fx("ec.color.colorstabilizer", &vals2, lifted, 0.0, env);
    assert!((b.img.get(5, 20)[0] - reference.get(5, 20)[0]).abs() < 0.01);
}

/// After Effects 2026's 320 × 180 test card from our importer samples (2026-11-05): a black to
/// white ramp across, six 40 px colour squares at y 45 and a white 30 px square moving from
/// x 20 to 300 at y 130 over 2 s.
fn stabilizer_card(t: f64) -> Image {
    let mut img = Image::new(320, 180);
    let cols = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0, 0.0], [0.0, 1.0, 1.0], [1.0, 0.0, 1.0]];
    let mover = 20.0 + 140.0 * t;
    for y in 0..180 {
        for x in 0..320 {
            let (cx, cy) = (x as f64 + 0.5, y as f64 + 0.5);
            let mut c = [(cx / 320.0) as f32; 3];
            for (i, col) in cols.iter().enumerate() {
                if (cx - (30.0 + 52.0 * i as f64)).abs() < 20.0 && (cy - 45.0).abs() < 20.0 {
                    c = col.map(|v| v as f32);
                }
            }
            if (cx - mover).abs() < 15.0 && (cy - 130.0).abs() < 15.0 {
                c = [1.0; 3];
            }
            img.set(x, y, [c[0], c[1], c[2], 1.0]);
        }
    }
    img
}

/// The sample's keyframed points: Black Point (64, 90) → (151, 99) and Mid Point (160, 90) →
/// (188, 122) over the first second, White Point at (256, 90), Stabilize Levels.
struct KeyedCard;
impl EffectHost for KeyedCard {
    fn layer(&self, _: u64, _: bool) -> Option<LayerPixels> {
        None
    }
    fn audio(&self, _: u64, _: f64, _: usize, _: u32) -> Option<Vec<f32>> {
        None
    }
    fn self_at(&self, t: f64, _: usize) -> Option<Buf> {
        Some(Buf { img: stabilizer_card(t), offset: [0.0; 2], scale: 1.0, draw_scale: 1.0 })
    }
    fn params_at(&self, t: f64) -> Option<crate::Params> {
        let mut p = crate::Params { values: Default::default() };
        let k = t.clamp(0.0, 1.0);
        let lerp = |a: [f64; 2], b: [f64; 2]| Value::Vec2([a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k]);
        p.values.insert("blackPoint".into(), lerp([64.0, 90.0], [151.0, 99.0]));
        p.values.insert("midPoint".into(), lerp([160.0, 90.0], [188.0, 122.0]));
        p.values.insert("whitePoint".into(), Value::Vec2([256.0, 90.0]));
        Some(p)
    }
}

/// With keyframed sample points After Effects samples the reference frame where the
/// points were at the reference time, so a static card is corrected. Its render at 0.5 s (Black
/// Point at (107.5, 94.5)) is a Levels map of the ramp: `out = a + b·v` with b 1.2935..1.2965
/// and a −0.2365..−0.2350 (fitted on our 26-level export). Hollistic sampled both frames at
/// the current points and left the card unchanged.
#[test]
fn color_stabilizer_samples_the_reference_at_the_points_reference_positions() {
    let host = KeyedCard;
    let env = EffectEnv { host: Some(&host), ..Default::default() };
    let p = host.params_at(0.5).unwrap();
    let mut vals: Vec<(&str, Value)> = ["blackPoint", "midPoint", "whitePoint"].iter().map(|id| (*id, p.values[*id].clone())).collect();
    vals.push(("stabilize", Value::Enum(1)));
    vals.push(("sampleSize", num(3.0)));
    vals.push(("referenceFrame", num(0.0)));
    let out = run_fx("ec.color.colorstabilizer", &vals, stabilizer_card(0.5), 0.5, env);
    // The ramp row between the squares: fit out = a + b·v from two far-apart pixels.
    let v = |x: i64| (x as f64 + 0.5) / 320.0;
    let o = |x: i64| out.img.get(x, 90)[0] as f64;
    let b = (o(240) - o(80)) / (v(240) - v(80));
    let a = o(80) - b * v(80);
    assert!((b - 1.295).abs() < 0.005, "slope {b}");
    assert!((a + 0.2357).abs() < 0.005, "offset {a}");
    // Every ramp pixel of that row follows the line (no clamping in 32 bpc).
    for x in (0..320).step_by(7) {
        assert!((o(x) - (a + b * v(x))).abs() < 1e-3, "x {x}");
    }
}

/// After Effects 2026's Sample Size samples: a horizontal ramp, Stabilize Levels, and a
/// 6 px white square centred at `square` that appears after the reference frame (the card at
/// `square: None` is the reference).
fn sample_size_card(w: u32, h: u32, square: Option<[f64; 2]>) -> Image {
    let mut img = Image::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let (cx, cy) = (x as f64 + 0.5, y as f64 + 0.5);
            let mut v = (cx / w as f64) as f32;
            if square.is_some_and(|s| (cx - s[0]).abs() < 3.0 && (cy - s[1]).abs() < 3.0) {
                v = 1.0;
            }
            img.set(x, y, [v, v, v, 1.0]);
        }
    }
    img
}

/// Whether Color Stabilizer (Levels, Black Point at `bp`, Sample Size `size`) changes the
/// `w` × `h` card when the square at `square` appears: the change is read on the right half of
/// the layer, far from the square.
fn stabilizer_reacts(w: u32, h: u32, square: [f64; 2], bp: [f64; 2], size: f64) -> bool {
    let host = RefHost(sample_size_card(w, h, None));
    let env = EffectEnv { host: Some(&host), ..Default::default() };
    let vals = [
        ("stabilize", Value::Enum(1)),
        ("blackPoint", Value::Vec2(bp)),
        ("whitePoint", Value::Vec2([w as f64 * 0.85, h as f64 * 0.5])),
        ("sampleSize", num(size)),
    ];
    let input = sample_size_card(w, h, Some(square));
    let out = run_fx("ec.color.colorstabilizer", &vals, input.clone(), 0.0, env);
    let (x, y) = (w as i64 * 7 / 8, h as i64 / 4);
    (out.img.get(x, y)[0] - input.get(x, y)[0]).abs() > 1e-5
}

/// Sample Size is the full width of the sampled square in layer pixels, at any layer
/// size. After Effects 2026 (320 × 180 and 640 × 360, Black Point at 25 % width, mid-height)
/// reacts to a square whose near edge is 7 px to the right of the point from Sample Size 13.5
/// (not at 13), to one 17 px away by 35, and never to one 37 px away up to 50. EffectCraft used
/// Sample Size as the half-width and reacted at 12 and 30.
#[test]
fn color_stabilizer_sample_size_is_the_full_width_in_pixels() {
    for (w, h) in [(320u32, 180u32), (640, 360)] {
        let (bx, by) = (w as f64 * 0.25, h as f64 * 0.5);
        let r = |dx: f64, size: f64| stabilizer_reacts(w, h, [bx + dx, by], [bx, by], size);
        assert!(r(10.0, 13.5), "{w}x{h}: d 10 at 13.5");
        assert!(!r(10.0, 13.0), "{w}x{h}: d 10 at 13");
        assert!(!r(10.0, 12.0), "{w}x{h}: d 10 at 12");
        assert!(r(20.0, 35.0), "{w}x{h}: d 20 at 35");
        assert!(!r(20.0, 33.0), "{w}x{h}: d 20 at 33");
        assert!(!r(20.0, 30.0), "{w}x{h}: d 20 at 30");
        for size in [1.0, 5.0, 12.0, 25.0, 40.0, 50.0] {
            assert!(!r(40.0, size), "{w}x{h}: d 40 at {size}");
        }
    }
}

/// The sampled area is a square centred on the middle of the pixel the point names, half a
/// pixel right of and below EffectCraft's layer point. After Effects 2026 with the Black Point at
/// (80, 90) on a 320 × 180 card: a square 7 px to the right or below reacts from 13.5 (not at
/// 13), one 7 px to the left or above only from 15.5 (not at 15). Diagonally, with the square's
/// near corner 7, 10 and 14 px away on both axes, it reacts at 16, 26 and 38 and not at 13, 19
/// and 27: a square area (a circle of that width would first react at 18.4, 26.9 and 38.2).
#[test]
fn color_stabilizer_samples_a_square_centred_on_the_pixel() {
    let r = |square: [f64; 2], size: f64| stabilizer_reacts(320, 180, square, [80.0, 90.0], size);
    for (square, no, yes) in [
        ([90.0, 90.0], 13.0, 13.5),
        ([80.0, 100.0], 13.0, 13.5),
        ([70.0, 90.0], 15.0, 15.5),
        ([80.0, 80.0], 15.0, 15.5),
        ([90.0, 100.0], 13.0, 16.0),
        ([93.0, 103.0], 19.0, 26.0),
        ([97.0, 107.0], 27.0, 38.0),
    ] {
        assert!(!r(square, no), "{square:?} at {no}");
        assert!(r(square, yes), "{square:?} at {yes}");
    }
}

/// Sub-pixel Black Points. After Effects 2026, square near edge at x 87 (or y 97): with
/// the point at x (or y) + 0.25 it reacts from 13 (not 12.5), + 0.5 from 12.5 (not 12), + 0.75
/// already at 12; each pixel counts with the share of it the area covers.
#[test]
fn color_stabilizer_sub_pixel_points_cover_partial_pixels() {
    for (f, no, yes) in [(0.25, Some(12.5), 13.0), (0.5, Some(12.0), 12.5), (0.75, None, 12.0)] {
        for (square, bp) in [([90.0, 90.0], [80.0 + f, 90.0]), ([80.0, 100.0], [80.0, 90.0 + f])] {
            let r = |size: f64| stabilizer_reacts(320, 180, square, bp, size);
            if let Some(no) = no {
                assert!(!r(no), "{bp:?} at {no}");
            }
            assert!(r(yes), "{bp:?} at {yes}");
        }
    }
}

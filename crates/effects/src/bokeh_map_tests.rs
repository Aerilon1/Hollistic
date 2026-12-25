//! Bokeh Blur ▸ Blur Map on the CPU (the GPU's oracle; the GPU side is
//! `effectcraft-gpu` `tests_fx_sig_bokeh`).

use super::*;
use crate::bokeh::ID;
use crate::{EffectEnv, EffectHost, run_fx};

/// Hands the effect `map` as layer 1.
struct Map(Image);

impl EffectHost for Map {
    fn layer(&self, _: u64, _: bool) -> Option<LayerPixels> {
        let size = [self.0.width as f64, self.0.height as f64];
        Some(LayerPixels { buf: Buf { img: self.0.clone(), offset: [0.0; 2], scale: 1.0, draw_scale: 1.0 }, size })
    }
    fn audio(&self, _: u64, _: f64, _: usize, _: u32) -> Option<Vec<f32>> {
        None
    }
}

fn grey(v: f32) -> Px {
    [v, v, v, 1.0]
}

fn n(v: f64) -> Value {
    num(v)
}

/// A finely textured opaque picture with a few bright points.
fn texture(w: u32, h: u32) -> Image {
    gen_image(w, h, |x, y| {
        let v = 0.1 + 0.15 * ((x * 7 + y * 13) % 5) as f32 / 4.0 + 0.2 * x as f32 / w as f32;
        let hot = if (x * 31 + y * 17) % 97 == 0 { 2.0 } else { 0.0 };
        [v + hot, v * 0.8, v * 0.6 + 0.1 * (y % 3) as f32, 1.0]
    })
}

/// Bokeh Blur of `img` with map layer `map` and `vals` (linear light, so the boost and the curve
/// are out of the way unless asked for).
fn blur(img: &Image, map: &Image, vals: &[(&str, Value)]) -> Buf {
    let mut all = vec![(LAYER, Value::Layer(Some(1)))];
    all.extend(vals.iter().cloned());
    let host = Map(map.clone());
    run_fx(ID, &all, img.clone(), 0.0, EffectEnv { host: Some(&host), working_linear: true, ..Default::default() })
}

#[test]
fn bokeh_map_popups_are_append_only() {
    assert_eq!(CHANNELS, ["Luminance", "Alpha"]);
    assert_eq!(FOCUS_FROM, ["Value", "Point"]);
    // The Blur Map rows come after every earlier row (saved projects keep their parameters).
    let spec = crate::find(ID).expect("registered");
    let ids: Vec<&str> = spec.params.iter().map(|p| p.id).collect();
    let at = ids.iter().position(|id| *id == "extras/edges").expect("Edges");
    let want: Vec<&str> = params().iter().map(|p| p.id).collect();
    assert_eq!(&ids[at + 1..], want.as_slice());
    assert_eq!(crate::group_name("blurMap"), "Blur Map");
}

#[test]
fn signed_nearness_follows_focus_range_and_invert() {
    assert_eq!(signed(0.5, 0.5, 0.0, false), 0.0);
    assert!((signed(1.0, 0.5, 0.0, false) - 1.0).abs() < 1e-6);
    assert!((signed(0.0, 0.5, 0.0, false) + 1.0).abs() < 1e-6);
    assert!((signed(0.75, 0.5, 0.0, false) - 0.5).abs() < 1e-6);
    assert_eq!(signed(0.52, 0.5, 0.05, false), 0.0, "inside the in-focus range");
    assert_eq!(signed(1.0, 0.5, 0.0, true), -signed(1.0, 0.5, 0.0, false), "Invert flips the side");
    // The farther side of an off-centre focus reaches 1 at its end.
    assert!((signed(1.0, 0.2, 0.0, false) - 1.0).abs() < 1e-6);
    assert!((signed(0.0, 0.2, 0.0, false) + 0.25).abs() < 1e-6);
    assert_eq!(map_value([f32::NAN, 0.0, 0.0, 1.0], false), 0.0);
    assert_eq!(map_value([0.2, 0.2, 0.2, 0.5], true), 0.5);
}

/// Every |s| belongs to its bins with weights that add up to 1; bin 0 is all of s = 0.
#[test]
fn bins_partition_the_radius() {
    for r in [0.5, 3.0, 24.0, 100.0, 2000.0] {
        let b = Bins::new(r);
        assert!(b.count() >= 1 && b.count() <= BINS, "{r}: {} bins", b.count());
        assert_eq!(b.pos.first(), Some(&0.0));
        assert_eq!(b.pos.last(), Some(&1.0));
        assert!(b.radii.windows(2).all(|w| w[0] < w[1]), "{r}: increasing radii");
        assert!((b.radii[b.count() - 1] - r).abs() < 1e-9);
        for k in 0..=100 {
            let t = k as f32 / 100.0;
            let total: f32 = (0..=b.count()).map(|i| hat(t, b.hat_of(i))).sum();
            assert!((total - 1.0).abs() < 1e-5, "{r} at {t}: {total}");
        }
        assert_eq!(hat(0.0, b.hat_of(0)), 1.0);
    }
    let b = Bins::new(100.0);
    assert!((b.radii[0] - 1.5625).abs() < 1e-9, "the smallest bin is radius / 64");
}

/// A map equal to the focus value everywhere leaves the layer as it was (with and without
/// Prevent Foreground Bleed, also through the boost and the sRGB curve).
#[test]
fn a_map_at_the_focus_is_identity() {
    let img = texture(40, 30);
    let map = gen_image(40, 30, |_, _| grey(0.3));
    for prevent in [true, false] {
        for (linear, boost) in [(true, 0.0), (false, 80.0)] {
            let vals = [
                ("radius", n(10.0)),
                ("blurMap/focusValue", n(0.3)),
                ("blurMap/preventBleed", Value::Bool(prevent)),
                ("boost", n(boost)),
                ("extras/edges", Value::Enum(1)),
            ];
            let mut all = vec![(LAYER, Value::Layer(Some(1)))];
            all.extend(vals.iter().cloned());
            let host = Map(map.clone());
            let out = run_fx(ID, &all, img.clone(), 0.0, EffectEnv { host: Some(&host), working_linear: linear, ..Default::default() });
            assert_eq!((out.img.width, out.img.height), (40, 30));
            for (a, b) in out.img.data.iter().zip(&img.data) {
                assert!(a.iter().zip(b).all(|(p, q)| (p - q).abs() <= 1e-5), "prevent {prevent} linear {linear}: {a:?} vs {b:?}");
            }
        }
    }
}

/// Without a map layer nothing changes from the uniform blur.
#[test]
fn without_a_map_layer_the_blur_is_uniform() {
    let img = texture(30, 20);
    let vals = [("radius", n(5.0))];
    let plain = run_fx(ID, &vals, img.clone(), 0.0, EffectEnv::default());
    let host = Map(gen_image(30, 20, |_, _| grey(1.0)));
    let with_host = run_fx(ID, &vals, img, 0.0, EffectEnv { host: Some(&host), ..Default::default() });
    assert!(plain.img.data == with_host.img.data);
}

/// Mean absolute difference of column `x` from the input, over the rows.
fn column_change(out: &Image, img: &Image, x: u32) -> f32 {
    let mut s = 0.0;
    for y in 0..img.height {
        let (a, b) = (out.get(x as i64, y as i64), img.get(x as i64, y as i64));
        s += (a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs();
    }
    s / img.height as f32
}

/// A left-to-right ramp map blurs only away from the focus column, more the farther away.
#[test]
fn a_ramp_blurs_away_from_the_focus_column() {
    let (w, h) = (96u32, 40u32);
    let img = gen_image(w, h, |x, y| grey(0.2 + 0.6 * (((x / 8) + (y / 8)) % 2) as f32));
    let map = gen_image(w, h, |x, _| grey(x as f32 / (w - 1) as f32));
    let focus_col = 48u32;
    for prevent in [true, false] {
        let vals = [
            ("radius", n(6.0)),
            ("blurMap/focusValue", n(f64::from(focus_col) / f64::from(w - 1))),
            ("blurMap/range", n(0.0)),
            ("blurMap/preventBleed", Value::Bool(prevent)),
            ("extras/edges", Value::Enum(1)),
        ];
        let out = blur(&img, &map, &vals).img;
        let at = |x: u32| column_change(&out, &img, x);
        assert!(at(focus_col) < 0.02, "prevent {prevent}: the focus column stays sharp ({})", at(focus_col));
        assert!(at(focus_col + 6) < at(focus_col + 20) && at(focus_col + 20) < at(focus_col + 40), "prevent {prevent}: more blur farther right");
        assert!(at(focus_col - 6) < at(focus_col - 20) && at(focus_col - 20) < at(focus_col - 40), "prevent {prevent}: more blur farther left");
        assert!(at(4) > 0.2 && at(w - 5) > 0.2, "prevent {prevent}: the ends blur");
    }
}

fn dist(x: usize, y: usize, c: f64) -> f64 {
    ((x as f64 - c).powi(2) + (y as f64 - c).powi(2)).sqrt()
}

/// Mean red of the pixels at distance `lo`…`hi` from the disc's centre (96 × 96).
fn ring(img: &Image, lo: f64, hi: f64) -> f32 {
    let (mut s, mut k) = (0.0, 0.0);
    for y in 0..96 {
        for x in 0..96 {
            if (lo..hi).contains(&dist(x, y, 48.0)) {
                s += img.get(x as i64, y as i64)[0];
                k += 1.0;
            }
        }
    }
    s / k
}

/// `lens_bleed`'s halo scene: a sharp bright disc in focus in front of a blurred textured
/// background. With Prevent Foreground Bleed no subject colour glows outside its outline and the
/// disc stays exactly sharp; off, the plain gather glows.
#[test]
fn map_bleed_halo_passes_through() {
    let img = gen_image(96, 96, |x, y| if dist(x, y, 48.0) < 20.0 { grey(1.0) } else { grey(0.1 + 0.1 * ((x * 7 + y * 13) % 5) as f32 / 4.0) });
    let map = gen_image(96, 96, |x, y| grey(if dist(x, y, 48.0) < 20.0 { 1.0 } else { 0.0 }));
    let base = [("radius", n(10.0)), ("blurMap/focusValue", n(1.0)), ("blurMap/range", n(0.0)), ("extras/edges", Value::Enum(1)), ("boost", n(0.0))];
    let on = blur(&img, &map, &base).img;
    let off = blur(&img, &map, &[base.as_slice(), &[("blurMap/preventBleed", Value::Bool(false))]].concat()).img;
    let halo = |o: &Image| ring(o, 21.0, 28.0) - ring(o, 40.0, 1e9);
    let (h_on, h_off) = (halo(&on), halo(&off));
    eprintln!("halo: prevent on {h_on:.4}, off {h_off:.4}");
    assert!(h_off > 0.1, "the plain gather glows: {h_off}");
    assert!(h_on.abs() < 0.01, "no glow with Prevent Foreground Bleed: {h_on}");
    for y in 0..96 {
        for x in 0..96 {
            if dist(x, y, 48.0) < 19.0 {
                assert_eq!(on.get(x as i64, y as i64), img.get(x as i64, y as i64), "in focus stays sharp at {x},{y}");
            }
        }
    }
}

/// A blurred nearer subject spreads over the sharp background behind it (the near bins go on
/// top), and the farther background never covers it.
#[test]
fn a_blurred_foreground_spreads_over_a_sharp_background() {
    let img = gen_image(96, 96, |x, y| if dist(x, y, 48.0) < 20.0 { grey(1.0) } else { grey(0.1 + 0.1 * ((x * 7 + y * 13) % 5) as f32 / 4.0) });
    let map = gen_image(96, 96, |x, y| grey(if dist(x, y, 48.0) < 20.0 { 1.0 } else { 0.0 }));
    let out = blur(
        &img,
        &map,
        &[("radius", n(10.0)), ("blurMap/focusValue", n(0.0)), ("blurMap/range", n(0.0)), ("extras/edges", Value::Enum(1)), ("boost", n(0.0))],
    )
    .img;
    assert!(ring(&out, 21.0, 26.0) > ring(&out, 40.0, 1e9) + 0.1, "the disc's blur reaches past its outline");
    for (x, y) in [(5i64, 5i64), (90, 10), (10, 85)] {
        assert_eq!(out.get(x, y), img.get(x, y), "far from the disc the background stays sharp at {x},{y}");
    }
}

/// The reference: a per-pixel gather over each pixel's own aperture (Bokeh Blur's spans at its own
/// radius, the same sub-pixel span ends) with `lens_bleed`'s rule (a sample counts when it isn't in
/// front of the pixel or its own blur reaches it), edges repeated.
fn reference(img: &Image, s: &[f32], radius: f64, pl: &Plan) -> Image {
    let (w, h) = (img.width as i64, img.height as i64);
    gen_image(img.width, img.height, |x, y| {
        let p = y * w as usize + x;
        let sp = s[p];
        let rho = radius * f64::from(sp.abs());
        if rho < bk::MIN_RADIUS {
            return img.get(x as i64, y as i64);
        }
        let mut acc = [0.0f64; 4];
        let mut wsum = 0.0f64;
        for (dy, x0, x1) in pl.iris.spans(rho) {
            let yy = (y as i64 + i64::from(dy)).clamp(0, h - 1);
            let (tl, th) = (x as f64 + x0 + 0.5, x as f64 + x1 + 0.5);
            for i in tl.floor() as i64..th.ceil() as i64 {
                let ov = th.min(i as f64 + 1.0) - tl.max(i as f64);
                if ov <= 0.0 {
                    continue;
                }
                let xx = i.clamp(0, w - 1);
                let q = (yy * w + xx) as usize;
                let sq = s[q];
                let d = ((i - x as i64) as f64).hypot(f64::from(dy));
                let behind = (1.0 - (f64::from(sq - sp) - 0.05) / 0.10).clamp(0.0, 1.0);
                let reach = (radius * f64::from(sq.abs()) - d + 1.0).clamp(0.0, 1.0);
                let wt = ov * behind.max(reach);
                let c = img.get(xx, yy);
                for k in 0..4 {
                    acc[k] += f64::from(c[k]) * wt;
                }
                wsum += wt;
            }
        }
        if wsum <= 0.0 {
            return img.get(x as i64, y as i64);
        }
        std::array::from_fn(|k| (acc[k] / wsum) as f32)
    })
}

/// On a 256² scene (a sharp subject in focus, a mid-depth patch, a far background ramping in
/// depth) the layered result is close to the per-pixel reference gather: mean error ≤ 2 / 255.
#[test]
fn layered_matches_exact_gather() {
    let (w, h) = (256u32, 256u32);
    let img = texture(w, h);
    let s: Vec<f32> = (0..(w * h) as usize)
        .map(|i| {
            let (x, y) = ((i % w as usize) as f64, (i / w as usize) as f64);
            if ((x - 90.0).powi(2) + (y - 120.0).powi(2)).sqrt() < 40.0 {
                0.0
            } else if (150.0..220.0).contains(&x) && (60.0..200.0).contains(&y) {
                -0.4
            } else {
                -(0.3 + 0.7 * y as f32 / h as f32)
            }
        })
        .collect();
    let map = gen_image(w, h, |x, y| grey(0.5 + 0.5 * s[y * w as usize + x]));
    let radius = 12.0;
    let vals = [
        ("radius", n(radius)),
        ("blurMap/focusValue", n(0.5)),
        ("blurMap/range", n(0.0)),
        ("boost", n(0.0)),
        ("smoothness", n(0.0)),
        ("extras/edges", Value::Enum(1)),
        ("extras/quality", Value::Enum(1)),
    ];
    let ours = blur(&img, &map, &vals).img;
    let spec = crate::find(ID).expect("registered");
    let mut pr = crate::Params { values: spec.params.iter().map(|ps| (ps.id.to_string(), crate::default_value(ps, [w as f64, h as f64]))).collect() };
    for (k, v) in &vals {
        pr.values.insert(k.to_string(), v.clone());
    }
    let pl = bk::plan_from(&pr, 0, 1.0, false, 0, 0.0);
    let want = reference(&img, &s, radius, &pl);
    let (mut sum, mut max, mut k) = (0.0f64, 0.0f32, 0usize);
    for (a, b) in ours.data.iter().zip(&want.data) {
        for c in 0..3 {
            let d = (a[c] - b[c]).abs();
            sum += f64::from(d);
            max = max.max(d);
            k += 1;
        }
    }
    let mean = sum / k as f64;
    eprintln!("layered vs exact gather: mean {:.5} ({:.2}/255), max {max:.4}", mean, mean * 255.0);
    assert!(mean <= 2.0 / 255.0, "mean error {mean}");
}

/// Focus From ▸ Point reads the map under Focus Point: the same as typing that value; the viewer's
/// readout shows it.
#[test]
fn picking_a_pixel_sets_the_focus_to_its_map_value() {
    let (w, h) = (60u32, 40u32);
    let img = texture(w, h);
    let map = gen_image(w, h, |x, _| grey(if x < 30 { 0.3 } else { 0.8 }));
    let base = [("radius", n(5.0)), ("blurMap/range", n(0.0)), ("extras/edges", Value::Enum(1))];
    let typed = blur(&img, &map, &[base.as_slice(), &[("blurMap/focusValue", n(f64::from(0.3f32)))]].concat()).img;
    let picked =
        blur(&img, &map, &[base.as_slice(), &[("blurMap/focusFrom", Value::Enum(FOCUS_POINT_MODE)), (FOCUS_POINT, Value::Vec2([10.5, 20.5]))]].concat()).img;
    assert!(typed.data == picked.data, "picking the left half focuses on 0.3");
    // run_fx seeds the instance with 1.
    assert_eq!(map_here(1, [10.5, 20.5]), Some(0.3));
    assert_eq!(map_here(1, [40.0, 20.5]), None, "another point");
    assert!(column_change(&picked, &img, 10) < 1e-6 && column_change(&picked, &img, 50) > 0.05);
}

/// Hidden controls: Focus Value with Point, Focus Point with Value.
#[test]
fn focus_from_hides_the_other_focus() {
    let shown = |param: &str, from: u32| crate::catalog::param_shown(ID, param, &|id| (id == "blurMap/focusFrom").then_some(Value::Enum(from)));
    assert!(shown("blurMap/focusValue", 0) && !shown("blurMap/focusValue", 1));
    assert!(!shown(FOCUS_POINT, 0) && shown(FOCUS_POINT, 1));
    assert!(shown("blurMap/range", 1));
}

/// 4K timing of Bokeh Blur ▸ Blur Map on the CPU (radius 100, hexagon, Boost 50,
/// focus 0.9 on a near disc / far ramp / mid patch map, Prevent Foreground Bleed on and off: the
/// scene of `effectcraft-gpu` `blur_map_bench_4k`): `cargo test -p effectcraft-effects --profile
/// gate --lib blur_map_cpu_timing_4k -- --ignored --nocapture`. No millisecond target.
#[test]
#[ignore = "benchmark: run by hand"]
fn blur_map_cpu_timing_4k() {
    let (w, h) = (3840u32, 2160u32);
    let img = texture(w, h);
    let map = gen_image(w, h, |x, y| {
        let (fx, fy) = (x as f32 / w as f32, y as f32 / h as f32);
        let v = if ((fx - 0.35).powi(2) + (fy - 0.5).powi(2)).sqrt() < 0.2 {
            0.9
        } else if fx > 0.6 && fy < 0.5 {
            0.55
        } else {
            0.1 + 0.3 * fy
        };
        grey(v)
    });
    for prevent in [true, false] {
        let vals = [
            ("radius", n(100.0)),
            ("shape", Value::Enum(4)),
            ("boost", n(50.0)),
            ("blurMap/focusValue", n(0.9)),
            ("blurMap/preventBleed", Value::Bool(prevent)),
        ];
        let mut best = f64::INFINITY;
        for _ in 0..3 {
            let t = std::time::Instant::now();
            let _ = blur(&img, &map, &vals);
            best = best.min(t.elapsed().as_secs_f64());
        }
        eprintln!("Bokeh Blur ▸ Blur Map 4K radius 100 (CPU), prevent {prevent}: {best:.3} s (best of 3)");
    }
}

/// The one-pass member tiles are the per-bin membership planes' tiles, on
/// every ladder level (a radius whose bins sit on levels 0 to 3, near and far members, NaN).
#[test]
fn member_tiles_are_the_membership_planes_tiles() {
    let (w, h) = (203u32, 141u32);
    let s = gen_image(w, h, |x, y| {
        let v = ((x * 37 + y * 11) % 101) as f32 / 50.0 - 1.0;
        let v = if (x + y) % 211 == 0 {
            f32::NAN
        } else if y < 30 {
            0.0
        } else {
            v
        };
        [v, 0.0, 0.0, 0.0]
    });
    let bins = Bins::new(300.0);
    let levels: Vec<usize> = bins.radii.iter().map(|&r| bin_level(r, false, w, h)).collect();
    assert!(levels.contains(&0) && levels.contains(&3), "{levels:?}");
    let sizes: Vec<(u32, u32)> = std::iter::once((w, h)).chain(level_sizes(w, h, 3)).collect();
    let got = member_tiles(&s, &bins, &levels, |l| sizes.get(l).copied());
    for (i, &l) in levels.iter().enumerate() {
        let (lw, lh) = sizes[l];
        let rs = (ratio(w, lw), ratio(h, lh));
        let m: Vec<(f32, f32)> = (0..(lw * lh) as usize).map(|k| sides(s_at(&s, k % lw as usize, k / lw as usize, l, rs), bins.hat_of(i + 1), false)).collect();
        let tiles = |near: bool| {
            let mut t = Live::none(lw, lh);
            for (k, v) in m.iter().enumerate() {
                if (if near { v.0 } else { v.1 }) != 0.0 {
                    t.mark((k % lw as usize) as u32 / TILE, (k / lw as usize) as u32 / TILE);
                }
            }
            t.on
        };
        let [n, f] = got[i].as_ref().expect("a level");
        assert_eq!(n.on, tiles(true), "bin {i} near");
        assert_eq!(f.on, tiles(false), "bin {i} far");
    }
}

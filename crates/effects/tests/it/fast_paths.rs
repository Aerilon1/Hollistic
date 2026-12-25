//! The slowest effects' CPU fast paths give the old paths' pixels bit for bit:
//! Jolt's bilinear taps read an inside footprint without the edge modes' index arithmetic,
//! Radiant Glow's tent skips the edge clamps when every tap is inside, and Bokeh Blur's boost
//! runs in parallel. Each test compares with the old code, copied here as the reference.
//!
//! The bench (`bench_fast_paths`, ignored) times old and new alternately on one thread:
//! `cargo test -p effectcraft-effects --profile gate --test it fast_paths::bench -- --ignored --nocapture`.

use effectcraft_effects::radiant_glow::{Tent, tent};
use effectcraft_effects::{Params, bokeh, pyramid};
use effectcraft_raster::{Image, Px};

/// A `w` × `h` image of deterministic, uneven premultiplied pixels.
fn noise(w: u32, h: u32) -> Image {
    let mut img = Image::new(w, h);
    let mut s = 0x9e37_79b9u32;
    for p in &mut img.data {
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s >> 8) as f32 / 16_777_216.0
        };
        let a = 0.2 + 0.8 * next();
        *p = [next() * a * 1.5, next() * a, next() * a, a];
    }
    img
}

fn same(a: Px, b: Px) -> bool {
    a.iter().zip(b.iter()).all(|(x, y)| x.to_bits() == y.to_bits())
}

// ---------------------------------------------------------------- the old paths

/// Radiant Glow's tent in earlier versions (`rg_tent`): every tap through the clamped bilerp.
fn old_tent(small: &Image, u: f32, v: f32, t: &Tent) -> [f32; 4] {
    const ACROSS: [(f32, f32); 3] = [(-1.0, 0.25), (0.0, 0.5), (1.0, 0.25)];
    let n = t.n as i32;
    let mut acc = [0.0f32; 4];
    for j in -n..=n {
        let fj = j as f32;
        let wj = (n + 1 - j.abs()) as f32 * t.inv;
        for (fi, wi) in ACROSS {
            let s = pyramid::bilerp(small, u + t.across[0] * fi + t.along[0] * fj, v + t.across[1] * fi + t.along[1] * fj);
            let w = wj * wi;
            for c in 0..4 {
                acc[c] += s[c] * w;
            }
        }
    }
    acc
}

/// The Bokeh boost in earlier versions: one thread over the pixels.
fn old_pre(pl: &bokeh::Plan, src: &Image) -> Image {
    let mut pre = src.clone();
    for p in &mut pre.data {
        *p = bokeh::pre_px(pl, *p);
    }
    pre
}

fn tents() -> Vec<Tent> {
    let t = |along: [f32; 2], across: [f32; 2], n: u32| Tent { along, across, n, inv: 1.0 / ((n + 1) * (n + 1)) as f32 };
    vec![t([1.0, 0.0], [0.0, 1.0], 1), t([2.7, 0.0], [0.0, 1.0], 9), t([0.9, 0.45], [-0.447, 0.894], 4), t([-0.3, 1.9], [0.988, 0.156], 6)]
}

/// A Bokeh plan with the highlight boost on (sRGB curve), from the effect's defaults.
fn boosted_plan() -> bokeh::Plan {
    let spec = effectcraft_effects::find(bokeh::ID).expect("registered");
    let mut pr = Params { values: spec.params.iter().map(|ps| (ps.id.to_string(), effectcraft_effects::default_value(ps, [100.0, 100.0]))).collect() };
    pr.values.insert("radius".into(), effectcraft_keyframe::Value::Scalar(30.0));
    pr.values.insert("boost".into(), effectcraft_keyframe::Value::Scalar(180.0));
    pr.values.insert("threshold".into(), effectcraft_keyframe::Value::Scalar(0.4));
    let pl = bokeh::plan_from(&pr, 1, 1.0, false, 0, 0.0);
    assert!(pl.gain > 0.0 && pl.curve == 1, "the boost runs");
    pl
}

// ---------------------------------------------------------------- the tests

#[test]
fn radiant_glow_tents_match_the_clamped_taps() {
    for (w, h) in [(41, 29), (3, 3), (1, 7)] {
        let small = noise(w, h);
        for t in tents() {
            for vi in -6..=(h as i32 * 4 + 6) {
                for ui in -6..=(w as i32 * 4 + 6) {
                    let (u, v) = (ui as f32 * 0.25 + 0.07, vi as f32 * 0.25 - 0.03);
                    let (got, want) = (tent(&small, u, v, &t), old_tent(&small, u, v, &t));
                    assert!(same(got, want), "{w}x{h} n {} at ({u}, {v}): {got:?} vs {want:?}", t.n);
                }
            }
        }
    }
}

#[test]
fn bokeh_boost_in_parallel_matches_the_pixel_loop() {
    let pl = boosted_plan();
    let src = noise(301, 117);
    let (got, want) = (bokeh::pre_image(&pl, &src), old_pre(&pl, &src));
    assert_eq!((got.width, got.height), (want.width, want.height));
    assert!(got.data.iter().zip(&want.data).all(|(a, b)| same(*a, *b)), "the boosted pixels changed");
}

#[test]
#[ignore = "bench: prints timings, run with --ignored --nocapture"]
fn bench_fast_paths() {
    let ms = |f: &mut dyn FnMut()| {
        let t0 = std::time::Instant::now();
        f();
        t0.elapsed().as_secs_f64() * 1e3
    };
    let img = noise(1920, 1080);
    let small = noise(960, 540);
    let t = Tent { along: [2.7, 0.0], across: [0.0, 1.0], n: 9, inv: 0.01 };
    let pl = boosted_plan();
    for round in 0..3 {
        let mut sink = 0.0f32;
        let tent_old = ms(&mut || (0..270).for_each(|y| (0..1920).for_each(|x| sink += old_tent(&small, x as f32 * 0.5, y as f32 * 2.0, &t)[0])));
        let tent_new = ms(&mut || (0..270).for_each(|y| (0..1920).for_each(|x| sink += tent(&small, x as f32 * 0.5, y as f32 * 2.0, &t)[0])));
        let pre_old = ms(&mut || sink += old_pre(&pl, &img).data[7][0]);
        let pre_new = ms(&mut || sink += bokeh::pre_image(&pl, &img).data[7][0]);
        eprintln!(
            "round {round}: tent n 9 (a quarter of 1080p, one thread) {tent_old:.1} → {tent_new:.1} ms; bokeh boost (1080p) {pre_old:.1} → {pre_new:.1} ms ({sink})"
        );
    }
}

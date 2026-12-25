//! The vector blur against box blurs of a known length, a moving cel over a still
//! background, the thread count and the in-between's motion of a pair.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use super::*;
use crate::tests_support::texture;

const W: u32 = 160;
const H: u32 = 96;

fn textured() -> Image {
    let mut img = Image::new(W, H);
    for y in 0..H {
        for x in 0..W {
            let v = texture(f64::from(x) + 0.5, f64::from(y) + 0.5);
            img.set(x, y, [v, v * 0.7, 1.0 - v, 1.0]);
        }
    }
    img
}

fn uniform(v: [f32; 2]) -> Motion {
    let mut m = Motion::zero(W as usize, H as usize);
    m.v.iter_mut().for_each(|p| *p = v);
    m
}

/// The box blur of `img` along `v` over the shutter `(span, opening)` in comp frames: 256
/// bilinear samples per pixel (the ground truth's sub-frames).
fn box_blur(img: &Image, v: [f32; 2], span: f32, opening: f32) -> Image {
    let mut out = img.clone();
    for y in 0..H as usize {
        for x in 0..W as usize {
            let mut acc = [0.0f32; 4];
            for k in 0..256 {
                let t = opening + span * (k as f32 + 0.5) / 256.0;
                let c = bilinear(img, x as f32 + 0.5 - v[0] * t, y as f32 + 0.5 - v[1] * t);
                for q in 0..4 {
                    acc[q] += c[q] / 256.0;
                }
            }
            out.data[y * W as usize + x] = acc;
        }
    }
    out
}

/// The worst channel difference and the PSNR of `a` against `b` over the pixels at least
/// `margin` from the edges.
fn compare(a: &Image, b: &Image, margin: usize) -> (f32, f64) {
    let (mut worst, mut se, mut n) = (0.0f32, 0.0f64, 0usize);
    for y in margin..H as usize - margin {
        for x in margin..W as usize - margin {
            let i = y * W as usize + x;
            for q in 0..3 {
                let d = a.data[i][q] - b.data[i][q];
                worst = worst.max(d.abs());
                se += f64::from(d * d);
                n += 1;
            }
        }
    }
    (worst, 10.0 * (1.0 / (se / n as f64).max(1e-20)).log10())
}

/// A uniform pan blurs like a box of the shutter's length (a centred 180° shutter, and an opening
/// one), whatever the direction; samples are at most 1.5 px apart.
#[test]
fn a_uniform_pan_matches_a_box_blur_of_its_length() {
    let img = textured();
    for (v, phase) in [([24.0f32, 0.0f32], -90.0f32), ([-9.0, 13.0], -90.0), ([16.0, 4.0], 0.0)] {
        let o = VblurOpts { shutter: 180.0, phase, max_samples: 32 };
        let got = vblur(&img, &uniform(v), &o);
        let (span, opening) = o.frames();
        let want = box_blur(&img, v, span, opening);
        let (worst, psnr) = compare(&got, &want, 20);
        eprintln!("v {v:?} phase {phase}: worst {worst:.4}, PSNR {psnr:.1} dB, {} samples", o.samples(len(v)));
        assert!(psnr >= 40.0 && worst <= 0.03, "v {v:?}: worst {worst}, PSNR {psnr}");
        // Visibly blurred: away from the unblurred frame.
        assert!(compare(&got, &img, 20).1 < psnr - 6.0, "v {v:?} blurs");
    }
    assert_eq!(VblurOpts::default().samples(24.0), 8);
    assert_eq!(VblurOpts::default().samples(0.0), 1);
    assert_eq!(VblurOpts { max_samples: 3, ..VblurOpts::default() }.samples(500.0), 3);
    assert_eq!(VblurOpts { max_samples: 999, ..VblurOpts::default() }.samples(5000.0), MAX_SAMPLES);
}

/// A still background behind a moving cel stays sharp: past the cel's blur exactly, and inside
/// its reach only the cel's colour mixes in (no halo of the background smeared along the cel's
/// motion); the cel's own pixels away from its edges keep its flat colour.
#[test]
fn a_static_background_behind_a_moving_cel_stays_sharp() {
    let mut img = textured();
    let mut m = Motion::zero(W as usize, H as usize);
    let cel = [0.9f32, 0.2, 0.1, 1.0];
    let inside = |x: u32, y: u32| (60..100).contains(&x) && (30..70).contains(&y);
    for y in 0..H {
        for x in 0..W {
            if inside(x, y) {
                img.set(x, y, cel);
                m.v[(y * W + x) as usize] = [20.0, 0.0];
            }
        }
    }
    let o = VblurOpts::default();
    // The cel's blur reaches ¼ frame × 20 px = 5 px on each side.
    let reach = 20.0 * o.reach();
    let got = vblur(&img, &m, &o);
    let mut mixed = 0;
    for y in 0..H {
        for x in 0..W {
            let i = (y * W + x) as usize;
            let (g, src) = (got.data[i], img.data[i]);
            let dx = if x < 60 { 60.0 - x as f32 - 0.5 } else { x as f32 + 0.5 - 100.0 };
            if inside(x, y) {
                if (66..94).contains(&x) {
                    assert!((0..4).all(|q| (g[q] - cel[q]).abs() < 1e-5), "cel pixel {x},{y}: {g:?}");
                }
            } else if !(30..70).contains(&y) || dx > reach + 1.0 {
                assert_eq!(g, src, "background pixel {x},{y} past the blur");
            } else {
                // Between the background pixel itself and the cel: g = (1 − k)·src + k·cel.
                let k = (g[0] - src[0]) / (cel[0] - src[0]);
                assert!((-1e-4..=1.0 + 1e-4).contains(&k), "{x},{y}: {k}");
                for q in 0..3 {
                    assert!((g[q] - (src[q] + k * (cel[q] - src[q]))).abs() < 2e-3, "{x},{y} channel {q}: {g:?} vs {src:?}");
                }
                if k > 0.05 {
                    mixed += 1;
                }
            }
        }
    }
    assert!(mixed > 100, "the cel's blur spills over the background: {mixed} pixels");
}

/// The same bits on 1 and 8 threads, and a zero shutter or still motion change nothing.
#[test]
fn vblur_is_deterministic_and_leaves_still_frames_alone() {
    let img = textured();
    let mut m = uniform([0.0, 0.0]);
    for (i, v) in m.v.iter_mut().enumerate() {
        let (x, y) = ((i % W as usize) as f64, (i / W as usize) as f64);
        *v = [(12.0 * (x * 0.05).sin()) as f32, (7.0 * (y * 0.08).cos()) as f32];
        m.occ[i] = (i / 7) % 5 == 0;
    }
    let run = |n: usize| rayon::ThreadPoolBuilder::new().num_threads(n).build().unwrap().install(|| vblur(&img, &m, &VblurOpts::default()));
    let (one, eight) = (run(1), run(8));
    assert!(one.data.iter().zip(&eight.data).all(|(a, b)| a.map(f32::to_bits) == b.map(f32::to_bits)));
    assert_ne!(one, img);
    assert_eq!(vblur(&img, &uniform([0.0, 0.0]), &VblurOpts::default()), img);
    assert_eq!(vblur(&img, &m, &VblurOpts { shutter: 0.0, ..VblurOpts::default() }), img);
    // A motion of another size is scaled to the image.
    let half = m.scaled_to(W as usize / 2, H as usize / 2);
    assert_eq!((half.w, half.h, half.v.len()), (80, 48, 80 * 48));
    assert!(vblur(&img, &half, &VblurOpts::default()) != img);
}

/// The in-between's motion of a constant pan is its velocity × the pair weight's rate; the
/// field's reverse direction and a negative rate reverse it; confidence and occlusion are read
/// where the content was in the first drawing.
#[test]
fn the_motion_of_a_pair_is_its_flow_times_the_rate() {
    let (w, h) = (40usize, 30usize);
    let mut f = FlowField::zero(w, h);
    f.fw.iter_mut().for_each(|v| *v = [6.0, -2.0]);
    f.bw.iter_mut().for_each(|v| *v = [-6.0, 2.0]);
    // The forward confidence drops on the columns 10..14.
    for (i, c) in f.conf.iter_mut().enumerate() {
        if (10..14).contains(&(i % w)) {
            *c = 0.0;
        }
    }
    let m = Motion::of_pair(&f, false, 0.5, 0.5);
    assert!(m.v.iter().all(|v| *v == [3.0, -1.0]), "{:?}", m.v[0]);
    // At w = 0.5 the content at column 15 came from column 12 (15 − 0.5 · 6).
    assert!(m.conf[5 * w + 15] < 0.01 && m.conf[5 * w + 5] > 0.99);
    let back = Motion::of_pair(&f, true, 0.5, 0.5);
    assert!(back.v.iter().all(|v| *v == [-3.0, 1.0]));
    let rev = Motion::of_pair(&f, false, 0.5, -0.5);
    assert!(rev.v.iter().all(|v| *v == [-3.0, 1.0]));
    assert!(Motion::of_pair(&f, false, 0.5, 0.0).still());
    assert!((m.max_len() - 10f32.sqrt()).abs() < 1e-5);
    assert_eq!(Motion::of_pair(&FlowField::default(), false, 0.5, 1.0), Motion::zero(0, 0));
}

/// With the layers each pixel takes the motion of the layer its matte puts there at the
/// in-between: the background's, the FG layer's where its matte moved to `w` covers it.
#[test]
fn a_layered_pair_moves_each_layer_by_its_own_field() {
    use crate::layers::{LayeredFlow, Matte};
    let (w, h) = (48usize, 24usize);
    let n = w * h;
    let bg = FlowField::zero(w, h);
    let mut fg = FlowField::zero(w, h);
    fg.fw.iter_mut().for_each(|v| *v = [4.0, 0.0]);
    fg.bw.iter_mut().for_each(|v| *v = [-4.0, 0.0]);
    // The FG layer: columns 10..20 in A, 14..24 in B.
    let col = |lo: usize| (0..n).map(|i| if (lo..lo + 10).contains(&(i % w)) { 1.0 } else { 0.0 }).collect::<Vec<f32>>();
    let lf = LayeredFlow { w, h, bg, fg: vec![fg], mattes: vec![Matte { a: col(10), b: col(14) }] };
    let m = Motion::of_layered(&lf, 0.5, 1.0);
    // At w = 0.5 the layer covers columns 12..22 (feathered by a pixel at its edges).
    let row = |x: usize| m.v[10 * w + x];
    assert_eq!(row(16), [4.0, 0.0]);
    assert_eq!(row(5), [0.0, 0.0]);
    assert_eq!(row(30), [0.0, 0.0]);
    // Without layers it is the background's.
    let none = LayeredFlow { w, h, bg: FlowField::zero(w, h), fg: vec![], mattes: vec![] };
    assert!(Motion::of_layered(&none, 0.5, 1.0).still());
}

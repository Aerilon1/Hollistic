//! Layered flow: per-layer fields near a character's edge, the composite, and the
//! no-matte path bit for bit.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use super::*;
use crate::tests_support::texture;

const W: u32 = 256;
const H: u32 = 192;
/// The character: a textured square, at `SX + 4·t` (moving right 4 px a frame), the background
/// panning left 3 px a frame.
const SX: f64 = 96.0;
const SY: f64 = 64.0;
const SIDE: f64 = 64.0;
const FG_V: f64 = 4.0;
const BG_V: f64 = -3.0;

fn inside(x: f64, y: f64, t: f64) -> bool {
    let sx = SX + FG_V * t;
    (sx..sx + SIDE).contains(&x) && (SY..SY + SIDE).contains(&y)
}

/// The frame at time `t` (0: A, 1: B).
fn frame(t: f64) -> Image {
    let mut img = Image::new(W, H);
    for y in 0..H {
        for x in 0..W {
            let (px, py) = (x as f64 + 0.5, y as f64 + 0.5);
            let v = if inside(px, py, t) { 0.05 + 0.9 * texture(px - SX - FG_V * t + 1000.0, py + 700.0) } else { 0.25 + 0.5 * texture(px - BG_V * t, py) };
            img.set(x, y, [v, v, v, 1.0]);
        }
    }
    img
}

fn matte(t: f64) -> Vec<f32> {
    (0..(W * H) as usize).map(|i| if inside((i % W as usize) as f64 + 0.5, (i / W as usize) as f64 + 0.5, t) { 1.0 } else { 0.0 }).collect()
}

/// Within `d` px of the square's edge at time `t`.
fn band(x: f64, y: f64, t: f64, d: f64) -> bool {
    let sx = SX + FG_V * t;
    let near = |lo: f64, hi: f64, v: f64| v >= lo - d && v < hi + d;
    let core = x >= sx + d && x < sx + SIDE - d && y >= SY + d && y < SY + SIDE - d;
    near(sx, sx + SIDE, x) && near(SY, SY + SIDE, y) && !core
}

/// Mean EPE over the band pixels `take` keeps, against the motion `gt`.
fn band_epe(v: &[[f32; 2]], gt: [f32; 2], take: impl Fn(f64, f64) -> bool) -> f64 {
    let (mut s, mut n) = (0.0, 0usize);
    for (i, e) in v.iter().enumerate() {
        let (x, y) = ((i % W as usize) as f64 + 0.5, (i / W as usize) as f64 + 0.5);
        if take(x, y) && band(x, y, 0.0, 6.0) {
            s += ((e[0] - gt[0]) as f64).hypot((e[1] - gt[1]) as f64);
            n += 1;
        }
    }
    assert!(n > 100, "{n} band pixels");
    s / n as f64
}

fn mattes() -> Vec<Matte> {
    vec![Matte { a: matte(0.0), b: matte(1.0) }]
}

/// Background pixels of A that B still shows (not behind the character there).
fn bg_seen(x: f64, y: f64) -> bool {
    !inside(x, y, 0.0) && !inside(x + BG_V, y, 1.0) && x > 24.0 && x < W as f64 - 24.0
}

#[test]
fn each_layer_follows_its_own_motion_near_the_edge() {
    let (a, b) = (frame(0.0), frame(1.0));
    let opts = FlowOpts::good();
    let lf = estimate_layered(&a, &b, &mattes(), &opts).unwrap();
    assert_eq!(lf.layers(), 2, "one matte: two layers");
    let bg = band_epe(&lf.bg.fw, [BG_V as f32, 0.0], bg_seen);
    let fg = band_epe(&lf.fg[0].fw, [FG_V as f32, 0.0], |x, y| inside(x, y, 0.0));
    let plain = estimate(&a, &b, &opts).unwrap();
    let dragged = band_epe(&plain.fw, [BG_V as f32, 0.0], bg_seen);
    eprintln!("layered bg {bg:.3} fg {fg:.3}; unlayered bg {dragged:.3}");
    assert!(bg < 0.5, "background EPE {bg}");
    assert!(fg < 0.5, "character EPE {fg}");
    assert!(dragged > bg, "the unlayered flow drags the background: {dragged} vs {bg}");
}

fn psnr_band(img: &Image, gt: &Image, t: f64) -> f64 {
    let (mut s, mut n) = (0.0, 0usize);
    for (i, (p, q)) in img.data.iter().zip(&gt.data).enumerate() {
        let (x, y) = ((i % W as usize) as f64 + 0.5, (i / W as usize) as f64 + 0.5);
        if band(x, y, t, 6.0) {
            s += ((p[0] - q[0]) as f64).powi(2);
            n += 1;
        }
    }
    10.0 * (1.0 / (s / n.max(1) as f64).max(1e-12)).log10()
}

#[test]
fn the_composite_keeps_the_background_clean_at_the_edge() {
    let (a, b) = (frame(0.0), frame(1.0));
    let opts = FlowOpts::good();
    let lf = estimate_layered(&a, &b, &mattes(), &opts).unwrap();
    let so = SynthOpts::default();
    let mid = synth_layered(&a, &b, &lf, 0.5, &so);
    let gt = frame(0.5);
    let layered = psnr_band(&mid, &gt, 0.5);
    let plain = estimate(&a, &b, &opts).unwrap();
    let flat = psnr_band(&cel_synth(&a, &b, &plain, 0.5, &so), &gt, 0.5);
    eprintln!("boundary PSNR layered {layered:.2} dB, unlayered {flat:.2} dB");
    assert!(layered >= 28.0, "{layered} dB");
    // The ends are the drawings.
    assert_eq!(synth_layered(&a, &b, &lf, 0.0, &so), a);
    assert_eq!(synth_layered(&a, &b, &lf, 1.0, &so), b);
}

#[test]
fn two_mattes_make_three_layers_and_none_is_the_plain_path() {
    let n = (W * H) as usize;
    let half = |t: f64| -> Vec<f32> { matte(t).iter().enumerate().map(|(i, v)| if i % W as usize >= 128 { *v } else { 0.0 }).collect() };
    let rest = |t: f64| -> Vec<f32> { matte(t).iter().zip(half(t)).map(|(v, h)| v - h).collect() };
    let two = vec![Matte { a: half(0.0), b: half(1.0) }, Matte { a: rest(0.0), b: rest(1.0) }];
    let lw = layer_weights(&two, n);
    assert_eq!(lw.len(), 3);
    // FG 1 wins where both mattes are on; every pixel's weights sum to 1.
    let over = vec![Matte { a: vec![1.0; n], b: vec![1.0; n] }, Matte { a: vec![1.0; n], b: vec![1.0; n] }];
    let lo = layer_weights(&over, n);
    assert!(lo[2].0.iter().all(|v| *v == 0.0) && lo[0].0.iter().all(|v| *v == 0.0));
    for i in [0, n / 2, n - 1] {
        let s: f32 = lw.iter().map(|(a, _)| a[i]).sum();
        assert!((s - 1.0).abs() < 1e-6);
    }
    // No mattes: exactly the unlayered field and Cel Synth.
    let (a, b) = (frame(0.0), frame(1.0));
    let opts = FlowOpts::good();
    let none = estimate_layered(&a, &b, &[], &opts).unwrap();
    let plain = estimate(&a, &b, &opts).unwrap();
    assert_eq!(none.bg, plain);
    assert_eq!(none.layers(), 1);
    let so = SynthOpts::default();
    assert_eq!(synth_layered(&a, &b, &none, 0.5, &so), cel_synth(&a, &b, &plain, 0.5, &so));
    // A matte of the wrong size is skipped.
    let bad = estimate_layered(&a, &b, &[Matte { a: vec![1.0; 3], b: vec![1.0; 3] }], &opts).unwrap();
    assert_eq!(bad.layers(), 1);
}

#[test]
fn a_moved_matte_follows_the_field() {
    let (w, h) = (16usize, 8usize);
    let mut f = FlowField::zero(w, h);
    f.fw = vec![[4.0, 0.0]; w * h];
    f.bw = vec![[-4.0, 0.0]; w * h];
    let ma: Vec<f32> = (0..w * h).map(|i| if (2..6).contains(&(i % w)) { 1.0 } else { 0.0 }).collect();
    let mb: Vec<f32> = (0..w * h).map(|i| if (6..10).contains(&(i % w)) { 1.0 } else { 0.0 }).collect();
    let m = warp_matte(&ma, &mb, &f, 0.5);
    let row = 4 * w;
    assert!(m[row + 5] > 0.99 && m[row + 6] > 0.99, "{:?}", &m[row..row + w]);
    assert!(m[row] < 0.01 && m[row + 13] < 0.01);
    assert!(m[row + 3] > 0.0 && m[row + 3] < 1.0, "the 1 px feather");
}

//! `upscale-bench`: the metrics on known cases, the generated originals and the
//! sheet (the full run is the command itself).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use super::*;

fn step(w: u32, h: u32, at: u32) -> Image {
    let mut img = Image::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let v = if x < at { 0.2 } else { 0.8 };
            img.set(x, y, [v, v, v, 1.0]);
        }
    }
    img
}

/// The original against itself: sharpness 1, no ringing; a blurred copy reads softer; an
/// overshooting copy reads as ringing.
#[test]
fn the_edge_scores_read_blur_and_overshoot() {
    let a = step(32, 16, 16);
    let (s, r, rp) = edge_scores(&a, &a).unwrap();
    assert!((s - 1.0).abs() < 1e-9 && r == 0.0 && rp == 0.0, "{s} {r} {rp}");
    // The step spread over a 6-pixel ramp.
    let mut soft = a.clone();
    for y in 0..16 {
        for x in 13..19u32 {
            let v = 0.2 + 0.6 * (x - 12) as f32 / 7.0;
            soft.set(x, y, [v, v, v, 1.0]);
        }
    }
    let (s, _, _) = edge_scores(&a, &soft).unwrap();
    assert!(s < 0.9, "{s}");
    let mut ring = a.clone();
    for y in 0..16 {
        ring.set(14, y, [0.1, 0.1, 0.1, 1.0]);
        ring.set(17, y, [0.9, 0.9, 0.9, 1.0]);
    }
    let (_, r, rp) = edge_scores(&a, &ring).unwrap();
    assert!(r > 1.0 && rp > 10.0, "{r} {rp}");
    assert!(edge_scores(&a, &Image::new(8, 8)).is_err());
}

#[test]
fn box_down_averages_blocks_and_crop4_keeps_multiples_of_four() {
    let a = step(8, 4, 3);
    let d = box_down(&a, 2);
    assert_eq!((d.width, d.height), (4, 2));
    assert!((d.get(1, 0)[0] - 0.5).abs() < 1e-6, "{:?}", d.get(1, 0));
    let c = crop4(&Image::new(1922, 1083), 1920);
    assert_eq!((c.width, c.height), (1920, 1080));
}

/// Every variant gives the original's size; the generated set covers three kinds.
#[test]
fn the_variants_and_the_generated_set() {
    let src = generated(64);
    assert_eq!(src.iter().map(|s| s.kind).collect::<Vec<_>>(), ["synthetic", "animation", "live"]);
    let low = box_down(&src[1].img, 4);
    for v in VARIANTS {
        let out = run_variant(v, &low, 4);
        assert_eq!((out.width, out.height), (64, 64), "{}", v.name);
    }
    let sh = sheet(&[&src[0].img, &src[1].img], 4, 4, 16);
    assert_eq!((sh.width, sh.height), (2 * 36, 32));
    let md = summary(
        &[Row { source: "a".into(), kind: "animation".into(), factor: 2, variant: "edi".into(), ssim: 0.9, ..Row::default() }],
        &["edi".to_string(), "ewa".to_string()],
    );
    assert!(md.contains("### animation ×2 (1 originals)") && md.contains("| edi |") && !md.contains("| ewa |"), "{md}");
}

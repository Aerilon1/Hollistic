//! The edge planes: Hard edges land on the drawn line, the trimap's band, the soft
//! alpha only inside it, Soft Reduce Chatter only inside it.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use super::*;

const W: usize = 120;
const H: usize = 100;
const R: f64 = 30.0;
const C: [f64; 2] = [60.0, 50.0];

/// A cel: a skin-coloured disc with a 3 px dark outline centred on radius [`R`], on a sky blue
/// background (antialiased by 4 × 4 supersampling). Also the line strength (1 on the line).
pub(crate) fn cel() -> (Vec<[f32; 3]>, Vec<f32>) {
    let (line, skin, sky) = ([0.13, 0.11, 0.18], [0.96, 0.84, 0.73], [0.59, 0.78, 0.94]);
    let mut rgb = vec![[0.0; 3]; W * H];
    let mut lines = vec![0.0; W * H];
    for y in 0..H {
        for x in 0..W {
            let mut acc = [0.0f32; 3];
            let mut on = 0.0f32;
            for sy in 0..4 {
                for sx in 0..4 {
                    let (px, py) = (x as f64 + (sx as f64 + 0.5) / 4.0, y as f64 + (sy as f64 + 0.5) / 4.0);
                    let r = ((px - C[0]).powi(2) + (py - C[1]).powi(2)).sqrt();
                    let c = if (r - R).abs() <= 1.5 {
                        on += 1.0 / 16.0;
                        line
                    } else if r < R {
                        skin
                    } else {
                        sky
                    };
                    for k in 0..3 {
                        acc[k] += c[k] / 16.0;
                    }
                }
            }
            rgb[y * W + x] = acc;
            lines[y * W + x] = on;
        }
    }
    (rgb, lines)
}

/// The "plain upsample" stand-in: a disc of radius `R + off` with a 2 px ramp.
fn upsampled(off: f64) -> Vec<f32> {
    (0..W * H)
        .map(|i| {
            let (x, y) = ((i % W) as f64 + 0.5, (i / W) as f64 + 0.5);
            let r = ((x - C[0]).powi(2) + (y - C[1]).powi(2)).sqrt();
            ((R + off - r) / 2.0 + 0.5).clamp(0.0, 1.0) as f32
        })
        .collect()
}

/// The mean distance of `a`'s 0.5 edge (the boundary between pixel centres) from the line's
/// centre circle.
fn edge_distance(a: &[f32]) -> f64 {
    let (mut s, mut n) = (0.0, 0.0);
    for y in 0..H {
        for x in 0..W - 1 {
            let (p, q) = (a[y * W + x], a[y * W + x + 1]);
            if (p >= 0.5) != (q >= 0.5) {
                // Crossing between the centres, linearly placed.
                let t = f64::from((0.5 - p) / (q - p)).clamp(0.0, 1.0);
                let ex = x as f64 + 0.5 + t;
                let r = ((ex - C[0]).powi(2) + (y as f64 + 0.5 - C[1]).powi(2)).sqrt();
                s += (r - R).abs();
                n += 1.0;
            }
        }
    }
    assert!(n > 10.0, "no edge found");
    s / n
}

/// Item 3: on a cel the hard edge lies on the drawn line (≤ 1 px on average) where the plain
/// upsample is off by ≥ 2 px; with no line map it still snaps to the outline's colour edge.
#[test]
fn a_hard_edge_lands_on_the_drawn_line() {
    let (rgb, lines) = cel();
    let plain = upsampled(2.5);
    let off = edge_distance(&plain);
    assert!(off >= 2.0, "the stand-in is off: {off}");
    let a = hard(&rgb, &plain, Some(&lines), W, H, 6.0);
    assert!(a.iter().all(|v| *v == 0.0 || *v == 1.0), "binary");
    let d = edge_distance(&a);
    assert!(d <= 1.0, "hard edge {d} px from the line (plain {off})");
    // From inside too (the mask 2.5 px short).
    let short = upsampled(-2.5);
    let d2 = edge_distance(&hard(&rgb, &short, Some(&lines), W, H, 6.0));
    assert!(d2 <= 1.0, "from inside: {d2}");
    // Far from the edge nothing moves.
    assert_eq!(a[50 * W + 60], 1.0);
    assert_eq!(a[2 * W + 2], 0.0);
}

/// The band is ±width around the edge; nothing outside it changes in the cut.
#[test]
fn the_band_and_the_cut_stay_near_the_edge() {
    let plain = upsampled(0.0);
    let b = band(&plain, W, H, 4.0);
    let (rgb, lines) = cel();
    let a = hard(&rgb, &plain, Some(&lines), W, H, 4.0);
    for i in 0..W * H {
        if !b[i] {
            assert_eq!(a[i], if plain[i] >= 0.5 { 1.0 } else { 0.0 }, "pixel {i} outside the band");
        }
    }
    assert!(b[50 * W + 60 + 30], "the edge pixel is in the band");
    assert!(!b[50 * W + 60], "the centre isn't");
    // Malformed input: thresholded back.
    assert_eq!(hard(&rgb[..10], &plain, None, W, H, 4.0).len(), plain.len());
}

/// The finish keeps a still frame's hard edge; chatter only moves pixels where the neighbours
/// disagree.
#[test]
fn the_finish_blends_with_the_neighbours_only_where_they_differ() {
    let (rgb, lines) = cel();
    let a = hard(&rgb, &upsampled(0.0), Some(&lines), W, H, 6.0);
    let same = finish(&rgb, &a, Some(&a), Some(&a), W, H, 6.0, 100.0, false);
    assert!(same.iter().zip(&a).all(|(x, y)| (x - y).abs() < 1e-6));
    let moved: Vec<f32> = (0..W * H).map(|i| if i % W < W - 3 { a[i + 3] } else { 0.0 }).collect();
    let c = finish(&rgb, &a, Some(&moved), Some(&moved), W, H, 6.0, 100.0, false);
    for i in 0..W * H {
        if moved[i] == a[i] {
            assert!((c[i] - a[i]).abs() < 1e-6);
        }
    }
    assert!(c.iter().zip(&a).any(|(x, y)| (x - y).abs() > 0.1), "chatter moved something");
}

/// Regression (`animation_twos`): a subject that jumps between frames left a faint ghost
/// where it stood in the neighbouring frames (Roto Brush's chatter blends the whole frame). The
/// chatter stays in the ±width band around this frame's edge.
#[test]
fn the_finish_leaves_no_ghost_of_a_moved_subject() {
    let (rgb, lines) = cel();
    let a = hard(&rgb, &upsampled(0.0), Some(&lines), W, H, 6.0);
    // The neighbours: the subject 40 px to the left.
    let gone: Vec<f32> = (0..W * H).map(|i| if i % W + 40 < W { a[i + 40] } else { 0.0 }).collect();
    let c = finish(&rgb, &a, Some(&gone), Some(&gone), W, H, 6.0, 30.0, false);
    let b = band(&a, W, H, 6.0);
    for i in 0..W * H {
        if !b[i] {
            assert!((c[i] - a[i]).abs() < 1e-6, "pixel {i} moved outside the band: {} vs {}", c[i], a[i]);
        }
    }
    assert!(c.iter().zip(&a).any(|(x, y)| (x - y).abs() > 0.01), "the band still follows the neighbours");
}

/// Item 5: the trimap's unknown band is ±width (plus the strokes), the soft alpha goes only
/// there, and Soft Reduce Chatter changes only the band.
#[test]
fn the_soft_alpha_and_its_chatter_stay_in_the_band() {
    let plain = upsampled(0.0);
    let tri = trimap(&plain, None, W, H, Some(4.0));
    let b = band(&plain, W, H, 4.0);
    assert!(tri.iter().zip(&b).all(|(t, b)| (*t == UNKNOWN) == *b));
    assert_eq!(tri[50 * W + 60], 255);
    assert_eq!(tri[0], 0);
    // A stroke far inside widens the unknown area there.
    let mut stroke = vec![0.0f32; W * H];
    stroke[50 * W + 60] = 1.0;
    let t2 = trimap(&plain, Some(&stroke), W, H, None);
    assert_eq!(t2.iter().filter(|v| **v == UNKNOWN).count(), 1, "only the stroke without a band");
    // The soft alpha: fractional values only where unknown.
    let soft: Vec<u8> = (0..W * H).map(|i| (i % 200) as u8 + 20).collect();
    let base: Vec<f32> = plain.iter().map(|a| if *a >= 0.5 { 1.0 } else { 0.0 }).collect();
    let out = with_soft(&base, &soft, &tri);
    for i in 0..W * H {
        if tri[i] != UNKNOWN {
            assert_eq!(out[i], base[i]);
        }
    }
    assert!(out.iter().any(|v| *v > 0.0 && *v < 1.0));
    // Chatter 0 vs 100: only the band differs.
    let nb: Vec<f32> = vec![0.25; W * H];
    let mut a0 = out.clone();
    soft_chatter(&mut a0, &[&nb], &tri, 0.0);
    let mut a100 = out.clone();
    soft_chatter(&mut a100, &[&nb], &tri, 100.0);
    for i in 0..W * H {
        if tri[i] != UNKNOWN {
            assert_eq!(a0[i], a100[i]);
        }
    }
    assert!(a0.iter().zip(&a100).any(|(x, y)| (x - y).abs() > 0.01));
}

/// `band` runs its distance transforms on the edge's box only (a Hard frame's cost
/// scaled with the whole frame); it gives exactly the whole-plane band, for blobs at the border,
/// several blobs, a hole and widths larger than the box's margin.
#[test]
fn the_cropped_band_is_the_whole_plane_band() {
    fn whole(alpha: &[f32], w: usize, h: usize, width: f32) -> Vec<bool> {
        let inside: Vec<bool> = alpha.iter().map(|a| *a >= 0.5).collect();
        let outside: Vec<bool> = inside.iter().map(|v| !v).collect();
        if !inside.iter().any(|v| *v) || !outside.iter().any(|v| *v) {
            return vec![false; alpha.len()];
        }
        let (ti, to) = (matting::distance(&inside, w, h), matting::distance(&outside, w, h));
        let r = width.max(0.5);
        (0..alpha.len()).map(|i| if inside[i] { to[i] <= r } else { ti[i] <= r }).collect()
    }
    let (w, h) = (97, 71);
    let mut seed = 0x1550u64;
    let mut rnd = move || {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (seed >> 33) as f64 / (1u64 << 31) as f64
    };
    for case in 0..12 {
        let blobs: Vec<(f64, f64, f64, bool)> = (0..1 + case % 4).map(|k| (rnd() * w as f64, rnd() * h as f64, 3.0 + rnd() * 25.0, k == 2)).collect();
        let a: Vec<f32> = (0..w * h)
            .map(|i| {
                let (x, y) = ((i % w) as f64, (i / w) as f64);
                let mut v = 0.0;
                for (cx, cy, r, hole) in &blobs {
                    if (x - cx).hypot(y - cy) < *r {
                        v = if *hole { 0.0 } else { 1.0 };
                    }
                }
                v
            })
            .collect();
        for width in [0.5f32, 1.0, 3.5, 6.0, 40.0] {
            assert_eq!(band(&a, w, h, width), whole(&a, w, h, width), "case {case}, width {width}");
        }
    }
    assert!(band(&[1.0; 20], 5, 4, 3.0).iter().all(|v| !v), "no edge, no band");
    assert!(band(&[0.0; 20], 5, 4, 3.0).iter().all(|v| !v));
}

/// Without the motion blur the finish skips Roto Brush's `matte_alpha` (its
/// full-plane copies gave the binary plane back); the result is unchanged.
#[test]
fn the_finish_without_motion_blur_is_roto_brushs_matte() {
    let (rgb, lines) = cel();
    let a = hard(&rgb, &upsampled(0.0), Some(&lines), W, H, 6.0);
    let moved: Vec<f32> = (0..W * H).map(|i| if i % W < W - 3 { a[i + 3] } else { 0.0 }).collect();
    let seg = |p: &[f32]| seg_of(p, W, H);
    let p = MatteParams { rb_chatter: 0.0, motion_blur: false, higher_quality: false, decontaminate: false, smooth: 0.0, ..MatteParams::default() };
    let roto = matte_alpha(&rgb, &seg(&a), Some(&seg(&moved)), Some(&seg(&moved)), &p, 0.0, 1.0);
    assert_eq!(finish(&rgb, &a, Some(&moved), Some(&moved), W, H, 6.0, 0.0, false), roto);
    // With chatter both paths blend the band the same way.
    let with = finish(&rgb, &a, Some(&moved), Some(&moved), W, H, 6.0, 50.0, false);
    assert!(with.iter().zip(&roto).any(|(x, y)| (x - y).abs() > 0.01));
}

//! Global (camera) motion between two frames (FLOW §4.0 item 1; the DIS seed of §4.1 item 3):
//! Shi–Tomasi features on a 2× reduced luma, tracked A → B with pyramidal Lucas–Kanade
//! (`track::klt`), and a RANSAC homography with a fixed seed (`track::fit`); without enough
//! features, a direct robust whole-frame translation. 1290 / 1300 reuse it.

use effectcraft_track::Plane;
use effectcraft_track::fit::{Model, ransac};
use effectcraft_track::klt::{CornerOpts, GrayPyramid, LkOpts, good_features, track};
use effectcraft_track::solve::Homography;
use rayon::prelude::*;

/// Fewer RANSAC inliers than this: no global motion.
pub const MIN_INLIERS: usize = 12;
/// RANSAC's fixed seed (deterministic by construction).
const SEED: u64 = 0x5EED_F10E;
/// Inlier threshold in full-resolution pixels.
const THRESHOLD: f64 = 1.0;
/// The inliers must span at least this share of the frame's width and of its height (and be at
/// least half the tracked features).
pub const SPREAD: f64 = 0.5;
/// The camera's warp must leave at most this share of the no-motion photometric error.
pub const EXPLAIN: f64 = 0.5;
/// Contrast floor of the direct fit (luma per pixel, squared): one 8-bit level.
const ZETA2: f64 = (1.0 / 255.0) * (1.0 / 255.0);

/// Channel 0 of `p`.
fn channel0(p: &Plane) -> Plane {
    let ch = p.ch.max(1);
    Plane { w: p.w, h: p.h, ch: 1, data: p.data.iter().step_by(ch).copied().collect() }
}

/// The integer whole-frame translation from `a` to `b` (full-resolution pixels) by exhaustive
/// search on a copy reduced to at most 64 px wide: the shift with the least mean squared
/// difference over an overlap of at least half the frame (ties: the shorter shift).
pub fn coarse_shift(a: &Plane, b: &Plane) -> [f64; 2] {
    let (mut a, mut b, mut k) = (a.clone(), b.clone(), 1.0f64);
    while a.w > 64 && a.h > 8 {
        (a, b, k) = (a.downsample(), b.downsample(), k * 2.0);
    }
    let (w, h) = (a.w as i64, a.h as i64);
    if w < 4 || h < 4 || (b.w, b.h) != (a.w, a.h) {
        return [0.0; 2];
    }
    let mut best = (f64::INFINITY, 0i64, [0i64; 2]);
    for dy in -h / 3..=h / 3 {
        for dx in -w / 3..=w / 3 {
            let (x0, x1, y0, y1) = (0.max(-dx), w.min(w - dx), 0.max(-dy), h.min(h - dy));
            let n = (x1 - x0) * (y1 - y0);
            if n * 2 < w * h {
                continue;
            }
            let mut s = 0.0f64;
            for y in y0..y1 {
                for x in x0..x1 {
                    let d = (a.data[(y * w + x) as usize] - b.data[((y + dy) * w + x + dx) as usize]) as f64;
                    s += d * d;
                }
            }
            let e = s / n as f64;
            let len = dx * dx + dy * dy;
            if e < best.0 - 1e-12 || ((e - best.0).abs() <= 1e-12 && len < best.1) {
                best = (e, len, [dx, dy]);
            }
        }
    }
    [best.2[0] as f64 * k, best.2[1] as f64 * k]
}

/// Channel 0 of `p` at half resolution (2 × 2 box).
fn half_luma(p: &Plane) -> Plane {
    channel0(p).downsample()
}

/// The homography taking A's pixels to B's (full-resolution continuous coordinates), from the
/// structure images `a` and `b` (channel 0 = luma). From tracked features when there are enough
/// of them, else (a background with gentle gradients but no corners) a direct robust whole-frame
/// translation. Either must pass the credibility checks below. `None` with fewer than
/// [`MIN_INLIERS`] feature inliers and no direct fit, mismatched or tiny inputs, or a degenerate
/// fit.
pub fn global_motion(a: &Plane, b: &Plane) -> Option<Homography> {
    if (a.w, a.h) != (b.w, b.h) || a.w < 32 || a.h < 32 || a.data.len() != a.w * a.h * a.ch || b.data.len() != b.w * b.h * b.ch {
        return None;
    }
    let pa = GrayPyramid::from_plane(half_luma(a), [0.0; 2], 2.0, 5);
    let pb = GrayPyramid::from_plane(half_luma(b), [0.0; 2], 2.0, 5);
    // A whole-frame shift first, so a fast pan starts every track near its answer.
    let shift = coarse_shift(&channel0(a), &channel0(b));
    let h = match feature_motion(a, b, &pa, &pb, shift) {
        Some(h) => h,
        None => {
            // From the coarse shift and from rest; the one that explains the picture better.
            [shift, [0.0; 2]]
                .into_iter()
                .filter_map(|s| direct_translation(&pa, &pb, s))
                .map(Homography::translation)
                .map(|h| (warp_errors(&pa, &pb, &h).0, h))
                .min_by(|x, y| x.0.total_cmp(&y.0))?
                .1
        }
    };
    // It has to explain the picture: warping by it must match clearly better than no motion (a
    // fit through a few features of separately moving cels over a flat background doesn't).
    let (e_cam, e_still) = warp_errors(&pa, &pb, &h);
    if e_cam.is_nan() || e_cam >= EXPLAIN * e_still {
        // A fine texture that moves by an odd number of pixels aliases on the 2 × 2
        // reduced copy (the two frames' boxes are half a reduced pixel out of phase), so a true
        // pan can leave most of its error there: judge it once more at full resolution.
        let (fa, fb) = (GrayPyramid::from_plane(channel0(a), [0.0; 2], 1.0, 1), GrayPyramid::from_plane(channel0(b), [0.0; 2], 1.0, 1));
        let (e_cam, e_still) = warp_errors_at(&fa, &fb, &h, 1.0);
        if e_cam.is_nan() || e_cam >= EXPLAIN * e_still {
            return None;
        }
    }
    Some(h)
}

/// The feature path: KLT tracks (reduced, then refined at full resolution) and RANSAC.
fn feature_motion(a: &Plane, b: &Plane, pa: &GrayPyramid, pb: &GrayPyramid, shift: [f64; 2]) -> Option<Homography> {
    let corners = CornerOpts { max_features: 400, min_distance: 6.0, quality: 0.01, window: 2, border: 6 };
    let pts = good_features(pa, &corners, None);
    if pts.len() < MIN_INLIERS {
        return None;
    }
    let guesses = vec![[shift[0] / 2.0, shift[1] / 2.0]; pts.len()];
    let moved = track(pa, pb, &pts, Some(&guesses), &LkOpts::default());
    let (coarse_src, coarse_dst): (Vec<[f64; 2]>, Vec<[f64; 2]>) =
        pts.iter().zip(&moved).filter_map(|(p, q)| q.map(|q| (pa.to_layer(*p), pb.to_layer(q)))).unzip();
    // Refine the matches at full resolution (sub-pixel accuracy for the seed), starting from the
    // reduced tracks.
    let fa = GrayPyramid::from_plane(channel0(a), [0.0; 2], 1.0, 1);
    let fb = GrayPyramid::from_plane(channel0(b), [0.0; 2], 1.0, 1);
    let guesses: Vec<[f64; 2]> = coarse_src.iter().zip(&coarse_dst).map(|(p, q)| [q[0] - p[0], q[1] - p[1]]).collect();
    let fine = track(&fa, &fb, &coarse_src, Some(&guesses), &LkOpts { radius: 7, ..LkOpts::default() });
    let (src, dst): (Vec<[f64; 2]>, Vec<[f64; 2]>) = coarse_src.iter().zip(&fine).filter_map(|(p, q)| q.map(|q| (*p, q))).unzip();
    let fit = ransac(Model::Homography, &src, &dst, THRESHOLD, 1000, SEED)?;
    // Most camera moves in cels are pans, zooms and rotations: when an affine map explains the
    // matches about as well, take it (the homography's two perspective terms only fit noise, and
    // that noise grows towards the frame corners).
    let fit = match ransac(Model::Affine, &src, &dst, THRESHOLD, 1000, SEED) {
        Some(af) if af.inlier_count() * 100 >= fit.inlier_count() * 97 && af.rms <= fit.rms * 1.15 + 0.02 => af,
        _ => fit,
    };
    if fit.inlier_count() < MIN_INLIERS || !fit.h.0.iter().flatten().all(|v| v.is_finite()) {
        return None;
    }
    // Camera motion moves the whole frame: inliers bunched on one moving cel (a flat background
    // has no features) are that cel's motion, not the camera's.
    let inl: Vec<[f64; 2]> = src.iter().zip(&fit.inliers).filter(|(_, k)| **k).map(|(p, _)| *p).collect();
    let span = |k: usize| {
        let (lo, hi) = inl.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), p| (lo.min(p[k]), hi.max(p[k])));
        hi - lo
    };
    if span(0) < SPREAD * a.w as f64 || span(1) < SPREAD * a.h as f64 || inl.len() * 2 < src.len() {
        return None;
    }
    fit.h.inverse()?;
    Some(fit.h)
}

/// A robust whole-frame translation (full-resolution pixels) by pyramidal Lucas–Kanade on every
/// pixel of the half-resolution luma, from `shift`, with Charbonnier (IRLS) weights so separately
/// moving cels count as outliers. `None` when it doesn't converge to a finite answer.
fn direct_translation(pa: &GrayPyramid, pb: &GrayPyramid, shift: [f64; 2]) -> Option<[f64; 2]> {
    let top = pa.levels.len().min(pb.levels.len()).checked_sub(1)?;
    let k = (1u64 << top.min(30)) as f64;
    // Plane coordinates of the half-resolution pyramid's top level.
    let mut t = [shift[0] / 2.0 / k, shift[1] / 2.0 / k];
    for l in (0..=top).rev() {
        if l < top {
            t = [t[0] * 2.0, t[1] * 2.0];
        }
        let (la, lb) = (&pa.levels[l], &pb.levels[l]);
        let (gx, gy) = (&pa.grads[l].0, &pa.grads[l].1);
        if (la.w, la.h) != (lb.w, lb.h) || la.w < 2 || la.h < 2 {
            continue;
        }
        for _ in 0..12 {
            let rows: Vec<[f64; 5]> = (0..la.h)
                .into_par_iter()
                .map(|y| {
                    let mut s = [0.0f64; 5];
                    let mut o = [0.0f32];
                    for x in 0..la.w {
                        let (qx, qy) = (x as f64 + 0.5 + t[0], y as f64 + 0.5 + t[1]);
                        if !(0.0..lb.w as f64).contains(&qx) || !(0.0..lb.h as f64).contains(&qy) {
                            continue;
                        }
                        lb.sample(qx, qy, &mut o);
                        let i = y * la.w + x;
                        let r = (o[0] - la.data[i]) as f64;
                        let (u, v) = (gx.data[i] as f64, gy.data[i] as f64);
                        // Each pixel counts once whatever its contrast (a gentle sky gradient must
                        // outvote a few strong outlines of moving cels), and robustly: the
                        // residual as a displacement (r / |∇|), Charbonnier with ε 0.1 px.
                        let beta = 1.0 / (u * u + v * v + ZETA2);
                        let wt = beta / (beta * r * r + 0.01).sqrt();
                        s[0] += wt * u * u;
                        s[1] += wt * u * v;
                        s[2] += wt * v * v;
                        s[3] += wt * u * r;
                        s[4] += wt * v * r;
                    }
                    s
                })
                .collect();
            let mut s = [0.0f64; 5];
            for r in &rows {
                for (a, b) in s.iter_mut().zip(r) {
                    *a += b;
                }
            }
            let lam = 1e-6 * (s[0] + s[2]) + 1e-12;
            let (a00, a11) = (s[0] + lam, s[2] + lam);
            let det = a00 * a11 - s[1] * s[1];
            if det <= 0.0 || !det.is_finite() {
                break;
            }
            let d = [(a11 * s[3] - s[1] * s[4]) / det, (a00 * s[4] - s[1] * s[3]) / det];
            if !d[0].is_finite() || !d[1].is_finite() {
                return None;
            }
            t = [t[0] - d[0], t[1] - d[1]];
            if d[0] * d[0] + d[1] * d[1] < 1e-6 {
                break;
            }
        }
    }
    let full = [t[0] * 2.0, t[1] * 2.0];
    (full[0].is_finite() && full[1].is_finite()).then_some(full)
}

/// How well `h` (full-resolution pixels) explains B from A, against no motion: the mean
/// displacement error `min(|A(q) − B(H(q))| / |∇A(q)|, 1 px)` over the half-resolution pixels `q`
/// whose target stays in the frame, for `h` and for the identity. Normalised by the contrast
/// (`|∇|² + ζ²`) so a gentle background gradient counts as much as a cel's outline; flat pixels
/// count 0 for both.
fn warp_errors(pa: &GrayPyramid, pb: &GrayPyramid, h: &Homography) -> (f64, f64) {
    warp_errors_at(pa, pb, h, 2.0)
}

/// [`warp_errors`] on pyramids whose first level has pixels `s` full-resolution
/// pixels wide (2: the half-resolution copy; 1: the frame itself).
fn warp_errors_at(pa: &GrayPyramid, pb: &GrayPyramid, h: &Homography, s: f64) -> (f64, f64) {
    let (Some(a), Some(b), Some((gx, gy))) = (pa.levels.first(), pb.levels.first(), pa.grads.first()) else { return (0.0, 0.0) };
    if (a.w, a.h) != (b.w, b.h) {
        return (0.0, 0.0);
    }
    let (mut ec, mut es, mut n) = (0.0f64, 0.0f64, 0usize);
    let mut o = [0.0f32];
    for y in 0..a.h {
        for x in 0..a.w {
            let q = [(x as f64 + 0.5) * s, (y as f64 + 0.5) * s];
            let t = h.apply(q);
            let (tx, ty) = (t[0] / s, t[1] / s);
            if !(0.0..b.w as f64).contains(&tx) || !(0.0..b.h as f64).contains(&ty) {
                continue;
            }
            let i = y * a.w + x;
            let g = ((gx.data[i] as f64).powi(2) + (gy.data[i] as f64).powi(2) + ZETA2).sqrt();
            b.sample(tx, ty, &mut o);
            ec += ((a.data[i] - o[0]).abs() as f64 / g).min(1.0);
            es += ((a.data[i] - b.data[i]).abs() as f64 / g).min(1.0);
            n += 1;
        }
    }
    let n = n.max(1) as f64;
    (ec / n, es / n)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests_support::{luma_plane, texture};

    /// A textured background under a pan and a zoom about the centre.
    fn pan_zoom() -> Homography {
        let (w, h) = (320.0, 240.0);
        let z = Homography::scale_about(1.03, [w / 2.0, h / 2.0]);
        Homography::compose(&z, &Homography::translation([7.5, -4.25]))
    }

    #[test]
    fn recovers_a_pan_and_zoom() {
        let hm = pan_zoom();
        let Some(inv) = hm.inverse() else { panic!("invertible") };
        let a = luma_plane(320, 240, texture);
        let b = luma_plane(320, 240, |x, y| {
            let p = inv.apply([x, y]);
            texture(p[0], p[1])
        });
        let (pa, pb) = (GrayPyramid::from_plane(half_luma(&a), [0.0; 2], 2.0, 0), GrayPyramid::from_plane(half_luma(&b), [0.0; 2], 2.0, 0));
        let (ec, es) = warp_errors(&pa, &pb, &hm);
        assert!(ec < 0.1 * es, "a true camera move explains the picture: {ec} vs {es}");
        let Some(g) = global_motion(&a, &b) else { panic!("found") };
        for c in [[0.0, 0.0], [320.0, 0.0], [0.0, 240.0], [320.0, 240.0]] {
            let (p, q) = (g.apply(c), hm.apply(c));
            let d = (p[0] - q[0]).hypot(p[1] - q[1]);
            assert!(d < 0.1, "corner {c:?}: {d} px off");
        }
        // Deterministic: the same input twice gives the identical matrix.
        assert_eq!(global_motion(&a, &b), Some(g));
    }

    /// A real perspective change (a tilted plane) keeps the homography, not the affine fallback.
    #[test]
    fn keeps_perspective() {
        let hm = Homography([[1.0, 0.02, 3.0], [0.0, 1.0, 2.0], [2.5e-4, 1e-4, 1.0]]);
        let Some(inv) = hm.inverse() else { panic!("invertible") };
        let a = luma_plane(320, 240, texture);
        let b = luma_plane(320, 240, |x, y| {
            let p = inv.apply([x, y]);
            texture(p[0], p[1])
        });
        let Some(g) = global_motion(&a, &b) else { panic!("found") };
        assert!(g.0[2][0].abs() > 1e-4, "perspective kept: {:?}", g.0);
        for c in [[0.0, 0.0], [320.0, 0.0], [0.0, 240.0], [320.0, 240.0]] {
            let (p, q) = (g.apply(c), hm.apply(c));
            assert!((p[0] - q[0]).hypot(p[1] - q[1]) < 0.3, "corner {c:?}");
        }
    }

    #[test]
    fn a_flat_image_has_no_global_motion() {
        let a = luma_plane(128, 96, |_, _| 0.5);
        assert_eq!(global_motion(&a, &a), None);
        assert_eq!(global_motion(&luma_plane(16, 16, |_, _| 0.5), &luma_plane(16, 16, |_, _| 0.5)), None);
    }
}

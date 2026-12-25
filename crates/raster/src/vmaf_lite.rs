//! VMAF-a weight-free, simplified VMAF-style similarity score (0…100, 100 =
//! the same picture) for Remove Dead Frames' "VMAF-lite" method.
//!
//! Netflix's VMAF fuses elementary metrics with a trained support-vector regressor. This is
//! **not** VMAF and is not calibrated to its scores: it computes the same kind of features on the
//! 224 × 224 luma thumbnails the other dedup methods use and fuses them with fixed weights:
//!
//! - **VIF** (visual information fidelity, pixel domain, after Sheikh & Bovik): at four scales
//!   (each a 2 × 2 box reduction of the last), the share of the reference's local information
//!   (Gaussian-weighted local variance against a visual noise of variance 2 on the 0–255 scale)
//!   that survives in the other frame through a local gain-plus-noise channel. 1 = everything.
//! - **DLM** (detail loss, after VMAF's ADM): at half and quarter size, each frame's detail (the
//!   luma minus its 3 × 3 box mean, less a visibility floor of 1 on the 0–255 scale); the detail
//!   the other frame *restores* is the reference's detail where the signs agree, limited to the
//!   smaller magnitude. DLM = restored ÷ reference detail (half of any detail added counts
//!   against it too). 1 = all detail kept.
//! - **Motion**: the mean absolute difference of the 5 × 5 box-blurred lumas (0–255). VMAF's
//!   motion feature measures the reference against its previous frame; between a frame and its
//!   candidate duplicate that is the change itself, and it penalises the score linearly up to 8.
//!
//! `score = 100 × (0.45 · VIF + 0.45 · DLM + 0.10 · (1 − min(motion / 8, 1)))`. Remove Dead
//! Frames calls a frame a duplicate of the last kept one when the score is at least
//! `100 − sensitivity / 10` (the frame engine's VMAF mapping: the default 35 → 96.5).

use rayon::prelude::*;

/// One plane of luma values on the 0–255 scale.
#[derive(Clone, Debug)]
struct Plane {
    w: usize,
    h: usize,
    v: Vec<f32>,
}

impl Plane {
    fn at(&self, x: isize, y: isize) -> f32 {
        let x = x.clamp(0, self.w as isize - 1) as usize;
        let y = y.clamp(0, self.h as isize - 1) as usize;
        self.v.get(y * self.w + x).copied().unwrap_or(0.0)
    }

    /// Half size (2 × 2 box mean).
    fn half(&self) -> Plane {
        let (w, h) = ((self.w / 2).max(1), (self.h / 2).max(1));
        let v = (0..w * h)
            .into_par_iter()
            .map(|k| {
                let (x, y) = ((k % w * 2) as isize, (k / w * 2) as isize);
                (self.at(x, y) + self.at(x + 1, y) + self.at(x, y + 1) + self.at(x + 1, y + 1)) * 0.25
            })
            .collect();
        Plane { w, h, v }
    }

    /// Separable filter with `taps` (odd length, sums to 1), edges clamped.
    fn filter(&self, taps: &[f32]) -> Plane {
        let r = (taps.len() / 2) as isize;
        let (w, h) = (self.w, self.h);
        let rows: Vec<f32> = (0..w * h)
            .into_par_iter()
            .map(|k| taps.iter().enumerate().map(|(i, t)| t * self.at((k % w) as isize + i as isize - r, (k / w) as isize)).sum())
            .collect();
        let tmp = Plane { w, h, v: rows };
        let v = (0..w * h)
            .into_par_iter()
            .map(|k| taps.iter().enumerate().map(|(i, t)| t * tmp.at((k % w) as isize, (k / w) as isize + i as isize - r)).sum())
            .collect();
        Plane { w, h, v }
    }

    fn mul(&self, o: &Plane) -> Plane {
        Plane { w: self.w, h: self.h, v: self.v.iter().zip(&o.v).map(|(a, b)| a * b).collect() }
    }
}

/// Normalised Gaussian taps of standard deviation `sigma` over `n` (odd) samples.
fn gaussian(n: usize, sigma: f32) -> Vec<f32> {
    let r = (n / 2) as f32;
    let t: Vec<f32> = (0..n).map(|i| (-((i as f32 - r).powi(2)) / (2.0 * sigma * sigma)).exp()).collect();
    let s: f32 = t.iter().sum();
    t.into_iter().map(|x| x / s.max(1e-12)).collect()
}

fn boxf(n: usize) -> Vec<f32> {
    vec![1.0 / n as f32; n]
}

/// The pixel-domain VIF of `dis` against `rf` at one scale (numerator, denominator).
fn vif_scale(rf: &Plane, dis: &Plane, taps: &[f32]) -> (f64, f64) {
    const SIGMA_NSQ: f32 = 2.0;
    const EPS: f32 = 1e-10;
    let (mu1, mu2) = (rf.filter(taps), dis.filter(taps));
    let (e11, e22, e12) = (rf.mul(rf).filter(taps), dis.mul(dis).filter(taps), rf.mul(dis).filter(taps));
    (0..rf.v.len())
        .into_par_iter()
        .map(|i| {
            let (m1, m2) = (mu1.v[i], mu2.v[i]);
            let mut s1 = (e11.v[i] - m1 * m1).max(0.0);
            let s2 = (e22.v[i] - m2 * m2).max(0.0);
            let s12 = e12.v[i] - m1 * m2;
            let mut g = s12 / (s1 + EPS);
            let mut sv = s2 - g * s12;
            if s1 < EPS {
                g = 0.0;
                sv = s2;
                s1 = 0.0;
            }
            if s2 < EPS {
                g = 0.0;
                sv = 0.0;
            }
            if g < 0.0 {
                sv = s2;
                g = 0.0;
            }
            let sv = sv.max(EPS);
            let num = (1.0 + g * g * s1 / (sv + SIGMA_NSQ)).log2() as f64;
            let den = (1.0 + s1 / SIGMA_NSQ).log2() as f64;
            (num, den)
        })
        .reduce(|| (0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1))
}

/// The VIF features: one per scale (4), each 0…1 (1 when the reference has no information).
fn vif(rf: &Plane, dis: &Plane) -> [f32; 4] {
    let mut out = [1.0f32; 4];
    let (mut a, mut b) = (rf.clone(), dis.clone());
    for (k, o) in out.iter_mut().enumerate() {
        if k > 0 {
            a = a.half();
            b = b.half();
        }
        // The window shrinks with the scale like VIF's (17, 9, 5, 3 samples).
        let n = [17usize, 9, 5, 3][k];
        let (num, den) = vif_scale(&a, &b, &gaussian(n, n as f32 / 5.0));
        *o = if den <= 1e-9 { 1.0 } else { (num / den).clamp(0.0, 1.0) as f32 };
    }
    out
}

/// The detail-loss feature (0…1): the mean of [`dlm_scale`] at half and quarter size (as ADM, it
/// looks at detail coarser than single-pixel grain).
fn dlm(rf: &Plane, dis: &Plane) -> f32 {
    let (a1, b1) = (rf.half(), dis.half());
    let (a2, b2) = (a1.half(), b1.half());
    (dlm_scale(&a1, &b1) + dlm_scale(&a2, &b2)) * 0.5
}

/// Detail kept at one scale: detail = the luma minus its 3 × 3 box mean, less a visibility floor
/// of 1 (on 0–255); restored = the reference's detail where the signs agree, at most the other's.
fn dlm_scale(rf: &Plane, dis: &Plane) -> f32 {
    const FLOOR: f32 = 1.0;
    // Keeps nearly flat frames at 1 (no detail to lose).
    const C: f64 = 0.25;
    let (br, bd) = (rf.filter(&boxf(3)), dis.filter(&boxf(3)));
    let (restored, reference, added) = (0..rf.v.len())
        .into_par_iter()
        .map(|i| {
            let (dr, dd) = (rf.v[i] - br.v[i], dis.v[i] - bd.v[i]);
            let (mr, md) = ((dr.abs() - FLOOR).max(0.0), (dd.abs() - FLOOR).max(0.0));
            let kept = if dr * dd > 0.0 { mr.min(md) } else { 0.0 };
            (kept as f64, mr as f64, (md - mr).max(0.0) as f64 * 0.5)
        })
        .reduce(|| (0.0, 0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2));
    let n = rf.v.len() as f64;
    ((restored + C * n) / (reference + added + C * n)).clamp(0.0, 1.0) as f32
}

/// The motion feature: mean absolute difference of the 5 × 5 box-blurred lumas (0–255).
fn motion(rf: &Plane, dis: &Plane) -> f32 {
    let (a, b) = (rf.filter(&boxf(5)), dis.filter(&boxf(5)));
    let s: f64 = a.v.par_iter().zip(&b.v).map(|(x, y)| (x - y).abs() as f64).sum();
    (s / a.v.len().max(1) as f64) as f32
}

/// The features and the fused score of two luma thumbnails.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Score {
    pub vif: [f32; 4],
    pub dlm: f32,
    pub motion: f32,
    /// 0…100.
    pub score: f32,
}

/// VMAF-lite of `dis` against `rf`: two `w × h` luma planes with values 0…1. `None` when the
/// sizes differ or are empty.
pub fn score(rf: &[f32], dis: &[f32], w: usize, h: usize) -> Option<Score> {
    if w == 0 || h == 0 || rf.len() != w * h || dis.len() != w * h {
        return None;
    }
    let p = |v: &[f32]| Plane { w, h, v: v.iter().map(|x| x.clamp(0.0, 1.0) * 255.0).collect() };
    let (a, b) = (p(rf), p(dis));
    let vif = vif(&a, &b);
    let dlm = dlm(&a, &b);
    let motion = motion(&a, &b);
    let vif_mean = vif.iter().sum::<f32>() / 4.0;
    let score = 100.0 * (0.45 * vif_mean + 0.45 * dlm + 0.10 * (1.0 - (motion / 8.0).min(1.0)));
    Some(Score { vif, dlm, motion, score: score.clamp(0.0, 100.0) })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn texture(w: usize, h: usize, dx: f32, noise: f32, seed: u32) -> Vec<f32> {
        (0..w * h)
            .map(|k| {
                let (x, y) = ((k % w) as f32 + dx, (k / w) as f32);
                let v = 0.5 + 0.3 * (x * 0.21).sin() * (y * 0.17).cos() + 0.1 * (x * 0.05 + y * 0.03).sin();
                v + (crate::hash_noise((k % w) as u32, (k / w) as u32, seed) - 0.5) * noise
            })
            .collect()
    }

    #[test]
    fn identical_frames_score_100() {
        let a = texture(64, 48, 0.0, 0.0, 1);
        let s = score(&a, &a, 64, 48).unwrap();
        assert!((s.score - 100.0).abs() < 1e-3, "{s:?}");
        assert!(s.vif.iter().all(|v| (v - 1.0).abs() < 1e-4) && (s.dlm - 1.0).abs() < 1e-6 && s.motion == 0.0);
        // A flat frame against itself too (no information, no detail).
        let f = vec![0.4; 64 * 48];
        assert!((score(&f, &f, 64, 48).unwrap().score - 100.0).abs() < 1e-3);
        assert!(score(&f, &f[1..], 64, 48).is_none());
    }

    #[test]
    fn a_noisy_copy_outranks_a_moved_picture_and_scores_fall_with_the_change() {
        let a = texture(96, 72, 0.0, 0.0, 1);
        let grain = score(&a, &texture(96, 72, 0.0, 0.02, 2), 96, 72).unwrap();
        let small = score(&a, &texture(96, 72, 1.0, 0.0, 1), 96, 72).unwrap();
        let big = score(&a, &texture(96, 72, 6.0, 0.0, 1), 96, 72).unwrap();
        assert!(grain.score > small.score && small.score > big.score, "{grain:?} {small:?} {big:?}");
        // Grain this strong (±1 % at full size) costs a few points; a 6-pixel move most of them.
        assert!(grain.score > 90.0, "{grain:?}");
        assert!(big.score < 50.0, "{big:?}");
    }
}

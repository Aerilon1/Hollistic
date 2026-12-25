//! Forward-backward consistency, confidence and occlusion (FLOW §4.1 item 5).
//!
//! For a pixel `x` of A with forward vector `w = fw(x)`, the backward vector where it lands is
//! `ŵ = bw(x + w)` (bilinear), and the round-trip error is `e = |w + ŵ|`.
//!
//! - **Confidence** `exp(−e² / σ²) · exp(−ρ / σ_p)` with `ρ` the structure image's weighted mean
//!   absolute photometric residual `|B(x + w) − A(x)|` (σ = 1 px, σ_p = 0.05).
//! - **Occlusion** (Sundaram, Brox & Keutzer 2010): `e² > 0.01 (|w|² + |ŵ|²) + 0.5`, or `x + w`
//!   leaves the frame.
//!
//! The same with A and B swapped gives the backward confidence and occlusion.
//!
//! The **occlusion term** ([`OccOpts`]; off by default, so the default flow's masks
//! don't move; Tracking Prep ▸ Lines turns on the strict round trip, [`OccOpts::on`]):
//!
//! - **Motion boundary** (Sundaram's second criterion): a pixel whose flow gradient
//!   `|∇u|² + |∇v|² > 0.01 |w|² + 0.002` (central differences of the 4-neighbours, edges clamped)
//!   and whose round trip fails the looser `e² > s · (0.01 (|w|² + |ŵ|²) + 0.5)` (`s` =
//!   [`OccOpts::boundary_scale`]) is occluded too.
//! - **Photometric gate:** a round-trip occlusion (either rule; not one that leaves the frame) is
//!   kept only where `ρ > `[`OccOpts::rho`]: a pixel whose colour matches where its vector lands
//!   (a crossing cel's matching fill) is not occluded.
//! - **Strict round trip:** the plain rule's threshold times [`OccOpts::round_trip_scale`] (1: the
//!   plain rule). Measured on the retime bench, most of the line-aware flow's false
//!   occlusions are whole regions far from any true one whose round trip fails by only a few
//!   times the threshold (a wrong but locally smooth vector), while true occlusions fail by far
//!   more; the motion-boundary rule (still against the plain threshold) keeps the steep edges.

use effectcraft_track::Plane;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::dis::MAX_CH;
use crate::field::{FlowField, sample};

/// Round-trip error scale (px).
pub const SIGMA: f32 = 1.0;
/// Photometric residual scale (structure-image units).
pub const SIGMA_P: f32 = 0.05;

/// Bumped by any change that moves the occlusion term's masks (part of
/// [`OccOpts::fields`] when on). through `FlowOpts::hash` / `FuseOpts::hash` it also
/// moves the cached Flow Retime frames' keys (`render::ai::flow_opts_key`), not only the flow cache's.
pub const OCC_VERSION: u32 = 1;

/// The occlusion term's flow-gradient rule: `|∇u|² + |∇v|² > GRAD_K |w|² + GRAD_C`.
pub const GRAD_K: f32 = 0.01;
pub const GRAD_C: f32 = 0.002;

/// The occlusion term (see the module docs). Off (both rules off): the plain
/// Sundaram rule, and nothing of it in the flow's key.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct OccOpts {
    /// The motion-boundary rule.
    pub boundary: bool,
    /// The photometric gate.
    pub photometric: bool,
    /// The motion-boundary rule's round-trip threshold as a share of the plain rule's.
    pub boundary_scale: f32,
    /// The round-trip rule's threshold as a multiple of the plain rule's (1: Sundaram's).
    pub round_trip_scale: f32,
    /// The photometric gate's residual (structure-image units): a round-trip occlusion is kept
    /// only above it.
    pub rho: f32,
}

impl Default for OccOpts {
    fn default() -> Self {
        OccOpts { boundary: false, photometric: false, boundary_scale: 0.5, round_trip_scale: 1.0, rho: 0.05 }
    }
}

impl OccOpts {
    /// The measured setting Tracking Prep ▸ Lines turns on (`retime_bench`'s
    /// `occlusion_term_sweep`, tuned further since): the strict
    /// round trip at 20 × the plain threshold. The motion-boundary rule and the photometric gate
    /// both lowered the line-aware flow's occlusion F1 on the bench and stay off.
    pub fn on() -> OccOpts {
        // `Tuning::DEFAULT.occ_scale` (20 ×, re-checked by the sweeps).
        OccOpts { round_trip_scale: crate::Tuning::DEFAULT.occ_scale, ..OccOpts::default() }
    }

    /// Any rule is on (a strict round trip: a scale other than 1).
    pub fn enabled(&self) -> bool {
        self.boundary || self.photometric || self.round_trip_scale != 1.0
    }

    /// The cache-key fields: **none when off** (keys of flows without it didn't move), else every
    /// setting and [`OCC_VERSION`].
    pub fn fields(&self) -> Vec<(&'static str, u64)> {
        if !self.enabled() {
            return vec![];
        }
        vec![
            ("boundary", u64::from(self.boundary)),
            ("photometric", u64::from(self.photometric)),
            ("boundaryScale", self.boundary_scale.to_bits() as u64),
            ("roundTripScale", self.round_trip_scale.to_bits() as u64),
            ("rho", self.rho.to_bits() as u64),
            ("version", u64::from(OCC_VERSION)),
        ]
    }
}

/// `|∇u|² + |∇v|²` of `v` at `(x, y)`: central differences of the 4-neighbours
/// (edges clamped), the same arithmetic as the GPU's `ofl_consist`.
fn grad2(v: &[[f32; 2]], w: usize, h: usize, x: usize, y: usize) -> f32 {
    let (l, r) = (y * w + x.saturating_sub(1), y * w + (x + 1).min(w - 1));
    let (u, d) = (y.saturating_sub(1) * w + x, (y + 1).min(h - 1) * w + x);
    let ux = 0.5 * (v[r][0] - v[l][0]);
    let vx = 0.5 * (v[r][1] - v[l][1]);
    let uy = 0.5 * (v[d][0] - v[u][0]);
    let vy = 0.5 * (v[d][1] - v[u][1]);
    ux * ux + uy * uy + (vx * vx + vy * vy)
}

/// Confidence and occlusion of `there` (vectors from `from`'s pixels into `to`) against `back`
/// (vectors from `to`'s pixels back).
#[allow(clippy::too_many_arguments)] // `occ`
fn one_way(there: &[[f32; 2]], back: &[[f32; 2]], from: &Plane, to: &Plane, weights: &[f32], w: usize, h: usize, occ: &OccOpts) -> (Vec<f32>, Vec<bool>) {
    let ch = from.ch.min(MAX_CH);
    let wsum: f32 = weights.iter().take(ch).map(|v| v.max(0.0)).sum();
    (0..w * h)
        .into_par_iter()
        .map(|i| {
            let (x, y) = ((i % w) as f64 + 0.5, (i / w) as f64 + 0.5);
            let v = there[i];
            let (qx, qy) = (x + v[0] as f64, y + v[1] as f64);
            let back_v = sample(back, w, h, qx, qy);
            let e2 = (v[0] + back_v[0]).powi(2) + (v[1] + back_v[1]).powi(2);
            let mut buf = [0.0f32; MAX_CH];
            to.sample(qx, qy, &mut buf[..ch]);
            let mut rho = 0.0f32;
            for c in 0..ch {
                rho += weights.get(c).copied().unwrap_or(0.0).max(0.0) * (buf[c] - from.data[i * from.ch + c]).abs();
            }
            let rho = if wsum > 0.0 { rho / wsum } else { 0.0 };
            let conf = (-e2 / (SIGMA * SIGMA)).exp() * (-rho / SIGMA_P).exp();
            let outside = !(0.0..w as f64).contains(&qx) || !(0.0..h as f64).contains(&qy);
            let sq = |a: [f32; 2]| a[0] * a[0] + a[1] * a[1];
            let limit = 0.01 * (sq(v) + sq(back_v)) + 0.5;
            let mut round_trip = e2 > occ.round_trip_scale * limit;
            // The occlusion term (off: the plain rule above).
            if occ.boundary && !round_trip && e2 > occ.boundary_scale * limit {
                round_trip = grad2(there, w, h, i % w, i / w) > GRAD_K * sq(v) + GRAD_C;
            }
            if occ.photometric && round_trip {
                round_trip = rho > occ.rho;
            }
            let occ = outside || round_trip;
            (if conf.is_finite() { conf } else { 0.0 }, occ)
        })
        .unzip()
}

/// Fill `f`'s confidence and occlusion masks from its two directions and the structure images
/// `a`, `b` (the field's grid). A malformed input leaves `f` unchanged.
pub fn consistency(a: &Plane, b: &Plane, weights: &[f32], f: &mut FlowField) {
    consistency_with(a, b, weights, f, &OccOpts::default());
}

/// [`consistency`] with the occlusion term `occ`.
pub fn consistency_with(a: &Plane, b: &Plane, weights: &[f32], f: &mut FlowField, occ: &OccOpts) {
    let (w, h) = (f.w, f.h);
    let n = w * h;
    if (a.w, a.h) != (w, h) || (b.w, b.h) != (w, h) || a.ch != b.ch || a.ch == 0 || f.fw.len() != n || f.bw.len() != n || a.data.len() != n * a.ch {
        return;
    }
    let (cf, of) = one_way(&f.fw, &f.bw, a, b, weights, w, h, occ);
    let (cb, ob) = one_way(&f.bw, &f.fw, b, a, weights, w, h, occ);
    (f.conf, f.occ_fw, f.conf_bw, f.occ_bw) = (cf, of, cb, ob);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests_support::{luma_plane, texture};

    fn translated(d: [f32; 2]) -> (Plane, Plane, FlowField) {
        let (w, h) = (96, 64);
        let a = luma_plane(w, h, texture);
        let b = luma_plane(w, h, |x, y| texture(x - d[0] as f64, y - d[1] as f64));
        let mut f = FlowField::zero(w, h);
        f.fw = vec![d; w * h];
        f.bw = vec![[-d[0], -d[1]]; w * h];
        (a, b, f)
    }

    #[test]
    fn a_uniform_translation_is_confident() {
        let (a, b, mut f) = translated([3.0, -2.0]);
        consistency(&a, &b, &[1.0], &mut f);
        let (w, h) = (f.w, f.h);
        for y in 4..h - 4 {
            for x in 4..w - 4 {
                let i = y * w + x;
                assert!(f.conf[i] > 0.9 && f.conf_bw[i] > 0.9, "({x}, {y}): {} {}", f.conf[i], f.conf_bw[i]);
                assert!(!f.occ_fw[i] && !f.occ_bw[i]);
            }
        }
        // Pixels whose target leaves the frame are occluded.
        assert!(f.occ_fw[w - 1] && f.occ_bw[(h - 1) * w]);
    }

    /// A flat dark cel (x 40-72) slides 6 px right over a still textured background:
    /// A's background at x 72-78 is covered in B. The fields are an estimate's: right away from
    /// the cel's edges, smoothed across them (6 px ramps), so the round trip fails partly on the
    /// covered band and partly on the cel's own (matching) fill.
    fn crossing() -> (Plane, Plane, FlowField) {
        let (w, h) = (128usize, 48usize);
        let cel = |x: f64, d: f64| (40.0 + d..72.0 + d).contains(&x);
        let a = luma_plane(w, h, |x, y| if cel(x, 0.0) { 0.02 } else { texture(x, y) });
        let b = luma_plane(w, h, |x, y| if cel(x, 6.0) { 0.02 } else { texture(x, y) });
        // 1 on [lo, hi), ramping over 6 px on both sides.
        let ramp = |x: f32, lo: f32, hi: f32| ((x - lo + 3.0) / 6.0).clamp(0.0, 1.0).min(((hi - x + 3.0) / 6.0).clamp(0.0, 1.0));
        let mut f = FlowField::zero(w, h);
        for i in 0..w * h {
            let x = (i % w) as f32 + 0.5;
            f.fw[i] = [6.0 * ramp(x, 40.0, 72.0), 0.0];
            f.bw[i] = [-6.0 * ramp(x, 46.0, 78.0), 0.0];
        }
        (a, b, f)
    }

    /// Forward occlusions of `f` inside x `[lo, hi)` (rows clear of the frame's edge), and the
    /// whole mask's count.
    fn occluded(f: &FlowField, lo: usize, hi: usize) -> (usize, usize) {
        let band = (4..f.h - 4).flat_map(|y| (lo..hi).map(move |x| (x, y))).filter(|(x, y)| f.occ_fw[y * f.w + x]).count();
        (band, f.occ_fw.iter().filter(|o| **o).count())
    }

    /// The motion-boundary rule: the cel's front edge as a smoothed estimate sees it
    /// (6 → 0 px over 12 px, both directions), where the round trip almost closes on the covered
    /// band. The plain rule misses part of the steep edge; the boundary rule marks it, and nothing
    /// on the flat motion away from it.
    #[test]
    fn the_boundary_rule_marks_the_covered_band() {
        let (a, b, mut plain) = crossing();
        let w = plain.w;
        for i in 0..w * plain.h {
            let x = (i % w) as f32 + 0.5;
            plain.fw[i] = [((84.0 - x) / 2.0).clamp(0.0, 6.0), 0.0];
            plain.bw[i] = [-((90.0 - x) / 2.0).clamp(0.0, 6.0), 0.0];
        }
        let mut bound = plain.clone();
        consistency(&a, &b, &[1.0], &mut plain);
        consistency_with(&a, &b, &[1.0], &mut bound, &OccOpts { boundary: true, boundary_scale: 0.25, ..OccOpts::default() });
        let (p, _) = occluded(&plain, 72, 84);
        let (q, _) = occluded(&bound, 72, 84);
        let (far, _) = occluded(&bound, 4, 66);
        eprintln!("steep edge: plain {p}, boundary {q}");
        assert!(q > p, "plain {p}, boundary {q}");
        assert!(bound.occ_fw.iter().zip(&plain.occ_fw).all(|(q, p)| *q || !*p), "the rule only adds");
        assert_eq!(far, 0, "nothing on the flat motion");
    }

    /// The photometric gate clears the plain rule's occlusions on the cel's own
    /// fill (it lands on the same colour) and keeps the covered band.
    #[test]
    fn the_photometric_gate_clears_a_matching_fill() {
        let (a, b, mut plain) = crossing();
        let mut gated = plain.clone();
        consistency(&a, &b, &[1.0], &mut plain);
        consistency_with(&a, &b, &[1.0], &mut gated, &OccOpts { photometric: true, ..OccOpts::default() });
        // The fill whose vectors land on the cel in B (the back edge's land on the background).
        let (fill_p, _) = occluded(&plain, 48, 72);
        let (fill_g, _) = occluded(&gated, 48, 72);
        let (band_p, _) = occluded(&plain, 72, 78);
        let (band_g, _) = occluded(&gated, 72, 78);
        eprintln!("cel fill: plain {fill_p}, gated {fill_g}; covered band: plain {band_p}, gated {band_g}");
        assert!(fill_p > 0 && fill_g * 10 <= fill_p, "fill: plain {fill_p}, gated {fill_g}");
        assert!(band_g * 10 >= band_p * 9, "band: plain {band_p}, gated {band_g}");
        assert!(gated.occ_fw.iter().zip(&plain.occ_fw).all(|(g, p)| *p || !*g), "the gate only clears");
        // Confidence doesn't change.
        assert_eq!(gated.conf, plain.conf);
    }

    /// The strict round trip (Tracking Prep ▸ Lines' setting) keeps most of the
    /// covered band (round-trip errors up to 6 px over a still background) and clears the smoothed
    /// edges' few pixel errors on the cel.
    #[test]
    fn the_strict_round_trip_keeps_the_covered_band() {
        let (a, b, mut plain) = crossing();
        let mut strict = plain.clone();
        consistency(&a, &b, &[1.0], &mut plain);
        consistency_with(&a, &b, &[1.0], &mut strict, &OccOpts::on());
        let (band_p, total_p) = occluded(&plain, 72, 78);
        let (band_s, total_s) = occluded(&strict, 72, 78);
        let (cel_p, _) = occluded(&plain, 36, 72);
        let (cel_s, _) = occluded(&strict, 36, 72);
        eprintln!("covered band: plain {band_p}, strict {band_s}; cel: plain {cel_p}, strict {cel_s}; total {total_p} → {total_s}");
        // The band's far side (vectors ramped to its true 0) keeps a round trip of 4-6 px.
        assert!(band_s * 3 >= band_p * 2, "the covered band stays: plain {band_p}, strict {band_s}");
        assert!(cel_p > 0 && cel_s * 2 <= cel_p, "cel: plain {cel_p}, strict {cel_s}");
        assert!(strict.occ_fw.iter().zip(&plain.occ_fw).all(|(s, p)| *p || !*s), "a stricter threshold only clears");
    }

    /// With the term on, the round-trip tests above still hold (the wrong square's
    /// occlusion without the photometric gate: its random vectors may land on a matching colour).
    #[test]
    fn the_term_keeps_the_translation_tests() {
        let all = OccOpts { boundary: true, photometric: true, ..OccOpts::default() };
        let (a, b, mut f) = translated([3.0, -2.0]);
        consistency_with(&a, &b, &[1.0], &mut f, &all);
        assert!((4..f.h - 4).all(|y| (4..f.w - 4).all(|x| !f.occ_fw[y * f.w + x] && f.conf[y * f.w + x] > 0.9)));
        for occ in [OccOpts::on(), OccOpts { boundary: true, ..OccOpts::on() }] {
            let (a, b, mut f) = translated([3.0, -2.0]);
            consistency_with(&a, &b, &[1.0], &mut f, &occ);
            let w = f.w;
            assert!((4..f.h - 4).all(|y| (4..w - 4).all(|x| !f.occ_fw[y * w + x] && f.conf[y * w + x] > 0.9)));
            assert!(f.occ_fw[w - 1]);
            // `a_wrong_square_has_low_confidence`: a 10 px round-trip error stays an occlusion.
            let (a, b, mut f) = translated([3.0, -2.0]);
            let mut s = 99u64;
            for y in 20..40 {
                for x in 30..50 {
                    s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    let ang = (s >> 40) as f32 / (1u64 << 24) as f32 * std::f32::consts::TAU;
                    f.fw[y * w + x] = [3.0 + 10.0 * ang.cos(), -2.0 + 10.0 * ang.sin()];
                }
            }
            consistency_with(&a, &b, &[1.0], &mut f, &occ);
            assert!((20..40).all(|y| (30..50).all(|x| f.occ_fw[y * w + x] && f.conf[y * w + x] < 0.2)), "{occ:?}");
        }
    }

    #[test]
    fn a_wrong_square_has_low_confidence() {
        let (a, b, mut f) = translated([3.0, -2.0]);
        let w = f.w;
        let mut s = 99u64;
        for y in 20..40 {
            for x in 30..50 {
                s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let ang = (s >> 40) as f32 / (1u64 << 24) as f32 * std::f32::consts::TAU;
                f.fw[y * w + x] = [3.0 + 10.0 * ang.cos(), -2.0 + 10.0 * ang.sin()];
            }
        }
        consistency(&a, &b, &[1.0], &mut f);
        for y in 20..40 {
            for x in 30..50 {
                assert!(f.conf[y * w + x] < 0.2, "({x}, {y}) {}", f.conf[y * w + x]);
                assert!(f.occ_fw[y * w + x], "a 10 px round-trip error is an occlusion");
            }
        }
    }
}

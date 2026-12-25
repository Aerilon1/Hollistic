//! Camera Lens Blur ▸ Gamma: the blur in a gamma-raised space.
//!
//! Each pixel's colour is raised to the power Gamma before the iris average and the average is
//! taken back to the Gamma-th root: `out = mean(in^g)^(1/g)` over the iris (per channel, on the
//! straight colour, the alpha averaged as before). At 1 it is the plain blur; above 1 bright
//! pixels outweigh dark ones, so highlights spread into solid, flat bokeh shapes the size of
//! the iris and dark detail is swallowed (at 10 the average is close to the iris' maximum); below
//! 1 dark pixels win. This is what a lens blur plug-in's Gamma control does (measured: a 4 px
//! white dot on a 0.15 grey ground under a 26.5 px hexagonal iris gives 0.627 at Gamma 10 and
//! 0.235 at Gamma 3, as `mean(in^g)^(1/g)` predicts, 0.623 and 0.229).
//!
//! The iris sums come from per-row prefix sums. Raised to 10, a dark pixel's value (0.05^10 ≈
//! 1e-13) is far below the rounding of a prefix that has passed a bright pixel (≈ 4e-13 at f64
//! for a 4K row), so a prefix difference alone would lift dark areas next to bright ones; the
//! CPU keeps each prefix's rounding error ([`compensation`], the error terms of a two-sum
//! chain) and adds the difference of those back, which makes a span sum exact to f64 rounding of
//! the span's own value. The GPU path sums the spans from a per-row tree of partial sums
//! (`gen_row_tree`), which only adds.

use effectcraft_keyframe::Value;
use effectcraft_raster::Px;

use crate::Params;
use crate::util::{premul, unpremul};

/// The parameter id.
pub const PARAM: &str = "gamma";
/// The range Gamma is clamped to.
pub const MIN: f64 = 0.1;
pub const MAX: f64 = 10.0;
/// The largest raised value (a colour above about 2500 at Gamma 10 is capped): f32's range is
/// 3.4e38, and an infinite raised value made a row's prefix sums infinite and the irises after it
/// NaN. The GPU's tree sums up to 16384 of them in f32 without overflowing.
pub const MAX_RAISED: f32 = 1.0e34;

/// Gamma from `params`: 1 when the parameter is missing (projects before it) or not a finite
/// positive number, else clamped to [`MIN`]..[`MAX`].
pub fn gamma(params: &Params) -> f32 {
    match params.values.get(PARAM).map(Value::as_f64) {
        Some(g) if g.is_finite() && g > 0.0 => g.clamp(MIN, MAX) as f32,
        _ => 1.0,
    }
}

/// Whether Gamma changes anything (`g` from [`gamma`]).
pub fn active(g: f32) -> bool {
    (g - 1.0).abs() > 1e-6
}

/// Premultiplied pixel `p` with its straight colour raised to `g` (negatives as 0, at most
/// [`MAX_RAISED`]).
pub fn raise(p: Px, g: f32) -> Px {
    let (c, a) = unpremul(p);
    premul(c.map(|v| v.max(0.0).powf(g).min(MAX_RAISED)), a)
}

/// The inverse of [`raise`]: the straight colour's `g`-th root.
pub fn lower(p: Px, g: f32) -> Px {
    let (c, a) = unpremul(p);
    let inv = 1.0 / g;
    premul(c.map(|v| v.max(0.0).powf(inv)), a)
}

/// The rounding errors of the prefix sums of `row` as the plain `f64` accumulation computes
/// them (`hi[x + 1] = fl(hi[x] + row[x])`, `hi[0] = 0`): `lo[x]` with `hi[x] + lo[x]` the exact
/// sum of `row[..x]` (to `f64` rounding of `lo` itself). Two-sum error terms, accumulated.
pub fn compensation(row: &[Px]) -> Vec<[f64; 4]> {
    let mut lo = Vec::with_capacity(row.len() + 1);
    let mut hi = [0.0f64; 4];
    let mut err = [0.0f64; 4];
    lo.push(err);
    for px in row {
        for c in 0..4 {
            let v = f64::from(px[c]);
            let s = hi[c] + v;
            let bb = s - hi[c];
            err[c] += (hi[c] - (s - bb)) + (v - bb);
            hi[c] = s;
        }
        lo.push(err);
    }
    lo
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raise_and_lower_round_trip_on_straight_colour() {
        let p = [0.3, 0.12, 0.0, 0.6];
        let q = lower(raise(p, 10.0), 10.0);
        for c in 0..4 {
            assert!((p[c] - q[c]).abs() < 1e-5, "{p:?} {q:?}");
        }
    }

    #[test]
    fn compensated_prefix_difference_keeps_tiny_values_after_big_ones() {
        // A bright pixel, then dark ones raised to 10: the plain prefix difference loses them.
        let mut row = vec![[1.0f32, 1.0, 1.0, 1.0]; 3000];
        row.extend(std::iter::repeat_n([1e-13f32, 1e-13, 1e-13, 1.0], 200));
        let mut hi = vec![[0.0f64; 4]];
        let mut acc = [0.0f64; 4];
        for px in &row {
            for c in 0..4 {
                acc[c] += f64::from(px[c]);
            }
            hi.push(acc);
        }
        let lo = compensation(&row);
        let (a, b) = (3050, 3150);
        let exact = 100.0 * f64::from(1e-13f32);
        let sum = (hi[b][0] - hi[a][0]) + (lo[b][0] - lo[a][0]);
        assert!((sum - exact).abs() < exact * 1e-6, "{sum} vs {exact}");
    }

    #[test]
    fn missing_or_bad_gamma_is_one() {
        assert_eq!(gamma(&Params::default()), 1.0);
        let mut p = Params::default();
        p.values.insert(PARAM.into(), Value::Scalar(f64::NAN));
        assert_eq!(gamma(&p), 1.0);
        p.values.insert(PARAM.into(), Value::Scalar(1000.0));
        assert_eq!(gamma(&p), 10.0);
    }
}

//! Illum — Zero-halo pairwise illumination normalization for optical flow estimation.
//!
//! Real animation and live-action footage frequently has exposure ramps, shadow lifts, flickering
//! glows, or moving lighting gradients between adjacent drawings (e.g. `R1` and `H Base` in the
//! user's project). Standard DIS, variational refinement (`delta * I_z`), and consistency
//! (`exp(-rho / sigma_p)`) assume brightness constancy; under a global or spatially varying
//! brightness shift, patches slide along intensity gradients and produce watery warp tears.
//!
//! [`normalize_pair_masked`] normalizes **only channel 0 (luma)** of the structure planes
//! `(sa, sb)` before global motion, DIS, refinement, and consistency (never touching the output
//! frames' colors), in two bit-symmetric stages with zero Gaussian halos:
//!
//! 1. **Symmetric weighted quadratic fit on 4×4 unclipped tile medians:** Each tile of a `4 × 4`
//!    grid computes the bit-antisymmetric median of `sb - sa` over mutually opaque, unclipped,
//!    non-crushed pixels (`0.004 < max(va, vb)` and `va, vb < 0.96`). Fitting a 6-term quadratic
//!    surface `c0 + cx·u + cy·v + cxx·u² + cxy·u·v + cyy·v²` over `{u, v} ∈ [-0.5, +0.5]`
//!    captures both global linear ramps and radial vignette flickers (`H`) or uneven sunlight blooms
//!    (`R1`) without fitting oscillating textures or creating halos around cel edges. Running this
//!    BEFORE CDF matching keeps spatial gradients from warping global contrast.
//! 2. **Symmetric midpoint CDF matching:** When the 1-Wasserstein distance between `sa` and `sb`
//!    opaque-region luma histograms exceeds [`CDF_THRESHOLD`], both frames are tone-mapped via
//!    smooth, slope-bounded monotone LUTs (two interior smoothing passes + slope clamp) to their
//!    shared midpoint CDF `0.5 * (cdf_a + cdf_b)`. Constant-lighting pairs skip both stages untouched.

use effectcraft_raster::Image;
use effectcraft_track::Plane;
use rayon::prelude::*;

/// Histogram bins for midpoint CDF tone-curve matching.
const BINS: usize = 256;
/// Minimum 1-Wasserstein CDF distance (in `[0, 1]` luma units, ~3 gray levels) before applying
/// tone matching.
const CDF_THRESHOLD: f32 = 0.012;
/// Coarse tile grid columns for global spatial illumination plane fitting.
const TILE_X: usize = 4;
/// Coarse tile grid rows for global spatial illumination plane fitting.
const TILE_Y: usize = 4;
/// Minimum image side (px) for spatial illumination plane fitting.
const MIN_TILE_SIDE: usize = 24;
/// Signed difference histogram bins `[-1.0 .. +1.0]` centered at index `256`.
const BIAS_BINS: usize = 513;
/// Minimum valid pixel count in a tile to contribute to the spatial illumination fit.
const MIN_TILE_VALID: u64 = 32;
/// Minimum number of valid tiles across the 4×4 grid to accept a spatial illumination fit.
const MIN_VALID_TILES: usize = 8;
/// Mutually crushed blacks (`<= CRUSH_LO` in both) and clipped highlights (`>= CLIP_HI` in either)
/// are excluded from tile median bias so clipped blooms do not skew spatial fits.
const CRUSH_LO: f32 = 0.004;
const CLIP_HI: f32 = 0.96;
/// Pre-CDF spatial gate: removes strong linear/spatial ramps before CDF matching without firing
/// on pure global gain+offset shifts.
const PRE_SPATIAL_RMS_MIN: f32 = 0.015;
const PRE_R2_MIN: f32 = 0.70;
/// Post-CDF spatial gate: removes subtle residual radial vignettes / blooms after global contrast
/// matching has cancelled global gain+offset shifts.
const POST_SPATIAL_RMS_MIN: f32 = 0.0022;
const POST_R2_MIN: f32 = 0.72;
/// Maximum spatial plane adjustment magnitude per pixel.
const MAX_PLANE_BIAS: f32 = 0.35;

fn clamp01(v: f32) -> f32 {
    if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 }
}

fn sanitize_ch0(p: &mut Plane) {
    let ch = p.ch.max(1);
    p.data.par_chunks_exact_mut(ch).for_each(|px| {
        if !px[0].is_finite() {
            px[0] = 0.0;
        }
    });
}

#[inline]
fn pair_opaque(imgs: Option<(&Image, &Image)>, idx: usize) -> bool {
    match imgs {
        Some((ia, ib)) => ia.data.get(idx).is_some_and(|p| p[3] > 0.5) && ib.data.get(idx).is_some_and(|p| p[3] > 0.5),
        None => true,
    }
}

/// Cumulative histogram edges `[0..=BINS]` in `[0.0, 1.0]` for channel 0 of `p`.
fn cdf_edges(p: &Plane, imgs: Option<(&Image, &Image)>) -> [f32; BINS + 1] {
    let mut counts = [0u64; BINS];
    let n = p.w.saturating_mul(p.h);
    let ch = p.ch.max(1);
    let mut total = 0u64;
    for i in 0..n {
        if !pair_opaque(imgs, i) {
            continue;
        }
        let Some(&v) = p.data.get(i * ch) else { break };
        if v.is_finite() {
            let b = ((v.clamp(0.0, 1.0) * (BINS - 1) as f32).round() as usize).min(BINS - 1);
            counts[b] += 1;
            total += 1;
        }
    }
    let mut edges = [0.0f32; BINS + 1];
    if total == 0 {
        for (k, e) in edges.iter_mut().enumerate() {
            *e = k as f32 / BINS as f32;
        }
        return edges;
    }
    let inv = 1.0 / total as f64;
    let mut acc = 0u64;
    for k in 0..BINS {
        acc += counts[k];
        edges[k + 1] = (acc as f64 * inv) as f32;
    }
    edges[BINS] = 1.0;
    edges
}

/// Invert a monotone CDF edge table `edges[0..=BINS]` at quantile `q` in `[0, 1]`.
fn invert_cdf(edges: &[f32; BINS + 1], q: f32) -> f32 {
    let q = clamp01(q);
    // Find the first bin `lo` whose upper edge reaches `q`, and detect any flat plateau starting
    // at `edges[lo + 1]`. Returning the plateau center prevents `q = 1.0` or exact plateau hits
    // from jumping discontinuously to the far end of the plateau.
    let mut lo = 0usize;
    while lo + 1 < BINS && edges[lo + 1] < q {
        lo += 1;
    }
    let mut hi = lo;
    while hi + 1 < BINS && (edges[hi + 2] - edges[lo + 1]).abs() <= 1e-7 {
        hi += 1;
    }
    let bin_pos = if (edges[lo + 1] - edges[lo]).abs() <= 1e-7 || (hi > lo && (q - edges[lo + 1]).abs() <= 1e-7) {
        0.5 * (lo as f32 + (hi + 1) as f32)
    } else {
        let t = ((q - edges[lo]) / (edges[lo + 1] - edges[lo])).clamp(0.0, 1.0);
        lo as f32 + t
    };
    ((bin_pos - 0.5) / (BINS - 1) as f32).clamp(0.0, 1.0)
}

/// Minimum and maximum local contrast slope allowed in the CDF tone LUT so histogram matching
/// cannot crush features or amplify dark/midtone noise into "crustiness".
const MIN_LUT_SLOPE: f32 = 0.5;
const MAX_LUT_SLOPE: f32 = 2.0;

/// Build a smooth, slope-bounded monotone 256-entry LUT mapping values from `src_edges` to
/// `mid_edges`, blended by `strength` in `[0, 1]`.
fn build_lut(src_edges: &[f32; BINS + 1], mid_edges: &[f32; BINS + 1], strength: f32) -> [f32; BINS] {
    let strength = strength.clamp(0.0, 1.0);
    let mut lut = [0.0f32; BINS];
    let inv_n = 1.0 / (BINS - 1) as f32;
    for (k, entry) in lut.iter_mut().enumerate() {
        let q = 0.5 * (src_edges[k] + src_edges[k + 1]);
        let mapped = invert_cdf(mid_edges, q);
        let id = k as f32 * inv_n;
        *entry = id + strength * (mapped - id);
    }
    for _ in 0..2 {
        let prev = lut;
        for k in 1..BINS - 1 {
            lut[k] = 0.25 * prev[k - 1] + 0.5 * prev[k] + 0.25 * prev[k + 1];
        }
    }
    // Enforce bounded contrast slope centered around the midtone anchor so noise cannot amplify.
    let min_step = MIN_LUT_SLOPE * inv_n;
    let max_step = MAX_LUT_SLOPE * inv_n;
    let mid_idx = BINS / 2;
    lut[mid_idx] = lut[mid_idx].clamp(0.0, 1.0);
    for k in (mid_idx + 1)..BINS {
        let lo = (lut[k - 1] + min_step).min(1.0);
        let hi = (lut[k - 1] + max_step).min(1.0);
        lut[k] = lut[k].clamp(lo, hi);
    }
    for k in (0..mid_idx).rev() {
        let hi = (lut[k + 1] - min_step).max(0.0);
        let lo = (lut[k + 1] - max_step).max(0.0);
        lut[k] = lut[k].clamp(lo, hi);
    }
    lut
}

fn eval_lut(lut: &[f32; BINS], v: f32) -> f32 {
    if !v.is_finite() {
        return 0.0;
    }
    if v < 0.0 {
        return lut[0] + v;
    }
    if v > 1.0 {
        return lut[BINS - 1] + (v - 1.0);
    }
    let x = v * (BINS - 1) as f32;
    let i0 = (x.floor() as usize).min(BINS - 1);
    let i1 = (i0 + 1).min(BINS - 1);
    let t = x - i0 as f32;
    lut[i0] + (lut[i1] - lut[i0]) * t
}

/// Antisymmetric median of `sb - sa` and valid-pixel share weight inside tile `[x0..x1, y0..y1]`.
/// Excludes mutually crushed blacks and clipped highlights symmetrically in `(va, vb)`.
fn tile_median_bias(sa: &Plane, sb: &Plane, imgs: Option<(&Image, &Image)>, x0: usize, x1: usize, y0: usize, y1: usize) -> (f32, f32) {
    let mut counts = [0u64; BIAS_BINS];
    let mut valid = 0u64;
    let mut opaque = 0u64;
    let (w, cha, chb) = (sa.w, sa.ch.max(1), sb.ch.max(1));
    for y in y0..y1 {
        for x in x0..x1 {
            let idx = y * w + x;
            if !pair_opaque(imgs, idx) {
                continue;
            }
            let (Some(&va), Some(&vb)) = (sa.data.get(idx * cha), sb.data.get(idx * chb)) else { continue };
            if !va.is_finite() || !vb.is_finite() {
                continue;
            }
            opaque += 1;
            let ca = va.clamp(0.0, 1.0);
            let cb = vb.clamp(0.0, 1.0);
            if (ca <= CRUSH_LO && cb <= CRUSH_LO) || ca >= CLIP_HI || cb >= CLIP_HI {
                continue;
            }
            let d = cb - ca;
            let mag = (d.abs().min(1.0) * 256.0).round() as usize;
            let bin = if d >= 0.0 { (256 + mag).min(BIAS_BINS - 1) } else { 256usize.saturating_sub(mag) };
            counts[bin] += 1;
            valid += 1;
        }
    }
    if valid < MIN_TILE_VALID || opaque == 0 {
        return (0.0, 0.0);
    }
    let t0 = valid.div_ceil(2);
    let t1 = valid / 2 + 1;
    let (mut acc, mut lo, mut hi) = (0u64, None, None);
    for (bin, &c) in counts.iter().enumerate() {
        acc += c;
        if lo.is_none() && acc >= t0 {
            lo = Some(bin);
        }
        if hi.is_none() && acc >= t1 {
            hi = Some(bin);
            break;
        }
    }
    let lo = lo.unwrap_or(256) as f32;
    let hi = hi.unwrap_or(256) as f32;
    let bias = (((lo + hi) * 0.5 - 256.0) / 256.0).clamp(-MAX_PLANE_BIAS, MAX_PLANE_BIAS);
    (bias, valid as f32 / opaque as f32)
}

/// Deterministic 6×6 weighted least squares solver `(X^T W X + 1e-9 I) c = X^T W y` via
/// Gaussian elimination with partial pivoting.
fn solve_quad_wls(basis: &[[f64; 6]], medians: &[f64], weights: &[f64]) -> Option<[f64; 6]> {
    let mut a = [[0.0f64; 7]; 6];
    for ((row, &m), &wt) in basis.iter().zip(medians).zip(weights) {
        if wt <= 0.0 {
            continue;
        }
        for r in 0..6 {
            for c in 0..6 {
                a[r][c] += wt * row[r] * row[c];
            }
            a[r][6] += wt * row[r] * m;
        }
    }
    for (r, row) in a.iter_mut().enumerate() {
        row[r] += 1e-9;
    }
    for col in 0..6 {
        let mut piv = col;
        let mut best = a[col][col].abs();
        for (r, row) in a.iter().enumerate().skip(col + 1) {
            let v = row[col].abs();
            if v > best {
                best = v;
                piv = r;
            }
        }
        if !best.is_finite() || best < 1e-12 {
            return None;
        }
        if piv != col {
            a.swap(col, piv);
        }
        let diag = a[col][col];
        for r in (col + 1)..6 {
            let f = a[r][col] / diag;
            a[r][col] = 0.0;
            for c in (col + 1)..7 {
                a[r][c] -= f * a[col][c];
            }
        }
    }
    let mut c = [0.0f64; 6];
    for i in (0..6).rev() {
        let mut s = a[i][6];
        for j in (i + 1)..6 {
            s -= a[i][j] * c[j];
        }
        c[i] = s / a[i][i];
        if !c[i].is_finite() {
            return None;
        }
    }
    Some(c)
}

#[inline]
fn eval_quad(c: &[f64; 6], u: f64, v: f64) -> f32 {
    (c[0] + c[1] * u + c[2] * v + c[3] * u * u + c[4] * u * v + c[5] * v * v) as f32
}

/// Remove global linear and quadratic spatial lighting gradients symmetrically between `sa` and `sb`.
fn correct_spatial_ramp(sa: &mut Plane, sb: &mut Plane, imgs: Option<(&Image, &Image)>, spatial_rms_min: f32, r2_min: f32) {
    let (w, h) = (sa.w, sa.h);
    if w < MIN_TILE_SIDE || h < MIN_TILE_SIDE {
        return;
    }
    let mut basis = [[0.0f64; 6]; TILE_X * TILE_Y];
    let mut medians = [0.0f64; TILE_X * TILE_Y];
    let mut weights = [0.0f64; TILE_X * TILE_Y];
    let mut valid_tiles = 0usize;
    let mut sum_w = 0.0f64;
    for ty in 0..TILE_Y {
        let y0 = ty * h / TILE_Y;
        let y1 = (ty + 1) * h / TILE_Y;
        let v = (ty as f64 + 0.5) / TILE_Y as f64 - 0.5;
        for tx in 0..TILE_X {
            let x0 = tx * w / TILE_X;
            let x1 = (tx + 1) * w / TILE_X;
            let u = (tx as f64 + 0.5) / TILE_X as f64 - 0.5;
            let (m, wt) = tile_median_bias(sa, sb, imgs, x0, x1, y0, y1);
            let k = ty * TILE_X + tx;
            basis[k] = [1.0, u, v, u * u, u * v, v * v];
            medians[k] = f64::from(m);
            weights[k] = f64::from(wt);
            if wt > 0.0 {
                valid_tiles += 1;
                sum_w += f64::from(wt);
            }
        }
    }
    if valid_tiles < MIN_VALID_TILES || sum_w <= 0.0 {
        return;
    }
    let Some(c) = solve_quad_wls(&basis, &medians, &weights) else {
        return;
    };
    let mean_m = medians.iter().zip(&weights).map(|(m, wt)| m * wt).sum::<f64>() / sum_w;
    let mut var_total = 0.0f64;
    let mut var_resid = 0.0f64;
    let mut preds = [0.0f64; TILE_X * TILE_Y];
    let mut mean_pred = 0.0f64;
    for (k, ((row, &m), &wt)) in basis.iter().zip(&medians).zip(&weights).enumerate() {
        let p = row.iter().zip(&c).map(|(b, cc)| b * cc).sum::<f64>();
        preds[k] = p;
        if wt > 0.0 {
            var_total += wt * (m - mean_m).powi(2);
            var_resid += wt * (m - p).powi(2);
            mean_pred += wt * p;
        }
    }
    mean_pred /= sum_w;
    let mut pred_spatial = 0.0f64;
    for (&p, &wt) in preds.iter().zip(&weights) {
        if wt > 0.0 {
            pred_spatial += wt * (p - mean_pred).powi(2);
        }
    }
    let spatial_rms = (pred_spatial / sum_w).sqrt() as f32;
    let r2_centered = if var_total > 1e-8 { (1.0 - var_resid / var_total) as f32 } else { 0.0 };
    if spatial_rms <= spatial_rms_min || r2_centered <= r2_min {
        return;
    }
    let (cha, chb) = (sa.ch.max(1), sb.ch.max(1));
    let (wf, hf) = (w as f64, h as f64);
    sa.data.par_chunks_exact_mut(cha).zip(sb.data.par_chunks_exact_mut(chb)).enumerate().for_each(|(idx, (pa, pb))| {
        if !pair_opaque(imgs, idx) {
            return;
        }
        let u = ((idx % w) as f64 + 0.5) / wf - 0.5;
        let v = ((idx / w) as f64 + 0.5) / hf - 0.5;
        let b = eval_quad(&c, u, v).clamp(-MAX_PLANE_BIAS, MAX_PLANE_BIAS);
        let va = if pa[0].is_finite() { pa[0] } else { 0.0 };
        let vb = if pb[0].is_finite() { pb[0] } else { 0.0 };
        let na = va + 0.5 * b;
        let nb = vb - 0.5 * b;
        pa[0] = if va >= 0.0 { na.max(0.0) } else { na };
        pb[0] = if vb >= 0.0 { nb.max(0.0) } else { nb };
    });
}

/// Symmetrically normalize channel 0 (luma) of structure planes `sa` and `sb` so global
/// brightness shifts, shadow lifts, and smooth spatial lighting gradients do not corrupt optical
/// flow estimation. Extra channels (gradient, line map, segments) are left untouched.
pub fn normalize_pair(sa: &mut Plane, sb: &mut Plane) {
    normalize_pair_masked(sa, sb, None);
}

/// [`normalize_pair`], excluding transparent pixels of `(ia, ib)` from the luminance statistics
/// and leaving transparent pixels untouched when source images are provided.
pub fn normalize_pair_masked(sa: &mut Plane, sb: &mut Plane, imgs: Option<(&Image, &Image)>) {
    let n = sa.w.saturating_mul(sa.h);
    if n == 0 || sa.w != sb.w || sa.h != sb.h || sa.ch == 0 || sb.ch == 0 || sa.data.len() != n * sa.ch || sb.data.len() != n * sb.ch {
        return;
    }
    let imgs = imgs.filter(|(ia, ib)| {
        ia.width as usize == sa.w
            && ia.height as usize == sa.h
            && ib.width as usize == sb.w
            && ib.height as usize == sb.h
            && ia.data.len() == n
            && ib.data.len() == n
    });
    rayon::join(|| sanitize_ch0(sa), || sanitize_ch0(sb));
    // Stage 1: remove strong linear/spatial ramps BEFORE global CDF matching so a spatial gradient
    // does not widen the global histogram, while skipping pure global gain+offset shifts.
    correct_spatial_ramp(sa, sb, imgs, PRE_SPATIAL_RMS_MIN, PRE_R2_MIN);
    let ea = cdf_edges(sa, imgs);
    let eb = cdf_edges(sb, imgs);
    // 1-Wasserstein distance between CDFs (bin centers 1..=BINS).
    let w1: f32 = (1..=BINS).map(|k| (ea[k] - eb[k]).abs()).sum::<f32>() / BINS as f32;
    if w1 > CDF_THRESHOLD {
        let strength = ((w1 - CDF_THRESHOLD) / (2.0 * CDF_THRESHOLD)).clamp(0.0, 1.0);
        let mut mid = [0.0f32; BINS + 1];
        for k in 0..=BINS {
            mid[k] = 0.5 * (ea[k] + eb[k]);
        }
        let lut_a = build_lut(&ea, &mid, strength);
        let lut_b = build_lut(&eb, &mid, strength);
        let cha = sa.ch;
        let chb = sb.ch;
        rayon::join(
            || {
                sa.data.par_chunks_exact_mut(cha).enumerate().for_each(|(idx, px)| {
                    if pair_opaque(imgs, idx) {
                        px[0] = eval_lut(&lut_a, px[0]);
                    }
                });
            },
            || {
                sb.data.par_chunks_exact_mut(chb).enumerate().for_each(|(idx, px)| {
                    if pair_opaque(imgs, idx) {
                        px[0] = eval_lut(&lut_b, px[0]);
                    }
                });
            },
        );
        // Stage 3: remove subtle residual radial vignettes / uneven blooms once global gain+offset
        // shifts have been cancelled by CDF matching.
        correct_spatial_ramp(sa, sb, imgs, POST_SPATIAL_RMS_MIN, POST_R2_MIN);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_plane(w: usize, h: usize, f: impl Fn(usize, usize) -> f32) -> Plane {
        let mut p = Plane::new(w, h, 1);
        for y in 0..h {
            for x in 0..w {
                p.data[y * w + x] = f(x, y);
            }
        }
        p
    }

    #[test]
    fn normalize_pair_is_symmetric_and_handles_degenerate_inputs() {
        let pa = test_plane(64, 48, |x, y| ((x * 7 + y * 13) % 100) as f32 / 200.0);
        let pb = test_plane(64, 48, |x, y| (((x * 7 + y * 13) % 100) as f32 / 200.0 + 0.15).min(1.0));
        let (mut a1, mut b1) = (pa.clone(), pb.clone());
        normalize_pair(&mut a1, &mut b1);
        let (mut b2, mut a2) = (pb, pa);
        normalize_pair(&mut b2, &mut a2);
        assert_eq!(a1.data, a2.data, "swapping pair preserves A's normalized bits");
        assert_eq!(b1.data, b2.data, "swapping pair preserves B's normalized bits");

        // Degenerate / mismatched planes do not panic.
        let mut empty = Plane::new(0, 0, 1);
        let mut small = Plane::new(4, 4, 1);
        normalize_pair(&mut empty, &mut small);
        let mut nan = test_plane(8, 8, |_, _| f32::NAN);
        let mut inf = test_plane(8, 8, |_, _| f32::INFINITY);
        normalize_pair(&mut nan, &mut inf);
        assert!(nan.data.iter().all(|v| v.is_finite()));
        assert!(inf.data.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn normalize_pair_aligns_shadow_lift_and_spatial_ramp_without_touching_extra_channels() {
        let mut sa = Plane::new(96, 64, 2);
        let mut sb = Plane::new(96, 64, 2);
        for y in 0..64 {
            for x in 0..96 {
                let tex = 0.15 + 0.10 * ((x as f32 * 0.4).sin() * (y as f32 * 0.4).cos() + 1.0);
                let i = (y * 96 + x) * 2;
                sa.data[i] = tex;
                sa.data[i + 1] = 0.42;
                // Dark lift (+0.10) + horizontal lighting ramp (+0.14 across width).
                sb.data[i] = (tex + 0.10 + 0.14 * (x as f32 / 96.0)).min(1.0);
                sb.data[i + 1] = 0.77;
            }
        }
        normalize_pair(&mut sa, &mut sb);
        let mean_abs_diff: f32 = (0..96 * 64).map(|i| (sa.data[i * 2] - sb.data[i * 2]).abs()).sum::<f32>() / (96 * 64) as f32;
        assert!(mean_abs_diff < 0.02, "luma residual after normalization: {mean_abs_diff}");
        assert!((0..96 * 64).all(|i| sa.data[i * 2 + 1] == 0.42 && sb.data[i * 2 + 1] == 0.77), "extra channel untouched");
    }

    #[test]
    fn normalize_pair_leaves_constant_background_cel_pair_untouched() {
        let draw = |cx: usize| test_plane(128, 96, move |x, y| if x.abs_diff(cx) <= 10 && y.abs_diff(48) <= 10 { 0.8 } else { 0.1 });
        let a0 = draw(30);
        let b0 = draw(90);
        let (mut a1, mut b1) = (a0.clone(), b0.clone());
        normalize_pair(&mut a1, &mut b1);
        assert_eq!(a1.data, a0.data);
        assert_eq!(b1.data, b0.data);
    }

    #[test]
    fn invert_cdf_returns_plateau_midpoint() {
        let mut edges = [0.0f32; BINS + 1];
        edges[0] = 0.0;
        for e in &mut edges[1..=60] {
            *e = 0.4;
        }
        for k in 61..=BINS {
            edges[k] = 0.4 + 0.6 * ((k - 60) as f32 / (BINS - 60) as f32);
        }
        let pos = invert_cdf(&edges, 0.4);
        assert!(pos < 0.2, "plateau quantile should map near plateau midpoint (~0.12), got {pos}");
    }

    #[test]
    fn build_lut_bounds_slope_and_preserves_hdr_and_alpha() {
        let mut ea = [0.0f32; BINS + 1];
        let mut eb = [0.0f32; BINS + 1];
        for k in 0..=BINS {
            ea[k] = (k as f32 / BINS as f32).powi(3);
            eb[k] = (k as f32 / BINS as f32).sqrt();
        }
        let lut = build_lut(&ea, &eb, 1.0);
        let max_step = MAX_LUT_SLOPE / (BINS - 1) as f32 + 1e-6;
        for w in lut.windows(2) {
            assert!(w[1] >= w[0] - 1e-6, "monotone violated: {w:?}");
            assert!(w[1] - w[0] <= max_step, "slope bound violated: {} > {max_step}", w[1] - w[0]);
        }
        assert!((eval_lut(&lut, 1.8) - eval_lut(&lut, 1.0) - 0.8).abs() < 1e-5, "HDR headroom > 1.0 preserved");

        // Alpha-masked writes keep transparent pixels completely untouched.
        let (w, h) = (48usize, 48usize);
        let mut ia = Image::filled(w as u32, h as u32, [0.1, 0.1, 0.1, 0.0]);
        let mut ib = Image::filled(w as u32, h as u32, [0.1, 0.1, 0.1, 0.0]);
        let mut sa = Plane::new(w, h, 1);
        let mut sb = Plane::new(w, h, 1);
        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                if x < 24 {
                    ia.data[idx] = [0.2, 0.2, 0.2, 1.0];
                    ib.data[idx] = [0.6, 0.6, 0.6, 1.0];
                    sa.data[idx] = 0.25 + 0.05 * ((x + y) % 3) as f32;
                    sb.data[idx] = 0.65 + 0.10 * (y as f32 / h as f32);
                } else {
                    sa.data[idx] = 0.13;
                    sb.data[idx] = 0.87;
                }
            }
        }
        normalize_pair_masked(&mut sa, &mut sb, Some((&ia, &ib)));
        for y in 0..h {
            for x in 24..w {
                let idx = y * w + x;
                assert_eq!(sa.data[idx], 0.13, "transparent pixel altered in sa at ({x},{y})");
                assert_eq!(sb.data[idx], 0.87, "transparent pixel altered in sb at ({x},{y})");
            }
        }
    }

    #[test]
    fn normalize_pair_aligns_radial_vignette_with_dark_shadows_symmetrically() {
        let (w, h) = (128usize, 96usize);
        let mut sa0 = Plane::new(w, h, 1);
        let mut sb0 = Plane::new(w, h, 1);
        let mut dark_count = 0usize;
        for y in 0..h {
            let v = (y as f32 + 0.5) / h as f32 - 0.5;
            for x in 0..w {
                let u = (x as f32 + 0.5) / w as f32 - 0.5;
                let idx = y * w + x;
                let r2 = (u * u + v * v) * 4.0; // 0 at center, ~2 at corners
                let tex = 0.015 + 0.25 * (1.0 - r2.min(1.0)).powi(2) * (0.5 + 0.5 * (x as f32 * 0.3).sin() * (y as f32 * 0.3).cos());
                if tex < 0.04 {
                    dark_count += 1;
                }
                sa0.data[idx] = tex;
                let vig = (0.045 * (1.0 - 0.75 * r2)).max(0.005);
                sb0.data[idx] = (tex + vig).clamp(0.0, 1.0);
            }
        }
        assert!(dark_count * 100 / (w * h) > 35, "expected >35% dark pixels, got {dark_count}");
        let (mut sa1, mut sb1) = (sa0.clone(), sb0.clone());
        normalize_pair(&mut sa1, &mut sb1);
        let (mut sb2, mut sa2) = (sb0, sa0);
        normalize_pair(&mut sb2, &mut sa2);
        assert_eq!(sa1.data, sa2.data, "swapping pair preserves A's normalized bits");
        assert_eq!(sb1.data, sb2.data, "swapping pair preserves B's normalized bits");

        let (mut sum_all, mut sum_dark, mut n_dark) = (0.0f32, 0.0f32, 0usize);
        for i in 0..w * h {
            let d = (sa1.data[i] - sb1.data[i]).abs();
            sum_all += d;
            if sa1.data[i] < 0.04 {
                sum_dark += d;
                n_dark += 1;
            }
        }
        let mean_all = sum_all / (w * h) as f32;
        let mean_dark = sum_dark / n_dark.max(1) as f32;
        assert!(mean_all < 0.01, "overall vignette residual too high: {mean_all}");
        assert!(mean_dark < 0.01, "dark-shadow residual too high: {mean_dark}");
    }
}

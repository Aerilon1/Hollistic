//! The bench's metrics. Each one is frozen under a version string written into
//! every report: a change of definition (constants included) gets a new version, so old and new
//! numbers are never compared by mistake.
//!
//! All of them run on BT.709 luma of straight colour (alpha 0 → 0) unless they say otherwise,
//! and every sum is serial in pixel order (rayon only for per-pixel maps), so a metric gives the
//! same bits on any thread count.

use effectcraft_raster::Image;
use effectcraft_raster::flow::block_flow;
use rayon::prelude::*;

pub const PSNR_V1: &str = "psnr-v1: BT.709 luma of straight colour, peak 1, capped at 100 dB";
pub const SSIM_V1: &str = "ssim-v1: BT.709 luma, Gaussian 11x11 sigma 1.5, C1 0.01^2, C2 0.03^2, valid window";
pub const EPE_V1: &str = "epe-v1: mean end-point error and share > 3 px, outside ground-truth occlusions";
pub const FLICKER_V1: &str =
    "flicker-v1: mean |luma| warp error (8-bit levels) between consecutive frames [A, output, B], block_flow(8, 4); identical frames count 0";
pub const PALETTE_V1: &str = "palette-v1: % of flat pixels (GT 3x3 luma variance < 1e-4) farther than dE76 6 from the 16x16 tile's 5-bit palette of A and B";
pub const LINES_V1: &str = "lines-v1: XDoG sigma 0.8, k 1.6, tau 0.98, phi 100, eps 0, E < 0.5; Chamfer (px, capped 32) and ghosts (> 2 px)";
/// The warp metric (rows that synthesise on a field they measure it on).
pub const WARP_V1: &str =
    "warp-v1: the warp detector's pair score (flow::warp_detect, WARP_VERSION 1, default WarpOpts) of the field the row synthesises with, 0..1";
pub const OCC_V1: &str = "occ-v1: F1 of the forward occlusion mask against the ground truth";
pub const MATCH_V1: &str = "match-v1: A segment's ground-truth partner = the B segment where most (> 50 %) of its unoccluded pixels land (GT flow, nearest pixel, line pixels skipped), for segments with >= 64 such pixels; accuracy = pairs naming the partner / pairs, recall = such segments matched to their partner / such segments";

/// segment-match accuracy and recall ([`MATCH_V1`]) of `pairs` (A id, B id) between
/// the label maps (`w` wide; `u32::MAX` = line) against the ground-truth flow `gt` and its
/// occlusions `occ`.
pub fn segment_matches(
    labels_a: &[u32],
    labels_b: &[u32],
    w: usize,
    pairs: &[(u32, u32)],
    gt: &[[f32; 2]],
    occ: Option<&[bool]>,
) -> Result<(f64, f64), String> {
    let n = labels_a.len();
    if labels_b.len() != n || gt.len() != n || w == 0 || !n.is_multiple_of(w) || occ.is_some_and(|o| o.len() != n) {
        return Err(format!("match maps size mismatch: {} / {} / {}", n, labels_b.len(), gt.len()));
    }
    let h = n / w;
    let mut counts: std::collections::BTreeMap<u32, std::collections::BTreeMap<u32, u32>> = Default::default();
    for (i, la) in labels_a.iter().enumerate() {
        if *la == u32::MAX || occ.is_some_and(|o| o[i]) {
            continue;
        }
        let (x, y) = ((i % w) as f64 + 0.5 + gt[i][0] as f64, (i / w) as f64 + 0.5 + gt[i][1] as f64);
        if !(x >= 0.0 && y >= 0.0 && x < w as f64 && y < h as f64) {
            continue;
        }
        let lb = labels_b[y as usize * w + x as usize];
        if lb != u32::MAX {
            *counts.entry(*la).or_default().entry(lb).or_default() += 1;
        }
    }
    let partner: std::collections::BTreeMap<u32, u32> = counts
        .iter()
        .filter_map(|(a, m)| {
            let total: u32 = m.values().sum();
            let (b, c) = m.iter().max_by_key(|(b, c)| (**c, std::cmp::Reverse(**b)))?;
            (total >= 64 && *c * 2 > total).then_some((*a, *b))
        })
        .collect();
    let right = pairs.iter().filter(|(a, b)| partner.get(a) == Some(b)).count();
    let acc = if pairs.is_empty() { 1.0 } else { right as f64 / pairs.len() as f64 };
    let found = partner.iter().filter(|(a, b)| pairs.contains(&(**a, **b))).count();
    let recall = if partner.is_empty() { 1.0 } else { found as f64 / partner.len() as f64 };
    Ok((acc, recall))
}

/// PSNR cap (identical frames).
pub const PSNR_CAP: f64 = 100.0;

/// BT.709 luma of straight colour per pixel.
pub fn luma(img: &Image) -> Vec<f32> {
    img.data
        .par_iter()
        .map(|p| {
            if p[3] > 0.0 {
                let a = p[3];
                (0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]) / a
            } else {
                0.0
            }
        })
        .collect()
}

fn same_size(a: &Image, b: &Image) -> Result<(), String> {
    if a.width != b.width || a.height != b.height {
        return Err(format!("size mismatch: {}x{} vs {}x{}", a.width, a.height, b.width, b.height));
    }
    Ok(())
}

/// PSNR (dB) of `x` against `y`.
pub fn psnr(x: &Image, y: &Image) -> Result<f64, String> {
    same_size(x, y)?;
    let (lx, ly) = (luma(x), luma(y));
    if lx.is_empty() {
        return Ok(PSNR_CAP);
    }
    let mut s = 0.0f64;
    for (a, b) in lx.iter().zip(&ly) {
        let d = (*a - *b) as f64;
        s += d * d;
    }
    let mse = s / lx.len() as f64;
    Ok(if mse <= 1e-10 { PSNR_CAP } else { (10.0 * (1.0 / mse).log10()).min(PSNR_CAP) })
}

/// Normalised 1D Gaussian taps for `sigma` with radius `r`.
fn gauss(sigma: f64, r: usize) -> Vec<f64> {
    let k: Vec<f64> = (0..=2 * r).map(|i| (-((i as f64 - r as f64).powi(2)) / (2.0 * sigma * sigma)).exp()).collect();
    let s: f64 = k.iter().sum();
    k.into_iter().map(|v| v / s).collect()
}

/// Separable "valid" filter: output `(w − 2r) × (h − 2r)`.
fn filter_valid(v: &[f64], w: usize, h: usize, k: &[f64]) -> (Vec<f64>, usize, usize) {
    let r = k.len() / 2;
    let (ow, oh) = (w.saturating_sub(2 * r), h.saturating_sub(2 * r));
    if ow == 0 || oh == 0 {
        return (vec![], 0, 0);
    }
    let horiz: Vec<f64> = (0..h * ow)
        .into_par_iter()
        .map(|i| {
            let (x, y) = (i % ow, i / ow);
            k.iter().enumerate().map(|(j, kv)| kv * v[y * w + x + j]).sum()
        })
        .collect();
    let out = (0..oh * ow)
        .into_par_iter()
        .map(|i| {
            let (x, y) = (i % ow, i / ow);
            k.iter().enumerate().map(|(j, kv)| kv * horiz[(y + j) * ow + x]).sum()
        })
        .collect();
    (out, ow, oh)
}

/// Mean SSIM of `x` against `y` (1 for identical frames).
pub fn ssim(x: &Image, y: &Image) -> Result<f64, String> {
    same_size(x, y)?;
    let (w, h) = (x.width as usize, x.height as usize);
    let lx: Vec<f64> = luma(x).into_iter().map(f64::from).collect();
    let ly: Vec<f64> = luma(y).into_iter().map(f64::from).collect();
    let (c1, c2) = (0.01f64.powi(2), 0.03f64.powi(2));
    let k = gauss(1.5, 5);
    let prod = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(p, q)| p * q).collect::<Vec<f64>>();
    let (mx, ow, oh) = filter_valid(&lx, w, h, &k);
    if ow == 0 || oh == 0 {
        // Smaller than one window: one global window.
        let n = lx.len().max(1) as f64;
        let (mx, my) = (lx.iter().sum::<f64>() / n, ly.iter().sum::<f64>() / n);
        let vx = lx.iter().map(|v| (v - mx).powi(2)).sum::<f64>() / n;
        let vy = ly.iter().map(|v| (v - my).powi(2)).sum::<f64>() / n;
        let cxy = lx.iter().zip(&ly).map(|(a, b)| (a - mx) * (b - my)).sum::<f64>() / n;
        return Ok(((2.0 * mx * my + c1) * (2.0 * cxy + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2)));
    }
    let (my, _, _) = filter_valid(&ly, w, h, &k);
    let (sxx, _, _) = filter_valid(&prod(&lx, &lx), w, h, &k);
    let (syy, _, _) = filter_valid(&prod(&ly, &ly), w, h, &k);
    let (sxy, _, _) = filter_valid(&prod(&lx, &ly), w, h, &k);
    let mut s = 0.0;
    for i in 0..ow * oh {
        let (a, b) = (mx[i], my[i]);
        let (vx, vy, cxy) = (sxx[i] - a * a, syy[i] - b * b, sxy[i] - a * b);
        s += ((2.0 * a * b + c1) * (2.0 * cxy + c2)) / ((a * a + b * b + c1) * (vx + vy + c2));
    }
    Ok(s / (ow * oh) as f64)
}

/// Mean end-point error and the share (0..1) of pixels with an error above 3 px, over the
/// pixels that aren't occluded in the ground truth.
pub fn epe(est: &[[f32; 2]], gt: &[[f32; 2]], occ: Option<&[bool]>) -> Result<(f64, f64), String> {
    if est.len() != gt.len() || occ.is_some_and(|o| o.len() != gt.len()) {
        return Err(format!("flow size mismatch: {} vs {}", est.len(), gt.len()));
    }
    let (mut s, mut bad, mut n) = (0.0f64, 0usize, 0usize);
    for (i, (e, g)) in est.iter().zip(gt).enumerate() {
        if occ.is_some_and(|o| o[i]) {
            continue;
        }
        let d = ((e[0] - g[0]) as f64).hypot((e[1] - g[1]) as f64);
        let d = if d.is_finite() { d } else { 1e6 };
        s += d;
        bad += (d > 3.0) as usize;
        n += 1;
    }
    Ok(if n == 0 { (0.0, 0.0) } else { (s / n as f64, bad as f64 / n as f64) })
}

/// FLICKER_V1: mean absolute luma warp error (8-bit levels) between consecutive frames of
/// `seq`, each previous frame warped onto the next with the frozen `block_flow(8, 4)` (the
/// metric's flow never changes with the algorithm under test).
pub fn flicker(seq: &[&Image]) -> Result<f64, String> {
    let mut total = 0.0;
    let mut n = 0usize;
    for pair in seq.windows(2) {
        let (p, q) = (pair[0], pair[1]);
        same_size(p, q)?;
        if p.data == q.data {
            // A held frame: nothing to compensate (and block_flow's sub-pixel fit isn't exactly 0 on
            // periodic texture).
            n += 1;
            continue;
        }
        let f = block_flow(q, p, 8, 4);
        let lq = luma(q);
        let w = q.width as usize;
        let warped: Vec<f32> = (0..lq.len())
            .into_par_iter()
            .map(|i| {
                let (x, y) = ((i % w) as f64 + 0.5, (i / w) as f64 + 0.5);
                let v = f.at(x, y);
                let s = p.sample_bilinear_clamped(x + v[0] as f64, y + v[1] as f64);
                if s[3] > 0.0 { (0.2126 * s[0] + 0.7152 * s[1] + 0.0722 * s[2]) / s[3] } else { 0.0 }
            })
            .collect();
        let mut s = 0.0f64;
        for (a, b) in lq.iter().zip(&warped) {
            s += (a - b).abs() as f64;
        }
        if !lq.is_empty() {
            total += s / lq.len() as f64 * 255.0;
            n += 1;
        }
    }
    Ok(if n == 0 { 0.0 } else { total / n as f64 })
}

fn srgb_to_lab(c: [f32; 3]) -> [f32; 3] {
    let lin = |v: f32| {
        let v = v.clamp(0.0, 1.0);
        if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
    };
    let (r, g, b) = (lin(c[0]), lin(c[1]), lin(c[2]));
    let x = (0.4124 * r + 0.3576 * g + 0.1805 * b) / 0.95047;
    let y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    let z = (0.0193 * r + 0.1192 * g + 0.9505 * b) / 1.08883;
    let f = |t: f32| {
        const D: f32 = 6.0 / 29.0;
        if t > D * D * D { t.cbrt() } else { t / (3.0 * D * D) + 4.0 / 29.0 }
    };
    let (fx, fy, fz) = (f(x), f(y), f(z));
    [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)]
}

fn straight(p: [f32; 4]) -> [f32; 3] {
    if p[3] > 0.0 { [p[0] / p[3], p[1] / p[3], p[2] / p[3]] } else { [0.0; 3] }
}

/// 5-bit quantisation key of a straight colour.
fn key5(c: [f32; 3]) -> u16 {
    let q = |v: f32| ((v.clamp(0.0, 1.0) * 31.0).round() as u16).min(31);
    (q(c[0]) << 10) | (q(c[1]) << 5) | q(c[2])
}

fn unkey5(k: u16) -> [f32; 3] {
    [((k >> 10) & 31) as f32 / 31.0, ((k >> 5) & 31) as f32 / 31.0, (k & 31) as f32 / 31.0]
}

/// PALETTE_V1: the share (0..1) of flat-region pixels (the ground truth's 3 × 3 luma variance
/// below 1e-4) whose output colour is farther than ΔE76 6 from every colour of the 16 × 16
/// tile's palette in the two source frames (colours quantised to 5 bits per channel).
pub fn palette(out: &Image, gt: &Image, a: &Image, b: &Image) -> Result<f64, String> {
    same_size(out, gt)?;
    same_size(out, a)?;
    same_size(out, b)?;
    const TILE: usize = 16;
    const GATE: f32 = 1e-4;
    const DE: f32 = 6.0;
    let (w, h) = (out.width as usize, out.height as usize);
    let lg = luma(gt);
    let (tw, th) = (w.div_ceil(TILE), h.div_ceil(TILE));
    let counts: Vec<(usize, usize)> = (0..tw * th)
        .into_par_iter()
        .map(|t| {
            let (x0, y0) = (t % tw * TILE, t / tw * TILE);
            let (x1, y1) = ((x0 + TILE).min(w), (y0 + TILE).min(h));
            let mut keys = Vec::with_capacity(2 * TILE * TILE);
            for y in y0..y1 {
                for x in x0..x1 {
                    keys.push(key5(straight(a.data[y * w + x])));
                    keys.push(key5(straight(b.data[y * w + x])));
                }
            }
            keys.sort_unstable();
            keys.dedup();
            let pal: Vec<[f32; 3]> = keys.into_iter().map(|k| srgb_to_lab(unkey5(k))).collect();
            let (mut flat, mut off) = (0usize, 0usize);
            for y in y0..y1 {
                for x in x0..x1 {
                    let (mut s, mut s2, mut n) = (0.0f32, 0.0f32, 0.0f32);
                    for dy in -1i64..=1 {
                        for dx in -1i64..=1 {
                            let (xx, yy) = ((x as i64 + dx).clamp(0, w as i64 - 1) as usize, (y as i64 + dy).clamp(0, h as i64 - 1) as usize);
                            let v = lg[yy * w + xx];
                            s += v;
                            s2 += v * v;
                            n += 1.0;
                        }
                    }
                    let var = s2 / n - (s / n) * (s / n);
                    if var >= GATE {
                        continue;
                    }
                    flat += 1;
                    let c = srgb_to_lab(straight(out.data[y * w + x]));
                    let near = pal.iter().any(|p| ((p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2) + (p[2] - c[2]).powi(2)).sqrt() <= DE);
                    off += (!near) as usize;
                }
            }
            (flat, off)
        })
        .collect();
    let (flat, off) = counts.iter().fold((0usize, 0usize), |(f, o), (a, b)| (f + a, o + b));
    Ok(if flat == 0 { 0.0 } else { off as f64 / flat as f64 })
}

/// Separable Gaussian blur of a luma plane (edges repeated), f32, per-pixel independent.
fn blur(v: &[f32], w: usize, h: usize, sigma: f32) -> Vec<f32> {
    let r = (3.0 * sigma).ceil() as i64;
    let mut k: Vec<f32> = (-r..=r).map(|i| (-((i * i) as f32) / (2.0 * sigma * sigma)).exp()).collect();
    let s: f32 = k.iter().sum();
    k.iter_mut().for_each(|x| *x /= s);
    let at = |x: i64, n: usize| x.clamp(0, n as i64 - 1) as usize;
    let horiz: Vec<f32> = (0..w * h)
        .into_par_iter()
        .map(|i| {
            let (x, y) = ((i % w) as i64, i / w);
            k.iter().enumerate().map(|(j, kv)| kv * v[y * w + at(x + j as i64 - r, w)]).sum()
        })
        .collect();
    (0..w * h)
        .into_par_iter()
        .map(|i| {
            let (x, y) = (i % w, (i / w) as i64);
            k.iter().enumerate().map(|(j, kv)| kv * horiz[at(y + j as i64 - r, h) * w + x]).sum()
        })
        .collect()
}

/// LINES_V1: the frozen XDoG line extractor (thin dark strokes → `true`). Its constants are
/// part of the metric, never of the algorithm under test (the algorithm's own line map,
/// is a separate thing that may be tuned).
pub fn lines(img: &Image) -> Vec<bool> {
    const SIGMA: f32 = 0.8;
    const K: f32 = 1.6;
    const TAU: f32 = 0.98;
    const PHI: f32 = 100.0;
    const EPS: f32 = 0.0;
    const THRESHOLD: f32 = 0.5;
    let (w, h) = (img.width as usize, img.height as usize);
    if w == 0 || h == 0 {
        return vec![];
    }
    let l = luma(img);
    let (g1, g2) = (blur(&l, w, h, SIGMA), blur(&l, w, h, SIGMA * K));
    g1.iter()
        .zip(&g2)
        .map(|(a, b)| {
            let d = a - TAU * b;
            let e = if d >= EPS { 1.0 } else { 1.0 + (PHI * (d - EPS)).tanh() };
            e < THRESHOLD
        })
        .collect()
}

/// Exact Euclidean distance transform (Felzenszwalb & Huttenlocher) to the nearest `true` pixel;
/// `f32::INFINITY` everywhere when there is none.
pub fn distance(mask: &[bool], w: usize, h: usize) -> Vec<f32> {
    const INF: f64 = 1e20;
    if w == 0 || h == 0 || !mask.iter().any(|m| *m) {
        return vec![f32::INFINITY; mask.len()];
    }
    fn dt1(f: &[f64]) -> Vec<f64> {
        let n = f.len();
        let mut d = vec![0.0; n];
        if n == 0 {
            return d;
        }
        let mut v = vec![0usize; n];
        let mut z = vec![0.0f64; n + 1];
        let mut k = 0usize;
        z[0] = f64::NEG_INFINITY;
        z[1] = f64::INFINITY;
        let sect = |q: usize, p: usize| ((f[q] + (q * q) as f64) - (f[p] + (p * p) as f64)) / (2.0 * q as f64 - 2.0 * p as f64);
        for q in 1..n {
            let mut s = sect(q, v[k]);
            // z[0] is −∞, so the envelope never loses its first parabola.
            while k > 0 && s <= z[k] {
                k -= 1;
                s = sect(q, v[k]);
            }
            k += 1;
            v[k] = q;
            z[k] = s;
            z[k + 1] = f64::INFINITY;
        }
        k = 0;
        for (q, dq) in d.iter_mut().enumerate() {
            while z[k + 1] < q as f64 {
                k += 1;
            }
            let p = v[k];
            *dq = (q as f64 - p as f64).powi(2) + f[p];
        }
        d
    }
    // Columns, then rows.
    let mut g = vec![0.0f64; w * h];
    let cols: Vec<Vec<f64>> = (0..w).into_par_iter().map(|x| dt1(&(0..h).map(|y| if mask[y * w + x] { 0.0 } else { INF }).collect::<Vec<f64>>())).collect();
    for (x, c) in cols.iter().enumerate() {
        for (y, v) in c.iter().enumerate() {
            g[y * w + x] = *v;
        }
    }
    let rows: Vec<Vec<f64>> = (0..h).into_par_iter().map(|y| dt1(&g[y * w..(y + 1) * w])).collect();
    rows.into_iter().flatten().map(|v| if v >= INF * 0.5 { f32::INFINITY } else { v.sqrt() as f32 }).collect()
}

/// LINES_V1 line ghosting of `out` against `gt`: the symmetric Chamfer distance between their
/// line maps (px, each distance capped at 32) and the count of output line pixels with no
/// ground-truth line within 2 px (doubled strokes).
pub fn line_ghosting(out: &Image, gt: &Image) -> Result<(f64, u64), String> {
    same_size(out, gt)?;
    const CAP: f32 = 32.0;
    let (w, h) = (out.width as usize, out.height as usize);
    let (lo, lg) = (lines(out), lines(gt));
    let (d_gt, d_out) = (distance(&lg, w, h), distance(&lo, w, h));
    let mean_to = |set: &[bool], dist: &[f32]| {
        let (mut s, mut n) = (0.0f64, 0usize);
        for (m, d) in set.iter().zip(dist) {
            if *m {
                s += d.min(CAP) as f64;
                n += 1;
            }
        }
        (n > 0).then(|| s / n as f64)
    };
    let a = mean_to(&lo, &d_gt);
    let b = mean_to(&lg, &d_out);
    let chamfer = match (a, b) {
        (Some(a), Some(b)) => 0.5 * (a + b),
        (None, None) => 0.0,
        (Some(a), None) | (None, Some(a)) => 0.5 * (a + CAP as f64),
    };
    let ghosts = lo.iter().zip(&d_gt).filter(|(m, d)| **m && **d > 2.0).count() as u64;
    Ok((chamfer, ghosts))
}

/// F1 of a predicted occlusion mask against the ground truth (1 when neither has any).
pub fn occlusion_f1(pred: &[bool], gt: &[bool]) -> Result<f64, String> {
    if pred.len() != gt.len() {
        return Err(format!("mask size mismatch: {} vs {}", pred.len(), gt.len()));
    }
    let (mut tp, mut fp, mut fneg) = (0u64, 0u64, 0u64);
    for (p, g) in pred.iter().zip(gt) {
        match (*p, *g) {
            (true, true) => tp += 1,
            (true, false) => fp += 1,
            (false, true) => fneg += 1,
            _ => {}
        }
    }
    Ok(if tp + fp + fneg == 0 { 1.0 } else { 2.0 * tp as f64 / (2 * tp + fp + fneg) as f64 })
}

/// Precision and recall of a predicted occlusion mask against the ground truth,
/// the two sides of [`occlusion_f1`] (same `OCC_V1` counts): precision `tp / (tp + fp)` (1 when
/// nothing is predicted), recall `tp / (tp + fn)` (1 when the ground truth has none).
pub fn occlusion_pr(pred: &[bool], gt: &[bool]) -> Result<(f64, f64), String> {
    if pred.len() != gt.len() {
        return Err(format!("mask size mismatch: {} vs {}", pred.len(), gt.len()));
    }
    let (mut tp, mut fp, mut fneg) = (0u64, 0u64, 0u64);
    for (p, g) in pred.iter().zip(gt) {
        match (*p, *g) {
            (true, true) => tp += 1,
            (true, false) => fp += 1,
            (false, true) => fneg += 1,
            _ => {}
        }
    }
    let ratio = |d: u64| if d == 0 { 1.0 } else { tp as f64 / d as f64 };
    Ok((ratio(tp + fp), ratio(tp + fneg)))
}

/// The counts behind [`occlusion_f1`]: true positives, false positives and false
/// negatives of a predicted occlusion mask against the ground truth.
pub fn occlusion_counts(pred: &[bool], gt: &[bool]) -> Result<(u64, u64, u64), String> {
    if pred.len() != gt.len() {
        return Err(format!("mask size mismatch: {} vs {}", pred.len(), gt.len()));
    }
    let (mut tp, mut fp, mut fneg) = (0u64, 0u64, 0u64);
    for (p, g) in pred.iter().zip(gt) {
        match (*p, *g) {
            (true, true) => tp += 1,
            (true, false) => fp += 1,
            (false, true) => fneg += 1,
            _ => {}
        }
    }
    Ok((tp, fp, fneg))
}

/// The pooled occlusion F1 of several items: their counts summed, then one F1
/// (1 when nothing is occluded or predicted anywhere). Unlike the mean of per-item F1s, an
/// occlusion-free item that a strict rule clears of false positives doesn't count as a perfect 1.
pub fn pooled_f1(counts: &[(u64, u64, u64)]) -> f64 {
    let (tp, fp, fneg) = counts.iter().fold((0u64, 0u64, 0u64), |s, c| (s.0 + c.0, s.1 + c.1, s.2 + c.2));
    if tp + fp + fneg == 0 { 1.0 } else { 2.0 * tp as f64 / (2 * tp + fp + fneg) as f64 }
}

/// EVENT_FLICKER_V1's definition.
pub const EVENT_FLICKER_V1: &str = "event-flicker-v1: per pixel, the BT.709 luma's total variation over an event span's output frames minus the change from its first to its last (8-bit levels), averaged over pixels and spans";

/// EVENT_FLICKER_V1 of the frames `seq` over the spans `spans` (first, last output
/// index, inclusive): what an in-between shows that is in neither drawing (a hold or a
/// cross-fade: 0; morphing across a cut or into a flash: more). No spans: 0.
pub fn event_flicker(seq: &[Image], spans: &[(usize, usize)]) -> Result<f64, String> {
    let mut total = 0.0;
    let mut n = 0usize;
    for &(a, b) in spans {
        let frames = seq.get(a..=b).ok_or_else(|| format!("span {a}..={b} past {} frames", seq.len()))?;
        let lumas: Vec<Vec<f32>> = frames.iter().map(luma).collect();
        let (Some(first), Some(last)) = (lumas.first(), lumas.last()) else { continue };
        if lumas.iter().any(|l| l.len() != first.len()) || first.is_empty() {
            return Err("frames differ in size".into());
        }
        let mut excess = 0.0f64;
        for i in 0..first.len() {
            let tv: f64 = lumas.windows(2).map(|w| f64::from((w[1][i] - w[0][i]).abs())).sum();
            excess += (tv - f64::from((last[i] - first[i]).abs())).max(0.0);
        }
        total += excess / first.len() as f64 * 255.0;
        n += 1;
    }
    Ok(if n == 0 { 0.0 } else { total / n as f64 })
}

// ---------------------------------------------------------------- stutter

/// STUTTER_V1's definition.
pub const STUTTER_V1: &str = "stutter-v1: per ground-truth region (the red subject: its redness-weighted centroid; the background: the horizontal shift of the rows above the subject, a sub-pixel SSD search), the population variance of its frame-to-frame displacement over the output frames (px²), averaged over the regions";

/// The subject's weight at a pixel: how much redder than grey it is.
fn redness(p: [f32; 4]) -> f32 {
    (p[0] - (p[1] + p[2]) / 2.0 - 0.1).max(0.0)
}

/// The redness-weighted centroid (x, y) of `img` (`None`: no red).
pub fn red_centroid(img: &Image) -> Option<[f64; 2]> {
    let (mut sx, mut sy, mut sw) = (0.0f64, 0.0f64, 0.0f64);
    for y in 0..img.height {
        for x in 0..img.width {
            let w = f64::from(redness(img.get(i64::from(x), i64::from(y))));
            sx += w * (f64::from(x) + 0.5);
            sy += w * (f64::from(y) + 0.5);
            sw += w;
        }
    }
    (sw > 0.0).then(|| [sx / sw, sy / sw])
}

/// The horizontal shift (px) taking rows `rows` of `a` to `b` (content moving
/// right: positive), searched to 1/100 px within ±`reach`.
pub fn row_shift(a: &Image, b: &Image, rows: (u32, u32), reach: f64) -> f64 {
    row_shift_in(a, b, rows, None, reach)
}

/// [`row_shift`] over the columns `cols` says (`None`: all).
pub fn row_shift_in(a: &Image, b: &Image, rows: (u32, u32), cols: Option<&[bool]>, reach: f64) -> f64 {
    let la = luma(a);
    let lb = luma(b);
    let w = a.width as usize;
    let margin = reach.ceil() as usize + 2;
    let at = |l: &[f32], x: f64, y: usize| -> f32 {
        let fx = x - 0.5;
        let x0 = fx.floor().max(0.0) as usize;
        let t = (fx - x0 as f64) as f32;
        let g = |x: usize| l.get(y * w + x.min(w - 1)).copied().unwrap_or(0.0);
        g(x0) * (1.0 - t) + g(x0 + 1) * t
    };
    let cost = |s: f64| -> f64 {
        let mut e = 0.0f64;
        for y in rows.0 as usize..(rows.1 as usize).min(a.height as usize) {
            for x in (margin..w.saturating_sub(margin)).filter(|x| cols.is_none_or(|c| c.get(*x).copied().unwrap_or(false))) {
                let d = lb[y * w + x] - at(&la, x as f64 + 0.5 - s, y);
                e += f64::from(d * d);
            }
        }
        e
    };
    let best = |lo: f64, hi: f64, step: f64| -> f64 {
        let n = ((hi - lo) / step).round() as i64;
        (0..=n).map(|i| lo + i as f64 * step).map(|s| (cost(s), s)).fold((f64::INFINITY, 0.0), |a, b| if b.0 < a.0 { b } else { a }).1
    };
    let coarse = best(-reach, reach, 0.25);
    best(coarse - 0.25, coarse + 0.25, 0.01)
}

fn variance(v: &[f64]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    let m = v.iter().sum::<f64>() / v.len() as f64;
    v.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / v.len() as f64
}

/// STUTTER_V1 of the frames `seq`: the subject's (red centroid) and the
/// background's (rows `bg_rows`) displacement variance, averaged.
pub fn stutter(seq: &[Image], bg_rows: (u32, u32)) -> Result<f64, String> {
    let mut subject = vec![];
    let mut bg = vec![];
    for w in seq.windows(2) {
        same_size(&w[0], &w[1])?;
        if let (Some(a), Some(b)) = (red_centroid(&w[0]), red_centroid(&w[1])) {
            subject.push((b[0] - a[0]).hypot(b[1] - a[1]) * (b[0] - a[0]).signum());
        }
        bg.push(row_shift(&w[0], &w[1], bg_rows, 4.0));
    }
    Ok((variance(&subject) + variance(&bg)) / 2.0)
}

// ---------------------------------------------------------------- drawn cadence

/// DRAWN_CADENCE_V1's definition.
pub const DRAWN_CADENCE_V1: &str = "drawn-cadence-v1: for the ground-truth drawn region (the red subject), the share of output frames after the first whose subject differs from the previous frame's once the ground-truth camera move between them is undone (the mean absolute difference of the 5 x 5 box-blurred luma over the subject's core, 4 px in from its edge, above 0.002), against the share of them that start a new source drawing; and the camera regions' stutter: the population variance of the frame-to-frame shift of the rows above the subject (px^2), over the columns no drawn region's mask reaches there (and over the whole rows)";

/// A frame's change of the subject counts above this (DRAWN_CADENCE_V1): a held
/// drawing moved by the camera measures below 0.0005, a new drawing 0.016 and more, Smooth's
/// morph 0.003 to 0.006 a frame.
pub const DRAWN_CHANGED: f64 = 0.002;

/// `img`'s luma box-blurred over `r` pixels each way (clamped at the edges).
fn blurred_luma(img: &Image, r: i64) -> Vec<f32> {
    let l = luma(img);
    let (w, h) = (i64::from(img.width), i64::from(img.height));
    (0..w * h)
        .into_par_iter()
        .map(|i| {
            let (x, y) = (i % w, i / w);
            let (mut s, mut n) = (0.0f32, 0.0f32);
            for dy in -r..=r {
                for dx in -r..=r {
                    let (xx, yy) = ((x + dx).clamp(0, w - 1), (y + dy).clamp(0, h - 1));
                    s += l[(yy * w + xx) as usize];
                    n += 1.0;
                }
            }
            s / n
        })
        .collect()
}

/// DRAWN_CADENCE_V1's per-frame changes of the frames `seq` shown at the source
/// positions `positions` of a clip whose camera pans `pan` px a source frame to the left: for each
/// frame after the first, the subject's mean blurred-luma difference against the frame before
/// with the pan between them undone (0 where the subject has no core in both).
pub fn drawn_changes(seq: &[Image], positions: &[f64], pan: f64) -> Result<Vec<f64>, String> {
    if seq.len() != positions.len() {
        return Err(format!("{} frames for {} positions", seq.len(), positions.len()));
    }
    let core = |img: &Image, x: i64, y: i64| {
        [(0, 0), (-4, 0), (4, 0), (0, -4), (0, 4)].iter().all(|(dx, dy)| {
            let (xx, yy) = (x + dx, y + dy);
            xx >= 0 && yy >= 0 && xx < i64::from(img.width) && yy < i64::from(img.height) && redness(img.get(xx, yy)) > 0.15
        })
    };
    let mut out = vec![];
    for (i, pair) in seq.windows(2).enumerate() {
        let (a, b) = (&pair[0], &pair[1]);
        same_size(a, b)?;
        let shift = pan * (positions[i + 1] - positions[i]);
        let (la, lb) = (blurred_luma(a, 2), blurred_luma(b, 2));
        let w = i64::from(a.width);
        let at = |l: &[f32], x: f64, y: i64| -> f32 {
            let x0 = x.floor().clamp(0.0, (w - 1) as f64) as i64;
            let t = (x - x0 as f64).clamp(0.0, 1.0) as f32;
            let g = |x: i64| l.get((y * w + x.min(w - 1)) as usize).copied().unwrap_or(0.0);
            g(x0) * (1.0 - t) + g(x0 + 1) * t
        };
        let (mut s, mut n) = (0.0f64, 0usize);
        for y in 0..i64::from(a.height) {
            for x in 0..w {
                // Where the pixel of `b` was in `a`: `shift` px to the right.
                let xa = x as f64 + shift;
                if !core(b, x, y) || !core(a, xa.round() as i64, y) {
                    continue;
                }
                s += f64::from((lb[(y * w + x) as usize] - at(&la, xa, y)).abs());
                n += 1;
            }
        }
        out.push(if n == 0 { 0.0 } else { s / n as f64 });
    }
    Ok(out)
}

/// The background's part of STUTTER_V1: the variance of the shift of rows
/// `bg_rows` (over the columns `cols` says; `None`: all) from each frame of `seq` to the next.
pub fn bg_stutter(seq: &[Image], bg_rows: (u32, u32), cols: Option<&[bool]>) -> Result<f64, String> {
    let mut bg = vec![];
    for w in seq.windows(2) {
        same_size(&w[0], &w[1])?;
        bg.push(row_shift_in(&w[0], &w[1], bg_rows, cols, 4.0));
    }
    Ok(variance(&bg))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::retime_bench::synth::fnv;

    /// A hold or a cross-fade has no event flicker; a frame of neither drawing has.
    #[test]
    fn event_flicker_counts_what_is_in_neither_drawing() {
        let (a, b, x) = (Image::filled(4, 4, [0.2, 0.2, 0.2, 1.0]), Image::filled(4, 4, [0.6, 0.6, 0.6, 1.0]), Image::filled(4, 4, [0.0, 0.0, 0.0, 1.0]));
        let mid = effectcraft_raster::flow::mix(&a, &b, 0.5);
        assert_eq!(event_flicker(&[a.clone(), a.clone(), b.clone()], &[(0, 2)]).unwrap(), 0.0);
        assert!(event_flicker(&[a.clone(), mid, b.clone()], &[(0, 2)]).unwrap() < 1e-3);
        assert!((event_flicker(&[a.clone(), x, b.clone()], &[(0, 2)]).unwrap() - 0.4 * 255.0).abs() < 0.5);
        assert!(event_flicker(&[a], &[(0, 3)]).is_err());
        assert_eq!(event_flicker(&[], &[]).unwrap(), 0.0);
    }

    /// White with dark strokes: a diagonal, a ring and a horizontal bar.
    fn strokes(w: u32, h: u32, shift: f64) -> Image {
        let mut img = Image::filled(w, h, [0.9, 0.85, 0.8, 1.0]);
        for y in 0..h {
            for x in 0..w {
                let (fx, fy) = (x as f64 + 0.5 - shift, y as f64 + 0.5);
                let diag = (fx - fy).abs() < 1.2;
                let r = ((fx - 40.0).powi(2) + (fy - 24.0).powi(2)).sqrt();
                let ring = (r - 12.0).abs() < 1.0;
                let bar = (fy - 50.0).abs() < 1.0 && fx > 8.0 && fx < 56.0;
                if diag || ring || bar {
                    img.set(x, y, [0.08, 0.08, 0.1, 1.0]);
                }
            }
        }
        img
    }

    fn textured(w: u32, h: u32) -> Image {
        let mut img = Image::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let v = (((x * 7 + y * 13) % 17) as f32 / 17.0) * 0.6 + 0.2;
                img.set(x, y, [v, v * 0.9, 1.0 - v, 1.0]);
            }
        }
        img
    }

    #[test]
    fn identical_frames_are_perfect() {
        let a = textured(64, 48);
        assert_eq!(psnr(&a, &a).unwrap(), PSNR_CAP);
        assert!((ssim(&a, &a).unwrap() - 1.0).abs() < 1e-9);
        let f = vec![[1.5f32, -2.0]; 64 * 48];
        assert_eq!(epe(&f, &f, None).unwrap(), (0.0, 0.0));
        let small = textured(8, 8);
        assert!((ssim(&small, &small).unwrap() - 1.0).abs() < 1e-9, "smaller than one window");
        assert!(psnr(&a, &textured(64, 47)).is_err());
    }

    #[test]
    fn epe_skips_occlusions_and_counts_bad_pixels() {
        let gt = vec![[0.0f32, 0.0]; 4];
        let est = vec![[0.0, 0.0], [4.0, 0.0], [100.0, 0.0], [0.0, 1.0]];
        let occ = [false, false, true, false];
        let (m, bad) = epe(&est, &gt, Some(&occ)).unwrap();
        assert!((m - 5.0 / 3.0).abs() < 1e-9 && (bad - 1.0 / 3.0).abs() < 1e-9, "{m} {bad}");
    }

    /// The extractor is frozen: its output on a fixed stroke image hashes to a pinned value. A
    /// change here is a new metric version (LINES_V2), never a silent edit.
    #[test]
    fn lines_v1_is_frozen() {
        let m = lines(&strokes(64, 64, 0.0));
        let bytes: String = m.iter().map(|b| if *b { '1' } else { '0' }).collect();
        let on = m.iter().filter(|b| **b).count();
        assert!(on > 100 && on < 2000, "{on} line pixels");
        assert_eq!(fnv(&bytes), 104_530_421_887_026_248, "LINES_V1 moved: {on} line pixels");
    }

    #[test]
    fn a_doubled_stroke_raises_the_ghost_count() {
        let gt = strokes(64, 64, 0.0);
        let (c0, g0) = line_ghosting(&gt, &gt).unwrap();
        assert_eq!((c0, g0), (0.0, 0));
        // A 50 % mix of the strokes shifted by ±5 px: a double exposure.
        let (l, r) = (strokes(64, 64, -5.0), strokes(64, 64, 5.0));
        let ghost = effectcraft_raster::flow::mix(&l, &r, 0.5);
        let (c1, g1) = line_ghosting(&ghost, &gt).unwrap();
        assert!(g1 > 20 && c1 > 1.0, "ghosts {g1}, chamfer {c1}");
    }

    #[test]
    fn a_mushy_fill_raises_the_palette_error() {
        // Two flat halves (red | blue); the GT and sources are the same picture.
        let mut a = Image::new(64, 32);
        for y in 0..32 {
            for x in 0..64 {
                a.set(x, y, if x < 32 { [0.9, 0.2, 0.2, 1.0] } else { [0.2, 0.3, 0.9, 1.0] });
            }
        }
        assert_eq!(palette(&a, &a, &a, &a).unwrap(), 0.0);
        // Mush: the red half turns purple (a mix of the two fills).
        let mut mush = a.clone();
        for y in 0..32 {
            for x in 0..32 {
                mush.set(x, y, [0.55, 0.25, 0.55, 1.0]);
            }
        }
        let e = palette(&mush, &a, &a, &a).unwrap();
        assert!(e > 0.3, "{e}");
    }

    #[test]
    fn a_static_sequence_has_no_flicker() {
        let a = textured(64, 48);
        assert_eq!(flicker(&[&a, &a, &a]).unwrap(), 0.0);
        let b = strokes(64, 48, 3.0);
        assert!(flicker(&[&a, &b]).unwrap() > 0.0);
    }

    #[test]
    fn distance_transform_is_exact() {
        let (w, h) = (7, 5);
        let mut m = vec![false; w * h];
        m[2 * w + 3] = true;
        let d = distance(&m, w, h);
        assert_eq!(d[2 * w + 3], 0.0);
        assert!((d[0] - (9.0f32 + 4.0).sqrt()).abs() < 1e-6);
        assert!(distance(&[false; 4], 2, 2).iter().all(|v| v.is_infinite()));
    }

    #[test]
    fn occlusion_f1_counts() {
        assert_eq!(occlusion_f1(&[false; 3], &[false; 3]).unwrap(), 1.0);
        assert!((occlusion_f1(&[true, true, false], &[true, false, true]).unwrap() - 0.5).abs() < 1e-9);
    }

    /// Precision, recall and F1 agree on a hand-made mask pair.
    #[test]
    fn occlusion_pr_counts() {
        // tp 2, fp 1, fn 3.
        let pred = [true, true, true, false, false, false, false];
        let gt = [true, true, false, true, true, true, false];
        let (p, r) = occlusion_pr(&pred, &gt).unwrap();
        assert!((p - 2.0 / 3.0).abs() < 1e-12 && (r - 0.4).abs() < 1e-12, "{p} {r}");
        let f1 = occlusion_f1(&pred, &gt).unwrap();
        assert!((f1 - 2.0 * p * r / (p + r)).abs() < 1e-12, "{f1}");
        assert_eq!(occlusion_pr(&[false; 3], &[false; 3]).unwrap(), (1.0, 1.0));
        assert_eq!(occlusion_pr(&[false, false], &[true, false]).unwrap(), (1.0, 0.0));
        assert!(occlusion_pr(&[true], &[true, false]).is_err());
    }

    /// Two segments shifted 2 px: the right pairs score 1, swapped ones 0, a lone
    /// right pair half the recall.
    #[test]
    fn segment_match_accuracy_and_recall() {
        let (w, h) = (32usize, 16usize);
        let lab = |x: usize| if x < w / 2 { 0u32 } else { 1 };
        let la: Vec<u32> = (0..w * h).map(|i| lab(i % w)).collect();
        let lb: Vec<u32> = (0..w * h).map(|i| if i % w < 2 { u32::MAX } else { lab((i % w) - 2) }).collect();
        let gt = vec![[2.0f32, 0.0]; w * h];
        assert_eq!(segment_matches(&la, &lb, w, &[(0, 0), (1, 1)], &gt, None).unwrap(), (1.0, 1.0));
        assert_eq!(segment_matches(&la, &lb, w, &[(0, 1), (1, 0)], &gt, None).unwrap(), (0.0, 0.0));
        assert_eq!(segment_matches(&la, &lb, w, &[(0, 0)], &gt, None).unwrap(), (1.0, 0.5));
        assert!(segment_matches(&la, &lb[1..], w, &[], &gt, None).is_err());
    }
}

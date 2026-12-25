//! The **warp detector** (FLOW §4.4 item 1):
//! how badly a drawing pair's field bends the drawing, per pixel ([`Evidence`]), per segment
//! ([`SegWarp`]) and for the pair ([`WarpScore`], 0..1). Auto Rigidity ([`crate::rigidity`])
//! repairs the segments it flags; Flow Retime shows the score as red ticks on the drawing strip
//! and the evidence as Show ▸ Warp.
//!
//! **Per pixel** (A's grid, the forward field `fw`):
//! - **fold-over**: the Jacobian of `x ↦ x + fw(x)` (central differences of the 4-neighbours,
//!   edges clamped) has `det ≤ 0`; **extreme shear**: `det > 0` and its singular values' ratio
//!   above [`WarpOpts::shear`]. Both only in a segment's **interior** (the pixel and its four
//!   neighbours in one segment): motion boundaries are lines, where a fold is a cel crossing
//!   another, not a warp.
//! - **forward-backward error** (the round trip `e = |w + bw(x + w)|`), computed here from
//!   `fw` / `bw` with Sundaram's plain threshold `L = 0.01 (|w|² + |ŵ|²) + 0.5`:
//!   `clamp((e² / L − 1) / 3, 0, 1)` (full at four times the threshold; 0 where `x + w` leaves the
//!   frame). It never reads the occlusion masks (`occ_fw` / `occ_bw`, whose rule Tracking Prep ▸
//!   Lines makes stricter), so a pair's score is the same under either rule.
//! - **background dragged by the subject**: the global motion `H` is a RANSAC homography over the
//!   field's own confident samples (`conf > 0.5`, a fixed seed; identity when there is none). A
//!   segment whose pixels move with `H` (within 1 px) over at least [`WarpOpts::agree`] of its
//!   area is **background-like**; a pixel of a segment that isn't, leaving `H` by more than
//!   [`WarpOpts::fast_px`], is **fast foreground**; a background-like pixel within
//!   [`WarpOpts::drag_radius`] of fast foreground that leaves `H` by more than
//!   [`WarpOpts::drag_px`] is **dragged** (a lamp post bending with a passing cel).
//!
//! **Per segment** (A's segments of at least [`WarpOpts::min_area`] pixels): the shares of its
//! (interior) pixels with each evidence (the round trip only for a matched segment, over its
//! pixels that land on the match: elsewhere a failed round trip is an occlusion), and for a segment matched to one of B's (the pairs)
//! its **deformation** beyond the match: the share of its pixels landing outside the matched
//! segment (2 px tolerance), the share of the matched segment no landing reaches (1 px), and the
//! change of area (the interior's mean `det J` against the match's area ratio) and shape (the landed pixels' covariance
//! against the match's) — and the residual (px RMS) of its flow from the affine fitted to it, which
//! counts only as far as the shape disagrees (a segment that really deforms, a wave, lands on its
//! match and stays low). Its score is the weighted maximum ([`WarpOpts::weights`]), each share
//! full at [`WarpOpts::full`], times its significance (`area / (16 · min_area)`, at most 1).
//!
//! **Per pair**: the largest segment score, or the **broken line continuity** if larger: the share
//! of the links along A's strokes (8-neighbours on the thinned line map) that the field stretches
//! beyond [`WarpOpts::line_stretch`] × their length (the stroke breaks in the in-between), full at
//! [`WarpOpts::line_full`]. The weights are recorded in the cache key ([`WarpOpts::hash`]);
//! The retime bench tunes them.
//!
//! Deterministic: maps gathered by index, sums over fixed row chunks added in order, a fixed
//! RANSAC seed, a sequential distance transform.

use std::sync::atomic::{AtomicBool, Ordering};

use effectcraft_track::fit::{Model, least_squares, ransac};
use effectcraft_track::solve::Homography;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::field::{FlowField, sample};
use crate::matching::Pair;
use crate::segments::{LINE, Segments};

/// Bumped by any change that moves a warp score or the evidence (part of every key that holds one).
pub const WARP_VERSION: u32 = 1;

/// RANSAC's fixed seed for the global motion.
const SEED: u64 = 0x1280_5EED;

/// Rows per accumulation chunk (sums are added chunk by chunk, in order).
const CHUNK_ROWS: usize = 16;

/// The detector's settings (see the module docs).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct WarpOpts {
    /// Singular-value ratio of the Jacobian above which a pixel is sheared.
    pub shear: f32,
    /// How near (px) fast foreground a dragged pixel is.
    pub drag_radius: f32,
    /// How far (px) a dragged pixel leaves the global motion.
    pub drag_px: f32,
    /// How far (px) a fast foreground pixel leaves the global motion.
    pub fast_px: f32,
    /// The share of a segment moving with the global motion that makes it background-like.
    pub agree: f32,
    /// The share of a segment's pixels at which an evidence counts fully.
    pub full: f32,
    /// A centre-line link stretched beyond this many times its length breaks.
    pub line_stretch: f32,
    /// The share of broken line links at which the line term counts fully.
    pub line_full: f32,
    /// Smaller segments are not scored.
    pub min_area: u32,
    /// Weights of fold-over, shear, forward-backward error, drag, deformation and broken lines.
    pub weights: [f32; 6],
}

impl Default for WarpOpts {
    fn default() -> Self {
        WarpOpts {
            shear: 3.0,
            drag_radius: 24.0,
            drag_px: 2.0,
            fast_px: 4.0,
            agree: 0.6,
            full: 0.25,
            line_stretch: 3.0,
            line_full: 0.05,
            min_area: 64,
            weights: [1.0, 0.8, 0.3, 1.0, 1.0, 0.6],
        }
    }
}

impl WarpOpts {
    /// Every setting and [`WARP_VERSION`] as `(name, bits)`, in order (cache keys).
    pub fn fields(&self) -> Vec<(&'static str, u64)> {
        let f = |v: f32| u64::from(v.to_bits());
        let mut v = vec![
            ("version", u64::from(WARP_VERSION)),
            ("shear", f(self.shear)),
            ("dragRadius", f(self.drag_radius)),
            ("dragPx", f(self.drag_px)),
            ("fastPx", f(self.fast_px)),
            ("agree", f(self.agree)),
            ("full", f(self.full)),
            ("lineStretch", f(self.line_stretch)),
            ("lineFull", f(self.line_full)),
            ("minArea", u64::from(self.min_area)),
        ];
        const W: [&str; 6] = ["wFold", "wShear", "wFb", "wDrag", "wDeform", "wLines"];
        v.extend(W.iter().zip(self.weights).map(|(n, w)| (*n, f(w))));
        v
    }

    /// FNV-1a 64 of [`fields`](Self::fields) (stable across builds).
    pub fn hash(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mut eat = |b: u8| {
            h ^= b as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        };
        for (name, bits) in self.fields() {
            name.bytes().for_each(&mut eat);
            eat(0);
            bits.to_le_bytes().into_iter().for_each(&mut eat);
        }
        h
    }
}

/// Per-pixel warp evidence on A's grid (see the module docs).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Evidence {
    pub w: usize,
    pub h: usize,
    pub fold: Vec<bool>,
    pub shear: Vec<bool>,
    /// The forward-backward excess, 0..1.
    pub fb: Vec<f32>,
    pub dragged: Vec<bool>,
    /// The global motion the drag is measured against (A → B).
    pub motion: Homography,
    /// Per segment of A (by id): background-like.
    pub background: Vec<bool>,
}

impl Evidence {
    /// Pixel `i`'s evidence as one value in 0..1 (Show ▸ Warp's heatmap): 1 for a fold, a shear or
    /// a drag, else half the forward-backward excess.
    pub fn heat(&self, i: usize) -> f32 {
        let hard = self.fold.get(i).copied().unwrap_or(false) || self.shear.get(i).copied().unwrap_or(false) || self.dragged.get(i).copied().unwrap_or(false);
        if hard { 1.0 } else { 0.5 * self.fb.get(i).copied().unwrap_or(0.0) }
    }
}

/// One segment's warp (shares of its pixels; see the module docs).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SegWarp {
    /// A's segment id.
    pub id: u32,
    pub area: u32,
    /// B's segment it is matched to.
    pub matched: Option<u32>,
    pub background: bool,
    pub fold: f32,
    pub shear: f32,
    pub fb: f32,
    pub drag: f32,
    /// Deformation beyond the match, 0..1 (0 unmatched).
    pub deform: f32,
    /// Share of its pixels landing outside its match (0 unmatched).
    pub miss: f32,
    /// RMS (px) of its flow from the affine fitted to it.
    pub residual: f32,
    /// Its score, 0..1 (significance included).
    pub score: f32,
}

/// A pair's warp score.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct WarpScore {
    /// 0..1.
    pub score: f32,
    /// The broken line continuity term (weighted), 0..1.
    pub lines: f32,
    /// Every scored segment of A, by id order.
    pub segments: Vec<SegWarp>,
    /// The worst segments' ids (score above 0.1, worst first, at most 8).
    pub worst: Vec<u32>,
}

/// The vector of `v` at pixel `(x, y)` clamped to the grid.
#[inline]
fn at(v: &[[f32; 2]], w: usize, h: usize, x: i64, y: i64) -> [f32; 2] {
    let (x, y) = (x.clamp(0, w as i64 - 1) as usize, y.clamp(0, h as i64 - 1) as usize);
    v[y * w + x]
}

/// The Jacobian of `x ↦ x + v(x)` at pixel `(x, y)`: `[a, b, c, d]` (row-major), central
/// differences of the 4-neighbours, edges clamped.
#[inline]
pub fn jacobian(v: &[[f32; 2]], w: usize, h: usize, x: usize, y: usize) -> [f32; 4] {
    let (x, y) = (x as i64, y as i64);
    let (l, r) = (at(v, w, h, x - 1, y), at(v, w, h, x + 1, y));
    let (u, d) = (at(v, w, h, x, y - 1), at(v, w, h, x, y + 1));
    let (ux, vx) = (0.5 * (r[0] - l[0]), 0.5 * (r[1] - l[1]));
    let (uy, vy) = (0.5 * (d[0] - u[0]), 0.5 * (d[1] - u[1]));
    [1.0 + ux, uy, vx, 1.0 + vy]
}

/// Fold-over and extreme shear of a Jacobian `j` with shear threshold `ratio` (in f32, as on the
/// GPU's `ofl_jac`).
#[inline]
pub fn fold_shear(j: [f32; 4], ratio: f32) -> (bool, bool) {
    let [a, b, c, d] = j;
    let det = a * d - b * c;
    if !det.is_finite() {
        return (false, false);
    }
    if det <= 0.0 {
        return (true, false);
    }
    // σ₁² + σ₂² = ‖J‖², σ₁ σ₂ = det: σ₁ / σ₂ > r ⇔ ‖J‖² > det (r + 1 / r).
    let f2 = a * a + b * b + c * c + d * d;
    (false, f2 > det * (ratio + 1.0 / ratio))
}

/// Every pixel's [`interior`] flag (the GPU's `ofl_jac` input).
pub fn interior_mask(labels: &[u32], w: usize, h: usize) -> Vec<bool> {
    if labels.len() != w * h {
        return vec![false; labels.len()];
    }
    (0..w * h).map(|i| interior(labels, w, h, i)).collect()
}

/// Pixel `i` and its 4-neighbours (inside the frame) belong to one segment.
#[inline]
fn interior(labels: &[u32], w: usize, h: usize, i: usize) -> bool {
    let l = labels[i];
    if l == LINE {
        return false;
    }
    let (x, y) = (i % w, i / w);
    (x == 0 || labels[i - 1] == l) && (x + 1 >= w || labels[i + 1] == l) && (y == 0 || labels[i - w] == l) && (y + 1 >= h || labels[i + w] == l)
}

/// The global motion from the field's own confident samples (identity when there is none).
pub fn field_motion(f: &FlowField) -> Homography {
    let (w, h) = (f.w, f.h);
    let n = w * h;
    if n == 0 || f.fw.len() != n || f.conf.len() != n {
        return Homography::IDENTITY;
    }
    let step = ((n as f64 / 3000.0).sqrt().ceil() as usize).max(4);
    let (mut src, mut dst) = (vec![], vec![]);
    for y in (step / 2..h).step_by(step) {
        for x in (step / 2..w).step_by(step) {
            let i = y * w + x;
            let v = f.fw[i];
            if f.conf[i] > 0.5 && v[0].is_finite() && v[1].is_finite() {
                let p = [x as f64 + 0.5, y as f64 + 0.5];
                src.push(p);
                dst.push([p[0] + f64::from(v[0]), p[1] + f64::from(v[1])]);
            }
        }
    }
    if src.len() < 12 {
        return Homography::IDENTITY;
    }
    match ransac(Model::Homography, &src, &dst, 1.0, 500, SEED) {
        Some(fit) if fit.inlier_count() * 10 >= src.len() * 3 && fit.inlier_count() >= 12 => fit.h,
        _ => Homography::IDENTITY,
    }
}

/// `p` under `m` minus `p` (0 when not finite).
#[inline]
pub fn motion_at(m: &Homography, p: [f64; 2]) -> [f32; 2] {
    let q = m.apply(p);
    let v = [(q[0] - p[0]) as f32, (q[1] - p[1]) as f32];
    if v[0].is_finite() && v[1].is_finite() { v } else { [0.0; 2] }
}

/// Distances (px, Euclidean between pixel centres, a two-pass vector propagation) of every pixel
/// to the nearest `true` pixel of `mask`, and that pixel's index (`u32::MAX`, distance infinite:
/// none). Sequential, so the same on any thread count.
pub fn nearest(mask: &[bool], w: usize, h: usize) -> (Vec<f32>, Vec<u32>) {
    let n = w * h;
    let mut src = vec![u32::MAX; n];
    let mut dist = vec![f32::INFINITY; n];
    if mask.len() != n || n == 0 || u32::try_from(n).is_err() {
        return (dist, src);
    }
    for (i, m) in mask.iter().enumerate() {
        if *m {
            src[i] = i as u32;
            dist[i] = 0.0;
        }
    }
    let d2 = |i: usize, s: u32| -> f32 {
        let s = s as usize;
        let (dx, dy) = ((i % w) as f32 - (s % w) as f32, (i / w) as f32 - (s / w) as f32);
        (dx * dx + dy * dy).sqrt()
    };
    let relax = |i: usize, j: usize, src: &mut [u32], dist: &mut [f32]| {
        let s = src[j];
        if s == u32::MAX {
            return;
        }
        let d = d2(i, s);
        if d < dist[i] {
            dist[i] = d;
            src[i] = s;
        }
    };
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            if x > 0 {
                relax(i, i - 1, &mut src, &mut dist);
            }
            if y > 0 {
                relax(i, i - w, &mut src, &mut dist);
                if x > 0 {
                    relax(i, i - w - 1, &mut src, &mut dist);
                }
                if x + 1 < w {
                    relax(i, i - w + 1, &mut src, &mut dist);
                }
            }
        }
    }
    for y in (0..h).rev() {
        for x in (0..w).rev() {
            let i = y * w + x;
            if x + 1 < w {
                relax(i, i + 1, &mut src, &mut dist);
            }
            if y + 1 < h {
                relax(i, i + w, &mut src, &mut dist);
                if x + 1 < w {
                    relax(i, i + w + 1, &mut src, &mut dist);
                }
                if x > 0 {
                    relax(i, i + w - 1, &mut src, &mut dist);
                }
            }
        }
    }
    (dist, src)
}

/// Sums over fixed row chunks of `f(y, acc)` added in chunk order: `zero()` per chunk, `add`
/// folds one into another.
fn chunked<T: Send>(h: usize, zero: impl Fn() -> T + Sync, f: impl Fn(usize, &mut T) + Sync, add: impl Fn(&mut T, T)) -> T {
    let parts: Vec<T> = (0..h.div_ceil(CHUNK_ROWS))
        .into_par_iter()
        .map(|c| {
            let mut acc = zero();
            for y in c * CHUNK_ROWS..((c + 1) * CHUNK_ROWS).min(h) {
                f(y, &mut acc);
            }
            acc
        })
        .collect();
    let mut out = zero();
    for p in parts {
        add(&mut out, p);
    }
    out
}

/// The per-pixel evidence of `f` with A's segments `sa` (see the module docs). Labels of another
/// size: the whole frame is one segment.
pub fn evidence(f: &FlowField, sa: &Segments, opts: &WarpOpts) -> Evidence {
    let (w, h) = (f.w, f.h);
    let n = w * h;
    let motion = field_motion(f);
    if n == 0 || f.fw.len() != n || f.bw.len() != n {
        return Evidence { w, h, fold: vec![false; n], shear: vec![false; n], fb: vec![0.0; n], dragged: vec![false; n], motion, background: vec![] };
    }
    let one;
    let labels: &[u32] = if sa.labels.len() == n && (sa.w, sa.h) == (w, h) {
        &sa.labels
    } else {
        one = vec![0u32; n];
        &one
    };
    let segs = if labels.as_ptr() == sa.labels.as_ptr() { sa.segments.len() } else { 1 };
    // Fold / shear in segment interiors; the round trip; the departure from the global motion.
    let px: Vec<(bool, bool, f32, f32)> = (0..n)
        .into_par_iter()
        .map(|i| {
            let (x, y) = (i % w, i / w);
            let (fold, shear) = if interior(labels, w, h, i) { fold_shear(jacobian(&f.fw, w, h, x, y), opts.shear) } else { (false, false) };
            let p = [x as f64 + 0.5, y as f64 + 0.5];
            let v = f.fw[i];
            let (qx, qy) = (p[0] + f64::from(v[0]), p[1] + f64::from(v[1]));
            let inside = (0.0..w as f64).contains(&qx) && (0.0..h as f64).contains(&qy);
            let fb = if inside {
                let b = sample(&f.bw, w, h, qx, qy);
                let e2 = (v[0] + b[0]).powi(2) + (v[1] + b[1]).powi(2);
                let limit = 0.01 * (v[0] * v[0] + v[1] * v[1] + b[0] * b[0] + b[1] * b[1]) + 0.5;
                let x = (e2 / limit - 1.0) / 3.0;
                if x.is_finite() { x.clamp(0.0, 1.0) } else { 0.0 }
            } else {
                0.0
            };
            let g = motion_at(&motion, p);
            let dev = (v[0] - g[0]).hypot(v[1] - g[1]);
            (fold, shear, fb, if dev.is_finite() { dev } else { f32::INFINITY })
        })
        .collect();
    // Background-like segments: moving with the global motion over most of their area.
    let counts = chunked(
        h,
        || vec![[0u64; 2]; segs],
        |y, acc| {
            for x in 0..w {
                let i = y * w + x;
                if let Some(c) = acc.get_mut(labels[i] as usize) {
                    c[0] += 1;
                    c[1] += u64::from(px[i].3 <= 1.0);
                }
            }
        },
        |a, b| a.iter_mut().zip(b).for_each(|(s, t)| (s[0], s[1]) = (s[0] + t[0], s[1] + t[1])),
    );
    let background: Vec<bool> = counts.iter().map(|c| c[0] >= u64::from(opts.min_area) && c[1] as f64 >= f64::from(opts.agree) * c[0] as f64).collect();
    let bg = |l: u32| background.get(l as usize).copied().unwrap_or(false);
    let fast: Vec<bool> = (0..n).map(|i| !bg(labels[i]) && px[i].3 > opts.fast_px).collect();
    let (dist, _) = nearest(&fast, w, h);
    let dragged: Vec<bool> = (0..n).map(|i| bg(labels[i]) && px[i].3 > opts.drag_px && dist[i] <= opts.drag_radius).collect();
    let (mut fold, mut shear, mut fb) = (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
    for p in &px {
        fold.push(p.0);
        shear.push(p.1);
        fb.push(p.2);
    }
    Evidence { w, h, fold, shear, fb, dragged, motion, background }
}

/// Per-segment sums of the score pass.
#[derive(Clone, Default)]
struct Acc {
    px: u64,
    interior: u64,
    fold: u64,
    shear: u64,
    drag: u64,
    fb: f64,
    /// Landings inside the frame, and those outside the match.
    landed: u64,
    miss: u64,
    /// Σ 1, x, y, x², xy, y² of the landed positions (matched segments).
    mom: [f64; 6],
    det: f64,
}

/// B's covariance of segment `s` (px²): `[σxx, σxy, σyy]`.
fn covariance(sb: &Segments, s: u32) -> Option<[f64; 3]> {
    let g = sb.segments.get(s as usize)?;
    let k = f64::from(g.area);
    Some([g.moments[0] * k, g.moments[1] * k, g.moments[2] * k])
}

/// The RMS residual (px) of `fw` over A's segment `id` from the affine fitted to it (at most 1024
/// samples, every k-th pixel in scan order).
fn residual(f: &FlowField, labels: &[u32], id: u32, area: u32) -> f32 {
    let w = f.w;
    let k = (area as usize).div_ceil(1024).max(1);
    let (mut src, mut dst) = (vec![], vec![]);
    let mut seen = 0usize;
    for (i, l) in labels.iter().enumerate() {
        if *l != id {
            continue;
        }
        if seen.is_multiple_of(k) {
            let p = [(i % w) as f64 + 0.5, (i / w) as f64 + 0.5];
            let v = f.fw[i];
            src.push(p);
            dst.push([p[0] + f64::from(v[0]), p[1] + f64::from(v[1])]);
        }
        seen += 1;
    }
    let Some(m) = least_squares(Model::Affine, &src, &dst) else { return 0.0 };
    let s: f64 = src
        .iter()
        .zip(&dst)
        .map(|(p, q)| {
            let r = m.apply(*p);
            (r[0] - q[0]).powi(2) + (r[1] - q[1]).powi(2)
        })
        .sum();
    let r = (s / src.len().max(1) as f64).sqrt() as f32;
    if r.is_finite() { r } else { 0.0 }
}

/// The scores of `f` with its evidence `ev`, A's and B's segments, the matched pairs (A → B ids)
/// and A's line map `lines_a` (a map of another size: no line term). See the module docs.
pub fn score(f: &FlowField, ev: &Evidence, sa: &Segments, sb: &Segments, pairs: &[Pair], lines_a: &[bool], opts: &WarpOpts) -> WarpScore {
    let (w, h) = (f.w, f.h);
    let n = w * h;
    if n == 0 || f.fw.len() != n || (ev.w, ev.h) != (w, h) || ev.fold.len() != n || sa.labels.len() != n || (sa.w, sa.h) != (w, h) {
        return WarpScore::default();
    }
    let labels = &sa.labels;
    let segs = sa.segments.len();
    let b_ok = sb.labels.len() == n && (sb.w, sb.h) == (w, h);
    let mut matched: Vec<Option<u32>> = vec![None; segs];
    if b_ok {
        for p in pairs {
            if let Some(m) = matched.get_mut(p.a as usize)
                && (p.b as usize) < sb.segments.len()
            {
                *m = Some(p.b);
            }
        }
    }
    // Whether B's segment `s` is within `r` px (Chebyshev) of the landing `(qx, qy)`.
    let near_b = |qx: f64, qy: f64, s: u32, r: i64| -> bool {
        let (cx, cy) = (qx.floor() as i64, qy.floor() as i64);
        (-r..=r).any(|dy| {
            (-r..=r).any(|dx| {
                let (x, y) = (cx + dx, cy + dy);
                x >= 0 && y >= 0 && x < w as i64 && y < h as i64 && sb.labels[y as usize * w + x as usize] == s
            })
        })
    };
    // B's pixels a landing of their match reaches (1 px).
    let hit: Vec<AtomicBool> = if b_ok { (0..n).map(|_| AtomicBool::new(false)).collect() } else { vec![] };
    let acc = chunked(
        h,
        || vec![Acc::default(); segs],
        |y, acc| {
            for x in 0..w {
                let i = y * w + x;
                let Some(a) = acc.get_mut(labels[i] as usize) else { continue };
                a.px += 1;
                if interior(labels, w, h, i) {
                    a.interior += 1;
                    a.fold += u64::from(ev.fold[i]);
                    a.shear += u64::from(ev.shear[i]);
                }
                a.drag += u64::from(ev.dragged[i]);
                let Some(m) = matched.get(labels[i] as usize).copied().flatten() else { continue };
                let v = f.fw[i];
                let (qx, qy) = (x as f64 + 0.5 + f64::from(v[0]), y as f64 + 0.5 + f64::from(v[1]));
                // The area change from the interior's Jacobians (at a border the differences straddle
                // another segment's motion).
                if interior(labels, w, h, i) {
                    let j = jacobian(&f.fw, w, h, x, y);
                    a.det += f64::from(j[0] * j[3] - j[1] * j[2]);
                }
                a.mom[0] += 1.0;
                a.mom[1] += qx;
                a.mom[2] += qy;
                a.mom[3] += qx * qx;
                a.mom[4] += qx * qy;
                a.mom[5] += qy * qy;
                if !((0.0..w as f64).contains(&qx) && (0.0..h as f64).contains(&qy)) {
                    continue;
                }
                a.landed += 1;
                let hits = near_b(qx, qy, m, 2);
                a.miss += u64::from(!hits);
                // The round trip counts where the pixel's surface is still there in B (it lands
                // on its match): elsewhere a failed round trip is an occlusion, not a warp.
                if hits {
                    a.fb += f64::from(ev.fb[i]);
                }
                let (cx, cy) = (qx.floor() as i64, qy.floor() as i64);
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        let (xx, yy) = (cx + dx, cy + dy);
                        if xx >= 0 && yy >= 0 && xx < w as i64 && yy < h as i64 {
                            let k = yy as usize * w + xx as usize;
                            if sb.labels[k] == m {
                                hit[k].store(true, Ordering::Relaxed);
                            }
                        }
                    }
                }
            }
        },
        |a, b| {
            for (s, t) in a.iter_mut().zip(b) {
                s.px += t.px;
                s.interior += t.interior;
                s.fold += t.fold;
                s.shear += t.shear;
                s.drag += t.drag;
                s.fb += t.fb;
                s.landed += t.landed;
                s.miss += t.miss;
                s.det += t.det;
                for k in 0..6 {
                    s.mom[k] += t.mom[k];
                }
            }
        },
    );
    // B's segments' reached pixels.
    let mut reached = vec![0u64; if b_ok { sb.segments.len() } else { 0 }];
    for (k, hk) in hit.iter().enumerate() {
        if hk.load(Ordering::Relaxed)
            && let Some(r) = reached.get_mut(sb.labels[k] as usize)
        {
            *r += 1;
        }
    }
    let full = opts.full.max(1e-6);
    let share = |c: u64, of: u64| if of == 0 { 0.0 } else { (c as f64 / of as f64) as f32 };
    let k = |s: f32| (s / full).clamp(0.0, 1.0);
    let [wf, ws, wb, wd, wm, wl] = opts.weights;
    let mut out: Vec<SegWarp> = vec![];
    for (id, a) in acc.iter().enumerate() {
        let Some(seg) = sa.segments.get(id) else { continue };
        if seg.area < opts.min_area || a.px == 0 {
            continue;
        }
        let id = id as u32;
        let m = matched.get(id as usize).copied().flatten();
        let (fold, shear) = (share(a.fold, a.interior), share(a.shear, a.interior));
        let (fb, drag) = ((a.fb / a.landed.max(1) as f64) as f32, share(a.drag, a.px));
        let (mut deform, mut miss, mut res) = (0.0f32, 0.0f32, 0.0f32);
        if let (Some(m), Some(cb)) = (m, m.and_then(|m| covariance(sb, m))) {
            let area_b = sb.segments.get(m as usize).map_or(0, |s| s.area);
            miss = share(a.miss, a.landed);
            let gap = 1.0 - share(reached.get(m as usize).copied().unwrap_or(0), u64::from(area_b));
            let nm = a.mom[0].max(1.0);
            let (mx, my) = (a.mom[1] / nm, a.mom[2] / nm);
            let cl = [a.mom[3] / nm - mx * mx, a.mom[4] / nm - mx * my, a.mom[5] / nm - my * my];
            let fro = |c: [f64; 3]| (c[0] * c[0] + 2.0 * c[1] * c[1] + c[2] * c[2]).sqrt();
            let dshape = fro([cl[0] - cb[0], cl[1] - cb[1], cl[2] - cb[2]]) / fro(cb).max(1.0);
            // The interior's mean area scale against the match's area ratio.
            let scale = a.det / a.interior.max(1) as f64;
            let expect = f64::from(area_b) / f64::from(seg.area.max(1));
            let darea = if scale > 0.0 && expect > 0.0 {
                (scale / expect).ln().abs()
            } else if a.interior == 0 {
                0.0
            } else {
                1.0
            };
            let shape = (dshape.max(darea) as f32).clamp(0.0, 1.0);
            res = residual(f, labels, id, seg.area);
            let res_n = (res / (0.05 * (seg.area as f32).sqrt()).max(2.0)).clamp(0.0, 1.0);
            let disagree = miss.max(gap);
            deform = disagree.max(0.5 * shape).max(res_n * disagree).clamp(0.0, 1.0);
            if !deform.is_finite() {
                deform = 0.0;
            }
        }
        let raw = (wf * k(fold)).max(ws * k(shear)).max(wb * k(fb)).max(wd * k(drag)).max(wm * deform);
        let sig = (seg.area as f32 / (16.0 * opts.min_area.max(1) as f32)).min(1.0);
        let background = ev.background.get(id as usize).copied().unwrap_or(false);
        out.push(SegWarp {
            id,
            area: seg.area,
            matched: m,
            background,
            fold,
            shear,
            fb,
            drag,
            deform,
            miss,
            residual: res,
            score: (raw * sig).clamp(0.0, 1.0),
        });
    }
    // Broken line continuity: links along the strokes' centre lines (the thinned line map), never
    // across a stroke.
    let lines = if lines_a.len() == n {
        let centre = crate::line_layer::thin(lines_a, w, h);
        let (links, broken) = chunked(
            h,
            || (0u64, 0u64),
            |y, c| {
                for x in 0..w {
                    let i = y * w + x;
                    if !centre[i] {
                        continue;
                    }
                    let v = f.fw[i];
                    let next = [
                        (x + 1 < w).then(|| (i + 1, [1.0f32, 0.0])),
                        (y + 1 < h).then(|| (i + w, [0.0, 1.0])),
                        (x + 1 < w && y + 1 < h).then(|| (i + w + 1, [1.0, 1.0])),
                        (x > 0 && y + 1 < h).then(|| (i + w - 1, [-1.0, 1.0])),
                    ];
                    for (j, d) in next.into_iter().flatten() {
                        if !centre[j] {
                            continue;
                        }
                        let u = f.fw[j];
                        let len = (d[0] + u[0] - v[0]).hypot(d[1] + u[1] - v[1]);
                        let base = d[0].hypot(d[1]);
                        c.0 += 1;
                        c.1 += u64::from(len > opts.line_stretch * base || len.is_nan());
                    }
                }
            },
            |a, b| (a.0, a.1) = (a.0 + b.0, a.1 + b.1),
        );
        wl * (share(broken, links) / opts.line_full.max(1e-6)).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let seg_max = out.iter().map(|s| s.score).fold(0.0f32, f32::max);
    let mut worst: Vec<&SegWarp> = out.iter().filter(|s| s.score > 0.1).collect();
    worst.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.id.cmp(&b.id)));
    let worst = worst.into_iter().take(8).map(|s| s.id).collect();
    WarpScore { score: seg_max.max(lines).clamp(0.0, 1.0), lines, segments: out, worst }
}

/// [`evidence`] and [`score`] in one call.
pub fn detect(f: &FlowField, sa: &Segments, sb: &Segments, pairs: &[Pair], lines_a: &[bool], opts: &WarpOpts) -> (Evidence, WarpScore) {
    let ev = evidence(f, sa, opts);
    let s = score(f, &ev, sa, sb, pairs, lines_a, opts);
    (ev, s)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::matching::tests::{at as seg_at, cel_frame};
    use crate::matching::{MatchOpts, match_segments};
    use crate::segments::{Cel, CelOpts, cel};
    use effectcraft_raster::Image;

    pub(crate) const BG: [f32; 3] = [0.9, 0.85, 0.6];
    pub(crate) const BLUE: [f32; 3] = [0.2, 0.35, 0.85];
    pub(crate) const RED: [f32; 3] = [0.85, 0.25, 0.2];

    pub(crate) fn cels(a: &Image, b: &Image) -> (Cel, Cel) {
        (cel(a, &CelOpts::default()), cel(b, &CelOpts::default()))
    }

    /// A field with `fw` given per A pixel and `bw` per B pixel, full confidence.
    pub(crate) fn field(w: usize, h: usize, fw: impl Fn(usize) -> [f32; 2], bw: impl Fn(usize) -> [f32; 2]) -> FlowField {
        let mut f = FlowField::zero(w, h);
        f.fw = (0..w * h).map(fw).collect();
        f.bw = (0..w * h).map(bw).collect();
        f
    }

    /// The whole detector on cels `a` → `b` with field `f` (matched under no motion).
    pub(crate) fn run(a: &Cel, b: &Cel, f: &FlowField) -> (Evidence, WarpScore, Vec<Pair>) {
        let pairs = match_segments(&a.segments, &b.segments, None, &MatchOpts::on());
        let (ev, s) = detect(f, &a.segments, &b.segments, &pairs, &a.lines.binary, &WarpOpts::default());
        (ev, s, pairs)
    }

    /// A field that folds over in columns 40..60 (`u` falls with slope −2 there) flags exactly
    /// those columns, and only as folds.
    #[test]
    fn a_synthetic_fold_is_flagged_in_the_folded_band() {
        let (w, h) = (100usize, 40usize);
        let img = Image::filled(w as u32, h as u32, [0.5, 0.5, 0.5, 1.0]);
        let c = cel(&img, &CelOpts::default());
        assert_eq!(c.segments.segments.len(), 1, "a flat frame is one segment");
        let u = |x: f64| -> f32 {
            (if x < 40.0 {
                0.0
            } else if x <= 60.0 {
                -2.0 * (x - 40.0)
            } else {
                -40.0
            }) as f32
        };
        let f = field(w, h, |i| [u((i % w) as f64 + 0.5), 0.0], |_| [0.0; 2]);
        let ev = evidence(&f, &c.segments, &WarpOpts::default());
        for i in 0..w * h {
            let x = i % w;
            assert_eq!(ev.fold[i], (40..60).contains(&x), "column {x}");
            assert!(!ev.shear[i], "column {x}: a fold, not a shear");
        }
        // A plain shear of 4× in x is a shear, not a fold.
        let f = field(w, h, |i| [3.0 * ((i % w) as f32 + 0.5), 0.0], |_| [0.0; 2]);
        let ev = evidence(&f, &c.segments, &WarpOpts::default());
        assert!(ev.shear[20 * w + 50] && !ev.fold[20 * w + 50]);
        // Jacobian arithmetic.
        assert_eq!(fold_shear([1.0, 0.0, 0.0, 1.0], 3.0), (false, false));
        assert_eq!(fold_shear([-1.0, 0.0, 0.0, 1.0], 3.0), (true, false));
        assert_eq!(fold_shear([3.5, 0.0, 0.0, 1.0], 3.0), (false, true));
        assert_eq!(fold_shear([2.5, 0.0, 0.0, 1.0], 3.0), (false, false));
    }

    /// A camera pan (every cel and the background moved by one vector, the exact field) scores ~0.
    #[test]
    fn a_pure_camera_pan_scores_about_zero() {
        let (w, h, d) = (320usize, 240usize, [7.0f32, -3.0]);
        let shapes = |o: [f64; 2]| vec![([100.0 + o[0], 120.0 + o[1], 40.0, 30.0, 10.0], BLUE), ([220.0 + o[0], 110.0 + o[1], 25.0, 45.0, -20.0], RED)];
        let a = cel_frame(w as u32, h as u32, BG, &shapes([0.0, 0.0]));
        let b = cel_frame(w as u32, h as u32, BG, &shapes([d[0] as f64, d[1] as f64]));
        let (ca, cb) = cels(&a, &b);
        let f = field(w, h, |_| d, |_| [-d[0], -d[1]]);
        let (ev, s, _) = run(&ca, &cb, &f);
        assert!(s.score < 0.05, "a pan scores {} ({:?})", s.score, s.segments);
        assert!(ev.fold.iter().chain(&ev.shear).chain(&ev.dragged).all(|v| !v));
        assert!((ev.motion.apply([10.0, 10.0])[0] - 17.0).abs() < 0.01, "the pan is the global motion");
    }

    /// The lamp-post scene: a still post (a thin red ellipse) whose pixels near a cel passing by
    /// are dragged along with it (the field a smooth flow makes there): those pixels are flagged
    /// and the post scores high, the far part of it and the background low.
    pub(crate) fn post_scene() -> (Cel, Cel, FlowField, [usize; 2]) {
        let (w, h) = (360usize, 240usize);
        let post = ([200.0, 120.0, 7.0, 90.0, 0.0], RED);
        let a = cel_frame(w as u32, h as u32, BG, &[post, ([150.0, 70.0, 36.0, 36.0, 0.0], BLUE)]);
        let b = cel_frame(w as u32, h as u32, BG, &[post, ([250.0, 70.0, 36.0, 36.0, 0.0], BLUE)]);
        let (ca, cb) = cels(&a, &b);
        let cel_a = seg_at(&ca.segments, 150, 70);
        let cel_b = seg_at(&cb.segments, 250, 70);
        // The cel's pixels move 100 px; everything else is dragged in proportion to its nearness to
        // the cel (within 20 px of its circle), as a smooth solver leaks it.
        let near = |x: f64, y: f64, cx: f64| ((x - cx).hypot(y - 70.0) - 36.0).max(0.0);
        let f = field(
            w,
            h,
            |i| {
                let (x, y) = ((i % w) as f64 + 0.5, (i / w) as f64 + 0.5);
                if ca.segments.labels[i] == cel_a {
                    return [100.0, 0.0];
                }
                [(100.0 * (1.0 - near(x, y, 150.0) / 20.0).max(0.0) * 0.4) as f32, 0.0]
            },
            |i| {
                let (x, y) = ((i % w) as f64 + 0.5, (i / w) as f64 + 0.5);
                if cb.segments.labels[i] == cel_b {
                    return [-100.0, 0.0];
                }
                [(-100.0 * (1.0 - near(x, y, 250.0) / 20.0).max(0.0) * 0.4) as f32, 0.0]
            },
        );
        (ca, cb, f, [w, h])
    }

    #[test]
    fn a_post_bending_with_a_passing_cel_is_flagged() {
        let (ca, cb, f, [w, _]) = post_scene();
        let (ev, s, _) = run(&ca, &cb, &f);
        let post = seg_at(&ca.segments, 200, 120);
        let p = s.segments.iter().find(|g| g.id == post).cloned().unwrap_or_default();
        assert!(p.background, "the post moves with the camera over most of it: {p:?}");
        assert!(ev.dragged[60 * w + 200], "the post near the cel is dragged");
        assert!(!ev.dragged[200 * w + 200], "the post far from the cel isn't");
        assert!(p.score > 0.5, "the post scores {}", p.score);
        assert_eq!(s.worst.first(), Some(&post), "the post is the worst segment ({:?})", s.worst);
        assert!(s.score > 0.5, "the pair scores {}", s.score);
    }

    /// A cel whose flow tears it (its top quarter follows an 80 px jump, the rest stays: a head
    /// left behind by its hair) against the rigid jump scores high; the exact rigid flow of the
    /// same pair scores low. 640 × 360.
    pub(crate) fn torn_frames() -> (Image, Image) {
        let (w, h) = (640u32, 360u32);
        (cel_frame(w, h, BG, &[([200.0, 180.0, 50.0, 40.0, 0.0], BLUE)]), cel_frame(w, h, BG, &[([280.0, 180.0, 50.0, 40.0, 0.0], BLUE)]))
    }

    pub(crate) fn torn_scene() -> (Cel, Cel, FlowField, FlowField) {
        let (w, h) = (640usize, 360usize);
        let (a, b) = torn_frames();
        let (ca, cb) = cels(&a, &b);
        let inside = |i: usize, cx: f64| ((i % w) as f64 + 0.5 - cx).hypot(((i / w) as f64 + 0.5 - 180.0) * 50.0 / 40.0) < 54.0;
        let tear = |y: f32| 80.0 * (1.0 - (y - 164.0) / 8.0).clamp(0.0, 1.0);
        let torn = field(
            w,
            h,
            |i| if inside(i, 200.0) { [tear((i / w) as f32 + 0.5), 0.0] } else { [0.0; 2] },
            |i| if inside(i, 280.0) { [-80.0, 0.0] } else { [0.0; 2] },
        );
        let rigid = field(w, h, |i| if inside(i, 200.0) { [80.0, 0.0] } else { [0.0; 2] }, |i| if inside(i, 280.0) { [-80.0, 0.0] } else { [0.0; 2] });
        (ca, cb, torn, rigid)
    }

    #[test]
    fn scores_order_the_hard_and_easy_scenes() {
        let (ca, cb, torn, rigid) = torn_scene();
        let (_, hard, _) = run(&ca, &cb, &torn);
        let (_, easy, _) = run(&ca, &cb, &rigid);
        assert!(hard.score > 0.5 && easy.score < 0.5, "torn {} vs rigid {} ({:?})", hard.score, easy.score, easy.segments);
        let cel = seg_at(&ca.segments, 200, 180);
        assert!(hard.worst.contains(&cel), "{:?}", hard.worst);
        // The torn cel's outline stretches apart at the tear: the line term is on.
        assert!(hard.lines > 0.0 && easy.lines == 0.0, "{} {}", hard.lines, easy.lines);
    }

    /// The warp score reads the round trip itself, never the occlusion masks:
    /// the same pair's field with the plain rule and with Tracking Prep ▸ Lines' strict one scores
    /// the same bits.
    #[test]
    fn warp_score_doesnt_depend_on_the_occlusion_rule() {
        use crate::consistency::{OccOpts, consistency_with};
        use crate::structure::{StructureOpts, structure};
        let (ca, cb, torn, _) = torn_scene();
        let (a, b) = torn_frames();
        let so = StructureOpts::default();
        let (pa, pb) = (structure(&a, &so), structure(&b, &so));
        let mut plain = torn.clone();
        consistency_with(&pa, &pb, &so.weights(), &mut plain, &OccOpts::default());
        let mut strict = torn.clone();
        consistency_with(&pa, &pb, &so.weights(), &mut strict, &OccOpts::on());
        assert_ne!(plain.occ_fw, strict.occ_fw, "the rules differ on this pair");
        let (e1, s1, _) = run(&ca, &cb, &plain);
        let (e2, s2, _) = run(&ca, &cb, &strict);
        assert_eq!((e1, s1), (e2, s2));
    }

    #[test]
    fn evidence_is_the_same_on_any_thread_count() {
        let (ca, cb, f, _) = post_scene();
        let go = |n: usize| rayon::ThreadPoolBuilder::new().num_threads(n).build().unwrap().install(|| run(&ca, &cb, &f));
        let (e1, s1, _) = go(1);
        let (e8, s8, _) = go(8);
        assert_eq!((e1, s1), (e8, s8));
        // Malformed input: no evidence, no score, no panic.
        let ev = evidence(&FlowField::default(), &ca.segments, &WarpOpts::default());
        assert!(ev.fold.is_empty());
        assert_eq!(score(&FlowField::zero(3, 3), &ev, &ca.segments, &cb.segments, &[], &[], &WarpOpts::default()), WarpScore::default());
        assert_ne!(WarpOpts::default().hash(), WarpOpts { shear: 4.0, ..WarpOpts::default() }.hash());
    }

    #[test]
    fn nearest_finds_the_closest_marked_pixel() {
        let (w, h) = (7usize, 5usize);
        let mut m = vec![false; w * h];
        m[2 * w + 1] = true;
        m[4 * w + 6] = true;
        let (d, s) = nearest(&m, w, h);
        assert_eq!(s[2 * w + 3], (2 * w + 1) as u32);
        assert!((d[2 * w + 3] - 2.0).abs() < 1e-6);
        assert_eq!(s[3 * w + 6], (4 * w + 6) as u32);
        assert!((d[0] - 5f32.sqrt()).abs() < 1e-6);
        let (d, s) = nearest(&[false; 4], 2, 2);
        assert!(d.iter().all(|v| v.is_infinite()) && s.iter().all(|v| *v == u32::MAX));
    }
}

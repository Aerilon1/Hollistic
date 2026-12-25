//! Facet Trace's plan, shared by the CPU render and the GPU path.
//!
//! **Input.** The source at about ¼ resolution: one *plan cell* per `g × g` buffer pixels
//! ([`grid`]: 4 at Full, 2 at Half), each the mean of its block's channels quantised to u8
//! (`round(clamp(c, 0, 1) · 255)` per pixel, then **integer** sums and a rounded integer mean;
//! luma = Rec. 709 in integer weights). Everything after the f32 multiply is integer arithmetic,
//! so the GPU's `ft_luma` (one readback) gives the same bytes ([`luma_of`] is its twin).
//!
//! **Points.** Importance per plan cell (Sobel of the u8 luma mixed with a flat floor by Edge
//! Focus, times the optional matte); a fixed 64 × 64 **blue-noise** threshold tile (void and
//! cluster, generated once in code, [`blue_noise`]) against the density places one point in a
//! cell where its threshold is below the density, at an integer position inside the cell; plus
//! border points (the frame's corners and sides) and a coarse grid. Evolution / Jitter move the
//! inner points by [`crate::signal::sig`] of the hold time. Points are integer buffer pixels.
//!
//! **Cells.** Triangles: the Delaunay triangles ([`super::delaunay`]); Crystals: one cell per
//! seed (points merged to one per pixel), its neighbours from the same triangulation. Each cell
//! gets its gradient end points, its shade and a centroid pixel ([`Cell`]).
//!
//! **Cache.** A plan is keyed by a hash of the luma bytes and every plan parameter
//! ([`plan_cached`]); Hold N renders N frames from one hold frame, so they share one plan.

use std::collections::HashSet;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::{Arc, Mutex, OnceLock};

use effectcraft_raster::Image;
use rayon::prelude::*;

use super::delaunay;
use crate::signal::{self, SignalParams};

/// The plan cell size in buffer pixels at preview `scale` (¼ resolution at Full).
pub fn grid(scale: f64) -> u32 {
    let g = (4.0 * scale).round();
    if g.is_finite() { (g as i64).clamp(1, 16) as u32 } else { 4 }
}

/// A channel quantised to u8 (the GPU's `u32(round(clamp(c, 0, 1) * 255))`).
pub fn q8(c: f32) -> u32 {
    let v = (c.clamp(0.0, 1.0) * 255.0).round_ties_even();
    if v.is_finite() { v as u32 } else { 0 }
}

/// Rec. 709 luma weights × 10 000.
pub const LUMA_W: [u32; 3] = [2126, 7152, 722];

/// The ¼-resolution source: `[r, g, b, luma]` u8 per plan cell, `w × h` cells of `g` pixels.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Luma {
    pub w: u32,
    pub h: u32,
    pub g: u32,
    pub data: Vec<[u8; 4]>,
}

impl Luma {
    /// The cell holding buffer pixel (`x`, `y`) (clamped).
    pub fn at(&self, x: f64, y: f64) -> [u8; 4] {
        if self.data.is_empty() {
            return [0; 4];
        }
        let g = f64::from(self.g.max(1));
        let cx = ((x / g).floor().max(0.0) as u32).min(self.w - 1);
        let cy = ((y / g).floor().max(0.0) as u32).min(self.h - 1);
        self.data.get((cy * self.w + cx) as usize).copied().unwrap_or([0; 4])
    }
}

/// The plan cells of a `bw × bh` buffer: (columns, rows).
pub fn cells_of(bw: u32, bh: u32, g: u32) -> (u32, u32) {
    (bw.div_ceil(g.max(1)), bh.div_ceil(g.max(1)))
}

/// One plan cell from its block's integer sums: `n` pixels, channel sums and the luma sum (×10⁴).
pub fn cell_value(n: u32, r: u32, g: u32, b: u32, l: u32) -> [u8; 4] {
    if n == 0 {
        return [0; 4];
    }
    let m = |s: u32| ((s + n / 2) / n).min(255) as u8;
    let lum = ((u64::from(l) + u64::from(n) * 5000) / (u64::from(n) * 10_000)).min(255) as u8;
    [m(r), m(g), m(b), lum]
}

/// [`Luma`] of `img` with `g`-pixel cells (the CPU twin of the GPU's `ft_luma`).
pub fn luma_of(img: &Image, g: u32) -> Luma {
    let g = g.max(1);
    let (w, h) = cells_of(img.width, img.height, g);
    let data = (0..w * h)
        .into_par_iter()
        .map(|i| {
            let (cx, cy) = (i % w, i / w);
            let (mut n, mut s) = (0u32, [0u32; 4]);
            for y in cy * g..((cy + 1) * g).min(img.height) {
                for x in cx * g..((cx + 1) * g).min(img.width) {
                    let p = img.data[(y * img.width + x) as usize];
                    let q = [q8(p[0]), q8(p[1]), q8(p[2])];
                    s[0] += q[0];
                    s[1] += q[1];
                    s[2] += q[2];
                    s[3] += LUMA_W[0] * q[0] + LUMA_W[1] * q[1] + LUMA_W[2] * q[2];
                    n += 1;
                }
            }
            cell_value(n, s[0], s[1], s[2], s[3])
        })
        .collect();
    Luma { w, h, g, data }
}

/// Side of the blue-noise tile.
pub const TILE: usize = 64;

/// The fixed blue-noise threshold tile (`TILE × TILE`, values `(rank + ½) / 4096`): void
/// filling with a toroidal Gaussian energy (σ = 1.5), each new point at the lowest energy
/// (ties: the lowest index). Generated once.
///
/// Hollistic: a faint `1 / d²` part reaches over the whole tile. The Gaussian ends 6 cells out, so
/// the first points were all ties and filled the tile row by row: a picture with few points
/// (a low Detail, flat areas) had them in bands across it, with huge triangles between.
pub fn blue_noise() -> &'static [f32] {
    static TILE_DATA: OnceLock<Vec<f32>> = OnceLock::new();
    TILE_DATA.get_or_init(|| {
        let n = TILE * TILE;
        let r = 6i64;
        let sigma2 = 2.0 * 1.5f64 * 1.5;
        let half = (TILE / 2) as i64;
        let far = |dx: i64, dy: i64| 1e-4 / ((dx * dx + dy * dy) as f64).max(1.0);
        let kernel: Vec<f64> = (-r..=r).flat_map(|dy| (-r..=r).map(move |dx| (-((dx * dx + dy * dy) as f64) / sigma2).exp())).collect();
        // A little noise, far below a point's own share: without it the few first points stand on
        // a regular grid, and a low-poly picture is a checkerboard.
        let mut energy: Vec<f64> = (0..n).map(|i| 1e-5 * signal::hash_unit(0, i as i64, S_VOID)).collect();
        let mut rank = vec![u32::MAX; n];
        let mut next = 0usize;
        for k in 0..n {
            rank[next] = k as u32;
            let (px, py) = ((next % TILE) as i64, (next / TILE) as i64);
            for (y, row) in energy.as_chunks_mut::<TILE>().0.iter_mut().enumerate() {
                let dy = (y as i64 - py + half).rem_euclid(TILE as i64) - half;
                for (x, e) in row.iter_mut().enumerate() {
                    *e += far((x as i64 - px + half).rem_euclid(TILE as i64) - half, dy);
                }
            }
            for dy in -r..=r {
                for dx in -r..=r {
                    let x = (px + dx).rem_euclid(TILE as i64) as usize;
                    let y = (py + dy).rem_euclid(TILE as i64) as usize;
                    energy[y * TILE + x] += kernel[((dy + r) * (2 * r + 1) + dx + r) as usize];
                }
            }
            let mut best = (f64::INFINITY, usize::MAX);
            for (i, e) in energy.iter().enumerate() {
                if rank[i] == u32::MAX && *e < best.0 {
                    best = (*e, i);
                }
            }
            if best.1 == usize::MAX {
                break;
            }
            next = best.1;
        }
        rank.iter().map(|&k| (k as f32 + 0.5) / n as f32).collect()
    })
}

/// The settings a plan depends on (everything else is applied per pixel).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PlanParams {
    /// 0 Triangles, 1 Crystals.
    pub style: u32,
    /// Points per megapixel of the layer.
    pub detail: f64,
    /// 0..=1.
    pub edge_focus: f64,
    pub seed: u64,
    /// Buffer pixels.
    pub jitter_px: f64,
    /// Hz.
    pub evolution: f64,
    /// The hold time (seconds) the points move with.
    pub hold_t: f64,
    /// 0..=1.
    pub shading: f64,
    /// Degrees.
    pub light_angle: f64,
    /// The layer area in layer pixels (the buffer's area / scale²).
    pub layer_area: f64,
    /// The importance matte, one value per plan cell (0..=1), or none.
    pub matte: Option<Vec<f32>>,
    /// Contours: bands (2..=16), colour banding, Smoothness (0..=1).
    pub levels: u32,
    pub contour_colour: bool,
    pub smoothness: f64,
}

/// One cell's per-cell data: the gradient's end points (buffer pixels) and their factors, the
/// shade factor and the centroid pixel.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Cell {
    pub a: [f32; 2],
    pub b: [f32; 2],
    pub fa: f32,
    pub fb: f32,
    pub shade: f32,
    pub centroid: [u32; 2],
}

/// The plan of one frame: points, triangles, neighbours and cells.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Plan {
    /// The buffer's size.
    pub w: u32,
    pub h: u32,
    pub style: u32,
    /// Integer buffer-pixel positions: the triangles' vertices (Triangles) or the seeds
    /// (Crystals, one per pixel).
    pub points: Vec<[i32; 2]>,
    /// Delaunay triangles (indices into `points`, `orient > 0`, canonical order).
    pub tris: Vec<[u32; 3]>,
    /// Per triangle, bit `k`: its edge `v[k] → v[k + 1]` lies on the frame's border (no stroke).
    pub border: Vec<u8>,
    /// Crystals: each seed's neighbours (offsets `n + 1`, list).
    pub adj_off: Vec<u32>,
    pub adj: Vec<u32>,
    /// One per triangle (Triangles) or per seed (Crystals).
    pub cells: Vec<Cell>,
    /// The mean point spacing in buffer pixels.
    pub spacing: f64,
    /// Contours: the banded field (no points or triangles; one cell per band).
    pub field: Option<super::contours::Field>,
}

// Random streams of the plan (`signal::hash_unit`).
const S_OFF_X: u64 = 0x1090_0001;
const S_OFF_Y: u64 = 0x1090_0002;
const S_TILE: u64 = 0x1090_0003;
const S_JIT_X: u64 = 0x1090_0004;
const S_JIT_Y: u64 = 0x1090_0005;
const S_VOID: u64 = 0x1090_0006;

/// Importance per plan cell: `(1 − e) + e · (sobel / max)²`, times the matte.
fn importance(l: &Luma, pp: &PlanParams) -> Vec<f64> {
    let (w, h) = (l.w as i64, l.h as i64);
    let at = |x: i64, y: i64| i64::from(l.data[(y.clamp(0, h - 1) * w + x.clamp(0, w - 1)) as usize][3]);
    let mag: Vec<i64> = (0..w * h)
        .map(|i| {
            let (x, y) = (i % w, i / w);
            let gx = at(x + 1, y - 1) + 2 * at(x + 1, y) + at(x + 1, y + 1) - at(x - 1, y - 1) - 2 * at(x - 1, y) - at(x - 1, y + 1);
            let gy = at(x - 1, y + 1) + 2 * at(x, y + 1) + at(x + 1, y + 1) - at(x - 1, y - 1) - 2 * at(x, y - 1) - at(x + 1, y - 1);
            gx.abs() + gy.abs()
        })
        .collect();
    let max = mag.iter().copied().max().unwrap_or(0);
    let e = pp.edge_focus.clamp(0.0, 1.0);
    mag.iter()
        .enumerate()
        .map(|(i, &m)| {
            let edge = if max > 0 { (m as f64 / max as f64).powi(2) } else { 1.0 };
            let v = (1.0 - e) + e * edge;
            let matte = pp.matte.as_ref().and_then(|mt| mt.get(i)).map_or(1.0, |a| f64::from(a.clamp(0.0, 1.0)));
            v * matte
        })
        .collect()
}

/// The frame's points and their mean spacing (what [`build`] triangulates;
/// Stable points carry them forward, `super::stable`).
pub fn points_of(l: &Luma, bw: u32, bh: u32, pp: &PlanParams) -> (Vec<[i32; 2]>, f64) {
    points(l, bw, bh, pp)
}

/// The frame's points (border, grid, then importance points), unmerged.
fn points(l: &Luma, bw: u32, bh: u32, pp: &PlanParams) -> (Vec<[i32; 2]>, f64) {
    let (w, h) = (f64::from(bw), f64::from(bh));
    let g = l.g.max(1);
    let cells = f64::from(l.w * l.h);
    let n = (pp.detail.max(0.0) * pp.layer_area.max(0.0) / 1e6).clamp(4.0, cells * 0.9 + 4.0);
    let s = (w * h / n).sqrt().max(f64::from(g));
    let mut out: Vec<[i32; 2]> = vec![];
    // Border: corners and sides every 2 spacings.
    let nx = ((w / (2.0 * s)).round() as i64).max(1);
    let ny = ((h / (2.0 * s)).round() as i64).max(1);
    for k in 0..=nx {
        let x = (k as f64 * w / nx as f64).round() as i32;
        out.push([x, 0]);
        out.push([x, bh as i32]);
    }
    for k in 1..ny {
        let y = (k as f64 * h / ny as f64).round() as i32;
        out.push([0, y]);
        out.push([bw as i32, y]);
    }
    let clamp_in = |v: f64, hi: u32| -> i32 {
        let v = v.round();
        if hi >= 2 { (v as i64).clamp(1, i64::from(hi) - 1) as i32 } else { (v as i64).clamp(0, i64::from(hi)) as i32 }
    };
    let jitter = |idx: i64, x: f64, y: f64| -> [i32; 2] {
        let (mut x, mut y) = (x, y);
        if pp.jitter_px > 0.0 {
            let sp = SignalParams { frequency: pp.evolution.max(0.0), min: -1.0, max: 1.0, octaves: 1, smoothness: 1.0, ..Default::default() };
            let sx = signal::hash_unit(pp.seed, idx, S_JIT_X).to_bits();
            let sy = signal::hash_unit(pp.seed, idx, S_JIT_Y).to_bits();
            x += pp.jitter_px * f64::from(signal::sig(sx, pp.hold_t, &sp));
            y += pp.jitter_px * f64::from(signal::sig(sy, pp.hold_t, &sp));
        }
        [clamp_in(x, bw), clamp_in(y, bh)]
    };
    // A coarse grid every 5 spacings (keeps empty areas from one huge cell).
    let gx = ((w / (5.0 * s)).floor() as i64).max(1);
    let gy = ((h / (5.0 * s)).floor() as i64).max(1);
    let fixed = out.len() as f64 + (gx * gy) as f64;
    for j in 0..gy {
        for i in 0..gx {
            let idx = -1 - (j * gx + i);
            out.push(jitter(idx, (i as f64 + 0.5) * w / gx as f64, (j as f64 + 0.5) * h / gy as f64));
        }
    }
    // Importance points: the density per plan cell, capped at one point.
    let imp = importance(l, pp);
    let total: f64 = imp.iter().sum();
    let budget = (n - fixed).max(0.0);
    if total > 0.0 && budget > 0.0 {
        let mut k = budget / total;
        for _ in 0..8 {
            let got: f64 = imp.iter().map(|v| (v * k).min(1.0)).sum();
            if got >= budget * 0.999 || got <= 0.0 || imp.iter().all(|v| v * k >= 1.0 || *v <= 0.0) {
                break;
            }
            k *= budget / got;
        }
        let tile = blue_noise();
        let ox = (signal::hash_unit(pp.seed, 0, S_TILE) * TILE as f64) as u32;
        let oy = (signal::hash_unit(pp.seed, 1, S_TILE) * TILE as f64) as u32;
        for cy in 0..l.h {
            for cx in 0..l.w {
                let i = (cy * l.w + cx) as usize;
                let d = (imp[i] * k).min(1.0);
                let t = tile[(((cy + oy) as usize) % TILE) * TILE + ((cx + ox) as usize) % TILE];
                if f64::from(t) >= d {
                    continue;
                }
                let off = |stream| (signal::hash_unit(pp.seed, i as i64, stream) * f64::from(g)).floor() - f64::from(g / 2);
                let x = f64::from(cx * g + g / 2) + off(S_OFF_X);
                let y = f64::from(cy * g + g / 2) + off(S_OFF_Y);
                out.push(jitter(i as i64, x, y));
            }
        }
    }
    (out, s)
}

/// Unit light vector from `angle` degrees (0 = from the right, counter-clockwise on screen) at
/// 45° elevation.
fn light(angle: f64) -> [f64; 3] {
    let (s, c) = angle.to_radians().sin_cos();
    let e = std::f64::consts::FRAC_1_SQRT_2;
    [c * e, -s * e, e]
}

/// The shade factor of a surface normal `n` (any length): Lambert relative to a flat facet,
/// mixed in by `shading`.
fn shade_of(n: [f64; 3], pp: &PlanParams) -> f32 {
    let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
    if pp.shading <= 0.0 || len <= 0.0 || !len.is_finite() {
        return 1.0;
    }
    let l = light(pp.light_angle);
    let lam = ((n[0] * l[0] + n[1] * l[1] + n[2] * l[2]) / len).max(0.0);
    (1.0 + pp.shading.clamp(0.0, 1.0) * (lam / l[2] - 1.0)).clamp(0.0, 3.0) as f32
}

/// The gradient factors of two end lumas (0..=255): each over their mid value.
fn factors(la: f64, lb: f64) -> (f32, f32) {
    let mid = 0.5 * (la + lb);
    if mid < 0.5 { (1.0, 1.0) } else { ((la / mid).clamp(0.0, 2.0) as f32, (lb / mid).clamp(0.0, 2.0) as f32) }
}

fn on_border(a: [i32; 2], b: [i32; 2], w: u32, h: u32) -> bool {
    let (w, h) = (w as i32, h as i32);
    (a[0] == b[0] && (a[0] == 0 || a[0] == w)) || (a[1] == b[1] && (a[1] == 0 || a[1] == h))
}

/// Build the plan of a `bw × bh` buffer from its [`Luma`] (no cache).
pub fn build(l: &Luma, bw: u32, bh: u32, pp: &PlanParams) -> Plan {
    if bw == 0 || bh == 0 || l.data.is_empty() {
        return Plan { w: bw, h: bh, style: pp.style, ..Default::default() };
    }
    // Contours: the field, one flat cell per band.
    if pp.style == super::STYLE_CONTOURS {
        let field = super::contours::field(l, pp.levels, pp.contour_colour, pp.smoothness);
        let n = super::contours::cell_count(&field);
        let cell = Cell { shade: 1.0, fa: 1.0, fb: 1.0, ..Default::default() };
        return Plan { w: bw, h: bh, style: pp.style, cells: vec![cell; n], field: Some(field), ..Default::default() };
    }
    let (raw, spacing) = points(l, bw, bh, pp);
    build_from(l, bw, bh, pp, raw, spacing)
}

/// [`build`] from given points (Stable points' carried ones).
pub fn build_from(l: &Luma, bw: u32, bh: u32, pp: &PlanParams, raw: Vec<[i32; 2]>, spacing: f64) -> Plan {
    if bw == 0 || bh == 0 || l.data.is_empty() {
        return Plan { w: bw, h: bh, style: pp.style, ..Default::default() };
    }
    // Merge: Triangles keep distinct positions; Crystals one seed per pixel (the first).
    let mut seen = HashSet::with_capacity(raw.len());
    let pts: Vec<[i32; 2]> = raw
        .into_iter()
        .filter(|p| {
            let key = if pp.style == 1 { [p[0].clamp(0, bw as i32 - 1), p[1].clamp(0, bh as i32 - 1)] } else { *p };
            seen.insert(key)
        })
        .collect();
    let tris = delaunay::triangulate(&pts);
    let height = |p: [f64; 2]| f64::from(l.at(p[0], p[1])[3]);
    let z = |lum: f64| lum / 255.0 * spacing;
    let fp = |p: [i32; 2]| [f64::from(p[0]), f64::from(p[1])];
    let pix = |p: [f64; 2]| [(p[0].floor().max(0.0) as u32).min(bw - 1), (p[1].floor().max(0.0) as u32).min(bh - 1)];
    let mut plan = Plan { w: bw, h: bh, style: pp.style, spacing, ..Default::default() };
    if pp.style == 1 {
        let (off, adj) = delaunay::neighbours(pts.len(), &tris);
        plan.cells = (0..pts.len())
            .map(|i| {
                let s = fp(pts[i]);
                let ls = height(s);
                let nb = &adj[off[i] as usize..off[i + 1] as usize];
                let (mut lo, mut hi) = ((ls, s), (ls, s));
                let (mut sx, mut sy, mut sw) = (0.0, 0.0, 0.0);
                for &n in nb {
                    let q = fp(pts[n as usize]);
                    let lq = height(q);
                    let mid = [0.5 * (s[0] + q[0]), 0.5 * (s[1] + q[1])];
                    if lq < lo.0 {
                        lo = (lq, mid);
                    }
                    if lq > hi.0 {
                        hi = (lq, mid);
                    }
                    let (dx, dy, dz) = (q[0] - s[0], q[1] - s[1], z(lq) - z(ls));
                    sx += dz * dx;
                    sy += dz * dy;
                    sw += dx * dx + dy * dy;
                }
                let (gx, gy) = if sw > 0.0 { (sx / sw, sy / sw) } else { (0.0, 0.0) };
                let (fa, fb) = factors(lo.0, hi.0);
                Cell {
                    a: [lo.1[0] as f32, lo.1[1] as f32],
                    b: [hi.1[0] as f32, hi.1[1] as f32],
                    fa,
                    fb,
                    shade: shade_of([-gx, -gy, 1.0], pp),
                    centroid: pix(s),
                }
            })
            .collect();
        plan.adj_off = off;
        plan.adj = adj;
    } else {
        plan.border = tris
            .iter()
            .map(|t| (0..3).fold(0u8, |m, k| if on_border(pts[t[k] as usize], pts[t[(k + 1) % 3] as usize], bw, bh) { m | 1 << k } else { m }))
            .collect();
        plan.cells = tris
            .iter()
            .map(|t| {
                let v = [fp(pts[t[0] as usize]), fp(pts[t[1] as usize]), fp(pts[t[2] as usize])];
                let lum = [height(v[0]), height(v[1]), height(v[2])];
                let (mut lo, mut hi) = (0, 0);
                for k in 1..3 {
                    if lum[k] < lum[lo] {
                        lo = k;
                    }
                    if lum[k] > lum[hi] {
                        hi = k;
                    }
                }
                let e1 = [v[1][0] - v[0][0], v[1][1] - v[0][1], z(lum[1]) - z(lum[0])];
                let e2 = [v[2][0] - v[0][0], v[2][1] - v[0][1], z(lum[2]) - z(lum[0])];
                let mut n = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
                if n[2] < 0.0 {
                    n = [-n[0], -n[1], -n[2]];
                }
                let (fa, fb) = factors(lum[lo], lum[hi]);
                let c = [(v[0][0] + v[1][0] + v[2][0]) / 3.0, (v[0][1] + v[1][1] + v[2][1]) / 3.0];
                Cell { a: [v[lo][0] as f32, v[lo][1] as f32], b: [v[hi][0] as f32, v[hi][1] as f32], fa, fb, shade: shade_of(n, pp), centroid: pix(c) }
            })
            .collect();
    }
    plan.points = pts;
    plan.tris = tris;
    plan
}

/// The cache key of a plan: the luma bytes, the buffer size and the parameters.
fn key(l: &Luma, bw: u32, bh: u32, pp: &PlanParams) -> u64 {
    let mut s = DefaultHasher::new();
    (l.w, l.h, l.g, bw, bh, pp.style, pp.seed).hash(&mut s);
    l.data.hash(&mut s);
    for v in [pp.detail, pp.edge_focus, pp.jitter_px, pp.evolution, pp.hold_t, pp.shading, pp.light_angle, pp.layer_area] {
        v.to_bits().hash(&mut s);
    }
    if let Some(m) = &pp.matte {
        m.iter().map(|v| v.to_bits()).collect::<Vec<_>>().hash(&mut s);
    }
    // Contours' settings.
    (pp.levels, pp.contour_colour, pp.smoothness.to_bits()).hash(&mut s);
    s.finish()
}

/// Plans kept (the most recent first). 16 (was 8): several Facet Trace layers and
/// Stable points' per-frame plans, and parallel tests, evicted a Hold pair's plan between its
/// two frames.
const CACHE_PLANS: usize = 16;

thread_local! {
    /// Plans built on this thread (tests: a Hold pair builds one).
    static BUILDS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Plans [`plan_cached`] built (not found in the cache) on this thread so far.
pub fn builds() -> usize {
    BUILDS.with(std::cell::Cell::get)
}

/// [`build`] through a small cache keyed by the luma and the parameters.
pub fn plan_cached(l: &Luma, bw: u32, bh: u32, pp: &PlanParams) -> Arc<Plan> {
    plan_cached_with(l, bw, bh, pp, None)
}

/// [`plan_cached`], from given points and spacing when `pts` is set
/// ([`build_from`]; they are part of the key).
pub fn plan_cached_with(l: &Luma, bw: u32, bh: u32, pp: &PlanParams, pts: Option<(&[[i32; 2]], f64)>) -> Arc<Plan> {
    static CACHE: Mutex<Vec<(u64, Arc<Plan>)>> = Mutex::new(Vec::new());
    let mut k = key(l, bw, bh, pp);
    if let Some((p, sp)) = pts {
        let mut h = DefaultHasher::new();
        (k, p, sp.to_bits()).hash(&mut h);
        k = h.finish();
    }
    if let Ok(mut c) = CACHE.lock()
        && let Some(i) = c.iter().position(|(ck, _)| *ck == k)
    {
        let hit = c.remove(i);
        let plan = hit.1.clone();
        c.insert(0, hit);
        return plan;
    }
    BUILDS.with(|b| b.set(b.get() + 1));
    let plan = Arc::new(match pts {
        Some((p, sp)) => build_from(l, bw, bh, pp, p.to_vec(), sp),
        None => build(l, bw, bh, pp),
    });
    if let Ok(mut c) = CACHE.lock() {
        c.insert(0, (k, plan.clone()));
        c.truncate(CACHE_PLANS);
    }
    plan
}

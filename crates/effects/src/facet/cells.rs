//! Facet Trace's per-pixel stages on the CPU: the oracle of the GPU kernels
//! (`effectcraft-gpu` `shaders/fx_sig_facet.wgsl`, `ft_*`), stage for stage.
//!
//! 1. **Cell ids.** Triangles: each pixel centre is tested against the triangles of its 16 × 16
//!    tile ([`Bins`]) with exact integer edge functions in doubled coordinates (centres odd,
//!    vertices even) and a tie rule that gives a shared edge to exactly one side ([`covers`]), so
//!    every pixel belongs to exactly one triangle. Crystals: Jump Flood at full resolution
//!    ([`jfa_steps`], then one more pass of 1), each pass taking the lowest (squared distance,
//!    seed index) of the 9 candidates, the same passes as the GPU, so the id maps are equal.
//! 2. **Sums**: per cell r, g, b, a quantised to 2^12 fixed point
//!    (`round(clamp(v, ±65504) · 4096)`) and a count, added as integers ([`sums`]): the GPU adds
//!    the same integers with atomics, so the totals are the same in any order.
//! 3. **Resolve**: each mean is the integer `round(|sum| / count)` (then × 2^-12), so means are
//!    exactly equal on both paths; then the fill (Average, Centroid, Gradient, Palette) and the
//!    shade ([`resolve`]).
//! 4. **Draw** per pixel ([`shade`]): the gradient across the cell, Fill Opacity, the stroke
//!    (analytic distance to the cell's edges), the points and Mix.

use effectcraft_raster::{Image, Px};
use rayon::prelude::*;

use super::plan::Plan;
use super::{FILL_CENTROID, FILL_GRADIENT, FILL_PALETTE, STYLE_CRYSTALS, Settings};

/// No cell.
pub const NONE: u32 = u32::MAX;
/// Fixed-point fraction bits of the sums.
pub const SCALE_BITS: u32 = 12;
/// Values are clamped to ± this before quantising (the half-float range).
pub const LIMIT: f32 = 65504.0;
/// The binning tile (pixels).
pub const BIN: u32 = 16;

/// Whether the doubled pixel centre `p` lies in triangle `a b c` (doubled, `orient > 0`): every
/// edge function > 0, or 0 on an edge this triangle owns (`b.y > a.y`, or a horizontal edge with
/// `b.x < a.x`; the reversed edge of the neighbour is then not owned).
pub fn covers(a: [i64; 2], b: [i64; 2], c: [i64; 2], p: [i64; 2]) -> bool {
    let edge = |u: [i64; 2], v: [i64; 2]| {
        let e = (v[0] - u[0]) * (p[1] - u[1]) - (v[1] - u[1]) * (p[0] - u[0]);
        e > 0 || (e == 0 && (v[1] > u[1] || (v[1] == u[1] && v[0] < u[0])))
    };
    edge(a, b) && edge(b, c) && edge(c, a)
}

/// The triangles overlapping each 16 × 16 tile, in ascending order: `off` (tiles + 1) and `list`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Bins {
    pub cols: u32,
    pub rows: u32,
    pub off: Vec<u32>,
    pub list: Vec<u32>,
}

/// The tile range (x0, x1, y0, y1, inclusive) a triangle's pixel centres can fall in.
fn tile_range(plan: &Plan, t: &[u32; 3]) -> Option<(u32, u32, u32, u32)> {
    let (mut lo, mut hi) = ([i32::MAX; 2], [i32::MIN; 2]);
    for &v in t {
        let p = plan.points.get(v as usize)?;
        for k in 0..2 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let (w, h) = (plan.w as i32, plan.h as i32);
    let x0 = (lo[0] - 1).clamp(0, w - 1) as u32;
    let x1 = hi[0].clamp(0, w - 1) as u32;
    let y0 = (lo[1] - 1).clamp(0, h - 1) as u32;
    let y1 = hi[1].clamp(0, h - 1) as u32;
    Some((x0 / BIN, x1 / BIN, y0 / BIN, y1 / BIN))
}

/// [`Bins`] of a Triangles plan.
pub fn bins(plan: &Plan) -> Bins {
    let (cols, rows) = (plan.w.div_ceil(BIN), plan.h.div_ceil(BIN));
    let n = (cols * rows) as usize;
    let mut off = vec![0u32; n + 1];
    let ranges: Vec<_> = plan.tris.iter().map(|t| tile_range(plan, t)).collect();
    for (x0, x1, y0, y1) in ranges.iter().flatten() {
        for ty in *y0..=*y1 {
            for tx in *x0..=*x1 {
                off[(ty * cols + tx) as usize + 1] += 1;
            }
        }
    }
    for i in 0..n {
        off[i + 1] += off[i];
    }
    let mut fill = off.clone();
    let mut list = vec![0u32; off[n] as usize];
    for (t, r) in ranges.iter().enumerate() {
        let Some((x0, x1, y0, y1)) = *r else { continue };
        for ty in y0..=y1 {
            for tx in x0..=x1 {
                let slot = &mut fill[(ty * cols + tx) as usize];
                list[*slot as usize] = t as u32;
                *slot += 1;
            }
        }
    }
    Bins { cols, rows, off, list }
}

/// Doubled coordinates of a point.
fn dbl(p: [i32; 2]) -> [i64; 2] {
    [2 * i64::from(p[0]), 2 * i64::from(p[1])]
}

/// The triangle covering each pixel (Triangles), [`NONE`] where none does.
pub fn tri_ids(plan: &Plan) -> Vec<u32> {
    let b = bins(plan);
    let w = plan.w as usize;
    (0..w * plan.h as usize)
        .into_par_iter()
        .map(|i| {
            let (x, y) = ((i % w) as u32, (i / w) as u32);
            let tile = ((y / BIN) * b.cols + x / BIN) as usize;
            let p = [2 * i64::from(x) + 1, 2 * i64::from(y) + 1];
            let (s, e) = (b.off[tile] as usize, b.off[tile + 1] as usize);
            b.list[s..e]
                .iter()
                .copied()
                .find(|&t| {
                    let tri = plan.tris[t as usize];
                    covers(dbl(plan.points[tri[0] as usize]), dbl(plan.points[tri[1] as usize]), dbl(plan.points[tri[2] as usize]), p)
                })
                .unwrap_or(NONE)
        })
        .collect()
}

/// Jump Flood's step sizes for a `w × h` frame: half the next power of two of the larger side
/// down to 1, then one more pass of 1.
pub fn jfa_steps(w: u32, h: u32) -> Vec<u32> {
    let mut k = w.max(h).max(1).next_power_of_two() / 2;
    let mut out = vec![];
    while k >= 1 {
        out.push(k);
        k /= 2;
    }
    out.push(1);
    out
}

/// The pixel a seed starts in.
pub fn seed_pixel(p: [i32; 2], w: u32, h: u32) -> (u32, u32) {
    (p[0].clamp(0, w as i32 - 1) as u32, p[1].clamp(0, h as i32 - 1) as u32)
}

/// Squared distance (doubled units) from pixel (`x`, `y`)'s centre to seed `p`.
pub fn dist2(x: u32, y: u32, p: [i32; 2]) -> i64 {
    let dx = 2 * i64::from(x) + 1 - 2 * i64::from(p[0]);
    let dy = 2 * i64::from(y) + 1 - 2 * i64::from(p[1]);
    dx * dx + dy * dy
}

/// The seed index (+1; 0 = none) of each pixel after Jump Flood (Crystals).
pub fn jfa_ids(plan: &Plan) -> Vec<u32> {
    let (w, h) = (plan.w, plan.h);
    let n = (w * h) as usize;
    let mut ids = vec![0u32; n];
    for (i, p) in plan.points.iter().enumerate() {
        let (x, y) = seed_pixel(*p, w, h);
        let slot = &mut ids[(y * w + x) as usize];
        if *slot == 0 {
            *slot = i as u32 + 1;
        }
    }
    for k in jfa_steps(w, h) {
        let prev = ids;
        ids = (0..n)
            .into_par_iter()
            .map(|i| {
                let (x, y) = ((i as u32) % w, (i as u32) / w);
                let mut best = (i64::MAX, 0u32);
                for dy in [-1i64, 0, 1] {
                    for dx in [-1i64, 0, 1] {
                        let (qx, qy) = (i64::from(x) + dx * i64::from(k), i64::from(y) + dy * i64::from(k));
                        if qx < 0 || qy < 0 || qx >= i64::from(w) || qy >= i64::from(h) {
                            continue;
                        }
                        let id = prev[(qy as u32 * w + qx as u32) as usize];
                        if id == 0 {
                            continue;
                        }
                        let d = dist2(x, y, plan.points[(id - 1) as usize]);
                        if (d, id) < best {
                            best = (d, id);
                        }
                    }
                }
                best.1
            })
            .collect();
    }
    ids
}

/// Each pixel's cell (0-based, [`NONE`] = none) for the plan's style.
pub fn cell_ids(plan: &Plan) -> Vec<u32> {
    // Contours: each pixel's band.
    if let Some(f) = &plan.field {
        return super::contours::ids(f, plan.w, plan.h);
    }
    if plan.style == STYLE_CRYSTALS { jfa_ids(plan).into_iter().map(|id| id.wrapping_sub(1)).collect() } else { tri_ids(plan) }
}

/// `v` in the sums' fixed point (the GPU's `at_q(clamp(v, ±LIMIT), 4096)`).
pub fn quantize(v: f32) -> i64 {
    let x = (v.clamp(-LIMIT, LIMIT) * (1u32 << SCALE_BITS) as f32).round_ties_even();
    if x.is_finite() { x as i64 } else { 0 }
}

/// Per cell: the fixed-point sums of r, g, b, a and the pixel count.
pub fn sums(img: &Image, ids: &[u32], cells: usize) -> Vec<[i64; 5]> {
    img.data
        .par_chunks(4096)
        .zip(ids.par_chunks(4096))
        .fold(
            || vec![[0i64; 5]; cells],
            |mut acc, (px, id)| {
                for (p, &c) in px.iter().zip(id) {
                    if let Some(s) = acc.get_mut(c as usize) {
                        for k in 0..4 {
                            s[k] += quantize(p[k]);
                        }
                        s[4] += 1;
                    }
                }
                acc
            },
        )
        .reduce(
            || vec![[0i64; 5]; cells],
            |mut a, b| {
                for (x, y) in a.iter_mut().zip(&b) {
                    for k in 0..5 {
                        x[k] += y[k];
                    }
                }
                a
            },
        )
}

/// A fixed-point sum over `count` values as a mean: `round(|sum| / count) · 2^-12` (the GPU's
/// long division), signed.
pub fn mean(sum: i64, count: i64) -> f32 {
    if count <= 0 {
        return 0.0;
    }
    let c = count as u64;
    let q = (sum.unsigned_abs() + c / 2) / c;
    let v = q as u32 as f32 * (1.0 / (1u32 << SCALE_BITS) as f32);
    if sum < 0 { -v } else { v }
}

/// The nearest palette colour (straight rgb, squared distance, the first on ties) of a
/// premultiplied colour, with its alpha.
pub fn palette_of(c: Px, palette: &[[f32; 4]]) -> Px {
    if palette.is_empty() || c[3] <= 1e-6 {
        return c;
    }
    let u = [c[0] / c[3], c[1] / c[3], c[2] / c[3]];
    let mut best = (f32::INFINITY, palette[0]);
    for p in palette {
        let (dr, dg, db) = (u[0] - p[0], u[1] - p[1], u[2] - p[2]);
        let d = dr * dr + dg * dg + db * db;
        if d < best.0 {
            best = (d, *p);
        }
    }
    [best.1[0] * c[3], best.1[1] * c[3], best.1[2] * c[3], c[3]]
}

/// Each cell's colour: its fill, then × its shade (rgb).
pub fn resolve(plan: &Plan, s: &Settings, img: &Image, sums: &[[i64; 5]]) -> Vec<Px> {
    plan.cells
        .iter()
        .zip(sums)
        .map(|(cell, sm)| {
            let m = [mean(sm[0], sm[4]), mean(sm[1], sm[4]), mean(sm[2], sm[4]), mean(sm[3], sm[4])];
            let c = match s.fill {
                FILL_CENTROID => img.data.get((cell.centroid[1] * img.width + cell.centroid[0]) as usize).copied().unwrap_or(m),
                FILL_PALETTE => palette_of(m, &s.palette),
                _ => m,
            };
            [c[0] * cell.shade, c[1] * cell.shade, c[2] * cell.shade, c[3]]
        })
        .collect()
}

/// Distance from `p` to the segment `a b` (f32, the kernel's arithmetic).
pub fn seg_dist(p: [f32; 2], a: [f32; 2], b: [f32; 2]) -> f32 {
    let (abx, aby) = (b[0] - a[0], b[1] - a[1]);
    let (apx, apy) = (p[0] - a[0], p[1] - a[1]);
    let l2 = abx * abx + aby * aby;
    let t = if l2 > 0.0 { ((apx * abx + apy * aby) / l2).clamp(0.0, 1.0) } else { 0.0 };
    let (dx, dy) = (apx - abx * t, apy - aby * t);
    (dx * dx + dy * dy).sqrt()
}

fn fpt(p: [i32; 2]) -> [f32; 2] {
    [p[0] as f32, p[1] as f32]
}

/// (distance to the cell's edges, distance to its nearest point) for pixel centre `p` in cell
/// `id` (∞ where there is none).
pub fn distances(plan: &Plan, id: u32, p: [f32; 2]) -> (f32, f32) {
    let (mut de, mut dp) = (f32::INFINITY, f32::INFINITY);
    let pt = |i: u32| plan.points.get(i as usize).copied().map(fpt);
    if plan.style == STYLE_CRYSTALS {
        let Some(s) = pt(id) else { return (de, dp) };
        let ds = (p[0] - s[0]) * (p[0] - s[0]) + (p[1] - s[1]) * (p[1] - s[1]);
        dp = ds.sqrt();
        let (o0, o1) = (plan.adj_off.get(id as usize), plan.adj_off.get(id as usize + 1));
        if let (Some(&o0), Some(&o1)) = (o0, o1) {
            for &n in plan.adj.get(o0 as usize..o1 as usize).unwrap_or(&[]) {
                let Some(q) = pt(n) else { continue };
                let dq = (p[0] - q[0]) * (p[0] - q[0]) + (p[1] - q[1]) * (p[1] - q[1]);
                let (sx, sy) = (q[0] - s[0], q[1] - s[1]);
                let len = (sx * sx + sy * sy).sqrt();
                if len > 0.0 {
                    de = de.min(((dq - ds) / (2.0 * len)).max(0.0));
                }
            }
        }
        return (de, dp);
    }
    let (Some(t), Some(&border)) = (plan.tris.get(id as usize), plan.border.get(id as usize)) else { return (de, dp) };
    for k in 0..3 {
        let (Some(a), Some(b)) = (pt(t[k]), pt(t[(k + 1) % 3])) else { continue };
        let da = ((p[0] - a[0]) * (p[0] - a[0]) + (p[1] - a[1]) * (p[1] - a[1])).sqrt();
        dp = dp.min(da);
        if border & (1 << k) == 0 {
            de = de.min(seg_dist(p, a, b));
        }
    }
    (de, dp)
}

/// Coverage of a line or dot of `size` px at distance `d` (½ px of anti-aliasing each side).
pub fn coverage(size: f32, d: f32) -> f32 {
    if size <= 0.0 { 0.0 } else { (size * 0.5 + 0.5 - d).clamp(0.0, 1.0) }
}

/// The gradient factor of `cell` at `p`.
pub fn gradient(cell: &super::plan::Cell, p: [f32; 2]) -> f32 {
    let (dx, dy) = (cell.b[0] - cell.a[0], cell.b[1] - cell.a[1]);
    let l2 = dx * dx + dy * dy;
    let t = if l2 > 0.0 { (((p[0] - cell.a[0]) * dx + (p[1] - cell.a[1]) * dy) / l2).clamp(0.0, 1.0) } else { 0.5 };
    cell.fa + (cell.fb - cell.fa) * t
}

/// One output pixel: cell colour `c` (resolved) at pixel (`x`, `y`) of cell `id`, over source
/// pixel `src`.
pub fn shade(plan: &Plan, s: &Settings, id: u32, x: u32, y: u32, c: Px, src: Px) -> Px {
    let c = styled(plan, s, id, [x as f32 + 0.5, y as f32 + 0.5], c, src);
    mix(s, c, src)
}

/// Mix with the original.
pub fn mix(s: &Settings, c: Px, src: Px) -> Px {
    let m = s.mix;
    [src[0] + (c[0] - src[0]) * m, src[1] + (c[1] - src[1]) * m, src[2] + (c[2] - src[2]) * m, src[3] + (c[3] - src[3]) * m]
}

/// The styled colour (before Mix) of cell `id` (colour `c`) at point `p` of the cell's own frame
/// (the pixel centre, or where a moved cell's pixel maps back to, `super::animate`): the
/// gradient, Fill Opacity, the stroke and the points; `src` is the stroke's Source colour.
pub fn styled(plan: &Plan, s: &Settings, id: u32, p: [f32; 2], c: Px, src: Px) -> Px {
    let mut c = c;
    if s.fill == FILL_GRADIENT
        && let Some(cell) = plan.cells.get(id as usize)
    {
        let f = gradient(cell, p);
        c = [c[0] * f, c[1] * f, c[2] * f, c[3]];
    }
    let o = s.fill_opacity;
    c = [c[0] * o, c[1] * o, c[2] * o, c[3] * o];
    if s.stroke_px > 0.0 || s.dot_px > 0.0 {
        let (de, dp) = distances(plan, id, p);
        let sc = s.stroke_solid.unwrap_or(src);
        for k in [coverage(s.stroke_px, de), coverage(s.dot_px, dp)] {
            c = [c[0] + (sc[0] - c[0]) * k, c[1] + (sc[1] - c[1]) * k, c[2] + (sc[2] - c[2]) * k, c[3] + (sc[3] - c[3]) * k];
        }
    }
    c
}

/// The whole frame on the CPU: ids, sums, resolve and draw.
pub fn render(plan: &Plan, s: &Settings, img: &Image) -> Image {
    render_with(plan, s, img, None)
}

/// [`render`], drawing the moved cells' `pieces` (Build / Extrude / Shatter-out,
/// `super::animate`) when given: their colours are the cells' as they lie unmoved.
pub fn render_with(plan: &Plan, s: &Settings, img: &Image, pieces: Option<&[super::animate::Piece]>) -> Image {
    let ids = cell_ids(plan);
    let cells = resolve(plan, s, img, &sums(img, &ids, plan.cells.len()));
    let w = img.width as usize;
    // Build / Extrude / Shatter-out: the moved cells' pieces.
    if let Some(pieces) = pieces {
        let (cols, off, list) = super::animate::piece_bins(pieces, img.width, img.height);
        let data = img
            .data
            .par_iter()
            .enumerate()
            .map(|(i, &src)| {
                let (x, y) = ((i % w) as u32, (i / w) as u32);
                let c = super::animate::piece_at(pieces, cols, &off, &list, x, y)
                    .and_then(|pc| Some((pc, *cells.get(pc.cell as usize)?)))
                    .map_or([0.0; 4], |(pc, c)| super::animate::piece_colour(plan, s, pc, c, x, y, src));
                mix(s, c, src)
            })
            .collect();
        return Image { width: img.width, height: img.height, data };
    }
    let data = img
        .data
        .par_iter()
        .enumerate()
        .map(|(i, &src)| {
            let id = ids[i];
            let Some(&c) = cells.get(id as usize) else { return src };
            shade(plan, s, id, (i % w) as u32, (i / w) as u32, c, src)
        })
        .collect();
    Image { width: img.width, height: img.height, data }
}

#[cfg(test)]
#[path = "cells_tests.rs"]
mod tests;

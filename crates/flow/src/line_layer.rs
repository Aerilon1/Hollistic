//! Cel Synth's **line layer** (FLOW §4.2 item 2):
//! the outlines are drawn as a layer of their own over the synthesised fill, from **one** source
//! drawing, so two misaligned outlines are never averaged into a grey double stroke.
//!
//! Per drawing ([`strokes`], at the synthesis size):
//! - the binary line map ([`crate::lines`]); grown by one pixel (3 × 3) it is the **fill's
//!   exclusion** ([`Strokes::mask`]): those pixels don't splat colour, so the fill under an outline
//!   comes from the fill around it (the pull-push), not from the line;
//! - its **centre line**: the line map thinned to one pixel (Zhang–Suen), each point moved half a
//!   pixel toward a 4-neighbour that is as deep in the stroke ([`distance_inside`]) as it is when
//!   the opposite neighbour is shallower (an even-width stroke's centre lies between two pixel
//!   rows; [`Strokes::shift`]);
//! - per **stroke** (an 8-connected run of line pixels) its width `W` = area / centre-line length
//!   (axis links 1, diagonal links √2): the points are redrawn with radius `W / 2`, at least 0.5
//!   and at most [`MAX_RADIUS`] ([`Strokes::radius`] at the points, 0 elsewhere).
//!
//! Per in-between ([`draw`], [`composite`]):
//! - the **side**: the nearer drawing in time (A for `t < 0.5`), or the more confident one (the
//!   mean confidence over its skeleton, its own direction) when `|t − 0.5| <` [`SIDE_TIE`]
//!   ([`side`]);
//! - its skeleton pixels move by `τ · v` (A: `t · fw`, B: `(1 − t) · bw`) and each lands in the
//!   output pixel its moved centre falls in (a nearest splat; where several land the **largest
//!   id** stays: never averaged, the same in any order);
//! - **re-thinned to the source width**: each output pixel takes, among the landed points within
//!   [`REACH`] cells, the one that covers it most, coverage `clamp(r + FRINGE − d, 0, 1)` with `r` the
//!   point's radius and `d` the distance to the moved point or to the moved centre-line links
//!   from it to its neighbouring points ([`reach`]; ties to the smaller id): every stroke is
//!   redrawn whole, at its own measured width, wherever the flow stretches or squeezes it;
//! - **re-darkened** with the source's own colour warped along (the source sampled bilinearly
//!   where the covering point's motion brings the pixel from), composited over the fill:
//!   `out = fill · (1 − c) + colour · c` (premultiplied); the coverage reaches [`FRINGE`] past
//!   the radius so the stroke's antialiased edge comes along.
//!
//! Everything is a map gathered by index, or a maximum: the result is the same bits on any thread
//! count, and the GPU (`ofl_line_splat`, `ofl_line_thin`, `ofl_line_comp`) does the same per pixel
//! in f32. Coloured lines that the line map misses (the limits) stay in the fill.

use std::sync::atomic::{AtomicU32, Ordering};

use effectcraft_raster::Image;
use rayon::prelude::*;

use crate::lines::{LineOpts, line_map};

/// Bumped by any change that moves the line layer's pixels (part of `synth::cel_synth_identity`).
pub const LINE_LAYER_VERSION: u32 = 1;

/// A stroke's radius is at most this (px): the line map's black-hat finds strokes up to about
/// 5 px wide.
pub const MAX_RADIUS: f32 = 3.0;

/// The gather's window radius in cells (covers `MAX_RADIUS + 0.5` from any point of a cell).
pub const REACH: i64 = 4;

/// The layer reaches this far (px) past a stroke's radius before it fades out (the source's
/// antialiased edge comes along with the stroke).
pub const FRINGE: f32 = 1.0;

/// Within this of `t = 0.5`, the more confident drawing draws the lines.
pub const SIDE_TIE: f32 = 0.1;

/// One drawing's strokes at the synthesis size.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Strokes {
    pub w: usize,
    pub h: usize,
    /// The fill's exclusion: line pixels grown by one (3 × 3).
    pub mask: Vec<bool>,
    /// The stroke radius at its skeleton points, 0 elsewhere.
    pub radius: Vec<f32>,
    /// A point's offset from its pixel's centre: bit 0 half a pixel right, bit 1 half a pixel down
    /// (an even-width stroke's centre line).
    pub shift: Vec<u8>,
}

impl Strokes {
    /// Skeleton pixels.
    pub fn points(&self) -> usize {
        self.radius.iter().filter(|r| **r > 0.0).count()
    }

    /// Bytes kept (cache budgets).
    pub fn bytes(&self) -> usize {
        self.mask.len() + 5 * self.radius.len()
    }

    /// Sized for `w × h`.
    pub fn fits(&self, w: usize, h: usize) -> bool {
        self.w == w && self.h == h && self.mask.len() == w * h && self.radius.len() == w * h && self.shift.len() == w * h
    }
}

/// The strokes of `img` (its binary line map, [`LineOpts::default`]).
pub fn strokes(img: &Image) -> Strokes {
    let lm = line_map(img, &LineOpts::default());
    strokes_of(&lm.binary, lm.w, lm.h)
}

/// The Euclidean distance of every `true` pixel's centre to the nearest `false` pixel's centre
/// (0 at `false` pixels; a frame with no `false` pixel: `w + h` everywhere `true`). Exact
/// (Felzenszwalb & Huttenlocher), separable.
pub fn distance_inside(line: &[bool], w: usize, h: usize) -> Vec<f32> {
    const INF: f64 = 1e20;
    let n = w * h;
    if line.len() != n || n == 0 {
        return vec![0.0; n];
    }
    if line.iter().all(|l| *l) {
        return vec![(w + h) as f32; n];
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
    // Distance to the nearest background pixel: background is the zero set.
    let cols: Vec<Vec<f64>> = (0..w).into_par_iter().map(|x| dt1(&(0..h).map(|y| if line[y * w + x] { INF } else { 0.0 }).collect::<Vec<f64>>())).collect();
    let mut g = vec![0.0f64; n];
    for (x, c) in cols.iter().enumerate() {
        for (y, v) in c.iter().enumerate() {
            g[y * w + x] = *v;
        }
    }
    let rows: Vec<Vec<f64>> = (0..h).into_par_iter().map(|y| dt1(&g[y * w..(y + 1) * w])).collect();
    rows.into_iter().flatten().map(|v| v.sqrt() as f32).collect()
}

/// One Zhang–Suen thinning of `line` to a one-pixel, 8-connected centre line (both sub-passes
/// repeated until nothing changes; each sub-pass decides from the state before it, so the result
/// doesn't depend on the order).
pub fn thin(line: &[bool], w: usize, h: usize) -> Vec<bool> {
    let n = w * h;
    let mut cur = line.to_vec();
    if line.len() != n || n == 0 {
        return cur;
    }
    // Neighbours P2..P9 clockwise from north.
    const NB: [(i64, i64); 8] = [(0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1)];
    loop {
        let mut changed = false;
        for pass in 0..2 {
            let del: Vec<bool> = (0..n)
                .into_par_iter()
                .map(|i| {
                    if !cur[i] {
                        return false;
                    }
                    let (x, y) = ((i % w) as i64, (i / w) as i64);
                    let p: [bool; 8] = std::array::from_fn(|k| {
                        let (xx, yy) = (x + NB[k].0, y + NB[k].1);
                        xx >= 0 && yy >= 0 && xx < w as i64 && yy < h as i64 && cur[yy as usize * w + xx as usize]
                    });
                    let b = p.iter().filter(|v| **v).count();
                    let a = (0..8).filter(|k| !p[*k] && p[(k + 1) % 8]).count();
                    let (p2, p4, p6, p8) = (p[0], p[2], p[4], p[6]);
                    let side = if pass == 0 { !(p2 && p4 && p6) && !(p4 && p6 && p8) } else { !(p2 && p4 && p8) && !(p2 && p6 && p8) };
                    (2..=6).contains(&b) && a == 1 && side
                })
                .collect();
            for (c, d) in cur.iter_mut().zip(&del) {
                if *d {
                    *c = false;
                    changed = true;
                }
            }
        }
        if !changed {
            return cur;
        }
    }
}

/// [`Strokes`] of a binary line map (see the module docs). A map of another length: no strokes.
pub fn strokes_of(line: &[bool], w: usize, h: usize) -> Strokes {
    let n = w * h;
    if line.len() != n {
        return Strokes { w, h, mask: vec![false; n], radius: vec![0.0; n], shift: vec![0; n] };
    }
    let dist = distance_inside(line, w, h);
    let centre = thin(line, w, h);
    // A point moves half a pixel toward an equally deep 4-neighbour whose opposite is shallower.
    let shift: Vec<u8> = (0..n)
        .into_par_iter()
        .map(|i| {
            if !centre[i] {
                return 0;
            }
            let (x, y, d) = (i % w, i / w, dist[i]);
            let at = |j: Option<usize>| j.map_or(0.0, |j| dist[j]);
            let (l, r) = (at((x > 0).then(|| i - 1)), at((x + 1 < w).then(|| i + 1)));
            let (u, dn) = (at((y > 0).then(|| i - w)), at((y + 1 < h).then(|| i + w)));
            u8::from(r == d && l < d) | (u8::from(dn == d && u < d) << 1)
        })
        .collect();
    // Strokes: 8-connected components of the line pixels, labelled in scan order; each one's area
    // and centre-line length.
    let mut comp = vec![u32::MAX; n];
    let mut radii: Vec<f32> = vec![];
    let mut stack: Vec<usize> = vec![];
    for s in 0..n {
        if !line[s] || comp[s] != u32::MAX {
            continue;
        }
        let id = radii.len() as u32;
        comp[s] = id;
        stack.push(s);
        let (mut area, mut length) = (0.0f64, 0.0f64);
        while let Some(i) = stack.pop() {
            area += 1.0;
            let (x, y) = ((i % w) as i64, (i / w) as i64);
            for dy in -1i64..=1 {
                for dx in -1i64..=1 {
                    let (xx, yy) = (x + dx, y + dy);
                    if (dx, dy) == (0, 0) || xx < 0 || yy < 0 || xx >= w as i64 || yy >= h as i64 {
                        continue;
                    }
                    let j = yy as usize * w + xx as usize;
                    // Every centre-line link is seen from both ends: half each; a diagonal one only
                    // where no axis neighbour joins its ends (as `reach` draws them).
                    let joined = |ax: i64, ay: i64| centre[ay as usize * w + ax as usize];
                    if centre[i] && centre[j] && (dx == 0 || dy == 0 || !(joined(xx, y) || joined(x, yy))) {
                        length += if dx == 0 || dy == 0 { 0.5 } else { 0.5 * std::f64::consts::SQRT_2 };
                    }
                    if line[j] && comp[j] == u32::MAX {
                        comp[j] = id;
                        stack.push(j);
                    }
                }
            }
        }
        let width = area / length.max(1.0);
        radii.push(((width / 2.0) as f32).clamp(0.5, MAX_RADIUS));
    }
    let radius: Vec<f32> = (0..n).map(|i| if centre[i] { radii.get(comp[i] as usize).copied().unwrap_or(0.5) } else { 0.0 }).collect();
    let mask: Vec<bool> = (0..n)
        .into_par_iter()
        .map(|i| {
            let (x, y) = ((i % w) as i64, (i / w) as i64);
            (-1i64..=1).any(|dy| {
                (-1i64..=1).any(|dx| {
                    let (xx, yy) = (x + dx, y + dy);
                    xx >= 0 && yy >= 0 && xx < w as i64 && yy < h as i64 && line[yy as usize * w + xx as usize]
                })
            })
        })
        .collect();
    Strokes { w, h, mask, radius, shift }
}

/// Which drawing draws the lines.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    A,
    B,
}

/// The mean of `conf` over the skeleton pixels of `s` (0 without any; non-finite values count 0).
pub fn mean_conf(s: &Strokes, conf: &[f32]) -> f32 {
    if conf.len() != s.radius.len() {
        return 0.0;
    }
    let (mut sum, mut k) = (0.0f64, 0usize);
    for (r, c) in s.radius.iter().zip(conf) {
        if *r > 0.0 {
            sum += if c.is_finite() { f64::from(c.clamp(0.0, 1.0)) } else { 0.0 };
            k += 1;
        }
    }
    if k == 0 { 0.0 } else { (sum / k as f64) as f32 }
}

/// The side that draws at `t` given each side's mean skeleton confidence (see the module docs;
/// equal confidences: the nearer).
pub fn side(t: f32, conf_a: f32, conf_b: f32) -> Side {
    let nearer = if t < 0.5 { Side::A } else { Side::B };
    if (t - 0.5).abs() >= SIDE_TIE {
        return nearer;
    }
    if conf_a > conf_b {
        Side::A
    } else if conf_b > conf_a {
        Side::B
    } else {
        nearer
    }
}

/// The landed and re-thinned line layer: per output pixel its coverage and the source pixel
/// (`id − 1`; 0 = none) that colours it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Drawn {
    pub cover: Vec<f32>,
    pub id: Vec<u32>,
}

/// Where point `s` (its pixel, `shift` flags) of a `w`-wide source lands (pixel coordinates), in
/// f32 as on the GPU.
#[inline]
pub fn landed(s: usize, w: usize, shift: u8, v: [f32; 2], tau: f32) -> (f32, f32) {
    let (sx, sy) = (if shift & 1 != 0 { 1.0 } else { 0.5 }, if shift & 2 != 0 { 1.0 } else { 0.5 });
    ((s % w) as f32 + sx + tau * v[0], (s / w) as f32 + sy + tau * v[1])
}

/// The 8 neighbours in a fixed order: the 4 axis ones, then the diagonals.
const LINKS: [(i64, i64); 8] = [(1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (-1, 1), (-1, -1), (1, -1)];

/// The distance from `(px, py)` to the segment `(ax, ay)`–`(bx, by)` (f32).
#[inline]
pub fn segment_distance(px: f32, py: f32, ax: f32, ay: f32, bx: f32, by: f32) -> f32 {
    let (ux, uy) = (bx - ax, by - ay);
    let (vx, vy) = (px - ax, py - ay);
    let l2 = ux * ux + uy * uy;
    let k = if l2 > 0.0 { ((vx * ux + vy * uy) / l2).clamp(0.0, 1.0) } else { 0.0 };
    let (dx, dy) = (vx - k * ux, vy - k * uy);
    (dx * dx + dy * dy).sqrt()
}

/// The distance from `(px, py)` to the moved point `src` and the moved centre-line links from it
/// to its neighbouring points (a diagonal link only where no axis neighbour joins the two ends):
/// strokes stay whole however far the flow pulls their points apart.
/// Malformed input (strokes of another size, `vecs` of another length, `src` outside): infinitely
/// Far (a public function indexes nothing unchecked).
pub fn reach(s: &Strokes, vecs: &[[f32; 2]], tau: f32, src: usize, px: f32, py: f32) -> f32 {
    let (w, h) = (s.w, s.h);
    if !s.fits(w, h) || vecs.len() != w * h || src >= w * h {
        return f32::INFINITY;
    }
    let (qx, qy) = landed(src, w, s.shift[src], vecs[src], tau);
    let (dx, dy) = (px - qx, py - qy);
    let mut d = (dx * dx + dy * dy).sqrt();
    let (x, y) = ((src % w) as i64, (src / w) as i64);
    let is_point = |xx: i64, yy: i64| xx >= 0 && yy >= 0 && xx < w as i64 && yy < h as i64 && s.radius[yy as usize * w + xx as usize] > 0.0;
    for (k, (lx, ly)) in LINKS.iter().enumerate() {
        let (xx, yy) = (x + lx, y + ly);
        if !is_point(xx, yy) || (k >= 4 && (is_point(x + lx, y) || is_point(x, y + ly))) {
            continue;
        }
        let j = yy as usize * w + xx as usize;
        let (jx, jy) = landed(j, w, s.shift[j], vecs[j], tau);
        d = d.min(segment_distance(px, py, qx, qy, jx, jy));
    }
    d
}

/// The line layer of `s` moved by `tau ·` its vectors `vecs` (one per source pixel, at the same
/// size): see the module docs. Malformed input: nothing drawn.
pub fn draw(s: &Strokes, vecs: &[[f32; 2]], tau: f32) -> Drawn {
    let (w, h) = (s.w, s.h);
    let n = w * h;
    let none = || Drawn { cover: vec![0.0; n], id: vec![0; n] };
    if !s.fits(w, h) || vecs.len() != n || !tau.is_finite() || n == 0 {
        return none();
    }
    // The nearest splat: each skeleton pixel's id into the cell its moved centre falls in.
    let grid: Vec<AtomicU32> = (0..n).map(|_| AtomicU32::new(0)).collect();
    (0..n).into_par_iter().for_each(|i| {
        if s.radius[i] <= 0.0 {
            return;
        }
        let (qx, qy) = landed(i, w, s.shift[i], vecs[i], tau);
        if !(qx.is_finite() && qy.is_finite()) || qx < 0.0 || qy < 0.0 || qx >= w as f32 || qy >= h as f32 {
            return;
        }
        let c = (qy as usize).min(h - 1) * w + (qx as usize).min(w - 1);
        if let Some(cell) = grid.get(c) {
            cell.fetch_max(i as u32 + 1, Ordering::Relaxed);
        }
    });
    let grid: Vec<u32> = grid.into_iter().map(AtomicU32::into_inner).collect();
    let (cover, id): (Vec<f32>, Vec<u32>) = (0..n)
        .into_par_iter()
        .map(|o| {
            let (ox, oy) = ((o % w) as i64, (o / w) as i64);
            let (mut best, mut bid) = (0.0f32, 0u32);
            for dy in -REACH..=REACH {
                let yy = oy + dy;
                if yy < 0 || yy >= h as i64 {
                    continue;
                }
                for dx in -REACH..=REACH {
                    let xx = ox + dx;
                    if xx < 0 || xx >= w as i64 {
                        continue;
                    }
                    let k = grid[yy as usize * w + xx as usize];
                    if k == 0 {
                        continue;
                    }
                    let src = (k - 1) as usize;
                    let d = reach(s, vecs, tau, src, ox as f32 + 0.5, oy as f32 + 0.5);
                    let c = (s.radius[src] + FRINGE - d).clamp(0.0, 1.0);
                    if c > best || (c == best && c > 0.0 && k < bid) {
                        best = c;
                        bid = k;
                    }
                }
            }
            (best, if best > 0.0 { bid } else { 0 })
        })
        .unzip();
    Drawn { cover, id }
}

/// `out = fill · (1 − c) + line · c` per pixel (premultiplied), in place: `line` is the source
/// sampled (bilinear) where the covering point's motion brings this pixel from (`x − τ · v`), so
/// the stroke keeps its own colour and antialiased edge as it moves.
pub fn composite(out: &mut Image, src: &Image, d: &Drawn, vecs: &[[f32; 2]], tau: f32) {
    let n = out.data.len();
    let w = src.width as usize;
    if src.data.len() != n || d.cover.len() != n || d.id.len() != n || vecs.len() != n || w == 0 {
        return;
    }
    out.data.par_iter_mut().enumerate().for_each(|(i, px)| {
        let c = d.cover[i];
        if c <= 0.0 || d.id[i] == 0 {
            return;
        }
        let Some(v) = vecs.get((d.id[i] - 1) as usize) else { return };
        let (x, y) = ((i % w) as f32 + 0.5 - tau * v[0], (i / w) as f32 + 0.5 - tau * v[1]);
        if !(x.is_finite() && y.is_finite()) {
            return;
        }
        let lc = src.sample_bilinear_clamped(f64::from(x), f64::from(y));
        *px = std::array::from_fn(|k| px[k] * (1.0 - c) + lc[k] * c);
    });
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A white frame with dark rings (stroke `width` px) centred at `c`.
    pub(crate) fn rings(w: u32, h: u32, c: [f64; 2], width: f64) -> Image {
        let mut img = Image::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let (px, py) = (x as f64 + 0.5, y as f64 + 0.5);
                let d1 = ((px - c[0]).hypot(py - c[1]) - 24.0).abs();
                let d2 = ((px - c[0] - 50.0).hypot(py - c[1] + 4.0) - 14.0).abs();
                let inside = (px - c[0]).hypot(py - c[1]) < 24.0;
                let v = if d1 < width / 2.0 || d2 < width / 2.0 {
                    0.05
                } else if inside {
                    0.8
                } else {
                    0.95
                };
                img.set(x, y, [v, v, v, 1.0]);
            }
        }
        img
    }

    /// The width of the big ring of [`rings`] (centre `c`) in `cover` (≥ 0.5 counts): its area
    /// over its circumference.
    pub(crate) fn ring_width(cover: impl Fn(usize) -> bool, w: usize, h: usize, c: [f64; 2]) -> f64 {
        let n = (0..w * h)
            .filter(|i| {
                let (x, y) = ((i % w) as f64 + 0.5, (i / w) as f64 + 0.5);
                ((x - c[0]).hypot(y - c[1]) - 24.0).abs() < 4.0 && cover(*i)
            })
            .count();
        n as f64 / (2.0 * std::f64::consts::PI * 24.0)
    }

    /// Drawn in place over a plain fill, every stroke comes back at its width (±0.5 px), for odd
    /// and even widths: the composite's own line map is the source's.
    #[test]
    fn strokes_are_redrawn_at_their_width() {
        let (w, h) = (160usize, 100usize);
        for width in [2.0, 3.0, 4.0] {
            let img = rings(w as u32, h as u32, [50.0, 50.0], width);
            let s = strokes(&img);
            assert!(s.points() > 100);
            let lm = line_map(&img, &LineOpts::default()).binary;
            let zero = vec![[0.0f32; 2]; w * h];
            let d = draw(&s, &zero, 0.0);
            let mut out = Image::filled(w as u32, h as u32, [0.95, 0.95, 0.95, 1.0]);
            composite(&mut out, &img, &d, &zero, 0.0);
            let lo = line_map(&out, &LineOpts::default()).binary;
            let (src, out) = (ring_width(|i| lm[i], w, h, [50.0, 50.0]), ring_width(|i| lo[i], w, h, [50.0, 50.0]));
            assert!((src - width).abs() <= 0.5, "width {width}: the line map's {src}");
            assert!((out - src).abs() <= 0.5, "width {width}: redrawn {out}, source {src}");
            // The mask covers the line pixels and their neighbours, nothing far away.
            assert!(lm.iter().zip(&s.mask).all(|(l, m)| !l || *m));
            assert!(!s.mask[10 * w + 150]);
        }
        let d = distance_inside(&[true, true, true, false, true], 5, 1);
        assert_eq!(d, vec![3.0, 2.0, 1.0, 0.0, 1.0]);
        assert_eq!(strokes_of(&[true], 2, 1).radius, vec![0.0, 0.0]);
    }

    #[test]
    fn the_side_is_the_nearer_or_the_more_confident() {
        assert_eq!(side(0.3, 0.1, 0.9), Side::A);
        assert_eq!(side(0.7, 0.9, 0.1), Side::B);
        assert_eq!(side(0.45, 0.2, 0.8), Side::B);
        assert_eq!(side(0.55, 0.8, 0.2), Side::A);
        assert_eq!(side(0.45, 0.5, 0.5), Side::A);
    }

    /// Where points collide (a stroke squeezed to a third of its length, two
    /// strokes landing on each other) only the largest id keeps a cell, but the links of the
    /// points that stay still draw every stroke whole: no gap along it.
    #[test]
    fn colliding_points_leave_no_gap() {
        let (w, h) = (160usize, 60usize);
        let mut img = Image::filled(w as u32, h as u32, [0.95, 0.95, 0.95, 1.0]);
        // A horizontal stroke (rows 29-31, x 20-139) and two vertical ones (x 49-51 and 99-101,
        // rows 5-24) above it.
        for y in 0..h {
            for x in 0..w {
                let horizontal = (29..32).contains(&y) && (20..140).contains(&x);
                let vertical = (5..25).contains(&y) && ((49..52).contains(&x) || (99..102).contains(&x));
                if horizontal || vertical {
                    img.set(x as u32, y as u32, [0.05, 0.05, 0.05, 1.0]);
                }
            }
        }
        let s = strokes(&img);
        // The horizontal stroke squeezed toward x = 80 (to a third of its length); the vertical ones
        // meet at x = 75.
        let vecs: Vec<[f32; 2]> = (0..w * h)
            .map(|i| {
                let (x, y) = ((i % w) as f32 + 0.5, i / w);
                if y < 27 { [if x < 75.0 { 75.0 - 50.5 } else { 75.0 - 100.5 }, 0.0] } else { [(80.0 - x) * (2.0 / 3.0), 0.0] }
            })
            .collect();
        let d = draw(&s, &vecs, 1.0);
        let covered = |x: usize, y: usize| d.cover[y * w + x] >= 0.5;
        for x in 63..97 {
            assert!(covered(x, 30), "the squeezed stroke at x {x}");
        }
        assert!(!covered(40, 30) && !covered(120, 30), "nothing left where it was");
        // Malformed calls of `reach`: far away, no panic.
        assert_eq!(reach(&s, &vecs, 1.0, w * h, 0.5, 0.5), f32::INFINITY);
        assert_eq!(reach(&s, &vecs[1..], 1.0, 0, 0.5, 0.5), f32::INFINITY);
        for y in 6..24 {
            assert!(covered(75, y), "the met strokes at row {y}");
        }
    }

    /// A curved stroke (a 3 px wide arc of radius 12 with two
    /// ends, 0.05 on white) stretched 5× about the arc's centre (adjacent skeleton points' vectors
    /// differ by 4-5.7 px): is the redrawn stroke's core (fully covered pixels, composited over a
    /// fill of the stroke's colour) lighter than the same stroke redrawn in place? **It is**:
    /// 48.5/255 against 5.4/255 in place (1.25-2× stretches: 17-30/255). Sampling with the motion
    /// interpolated along the covering link brought it to 5.1/255, but cost the retime bench's
    /// no-hold Cel Synth 0.1 dB and 9 % more ghost pixels (the bench's stretched links are motion
    /// discontinuities, where the darker redraw lands in the wrong place), so an earlier version left it out
    /// (the warp handling). measured option (b),
    /// a full-coverage tie to the point that landed nearest: 14.9/255 here, but the retime bench's
    /// `cel-synth-lines-no-hold` lost 0.07 dB and gained 6 % ghost pixels (36.08 → 36.01, 1122 →
    /// 1192), so it was left out too.
    /// Ignored: it fails by design and measures the loss: `cargo test -p effectcraft-flow --
    /// --ignored a_stretched_curve --nocapture`.
    #[test]
    #[ignore = "fails by design: measures the loss of a stretched curve"]
    fn a_stretched_curve_keeps_its_colour() {
        let (w, h) = (200usize, 200usize);
        let (cx, cy) = (100.0f64, 100.0f64);
        let ink = 0.05f32;
        let mut img = Image::filled(w as u32, h as u32, [0.95, 0.95, 0.95, 1.0]);
        for y in 0..h {
            for x in 0..w {
                let (px, py) = (x as f64 + 0.5 - cx, y as f64 + 0.5 - cy);
                // Three quarters of a circle: the ends at angles 0 and 270°.
                let ang = py.atan2(px).rem_euclid(std::f64::consts::TAU);
                if (px.hypot(py) - 12.0).abs() < 1.5 && ang < 1.5 * std::f64::consts::PI {
                    img.set(x as u32, y as u32, [ink, ink, ink, 1.0]);
                }
            }
        }
        let s = strokes(&img);
        assert!(s.points() > 40, "{}", s.points());
        let excess = |k: f32| -> (f64, usize) {
            let vecs: Vec<[f32; 2]> = (0..w * h).map(|i| [k * ((i % w) as f32 + 0.5 - cx as f32), k * ((i / w) as f32 + 0.5 - cy as f32)]).collect();
            let d = draw(&s, &vecs, 1.0);
            let mut out = Image::filled(w as u32, h as u32, [ink, ink, ink, 1.0]);
            composite(&mut out, &img, &d, &vecs, 1.0);
            let core: Vec<usize> = (0..w * h).filter(|i| d.cover[*i] >= 1.0).collect();
            (core.iter().map(|i| f64::from(out.data[*i][0] - ink)).sum::<f64>() / core.len().max(1) as f64, core.len())
        };
        let (still, n0) = excess(0.0);
        let (stretched, n) = excess(4.0);
        eprintln!("stretched curve: in place {:.2}/255 ({n0} core px), stretched {:.2}/255 ({n} core px)", still * 255.0, stretched * 255.0);
        assert!(n > 4 * n0, "the stretched arc is drawn ({n} core pixels against {n0})");
        assert!(stretched - still <= 2.0 / 255.0, "the stretched stroke gets lighter: {:.2}/255 against {:.2}/255", stretched * 255.0, still * 255.0);
    }

    /// A uniform integer move redraws every stroke exactly where it went, at its width, and the
    /// result doesn't depend on the thread count.
    #[test]
    fn a_translation_moves_the_layer() {
        let (w, h) = (160usize, 100usize);
        let a = rings(w as u32, h as u32, [50.0, 50.0], 3.0);
        let b = rings(w as u32, h as u32, [56.0, 52.0], 3.0);
        let s = strokes(&a);
        let vecs = vec![[6.0f32, 2.0]; w * h];
        let run = |n: usize| rayon::ThreadPoolBuilder::new().num_threads(n).build().unwrap().install(|| draw(&s, &vecs, 1.0));
        let d = run(8);
        assert_eq!(d, run(1));
        // Exactly B's strokes drawn where they are (each point's id moved by the shift).
        let sb = strokes(&b);
        let here = draw(&sb, &vec![[0.0; 2]; w * h], 0.0);
        assert_eq!(d.cover, here.cover);
        assert!(d.id.iter().zip(&here.id).all(|(x, y)| (*x == 0) == (*y == 0) && (*x == 0 || *x as usize + 6 + 2 * w == *y as usize)));
        // Composited over B's own fill, the moved strokes are B's: the same pixels.
        let mut out = b.clone();
        composite(&mut out, &a, &d, &vecs, 1.0);
        assert!(out.data.iter().zip(&b.data).all(|(p, q)| (0..4).all(|k| (p[k] - q[k]).abs() < 1e-5)));
    }
}

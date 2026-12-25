//! **flow guides** (FLOW §2, §4.1 item 6): points
//! the user names as going from `a` on a pair's first frame to `b` on its second (working-size
//! pixels), which the flow honours.
//!
//! - **In the refinement** ([`crate::refine::refine_guided`]) each guide adds the quadratic data
//!   term `λ_g · |v(a) − (b − a)|²`, distributed bilinearly onto the four pixels around `a`, on
//!   every pyramid level ([`Guides::level`]: `a` and `b − a` divided by the level's `2^l`).
//!   `λ_g` = [`LAMBDA`] × strength dominates the data and smoothness terms (they stay below about
//!   2·10³ per pixel).
//! - **In DIS** every pixel within [`START_RADIUS`] px (working size, scaled per level) of a guide
//!   starts from the nearest guide's displacement: the level's initial field and background
//!   hypothesis are set to it there ([`LevelGuides::start`]), so the patches around a guide start
//!   from it (both of a patch's starts agree) and Gauss–Newton refines from there. A repetitive
//!   texture DIS reads one period off is read right around the guide.
//! - The **backward** field gets the guides reversed ([`Guides::reversed`]).
//! - **Paths** ([`path_pairs`]): a Bézier path at both drawings gives correspondences at
//!   [`PATH_SAMPLES`] samples per segment (parametric positions matched); paths with different
//!   vertex counts are resampled by arc length instead.
//! - **Neural and fused flows** ([`correct_in_segments`]): a thin-plate correction from the guides
//!   (the `pins::local_field`) applied only inside the segment that contains each guide, so a
//!   guide never bends a neighbouring cel.
//! - **The key** ([`Guides::hash`]): FNV-1a of [`GUIDES_VERSION`], the strength and every guide's
//!   coordinates: a pair's guided flow is keyed by its own guides only.
//!
//! No guides (or strength 0) is exactly the unguided flow: every function here then leaves its
//! input as it is.

use rayon::prelude::*;

use crate::pins::{self, PinPx};

/// Moves every guided pair's key.
pub const GUIDES_VERSION: u32 = 1;
/// The guide term's weight at strength 1 (per guide, before its bilinear split).
pub const LAMBDA: f32 = 1.0e5;
/// DIS starts from a guide's displacement within this many working-size pixels of it.
pub const START_RADIUS: f64 = 16.0;
/// Samples per Bézier segment of a guide path.
pub const PATH_SAMPLES: usize = 32;
/// Most guides one pair takes (a path's samples included; further ones are dropped).
pub const MAX_GUIDES: usize = 4096;

/// One correspondence: `a` on the pair's first frame lands on `b` on its second (pixels of the
/// frames' grid, continuous: a pixel's centre is `i + 0.5`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Guide {
    pub a: [f32; 2],
    pub b: [f32; 2],
}

impl Guide {
    fn finite(&self) -> bool {
        self.a.iter().chain(&self.b).all(|v| v.is_finite())
    }
}

/// A pair's guides and their strength (0…1).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Guides {
    pub list: Vec<Guide>,
    pub strength: f32,
}

/// One level's guide terms: per pixel `[Σ λw, Σ λw·dx, Σ λw·dy]` (the refinement) and `[on, dx,
/// dy]` (DIS's start: the nearest guide's displacement within the radius), level pixels.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LevelGuides {
    pub w: usize,
    pub h: usize,
    pub terms: Vec<[f32; 3]>,
    pub start: Vec<[f32; 3]>,
}

impl Guides {
    /// `list` (non-finite guides dropped, at most [`MAX_GUIDES`]) at `strength` (clamped to 0…1).
    pub fn new(list: Vec<Guide>, strength: f32) -> Guides {
        let list: Vec<Guide> = list.into_iter().filter(Guide::finite).take(MAX_GUIDES).collect();
        let strength = if strength.is_finite() { strength.clamp(0.0, 1.0) } else { 0.0 };
        Guides { list, strength }
    }

    /// Nothing to honour: the unguided flow.
    pub fn is_empty(&self) -> bool {
        self.list.is_empty() || self.strength <= 0.0 || !self.strength.is_finite()
    }

    /// The same guides from the second frame to the first (the backward field's).
    pub fn reversed(&self) -> Guides {
        Guides { list: self.list.iter().map(|g| Guide { a: g.b, b: g.a }).collect(), strength: self.strength }
    }

    /// Every coordinate times `k` per axis (source pixels → the working grid).
    pub fn scaled(&self, k: [f32; 2]) -> Guides {
        let s = |p: [f32; 2]| [p[0] * k[0], p[1] * k[1]];
        Guides { list: self.list.iter().map(|g| Guide { a: s(g.a), b: s(g.b) }).collect(), strength: self.strength }
    }

    /// FNV-1a 64 of [`GUIDES_VERSION`], the strength and every guide's coordinates' bits, in
    /// order (the cache-key contract).
    pub fn hash(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mut eat = |v: u32| {
            for b in v.to_le_bytes() {
                h ^= b as u64;
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
        };
        eat(GUIDES_VERSION);
        eat(self.strength.to_bits());
        eat(self.list.len() as u32);
        for g in &self.list {
            for v in g.a.iter().chain(&g.b) {
                eat(v.to_bits());
            }
        }
        h
    }

    /// The terms on level `level` (a `w × h` grid whose coordinates are the frames' / `2^level`).
    pub fn level(&self, w: usize, h: usize, level: usize) -> LevelGuides {
        let n = w * h;
        let mut out = LevelGuides { w, h, terms: vec![[0.0; 3]; n], start: vec![[0.0; 3]; n] };
        if self.is_empty() || n == 0 {
            return out;
        }
        let k = (1u64 << level.min(30)) as f32;
        let lam = LAMBDA * self.strength;
        let mut dist = vec![f32::INFINITY; n];
        let r = (START_RADIUS as f32 / k).max(1.0);
        let reach = r + 1.5;
        for g in &self.list {
            let (ax, ay) = (g.a[0] / k, g.a[1] / k);
            let d = [(g.b[0] - g.a[0]) / k, (g.b[1] - g.a[1]) / k];
            if !(ax >= 0.0 && ay >= 0.0 && ax <= w as f32 && ay <= h as f32) || !d[0].is_finite() || !d[1].is_finite() {
                continue;
            }
            // The data term on the four pixel centres around `a`, bilinear (edges repeated).
            let (fx, fy) = (ax - 0.5, ay - 0.5);
            let (x0, y0) = (fx.floor(), fy.floor());
            let (tx, ty) = (fx - x0, fy - y0);
            let clampi = |v: f32, m: usize| (v.max(0.0) as usize).min(m - 1);
            for (dx, dy, wt) in [(0.0, 0.0, (1.0 - tx) * (1.0 - ty)), (1.0, 0.0, tx * (1.0 - ty)), (0.0, 1.0, (1.0 - tx) * ty), (1.0, 1.0, tx * ty)] {
                if wt <= 0.0 {
                    continue;
                }
                let i = clampi(y0 + dy, h) * w + clampi(x0 + dx, w);
                let t = &mut out.terms[i];
                t[0] += lam * wt;
                t[1] += lam * wt * d[0];
                t[2] += lam * wt * d[1];
            }
            // DIS's start: the pixels within reach, nearest guide first.
            let (lo_x, hi_x) = (((ax - reach).floor().max(0.0)) as usize, ((ax + reach).ceil().max(0.0) as usize).min(w));
            let (lo_y, hi_y) = (((ay - reach).floor().max(0.0)) as usize, ((ay + reach).ceil().max(0.0) as usize).min(h));
            for y in lo_y..hi_y {
                for x in lo_x..hi_x {
                    let e = (x as f32 + 0.5 - ax).hypot(y as f32 + 0.5 - ay);
                    let i = y * w + x;
                    if e <= reach && e < dist[i] {
                        dist[i] = e;
                        out.start[i] = [1.0, d[0], d[1]];
                    }
                }
            }
        }
        out
    }
}

impl LevelGuides {
    /// Set `field` and the background hypothesis `bg` (this level's grid) to the nearest guide's
    /// displacement where DIS starts from a guide (see the module docs). A size mismatch leaves
    /// them as they are.
    pub fn start(&self, field: &mut [[f32; 2]], bg: &mut [[f32; 2]]) {
        let n = self.w * self.h;
        if field.len() != n || bg.len() != n || self.start.len() != n {
            return;
        }
        for ((s, f), b) in self.start.iter().zip(field.iter_mut()).zip(bg.iter_mut()) {
            if s[0] > 0.0 {
                *f = [s[1], s[2]];
                *b = [s[1], s[2]];
            }
        }
    }

    /// Any guide on this level.
    pub fn any(&self) -> bool {
        self.terms.iter().any(|t| t[0] > 0.0)
    }
}

// ---------------------------------------------------------------- paths

/// A Bézier path in the vertex model (tangents relative to their vertex), pixels.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Bez {
    pub vertices: Vec<[f64; 2]>,
    pub ins: Vec<[f64; 2]>,
    pub outs: Vec<[f64; 2]>,
    pub closed: bool,
}

impl Bez {
    fn segments(&self) -> usize {
        let n = self.vertices.len();
        if self.closed { n } else { n.saturating_sub(1) }
    }

    /// Segment `i` at parameter `t`.
    fn at(&self, i: usize, t: f64) -> Option<[f64; 2]> {
        let n = self.vertices.len();
        let j = (i + 1) % n.max(1);
        let p0 = *self.vertices.get(i)?;
        let p3 = *self.vertices.get(j)?;
        let o = self.outs.get(i).copied().unwrap_or([0.0; 2]);
        let n3 = self.ins.get(j).copied().unwrap_or([0.0; 2]);
        let (p1, p2) = ([p0[0] + o[0], p0[1] + o[1]], [p3[0] + n3[0], p3[1] + n3[1]]);
        let u = 1.0 - t;
        let (b0, b1, b2, b3) = (u * u * u, 3.0 * u * u * t, 3.0 * u * t * t, t * t * t);
        Some([b0 * p0[0] + b1 * p1[0] + b2 * p2[0] + b3 * p3[0], b0 * p0[1] + b1 * p1[1] + b2 * p2[1] + b3 * p3[1]])
    }

    /// `per` samples per segment at evenly spaced parameters (and the end of an open path).
    fn parametric(&self, per: usize) -> Vec<[f64; 2]> {
        let mut v = vec![];
        for s in 0..self.segments() {
            for k in 0..per {
                v.extend(self.at(s, k as f64 / per as f64));
            }
        }
        if !self.closed && self.segments() > 0 {
            v.extend(self.vertices.last().copied());
        }
        v
    }

    /// `count` samples evenly spaced along the path's length (from a dense parametric sampling).
    fn by_length(&self, count: usize) -> Vec<[f64; 2]> {
        let mut dense = self.parametric(PATH_SAMPLES * 4);
        if self.closed
            && let Some(f) = dense.first().copied()
        {
            dense.push(f);
        }
        if dense.len() < 2 || count == 0 {
            return dense.into_iter().take(count).collect();
        }
        let mut acc = vec![0.0f64];
        for w in dense.windows(2) {
            let l = acc.last().copied().unwrap_or(0.0) + (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]);
            acc.push(l);
        }
        let total = acc.last().copied().unwrap_or(0.0);
        // A closed path's last sample would repeat its first.
        let steps = if self.closed { count } else { count.saturating_sub(1).max(1) };
        let mut out = vec![];
        let mut j = 0;
        for k in 0..count {
            let s = total * k as f64 / steps as f64;
            while j + 2 < acc.len() && acc[j + 1] < s {
                j += 1;
            }
            let (l0, l1) = (acc[j], acc[j + 1]);
            let t = if l1 > l0 { ((s - l0) / (l1 - l0)).clamp(0.0, 1.0) } else { 0.0 };
            let (p, q) = (dense[j], dense[j + 1]);
            out.push([p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t]);
        }
        out
    }
}

/// The correspondences of a path at the pair's first drawing (`a`) and at its second (`b`), and
/// whether they were resampled by arc length (the vertex counts or the closedness differ). The
/// same vertex count: [`PATH_SAMPLES`] per segment at matched parameters. A path that doesn't move
/// (an unkeyed mask) or has fewer than two vertices gives none.
pub fn path_pairs(a: &Bez, b: &Bez) -> (Vec<Guide>, bool) {
    if a.vertices.len() < 2 || b.vertices.len() < 2 || a == b {
        return (vec![], false);
    }
    let same = a.vertices.len() == b.vertices.len() && a.closed == b.closed;
    let (pa, pb) = if same {
        (a.parametric(PATH_SAMPLES), b.parametric(PATH_SAMPLES))
    } else {
        let count = PATH_SAMPLES * a.segments().max(b.segments()).max(1);
        (a.by_length(count), b.by_length(count))
    };
    let f = |p: [f64; 2]| [p[0] as f32, p[1] as f32];
    let list = pa.into_iter().zip(pb).map(|(p, q)| Guide { a: f(p), b: f(q) }).filter(Guide::finite).collect();
    (list, !same)
}

// ---------------------------------------------------------------- neural / fused flows

/// A thin-plate correction of `v` (a `w × h` grid of vectors from the pair's first frame) towards
/// the guides (the [`pins::local_field`]), applied only inside the segment of `labels` (one id
/// per pixel, the first frame's segments) that contains each guide's `a`: a guide never bends a
/// neighbouring cel. Without labels of the grid's size, nothing changes.
pub fn correct_in_segments(v: &mut [[f32; 2]], w: usize, h: usize, guides: &Guides, labels: &[u32]) {
    let n = w * h;
    if guides.is_empty() || v.len() != n || labels.len() != n || n == 0 {
        return;
    }
    let label_at = |p: [f32; 2]| -> Option<u32> {
        let (x, y) = (p[0].floor(), p[1].floor());
        (x >= 0.0 && y >= 0.0 && (x as usize) < w && (y as usize) < h).then(|| labels[y as usize * w + x as usize])
    };
    let mut by_seg: Vec<(u32, Vec<PinPx>)> = vec![];
    for g in &guides.list {
        let Some(id) = label_at(g.a) else { continue };
        let pin = PinPx { a: [f64::from(g.a[0]), f64::from(g.a[1])], b: [f64::from(g.b[0]), f64::from(g.b[1])] };
        match by_seg.iter_mut().find(|(s, _)| *s == id) {
            Some((_, list)) => list.push(pin),
            None => by_seg.push((id, vec![pin])),
        }
    }
    let s = guides.strength;
    for (id, list) in by_seg {
        let mut c = v.to_vec();
        let wts = pins::local_field(&mut c, w, h, &list);
        v.par_iter_mut().zip(c.par_iter()).zip(wts.par_iter().zip(labels.par_iter())).for_each(|((q, cq), (wt, l))| {
            if *wt > 0.0 && *l == id {
                *q = [q[0] + s * (cq[0] - q[0]), q[1] + s * (cq[1] - q[1])];
            }
        });
    }
}

#[cfg(test)]
#[path = "guides_tests.rs"]
mod tests;

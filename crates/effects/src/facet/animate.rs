//! Facet Trace's cell animation: **Build** (cells appear in an order),
//! **Extrude** (cells push towards the camera by brightness) and **Shatter-out** (cells fly
//! apart on ballistic paths).
//!
//! Each cell is a convex polygon (Triangles: its triangle; Crystals: its Voronoi cell, the frame
//! clipped by the bisectors with its Delaunay neighbours, [`polygons`]) moved by one similarity
//! (scale about its centroid, rotation, translation, then the extrusion's perspective scale about
//! the layer centre). [`pieces`] turns the moved cells into triangles in **draw order** (back to
//! front by extrusion depth, ties by cell index; a cell's darker sides before its top), each with
//! vertices in quarter pixels (integers, shared by both paths) and the inverse map back to the
//! cell's own frame, where the regular per-pixel shading (gradient, stroke, points) is evaluated.
//! A pixel takes the last piece covering it (the same tie rule as the static raster), so the CPU
//! and the GPU (`ft_draw_anim`) pick the same piece.
//!
//! The motion is a pure function of the parameters (Shatter's progress is a parameter animated
//! by keys), so frames render alike in any order.

use super::plan::{Luma, Plan};
use crate::signal;

pub const BUILDS: [&str; 5] = ["Off", "Random", "Left to Right", "From Centre", "By Brightness"];
pub const BUILD_INS: [&str; 2] = ["Scale", "Fade"];
pub const BUILD_OFF: u32 = 0;
pub const BUILD_RANDOM: u32 = 1;
pub const BUILD_LEFT_RIGHT: u32 = 2;
pub const BUILD_CENTRE: u32 = 3;
pub const BUILD_BRIGHTNESS: u32 = 4;
pub const BUILD_IN_FADE: u32 = 1;

/// Shatter's progress 100 % is this many seconds of flight.
pub const SHATTER_SECONDS: f64 = 2.0;
/// The deepest extrusion (a share of the distance to the camera) at Extrude 100 % on white.
pub const MAX_DEPTH: f64 = 0.5;
/// A moved piece wider or taller than this (pixels) is left out (its integer edge functions stay
/// inside `i32` on the GPU).
pub const MAX_EXTENT: f64 = 4000.0;
/// Quarter pixels.
pub const SUB: f64 = 4.0;

const S_BUILD: u64 = 0x1100_0001;
const S_SPEED: u64 = 0x1100_0002;
const S_ANGLE: u64 = 0x1100_0003;
const S_SPIN: u64 = 0x1100_0004;

/// The animation settings (pixel sizes in buffer pixels, positions in buffer pixels).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Anim {
    pub build: u32,
    /// 0..=1.
    pub progress: f64,
    /// 0..=1 of the order range.
    pub softness: f64,
    pub build_in: u32,
    /// 0..=1.
    pub extrude: f64,
    /// The sides' brightness, 0..=1.
    pub side_light: f32,
    /// Shatter progress 0..=1.
    pub shatter: f64,
    pub centre: [f64; 2],
    /// Pixels per second.
    pub force: f64,
    /// Pixels per second².
    pub gravity: f64,
    /// Degrees per second at most.
    pub spin: f64,
    pub seed: u64,
    /// The layer's centre (the extrusion's vanishing point).
    pub layer_centre: [f64; 2],
}

impl Anim {
    /// Whether any cell moves, scales or fades (else the static path renders).
    pub fn active(&self) -> bool {
        (self.build != BUILD_OFF && self.progress < 1.0) || self.extrude > 0.0 || self.shatter > 0.0
    }
}

/// One triangle to draw.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Piece {
    pub cell: u32,
    /// A side quad's half (flat colour × `shade`).
    pub side: bool,
    /// Fade (multiplies all four channels).
    pub alpha: f32,
    pub shade: f32,
    /// Vertices in quarter pixels, `orient > 0`.
    pub v: [[i32; 2]; 3],
    /// Buffer pixel → the cell's own frame: `q = (a·x + b·y + c, d·x + e·y + f)`.
    pub inv: [f32; 6],
}

/// The convex polygon of each cell (buffer pixels).
pub fn polygons(plan: &Plan) -> Vec<Vec<[f64; 2]>> {
    let fp = |i: u32| plan.points.get(i as usize).map(|p| [f64::from(p[0]), f64::from(p[1])]).unwrap_or([0.0; 2]);
    if plan.style != super::STYLE_CRYSTALS {
        return plan.tris.iter().map(|t| vec![fp(t[0]), fp(t[1]), fp(t[2])]).collect();
    }
    // Exact clipping: a vertex shared by neighbouring cells comes out as the
    // same f64 in each (an f64 clip rounded it differently per cell, and the quarter-pixel pieces
    // then left pinholes along the shared edges).
    let ip = |i: u32| plan.points.get(i as usize).map(|p| [i64::from(p[0]), i64::from(p[1])]).unwrap_or([0; 2]);
    let (w, h) = (i64::from(plan.w), i64::from(plan.h));
    (0..plan.points.len())
        .map(|i| {
            let s = ip(i as u32);
            let v = |x: i64, y: i64| [i128::from(x), i128::from(y), 1];
            let mut poly: Vec<(XVert, Line)> = vec![(v(0, 0), [0, -1, 0]), (v(w, 0), [1, 0, w.into()]), (v(w, h), [0, 1, h.into()]), (v(0, h), [-1, 0, 0])];
            let (o0, o1) = (plan.adj_off.get(i).copied().unwrap_or(0), plan.adj_off.get(i + 1).copied().unwrap_or(0));
            for &n in plan.adj.get(o0 as usize..o1 as usize).unwrap_or(&[]) {
                let q = ip(n);
                // Closer to s than to q: 2 (q − s) · p ≤ |q|² − |s|².
                let line = [2 * i128::from(q[0] - s[0]), 2 * i128::from(q[1] - s[1]), i128::from(q[0] * q[0] + q[1] * q[1] - s[0] * s[0] - s[1] * s[1])];
                poly = clip(&poly, line);
            }
            poly.iter().map(|(p, _)| [p[0] as f64 / p[2] as f64, p[1] as f64 / p[2] as f64]).collect()
        })
        .collect()
}

/// An exact vertex `(x, y, d)` = (x / d, y / d), `d > 0`.
type XVert = [i128; 3];
/// A half-plane `a·x + b·y ≤ c` (integers).
type Line = [i128; 3];

/// The intersection of two lines' boundaries (`None` when parallel).
fn meet(e: Line, f: Line) -> Option<XVert> {
    let d = e[0] * f[1] - f[0] * e[1];
    let (x, y) = (e[2] * f[1] - f[2] * e[1], e[0] * f[2] - f[0] * e[2]);
    match d.signum() {
        1 => Some([x, y, d]),
        -1 => Some([-x, -y, -d]),
        _ => None,
    }
}

/// Sutherland–Hodgman in exact arithmetic: the part of `poly` (vertices with the line of the
/// edge leaving each) inside half-plane `l`.
fn clip(poly: &[(XVert, Line)], l: Line) -> Vec<(XVert, Line)> {
    let f = |p: &XVert| (l[0] * p[0] + l[1] * p[1] - l[2] * p[2]).signum();
    let mut out = vec![];
    for i in 0..poly.len() {
        let ((a, e), (b, _)) = (poly[i], poly[(i + 1) % poly.len()]);
        let (fa, fb) = (f(&a), f(&b));
        if fa <= 0 {
            // A vertex on the boundary whose edge leaves the half-plane continues along it.
            out.push((a, if fa == 0 && fb > 0 { l } else { e }));
        }
        if fa * fb < 0
            && let Some(x) = meet(e, l)
        {
            out.push((x, if fa < 0 { l } else { e }));
        }
    }
    out
}

/// A polygon's area centroid (the vertex mean when degenerate).
pub fn centroid(poly: &[[f64; 2]]) -> [f64; 2] {
    let (mut a, mut cx, mut cy) = (0.0, 0.0, 0.0);
    for i in 0..poly.len() {
        let (p, q) = (poly[i], poly[(i + 1) % poly.len()]);
        let cr = p[0] * q[1] - q[0] * p[1];
        a += cr;
        cx += (p[0] + q[0]) * cr;
        cy += (p[1] + q[1]) * cr;
    }
    if a.abs() < 1e-9 {
        let n = poly.len().max(1) as f64;
        return [poly.iter().map(|p| p[0]).sum::<f64>() / n, poly.iter().map(|p| p[1]).sum::<f64>() / n];
    }
    [cx / (3.0 * a), cy / (3.0 * a)]
}

/// Shatter's offset and rotation (radians) of cell `cell` at centroid `c` after `tau` seconds:
/// `v·τ + ½·g·τ²` with `v` away from the centre (Force × 0.5…1.5, ±0.3 rad), the rotation
/// Spin × (−1…1) × τ.
pub fn shatter_motion(a: &Anim, cell: u32, c: [f64; 2], tau: f64) -> ([f64; 2], f64) {
    let (dx, dy) = (c[0] - a.centre[0], c[1] - a.centre[1]);
    let base = if dx == 0.0 && dy == 0.0 { 0.0 } else { dy.atan2(dx) };
    let i = i64::from(cell);
    let ang = base + (signal::hash_unit(a.seed, i, S_ANGLE) - 0.5) * 0.6;
    let speed = a.force * (0.5 + signal::hash_unit(a.seed, i, S_SPEED));
    let (s, co) = ang.sin_cos();
    let off = [co * speed * tau, s * speed * tau + 0.5 * a.gravity * tau * tau];
    let rot = a.spin.to_radians() * (2.0 * signal::hash_unit(a.seed, i, S_SPIN) - 1.0) * tau;
    (off, rot)
}

/// Build's order key (0..=1) of a cell.
fn order_key(a: &Anim, cell: u32, c: [f64; 2], lum: f64, w: f64, h: f64) -> f64 {
    match a.build {
        BUILD_RANDOM => signal::hash_unit(a.seed, i64::from(cell), S_BUILD),
        BUILD_LEFT_RIGHT => (c[0] / w.max(1.0)).clamp(0.0, 1.0),
        BUILD_CENTRE => {
            let r = (0.25 * (w * w + h * h)).sqrt().max(1.0);
            (((c[0] - 0.5 * w).powi(2) + (c[1] - 0.5 * h).powi(2)).sqrt() / r).clamp(0.0, 1.0)
        }
        BUILD_BRIGHTNESS => lum.clamp(0.0, 1.0),
        _ => 0.0,
    }
}

/// Build's visibility (0..=1) of a key at the progress.
pub fn visibility(a: &Anim, key: f64) -> f64 {
    if a.build == BUILD_OFF || a.progress >= 1.0 {
        return 1.0;
    }
    if a.softness <= 0.0 {
        return if key < a.progress { 1.0 } else { 0.0 };
    }
    ((a.progress * (1.0 + a.softness) - key) / a.softness).clamp(0.0, 1.0)
}

/// A similarity `p ↦ A·p + t` with `A = k·R(θ)`.
#[derive(Clone, Copy)]
struct Sim {
    k: f64,
    rot: f64,
    t: [f64; 2],
}

impl Sim {
    fn apply(&self, p: [f64; 2]) -> [f64; 2] {
        let (s, c) = self.rot.sin_cos();
        [self.k * (c * p[0] - s * p[1]) + self.t[0], self.k * (s * p[0] + c * p[1]) + self.t[1]]
    }
    /// The inverse as `[a, b, c, d, e, f]`.
    fn inverse(&self) -> [f32; 6] {
        let (s, c) = self.rot.sin_cos();
        let k = 1.0 / self.k;
        // A⁻¹ = R(−θ) / k; q = A⁻¹·(p − t).
        let (a, b, d, e) = (k * c, k * s, -k * s, k * c);
        [a as f32, b as f32, (-(a * self.t[0] + b * self.t[1])) as f32, d as f32, e as f32, (-(d * self.t[0] + e * self.t[1])) as f32]
    }
}

/// A triangle in quarter pixels, oriented `orient > 0`; `None` when degenerate or too large.
fn quantised(p: [[f64; 2]; 3]) -> Option<[[i32; 2]; 3]> {
    let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
    for q in &p {
        for k in 0..2 {
            lo[k] = lo[k].min(q[k]);
            hi[k] = hi[k].max(q[k]);
        }
    }
    if !(hi[0] - lo[0] <= MAX_EXTENT && hi[1] - lo[1] <= MAX_EXTENT) || p.iter().flatten().any(|v| !v.is_finite() || v.abs() > 1e8) {
        return None;
    }
    let q = |v: [f64; 2]| [(v[0] * SUB).round() as i32, (v[1] * SUB).round() as i32];
    let (a, b, c) = (q(p[0]), q(p[1]), q(p[2]));
    let o = i64::from(b[0] - a[0]) * i64::from(c[1] - a[1]) - i64::from(b[1] - a[1]) * i64::from(c[0] - a[0]);
    match o.signum() {
        1 => Some([a, b, c]),
        -1 => Some([a, c, b]),
        _ => None,
    }
}

/// Hollistic: the number a cell's random values come from: its place in steps of half the point
/// spacing. Its index in the plan changed for every later cell when one more triangle appeared, so
/// a Half preview built and shattered other pieces than the export, and pieces flickered on video.
fn cell_key(c: [f64; 2], spacing: f64) -> u32 {
    let step = (0.5 * spacing).max(1.0);
    let at = |v: f64| (v / step).floor().clamp(0.0, 65535.0) as u32;
    (at(c[1]) << 16) | at(c[0])
}

/// The pieces of a frame in draw order.
pub fn pieces(plan: &Plan, l: &Luma, a: &Anim) -> Vec<Piece> {
    let polys = polygons(plan);
    let (w, h) = (f64::from(plan.w), f64::from(plan.h));
    let tau = a.shatter.clamp(0.0, 1.0) * SHATTER_SECONDS;
    struct Cellm {
        z: f64,
        base: Sim,
        top: Sim,
        alpha: f32,
    }
    let mut moved: Vec<(usize, Cellm)> = vec![];
    for (i, poly) in polys.iter().enumerate() {
        if poly.len() < 3 {
            continue;
        }
        let c = centroid(poly);
        let lum = f64::from(l.at(c[0], c[1])[3]) / 255.0;
        let key = cell_key(c, plan.spacing);
        let v = visibility(a, order_key(a, key, c, lum, w, h));
        if v <= 0.0 {
            continue;
        }
        let (sb, alpha) = if a.build_in == BUILD_IN_FADE { (1.0, v as f32) } else { (v, 1.0) };
        let (off, rot) = if tau > 0.0 { shatter_motion(a, key, c, tau) } else { ([0.0; 2], 0.0) };
        // Build scale and rotation about the centroid, then the shatter offset.
        let (s, co) = rot.sin_cos();
        let rc = [sb * (co * c[0] - s * c[1]), sb * (s * c[0] + co * c[1])];
        let base = Sim { k: sb, rot, t: [c[0] + off[0] - rc[0], c[1] + off[1] - rc[1]] };
        // Extrusion: depth by brightness, a perspective scale about the layer centre.
        let z = a.extrude.clamp(0.0, 1.0) * lum * MAX_DEPTH;
        let se = 1.0 / (1.0 - z);
        let lc = a.layer_centre;
        let top = Sim { k: base.k * se, rot, t: [lc[0] + se * (base.t[0] - lc[0]), lc[1] + se * (base.t[1] - lc[1])] };
        moved.push((i, Cellm { z, base, top, alpha }));
    }
    moved.sort_by(|x, y| x.1.z.total_cmp(&y.1.z).then(x.0.cmp(&y.0)));
    let mut out = vec![];
    for (i, m) in &moved {
        let poly = &polys[*i];
        if m.z > 0.0 {
            for k in 0..poly.len() {
                let (p, q) = (poly[k], poly[(k + 1) % poly.len()]);
                let (b0, b1, t0, t1) = (m.base.apply(p), m.base.apply(q), m.top.apply(p), m.top.apply(q));
                for tri in [[b0, b1, t1], [b0, t1, t0]] {
                    if let Some(v) = quantised(tri) {
                        out.push(Piece { cell: *i as u32, side: true, alpha: m.alpha, shade: a.side_light, v, inv: [0.0; 6] });
                    }
                }
            }
        }
        let inv = m.top.inverse();
        let p0 = m.top.apply(poly[0]);
        for k in 1..poly.len() - 1 {
            if let Some(v) = quantised([p0, m.top.apply(poly[k]), m.top.apply(poly[k + 1])]) {
                out.push(Piece { cell: *i as u32, side: false, alpha: m.alpha, shade: 1.0, v, inv });
            }
        }
    }
    out
}

/// Pieces overlapping each 16 × 16 tile of a `w × h` frame, ascending: (columns, offsets, list).
pub fn piece_bins(pieces: &[Piece], w: u32, h: u32) -> (u32, Vec<u32>, Vec<u32>) {
    let bin = super::cells::BIN;
    let (cols, rows) = (w.div_ceil(bin), h.div_ceil(bin));
    let n = (cols * rows) as usize;
    let range = |p: &Piece| -> Option<(u32, u32, u32, u32)> {
        let xs = p.v.map(|v| v[0]);
        let ys = p.v.map(|v| v[1]);
        let lo = [xs.iter().min()?.div_euclid(4) - 1, ys.iter().min()?.div_euclid(4) - 1];
        let hi = [xs.iter().max()?.div_euclid(4) + 1, ys.iter().max()?.div_euclid(4) + 1];
        if hi[0] < 0 || hi[1] < 0 || lo[0] >= w as i32 || lo[1] >= h as i32 {
            return None;
        }
        let c = |v: i32, m: u32| (v.clamp(0, m as i32 - 1) as u32) / bin;
        Some((c(lo[0], w), c(hi[0], w), c(lo[1], h), c(hi[1], h)))
    };
    let ranges: Vec<_> = pieces.iter().map(range).collect();
    let mut off = vec![0u32; n + 1];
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
    for (k, r) in ranges.iter().enumerate() {
        let Some((x0, x1, y0, y1)) = *r else { continue };
        for ty in y0..=y1 {
            for tx in x0..=x1 {
                let slot = &mut fill[(ty * cols + tx) as usize];
                list[*slot as usize] = k as u32;
                *slot += 1;
            }
        }
    }
    (cols, off, list)
}

/// Whether piece `p` covers pixel (`x`, `y`)'s centre (quarter pixels, relative to the first
/// vertex: the GPU's `i32` arithmetic).
pub fn piece_covers(p: &Piece, x: u32, y: u32) -> bool {
    let a = p.v[0];
    let rel = |v: [i32; 2]| [i64::from(v[0] - a[0]), i64::from(v[1] - a[1])];
    let px = [4 * i64::from(x) + 2 - i64::from(a[0]), 4 * i64::from(y) + 2 - i64::from(a[1])];
    super::cells::covers([0, 0], rel(p.v[1]), rel(p.v[2]), px)
}

/// The cell-frame point of pixel (`x`, `y`)'s centre under `inv` (f32, the kernel's order).
pub fn unmap(inv: &[f32; 6], x: u32, y: u32) -> [f32; 2] {
    let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
    [inv[0] * px + inv[1] * py + inv[2], inv[3] * px + inv[4] * py + inv[5]]
}

/// The piece drawn at pixel (`x`, `y`): the last one in draw order covering its centre, from
/// [`piece_bins`]' (`cols`, `off`, `list`).
pub fn piece_at<'p>(pieces: &'p [Piece], cols: u32, off: &[u32], list: &[u32], x: u32, y: u32) -> Option<&'p Piece> {
    let tile = ((y / super::cells::BIN) * cols + x / super::cells::BIN) as usize;
    let (s, e) = (*off.get(tile)? as usize, *off.get(tile + 1)? as usize);
    list.get(s..e)?.iter().rev().filter_map(|&k| pieces.get(k as usize)).find(|p| piece_covers(p, x, y))
}

/// The colour (before Mix) piece `pc` of a cell coloured `c` gives pixel (`x`, `y`) over `src`: a
/// side is the flat colour × its shade, a top the regular styling at the point the pixel maps
/// back to in the unmoved cell; both × Fill Opacity (sides) and the fade.
pub fn piece_colour(plan: &Plan, s: &super::Settings, pc: &Piece, c: [f32; 4], x: u32, y: u32, src: [f32; 4]) -> [f32; 4] {
    let v = if pc.side {
        let (k, o) = (pc.shade, s.fill_opacity);
        [c[0] * k * o, c[1] * k * o, c[2] * k * o, c[3] * o]
    } else {
        super::cells::styled(plan, s, pc.cell, unmap(&pc.inv, x, y), c, src)
    };
    let a = pc.alpha;
    [v[0] * a, v[1] * a, v[2] * a, v[3] * a]
}

#[cfg(test)]
#[path = "animate_tests.rs"]
mod tests;

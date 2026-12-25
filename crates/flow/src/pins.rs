//! Warp Fix **pins** (FLOW §4.4 item 4): a
//! point of drawing A named as landing on a point of drawing B (a pair's grid, working pixels).
//!
//! - **With a fix's region** (Rigid / Affine / Soft) pins join its fit: Rigid / Affine refit the
//!   region's motion to its own samples and the pins, the pins together weighing [`PIN_WEIGHT`]
//!   times the samples ([`pinned`]; pins enough to determine the model fit it alone), Soft takes
//!   them as handles of the same weight ([`weighted`]). Other behaviours ignore them.
//! - **Without a region** (a pin-only fix) they make a **local correction** ([`local_field`]): a
//!   thin-plate spline of the pins' displacements minus the current flow, times a Gaussian falloff
//!   around each pin (radius [`RADIUS_FACTOR`] × the distance to the nearest other pin, at most
//!   [`RADIUS_MAX`] px; under 5 % at the radius), added to the field.
//! - **Snapping** ([`features`], [`snap`]): the line map's junctions (skeleton points with three or
//!   more branches) and corners (stroke ends and the skeleton's sharp bends); a click within
//!   [`SNAP_PX`] screen px of one snaps to it. **Suggestions** ([`suggest`]): the
//!   [`SUGGESTIONS`] best positions in B by structure-image NCC (15 × 15 window) within
//!   [`SEARCH_PX`] of `a + flow(a)`.
//! - **Drag** ([`drag`]): a point dragged in the in-between at `t` from `p` to `q` as a pin, so the
//!   linear in-between `a + t·(b − a)` lands on `q`.

/// The structure images [`suggest`] compares (re-exported for the tool's view).
pub use effectcraft_track::Plane;
use effectcraft_track::fit::{Model, least_squares};
use effectcraft_track::solve::Homography;
use rayon::prelude::*;

use crate::lines::LineMap;

/// Pins together weigh this many times a region's own correspondences.
pub const PIN_WEIGHT: f64 = 10.0;
/// A pin-only correction reaches this many times the distance to the nearest other pin …
pub const RADIUS_FACTOR: f64 = 3.0;
/// … at most this far (px).
pub const RADIUS_MAX: f64 = 120.0;
/// The falloff's weight at the radius (under 5 %).
const AT_RADIUS: f64 = 0.04;
/// The correction stops where the falloff is below this.
const CUTOFF: f64 = 1e-3;
/// A click this close to a feature (screen px) snaps to it.
pub const SNAP_PX: f32 = 8.0;
/// The NCC window's half size (15 × 15).
pub const NCC_HALF: i64 = 7;
/// The suggestions are searched this far (px) around `a + flow(a)`.
pub const SEARCH_PX: f32 = 64.0;
/// How many suggestions.
pub const SUGGESTIONS: usize = 3;
/// Two suggestions are at least this far apart (px).
const SUGGEST_APART: f32 = 6.0;
/// A drag in an in-between nearer A than this edits B's side ([`drag`]).
pub const DRAG_MIN_T: f32 = 0.05;

/// A pin on a pair's grid: `a` (drawing A) lands on `b` (drawing B), pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PinPx {
    pub a: [f64; 2],
    pub b: [f64; 2],
}

impl PinPx {
    /// The same pin from B to A (the backward field's).
    pub fn reversed(self) -> PinPx {
        PinPx { a: self.b, b: self.a }
    }

    fn finite(&self) -> bool {
        self.a.iter().chain(&self.b).all(|v| v.is_finite())
    }
}

/// `v` (a `w × h` grid of vectors at pixel centres) at `p`, bilinear; `None` off the grid.
pub fn sample(v: &[[f32; 2]], w: usize, h: usize, p: [f64; 2]) -> Option<[f64; 2]> {
    if w == 0 || h == 0 || v.len() != w * h || !(p[0].is_finite() && p[1].is_finite()) {
        return None;
    }
    let (x, y) = ((p[0] - 0.5).clamp(0.0, (w - 1) as f64), (p[1] - 0.5).clamp(0.0, (h - 1) as f64));
    if p[0] < 0.0 || p[1] < 0.0 || p[0] > w as f64 || p[1] > h as f64 {
        return None;
    }
    let (x0, y0) = (x.floor() as usize, y.floor() as usize);
    let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
    let (fx, fy) = (x - x0 as f64, y - y0 as f64);
    let at = |x: usize, y: usize| v.get(y * w + x).map_or([0.0; 2], |q| [f64::from(q[0]), f64::from(q[1])]);
    let lerp = |a: [f64; 2], b: [f64; 2], t: f64| [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
    let r = lerp(lerp(at(x0, y0), at(x1, y0), fx), lerp(at(x0, y1), at(x1, y1), fx), fy);
    (r[0].is_finite() && r[1].is_finite()).then_some(r)
}

// ---------------------------------------------------------------- the local correction

fn phi(r2: f64) -> f64 {
    if r2 <= 1e-12 { 0.0 } else { 0.5 * r2 * r2.ln() }
}

/// Solve `m x = rhs` (two right-hand sides) by Gaussian elimination with partial pivoting.
fn solve(mut m: Vec<Vec<f64>>, mut rhs: Vec<[f64; 2]>) -> Option<Vec<[f64; 2]>> {
    let n = rhs.len();
    if m.len() != n || m.iter().any(|r| r.len() != n) {
        return None;
    }
    let scale = m.iter().flatten().fold(0.0f64, |a, v| a.max(v.abs())).max(1e-300);
    for c in 0..n {
        let p = (c..n).max_by(|a, b| m[*a][c].abs().total_cmp(&m[*b][c].abs()))?;
        if m[p][c].abs() <= 1e-12 * scale {
            return None;
        }
        m.swap(c, p);
        rhs.swap(c, p);
        for r in c + 1..n {
            let f = m[r][c] / m[c][c];
            if f == 0.0 {
                continue;
            }
            for k in c..n {
                m[r][k] -= f * m[c][k];
            }
            rhs[r] = [rhs[r][0] - f * rhs[c][0], rhs[r][1] - f * rhs[c][1]];
        }
    }
    let mut x = vec![[0.0; 2]; n];
    for r in (0..n).rev() {
        let mut s = rhs[r];
        for k in r + 1..n {
            s = [s[0] - m[r][k] * x[k][0], s[1] - m[r][k] * x[k][1]];
        }
        x[r] = [s[0] / m[r][r], s[1] / m[r][r]];
    }
    x.iter().flatten().all(|v| v.is_finite()).then_some(x)
}

/// A thin-plate spline of vectors: `poly` (constant, x, y; `None` terms unused) plus the kernels.
struct Tps {
    pts: Vec<[f64; 2]>,
    w: Vec<[f64; 2]>,
    poly: [[f64; 2]; 3],
}

impl Tps {
    /// The spline through `vals` at `pts` (distinct). Two points or collinear ones: the kernels and
    /// a constant; one point (or a singular system): the mean.
    fn fit(pts: &[[f64; 2]], vals: &[[f64; 2]]) -> Tps {
        let n = pts.len().min(vals.len());
        let mean = {
            let k = n.max(1) as f64;
            [vals.iter().take(n).map(|v| v[0]).sum::<f64>() / k, vals.iter().take(n).map(|v| v[1]).sum::<f64>() / k]
        };
        let flat = Tps { pts: vec![], w: vec![], poly: [mean, [0.0; 2], [0.0; 2]] };
        if n < 2 {
            return flat;
        }
        for terms in [3usize, 1] {
            if terms == 3 && n < 3 {
                continue;
            }
            let size = n + terms;
            let mut m = vec![vec![0.0; size]; size];
            for i in 0..n {
                for j in 0..n {
                    let d = [pts[i][0] - pts[j][0], pts[i][1] - pts[j][1]];
                    m[i][j] = phi(d[0] * d[0] + d[1] * d[1]);
                }
                let row = [1.0, pts[i][0], pts[i][1]];
                for (t, v) in row.iter().enumerate().take(terms) {
                    m[i][n + t] = *v;
                    m[n + t][i] = *v;
                }
            }
            let mut rhs = vals[..n].to_vec();
            rhs.extend(std::iter::repeat_n([0.0; 2], terms));
            if let Some(x) = solve(m, rhs) {
                let mut poly = [[0.0; 2]; 3];
                poly[..terms].copy_from_slice(&x[n..n + terms]);
                return Tps { pts: pts[..n].to_vec(), w: x[..n].to_vec(), poly };
            }
        }
        flat
    }

    fn eval(&self, p: [f64; 2]) -> [f64; 2] {
        let mut s = [self.poly[0][0] + self.poly[1][0] * p[0] + self.poly[2][0] * p[1], self.poly[0][1] + self.poly[1][1] * p[0] + self.poly[2][1] * p[1]];
        for (q, w) in self.pts.iter().zip(&self.w) {
            let k = phi((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2));
            s = [s[0] + w[0] * k, s[1] + w[1] * k];
        }
        s
    }
}

/// Pin `i`'s reach: [`RADIUS_FACTOR`] × the distance to the nearest other pin, at most
/// [`RADIUS_MAX`] (at least 4 px).
pub fn radius(pins: &[PinPx], i: usize) -> f64 {
    let Some(p) = pins.get(i) else { return RADIUS_MAX };
    let near = pins.iter().enumerate().filter(|(j, _)| *j != i).map(|(_, q)| (q.a[0] - p.a[0]).hypot(q.a[1] - p.a[1])).fold(f64::INFINITY, f64::min);
    (RADIUS_FACTOR * near).clamp(4.0, RADIUS_MAX)
}

/// The pins of `pins` with finite points, one per point of A (a later one wins).
fn distinct(pins: &[PinPx]) -> Vec<PinPx> {
    let mut out: Vec<PinPx> = vec![];
    for p in pins.iter().filter(|p| p.finite()) {
        out.retain(|q| (q.a[0] - p.a[0]).hypot(q.a[1] - p.a[1]) >= 0.5);
        out.push(*p);
    }
    out
}

/// A pin-only fix on one direction's vectors `v` (a `w × h` grid, pins A → B on it): the local
/// correction (see the module docs). Each pixel's falloff weight (0: unchanged).
pub fn local_field(v: &mut [[f32; 2]], w: usize, h: usize, pins: &[PinPx]) -> Vec<f32> {
    let n = w * h;
    let pins = distinct(pins);
    if v.len() != n || n == 0 || pins.is_empty() {
        return vec![0.0; n];
    }
    let pts: Vec<[f64; 2]> = pins.iter().map(|p| p.a).collect();
    let res: Vec<[f64; 2]> = pins
        .iter()
        .map(|p| {
            let f = sample(v, w, h, p.a).unwrap_or([0.0; 2]);
            [p.b[0] - p.a[0] - f[0], p.b[1] - p.a[1] - f[1]]
        })
        .collect();
    let tps = Tps::fit(&pts, &res);
    // σ so the Gaussian is AT_RADIUS at the radius; each pin's reach where it falls below CUTOFF.
    let sig: Vec<f64> = (0..pins.len()).map(|i| radius(&pins, i) / (2.0 * (1.0 / AT_RADIUS).ln()).sqrt()).collect();
    let reach: Vec<f64> = sig.iter().map(|s| s * (2.0 * (1.0 / CUTOFF).ln()).sqrt()).collect();
    let mut wts = vec![0.0f32; n];
    v.par_chunks_mut(w).zip(wts.par_chunks_mut(w)).enumerate().for_each(|(y, (row, wrow))| {
        let py = y as f64 + 0.5;
        let near: Vec<usize> = (0..pts.len()).filter(|i| (pts[*i][1] - py).abs() <= reach[*i]).collect();
        if near.is_empty() {
            return;
        }
        for (x, (q, wt)) in row.iter_mut().zip(wrow.iter_mut()).enumerate() {
            let px = x as f64 + 0.5;
            let k = near
                .iter()
                .map(|i| {
                    let d2 = (px - pts[*i][0]).powi(2) + (py - pts[*i][1]).powi(2);
                    (-d2 / (2.0 * sig[*i] * sig[*i])).exp()
                })
                .fold(0.0f64, f64::max);
            if k < CUTOFF {
                continue;
            }
            let c = tps.eval([px, py]);
            let nq = [f64::from(q[0]) + k * c[0], f64::from(q[1]) + k * c[1]];
            if nq[0].is_finite() && nq[1].is_finite() {
                *q = [nq[0] as f32, nq[1] as f32];
                *wt = k as f32;
            }
        }
    });
    wts
}

// ---------------------------------------------------------------- pins in a region's fit

/// `src → dst` with `pins` added, each repeated so the pins together weigh [`PIN_WEIGHT`] times
/// the correspondences given (at least once each).
pub fn weighted(src: &[[f64; 2]], dst: &[[f64; 2]], pins: &[PinPx]) -> (Vec<[f64; 2]>, Vec<[f64; 2]>) {
    let pins = distinct(pins);
    let (mut s, mut d) = (src.to_vec(), dst.to_vec());
    if pins.is_empty() {
        return (s, d);
    }
    let copies = ((PIN_WEIGHT * src.len().max(1) as f64) / pins.len() as f64).ceil().max(1.0) as usize;
    for p in &pins {
        s.extend(std::iter::repeat_n(p.a, copies));
        d.extend(std::iter::repeat_n(p.b, copies));
    }
    (s, d)
}

/// Rigid / Affine's motion `model` of a region with `pins`: fitted to the pins alone when they are
/// enough for `model` (and not degenerate), else to `base` at `samples` (the region's own motion
/// at its pixels) and the pins weighted ([`weighted`]). `base` with no pins; `None`: neither fits.
pub fn pinned(model: Model, base: Option<Homography>, samples: &[[f64; 2]], pins: &[PinPx]) -> Option<Homography> {
    let pins = distinct(pins);
    let ok = |m: &Homography| m.0.iter().flatten().all(|v| v.is_finite());
    if pins.is_empty() {
        return base;
    }
    let (ps, pd): (Vec<[f64; 2]>, Vec<[f64; 2]>) = pins.iter().map(|p| (p.a, p.b)).unzip();
    if pins.len() >= model.min_points()
        && let Some(m) = least_squares(model, &ps, &pd).filter(ok)
    {
        return Some(m);
    }
    let Some(base) = base else {
        // No motion of its own: the pins' mean shift.
        let k = pins.len() as f64;
        let t = [pins.iter().map(|p| p.b[0] - p.a[0]).sum::<f64>() / k, pins.iter().map(|p| p.b[1] - p.a[1]).sum::<f64>() / k];
        return Some(Homography([[1.0, 0.0, t[0]], [0.0, 1.0, t[1]], [0.0, 0.0, 1.0]]));
    };
    let src: Vec<[f64; 2]> = if samples.is_empty() { ps.clone() } else { samples.to_vec() };
    let dst: Vec<[f64; 2]> = src.iter().map(|p| base.apply(*p)).collect();
    let (s, d) = weighted(&src, &dst, &pins);
    least_squares(model, &s, &d).filter(ok).or(Some(base))
}

// ---------------------------------------------------------------- snapping and suggestions

/// What a feature is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FeatureKind {
    /// Three or more strokes meet.
    Junction,
    /// A stroke ends or bends sharply.
    Corner,
}

/// A point a pin snaps to (pixels of the line map's grid, a pixel centre).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Feature {
    pub pos: [f32; 2],
    pub kind: FeatureKind,
}

/// One Zhang-Suen thinning of `b` (a `w × h` mask) to its 8-connected skeleton.
fn skeleton(b: &[bool], w: usize, h: usize) -> Vec<bool> {
    let mut s = b.to_vec();
    if w < 3 || h < 3 || b.len() != w * h {
        return s;
    }
    let nb = |s: &[bool], x: usize, y: usize| -> [bool; 8] {
        // P2..P9 clockwise from north.
        [
            s[(y - 1) * w + x],
            s[(y - 1) * w + x + 1],
            s[y * w + x + 1],
            s[(y + 1) * w + x + 1],
            s[(y + 1) * w + x],
            s[(y + 1) * w + x - 1],
            s[y * w + x - 1],
            s[(y - 1) * w + x - 1],
        ]
    };
    for _ in 0..64 {
        let mut changed = false;
        for pass in 0..2 {
            let mut drop = vec![];
            for y in 1..h - 1 {
                for x in 1..w - 1 {
                    if !s[y * w + x] {
                        continue;
                    }
                    let p = nb(&s, x, y);
                    let count = p.iter().filter(|v| **v).count();
                    let trans = (0..8).filter(|i| !p[*i] && p[(i + 1) % 8]).count();
                    let (a, b) = if pass == 0 { (p[0] && p[2] && p[4], p[2] && p[4] && p[6]) } else { (p[0] && p[2] && p[6], p[0] && p[4] && p[6]) };
                    if (2..=6).contains(&count) && trans == 1 && !a && !b {
                        drop.push(y * w + x);
                    }
                }
            }
            changed |= !drop.is_empty();
            for i in drop {
                s[i] = false;
            }
        }
        if !changed {
            break;
        }
    }
    s
}

/// The junctions and corners of `lines` (see the module docs), pixel centres of its grid.
pub fn features(lines: &LineMap) -> Vec<Feature> {
    let (w, h) = (lines.w, lines.h);
    if w < 3 || h < 3 || lines.binary.len() != w * h {
        return vec![];
    }
    let s = skeleton(&lines.binary, w, h);
    let on = |x: i64, y: i64| x >= 0 && y >= 0 && (x as usize) < w && (y as usize) < h && s[y as usize * w + x as usize];
    const RING: [(i64, i64); 8] = [(0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1)];
    let mut raw: Vec<(f32, f32, FeatureKind)> = vec![];
    for y in 0..h as i64 {
        for x in 0..w as i64 {
            if !on(x, y) {
                continue;
            }
            let ring: Vec<bool> = RING.iter().map(|(dx, dy)| on(x + dx, y + dy)).collect();
            let branches = (0..8).filter(|i| !ring[*i] && ring[(i + 1) % 8]).count();
            let kind = match branches {
                0 | 1 => Some(FeatureKind::Corner),
                b if b >= 3 => Some(FeatureKind::Junction),
                _ => bend(&on, x, y).then_some(FeatureKind::Corner),
            };
            if let Some(k) = kind {
                raw.push((x as f32 + 0.5, y as f32 + 0.5, k));
            }
        }
    }
    // One feature per cluster (within 4 px): junctions first, then corners away from them.
    let mut out: Vec<(f32, f32, u32, FeatureKind)> = vec![];
    for kind in [FeatureKind::Junction, FeatureKind::Corner] {
        for (x, y, _) in raw.iter().filter(|r| r.2 == kind) {
            match out.iter_mut().find(|o| (o.0 / o.2 as f32 - x).hypot(o.1 / o.2 as f32 - y) <= 4.0) {
                Some(o) if o.3 == kind => {
                    o.0 += x;
                    o.1 += y;
                    o.2 += 1;
                }
                Some(_) => {}
                None => out.push((*x, *y, 1, kind)),
            }
        }
    }
    out.into_iter().map(|(x, y, n, kind)| Feature { pos: [x / n as f32, y / n as f32], kind }).collect()
}

/// The skeleton turns sharply (under 120°) at `(x, y)`: its two arms, followed 5 px out, meet at
/// that angle.
fn bend(on: &impl Fn(i64, i64) -> bool, x: i64, y: i64) -> bool {
    const ARM: usize = 5;
    let mut arms = vec![];
    for (dx, dy) in [(0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1)] {
        if !on(x + dx, y + dy) {
            continue;
        }
        // Follow the arm, never back.
        let (mut prev, mut cur) = ((x, y), (x + dx, y + dy));
        let mut steps = 1;
        while steps < ARM {
            let next = [(0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1)]
                .iter()
                .map(|(ex, ey)| (cur.0 + ex, cur.1 + ey))
                .find(|p| *p != prev && *p != (x, y) && on(p.0, p.1) && (p.0 - x).abs().max((p.1 - y).abs()) > (cur.0 - x).abs().max((cur.1 - y).abs()));
            match next {
                Some(n) => {
                    prev = cur;
                    cur = n;
                    steps += 1;
                }
                None => break,
            }
        }
        if steps >= 3 {
            arms.push([(cur.0 - x) as f64, (cur.1 - y) as f64]);
        }
    }
    if arms.len() != 2 {
        return false;
    }
    let (a, b) = (arms[0], arms[1]);
    let cos = (a[0] * b[0] + a[1] * b[1]) / (a[0].hypot(a[1]) * b[0].hypot(b[1])).max(1e-9);
    // 180° is a straight stroke; a corner is sharper than 120°.
    cos > (120f64).to_radians().cos()
}

/// The feature of `feats` nearest `p` within `reach` (the same grid's pixels); a junction wins over
/// a corner less than 2 px nearer.
pub fn snap(feats: &[Feature], p: [f32; 2], reach: f32) -> Option<Feature> {
    let d = |f: &Feature| (f.pos[0] - p[0]).hypot(f.pos[1] - p[1]);
    let score = |f: &Feature| d(f) - if f.kind == FeatureKind::Junction { 2.0 } else { 0.0 };
    feats.iter().filter(|f| d(f) <= reach).min_by(|a, b| score(a).total_cmp(&score(b))).copied()
}

/// A suggested position in B.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Candidate {
    pub pos: [f32; 2],
    /// The window's normalised cross-correlation (−1..1).
    pub score: f32,
}

/// The `(2·NCC_HALF + 1)²` window of `p` (all channels) around integer pixel `(x, y)`, or `None`
/// where it leaves the plane.
fn window(p: &Plane, x: i64, y: i64) -> Option<Vec<f32>> {
    let (w, h, ch) = (p.w as i64, p.h as i64, p.ch.max(1));
    if x - NCC_HALF < 0 || y - NCC_HALF < 0 || x + NCC_HALF >= w || y + NCC_HALF >= h {
        return None;
    }
    let mut out = Vec::with_capacity(((2 * NCC_HALF + 1).pow(2) as usize) * ch);
    for yy in y - NCC_HALF..=y + NCC_HALF {
        let from = (yy * w + x - NCC_HALF) as usize * ch;
        out.extend_from_slice(p.data.get(from..from + (2 * NCC_HALF + 1) as usize * ch)?);
    }
    Some(out)
}

/// `v` minus its mean, and its norm.
fn centred(mut v: Vec<f32>) -> (Vec<f32>, f32) {
    let m = v.iter().sum::<f32>() / v.len().max(1) as f32;
    v.iter_mut().for_each(|x| *x -= m);
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    (v, n)
}

/// The [`SUGGESTIONS`] best positions in `pb` for the point `a` of `pa` (structure images of one
/// size, pixels): the windows within `radius` of `guess` (`a + flow(a)`) by NCC, best first, each
/// at least a few px from the others. Empty: `a` too near the edge or a flat window.
pub fn suggest(pa: &Plane, pb: &Plane, a: [f32; 2], guess: [f32; 2], radius: f32) -> Vec<Candidate> {
    if (pa.w, pa.h, pa.ch) != (pb.w, pb.h, pb.ch) || !a.iter().chain(&guess).all(|v| v.is_finite()) {
        return vec![];
    }
    let Some(wa) = window(pa, a[0].floor() as i64, a[1].floor() as i64) else { return vec![] };
    let (wa, na) = centred(wa);
    if na <= 1e-6 {
        return vec![];
    }
    let (gx, gy, r) = (guess[0].floor() as i64, guess[1].floor() as i64, radius.max(0.0).ceil() as i64);
    let mut scored: Vec<Candidate> = (gy - r..=gy + r)
        .into_par_iter()
        .flat_map_iter(|y| {
            let wa = &wa;
            (gx - r..=gx + r).filter_map(move |x| {
                if ((x - gx).pow(2) + (y - gy).pow(2)) as f32 > radius * radius {
                    return None;
                }
                let (wb, nb) = centred(window(pb, x, y)?);
                (nb > 1e-6).then(|| Candidate { pos: [x as f32 + 0.5, y as f32 + 0.5], score: wa.iter().zip(&wb).map(|(p, q)| p * q).sum::<f32>() / (na * nb) })
            })
        })
        .collect();
    scored.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.pos[1].total_cmp(&b.pos[1])).then(a.pos[0].total_cmp(&b.pos[0])));
    let mut out: Vec<Candidate> = vec![];
    for c in scored {
        if out.iter().all(|o| (o.pos[0] - c.pos[0]).hypot(o.pos[1] - c.pos[1]) >= SUGGEST_APART) {
            out.push(c);
            if out.len() == SUGGESTIONS {
                break;
            }
        }
    }
    out
}

// ---------------------------------------------------------------- the drag

/// The point of the grid's drawing that the field `v` (its own grid, `w × h`) carries to `p` at
/// `t` (`p = x + t·v(x)`), by fixed-point steps from `p`.
fn source_of(v: &[[f32; 2]], w: usize, h: usize, p: [f64; 2], t: f64) -> [f64; 2] {
    let mut x = p;
    for _ in 0..12 {
        let f = sample(v, w, h, x).unwrap_or([0.0; 2]);
        let next = [p[0] - t * f[0], p[1] - t * f[1]];
        let done = (next[0] - x[0]).hypot(next[1] - x[1]) < 1e-3;
        x = next;
        if done {
            break;
        }
    }
    x
}

/// A drag in the in-between at `t` (0 at A, 1 at B) from `p` to `q` as a pin A → B (`fw`, `bw`: the
/// pair's fields on their own grids, `w × h`): `a` is the point of A that lands on `p`, `b = a + (q −
/// a) / t`, so the linear in-between lands on `q`. Under [`DRAG_MIN_T`] it edits B's side: `b` is the
/// point of B that lands on `p` at `1 − t` and `a = b + (q − b) / (1 − t)`. `None`: `t` outside 0..1.
pub fn drag(fw: &[[f32; 2]], bw: &[[f32; 2]], w: usize, h: usize, p: [f64; 2], q: [f64; 2], t: f32) -> Option<PinPx> {
    let t = f64::from(t);
    if !(0.0..=1.0).contains(&t) || !p.iter().chain(&q).all(|v| v.is_finite()) {
        return None;
    }
    let pin = if t >= f64::from(DRAG_MIN_T) {
        let a = source_of(fw, w, h, p, t);
        PinPx { a, b: [a[0] + (q[0] - a[0]) / t, a[1] + (q[1] - a[1]) / t] }
    } else {
        let u = 1.0 - t;
        let b = source_of(bw, w, h, p, u);
        PinPx { a: [b[0] + (q[0] - b[0]) / u, b[1] + (q[1] - b[1]) / u], b }
    };
    pin.finite().then_some(pin)
}

#[cfg(test)]
#[path = "pins_tests.rs"]
mod tests;

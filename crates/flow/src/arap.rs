//! Warp Fix ▸ **Soft** (FLOW §4.4 item 3): an as-rigid-as-possible deformation of a region, so limbs, hair and cloth bend without
//! melting.
//!
//! - **The mesh** ([`Mesh`]): a grid of [`CELL`] px cells over the region's box, the cells that hold
//!   any of its pixels kept, each split into two triangles; at most [`MAX_VERTICES`] vertices (the
//!   cell grows until they fit).
//! - **The handles:** correspondences `src → dst` (the region's matched segments, its confident flow
//!   samples, pins), each tied to the mesh by its triangle's barycentric weights.
//! - **The solve** ([`solve`], Sorkine & Alexa 2007, on the mesh's edges with unit weights):
//!   starting from the handles' least-squares affine, alternately the best rotation per vertex
//!   (local: `θ = atan2(Σ e × e', Σ e · e')` over its edges) and the vertex positions (global: the
//!   edges' rotated rest vectors and the handles, weight [`HANDLE_WEIGHT`], by conjugate
//!   gradients), [`OUTER`] × [`CG_STEPS`] fixed iterations, sequential: the same bits every run.
//! - **The flow** ([`Mesh::displacement`]): a point's barycentric interpolation of its triangle's
//!   vertex moves (outside the kept cells: the nearest vertex's).
//!
//! Handles that agree with one rigid motion give that motion exactly (the energy is zero there).

use effectcraft_track::fit::{Model, least_squares};

/// The cell side (px).
pub const CELL: f64 = 16.0;
/// The most vertices a mesh has.
pub const MAX_VERTICES: usize = 2000;
/// ARAP's local / global rounds.
pub const OUTER: usize = 12;
/// Conjugate-gradient steps per global solve.
pub const CG_STEPS: usize = 60;
/// A handle's weight against an edge's.
pub const HANDLE_WEIGHT: f64 = 1.0;

/// A triangle mesh over a region (see the module docs).
#[derive(Clone, Debug, PartialEq)]
pub struct Mesh {
    origin: [f64; 2],
    cell: f64,
    /// Cells across and down.
    cols: usize,
    rows: usize,
    /// Per cell: kept.
    kept: Vec<bool>,
    /// Per grid vertex (`(cols + 1) × (rows + 1)`): its index in [`Mesh::verts`], `u32::MAX` none.
    index: Vec<u32>,
    /// The rest positions.
    pub verts: Vec<[f64; 2]>,
    /// Each edge once (lower index first).
    pub edges: Vec<(u32, u32)>,
}

impl Mesh {
    /// The mesh of `mask` (`w × h`, true: the region); `None` for an empty region.
    pub fn new(mask: &[bool], w: usize, h: usize) -> Option<Mesh> {
        if mask.len() != w * h || w == 0 {
            return None;
        }
        let (mut x0, mut y0, mut x1, mut y1) = (usize::MAX, usize::MAX, 0usize, 0usize);
        for (i, _) in mask.iter().enumerate().filter(|(_, m)| **m) {
            let (x, y) = (i % w, i / w);
            (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x + 1), y1.max(y + 1));
        }
        if x0 == usize::MAX {
            return None;
        }
        let origin = [x0 as f64, y0 as f64];
        let mut cell = CELL;
        for _ in 0..16 {
            let m = Mesh::with_cell(mask, w, origin, [x1 - x0, y1 - y0], cell);
            if m.verts.len() <= MAX_VERTICES {
                return Some(m);
            }
            cell *= ((m.verts.len() as f64 / MAX_VERTICES as f64).sqrt() * 1.05).max(1.05);
        }
        None
    }

    fn with_cell(mask: &[bool], w: usize, origin: [f64; 2], size: [usize; 2], cell: f64) -> Mesh {
        let cols = ((size[0] as f64 / cell).ceil() as usize).max(1);
        let rows = ((size[1] as f64 / cell).ceil() as usize).max(1);
        let mut kept = vec![false; cols * rows];
        for (i, _) in mask.iter().enumerate().filter(|(_, m)| **m) {
            let (x, y) = ((i % w) as f64 + 0.5 - origin[0], (i / w) as f64 + 0.5 - origin[1]);
            let (c, r) = (((x / cell) as usize).min(cols - 1), ((y / cell) as usize).min(rows - 1));
            kept[r * cols + c] = true;
        }
        let gw = cols + 1;
        let mut index = vec![u32::MAX; gw * (rows + 1)];
        let mut verts = vec![];
        let mut edges = std::collections::BTreeSet::new();
        for r in 0..rows {
            for c in 0..cols {
                if !kept[r * cols + c] {
                    continue;
                }
                let corners = [(c, r), (c + 1, r), (c, r + 1), (c + 1, r + 1)];
                let mut ids = [0u32; 4];
                for (k, (gc, gr)) in corners.iter().enumerate() {
                    let g = gr * gw + gc;
                    if index[g] == u32::MAX {
                        index[g] = verts.len() as u32;
                        verts.push([origin[0] + *gc as f64 * cell, origin[1] + *gr as f64 * cell]);
                    }
                    ids[k] = index[g];
                }
                // Two triangles: (00, 10, 01) and (11, 01, 10).
                for (a, b) in [(0, 1), (0, 2), (1, 2), (3, 1), (3, 2)] {
                    let (p, q) = (ids[a].min(ids[b]), ids[a].max(ids[b]));
                    edges.insert((p, q));
                }
            }
        }
        Mesh { origin, cell, cols, rows, kept, index, verts, edges: edges.into_iter().collect() }
    }

    /// The vertices and barycentric weights of the triangle holding `p` (a kept cell's).
    pub fn locate(&self, p: [f64; 2]) -> Option<[(u32, f64); 3]> {
        let (u, v) = ((p[0] - self.origin[0]) / self.cell, (p[1] - self.origin[1]) / self.cell);
        if !(u.is_finite() && v.is_finite()) || u < 0.0 || v < 0.0 {
            return None;
        }
        let (c, r) = ((u as usize).min(self.cols - 1), (v as usize).min(self.rows - 1));
        if u > self.cols as f64 || v > self.rows as f64 || !self.kept.get(r * self.cols + c).copied().unwrap_or(false) {
            return None;
        }
        let (fu, fv) = ((u - c as f64).clamp(0.0, 1.0), (v - r as f64).clamp(0.0, 1.0));
        let gw = self.cols + 1;
        let at = |gc: usize, gr: usize| self.index[gr * gw + gc];
        Some(if fu + fv <= 1.0 {
            [(at(c, r), 1.0 - fu - fv), (at(c + 1, r), fu), (at(c, r + 1), fv)]
        } else {
            [(at(c + 1, r + 1), fu + fv - 1.0), (at(c, r + 1), 1.0 - fu), (at(c + 1, r), 1.0 - fv)]
        })
    }

    /// The move of `p` under the deformed vertices `def` (one per vertex): its triangle's
    /// barycentric interpolation, else (outside the kept cells) the nearest vertex's move.
    pub fn displacement(&self, def: &[[f64; 2]], p: [f64; 2]) -> Option<[f64; 2]> {
        if def.len() != self.verts.len() {
            return None;
        }
        let mv = |k: u32| {
            let k = k as usize;
            [def[k][0] - self.verts[k][0], def[k][1] - self.verts[k][1]]
        };
        if let Some(tri) = self.locate(p) {
            let mut d = [0.0; 2];
            for (k, b) in tri {
                let m = mv(k);
                d[0] += b * m[0];
                d[1] += b * m[1];
            }
            return Some(d);
        }
        let near = (0..self.verts.len()).min_by(|a, b| {
            let da = (self.verts[*a][0] - p[0]).powi(2) + (self.verts[*a][1] - p[1]).powi(2);
            let db = (self.verts[*b][0] - p[0]).powi(2) + (self.verts[*b][1] - p[1]).powi(2);
            da.total_cmp(&db)
        })?;
        Some(mv(near as u32))
    }
}

/// `A x` of the global step: the edges' Laplacian plus the handles' `λ Bᵀ B` (one coordinate).
fn apply_a(edges: &[(u32, u32)], handles: &[([(u32, f64); 3], [f64; 2])], x: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; x.len()];
    for &(i, j) in edges {
        let d = x[i as usize] - x[j as usize];
        out[i as usize] += d;
        out[j as usize] -= d;
    }
    for (tri, _) in handles {
        let s: f64 = tri.iter().map(|(k, b)| b * x[*k as usize]).sum();
        for (k, b) in tri {
            out[*k as usize] += HANDLE_WEIGHT * b * s;
        }
    }
    out
}

/// Conjugate gradients on `A x = rhs` from `x`, [`CG_STEPS`] steps.
fn cg(edges: &[(u32, u32)], handles: &[([(u32, f64); 3], [f64; 2])], rhs: &[f64], x: &mut [f64]) {
    let ax = apply_a(edges, handles, x);
    let mut r: Vec<f64> = rhs.iter().zip(&ax).map(|(b, a)| b - a).collect();
    let mut p = r.clone();
    let mut rr: f64 = r.iter().map(|v| v * v).sum();
    for _ in 0..CG_STEPS {
        if rr <= 1e-20 {
            break;
        }
        let ap = apply_a(edges, handles, &p);
        let pap: f64 = p.iter().zip(&ap).map(|(a, b)| a * b).sum();
        if pap.abs() <= 1e-30 || !pap.is_finite() {
            break;
        }
        let alpha = rr / pap;
        for k in 0..x.len() {
            x[k] += alpha * p[k];
            r[k] -= alpha * ap[k];
        }
        let next: f64 = r.iter().map(|v| v * v).sum();
        let beta = next / rr;
        rr = next;
        for k in 0..p.len() {
            p[k] = r[k] + beta * p[k];
        }
    }
}

/// The deformed vertices of `mesh` that move the handles `src → dst` as rigidly as possible (see
/// the module docs). `None`: fewer than two handles on the mesh.
pub fn solve(mesh: &Mesh, src: &[[f64; 2]], dst: &[[f64; 2]]) -> Option<Vec<[f64; 2]>> {
    let handles: Vec<([(u32, f64); 3], [f64; 2])> =
        src.iter().zip(dst).filter(|(_, q)| q[0].is_finite() && q[1].is_finite()).filter_map(|(p, q)| mesh.locate(*p).map(|t| (t, *q))).collect();
    if handles.len() < 2 {
        return None;
    }
    let n = mesh.verts.len();
    // Start from the handles' affine (else their mean translation).
    let (hs, hd): (Vec<[f64; 2]>, Vec<[f64; 2]>) = src.iter().zip(dst).filter(|(p, _)| mesh.locate(**p).is_some()).map(|(p, q)| (*p, *q)).unzip();
    let start = least_squares(Model::Affine, &hs, &hd).or_else(|| least_squares(Model::Translation, &hs, &hd));
    let mut def: Vec<[f64; 2]> = mesh.verts.iter().map(|v| start.map_or(*v, |m| m.apply(*v))).collect();
    let mut nb: Vec<Vec<u32>> = vec![vec![]; n];
    for &(i, j) in &mesh.edges {
        nb[i as usize].push(j);
        nb[j as usize].push(i);
    }
    let mut rot = vec![[1.0f64, 0.0]; n];
    for _ in 0..OUTER {
        // Local: each vertex's best rotation (cos, sin).
        for i in 0..n {
            let (mut a, mut b) = (0.0, 0.0);
            for &j in &nb[i] {
                let j = j as usize;
                let e = [mesh.verts[i][0] - mesh.verts[j][0], mesh.verts[i][1] - mesh.verts[j][1]];
                let f = [def[i][0] - def[j][0], def[i][1] - def[j][1]];
                a += e[0] * f[0] + e[1] * f[1];
                b += e[0] * f[1] - e[1] * f[0];
            }
            let t = b.atan2(a);
            rot[i] = if t.is_finite() { [t.cos(), t.sin()] } else { [1.0, 0.0] };
        }
        // Global: the rotated rest edges and the handles.
        let (mut rx, mut ry) = (vec![0.0; n], vec![0.0; n]);
        for &(i, j) in &mesh.edges {
            let (i, j) = (i as usize, j as usize);
            let e = [mesh.verts[i][0] - mesh.verts[j][0], mesh.verts[i][1] - mesh.verts[j][1]];
            let (c, s) = (0.5 * (rot[i][0] + rot[j][0]), 0.5 * (rot[i][1] + rot[j][1]));
            let re = [c * e[0] - s * e[1], s * e[0] + c * e[1]];
            rx[i] += re[0];
            ry[i] += re[1];
            rx[j] -= re[0];
            ry[j] -= re[1];
        }
        for (tri, q) in &handles {
            for (k, b) in tri {
                rx[*k as usize] += HANDLE_WEIGHT * b * q[0];
                ry[*k as usize] += HANDLE_WEIGHT * b * q[1];
            }
        }
        let (mut x, mut y): (Vec<f64>, Vec<f64>) = def.iter().map(|p| (p[0], p[1])).unzip();
        cg(&mesh.edges, &handles, &rx, &mut x);
        cg(&mesh.edges, &handles, &ry, &mut y);
        def = x.into_iter().zip(y).map(|(a, b)| [a, b]).collect();
    }
    def.iter().all(|p| p[0].is_finite() && p[1].is_finite()).then_some(def)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bar() -> (Vec<bool>, usize, usize) {
        let (w, h) = (320usize, 200usize);
        let mask = (0..w * h).map(|i| (60..260).contains(&(i % w)) && (90..120).contains(&(i / w))).collect();
        (mask, w, h)
    }

    fn samples(mask: &[bool], w: usize, step: usize) -> Vec<[f64; 2]> {
        (0..mask.len())
            .filter(|i| mask[*i] && (i % w).is_multiple_of(step) && (i / w).is_multiple_of(step))
            .map(|i| [(i % w) as f64 + 0.5, (i / w) as f64 + 0.5])
            .collect()
    }

    #[test]
    fn the_mesh_covers_the_region_within_its_budget() {
        let (mask, w, h) = bar();
        let Some(m) = Mesh::new(&mask, w, h) else { panic!("a mesh") };
        assert!(m.verts.len() <= MAX_VERTICES && m.verts.len() >= 13 * 3, "{}", m.verts.len());
        assert!(mask.iter().enumerate().filter(|(_, b)| **b).all(|(i, _)| m.locate([(i % w) as f64 + 0.5, (i / w) as f64 + 0.5]).is_some()));
        let Some(tri) = m.locate([100.3, 101.7]) else { panic!("inside") };
        assert!((tri.iter().map(|t| t.1).sum::<f64>() - 1.0).abs() < 1e-12);
        assert!(m.locate([10.0, 10.0]).is_none());
        // A big region grows its cells.
        let big = vec![true; 1920 * 1080];
        let Some(b) = Mesh::new(&big, 1920, 1080) else { panic!("a mesh") };
        assert!(b.verts.len() <= MAX_VERTICES, "{}", b.verts.len());
        assert!(Mesh::new(&[false; 100], 10, 10).is_none());
    }

    /// Handles under one rigid motion (12° and a shift) give that motion, to rounding.
    #[test]
    fn a_rigid_motion_of_the_handles_is_kept_exactly() {
        let (mask, w, h) = bar();
        let Some(m) = Mesh::new(&mask, w, h) else { panic!("a mesh") };
        let (s, c) = 12f64.to_radians().sin_cos();
        let rigid = |p: [f64; 2]| [c * (p[0] - 160.0) - s * (p[1] - 105.0) + 160.0 + 7.0, s * (p[0] - 160.0) + c * (p[1] - 105.0) + 105.0 - 3.0];
        let src = samples(&mask, w, 9);
        let dst: Vec<[f64; 2]> = src.iter().map(|p| rigid(*p)).collect();
        let Some(def) = solve(&m, &src, &dst) else { panic!("solved") };
        for p in samples(&mask, w, 5) {
            let Some(d) = m.displacement(&def, p) else { panic!("on the mesh") };
            let want = rigid(p);
            assert!((p[0] + d[0] - want[0]).abs() < 1e-3 && (p[1] + d[1] - want[1]).abs() < 1e-3, "{p:?}: {d:?}");
        }
    }

    /// A bent limb (ground truth: a smooth bend, 24 px at the tips) from sparse handles is reproduced
    /// within 1 px everywhere on it; the solve is deterministic.
    #[test]
    fn a_bent_limb_is_reproduced() {
        let (mask, w, h) = bar();
        let Some(m) = Mesh::new(&mask, w, h) else { panic!("a mesh") };
        // A bend about the bar's middle: each column turns by its angle about (160, 105).
        let r = 100.0 / 0.45;
        let bend = |p: [f64; 2]| {
            let (th, dy) = ((p[0] - 160.0) / r, p[1] - 105.0);
            [160.0 + (r - dy) * th.sin(), 105.0 + r - (r - dy) * th.cos()]
        };
        let src = samples(&mask, w, 7);
        let dst: Vec<[f64; 2]> = src.iter().map(|p| bend(*p)).collect();
        let Some(def) = solve(&m, &src, &dst) else { panic!("solved") };
        let mut worst = 0.0f64;
        for (i, _) in mask.iter().enumerate().filter(|(_, b)| **b) {
            let p = [(i % w) as f64 + 0.5, (i / w) as f64 + 0.5];
            let Some(d) = m.displacement(&def, p) else { panic!("on the mesh") };
            let want = bend(p);
            worst = worst.max((p[0] + d[0] - want[0]).hypot(p[1] + d[1] - want[1]));
        }
        assert!(worst < 1.0, "worst {worst} px");
        assert!(bend([260.0, 105.0])[1] - 105.0 > 20.0, "the tips move");
        assert_eq!(solve(&m, &src, &dst), Some(def), "deterministic");
        assert!(solve(&m, &src[..1], &dst[..1]).is_none(), "one handle");
    }
}

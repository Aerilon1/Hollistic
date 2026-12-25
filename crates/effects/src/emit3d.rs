//! Particles emitted from a 3D layer's surface, edges or volume.
//!
//! CC Particle World's Producer is an ellipsoid; with **Emitter ▸ Layer (3D)** the particles are
//! born on another layer of the comp instead: a model, a primitive, an extruded shape or text, or
//! a 3D card, as the comp places it at each simulation step (a moving product carries its
//! emission). The host hands the layer's triangles over in the effect's space
//! ([`crate::EffectHost::layer_mesh`]) with a key per step of what they are
//! ([`crate::EffectHost::layer_mesh_keys`]: the cached simulation resumes only from a checkpoint reached
//! with the same emitter history). [`Sampler`] picks the points, seeded and deterministic:
//!
//! - **Surface**: area-weighted points on the triangles.
//! - **Edges**: length-weighted points on the feature edges (an open boundary, or a fold sharper
//!   than [`EDGE_ANGLE`]: a cube's 12 edges, a card's outline, a cylinder's rims); a mesh without
//!   one (a sphere) emits from its surface.
//! - **Volume**: uniform points inside a closed mesh (rejection in its bounds, an inside test by
//!   ray parity); an open or flat mesh emits from its surface.
//!
//! The particles then fly through the comp camera (the comp's default view when there is no
//! camera layer, so they leave the layer where it is drawn), and those frames render on the CPU
//! (`catalog::gpu_supported`: the GPU particle backend spawns only the producer ellipsoid). An
//! emitter layer that isn't a drawn-or-hidden 3D layer at a step (2D, outside its in / out
//! points, missing) gives no births that step; with no layer chosen the Producer emits as before.

use std::collections::HashMap;

use effectcraft_keyframe::Value;

use crate::EffectCtx;

/// CC Particle World's Emitter ▸ Emitter popup ([`EMITTERS`]).
pub const PW_EMITTER: &str = "emitter/emitter";
/// Emitter ▸ Emit From ([`EMIT_FROM`]).
pub const PW_EMIT_FROM: &str = "emitter/emitFrom";
/// Emitter ▸ Emitter Layer.
pub const PW_EMITTER_LAYER: &str = "emitter/emitterLayer";
/// The Emitter popup's items (saved instances read Producer).
pub const EMITTERS: &[&str] = &["Producer", "Layer (3D)"];
/// The Emitter popup's Layer (3D) item.
pub const EMITTER_LAYER: u32 = 1;
/// The Emit From popup's items ([`EmitFrom`]).
pub const EMIT_FROM: &[&str] = &["Surface", "Edges", "Volume"];

/// A fold between two triangles sharper than this (degrees) is an edge.
pub const EDGE_ANGLE: f32 = 30.0;

/// Candidates tried per Volume point before it falls back to a surface point.
const VOLUME_TRIES: u32 = 24;

/// A layer's triangles ([`crate::EffectHost::layer_mesh`]): positions in the effect's space (pixels, x / y
/// as the effect's layer size, z away from the viewer, as [`crate::CompScene::camera`] reads them).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Mesh {
    pub positions: Vec<[f32; 3]>,
    pub triangles: Vec<[u32; 3]>,
}

/// Where on the mesh particles are born.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EmitFrom {
    Surface,
    Edges,
    Volume,
}

impl EmitFrom {
    /// The Emit From popup's value.
    pub fn from_index(i: u32) -> EmitFrom {
        match i {
            1 => EmitFrom::Edges,
            2 => EmitFrom::Volume,
            _ => EmitFrom::Surface,
        }
    }
}

/// The emitter layer of a CC Particle World instance: Emitter ▸ Layer (3D) with a layer chosen.
pub fn pw_layer_emitter(ctx: &EffectCtx) -> Option<u64> {
    (ctx.params.e(PW_EMITTER) == EMITTER_LAYER).then(|| ctx.params.get(PW_EMITTER_LAYER).and_then(Value::as_layer)).flatten()
}

type V3 = [f64; 3];

fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn len(a: V3) -> f64 {
    dot(a, a).sqrt()
}
fn lerp(a: V3, b: V3, t: f64) -> V3 {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
}
fn f32s(p: V3) -> [f32; 3] {
    p.map(|v| v as f32)
}

/// The index of the item a uniform `u` in [0, 1) picks from a cumulative weight table.
fn pick(cdf: &[f64], u: f64) -> usize {
    let total = cdf.last().copied().unwrap_or(0.0);
    let x = u.clamp(0.0, 1.0) * total;
    cdf.partition_point(|&c| c <= x).min(cdf.len().saturating_sub(1))
}

/// Cumulative sums of `w`.
fn cumulative(w: impl Iterator<Item = f64>) -> Vec<f64> {
    let mut acc = 0.0;
    w.map(|x| {
        acc += x;
        acc
    })
    .collect()
}

/// A uniform grid over the triangles' (y, z) footprints, for the ray-parity inside test along +x.
struct YzGrid {
    min: [f64; 2],
    cell: [f64; 2],
    n: usize,
    cells: Vec<Vec<u32>>,
}

impl YzGrid {
    fn new(tris: &[[V3; 3]], lo: V3, hi: V3) -> YzGrid {
        let n = ((tris.len() as f64).sqrt().ceil() as usize).clamp(1, 64);
        let span = [(hi[1] - lo[1]).max(1e-9), (hi[2] - lo[2]).max(1e-9)];
        let cell = [span[0] / n as f64, span[1] / n as f64];
        let mut cells = vec![Vec::new(); n * n];
        let at = |v: f64, k: usize| (((v - [lo[1], lo[2]][k]) / cell[k]).floor().max(0.0) as usize).min(n - 1);
        for (i, t) in tris.iter().enumerate() {
            let (y0, y1) = (t[0][1].min(t[1][1]).min(t[2][1]), t[0][1].max(t[1][1]).max(t[2][1]));
            let (z0, z1) = (t[0][2].min(t[1][2]).min(t[2][2]), t[0][2].max(t[1][2]).max(t[2][2]));
            for cy in at(y0, 0)..=at(y1, 0) {
                for cz in at(z0, 1)..=at(z1, 1) {
                    cells[cy * n + cz].push(i as u32);
                }
            }
        }
        YzGrid { min: [lo[1], lo[2]], cell, n, cells }
    }

    /// Whether `p` is inside the closed mesh: the ray from `p` along +x crosses it an odd number
    /// of times (random points miss edges and vertices almost surely).
    fn inside(&self, tris: &[[V3; 3]], p: V3) -> bool {
        let cy = ((p[1] - self.min[0]) / self.cell[0]).floor();
        let cz = ((p[2] - self.min[1]) / self.cell[1]).floor();
        if !(cy >= 0.0 && cz >= 0.0 && (cy as usize) < self.n && (cz as usize) < self.n) {
            return false;
        }
        let Some(cell) = self.cells.get(cy as usize * self.n + cz as usize) else { return false };
        let mut hits = 0u32;
        for &i in cell {
            let Some([a, b, c]) = tris.get(i as usize) else { continue };
            // Barycentrics of (p.y, p.z) in the triangle's (y, z) projection.
            let (e1, e2) = ([b[1] - a[1], b[2] - a[2]], [c[1] - a[1], c[2] - a[2]]);
            let det = e1[0] * e2[1] - e1[1] * e2[0];
            if det.abs() < 1e-18 {
                continue;
            }
            let q = [p[1] - a[1], p[2] - a[2]];
            let u = (q[0] * e2[1] - q[1] * e2[0]) / det;
            let v = (e1[0] * q[1] - e1[1] * q[0]) / det;
            if u < 0.0 || v < 0.0 || u + v > 1.0 {
                continue;
            }
            let x = a[0] + u * (b[0] - a[0]) + v * (c[0] - a[0]);
            if x > p[0] {
                hits += 1;
            }
        }
        hits % 2 == 1
    }
}

/// Seeded points on a [`Mesh`] (see the module docs).
pub struct Sampler {
    mode: EmitFrom,
    tris: Vec<[V3; 3]>,
    area_cdf: Vec<f64>,
    edges: Vec<[V3; 2]>,
    edge_cdf: Vec<f64>,
    /// Bounds and the inside test of a closed mesh (Volume).
    volume: Option<(V3, V3, YzGrid)>,
}

impl Sampler {
    /// `None` for a mesh without a triangle of any area.
    pub fn new(mesh: &Mesh, mode: EmitFrom) -> Option<Sampler> {
        let pos = |i: u32| mesh.positions.get(i as usize).map(|p| p.map(|v| v as f64)).filter(|p| p.iter().all(|v| v.is_finite()));
        let mut tris = Vec::with_capacity(mesh.triangles.len());
        for t in &mesh.triangles {
            let (Some(a), Some(b), Some(c)) = (pos(t[0]), pos(t[1]), pos(t[2])) else { continue };
            if len(cross(sub(b, a), sub(c, a))) > 1e-12 {
                tris.push([a, b, c]);
            }
        }
        if tris.is_empty() {
            return None;
        }
        let area_cdf = cumulative(tris.iter().map(|[a, b, c]| 0.5 * len(cross(sub(*b, *a), sub(*c, *a)))));
        let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for p in tris.iter().flatten() {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        let mut s = Sampler { mode, tris, area_cdf, edges: vec![], edge_cdf: vec![], volume: None };
        if mode == EmitFrom::Surface {
            return Some(s);
        }
        // Weld the vertices by position (meshes split them per face for normals and UVs).
        let diag = len(sub(hi, lo)).max(1e-9);
        let q = diag * 1e-5;
        let mut weld: HashMap<[i64; 3], u32> = HashMap::new();
        let mut welded = |p: V3| {
            let k = p.map(|v| (v / q).round() as i64);
            let next = weld.len() as u32;
            *weld.entry(k).or_insert(next)
        };
        // Each welded edge: its end points and the normals of the triangles on it.
        let mut by_edge: HashMap<(u32, u32), ([V3; 2], Vec<V3>)> = HashMap::new();
        for t in &s.tris {
            let ids = t.map(&mut welded);
            // A sliver that welds to a line or a point (a sphere's pole fan) has no edge of its own.
            if ids[0] == ids[1] || ids[1] == ids[2] || ids[2] == ids[0] {
                continue;
            }
            let n = cross(sub(t[1], t[0]), sub(t[2], t[0]));
            let n = n.map(|v| v / len(n).max(1e-30));
            for (i, j) in [(0, 1), (1, 2), (2, 0)] {
                let key = (ids[i].min(ids[j]), ids[i].max(ids[j]));
                by_edge.entry(key).or_insert_with(|| ([t[i], t[j]], vec![])).1.push(n);
            }
        }
        let closed = by_edge.values().all(|(_, ns)| ns.len() == 2);
        if mode == EmitFrom::Edges {
            let cos = (EDGE_ANGLE as f64).to_radians().cos();
            let mut edges: Vec<((u32, u32), [V3; 2])> =
                by_edge.iter().filter(|(_, (_, ns))| ns.len() != 2 || dot(ns[0], ns[1]) < cos).map(|(k, (e, _))| (*k, *e)).collect();
            // The map's order isn't stable: sort, so the same seed picks the same points.
            edges.sort_by_key(|(k, _)| *k);
            s.edges = edges.into_iter().map(|(_, e)| e).collect();
            s.edge_cdf = cumulative(s.edges.iter().map(|[a, b]| len(sub(*b, *a))));
        } else if closed && (0..3).all(|k| hi[k] - lo[k] > diag * 1e-4) {
            let grid = YzGrid::new(&s.tris, lo, hi);
            s.volume = Some((lo, hi, grid));
        }
        Some(s)
    }

    /// Where the samples come from after the fallbacks (an edge-less mesh's Edges and an open or
    /// flat mesh's Volume emit from the surface).
    pub fn emits_from(&self) -> EmitFrom {
        match self.mode {
            EmitFrom::Edges if !self.edges.is_empty() => EmitFrom::Edges,
            EmitFrom::Volume if self.volume.is_some() => EmitFrom::Volume,
            _ => EmitFrom::Surface,
        }
    }

    /// A point for the uniforms `rand(0)`, `rand(1)`, … (each in [0, 1)).
    pub fn point(&self, rand: impl Fn(u32) -> f32) -> [f32; 3] {
        let r = |k: u32| rand(k) as f64;
        match self.emits_from() {
            EmitFrom::Edges => match self.edges.get(pick(&self.edge_cdf, r(0))) {
                Some([a, b]) => f32s(lerp(*a, *b, r(1))),
                None => self.surface(r(0), r(1), r(2)),
            },
            EmitFrom::Volume => {
                if let Some((lo, hi, grid)) = &self.volume {
                    for i in 0..VOLUME_TRIES {
                        let p: V3 = std::array::from_fn(|k| lo[k] + (hi[k] - lo[k]) * r(3 + 3 * i + k as u32));
                        if grid.inside(&self.tris, p) {
                            return f32s(p);
                        }
                    }
                }
                self.surface(r(0), r(1), r(2))
            }
            EmitFrom::Surface => self.surface(r(0), r(1), r(2)),
        }
    }

    /// An area-weighted point on the triangles.
    fn surface(&self, u0: f64, u1: f64, u2: f64) -> [f32; 3] {
        let Some([a, b, c]) = self.tris.get(pick(&self.area_cdf, u0)) else { return [0.0; 3] };
        let s = u1.clamp(0.0, 1.0).sqrt();
        let (wb, wc) = (s * (1.0 - u2), s * u2);
        f32s(std::array::from_fn(|k| a[k] + wb * (b[k] - a[k]) + wc * (c[k] - a[k])))
    }
}

/// Effect Controls shows Emit From and Emitter Layer only with Emitter ▸ Layer (3D)
/// (`catalog::param_shown`; `e`: an enum parameter's value).
pub fn shown(param: &str, e: &dyn Fn(&str) -> u32) -> bool {
    match param {
        PW_EMIT_FROM | PW_EMITTER_LAYER => e(PW_EMITTER) == EMITTER_LAYER,
        _ => true,
    }
}

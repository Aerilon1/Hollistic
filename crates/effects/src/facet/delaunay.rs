//! Delaunay triangulation of integer points (decision SE2: our own, no crate).
//!
//! Bowyer–Watson with **ghost triangles** (one infinite vertex, [`GHOST`], closes the hull) and
//! **exact** predicates: [`orient`] in `i64` and [`incircle`] in `i128` on integer coordinates
//! (|coordinate| ≤ 2^20 keeps every product exact), so there are no epsilons and degenerate
//! inputs (grids, collinear runs, cocircular sets) can't break it. A ghost triangle `(a, b, ∞)`
//! conflicts with a point strictly left of `a → b` (outside the hull) or on the open segment
//! `a b` (a hull edge that the point splits).
//!
//! Duplicate points are merged (the first one stays); the output lists real triangles only, each
//! with `orient > 0`, rotated so its smallest vertex index comes first and sorted: a **canonical
//! order** that depends only on the point set and its order.

/// The infinite vertex.
pub const GHOST: u32 = u32::MAX;
const NONE: u32 = u32::MAX;

/// Twice the signed area of `a b c`: > 0 when `c` is left of `a → b` (counter-clockwise in a
/// y-up frame), 0 when collinear.
pub fn orient(a: [i64; 2], b: [i64; 2], c: [i64; 2]) -> i64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

/// Positive when `d` is strictly inside the circumcircle of `a b c` (with `orient(a, b, c) > 0`),
/// 0 on it.
pub fn incircle(a: [i64; 2], b: [i64; 2], c: [i64; 2], d: [i64; 2]) -> i128 {
    let r = |p: [i64; 2]| {
        let (x, y) = (i128::from(p[0] - d[0]), i128::from(p[1] - d[1]));
        (x, y, x * x + y * y)
    };
    let (ax, ay, aa) = r(a);
    let (bx, by, bb) = r(b);
    let (cx, cy, cc) = r(c);
    ax * (by * cc - bb * cy) - ay * (bx * cc - bb * cx) + aa * (bx * cy - by * cx)
}

#[derive(Clone, Copy, Debug)]
struct Tri {
    /// Vertices; a ghost triangle keeps [`GHOST`] at index 2.
    v: [u32; 3],
    /// `n[i]`: the triangle across the edge `(v[i + 1], v[i + 2])`.
    n: [u32; 3],
}

struct Mesh<'a> {
    p: &'a [[i64; 2]],
    t: Vec<Tri>,
    alive: Vec<bool>,
    free: Vec<u32>,
    /// Per-triangle stamps of the current insertion (in the cavity / tested and outside).
    mark: Vec<u32>,
    stamp: u32,
    last: u32,
}

impl Mesh<'_> {
    fn pt(&self, v: u32) -> [i64; 2] {
        self.p[v as usize]
    }

    fn ghost(&self, t: u32) -> bool {
        self.t[t as usize].v[2] == GHOST
    }

    /// Whether `p` is in the circumcircle (or the ghost's half-plane) of triangle `t`.
    fn conflict(&self, t: u32, p: [i64; 2]) -> bool {
        let tri = self.t[t as usize];
        if tri.v[2] == GHOST {
            let (a, b) = (self.pt(tri.v[0]), self.pt(tri.v[1]));
            let o = orient(a, b, p);
            if o != 0 {
                return o > 0;
            }
            let dot = |u: [i64; 2], v: [i64; 2], w: [i64; 2]| (v[0] - u[0]) * (w[0] - u[0]) + (v[1] - u[1]) * (w[1] - u[1]);
            return dot(a, p, b) > 0 && dot(b, p, a) > 0;
        }
        incircle(self.pt(tri.v[0]), self.pt(tri.v[1]), self.pt(tri.v[2]), p) > 0
    }

    fn add(&mut self, tri: Tri) -> u32 {
        if let Some(i) = self.free.pop() {
            self.t[i as usize] = tri;
            self.alive[i as usize] = true;
            self.mark[i as usize] = 0;
            return i;
        }
        self.t.push(tri);
        self.alive.push(true);
        self.mark.push(0);
        (self.t.len() - 1) as u32
    }

    /// A triangle in conflict with `p`: a visibility walk from the last insertion, falling back
    /// to a scan (never needed on a Delaunay mesh; a guard against a cycle).
    fn locate(&self, p: [i64; 2]) -> Option<u32> {
        let mut t = self.last;
        let limit = 4 * self.t.len() + 16;
        for step in 0..limit {
            if self.ghost(t) {
                return Some(t);
            }
            let tri = self.t[t as usize];
            let mut moved = false;
            for r in 0..3 {
                let k = (r + step) % 3;
                let (a, b) = (self.pt(tri.v[(k + 1) % 3]), self.pt(tri.v[(k + 2) % 3]));
                if orient(a, b, p) < 0 {
                    t = tri.n[k];
                    moved = true;
                    break;
                }
            }
            if !moved {
                return Some(t);
            }
        }
        (0..self.t.len() as u32).find(|&t| self.alive[t as usize] && self.conflict(t, p))
    }

    /// Link the new triangles `fresh` among themselves (edges matched by reversed endpoints).
    fn link(&mut self, fresh: &[u32]) {
        let mut open: Vec<(u32, u32, u32, usize)> = vec![];
        for &t in fresh {
            for k in 0..3 {
                if self.t[t as usize].n[k] != NONE {
                    continue;
                }
                let v = self.t[t as usize].v;
                let (a, b) = (v[(k + 1) % 3], v[(k + 2) % 3]);
                if let Some(i) = open.iter().position(|e| e.0 == b && e.1 == a) {
                    let (_, _, u, j) = open.swap_remove(i);
                    self.t[t as usize].n[k] = u;
                    self.t[u as usize].n[j] = t;
                } else {
                    open.push((a, b, t, k));
                }
            }
        }
    }

    fn insert(&mut self, vi: u32) {
        let p = self.pt(vi);
        let Some(start) = self.locate(p) else { return };
        self.stamp = self.stamp.wrapping_add(2).max(2);
        let (inside, outside) = (self.stamp, self.stamp + 1);
        let mut cavity = vec![start];
        self.mark[start as usize] = inside;
        // (edge a, edge b, the triangle outside, its slot facing the cavity)
        let mut boundary: Vec<(u32, u32, u32, usize)> = vec![];
        let mut i = 0;
        while i < cavity.len() {
            let t = cavity[i];
            i += 1;
            let tri = self.t[t as usize];
            for k in 0..3 {
                let nb = tri.n[k];
                let m = self.mark[nb as usize];
                if m == inside {
                    continue;
                }
                if m != outside && self.conflict(nb, p) {
                    self.mark[nb as usize] = inside;
                    cavity.push(nb);
                    continue;
                }
                self.mark[nb as usize] = outside;
                let slot = (0..3).find(|&j| self.t[nb as usize].n[j] == t).unwrap_or(0);
                boundary.push((tri.v[(k + 1) % 3], tri.v[(k + 2) % 3], nb, slot));
            }
        }
        for &t in &cavity {
            self.alive[t as usize] = false;
            self.free.push(t);
        }
        let mut fresh = Vec::with_capacity(boundary.len());
        for (a, b, nb, slot) in boundary {
            // (a, b, p) with the ghost moved to index 2; the slot opposite p faces `nb`.
            let (v, outer) = if a == GHOST {
                ([b, vi, GHOST], 1)
            } else if b == GHOST {
                ([vi, a, GHOST], 0)
            } else {
                ([a, b, vi], 2)
            };
            let mut n = [NONE; 3];
            n[outer] = nb;
            let t = self.add(Tri { v, n });
            self.t[nb as usize].n[slot] = t;
            fresh.push(t);
            if v[2] != GHOST {
                self.last = t;
            }
        }
        self.link(&fresh);
    }
}

/// Exact duplicates of earlier points: `Some(first index)` for each point repeated.
fn first_of(points: &[[i64; 2]]) -> Vec<u32> {
    let mut idx: Vec<u32> = (0..points.len() as u32).collect();
    idx.sort_by_key(|&i| (points[i as usize], i));
    let mut first = (0..points.len() as u32).collect::<Vec<_>>();
    for w in 1..idx.len() {
        let (a, b) = (idx[w - 1], idx[w]);
        if points[a as usize] == points[b as usize] {
            first[b as usize] = first[a as usize];
        }
    }
    first
}

/// The Delaunay triangles of `points` (indices into it; duplicates merged into their first
/// occurrence), canonical order. Fewer than three non-collinear points give none.
pub fn triangulate(points: &[[i32; 2]]) -> Vec<[u32; 3]> {
    let p: Vec<[i64; 2]> = points.iter().map(|q| [i64::from(q[0]), i64::from(q[1])]).collect();
    let first = first_of(&p);
    let uniq: Vec<u32> = (0..p.len() as u32).filter(|&i| first[i as usize] == i).collect();
    if uniq.len() < 3 {
        return vec![];
    }
    let (a, b) = (uniq[0], uniq[1]);
    let Some(&c) = uniq.iter().skip(2).find(|&&c| orient(p[a as usize], p[b as usize], p[c as usize]) != 0) else { return vec![] };
    let (b, c) = if orient(p[a as usize], p[b as usize], p[c as usize]) > 0 { (b, c) } else { (c, b) };
    let mut m = Mesh { p: &p, t: vec![], alive: vec![], free: vec![], mark: vec![], stamp: 0, last: 0 };
    let t0 = m.add(Tri { v: [a, b, c], n: [NONE; 3] });
    let g: Vec<u32> = [(b, a), (c, b), (a, c)].iter().map(|&(x, y)| m.add(Tri { v: [x, y, GHOST], n: [NONE, NONE, t0] })).collect();
    // Edge (b, c) is opposite a: its ghost is g[1]; (c, a) opposite b: g[2]; (a, b) opposite c: g[0].
    m.t[t0 as usize].n = [g[1], g[2], g[0]];
    m.link(&g);
    m.last = t0;
    // The rest in a serpentine row order (short walks), each row band about one spacing tall.
    let mut rest: Vec<u32> = uniq.iter().copied().filter(|&i| i != a && i != b && i != c).collect();
    let (mut lo, mut hi) = ([i64::MAX; 2], [i64::MIN; 2]);
    for &i in &uniq {
        for k in 0..2 {
            lo[k] = lo[k].min(p[i as usize][k]);
            hi[k] = hi[k].max(p[i as usize][k]);
        }
    }
    let area = ((hi[0] - lo[0] + 1) * (hi[1] - lo[1] + 1)) as f64;
    let band = ((area / uniq.len() as f64).sqrt().ceil() as i64).max(1);
    rest.sort_by_key(|&i| {
        let q = p[i as usize];
        let row = (q[1] - lo[1]) / band;
        let x = if row % 2 == 0 { q[0] } else { -q[0] };
        (row, x, i)
    });
    for i in rest {
        m.insert(i);
    }
    let mut out: Vec<[u32; 3]> = (0..m.t.len())
        .filter(|&t| m.alive[t] && m.t[t].v[2] != GHOST)
        .map(|t| {
            let v = m.t[t].v;
            let r = (0..3).min_by_key(|&k| v[k]).unwrap_or(0);
            [v[r], v[(r + 1) % 3], v[(r + 2) % 3]]
        })
        .collect();
    out.sort_unstable();
    out
}

/// Each point's Delaunay neighbours (ascending), as offsets (`n + 1`) and a flat list.
pub fn neighbours(n: usize, tris: &[[u32; 3]]) -> (Vec<u32>, Vec<u32>) {
    let mut pairs: Vec<(u32, u32)> = Vec::with_capacity(tris.len() * 6);
    for t in tris {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            pairs.push((a, b));
            pairs.push((b, a));
        }
    }
    pairs.sort_unstable();
    pairs.dedup();
    let mut off = vec![0u32; n + 1];
    for &(a, _) in &pairs {
        if let Some(o) = off.get_mut(a as usize + 1) {
            *o += 1;
        }
    }
    for i in 0..n {
        off[i + 1] += off[i];
    }
    (off, pairs.into_iter().map(|(_, b)| b).collect())
}

#[cfg(test)]
#[path = "delaunay_tests.rs"]
mod tests;

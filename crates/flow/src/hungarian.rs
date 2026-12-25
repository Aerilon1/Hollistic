//! The **assignment** of segment matching (FLOW §4.1 item 2): from the candidate
//! pairs ([`crate::matching::candidates`]), each segment of A gets at most one segment of B and
//! vice versa, at the least total cost, where leaving a segment of A unmatched costs the gate.
//!
//! The candidate graph splits into connected components (union-find); each is solved on its own.
//! A component of at most [`EXACT_MAX`] segments a side is solved **exactly**: Kuhn–Munkres as
//! successive shortest augmenting paths (Dijkstra with potentials) on the sparse candidate edges,
//! each row with a private "unmatched" column at the gate's cost, in integer costs (1e-6 units:
//! exact and deterministic). The work is bounded by the edges, not `n³`: a component of `n` rows
//! and `E` candidate edges costs `O(n · E log E)` at worst. A larger component falls back to
//! **greedy** by cost (a log line names its size). Ties: rows and columns in id order, the heap
//! ordered by (distance, column), greedy by (cost, A id, B id), so the result never depends on
//! thread or hash order.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use crate::matching::Pair;

/// The largest component side solved exactly.
pub const EXACT_MAX: usize = 512;

/// Cost units per 1.0 of cost.
const SCALE: f64 = 1e6;

/// The assignment's result.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Assignment {
    /// The matched pairs, sorted by A's id.
    pub pairs: Vec<Pair>,
    /// The `(rows, columns)` of every component solved greedily (larger than [`EXACT_MAX`]).
    pub greedy: Vec<(usize, usize)>,
}

fn find(p: &mut [usize], mut x: usize) -> usize {
    while p[x] != x {
        p[x] = p[p[x]];
        x = p[x];
    }
    x
}

fn units(c: f32) -> i64 {
    let v = (f64::from(c) * SCALE).round();
    if v.is_finite() { v.clamp(0.0, 1e15) as i64 } else { 1_000_000_000_000_000 }
}

/// The optimal assignment of `pairs` (see the module docs). Pairs over `gate` (or with a
/// non-finite cost) are dropped; a pair listed twice keeps its lower cost.
pub fn assign(pairs: &[Pair], gate: f32) -> Assignment {
    let mut pairs: Vec<Pair> = pairs.iter().copied().filter(|p| p.cost.is_finite() && p.cost <= gate).collect();
    pairs.sort_by(|p, q| p.a.cmp(&q.a).then(p.b.cmp(&q.b)).then(p.cost.total_cmp(&q.cost)));
    pairs.dedup_by(|q, p| p.a == q.a && p.b == q.b);
    if pairs.is_empty() {
        return Assignment::default();
    }
    // Nodes: A ids then B ids, densely numbered in id order.
    let mut ra: Vec<u32> = pairs.iter().map(|p| p.a).collect();
    ra.dedup();
    let mut cb: Vec<u32> = pairs.iter().map(|p| p.b).collect();
    cb.sort_unstable();
    cb.dedup();
    let row = |a: u32| ra.binary_search(&a).unwrap_or(0);
    let col = |b: u32| cb.binary_search(&b).unwrap_or(0);
    let mut parent: Vec<usize> = (0..ra.len() + cb.len()).collect();
    for p in &pairs {
        let (x, y) = (find(&mut parent, row(p.a)), find(&mut parent, ra.len() + col(p.b)));
        if x != y {
            parent[x.max(y)] = x.min(y);
        }
    }
    // Components in order of their first row.
    let mut comp_of = vec![usize::MAX; ra.len() + cb.len()];
    let mut comps: Vec<Vec<Pair>> = vec![];
    for p in &pairs {
        let r = find(&mut parent, row(p.a));
        if comp_of[r] == usize::MAX {
            comp_of[r] = comps.len();
            comps.push(vec![]);
        }
        comps[comp_of[r]].push(*p);
    }
    let mut out = Assignment::default();
    for c in comps {
        let mut rows: Vec<u32> = c.iter().map(|p| p.a).collect();
        rows.dedup();
        let mut cols: Vec<u32> = c.iter().map(|p| p.b).collect();
        cols.sort_unstable();
        cols.dedup();
        if rows.len() > EXACT_MAX || cols.len() > EXACT_MAX {
            log::info!("flow: segment matching: a component of {} × {} segments, matched greedily", rows.len(), cols.len());
            out.greedy.push((rows.len(), cols.len()));
            out.pairs.extend(greedy(&c));
        } else {
            out.pairs.extend(exact(&c, &rows, &cols, gate));
        }
    }
    out.pairs.sort_by_key(|p| p.a);
    out
}

/// Greedy by (cost, A id, B id).
fn greedy(pairs: &[Pair]) -> Vec<Pair> {
    let mut v = pairs.to_vec();
    v.sort_by(|p, q| p.cost.total_cmp(&q.cost).then(p.a.cmp(&q.a)).then(p.b.cmp(&q.b)));
    let (mut used_a, mut used_b) = (std::collections::BTreeSet::new(), std::collections::BTreeSet::new());
    let mut out = vec![];
    for p in v {
        if !used_a.contains(&p.a) && !used_b.contains(&p.b) {
            used_a.insert(p.a);
            used_b.insert(p.b);
            out.push(p);
        }
    }
    out
}

/// One component, exactly: rows `rows` (sorted A ids), columns `cols` (sorted B ids) plus one
/// private "unmatched" column per row at `gate`.
fn exact(pairs: &[Pair], rows: &[u32], cols: &[u32], gate: f32) -> Vec<Pair> {
    let (n, m) = (rows.len(), cols.len());
    let mut adj: Vec<Vec<(usize, i64, f32)>> = vec![vec![]; n];
    for p in pairs {
        if let (Ok(r), Ok(c)) = (rows.binary_search(&p.a), cols.binary_search(&p.b)) {
            adj[r].push((c, units(p.cost), p.cost));
        }
    }
    let g = units(gate);
    for (r, e) in adj.iter_mut().enumerate() {
        e.push((m + r, g, gate));
    }
    let res = solve(&adj.iter().map(|e| e.iter().map(|(c, u, _)| (*c, *u)).collect()).collect::<Vec<_>>(), m + n);
    let mut out = vec![];
    for (r, c) in res.iter().enumerate() {
        let Some(c) = *c else { continue };
        if c < m
            && let Some((_, _, cost)) = adj[r].iter().find(|e| e.0 == c)
        {
            out.push(Pair { a: rows[r], b: cols[c], cost: *cost });
        }
    }
    out
}

/// Min-cost assignment of every row of the sparse matrix `adj` (row → `(column, cost ≥ 0)`) to a
/// distinct column among `ncols`, by successive shortest paths with potentials. A row without a
/// reachable free column stays `None` (never the case with a private column per row).
pub fn solve(adj: &[Vec<(usize, i64)>], ncols: usize) -> Vec<Option<usize>> {
    let n = adj.len();
    let mut pu = vec![0i64; n];
    let mut pv = vec![0i64; ncols];
    let mut row_of: Vec<Option<usize>> = vec![None; ncols];
    let mut col_of: Vec<Option<usize>> = vec![None; n];
    let mut dist = vec![i64::MAX; ncols];
    let mut prev = vec![usize::MAX; ncols];
    let mut done = vec![false; ncols];
    for r in 0..n {
        let mut touched: Vec<usize> = vec![];
        let mut rows_seen: Vec<(usize, i64)> = vec![(r, 0)];
        let mut heap: BinaryHeap<Reverse<(i64, usize)>> = BinaryHeap::new();
        let relax = |u: usize,
                     du: i64,
                     dist: &mut [i64],
                     prev: &mut [usize],
                     heap: &mut BinaryHeap<Reverse<(i64, usize)>>,
                     touched: &mut Vec<usize>,
                     pu: &[i64],
                     pv: &[i64],
                     done: &[bool]| {
            for &(j, c) in &adj[u] {
                if j >= ncols || done[j] {
                    continue;
                }
                let nd = du.saturating_add(c - pu[u] - pv[j]);
                if nd < dist[j] {
                    if dist[j] == i64::MAX {
                        touched.push(j);
                    }
                    dist[j] = nd;
                    prev[j] = u;
                    heap.push(Reverse((nd, j)));
                }
            }
        };
        relax(r, 0, &mut dist, &mut prev, &mut heap, &mut touched, &pu, &pv, &done);
        let mut target = None;
        let mut finals: Vec<usize> = vec![];
        while let Some(Reverse((d, j))) = heap.pop() {
            if done[j] || d != dist[j] {
                continue;
            }
            done[j] = true;
            finals.push(j);
            match row_of[j] {
                None => {
                    target = Some((j, d));
                    break;
                }
                Some(u) => {
                    rows_seen.push((u, d));
                    relax(u, d, &mut dist, &mut prev, &mut heap, &mut touched, &pu, &pv, &done);
                }
            }
        }
        if let Some((t, dmin)) = target {
            for &j in &finals {
                pv[j] += dist[j] - dmin;
            }
            for &(u, du) in &rows_seen {
                pu[u] += dmin - du;
            }
            let mut j = t;
            loop {
                let u = prev[j];
                let Some(slot) = col_of.get_mut(u) else { break };
                let before = *slot;
                *slot = Some(j);
                row_of[j] = Some(u);
                match before {
                    Some(b) if u != r => j = b,
                    _ => break,
                }
            }
        }
        for j in touched {
            dist[j] = i64::MAX;
            prev[j] = usize::MAX;
            done[j] = false;
        }
    }
    col_of
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
    }

    /// The least total cost (matched costs + `gate` per unmatched row) by trying everything.
    fn brute(cost: &[Vec<Option<f32>>], gate: f32) -> f64 {
        fn go(r: usize, cost: &[Vec<Option<f32>>], gate: f32, used: &mut Vec<bool>) -> f64 {
            if r == cost.len() {
                return 0.0;
            }
            let mut best = f64::from(gate) + go(r + 1, cost, gate, used);
            for (c, v) in cost[r].iter().enumerate() {
                if let Some(v) = v
                    && !used[c]
                {
                    used[c] = true;
                    best = best.min(f64::from(*v) + go(r + 1, cost, gate, used));
                    used[c] = false;
                }
            }
            best
        }
        go(0, cost, gate, &mut vec![false; cost.first().map_or(0, Vec::len)])
    }

    fn total(a: &Assignment, rows: usize, gate: f32) -> f64 {
        a.pairs.iter().map(|p| f64::from(p.cost)).sum::<f64>() + f64::from(gate) * (rows - a.pairs.len()) as f64
    }

    #[test]
    fn hungarian_is_optimal() {
        let mut rng = Rng(0x1260_5eed);
        for case in 0..400 {
            let (n, m) = (1 + (rng.next() % 8) as usize, 1 + (rng.next() % 8) as usize);
            let gate = 3.0f32;
            let cost: Vec<Vec<Option<f32>>> = (0..n)
                .map(|_| {
                    (0..m)
                        .map(|_| {
                            let v = (rng.next() % 4000) as f32 / 1000.0;
                            (v <= gate).then_some(v)
                        })
                        .collect()
                })
                .collect();
            let pairs: Vec<Pair> = cost
                .iter()
                .enumerate()
                .flat_map(|(r, row)| row.iter().enumerate().filter_map(move |(c, v)| v.map(|v| Pair { a: r as u32, b: c as u32, cost: v })))
                .collect();
            let a = assign(&pairs, gate);
            let want = brute(&cost, gate);
            assert!((total(&a, n, gate) - want).abs() < 1e-3, "case {case}: {} vs {want} ({cost:?})", total(&a, n, gate));
            // A valid matching: each side at most once.
            let mut ab: Vec<u32> = a.pairs.iter().map(|p| p.b).collect();
            ab.sort_unstable();
            ab.dedup();
            assert_eq!(ab.len(), a.pairs.len());
            assert!(a.greedy.is_empty());
        }
    }

    #[test]
    fn rectangular_and_gated() {
        // Two segments of A, four of B: A0 fits B2 best, A1 B3; B0, B1 left over.
        let p = |a: u32, b: u32, cost: f32| Pair { a, b, cost };
        let pairs = [p(0, 0, 1.5), p(0, 2, 0.2), p(1, 2, 0.3), p(1, 3, 0.4), p(1, 1, 2.9)];
        let a = assign(&pairs, 3.0);
        assert_eq!(a.pairs.iter().map(|p| (p.a, p.b)).collect::<Vec<_>>(), [(0, 2), (1, 3)]);
        // Over the gate: unmatched.
        let a = assign(&[p(0, 0, 3.5), p(1, 1, 0.5)], 3.0);
        assert_eq!(a.pairs.iter().map(|p| (p.a, p.b)).collect::<Vec<_>>(), [(1, 1)]);
        // Two rows wanting one column: the cheaper total wins, the other stays unmatched rather
        // than taking a pair costing more than the gate saves.
        let a = assign(&[p(0, 0, 1.0), p(1, 0, 0.5)], 3.0);
        assert_eq!(a.pairs.iter().map(|p| (p.a, p.b)).collect::<Vec<_>>(), [(1, 0)]);
        assert!(assign(&[], 3.0).pairs.is_empty());
        // Non-finite costs are dropped, duplicates keep their lower cost.
        let a = assign(&[p(0, 0, f32::NAN), p(0, 1, 0.9), p(0, 1, 0.4)], 3.0);
        assert_eq!(a.pairs, [p(0, 1, 0.4)]);
    }

    #[test]
    fn the_greedy_fallback_triggers_above_512() {
        // One component of 513 rows: a chain a_i — b_i, a_i — b_{i+1}.
        let n = EXACT_MAX as u32 + 1;
        let mut pairs = vec![];
        for i in 0..n {
            pairs.push(Pair { a: i, b: i, cost: 1.0 });
            pairs.push(Pair { a: i, b: i + 1, cost: 0.5 });
        }
        let a = assign(&pairs, 3.0);
        assert_eq!(a.greedy, [(n as usize, n as usize + 1)]);
        assert_eq!(a.pairs.len(), n as usize);
        // At the limit it is exact.
        let small: Vec<Pair> = pairs.iter().copied().filter(|p| p.a < EXACT_MAX as u32 && p.b < EXACT_MAX as u32).collect();
        assert!(assign(&small, 3.0).greedy.is_empty());
    }

    /// Ties go the same way every time (ids order), independent of the input order.
    #[test]
    fn ties_are_deterministic() {
        let p = |a: u32, b: u32| Pair { a, b, cost: 1.0 };
        let one = assign(&[p(0, 0), p(0, 1), p(1, 0), p(1, 1)], 3.0);
        let two = assign(&[p(1, 1), p(1, 0), p(0, 1), p(0, 0)], 3.0);
        assert_eq!(one, two);
    }
}

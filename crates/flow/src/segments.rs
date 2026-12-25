//! **segments** (FLOW §4.1 item 2, first half): the flat-colour regions a cel's
//! lines enclose, the building blocks of segment matching, the line-aware solve, the
//! warp detector and Warp Fix's click-select.
//!
//! Connected components (4-connected, union-find on row runs, labels in scan order: deterministic) of equal
//! palette index ([`crate::quantize`]) with the line map's pixels ([`crate::lines`]) as barriers.
//! Line pixels get the label [`LINE`], not a segment's. A component under [`CelOpts::min_area`]
//! pixels merges into the neighbouring segment of the closest colour (ties: the lower label); one
//! with no neighbouring segment becomes [`LINE`] when it touches a line (a speck enclosed by
//! lines), and stays when it doesn't (a tiny frame of one colour).
//!
//! [`cel`] is the whole chain for one frame: line map, quantisation, segments.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use effectcraft_raster::Image;

use crate::lines::{LINE_MAP_VERSION, LineMap, LineOpts, line_map};
use crate::quantize::{QuantOpts, Quantized, de2, quantize};

/// The label of a line pixel.
pub const LINE: u32 = u32::MAX;

/// Everything a frame's line map and segments depend on.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CelOpts {
    pub lines: LineOpts,
    pub quant: QuantOpts,
    /// Smaller components merge into a neighbour.
    pub min_area: u32,
}

impl Default for CelOpts {
    fn default() -> Self {
        CelOpts { lines: LineOpts::default(), quant: QuantOpts::default(), min_area: 16 }
    }
}

impl CelOpts {
    /// Every setting and [`LINE_MAP_VERSION`] as `(name, bits)`, in order (cache keys).
    pub fn fields(&self) -> Vec<(String, u64)> {
        let mut v: Vec<(String, u64)> = vec![("version".into(), u64::from(LINE_MAP_VERSION))];
        v.extend(self.lines.fields().iter().map(|(n, b)| (format!("lines.{n}"), *b)));
        v.extend(self.quant.fields().iter().map(|(n, b)| (format!("quant.{n}"), *b)));
        v.push(("minArea".into(), u64::from(self.min_area)));
        v
    }

    /// FNV-1a 64 of [`fields`](Self::fields) (stable across builds).
    pub fn hash(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mut eat = |b: u8| {
            h ^= b as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        };
        for (name, bits) in self.fields() {
            name.bytes().for_each(&mut eat);
            eat(0);
            bits.to_le_bytes().into_iter().for_each(&mut eat);
        }
        h
    }
}

/// One segment.
#[derive(Clone, Debug, PartialEq)]
pub struct Segment {
    /// Its label (index in [`Segments::segments`]).
    pub id: u32,
    pub area: u32,
    /// `[x0, y0, x1, y1]`, `x1` / `y1` exclusive.
    pub bbox: [u32; 4],
    /// Mean pixel centre.
    pub centroid: [f64; 2],
    /// Mean Lab of its pixels' palette colours.
    pub mean_lab: [f32; 3],
    /// Normalised second central moments `[η20, η11, η02]` (μ / area²: scale-invariant).
    pub moments: [f64; 3],
    /// Pixel edges shared with another label (a segment or a line; the frame edge not counted).
    pub border_len: u32,
    /// The share of [`border_len`](Self::border_len) that touches line pixels (0..1).
    pub line_contact: f32,
}

/// A frame's segments.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Segments {
    pub w: usize,
    pub h: usize,
    /// Each pixel's segment id, or [`LINE`].
    pub labels: Vec<u32>,
    pub segments: Vec<Segment>,
}

impl Segments {
    /// Bytes kept (cache budgets).
    pub fn bytes(&self) -> usize {
        self.labels.len() * 4 + self.segments.len() * std::mem::size_of::<Segment>()
    }
}

/// A frame's line map, palette and segments.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Cel {
    pub lines: LineMap,
    pub quant: Quantized,
    pub segments: Segments,
}

impl Cel {
    /// Bytes kept (cache budgets).
    pub fn bytes(&self) -> usize {
        self.lines.bytes() + self.quant.index.len() + self.segments.bytes()
    }
}

/// The line map, quantisation and segments of `img`.
pub fn cel(img: &Image, opts: &CelOpts) -> Cel {
    let (lines, quant) = rayon::join(|| line_map(img, &opts.lines), || quantize(img, &opts.quant));
    let segments = segments(&quant, &lines, opts.min_area);
    Cel { lines, quant, segments }
}

fn find(p: &mut [u32], mut x: u32) -> u32 {
    while p[x as usize] != x {
        let up = p[p[x as usize] as usize];
        p[x as usize] = up;
        x = up;
    }
    x
}

/// Joins the sets of `a` and `b` under the lower root (so a root is its set's first member).
fn union(p: &mut [u32], a: u32, b: u32) {
    let (ra, rb) = (find(p, a), find(p, b));
    if ra != rb {
        p[ra.max(rb) as usize] = ra.min(rb);
    }
}

/// A run of one palette index on one row (no line pixel in it): `x0..x1`.
#[derive(Clone, Copy, Debug)]
struct Run {
    x0: u32,
    x1: u32,
    idx: u8,
}

/// The segments of a quantised frame with `lines` as barriers (sizes must agree, else every pixel
/// is [`LINE`]). Components are found on runs (a cel's rows are long runs of one colour), joined
/// with the previous row's overlapping runs of the same index.
pub fn segments(q: &Quantized, lines: &LineMap, min_area: u32) -> Segments {
    let (w, h) = (q.w, q.h);
    let n = w * h;
    if q.index.len() != n || lines.binary.len() != n || (lines.w, lines.h) != (w, h) || n == 0 || u32::try_from(n).is_err() {
        return Segments { w, h, labels: vec![LINE; n], segments: vec![] };
    }
    let line = &lines.binary;
    let idx = &q.index;
    // 1. Runs, row by row.
    let rows: Vec<Vec<Run>> = (0..h)
        .into_par_iter()
        .map(|y| {
            let (l, k) = (&line[y * w..(y + 1) * w], &idx[y * w..(y + 1) * w]);
            let mut v = vec![];
            let mut x = 0;
            while x < w {
                if l[x] {
                    x += 1;
                    continue;
                }
                let x0 = x;
                while x < w && !l[x] && k[x] == k[x0] {
                    x += 1;
                }
                v.push(Run { x0: x0 as u32, x1: x as u32, idx: k[x0] });
            }
            v
        })
        .collect();
    let mut start = Vec::with_capacity(h + 1);
    start.push(0usize);
    for r in &rows {
        start.push(start.last().copied().unwrap_or(0) + r.len());
    }
    let runs: Vec<Run> = rows.into_iter().flatten().collect();
    let nr = runs.len();
    // 2. Runs of one index that overlap on consecutive rows are one component.
    let mut parent: Vec<u32> = (0..nr as u32).collect();
    for y in 1..h {
        let (mut i, mut j) = (start[y - 1], start[y]);
        while i < start[y] && j < start[y + 1] {
            let (a, b) = (runs[i], runs[j]);
            if a.x0 < b.x1 && b.x0 < a.x1 && a.idx == b.idx {
                union(&mut parent, i as u32, j as u32);
            }
            if a.x1 <= b.x1 {
                i += 1;
            } else {
                j += 1;
            }
        }
    }
    let root: Vec<u32> = (0..nr as u32).map(|r| find(&mut parent, r)).collect();
    let mut area = vec![0u32; nr];
    for (r, run) in root.iter().zip(&runs) {
        area[*r as usize] += run.x1 - run.x0;
    }
    let lab_of = |r: usize| runs.get(r).and_then(|run| q.lab.get(run.idx as usize)).copied().unwrap_or([0.0; 3]);
    // 3. Small components merge into the neighbour of the closest colour.
    let mut small: Vec<u32> = (0..nr as u32).filter(|r| root[*r as usize] == *r && area[*r as usize] < min_area).collect();
    let mut dead = vec![false; nr];
    if !small.is_empty() {
        // Each pixel's component (LINE on lines).
        let mut comp = vec![LINE; n];
        comp.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
            for k in start[y]..start[y + 1] {
                row[runs[k].x0 as usize..runs[k].x1 as usize].fill(root[k]);
            }
        });
        let is_small = |c: u32| c != LINE && area[c as usize] < min_area;
        // Neighbouring component pairs that involve a small one, and the components by a line.
        let found: Vec<(Vec<(u32, u32)>, Vec<u32>)> = (0..h)
            .into_par_iter()
            .map(|y| {
                let (mut pairs, mut by_line) = (vec![], vec![]);
                for x in 0..w {
                    let i = y * w + x;
                    for j in [(x + 1 < w).then(|| i + 1), (y + 1 < h).then(|| i + w)].into_iter().flatten() {
                        let (a, b) = (comp[i], comp[j]);
                        if a == b {
                            continue;
                        }
                        if a == LINE || b == LINE {
                            by_line.push(a.min(b));
                        } else if is_small(a) || is_small(b) {
                            pairs.push((a, b));
                            pairs.push((b, a));
                        }
                    }
                }
                (pairs, by_line)
            })
            .collect();
        let mut pairs: Vec<(u32, u32)> = found.iter().flat_map(|f| f.0.iter().copied()).collect();
        pairs.sort_unstable();
        pairs.dedup();
        let mut by_line = vec![false; nr];
        for c in found.iter().flat_map(|f| f.1.iter()) {
            by_line[*c as usize] = true;
        }
        small.sort_by_key(|r| (area[*r as usize], *r));
        let mut up: Vec<u32> = (0..nr as u32).collect();
        // The specks merged into a speck so far: their neighbours are the
        // group's too (a speck → speck chain still reaches the region its first member touches).
        let mut members: std::collections::HashMap<u32, Vec<u32>> = std::collections::HashMap::new();
        for s in small {
            if find(&mut up, s) != s || area[s as usize] >= min_area {
                continue;
            }
            let colour = lab_of(s as usize);
            let group: Vec<u32> = std::iter::once(s).chain(members.get(&s).into_iter().flatten().copied()).collect();
            let mut best: Option<(f32, u32)> = None;
            for &c in &group {
                let lo = pairs.partition_point(|p| p.0 < c);
                for &(_, nb) in pairs[lo..].iter().take_while(|p| p.0 == c) {
                    let t = find(&mut up, nb);
                    if t == s || dead[t as usize] {
                        continue;
                    }
                    let d = de2(colour, lab_of(t as usize));
                    if best.is_none_or(|(bd, bt)| d < bd || (d == bd && t < bt)) {
                        best = Some((d, t));
                    }
                }
            }
            match best {
                // Later merges into `s` follow it to `t` through `find`.
                Some((_, t)) => {
                    up[s as usize] = t;
                    area[t as usize] += area[s as usize];
                    let mut moved = members.remove(&s).unwrap_or_default();
                    moved.push(s);
                    members.entry(t).or_default().extend(moved);
                }
                // Enclosed by lines: a speck of the line. Alone in the frame: kept.
                None => dead[s as usize] = group.iter().any(|c| by_line[*c as usize]),
            }
        }
        for r in 0..nr {
            parent[r] = find(&mut up, root[r]);
        }
    } else {
        parent.copy_from_slice(&root);
    }
    // 4. Ids in scan order; each run's label.
    let mut id_of = vec![LINE; nr];
    let mut next = 0u32;
    let run_label: Vec<u32> = (0..nr)
        .map(|r| {
            let c = parent[r] as usize;
            if dead[c] {
                return LINE;
            }
            if id_of[c] == LINE {
                id_of[c] = next;
                next += 1;
            }
            id_of[c]
        })
        .collect();
    let mut labels = vec![LINE; n];
    labels.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for k in start[y]..start[y + 1] {
            row[runs[k].x0 as usize..runs[k].x1 as usize].fill(run_label[k]);
        }
    });
    let segments = stats(&labels, (w, h), next as usize, (&runs, &start, &run_label), q);
    Segments { w, h, labels, segments }
}

/// Each segment's statistics: areas, boxes, moments and colours from the runs (closed-form sums,
/// in run order), borders from the label map (integer counts): deterministic.
fn stats(labels: &[u32], (w, h): (usize, usize), count: usize, (runs, start, run_label): (&[Run], &[usize], &[u32]), q: &Quantized) -> Vec<Segment> {
    struct Acc {
        area: u64,
        bbox: [u32; 4],
        s: [f64; 5],
        lab: [f64; 3],
        border: u32,
        line: u32,
    }
    let mut acc: Vec<Acc> = (0..count).map(|_| Acc { area: 0, bbox: [u32::MAX, u32::MAX, 0, 0], s: [0.0; 5], lab: [0.0; 3], border: 0, line: 0 }).collect();
    // Σ_{x=0}^{m-1} x and x².
    let s1 = |m: f64| m * (m - 1.0) / 2.0;
    let s2 = |m: f64| (m - 1.0) * m * (2.0 * m - 1.0) / 6.0;
    for y in 0..h {
        let fy = y as f64 + 0.5;
        for k in start[y]..start[y + 1] {
            let (run, l) = (runs[k], run_label[k]);
            let Some(a) = acc.get_mut(l as usize) else { continue };
            let (x0, x1) = (f64::from(run.x0), f64::from(run.x1));
            let m = x1 - x0;
            // Pixel centres x + 0.5 for x in x0..x1.
            let sx = s1(x1) - s1(x0) + 0.5 * m;
            let sxx = (s2(x1) - s2(x0)) + (s1(x1) - s1(x0)) + 0.25 * m;
            a.area += u64::from(run.x1 - run.x0);
            a.bbox = [a.bbox[0].min(run.x0), a.bbox[1].min(y as u32), a.bbox[2].max(run.x1), a.bbox[3].max(y as u32 + 1)];
            a.s[0] += sx;
            a.s[1] += m * fy;
            a.s[2] += sxx;
            a.s[3] += sx * fy;
            a.s[4] += m * fy * fy;
            let c = q.lab.get(run.idx as usize).copied().unwrap_or([0.0; 3]);
            for (t, v) in a.lab.iter_mut().zip(c) {
                *t += m * f64::from(v);
            }
        }
    }
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let l = labels[i];
            for j in [(x + 1 < w).then(|| i + 1), (y + 1 < h).then(|| i + w)].into_iter().flatten() {
                let o = labels[j];
                if o == l {
                    continue;
                }
                for (a, b) in [(l, o), (o, l)] {
                    if let Some(s) = acc.get_mut(a as usize) {
                        s.border += 1;
                        if b == LINE {
                            s.line += 1;
                        }
                    }
                }
            }
        }
    }
    acc.into_iter()
        .enumerate()
        .map(|(id, a)| {
            let n = a.area.max(1) as f64;
            let (cx, cy) = (a.s[0] / n, a.s[1] / n);
            let (m20, m11, m02) = (a.s[2] / n - cx * cx, a.s[3] / n - cx * cy, a.s[4] / n - cy * cy);
            Segment {
                id: id as u32,
                area: a.area.min(u64::from(u32::MAX)) as u32,
                bbox: a.bbox,
                centroid: [cx, cy],
                mean_lab: a.lab.map(|v| (v / n) as f32),
                // η = μ_pq / μ00² with μ_pq = n · (mean of products − product of means).
                moments: [m20 / n, m11 / n, m02 / n],
                border_len: a.border,
                line_contact: if a.border == 0 { 0.0 } else { a.line as f32 / a.border as f32 },
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lines::tests::{INK, SHAPES, cel_ss, shape_dist};

    const BG: [f32; 3] = [0.92, 0.9, 0.85];

    /// The cel without antialiasing (1 sample per pixel): every pixel is exactly a fill, the
    /// background or ink, so the expected areas are counts.
    fn hard_cel(w: u32, h: u32, width: f64) -> (Image, Vec<usize>, usize) {
        let (img, cov) = cel_ss(w, h, width, 1, &|_, _| BG);
        let mut areas = vec![0usize; SHAPES.len() + 1];
        let mut ink = 0;
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) as usize;
                if cov[i] > 0.0 {
                    ink += 1;
                    continue;
                }
                let (px, py) = (x as f64 + 0.5, y as f64 + 0.5);
                let k = SHAPES.iter().position(|s| shape_dist(s, px, py, w as f64, h as f64) < 0.0).unwrap_or(SHAPES.len());
                areas[k] += 1;
            }
        }
        (img, areas, ink)
    }

    #[test]
    fn five_regions_and_the_background_with_exact_areas() {
        let (img, want, ink) = hard_cel(320, 240, 3.0);
        let c = cel(&img, &CelOpts::default());
        assert_eq!(c.lines.count(), ink, "the line map is the ink");
        assert_eq!(c.segments.segments.len(), 6, "{:?}", c.segments.segments.iter().map(|s| s.area).collect::<Vec<_>>());
        let mut got: Vec<usize> = c.segments.segments.iter().map(|s| s.area as usize).collect();
        let mut want = want;
        got.sort_unstable();
        want.sort_unstable();
        assert_eq!(got, want);
        // The background touches the frame edge, the fills are enclosed by ink.
        let bg = &c.segments.segments[0];
        assert_eq!(bg.bbox, [0, 0, 320, 240]);
        for s in &c.segments.segments[1..] {
            assert!((s.line_contact - 1.0).abs() < 1e-6, "segment {} line contact {}", s.id, s.line_contact);
            assert!(s.moments[0] > 0.0 && s.moments[2] > 0.0);
        }
        // A circle's normalised moments: η20 = η02 = 1 / (4π), η11 = 0.
        let circle = c.segments.segments.iter().find(|s| s.bbox[0] < 120 && s.bbox[1] < 120 && s.id != 0).unwrap();
        let e = 1.0 / (4.0 * std::f64::consts::PI);
        assert!((circle.moments[0] - e).abs() < 0.004 && (circle.moments[2] - e).abs() < 0.004 && circle.moments[1].abs() < 0.002, "{:?}", circle.moments);
    }

    #[test]
    fn a_line_splits_a_region_and_labels_are_stable() {
        let mut img = Image::filled(60, 40, [0.3, 0.5, 0.8, 1.0]);
        for y in 0..40 {
            for x in 29..31 {
                img.set(x, y, [INK[0], INK[1], INK[2], 1.0]);
            }
        }
        let c = cel(&img, &CelOpts::default());
        assert_eq!(c.segments.segments.len(), 2);
        assert_eq!(c.segments.labels[0], 0, "scan order: the left half first");
        assert_eq!(c.segments.labels[59], 1);
        assert_eq!(c.segments.segments[0].area + c.segments.segments[1].area + c.lines.count() as u32, 60 * 40);
        // Stable across runs and thread counts.
        let (img, _) = cel_ss(200, 150, 2.5, 4, &|x, _| [0.6 + 0.3 * (x / 200.0) as f32, 0.8, 0.7]);
        let run = |n: usize| rayon::ThreadPoolBuilder::new().num_threads(n).build().unwrap().install(|| cel(&img, &CelOpts::default()));
        let a = run(1);
        assert_eq!(a, run(8));
        assert_eq!(a, run(1));
    }

    #[test]
    fn specks_merge_into_the_closest_neighbour() {
        let mut img = Image::filled(40, 40, [0.2, 0.6, 0.2, 1.0]);
        for y in 0..40 {
            for x in 20..40 {
                img.set(x, y, [0.2, 0.2, 0.8, 1.0]);
            }
        }
        // A 3 × 3 speck of near-green inside the green half, one of near-blue on the border.
        for y in 10..13 {
            for x in 5..8 {
                img.set(x, y, [0.3, 0.7, 0.3, 1.0]);
            }
        }
        let c = cel(&img, &CelOpts::default());
        assert_eq!(c.segments.segments.len(), 2, "{:?}", c.segments.segments.iter().map(|s| s.area).collect::<Vec<_>>());
        assert_eq!(c.segments.segments.iter().map(|s| s.area).sum::<u32>(), 1600);
        assert!(c.segments.segments.iter().all(|s| s.area >= 16));
    }

    /// A speck that merged into another speck brings its neighbours along: the pair
    /// (6 + 9 px, enclosed by lines except where the first touches the big region) joins the big
    /// region instead of becoming line pixels.
    #[test]
    fn a_chain_of_specks_reaches_the_neighbour_of_its_first_member() {
        // 12 × 5: B (index 0) in x 0..4, speck s1 (index 1) x 4..6 rows 1..4, speck s2 (index 2)
        // x 6..9 rows 1..4; lines on rows 0 and 4 from x 4, and every column from x 9.
        let (w, h) = (12usize, 5usize);
        let mut index = vec![0u8; w * h];
        let mut binary = vec![false; w * h];
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                if x >= 9 || (x >= 4 && (y == 0 || y == 4)) {
                    binary[i] = true;
                } else if x >= 6 {
                    index[i] = 2;
                } else if x >= 4 {
                    index[i] = 1;
                }
            }
        }
        // s1's colour is nearer s2's than B's, so s1 merges into s2 first.
        let q = Quantized { w, h, index, rgb: vec![[0.0; 3]; 3], lab: vec![[90.0, 0.0, 0.0], [50.0, 0.0, 0.0], [45.0, 0.0, 0.0]], population: vec![20, 6, 9] };
        let lines = LineMap { w, h, soft: vec![0.0; w * h], binary };
        let s = segments(&q, &lines, 16);
        assert_eq!(s.segments.len(), 1, "{:?}", s.segments);
        assert_eq!(s.segments[0].area, 20 + 6 + 9);
        assert_eq!(s.labels.iter().filter(|l| **l == LINE).count(), 3 * 5 + 2 * 5, "only the drawn lines are LINE");
    }

    #[test]
    fn degenerate_inputs() {
        let o = CelOpts::default();
        for (w, h) in [(1, 1), (3, 2), (1, 7)] {
            let c = cel(&Image::filled(w, h, [0.5, 0.5, 0.5, 1.0]), &o);
            assert_eq!(c.segments.labels.len(), (w * h) as usize);
            assert_eq!(c.segments.segments.len(), 1);
        }
        let c = cel(&Image::new(0, 0), &o);
        assert!(c.segments.labels.is_empty() && c.segments.segments.is_empty());
        let q = Quantized { w: 2, h: 2, index: vec![0; 4], ..Quantized::default() };
        let s = segments(&q, &LineMap::default(), 16);
        assert_eq!(s.labels, vec![LINE; 4], "mismatched sizes");
        assert_ne!(CelOpts::default().hash(), CelOpts { min_area: 8, ..CelOpts::default() }.hash());
    }

    /// The 1080p budget (line map + segments ≤ 30 ms on the CPU). Timing only:
    /// `cargo test -p effectcraft-flow --profile gate -- --ignored cel_1080p --nocapture`.
    #[test]
    #[ignore = "bench: prints timings, run with --ignored --nocapture"]
    fn cel_1080p_timing() {
        let (img, _) = cel_ss(1920, 1080, 3.0, 2, &|x, y| [0.6 + 0.3 * (x / 1920.0) as f32, 0.8 - 0.2 * (y / 1080.0) as f32, 0.7]);
        let o = CelOpts::default();
        let _ = cel(&img, &o);
        let ms = |t: std::time::Instant| t.elapsed().as_secs_f64() * 1e3;
        let mut best = [f64::MAX; 4];
        for _ in 0..5 {
            let t = std::time::Instant::now();
            let l = line_map(&img, &o.lines);
            let tl = ms(t);
            let t = std::time::Instant::now();
            let q = quantize(&img, &o.quant);
            let tq = ms(t);
            let t = std::time::Instant::now();
            let s = segments(&q, &l, o.min_area);
            let ts = ms(t);
            let t = std::time::Instant::now();
            let c = cel(&img, &o);
            let tc = ms(t);
            assert_eq!(c.segments, s);
            best = [best[0].min(tl), best[1].min(tq), best[2].min(ts), best[3].min(tc)];
        }
        eprintln!(
            "1080p: lines {:.1} ms, quantize {:.1} ms, segments {:.1} ms, cel (lines ∥ quantize, then segments) {:.1} ms",
            best[0], best[1], best[2], best[3]
        );
    }
}

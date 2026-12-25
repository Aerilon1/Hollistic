//! **segment matching** (FLOW §4.1 item 2):
//! which flat-colour segment of drawing B ([`crate::segments`]) each segment of drawing A became,
//! so a cel that jumps further than DIS's pyramid reaches (a fist crossing the frame in two
//! drawings) still has a motion: the matched pairs become [`crate::anchors`], which seed DIS and
//! give the fusion its segment-anchored candidate. Warp Fix propagates a fix region through
//! a shot by the same pairs.
//!
//! **Candidates** ([`candidates`]): for a segment `a` of A (not a line, at least [`MIN_AREA`] px)
//! the segments `b` of B (same size floor) in the same palette bucket (ΔE76 ≤ [`BUCKET_DE`]) whose
//! centroid lies within `R` of `a`'s centroid moved by the global motion (`R` = `radius[0]` of the
//! frame diagonal with a global motion, `radius[1]` without one). Their cost, each term normalised
//! to about 0..1 before its weight:
//!
//! `w_c · ΔE / BUCKET_DE + w_a · |ln(area_b / area_a)| + w_s · shape + w_p · |c_b − H(c_a)| / R`
//!
//! with `shape = |ln(I₁ᵇ / I₁ᵃ)| + |eₐ − e_b|` on the normalised second moments (`I₁ = η₂₀ + η₀₂`,
//! the eccentricity `e = √((η₂₀ − η₀₂)² + 4η₁₁²) / I₁`: both invariant to rotation, translation and
//! scale, so a turning or growing cel keeps its shape cost). A pair over the gate is not a
//! candidate.
//!
//! **Assignment** ([`crate::hungarian::assign`]): optimal per connected component of the candidate
//! graph, every segment of A free to stay unmatched at the gate's cost.
//!
//! Recoloured regions (ΔE > [`BUCKET_DE`]), smears and effects frames don't match: by design, the
//! flow and the fail-safe handle them as before.

use effectcraft_track::solve::Homography;
use serde::{Deserialize, Serialize};

use crate::quantize::de2;
use crate::segments::{Segment, Segments};

/// Bumped by any change that moves matches or anchors (part of [`MatchOpts::fields`]).
pub const MATCH_VERSION: u32 = 2;

/// Segments smaller than this (px) are neither matched nor anchored.
pub const MIN_AREA: u32 = 64;

/// The palette bucket: candidates differ by at most this ΔE76.
pub const BUCKET_DE: f32 = 10.0;

/// A segment of A keeps at most this many candidates (its cheapest). Bounds
/// the candidate graph to `MAX_CANDIDATES · segments` edges: a frame of thousands of same-coloured
/// specks (confetti, polka dots, snow) otherwise made every speck a candidate of every other
/// within `R` (8 000 specks at 1080p: 20 M pairs, ≈ 1 GB and ≈ 5 s), and a dense 512 × 512
/// component's exact solve took ≈ 0.5 s.
pub const MAX_CANDIDATES: usize = 32;

/// Segment matching's settings (part of `FlowOpts`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MatchOpts {
    /// Match segments and seed the flow with their anchors.
    pub enabled: bool,
    /// A pair costing more is not a candidate; an unmatched segment of A costs this.
    pub gate: f32,
    /// Weights of the colour, area, shape and position terms.
    pub weights: [f32; 4],
    /// The search radius as a share of the frame diagonal: with a global motion, without one.
    pub radius: [f32; 2],
}

impl Default for MatchOpts {
    fn default() -> Self {
        MatchOpts { enabled: false, gate: 3.0, weights: [1.0, 2.0, 2.0, 1.0], radius: [0.15, 0.25] }
    }
}

impl MatchOpts {
    /// The defaults, switched on.
    pub fn on() -> MatchOpts {
        MatchOpts { enabled: true, ..MatchOpts::default() }
    }

    /// Every setting and [`MATCH_VERSION`] as `(name, bits)`, in order; **nothing when off**, so
    /// the flow's cache keys from earlier versions stay valid.
    pub fn fields(&self) -> Vec<(String, u64)> {
        if !self.enabled {
            return vec![];
        }
        let mut v: Vec<(String, u64)> = vec![("enabled".into(), 1), ("gate".into(), u64::from(self.gate.to_bits()))];
        v.extend(self.weights.iter().enumerate().map(|(i, w)| (format!("weights.{i}"), u64::from(w.to_bits()))));
        v.extend(self.radius.iter().enumerate().map(|(i, r)| (format!("radius.{i}"), u64::from(r.to_bits()))));
        v.push(("version".into(), u64::from(MATCH_VERSION)));
        v
    }
}

/// A candidate (or matched) pair: segment ids in A and B and the pair's cost.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pair {
    pub a: u32,
    pub b: u32,
    pub cost: f32,
}

/// Rotation-invariant shape of a segment: `(I₁, e)` (see the module docs).
fn shape(s: &Segment) -> (f64, f64) {
    let [n20, n11, n02] = s.moments;
    let i1 = (n20 + n02).max(1e-12);
    let e = ((n20 - n02).powi(2) + 4.0 * n11 * n11).sqrt() / i1;
    (i1, e.clamp(0.0, 1.0))
}

fn usable(s: &Segment) -> bool {
    s.area >= MIN_AREA && s.centroid.iter().all(|v| v.is_finite())
}

/// Where A's point `p` is expected in B under the global motion (none: in place).
fn moved(motion: Option<&Homography>, p: [f64; 2]) -> [f64; 2] {
    match motion.map(|m| m.apply(p)) {
        Some(q) if q[0].is_finite() && q[1].is_finite() => q,
        _ => p,
    }
}

/// The search radius (px) for frames of `w × h`.
pub fn radius(w: usize, h: usize, motion: bool, opts: &MatchOpts) -> f64 {
    let diag = (w as f64).hypot(h as f64);
    f64::from(opts.radius[usize::from(!motion)]).max(0.0) * diag
}

/// The cost of matching `a` to `b` (no gate, no radius check), with `ca` `a`'s centroid moved by
/// the global motion and `r` the search radius.
pub fn cost(a: &Segment, b: &Segment, ca: [f64; 2], r: f64, opts: &MatchOpts) -> f32 {
    let de = de2(a.mean_lab, b.mean_lab).sqrt() / BUCKET_DE;
    let area = (f64::from(b.area.max(1)) / f64::from(a.area.max(1))).ln().abs();
    let ((ia, ea), (ib, eb)) = (shape(a), shape(b));
    let sh = (ib / ia).ln().abs() + (ea - eb).abs();
    let pos = (b.centroid[0] - ca[0]).hypot(b.centroid[1] - ca[1]) / r.max(1e-9);
    let [wc, wa, ws, wp] = opts.weights;
    let c = wc * de + wa * area as f32 + ws * sh as f32 + wp * pos as f32;
    if c.is_finite() { c } else { f32::MAX }
}

/// Every candidate pair of `sa` → `sb` (see the module docs; at most [`MAX_CANDIDATES`] per
/// segment of A, its cheapest), sorted by A's id, then cost, then B's id. Frames of different sizes, or matching off, give none.
pub fn candidates(sa: &Segments, sb: &Segments, motion: Option<&Homography>, opts: &MatchOpts) -> Vec<Pair> {
    if (sa.w, sa.h) != (sb.w, sb.h) || sa.w == 0 || sa.h == 0 {
        return vec![];
    }
    let r = radius(sa.w, sa.h, motion.is_some(), opts);
    if r <= 0.0 || !opts.gate.is_finite() {
        return vec![];
    }
    // B's usable segments in a grid of `r`-sized cells by centroid.
    let cell = r.max(1.0);
    let (gw, gh) = (((sa.w as f64 / cell).ceil() as usize).max(1), ((sa.h as f64 / cell).ceil() as usize).max(1));
    let cell_of = |p: [f64; 2]| -> (isize, isize) { ((p[0] / cell).floor() as isize, (p[1] / cell).floor() as isize) };
    let mut grid: Vec<Vec<u32>> = vec![vec![]; gw * gh];
    for s in sb.segments.iter().filter(|s| usable(s)) {
        let (cx, cy) = cell_of(s.centroid);
        let (cx, cy) = (cx.clamp(0, gw as isize - 1) as usize, cy.clamp(0, gh as isize - 1) as usize);
        grid[cy * gw + cx].push(s.id);
    }
    let bucket2 = BUCKET_DE * BUCKET_DE;
    let mut out = vec![];
    for a in sa.segments.iter().filter(|s| usable(s)) {
        let ca = moved(motion, a.centroid);
        let (cx, cy) = cell_of(ca);
        let mut mine: Vec<Pair> = vec![];
        for gy in (cy - 1).max(0)..=(cy + 1).min(gh as isize - 1) {
            for gx in (cx - 1).max(0)..=(cx + 1).min(gw as isize - 1) {
                for &id in &grid[gy as usize * gw + gx as usize] {
                    let Some(b) = sb.segments.get(id as usize) else { continue };
                    if de2(a.mean_lab, b.mean_lab) > bucket2 || (b.centroid[0] - ca[0]).hypot(b.centroid[1] - ca[1]) > r {
                        continue;
                    }
                    let c = cost(a, b, ca, r, opts);
                    if c <= opts.gate {
                        mine.push(Pair { a: a.id, b: b.id, cost: c });
                    }
                }
            }
        }
        mine.sort_by(|p, q| p.cost.total_cmp(&q.cost).then(p.b.cmp(&q.b)));
        mine.truncate(MAX_CANDIDATES);
        out.extend(mine);
    }
    out
}

/// The matched pairs of `sa` → `sb`: [`candidates`], then the optimal assignment
/// ([`crate::hungarian::assign`]). Sorted by A's id.
pub fn match_segments(sa: &Segments, sb: &Segments, motion: Option<&Homography>, opts: &MatchOpts) -> Vec<Pair> {
    let c = candidates(sa, sb, motion, opts);
    crate::hungarian::assign(&c, opts.gate).pairs
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::segments::{CelOpts, cel};
    use effectcraft_raster::Image;

    /// A flat cel: background colour `bg`, then each `(shape, colour)` drawn in order with a 2 px
    /// dark outline. A shape is `(cx, cy, rx, ry, angle°)` (an ellipse).
    pub(crate) fn cel_frame(w: u32, h: u32, bg: [f32; 3], shapes: &[([f64; 5], [f32; 3])]) -> Image {
        let mut img = Image::filled(w, h, [bg[0], bg[1], bg[2], 1.0]);
        for y in 0..h {
            for x in 0..w {
                let p = [x as f64 + 0.5, y as f64 + 0.5];
                for ([cx, cy, rx, ry, ang], col) in shapes {
                    let (s, c) = ang.to_radians().sin_cos();
                    let (dx, dy) = (p[0] - cx, p[1] - cy);
                    let (u, v) = ((dx * c + dy * s) / rx, (-dx * s + dy * c) / ry);
                    let d = (u * u + v * v).sqrt();
                    let edge = 2.0 / rx.min(*ry);
                    if d <= 1.0 + edge {
                        let px = if d > 1.0 { [0.08, 0.08, 0.09] } else { *col };
                        img.set(x, y, [px[0], px[1], px[2], 1.0]);
                    }
                }
            }
        }
        img
    }

    pub(crate) fn segs(img: &Image) -> Segments {
        cel(img, &CelOpts::default()).segments
    }

    /// The segment whose pixels include `(x, y)`.
    pub(crate) fn at(s: &Segments, x: usize, y: usize) -> u32 {
        s.labels[y * s.w + x]
    }

    const RED: [f32; 3] = [0.85, 0.25, 0.2];
    const BG: [f32; 3] = [0.6, 0.75, 0.9];

    /// A cel moved by 100 px with two same-coloured decoys (another size, another shape) nearer
    /// its old place: the right segment is ranked first.
    #[test]
    fn a_large_jump_ranks_the_right_candidate_first() {
        let target = [300.0, 270.0, 60.0, 30.0, 20.0];
        let a = cel_frame(960, 540, BG, &[(target, RED)]);
        let moved = [400.0, 270.0, 60.0, 30.0, 20.0];
        let decoy1 = [330.0, 280.0, 40.0, 40.0, 0.0];
        let decoy2 = [280.0, 200.0, 95.0, 22.0, 0.0];
        let b = cel_frame(960, 540, BG, &[(moved, RED), (decoy1, RED), (decoy2, RED)]);
        let (sa, sb) = (segs(&a), segs(&b));
        let (ia, ib) = (at(&sa, 300, 270), at(&sb, 400, 270));
        let d1 = at(&sb, 330, 280);
        let d2 = at(&sb, 280, 200);
        assert!(ib != d1 && ib != d2 && d1 != d2);
        let c = candidates(&sa, &sb, None, &MatchOpts::on());
        let mine: Vec<&Pair> = c.iter().filter(|p| p.a == ia).collect();
        assert_eq!(mine.first().map(|p| p.b), Some(ib), "{mine:?}");
        let m = match_segments(&sa, &sb, None, &MatchOpts::on());
        assert!(m.iter().any(|p| p.a == ia && p.b == ib), "{m:?}");
    }

    /// Recoloured regions are not candidates; empty and single-segment frames have no trouble.
    #[test]
    fn recoloured_empty_and_single_segment_frames() {
        let a = cel_frame(320, 240, BG, &[([160.0, 120.0, 50.0, 40.0, 0.0], RED)]);
        let b = cel_frame(320, 240, BG, &[([170.0, 120.0, 50.0, 40.0, 0.0], [0.2, 0.8, 0.3])]);
        let (sa, sb) = (segs(&a), segs(&b));
        let (ia, ib) = (at(&sa, 160, 120), at(&sb, 170, 120));
        let c = candidates(&sa, &sb, None, &MatchOpts::on());
        assert!(!c.iter().any(|p| p.a == ia && p.b == ib), "a recoloured region is not a candidate");
        // The background still matches itself.
        let (ga, gb) = (at(&sa, 5, 5), at(&sb, 5, 5));
        assert!(match_segments(&sa, &sb, None, &MatchOpts::on()).iter().any(|p| p.a == ga && p.b == gb));
        // One flat colour: one segment each, matched.
        let flat = Image::filled(64, 48, [0.4, 0.5, 0.6, 1.0]);
        let s1 = segs(&flat);
        assert_eq!(s1.segments.len(), 1);
        assert_eq!(match_segments(&s1, &s1, None, &MatchOpts::on()).len(), 1);
        // Empty frames and mismatched sizes: nothing.
        let e = Segments::default();
        assert!(match_segments(&e, &e, None, &MatchOpts::on()).is_empty());
        assert!(candidates(&s1, &sa, None, &MatchOpts::on()).is_empty());
    }

    /// Two characters of one colour crossing each other's places: each keeps its own match (their
    /// shapes differ), and a region that split in B matches its larger part.
    #[test]
    fn crossing_and_split_regions() {
        let s1 = [250.0, 270.0, 70.0, 30.0, 0.0];
        let s2 = [450.0, 270.0, 35.0, 35.0, 0.0];
        let a = cel_frame(960, 540, BG, &[(s1, RED), (s2, RED)]);
        let b = cel_frame(960, 540, BG, &[([440.0, 260.0, 70.0, 30.0, 0.0], RED), ([260.0, 280.0, 35.0, 35.0, 0.0], RED)]);
        let (sa, sb) = (segs(&a), segs(&b));
        let m = match_segments(&sa, &sb, None, &MatchOpts::on());
        let has = |pa: (usize, usize), pb: (usize, usize)| m.iter().any(|p| p.a == at(&sa, pa.0, pa.1) && p.b == at(&sb, pb.0, pb.1));
        assert!(has((250, 270), (440, 260)), "{m:?}");
        assert!(has((450, 270), (260, 280)), "{m:?}");
        // Split: a bar in A becomes two pieces (a line across it) in B.
        let bar = [480.0, 270.0, 150.0, 40.0, 0.0];
        let a = cel_frame(960, 540, BG, &[(bar, RED)]);
        let mut b = cel_frame(960, 540, BG, &[(bar, RED)]);
        for y in 0..540u32 {
            for x in 418..421u32 {
                let p = b.data[(y * 960 + x) as usize];
                if p[0] > 0.7 && p[2] < 0.5 {
                    b.set(x, y, [0.08, 0.08, 0.09, 1.0]);
                }
            }
        }
        let (sa, sb) = (segs(&a), segs(&b));
        let (big, small) = (at(&sb, 500, 270), at(&sb, 380, 270));
        assert_ne!(big, small);
        let m = match_segments(&sa, &sb, None, &MatchOpts::on());
        let ia = at(&sa, 480, 270);
        assert!(m.iter().any(|p| p.a == ia && p.b == big), "{m:?}");
        // Merge (the reverse): both pieces of B → A's bar; one of them gets it.
        let back = match_segments(&sb, &sa, None, &MatchOpts::on());
        assert_eq!(back.iter().filter(|p| p.b == ia).count(), 1);
    }

    /// A frame of thousands of same-coloured specks: each segment of A keeps
    /// at most [`MAX_CANDIDATES`] (its cheapest, the right one among them), so the candidate graph
    /// stays linear in the segments (it was 20 M pairs at 8 000 specks) and the assignment cheap.
    #[test]
    fn a_frame_of_specks_keeps_the_candidate_graph_bounded() {
        let dots = |dx: f64| {
            let mut segments = vec![];
            for gy in 0..40 {
                for gx in 0..75 {
                    let k = (gx * 7 + gy * 13) % 9;
                    segments.push(Segment {
                        id: segments.len() as u32,
                        area: 70 + k as u32,
                        bbox: [0, 0, 1, 1],
                        centroid: [12.0 + gx as f64 * 25.0 + dx, 12.0 + gy as f64 * 25.0],
                        mean_lab: [50.0, 20.0, 10.0],
                        moments: [0.08 + k as f64 * 0.002, 0.0, 0.08],
                        border_len: 30,
                        line_contact: 1.0,
                    });
                }
            }
            Segments { w: 1920, h: 1080, labels: vec![], segments }
        };
        let (sa, sb) = (dots(0.0), dots(3.0));
        let c = candidates(&sa, &sb, None, &MatchOpts::on());
        assert!(c.len() <= MAX_CANDIDATES * sa.segments.len(), "{} candidates", c.len());
        for a in [0u32, 1234, 2999] {
            assert_eq!(c.iter().find(|p| p.a == a).map(|p| p.b), Some(a), "speck {a}'s cheapest");
        }
        let m = match_segments(&sa, &sb, None, &MatchOpts::on());
        let right = m.iter().filter(|p| p.a == p.b).count();
        assert!(right >= m.len() * 9 / 10, "{right} of {} right", m.len());
    }
}

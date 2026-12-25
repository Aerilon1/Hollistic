//! **anchors** (FLOW §4.1 items 2-3): a motion per matched segment pair
//! ([`crate::matching`]) and the dense field they make, which seeds DIS where the pyramid can't
//! reach (a small cel jumping 60-120 px vanishes on the coarse levels) and is the fusion's
//! segment-anchored candidate (`Candidate::Anchored`, Quality ▸ Best).
//!
//! **The affine** of a pair maps A's segment onto B's by their moments: the centroid shift plus
//! the 2 × 2 map between the two covariance frames, `M = V_B · diag(√(λᴮᵢ / λᴬᵢ)) · V_Aᵀ`
//! (`V`, `λ`: each covariance's eigenvectors and eigenvalues). Second moments can't tell an axis
//! from its opposite, so of the two rotations they allow (θ and θ + 180°) the smaller one is
//! taken, and never a mirror (a cel's border keeps its winding: `det M > 0`). A nearly round
//! segment (eigenvalues within 10 %) shows no orientation: its map is the uniform scale `√(area
//! ratio)`. Scales outside 0.5..2 fall back to the plain shift. Confidence = `1 − cost / gate`.
//!
//! **The field** ([`anchor_field`]): inside an anchored segment its affine's displacement
//! `M (x − c_A) + c_B − x`, confidence the anchor's; elsewhere the global motion (or zero) at
//! confidence 0; line pixels take the nearest segment's motion and confidence (a breadth-first
//! fill in scan order, so ties resolve the same way every run).
//!
//! **Warp Fix** uses the same pairs to carry a fix region from one drawing to the next:
//! the region's segments in A → their matched segments in B → the anchors' affines move the
//! region's outline.

use std::collections::VecDeque;

use effectcraft_raster::Image;
use effectcraft_track::solve::Homography;
use rayon::prelude::*;

use crate::field::FlowField;
use crate::matching::{MatchOpts, Pair, match_segments};
use crate::segments::{CelOpts, LINE, Segment, Segments, cel};

/// One matched pair's motion.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Anchor {
    pub seg_a: u32,
    pub seg_b: u32,
    /// `x_B = m · (x_A − ca) + cb`: `[m00, m01, m10, m11]`.
    pub m: [f64; 4],
    pub ca: [f64; 2],
    pub cb: [f64; 2],
    /// 1 − cost / gate (0..1).
    pub conf: f32,
}

impl Anchor {
    /// Where A's point `p` lands in B.
    pub fn apply(&self, p: [f64; 2]) -> [f64; 2] {
        let d = [p[0] - self.ca[0], p[1] - self.ca[1]];
        [self.m[0] * d[0] + self.m[1] * d[1] + self.cb[0], self.m[2] * d[0] + self.m[3] * d[1] + self.cb[1]]
    }

    /// The same motion from B to A (`None` when `m` is singular).
    pub fn inverse(&self) -> Option<Anchor> {
        let [a, b, c, d] = self.m;
        let det = a * d - b * c;
        if det.abs() < 1e-12 || !det.is_finite() {
            return None;
        }
        Some(Anchor { seg_a: self.seg_b, seg_b: self.seg_a, m: [d / det, -b / det, -c / det, a / det], ca: self.cb, cb: self.ca, conf: self.conf })
    }

    /// The map's uniform scale and rotation (degrees): `√det` and the angle of its first column.
    pub fn scale_rotation(&self) -> (f64, f64) {
        let [a, b, c, d] = self.m;
        let det = (a * d - b * c).max(0.0);
        let rot = (c - b).atan2(a + d).to_degrees();
        (det.sqrt(), rot)
    }
}

/// A segment's covariance (px²): `[σxx, σxy, σyy]` (its moments are `μ / area²`).
fn covariance(s: &Segment) -> [f64; 3] {
    let k = f64::from(s.area);
    [s.moments[0] * k, s.moments[1] * k, s.moments[2] * k]
}

/// Eigenvalues (larger first) and the larger one's unit eigenvector of a symmetric 2 × 2.
fn eigen(c: [f64; 3]) -> (f64, f64, [f64; 2]) {
    let [a, b, d] = c;
    let tr = a + d;
    let disc = (((a - d) * 0.5).powi(2) + b * b).sqrt();
    let (l1, l2) = (tr * 0.5 + disc, tr * 0.5 - disc);
    let th = 0.5 * (2.0 * b).atan2(a - d);
    (l1, l2, [th.cos(), th.sin()])
}

const ROUND: f64 = 1.1;
const SCALE_RANGE: (f64, f64) = (0.5, 2.0);

/// The affine of `a` → `b` from their moments (see the module docs).
pub fn fit(a: &Segment, b: &Segment) -> [f64; 4] {
    let ident = [1.0, 0.0, 0.0, 1.0];
    let (ca, cb) = (covariance(a), covariance(b));
    let (a1, a2, va) = eigen(ca);
    let (b1, b2, vb) = eigen(cb);
    let finite = [a1, a2, b1, b2].iter().all(|v| v.is_finite() && *v > 1e-9);
    if !finite {
        return ident;
    }
    let uniform = (f64::from(b.area.max(1)) / f64::from(a.area.max(1))).sqrt();
    let m = if a1 / a2 < ROUND || b1 / b2 < ROUND {
        [uniform, 0.0, 0.0, uniform]
    } else {
        let (s1, s2) = ((b1 / a1).sqrt(), (b2 / a2).sqrt());
        // V_A = [va, va⊥], V_B = [vb, vb⊥] (both right-handed: no mirror); vb or −vb, the smaller
        // rotation.
        let rot = |v: [f64; 2]| -> [f64; 4] {
            let (pa, pb) = ([-va[1], va[0]], [-v[1], v[0]]);
            // M = s1 · vb vaᵀ + s2 · vb⊥ va⊥ᵀ
            [
                s1 * v[0] * va[0] + s2 * pb[0] * pa[0],
                s1 * v[0] * va[1] + s2 * pb[0] * pa[1],
                s1 * v[1] * va[0] + s2 * pb[1] * pa[0],
                s1 * v[1] * va[1] + s2 * pb[1] * pa[1],
            ]
        };
        let (m1, m2) = (rot(vb), rot([-vb[0], -vb[1]]));
        let angle = |m: &[f64; 4]| (m[2] - m[1]).atan2(m[0] + m[3]).abs();
        if angle(&m2) < angle(&m1) { m2 } else { m1 }
    };
    let det = m[0] * m[3] - m[1] * m[2];
    let s = det.max(0.0).sqrt();
    if !(SCALE_RANGE.0..=SCALE_RANGE.1).contains(&s) || m.iter().any(|v| !v.is_finite()) {
        return ident;
    }
    m
}

/// The anchors of the matched `pairs` of `sa` → `sb` (pairs naming a missing segment are skipped).
pub fn anchors(sa: &Segments, sb: &Segments, pairs: &[Pair], gate: f32) -> Vec<Anchor> {
    pairs
        .iter()
        .filter_map(|p| {
            let (a, b) = (sa.segments.get(p.a as usize)?, sb.segments.get(p.b as usize)?);
            let conf = if gate > 0.0 { (1.0 - p.cost / gate).clamp(0.0, 1.0) } else { 0.0 };
            Some(Anchor { seg_a: p.a, seg_b: p.b, m: fit(a, b), ca: a.centroid, cb: b.centroid, conf })
        })
        .collect()
}

/// The `anchors` that explain their segment better than the global
/// `motion` does: of A's segment's pixels, more land in B's segment under the anchor than under
/// the global motion (by at least 1 % of the segment). A matched segment that stays where it was
/// is the camera's business: the background, whose centroid and moments shift as the cels in
/// front of it move, otherwise got an anchor of a few px (up to ≈ 4 px at 640 × 360) at
/// confidence ≈ 0.99, and its textureless patches took it (`dis::Hint`), so a still flat
/// background flowed 1.5-2 px on average. Frames of different sizes keep every anchor.
pub fn explaining(sa: &Segments, sb: &Segments, anchors: Vec<Anchor>, motion: Option<&Homography>) -> Vec<Anchor> {
    let (w, h) = (sa.w, sa.h);
    if (sb.w, sb.h) != (w, h) || sa.labels.len() != w * h || sb.labels.len() != w * h || anchors.is_empty() {
        return anchors;
    }
    let mut of_seg: Vec<Option<usize>> = vec![None; sa.segments.len()];
    for (k, a) in anchors.iter().enumerate() {
        if let Some(slot) = of_seg.get_mut(a.seg_a as usize) {
            *slot = Some(k);
        }
    }
    let label_at = |q: [f64; 2]| -> Option<u32> {
        let (x, y) = (q[0].floor(), q[1].floor());
        (x >= 0.0 && y >= 0.0 && x < w as f64 && y < h as f64).then(|| sb.labels[y as usize * w + x as usize])
    };
    // Per anchor: (pixels, hits under the anchor, hits under the global motion).
    let counts = (0..h)
        .into_par_iter()
        .fold(
            || vec![[0u64; 3]; anchors.len()],
            |mut acc, y| {
                for x in 0..w {
                    let Some(k) = of_seg.get(sa.labels[y * w + x] as usize).copied().flatten() else { continue };
                    let a = &anchors[k];
                    let p = [x as f64 + 0.5, y as f64 + 0.5];
                    let c = &mut acc[k];
                    c[0] += 1;
                    c[1] += u64::from(label_at(a.apply(p)) == Some(a.seg_b));
                    c[2] += u64::from(label_at(moved(motion, p)) == Some(a.seg_b));
                }
                acc
            },
        )
        .reduce(
            || vec![[0u64; 3]; anchors.len()],
            |mut x, y| {
                for (s, t) in x.iter_mut().zip(y) {
                    for (u, v) in s.iter_mut().zip(t) {
                        *u += v;
                    }
                }
                x
            },
        );
    anchors.into_iter().zip(counts).filter(|(_, c)| c[1] > c[2] + c[0] / 100).map(|(a, _)| a).collect()
}

/// `p` under the global motion (none, or not finite: in place).
fn moved(motion: Option<&Homography>, p: [f64; 2]) -> [f64; 2] {
    match motion.map(|m| m.apply(p)) {
        Some(q) if q[0].is_finite() && q[1].is_finite() => q,
        _ => p,
    }
}

/// One direction of the anchor field: displacement and confidence per pixel of `labels`
/// (`w × h`), `by_seg[id]` the anchor of segment `id`.
fn one_way(s: &Segments, by_seg: &[Option<Anchor>], motion: Option<&Homography>) -> (Vec<[f32; 2]>, Vec<f32>) {
    let (w, h) = (s.w, s.h);
    let bg = |i: usize| -> [f32; 2] {
        let p = [(i % w) as f64 + 0.5, (i / w) as f64 + 0.5];
        match motion.map(|m| m.apply(p)) {
            Some(q) if q[0].is_finite() && q[1].is_finite() => [(q[0] - p[0]) as f32, (q[1] - p[1]) as f32],
            _ => [0.0; 2],
        }
    };
    // Each pixel's segment, line pixels the nearest segment's (BFS from the segments, scan order).
    let mut owner: Vec<u32> = s.labels.clone();
    let mut q: VecDeque<usize> = VecDeque::new();
    for (i, l) in owner.iter().enumerate() {
        if *l != LINE
            && (i % w > 0 && owner[i - 1] == LINE
                || i % w + 1 < w && owner[i + 1] == LINE
                || i >= w && owner[i - w] == LINE
                || i + w < w * h && owner[i + w] == LINE)
        {
            q.push_back(i);
        }
    }
    while let Some(i) = q.pop_front() {
        let l = owner[i];
        let (x, y) = (i % w, i / w);
        let mut push = |j: usize, owner: &mut Vec<u32>| {
            if owner[j] == LINE {
                owner[j] = l;
                q.push_back(j);
            }
        };
        if x > 0 {
            push(i - 1, &mut owner);
        }
        if x + 1 < w {
            push(i + 1, &mut owner);
        }
        if y > 0 {
            push(i - w, &mut owner);
        }
        if y + 1 < h {
            push(i + w, &mut owner);
        }
    }
    (0..w * h)
        .into_par_iter()
        .map(|i| match by_seg.get(owner[i] as usize).copied().flatten() {
            Some(a) => {
                let p = [(i % w) as f64 + 0.5, (i / w) as f64 + 0.5];
                let t = a.apply(p);
                let v = [(t[0] - p[0]) as f32, (t[1] - p[1]) as f32];
                if v[0].is_finite() && v[1].is_finite() { (v, a.conf) } else { (bg(i), 0.0) }
            }
            None => (bg(i), 0.0),
        })
        .unzip()
}

/// The anchor field of `sa` → `sb` (FLOW §4.1 item 3; see the module docs): `fw` / `conf` on A's
/// grid from the anchors, `bw` / `conf_bw` on B's from their inverses; nothing occluded. Labels of
/// different sizes give the global motion's field at confidence 0.
pub fn anchor_field(sa: &Segments, sb: &Segments, anchors: &[Anchor], motion: Option<&Homography>) -> FlowField {
    let (w, h) = (sa.w, sa.h);
    let mut f = FlowField::zero(w, h);
    if (sb.w, sb.h) != (w, h) || sa.labels.len() != w * h || sb.labels.len() != w * h {
        let g = crate::fuse::homography_field(motion, w, h);
        f.fw = g.fw;
        f.bw = g.bw;
        f.conf.fill(0.0);
        f.conf_bw.fill(0.0);
        return f;
    }
    let mut fwd: Vec<Option<Anchor>> = vec![None; sa.segments.len()];
    let mut back: Vec<Option<Anchor>> = vec![None; sb.segments.len()];
    for a in anchors {
        if let Some(slot) = fwd.get_mut(a.seg_a as usize) {
            *slot = Some(*a);
        }
        if let (Some(slot), Some(inv)) = (back.get_mut(a.seg_b as usize), a.inverse()) {
            *slot = Some(inv);
        }
    }
    let inv = motion.and_then(Homography::inverse);
    let ((fw, conf), (bw, conf_bw)) = rayon::join(|| one_way(sa, &fwd, motion), || one_way(sb, &back, inv.as_ref()));
    f.fw = fw;
    f.conf = conf;
    f.bw = bw;
    f.conf_bw = conf_bw;
    f
}

/// Everything segment matching makes for one pair of frames.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Anchored {
    pub sa: Segments,
    pub sb: Segments,
    pub pairs: Vec<Pair>,
    pub anchors: Vec<Anchor>,
    /// [`anchor_field`].
    pub field: FlowField,
}

/// The segments of `a` and `b` (`segments::cel`, default options), their matches
/// under the global `motion`, the anchors that explain their segment better than the global motion
/// ([`explaining`]) and the anchor field. Frames of different sizes give no
/// segments (the field is then the global motion's).
pub fn segment_anchors(a: &Image, b: &Image, motion: Option<&Homography>, opts: &MatchOpts) -> Anchored {
    let co = CelOpts::default();
    let (ca, cb) = rayon::join(|| cel(a, &co), || cel(b, &co));
    let (sa, sb) = (ca.segments, cb.segments);
    // (The segments have their frame's size: frames of different sizes match nothing.)
    let (pairs, anchors, field) = anchors_of(&sa, &sb, motion, opts);
    Anchored { sa, sb, pairs, anchors, field }
}

/// [`segment_anchors`]' matches, anchors and field from segments already made
/// (`segments::cel` of each frame with `CelOpts::default()`: a host's cached cels, so a pair's
/// matching skips the ≈ 50 ms of cel making); the same for the same segments.
pub fn anchors_of(sa: &Segments, sb: &Segments, motion: Option<&Homography>, opts: &MatchOpts) -> (Vec<Pair>, Vec<Anchor>, FlowField) {
    let pairs = if (sa.w, sa.h) == (sb.w, sb.h) { match_segments(sa, sb, motion, opts) } else { vec![] };
    let anchors = explaining(sa, sb, anchors(sa, sb, &pairs, opts.gate), motion);
    let field = anchor_field(sa, sb, &anchors, motion);
    (pairs, anchors, field)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matching::tests::{at, cel_frame, segs};
    use effectcraft_raster::Image;

    const BLUE: [f32; 3] = [0.2, 0.35, 0.85];
    const BG: [f32; 3] = [0.9, 0.85, 0.6];

    /// A rotated + scaled ellipse: the anchor's affine has the scale within 2 % and the rotation
    /// within 2°.
    #[test]
    fn a_rotated_scaled_ellipse_recovers_its_affine() {
        for (rot, k) in [(25.0, 1.15), (-12.0, 0.9), (40.0, 1.0)] {
            let a = cel_frame(640, 480, BG, &[([300.0, 240.0, 90.0, 40.0, 10.0], BLUE)]);
            let b = cel_frame(640, 480, BG, &[([340.0, 220.0, 90.0 * k, 40.0 * k, 10.0 + rot], BLUE)]);
            let (sa, sb) = (segs(&a), segs(&b));
            let (ia, ib) = (at(&sa, 300, 240), at(&sb, 340, 220));
            let m = match_segments(&sa, &sb, None, &MatchOpts::on());
            let an = anchors(&sa, &sb, &m, MatchOpts::on().gate);
            let Some(x) = an.iter().find(|x| x.seg_a == ia) else { panic!("no anchor ({m:?})") };
            assert_eq!(x.seg_b, ib);
            let (s, r) = x.scale_rotation();
            assert!((s / k - 1.0).abs() < 0.02, "scale {s} vs {k}");
            assert!((r - rot).abs() < 2.0, "rotation {r} vs {rot}");
            assert!(x.conf > 0.0 && x.conf <= 1.0);
            // The centre maps to the centre.
            let c = x.apply([300.0, 240.0]);
            assert!((c[0] - 340.0).abs() < 1.0 && (c[1] - 220.0).abs() < 1.0, "{c:?}");
        }
    }

    /// The field: an anchored segment's pixels move with it, its outline too (nearest segment),
    /// the unanchored background takes the global motion at confidence 0; backward is the inverse.
    #[test]
    fn the_field_follows_the_anchors() {
        let a = cel_frame(400, 300, BG, &[([120.0, 150.0, 40.0, 30.0, 0.0], BLUE)]);
        let b = cel_frame(400, 300, BG, &[([250.0, 160.0, 40.0, 30.0, 0.0], BLUE)]);
        let (sa, sb) = (segs(&a), segs(&b));
        let (ia, ib) = (at(&sa, 120, 150), at(&sb, 250, 160));
        let an = [Anchor { seg_a: ia, seg_b: ib, m: [1.0, 0.0, 0.0, 1.0], ca: [120.0, 150.0], cb: [250.0, 160.0], conf: 0.8 }];
        let f = anchor_field(&sa, &sb, &an, None);
        let v = f.fw[150 * 400 + 120];
        assert!((v[0] - 130.0).abs() < 1e-3 && (v[1] - 10.0).abs() < 1e-3 && f.conf[150 * 400 + 120] == 0.8);
        // On the outline's inner side (the line pixel next to the fill, left of the centre).
        let Some(o) = (60..120).map(|x| 150 * 400 + x).find(|i| sa.labels[*i] == LINE && sa.labels[*i + 1] == ia) else { panic!("no outline") };
        assert!((f.fw[o][0] - 130.0).abs() < 1e-3, "{:?}", f.fw[o]);
        assert_eq!(f.fw[5 * 400 + 5], [0.0, 0.0]);
        assert_eq!(f.conf[5 * 400 + 5], 0.0);
        let u = f.bw[160 * 400 + 250];
        assert!((u[0] + 130.0).abs() < 1e-3 && (u[1] + 10.0).abs() < 1e-3);
        // Mismatched sizes: the global motion only.
        let small = Segments { w: 4, h: 4, labels: vec![LINE; 16], segments: vec![] };
        let g = anchor_field(&sa, &small, &an, Some(&Homography::translation([2.0, 0.0])));
        assert!(g.fw.iter().all(|v| (v[0] - 2.0).abs() < 1e-4) && g.conf.iter().all(|c| *c == 0.0));
    }

    /// A large-jump scene: small cels (radii 18-36 px) jumping 60-120 px over a flat background
    /// with two still cels; the frames and, per pixel of A, the true motion of the moving cels'
    /// pixels (`None` elsewhere).
    pub(crate) fn jump_scene(k: usize) -> (Image, Image, Vec<Option<[f32; 2]>>) {
        let (w, h) = (640u32, 360u32);
        let cols = [[0.85, 0.3, 0.25], [0.3, 0.7, 0.35], [0.95, 0.8, 0.3]];
        let still = [([520.0, 300.0, 70.0, 30.0, 0.0], [0.45, 0.4, 0.6]), ([90.0, 60.0, 50.0, 25.0, 0.0], [0.7, 0.55, 0.45])];
        let jumps: [([f64; 4], [f64; 2]); 3] = match k % 3 {
            0 => [([150.0, 180.0, 30.0, 22.0], [100.0, 10.0]), ([400.0, 120.0, 20.0, 20.0], [-70.0, 60.0]), ([300.0, 290.0, 36.0, 18.0], [20.0, -60.0])],
            1 => [([200.0, 150.0, 25.0, 25.0], [120.0, 0.0]), ([450.0, 200.0, 32.0, 20.0], [-90.0, 60.0]), ([150.0, 280.0, 18.0, 28.0], [60.0, -20.0])],
            _ => [([120.0, 120.0, 28.0, 20.0], [80.0, 80.0]), ([380.0, 280.0, 22.0, 30.0], [0.0, -100.0]), ([480.0, 90.0, 30.0, 26.0], [-115.0, 25.0])],
        };
        let mut sa: Vec<([f64; 5], [f32; 3])> = still.to_vec();
        let mut sb = sa.clone();
        for (i, (c, d)) in jumps.iter().enumerate() {
            sa.push(([c[0], c[1], c[2], c[3], 0.0], cols[i]));
            sb.push(([c[0] + d[0], c[1] + d[1], c[2], c[3], 0.0], cols[i]));
        }
        let (a, b) = (cel_frame(w, h, BG, &sa), cel_frame(w, h, BG, &sb));
        let truth = (0..(w * h) as usize)
            .map(|i| {
                let p = [(i % w as usize) as f64 + 0.5, (i / w as usize) as f64 + 0.5];
                jumps.iter().find(|(c, _)| ((p[0] - c[0]) / c[2]).hypot((p[1] - c[1]) / c[3]) < 0.9).map(|(_, d)| [d[0] as f32, d[1] as f32])
            })
            .collect();
        (a, b, truth)
    }

    pub(crate) fn epe_on(v: &[[f32; 2]], truth: &[Option<[f32; 2]>]) -> f64 {
        let (mut s, mut n) = (0.0, 0usize);
        for (e, t) in v.iter().zip(truth) {
            if let Some(t) = t {
                s += f64::from(e[0] - t[0]).hypot(f64::from(e[1] - t[1]));
                n += 1;
            }
        }
        s / n.max(1) as f64
    }

    /// FLOW §4.1 item 3: on 60-120 px jumps of small cels the anchors at least halve the refined
    /// flow's EPE on the cels.
    #[test]
    fn anchors_rescue_large_jumps() {
        use crate::estimate::{FlowOpts, estimate};
        for k in 0..3 {
            let (a, b, truth) = jump_scene(k);
            let plain = estimate(&a, &b, &FlowOpts::good()).unwrap();
            let anchored = estimate(&a, &b, &FlowOpts::anchored()).unwrap();
            let (ep, ea) = (epe_on(&plain.fw, &truth), epe_on(&anchored.fw, &truth));
            eprintln!("scene {k}: EPE without anchors {ep:.2}, with {ea:.2}");
            assert!(ea <= 0.5 * ep, "scene {k}: with anchors {ea}, without {ep}");
        }
    }

    /// The background matches itself but gets no anchor (its centroid and
    /// moments shift as the cels in front of it jump: a spurious motion of a few px at confidence
    /// ≈ 0.99), so the still flat background keeps still with the anchors on (it flowed 1.5-2.2
    /// px on average, 0.0 without anchors).
    #[test]
    fn a_still_background_keeps_still() {
        use crate::estimate::{FlowOpts, estimate};
        for k in 0..3 {
            let (a, b, _) = jump_scene(k);
            let an = segment_anchors(&a, &b, None, &MatchOpts::on());
            let w = an.sa.w;
            let (bga, bgb) = (an.sa.labels[5 * w + 5], an.sb.labels[5 * w + 5]);
            assert!(an.pairs.iter().any(|p| p.a == bga && p.b == bgb), "scene {k}: the background matches");
            assert!(!an.anchors.iter().any(|x| x.seg_a == bga), "scene {k}: the background has no anchor");
            assert!(an.anchors.len() >= 3, "scene {k}: the jumping cels keep theirs ({:?})", an.anchors);
            let f = estimate(&a, &b, &FlowOpts::anchored()).unwrap();
            // The background in both frames, 20 px or more from a jumping cel (a patch straddling a
            // cel's edge takes the cel's motion, with or without anchors).
            let (_, _, truth) = jump_scene(k);
            let near = |i: usize| {
                let (x, y) = (i % w, i / w);
                (y.saturating_sub(20)..(y + 20).min(an.sa.h)).any(|v| (x.saturating_sub(20)..(x + 20).min(w)).any(|u| truth[v * w + u].is_some()))
            };
            let idx: Vec<usize> = (0..w * an.sa.h).filter(|i| an.sa.labels[*i] == bga && an.sb.labels[*i] == bgb && !near(*i)).collect();
            let epe = idx.iter().map(|i| f64::from(f.fw[*i][0].hypot(f.fw[*i][1]))).sum::<f64>() / idx.len().max(1) as f64;
            assert!(epe < 0.05, "scene {k}: the still background flows {epe:.3} px");
        }
    }

    /// FLOW §4.1 item 5: the fusion with the anchor field as a candidate beats the fusion without.
    #[test]
    fn the_anchored_candidate_lowers_the_fused_epe() {
        use crate::estimate::{FlowOpts, estimate};
        use crate::fuse::{Candidate, FuseOpts, Kind, fuse};
        for k in 0..3 {
            let (a, b, truth) = jump_scene(k);
            let good = estimate(&a, &b, &FlowOpts::good()).unwrap();
            let cam = crate::fuse::homography_field(None, a.width as usize, a.height as usize);
            let base = vec![Candidate { kind: Kind::Dis, field: good }, Candidate { kind: Kind::Homography, field: cam }];
            let without = fuse(&a, &b, &base, &FuseOpts::best()).unwrap();
            let mut with = base.clone();
            with.push(Candidate { kind: Kind::Anchored, field: segment_anchors(&a, &b, None, &MatchOpts::on()).field });
            let with = fuse(&a, &b, &with, &FuseOpts::best()).unwrap();
            let (e0, e1) = (epe_on(&without.fw, &truth), epe_on(&with.fw, &truth));
            eprintln!("scene {k}: fused EPE without anchors {e0:.2}, with {e1:.2}");
            assert!(e1 < e0, "scene {k}: with {e1}, without {e0}");
        }
    }

    /// The same bits on 1 and 8 threads (the crate's determinism rule).
    #[test]
    fn anchored_flow_is_thread_independent() {
        use crate::estimate::{FlowOpts, estimate};
        let (a, b, _) = jump_scene(1);
        let run = |n: usize| {
            let Ok(pool) = rayon::ThreadPoolBuilder::new().num_threads(n).build() else { panic!("pool") };
            pool.install(|| (estimate(&a, &b, &FlowOpts::anchored()).unwrap(), segment_anchors(&a, &b, None, &MatchOpts::on())))
        };
        let ((f1, s1), (f8, s8)) = (run(1), run(8));
        assert_eq!(s1, s8);
        let bits = |f: &FlowField| f.fw.iter().chain(&f.bw).flat_map(|v| v.map(f32::to_bits)).collect::<Vec<u32>>();
        assert_eq!(bits(&f1), bits(&f8));
    }

    /// A 1080p pair of a busy cel (≈ 600 segments of six colours, most moving a little, some
    /// jumping): the segments, the matching and the anchor field, best of 5. `cargo test -p
    /// effectcraft-flow --profile gate -- --ignored matching_1080p_timing --nocapture`.
    #[test]
    #[ignore = "bench: prints timings, run with --ignored --nocapture"]
    fn matching_1080p_timing() {
        let cols = [[0.85, 0.3, 0.25], [0.3, 0.7, 0.35], [0.95, 0.8, 0.3], [0.45, 0.4, 0.6], [0.7, 0.55, 0.45], [0.25, 0.5, 0.8]];
        let mut seed = 0x1260u64;
        let mut rnd = |lo: f64, hi: f64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            lo + (hi - lo) * ((seed % 100_000) as f64 / 100_000.0)
        };
        let (mut sa, mut sb) = (vec![], vec![]);
        for i in 0..600 {
            let c = [rnd(0.0, 1920.0), rnd(0.0, 1080.0), rnd(8.0, 40.0), rnd(8.0, 40.0), rnd(0.0, 180.0)];
            let d = if i % 10 == 0 { [rnd(-120.0, 120.0), rnd(-120.0, 120.0)] } else { [rnd(-4.0, 4.0), rnd(-4.0, 4.0)] };
            let col: [f32; 3] = cols[i % cols.len()];
            sa.push((c, col));
            sb.push(([c[0] + d[0], c[1] + d[1], c[2], c[3], c[4]], col));
        }
        let (a, b) = (cel_frame(1920, 1080, BG, &sa), cel_frame(1920, 1080, BG, &sb));
        let co = CelOpts::default();
        let best = |f: &mut dyn FnMut()| {
            (0..5)
                .map(|_| {
                    let t = std::time::Instant::now();
                    f();
                    t.elapsed().as_secs_f64() * 1e3
                })
                .fold(f64::INFINITY, f64::min)
        };
        let (ca, cb) = (cel(&a, &co), cel(&b, &co));
        let (sa, sb) = (&ca.segments, &cb.segments);
        let opts = MatchOpts::on();
        let mut pairs = vec![];
        let t_cel = best(&mut || drop(rayon::join(|| cel(&a, &co), || cel(&b, &co))));
        let t_match = best(&mut || pairs = match_segments(sa, sb, None, &opts));
        let mut an = vec![];
        let t_anchor = best(&mut || an = explaining(sa, sb, anchors(sa, sb, &pairs, opts.gate), None));
        let t_field = best(&mut || drop(anchor_field(sa, sb, &an, None)));
        let c = crate::matching::candidates(sa, sb, None, &opts);
        let greedy = crate::hungarian::assign(&c, opts.gate).greedy;
        eprintln!(
            "1080p: {} / {} segments, {} candidates, {} pairs, {} anchors, greedy {greedy:?}; cel pair {t_cel:.1} ms, matching {t_match:.2} ms, anchors {t_anchor:.2} ms, field {t_field:.1} ms",
            sa.segments.len(),
            sb.segments.len(),
            c.len(),
            pairs.len(),
            an.len()
        );
        assert!(t_match <= 20.0, "matching {t_match} ms");
    }
}

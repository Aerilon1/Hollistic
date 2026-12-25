//! **Auto Rigidity** (FLOW §4.4 items 1, 7): the segments the warp detector ([`crate::warp_detect`]) flags get the flow of one
//! rigid or affine motion, so a head that stretches or a building that bends with a passing
//! character moves as one piece.
//!
//! - **Which:** A's segments scoring above the threshold Auto Rigidity's strength gives
//!   ([`RigidOpts::threshold`]: `1 − strength / 100`, at least 0.1; the default 50 fixes what the
//!   strip marks red).
//! - **Their motion:** an unmatched background-like segment flagged for its drag gets the global
//!   motion (`Evidence::motion`). Any other gets the best of: a robust fit to its own flow (RANSAC
//!   similarity on samples over its border and interior, then least squares on the inliers;
//!   `Model::Affine` when its residual is under [`RigidOpts::margin`] × the similarity's), for a
//!   matched segment its match's affine (the `anchors::fit`), and for a background-like one the
//!   global motion. A matched segment takes the one whose pixels land inside its match most, and
//!   only when that lands better than its flow did (no worse); an unmatched
//!   one the fit to its flow.
//!   A match's affine that stretches one axis against the other by more than
//!   [`MATCH_MAX_ANISO`] is a change of shape (a background region the moving cel cut differently
//!   in B), not a rigid move, and is no candidate; and a pick must land better than the segment's
//!   own flow (an earlier version allowed 2 % worse: on the bench's `warp-004` a background region's similarity
//!   landing 1.6 % worse ghosted 5 % more, and on `cel-020` a match affine that only tied a flow
//!   already landing in full cost 0.19 dB).
//! - **The replacement:** the segment's pixels take `M x − x`; B's pixels of its match (an
//!   unmatched one: B's pixels whose backward vector lands in it and that belong to no other
//!   match) take `M⁻¹ y − y`. The change is **feathered** across the border — the segment's
//!   outline is line art, so the blend runs on the line pixels and the seam hides in the line: a
//!   line pixel at most [`LINE_SLACK`] px farther from the segment than from any other takes the motion whole
//!   (the stroke's centre line moves as one), then it falls
//!   over [`RigidOpts::feather`] px ([`feathered`]) — and the other segments keep their flow.
//! - **Confidence and occlusion** of the changed pixels are recomputed with the Good flow's rule
//!   (`consistency_with`; `FlowOpts::good().occ`, the strict round trip, was the
//!   plain one) when the structure images are given; the rest keep theirs.
//!
//! Strength 0 returns the field unchanged, bit for bit.

use effectcraft_track::Plane;
use effectcraft_track::fit::{Model, least_squares, ransac};
pub use effectcraft_track::solve::Homography;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::consistency::consistency_with;
use crate::field::FlowField;
use crate::matching::Pair;
use crate::segments::{LINE, Segments};
use crate::warp_detect::{Evidence, WarpScore, nearest};

/// Bumped by any change that moves Auto Rigidity's output. 2: [`MATCH_MAX_ANISO`],
/// and a pick must land better than the segment's own flow.
pub const RIGIDITY_VERSION: u32 = 2;

/// A match's affine is a candidate only while its singular values differ by at most
/// this factor (a zoom, a rotation and a pan are 1; the retime bench's `warp-004`, where a
/// background region's match squashed it to 0.69 × along x, was 1.47 and ghosted 40 % more).
pub const MATCH_MAX_ANISO: f64 = 1.3;

/// A line pixel up to this much (px) farther from a replaced segment than from any other moves
/// with it whole ([`feathered`]).
pub const LINE_SLACK: f32 = 2.0;

/// The fits' RANSAC seed (with the segment id).
const SEED: u64 = 0x1280_0001;

/// Auto Rigidity's settings.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RigidOpts {
    /// 0..100 (the effect's `autoRigidity`); 0 = off.
    pub strength: f32,
    /// The blend's width across a segment's border (px).
    pub feather: f32,
    /// An affine fit replaces the similarity when its residual is under this share of it.
    pub margin: f32,
    /// RANSAC's inlier threshold (px).
    pub ransac_px: f32,
}

impl Default for RigidOpts {
    fn default() -> Self {
        RigidOpts { strength: 50.0, feather: 3.0, margin: 0.7, ransac_px: 1.5 }
    }
}

impl RigidOpts {
    /// `strength` with the other defaults.
    pub fn with_strength(strength: f32) -> RigidOpts {
        RigidOpts { strength: if strength.is_finite() { strength.clamp(0.0, 100.0) } else { 0.0 }, ..RigidOpts::default() }
    }

    /// On (a strength above 0).
    pub fn enabled(&self) -> bool {
        self.strength.is_finite() && self.strength > 0.0
    }

    /// The segment score above which a segment is replaced.
    pub fn threshold(&self) -> f32 {
        (1.0 - self.strength.clamp(0.0, 100.0) / 100.0).max(0.1)
    }

    /// Every setting and [`RIGIDITY_VERSION`] as `(name, bits)` (cache keys).
    pub fn fields(&self) -> Vec<(&'static str, u64)> {
        let f = |v: f32| u64::from(v.to_bits());
        vec![
            ("version", u64::from(RIGIDITY_VERSION)),
            ("strength", f(self.strength)),
            ("feather", f(self.feather)),
            ("margin", f(self.margin)),
            ("ransacPx", f(self.ransac_px)),
        ]
    }

    /// FNV-1a 64 of [`fields`](Self::fields).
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

/// Where a replaced segment's motion came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fit {
    /// A similarity fitted to its flow.
    Similarity,
    /// An affine fitted to its flow.
    Affine,
    /// Its match's affine.
    Match,
    /// The global motion (a dragged background segment).
    Global,
}

/// One replaced segment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fixed {
    /// A's segment id.
    pub id: u32,
    pub fit: Fit,
    /// Its motion A → B.
    pub h: Homography,
}

/// The pixels of `ids` (A's labels), each id's in scan order.
fn pixels_of(labels: &[u32], ids: &[u32]) -> Vec<Vec<usize>> {
    let mut slot = std::collections::HashMap::new();
    for (k, id) in ids.iter().enumerate() {
        slot.insert(*id, k);
    }
    let mut out = vec![vec![]; ids.len()];
    for (i, l) in labels.iter().enumerate() {
        if let Some(k) = slot.get(l) {
            out[*k].push(i);
        }
    }
    out
}

#[inline]
fn centre(i: usize, w: usize) -> [f64; 2] {
    [(i % w) as f64 + 0.5, (i / w) as f64 + 0.5]
}

/// The share of `px` (A's pixels) that `m` lands outside B's segment `seg` (2 px tolerance; landings
/// outside the frame not counted).
fn miss_under(px: &[usize], w: usize, h: usize, sb: &Segments, seg: u32, land: impl Fn(usize) -> [f64; 2] + Sync) -> f32 {
    let (landed, miss) = px
        .par_iter()
        .map(|&i| {
            let q = land(i);
            if !((0.0..w as f64).contains(&q[0]) && (0.0..h as f64).contains(&q[1])) {
                return (0u64, 0u64);
            }
            let (cx, cy) = (q[0].floor() as i64, q[1].floor() as i64);
            let hit = (-2i64..=2).any(|dy| {
                (-2i64..=2).any(|dx| {
                    let (x, y) = (cx + dx, cy + dy);
                    x >= 0 && y >= 0 && x < w as i64 && y < h as i64 && sb.labels[y as usize * w + x as usize] == seg
                })
            });
            (1, u64::from(!hit))
        })
        .reduce(|| (0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
    if landed == 0 { 1.0 } else { (miss as f64 / landed as f64) as f32 }
}

/// The fit to segment pixels `px`'s own flow (see the module docs).
fn flow_fit(f: &FlowField, px: &[usize], id: u32, opts: &RigidOpts) -> Option<(Fit, Homography)> {
    let w = f.w;
    let k = px.len().div_ceil(2048).max(1);
    let (src, dst): (Vec<[f64; 2]>, Vec<[f64; 2]>) = px
        .iter()
        .step_by(k)
        .filter_map(|&i| {
            let v = f.fw[i];
            let p = centre(i, w);
            (v[0].is_finite() && v[1].is_finite()).then(|| (p, [p[0] + f64::from(v[0]), p[1] + f64::from(v[1])]))
        })
        .unzip();
    if src.len() < 8 {
        return None;
    }
    let fit = ransac(Model::Similarity, &src, &dst, f64::from(opts.ransac_px), 200, SEED ^ u64::from(id))?;
    if fit.inlier_count() < 8 || fit.inlier_count() * 10 < src.len() * 3 {
        return None;
    }
    let (s2, d2): (Vec<[f64; 2]>, Vec<[f64; 2]>) = src.iter().zip(&dst).zip(&fit.inliers).filter(|(_, k)| **k).map(|((p, q), _)| (*p, *q)).unzip();
    let rms = |m: &Homography| -> f64 {
        let e: f64 = s2
            .iter()
            .zip(&d2)
            .map(|(p, q)| {
                let r = m.apply(*p);
                (r[0] - q[0]).powi(2) + (r[1] - q[1]).powi(2)
            })
            .sum();
        (e / s2.len().max(1) as f64).sqrt()
    };
    let sim = least_squares(Model::Similarity, &s2, &d2).unwrap_or(fit.h);
    match least_squares(Model::Affine, &s2, &d2) {
        Some(aff) if rms(&aff) < f64::from(opts.margin) * rms(&sim) => Some((Fit::Affine, aff)),
        _ => Some((Fit::Similarity, sim)),
    }
}

/// The motion of match `a` → `b` from their moments (`anchors::fit`) as a homography.
fn match_fit(sa: &Segments, sb: &Segments, a: u32, b: u32) -> Option<Homography> {
    let (ga, gb) = (sa.segments.get(a as usize)?, sb.segments.get(b as usize)?);
    let m = crate::anchors::fit(ga, gb);
    let (ca, cb) = (ga.centroid, gb.centroid);
    let t = [cb[0] - (m[0] * ca[0] + m[1] * ca[1]), cb[1] - (m[2] * ca[0] + m[3] * ca[1])];
    let h = Homography([[m[0], m[1], t[0]], [m[2], m[3], t[1]], [0.0, 0.0, 1.0]]);
    (h.0.iter().flatten().all(|v| v.is_finite()) && anisotropy([m[0], m[1], m[2], m[3]]) <= MATCH_MAX_ANISO).then_some(h)
}

/// The ratio of the larger to the smaller singular value of the 2 × 2 matrix
/// `[a, b; c, d]` (infinite when singular or not finite).
pub fn anisotropy(m: [f64; 4]) -> f64 {
    let [a, b, c, d] = m;
    // σ₁,₂ = (√((a+d)² + (c−b)²) ± √((a−d)² + (b+c)²)) / 2.
    let (p, q) = (((a + d).powi(2) + (c - b).powi(2)).sqrt(), ((a - d).powi(2) + (b + c).powi(2)).sqrt());
    let (hi, lo) = ((p + q) / 2.0, (p - q).abs() / 2.0);
    if lo > 1e-12 && hi.is_finite() { hi / lo } else { f64::INFINITY }
}

/// The blend weight and model slot of every pixel of one side (`owner`: each pixel's slot,
/// `u32::MAX` none; `rank`: per slot, lower first where a line is shared): 1 in an owner; a line
/// pixel within [`LINE_SLACK`] px of the nearest owner's distance goes to the best-ranked of those
/// owners, whole while it is at most [`LINE_SLACK`] px farther from it than from any other
/// segment's pixel (the stroke's centre line moves as one, and a line between two replaced
/// segments belongs to one of them), then falling linearly over `feather` px more (the seam runs
/// on the stroke's far side); 0 elsewhere.
pub fn feathered(owner: &[u32], labels: &[u32], rank: &[u32], w: usize, h: usize, feather: f32) -> Vec<(f32, u32)> {
    let n = w * h;
    if owner.len() != n || labels.len() != n {
        return vec![(0.0, u32::MAX); n];
    }
    let feather = feather.max(1e-3);
    let slots = owner.iter().filter(|o| **o != u32::MAX).map(|o| *o as usize + 1).max().unwrap_or(0);
    // Per slot: the distance of every pixel to it.
    let per: Vec<Vec<f32>> = (0..slots as u32).into_par_iter().map(|k| nearest(&owner.iter().map(|o| *o == k).collect::<Vec<bool>>(), w, h).0).collect();
    let (other, _) = nearest(&(0..n).map(|i| owner[i] == u32::MAX && labels[i] != LINE).collect::<Vec<bool>>(), w, h);
    let rank_of = |k: usize| rank.get(k).copied().unwrap_or(u32::MAX);
    (0..n)
        .into_par_iter()
        .map(|i| {
            if owner[i] != u32::MAX {
                return (1.0, owner[i]);
            }
            if labels[i] != LINE || slots == 0 {
                return (0.0, u32::MAX);
            }
            let best = per.iter().map(|d| d[i]).fold(f32::INFINITY, f32::min);
            if !best.is_finite() || best > other[i] + LINE_SLACK + feather {
                return (0.0, u32::MAX);
            }
            let Some(k) = (0..slots).filter(|k| per[*k][i] <= best + LINE_SLACK).min_by_key(|k| (rank_of(*k), *k)) else { return (0.0, u32::MAX) };
            let a = (1.0 - (per[k][i] - other[i] - LINE_SLACK).max(0.0) / feather).clamp(0.0, 1.0);
            (a, k as u32)
        })
        .collect()
}

/// The feathered replacement (the CPU reference of the GPU's `ofl_rigid`): pixel `i` of `v` (a
/// `w`-wide grid) blended toward `M p − p` of its slot's model by its weight (`wts`, [`feathered`]);
/// a weight of 0, no slot or no model keeps the vector. In f32 from the model's f64 matrix, as on
/// the GPU.
pub fn replace(v: &[[f32; 2]], w: usize, wts: &[(f32, u32)], models: &[Option<Homography>]) -> Vec<[f32; 2]> {
    if wts.len() != v.len() || w == 0 {
        return v.to_vec();
    }
    let m32: Vec<Option<[f32; 9]>> = models.iter().map(|m| m.map(|m| std::array::from_fn(|k| m.0[k / 3][k % 3] as f32))).collect();
    (0..v.len())
        .into_par_iter()
        .map(|i| {
            let (a, k) = wts[i];
            let Some(Some(m)) = (a > 0.0).then(|| m32.get(k as usize).copied().flatten()) else { return v[i] };
            let (px, py) = ((i % w) as f32 + 0.5, (i / w) as f32 + 0.5);
            let d = m[6] * px + m[7] * py + m[8];
            let d = if d.abs() < 1e-12 { 1e-12 } else { d };
            let t = [(m[0] * px + m[1] * py + m[2]) / d - px, (m[3] * px + m[4] * py + m[5]) / d - py];
            if !(t[0].is_finite() && t[1].is_finite()) {
                return v[i];
            }
            [v[i][0] + a * (t[0] - v[i][0]), v[i][1] + a * (t[1] - v[i][1])]
        })
        .collect()
}

/// Auto Rigidity on `f` (A → B, on A's grid; `bw` on B's) with A's and B's segments, the matched
/// `pairs`, the detector's evidence `ev` and scores `ws` of this field, and `opts`; `planes` (the
/// structure images and their weights) refresh the changed pixels' confidence and occlusion. The
/// new field and the replaced segments (none: `f` unchanged, bit for bit).
#[allow(clippy::too_many_arguments)] // the detector's inputs and outputs, as `warp_detect::detect` takes them
pub fn auto_rigidity(
    f: &FlowField,
    sa: &Segments,
    sb: &Segments,
    pairs: &[Pair],
    ev: &Evidence,
    ws: &WarpScore,
    opts: &RigidOpts,
    planes: Option<(&Plane, &Plane, &[f32])>,
) -> (FlowField, Vec<Fixed>) {
    let (w, h) = (f.w, f.h);
    let n = w * h;
    let ok = n > 0 && f.fw.len() == n && f.bw.len() == n && sa.labels.len() == n && sb.labels.len() == n && (sa.w, sa.h) == (w, h) && (sb.w, sb.h) == (w, h);
    if !opts.enabled() || !ok {
        return (f.clone(), vec![]);
    }
    let thr = opts.threshold();
    let flagged: Vec<&crate::warp_detect::SegWarp> = ws.segments.iter().filter(|s| s.score > thr).collect();
    if flagged.is_empty() {
        return (f.clone(), vec![]);
    }
    let ids: Vec<u32> = flagged.iter().map(|s| s.id).collect();
    let px = pixels_of(&sa.labels, &ids);
    let mut fixed: Vec<(Fixed, Option<u32>)> = vec![];
    for (s, px) in flagged.iter().zip(&px) {
        if px.is_empty() {
            continue;
        }
        let dragged = s.background && s.drag >= s.fold.max(s.shear).max(s.deform);
        if dragged && s.matched.is_none() {
            fixed.push((Fixed { id: s.id, fit: Fit::Global, h: ev.motion }, None));
            continue;
        }
        let mut cands: Vec<(Fit, Homography)> = vec![];
        if let Some(c) = flow_fit(f, px, s.id, opts) {
            cands.push(c);
        }
        if let Some(m) = s.matched
            && let Some(hm) = match_fit(sa, sb, s.id, m)
        {
            cands.push((Fit::Match, hm));
        }
        // A background-like segment may be one the camera moves (its match decides).
        if s.background {
            cands.push((Fit::Global, ev.motion));
        }
        let pick = match s.matched {
            Some(m) => {
                let scored: Vec<(f32, (Fit, Homography))> = cands.into_iter().map(|c| (miss_under(px, w, h, sb, m, |i| c.1.apply(centre(i, w))), c)).collect();
                // The fewest misses (a near tie, within 1 %, keeps the earlier: the flow's own fit).
                let mut best: Option<(f32, (Fit, Homography))> = None;
                for c in scored {
                    if best.as_ref().is_none_or(|b| c.0 < b.0 - 0.01) {
                        best = Some(c);
                    }
                }
                best.filter(|b| b.0 < s.miss).map(|b| b.1)
            }
            None => cands.into_iter().next(),
        };
        if let Some((fit, hm)) = pick {
            fixed.push((Fixed { id: s.id, fit, h: hm }, s.matched));
        }
    }
    if fixed.is_empty() {
        return (f.clone(), vec![]);
    }
    // Owners: A's pixels of each replaced segment; B's of its match (or, unmatched, those whose
    // backward vector lands in it and belong to no other match).
    let slot_a: std::collections::HashMap<u32, u32> = fixed.iter().enumerate().map(|(k, (x, _))| (x.id, k as u32)).collect();
    let slot_b: std::collections::HashMap<u32, u32> = fixed.iter().enumerate().filter_map(|(k, (_, m))| m.map(|m| (m, k as u32))).collect();
    let matched_b: std::collections::HashSet<u32> = pairs.iter().map(|p| p.b).collect();
    let owner_a: Vec<u32> = sa.labels.iter().map(|l| slot_a.get(l).copied().unwrap_or(u32::MAX)).collect();
    let owner_b: Vec<u32> = (0..n)
        .into_par_iter()
        .map(|j| {
            let l = sb.labels[j];
            if let Some(k) = slot_b.get(&l) {
                return *k;
            }
            if l == LINE || matched_b.contains(&l) {
                return u32::MAX;
            }
            let p = centre(j, w);
            let v = f.bw[j];
            let (x, y) = ((p[0] + f64::from(v[0])).floor(), (p[1] + f64::from(v[1])).floor());
            if !(x >= 0.0 && y >= 0.0 && x < w as f64 && y < h as f64) {
                return u32::MAX;
            }
            match slot_a.get(&sa.labels[y as usize * w + x as usize]) {
                Some(k) if fixed.get(*k as usize).is_some_and(|(_, m)| m.is_none()) => *k,
                _ => u32::MAX,
            }
        })
        .collect();
    let models: Vec<Option<Homography>> = fixed.iter().map(|(x, _)| Some(x.h)).collect();
    let inverses: Vec<Option<Homography>> = fixed.iter().map(|(x, _)| x.h.inverse()).collect();
    // A line two replaced segments share goes to the foreground one, then the worse warped.
    let mut order: Vec<usize> = (0..fixed.len()).collect();
    let score_of = |id: u32| ws.segments.iter().find(|x| x.id == id).map_or((true, 0.0), |x| (x.background, x.score));
    order.sort_by(|a, b| {
        let ((ba, sa_), (bb, sb_)) = (score_of(fixed[*a].0.id), score_of(fixed[*b].0.id));
        ba.cmp(&bb).then(sb_.total_cmp(&sa_)).then(a.cmp(b))
    });
    let mut rank = vec![0u32; fixed.len()];
    for (r, k) in order.into_iter().enumerate() {
        rank[k] = r as u32;
    }
    let (wa, wb) = rayon::join(|| feathered(&owner_a, &sa.labels, &rank, w, h, opts.feather), || feathered(&owner_b, &sb.labels, &rank, w, h, opts.feather));
    let mut g = f.clone();
    g.fw = replace(&f.fw, w, &wa, &models);
    g.bw = replace(&f.bw, w, &wb, &inverses);
    if let Some((pa, pb, weights)) = planes {
        let mut c = g.clone();
        // The Good flow's occlusion rule (the strict round trip for every prep).
        consistency_with(pa, pb, weights, &mut c, &crate::FlowOpts::good().occ);
        let sized = |v: &FlowField| v.conf.len() == n && v.conf_bw.len() == n && v.occ_fw.len() == n && v.occ_bw.len() == n;
        if sized(&c) && sized(&g) {
            for i in 0..n {
                if wa[i].0 > 0.0 {
                    g.conf[i] = c.conf[i];
                    g.occ_fw[i] = c.occ_fw[i];
                }
                if wb[i].0 > 0.0 {
                    g.conf_bw[i] = c.conf_bw[i];
                    g.occ_bw[i] = c.occ_bw[i];
                }
            }
        }
    }
    (g, fixed.into_iter().map(|(x, _)| x).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matching::tests::{at as seg_at, cel_frame};
    use crate::segments::{CelOpts, cel};
    use crate::warp_detect::tests::{BG, BLUE, field, post_scene, run, torn_scene};
    use crate::warp_detect::{WarpOpts, detect};
    use effectcraft_raster::Image;

    fn fix(a: &crate::segments::Cel, b: &crate::segments::Cel, f: &FlowField, opts: &RigidOpts) -> (FlowField, Vec<Fixed>, f32, f32) {
        let (ev, s, pairs) = run(a, b, f);
        let (g, fixed) = auto_rigidity(f, &a.segments, &b.segments, &pairs, &ev, &s, opts, None);
        let (_, after) = detect(&g, &a.segments, &b.segments, &pairs, &a.lines.binary, &WarpOpts::default());
        (g, fixed, s.score, after.score)
    }

    /// The hard scenes (a torn cel, a post bending with a passing cel): Auto Rigidity at its default
    /// halves the pair's warp score at least, by the match for the torn cel and the global motion for
    /// the post.
    #[test]
    fn auto_rigidity_lowers_the_warp_score() {
        let (ca, cb, torn, _) = torn_scene();
        let (g, fixed, before, after) = fix(&ca, &cb, &torn, &RigidOpts::default());
        assert!(before > 0.5 && after <= 0.5 * before, "torn: {before} → {after} ({fixed:?})");
        let cel = seg_at(&ca.segments, 200, 180);
        assert!(fixed.iter().any(|x| x.id == cel && x.fit == Fit::Match), "{fixed:?}");
        let w = g.w;
        let v = g.fw[200 * w + 200];
        assert!((v[0] - 80.0).abs() < 2.0 && v[1].abs() < 2.0, "the cel's lower part jumps with it: {v:?}");
        assert_eq!(g.fw[10 * w + 10], torn.fw[10 * w + 10], "the background keeps its flow");
        let (ca, cb, post, _) = post_scene();
        let (g, fixed, before, after) = fix(&ca, &cb, &post, &RigidOpts::default());
        assert!(before > 0.5 && after <= 0.5 * before, "post: {before} → {after} ({fixed:?})");
        let p = seg_at(&ca.segments, 200, 120);
        assert!(fixed.iter().any(|x| x.id == p), "{fixed:?}");
        assert!(g.fw[70 * g.w + 200][0].abs() < 0.5, "the post stands still: {:?}", g.fw[70 * g.w + 200]);
    }

    /// Strength 0 gives the field back bit for bit; so does a pair nothing is flagged in.
    #[test]
    fn zero_strength_is_bit_identical() {
        let (ca, cb, torn, rigid) = torn_scene();
        let (g, fixed, ..) = fix(&ca, &cb, &torn, &RigidOpts::with_strength(0.0));
        assert!(fixed.is_empty());
        assert_eq!(g, torn);
        let (g, fixed, ..) = fix(&ca, &cb, &rigid, &RigidOpts::default());
        assert!(fixed.is_empty(), "{fixed:?}");
        assert_eq!(g, rigid);
        assert_eq!(RigidOpts::with_strength(50.0).threshold(), 0.5);
        assert_eq!(RigidOpts::with_strength(100.0).threshold(), 0.1);
        assert!(!RigidOpts::with_strength(f32::NAN).enabled());
        assert_ne!(RigidOpts::default().hash(), RigidOpts::with_strength(60.0).hash());
    }

    /// A segment that really deforms (a ground-truth wave across a cel, B drawn through it) scores
    /// below the default threshold and keeps its flow.
    #[test]
    fn a_real_deformation_is_left_alone() {
        let (w, h) = (320usize, 240usize);
        let a = cel_frame(w as u32, h as u32, BG, &[([160.0, 120.0, 70.0, 50.0, 0.0], BLUE)]);
        let wave = |x: f64| 6.0 * (std::f64::consts::TAU * x / 80.0).sin();
        let inside = |x: f64, y: f64| (x - 160.0).hypot((y - 120.0) * 70.0 / 50.0) < 75.0;
        // B: the cel drawn through the wave (each pixel samples A where the wave brings it from).
        let mut b = Image::filled(w as u32, h as u32, [BG[0], BG[1], BG[2], 1.0]);
        for y in 0..h {
            for x in 0..w {
                let (px, py) = (x as f64 + 0.5, y as f64 + 0.5);
                let sy = py - wave(px);
                if inside(px, sy) {
                    b.set(x as u32, y as u32, a.sample_bilinear_clamped(px, sy));
                }
            }
        }
        let (ca, cb) = (cel(&a, &CelOpts::default()), cel(&b, &CelOpts::default()));
        let f = field(
            w,
            h,
            |i| {
                let (x, y) = ((i % w) as f64 + 0.5, (i / w) as f64 + 0.5);
                if inside(x, y) { [0.0, wave(x) as f32] } else { [0.0; 2] }
            },
            |i| {
                let (x, y) = ((i % w) as f64 + 0.5, (i / w) as f64 + 0.5);
                if inside(x, y - wave(x)) { [0.0, -wave(x) as f32] } else { [0.0; 2] }
            },
        );
        let (g, fixed, before, _) = fix(&ca, &cb, &f, &RigidOpts::default());
        let cel_id = seg_at(&ca.segments, 160, 120);
        let (_, s, _) = run(&ca, &cb, &f);
        let c = s.segments.iter().find(|x| x.id == cel_id).cloned().unwrap_or_default();
        assert!(c.matched.is_some() && c.score < RigidOpts::default().threshold(), "the wave scores {} ({c:?})", c.score);
        assert!(c.residual > 2.0, "the wave isn't affine: {c:?}");
        assert!(fixed.is_empty() && g == f, "left alone (pair {before}, {fixed:?})");
    }

    /// A replaced segment's outline moves with it whole (the torn cel's line pixels all jump), the
    /// background beyond keeps its flow; across a wide line the motion falls over the feather past
    /// [`LINE_SLACK`], and a thin line two replaced segments share goes to the better-ranked one.
    #[test]
    fn the_replacement_is_feathered_on_the_lines() {
        let (ca, cb, torn, _) = torn_scene();
        let (g, ..) = fix(&ca, &cb, &torn, &RigidOpts::default());
        let w = g.w;
        // Row 200 crosses the cel's outline on the left (x ≈ 160).
        let line: Vec<usize> = (120..200).filter(|x| ca.segments.labels[200 * w + x] == LINE).collect();
        assert!(!line.is_empty());
        assert!(line.iter().all(|x| (g.fw[200 * w + x][0] - 80.0).abs() < 1e-3), "{:?}", line.iter().map(|x| g.fw[200 * w + x]).collect::<Vec<_>>());
        let outside = line.first().map_or(0, |x| x.saturating_sub(4));
        assert_eq!(g.fw[200 * w + outside], torn.fw[200 * w + outside], "the background beyond the line keeps its flow");
        // One row: slot 0 at x 0..5, a line 5..15, another segment 15..20.
        let n = 20;
        let owner: Vec<u32> = (0..n).map(|x| if x < 5 { 0 } else { u32::MAX }).collect();
        let labels: Vec<u32> = (0..n)
            .map(|x| {
                if (5..15).contains(&x) {
                    LINE
                } else if x < 5 {
                    0
                } else {
                    1
                }
            })
            .collect();
        let a = feathered(&owner, &labels, &[0], n, 1, 3.0);
        assert_eq!(a[10], (1.0, 0));
        assert!((a[11].0 - 2.0 / 3.0).abs() < 1e-6 && a[12].0 == 0.0 && a[13].0 == 0.0 && a[17].0 == 0.0, "{a:?}");
        // Two owners either side of a 3 px line: all of it goes to the better rank.
        let owner: Vec<u32> = (0..n)
            .map(|x| {
                if x < 9 {
                    0
                } else if x >= 12 {
                    1
                } else {
                    u32::MAX
                }
            })
            .collect();
        let labels: Vec<u32> = (0..n).map(|x| if (9..12).contains(&x) { LINE } else { u32::from(x >= 12) }).collect();
        let a = feathered(&owner, &labels, &[1, 0], n, 1, 3.0);
        assert!((9..12).all(|x| a[x] == (1.0, 1)), "{a:?}");
        let a = feathered(&owner, &labels, &[0, 1], n, 1, 3.0);
        assert!((9..12).all(|x| a[x] == (1.0, 0)), "{a:?}");
    }
}

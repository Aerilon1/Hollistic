//! **Warp Fix** (FLOW §4.4): a bad warp is fixed
//! by naming a region and what it should do, not by tracing it.
//!
//! - **The model** ([`Fix`], [`Fixes`]): a few seed points on one drawing ([`Seed`], source pixels;
//!   `add` seeds pick a segment, the others take one away), a [`Behaviour`], an optional trimmed
//!   range of drawings and pins. Serialised to JSON (behaviours by name; an unknown name
//!   loads as Hold with a warning; [`FIXES_FORMAT`] checked). User data: Flow Retime keeps it in a
//!   hidden parameter and every change is an undoable command.
//! - **Resolution** ([`resolve`]): at use time the seeds pick segments of the seed drawing's
//!   current labels (`add` seeds union theirs, the others subtract; a seed on a `LINE` pixel takes
//!   the nearest segment within [`SEED_REACH`] px). Only points are stored, so a re-analysis
//!   (another Tracking Prep, other cel settings) re-resolves to the same subject.
//! - **Propagation** ([`propagate`], [`carry`]): from the seed drawing forward and backward
//!   through the segment matches: the region in the next drawing is the segments its
//!   segments matched. It stops at a cut, when the matched area falls below [`MIN_AREA_SHARE`] of
//!   the region's or the matches' confidence below [`MIN_CONFIDENCE`], at the trimmed range, or
//!   after [`MAX_SPAN`] drawings. [`covered_pairs`]: the drawing pairs it then covers.
//! - **Behaviours on a pair** ([`apply`], both directions, A's region on the forward field and B's
//!   on the backward one): Follow camera = the pair's global homography (`field_motion`); Rigid /
//!   Affine = a similarity / affine fitted (RANSAC, then least squares on the inliers) to the
//!   region's correspondences (its matched segments' centroids and its flow samples with
//!   confidence ≥ [`FixOpts::min_conf`]); Exclude = the region can't pull its neighbours: the
//!   pixels around it (within [`FixOpts::band`] px) are filled from farther out (pull-push) and
//!   refined again with the region cut out of the smoothness, while the region keeps its own
//!   flow. The replacements are feathered across the border with Auto Rigidity's code
//!   ([`crate::rigidity::feathered`]); fixes run after Auto Rigidity, in list order (a later fix
//!   wins). Hold and Cross-fade change no flow: their [`mask`] (both drawings' region pixels,
//!   feathered) shows the nearer drawing / the two drawings cross-faded in the in-between.
//!
//! **Soft** (the region's as-rigid-as-possible deformation by the same
//! correspondences, [`crate::arap`], each side its own) and **In front** / **Behind** ([`depth`]:
//! the region's splat z raised / lowered past any confidence term, both sides, so its pixels win /
//! lose wherever they overlap others; no flow change).
//!
//! The viewer tool's model: **match overrides** ([`MatchOverride`], a segment of one
//! drawing named as the match of one of the next: [`with_overrides`], used by propagation and the
//! fits) and **Grow** ([`grow`]: the neighbours that move with the selection).
//!
//! **pins** ([`Pin`], [`crate::pins`]): Rigid / Affine / Soft take a pair's pins
//! into their fit ([`apply_pinned`]); a fix with no region (a pin-only fix) corrects the flow
//! locally around its pins. The **loose outline** ([`Fix::outline`], [`crate::outline`]): a stroke
//! whose segments join the seeds' and whose free part the render adds on the stroke's pairs.
//!
//! [`FIX_VERSION`] moves every cached field and frame made with a fix.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use effectcraft_raster::Image;
use effectcraft_track::Plane;
use effectcraft_track::fit::{Model, least_squares, ransac};
pub use effectcraft_track::solve::Homography;
use rayon::prelude::*;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::consistency::{OccOpts, consistency_with};
use crate::field::FlowField;
use crate::matching::Pair;
use crate::pins::{self, PinPx};
use crate::pyramid::Level;
use crate::refine::{RefineOpts, refine};
use crate::regions::RegionMask;
use crate::rigidity::{feathered, replace};
use crate::segments::{LINE, Segments};
use crate::warp_detect::{field_motion, nearest};

/// Bumped by any change that moves what a fix does to a pair (cache keys).
pub const FIX_VERSION: u32 = 1;

/// The JSON's format; a later one isn't read (its fixes are ignored, the header says why).
pub const FIXES_FORMAT: u32 = 1;

/// A seed on a line pixel takes the nearest segment within this many pixels.
pub const SEED_REACH: i64 = 24;

/// Propagation stops where less of the region's area than this matched …
pub const MIN_AREA_SHARE: f32 = 0.5;

/// … or where the matches' confidence (area-weighted `1 − cost / gate`) is lower than this.
pub const MIN_CONFIDENCE: f32 = 0.5;

/// At most this many drawings each way from the seed drawing.
pub const MAX_SPAN: usize = 240;

/// The fits' RANSAC seed (with the fix's hash).
const SEED: u64 = 0x1320_0001;

/// What a fixed region does in its pairs (serialised by name).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Behaviour {
    /// Moves with the camera (the pair's global homography).
    FollowCamera,
    /// Moves as one rigid piece (a similarity).
    Rigid,
    /// Moves as one affine piece.
    Affine,
    /// Shows the nearer drawing in the in-between (a mask).
    Hold,
    /// Cross-fades its two drawings (a mask).
    Crossfade,
    /// Can't pull its neighbours (it keeps its own flow).
    Exclude,
    /// Bends as-rigid-as-possible ([`crate::arap`]).
    Soft,
    /// Wins wherever it overlaps others in the splat.
    InFront,
    /// Loses wherever it overlaps others in the splat.
    Behind,
}

impl Behaviour {
    /// Every behaviour, in the order the names are listed (append only).
    pub const ALL: [Behaviour; 9] = [
        Behaviour::FollowCamera,
        Behaviour::Rigid,
        Behaviour::Affine,
        Behaviour::Hold,
        Behaviour::Crossfade,
        Behaviour::Exclude,
        Behaviour::Soft,
        Behaviour::InFront,
        Behaviour::Behind,
    ];

    /// The name it is stored and commanded by.
    pub fn name(self) -> &'static str {
        match self {
            Behaviour::FollowCamera => "followCamera",
            Behaviour::Rigid => "rigid",
            Behaviour::Affine => "affine",
            Behaviour::Hold => "hold",
            Behaviour::Crossfade => "crossfade",
            Behaviour::Exclude => "exclude",
            Behaviour::Soft => "soft",
            Behaviour::InFront => "inFront",
            Behaviour::Behind => "behind",
        }
    }

    /// The behaviour named `name`.
    pub fn from_name(name: &str) -> Option<Behaviour> {
        Behaviour::ALL.into_iter().find(|b| b.name() == name)
    }

    /// Hold and Cross-fade: a mask over the in-between, no flow change.
    pub fn is_mask(self) -> bool {
        matches!(self, Behaviour::Hold | Behaviour::Crossfade)
    }

    /// In front / Behind: the splat's depth order, no flow change.
    pub fn is_depth(self) -> bool {
        matches!(self, Behaviour::InFront | Behaviour::Behind)
    }

    /// The behaviour changes the pair's flow (what moves the field's key).
    pub fn changes_flow(self) -> bool {
        !self.is_mask() && !self.is_depth()
    }
}

impl Serialize for Behaviour {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(self.name())
    }
}

impl<'de> Deserialize<'de> for Behaviour {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Behaviour, D::Error> {
        let name = String::deserialize(d)?;
        Ok(Behaviour::from_name(&name).unwrap_or_else(|| {
            log::warn!("warp fix: unknown behaviour `{name}`, loaded as hold");
            Behaviour::Hold
        }))
    }
}

fn yes() -> bool {
    true
}

/// A seed point: source pixels of its fix's seed drawing.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Seed {
    pub point: [f32; 2],
    /// Picks its segment (false: takes it away).
    #[serde(default = "yes")]
    pub add: bool,
}

/// A pin: a point of drawing `drawing` (source pixels) that lands at `to` in the next one
/// (the pair is `drawing` and the drawing after it).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Pin {
    pub drawing: i64,
    pub point: [f32; 2],
    pub to: [f32; 2],
}

/// A corrected match: the segment under `a` (drawing `drawing`) matches the one under
/// `b` on the drawing after it (both source pixels).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MatchOverride {
    pub drawing: i64,
    pub a: [f32; 2],
    pub b: [f32; 2],
}

/// One fix.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Fix {
    pub id: u32,
    /// The (virtual) drawing its seeds are on.
    pub seed_drawing: i64,
    pub seeds: Vec<Seed>,
    pub behaviour: Behaviour,
    /// The trimmed range in drawings, both ends included (`None`: as far as it propagates).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub range: Option<(i64, i64)>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pins: Vec<Pin>,
    /// Corrected matches (`matchOverrides`), used by propagation and the fits.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub match_overrides: Vec<MatchOverride>,
    /// A loose outline on the seed drawing (source pixels, a closed stroke).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outline: Option<Vec<[f32; 2]>>,
}

/// FNV-1a 64.
struct Fnv(u64);

impl Fnv {
    fn new() -> Fnv {
        Fnv(0xcbf2_9ce4_8422_2325)
    }
    fn bytes(&mut self, b: &[u8]) {
        for v in b {
            self.0 ^= u64::from(*v);
            self.0 = self.0.wrapping_mul(0x0100_0000_01b3);
        }
    }
    fn u64(&mut self, v: u64) {
        self.bytes(&v.to_le_bytes());
    }
    fn f32(&mut self, v: f32) {
        self.u64(u64::from(v.to_bits()));
    }
    fn str(&mut self, s: &str) {
        self.bytes(s.as_bytes());
        self.bytes(&[0]);
    }
}

impl Fix {
    fn seeds_into(&self, h: &mut Fnv) {
        h.u64(self.seed_drawing as u64);
        h.u64(self.seeds.len() as u64);
        for s in &self.seeds {
            h.f32(s.point[0]);
            h.f32(s.point[1]);
            h.u64(u64::from(s.add));
        }
        // Only when there are some (the keys of fixes without any don't move).
        if !self.match_overrides.is_empty() {
            h.str("matchOverrides");
            h.u64(self.match_overrides.len() as u64);
            for o in &self.match_overrides {
                h.u64(o.drawing as u64);
                for v in o.a.iter().chain(&o.b) {
                    h.f32(*v);
                }
            }
        }
        // Likewise the loose outline.
        if let Some(poly) = &self.outline {
            h.str("outline");
            h.u64(poly.len() as u64);
            for p in poly {
                h.f32(p[0]);
                h.f32(p[1]);
            }
        }
    }

    /// What a pair's solve depends on: the behaviour, the seeds, the pins and [`FIX_VERSION`] (not
    /// the range: it only decides which pairs are covered).
    pub fn hash(&self) -> u64 {
        let mut h = Fnv::new();
        h.str("ec.flow.fix");
        h.u64(u64::from(FIX_VERSION));
        h.str(self.behaviour.name());
        self.seeds_into(&mut h);
        h.u64(self.pins.len() as u64);
        for p in &self.pins {
            h.u64(p.drawing as u64);
            for v in p.point.iter().chain(&p.to) {
                h.f32(*v);
            }
        }
        h.0
    }

    /// What its regions depend on: the seeds and the range.
    pub fn region_hash(&self) -> u64 {
        let mut h = Fnv::new();
        h.str("ec.flow.fix.region");
        self.seeds_into(&mut h);
        match self.range {
            Some((a, b)) => {
                h.u64(1);
                h.u64(a as u64);
                h.u64(b as u64);
            }
            None => h.u64(0),
        }
        h.0
    }
}

/// A Flow Retime instance's fixes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Fixes {
    pub version: u32,
    #[serde(default)]
    pub list: Vec<Fix>,
}

impl Default for Fixes {
    fn default() -> Self {
        Fixes { version: FIXES_FORMAT, list: vec![] }
    }
}

impl Fixes {
    /// The fixes stored as `json` (empty: none). `Err`: not readable, or a format this build
    /// doesn't know.
    pub fn parse(json: &str) -> Result<Fixes, String> {
        if json.trim().is_empty() {
            return Ok(Fixes::default());
        }
        let f: Fixes = serde_json::from_str(json).map_err(|e| format!("warp fixes: {e}"))?;
        if f.version == 0 || f.version > FIXES_FORMAT {
            return Err(format!("warp fixes of format {} (this build reads format {FIXES_FORMAT})", f.version));
        }
        Ok(f)
    }

    /// The JSON they are stored as.
    pub fn to_json(&self) -> String {
        serde_json::to_string(self).unwrap_or_default()
    }

    /// The id a new fix gets.
    pub fn next_id(&self) -> u32 {
        self.list.iter().map(|f| f.id).max().map_or(1, |m| m.saturating_add(1))
    }

    /// The fix with id `id`.
    pub fn get(&self, id: u32) -> Option<&Fix> {
        self.list.iter().find(|f| f.id == id)
    }
}

// ---------------------------------------------------------------- resolution

/// The segment of `seg` at `p` (its grid's pixels); on a line pixel the nearest segment within
/// [`SEED_REACH`] px (the lowest index on a tie). `None`: outside the grid or no segment near.
pub fn segment_at(seg: &Segments, p: [f32; 2]) -> Option<u32> {
    let (w, h) = (seg.w as i64, seg.h as i64);
    if !(p[0].is_finite() && p[1].is_finite()) || w == 0 || seg.labels.len() != (w * h) as usize {
        return None;
    }
    let (x, y) = (p[0].floor() as i64, p[1].floor() as i64);
    if x < 0 || y < 0 || x >= w || y >= h {
        return None;
    }
    let at = |x: i64, y: i64| seg.labels[(y * w + x) as usize];
    if at(x, y) != LINE {
        return Some(at(x, y));
    }
    let mut best: Option<(i64, i64)> = None;
    for dy in -SEED_REACH..=SEED_REACH {
        for dx in -SEED_REACH..=SEED_REACH {
            let (nx, ny) = (x + dx, y + dy);
            let d2 = dx * dx + dy * dy;
            if nx < 0 || ny < 0 || nx >= w || ny >= h || d2 > SEED_REACH * SEED_REACH || at(nx, ny) == LINE {
                continue;
            }
            let i = ny * w + nx;
            if best.is_none_or(|b| (d2, i) < b) {
                best = Some((d2, i));
            }
        }
    }
    best.map(|(_, i)| seg.labels[i as usize])
}

/// The segments `seeds` pick in `seg` (seed points times `scale` are `seg`'s pixels): the `add`
/// seeds' segments without the others', ascending.
pub fn resolve(seg: &Segments, seeds: &[Seed], scale: [f32; 2]) -> Vec<u32> {
    let (mut add, mut sub) = (BTreeSet::new(), BTreeSet::new());
    for s in seeds {
        if let Some(id) = segment_at(seg, [s.point[0] * scale[0], s.point[1] * scale[1]]) {
            if s.add {
                add.insert(id);
            } else {
                sub.insert(id);
            }
        }
    }
    add.difference(&sub).copied().collect()
}

// ---------------------------------------------------------------- propagation

/// A region carried from one drawing to the next ([`carry`]).
#[derive(Clone, Debug, PartialEq)]
pub struct Carried {
    /// Its segments in the next drawing, ascending.
    pub region: Vec<u32>,
    /// The share of the region's area that matched.
    pub area_share: f32,
    /// The matches' confidence, area-weighted `1 − cost / gate`.
    pub confidence: f32,
}

/// `region` (segments of `sa`) carried into `sb` by the matched `pairs` (A → B, `gate`: the
/// matching's gate).
pub fn carry(sa: &Segments, sb: &Segments, pairs: &[Pair], gate: f32, region: &[u32]) -> Carried {
    let area = |id: u32| sa.segments.get(id as usize).map_or(0.0, |g| f64::from(g.area));
    let set: HashSet<u32> = region.iter().copied().collect();
    let total: f64 = set.iter().map(|id| area(*id)).sum();
    let gate = f64::from(gate).max(1e-6);
    let (mut out, mut matched, mut conf) = (BTreeSet::new(), 0.0f64, 0.0f64);
    for p in pairs.iter().filter(|p| set.contains(&p.a) && (p.b as usize) < sb.segments.len()) {
        let a = area(p.a);
        out.insert(p.b);
        matched += a;
        conf += a * (1.0 - f64::from(p.cost) / gate).clamp(0.0, 1.0);
    }
    Carried {
        region: out.into_iter().collect(),
        area_share: if total > 0.0 { (matched / total) as f32 } else { 0.0 },
        confidence: if matched > 0.0 { (conf / matched) as f32 } else { 0.0 },
    }
}

/// Each drawing's region, ascending by drawing: `region` on drawing `seed` (one of `drawings`,
/// ascending; else the drawing before it), carried forward and backward by `step(from, to,
/// region)` ([`carry`] on the drawings' segments; `None`: no segments there) until a cut (`c` in
/// `cuts` with `a < c ≤ b` between two drawings), a weak carry ([`MIN_AREA_SHARE`],
/// [`MIN_CONFIDENCE`]), the trimmed `range` or [`MAX_SPAN`] drawings. Empty: an empty region, or
/// a seed drawing outside the range.
pub fn propagate(
    drawings: &[i64],
    seed: i64,
    region: Vec<u32>,
    cuts: &[i64],
    range: Option<(i64, i64)>,
    mut step: impl FnMut(i64, i64, &[u32]) -> Option<Carried>,
) -> Vec<(i64, Vec<u32>)> {
    let Some(k) = drawings.partition_point(|d| *d <= seed).checked_sub(1) else { return vec![] };
    let inside = |d: i64| range.is_none_or(|(lo, hi)| lo <= d && d <= hi);
    if region.is_empty() || !inside(drawings[k]) {
        return vec![];
    }
    let cut = |a: i64, b: i64| cuts.iter().any(|c| a < *c && *c <= b);
    let ok = |c: &Carried| !c.region.is_empty() && c.area_share >= MIN_AREA_SHARE && c.confidence >= MIN_CONFIDENCE;
    let mut fwd = vec![(drawings[k], region.clone())];
    let mut cur = region.clone();
    for j in k + 1..drawings.len().min(k + 1 + MAX_SPAN) {
        let (a, b) = (drawings[j - 1], drawings[j]);
        if !inside(b) || cut(a, b) {
            break;
        }
        match step(a, b, &cur) {
            Some(c) if ok(&c) => {
                fwd.push((b, c.region.clone()));
                cur = c.region;
            }
            _ => break,
        }
    }
    let mut back = vec![];
    let mut cur = region;
    for j in (k.saturating_sub(MAX_SPAN)..k).rev() {
        let (a, b) = (drawings[j + 1], drawings[j]);
        if !inside(b) || cut(b, a) {
            break;
        }
        match step(a, b, &cur) {
            Some(c) if ok(&c) => {
                back.push((b, c.region.clone()));
                cur = c.region;
            }
            _ => break,
        }
    }
    back.reverse();
    back.extend(fwd);
    back
}

/// The drawing pairs `regions` ([`propagate`]'s) cover: each two consecutive drawings.
pub fn covered_pairs(regions: &[(i64, Vec<u32>)]) -> Vec<(i64, i64)> {
    regions.windows(2).map(|w| (w[0].0, w[1].0)).collect()
}

// ---------------------------------------------------------------- the viewer tool

/// `pairs` (the matches of `sa`, drawing `from`, to `sb`, drawing `to`: two
/// consecutive drawings, either order) corrected by `overrides`: an override of the pair (its
/// `drawing` the earlier of the two) matches its two segments (cost 0) in place of whatever either
/// was matched to. `scale`: source pixels to the cels'. An override off every segment is skipped.
pub fn with_overrides(sa: &Segments, sb: &Segments, pairs: &[Pair], overrides: &[MatchOverride], from: i64, to: i64, scale: [f32; 2]) -> Vec<Pair> {
    let mut out = pairs.to_vec();
    let at = |s: &Segments, p: [f32; 2]| segment_at(s, [p[0] * scale[0], p[1] * scale[1]]);
    for o in overrides.iter().filter(|o| o.drawing == from.min(to) && from != to) {
        let (pf, pt) = if from < to { (o.a, o.b) } else { (o.b, o.a) };
        let (Some(a), Some(b)) = (at(sa, pf), at(sb, pt)) else { continue };
        out.retain(|p| p.a != a && p.b != b);
        out.push(Pair { a, b, cost: 0.0 });
    }
    out
}

/// Grow keeps a neighbour whose own motion moves its border with the region within
/// this many pixels of the region's motion (mean over the border) …
pub const GROW_PX: f64 = 1.5;
/// … repeated until nothing joins, at most this many rounds.
pub const GROW_ROUNDS: usize = 50;
/// Two segments border each other across at most this many line pixels.
const BORDER_REACH: usize = 6;

/// The borders of `seg`'s segments: for each two segments that touch or face each
/// other across a line (at most [`BORDER_REACH`] px of it, along a row or a column), the points
/// between them.
pub fn borders(seg: &Segments) -> HashMap<(u32, u32), Vec<[f64; 2]>> {
    let (w, h) = (seg.w, seg.h);
    let mut out: HashMap<(u32, u32), Vec<[f64; 2]>> = HashMap::new();
    if w == 0 || seg.labels.len() != w * h {
        return out;
    }
    for y in 0..h {
        for x in 0..w {
            let l = seg.labels[y * w + x];
            if l == LINE {
                continue;
            }
            for (dx, dy) in [(1usize, 0usize), (0, 1)] {
                for k in 1..=BORDER_REACH {
                    let (nx, ny) = (x + dx * k, y + dy * k);
                    if nx >= w || ny >= h {
                        break;
                    }
                    let m = seg.labels[ny * w + nx];
                    if m == LINE {
                        continue;
                    }
                    // Across a line, or touching (a colour boundary, a shadow on a cel).
                    if m != l {
                        out.entry((l.min(m), l.max(m))).or_default().push([(x + nx) as f64 / 2.0 + 0.5, (y + ny) as f64 / 2.0 + 0.5]);
                    }
                    break;
                }
            }
        }
    }
    out
}

/// The Warp Fix tool's **Grow**: `region` (segments of `sa`) with every segment that
/// borders it ([`borders`]) and whose own match (`pairs`, `sa` → `sb`) moves the border between
/// them as the region's matched motion (an affine fitted to its matched segments' motions) does,
/// within [`GROW_PX`] on average; repeated to a fixed point (at most [`GROW_ROUNDS`] rounds).
/// Ascending. An unmatched neighbour never joins; an unmatched region grows by nothing.
pub fn grow(sa: &Segments, sb: &Segments, pairs: &[Pair], region: &[u32]) -> Vec<u32> {
    let mut set: BTreeSet<u32> = region.iter().copied().filter(|l| *l != LINE).collect();
    if set.is_empty() {
        return vec![];
    }
    let edges = borders(sa);
    let matched: HashMap<u32, u32> = pairs.iter().map(|p| (p.a, p.b)).collect();
    for _ in 0..GROW_ROUNDS {
        let ra: Vec<u32> = set.iter().copied().collect();
        let rb: Vec<u32> = ra.iter().filter_map(|a| matched.get(a).copied()).collect();
        let fx = PairFix { behaviour: Behaviour::Affine, region_a: &ra, region_b: &rb, hash: 0 };
        let (src, dst) = match_correspondences(sa, sb, pairs, &fx);
        let Some(m) = least_squares(Model::Affine, &src, &dst).filter(|m| m.0.iter().flatten().all(|v| v.is_finite())) else { break };
        // Each neighbour's border points with the region.
        let mut near: BTreeMap<u32, Vec<[f64; 2]>> = BTreeMap::new();
        for ((a, b), pts) in &edges {
            let n = match (set.contains(a), set.contains(b)) {
                (true, false) => *b,
                (false, true) => *a,
                _ => continue,
            };
            near.entry(n).or_default().extend(pts.iter().copied());
        }
        let mut joined = false;
        for (n, pts) in near {
            let Some(mn) = matched.get(&n).and_then(|b| match_motion(sa, sb, n, *b)) else { continue };
            let step = pts.len().div_ceil(512).max(1);
            let used: Vec<f64> = pts
                .iter()
                .step_by(step)
                .map(|p| {
                    let (q, r) = (m.apply(*p), mn.apply(*p));
                    (q[0] - r[0]).hypot(q[1] - r[1])
                })
                .collect();
            if !used.is_empty() && used.iter().sum::<f64>() / used.len() as f64 <= GROW_PX {
                set.insert(n);
                joined = true;
            }
        }
        if !joined {
            break;
        }
    }
    set.into_iter().collect()
}

// ---------------------------------------------------------------- behaviours

/// How fixes are applied to a pair.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FixOpts {
    /// The replacement's feather across the region's border (px, on its lines).
    pub feather: f32,
    /// Rigid / Affine fit flow samples with at least this confidence.
    pub min_conf: f32,
    /// Exclude re-solves the pixels within this many px of the region.
    pub band: f32,
    /// The fits' RANSAC inlier threshold (px).
    pub ransac_px: f32,
    /// A region a flow fix moves has at least this confidence (the fix vouches for
    /// its motion: Hold Below Confidence doesn't hold it back to a drawing).
    pub trust: f32,
}

impl Default for FixOpts {
    fn default() -> Self {
        FixOpts { feather: 3.0, min_conf: 0.7, band: 24.0, ransac_px: 1.5, trust: 0.9 }
    }
}

impl FixOpts {
    /// Every setting and [`FIX_VERSION`], FNV-1a 64 (cache keys).
    pub fn hash(&self) -> u64 {
        let mut h = Fnv::new();
        h.str("ec.flow.fixOpts");
        h.u64(u64::from(FIX_VERSION));
        for v in [self.feather, self.min_conf, self.band, self.ransac_px, self.trust] {
            h.f32(v);
        }
        h.0
    }
}

/// One fix on one drawing pair: its behaviour and its segments in the pair's first drawing (the
/// field's A) and second (B).
#[derive(Clone, Copy, Debug)]
pub struct PairFix<'a> {
    pub behaviour: Behaviour,
    pub region_a: &'a [u32],
    pub region_b: &'a [u32],
    /// Its fix's [`Fix::hash`] (the fits' RANSAC seed).
    pub hash: u64,
}

/// What [`apply`] did with one fix.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Applied {
    /// Its index in the fixes given.
    pub index: usize,
    /// Follow camera / Rigid / Affine: the motion A → B its region took.
    pub model: Option<Homography>,
}

/// Slot 0 for the pixels of `labels` in `region`, `u32::MAX` elsewhere.
fn owner(labels: &[u32], region: &[u32]) -> Vec<u32> {
    let set: HashSet<u32> = region.iter().copied().filter(|l| *l != LINE).collect();
    labels.iter().map(|l| if set.contains(l) { 0 } else { u32::MAX }).collect()
}

#[inline]
fn centre(i: usize, w: usize) -> [f64; 2] {
    [(i % w) as f64 + 0.5, (i / w) as f64 + 0.5]
}

/// The correspondences of `fx`'s region: its matched segments' centroids (repeated by area) and
/// its flow samples with confidence at least `opts.min_conf`; A to B, or (`backward`) B to A on
/// the backward field.
fn correspondences(
    f: &FlowField,
    sa: &Segments,
    sb: &Segments,
    pairs: &[Pair],
    fx: &PairFix,
    opts: &FixOpts,
    backward: bool,
) -> (Vec<[f64; 2]>, Vec<[f64; 2]>) {
    let (set_a, set_b): (HashSet<u32>, HashSet<u32>) = (fx.region_a.iter().copied().collect(), fx.region_b.iter().copied().collect());
    let (mut src, mut dst) = (vec![], vec![]);
    for p in pairs.iter().filter(|p| set_a.contains(&p.a) && set_b.contains(&p.b)) {
        let (Some(ga), Some(gb)) = (sa.segments.get(p.a as usize), sb.segments.get(p.b as usize)) else { continue };
        let (from, to) = if backward { (gb, ga) } else { (ga, gb) };
        for _ in 0..(from.area / 256).clamp(1, 64) {
            src.push(from.centroid);
            dst.push(to.centroid);
        }
    }
    let (labels, set, v, conf) = if backward { (&sb.labels, &set_b, &f.bw, &f.conf_bw) } else { (&sa.labels, &set_a, &f.fw, &f.conf) };
    let px: Vec<usize> = (0..labels.len()).filter(|i| set.contains(&labels[*i])).collect();
    for &i in px.iter().step_by(px.len().div_ceil(2048).max(1)) {
        let q = v[i];
        if conf.get(i).is_some_and(|c| *c >= opts.min_conf) && q[0].is_finite() && q[1].is_finite() {
            let p = centre(i, f.w);
            src.push(p);
            dst.push([p[0] + f64::from(q[0]), p[1] + f64::from(q[1])]);
        }
    }
    (src, dst)
}

/// Match `a` → `b`'s motion from their moments (`anchors::fit`, as Auto Rigidity's) as a homography.
fn match_motion(sa: &Segments, sb: &Segments, a: u32, b: u32) -> Option<Homography> {
    let (ga, gb) = (sa.segments.get(a as usize)?, sb.segments.get(b as usize)?);
    let m = crate::anchors::fit(ga, gb);
    let (ca, cb) = (ga.centroid, gb.centroid);
    let t = [cb[0] - (m[0] * ca[0] + m[1] * ca[1]), cb[1] - (m[2] * ca[0] + m[3] * ca[1])];
    let h = Homography([[m[0], m[1], t[0]], [m[2], m[3], t[1]], [0.0, 0.0, 1.0]]);
    h.0.iter().flatten().all(|v| v.is_finite()).then_some(h)
}

/// The region's matched segments' own motions as correspondences: up to 256 pixels
/// of each matched segment of A and where its match's affine takes them.
fn match_correspondences(sa: &Segments, sb: &Segments, pairs: &[Pair], fx: &PairFix) -> (Vec<[f64; 2]>, Vec<[f64; 2]>) {
    let (set_a, set_b): (HashSet<u32>, HashSet<u32>) = (fx.region_a.iter().copied().collect(), fx.region_b.iter().copied().collect());
    let (mut src, mut dst) = (vec![], vec![]);
    for p in pairs.iter().filter(|p| set_a.contains(&p.a) && set_b.contains(&p.b)) {
        let Some(m) = match_motion(sa, sb, p.a, p.b) else { continue };
        let px: Vec<usize> = (0..sa.labels.len()).filter(|i| sa.labels[*i] == p.a).collect();
        for &i in px.iter().step_by(px.len().div_ceil(256).max(1)) {
            let q = centre(i, sa.w);
            src.push(q);
            dst.push(m.apply(q));
        }
    }
    (src, dst)
}

/// The share of the region's pixels of A that `m` lands outside its pixels of B (2 px tolerance;
/// landings outside the frame not counted; 1 when none lands).
fn miss(sa: &Segments, sb: &Segments, fx: &PairFix, m: &Homography) -> f32 {
    miss_by(sa, sb, fx, |p| m.apply(p))
}

/// [`miss`] of any landing `land` (a flow's own: `p + v(p)`).
fn miss_by(sa: &Segments, sb: &Segments, fx: &PairFix, land: impl Fn([f64; 2]) -> [f64; 2]) -> f32 {
    let (set_a, set_b): (HashSet<u32>, HashSet<u32>) = (fx.region_a.iter().copied().collect(), fx.region_b.iter().copied().collect());
    let (w, h) = (sb.w as i64, sb.h as i64);
    let px: Vec<usize> = (0..sa.labels.len()).filter(|i| set_a.contains(&sa.labels[*i])).collect();
    let (mut landed, mut missed) = (0u64, 0u64);
    for &i in px.iter().step_by(px.len().div_ceil(4096).max(1)) {
        let q = land(centre(i, sa.w));
        if !(q[0] >= 0.0 && q[1] >= 0.0 && q[0] < w as f64 && q[1] < h as f64) {
            continue;
        }
        let (cx, cy) = (q[0].floor() as i64, q[1].floor() as i64);
        let hit = (-2i64..=2).any(|dy| {
            (-2i64..=2).any(|dx| {
                let (x, y) = (cx + dx, cy + dy);
                x >= 0 && y >= 0 && x < w && y < h && set_b.contains(&sb.labels[(y * w + x) as usize])
            })
        });
        landed += 1;
        missed += u64::from(!hit);
    }
    if landed == 0 { 1.0 } else { (missed as f64 / landed as f64) as f32 }
}

/// Rigid / Affine's motion of `fx`'s region: `model` fitted to its [`correspondences`] (RANSAC,
/// then least squares on the inliers), or (a flow the region drags
/// fits a wrong motion well) fitted to its matched segments' own motions
/// ([`match_correspondences`]): the one that lands fewer of its pixels outside its region in B (a
/// near tie, within 1 %, keeps the flow's).
fn fit(f: &FlowField, sa: &Segments, sb: &Segments, pairs: &[Pair], fx: &PairFix, model: Model, opts: &FixOpts) -> Option<Homography> {
    let (src, dst) = correspondences(f, sa, sb, pairs, fx, opts, false);
    let flow = (src.len() >= 3).then(|| {
        let robust = ransac(model, &src, &dst, f64::from(opts.ransac_px), 200, SEED ^ fx.hash)
            .filter(|r| r.inlier_count() >= 3 && r.inlier_count() * 10 >= src.len() * 3);
        match robust {
            Some(r) => {
                let (s2, d2): (Vec<[f64; 2]>, Vec<[f64; 2]>) = src.iter().zip(&dst).zip(&r.inliers).filter(|(_, k)| **k).map(|((p, q), _)| (*p, *q)).unzip();
                least_squares(model, &s2, &d2).or(Some(r.h))
            }
            None => least_squares(model, &src, &dst),
        }
    });
    let (ms, md) = match_correspondences(sa, sb, pairs, fx);
    let matched = least_squares(model, &ms, &md);
    let ok = |m: &Homography| m.0.iter().flatten().all(|v| v.is_finite());
    match (flow.flatten().filter(ok), matched.filter(ok)) {
        (Some(a), Some(b)) => Some(if miss(sa, sb, fx, &b) < miss(sa, sb, fx, &a) - 0.01 { b } else { a }),
        (a, b) => a.or(b),
    }
}

/// Soft on one direction's vectors `v` (a `w x h` grid; `owner`: the region's
/// pixels, slot 0; `labels`: that side's): the region's ARAP deformation by the correspondences
/// `src -> dst` ([`crate::arap`]), feathered on its outline. The pixels it changed; `None`: no mesh
/// or too few handles.
#[allow(clippy::too_many_arguments)] // one side of a pair, as `exclude` takes it, and its handles
fn soft(v: &mut Vec<[f32; 2]>, owner: &[u32], labels: &[u32], w: usize, h: usize, src: &[[f64; 2]], dst: &[[f64; 2]], opts: &FixOpts) -> Option<Vec<bool>> {
    let inside: Vec<bool> = owner.iter().map(|o| *o != u32::MAX).collect();
    let mesh = crate::arap::Mesh::new(&inside, w, h)?;
    let def = crate::arap::solve(&mesh, src, dst)?;
    let wts = feathered(owner, labels, &[0], w, h, opts.feather);
    let out: Vec<[f32; 2]> = (0..v.len())
        .into_par_iter()
        .map(|i| {
            let a = wts.get(i).map_or(0.0, |x| x.0);
            if a <= 0.0 {
                return v[i];
            }
            match mesh.displacement(&def, centre(i, w)) {
                Some(d) if d[0].is_finite() && d[1].is_finite() => {
                    let t = [d[0] as f32, d[1] as f32];
                    [v[i][0] + a * (t[0] - v[i][0]), v[i][1] + a * (t[1] - v[i][1])]
                }
                _ => v[i],
            }
        })
        .collect();
    *v = out;
    Some(wts.iter().map(|x| x.0 > 0.0).collect())
}

/// `p`'s rectangle `[x0, y0, x1, y1)` (all channels).
fn crop(p: &Plane, r: [usize; 4]) -> Plane {
    let (w, ch) = (r[2] - r[0], p.ch.max(1));
    let mut out = Plane::new(w, r[3] - r[1], p.ch);
    for y in r[1]..r[3] {
        let from = (y * p.w + r[0]) * ch;
        let to = (y - r[1]) * w * ch;
        if let (Some(s), Some(d)) = (p.data.get(from..from + w * ch), out.data.get_mut(to..to + w * ch)) {
            d.copy_from_slice(s);
        }
    }
    out
}

/// Exclude on one direction's vectors `v` (a `w × h` grid; `owner`: the region's pixels, slot 0;
/// `labels`: that side's segments):
/// the pixels within `opts.band` px outside the region are filled from farther out and, with
/// `planes` (this side's structure image, the other side's, the channel weights), refined again
/// with the region cut out of the smoothness; the region keeps its own vectors. The pixels it
/// changed.
fn exclude(v: &mut [[f32; 2]], owner: &[u32], labels: &[u32], w: usize, h: usize, opts: &FixOpts, planes: Option<(&Plane, &Plane, &[f32])>) -> Vec<bool> {
    let n = w * h;
    // The region with its outline (the line pixels Auto Rigidity's
    // feather gives it): the outline stayed behind with the neighbours before.
    let inside: Vec<bool> = feathered(owner, labels, &[0], w, h, opts.feather).iter().map(|x| x.0 > 0.0).collect();
    if v.len() != n || inside.len() != n || !inside.iter().any(|b| *b) {
        return vec![false; n];
    }
    let (dist, _) = nearest(&inside, w, h);
    let band: Vec<bool> = (0..n).map(|i| !inside[i] && dist[i] <= opts.band.max(1.0)).collect();
    if !band.iter().any(|b| *b) {
        return band;
    }
    let mut img = Image::new(w as u32, h as u32);
    for (p, q) in img.data.iter_mut().zip(v.iter()) {
        *p = [q[0], q[1], 0.0, 1.0];
    }
    let cover: Vec<f32> = (0..n).map(|i| if inside[i] || band[i] { 0.0 } else { 1.0 }).collect();
    crate::fill::pull_push(&mut img, &cover);
    let own: Vec<[f32; 2]> = v.to_vec();
    for i in (0..n).filter(|i| inside[*i] || band[*i]) {
        let p = img.data[i];
        if p[0].is_finite() && p[1].is_finite() {
            v[i] = [p[0], p[1]];
        }
    }
    if let Some((pa, pb, weights)) = planes.filter(|(pa, pb, _)| (pa.w, pa.h) == (w, h) && (pb.w, pb.h) == (w, h) && pa.ch == pb.ch) {
        // The band's box with room for the data term's reach.
        let margin = (opts.band.max(1.0) as usize) + 32;
        let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0, 0);
        for i in (0..n).filter(|i| band[*i]) {
            let (x, y) = (i % w, i / w);
            (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x + 1), y1.max(y + 1));
        }
        let r = [x0.saturating_sub(margin), y0.saturating_sub(margin), (x1 + margin).min(w), (y1 + margin).min(h)];
        let (cw, cht) = (r[2] - r[0], r[3] - r[1]);
        if cw >= 2 && cht >= 2 {
            let mut sub: Vec<[f32; 2]> = (0..cw * cht).map(|k| v[(r[1] + k / cw) * w + r[0] + k % cw]).collect();
            // No smoothness edge touches the region: its pixels and their left / upper neighbours
            // (an edge's weight is its left / upper pixel's).
            let mut omega = Plane::new(cw, cht, 1);
            for k in 0..cw * cht {
                let i = (r[1] + k / cw) * w + r[0] + k % cw;
                let (x, y) = (i % w, i / w);
                let cut = inside[i] || (x + 1 < w && inside[i + 1]) || (y + 1 < h && inside[i + w]);
                omega.data[k] = if cut { 0.0 } else { 1.0 };
            }
            refine(&Level::new(crop(pa, r)), &Level::new(crop(pb, r)), &mut sub, &RefineOpts::default(), weights, Some(&omega));
            for k in 0..cw * cht {
                let i = (r[1] + k / cw) * w + r[0] + k % cw;
                if band[i] && sub[k][0].is_finite() && sub[k][1].is_finite() {
                    v[i] = sub[k];
                }
            }
        }
    }
    for i in (0..n).filter(|i| inside[*i]) {
        v[i] = own[i];
    }
    band
}

/// The flow-changing `fixes` on `f` (A → B on A's grid, `bw` on B's) with A's and B's segments
/// `sa`, `sb` and their matched `pairs` (see the module docs); `planes` (A's and B's structure
/// images, their channel weights) refresh the changed pixels' confidence and occlusion and let
/// Exclude refine. Mask behaviours are skipped (no change, bit for bit, for none).
pub fn apply(
    f: &FlowField,
    sa: &Segments,
    sb: &Segments,
    pairs: &[Pair],
    fixes: &[PairFix],
    opts: &FixOpts,
    planes: Option<(&Plane, &Plane, &[f32])>,
) -> (FlowField, Vec<Applied>) {
    apply_pinned(f, sa, sb, pairs, fixes, &[], opts, planes)
}

/// Up to 256 of the pixel centres of `region`'s segments in `seg` (a fit's samples).
fn region_samples(seg: &Segments, region: &[u32]) -> Vec<[f64; 2]> {
    let set: HashSet<u32> = region.iter().copied().filter(|l| *l != LINE).collect();
    let px: Vec<usize> = (0..seg.labels.len()).filter(|i| set.contains(&seg.labels[*i])).collect();
    px.iter().step_by(px.len().div_ceil(256).max(1)).map(|i| centre(*i, seg.w.max(1))).collect()
}

/// [`apply`] with each fix's pins on the pair (`pins[k]`: fix `k`'s, A → B in A's
/// grid pixels; none past the end): Rigid / Affine refit with them ([`pins::pinned`]), Soft takes
/// them as handles ([`pins::weighted`]), a fix with no region on the pair corrects the flow around
/// them ([`pins::local_field`], both directions); other behaviours ignore them.
#[allow(clippy::too_many_arguments)] // `apply`'s, and the pins
pub fn apply_pinned(
    f: &FlowField,
    sa: &Segments,
    sb: &Segments,
    pairs: &[Pair],
    fixes: &[PairFix],
    pins: &[Vec<PinPx>],
    opts: &FixOpts,
    planes: Option<(&Plane, &Plane, &[f32])>,
) -> (FlowField, Vec<Applied>) {
    let (w, h) = (f.w, f.h);
    let n = w * h;
    let ok = n > 0
        && f.fw.len() == n
        && f.bw.len() == n
        && f.conf.len() == n
        && sa.labels.len() == n
        && sb.labels.len() == n
        && (sa.w, sa.h) == (w, h)
        && (sb.w, sb.h) == (w, h);
    if !ok || !fixes.iter().any(|x| x.behaviour.changes_flow()) {
        return (f.clone(), vec![]);
    }
    let mut g = f.clone();
    let (mut ch_a, mut ch_b) = (vec![false; n], vec![false; n]);
    let mut done = vec![];
    let mut camera: Option<Homography> = None;
    // The pixels of the regions a fix moved (Exclude: the neighbours it re-solved),
    // both sides.
    let (mut moved_a, mut moved_b) = (vec![false; n], vec![false; n]);
    for (k, fx) in fixes.iter().enumerate() {
        let (oa, ob) = (owner(&sa.labels, fx.region_a), owner(&sb.labels, fx.region_b));
        let pk: &[PinPx] = pins.get(k).map_or(&[], Vec::as_slice);
        let rev: Vec<PinPx> = pk.iter().map(|p| p.reversed()).collect();
        if !oa.iter().chain(&ob).any(|o| *o != u32::MAX) {
            // No region here: a pin-only fix corrects the flow around its pins.
            if pk.is_empty() || !fx.behaviour.changes_flow() {
                continue;
            }
            let (wa, wb) = (pins::local_field(&mut g.fw, w, h, pk), pins::local_field(&mut g.bw, w, h, &rev));
            for (side, (ch, mv)) in [(&wa, (&mut ch_a, &mut moved_a)), (&wb, (&mut ch_b, &mut moved_b))] {
                for (i, x) in side.iter().enumerate() {
                    if let (Some(c), Some(m)) = (ch.get_mut(i), mv.get_mut(i)) {
                        *c |= *x > 0.0;
                        *m |= *x >= 0.5;
                    }
                }
            }
            if wa.iter().chain(&wb).any(|x| *x > 0.0) {
                done.push(Applied { index: k, model: None });
            }
            continue;
        }
        // Only a side the fix moved is vouched for (a fit or a mesh that
        // failed leaves its region's low confidence: Hold Below Confidence still holds it).
        let vouch = |moved: &mut [bool], o: &[u32]| moved.iter_mut().zip(o).for_each(|(m, o)| *m |= *o != u32::MAX);
        let model = match fx.behaviour {
            Behaviour::FollowCamera => Some(*camera.get_or_insert_with(|| field_motion(f))),
            // With the pair's pins.
            Behaviour::Rigid | Behaviour::Affine => {
                let model = if fx.behaviour == Behaviour::Rigid { Model::Similarity } else { Model::Affine };
                let m = fit(&g, sa, sb, pairs, fx, model, opts);
                if pk.is_empty() { m } else { pins::pinned(model, m, &region_samples(sa, fx.region_a), pk) }
            }
            Behaviour::Exclude => {
                let pb = planes.map(|(a, b, wt)| (b, a, wt));
                let (ea, eb) = (exclude(&mut g.fw, &oa, &sa.labels, w, h, opts, planes), exclude(&mut g.bw, &ob, &sb.labels, w, h, opts, pb));
                ch_a.iter_mut().zip(&ea).for_each(|(c, e)| *c |= *e);
                ch_b.iter_mut().zip(&eb).for_each(|(c, e)| *c |= *e);
                // The re-solved neighbours are vouched for too.
                moved_a.iter_mut().zip(&ea).for_each(|(m, e)| *m |= *e);
                moved_b.iter_mut().zip(&eb).for_each(|(m, e)| *m |= *e);
                done.push(Applied { index: k, model: None });
                continue;
            }
            // Each side's own ARAP deformation.
            Behaviour::Soft => {
                let (mut fs, mut fd) = correspondences(&g, sa, sb, pairs, fx, opts, false);
                let (mut bs, mut bd) = correspondences(&g, sa, sb, pairs, fx, opts, true);
                // A flow the region drags (it lands the region outside its match more than the
                // matched segments' own motions do): those motions are the handles, both sides.
                let (ms, md) = match_correspondences(sa, sb, pairs, fx);
                if let Some(m) = least_squares(Model::Affine, &ms, &md) {
                    let w0 = g.w;
                    let own = miss_by(sa, sb, fx, |p| {
                        let i = (p[1] as usize) * w0 + p[0] as usize;
                        let v = g.fw.get(i).copied().unwrap_or([0.0; 2]);
                        [p[0] + f64::from(v[0]), p[1] + f64::from(v[1])]
                    });
                    if miss(sa, sb, fx, &m) < own - 0.01 {
                        (fs, fd) = (ms.clone(), md.clone());
                        (bs, bd) = (md, ms);
                    }
                }
                // The pair's pins as handles too.
                if !pk.is_empty() {
                    (fs, fd) = pins::weighted(&fs, &fd, pk);
                    (bs, bd) = pins::weighted(&bs, &bd, &rev);
                }
                let ea = soft(&mut g.fw, &oa, &sa.labels, w, h, &fs, &fd, opts);
                let eb = soft(&mut g.bw, &ob, &sb.labels, w, h, &bs, &bd, opts);
                if ea.is_none() && eb.is_none() {
                    continue;
                }
                if ea.is_some() {
                    vouch(&mut moved_a, &oa);
                }
                if eb.is_some() {
                    vouch(&mut moved_b, &ob);
                }
                ch_a.iter_mut().zip(ea.unwrap_or_default()).for_each(|(c, e)| *c |= e);
                ch_b.iter_mut().zip(eb.unwrap_or_default()).for_each(|(c, e)| *c |= e);
                done.push(Applied { index: k, model: None });
                continue;
            }
            Behaviour::Hold | Behaviour::Crossfade | Behaviour::InFront | Behaviour::Behind => continue,
        };
        let Some(m) = model else { continue };
        vouch(&mut moved_a, &oa);
        vouch(&mut moved_b, &ob);
        let (wa, wb) = rayon::join(|| feathered(&oa, &sa.labels, &[0], w, h, opts.feather), || feathered(&ob, &sb.labels, &[0], w, h, opts.feather));
        g.fw = replace(&g.fw, w, &wa, &[Some(m)]);
        g.bw = replace(&g.bw, w, &wb, &[m.inverse()]);
        ch_a.iter_mut().zip(&wa).for_each(|(c, x)| *c |= x.0 > 0.0);
        ch_b.iter_mut().zip(&wb).for_each(|(c, x)| *c |= x.0 > 0.0);
        done.push(Applied { index: k, model: Some(m) });
    }
    if let Some((pa, pb, weights)) = planes
        && !done.is_empty()
    {
        let mut c = g.clone();
        consistency_with(pa, pb, weights, &mut c, &OccOpts::default());
        let sized = |v: &FlowField| v.conf.len() == n && v.conf_bw.len() == n && v.occ_fw.len() == n && v.occ_bw.len() == n;
        if sized(&c) && sized(&g) {
            for i in 0..n {
                if ch_a[i] {
                    g.conf[i] = c.conf[i];
                    g.occ_fw[i] = c.occ_fw[i];
                }
                if ch_b[i] {
                    g.conf_bw[i] = c.conf_bw[i];
                    g.occ_bw[i] = c.occ_bw[i];
                }
            }
        }
    }
    if !done.is_empty() {
        for i in 0..n {
            if moved_a[i] && g.conf[i] < opts.trust {
                g.conf[i] = opts.trust;
            }
            if moved_b[i] && g.conf_bw.get(i).is_some_and(|c| *c < opts.trust) {
                g.conf_bw[i] = opts.trust;
            }
        }
    }
    (g, done)
}

/// In front / Behind's splat depth on the pair's grid: for each side, the fixes'
/// region pixels and those within `outline` px of them (their outlines) take
/// [`crate::splat::Z_FRONT`] / [`crate::splat::Z_BEHIND`] (a later fix wins), the rest none.
/// `None`: no depth fix with pixels.
pub fn depth(sa: &Segments, sb: &Segments, fixes: &[PairFix], outline: f32) -> Option<crate::splat::ZOverride> {
    let (w, h) = (sa.w, sa.h);
    let n = w * h;
    if (sb.w, sb.h) != (w, h) || sa.labels.len() != n || sb.labels.len() != n || n == 0 {
        return None;
    }
    let mut z = crate::splat::ZOverride { w, h, a: vec![f32::NAN; n], b: vec![f32::NAN; n] };
    let mut any = false;
    for fx in fixes.iter().filter(|x| x.behaviour.is_depth()) {
        let v = if fx.behaviour == Behaviour::InFront { crate::splat::Z_FRONT } else { crate::splat::Z_BEHIND };
        for (labels, region, plane) in [(&sa.labels, fx.region_a, &mut z.a), (&sb.labels, fx.region_b, &mut z.b)] {
            let inside: Vec<bool> = owner(labels, region).iter().map(|o| *o != u32::MAX).collect();
            if !inside.iter().any(|b| *b) {
                continue;
            }
            let (dist, _) = nearest(&inside, w, h);
            for (p, d) in plane.iter_mut().zip(&dist) {
                if *d <= outline.max(0.0) {
                    *p = v;
                    any = true;
                }
            }
        }
    }
    any.then_some(z)
}

/// Hold / Cross-fade's mask on the pair's grid: 255 on `region_a`'s pixels of `sa` and
/// `region_b`'s of `sb` and within `outline` px of them (their outlines), falling to 0 over
/// `feather` px more. `None` for a region with no pixels or segments of two sizes.
pub fn mask(sa: &Segments, sb: &Segments, region_a: &[u32], region_b: &[u32], outline: f32, feather: f32) -> Option<RegionMask> {
    let (w, h) = (sa.w, sa.h);
    let n = w * h;
    if (sb.w, sb.h) != (w, h) || sa.labels.len() != n || sb.labels.len() != n || n == 0 {
        return None;
    }
    let (oa, ob) = (owner(&sa.labels, region_a), owner(&sb.labels, region_b));
    let union: Vec<bool> = oa.iter().zip(&ob).map(|(a, b)| *a != u32::MAX || *b != u32::MAX).collect();
    if !union.iter().any(|b| *b) {
        return None;
    }
    let (dist, _) = nearest(&union, w, h);
    let (outline, feather) = (outline.max(0.0), feather.max(1e-3));
    let weights: Vec<u8> = dist.par_iter().map(|d| ((1.0 - ((d - outline).max(0.0) / feather)).clamp(0.0, 1.0) * 255.0).round() as u8).collect();
    Some(RegionMask { cols: w as u32, rows: h as u32, weights })
}

#[cfg(test)]
#[path = "fix_tests.rs"]
mod tests;

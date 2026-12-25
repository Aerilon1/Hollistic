//! Flow Retime's **Warp Fix** in the render path (the
//! model, resolution, propagation and behaviours are `effectcraft_flow::fix`).
//!
//! - **Storage:** the instance's hidden `fixes` (the JSON, [`FIXES`]) and `fixesKey` ([`FIXES_KEY`]:
//!   the source the fixes were made for, [`source_identity`]). User data, written only by the
//!   `flowRetime.fix.*` commands (one undo step each). Another source swapped in (Replace
//!   Footage, another precomp) ignores them and the header says "Warp fixes were made for another
//!   source"; a format this build can't read is ignored too (and never overwritten).
//! - **Resolution** ([`resolve`]): a fix's seeds on its seed drawing's cel (`flow_cels`, the
//!   working size; the seeds are source pixels, scaled), carried through the shot's drawings
//!   ([`Shot`]: the kept drawings, else every frame; the cuts stop it) by the segment matches.
//!   Memoised in RAM by everything it depends on: a re-analysis (other cel settings) re-resolves.
//! - **Flow fixes** ([`fixed_flow`]): after Auto Rigidity, a pair covered by Follow camera /
//!   Rigid / Affine / Exclude fixes gets `fix::apply` with the drawings' cels, their matching and
//!   the working-size structure images. The fixed field is kept in the flow library under a key
//!   of the input field's digest, the pair, the covering fixes' hashes ([`Fix::hash`]: behaviour,
//!   seeds, pins) and their regions on the pair, `FIX_VERSION` and the options: a fix re-solves
//!   only its own pairs, and every other pair keeps its entry. A draft only looks up.
//! - **Mask fixes** ([`masks`]): Hold and Cross-fade change no flow (no field key moves); their
//!   masks over the pair show the nearer drawing / the drawings cross-faded ([`apply_masks`]).
//!   The frame keys move with the `fixes` parameter itself (a parameter of the instance) and with
//!   [`identity`] (`render::ai::flow_opts_key`, only for a layer that has fixes).
//! - a fix's **match overrides** (the viewer tool's Ctrl-click in the onion skin)
//!   correct the segment matches its propagation and its fits use (`fix::with_overrides`).
//! - a fix's **pins** go to `fix::apply_pinned` on their pair (a pin on drawing `d`
//!   acts on `d` and the drawing after it, source pixels scaled to the working grid); a fix with
//!   pins and no region (a pin-only fix) covers its pins' pairs. A **loose outline**'s segments
//!   join the seeds' ([`resolve`]); its free part (stroke pixels on no segment) is labelled as a
//!   segment of its own on the pairs of the drawing it was drawn on ([`labelled`]), moved by the
//!   pair's flow onto the other drawing (masks and depth: the stroke where it is).

use std::cell::Cell;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

/// Pins, the loose outline and their helpers (the tool and the commands).
pub use effectcraft_flow::fix::Pin;
use effectcraft_flow::fix::{self, FixOpts, PairFix};
/// The fix model (re-exported for the engine's commands).
pub use effectcraft_flow::fix::{Behaviour, Fix, Fixes, Seed};
/// What the Warp Fix viewer tool reads and picks with (the UI's only way to the flow crate).
pub use effectcraft_flow::fix::{MatchOverride, carry, grow, resolve as resolve_seeds, segment_at, with_overrides};
use effectcraft_flow::pins::PinPx;
use effectcraft_flow::splat::ZOverride;
pub use effectcraft_flow::{Cel, LINE, Pair, Segment, Segments};
use effectcraft_flow::{CelOpts, MatchOpts, RegionMask, match_segments};
pub use effectcraft_flow::{outline, pins};
use effectcraft_keyframe::Value;
use effectcraft_project::{ItemKind, Layer, LayerSource, Project};

use crate::flow_lib::{self, Key, KeyHasher, PairFlow};
use crate::flow_retime::DrawingsState;
use crate::flow_retime::classic::PairFrames;
use crate::{Buf, Params};

/// The hidden parameter holding the fixes' JSON.
pub const FIXES: &str = "fixes";
/// The hidden parameter holding the source the fixes were made for ([`key_for`]).
pub const FIXES_KEY: &str = "fixesKey";

/// Moves every key of this module.
const KEY_VERSION: u64 = 1;

/// The RAM memos hold at most this many entries (then they start over).
const MAX_MEMO: usize = 512;

/// An instance's stored fixes (`flow_retime::Settings::fixes`).
#[derive(Clone, Debug, PartialEq)]
pub struct Set {
    pub fixes: Fixes,
    /// The `fixesKey` they were stored with.
    pub key: String,
}

impl Set {
    /// Made for the source whose [`source_identity`] is `current` (`None`: the host can't tell;
    /// they apply).
    pub fn made_for(&self, current: Option<u64>) -> bool {
        current.is_none_or(|c| self.key == key_for(c))
    }
}

/// What an instance's `fixes` parameter holds.
#[derive(Clone, Debug, PartialEq)]
pub enum Stored {
    None,
    Fixes(Arc<Set>),
    /// Not readable by this build (why).
    Unreadable(String),
}

/// The instance's stored fixes (`pr`: its parameters).
pub fn stored(pr: &Params) -> Stored {
    let json = match pr.get(FIXES) {
        Some(Value::Str(s)) if !s.trim().is_empty() => s,
        _ => return Stored::None,
    };
    match Fixes::parse(json) {
        Ok(f) if f.list.is_empty() => Stored::None,
        Ok(fixes) => Stored::Fixes(Arc::new(Set { fixes, key: pr.s(FIXES_KEY).to_string() })),
        Err(e) => Stored::Unreadable(e),
    }
}

/// [`stored`] of an instance's property group (the parameters' values; they don't animate).
pub fn group_state(g: &effectcraft_project::PropGroup) -> Stored {
    let mut pr = Params::default();
    for m in [FIXES, FIXES_KEY] {
        if let Some(p) = g.get(m) {
            pr.values.insert(m.to_string(), p.value.clone());
        }
    }
    stored(&pr)
}

/// [`stored`]'s fixes, if any (unreadable ones are ignored).
pub fn from_params(pr: &Params) -> Option<Arc<Set>> {
    match stored(pr) {
        Stored::Fixes(s) => Some(s),
        Stored::Unreadable(why) => {
            static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
                log::warn!("Flow Retime: {why}; the warp fixes are ignored");
            }
            None
        }
        Stored::None => None,
    }
}

/// The source a layer's fixes are made for: footage by its file (the path, or a sequence's
/// paths), a precomp by its composition; `None` for other layers. Stable across sessions and
/// interpretation changes; Replace Footage changes it.
pub fn source_identity(project: &Project, layer: &Layer) -> Option<u64> {
    let mut h = KeyHasher::new();
    h.write_str("ec.flow.fix.source");
    match &layer.source {
        LayerSource::Footage { item } => {
            let ItemKind::Footage(f) = &project.item(*item)?.kind else { return None };
            h.write_str(&format!("{:?}", f.kind));
            if f.sequence.is_empty() {
                h.write_str(&f.path);
            } else {
                h.write_u64(f.sequence.len() as u64);
                f.sequence.iter().for_each(|p| h.write_str(p));
            }
        }
        LayerSource::Comp { item } => {
            h.write_str("comp");
            h.write_u64(item.0);
        }
        _ => return None,
    }
    let k = h.finish().0;
    Some((k as u64) ^ ((k >> 64) as u64))
}

/// The `fixesKey` of source `source` ([`source_identity`]).
pub fn key_for(source: u64) -> String {
    format!("{source:016x}")
}

/// Everything besides the fixes themselves that moves what this module makes: `FIX_VERSION`,
/// the options, the cels' and the matching's settings, the structure images'. In the frame keys of
/// a layer with fixes (`render::ai::flow_opts_key`).
pub fn identity() -> u64 {
    let mut h = KeyHasher::new();
    h.write_str("ec.flow.fix.identity");
    h.write_u64(KEY_VERSION);
    h.write_u64(u64::from(fix::FIX_VERSION));
    h.write_u64(FixOpts::default().hash());
    h.write_u64(CelOpts::default().hash());
    for (name, bits) in MatchOpts::on().fields() {
        h.write_str(&name);
        h.write_u64(bits);
    }
    for (name, bits) in effectcraft_flow::StructureOpts::default().fields() {
        h.write_str(name);
        h.write_u64(bits);
    }
    let k = h.finish().0;
    (k as u64) ^ ((k >> 64) as u64)
}

/// The fixes Flow Retime renders with through host `h`: `s`'s, when they were made for the source
/// the host shows ([`Set::made_for`]).
pub fn active<'s>(s: &'s crate::flow_retime::Settings, h: &dyn crate::EffectHost) -> Option<&'s Arc<Set>> {
    s.fixes.as_ref().filter(|x| x.made_for(h.fix_source()))
}

// ---------------------------------------------------------------- the shot

/// The drawings a layer's fixes propagate over, ascending, and the cuts (an event's first frame)
/// that stop them.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Shot {
    pub drawings: Vec<i64>,
    pub cuts: Vec<i64>,
}

impl Shot {
    /// The kept drawings of `d` (`Ready`), else every frame of `frames`.
    pub fn of(d: &DrawingsState, frames: i64) -> Shot {
        match d {
            DrawingsState::Ready(dr) => Shot {
                drawings: dr.kept.iter().map(|k| i64::from(*k)).collect(),
                cuts: dr.events.iter().filter(|e| e.kind == effectcraft_flow::EventKind::Cut).map(|e| i64::from(e.from)).collect(),
            },
            _ => Shot { drawings: (0..frames.max(0)).collect(), cuts: vec![] },
        }
    }

    fn hash(&self) -> u64 {
        let mut h = KeyHasher::new();
        h.write_u64(self.drawings.len() as u64);
        self.drawings.iter().for_each(|d| h.write_u64(*d as u64));
        h.write_u64(self.cuts.len() as u64);
        self.cuts.iter().for_each(|d| h.write_u64(*d as u64));
        let k = h.finish().0;
        (k as u64) ^ ((k >> 64) as u64)
    }
}

// ---------------------------------------------------------------- resolution

/// A fix on a layer's drawings: each drawing's region (segment ids of its cel), ascending.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Resolved {
    pub regions: Vec<(i64, Vec<u32>)>,
    /// The drawing a loose outline's free part is on (it has one).
    pub outline_on: Option<i64>,
}

impl Resolved {
    /// Drawing `d`'s region.
    pub fn region(&self, d: i64) -> Option<&[u32]> {
        let k = self.regions.binary_search_by_key(&d, |r| r.0).ok()?;
        self.regions.get(k).map(|r| r.1.as_slice())
    }

    /// The pairs it covers (`fix::covered_pairs`).
    pub fn covered(&self) -> Vec<(i64, i64)> {
        fix::covered_pairs(&self.regions)
    }

    /// It covers drawings `a`, `b` (either order) as a pair.
    pub fn covers(&self, a: i64, b: i64) -> bool {
        let (lo, hi) = (a.min(b), a.max(b));
        self.regions.windows(2).any(|w| (w[0].0, w[1].0) == (lo, hi))
    }

    fn digest(&self, d: i64, h: &mut KeyHasher) {
        let r = self.region(d).unwrap_or_default();
        h.write_u64(r.len() as u64);
        r.iter().for_each(|id| h.write_u64(u64::from(*id)));
    }
}

thread_local! {
    static RESOLVED: Cell<u64> = const { Cell::new(0) };
    static SOLVED: Cell<u64> = const { Cell::new(0) };
}

/// Fixes this thread resolved so far (tests).
pub fn resolved() -> u64 {
    RESOLVED.with(Cell::get)
}

/// Pairs this thread solved fixes on so far (tests).
pub fn solved() -> u64 {
    SOLVED.with(Cell::get)
}

#[derive(Default)]
struct Memo {
    resolved: HashMap<Key, Arc<Resolved>>,
    masks: HashMap<Key, Arc<RegionMask>>,
    /// In front / Behind's splat depth per pair.
    depth: HashMap<Key, Option<Arc<ZOverride>>>,
}

fn memo() -> &'static Mutex<Memo> {
    static M: OnceLock<Mutex<Memo>> = OnceLock::new();
    M.get_or_init(Mutex::default)
}

/// Drop every resolution and mask kept in RAM (Edit ▸ Purge).
pub fn purge() {
    *memo().lock().unwrap_or_else(PoisonError::into_inner) = Memo::default();
}

fn remember<T>(map: &mut HashMap<Key, T>, k: Key, v: T) {
    if map.len() >= MAX_MEMO {
        map.clear();
    }
    map.insert(k, v);
}

/// Drawing `k`'s source-pixel size (the seeds' grid).
fn source_size(src: &dyn PairFrames, k: i64) -> Option<(u32, u32)> {
    src.pair(k, k).1.or_else(|| src.pixels(k).map(|p| (p.width, p.height)))
}

/// Source pixels to the cel `seg`'s of drawing `k`.
fn scale_of(src: &dyn PairFrames, k: i64, seg: &Segments) -> Option<[f32; 2]> {
    source_size(src, k).map(|(sw, sh)| [seg.w as f32 / sw.max(1) as f32, seg.h as f32 / sh.max(1) as f32])
}

/// Fix `f` resolved on `src`'s drawings `shot`: memoised, else its seeds on its seed drawing's
/// cel, propagated (see the module docs). Empty regions: no cel, or nothing picked.
pub fn resolve(src: &dyn PairFrames, shot: &Shot, f: &Fix) -> Arc<Resolved> {
    let co = CelOpts::default();
    let mo = MatchOpts::on();
    let (pair, _) = src.pair(f.seed_drawing, f.seed_drawing);
    let mut h = KeyHasher::new();
    h.write_str("ec.flow.fix.resolved");
    h.write_u64(KEY_VERSION);
    h.write_u64(u64::from(fix::FIX_VERSION));
    h.write_u64(pair.source);
    h.write_u64(pair.a);
    h.write_u64(f.region_hash());
    h.write_u64(shot.hash());
    h.write_u64(co.hash());
    for (name, bits) in mo.fields() {
        h.write_str(&name);
        h.write_u64(bits);
    }
    let key = h.finish();
    if let Some(r) = memo().lock().unwrap_or_else(PoisonError::into_inner).resolved.get(&key) {
        return r.clone();
    }
    RESOLVED.with(|n| n.set(n.get() + 1));
    let seed = shot.drawings.get(shot.drawings.partition_point(|d| *d <= f.seed_drawing).wrapping_sub(1)).copied();
    let (regions, outline_on) = (|| {
        let seed = seed?;
        let c = crate::flow_cels::cel(src, seed, &co)?;
        let (sw, sh) = source_size(src, seed)?;
        let scale = [c.segments.w as f32 / sw.max(1) as f32, c.segments.h as f32 / sh.max(1) as f32];
        let mut region = fix::resolve(&c.segments, &f.seeds, scale);
        // A loose outline's segments join the seeds'.
        let outlined = f.outline.as_ref().map(|poly| effectcraft_flow::outline::outline(&c.segments, poly, scale));
        if let Some(o) = &outlined {
            region.extend(o.segments.iter().copied());
            region.sort_unstable();
            region.dedup();
        }
        let free = outlined.is_some_and(|o| o.has_free());
        let regions = fix::propagate(&shot.drawings, seed, region, &shot.cuts, f.range, |a, b, r| {
            let (ca, cb) = (crate::flow_cels::cel(src, a, &co)?, crate::flow_cels::cel(src, b, &co)?);
            if (ca.segments.w, ca.segments.h) != (cb.segments.w, cb.segments.h) {
                return None;
            }
            let pairs = match_segments(&ca.segments, &cb.segments, None, &mo);
            // The fix's corrected matches on this pair.
            let pairs = fix::with_overrides(&ca.segments, &cb.segments, &pairs, &f.match_overrides, a, b, scale);
            Some(fix::carry(&ca.segments, &cb.segments, &pairs, mo.gate, r))
        });
        Some((if free { with_stroke_pairs(regions, shot, seed, f.range) } else { regions }, free.then_some(seed)))
    })()
    .unwrap_or_default();
    let r = Arc::new(Resolved { regions, outline_on });
    remember(&mut memo().lock().unwrap_or_else(PoisonError::into_inner).resolved, key, r.clone());
    r
}

/// `regions` with the drawing `seed` (of `shot`) and the drawings next to it (not
/// across a cut, inside `range`) present, an empty region where propagation didn't reach: a loose
/// outline's free part covers the pairs of its drawing.
fn with_stroke_pairs(mut regions: Vec<(i64, Vec<u32>)>, shot: &Shot, seed: i64, range: Option<(i64, i64)>) -> Vec<(i64, Vec<u32>)> {
    let inside = |d: i64| range.is_none_or(|(lo, hi)| lo <= d && d <= hi);
    let cut = |a: i64, b: i64| shot.cuts.iter().any(|c| a < *c && *c <= b);
    let Ok(k) = shot.drawings.binary_search(&seed) else { return regions };
    let mut want = vec![seed];
    if let Some(p) = k.checked_sub(1).and_then(|j| shot.drawings.get(j)).filter(|p| inside(**p) && !cut(**p, seed)) {
        want.push(*p);
    }
    if let Some(n) = shot.drawings.get(k + 1).filter(|n| inside(**n) && !cut(seed, **n)) {
        want.push(*n);
    }
    for d in want {
        if let Err(at) = regions.binary_search_by_key(&d, |r| r.0) {
            regions.insert(at, (d, vec![]));
        }
    }
    regions
}

/// Fix `f` has pins on drawings `a`, `b` (either order) as consecutive drawings of
/// `shot` and no region of its own to put them in (a pin-only fix).
pub fn pins_cover(f: &Fix, shot: &Shot, a: i64, b: i64) -> bool {
    let (lo, hi) = (a.min(b), a.max(b));
    let next = shot.drawings.binary_search(&lo).ok().and_then(|k| shot.drawings.get(k + 1)).copied();
    f.seeds.is_empty() && f.outline.is_none() && next == Some(hi) && f.pins.iter().any(|p| p.drawing == lo)
}

/// The fixes of `set` whose behaviour `want` accepts that cover drawings `a`, `b`, with their
/// resolution, in list order.
fn covering(src: &dyn PairFrames, shot: &Shot, set: &Set, a: i64, b: i64, want: impl Fn(Behaviour) -> bool) -> Vec<(Fix, Arc<Resolved>)> {
    set.fixes
        .list
        .iter()
        .filter(|f| want(f.behaviour))
        .filter_map(|f| {
            let r = resolve(src, shot, f);
            (r.covers(a, b) || pins_cover(f, shot, a, b)).then(|| (f.clone(), r)) // pin-only fixes
        })
        .collect()
}

/// The pair's segments with the covering fixes' loose-outline free parts labelled.
struct Labelled {
    sa: Segments,
    sb: Segments,
    /// Each fix's regions on the two drawings, its free part's label added.
    regions: Vec<(Vec<u32>, Vec<u32>)>,
}

/// The free parts (stroke pixels on no segment) of `fixes`' loose outlines on
/// drawings `first` (cel `sa`) and `second` (`sb`) labelled as segments of their own past both
/// cels' ids: on the drawing the stroke was drawn on its own free part, on the other the stroke
/// moved by `field` (A → B / B → A; `None`: the stroke where it is), its pixels on no segment
/// there. `scale`: source pixels to the cels'. `None`: no free part on this pair.
fn labelled(
    fixes: &[(Fix, Arc<Resolved>)],
    sa: &Segments,
    sb: &Segments,
    first: i64,
    second: i64,
    scale: Option<[f32; 2]>,
    field: Option<&effectcraft_flow::FlowField>,
) -> Option<Labelled> {
    let scale = scale?;
    let (w, h) = (sa.w, sa.h);
    if (sb.w, sb.h) != (w, h) || sa.labels.len() != w * h || sb.labels.len() != w * h {
        return None;
    }
    let base = sa.segments.len().max(sb.segments.len()) as u32;
    let (mut la, mut lb) = (sa.clone(), sb.clone());
    let mut any = false;
    let mut regions = vec![];
    for (k, (f, r)) in fixes.iter().enumerate() {
        let mut ra = r.region(first).unwrap_or_default().to_vec();
        let mut rb = r.region(second).unwrap_or_default().to_vec();
        if let (Some(on), Some(poly)) = (r.outline_on.filter(|d| *d == first || *d == second), f.outline.as_ref()) {
            let id = base.saturating_add(k as u32).min(LINE - 1);
            let px = effectcraft_flow::outline::scaled(poly, scale);
            let carried = |v: Option<&Vec<[f32; 2]>>, other: &Segments| -> Vec<bool> {
                let moved = v.filter(|v| v.len() == w * h).map_or_else(|| px.clone(), |v| effectcraft_flow::outline::warped(&px, v, w, h));
                effectcraft_flow::outline::rasterize(&moved, w, h).iter().zip(&other.labels).map(|(i, l)| *i && *l == LINE).collect()
            };
            let (fa, fb) = if on == first {
                (effectcraft_flow::outline::outline(sa, poly, scale).free, carried(field.map(|f| &f.fw), sb))
            } else {
                (carried(field.map(|f| &f.bw), sa), effectcraft_flow::outline::outline(sb, poly, scale).free)
            };
            for (labels, free, region) in [(&mut la.labels, &fa, &mut ra), (&mut lb.labels, &fb, &mut rb)] {
                let mut hit = false;
                for (l, f) in labels.iter_mut().zip(free) {
                    if *f && *l == LINE {
                        *l = id;
                        hit = true;
                    }
                }
                if hit {
                    region.push(id);
                    any = true;
                }
            }
        }
        regions.push((ra, rb));
    }
    any.then_some(Labelled { sa: la, sb: lb, regions })
}

// ---------------------------------------------------------------- flow fixes

/// The field drawings `a`, `b` of `src` synthesise with under `set`'s flow fixes: `base` (the
/// pair's field in key order, after Auto Rigidity) when none covers the pair, else the fixed
/// field (cached, else solved and kept; a `draft` only looks up and uses `base` on a miss).
pub fn fixed_flow(src: &dyn PairFrames, shot: &Shot, set: &Set, a: i64, b: i64, base: Arc<PairFlow>, draft: bool) -> Arc<PairFlow> {
    let fixes = covering(src, shot, set, a, b, Behaviour::changes_flow);
    if fixes.is_empty() {
        return base;
    }
    let (pair, size) = src.pair(a, b);
    let (lo, hi, swapped) = pair.ordered();
    let (first, second) = if swapped { (b, a) } else { (a, b) };
    let working = size.map_or((0, 0), |(w, h)| effectcraft_flow::working_size(w, h));
    let fo = FixOpts::default();
    let mut h = KeyHasher::new();
    h.write_str("ec.flow.fix.field");
    h.write_u64(KEY_VERSION);
    h.write_u64(pair.source);
    h.write_u64(lo);
    h.write_u64(hi);
    h.write_u64(u64::from(working.0));
    h.write_u64(u64::from(working.1));
    h.write_u64(crate::flow_warp::digest_key(&base));
    h.write_u64(identity());
    h.write_u64(fo.hash());
    for (f, r) in &fixes {
        h.write_u64(f.hash());
        r.digest(first, &mut h);
        r.digest(second, &mut h);
    }
    let key = h.finish();
    if let Some(hit) = flow_lib::lookup(key, pair.disk) {
        return hit;
    }
    if draft {
        return base;
    }
    solve(src, first, second, &fixes, &base, &fo).map_or(base, |pf| flow_lib::insert(key, pf, pair.disk))
}

/// `fixes` on `base` (drawings `first` → `second`, key order). `None`: the cels can't be had or
/// don't fit the field.
fn solve(src: &dyn PairFrames, first: i64, second: i64, fixes: &[(Fix, Arc<Resolved>)], base: &Arc<PairFlow>, fo: &FixOpts) -> Option<PairFlow> {
    let co = CelOpts::default();
    let (ca, cb) = (crate::flow_cels::cel(src, first, &co)?, crate::flow_cels::cel(src, second, &co)?);
    let f = &base.field;
    let fits = |s: &effectcraft_flow::Segments| (s.w, s.h) == (f.w, f.h) && s.labels.len() == f.w * f.h;
    if !fits(&ca.segments) || !fits(&cb.segments) {
        return None;
    }
    SOLVED.with(|n| n.set(n.get() + 1));
    let motion = effectcraft_flow::warp_detect::field_motion(f);
    let mut pairs = match_segments(&ca.segments, &cb.segments, Some(&motion), &MatchOpts::on());
    let scale = scale_of(src, first, &ca.segments);
    // The covering fixes' corrected matches (their fits use them).
    if let Some(scale) = scale {
        for (x, _) in fixes.iter().filter(|(x, _)| !x.match_overrides.is_empty()) {
            pairs = fix::with_overrides(&ca.segments, &cb.segments, &pairs, &x.match_overrides, first, second, scale);
        }
    }
    let so = effectcraft_flow::StructureOpts::default();
    let planes = crate::flow_retime::classic::working_pair(src, first, second)
        .map(|(wa, wb)| (effectcraft_flow::structure(&wa, &so), effectcraft_flow::structure(&wb, &so)));
    let weights = so.weights();
    let planes = planes.as_ref().filter(|(pa, _)| (pa.w, pa.h) == (f.w, f.h)).map(|(pa, pb)| (pa, pb, weights.as_slice()));
    // The loose outlines' free parts and the pins on this pair.
    let lab = labelled(fixes, &ca.segments, &cb.segments, first, second, scale, Some(f));
    let (sa, sb) = lab.as_ref().map_or((&ca.segments, &cb.segments), |l| (&l.sa, &l.sb));
    let on = pair_fixes(fixes, lab.as_ref(), first, second);
    let pins: Vec<Vec<PinPx>> = fixes.iter().map(|(x, _)| scale.map_or_else(Vec::new, |s| pins_on(x, first, second, s))).collect();
    let (field, _) = fix::apply_pinned(f, sa, sb, &pairs, &on, &pins, fo, planes);
    Some(PairFlow { field, dissimilarity: base.dissimilarity })
}

/// `fixes` on drawings `first` → `second` as `fix::apply` takes them, their regions
/// with the free parts of `lab` when there are some.
fn pair_fixes<'a>(fixes: &'a [(Fix, Arc<Resolved>)], lab: Option<&'a Labelled>, first: i64, second: i64) -> Vec<PairFix<'a>> {
    fixes
        .iter()
        .enumerate()
        .map(|(k, (x, r))| {
            let (ra, rb) = match lab.and_then(|l| l.regions.get(k)) {
                Some((ra, rb)) => (ra.as_slice(), rb.as_slice()),
                None => (r.region(first).unwrap_or_default(), r.region(second).unwrap_or_default()),
            };
            PairFix { behaviour: x.behaviour, region_a: ra, region_b: rb, hash: x.hash() }
        })
        .collect()
}

/// Fix `x`'s pins on drawings `first` → `second` (the field's A → B; a pin on the
/// earlier of the two), source pixels times `scale`.
fn pins_on(x: &Fix, first: i64, second: i64, scale: [f32; 2]) -> Vec<PinPx> {
    let px = |p: [f32; 2]| [f64::from(p[0] * scale[0]), f64::from(p[1] * scale[1])];
    x.pins
        .iter()
        .filter(|p| p.drawing == first.min(second) && first != second)
        .map(|p| {
            let pin = PinPx { a: px(p.point), b: px(p.to) };
            if first < second { pin } else { pin.reversed() }
        })
        .collect()
}

// ---------------------------------------------------------------- mask fixes

/// The Hold / Cross-fade masks over drawings `a` → `b` of `src` (on `a`'s and `b`'s cels' grid,
/// the whole frame), in list order.
pub fn masks(src: &dyn PairFrames, shot: &Shot, set: &Set, a: i64, b: i64) -> Vec<(Behaviour, Arc<RegionMask>)> {
    let co = CelOpts::default();
    covering(src, shot, set, a, b, Behaviour::is_mask)
        .into_iter()
        .filter_map(|(f, r)| {
            let (pair, _) = src.pair(a, b);
            let mut h = KeyHasher::new();
            h.write_str("ec.flow.fix.mask");
            h.write_u64(KEY_VERSION);
            h.write_u64(pair.source);
            h.write_u64(pair.a);
            h.write_u64(pair.b);
            h.write_u64(identity());
            r.digest(a, &mut h);
            r.digest(b, &mut h);
            if f.outline.is_some() {
                h.write_u64(f.region_hash());
            }
            let key = h.finish();
            if let Some(m) = memo().lock().unwrap_or_else(PoisonError::into_inner).masks.get(&key) {
                return Some((f.behaviour, m.clone()));
            }
            let (ca, cb) = (crate::flow_cels::cel(src, a, &co)?, crate::flow_cels::cel(src, b, &co)?);
            let fo = FixOpts::default();
            // With its loose outline's free part.
            let one = [(f.clone(), r.clone())];
            let lab = labelled(&one, &ca.segments, &cb.segments, a, b, scale_of(src, a, &ca.segments), None);
            let m = match lab.as_ref().and_then(|l| l.regions.first().map(|r| (l, r))) {
                Some((l, (ra, rb))) => fix::mask(&l.sa, &l.sb, ra, rb, fo.feather, fo.feather)?,
                None => fix::mask(&ca.segments, &cb.segments, r.region(a)?, r.region(b)?, fo.feather, fo.feather)?,
            };
            let m = Arc::new(m);
            remember(&mut memo().lock().unwrap_or_else(PoisonError::into_inner).masks, key, m.clone());
            Some((f.behaviour, m))
        })
        .collect()
}

// ---------------------------------------------------------------- depth fixes

/// In front / Behind's splat depth for drawings `a`, `b` of `src` under `set`, in
/// the pair's key order (the field's A and B) on the working grid; `None`: no depth fix covers
/// the pair (or no cels). Memoised by the pair, the fixes and their regions.
pub fn depth(src: &dyn PairFrames, shot: &Shot, set: &Set, a: i64, b: i64) -> Option<Arc<ZOverride>> {
    let fixes = covering(src, shot, set, a, b, Behaviour::is_depth);
    if fixes.is_empty() {
        return None;
    }
    let (pair, _) = src.pair(a, b);
    let (_, _, swapped) = pair.ordered();
    let (first, second) = if swapped { (b, a) } else { (a, b) };
    let mut h = KeyHasher::new();
    h.write_str("ec.flow.fix.depth");
    h.write_u64(KEY_VERSION);
    h.write_u64(pair.source);
    h.write_u64(pair.a);
    h.write_u64(pair.b);
    h.write_u64(identity());
    for (f, r) in &fixes {
        h.write_u64(f.hash());
        r.digest(first, &mut h);
        r.digest(second, &mut h);
    }
    let key = h.finish();
    if let Some(z) = memo().lock().unwrap_or_else(PoisonError::into_inner).depth.get(&key) {
        return z.clone();
    }
    let co = CelOpts::default();
    let z = (|| {
        let (ca, cb) = (crate::flow_cels::cel(src, first, &co)?, crate::flow_cels::cel(src, second, &co)?);
        // With the loose outlines' free parts.
        let lab = labelled(&fixes, &ca.segments, &cb.segments, first, second, scale_of(src, first, &ca.segments), None);
        let (sa, sb) = lab.as_ref().map_or((&ca.segments, &cb.segments), |l| (&l.sa, &l.sb));
        let on = pair_fixes(&fixes, lab.as_ref(), first, second);
        fix::depth(sa, sb, &on, DEPTH_OUTLINE).map(Arc::new)
    })();
    remember(&mut memo().lock().unwrap_or_else(PoisonError::into_inner).depth, key, z.clone());
    z
}

/// In front / Behind also cover this far (px) around their regions (the outline).
pub const DEPTH_OUTLINE: f32 = 2.5;

/// A flow fix (or a depth fix) of `set` covers drawings `a`, `b`: Interp ▸ Neural
/// hands a two-graph model the fixed flow there.
pub fn steers(src: &dyn PairFrames, shot: &Shot, set: &Set, a: i64, b: i64) -> bool {
    !covering(src, shot, set, a, b, Behaviour::changes_flow).is_empty()
}

/// `out` with each mask of `masks` showing `near` (Hold) or `fade` (Cross-fade) by its weight
/// (normalised frame positions: the masks cover the whole frame). Buffers placed differently:
/// `out` as it is.
pub fn apply_masks(out: Buf, masks: &[(Behaviour, Arc<RegionMask>)], near: &Buf, fade: &Buf) -> Buf {
    let Buf { mut img, offset, scale, draw_scale } = out;
    let same = |b: &Buf| b.offset == offset && b.scale == scale && b.img.width == img.width && b.img.height == img.height;
    let (w, h) = (img.width as usize, img.height as usize);
    if masks.is_empty() || !same(near) || !same(fade) || w == 0 || h == 0 {
        return Buf { img, offset, scale, draw_scale };
    }
    use rayon::prelude::*;
    img.data.par_iter_mut().enumerate().for_each(|(i, p)| {
        let (u, v) = (((i % w) as f64 + 0.5) / w as f64, ((i / w) as f64 + 0.5) / h as f64);
        for (b, m) in masks {
            let k = m.at(u, v);
            if k <= 0.0 {
                continue;
            }
            let src = if *b == Behaviour::Hold { near } else { fade };
            let Some(q) = src.img.data.get(i) else { continue };
            // Inside the region exactly the drawing (no rounding of a full weight).
            if k >= 1.0 {
                *p = *q;
                continue;
            }
            for c in 0..4 {
                p[c] += (q[c] - p[c]) * k;
            }
        }
    });
    Buf { img, offset, scale, draw_scale }
}

#[cfg(test)]
#[path = "flow_fix_tests.rs"]
mod tests;

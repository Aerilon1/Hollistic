//! Flow Retime's **warp scores and Auto Rigidity**:
//! a post-step on a drawing pair's flow, between the flow library and the synthesis
//! (`flow_retime::classic::prepare`, so the GPU compositor's synthesis gets it too).
//!
//! - **The pair's warp** ([`WarpRec`]): `effectcraft_flow::warp_detect` on the pair's Good / Best
//!   field with the drawings' segments and line maps ([`crate::flow_cels`]) and their matching
//!   (`match_segments` under the field's own global motion): the score (0..1) and the worst
//!   segments. Measured whatever Auto Rigidity says (the strip's red ticks need it).
//! - **Auto Rigidity** ([`RigidRec`], strength > 0): `effectcraft_flow::auto_rigidity` on the same
//!   inputs, with the working-size frames' structure images for the changed pixels' confidence;
//!   how many segments it replaced, which, and the score after. When it replaced any, the new
//!   field is kept in the flow library beside the pair's own (RAM, and the disk tier for
//!   footage); when it replaced none the synthesis uses the pair's own field (nothing stored).
//! - **Keys**: the base field's content (a digest of its packed vectors, confidence and size: any
//!   change of the flow options or the backend is another field), the drawings' identities and
//!   working size, the detector's settings (`WarpOpts::hash`, `WARP_VERSION`), the cels' and the
//!   matching's (`CelOpts::hash`, `MatchOpts::fields`, `MATCH_VERSION`), and for Auto Rigidity
//!   `RigidOpts::hash` (strength, `RIGIDITY_VERSION`). Records are small: a RAM map and the disk
//!   tier's records (`flow_lib::put_record`).
//! - A draft (scrubbing) only looks up: a pair without its records synthesises on its own field.
//! - [`cached`] answers `layer.flowRetimeInfo`'s `warp` without computing anything.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock, PoisonError, Weak};

use effectcraft_flow::{CelOpts, FlowField, MatchOpts, RigidOpts, WarpOpts, match_segments};

use crate::flow_lib::{self, Key, KeyHasher, PairFlow};
use crate::flow_retime::classic::PairFrames;

/// Moves every key of this module.
const KEY_VERSION: u64 = 1;

/// The RAM maps hold at most this many records (then they start over).
const MAX_RECORDS: usize = 8192;

/// A pair's warp score.
#[derive(Clone, Debug, PartialEq)]
pub struct WarpRec {
    /// 0..1.
    pub score: f32,
    /// The worst segments of the pair's first drawing (key order), worst first.
    pub worst: Vec<u32>,
}

/// What Auto Rigidity did to a pair.
#[derive(Clone, Debug, PartialEq)]
pub struct RigidRec {
    /// The replaced segments of the pair's first drawing (key order).
    pub fixed: Vec<u32>,
    /// The pair's warp score after it.
    pub after: f32,
}

/// [`analyse`]'s answer.
#[derive(Clone, Debug)]
pub struct Analysed {
    /// The field to synthesise with (Auto Rigidity's, or the pair's own).
    pub flow: Arc<PairFlow>,
    pub warp: Option<WarpRec>,
    pub rigid: Option<RigidRec>,
}

#[derive(Default)]
struct Records {
    warp: HashMap<Key, WarpRec>,
    rigid: HashMap<Key, RigidRec>,
}

fn records() -> &'static Mutex<Records> {
    static R: OnceLock<Mutex<Records>> = OnceLock::new();
    R.get_or_init(Mutex::default)
}

/// Drop every record kept in RAM and the strip's index (Edit ▸ Purge, with the flow library's RAM
/// tier).
pub fn purge() {
    *records().lock().unwrap_or_else(PoisonError::into_inner) = Records::default();
    index().lock().unwrap_or_else(PoisonError::into_inner).clear();
}

thread_local! {
    static ANALYSED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Pairs this thread measured so far (tests).
pub fn analysed() -> u64 {
    ANALYSED.with(std::cell::Cell::get)
}

/// A digest of `f`'s vectors, confidence and size (FNV-1a 64 per row in parallel, the rows folded
/// in order).
fn digest(f: &FlowField) -> u64 {
    use rayon::prelude::*;
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    let w = f.w.max(1);
    let n = f.w * f.h;
    if f.fw.len() != n || f.bw.len() != n || f.conf.len() != n || f.conf_bw.len() != n {
        return 0;
    }
    let rows: Vec<u64> = (0..f.h)
        .into_par_iter()
        .map(|y| {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for i in y * w..(y + 1) * w {
                for v in f.fw[i].iter().chain(&f.bw[i]).chain(std::iter::once(&f.conf[i])).chain(std::iter::once(&f.conf_bw[i])) {
                    h = (h ^ u64::from(v.to_bits())).wrapping_mul(PRIME);
                }
            }
            h
        })
        .collect();
    let mut h = 0xcbf2_9ce4_8422_2325u64 ^ ((f.w as u64) << 32 | f.h as u64);
    for r in rows {
        h = (h ^ r).wrapping_mul(PRIME).rotate_left(29);
    }
    h
}

/// The base field's digest, memoised by the `Arc` it is kept in (a pair's frames render many
/// in-betweens on one field).
fn digest_of(base: &Arc<PairFlow>) -> u64 {
    static MEMO: OnceLock<Mutex<Vec<(Weak<PairFlow>, u64)>>> = OnceLock::new();
    let memo = MEMO.get_or_init(Mutex::default);
    if let Some((_, d)) = memo.lock().unwrap_or_else(PoisonError::into_inner).iter().find(|(w, _)| w.upgrade().is_some_and(|a| Arc::ptr_eq(&a, base))) {
        return *d;
    }
    let d = digest(&base.field);
    let mut m = memo.lock().unwrap_or_else(PoisonError::into_inner);
    m.retain(|(w, _)| w.strong_count() > 0);
    if m.len() >= 64 {
        m.remove(0);
    }
    m.push((Arc::downgrade(base), d));
    d
}

/// A field's content digest (memoised by its `Arc`): what a cache of things made from it is keyed by.
pub fn digest_key(f: &Arc<PairFlow>) -> u64 {
    digest_of(f)
}

/// The detector's settings and the cels' and the matching's it reads ([`KEY_VERSION`] too): part
/// of the warp record's key and of [`identity`].
fn warp_identity(warp: &WarpOpts, cel: &CelOpts, matching: &MatchOpts) -> u64 {
    let mut h = KeyHasher::new();
    h.write_str("ec.flow.warp.identity");
    h.write_u64(KEY_VERSION);
    h.write_u64(warp.hash());
    h.write_u64(cel.hash());
    for (name, bits) in matching.fields() {
        h.write_str(&name);
        h.write_u64(bits);
    }
    h.write_u64(u64::from(effectcraft_flow::MATCH_VERSION));
    let k = h.finish().0;
    (k as u64) ^ ((k >> 64) as u64)
}

fn structure_identity(so: &effectcraft_flow::StructureOpts) -> u64 {
    let mut h = KeyHasher::new();
    h.write_str("ec.flow.warp.structure");
    for (name, bits) in so.fields() {
        h.write_str(name);
        h.write_u64(bits);
    }
    let k = h.finish().0;
    (k as u64) ^ ((k >> 64) as u64)
}

/// Everything besides a pair's field, its drawings and the strength (the
/// effect's own `autoRigidity`) that moves what this module makes: the detector's, the cels', the
/// matching's, Auto Rigidity's and the structure images' settings and versions, and
/// [`KEY_VERSION`]. Flow Retime's frame keys hold it (`render::ai::flow_opts_key`), so a change of
/// any of them (a Motion Weighted layer has no Cel Synth key holding `CelOpts`) re-renders frames
/// made on Auto Rigidity's field.
pub fn identity() -> u64 {
    identity_with(&WarpOpts::default(), &CelOpts::default(), &MatchOpts::on(), &RigidOpts::default(), &effectcraft_flow::StructureOpts::default())
}

fn identity_with(warp: &WarpOpts, cel: &CelOpts, matching: &MatchOpts, rigid: &RigidOpts, so: &effectcraft_flow::StructureOpts) -> u64 {
    let mut h = KeyHasher::new();
    h.write_u64(warp_identity(warp, cel, matching));
    h.write_u64(RigidOpts { strength: 0.0, ..*rigid }.hash());
    h.write_u64(structure_identity(so));
    let k = h.finish().0;
    (k as u64) ^ ((k >> 64) as u64)
}

/// The keys of drawings `a`, `b` of `src` on field `base`: (warp record, rigidity record, the rigid
/// field) and whether the disk tier may keep them.
fn keys(src: &dyn PairFrames, a: i64, b: i64, base: &Arc<PairFlow>, rigid: &RigidOpts) -> ([Key; 3], bool) {
    let (pair, size) = src.pair(a, b);
    let (lo, hi, _) = pair.ordered();
    let key_size = src.preview_size().or(size);
    let working = key_size.map_or((0, 0), |(w, h)| effectcraft_flow::working_size(w, h));
    let mut h = KeyHasher::new();
    h.write_str("ec.flow.warp");
    h.write_u64(KEY_VERSION);
    h.write_u64(pair.source);
    h.write_u64(lo);
    h.write_u64(hi);
    h.write_u64(u64::from(working.0));
    h.write_u64(u64::from(working.1));
    h.write_u64(digest_of(base));
    h.write_u64(warp_identity(&WarpOpts::default(), &CelOpts::default(), &MatchOpts::on()));
    let warp = h.finish();
    let mut r = h;
    r.write_str("rigid");
    r.write_u64(rigid.hash());
    // The structure images that refresh the changed pixels' confidence.
    r.write_u64(structure_identity(&effectcraft_flow::StructureOpts::default()));
    let rec = r.finish();
    r.write_str("field");
    ([warp, rec, r.finish()], pair.disk)
}

fn encode_warp(r: &WarpRec) -> Vec<u8> {
    let mut v = vec![];
    v.extend_from_slice(&(KEY_VERSION as u32).to_le_bytes());
    v.extend_from_slice(&r.score.to_le_bytes());
    v.extend_from_slice(&(r.worst.len() as u32).to_le_bytes());
    r.worst.iter().for_each(|s| v.extend_from_slice(&s.to_le_bytes()));
    v
}

fn encode_rigid(r: &RigidRec) -> Vec<u8> {
    let mut v = vec![];
    v.extend_from_slice(&(KEY_VERSION as u32).to_le_bytes());
    v.extend_from_slice(&r.after.to_le_bytes());
    v.extend_from_slice(&(r.fixed.len() as u32).to_le_bytes());
    r.fixed.iter().for_each(|s| v.extend_from_slice(&s.to_le_bytes()));
    v
}

/// The (version, f32, ids) layout both records share; `None` for anything else.
fn decode(raw: &[u8]) -> Option<(f32, Vec<u32>)> {
    let word = |i: usize| raw.get(i..i + 4).and_then(|b| b.try_into().ok()).map(u32::from_le_bytes);
    if u64::from(word(0)?) != KEY_VERSION {
        return None;
    }
    let v = f32::from_bits(word(4)?);
    let n = word(8)? as usize;
    if raw.len() != 12 + 4 * n || !v.is_finite() {
        return None;
    }
    Some((v, (0..n).filter_map(|k| word(12 + 4 * k)).collect()))
}

fn remember<T>(map: &mut HashMap<Key, T>, k: Key, v: T) {
    if map.len() >= MAX_RECORDS {
        map.clear();
    }
    map.insert(k, v);
}

fn lookup_warp(k: Key, disk: bool) -> Option<WarpRec> {
    if let Some(r) = records().lock().unwrap_or_else(PoisonError::into_inner).warp.get(&k) {
        return Some(r.clone());
    }
    let (score, worst) = disk.then(|| flow_lib::get_record(k)).flatten().and_then(|b| decode(&b))?;
    let r = WarpRec { score, worst };
    remember(&mut records().lock().unwrap_or_else(PoisonError::into_inner).warp, k, r.clone());
    Some(r)
}

fn lookup_rigid(k: Key, disk: bool) -> Option<RigidRec> {
    if let Some(r) = records().lock().unwrap_or_else(PoisonError::into_inner).rigid.get(&k) {
        return Some(r.clone());
    }
    let (after, fixed) = disk.then(|| flow_lib::get_record(k)).flatten().and_then(|b| decode(&b))?;
    let r = RigidRec { fixed, after };
    remember(&mut records().lock().unwrap_or_else(PoisonError::into_inner).rigid, k, r.clone());
    Some(r)
}

/// The records and the field to synthesise with that are already there (RAM, then the disk tier),
/// for drawings `a`, `b` of `src` on field `base` with Auto Rigidity `strength` (0..100).
fn found(src: &dyn PairFrames, a: i64, b: i64, base: &Arc<PairFlow>, strength: f32) -> (Analysed, [Key; 3], bool) {
    let ro = RigidOpts::with_strength(strength);
    let (k, disk) = keys(src, a, b, base, &ro);
    let warp = lookup_warp(k[0], disk);
    let rigid = ro.enabled().then(|| lookup_rigid(k[1], disk)).flatten();
    let flow = match &rigid {
        Some(r) if !r.fixed.is_empty() => flow_lib::lookup(k[2], disk),
        _ => None,
    };
    let done = Analysed { flow: flow.unwrap_or_else(|| base.clone()), warp, rigid };
    (done, k, disk)
}

/// The warp score and Auto Rigidity of drawings `a`, `b` of `src` on their flow `base` (as
/// `classic::pair_flow` answered it, in key order) at `strength` (0..100): what is cached, else
/// measured and kept (not in a `draft`). See the module docs.
pub fn analyse(src: &dyn PairFrames, a: i64, b: i64, base: Arc<PairFlow>, strength: f32, draft: bool) -> Analysed {
    let (done, k, disk) = found(src, a, b, &base, strength);
    let ro = RigidOpts::with_strength(strength);
    let complete = done.warp.is_some() && (!ro.enabled() || done.rigid.as_ref().is_some_and(|r| r.fixed.is_empty() || !Arc::ptr_eq(&done.flow, &base)));
    if complete || draft {
        return done;
    }
    // One measurement per pair at a time (parallel export threads).
    static IN_FLIGHT: OnceLock<Mutex<HashMap<Key, Arc<Mutex<()>>>>> = OnceLock::new();
    let flights = IN_FLIGHT.get_or_init(Default::default);
    let gate = flights.lock().unwrap_or_else(PoisonError::into_inner).entry(k[1]).or_default().clone();
    let out = {
        let _turn = crate::flow_lib::gate_turn(&gate);
        let (again, ..) = found(src, a, b, &base, strength);
        let complete = again.warp.is_some() && (!ro.enabled() || again.rigid.as_ref().is_some_and(|r| r.fixed.is_empty() || !Arc::ptr_eq(&again.flow, &base)));
        if complete { again } else { measure(src, a, b, base, &ro, k, disk).unwrap_or(again) }
    };
    let mut f = flights.lock().unwrap_or_else(PoisonError::into_inner);
    if f.get(&k[1]).is_some_and(|g| Arc::ptr_eq(g, &gate)) && Arc::strong_count(&gate) <= 2 {
        f.remove(&k[1]);
    }
    out
}

/// The detector (and Auto Rigidity when on) on the pair, its records stored. `None`: the
/// drawings' cels can't be had or don't fit the field.
fn measure(src: &dyn PairFrames, a: i64, b: i64, base: Arc<PairFlow>, ro: &RigidOpts, k: [Key; 3], disk: bool) -> Option<Analysed> {
    if src.cancelled() {
        return None;
    }
    let (pair, _) = src.pair(a, b);
    let (_, _, swapped) = pair.ordered();
    let (first, second) = if swapped { (b, a) } else { (a, b) };
    let co = CelOpts::default();
    let (ca, cb) = (crate::flow_cels::cel(src, first, &co)?, crate::flow_cels::cel(src, second, &co)?);
    if src.cancelled() {
        return None;
    }
    let f = &base.field;
    let fits = |s: &effectcraft_flow::Segments| (s.w, s.h) == (f.w, f.h) && s.labels.len() == f.w * f.h;
    if !fits(&ca.segments) || !fits(&cb.segments) {
        return None;
    }
    ANALYSED.with(|n| n.set(n.get() + 1));
    let wo = WarpOpts::default();
    let ev = effectcraft_flow::warp_detect::evidence(f, &ca.segments, &wo);
    let pairs = match_segments(&ca.segments, &cb.segments, Some(&ev.motion), &MatchOpts::on());
    let ws = effectcraft_flow::warp_detect::score(f, &ev, &ca.segments, &cb.segments, &pairs, &ca.lines.binary, &wo);
    let warp = WarpRec { score: ws.score, worst: ws.worst.clone() };
    remember(&mut records().lock().unwrap_or_else(PoisonError::into_inner).warp, k[0], warp.clone());
    if disk {
        flow_lib::put_record(k[0], &encode_warp(&warp));
    }
    if !ro.enabled() {
        return Some(Analysed { flow: base, warp: Some(warp), rigid: None });
    }
    // The structure images refresh the changed pixels' confidence (none: the field's own); only
    // made when a segment is flagged.
    let flagged = ws.segments.iter().any(|x| x.score > ro.threshold());
    let so = effectcraft_flow::StructureOpts::default();
    let planes = if flagged {
        crate::flow_retime::classic::working_pair(src, a, b).map(|(wa, wb)| (effectcraft_flow::structure(&wa, &so), effectcraft_flow::structure(&wb, &so)))
    } else {
        None
    };
    let weights = so.weights();
    let planes = planes.as_ref().map(|(pa, pb)| (pa, pb, weights.as_slice()));
    let (g, fixed) =
        if flagged { effectcraft_flow::auto_rigidity(f, &ca.segments, &cb.segments, &pairs, &ev, &ws, ro, planes) } else { (FlowField::default(), vec![]) };
    let after = if fixed.is_empty() { ws.score } else { effectcraft_flow::detect_warp(&g, &ca.segments, &cb.segments, &pairs, &ca.lines.binary, &wo).1.score };
    let rigid = RigidRec { fixed: fixed.iter().map(|x| x.id).collect(), after };
    let flow = if fixed.is_empty() { base } else { flow_lib::insert(k[2], PairFlow { field: g, dissimilarity: base.dissimilarity }, disk) };
    remember(&mut records().lock().unwrap_or_else(PoisonError::into_inner).rigid, k[1], rigid.clone());
    if disk {
        flow_lib::put_record(k[1], &encode_rigid(&rigid));
    }
    Some(Analysed { flow, warp: Some(warp), rigid: Some(rigid) })
}

/// The records drawings `a`, `b` of `src` already have on field `base` at `strength`: never
/// computes (`layer.flowRetimeInfo`).
pub fn cached(src: &dyn PairFrames, a: i64, b: i64, base: &Arc<PairFlow>, strength: f32) -> (Option<WarpRec>, Option<RigidRec>) {
    let (done, ..) = found(src, a, b, base, strength);
    (done.warp, done.rigid)
}

/// Show ▸ Warp: the per-pixel evidence of drawings `a`, `b` of `src` on field `base`
/// (key order; the first drawing's grid), and the segments of the first drawing Auto Rigidity
/// replaced (from its record; none without one), for the heatmap. `None`: no cel of the first
/// drawing at the field's size.
pub fn evidence(
    src: &dyn PairFrames,
    a: i64,
    b: i64,
    base: &Arc<PairFlow>,
    strength: f32,
) -> Option<(effectcraft_flow::Evidence, Arc<effectcraft_flow::Cel>, Vec<u32>)> {
    let (pair, _) = src.pair(a, b);
    let (_, _, swapped) = pair.ordered();
    let first = if swapped { b } else { a };
    let ca = crate::flow_cels::cel(src, first, &CelOpts::default())?;
    let f = &base.field;
    if (ca.segments.w, ca.segments.h) != (f.w, f.h) {
        return None;
    }
    let ev = effectcraft_flow::warp_detect::evidence(f, &ca.segments, &WarpOpts::default());
    let (_, rigid) = cached(src, a, b, base, strength);
    Some((ev, ca, rigid.map(|r| r.fixed).unwrap_or_default()))
}

// ---------------------------------------------------------------- the strip's index

/// One drawing pair's warp as `layer.flowRetimeInfo` reports it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Row {
    /// The drawings, earlier first.
    pub a: i64,
    pub b: i64,
    pub score: f32,
    /// Segments Auto Rigidity replaced (`None`: measured at another strength, or off).
    pub fixed: Option<u32>,
    /// The pair's mean forward confidence (0..1).
    pub conf: f32,
}

type IndexKey = (u64, u8, effectcraft_flow::Prep); // The whole prep (its Motion Sensitivity too)

/// Per layer source, quality and Tracking Prep: the pairs measured this session (strength, score,
/// fixed).
fn index() -> &'static Mutex<HashMap<IndexKey, std::collections::BTreeMap<(i64, i64), (f32, f32, Option<u32>, f32)>>> {
    static I: OnceLock<Mutex<HashMap<IndexKey, std::collections::BTreeMap<(i64, i64), (f32, f32, Option<u32>, f32)>>>> = OnceLock::new();
    I.get_or_init(Mutex::default)
}

fn index_key(source: u64, quality: crate::flow_retime::Quality, prep: effectcraft_flow::Prep) -> IndexKey {
    (source, quality as u8, prep)
}

/// Remember what [`analyse`] answered for drawings `a`, `b` of the layer source `source` (its
/// `SourcePos::id`) at `quality`, `prep` and `strength` (the strip's red ticks).
pub fn note(source: u64, quality: crate::flow_retime::Quality, prep: effectcraft_flow::Prep, a: i64, b: i64, strength: f32, r: &Analysed) {
    let Some(w) = &r.warp else { return };
    let fixed = r.rigid.as_ref().map(|x| x.fixed.len() as u32);
    let c = &r.flow.field.conf;
    let conf = if c.is_empty() { 1.0 } else { (c.iter().map(|v| if v.is_finite() { f64::from(*v) } else { 0.0 }).sum::<f64>() / c.len() as f64) as f32 };
    note_row(source, quality, prep, Row { a, b, score: w.score, fixed, conf }, strength);
}

/// [`note`]'s record of one pair (`row.fixed` measured at `strength`); the problem
/// list's tests make their pairs with it.
pub fn note_row(source: u64, quality: crate::flow_retime::Quality, prep: effectcraft_flow::Prep, row: Row, strength: f32) {
    let mut ix = index().lock().unwrap_or_else(PoisonError::into_inner);
    let m = ix.entry(index_key(source, quality, prep)).or_default();
    if m.len() >= 100_000 {
        m.clear();
    }
    m.insert((row.a.min(row.b), row.a.max(row.b)), (strength, row.score, row.fixed, row.conf));
}

/// The pairs of layer source `source` measured at `quality` / `prep`, in drawing order; `fixed`
/// only where they were measured at `strength`. Never computes.
pub fn rows(source: u64, quality: crate::flow_retime::Quality, prep: effectcraft_flow::Prep, strength: f32) -> Vec<Row> {
    let ix = index().lock().unwrap_or_else(PoisonError::into_inner);
    let Some(m) = ix.get(&index_key(source, quality, prep)) else { return vec![] };
    m.iter().map(|(&(a, b), &(st, score, fixed, conf))| Row { a, b, score, fixed: if st == strength { fixed } else { None }, conf }).collect()
}

#[cfg(test)]
#[path = "flow_warp_tests.rs"]
mod tests;

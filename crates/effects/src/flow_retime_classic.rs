//! Flow Retime's **Motion Weighted** and **Cel Synth**:
//! the classic render path (the CPU's; the GPU compositor shares everything but the
//! synthesis, [`prepare`]).
//!
//! For an in-between `w` of the way from drawing `a` to drawing `b`:
//!
//! 1. **The pair's flow** ([`pair_flow`]): the host's full-resolution source frames
//!    ([`EffectHost::flow_pixels`]: independent of the preview resolution and the proxy) resampled
//!    to `effectcraft_flow::working_size` (long side ≤ 1920), then the Good field (
//!    through [`flow_lib::estimator`]: the app's GPU, else the CPU) or the Draft one
//!    (`estimate_draft`: Pixel Motion's block matching + the consistency stage).
//!    kept in [`flow_lib`] (RAM, then the disk cache for footage), keyed by the frames' identities
//!    ([`EffectHost::flow_source`]; a precomp or a host without them: the layer's source identity
//!    and the virtual frames, RAM only), the quality, the options, the working size and the
//!    backend. Half and Full previews and an export share it: the flow never depends on the
//!    buffer. The pair's scene-cut dissimilarity is measured once with it. The field runs from
//!    the pair's first frame in key order (lower identity first; footage: the
//!    earlier file frame, [`pair_of`]), so reverse play reuses it.
//! 2. **The cut guard**: Hold at Cuts ▸ Auto uses the AI Engine's threshold
//!    ([`EffectHost::cut_threshold`]; none: no guard), ▸ On that or 0.35, ▸ Off never. A pair
//!    more dissimilar than the threshold (`raster::cuts::dissimilarity` on the working-size
//!    frames) holds the nearer drawing.
//! 3. **The synthesis** on the drawings as the layer shows them (`self_frame(d, 0)`, the render's
//!    resolution), with the field `scaled_to` that size: `effectcraft_flow::motion_weighted` or
//!    `cel_synth`, the fail-safe's 16 px tiles / 6 px seam scaled from the working size.
//!
//! **Quality ▸ Best** ([`best_flow`], [`host_flow`]): the Good flow, the neural
//! flow and the camera's homography fused; without the flow model Good (a final render stops).
//!
//! Cel Synth's **Line Layer** and **Palette Snap** ([`synthesize_with`]): each
//! drawing's strokes and quantisation at the render's size come from `flow_cels::synth_prep`
//! (RAM, per drawing), so a pair's frames only pay for the in-between.
//!
//! A draft render (scrubbing) whose pair has no flow yet cross-fades instead of estimating one.
//! Holds (weight 0 / 1, before the first / after the last drawing) never get here: no flow.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use effectcraft_flow::{FlowField, FlowOpts, Prep, SynthOpts};
use effectcraft_raster::cuts;

use super::{Interp, Quality, Settings, SourcePos, blend};
pub use crate::flow_lib::PairFlow;
use crate::flow_lib::{self, Backend, Estimator, FlowReq, Key, PairId};
use crate::{Buf, EffectHost, Image};

/// On's threshold when the AI Engine's guard is off (the AI Engine's default).
pub const CUT_GUARD_ON: f32 = 0.35;

static ESTIMATES: AtomicU64 = AtomicU64::new(0);

/// Flows estimated so far in this process (tests count them).
pub fn estimates() -> u64 {
    ESTIMATES.load(Ordering::SeqCst)
}

static INBETWEENS: AtomicU64 = AtomicU64::new(0);

/// Motion Weighted / Cel Synth in-betweens asked of [`inbetween`] so far in this
/// process (tests count them: Pixel Motion Blur's fast path renders none).
pub fn inbetweens() -> u64 {
    INBETWEENS.load(Ordering::SeqCst)
}

/// Drop every flow kept in RAM ([`flow_lib::purge`]).
pub fn clear_cache() {
    flow_lib::purge();
    crate::flow_warp::purge(); // The warp records
    crate::flow_fix::purge(); // Warp Fix's resolutions and masks
    crate::flow_layers::purge(); // The layered fields
}

/// The RAM key of virtual drawings `a`, `b` of a layer whose source is `source`
/// ([`SourcePos::id`]) at `quality` on the CPU: where a host without [`EffectHost::flow_source`]
/// (a precomp, a test stub) caches the pair.
pub fn pair_key(source: u64, a: i64, b: i64, quality: Quality) -> Key {
    flow_lib::pair_key(source, a as u64, b as u64, &FlowReq::new(quality, None), Backend::Cpu)
}

/// The flow under `key` in RAM, if it is there.
pub fn cached(key: &Key) -> Option<Arc<PairFlow>> {
    flow_lib::lookup(*key, false)
}

/// Where a pair's frames come from: their identities and full-resolution pixels
/// (an effect host, [`HostFrames`]; the renderer's Analyze Motion job).
pub trait PairFrames {
    /// The pair of (virtual) drawings `a`, `b`: its [`PairId`] and the frames' size (`None`:
    /// unknown before decoding; the key then leaves the working size out).
    fn pair(&self, a: i64, b: i64) -> (PairId, Option<(u32, u32)>);
    /// (Virtual) frame `k` at full resolution.
    fn pixels(&self, k: i64) -> Option<Arc<Image>>;
    /// Preview-scaled dimensions when `pixels` returns a below-Full precomp render (`None` for
    /// Full/Export or footage): isolates preview cache entries from Full/Export.
    fn preview_size(&self) -> Option<(u32, u32)> {
        None
    }
    /// Nominal precomp dimensions `(width, height)` when `preview_size` is `Some(...)`.
    fn nominal_size(&self) -> Option<(u32, u32)> {
        None
    }
    /// Whether the current render has been cancelled.
    fn cancelled(&self) -> bool {
        false
    }
}

/// [`PairFrames`] through an effect host: footage frames by their file identity (the disk tier
/// keeps them), anything else by the layer's source identity `source` ([`SourcePos::id`]) and the
/// virtual frames (RAM only).
pub struct HostFrames<'a> {
    pub h: &'a dyn EffectHost,
    pub source: u64,
}

impl PairFrames for HostFrames<'_> {
    fn pair(&self, a: i64, b: i64) -> (PairId, Option<(u32, u32)>) {
        pair_of(self.h.flow_source(a), self.h.flow_source(b), self.source, a, b)
    }
    fn pixels(&self, k: i64) -> Option<Arc<Image>> {
        self.h.flow_pixels(k)
    }
    fn preview_size(&self) -> Option<(u32, u32)> {
        self.h.flow_preview_size()
    }
    fn nominal_size(&self) -> Option<(u32, u32)> {
        self.h.flow_nominal_size()
    }
    fn cancelled(&self) -> bool {
        self.h.cancelled()
    }
}

/// The [`PairId`] of virtual drawings `a`, `b` with their source frames `fa`, `fb`
/// ([`EffectHost::flow_source`]; `source`: the layer's [`SourcePos::id`] when they're unknown).
///
/// Two footage frames are ordered by their place in the file (`index`), not
/// by their identities: an identity is a hash of the file's path and modified time, so ordering
/// by it made the field's direction (and so the in-between) change when the footage was moved,
/// copied or regenerated. Their `PairId` is the frames' file positions under a source that
/// folds in both identities (the key still changes with the frames).
pub fn pair_of(
    fa: Option<crate::source_frame::SourceFrame>,
    fb: Option<crate::source_frame::SourceFrame>,
    source: u64,
    a: i64,
    b: i64,
) -> (PairId, Option<(u32, u32)>) {
    match (fa, fb) {
        (Some(fa), Some(fb)) if fa.source == fb.source && !fa.comp && !fb.comp && fa.index != fb.index => {
            let (lo, hi) = if fa.index < fb.index { (fa.frame, fb.frame) } else { (fb.frame, fa.frame) };
            let mut h = effectcraft_cachestore::KeyHasher::new();
            h.write_str("ec.flow.pairInFileOrder");
            h.write_u64(fa.source);
            h.write_u64(lo);
            h.write_u64(hi);
            let pair = h.finish().0 as u64;
            // The file position as an unsigned number in the same order.
            let pos = |i: i64| (i as u64) ^ (1 << 63);
            (PairId { source: pair, a: pos(fa.index), b: pos(fb.index), disk: true }, Some(fa.size))
        }
        // One drawing (`pair(k, k)`: per-drawing keys) or frames at one file position.
        (Some(fa), Some(fb)) if fa.source == fb.source && !fa.comp && !fb.comp => {
            (PairId { source: fa.source, a: fa.frame, b: fb.frame, disk: true }, Some(fa.size))
        }
        _ => (PairId { source, a: a as u64, b: b as u64, disk: false }, None),
    }
}

/// The flow of drawings `a`, `b` at `quality`, and whether it runs from `b` to `a` (the key order
/// is the frames' identities, lower first): cached, else measured on the full-resolution source
/// frames at the working size (Good: with `est`) and stored. `draft` (a scrub): only a cached
/// one. `None`: no source pixels, frames of different sizes, or a draft's miss.
pub fn pair_flow(src: &dyn PairFrames, a: i64, b: i64, quality: Quality, est: &dyn Estimator, draft: bool) -> Option<(Arc<PairFlow>, bool)> {
    pair_flow_ahead(src, a, b, quality, Prep::None, est, draft, None)
}

/// [`pair_flow`] with Tracking Prep `prep` (Good / Best's Good input; Draft has no
/// structure image).
pub fn pair_flow_prep(src: &dyn PairFrames, a: i64, b: i64, quality: Quality, prep: Prep, est: &dyn Estimator, draft: bool) -> Option<(Arc<PairFlow>, bool)> {
    pair_flow_ahead(src, a, b, quality, prep, est, draft, None)
}

/// A pair's working-size frames (key order, [`working_pair`]) and their seed
/// ([`Estimator::seed`]), made ahead by an in-order run (Analyze Motion) while the previous pair
/// computes.
pub struct Ahead {
    /// The drawings, as passed to [`pair_flow_ahead`].
    pub a: i64,
    pub b: i64,
    pub wa: Arc<Image>,
    pub wb: Arc<Image>,
    pub seed: Option<effectcraft_flow::Seed>,
}

/// The frames [`pair_flow`] measures drawings `a`, `b` on: the pair's frames in key
/// order at the working size; `None` without source pixels or for frames of different sizes.
pub fn working_pair(src: &dyn PairFrames, a: i64, b: i64) -> Option<(Image, Image)> {
    if src.cancelled() {
        return None;
    }
    let (pair, _) = src.pair(a, b);
    let (_, _, swapped) = pair.ordered();
    let (first, second) = if swapped { (b, a) } else { (a, b) };
    let pa = src.pixels(first)?;
    if src.cancelled() {
        return None;
    }
    let pb = src.pixels(second)?;
    if (pa.width, pa.height) != (pb.width, pb.height) || pa.width == 0 || pa.height == 0 {
        return None;
    }
    Some((effectcraft_flow::to_working(&pa, pa.width, pa.height), effectcraft_flow::to_working(&pb, pb.width, pb.height)))
}

/// Whether [`pair_flow`] would answer drawings `a`, `b` from the flow library.
pub fn has_flow(src: &dyn PairFrames, a: i64, b: i64, quality: Quality, prep: Prep, est: &dyn Estimator) -> bool {
    let quality = if quality == Quality::Best { Quality::Good } else { quality }; // As `pair_flow`
    let (pair, size) = src.pair(a, b);
    // Tracking Prep; a GPU Draft's own key (`flow_lib::req_for`).
    let key_size = if pair.disk { src.preview_size().or(size) } else { src.preview_size() };
    let (req, want) = flow_lib::req_for(est, quality, prep, key_size);
    flow_lib::lookup(flow_lib::pair_key(pair.source, pair.a, pair.b, &req, want), pair.disk).is_some()
}

/// [`pair_flow`] with the frames and seed of `ahead` when it is this pair's (the
/// same field: the seed is the same function of the same frames). and Tracking
/// Prep `prep`.
#[allow(clippy::too_many_arguments)]
pub fn pair_flow_ahead(
    src: &dyn PairFrames,
    a: i64,
    b: i64,
    quality: Quality,
    prep: Prep,
    est: &dyn Estimator,
    draft: bool,
    ahead: Option<Ahead>,
) -> Option<(Arc<PairFlow>, bool)> {
    pair_flow_guided(src, a, b, quality, prep, est, draft, ahead, None)
}

/// [`pair_flow_ahead`] honouring the pair's `guides` (`a` → `b`, layer pixels;
/// `flow_guides`): a Good field computed with them (`Estimator::good_guided`) and keyed by them
/// ([`crate::flow_guides::guided_req`]). Draft's block matching ignores them; `None`: exactly
/// [`pair_flow_ahead`].
#[allow(clippy::too_many_arguments)]
pub fn pair_flow_guided(
    src: &dyn PairFrames,
    a: i64,
    b: i64,
    quality: Quality,
    prep: Prep,
    est: &dyn Estimator,
    draft: bool,
    ahead: Option<Ahead>,
    guides: Option<&crate::flow_guides::PairGuides>,
) -> Option<(Arc<PairFlow>, bool)> {
    // Best needs a neural source ([`best_flow`]): without one, Good.
    let quality = if quality == Quality::Best { Quality::Good } else { quality };
    let (pair, size) = src.pair(a, b);
    let (_, _, swapped) = pair.ordered();
    // Tracking Prep; a GPU Draft's own key (`flow_lib::req_for`).
    let key_size = if pair.disk { src.preview_size().or(size) } else { src.preview_size() };
    let (req, unguided) = flow_lib::req_for(est, quality, prep, key_size);
    // The guides in key order (the field runs from the first frame in key order).
    let guides = guides.filter(|_| quality != Quality::Draft).map(|g| g.ordered(swapped)).filter(|g| !g.is_empty());
    let (req, want) = match &guides {
        Some(g) => (crate::flow_guides::guided_req(req, g), est.backend_guided(&FlowOpts::prepped(prep))),
        None => (req, unguided),
    };
    if draft {
        return flow_lib::lookup(flow_lib::pair_key(pair.source, pair.a, pair.b, &req, want), pair.disk).map(|f| (f, swapped));
    }
    if src.cancelled() {
        return None;
    }
    let pf = flow_lib::get_or_compute(&pair, &req, want, || {
        if src.cancelled() {
            return None;
        }
        let (wa, wb, seed) = match ahead.filter(|x| (x.a, x.b) == (a, b)) {
            Some(x) => (x.wa, x.wb, x.seed),
            None => {
                let (wa, wb) = working_pair(src, a, b)?;
                (Arc::new(wa), Arc::new(wb), None)
            }
        };
        if src.cancelled() {
            return None;
        }
        let (field, got) = match (quality, &guides) {
            // Segment Anchors: the anchor field from the drawings' cached cels
            // (`flow_cels`) under the seed's global motion, then the estimator's anchored field.
            (Quality::Good | Quality::Best, g) if prep.anchored() => {
                let opts = FlowOpts::prepped(prep);
                let seed = seed.or_else(|| est.seed_with(&wa, &wb, &opts));
                let motion = seed.as_ref().and_then(|s| s.motion);
                let anchors = pair_anchors(src, a, b, (wa.width, wa.height), motion.as_ref());
                let guides = match g {
                    Some(g) => {
                        let first = if swapped { b } else { a };
                        g.scaled(crate::flow_guides::to_working_scale(src, if pair.disk { size } else { None }, first, &wa)?)
                    }
                    None => effectcraft_flow::Guides::default(),
                };
                if src.cancelled() {
                    return None;
                }
                est.good_anchored(&wa, &wb, &opts, seed, anchors.as_ref(), &guides)?
            }
            // The guides, source pixels scaled to the working grid.
            (Quality::Good | Quality::Best, Some(g)) => {
                let first = if swapped { b } else { a };
                let k = crate::flow_guides::to_working_scale(src, if pair.disk { size } else { None }, first, &wa)?;
                est.good_guided(&wa, &wb, &FlowOpts::prepped(prep), seed, &g.scaled(k))?
            }
            // Tracking Prep's structure channels (none: the estimator's Good).
            (Quality::Good | Quality::Best, None) => est.good_with(&wa, &wb, &FlowOpts::prepped(prep), seed)?,
            // Draft: the estimator's coarse DIS on the GPU, else block matching.
            (Quality::Draft, _) if want == Backend::Gpu => est.good_with(&wa, &wb, &FlowOpts::draft(prep), None)?,
            (Quality::Draft, _) => (effectcraft_flow::estimate_draft(&wa, &wb).ok()?, Backend::Cpu),
        };
        let dissimilarity = cuts::dissimilarity(&cuts::signature(&wa), &cuts::signature(&wb));
        ESTIMATES.fetch_add(1, Ordering::SeqCst);
        Some((PairFlow { field, dissimilarity }, got))
    })?;
    Some((pf, swapped))
}

/// The segment anchors' field of drawings `a`, `b` (key order, as the pair's flow
/// runs) from their cached cels (`flow_cels::cel`, `CelOpts::default()`: what `flow::segment_anchors`
/// makes them with) under the global `motion`; `None` when a cel can't be had or isn't `size`
/// (the estimator then makes its own).
pub fn pair_anchors(src: &dyn PairFrames, a: i64, b: i64, size: (u32, u32), motion: Option<&effectcraft_track::solve::Homography>) -> Option<FlowField> {
    let (pair, _) = src.pair(a, b);
    let (_, _, swapped) = pair.ordered();
    let (first, second) = if swapped { (b, a) } else { (a, b) };
    let co = effectcraft_flow::CelOpts::default();
    let (ca, cb) = (crate::flow_cels::cel(src, first, &co)?, crate::flow_cels::cel(src, second, &co)?);
    let fits = |s: &effectcraft_flow::Segments| (s.w, s.h) == (size.0 as usize, size.1 as usize);
    if !fits(&ca.segments) || !fits(&cb.segments) {
        return None;
    }
    Some(effectcraft_flow::anchors_of(&ca.segments, &cb.segments, motion, &effectcraft_flow::MatchOpts::on()).2)
}

/// The scene-cut threshold Hold at Cuts asks for (`cut_guard`: `None` Auto, `Some(on)`), with the
/// AI Engine's threshold `engine` (`None`: off or no engine).
pub fn cut_threshold(cut_guard: Option<bool>, engine: Option<f32>) -> Option<f32> {
    let engine = engine.filter(|t| t.is_finite() && *t > 0.0);
    match cut_guard {
        None => engine,
        Some(true) => Some(engine.unwrap_or(CUT_GUARD_ON)),
        Some(false) => None,
    }
}

/// What an in-between needs before its synthesis.
pub enum Prepared {
    /// The frame to show without a synthesis: the nearer drawing (a cut, a missing flow, drawings
    /// that can't be paired) or a draft's cross-fade.
    Done(Buf),
    /// Synthesise `t` of the way from `lo` to `hi` (the pair's key order) along `flow.field`.
    /// `drawings`: `lo`'s and `hi`'s (virtual) drawings, `source` the layer's
    /// [`SourcePos::id`] (Cel Synth's per-drawing preparation is cached by them).
    Synth {
        lo: Buf,
        hi: Buf,
        flow: Arc<PairFlow>,
        t: f32,
        drawings: [i64; 2],
        source: u64,
        /// Warp Fix ▸ In front / Behind: the splat depth on the field's grid (Cel
        /// Synth only; the GPU leaves such a pair to the CPU's synthesis).
        depth: Option<Arc<effectcraft_flow::splat::ZOverride>>,
    },
}

/// The in-between `w` (0 < w < 1) of the way from drawing `a` to `b` with `s`'s
/// Motion Weighted / Cel Synth up to its synthesis: the drawings, the pair's flow (Good fields
/// with `est`), the cut guard. `None` when the drawings can't be had (the caller holds).
pub fn prepare(h: &dyn EffectHost, s: &Settings, sp: &SourcePos, a: i64, b: i64, w: f64, est: &dyn Estimator) -> Option<Prepared> {
    if !s.interp.classic() || !w.is_finite() {
        return None;
    }
    let (fa, fb) = (h.self_frame(a, 0)?, h.self_frame(b, 0)?);
    let nearer = |fa: Buf, fb: Buf| if w < 0.5 { fa } else { fb };
    if fa.offset != fb.offset || fa.scale != fb.scale || fa.img.width != fb.img.width || fa.img.height != fb.img.height || fa.img.data.is_empty() {
        return Some(Prepared::Done(nearer(fa, fb)));
    }
    // Vectors In, Track Layer, the FG mattes' layered in-between.
    if let Some(p) = crate::flow_layers::prepare(h, s, sp, a, b, w, &fa, &fb, est) {
        return Some(p);
    }
    // Scrubbing: no flow estimated while the playhead moves; the pair cross-fades until it has one.
    // The field (`pair_field`) shared with the in-between's motion.
    let (pf, swapped, depth) = match pair_field(h, s, sp, a, b, est) {
        PairField::Flow { pf, swapped, depth } => (pf, swapped, depth),
        PairField::Missing => return Some(Prepared::Done(if h.draft() { blend(fa, fb, w) } else { nearer(fa, fb) })),
        PairField::Cut => return Some(Prepared::Done(nearer(fa, fb))),
    };
    // The field runs from the pair's first frame in key order: a swapped pair swaps the sides.
    let (lo, hi, t, drawings) = if swapped { (fb, fa, 1.0 - w, [b, a]) } else { (fa, fb, w, [a, b]) };
    Some(Prepared::Synth { lo, hi, flow: pf, t: t as f32, drawings, source: sp.id, depth })
}

/// The field a Motion Weighted / Cel Synth pair is synthesised on ([`pair_field`]).
pub enum PairField {
    /// The field (Auto Rigidity and Warp Fix applied), whether it runs from `b` to `a`, and Cel
    /// Synth's splat depth (Warp Fix ▸ In front / Behind).
    Flow { pf: Arc<PairFlow>, swapped: bool, depth: Option<Arc<effectcraft_flow::splat::ZOverride>> },
    /// No flow (a draft's miss, no source pixels): the pair cross-fades or holds.
    Missing,
    /// The cut guard holds the pair.
    Cut,
}

/// [`prepare`]'s field of drawings `a`, `b` without the layers group: the pair's
/// guided flow at `s`'s quality ([`host_flow_guided`]; Best through the host's neural flow), the
/// cut guard, Auto Rigidity (Good / Best) and Warp Fix's fixes. The in-between's motion
/// (`flow_retime::motion`) reads the same field the picture is made on.
pub fn pair_field(h: &dyn EffectHost, s: &Settings, sp: &SourcePos, a: i64, b: i64, est: &dyn Estimator) -> PairField {
    // Best through the host's neural flow ([`host_flow`]).
    // The pair's guides (none: the unguided flow).
    let guides = crate::flow_guides::pair(h, s, a, b);
    let Some((pf, swapped)) = host_flow_guided(h, sp.id, a, b, s.quality, s.prep, est, h.draft(), guides.as_ref()) else {
        // A draft's miss (the pair cross-fades until its flow is measured) is
        // provisional: shown, kept by no cache (the viewer's keys don't fold the flow library).
        if h.draft() {
            h.provisional();
        }
        return PairField::Missing;
    };
    if cut_threshold(s.cut_guard, h.cut_threshold()).is_some_and(|th| pf.dissimilarity > th) {
        return PairField::Cut;
    }
    // The pair's warp score and Auto Rigidity (Good / Best; Draft's block matching
    // is a speed tier and keeps its field). When Auto Rigidity is 0 and Show Warp is off, read
    // any cached warp record without blocking the frame render on 1080p cel extraction/matching.
    let pf = if s.quality == Quality::Draft {
        pf
    } else {
        let lookup_only = h.draft() || (s.auto_rigidity <= 0.0 && !s.show_warp);
        let r = crate::flow_warp::analyse(&HostFrames { h, source: sp.id }, a, b, pf, s.auto_rigidity, lookup_only);
        crate::flow_warp::note(sp.id, s.quality, s.prep, a, b, s.auto_rigidity, &r);
        r.flow
    };
    // Warp Fix's flow fixes on the pair (after Auto Rigidity: a fix wins); custom:
    // And Cel Synth's splat depth (In front / Behind).
    let (pf, depth) = match crate::flow_fix::active(s, h) {
        Some(set) => {
            let shot = crate::flow_fix::Shot::of(&h.drawings(), sp.frames);
            let frames = HostFrames { h, source: sp.id };
            let depth = if s.interp == Interp::CelSynth { crate::flow_fix::depth(&frames, &shot, set, a, b) } else { None };
            (crate::flow_fix::fixed_flow(&frames, &shot, set, a, b, pf, h.draft()), depth)
        }
        None => (pf, None),
    };
    PairField::Flow { pf, swapped, depth }
}

/// The in-between `w` (0 < w < 1) of the way from drawing `a` to `b` with `s`'s Motion Weighted /
/// Cel Synth; `None` when the drawings or their flow can't be had (the caller holds).
pub fn inbetween(h: &dyn EffectHost, s: &Settings, sp: &SourcePos, a: i64, b: i64, w: f64) -> Option<Buf> {
    INBETWEENS.fetch_add(1, Ordering::SeqCst);
    match prepare(h, s, sp, a, b, w, &*flow_lib::estimator())? {
        Prepared::Done(b) => Some(b),
        Prepared::Synth { lo, hi, flow, t, drawings, source, depth } => {
            let preps = cel_preps(h, s, source, drawings, &lo, &hi);
            let img = synthesize_z(&lo.img, &hi.img, &flow.field, t, s, preps.as_ref().map(|(x, y)| (&**x, &**y)), depth.as_deref());
            Some(Buf { img, offset: lo.offset, scale: lo.scale, draw_scale: lo.draw_scale })
        }
    }
}

/// The in-between `t` of `a` → `b` (at their size) along `field` (at the working size).
pub fn synthesize(a: &Image, b: &Image, field: &FlowField, t: f32, interp: Interp, hold_below: f32) -> Image {
    let (w, h) = (a.width as usize, a.height as usize);
    let scaled;
    let f = if (field.w, field.h) == (w, h) {
        field
    } else {
        scaled = field.scaled_to(w, h);
        &scaled
    };
    let k = if field.w > 0 { w as f64 / field.w as f64 } else { 1.0 };
    let opts = SynthOpts::scaled(hold_below, k);
    match interp {
        Interp::MotionWeighted => effectcraft_flow::motion_weighted(a, b, f, t, &opts),
        _ => effectcraft_flow::cel_synth(a, b, f, t, &opts),
    }
}

/// [`synthesize`] with `s`'s Line Layer and Palette Snap (Cel Synth only) and the
/// drawings' preparations made ahead (`None`: made here when needed).
pub fn synthesize_with(
    a: &Image,
    b: &Image,
    field: &FlowField,
    t: f32,
    s: &Settings,
    preps: Option<(&effectcraft_flow::DrawingPrep, &effectcraft_flow::DrawingPrep)>,
) -> Image {
    if s.interp != Interp::CelSynth || !cel_extras(s) {
        return synthesize(a, b, field, t, s.interp, s.hold_below);
    }
    let (w, h) = (a.width as usize, a.height as usize);
    let scaled;
    let f = if (field.w, field.h) == (w, h) {
        field
    } else {
        scaled = field.scaled_to(w, h);
        &scaled
    };
    let k = if field.w > 0 { w as f64 / field.w as f64 } else { 1.0 };
    let opts = SynthOpts::scaled(s.hold_below, k).with_cel(s.line_layer, s.palette_snap);
    effectcraft_flow::cel_synth_prepped(a, b, f, t, &opts, preps)
}

/// [`synthesize_with`] with Warp Fix's splat depth `z` (on the field's grid; Cel
/// Synth only; `None`: exactly [`synthesize_with`]).
pub fn synthesize_z(
    a: &Image,
    b: &Image,
    field: &FlowField,
    t: f32,
    s: &Settings,
    preps: Option<(&effectcraft_flow::DrawingPrep, &effectcraft_flow::DrawingPrep)>,
    z: Option<&effectcraft_flow::splat::ZOverride>,
) -> Image {
    let Some(z) = z.filter(|_| s.interp == Interp::CelSynth) else { return synthesize_with(a, b, field, t, s, preps) };
    let (w, h) = (a.width as usize, a.height as usize);
    let scaled;
    let f = if (field.w, field.h) == (w, h) {
        field
    } else {
        scaled = field.scaled_to(w, h);
        &scaled
    };
    let k = if field.w > 0 { w as f64 / field.w as f64 } else { 1.0 };
    let opts = SynthOpts::scaled(s.hold_below, k).with_cel(s.line_layer, s.palette_snap);
    effectcraft_flow::synth::cel_synth_z(a, b, f, t, &opts, preps, Some(&z.scaled_to(w, h)))
}

/// Cel Synth's Line Layer or Palette Snap is on in `s`.
pub fn cel_extras(s: &Settings) -> bool {
    s.interp == Interp::CelSynth && (s.line_layer || s.palette_snap > 0.0)
}

/// The preparations of the pair's drawings `drawings` (`lo`'s, `hi`'s) as `lo` and
/// `hi` show them, from `flow_cels::synth_prep` (`None` when `s` needs none).
pub fn cel_preps(
    h: &dyn EffectHost,
    s: &Settings,
    source: u64,
    drawings: [i64; 2],
    lo: &Buf,
    hi: &Buf,
) -> Option<(Arc<effectcraft_flow::DrawingPrep>, Arc<effectcraft_flow::DrawingPrep>)> {
    if !cel_extras(s) {
        return None;
    }
    let frames = HostFrames { h, source };
    Some((crate::flow_cels::synth_prep(&frames, drawings[0], lo), crate::flow_cels::synth_prep(&frames, drawings[1], hi)))
}

// ---------------------------------------------------------------- Quality ▸ Best

/// What [`best_flow`] found.
#[derive(Debug)]
pub enum Best {
    /// The fused flow and whether it runs from `b` to `a`.
    Flow(Arc<PairFlow>, bool),
    /// No flow model here (no AI frame engine, or GMFSS union's flow graph isn't installed).
    NoModel,
    /// An input couldn't be had (why).
    Failed(String),
    /// A draft (scrub) whose pair has no fused flow yet: only cached flows are looked up.
    Miss,
}

/// Where Best's neural candidate comes from: the flow model's identity (part of the
/// key) and a pair's neural flow (`flow_lib::neural`, in key order).
pub trait NeuralPairs {
    fn model(&self) -> Option<u64>;
    fn neural(&self, a: i64, b: i64) -> Option<(Arc<PairFlow>, bool)>;
    /// The smallest short side (px) of a working-size pair whose neural flow is
    /// asked for ([`EffectHost::neural_min_side`]); a smaller pair is fused without it. 0: no floor.
    fn min_side(&self) -> u32 {
        0
    }
}

/// [`NeuralPairs`] through an effect host ([`EffectHost::flow_model`], [`EffectHost::neural_flow`]).
pub struct HostNeural<'a> {
    pub h: &'a dyn EffectHost,
    pub source: u64,
}

impl NeuralPairs for HostNeural<'_> {
    fn model(&self) -> Option<u64> {
        self.h.flow_model()
    }
    fn neural(&self, a: i64, b: i64) -> Option<(Arc<PairFlow>, bool)> {
        self.h.neural_flow(self.source, a, b)
    }
    fn min_side(&self) -> u32 {
        self.h.neural_min_side()
    }
}

/// Quality ▸ Best's flow of drawings `a`, `b`: cached under
/// [`flow_lib::fused_req`] (every input's key) and the fusion's backend, else the pair's Good flow
/// ([`pair_flow`], cached as Good), its neural flow (`nn`) and the camera's homography
/// (`flow::global_motion` of the working-size frames) fused by `est` and stored. `draft`: only a
/// cached one.
pub fn best_flow(src: &dyn PairFrames, a: i64, b: i64, est: &dyn Estimator, draft: bool, nn: &dyn NeuralPairs) -> Best {
    best_flow_prep(src, a, b, Prep::None, est, draft, nn)
}

/// [`best_flow`] whose Good input has Tracking Prep `prep` (keyed by it).
pub fn best_flow_prep(src: &dyn PairFrames, a: i64, b: i64, prep: Prep, est: &dyn Estimator, draft: bool, nn: &dyn NeuralPairs) -> Best {
    best_flow_guided(src, a, b, prep, est, draft, nn, None)
}

/// [`best_flow_prep`] honouring the pair's `guides` (`a` → `b`, layer pixels): the
/// Good input guided ([`pair_flow_guided`]), the neural candidate and the fused field corrected
/// inside each guide's segment (`flow::guides::correct_in_segments`), keyed by them. `None`:
/// exactly [`best_flow_prep`].
#[allow(clippy::too_many_arguments)]
pub fn best_flow_guided(
    src: &dyn PairFrames,
    a: i64,
    b: i64,
    prep: Prep,
    est: &dyn Estimator,
    draft: bool,
    nn: &dyn NeuralPairs,
    guides: Option<&crate::flow_guides::PairGuides>,
) -> Best {
    use effectcraft_flow::{Candidate, CandidateKind, StructureOpts};
    let Some(model) = nn.model() else { return Best::NoModel };
    let (pair, size) = src.pair(a, b);
    let (_, _, swapped) = pair.ordered();
    let guides = guides.filter(|g| !g.guides.is_empty());
    let ordered = guides.map(|g| g.ordered(swapped));
    let good_backend = if guides.is_some() { est.backend_guided(&FlowOpts::prepped(prep)) } else { est.backend_with(&FlowOpts::prepped(prep)) };
    let key_size = if pair.disk { src.preview_size().or(size) } else { src.preview_size() };
    let req = flow_lib::fused_req_prep(model, good_backend, prep, key_size);
    let req = match &ordered {
        Some(g) => crate::flow_guides::guided_req(req, g),
        None => req,
    };
    // Tracking Prep ▸ Lines fuses with the line-alignment term.
    let fo = effectcraft_flow::FuseOpts::for_prep(prep);
    let want = est.fuse_backend_with(&fo);
    if draft {
        return flow_lib::lookup(flow_lib::pair_key(pair.source, pair.a, pair.b, &req, want), pair.disk).map_or(Best::Miss, |f| Best::Flow(f, swapped));
    }
    let why = std::cell::RefCell::new(None::<String>);
    let fail = |w: &str| {
        *why.borrow_mut() = Some(w.to_string());
        None
    };
    let pf = flow_lib::get_or_compute(&pair, &req, want, || {
        let Some((good, _)) = pair_flow_guided(src, a, b, Quality::Good, prep, est, false, None, guides) else {
            return fail("the source frames couldn't be read");
        };
        let Some((wa, wb)) = working_pair(src, a, b) else { return fail("the source frames couldn't be read") };
        let (w, h) = (wa.width as usize, wa.height as usize);
        // A pair under the engine's floor is fused without the neural candidate
        // (its field there is noise): the model isn't even asked.
        let neural = if w.min(h) < nn.min_side() as usize {
            None
        } else {
            let Some((neural, _)) = nn.neural(a, b) else { return fail("the ML worker's flow failed; see the log") };
            Some(neural)
        };
        if (good.field.w, good.field.h) != (w, h) || neural.as_ref().is_some_and(|n| (n.field.w, n.field.h) != (w, h)) {
            return fail("the flows differ in size");
        }
        let so = StructureOpts::default();
        let motion = effectcraft_flow::global_motion(&effectcraft_flow::structure(&wa, &so), &effectcraft_flow::structure(&wb, &so));
        // The guides on the working grid and each frame's segments.
        let first = if swapped { b } else { a };
        let corr = ordered
            .as_ref()
            .and_then(|g| Some(g.scaled(crate::flow_guides::to_working_scale(src, if pair.disk { src.nominal_size().or(size) } else { None }, first, &wa)?)));
        let correct = |f: &mut FlowField| {
            if let Some(g) = &corr {
                crate::flow_guides::correct(src, if swapped { [b, a] } else { [a, b] }, f, g);
            }
        };
        let neural = neural.map(|n| {
            let mut f = n.field.clone();
            correct(&mut f);
            f
        });
        // Segment Anchors: the anchor field as a fourth candidate (the Good input
        // above is the anchored field).
        let anchored = if prep.anchored() {
            match pair_anchors(src, a, b, (wa.width, wa.height), motion.as_ref()) {
                Some(f) => Some(f),
                None => return fail("the drawings' segments couldn't be made"),
            }
        } else {
            None
        };
        let cands: Vec<Candidate> = [
            Some(Candidate { kind: CandidateKind::Dis, field: good.field.clone() }),
            neural.map(|field| Candidate { kind: CandidateKind::Neural, field }),
            Some(Candidate { kind: CandidateKind::Homography, field: effectcraft_flow::homography_field(motion.as_ref(), w, h) }),
            anchored.map(|field| Candidate { kind: CandidateKind::Anchored, field }),
        ]
        .into_iter()
        .flatten()
        .collect();
        let Some((mut field, got)) = est.fuse_with(&wa, &wb, &cands, &fo) else { return fail("the fusion failed") };
        correct(&mut field);
        ESTIMATES.fetch_add(1, Ordering::SeqCst);
        Some((PairFlow { field, dissimilarity: good.dissimilarity }, got))
    });
    match pf {
        Some(f) => Best::Flow(f, swapped),
        None => Best::Failed(why.borrow_mut().take().unwrap_or_else(|| "it couldn't be computed".into())),
    }
}

/// The identity of drawings `a`, `b`'s Best flow with flow model `model` on `est`
/// (its flow-library key folded to 64 bits): what an in-between made on it is keyed by.
pub fn best_key(src: &dyn PairFrames, a: i64, b: i64, est: &dyn Estimator, model: u64) -> u64 {
    let (pair, size) = src.pair(a, b);
    let key_size = if pair.disk { src.preview_size().or(size) } else { src.preview_size() };
    let req = flow_lib::fused_req(model, est.backend(), key_size);
    let k = flow_lib::pair_key(pair.source, pair.a, pair.b, &req, est.fuse_backend()).0;
    (k as u64) ^ ((k >> 64) as u64)
}

/// The step a final render without Best's neural flow names
/// ([`EffectHost::ai_step_failed`]).
pub fn best_failure(why: &str) -> String {
    format!("An AI step failed: neural flow ({why})")
}

/// Why Best has no neural flow when there is no flow model.
pub const NO_FLOW_MODEL: &str = "no neural flow model is available (Best uses Good's flow)";

/// The flow of drawings `a`, `b` of a layer whose source is `source` at `quality`
/// through host `h`: [`pair_flow`], or for Best [`best_flow`] with the host's neural flow. Without
/// the flow model (or with a failed input) Best shows Good, and a final render stops naming the
/// step ([`EffectHost::ai_step_failed`] does nothing in a viewer or draft render). custom:
/// `prep`: the Good field's Tracking Prep.
#[allow(clippy::too_many_arguments)]
pub fn host_flow(
    h: &dyn EffectHost,
    source: u64,
    a: i64,
    b: i64,
    quality: Quality,
    prep: Prep,
    est: &dyn Estimator,
    draft: bool,
) -> Option<(Arc<PairFlow>, bool)> {
    host_flow_guided(h, source, a, b, quality, prep, est, draft, None)
}

/// [`host_flow`] honouring the pair's `guides` ([`pair_flow_guided`],
/// [`best_flow_guided`]; `None`: exactly [`host_flow`]).
#[allow(clippy::too_many_arguments)]
pub fn host_flow_guided(
    h: &dyn EffectHost,
    source: u64,
    a: i64,
    b: i64,
    quality: Quality,
    prep: Prep,
    est: &dyn Estimator,
    draft: bool,
    guides: Option<&crate::flow_guides::PairGuides>,
) -> Option<(Arc<PairFlow>, bool)> {
    let frames = HostFrames { h, source };
    if quality != Quality::Best {
        return pair_flow_guided(&frames, a, b, quality, prep, est, draft, None, guides);
    }
    let why = match best_flow_guided(&frames, a, b, prep, est, draft, &HostNeural { h, source }, guides) {
        Best::Flow(f, swapped) => return Some((f, swapped)),
        Best::Miss => return None,
        Best::NoModel => NO_FLOW_MODEL.to_string(),
        Best::Failed(why) => why,
    };
    if !draft {
        h.ai_step_failed(&best_failure(&why));
    }
    pair_flow_guided(&frames, a, b, Quality::Good, prep, est, draft, None, guides)
}

#[cfg(test)]
#[path = "flow_retime_classic_tests.rs"]
mod tests;

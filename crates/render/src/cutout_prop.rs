//! Remove Background propagation: which passes
//! a layer's masks need, and running them through the installed [`CutoutModel`] with every
//! streamed mask stored at once ([`cutout_store::put_mask`]: the viewer repaints through the
//! mask epoch in its cache keys).
//!
//! - **Passes, both directions:** for each object, each stretch between two neighbouring anchors
//!   A and B gets a forward pass from A and a backward pass from B; before the first anchor a
//!   backward pass to the span's start, after the last a forward one to its end. A frame's stored
//!   mask comes from its governing anchor's pass (the nearest anchor, ties to the earlier one:
//!   `CutoutData::governing_anchor`); the other pass's mask only gives the frame's
//!   [`cutout_store::disagreement`] (the problem frames). A pass over frames
//!   that have masks replaces the ones it governs; their stats are this run's, a kept mask's stay.
//! - **Only dirty passes run:** a pass whose governed frames all have their mask (keys fold the
//!   segment's bounding anchors' prompts) is skipped, so a prompt edit on one anchor re-runs only
//!   the passes next to it. The playhead's passes go first.
//! - **Failed AI steps:** the frames are read under the job's analysis ticket; a pass
//!   whose ticket gained a failure (or whose segmentations the store gate refuses) stops, and
//!   every mask it stored is forgotten from memory and the disk cache (`roto::forget_through`).
//! - **No memory graphs:** the model answers [`PassError::Unsupported`] and the pass runs on the
//!   prompt-carried fallback ([`crate::cutout_fallback`]). once the model has them
//!   ([`CutoutModel::can_propagate`]) the fallback's masks no longer count as done
//!   ([`is_done`], [`counts`] with `memory`), so the next run (or an export's pre-stage) redoes
//!   those passes on the model.

use std::collections::BTreeMap;
use std::sync::atomic::Ordering::SeqCst;
use std::sync::atomic::{AtomicBool, AtomicUsize};
use std::sync::{Arc, OnceLock};

use effectcraft_cachestore::KeyHasher;
use effectcraft_effects::autocutout::{CutoutData, CutoutReq, Mask, Segment, requests};
use effectcraft_effects::roto;
use effectcraft_track::cutout::confidence::{self, FrameStat, Problem};

use crate::Image;
use crate::ai::{self, Ticket};
use crate::cutout_model::{self, CutoutModel, Decode};
use crate::cutout_store::{self, Embedding};

/// What a failed or stopped job says when it was cancelled.
pub const CANCELLED: &str = "cancelled";

/// The worker's class of a pass's requests.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PassClass {
    /// The editor's background job.
    User,
    /// An export's pre-stage.
    Export,
}

/// One pass as the model runs it.
#[derive(Clone, Debug, PartialEq)]
pub struct PassReq {
    pub model: &'static str,
    /// The pass's key (the worker keeps its memory under it between chunks).
    pub key: u64,
    pub object: u32,
    pub stamp: u64,
    /// The source frames' size.
    pub size: (u32, u32),
    /// The anchor frame and its prompts (with its last logits as the mask prompt when known).
    pub seed: i64,
    pub prompt: Decode,
    /// The frames to track, in order (away from the seed).
    pub frames: Vec<i64>,
    pub backward: bool,
    pub class: PassClass,
}

/// One tracked frame.
#[derive(Clone, Debug)]
pub struct PassFrame {
    pub index: i64,
    pub mask: Mask,
    /// The model's IoU estimate; `NaN` when there is none (the fallback's).
    pub iou: f32,
    pub occluded: bool,
    /// The frame's embedding when the model computed it (kept in the embedding cache).
    pub embedding: Option<Embedding>,
}

/// Why a pass didn't run to its end.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PassError {
    /// The model can't propagate (no memory graphs installed): the fallback carries the mask.
    Unsupported(String),
    Failed(String),
    Cancelled,
}

/// Where a pass's frames come from: the source pixels (full resolution, no effects) and the
/// embeddings already cached.
/// `Sync` frames: two cards' lanes read one layer's frames at once.
pub struct PassSource<'a> {
    pub pixels: &'a (dyn Fn(i64) -> Option<Arc<Image>> + Sync),
    pub embedding: &'a (dyn Fn(i64) -> Option<Arc<Embedding>> + Sync),
    /// The job was stopped: a model waiting on its worker (queued, or
    /// between streamed frames) stops too, not only when its next frame arrives.
    pub cancel: &'a dyn Fn() -> bool,
}

/// A pass the masks need.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Pass {
    pub object: u32,
    /// The seed anchor's frame.
    pub seed: i64,
    pub frames: Vec<i64>,
    pub backward: bool,
    /// The segment the frames lie in.
    pub segment: Segment,
}

impl Pass {
    /// The frames whose stored mask this pass makes.
    pub fn governed(&self, d: &CutoutData) -> Vec<i64> {
        self.frames.iter().copied().filter(|f| d.governing_anchor(self.object, *f).is_some_and(|a| a.frame == self.seed)).collect()
    }

    /// The distance of the pass's frames from `frame` (0: it holds it).
    fn distance(&self, frame: i64) -> u64 {
        let (lo, hi) = (self.segment.frames[0], self.segment.frames[1]);
        if frame < lo {
            lo.abs_diff(frame)
        } else if frame > hi {
            frame.abs_diff(hi)
        } else {
            0
        }
    }
}

/// `object`'s visible segments clipped to `span` (the layer's source frames).
fn clipped(d: &CutoutData, object: u32, span: [i64; 2]) -> Vec<Segment> {
    d.segments(object)
        .into_iter()
        .filter_map(|s| {
            let (a, b) = (s.frames[0].max(span[0]), s.frames[1].min(span[1]));
            (a <= b).then_some(Segment { frames: [a, b], ..s })
        })
        .collect()
}

/// Every pass `d`'s visible objects need over `span` (see the module docs), the passes nearest
/// `playhead` first.
pub fn passes(d: &CutoutData, span: [i64; 2], playhead: Option<i64>) -> Vec<Pass> {
    let mut out = vec![];
    for o in d.objects.iter().filter(|o| o.visible) {
        for seg in clipped(d, o.id, span) {
            let frame_of = |i: Option<usize>| i.and_then(|i| d.anchors.get(i)).map(|a| a.frame);
            if seg.from == seg.to {
                continue;
            }
            let [lo, hi] = seg.frames;
            if let Some(a) = frame_of(seg.from) {
                out.push(Pass { object: o.id, seed: a, frames: (lo..=hi).collect(), backward: false, segment: seg });
            }
            if let Some(b) = frame_of(seg.to) {
                out.push(Pass { object: o.id, seed: b, frames: (lo..=hi).rev().collect(), backward: true, segment: seg });
            }
        }
    }
    if let Some(p) = playhead {
        out.sort_by_key(|x| x.distance(p));
    }
    out
}

/// The request of `object`'s mask on `frame`.
fn req_of(d: &CutoutData, stamp: u64, frame: i64, model: &'static str, object: u32) -> Option<CutoutReq> {
    requests(d, stamp, frame, model).into_iter().find(|r| r.object == object)
}

/// Whether `r`'s frame has its mask: the model's own (`memory`: the model can
/// propagate, so a mask the prompt-carried fallback made is to be redone), else either.
fn has_mask(r: &CutoutReq, memory: bool) -> bool {
    if memory { cutout_store::own_mask(r).is_some() } else { cutout_store::mask(r).is_some() }
}

/// Whether `model`'s passes run on the installed model, not the fallback
/// ([`CutoutModel::can_propagate`]; no model installed: no).
pub fn memory(model: &str) -> bool {
    cutout_model::model().is_some_and(|m| m.can_propagate(model))
}

/// Whether every frame `p` governs has its mask (`memory`: see [`has_mask`]).
pub fn is_done(d: &CutoutData, p: &Pass, stamp: u64, model: &'static str, memory: bool) -> bool {
    p.governed(d).iter().all(|f| req_of(d, stamp, *f, model, p.object).is_some_and(|r| has_mask(&r, memory)))
}

/// The key of a pass (its memory in the worker).
pub fn pass_key(d: &CutoutData, p: &Pass, stamp: u64, model: &str) -> u64 {
    let mut h = KeyHasher::new();
    h.write_str("ec.cutout.pass");
    h.write_u64(1);
    h.write_u64(stamp);
    h.write_str(model);
    h.write_u64(u64::from(p.object));
    h.write_u64(d.segment_key(&p.segment));
    h.write_u64(p.seed as u64);
    h.write_u64(u64::from(p.backward));
    effectcraft_effects::source_frame::fold(h.finish())
}

/// The frames a layer's masks cover over `span` (anchors included) and how many have their mask
/// (`memory`: see [`has_mask`]).
pub fn counts(d: &CutoutData, span: [i64; 2], stamp: u64, model: &'static str, memory: bool) -> (usize, usize) {
    let (mut total, mut ready) = (0, 0);
    for o in d.objects.iter().filter(|o| o.visible) {
        for seg in clipped(d, o.id, span) {
            for f in seg.frames[0]..=seg.frames[1] {
                total += 1;
                if req_of(d, stamp, f, model, o.id).is_some_and(|r| has_mask(&r, memory)) {
                    ready += 1;
                }
                if total > 1_000_000 {
                    return (total, ready);
                }
            }
        }
    }
    (total, ready)
}

/// The problem frames of `d`'s visible objects over `span` (the layer's source
/// frames): per object, each frame's mask stats from the store (its area, the model's IoU
/// estimate, the two passes' agreement) judged by `track::cutout::confidence`. Frames without a
/// mask aren't judged. In frame order, then object.
pub fn problems(d: &CutoutData, span: [i64; 2], stamp: u64, model: &'static str) -> Vec<(u32, Problem)> {
    problems_in(cutout_store::score_store().as_deref(), d, span, stamp, model)
}

/// [`problems`] with the stats kept in the disk store `disk`.
pub fn problems_in(disk: Option<&effectcraft_cachestore::FileStore>, d: &CutoutData, span: [i64; 2], stamp: u64, model: &'static str) -> Vec<(u32, Problem)> {
    let mut out = vec![];
    let mut seen = 0usize;
    for o in d.objects.iter().filter(|o| o.visible) {
        let mut stats = vec![];
        for seg in clipped(d, o.id, span) {
            for f in seg.frames[0]..=seg.frames[1] {
                seen += 1;
                if seen > 1_000_000 {
                    break;
                }
                let Some(r) = req_of(d, stamp, f, model, o.id) else { continue };
                stats.push(FrameStat {
                    frame: f,
                    area: cutout_store::area(&r),
                    iou: cutout_store::iou_in(disk, &r),
                    agreement: cutout_store::disagreement(&r),
                });
            }
        }
        out.extend(confidence::problems(&stats).into_iter().map(|p| (o.id, p)));
    }
    out.sort_by_key(|(o, p)| (p.frame, *o));
    out
}

/// One layer's propagation.
pub struct LayerWork<'a> {
    pub data: &'a CutoutData,
    pub model: &'static str,
    pub stamp: u64,
    pub size: (u32, u32),
    /// The layer's source frames (the data's own span narrows it further).
    pub span: [i64; 2],
    pub playhead: Option<i64>,
    pub class: PassClass,
    /// Animation Assist: the anchors' first decodes (and a pass seeded without their
    /// logits) take the animation matte as the mask prompt. per anchor frame (Auto's
    /// answer is the anchor's shot's).
    pub animation: &'a (dyn Fn(i64) -> bool + Sync),
}

/// What [`run_layer`] did.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Report {
    /// Passes run, skipped (already done), and run on the fallback.
    pub passes: usize,
    pub skipped: usize,
    pub fallback: usize,
    /// Masks stored by the passes.
    pub stored: usize,
    /// Frames covered and finished (after the run).
    pub total: usize,
    pub ready: usize,
    /// The AI step the frames were read without (nothing was kept from that pass).
    pub degraded: Option<String>,
}

/// Run the passes `w` needs (see the module docs). `progress(ready, total)` after each stored
/// mask; `Err(`[`CANCELLED`]`)` once `cancel` says so (the masks stored stay).
pub fn run_layer(
    m: &Arc<dyn CutoutModel>,
    w: &LayerWork,
    src: &PassSource,
    ticket: &Arc<Ticket>,
    cancel: &dyn Fn() -> bool,
    progress: &mut dyn FnMut(usize, usize),
) -> Result<Report, String> {
    let d = w.data;
    // The model can propagate: the fallback's masks are redone.
    let memory = std::cell::Cell::new(m.can_propagate(w.model));
    let (total, mut ready) = counts(d, w.span, w.stamp, w.model, memory.get());
    let mut rep = Report { total, ..Report::default() };
    progress(ready, total);
    // The anchors' own masks first (each is a seed).
    for a in d.anchors.iter().filter(|a| !a.is_empty() && d.object(a.object).is_some_and(|o| o.visible)) {
        if a.frame < w.span[0] || a.frame > w.span[1] || d.span.is_some_and(|s| a.frame < s[0] || a.frame > s[1]) {
            continue;
        }
        let Some(r) = req_of(d, w.stamp, a.frame, w.model, a.object) else { continue };
        // Hollistic: the passes still to run start from the anchor's logits (below): when only
        // those are gone (the caches evict them apart), they are made again, from the mask prompt
        // the anchor keeps, rather than the passes starting from that prompt instead. Only where
        // that decode is the one the mask came from: a mask prompt kept, or a bare pick (an older
        // project's refined anchor keeps its cached mask).
        let bare = a.points.len() <= 1 && a.boxes.len() <= 1 && a.strokes.is_empty();
        let seeds = ready < total && (a.base.is_some() || bare) && cutout_model::logits(w.stamp, a.object, a.frame, w.model, a.prompt_hash()).is_none();
        let had = cutout_store::mask(&r).is_some();
        if had && !seeds {
            continue;
        }
        if cancel() {
            return Err(CANCELLED.into());
        }
        let pixels = || (src.pixels)(a.frame);
        // From what its kept logits started from: the same prompts, the same mask.
        let made = cutout_model::redo_anchor(m.as_ref(), d, w.model, a.object, a.frame, w.stamp, w.size, &pixels, false, (w.animation)(a.frame))
            .inspect_err(|_| forget_failed_decode(ticket, w.stamp, a.frame, w.model))?;
        if let Some(why) = degraded(ticket) {
            forget_anchor(&made); // Shared with `cutout.pick`
            rep.degraded = Some(why);
            return Ok(rep);
        }
        if !had {
            ready += 1;
            progress(ready, total);
        }
    }
    let all = passes(d, w.span, w.playhead);
    // The passes' counts are shared (two cards' lanes may run them at once).
    let t = Tally { memory: AtomicBool::new(memory.get()), ready: AtomicUsize::new(ready), ..Tally::default() };
    let progress = std::cell::RefCell::new(progress);
    let tell = |r: usize| {
        let mut p = progress.borrow_mut();
        (**p)(r, total)
    };
    // The editor's passes on the model go across both cards when that wins.
    let split = if t.memory.load(SeqCst) && w.class == PassClass::User { split_passes(m, w, src, ticket, &all, &t, cancel, &tell) } else { None };
    match split {
        Some(r) => r?,
        None => {
            for i in 0..all.len() {
                if !one_pass(m, w, src, ticket, &all, i, &t, cancel, &tell)? {
                    break;
                }
            }
        }
    }
    rep.passes = t.passes.load(SeqCst);
    rep.skipped = t.skipped.load(SeqCst);
    rep.fallback = t.fallback.load(SeqCst);
    rep.stored = t.stored.load(SeqCst);
    rep.degraded = t.degraded.into_inner();
    rep.ready = counts(d, w.span, w.stamp, w.model, t.memory.load(SeqCst)).1;
    Ok(rep)
}

/// What a layer's passes share: two cards' lanes may run passes at once.
#[derive(Default)]
struct Tally {
    memory: AtomicBool,
    ready: AtomicUsize,
    passes: AtomicUsize,
    skipped: AtomicUsize,
    fallback: AtomicUsize,
    stored: AtomicUsize,
    /// The first pass that read frames without a failed AI step (the run stops).
    degraded: OnceLock<String>,
}

/// Pass `all[i]` (the body of [`run_layer`]'s loop, `Ok(false)` once the run is
/// degraded; `stop()` cancels; `tell(ready)` after each stored mask.
#[allow(clippy::too_many_arguments)]
fn one_pass(
    m: &Arc<dyn CutoutModel>,
    w: &LayerWork,
    src: &PassSource,
    ticket: &Arc<Ticket>,
    all: &[Pass],
    i: usize,
    t: &Tally,
    stop: &dyn Fn() -> bool,
    tell: &dyn Fn(usize),
) -> Result<bool, String> {
    let d = w.data;
    let Some(p) = all.get(i) else { return Ok(true) };
    let memory = || t.memory.load(SeqCst);
    if stop() {
        return Err(CANCELLED.into());
    }
    if is_done(d, p, w.stamp, w.model, memory()) {
        t.skipped.fetch_add(1, SeqCst);
        return Ok(true);
    }
    t.passes.fetch_add(1, SeqCst);
    let governed: std::collections::HashSet<i64> = p.governed(d).into_iter().collect();
    // The segment's other pass is to run after this one: it replaces the masks of
    // the frames this one doesn't govern, so this one's are compared with those, not these.
    let other_to_come = all.iter().skip(i + 1).any(|o| o.object == p.object && o.segment == p.segment && !is_done(d, o, w.stamp, w.model, memory()));
    let reqs: BTreeMap<i64, CutoutReq> = p.frames.iter().filter_map(|f| Some((*f, req_of(d, w.stamp, *f, w.model, p.object)?))).collect();
    let mut prompt = cutout_model::prompts(d, p.object, p.seed).ok_or_else(|| format!("object {} has no prompt on frame {}", p.object, p.seed))?;
    // The last logits, else a correction's base, with the anchor's strokes.
    // The logits of the anchor's prompts as they are now.
    // Animation Assist's prompt when neither is there (a restart).
    let seed_px = || (src.pixels)(p.seed);
    let hint = || if (w.animation)(p.seed) { cutout_model::animation_prior(d, p.object, p.seed, w.size, &seed_px) } else { None };
    let refine = cutout_model::prompt_hash(d, p.object, p.seed);
    prompt.mask_input = cutout_model::seed_prior_with(d, p.object, p.seed, w.stamp, w.model, w.size, refine, &hint);
    let req = PassReq {
        model: w.model,
        key: pass_key(d, p, w.stamp, w.model),
        object: p.object,
        stamp: w.stamp,
        size: w.size,
        seed: p.seed,
        prompt,
        frames: p.frames.clone(),
        backward: p.backward,
        class: w.class,
    };
    let mut stored: Vec<u64> = vec![];
    let mut noted: Vec<u64> = vec![]; // The frames whose stats this pass noted
    let mut bad: Option<String> = None;
    let fell = std::cell::Cell::new(false);
    let mut on = |f: PassFrame| -> bool {
        if stop() {
            return false;
        }
        if let Some(why) = degraded(ticket) {
            bad = Some(why);
            return false;
        }
        if let Some(e) = f.embedding {
            cutout_store::put_embedding(w.stamp, f.index, w.model, e);
        }
        let Some(r) = reqs.get(&f.index) else { return true };
        noted.push(cutout_store::mask_key(r));
        if governed.contains(&f.index) {
            let had = has_mask(r, memory());
            // The frame goes on showing the model's own mask: not judged by this.
            let shown = !fell.get() || !cutout_store::own_known(r);
            // The fallback's masks have keys of their own (the two never mix).
            let put = if fell.get() { cutout_store::put_fallback_mask(r, f.mask) } else { cutout_store::put_mask(r, f.mask) };
            if let Some(mask) = put {
                // The model's mask replaces a fallback's made before its graphs.
                if !fell.get() && memory() {
                    roto::forget_through([cutout_store::fallback_key(r)]);
                }
                if shown {
                    cutout_store::note_pass_mask(r, mask, true);
                    cutout_store::note_iou(r, f.iou);
                }
                stored.push(if fell.get() { cutout_store::fallback_key(r) } else { cutout_store::mask_key(r) });
                if !had {
                    t.ready.fetch_add(1, SeqCst);
                }
                t.stored.fetch_add(1, SeqCst);
                tell(t.ready.load(SeqCst));
            }
        } else if other_to_come {
            cutout_store::note_other_pass_mask(r, Arc::new(f.mask));
        } else {
            cutout_store::note_pass_mask(r, Arc::new(f.mask), false);
        }
        true
    };
    let r = match m.propagate(&req, src, &mut on) {
        Err(PassError::Unsupported(why)) => {
            log::info!("Remove Background: {why}; the pass from frame {} runs on the prompt-carried fallback", p.seed);
            fell.set(true);
            // The graphs looked installed but the worker can't use them: the
            // fallback's masks count as done for the rest of this run (no redo loop).
            t.memory.store(false, SeqCst);
            crate::cutout_fallback::run_pass(m, &req, src, stop, &mut on)
        }
        r => r,
    };
    t.fallback.fetch_add(usize::from(fell.get()), SeqCst);
    if bad.is_none()
        && let Some(why) = degraded(ticket)
    {
        bad = Some(why);
    }
    if let Some(why) = bad {
        // The pass read frames without a failed AI step: keep none of it.
        cutout_store::forget_masks(stored); // And re-key the viewer's frames
        // Nor what it noted for the problem frames (IoU, agreement).
        cutout_store::forget_stats(noted);
        // The fallback's chain keeps its own segmentations under its
        // chain keys (a later run would carry the mask on from them).
        if fell.get() {
            cutout_store::forget_masks(crate::cutout_fallback::chain_keys(m, &req));
        }
        let _ = t.degraded.set(why);
        return Ok(false);
    }
    match r {
        Ok(()) => {}
        Err(PassError::Cancelled) => return Err(CANCELLED.into()),
        Err(_) if stop() => return Err(CANCELLED.into()),
        Err(PassError::Failed(e) | PassError::Unsupported(e)) => return Err(e),
    }
    Ok(true)
}

/// A layer's passes across both cards ([`CutoutModel::split_passes`]): the units
/// are its segments (a segment's passes stay on one card in today's order: the
/// `other_to_come`), weighed by the frames of the passes still to run. `None`: one card.
#[allow(clippy::too_many_arguments)]
fn split_passes(
    m: &Arc<dyn CutoutModel>,
    w: &LayerWork,
    src: &PassSource,
    ticket: &Arc<Ticket>,
    all: &[Pass],
    t: &Tally,
    cancel: &dyn Fn() -> bool,
    tell: &dyn Fn(usize),
) -> Option<Result<(), String>> {
    let groups = segment_groups(all);
    let memory = t.memory.load(SeqCst);
    let weights: Vec<f64> = groups
        .iter()
        .map(|g| all.get(g.clone()).unwrap_or_default().iter().filter(|p| !is_done(w.data, p, w.stamp, w.model, memory)).map(|p| p.frames.len() as f64).sum())
        .collect();
    if weights.iter().filter(|x| **x > 0.0).count() < 2 {
        return None;
    }
    // On the caller's thread only: the masks both lanes stored, and the job's cancel.
    let last = std::cell::Cell::new(usize::MAX);
    let progress = |_: f64| {
        let r = t.ready.load(SeqCst);
        if last.replace(r) != r {
            tell(r);
        }
        !cancel()
    };
    let (pixels, embedding) = (src.pixels, src.embedding);
    let work = |range: std::ops::Range<usize>, tick: &dyn Fn(f64) -> bool| -> Result<(), String> {
        // The lane's own source: its stop is the split's (the caller's thread polls the job's cancel).
        let stop = || !tick(0.0);
        let src = PassSource { pixels, embedding, cancel: &stop };
        let src = &src;
        let note = |_: usize| {
            let _ = tick(0.0);
        };
        for g in groups.get(range).unwrap_or_default() {
            for i in g.clone() {
                if t.degraded.get().is_some() || !one_pass(m, w, src, ticket, all, i, t, &stop, &note)? {
                    return Ok(());
                }
            }
        }
        Ok(())
    };
    let r = m.split_passes(&weights, &progress, &work)?;
    tell(t.ready.load(SeqCst));
    Some(r.map_err(|e| if cancel() { CANCELLED.to_string() } else { e }))
}

/// `all`'s segments: the runs of passes of one object's segment (consecutive:
/// [`passes`] pushes a segment's two passes together and the playhead's sort keeps them so).
pub fn segment_groups(all: &[Pass]) -> Vec<std::ops::Range<usize>> {
    let mut groups: Vec<std::ops::Range<usize>> = vec![];
    for (i, p) in all.iter().enumerate() {
        match groups.last_mut() {
            Some(g) if all.get(g.start).is_some_and(|q| q.object == p.object && q.segment == p.segment) => g.end = i + 1,
            _ => groups.push(i..i + 1),
        }
    }
    groups
}

/// 3388 on an anchor's decode (the runner's and `cutout.pick`'s): its frame was
/// read without a failed AI step, so nothing the decode made is kept: the mask (memory and the
/// disk cache), its problem-frame stats, the embedding when the encoder ran on that frame, and
/// the logits it made (the next decode and the passes would start from them).
pub fn forget_anchor(made: &cutout_model::Done) {
    let r = &made.req;
    let key = cutout_store::mask_key(r);
    cutout_store::forget_masks([key]); // The viewer draws the frame again
    cutout_store::forget_stats([key]);
    if made.embedded {
        cutout_store::forget_embedding(r.stamp, r.frame, r.model);
    }
    cutout_model::forget_logits_of(r.stamp, r.object, r.frame, r.model, made.prompts);
}

/// An anchor's decode failed after its frame was read without a failed AI
/// step under `ticket`: the embedding the encoder kept from that read goes too (the next
/// click would decode from it without reading the frame again). The runner's and `cutout.pick`'s.
pub fn forget_failed_decode(ticket: &Arc<Ticket>, stamp: u64, frame: i64, model: &str) {
    if degraded(ticket).is_some() {
        cutout_store::forget_embedding(stamp, frame, model);
    }
}

/// The AI step a pass's frames were read without, if one failed under `ticket` (or the store
/// gate keeps nothing made on it now). Public for `cutout.pick`'s decode.
pub fn degraded(ticket: &Arc<Ticket>) -> Option<String> {
    if ticket.failures() > 0 || !ai::carry(Some(ticket), roto::keeps_segmentations) {
        return Some(ticket.first_failure().unwrap_or_else(|| "an AI step under the layer didn't run".into()));
    }
    None
}

#[cfg(test)]
#[path = "cutout_prop_tests.rs"]
mod tests;

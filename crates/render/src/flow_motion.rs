//! **Analyze Motion** (FLOW §3,
//! the flow of every drawing pair of a Flow Retime instance ([`super::motion_pairs`])
//! measured into the flow library ahead of playback, in drawing order, with the registered
//! estimator (the app's GPU, else the CPU). Derived data: the job edits nothing.
//!
//! Each pair is computed exactly as a render would ask for it (`classic::pair_flow` with the
//! renderer's frames: the same identities, pixels, quality and backend), so the render that
//! follows hits every entry; scrubbing still computes a pair the job hasn't reached lazily.
//!
//! The pairs run in order with the next pair's seed (Good: the structure images and
//! the global-motion seed, `Estimator::seed`) made on another thread while the current pair
//! computes ([`measure`]); the fields are the same as one pair at a time.
//!
//! A guided pair (Flow Retime's guides, `flow_guides`) is measured, and the Warp
//! Fix pin view looks it up, with the guides a render reads ([`pair_guides`]), so playback finds
//! the guided entry Analyze Motion made.

use std::collections::HashMap;
use std::sync::{Arc, LazyLock, Mutex};

use effectcraft_effects::flow_lib;
use effectcraft_effects::flow_retime::{self, ID, classic};
use effectcraft_project::{ItemId, LayerId, Project, Uid};

use super::{CANCELLED, lock, motion_pairs, params_of};
use crate::{EvalCtx, FootageSource, Image, RenderOpts, Renderer};

/// What one instance's analysis found.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Report {
    /// Drawing pairs in its range.
    pub pairs: u64,
    /// Of which now have a flow.
    pub cached: u64,
    /// Flows this run computed (the others were cached already).
    pub computed: u64,
}

/// The last report per instance (the header's "Motion analysed: n / m pairs").
static REPORTS: LazyLock<Mutex<HashMap<Uid, Report>>> = LazyLock::new(|| Mutex::new(HashMap::new()));

/// The last Analyze Motion report of instance `uid` in this session.
pub fn report(uid: Uid) -> Option<Report> {
    lock(&REPORTS).get(&uid).copied()
}

/// The renderer's frames for one layer ([`classic::PairFrames`]): the identities and pixels its
/// effect host hands Flow Retime.
struct Frames<'a> {
    r: Renderer<'a>,
    ctx: EvalCtx<'a>,
    layer: &'a effectcraft_project::Layer,
    /// The layer's `SourcePos::id` (the RAM key of frames without a file identity).
    source: u64,
}

/// The guides of drawings `a` → `b` of the Flow Retime at `index` in `frames`'
/// layer's effects (settings `s`), as a render reads them: `flow_guides::pair` through the
/// renderer's effect host for the layer. `None`: no guide moves between them (the unguided flow).
fn pair_guides(frames: &Frames, index: usize, s: &flow_retime::Settings, a: i64, b: i64) -> Option<effectcraft_effects::flow_guides::PairGuides> {
    s.guides.as_ref()?;
    let (r, ctx, layer) = (&frames.r, &frames.ctx, frames.layer);
    let host = crate::FxHost { r, ctx, layer, origin: ctx.effect_bounds(layer).1, index: index.into(), stash: Default::default(), original: None };
    effectcraft_effects::flow_guides::pair(&host, s, a, b)
}

/// Instance `effect` of `layer` (a Flow Retime) and its index in the layer's effects.
fn instance(layer: &effectcraft_project::Layer, effect: Uid) -> Option<(usize, &effectcraft_project::PropGroup)> {
    layer.effects()?.groups().enumerate().find(|(_, g)| g.uid == effect && g.match_id == ID)
}

impl classic::PairFrames for Frames<'_> {
    fn pair(&self, a: i64, b: i64) -> (flow_lib::PairId, Option<(u32, u32)>) {
        let fs = |k| crate::flow_host::flow_source(&self.r, &self.ctx, self.layer, k);
        classic::pair_of(fs(a), fs(b), self.source, a, b)
    }
    fn pixels(&self, k: i64) -> Option<Arc<Image>> {
        crate::flow_host::flow_pixels_of(&self.r, &self.ctx, self.layer, k)
    }
}

/// Analyze Motion for instance `effect` on layer `lid` of comp `cid`: every pair's flow at the
/// instance's quality (Motion Weighted / Cel Synth; other modes measure nothing). `progress(done,
/// total)` returns false to cancel ([`CANCELLED`]). `Err` also when the drawings aren't known.
pub fn analyse(
    project: &Project,
    footage: &dyn FootageSource,
    cid: ItemId,
    lid: LayerId,
    effect: Uid,
    progress: &dyn Fn(u64, u64) -> bool,
) -> Result<Report, String> {
    let Some(comp) = project.comp(cid) else { return Ok(Report::default()) };
    let Some(layer) = comp.layer(lid) else { return Ok(Report::default()) };
    let Some((index, g)) = instance(layer, effect) else { return Ok(Report::default()) };
    let ctx = EvalCtx::new(project, cid, comp, layer.in_point);
    let s = flow_retime::settings(&params_of(&ctx, layer, g));
    if !s.interp.classic() {
        return Ok(Report::default());
    }
    let pairs = motion_pairs(project, cid, layer, g)?;
    let opts =
        RenderOpts { scale: 1.0, draft: false, motion_blur: false, proxy: effectcraft_project::render_queue::ProxyUse::UseNone, ..RenderOpts::default() };
    let r = Renderer::new(project, footage, opts);
    let source = crate::flow_host::source_position(&r, &ctx, layer, layer.layer_time(layer.in_point).seconds()).map_or(0, |sp| sp.id);
    let frames = Frames { r, ctx, layer, source };
    let est = flow_lib::estimator();
    let total = pairs.len() as u64;
    let before = flow_lib::computed();
    let guides = |a: i64, b: i64| pair_guides(&frames, index, &s, a, b);
    let cached = measure(&frames, &pairs, s.quality, s.prep, &guides, &est, progress, s.quality != flow_retime::Quality::Draft)?;
    progress(total, total);
    let rep = Report { pairs: total, cached, computed: flow_lib::computed().saturating_sub(before) };
    lock(&REPORTS).insert(effect, rep);
    Ok(rep)
}

/// Track Guide on Flow Retime instance `effect` of layer `lid` (comp `cid`): the
/// point `at` (source pixels) on `drawings[start]` followed through `drawings` on the renderer's
/// full-resolution source frames (`flow_guides::track`). `None`: no such instance, no source
/// frames, or stopped (`progress` returned false).
#[allow(clippy::too_many_arguments)]
pub fn track_guide(
    project: &Project,
    footage: &dyn FootageSource,
    cid: ItemId,
    lid: LayerId,
    effect: Uid,
    drawings: &[i64],
    start: usize,
    at: [f64; 2],
    progress: &dyn Fn(u64, u64) -> bool,
) -> Option<effectcraft_effects::flow_guides::GuideTrack> {
    let comp = project.comp(cid)?;
    let layer = comp.layer(lid)?;
    layer.effects()?.groups().find(|g| g.uid == effect && g.match_id == ID)?;
    let ctx = EvalCtx::new(project, cid, comp, layer.in_point);
    let opts =
        RenderOpts { scale: 1.0, draft: false, motion_blur: false, proxy: effectcraft_project::render_queue::ProxyUse::UseNone, ..RenderOpts::default() };
    let r = Renderer::new(project, footage, opts);
    let source = crate::flow_host::source_position(&r, &ctx, layer, layer.layer_time(layer.in_point).seconds()).map_or(0, |sp| sp.id);
    let frames = Frames { r, ctx, layer, source };
    effectcraft_effects::flow_guides::track(&frames, drawings, start, at, progress)
}

/// The warp of the drawing pairs of layer `lid` (comp `cid`) measured this session at
/// the Flow Retime settings `s` (`flow_warp::rows`: the strip's red ticks); nothing is computed.
pub fn warp_rows(
    project: &Project,
    footage: &dyn FootageSource,
    cid: ItemId,
    lid: LayerId,
    s: &flow_retime::Settings,
) -> Vec<effectcraft_effects::flow_warp::Row> {
    if !s.interp.classic() || s.quality == flow_retime::Quality::Draft {
        return vec![];
    }
    let mut out: std::collections::BTreeMap<(i64, i64), effectcraft_effects::flow_warp::Row> = std::collections::BTreeMap::new();
    for id in source_ids(project, footage, cid, lid) {
        for row in effectcraft_effects::flow_warp::rows(id, s.quality, s.prep, s.auto_rigidity) {
            out.entry((row.a, row.b)).or_insert(row);
        }
    }
    out.into_values().collect()
}

/// 1365 (moved out of [`warp_rows`]) — the identities of layer `lid`'s source as the
/// viewer renders it (the items' proxy switches) and as an export without proxies does
/// (`flow_retime::SourcePos::id`), each once.
pub fn source_ids(project: &Project, footage: &dyn FootageSource, cid: ItemId, lid: LayerId) -> Vec<u64> {
    let Some(comp) = project.comp(cid) else { return vec![] };
    let Some(layer) = comp.layer(lid) else { return vec![] };
    let ctx = EvalCtx::new(project, cid, comp, layer.in_point);
    let mut seen = vec![];
    for proxy in [effectcraft_project::render_queue::ProxyUse::CurrentSettings, effectcraft_project::render_queue::ProxyUse::UseNone] {
        let r = Renderer::new(project, footage, RenderOpts { proxy, ..RenderOpts::default() });
        let Some(sp) = crate::flow_host::source_position(&r, &ctx, layer, layer.layer_time(layer.in_point).seconds()) else { continue };
        if !seen.contains(&sp.id) {
            seen.push(sp.id);
        }
    }
    seen
}

/// Warp Fix: every fix of Flow Retime instance `effect` on layer `lid` (comp `cid`)
/// resolved on the layer's drawings as a render resolves it (the same frames, cels and matches;
/// the drawings as they are now: every frame while they are being found), in list order.
/// `None`: no such instance or no stored fixes.
pub fn fix_regions(
    project: &Project,
    footage: &dyn FootageSource,
    cid: ItemId,
    lid: LayerId,
    effect: Uid,
) -> Option<Vec<(effectcraft_effects::flow_fix::Resolved, effectcraft_flow::Fix)>> {
    let comp = project.comp(cid)?;
    let layer = comp.layer(lid)?;
    let g = layer.effects()?.groups().find(|g| g.uid == effect && g.match_id == ID)?;
    let ctx = EvalCtx::new(project, cid, comp, layer.in_point);
    let set = effectcraft_effects::flow_fix::from_params(&params_of(&ctx, layer, g))?;
    let opts =
        RenderOpts { scale: 1.0, draft: false, motion_blur: false, proxy: effectcraft_project::render_queue::ProxyUse::UseNone, ..RenderOpts::default() };
    let r = Renderer::new(project, footage, opts);
    let sp = crate::flow_host::source_position(&r, &ctx, layer, layer.layer_time(layer.in_point).seconds())?;
    let frames = Frames { r, ctx, layer, source: sp.id };
    let (state, _) = super::status(project, cid, layer, g);
    let shot = effectcraft_effects::flow_fix::Shot::of(&state, sp.frames);
    Some(set.fixes.list.iter().map(|f| ((*effectcraft_effects::flow_fix::resolve(&frames, &shot, f)).clone(), f.clone())).collect())
}

/// What the Warp Fix viewer tool shows of a drawing pair ([`fix_view`]).
#[derive(Clone, Debug)]
pub struct FixView {
    pub a: i64,
    pub b: Option<i64>,
    /// The drawings' cels (the working size, as resolution reads them).
    pub cel_a: Arc<effectcraft_flow::Cel>,
    pub cel_b: Option<Arc<effectcraft_flow::Cel>>,
    /// A's segments matched in B, as propagation matches them (no motion; `MatchOpts::on`).
    pub pairs: Vec<effectcraft_flow::Pair>,
    /// The matching's gate (`fix::carry`'s).
    pub gate: f32,
    /// The source's size: the seeds' pixels.
    pub source: (u32, u32),
    /// Both drawings at the working size (asked for: the onion skin).
    pub pixels: Option<(Arc<Image>, Option<Arc<Image>>)>,
}

/// Drawing `a` of Flow Retime instance `effect` on layer `lid` (comp `cid`) and the
/// drawing `b` after it, as the Warp Fix tool shows and picks them: the same frames, cels and
/// matching a render's fix resolution uses (`flow_fix::resolve`); with `pixels`, the two pictures.
/// `None`: no such instance, or no cel for `a`. Computes cels (call it off the UI thread).
#[allow(clippy::too_many_arguments)] // the instance's address and what to read of it
pub fn fix_view(
    project: &Project,
    footage: &dyn FootageSource,
    cid: ItemId,
    lid: LayerId,
    effect: Uid,
    a: i64,
    b: Option<i64>,
    pixels: bool,
) -> Option<FixView> {
    let comp = project.comp(cid)?;
    let layer = comp.layer(lid)?;
    layer.effects()?.groups().find(|g| g.uid == effect && g.match_id == ID)?;
    let ctx = EvalCtx::new(project, cid, comp, layer.in_point);
    let opts =
        RenderOpts { scale: 1.0, draft: false, motion_blur: false, proxy: effectcraft_project::render_queue::ProxyUse::UseNone, ..RenderOpts::default() };
    let r = Renderer::new(project, footage, opts);
    let sp = crate::flow_host::source_position(&r, &ctx, layer, layer.layer_time(layer.in_point).seconds())?;
    let frames = Frames { r, ctx, layer, source: sp.id };
    let co = effectcraft_flow::CelOpts::default();
    let cel_a = effectcraft_effects::flow_cels::cel(&frames, a, &co)?;
    let source = classic::PairFrames::pair(&frames, a, a).1.or_else(|| classic::PairFrames::pixels(&frames, a).map(|p| (p.width, p.height)))?;
    let cel_b =
        b.and_then(|b| effectcraft_effects::flow_cels::cel(&frames, b, &co)).filter(|c| (c.segments.w, c.segments.h) == (cel_a.segments.w, cel_a.segments.h));
    let mo = effectcraft_flow::MatchOpts::on();
    let pairs = cel_b.as_ref().map(|cb| effectcraft_flow::match_segments(&cel_a.segments, &cb.segments, None, &mo)).unwrap_or_default();
    let working = |k: i64| classic::PairFrames::pixels(&frames, k).map(|p| Arc::new(effectcraft_flow::to_working(&p, p.width, p.height)));
    let pixels = if pixels { working(a).map(|pa| (pa, b.and_then(working))) } else { None };
    Some(FixView { a, b: cel_b.as_ref().and(b), cel_a, cel_b, pairs, gate: mo.gate, source, pixels })
}

/// What the Warp Fix tool's pins read of drawings `a` → `b` ([`fix_pin_view`]), on
/// the working grid.
#[derive(Clone, Debug)]
pub struct PinView {
    pub w: usize,
    pub h: usize,
    /// The pair's flow A → B and B → A, as cached (zero while it isn't: the tool only looks up).
    pub fw: Vec<[f32; 2]>,
    pub bw: Vec<[f32; 2]>,
    /// The flow was cached.
    pub cached: bool,
    /// Both drawings' structure images (the suggestions' NCC).
    planes: Option<(effectcraft_flow::pins::Plane, effectcraft_flow::pins::Plane)>,
}

impl PinView {
    /// A view of the flow `fw` / `bw` (`w × h`) without structure images (no suggestions).
    pub fn new(w: usize, h: usize, fw: Vec<[f32; 2]>, bw: Vec<[f32; 2]>) -> PinView {
        PinView { w, h, fw, bw, cached: true, planes: None }
    }

    /// The suggestions in B for point `a` of A (working pixels): `pins::suggest` around
    /// `a + fw(a)`, best first.
    pub fn suggest(&self, a: [f32; 2]) -> Vec<effectcraft_flow::pins::Candidate> {
        let Some((pa, pb)) = &self.planes else { return vec![] };
        let f = effectcraft_flow::pins::sample(&self.fw, self.w, self.h, [f64::from(a[0]), f64::from(a[1])]).unwrap_or([0.0; 2]);
        let guess = [a[0] + f[0] as f32, a[1] + f[1] as f32];
        effectcraft_flow::pins::suggest(pa, pb, a, guess, effectcraft_flow::pins::SEARCH_PX)
    }
}

/// Drawings `a` → `b` of Flow Retime instance `effect` on layer `lid` (comp `cid`)
/// for the Warp Fix tool's pins: the pair's flow at the instance's quality and Tracking Prep as
/// the flow library holds it (a draft look-up: nothing is computed; zero on a miss) and both
/// drawings' structure images at the working size. `None`: no such instance or no pixels.
pub fn fix_pin_view(project: &Project, footage: &dyn FootageSource, cid: ItemId, lid: LayerId, effect: Uid, a: i64, b: i64) -> Option<PinView> {
    let comp = project.comp(cid)?;
    let layer = comp.layer(lid)?;
    let (index, g) = instance(layer, effect)?;
    let ctx = EvalCtx::new(project, cid, comp, layer.in_point);
    let s = flow_retime::settings(&params_of(&ctx, layer, g));
    let opts =
        RenderOpts { scale: 1.0, draft: false, motion_blur: false, proxy: effectcraft_project::render_queue::ProxyUse::UseNone, ..RenderOpts::default() };
    let r = Renderer::new(project, footage, opts);
    let sp = crate::flow_host::source_position(&r, &ctx, layer, layer.layer_time(layer.in_point).seconds())?;
    let frames = Frames { r, ctx, layer, source: sp.id };
    let working = |k: i64| classic::PairFrames::pixels(&frames, k).map(|p| effectcraft_flow::to_working(&p, p.width, p.height));
    let (wa, wb) = (working(a)?, working(b)?);
    let (w, h) = (wa.width as usize, wa.height as usize);
    let est = flow_lib::estimator();
    // A guided pair's entry is the guided one.
    let guides = pair_guides(&frames, index, &s, a, b);
    let flow = classic::pair_flow_guided(&frames, a, b, s.quality, s.prep, &*est, true, None, guides.as_ref());
    let (fw, bw, cached) = match flow {
        Some((pf, swapped)) if (pf.field.w, pf.field.h) == (w, h) => {
            let (f, bk) = (pf.field.fw.clone(), pf.field.bw.clone());
            if swapped { (bk, f, true) } else { (f, bk, true) }
        }
        _ => (vec![[0.0; 2]; w * h], vec![[0.0; 2]; w * h], false),
    };
    let so = effectcraft_flow::StructureOpts::default();
    let planes = ((wb.width, wb.height) == (wa.width, wa.height)).then(|| (effectcraft_flow::structure(&wa, &so), effectcraft_flow::structure(&wb, &so)));
    Some(PinView { w, h, fw, bw, cached, planes })
}

/// Every pair of `pairs` (in order) into the flow library; how many now have a flow.
/// With `overlap`, the next pair's frames are fetched and its seed started on another thread
/// before the current pair computes (a pair already cached starts nothing). 3200 —
/// `guides`: each pair's guides (`None`: unguided), measured and keyed as a render's.
#[allow(clippy::too_many_arguments)]
pub(crate) fn measure(
    frames: &dyn classic::PairFrames,
    pairs: &[(i64, i64)],
    quality: flow_retime::Quality,
    prep: effectcraft_flow::Prep, // Tracking Prep
    guides: &dyn Fn(i64, i64) -> Option<effectcraft_effects::flow_guides::PairGuides>,
    est: &Arc<dyn flow_lib::Estimator>,
    progress: &dyn Fn(u64, u64) -> bool,
    overlap: bool,
) -> Result<u64, String> {
    type Next<'s> = (i64, i64, Arc<Image>, Arc<Image>, std::thread::ScopedJoinHandle<'s, Option<effectcraft_flow::Seed>>);
    let total = pairs.len() as u64;
    std::thread::scope(|sc| {
        let mut next: Option<Next<'_>> = None;
        let mut cached = 0u64;
        for (i, &(a, b)) in pairs.iter().enumerate() {
            if !progress(i as u64, total) {
                return Err(CANCELLED.to_string());
            }
            let ahead = next.take().filter(|n| (n.0, n.1) == (a, b)).map(|(a, b, wa, wb, h)| classic::Ahead { a, b, wa, wb, seed: h.join().ok().flatten() });
            if overlap
                && let Some(&(na, nb)) = pairs.get(i + 1)
                && !classic::has_flow(frames, na, nb, quality, prep, &**est)
                && let Some((wa, wb)) = classic::working_pair(frames, na, nb)
            {
                let (wa, wb) = (Arc::new(wa), Arc::new(wb));
                let (e, sa, sb) = (est.clone(), wa.clone(), wb.clone());
                let opts = effectcraft_flow::FlowOpts::prepped(prep);
                next = Some((na, nb, wa, wb, sc.spawn(move || e.seed_with(&sa, &sb, &opts))));
            }
            // Best: the pair's fused flow through the AI frame engine (its Good input
            // first, with the frames made ahead); without a flow model Good is what renders use.
            // Guided as the render asks for it.
            let g = guides(a, b);
            let got = classic::pair_flow_guided(frames, a, b, quality, prep, &**est, false, ahead, g.as_ref()).is_some();
            let got = if quality == flow_retime::Quality::Best {
                match classic::best_flow_guided(frames, a, b, prep, &**est, false, &EngineNeural { frames, ip: crate::ai::interpolator() }, g.as_ref()) {
                    classic::Best::Flow(..) => true,
                    classic::Best::NoModel => got,
                    classic::Best::Failed(_) | classic::Best::Miss => false,
                }
            } else {
                got
            };
            if got {
                cached += 1;
            }
        }
        Ok(cached)
    })
}

/// Best's neural candidate for Analyze Motion: the AI frame engine's flow model.
struct EngineNeural<'f> {
    frames: &'f dyn classic::PairFrames,
    ip: Option<Arc<dyn crate::ai::FrameInterpolator>>,
}

impl classic::NeuralPairs for EngineNeural<'_> {
    fn model(&self) -> Option<u64> {
        self.ip.as_ref().and_then(|i| i.flow_identity())
    }
    fn neural(&self, a: i64, b: i64) -> Option<(Arc<flow_lib::PairFlow>, bool)> {
        crate::flow_host::neural_pair(self.frames, a, b, self.ip.clone(), &|_| 0)
    }
    fn min_side(&self) -> u32 {
        self.ip.as_ref().map_or(0, |i| i.flow_min_side())
    }
}

#[cfg(test)]
#[path = "tests_flow_motion.rs"]
mod tests_flow_motion;

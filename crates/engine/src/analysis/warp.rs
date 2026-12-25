//! Warp Stabilizer runtime: the analysis job (`warp.analyze`) and keeping analyses valid.
//!
//! The analysis renders the layer's input to the effect (source → masks → the effects above
//! the Warp Stabilizer, `Renderer::layer_input`) for every frame between the layer's In and Out
//! points on a background thread, and feeds the frames to `effectcraft_track::stabilize`'s
//! analyzer (step 1 of 2, "Analyzing in background"); step 2 ("Stabilizing") derives the
//! stabilization plan once to validate and cache the result. When the job finishes, the analysis is
//! written into the effect's hidden Analysis parameter (no undo step), with a key of
//! what it was made from (the layer's source, In/Out, start, stretch and Time Remap). Edits that
//! change those clear the analysis (`invalidate`, run after every edit) and queue the effect
//! for re-analysis, which frontends start with [`Session::poll_warp`] (After Effects re-analyses
//! automatically too).
//!
//! Hollistic (warp reuse): a changed range (a trim, a transition's handles, a slip, a roll, a
//! pasted copy) keeps the frames already analysed ([`effectcraft_track::stabilize::Reuse`]): a
//! range inside an earlier analysis of the same frames is cut from it during the edit (no job),
//! and a longer one is queued with that analysis as its seed, so the job tracks only the new
//! frames ([`WarpProgress::reused`]). Seeds are the analyses in the project and the ones edits
//! replaced or jobs made ([`WarpSeeds`]), matched by [`reuse_base`]. Undo / Redo back to an
//! analysed state stops the job it made unnecessary ([`drop_stale`]).

use crate::offload::{JobKind, rate};
use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use effectcraft_effects::warp_stab::{self, ANALYSIS, ANALYSIS_KEY};
use effectcraft_keyframe::Value;
use effectcraft_project::{GroupKind, ItemId, ItemKind, Layer, LayerId, LayerSource, Project, PropGroup, Uid};
use effectcraft_raster::Image;
use effectcraft_render::{EvalCtx, ExprHost, FootageSource, LayerCache, Renderer};
use effectcraft_time::Tick;
use effectcraft_track::stabilize::{AnalyzeOpts, Analyzer, Reuse, WarpAnalysis};
use serde::Serialize;

use crate::tracking::lock;
use crate::{Event, Session};

/// Live analysis progress (serde for agents / the control channel).
#[derive(Clone, Debug, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct WarpProgress {
    /// 1 = analyzing, 2 = stabilizing.
    pub step: u8,
    pub done: u64,
    pub total: u64,
    pub elapsed: f64,
    pub fps: f64,
    pub finished: bool,
    pub cancelled: bool,
    pub error: Option<String>,
    /// Hollistic (warp reuse): frames kept from an earlier analysis of the same frames (0: the
    /// whole range is analysed) and frames analysed anew; `total` also counts the one kept frame
    /// beside each new stretch that is tracked again for the motion across the seam.
    pub reused: u64,
    pub new_frames: u64,
}

impl WarpProgress {
    /// The viewer banner text, as After Effects words it.
    pub fn banner(&self) -> String {
        match self.step {
            2 => "Stabilizing...".into(),
            _ => {
                let pc = (100 * self.done).checked_div(self.total).unwrap_or(0);
                // Hollistic (warp reuse): says when only the clip's new frames are analysed.
                match (self.reused, self.new_frames) {
                    (0, _) => format!("Analyzing in background (step 1 of 2): {pc}%"),
                    (_, 1) => format!("Analyzing 1 new frame in background (step 1 of 2): {pc}%"),
                    (_, n) => format!("Analyzing {n} new frames in background (step 1 of 2): {pc}%"),
                }
            }
        }
    }
}

#[derive(Default)]
pub struct WarpShared {
    pub cancel: AtomicBool,
    pub state: Mutex<WarpProgress>,
    result: Mutex<Option<WarpAnalysis>>,
    /// The AI step the frames were read without.
    pub ai: crate::jobs::AiNote,
    /// Hollistic (warp reuse): stopped because Undo / Redo left its effect analysed.
    pub stale: AtomicBool,
}

impl WarpShared {
    /// It runs, or it finished with a result (not failed, not cancelled).
    pub(crate) fn usable(&self) -> bool {
        let st = lock(&self.state);
        !st.finished || (st.error.is_none() && !st.cancelled && lock(&self.result).is_some())
    }

    /// The finished analysis as stored, `None` while it runs or when it failed or
    /// was cancelled.
    pub(crate) fn stored(&self) -> Option<String> {
        let st = lock(&self.state).clone();
        if !st.finished || st.error.is_some() || st.cancelled {
            return None;
        }
        lock(&self.result).as_ref().map(|a| a.to_json())
    }
}

/// A background analysis an export's pre-stage can wait for instead of making it
/// again ([`crate::analysis::warp_keep::prepare`]).
#[derive(Clone)]
pub(crate) struct RunningWarp {
    pub target: (ItemId, LayerId, Uid),
    /// What it is made from ([`frames_signature`]).
    pub key: String,
    /// And its input ([`crate::analysis::frames_key::fork::input_text`]).
    pub input: String,
    pub shared: Arc<WarpShared>,
}

/// One Warp Stabilizer analysis per effect while an export runs: the session's
/// background analysis (the pre-stage waits for it when it reaches that effect with the same
/// frames) and the effect the pre-stage analyses itself (the session doesn't start it in the
/// background meanwhile). Kept in the render job's shared state; both sides change it under its
/// lock, so a check and a start are one step.
#[derive(Default)]
pub(crate) struct WarpTurn {
    pub running: Option<RunningWarp>,
    pub claimed: Vec<(ItemId, LayerId, Uid)>,
    /// Hollistic (warp reuse): the session's seeds when the export started, for the pre-stage.
    pub seeds: WarpSeeds,
}

/// A running (or finished, not yet polled) Warp Stabilizer analysis.
pub struct WarpJob {
    pub shared: Arc<WarpShared>,
    thread: Option<std::thread::JoinHandle<()>>,
    pub comp: ItemId,
    pub layer: LayerId,
    pub effect: Uid,
    /// The layer signature the analysis is made from.
    key: String,
    /// And its input ([`crate::analysis::frames_key::fork::input_text`]): it lands
    /// only on that input.
    input: String,
    /// Hollistic (warp reuse): its frames' [`reuse_base`], to keep the result as a seed.
    base: String,
}

impl WarpJob {
    pub fn is_finished(&self) -> bool {
        lock(&self.shared.state).finished
    }
    pub fn progress(&self) -> WarpProgress {
        lock(&self.shared.state).clone()
    }
}

/// What the worker needs, detached from the session.
pub(crate) struct WarpWork {
    pub project: Arc<Project>,
    pub footage: Arc<dyn FootageSource>,
    pub expr: Option<Arc<dyn ExprHost>>,
    pub cache: Arc<LayerCache>,
    pub comp: ItemId,
    pub layer: LayerId,
    /// Position of the effect in the layer's stack (the effects before it are analysed).
    pub effect_index: usize,
    pub size: [f64; 2],
    pub detailed: bool,
    /// Comp times of the analysed frames.
    pub times: Vec<Tick>,
    /// Hollistic (warp reuse): an earlier analysis of these frames and how it covers `times`:
    /// only the frames it doesn't are analysed.
    pub reuse: Option<(Arc<WarpAnalysis>, Reuse)>,
}

fn fnv(s: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in s.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// What an analysis of `layer` depends on (its frames): source (and the footage item's
/// interpretation), In/Out, start time, stretch, Time Remap and the comp frame rate.
pub fn signature(p: &Project, comp: ItemId, layer: &Layer) -> String {
    let src = match &layer.source {
        LayerSource::Footage { item } | LayerSource::Solid { item } | LayerSource::Comp { item } => match p.item(*item).map(|i| &i.kind) {
            Some(ItemKind::Footage(f)) => format!("{f:?}"),
            Some(ItemKind::Solid(s)) => format!("{s:?}"),
            Some(ItemKind::Comp(c)) => format!("{}x{}@{:?}/{:?}", c.width, c.height, c.frame_rate, c.duration),
            _ => String::new(),
        },
        _ => String::new(),
    };
    let rate = p.comp(comp).map(|c| format!("{:?}", c.frame_rate)).unwrap_or_default();
    let s = format!(
        "{:?}|{src}|{:?}|{:?}|{:?}|{}|{:?}|{rate}",
        layer.source,
        layer.in_point,
        layer.out_point,
        layer.start_time,
        layer.stretch,
        layer.props.get("timeRemap")
    );
    format!("{:016x}", fnv(&s))
}

/// The key of a Warp Stabilizer analysis (and of 3D Camera Tracker tracks): what
/// decides the analysed frames, not where the clip sits. The source's frames, not its file
/// ([`crate::roto::source_frames`]: `file.open` resolving the path, a relink, the footage check
/// marking it missing change nothing), and the analysed span in layer time (the analysis is stored
/// and read in layer time): its first frame and end from the layer's start (which also gives the
/// start's place in the comp frame grid), stretch, Time Remap and the comp rate. A move keeps it;
/// a trim, a slip or a sub-frame move changes it. [`signature`] is the form older builds stored.
pub fn frames_signature(p: &Project, comp: ItemId, layer: &Layer) -> String {
    format!("{:016x}", fnv(&frames_text(p, comp, layer, true)))
}

/// [`frames_signature`]'s text; Hollistic (warp reuse): without the span for [`reuse_base`].
fn frames_text(p: &Project, comp: ItemId, layer: &Layer, with_span: bool) -> String {
    let src = crate::roto::source_frames(p, layer);
    let (span, rate) = match p.comp(comp) {
        Some(c) => {
            let lo = c.frame_rate.snap_nearest(layer.in_point.max(Tick::ZERO));
            let hi = layer.out_point.min(c.duration);
            (format!("{:?}|{:?}", lo - layer.start_time, hi - layer.start_time), format!("{:?}", c.frame_rate))
        }
        None => (String::new(), String::new()),
    };
    let span = if with_span { span } else { "*".to_string() };
    // And which source: Replace Source with another item, or Replace Footage
    // with another file, of the same size and length are other frames. The file's name only (a
    // resolved, moved or relinked path keeps it); Import Project rewrites the item id ([`crate::analysis::warp_keep::rekey`]).
    let file = match layer.source.item().and_then(|i| p.item(i)).map(|i| &i.kind) {
        Some(ItemKind::Footage(f)) => f.path.rsplit(['/', '\\']).next().unwrap_or_default().to_lowercase(),
        _ => String::new(),
    };
    let mut s = format!("2440|{:?}|{file}|{src}|{span}|{}|{rate}|", layer.source.item(), layer.stretch);
    if let Some(r) = layer.props.get("timeRemap") {
        crate::roto::prop_settings(r, &mut s);
    }
    s
}

/// Hollistic (warp reuse): what decides the analysed frames of Warp Stabilizer `g` on `layer`
/// besides its range: [`analysis_key`] without the span, and the input
/// ([`crate::analysis::frames_key::fork::input_text`]). Two analyses with the same base are of the
/// same pictures where their layer times meet, so one can seed the other
/// ([`effectcraft_track::stabilize::Reuse`] checks the frame grid).
pub(crate) fn reuse_base(p: &Project, comp: ItemId, layer: &Layer, g: &PropGroup) -> String {
    let input = crate::analysis::frames_key::fork::input_text(p, comp, layer, g.uid);
    let s = format!("reuse|{}|{}|{input}", frames_text(p, comp, layer, false), detailed_suffix(g));
    format!("{:016x}", fnv(&s))
}

/// Hollistic (warp reuse): analyses kept for another range of the same frames, most recent last:
/// ones an edit replaced or cleared and ones a job made. One that another covers adds nothing.
/// (each with the AI step its frames were read without, if one failed.)
#[derive(Clone, Default)]
pub struct WarpSeeds(Vec<(String, Arc<WarpAnalysis>, Option<String>)>);

/// An analysis that can seed another, and the AI step its frames were read
/// without ([`crate::jobs::step_warning`]), if one failed.
pub(crate) type Seed = (Arc<WarpAnalysis>, Option<String>);

/// The finished analyses' warnings ([`Session::analysis_warnings`]).
pub(crate) type Warnings = std::collections::BTreeMap<(&'static str, ItemId, LayerId, Uid), String>;

/// How many [`WarpSeeds`] are kept (an hour of 1440p analysis is ~100 MB in memory; most are
/// shared with the project's own and the render cache's).
const SEEDS: usize = 4;

impl WarpSeeds {
    /// Keep analysis `a` of frames with [`reuse_base`] `base`, read without the AI step `warning`.
    pub(crate) fn keep(&mut self, base: &str, a: Arc<WarpAnalysis>, warning: Option<String>) {
        if a.is_empty() {
            return;
        }
        let covers = |big: &WarpAnalysis, small: &WarpAnalysis| {
            Reuse::plan(big, small.start, small.frame_duration, small.frames.len(), small.size, small.detailed).is_some_and(|r| r.fresh() == 0)
        };
        if let Some(i) = self.0.iter().position(|(b, s, _)| b == base && (Arc::ptr_eq(s, &a) || covers(s, &a))) {
            let e = self.0.remove(i);
            self.0.push(e);
            return;
        }
        self.0.retain(|(b, s, _)| !(b == base && covers(&a, s)));
        self.0.push((base.to_string(), a, warning));
        while self.0.len() > SEEDS {
            self.0.remove(0);
        }
    }
}

/// Hollistic (warp reuse): analyses of frames with [`reuse_base`] `base`: `seeds` and every
/// Warp Stabilizer in `p` whose analysis holds for its layer (with its
/// warning in `warnings`).
pub(crate) fn seed_candidates(p: &Project, seeds: &WarpSeeds, base: &str, warnings: &Warnings) -> Vec<Seed> {
    let mut v: Vec<Seed> = seeds.0.iter().filter(|(b, ..)| b == base).map(|(_, a, w)| (a.clone(), w.clone())).collect();
    for (cid, it) in &p.items {
        let ItemKind::Comp(c) = &it.kind else { continue };
        for l in &c.layers {
            for g in l.effects().into_iter().flat_map(|fx| fx.groups()).filter(|g| is_warp(g)) {
                let json = str_of(g, ANALYSIS);
                if json.is_empty() || str_of(g, ANALYSIS_KEY) != analysis_key(p, *cid, l, g) || reuse_base(p, *cid, l, g) != base {
                    continue;
                }
                if let Some(a) = warp_stab::parsed(&json).filter(|a| !v.iter().any(|(x, _)| Arc::ptr_eq(x, a))) {
                    v.push((a, warnings.get(&("warp", *cid, l.id, g.uid)).cloned()));
                }
            }
        }
    }
    v
}

/// Hollistic (warp reuse): of `cands`, the one sharing the most frames with the `len` frames of
/// `grid` (first layer time, frame duration), and how ([`Reuse::plan`]);
/// and its warning.
pub(crate) fn best_seed(
    cands: Vec<Seed>,
    grid: (f64, f64),
    len: usize,
    size: [f64; 2],
    detailed: bool,
) -> Option<((Arc<WarpAnalysis>, Reuse), Option<String>)> {
    cands
        .into_iter()
        .filter_map(|(a, w)| Reuse::plan(&a, grid.0, grid.1, len, size, detailed).map(|r| ((a, r), w)))
        .max_by_key(|((_, r), _)| (r.kept(), std::cmp::Reverse(r.work())))
}

/// The layer time of the first analysed frame and the frame duration in layer time, as an
/// analysis of `times` stores them.
pub(crate) fn grid(comp: &effectcraft_project::Comp, layer: &Layer, times: &[Tick]) -> Option<(f64, f64)> {
    let lt0 = layer.layer_time(*times.first()?).seconds();
    let fd = match times.get(1) {
        Some(t) => layer.layer_time(*t).seconds() - lt0,
        None => comp.frame_duration().seconds(),
    };
    Some((lt0, fd))
}

/// The key a Warp Stabilizer's analysis is saved with: its layer's frames ([`frames_signature`])
/// and, when it is on, Detailed Analysis, which changes how the analysis is made (as the 3D
/// Camera Tracker's tracks key). With it off the key is the frames' alone, so saved keys match.
pub(crate) fn analysis_key(p: &Project, comp: ItemId, layer: &Layer, g: &PropGroup) -> String {
    format!("{}{}", frames_signature(p, comp, layer), detailed_suffix(g))
}

/// What an analysis key adds for Detailed Analysis.
fn detailed_suffix(g: &PropGroup) -> &'static str {
    if is_detailed(g) { "+detailed" } else { "" }
}

fn is_detailed(g: &PropGroup) -> bool {
    g.prop("advanced/detailedAnalysis").is_some_and(|p| p.value.as_bool())
}

fn is_warp(g: &PropGroup) -> bool {
    matches!(&g.kind, GroupKind::Effect { effect } if effect == warp_stab::ID)
}

fn str_of(g: &PropGroup, m: &str) -> String {
    match g.get(m).map(|p| &p.value) {
        Some(Value::Str(s)) => s.clone(),
        _ => String::new(),
    }
}

/// Clear analyses that no longer match their layer, after an edit. Returns the Warp
/// Stabilizers that need (re-)analysis: cleared ones and newly applied, unanalysed ones.
/// Hollistic (warp reuse): an analysis whose frames all lie in an earlier analysis of the same
/// frames (a shorter trim) is cut from it instead, and the one replaced is kept in `seeds`
/// (the cut one takes its seed's warning in `warnings`).
pub(crate) fn invalidate(before: &Project, after: &mut Project, seeds: &mut WarpSeeds, warnings: &mut Warnings) -> Vec<(ItemId, LayerId, Uid)> {
    let mut todo = vec![];
    let mut clear = vec![];
    let mut cut: Vec<(ItemId, LayerId, Uid, String, String)> = vec![];
    for (cid, it) in &after.items {
        let ItemKind::Comp(c) = &it.kind else { continue };
        for l in &c.layers {
            let Some(fx) = l.effects() else { continue };
            if !fx.groups().any(is_warp) {
                continue;
            }
            let sig = frames_signature(after, *cid, l);
            let old_layer = before.comp(*cid).and_then(|bc| bc.layer(l.id));
            for g in fx.groups().filter(|g| is_warp(g)) {
                let analysed = !str_of(g, ANALYSIS).is_empty();
                // And its input: masks, effects above, a precomp's contents.
                // And Detailed Analysis.
                let suffix = detailed_suffix(g);
                let holds = || {
                    crate::analysis::frames_key::fork::analysis_holds(before, after, *cid, l, g.uid, &str_of(g, ANALYSIS_KEY), &format!("{sig}{suffix}"), |s| {
                        format!("{s}{suffix}")
                    })
                };
                if analysed && !holds() {
                    // Hollistic (warp reuse): keep what was analysed, and cut a shorter range from it.
                    if let Some((json, warning)) = reuse_now(before, after, seeds, warnings, (*cid, c, l, g)) {
                        cut.push((*cid, l.id, g.uid, json, format!("{sig}{suffix}")));
                        let at = ("warp", *cid, l.id, g.uid);
                        match warning {
                            Some(w) => warnings.insert(at, w),
                            None => warnings.remove(&at),
                        };
                        continue;
                    }
                    clear.push((*cid, l.id, g.uid));
                    todo.push((*cid, l.id, g.uid));
                } else if !analysed && old_layer.and_then(|ol| ol.props.find_group(g.uid)).is_none() {
                    todo.push((*cid, l.id, g.uid));
                }
            }
        }
    }
    let values = clear.into_iter().map(|(c, l, u)| (c, l, u, String::new(), String::new())).chain(cut);
    for (cid, lid, uid, analysis, key) in values {
        if let Some(g) = after.comp_mut(cid).and_then(|c| c.layer_mut(lid)).and_then(|l| l.props.find_group_mut(uid)) {
            for (m, v) in [(ANALYSIS, analysis), (ANALYSIS_KEY, key)] {
                if let Some(p) = g.get_mut(m) {
                    p.value = Value::Str(v);
                    p.keys.clear();
                }
            }
        }
    }
    todo
}

/// Hollistic (warp reuse): Warp Stabilizer `g` on layer `l` of comp `c` (in `after`) lost its
/// analysis to an edit. Its analysis as it held in `before` goes into `seeds`; when an analysis of
/// its frames (in `before` or `seeds`) holds every frame of the new range, the new range's
/// analysis is cut from it (stored form, ready to render; and its seed's
/// warning), else `None`.
fn reuse_now(
    before: &Project,
    after: &Project,
    seeds: &mut WarpSeeds,
    warnings: &Warnings,
    (cid, c, l, g): (ItemId, &effectcraft_project::Comp, &Layer, &PropGroup),
) -> Option<(String, Option<String>)> {
    // Its own analysis as it held before the edit (an unchanged copy pasted elsewhere is found by
    // `seed_candidates` below).
    let own = before.comp(cid).and_then(|bc| bc.layer(l.id)).and_then(|bl| {
        let bg = bl.props.find_group(g.uid)?;
        let json = str_of(bg, ANALYSIS);
        (!json.is_empty() && str_of(bg, ANALYSIS_KEY) == analysis_key(before, cid, bl, bg)).then(|| (reuse_base(before, cid, bl, bg), json))
    });
    if let Some((base, json)) = own
        && let Some(a) = warp_stab::parsed(&json)
    {
        seeds.keep(&base, a, warnings.get(&("warp", cid, l.id, g.uid)).cloned());
    }
    if l.switches.adjustment {
        return None;
    }
    let times = analysis_times(c, l);
    if times.len() < 2 {
        return None;
    }
    let base = reuse_base(after, cid, l, g);
    let size = effectcraft_render::effect_bounds(after, c, l).0;
    let grid = grid(c, l, &times)?;
    let ((seed, r), warning) = best_seed(seed_candidates(before, seeds, &base, warnings), grid, times.len(), size, is_detailed(g))?;
    if r.work() > 0 {
        return None;
    }
    let a = r.splice(&seed, grid.0, grid.1, None, None)?;
    let json = a.to_json();
    warp_stab::remember(&json, Arc::new(a));
    Some((json, warning))
}

/// The layer's input to effect `effect_index` at comp time `t`, in layer pixels at 100 %.
fn input_frame(r: &Renderer, ctx: &EvalCtx, layer: &Layer, effect_index: usize) -> Option<(Arc<Image>, [f64; 2])> {
    let buf = r.layer_input(ctx, layer, effect_index)?;
    if (buf.scale - 1.0).abs() > 1e-9 && buf.scale > 0.0 {
        let w = (buf.img.width as f64 / buf.scale).round().max(1.0) as u32;
        let h = (buf.img.height as f64 / buf.scale).round().max(1.0) as u32;
        let off = [buf.offset[0] / buf.scale, buf.offset[1] / buf.scale];
        return Some((Arc::new(effectcraft_raster::resample(&buf.img, w, h)), off));
    }
    Some((Arc::new(buf.img.clone()), buf.offset))
}

async fn run_work(w: WarpWork, shared: &WarpShared) {
    let t0 = web_time::Instant::now();
    // A browser job worker's GPU (deferred readbacks): frames render in passes.
    let accel = crate::offload::job_accel();
    let accel = accel.as_deref();
    let fail = |msg: &str| {
        let mut s = lock(&shared.state);
        s.error = Some(msg.to_string());
        s.finished = true;
    };
    let Some(comp) = w.project.comp(w.comp) else { return fail("composition missing") };
    let Some(layer) = comp.layer(w.layer) else { return fail("layer missing") };
    let mut r = Renderer::new(&w.project, w.footage.as_ref(), crate::offload::analysis_opts(accel));
    r.expr = w.expr.as_deref();
    r.cache = Some(&w.cache);
    let r = &r;
    let ctx0 = EvalCtx::new(&w.project, w.comp, comp, Tick::ZERO);
    let ctx0 = EvalCtx { expr: w.expr.as_deref(), ..ctx0 };
    let ctx0 = &ctx0;
    let ai = &effectcraft_render::ai::Analysis::new("Warp Stabilizer"); // A failed AI step stops no export
    shared.ai.watch(ai);
    let frame_at = |t: Tick| crate::offload::in_passes(accel, move |a| ai.run(|| input_frame(&r.with_accel(a), &ctx0.at(t), layer, w.effect_index)));
    let Some((lt0, fd)) = grid(comp, layer, &w.times) else { return fail("there are no frames to analyse") };
    // Hollistic (warp reuse): with a seed, only the stretches it doesn't cover (each with the seed's
    // frame beside it); else the whole range.
    let segments: Vec<Range<usize>> = match &w.reuse {
        Some((_, ru)) => ru.prefix().into_iter().chain(ru.suffix()).collect(),
        None => vec![Range { start: 0, end: w.times.len() }],
    };
    {
        let mut s = lock(&shared.state);
        s.step = 1;
        s.total = segments.iter().map(|g| g.len() as u64).sum();
        (s.reused, s.new_frames) = match &w.reuse {
            Some((_, ru)) => (ru.kept() as u64, ru.fresh() as u64),
            None => (0, w.times.len() as u64),
        };
    }
    let mut parts = Vec::with_capacity(segments.len());
    let mut done = 0u64;
    for seg in segments {
        let Some(times) = w.times.get(seg.clone()) else { return fail("the frames to analyse are out of range") };
        let Some(first) = times.first() else { continue };
        let mut an = Analyzer::new(w.size, AnalyzeOpts { detailed: w.detailed });
        let mut next = frame_at(*first).await;
        for k in 0..times.len() {
            if shared.cancel.load(Ordering::Relaxed) {
                let mut s = lock(&shared.state);
                s.cancelled = true;
                s.finished = true;
                return;
            }
            let Some(cur) = next.take() else { return fail(&format!("no frame at {:.3} s", times[k].seconds())) };
            let ((), nf) = crate::offload::join_fetch(
                accel.is_some(),
                || an.push(&effectcraft_track::Frame { img: &cur.0, offset: cur.1 }),
                || async { if k + 1 < times.len() { frame_at(times[k + 1]).await } else { None } },
            )
            .await;
            next = nf;
            done += 1;
            let mut s = lock(&shared.state);
            s.done = done;
            s.elapsed = t0.elapsed().as_secs_f64();
            s.fps = if s.elapsed > 0.0 { s.done as f64 / s.elapsed } else { 0.0 };
            crate::offload::report(s.done, s.total);
        }
        parts.push(an.finish(layer.layer_time(*first).seconds(), fd));
    }
    lock(&shared.state).step = 2;
    let a = match &w.reuse {
        Some((seed, ru)) => {
            let mut it = parts.iter();
            let pre = ru.prefix().and_then(|_| it.next());
            let suf = ru.suffix().and_then(|_| it.next());
            match ru.splice(seed, lt0, fd, pre, suf) {
                Some(a) => a,
                None => return fail("the earlier analysis could not be extended"),
            }
        }
        None => match parts.pop() {
            Some(a) => a,
            None => return fail("there are no frames to analyse"),
        },
    };
    // Plan from the stored JSON, exactly as rendering does, and retain it for the first render:
    // with the instance's own settings (the one-click Stabilize isn't the effect's defaults), so
    // the first render doesn't solve again.
    let settings = layer.effects().and_then(|fx| fx.groups().nth(w.effect_index)).map(crate::camera_track::static_params);
    let ready = match &settings {
        Some(p) => warp_stab::prepare_plan(&a.to_json(), p),
        None => warp_stab::prepare_default_plan(&a.to_json()),
    };
    if !ready {
        return fail("the stabilization could not be computed");
    }
    *lock(&shared.result) = Some(a);
    let mut s = lock(&shared.state);
    s.elapsed = t0.elapsed().as_secs_f64();
    s.finished = true;
}

/// Analyse `work` on this thread (an export's pre-stage, [`crate::analysis::warp_keep::prepare`]):
/// the analysis as stored, or why not (`effectcraft_render::flow_drawings::CANCELLED` when
/// `shared.cancel` stopped it).
pub(crate) fn analyze_now(work: WarpWork, shared: &WarpShared) -> Result<String, String> {
    effectcraft_render::passes::block_on(run_work(work, shared));
    let st = lock(&shared.state).clone();
    if let Some(e) = st.error {
        return Err(e);
    }
    if st.cancelled {
        return Err(effectcraft_render::flow_drawings::CANCELLED.to_string());
    }
    lock(&shared.result).take().map(|a| a.to_json()).ok_or_else(|| "nothing was analysed".to_string())
}

/// Frames to analyse: every comp frame from the layer's In to its Out point (inside the comp).
pub(crate) fn analysis_times(comp: &effectcraft_project::Comp, layer: &Layer) -> Vec<Tick> {
    let fd = comp.frame_duration();
    let lo = comp.frame_rate.snap_nearest(layer.in_point.max(Tick::ZERO));
    let hi = layer.out_point.min(comp.duration);
    let mut t = lo;
    let mut v = vec![];
    while t < hi {
        v.push(t);
        t += fd;
    }
    v
}

/// Hollistic (warp reuse): after Undo / Redo (from [`crate::analysis::warp_keep::requeue`]): a
/// running analysis of a Warp Stabilizer the step left analysed is stale (its result could land
/// only in states the user left), so it stops; queued ones that are analysed now leave the queue.
pub(crate) fn drop_stale(s: &mut Session) {
    let analysed = |p: &Project, (cid, lid, uid): (ItemId, LayerId, Uid)| {
        p.comp(cid).and_then(|c| c.layer(lid)).and_then(|l| l.props.find_group(uid)).is_some_and(|g| !str_of(g, ANALYSIS).is_empty())
    };
    let p = s.project.clone();
    // A job of the frames and input the clip has now (an explicit
    // re-analysis of an analysed clip) would land here: it isn't stale.
    let lands = |j: &WarpJob| {
        p.comp(j.comp)
            .and_then(|c| c.layer(j.layer))
            .and_then(|l| Some((l, l.props.find_group(j.effect)?)))
            .is_some_and(|(l, g)| analysis_key(&p, j.comp, l, g) == j.key && crate::analysis::frames_key::fork::input_text(&p, j.comp, l, j.effect) == j.input)
    };
    if let Some(t) = s.warp_target()
        && s.is_warp_analyzing()
        && analysed(&p, t)
        && !s.warp_job.as_ref().is_some_and(lands)
    {
        if let Some(j) = &s.warp_job {
            j.shared.stale.store(true, Ordering::Relaxed);
        }
        s.stop_warp();
    }
    s.warp_pending.retain(|t| !analysed(&p, *t));
}

impl Session {
    pub fn is_warp_analyzing(&self) -> bool {
        self.warp_job.as_ref().is_some_and(|j| !j.is_finished()) || self.offloaded(JobKind::Warp).is_some()
    }

    /// Progress of the running (or just finished) analysis.
    pub fn warp_progress(&self) -> Option<WarpProgress> {
        self.warp_job.as_ref().map(|j| j.progress()).or_else(|| {
            self.offloaded(JobKind::Warp).map(|j| {
                let p = &j.progress;
                WarpProgress { step: 1, done: p.done, total: p.total, elapsed: p.elapsed, fps: rate(p.done, p.elapsed), ..Default::default() }
            })
        })
    }

    /// The shared state of the export rendering here (not in a worker): its
    /// pre-stage and the background analyses take turns through it ([`WarpTurn`]).
    pub(crate) fn export_warp_turn(&self) -> Option<Arc<crate::render_queue::JobShared>> {
        self.render_job.as_ref().filter(|j| j.remote.is_none() && !j.is_finished()).map(|j| j.shared.clone())
    }

    /// The export rendering here analyses Warp Stabilizer `t` now, or has made its
    /// analysis and the session hasn't landed it yet ([`Session::land_export_analyses`]).
    fn export_analyses(&self, t: (ItemId, LayerId, Uid)) -> bool {
        self.render_job
            .as_ref()
            .filter(|j| j.remote.is_none())
            .is_some_and(|j| lock(&j.shared.warp_turn).claimed.contains(&t) || lock(&j.shared.warp).iter().any(|a| a.target == t))
    }

    /// The background analysis (running, or finished and not polled yet), for an
    /// export's pre-stage to wait for.
    pub(crate) fn running_warp(&self) -> Option<RunningWarp> {
        self.warp_job.as_ref().map(|j| RunningWarp {
            target: (j.comp, j.layer, j.effect),
            key: j.key.clone(),
            input: j.input.clone(),
            shared: j.shared.clone(),
        })
    }

    /// The effect being analysed: (comp, layer, effect uid).
    pub fn warp_target(&self) -> Option<(ItemId, LayerId, Uid)> {
        self.warp_job.as_ref().map(|j| (j.comp, j.layer, j.effect)).or_else(|| self.offloaded(JobKind::Warp).map(|j| (j.comp, j.layer, j.uid)))
    }

    /// Cancel the running analysis (nothing is written).
    pub fn stop_warp(&mut self) -> bool {
        if self.cancel_offloaded(JobKind::Warp) {
            return true;
        }
        match &self.warp_job {
            Some(j) if !j.is_finished() => {
                j.shared.cancel.store(true, Ordering::Relaxed);
                true
            }
            _ => false,
        }
    }

    /// Start analysing Warp Stabilizer `effect` on `layer`. `wait`: block until done (wasm32
    /// always does). Returns the number of frames.
    /// Start analysing Warp Stabilizer `effect` on `layer`. `wait`: block until done (wasm32
    /// always does). Returns the number of frames. Hollistic (warp reuse): from the earlier
    /// analysis of the same frames that covers the most of them ([`WarpSeeds`]): only the frames
    /// it lacks are tracked.
    pub fn start_warp(&mut self, comp: ItemId, layer: LayerId, effect: Uid, wait: bool) -> Result<usize, String> {
        self.start_warp_seeded(comp, layer, effect, wait, true)
    }

    /// [`Session::start_warp`]; `seeded: false` tracks every frame again (an
    /// explicit `warp.analyze`, the Analyze button: after installing a missing AI model the
    /// frames read differently, and the earlier analysis would be kept as it was).
    pub fn start_warp_seeded(&mut self, comp: ItemId, layer: LayerId, effect: Uid, wait: bool, seeded: bool) -> Result<usize, String> {
        if self.is_warp_analyzing() {
            return Err("a Warp Stabilizer analysis is already running".into());
        }
        self.poll_warp_job();
        self.warp_pending.retain(|x| *x != (comp, layer, effect));
        let c = self.project.comp(comp).ok_or("no composition")?;
        let l = c.layer(layer).ok_or("no layer")?;
        let fx = l.effects().ok_or("the layer has no effects")?;
        let index = fx.groups().position(|g| g.uid == effect).ok_or("no such effect")?;
        let g = fx.groups().nth(index).filter(|g| is_warp(g)).ok_or("not a Warp Stabilizer")?;
        if l.switches.adjustment {
            return Err("Warp Stabilizer needs footage, not an adjustment layer".into());
        }
        let times = analysis_times(c, l);
        if times.len() < 2 {
            return Err("the layer must be at least two frames long".into());
        }
        let size = effectcraft_render::effect_bounds(&self.project, c, l).0;
        let detailed = is_detailed(g);
        let n = times.len();
        // Hollistic (warp reuse): start from the analysis sharing the most frames with this range.
        let base = reuse_base(&self.project, comp, l, g);
        let best = grid(c, l, &times)
            .filter(|_| seeded)
            .and_then(|gr| best_seed(seed_candidates(&self.project, &self.warp_seeds, &base, &self.analysis_warnings), gr, n, size, detailed));
        // The kept frames were read as the seed's were: its warning holds.
        let (reuse, seed_warning) = best.map_or((None, None), |(r, w)| (Some(r), w));
        let (reused, fresh, total) = match &reuse {
            Some((_, ru)) => (ru.kept() as u64, ru.fresh() as u64, ru.work() as u64),
            None => (0, n as u64, n as u64),
        };
        let work = WarpWork {
            project: self.project.clone(),
            footage: self.footage.clone(),
            expr: self.expr.clone(),
            cache: self.layer_cache.clone(),
            comp,
            layer,
            effect_index: index,
            size,
            detailed,
            times,
            reuse,
        };
        let key = analysis_key(&self.project, comp, l, g);
        let input = crate::analysis::frames_key::fork::input_text(&self.project, comp, l, effect);
        if !wait && self.offloads() {
            drop(work);
            self.offload_analysis(crate::offload::WorkerJob::Warp { comp, layer, effect })?;
            return Ok(n);
        }
        let wait = wait || cfg!(target_arch = "wasm32");
        let shared = Arc::new(WarpShared::default());
        shared.ai.inherit(seed_warning);
        {
            // Hollistic (warp reuse): what it analyses, for `warp.status` before the thread starts.
            let mut st = lock(&shared.state);
            (st.step, st.total, st.reused, st.new_frames) = (1, total, reused, fresh);
        }
        // Not while an export's pre-stage analyses it (it stays queued: the export's
        // result lands, or it starts after); else the pre-stage can wait for this one.
        let export = self.export_warp_turn();
        let mut turn = export.as_ref().map(|j| lock(&j.warp_turn));
        if let Some(t) = turn.as_deref_mut() {
            if t.claimed.contains(&(comp, layer, effect)) {
                if !self.warp_pending.contains(&(comp, layer, effect)) {
                    self.warp_pending.push((comp, layer, effect));
                }
                return Err("an export is analysing this Warp Stabilizer".into());
            }
            t.running = Some(RunningWarp { target: (comp, layer, effect), key: key.clone(), input: input.clone(), shared: shared.clone() });
        }
        drop(turn);
        let thread = if wait {
            crate::offload::run_or_queue({
                let sh = shared.clone();
                async move { run_work(work, &sh).await }
            });
            None
        } else {
            let sh = shared.clone();
            match std::thread::Builder::new().name("warp-analyze".into()).spawn(move || effectcraft_render::passes::block_on(run_work(work, &sh))) {
                Ok(t) => Some(t),
                Err(e) => {
                    // An export's pre-stage waiting for it goes on by itself.
                    let mut st = lock(&shared.state);
                    st.error = Some(e.to_string());
                    st.finished = true;
                    return Err(e.to_string());
                }
            }
        };
        self.warp_job = Some(WarpJob { shared, thread, comp, layer, effect, key, input, base });
        self.events.push(Event::ProjectChanged { revision: self.revision });
        self.poll_warp_job();
        Ok(n)
    }

    /// Write a finished analysis into its effect (no undo step) and drop the job.
    fn poll_warp_job(&mut self) -> bool {
        let Some(job) = &self.warp_job else { return false };
        if !job.is_finished() {
            return false;
        }
        let Some(mut job) = self.warp_job.take() else { return false };
        if let Some(t) = job.thread.take() {
            let _ = t.join();
        }
        let st = job.progress();
        self.analysis_finished(
            "warp",
            (job.comp, job.layer, job.effect),
            "Warp Stabilizer analysis",
            crate::jobs::state_of(st.error.is_some(), st.cancelled),
            st.elapsed,
            &job.shared.ai,
        );
        let result = lock(&job.shared.result).clone(); // An export's pre-stage may still read it
        match (result, &st.error) {
            (Some(a), None) if !st.cancelled && !job.shared.cancel.load(Ordering::Relaxed) => {
                let json = a.to_json();
                let (cid, lid, uid, key) = (job.comp, job.layer, job.effect, job.key.clone());
                // No undo step: into the project and the history states it holds in.
                let values = [(ANALYSIS, json), (ANALYSIS_KEY, key.clone())];
                let r = crate::analysis::warp_keep::land(self, (cid, lid, uid), &key, Some(&job.input), &values, |g| {
                    for (m, v) in &values {
                        if let Some(pr) = g.get_mut(m) {
                            pr.value = Value::Str(v.clone());
                        }
                    }
                    Ok(())
                });
                // Hollistic (warp reuse): a seed for another range of these frames (parsed when its
                // plan was prepared: the same analysis in memory).
                if let Some(parsed) = warp_stab::parsed(&values[0].1) {
                    self.warp_seeds.keep(&job.base, parsed, job.shared.ai.warning());
                }
                let msg = match r {
                    Ok(()) if st.reused > 0 => {
                        format!("Warp Stabilizer: analysed {} new frame(s) in {:.1} s, kept {} from the earlier analysis", st.new_frames, st.elapsed, st.reused)
                    }
                    Ok(()) => format!("Warp Stabilizer: analysed {} frame(s) in {:.1} s", a.frames.len(), st.elapsed),
                    Err(e) => format!("Warp Stabilizer: {e}"),
                };
                self.events.push(Event::Toast { message: msg, error: false });
            }
            _ => {
                let msg = match &st.error {
                    Some(e) => format!("Warp Stabilizer analysis failed: {e}"),
                    // Hollistic (warp reuse)
                    None if job.shared.stale.load(Ordering::Relaxed) => "Warp Stabilizer: stopped the analysis, the clip is analysed again".into(),
                    None => "Warp Stabilizer analysis cancelled".into(),
                };
                self.events.push(Event::Toast { message: msg, error: st.error.is_some() });
                self.bump();
            }
        }
        true
    }

    /// Frontends call this every frame: finishes analyses and (with `auto`) starts queued
    /// re-analyses in the background, like After Effects.
    pub fn poll_warp(&mut self, auto: bool) -> bool {
        let changed = self.poll_warp_job();
        if auto && self.warp_job.is_none() && self.offloaded(JobKind::Warp).is_none() {
            // The one an export's pre-stage analyses waits (it stays queued).
            while let Some(i) = self.warp_pending.iter().position(|t| !self.export_analyses(*t)) {
                let (c, l, e) = self.warp_pending.remove(i);
                if self.start_warp(c, l, e, false).is_ok() {
                    return true;
                }
            }
        }
        changed
    }
}

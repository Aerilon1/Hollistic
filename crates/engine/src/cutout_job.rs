//! Remove Background propagation in the engine:
//! `cutout.propagate`'s background job and the Render Queue's pre-stage ([`prepare`]). The passes
//! and their runner are `render::cutout_prop`'s; here are a layer's inputs (its data, source stamp
//! and size, the source frames it shows, the playhead's) and the jobs.
//!
//! The job edits nothing in the project (no undo step): each streamed mask lands in the mask
//! store and the viewer repaints through the mask epoch. A second `cutout.propagate` for the same
//! instance stops the running one (its finished masks stay; the new run sends only the passes
//! still missing). one run of an instance at a time: a new job waits for the one
//! it stopped to end, and an export's pre-stage stops the instance's job and waits for it (a job
//! started during the pre-stage waits for the pre-stage), so a pass's masks, IoU and agreement
//! are one run's and the worker never gets two passes of one key at once.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use effectcraft_effects::autocutout::{self as ac, CutoutData};
use effectcraft_project::{GroupKind, ItemId, LayerId, LayerSource, Project, Uid};
use effectcraft_render::cutout_prop::{self, LayerWork, PassClass, PassSource, Report};
use effectcraft_render::{EvalCtx, ExprHost, FootageSource, LayerDepthHost, RenderOpts, Renderer};
use effectcraft_time::Tick;

/// The job kind in Window ▸ Progress.
pub const JOB_KIND: &str = "cutout";

/// The most comp frames read to find the source frames a layer shows.
const SPAN_SAMPLES: usize = 20_000;

/// One Remove Background instance's propagation inputs.
#[derive(Clone, Debug)]
pub struct Inputs {
    pub data: CutoutData,
    pub model: &'static str,
    /// The working space the frames are in ([`model_pixels`]).
    pub space: effectcraft_effects::ai_matte::ModelSpace,
    pub stamp: u64,
    pub size: (u32, u32),
    /// The source frames the layer shows (inclusive).
    pub span: [i64; 2],
    /// The source frame under the playhead (its passes go first).
    pub playhead: Option<i64>,
    /// Animation Assist as chosen (`None`: Auto, resolved by the job from the shot).
    pub assist: Option<bool>,
}

/// The inputs of instance `uid` on layer `lid` of comp `cid`, the playhead at comp time `t`.
/// `range`: source frames to narrow the span to.
#[allow(clippy::too_many_arguments)]
pub fn inputs(
    project: &Project,
    footage: &dyn FootageSource,
    expr: Option<&dyn ExprHost>,
    cid: ItemId,
    lid: LayerId,
    uid: Uid,
    t: Tick,
    range: Option<[i64; 2]>,
) -> Result<Inputs, String> {
    let comp = project.comp(cid).ok_or("the composition is gone")?;
    let layer = comp.layer(lid).ok_or("the layer is gone")?;
    let g = layer.props.find_group(uid).ok_or("the Remove Background effect is gone")?;
    let params = crate::roto::params_static(g);
    let (data, model) = (ac::data(&params), ac::model(&params));
    let assist = ac::animation::assist_pick(&params);
    let mut r = Renderer::new(project, footage, RenderOpts::default());
    r.expr = expr;
    let index_at = |t: Tick| {
        let ctx = EvalCtx { expr, ..EvalCtx::new(project, cid, comp, t) };
        LayerDepthHost::new(&r, ctx, layer).index_now()
    };
    // The source frames the layer shows: every comp frame between its in and out points.
    let step = comp.frame_rate.frame_duration();
    let (from, to) = (layer.in_point.max(Tick::ZERO), layer.out_point.min(comp.duration));
    let (mut lo, mut hi) = (i64::MAX, i64::MIN);
    let mut at = from;
    for _ in 0..SPAN_SAMPLES {
        if at >= to {
            break;
        }
        if let Some(i) = index_at(at) {
            lo = lo.min(i);
            hi = hi.max(i);
        }
        at += step;
    }
    if lo > hi {
        return Err(format!("“{}” shows no source frame (Remove Background works on footage and composition layers)", layer.name));
    }
    if let Some([a, b]) = range {
        (lo, hi) = (lo.max(a.min(b)), hi.min(a.max(b)));
    }
    let playhead = index_at(t);
    let probe = playhead.unwrap_or(lo);
    let ctx = EvalCtx { expr, ..EvalCtx::new(project, cid, comp, t) };
    let host = LayerDepthHost::new(&r, ctx, layer);
    let sf = effectcraft_render::ai::locally(|| effectcraft_effects::EffectHost::source_frame_at(&host, probe)).ok_or("no source frame")?;
    Ok(Inputs { data, model, space: sf.model_space(), stamp: ac::stamp_of(&sf), size: sf.size, span: [lo, hi], playhead, assist })
}

/// A source frame as Remove Background's models see it: they were trained on 8-bit sRGB
/// images, so a linear or wide-gamut working space's colours are converted first (as AI Matte
/// does).
pub(crate) fn model_pixels(img: Arc<effectcraft_raster::Image>, space: effectcraft_effects::ai_matte::ModelSpace) -> Arc<effectcraft_raster::Image> {
    effectcraft_effects::ai_matte::model_pixels(img, space)
}

/// Run one instance's propagation (blocking): its frames read under `ai`'s ticket.
#[allow(clippy::too_many_arguments)]
fn run(
    project: &Project,
    footage: &dyn FootageSource,
    expr: Option<&dyn ExprHost>,
    cid: ItemId,
    lid: LayerId,
    t: Tick,
    inp: &Inputs,
    class: PassClass,
    ai: &effectcraft_render::ai::Analysis,
    cancel: &dyn Fn() -> bool,
    progress: &mut dyn FnMut(usize, usize),
) -> Result<Report, String> {
    let m = effectcraft_render::cutout_model::model().ok_or("Remove Background's model isn't installed (the ML worker)")?;
    let comp = project.comp(cid).ok_or("the composition is gone")?;
    let layer = comp.layer(lid).ok_or("the layer is gone")?;
    let mut r = Renderer::new(project, footage, RenderOpts::default());
    r.expr = expr;
    let ctx = EvalCtx { expr, ..EvalCtx::new(project, cid, comp, t) };
    let host = LayerDepthHost::new(&r, ctx, layer);
    let pixels = |f: i64| ai.run(|| effectcraft_effects::EffectHost::source_pixels(&host, f)).map(|i| model_pixels(i, inp.space));
    let (stamp, model) = (inp.stamp, inp.model);
    let embedding = move |f: i64| effectcraft_render::cutout_store::embedding(stamp, f, model);
    let src = PassSource { pixels: &pixels, embedding: &embedding, cancel };
    // Animation Assist (Auto: the verdict around each anchor; its frames
    // read under the job's ticket).
    let animation = |f: i64| ai.run(|| ac::animation::assisted(inp.assist, &host, f)).on;
    let w = LayerWork { data: &inp.data, model, stamp, size: inp.size, span: inp.span, playhead: inp.playhead, class, animation: &animation };
    cutout_prop::run_layer(&m, &w, &src, ai.ticket(), cancel, progress)
}

// ---------------------------------------------------------------- the background job

/// A running job's progress (masks finished, frames covered) and its stop handle.
struct Running {
    task: u64,
    stop: RunStop, // Listed before its task runs
    ready: Arc<AtomicUsize>,
    total: Arc<AtomicUsize>,
    layer: (ItemId, LayerId),
    /// Waiting for its turn (an export's pre-stage, or the run it stopped): no pass
    /// sent yet. Set and cleared under [`running`]'s lock.
    waiting: bool,
    /// When the frames were done, for the time left.
    pace: Arc<Mutex<Pace>>,
    /// An export's pre-stage stopped it (its row says so).
    for_export: Arc<AtomicBool>,
}

static RUNNING: Mutex<Vec<(Uid, Running)>> = Mutex::new(Vec::new());

/// A run's id in [`RUNNING`] (its own: the entry is pushed before its task exists).
static RUNS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// A run's stop handle: a stop asked for before its task runs is kept and passed
/// on when the task links its own ([`RunStop::link`]), later ones go straight to the task.
#[derive(Clone, Default)]
struct RunStop(Arc<Mutex<(bool, Option<crate::jobs::TaskStop>)>>);

impl RunStop {
    fn stop(&self) {
        let mut s = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        s.0 = true;
        if let Some(t) = &s.1 {
            t.stop();
        }
    }
    fn link(&self, task: crate::jobs::TaskStop) {
        let mut s = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if s.0 {
            task.stop();
        }
        s.1 = Some(task);
    }
}

fn running() -> std::sync::MutexGuard<'static, Vec<(Uid, Running)>> {
    RUNNING.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The instances an export's pre-stage propagates now (one entry per pre-stage).
/// Changed only with [`running`]'s lock held (taken first), so a job's check and its start are
/// one step against a pre-stage's claim.
static EXPORTING: Mutex<Vec<Uid>> = Mutex::new(Vec::new());

fn exporting() -> std::sync::MutexGuard<'static, Vec<Uid>> {
    EXPORTING.lock().unwrap_or_else(PoisonError::into_inner)
}

/// How often a run waiting for its turn looks again.
const TURN_POLL: std::time::Duration = std::time::Duration::from_millis(10);

/// What the row of an editor's Propagate an export's pre-stage stopped says.
pub const STOPPED_FOR_EXPORT: &str = "stopped: an export is making this layer's masks (the masks it finished are kept)";

/// Wait until job `task` of `uid` may send its passes (no export's pre-stage
/// claims `uid`, no other run of it sends passes), then mark it started; `false`: cancelled first.
fn wait_turn(uid: Uid, task: u64, cancel: &dyn Fn() -> bool, note: &dyn Fn(&str)) -> bool {
    let mut told = false;
    loop {
        {
            let mut r = running();
            let claimed = exporting().contains(&uid);
            let other = r.iter().any(|(u, x)| *u == uid && x.task != task && !x.waiting);
            if !claimed && !other {
                if let Some((_, x)) = r.iter_mut().find(|(u, x)| *u == uid && x.task == task) {
                    x.waiting = false;
                }
                return true;
            }
            if !told {
                note(if claimed { "Waiting for the export's Remove Background pass on this layer…" } else { "Waiting for the stopped run to end…" });
                told = true;
            }
        }
        if cancel() {
            return false;
        }
        std::thread::sleep(TURN_POLL);
    }
}

/// Job `.1`'s entry of instance `.0` stays in [`RUNNING`] while this lives,
/// so a job that panics leaves none behind (one left read as propagating for ever and kept every
/// later run of the instance, and an export's pre-stage, waiting for it).
struct Entry(Uid, u64);

impl Drop for Entry {
    fn drop(&mut self) {
        running().retain(|(u, x)| !(*u == self.0 && x.task == self.1));
    }
}

/// Instance `uid` has a run waiting for its turn and none sending passes
/// (an export's pre-stage makes its masks first).
pub fn waiting(uid: Uid) -> bool {
    let r = running();
    let mut runs = r.iter().filter(|(u, _)| *u == uid).peekable();
    runs.peek().is_some() && runs.all(|(_, x)| x.waiting)
}

/// An export's pre-stage claims instance `uid` while this lives.
struct ExportClaim(Uid);

impl Drop for ExportClaim {
    fn drop(&mut self) {
        let _r = running();
        let mut e = exporting();
        if let Some(i) = e.iter().position(|u| *u == self.0) {
            e.remove(i);
        }
    }
}

/// Claim `uid` for an export's pre-stage: wait for another pre-stage's claim of it
/// to go, stop the instance's editor job and wait for it to end (a job still waiting for its
/// turn waits on). `None`: `cancel` said so first.
fn claim_for_export(uid: Uid, cancel: &dyn Fn() -> bool) -> Option<ExportClaim> {
    let claim = loop {
        {
            let r = running();
            let mut e = exporting();
            if !e.contains(&uid) {
                e.push(uid);
                for (_, x) in r.iter().filter(|(u, x)| *u == uid && !x.waiting) {
                    x.for_export.store(true, Ordering::Relaxed);
                    x.stop.stop();
                }
                break ExportClaim(uid);
            }
        }
        if cancel() {
            return None;
        }
        std::thread::sleep(TURN_POLL);
    };
    while running().iter().any(|(u, x)| *u == uid && !x.waiting) {
        if cancel() {
            return None;
        }
        std::thread::sleep(TURN_POLL);
    }
    Some(claim)
}

/// Hollistic: how fast a run goes: the time each of its last frames was done.
#[derive(Default)]
pub struct Pace(std::collections::VecDeque<(std::time::Instant, usize)>);

impl Pace {
    /// The frames the pace is taken over (a clip's cost per frame changes little).
    const LAST: usize = 24;

    /// `done` frames are finished at `now`.
    pub fn note(&mut self, now: std::time::Instant, done: usize) {
        match self.0.back() {
            Some((_, d)) if *d == done => return,
            Some((_, d)) if *d > done => self.0.clear(),
            _ => {}
        }
        self.0.push_back((now, done));
        while self.0.len() > Self::LAST {
            self.0.pop_front();
        }
    }

    /// The seconds until `total` frames are done, from `now`; `None` before two frames were made
    /// here (the first note is what was there already; the model loads before the next).
    pub fn left(&self, now: std::time::Instant, total: usize) -> Option<f64> {
        // The first interval holds the models' loading: left out once there is another.
        let from = usize::from(self.0.len() > 2);
        let ((t0, d0), (t1, d1)) = (*self.0.get(from)?, *self.0.back()?);
        if self.0.len() < 3 || d1 <= d0 {
            return None;
        }
        let per = t1.saturating_duration_since(t0).as_secs_f64() / (d1 - d0) as f64;
        Some((per * total.saturating_sub(d1) as f64 - now.saturating_duration_since(t1).as_secs_f64().min(per)).max(0.0))
    }
}

/// `seconds` as a person says it: "less than a minute left", "about 12 min left", "about 1 h 20 min left".
pub fn time_left(seconds: f64) -> String {
    let m = (seconds / 60.0).round().max(0.0) as u64;
    match m {
        _ if seconds < 50.0 => "less than a minute left".into(),
        0..=59 => format!("about {} min left", m.max(1)),
        _ => {
            let m = m.div_ceil(5) * 5;
            if m.is_multiple_of(60) { format!("about {} h left", m / 60) } else { format!("about {} h {} min left", m / 60, m % 60) }
        }
    }
}

/// The running propagation of instance `uid`: the time left as [`time_left`] says it, once two
/// frames show how long one takes.
pub fn left(uid: Uid) -> Option<String> {
    let r = running();
    let (_, x) = r.iter().find(|(u, x)| *u == uid && !x.waiting)?;
    let s = x.pace.lock().unwrap_or_else(PoisonError::into_inner).left(std::time::Instant::now(), x.total.load(Ordering::Relaxed))?;
    Some(time_left(s))
}

/// The running propagation of instance `uid`: (masks finished, frames covered).
pub fn progress(uid: Uid) -> Option<(usize, usize)> {
    running().iter().find(|(u, _)| *u == uid).map(|(_, r)| (r.ready.load(Ordering::Relaxed), r.total.load(Ordering::Relaxed)))
}

// ---------------------------------------------------------------- refine jobs

/// The running `cutout.refineEdges` jobs: (instance, frames done, frames).
static REFINING: Mutex<Vec<(Uid, u64, u64)>> = Mutex::new(Vec::new());

/// A refine job of instance `uid` runs while this lives.
pub struct RefineRun(Uid);

impl Drop for RefineRun {
    fn drop(&mut self) {
        REFINING.lock().unwrap_or_else(PoisonError::into_inner).retain(|(u, _, _)| *u != self.0);
    }
}

/// Why the last refine job of an instance failed (cleared when the next one starts),
/// so the header says so instead of "Refining edges…" for ever.
static REFINE_FAILED: Mutex<Vec<(Uid, String)>> = Mutex::new(Vec::new());

/// The last refine job of `uid` failed with `why`.
pub fn refine_failed(uid: Uid, why: &str) {
    let mut f = REFINE_FAILED.lock().unwrap_or_else(PoisonError::into_inner);
    f.retain(|(u, _)| *u != uid);
    f.push((uid, why.to_string()));
    if f.len() > 256 {
        f.remove(0);
    }
}

/// Why `uid`'s last refine job failed (`None`: it didn't, or none ran since).
pub fn refine_failure(uid: Uid) -> Option<String> {
    REFINE_FAILED.lock().unwrap_or_else(PoisonError::into_inner).iter().find(|(u, _)| *u == uid).map(|(_, w)| w.clone())
}

/// Forget every kept refine failure (a project was opened: its uids are new).
pub fn forget_refine_failures() {
    REFINE_FAILED.lock().unwrap_or_else(PoisonError::into_inner).clear();
}

/// Note a refine job of `uid` over `total` frames.
pub fn refine_started(uid: Uid, total: u64) -> RefineRun {
    REFINE_FAILED.lock().unwrap_or_else(PoisonError::into_inner).retain(|(u, _)| *u != uid);
    let mut r = REFINING.lock().unwrap_or_else(PoisonError::into_inner);
    r.retain(|(u, _, _)| *u != uid);
    r.push((uid, 0, total));
    RefineRun(uid)
}

/// One more frame of `uid`'s refine job done.
pub fn refine_step(uid: Uid) {
    if let Some(e) = REFINING.lock().unwrap_or_else(PoisonError::into_inner).iter_mut().find(|(u, _, _)| *u == uid) {
        e.1 += 1;
    }
}

/// The running refine job of `uid`: (frames done, frames).
pub fn refine_progress(uid: Uid) -> Option<(u64, u64)> {
    REFINING.lock().unwrap_or_else(PoisonError::into_inner).iter().find(|(u, _, _)| *u == uid).map(|(_, d, t)| (*d, *t))
}

/// Stop the propagation of instance `uid` (if one runs); whether one did.
pub fn stop(uid: Uid) -> bool {
    // Every run of it (one still waiting for its turn too).
    running().iter().filter(|(u, _)| *u == uid).map(|(_, x)| x.stop.stop()).count() > 0
}

/// Stop every propagation on `layer` (`None`: all); how many.
pub fn stop_layer(layer: Option<(ItemId, LayerId)>) -> usize {
    let r = running();
    r.iter().filter(|(_, x)| layer.is_none_or(|l| x.layer == l)).map(|(_, x)| x.stop.stop()).count()
}

/// A history step (an edit, Undo, Redo, a History jump) from `before` to
/// `after` that took an instance's picks away, or the instance itself, stops its propagation,
/// whichever front end made it (the UI watcher only sees the UI's). An instance moved to another
/// comp or layer keeps its uid and its run. How many it stopped.
pub fn stop_unpicked(before: &Project, after: &Project) -> usize {
    let mut uids: Vec<Uid> = running().iter().map(|(u, _)| *u).collect();
    uids.dedup();
    uids.into_iter().filter(|u| picked(before, *u) && !picked(after, *u) && stop(*u)).count()
}

/// Whether `p` holds Remove Background `uid` with at least one pick.
fn picked(p: &Project, uid: Uid) -> bool {
    p.comps().any(|(_, c)| {
        c.layers
            .iter()
            .filter_map(|l| l.effects())
            .any(|fx| fx.groups().any(|g| g.uid == uid && g.match_id == ac::ID && !ac::data(&crate::roto::params_static(g)).anchors.is_empty()))
    })
}

/// Start (or restart) the propagation of instance `uid` on `lid` as a background task (`wait`:
/// run it before answering, and answer its frame count).
#[allow(clippy::too_many_arguments)]
pub fn start(s: &mut crate::Session, cid: ItemId, lid: LayerId, uid: Uid, name: &str, range: Option<[i64; 2]>, wait: bool) -> crate::Result<serde_json::Value> {
    start_with(s, cid, lid, uid, name, range, wait, false)
}

/// Hollistic: [`start`] for `cutout.fixFrame`: a run over `range` first, then (when it finished)
/// the rest of the clip's missing stretches, as their own run.
#[allow(clippy::too_many_arguments)]
pub fn start_then_rest(
    s: &mut crate::Session,
    cid: ItemId,
    lid: LayerId,
    uid: Uid,
    name: &str,
    range: Option<[i64; 2]>,
    wait: bool,
) -> crate::Result<serde_json::Value> {
    start_with(s, cid, lid, uid, name, range, wait, range.is_some())
}

/// Hollistic: the data (Data parameter text) each instance's last `cutout.fixFrame` started its
/// ranged run with: the viewer's automatic propagation (which restarts a run whenever the data
/// changes) leaves that data to the fix's run and the rest that follows it.
static FIXED: Mutex<Vec<(Uid, u64)>> = Mutex::new(Vec::new());

fn text_hash(t: &str) -> u64 {
    t.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3))
}

/// Hollistic: `cutout.fixFrame` started a run for instance `uid` with data `data`.
pub fn fixed(uid: Uid, data: &str) {
    let mut v = FIXED.lock().unwrap_or_else(PoisonError::into_inner);
    v.retain(|(u, _)| *u != uid);
    if v.len() > 1024 {
        v.clear();
    }
    v.push((uid, text_hash(data)));
}

/// Hollistic: whether instance `uid`'s data `data` is what its last `cutout.fixFrame` ran with.
pub fn is_fixed(uid: Uid, data: &str) -> bool {
    FIXED.lock().unwrap_or_else(PoisonError::into_inner).iter().any(|(u, h)| *u == uid && *h == text_hash(data))
}

#[allow(clippy::too_many_arguments)]
fn start_with(
    s: &mut crate::Session,
    cid: ItemId,
    lid: LayerId,
    uid: Uid,
    name: &str,
    range: Option<[i64; 2]>,
    wait: bool,
    then_rest: bool,
) -> crate::Result<serde_json::Value> {
    stop(uid);
    let t = s.time_of(cid);
    let inp = inputs(&s.project, s.footage.as_ref(), s.expr.as_deref(), cid, lid, uid, t, range).map_err(crate::EngineError::Other)?;
    let (project, footage, expr) = (s.project.clone(), s.footage.clone(), s.expr.clone());
    let (ready, total) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
    let (r2, t2) = (ready.clone(), total.clone());
    let pace = Arc::new(Mutex::new(Pace::default()));
    let p2 = pace.clone();
    let label = format!("Remove Background: {name}");
    // Listed before `spawn_task` returns (was: once its thread ran), so a stop
    // (`stop_layer`, an export's claim) right after `cutout.propagate` answers finds it.
    let (task, for_export, run_stop) = (RUNS.fetch_add(1, Ordering::Relaxed), Arc::new(AtomicBool::new(false)), RunStop::default());
    let me = Running {
        task,
        stop: run_stop.clone(),
        ready: ready.clone(),
        total: total.clone(),
        layer: (cid, lid),
        waiting: true,
        pace,
        for_export: for_export.clone(),
    };
    running().push((uid, me));
    let entry = Entry(uid, task); // Gone on a panic too (or if the task never starts)
    s.spawn_task(JOB_KIND, label.clone(), wait, move |ctl| {
        run_stop.link(ctl.stopper());
        // The run it stopped (or an export's pre-stage) ends first.
        if !wait_turn(uid, task, &|| ctl.cancelled(), &|m| ctl.message(m)) {
            return Err(crate::render_queue::CANCELLED.to_string());
        }
        let ai = crate::jobs::TaskAnalysis::new("Remove Background"); // a failed AI step stops no export
        let r = run(&project, footage.as_ref(), expr.as_deref(), cid, lid, t, &inp, PassClass::User, &ai, &|| ctl.cancelled(), &mut |done, all| {
            r2.store(done, Ordering::Relaxed);
            t2.store(all, Ordering::Relaxed);
            ctl.progress(done as u64, all as u64);
            let now = std::time::Instant::now();
            let left = {
                let mut p = p2.lock().unwrap_or_else(PoisonError::into_inner);
                p.note(now, done);
                p.left(now, all)
            };
            ctl.message(match left {
                Some(s) if done < all => format!("Tracking… {done} / {all} frames, {}", time_left(s)),
                _ => format!("Tracking… {done} / {all} frames"),
            });
        });
        drop(ai);
        drop(entry);
        // The row and the toast say why it stopped.
        if for_export.load(Ordering::Relaxed) && r.as_ref().is_err_and(|e| e == cutout_prop::CANCELLED) {
            let toast = format!("{label} {STOPPED_FOR_EXPORT}");
            ctl.post(Box::new(move |_s: &mut crate::Session| Ok(serde_json::json!({ "toast": toast }))));
        }
        let rep = r.map_err(|e| if e == cutout_prop::CANCELLED { crate::render_queue::CANCELLED.to_string() } else { e })?;
        let finished = rep.degraded.is_none() && rep.ready >= rep.total; // Hollistic: auto-freeze
        let reply = serde_json::json!({
            "frames": rep.ready,
            "total": rep.total,
            "passes": rep.passes,
            "skipped": rep.skipped,
            "fallback": rep.fallback,
            "stored": rep.stored,
            "degraded": rep.degraded,
        });
        Ok(Box::new(move |s: &mut crate::Session| {
            after_run(s, cid, lid, uid, then_rest, finished, wait); // Hollistic
            Ok(reply)
        }))
    })
    .map(|v| if wait { v } else { serde_json::json!({"job": v["job"], "started": true, "frames": ready.load(Ordering::Relaxed)}) })
}

/// Hollistic: after a run of instance `uid` ended well: a `cutout.fixFrame` run starts the rest of
/// the clip's missing stretches; a whole-clip run with every frame made freezes the matte by
/// itself ([`auto_freeze`]). Refusals are only logged (nothing the user asked for failed).
fn after_run(s: &mut crate::Session, cid: ItemId, lid: LayerId, uid: Uid, then_rest: bool, finished: bool, wait: bool) {
    let target = serde_json::json!({"comp": cid.0, "layer": lid.0, "effect": uid, "wait": wait});
    if then_rest {
        if let Err(e) = s.execute("cutout.propagate", target) {
            log::warn!("Remove Background: the rest of the clip: {e}");
        }
        return;
    }
    // Frozen already (by itself, with these prompts: an edit would have ended it): nothing to do.
    let frozen = s
        .project
        .comp(cid)
        .and_then(|c| c.layer(lid))
        .and_then(|l| l.props.find_group(uid))
        .is_some_and(|g| ac::frozen::is_frozen(&crate::roto::params_static(g)));
    if finished
        && !frozen
        && let Err(e) = auto_freeze(s, cid, lid, uid, wait)
    {
        log::info!("Remove Background: no automatic freeze: {e}");
    }
}

/// Hollistic: freeze instance `uid`'s finished matte by itself (`cutout.freeze {auto}`, which
/// checks [`auto_ready`]), so playback reads it instead of working it out again each frame.
pub fn auto_freeze(s: &mut crate::Session, cid: ItemId, lid: LayerId, uid: Uid, wait: bool) -> Result<(), String> {
    let r =
        s.execute("cutout.freeze", serde_json::json!({"comp": cid.0, "layer": lid.0, "effect": uid, "auto": true, "wait": wait})).map_err(|e| e.to_string())?;
    match r.get("skipped").and_then(serde_json::Value::as_str) {
        Some(why) => Err(why.to_string()),
        None => Ok(()),
    }
}

/// Hollistic: why instance `uid` can't freeze by itself now (`None`: it can): only in a session
/// with a cache folder (the app, the command line), not over a Freeze the user made, and only
/// when every frame of its span has its masks. An edit of the prompts ends it (`cutout.rs`).
pub fn auto_ready(s: &crate::Session, cid: ItemId, lid: LayerId, uid: Uid) -> Option<String> {
    if crate::cache_budget::cache_root(s).is_none() {
        return Some("no cache folder".into());
    }
    let Some(g) = s.project.comp(cid).and_then(|c| c.layer(lid)).and_then(|l| l.props.find_group(uid)) else { return Some("the effect is gone".into()) };
    if !g.enabled || ac::frozen::frozen(&crate::roto::params_static(g)).is_some_and(|f| !f.auto) {
        return Some("off, or frozen by hand".into());
    }
    let st = match span_state(&s.project, s.footage.as_ref(), s.expr.as_deref(), cid, lid, uid, s.time_of(cid)) {
        Ok(st) => st,
        Err(e) => return Some(e),
    };
    let ([lo, _], [a, b]) = (st.frames, st.span.unwrap_or([i64::MIN, i64::MAX]));
    let inside: Vec<bool> = st.ready.iter().zip(lo..).filter(|(_, f)| (a..=b).contains(f)).map(|(r, _)| *r).collect();
    if inside.is_empty() || inside.iter().any(|r| !r) {
        return Some("some frames have no mask yet".into());
    }
    None
}

// ---------------------------------------------------------------- the export's pre-stage

/// Whether `layer`'s effect group `g` is an enabled Remove Background with prompts.
fn prompted(g: &effectcraft_project::PropGroup) -> bool {
    g.enabled && g.match_id == ac::ID && !ac::data(&crate::roto::params_static(g)).anchors.is_empty()
}

/// Before an export's first frame (ruling 5): every Remove Background in `comps` (and
/// the comps they nest) gets the masks it is missing, with "Following the cutout on <layer>"
/// as the progress note. A failure (model missing, worker error, a failed AI step under the
/// layer) stops the render naming the layer; a stop returns
/// `effectcraft_render::flow_drawings::CANCELLED`. The masks propagated.
pub fn prepare(
    project: &Project,
    footage: &dyn FootageSource,
    expr: Option<&dyn ExprHost>,
    comps: &[ItemId],
    note: &mut dyn FnMut(&str),
    cancel: &dyn Fn() -> bool,
) -> Result<usize, String> {
    prepare_within(project, footage, expr, comps, None, note, cancel)
}

/// [`prepare`] for a render of `comps` between comp times `within` (`None`:
/// all of them): a layer of those comps outside the range (and the comps it nests) needs no masks,
/// and only the frames the range shows are propagated: a frozen cutout lengthened by a few frames
/// costs those frames, not the whole clip, and nothing when the render doesn't reach them.
pub fn prepare_within(
    project: &Project,
    footage: &dyn FootageSource,
    expr: Option<&dyn ExprHost>,
    comps: &[ItemId],
    within: Option<(Tick, Tick)>,
    note: &mut dyn FnMut(&str),
    cancel: &dyn Fn() -> bool,
) -> Result<usize, String> {
    let mut seen = std::collections::BTreeSet::new();
    // The top comps render `within`; the comps they nest, all of their frames (as before).
    let mut stack: Vec<(ItemId, Option<(Tick, Tick)>)> = comps.iter().map(|c| (*c, within)).collect();
    let mut stored = 0;
    while let Some((cid, within)) = stack.pop() {
        if !seen.insert(cid) || seen.len() > 10_000 {
            continue;
        }
        let Some(comp) = project.comp(cid) else { continue };
        for layer in &comp.layers {
            if within.is_some_and(|(a, b)| !(layer.in_point < b && a < layer.out_point)) {
                continue;
            }
            if let LayerSource::Comp { item } = layer.source {
                stack.push((item, None));
            }
            if !layer.switches.effects {
                continue;
            }
            let Some(fx) = layer.effects() else { continue };
            for g in fx.groups().filter(|g| matches!(&g.kind, GroupKind::Effect { .. }) && prompted(g)) {
                if cancel() {
                    return Err(effectcraft_render::flow_drawings::CANCELLED.to_string());
                }
                let named = |e: String| format!("Remove Background on “{}”: {e}", layer.name);
                let params = crate::roto::params_static(g);
                // With a range or a Freeze, only the source frames the render
                // shows that have no frozen matte are cut (none, nothing to do).
                let range = if within.is_some() || ac::frozen::is_frozen(&params) {
                    let shown = shown_in(project, footage, expr, cid, layer.id, &params, within);
                    let needed = ac::frozen::missing(&params, &shown).unwrap_or(shown);
                    if needed.is_empty() && (within.is_some() || ac::frozen::intact(&params)) {
                        continue;
                    }
                    needed.iter().min().zip(needed.iter().max()).map(|(a, b)| [*a, *b])
                } else {
                    None
                };
                let inp = match inputs(project, footage, expr, cid, layer.id, g.uid, layer.in_point.max(Tick::ZERO), range) {
                    Ok(inp) => inp,
                    Err(_) if ac::frozen::intact(&params) => continue, // its frames can't be told: as before
                    Err(e) => return Err(named(e)),
                };
                let (total, ready) = cutout_prop::counts(&inp.data, inp.span, inp.stamp, inp.model, cutout_prop::memory(inp.model));
                if ready == total {
                    continue;
                }
                // And how many frames (the CLI prints the note).
                let frames = inp.span[1].saturating_sub(inp.span[0]).saturating_add(1);
                note(&format!("Following the cutout on {} ({frames} frame{})", layer.name, if frames == 1 { "" } else { "s" }));
                // The editor's Propagate of this instance stops and ends first.
                let Some(_claim) = claim_for_export(g.uid, cancel) else {
                    return Err(effectcraft_render::flow_drawings::CANCELLED.to_string());
                };
                let ai = effectcraft_render::ai::Analysis::new(format!("Remove Background on “{}”", layer.name));
                let rep = run(project, footage, expr, cid, layer.id, layer.in_point.max(Tick::ZERO), &inp, PassClass::Export, &ai, cancel, &mut |_, _| {});
                let rep = match rep {
                    Err(e) if e == cutout_prop::CANCELLED || cancel() => return Err(effectcraft_render::flow_drawings::CANCELLED.to_string()),
                    r => r.map_err(named)?,
                };
                if let Some(w) = rep.degraded {
                    return Err(named(format!("{w}; its masks weren't made")));
                }
                if rep.ready < rep.total {
                    return Err(named(format!("{} of {} frames have no mask", rep.total - rep.ready, rep.total)));
                }
                stored += rep.stored;
            }
        }
    }
    Ok(stored)
}

/// The source frames layer `lid` of comp `cid` shows at the comp times in
/// `within` (`None`: every frame between its in and out points), inside its Remove Background's own
/// span (`params`), in comp order.
pub fn shown_in(
    project: &Project,
    footage: &dyn FootageSource,
    expr: Option<&dyn ExprHost>,
    cid: ItemId,
    lid: LayerId,
    params: &effectcraft_effects::Params,
    within: Option<(Tick, Tick)>,
) -> Vec<i64> {
    let span = ac::data(params).span;
    let in_span = |f: &i64| span.is_none_or(|[a, b]| *f >= a && *f <= b);
    shown_frames(project, footage, expr, cid, lid)
        .into_iter()
        .filter(|(t, _)| within.is_none_or(|(a, b)| *t >= a && *t < b))
        .filter_map(|(_, f)| f)
        .filter(in_span)
        .collect()
}

// ---------------------------------------------------------------- the span bar

/// The comp frames between layer `lid`'s in and out points and the source frame
/// each shows (`None`: none there), in comp order (at most [`SPAN_SAMPLES`]).
pub fn shown_frames(project: &Project, footage: &dyn FootageSource, expr: Option<&dyn ExprHost>, cid: ItemId, lid: LayerId) -> Vec<(Tick, Option<i64>)> {
    let Some(comp) = project.comp(cid) else { return vec![] };
    let Some(layer) = comp.layer(lid) else { return vec![] };
    let mut r = Renderer::new(project, footage, RenderOpts::default());
    r.expr = expr;
    let step = comp.frame_rate.frame_duration();
    let (from, to) = (layer.in_point.max(Tick::ZERO), layer.out_point.min(comp.duration));
    let mut out = vec![];
    let mut at = from;
    for _ in 0..SPAN_SAMPLES {
        if at >= to {
            break;
        }
        let ctx = EvalCtx { expr, ..EvalCtx::new(project, cid, comp, at) };
        out.push((at, LayerDepthHost::new(&r, ctx, layer).index_now()));
        at += step;
    }
    out
}

/// What the span bar draws for one Remove Background instance.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SpanState {
    /// The source frames the layer shows (inclusive).
    pub frames: [i64; 2],
    /// The data's span (`None`: every frame).
    pub span: Option<[i64; 2]>,
    /// Anchor frames (every visible object's).
    pub anchors: Vec<i64>,
    /// Per source frame of `frames`: every visible object prompted there has its mask.
    pub ready: Vec<bool>,
    /// Problem frames (any object), in order.
    pub problems: Vec<i64>,
}

/// The [`SpanState`] of instance `uid` on layer `lid` (comp time `t` for the probe).
#[allow(clippy::too_many_arguments)]
pub fn span_state(
    project: &Project,
    footage: &dyn FootageSource,
    expr: Option<&dyn ExprHost>,
    cid: ItemId,
    lid: LayerId,
    uid: Uid,
    t: Tick,
) -> Result<SpanState, String> {
    let inp = inputs(project, footage, expr, cid, lid, uid, t, None)?;
    let d = &inp.data;
    let [lo, hi] = inp.span;
    let n = usize::try_from(hi.saturating_sub(lo).saturating_add(1)).unwrap_or(0).min(SPAN_SAMPLES);
    let ready = (0..n as i64)
        .map(|k| {
            let f = lo + k;
            let reqs = ac::requests(d, inp.stamp, f, inp.model);
            !reqs.is_empty() && reqs.iter().all(effectcraft_render::cutout_store::mask_known) // No file read
        })
        .collect();
    let mut anchors: Vec<i64> = d.anchors.iter().filter(|a| !a.is_empty() && d.object(a.object).is_some_and(|o| o.visible)).map(|a| a.frame).collect();
    anchors.sort_unstable();
    anchors.dedup();
    let mut problems: Vec<i64> = cutout_prop::problems(d, inp.span, inp.stamp, inp.model).into_iter().map(|(_, p)| p.frame).collect();
    problems.dedup();
    Ok(SpanState { frames: inp.span, span: d.span, anchors, ready, problems })
}

// ---------------------------------------------------------------- frozen folders

/// Point every frozen Remove Background at its sidecar folder next to the project file
/// `path`: a project folder that moved keeps its frozen frames (the stored folder is absolute, the
/// relative one is what still holds). Run when a project opens; no undo step.
pub fn resolve_frozen_folders(p: &mut Project, path: Option<&str>) {
    let Some(dir) = path.and_then(|p| std::path::Path::new(p).parent()) else { return };
    for it in p.items.values_mut() {
        let effectcraft_project::ItemKind::Comp(c) = &mut it.kind else { continue };
        let has =
            |c: &effectcraft_project::Comp| c.layers.iter().any(|l| l.effects().is_some_and(|fx| fx.groups().any(|g| g.get(ac::frozen::FROZEN).is_some())));
        if !has(c) {
            continue;
        }
        for l in &mut Arc::make_mut(c).layers {
            let Some(fx) = l.props.sub_mut("effects") else { continue };
            for n in &mut fx.children {
                let effectcraft_project::Node::Group(g) = n else { continue };
                let Some(pr) = g.get_mut(ac::frozen::FROZEN) else { continue };
                let effectcraft_keyframe::Value::Str(s) = &pr.value else { continue };
                let Some(mut f) = ac::frozen::Frozen::from_json(s) else { continue };
                if let Some(now) = f.moved(dir) {
                    f.folder = now;
                    pr.value = effectcraft_keyframe::Value::Str(f.to_json());
                }
            }
        }
    }
}

#[cfg(test)]
mod pace_tests {
    #![allow(clippy::unwrap_used)]
    use super::*;
    use std::time::{Duration, Instant};

    #[test]
    fn the_time_left_leaves_out_the_models_loading() {
        let t = Instant::now();
        let at = |s: f64| t + Duration::from_secs_f64(s);
        let mut p = Pace::default();
        p.note(at(0.0), 0);
        assert_eq!(p.left(at(20.0), 100), None, "nothing made yet");
        p.note(at(30.0), 1); // 26 s of loading
        assert_eq!(p.left(at(30.0), 100), None);
        p.note(at(34.0), 2);
        assert!((p.left(at(34.0), 100).unwrap() - 98.0 * 4.0).abs() < 1e-6);
        // It counts down between frames, and never below what the next one still needs.
        assert!((p.left(at(36.0), 100).unwrap() - (98.0 * 4.0 - 2.0)).abs() < 1e-6);
        (3..80).for_each(|i| p.note(at(34.0 + f64::from(i - 2) * 2.0), i as usize));
        assert!((p.left(at(34.0 + 77.0 * 2.0), 100).unwrap() - 21.0 * 2.0).abs() < 1e-6, "the pace of the last frames");
        p.note(at(500.0), 0);
        assert_eq!(p.left(at(500.0), 100), None, "a new run");
    }

    #[test]
    fn the_time_left_reads_as_a_person_says_it() {
        for (s, t) in [
            (20.0, "less than a minute left"),
            (70.0, "about 1 min left"),
            (720.0, "about 12 min left"),
            (3600.0, "about 1 h left"),
            (4700.0, "about 1 h 20 min left"),
        ] {
            assert_eq!(time_left(s), t);
        }
    }
}

//! A picture the UI drew while an AI step failed (the worker timed out, a model
//! was missing) is drawn again once the AI may work, instead of staying until the next edit.
//! The panels key their textures by the session's revision, which a recovering worker may not
//! move, so a texture whose render counted a failed AI step (`counted`) is stale after its wait
//! while it is shown (`due`) and asks egui to come back then (`watch`): none for a texture that
//! rendered fine. the wait doubles on each retry that fails again (3 s,
//! 6 s, 12 s … at most [`RETRY_MAX`]): many Look tiles, or a step that fails the same way each
//! time (the worker out of memory), don't keep the renderer and the worker busy while the AI
//! stays down.
//!
//! The Layer panel and the viewer's extra views render through [`picture`]: with an
//! AI backend installed off the UI thread (first render and retry alike), so a worker that doesn't
//! answer never freezes the editor; a picture that renders within [`BUDGET`] lands in its frame.

use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use effectcraft_engine::Session;
use effectcraft_engine::effects::Buf;
use effectcraft_engine::project::{Comp, ItemId, Layer, Project};
use effectcraft_engine::render::ai::{Ticket, with_ticket};
use effectcraft_engine::render::{EvalCtx, Image, RenderOpts, Renderer};
use effectcraft_engine::time::Tick;

/// How long a picture drawn with a failed AI step stays before it is drawn again (the first time).
pub const RETRY: Duration = Duration::from_secs(3);

/// The longest wait between retries of a picture whose AI step keeps failing.
pub const RETRY_MAX: Duration = Duration::from_secs(30);

/// A picture drawn with a failed AI step: when, and how long it stays before it is drawn again.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Failed {
    pub at: Instant,
    pub wait: Duration,
}

/// The wait after a failed render that was itself the retry of `retrying` (`None`: a first render).
pub fn next_wait(retrying: Option<Failed>) -> Duration {
    retrying.map_or(RETRY, |f| f.wait.saturating_mul(2).clamp(RETRY, RETRY_MAX))
}

/// Run `render` as a one-off final render under its own [`Ticket::local`] (a failed AI step keeps
/// no layer in the caches and stops no export), and say when an AI step failed in it.
/// `retrying`: the failed picture this render draws again (its wait doubles when it fails again).
pub fn counted<R>(retrying: Option<Failed>, render: impl FnOnce() -> R) -> (R, Option<Failed>) {
    let ticket = Ticket::local();
    let out = with_ticket(ticket.clone(), render);
    (out, (ticket.failures() > 0).then(|| Failed { at: Instant::now(), wait: next_wait(retrying) }))
}

/// Whether a picture drawn when `failed` is due to be drawn again.
pub fn due(failed: Option<Failed>) -> bool {
    failed.is_some_and(|f| f.at.elapsed() >= f.wait)
}

/// Make egui draw the panel again when a picture drawn at `failed` is due. not
/// while the window is minimized (restoring it draws the panels again).
pub fn watch(ctx: &egui::Context, failed: Option<Failed>) {
    if let Some(f) = failed
        && ctx.input(|i| i.viewport().minimized) != Some(true)
    {
        ctx.request_repaint_after(f.wait.saturating_sub(f.at.elapsed()).max(Duration::from_millis(50)));
    }
}

// ---------------------------------------------------------------- renders off the UI thread

/// How long a frame waits for a picture rendered off the UI thread before it draws
/// the last picture (or a placeholder) instead: a picture that renders faster lands in the frame
/// that asked for it, with no flash.
pub const BUDGET: Duration = Duration::from_millis(50);

/// An AI backend is installed (the footage processor, the interpolator,
/// the matter or the restorer; the app installs them together): only then can a render
/// wait on the ML worker.
pub fn ai_installed() -> bool {
    use effectcraft_engine::effects::{ai_filters, ai_matte};
    use effectcraft_engine::render::ai;
    ai::processor().is_some() || ai::interpolator().is_some() || ai_matte::matter().is_some() || ai_filters::restorer().is_some()
}

/// What a panel draws for a picture ([`picture`]).
pub enum Picture<K, R> {
    /// The picture it has of the key (it rendered fine, or failed and isn't due yet).
    Kept,
    /// A render landed: the key it was made for (an older key's when the panel moved on while it
    /// ran: it shows until the newer one lands), and when its AI step failed. The panel keeps it.
    New(K, R, Option<Failed>),
    /// The key's render runs: the panel draws its last picture (or a placeholder).
    Pending,
}

/// A render's result once its thread is done.
type Done<R> = Option<(R, Option<Failed>)>;

/// A render running off the UI thread for a panel: its key, and where its result lands.
/// With its order among the panel's renders (`seq`), what it shows (`scope`: the
/// layer, the comp) and when it started.
struct Job<K, R> {
    key: K,
    done: Arc<(Mutex<Done<R>>, Condvar)>,
    seq: u64,
    scope: u64,
    started: Instant,
}

impl<K: Clone, R> Clone for Job<K, R> {
    fn clone(&self) -> Self {
        Job { key: self.key.clone(), done: self.done.clone(), seq: self.seq, scope: self.scope, started: self.started }
    }
}

/// How long a panel's running render holds back a newer key's of the same scope:
/// after that (a render waiting on a wedged worker), or at once for another layer or comp, the
/// newer key's render starts beside it ([`RUNNING`] at most).
pub const OVERTAKE: Duration = Duration::from_secs(1);

/// The most renders running at once for one panel: a key asked while they run waits
/// for one of them to end (a scrub can't pile up threads).
const RUNNING: usize = 2;

/// A panel's running renders, and the order of the last picture it was handed (a
/// render that lands after a newer one did is dropped).
struct Jobs<K, R> {
    running: Vec<Job<K, R>>,
    shown: u64,
    next: u64,
}

impl<K, R> Default for Jobs<K, R> {
    fn default() -> Self {
        Jobs { running: vec![], shown: 0, next: 0 }
    }
}

impl<K: Clone, R> Clone for Jobs<K, R> {
    fn clone(&self) -> Self {
        Jobs { running: self.running.clone(), shown: self.shown, next: self.next }
    }
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The picture of `key` for the panel `id` (the Layer panel, a viewer extra view).
/// `kept`: the panel's own picture is of `key` (`Some`, with when its AI step failed). It is kept
/// unless that failure is due; otherwise `job` makes the render (called once, when it
/// starts), which runs under its own [`Ticket::local`] ([`counted`]). With an AI backend installed
/// it runs off the UI thread: an AI step can wait minutes there (a worker that doesn't answer: its
/// timeout; both slots busy behind other AI work: the slot wait), on the first render as on a
/// retry. The frame waits [`BUDGET`] for it, then it lands in a later frame (its thread asks for a
/// repaint). Asks egui back when a failed picture is due ([`watch`]).
///
/// `scope`: what the key shows (the layer, the comp). A newer key's render waits
/// for the panel's running one while that is younger than [`OVERTAKE`] and of the same scope (a
/// scrub doesn't start a render per frame); after that, or for another scope, it starts beside it
/// (at most [`RUNNING`] at once: a render stuck on the worker until its timeout no longer holds
/// back the panel's newer picture, nor one without an AI step). A render that lands after a newer
/// one did is dropped.
pub fn picture<K, R, J>(ctx: &egui::Context, id: egui::Id, key: &K, scope: u64, kept: Option<Option<Failed>>, job: impl FnOnce() -> J) -> Picture<K, R>
where
    K: Clone + PartialEq + Send + Sync + 'static,
    R: Send + 'static,
    J: FnOnce() -> R + Send + 'static,
{
    picture_within(ctx, id, key, scope, kept, ai_installed().then_some((BUDGET, &RENDERERS)), job)
}

/// [`picture`] for something small beside the main picture (a histogram):
/// it always renders off the UI thread and the frame never waits for it.
pub fn background_picture<K, R, J>(
    ctx: &egui::Context,
    id: egui::Id,
    key: &K,
    scope: u64,
    kept: Option<Option<Failed>>,
    job: impl FnOnce() -> J,
) -> Picture<K, R>
where
    K: Clone + PartialEq + Send + Sync + 'static,
    R: Send + 'static,
    J: FnOnce() -> R + Send + 'static,
{
    picture_within(ctx, id, key, scope, kept, Some((Duration::ZERO, &RENDERERS)), job)
}

/// The `ui-render` threads [`picture`] renders on. They are kept for the
/// session and reused: a thread of its own per render started each picture with a cold expression
/// runtime (boa's, one per thread: ~10 ms) and left it behind when the thread ended (it is never
/// dropped, ~140 KB a thread), so scrubbing a 4-view layout with expressions leaked megabytes a
/// second. A new thread starts only when every thread is busy (a render waiting on a wedged worker
/// holds one), so there are at most as many as panels rendering at once. A thread whose render
/// had a failed AI step ends after it: a per-thread memo (`ai_fx_host::comp_full`'s, keyed by the
/// project, which a retry shares) would hand the retry the picture made without its AI step.
static RENDERERS: Pool = Pool::new();

/// A job for a [`Pool`] thread: `true` when the thread should end after it.
type PoolJob = Box<dyn FnOnce() -> bool + Send>;

/// Threads that run jobs one after another, until a job says to end
/// ([`RENDERERS`]).
struct Pool {
    state: Mutex<PoolState>,
    ready: Condvar,
}

struct PoolState {
    jobs: std::collections::VecDeque<PoolJob>,
    /// Threads waiting for a job.
    idle: usize,
    threads: usize,
}

impl Pool {
    const fn new() -> Pool {
        Pool { state: Mutex::new(PoolState { jobs: std::collections::VecDeque::new(), idle: 0, threads: 0 }), ready: Condvar::new() }
    }

    /// Run `job` on an idle thread, or a new one when none is idle. `Err` only when there is no
    /// thread at all and none could be started.
    fn run(&'static self, job: PoolJob) -> std::io::Result<()> {
        let mut st = lock(&self.state);
        st.jobs.push_back(job);
        if st.jobs.len() > st.idle {
            match std::thread::Builder::new().name("ui-render".into()).spawn(move || self.serve()) {
                Ok(_) => st.threads += 1,
                // The job waits for a busy thread, unless there is none.
                Err(e) if st.threads == 0 => {
                    st.jobs.pop_back();
                    return Err(e);
                }
                Err(e) => log::warn!("UI render: no new thread ({e}); the render waits for a busy one"),
            }
        }
        drop(st);
        self.ready.notify_one();
        Ok(())
    }

    fn serve(&self) {
        loop {
            let job = {
                let mut st = lock(&self.state);
                loop {
                    if let Some(j) = st.jobs.pop_front() {
                        break j;
                    }
                    st.idle += 1;
                    st = self.ready.wait(st).unwrap_or_else(PoisonError::into_inner);
                    st.idle = st.idle.saturating_sub(1);
                }
            };
            if job() {
                let mut st = lock(&self.state);
                st.threads = st.threads.saturating_sub(1);
                return;
            }
        }
    }
}

/// [`picture`] with the frame's wait for an off-thread render and the threads it runs on (`None`:
/// the render runs here, as with no AI backend installed, where nothing can wait on the worker).
fn picture_within<K, R, J>(
    ctx: &egui::Context,
    id: egui::Id,
    key: &K,
    scope: u64,
    kept: Option<Option<Failed>>,
    budget: Option<(Duration, &'static Pool)>,
    job: impl FnOnce() -> J,
) -> Picture<K, R>
where
    K: Clone + PartialEq + Send + Sync + 'static,
    R: Send + 'static,
    J: FnOnce() -> R + Send + 'static,
{
    let jid = id.with("ai-job");
    let fresh = kept.filter(|f| !due(*f));
    // The panel's renders (up to [`RUNNING`]) that landed: the key's own is handed
    // over; else the newest one newer than the panel's last picture, an older key's only while the
    // panel has no picture of the key and only of the same scope (never another layer's or comp's).
    // The others are dropped.
    let mut jobs: Jobs<K, R> = ctx.data(|d| d.get_temp(jid)).unwrap_or_default();
    let mut landed: Option<(Job<K, R>, R, Option<Failed>)> = None;
    let shown = jobs.shown;
    jobs.running.retain(|j| {
        let Some((r, failed)) = lock(&j.done.0).take() else { return true };
        let rank = |j: &Job<K, R>| (j.key == *key, j.seq);
        let wanted = j.key == *key || (j.seq > shown && kept.is_none() && j.scope == scope);
        if wanted && landed.as_ref().is_none_or(|(l, ..)| rank(l) < rank(j)) {
            landed = Some((j.clone(), r, failed));
        }
        false
    });
    let store = |jobs: &Jobs<K, R>| ctx.data_mut(|d| d.insert_temp(jid, jobs.clone()));
    if let Some((j, r, failed)) = landed {
        jobs.shown = jobs.shown.max(j.seq);
        if j.key != *key && !jobs.running.iter().any(|o| o.key == *key) {
            ctx.request_repaint(); // the key's render starts in the next frame
        }
        store(&jobs);
        watch(ctx, failed);
        return Picture::New(j.key, r, failed);
    }
    if let Some(f) = fresh {
        store(&jobs);
        watch(ctx, f);
        return Picture::Kept;
    }
    // The key's render runs: the panel's last picture meanwhile.
    if jobs.running.iter().any(|j| j.key == *key) {
        store(&jobs);
        return Picture::Pending;
    }
    // Room for the key's render: none running, or a render of another scope or one
    // older than [`OVERTAKE`] (else egui comes back when it is), and fewer than [`RUNNING`].
    let hold = jobs.running.iter().filter(|j| j.scope == scope).map(|j| OVERTAKE.saturating_sub(j.started.elapsed())).max();
    if jobs.running.len() >= RUNNING || hold.is_some_and(|h| !h.is_zero()) {
        if let Some(h) = hold.filter(|h| !h.is_zero() && jobs.running.len() < RUNNING) {
            ctx.request_repaint_after(h);
        }
        store(&jobs);
        return Picture::Pending;
    }
    jobs.next += 1;
    let seq = jobs.next;
    let retrying = kept.flatten();
    let Some((budget, pool)) = budget else {
        let (r, failed) = counted(retrying, job());
        jobs.shown = seq;
        store(&jobs);
        watch(ctx, failed);
        return Picture::New(key.clone(), r, failed);
    };
    let (done, started): (Arc<(Mutex<Done<R>>, Condvar)>, _) = (Arc::default(), Instant::now());
    let (slot, c, render) = (done.clone(), ctx.clone(), job());
    let spawned = pool.run(Box::new(move || {
        let out = counted(retrying, render);
        let retire = out.1.is_some();
        *lock(&slot.0) = Some(out);
        slot.1.notify_all();
        c.request_repaint();
        retire
    }));
    if let Err(e) = spawned {
        log::warn!("UI render: no thread ({e})");
        store(&jobs);
        return Picture::Pending;
    }
    let landed = {
        let g = lock(&done.0);
        let (mut g, _) = done.1.wait_timeout_while(g, budget, |d| d.is_none()).unwrap_or_else(PoisonError::into_inner);
        g.take()
    };
    match landed {
        Some((r, failed)) => {
            jobs.shown = seq;
            store(&jobs);
            watch(ctx, failed);
            Picture::New(key.clone(), r, failed)
        }
        None => {
            jobs.running.push(Job { key: key.clone(), done, seq, scope, started });
            store(&jobs);
            Picture::Pending
        }
    }
}

/// The texture of a viewer extra view (a 2 / 4-view pane, the locked viewer) of
/// `key` through [`picture`], kept under `id` as `(key, texture)` with when its AI step failed
/// under `id.with("failed")`; `make` turns a render into its texture. While the key's render
/// runs the last picture stays (none yet: a transparent one, over the comp's background).
/// `scope`: the comp the view shows; the last picture stays only while it is of
/// that comp (kept under `id.with("scope")`).
pub fn view_texture<J>(
    ctx: &egui::Context,
    id: egui::Id,
    key: u64,
    scope: u64,
    job: impl FnOnce() -> J,
    make: impl FnOnce(Image) -> egui::TextureHandle,
) -> egui::TextureHandle
where
    J: FnOnce() -> Image + Send + 'static,
{
    let cached: Option<(u64, egui::TextureHandle)> = ctx.data(|d| d.get_temp(id));
    let failed: Option<Failed> = ctx.data(|d| d.get_temp(id.with("failed"))).flatten();
    let kept = cached.as_ref().filter(|(k, _)| *k == key).map(|_| failed);
    match picture(ctx, id, &key, scope, kept, job) {
        Picture::New(k, img, failed) => {
            let tex = make(img);
            ctx.data_mut(|d| {
                d.insert_temp(id, (k, tex.clone()));
                d.insert_temp(id.with("failed"), failed);
                d.insert_temp(id.with("scope"), scope);
            });
            tex
        }
        Picture::Kept | Picture::Pending => {
            let same = ctx.data(|d| d.get_temp::<u64>(id.with("scope"))) == Some(scope);
            cached.filter(|_| same).map_or_else(|| blank(ctx), |(_, t)| t)
        }
    }
}

/// A transparent texture: a pane's picture before its first render lands.
fn blank(ctx: &egui::Context) -> egui::TextureHandle {
    let id = egui::Id::unique("ui-render-blank");
    if let Some(t) = ctx.data(|d| d.get_temp::<egui::TextureHandle>(id)) {
        return t;
    }
    let t = ctx.load_texture("ui-render-blank", egui::ColorImage::new([1, 1], vec![egui::Color32::TRANSPARENT]), egui::TextureOptions::LINEAR);
    ctx.data_mut(|d| d.insert_temp(id, t.clone()));
    t
}

/// `Session::render` as a job that owns what it reads (the same options; it runs off the UI
/// thread under [`picture`]'s ticket).
pub fn comp_job(s: &Session, comp: ItemId, t: Tick, opts: RenderOpts) -> impl FnOnce() -> Image + Send + 'static {
    project_job(s, s.project.clone(), comp, t, opts)
}

/// [`comp_job`] of `project`, a changed copy of the session's.
pub fn project_job(s: &Session, project: Arc<Project>, comp: ItemId, t: Tick, opts: RenderOpts) -> impl FnOnce() -> Image + Send + 'static {
    let opts = RenderOpts { nested_switches: s.prefs.general.switches_affect_nested_comps, draft_shadows: s.prefs.three_d.realtime_shadows, ..opts };
    let (footage, expr, cache, accel) = (s.footage.clone(), s.expr.clone(), s.layer_cache.clone(), s.accel.clone());
    move || {
        let mut r = Renderer::new(&project, footage.as_ref(), opts);
        r.expr = expr.as_deref();
        r.cache = Some(&cache);
        r.accel = accel.as_deref();
        r.comp_frame(comp, t)
    }
}

/// The Layer panel's render (`layer_input` of `layer` at `view`) as a job that owns what it reads.
pub fn layer_job(
    s: &Session,
    cid: ItemId,
    comp: Arc<Comp>,
    layer: Layer,
    time: Tick,
    view: usize,
    scale: f64,
) -> impl FnOnce() -> Option<Arc<Buf>> + Send + 'static {
    let (project, footage, expr, cache) = (s.project.clone(), s.footage.clone(), s.expr.clone(), s.layer_cache.clone());
    move || {
        let ectx = EvalCtx {
            project: &project,
            comp_id: cid,
            comp: &comp,
            time,
            expr: expr.as_deref(),
            footage: None,
            property_overrides: &[],
            media_overrides: &[],
            reads: None,
        };
        let mut r = Renderer::new(&project, footage.as_ref(), RenderOpts { scale, ..Default::default() });
        r.expr = expr.as_deref();
        r.cache = Some(&cache);
        r.layer_input(&ectx, &layer, view)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_failed_picture_is_due_and_only_after_the_retry_time() {
        assert!(!due(None), "a picture that rendered fine is never redrawn");
        assert!(!due(Some(Failed { at: Instant::now(), wait: RETRY })), "just failed: not yet");
        if let Some(t) = Instant::now().checked_sub(RETRY + Duration::from_millis(1)) {
            assert!(due(Some(Failed { at: t, wait: RETRY })), "failed 3 s ago: due");
            assert!(!due(Some(Failed { at: t, wait: RETRY * 2 })), "a longer wait: not yet");
        }
    }

    #[test]
    fn a_render_without_a_failed_ai_step_counts_nothing() {
        let (v, failed) = counted(None, || 5);
        assert_eq!(v, 5);
        assert!(failed.is_none());
    }

    /// A retry that fails again waits twice as long, up to the cap.
    #[test]
    fn the_wait_doubles_on_each_failed_retry_up_to_the_cap() {
        let at = Instant::now();
        let mut waits = vec![];
        let mut f = None;
        for _ in 0..7 {
            let w = next_wait(f);
            waits.push(w.as_secs());
            f = Some(Failed { at, wait: w });
        }
        assert_eq!(waits, [3, 6, 12, 24, 30, 30, 30]);
    }

    /// The first render of a panel's picture off the UI thread: one that lands
    /// within the frame's wait is drawn in that frame (no flash); a slow one leaves the panel
    /// pending, one render at a time (a newer key waits for it), and lands in a later frame, the
    /// older key's first (it shows until the newer one lands).
    #[test]
    fn an_off_thread_render_lands_in_its_frame_or_a_later_one() {
        use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
        let ctx = egui::Context::default();
        let id = egui::Id::unique("t3382");
        let (wait, long) = (Some((Duration::from_millis(10), &RENDERERS)), Some((Duration::from_secs(10), &RENDERERS)));
        assert!(matches!(picture_within::<u64, u32, _>(&ctx, id, &1, 0, None, long, || || 7), Picture::New(1, 7, None)), "fast: at once");
        let starts = AtomicUsize::new(0);
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        let slow = |n: u32| {
            starts.fetch_add(1, SeqCst);
            let g = gate.clone();
            move || {
                let (m, c) = &*g;
                let _open = c.wait_while(lock(m), |open| !*open);
                n
            }
        };
        assert!(matches!(picture_within(&ctx, id, &2u64, 0, None, wait, || slow(2)), Picture::Pending), "slow: pending");
        age(&ctx, id, Duration::ZERO); // Younger than the overtake on a loaded machine too
        assert!(matches!(picture_within(&ctx, id, &3u64, 0, None, wait, || slow(3)), Picture::Pending), "a newer key waits");
        assert_eq!(starts.load(SeqCst), 1, "one render at a time");
        *lock(&gate.0) = true;
        gate.1.notify_all();
        let t0 = Instant::now();
        let landed = loop {
            match picture_within(&ctx, id, &3u64, 0, None, wait, || slow(3)) {
                Picture::Pending if t0.elapsed() < Duration::from_secs(10) => std::thread::sleep(Duration::from_millis(5)),
                other => break other,
            }
        };
        assert!(matches!(landed, Picture::New(2, 2, None)), "the older key's picture lands first");
        assert!(matches!(picture_within(&ctx, id, &3u64, 0, None, long, || slow(3)), Picture::New(3, 3, None)), "then the key's");
        assert_eq!(starts.load(SeqCst), 2);
        assert!(matches!(picture_within::<u64, u32, _>(&ctx, id, &3, 0, Some(None), wait, || || 0), Picture::Kept), "a picture that rendered fine is kept");
    }

    /// A render that waits until it lands (`open`), and the gate that opens it.
    fn held(n: u32) -> (Arc<(Mutex<bool>, Condvar)>, impl FnOnce() -> u32 + Send + 'static) {
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        let g = gate.clone();
        (gate, move || {
            let (m, c) = &*g;
            let _open = c.wait_timeout_while(lock(m), Duration::from_secs(30), |open| !*open);
            n
        })
    }

    fn open(gate: &Arc<(Mutex<bool>, Condvar)>) {
        *lock(&gate.0) = true;
        gate.1.notify_all();
    }

    fn running(ctx: &egui::Context, id: egui::Id) -> usize {
        ctx.data(|d| d.get_temp::<Jobs<u64, u32>>(id.with("ai-job"))).map_or(0, |j| j.running.len())
    }

    /// Make the panel's running renders `by` old, instead of real waits
    /// around [`OVERTAKE`] that a loaded machine could flip.
    fn age(ctx: &egui::Context, id: egui::Id, by: Duration) {
        let at = Instant::now().checked_sub(by).expect("a clock that far back");
        ctx.data_mut(|d| d.get_temp_mut_or_default::<Jobs<u64, u32>>(id.with("ai-job")).running.iter_mut().for_each(|j| j.started = at));
    }

    /// Wait until every thread of `pool` is idle again: a render lands
    /// before its thread is back waiting for the next job, and a job run meanwhile starts another
    /// thread (on a loaded machine the thread-reuse test saw three).
    fn settle(pool: &Pool) {
        let t0 = Instant::now();
        while {
            let st = lock(&pool.state);
            st.idle < st.threads
        } {
            assert!(t0.elapsed() < Duration::from_secs(10), "the pool's threads go idle");
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// A render stuck on the worker (until its timeout) holds back a newer key's
    /// only for [`OVERTAKE`]: then the newer one starts beside it and lands in its frame while the
    /// stuck one still runs; the stuck one's result is dropped when it lands (the panel has a newer
    /// picture), and a key asked while two run waits for one of them.
    #[test]
    fn a_newer_key_overtakes_a_render_stuck_on_the_worker() {
        use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
        let pool: &'static Pool = Box::leak(Box::new(Pool::new()));
        let ctx = egui::Context::default();
        let id = egui::Id::unique("t3392");
        let (wait, long) = (Some((Duration::from_millis(10), pool)), Some((Duration::from_secs(10), pool)));
        let starts = AtomicUsize::new(0);
        let count = |j: Box<dyn FnOnce() -> u32 + Send>| {
            starts.fetch_add(1, SeqCst);
            j
        };
        let (g1, j1) = held(1);
        assert!(matches!(picture_within(&ctx, id, &1u64, 0, None, wait, || count(Box::new(j1))), Picture::Pending), "stuck: pending");
        age(&ctx, id, Duration::ZERO);
        assert!(matches!(picture_within(&ctx, id, &2u64, 0, None, wait, || count(Box::new(|| 2))), Picture::Pending), "a scrub waits for it");
        assert_eq!(starts.load(SeqCst), 1);
        age(&ctx, id, OVERTAKE + Duration::from_millis(1));
        assert!(matches!(picture_within(&ctx, id, &2u64, 0, None, long, || count(Box::new(|| 2))), Picture::New(2, 2, None)), "then it starts and lands");
        assert_eq!((starts.load(SeqCst), running(&ctx, id)), (2, 1), "the stuck render still runs");
        // Two running: a third key waits for one of them.
        let (g3, j3) = held(3);
        assert!(matches!(picture_within(&ctx, id, &3u64, 0, None, wait, || count(Box::new(j3))), Picture::Pending));
        assert_eq!((starts.load(SeqCst), running(&ctx, id)), (3, 2), "beside the stuck one (older than the overtake)");
        assert!(matches!(picture_within(&ctx, id, &4u64, 0, None, wait, || count(Box::new(|| 4))), Picture::Pending), "a third key waits");
        assert_eq!(starts.load(SeqCst), 3, "no third render");
        // The stuck render lands: dropped (key 2's picture is newer), even with no picture of key 3.
        open(&g1);
        let t0 = Instant::now();
        while running(&ctx, id) == 2 {
            assert!(t0.elapsed() < Duration::from_secs(10), "the stuck render lands");
            assert!(matches!(picture_within(&ctx, id, &3u64, 0, None, wait, || count(Box::new(|| 0))), Picture::Pending), "key 1's result is dropped");
            std::thread::sleep(Duration::from_millis(5));
        }
        open(&g3);
        let t0 = Instant::now();
        let landed = loop {
            match picture_within(&ctx, id, &3u64, 0, None, wait, || count(Box::new(|| 0))) {
                Picture::Pending if t0.elapsed() < Duration::from_secs(10) => std::thread::sleep(Duration::from_millis(5)),
                other => break other,
            }
        };
        assert!(matches!(landed, Picture::New(3, 3, None)), "then key 3's");
        assert_eq!(starts.load(SeqCst), 3);
    }

    /// Another layer's or comp's render starts at once beside the running one, and a
    /// render of another scope never hands its picture to the panel (an extra view kept the last
    /// comp's picture after a comp switch).
    #[test]
    fn another_scope_starts_at_once_and_never_shows_the_other_picture() {
        let pool: &'static Pool = Box::leak(Box::new(Pool::new()));
        let ctx = egui::Context::default();
        let id = egui::Id::unique("t3392-scope");
        let (wait, long) = (Some((Duration::from_millis(10), pool)), Some((Duration::from_secs(10), pool)));
        let (g1, j1) = held(1);
        assert!(matches!(picture_within(&ctx, id, &1u64, 7, None, wait, || j1), Picture::Pending));
        // Another layer (held too): its render starts at once beside layer 7's.
        let (g3, j3) = held(3);
        assert!(matches!(picture_within(&ctx, id, &3u64, 9, None, wait, || j3), Picture::Pending));
        assert_eq!(running(&ctx, id), 2, "started at once");
        // Layer 7's render lands while the panel shows layer 9: never handed over.
        open(&g1);
        let t0 = Instant::now();
        while running(&ctx, id) == 2 {
            assert!(t0.elapsed() < Duration::from_secs(10), "layer 7's render lands");
            assert!(matches!(picture_within::<u64, u32, _>(&ctx, id, &3, 9, None, wait, || || 0), Picture::Pending), "never layer 7's picture on 9");
            std::thread::sleep(Duration::from_millis(5));
        }
        // A plain layer while layer 9's render still runs: at once.
        assert!(matches!(picture_within::<u64, u32, _>(&ctx, id, &2, 8, None, long, || || 2), Picture::New(2, 2, None)), "a plain layer: at once");
        open(&g3);
    }

    /// With no AI backend installed nothing can wait on the worker: the render runs
    /// in the frame, on its thread, as before.
    #[test]
    fn without_the_ai_a_render_runs_in_the_frame() {
        let ctx = egui::Context::default();
        let here = std::thread::current().id();
        let r = picture_within::<u64, std::thread::ThreadId, _>(&ctx, egui::Id::unique("t3382-inline"), &1, 0, None, None, || || std::thread::current().id());
        assert!(matches!(r, Picture::New(1, t, None) if t == here));
    }

    /// The off-thread renders run on kept threads: the next picture renders
    /// on the thread the last one did (its expression runtime is warm; a thread per render left one
    /// behind each time), and a render waiting on the worker doesn't hold up another panel's (a new
    /// thread starts for it), with no thread more than were busy at once; a thread whose render had
    /// a failed AI step isn't reused.
    #[test]
    fn off_thread_renders_reuse_their_threads() {
        use std::thread::{ThreadId, current};
        let pool: &'static Pool = Box::leak(Box::new(Pool::new()));
        let ctx = egui::Context::default();
        let wait = Some((Duration::from_secs(10), pool));
        let render = |id: &str, key: u64| match picture_within::<u64, ThreadId, _>(&ctx, egui::Id::unique(id), &key, 0, None, wait, || || current().id()) {
            Picture::New(k, t, None) if k == key => t,
            _ => panic!("{id}: the render landed within the wait"),
        };
        let first = render("a", 1);
        assert_ne!(first, current().id(), "off the UI thread");
        settle(pool);
        assert_eq!(render("a", 2), first, "the next render reuses the thread");
        settle(pool);
        assert_eq!(render("b", 1), first, "another panel's too");
        settle(pool);
        // A render that waits (a wedged worker) holds its thread; another panel's runs meanwhile.
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        let g = gate.clone();
        let held = picture_within::<u64, ThreadId, _>(&ctx, egui::Id::unique("c"), &1, 0, None, Some((Duration::from_millis(10), pool)), move || {
            move || {
                let (m, c) = &*g;
                let _open = c.wait_timeout_while(lock(m), Duration::from_secs(30), |open| !*open);
                current().id()
            }
        });
        assert!(matches!(held, Picture::Pending), "the waiting render is pending");
        let other = render("a", 3);
        assert_ne!(other, first, "a new thread for the other panel");
        *lock(&gate.0) = true;
        gate.1.notify_all();
        let t0 = Instant::now();
        while !matches!(picture_within::<u64, ThreadId, _>(&ctx, egui::Id::unique("c"), &1, 0, None, wait, || || current().id()), Picture::New(1, _, None)) {
            assert!(t0.elapsed() < Duration::from_secs(10), "the waiting render lands");
            std::thread::sleep(Duration::from_millis(5));
        }
        settle(pool);
        for k in 4..8 {
            render("a", k);
        }
        assert_eq!(lock(&pool.state).threads, 2, "no more threads than were busy at once");
        // A render whose AI step failed ends its thread (a per-thread memo may hold the picture
        // made without the step, under the key its retry renders): the retry runs on another.
        let failing = || {
            || {
                effectcraft_engine::render::ai::note_failure(1, "test: the worker timed out");
                current().id()
            }
        };
        let failed = match picture_within::<u64, ThreadId, _>(&ctx, egui::Id::unique("d"), &1, 0, None, wait, failing) {
            Picture::New(1, t, Some(_)) => t,
            _ => panic!("the failed render landed, counted as failed"),
        };
        for k in 2..6 {
            assert_ne!(render("d", k), failed, "never again on the failed render's thread");
        }
    }
}

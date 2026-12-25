//! The AI frame interpolation hook (Frame Blending ▸ AI), and the footage
//! processing hook (Interpret Footage ▸ AI Processing, [`FrameProcessor`]).
//!
//! The renderer stays free of processes and models: a frontend installs a
//! [`FrameInterpolator`] once (the desktop app and the CLI install `effectcraft-aibridge`, which
//! runs RIFE in the ML worker's frame engine) and every render path — viewer, RAM preview, Render
//! Queue, CLI — picks it up here. Without one, AI frame blending renders as Pixel Motion.
//!
//! Everything that changes an interpolated frame's pixels (model, precision, scene-cut
//! threshold, whether the model host is running at all) is part of
//! [`FrameInterpolator::fingerprint`], which every cache key holding AI frames includes.

use std::sync::{Arc, RwLock};

use effectcraft_raster::Image;

pub trait FrameInterpolator: Send + Sync {
    /// Identity of the interpolator's output (model, settings, host state). Changes whenever the
    /// same request could produce different pixels.
    fn fingerprint(&self) -> u64;

    /// Identity of what a *successful* interpolation returns (the model and
    /// its settings; not the host's state): the cache key of AI frames themselves (the
    /// renderer's pair cache and the AI-blend part of a processed frame's source id). A failed
    /// frame is never cached as AI, so a fallback that moves the [`fingerprint`](Self::fingerprint)
    /// (and with it every composite's key) needn't send every AI frame through the model again.
    /// Defaults to the fingerprint.
    fn identity(&self) -> u64 {
        self.fingerprint()
    }

    /// The frame `t` (0…1) of the way from `a` to `b`, or `None` to fall back to Pixel Motion.
    /// `pair` identifies the two source frames (0 = unknown): repeated requests for other
    /// fractions of the same pair can skip re-uploading them.
    fn interpolate(&self, pair: u64, a: &Image, b: &Image, t: f32) -> Option<Image>;

    /// [`interpolate`](Self::interpolate) with an id for each source frame too
    /// (`frames`: 0 = unknown). Consecutive pairs of a sequence share a frame, so a host that
    /// keeps the frames it already passed on (the ML worker keeps them by id) sends one new
    /// frame per pair. The default ignores the ids.
    fn interpolate_frames(&self, pair: u64, frames: [u64; 2], a: &Image, b: &Image, t: f32) -> Option<Image> {
        let _ = frames;
        self.interpolate(pair, a, b, t)
    }

    /// Several in-betweens of one pair at once (Pixel Motion Blur's samples over AI
    /// frames): one result per timestep of `ts`, `None` where it failed. A host whose model takes
    /// several timesteps per request runs them in one. The default asks one at a time.
    fn interpolate_many(&self, pair: u64, frames: [u64; 2], a: &Image, b: &Image, ts: &[f32]) -> Vec<Option<Image>> {
        ts.iter().map(|t| self.interpolate_frames(pair, frames, a, b, *t)).collect()
    }

    /// [`interpolate_frames`](Self::interpolate_frames) with the source frames next to
    /// the pair ([`Near`]), so a scene-cut guard can judge the pair against its neighbours. The
    /// default ignores them.
    fn interpolate_near(&self, pair: u64, frames: [u64; 2], a: &Image, b: &Image, t: f32, near: &Near<'_>) -> Option<Image> {
        let _ = near;
        self.interpolate_frames(pair, frames, a, b, t)
    }

    /// [`interpolate_many`](Self::interpolate_many) with the neighbouring frames
    /// ([`Near`]). The default ignores them.
    fn interpolate_many_near(&self, pair: u64, frames: [u64; 2], a: &Image, b: &Image, ts: &[f32], near: &Near<'_>) -> Vec<Option<Image>> {
        let _ = near;
        self.interpolate_many(pair, frames, a, b, ts)
    }

    /// Draft renders (scrubbing) use the model too; otherwise they use Frame Mix.
    fn on_draft(&self) -> bool {
        true
    }

    /// The interpolation model a request without options uses (the AI Engine's;
    /// its wire name, `rife4.25`). Flow Retime's header says when a layer asks for another one.
    /// `None` (the default): unknown.
    fn model(&self) -> Option<String> {
        None
    }

    /// The scene-cut threshold a request without options uses (the AI Engine's;
    /// `None`: the guard is off). Flow Retime's Motion Weighted / Cel Synth hold across a cut with
    /// it. `None` by default.
    fn cut_threshold(&self) -> Option<f32> {
        None
    }

    /// The scene-cut verdict kept for the pair `pair` (frames `frames` by their
    /// renderer ids, as [`interpolate_with`](Self::interpolate_with) got them; `near`: the frames
    /// on each side were passed) at the threshold `opts` asks: whether the in-between held the
    /// nearer frame. Judges nothing new. `None` (the default): no verdict yet.
    fn cut_verdict(&self, pair: u64, frames: [u64; 2], near: bool, opts: &InterpOpts) -> Option<bool> {
        let _ = (pair, frames, near, opts);
        None
    }

    /// [`cut_verdict`](Self::cut_verdict) for a pair no request judged (its
    /// in-between came from a cache): judged now from its frames `a`, `b` (and `near`) by the
    /// scene-cut test a request runs, and kept as the pair's verdict. Never asks the model.
    /// `None` (the default): can't judge.
    fn judge_cut(&self, pair: u64, frames: [u64; 2], a: &Image, b: &Image, near: Option<&Near<'_>>, opts: &InterpOpts) -> Option<bool> {
        let _ = (pair, frames, a, b, near, opts);
        None
    }

    /// [`identity`](Self::identity) of what a request with `opts` returns (its
    /// model and cut guard). The default ignores `opts`: equal to `identity()` for
    /// [`InterpOpts::default`], so AI frames cached before keep their keys.
    fn identity_with(&self, opts: &InterpOpts) -> u64 {
        let _ = opts;
        self.identity()
    }

    /// One in-between with per-request options (Flow Retime's model and cut
    /// guard): [`interpolate_near`](Self::interpolate_near) with `near`, else
    /// [`interpolate_frames`](Self::interpolate_frames). The default ignores `opts`.
    #[allow(clippy::too_many_arguments)]
    fn interpolate_with(&self, pair: u64, frames: [u64; 2], a: &Image, b: &Image, t: f32, near: Option<&Near<'_>>, opts: &InterpOpts) -> Option<Image> {
        let _ = opts;
        match near {
            Some(near) => self.interpolate_near(pair, frames, a, b, t, near),
            None => self.interpolate_frames(pair, frames, a, b, t),
        }
    }

    /// [`interpolate_many_near`](Self::interpolate_many_near) with per-request
    /// options. The default ignores `opts`.
    #[allow(clippy::too_many_arguments)]
    fn interpolate_many_with(&self, pair: u64, frames: [u64; 2], a: &Image, b: &Image, ts: &[f32], near: &Near<'_>, opts: &InterpOpts) -> Vec<Option<Image>> {
        let _ = opts;
        self.interpolate_many_near(pair, frames, a, b, ts, near)
    }

    /// The optical flow from `a` to `b` (one size) of the engine's flow model
    /// (GMFlow, GMFSS Fortuna's flow graph), on the frames' grid ([`NeuralFlow`]); `frames` are
    /// their ids as in [`interpolate_frames`](Self::interpolate_frames) (0 = unknown). `None`
    /// (the default): no flow model, or it failed.
    fn flow(&self, frames: [u64; 2], a: &Image, b: &Image) -> Option<NeuralFlow> {
        let _ = (frames, a, b);
        None
    }

    /// Identity of [`flow`](Self::flow)'s model (its registry id and its files'
    /// stamp; part of a neural flow's cache key). `None` (the default): no flow model.
    fn flow_identity(&self) -> Option<u64> {
        None
    }

    /// The smallest short side (px) of a working-size pair [`flow`](Self::flow) is
    /// worth asking for: below it the model's field is mostly noise, and Best fuses without the
    /// neural candidate. 0 (the default): no floor.
    fn flow_min_side(&self) -> u32 {
        0
    }
}

/// A neural flow ([`FrameInterpolator::flow`]): the field on the frames' grid
/// (vectors in their pixels; confidence one, nothing occluded) and the model's two splatting
/// metrics on that grid (`metric[0]` for A's pixels, `metric[1]` for B's; -10..10), and the
/// registry id of the model that ran.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct NeuralFlow {
    pub field: effectcraft_flow::FlowField,
    pub metric: [Vec<f32>; 2],
    pub model: String,
}

/// per-request interpolation options (Flow Retime's Neural mode; Frame Blending ▸
/// AI uses the defaults: the AI Engine's model and cut guard).
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct InterpOpts {
    /// The interpolation model (`None`: the AI Engine's).
    pub model: Option<String>,
    /// The scene-cut guard on or off (`None`: the AI Engine's setting).
    pub cut_guard: Option<bool>,
    /// A flow of ours a two-graph model (GMFSS) synthesises on instead of its own
    /// (Flow Retime's Neural Flow ▸ Fused; `flowReplace: flowOnly`); other models ignore it.
    pub flow: Option<OwnFlow>,
}

/// A flow handed to the interpolation model ([`InterpOpts::flow`]): from the pair's
/// first frame to its second on the working grid (any size: the host scales it to the frames),
/// and its identity (the flow library's key: equal keys are equal fields), which is all that
/// compares and hashes.
#[derive(Clone, Debug)]
pub struct OwnFlow {
    pub key: u64,
    pub field: Arc<effectcraft_flow::FlowField>,
}

impl PartialEq for OwnFlow {
    fn eq(&self, other: &Self) -> bool {
        self.key == other.key
    }
}

impl Eq for OwnFlow {}

impl std::hash::Hash for OwnFlow {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.key.hash(state);
    }
}

/// A source frame next to an interpolated pair: its id ([`FrameInterpolator::interpolate_frames`]'s
/// frame ids) and pixels.
pub type NearFrame = Option<(u64, Arc<Image>)>;

/// The source frames on each side of an interpolated pair `a` → `b`: the one before `a`
/// and the one after `b` (`None` at the ends of the clip), decoded only when asked. Fast motion
/// changes as much between two frames as a scene cut does, but so do the pairs next to it; a cut
/// stands out from its neighbours (as Scene Edit Detection's local peak).
pub struct Near<'a> {
    pub before: &'a dyn Fn() -> NearFrame,
    pub after: &'a dyn Fn() -> NearFrame,
}

// ---------------------------------------------------------------- job priorities

/// A frame job's place in line for the AI queues (the interpolation bridge, the
/// upscaler), and whether it is still wanted. The viewer's frame scheduler gives every frame job
/// one and moves its rank as the playhead moves; renders on other threads (the Render Queue, the
/// CLI) have none ([`RANK_UNTAGGED`]). Lower ranks go first.
#[derive(Debug, Default)]
pub struct Ticket {
    rank: std::sync::atomic::AtomicU64,
    cancelled: std::sync::atomic::AtomicBool,
    /// A cancel source of the ticket's owner (an export's Cancel flag), read by
    /// every [`Ticket::cancelled`]: the AI waits see it without a watcher thread.
    probe: Option<Probe>,
    /// AI failures noted on threads under this ticket ([`note_failure`],
    /// [`note_step_failure`]).
    failures: std::sync::atomic::AtomicU64,
    /// The frame shows a pending AI result ([`mark_provisional`]): shown, not cached.
    provisional: std::sync::atomic::AtomicBool,
    /// A one-off final render's ticket ([`Ticket::local`]).
    local: bool,
    /// Why its first AI failure failed ([`Ticket::first_failure`]).
    first: std::sync::OnceLock<String>,
}

/// [`Ticket::linked`]'s cancel source.
struct Probe(Box<dyn Fn() -> bool + Send + Sync>);

impl std::fmt::Debug for Probe {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Probe")
    }
}

/// The viewer's frame: before everything else.
pub const RANK_VIEWER: u64 = 0;
/// A render without a ticket (exports, the CLI, effects run outside a frame job).
pub const RANK_UNTAGGED: u64 = 1;

/// The rank of a background frame `distance` frames ahead of the playhead in play order.
pub fn rank_ahead(distance: u64) -> u64 {
    distance.saturating_add(2)
}

impl Ticket {
    pub fn new(rank: u64) -> Arc<Ticket> {
        Arc::new(Ticket { rank: rank.into(), ..Ticket::default() })
    }
    /// A ticket that also counts as cancelled once `probe` says so (an export's
    /// Cancel flag): every AI wait under it ends without a progress callback in between.
    pub fn linked(rank: u64, probe: impl Fn() -> bool + Send + Sync + 'static) -> Arc<Ticket> {
        Arc::new(Ticket { rank: rank.into(), probe: Some(Probe(Box::new(probe))), ..Ticket::default() })
    }
    /// A one-off final render outside the Render Queue (a Project panel
    /// thumbnail, the Layer panel, a command's or the CLI's frame): it waits and counts failed AI
    /// steps as an export's ticket does (so [`failed`] keeps its layers out of the caches, and
    /// its first failure cancels it), but its failures move nothing process-wide: no running
    /// export stops for them ([`export_failures`], [`last_failure`]).
    pub fn local() -> Arc<Ticket> {
        Arc::new(Ticket { rank: RANK_UNTAGGED.into(), local: true, ..Ticket::default() })
    }
    /// See [`Ticket::local`].
    pub fn is_local(&self) -> bool {
        self.local
    }
    /// An export's ticket ([`RANK_UNTAGGED`]): its renders count failed AI steps
    /// and wait as exports do.
    pub fn is_export(&self) -> bool {
        self.rank() == RANK_UNTAGGED
    }
    /// AI failures noted under this ticket.
    pub fn failures(&self) -> u64 {
        self.failures.load(std::sync::atomic::Ordering::SeqCst)
    }
    /// The message of the first AI failure noted under this ticket
    /// ([`note_failure`], [`note_step_failure`]; "AI Depth Map: …"), whatever its kind: a one-off
    /// render's caller reports it ([`frame_warning`], [`Analysis`]) though no export's count moved.
    pub fn first_failure(&self) -> Option<String> {
        self.first.get().cloned()
    }
    pub fn rank(&self) -> u64 {
        self.rank.load(std::sync::atomic::Ordering::Relaxed)
    }
    pub fn set_rank(&self, rank: u64) {
        self.rank.store(rank, std::sync::atomic::Ordering::Relaxed);
    }
    /// The frame is no longer wanted: its AI requests that haven't started leave the queues
    /// (its pixels then aren't AI frames, so nothing of the render is cached).
    pub fn cancel(&self) {
        self.cancelled.store(true, std::sync::atomic::Ordering::SeqCst);
    }
    pub fn cancelled(&self) -> bool {
        // Or its owner's cancel source says so (remembered).
        if self.cancelled.load(std::sync::atomic::Ordering::SeqCst) {
            return true;
        }
        let gone = self.probe.as_ref().is_some_and(|p| (p.0)());
        if gone {
            self.cancel();
        }
        gone
    }
}

thread_local! {
    static TICKET: std::cell::RefCell<Option<Arc<Ticket>>> = const { std::cell::RefCell::new(None) };
}

/// Run `f` (a frame render) on this thread under `ticket`; the AI queues read it with
/// [`ticket`]. Nests (a pool thread may start another job while it waits): the previous ticket
/// is back afterwards, also when `f` panics.
pub fn with_ticket<R>(ticket: Arc<Ticket>, f: impl FnOnce() -> R) -> R {
    let _restore = enter(Some(ticket));
    f()
}

/// Run `f` under exactly `ticket` (`None`: none), as [`with_ticket`]: a parallel
/// section's tasks run on pool threads, which may hold another frame job's ticket (a thread
/// that steals work while it waits) or none; carrying the caller's ticket keeps their AI
/// requests in its rank and its failure accounting.
pub fn carry<R>(ticket: Option<&Arc<Ticket>>, f: impl FnOnce() -> R) -> R {
    let _restore = enter(ticket.cloned());
    f()
}

/// This thread's ticket is `ticket` until the guard drops (the previous one is
/// back then): [`with_ticket`] across an `await` (the Render Queue's export).
#[must_use = "the ticket is set only while the guard lives"]
pub struct Entered(Option<Arc<Ticket>>);

impl Drop for Entered {
    fn drop(&mut self) {
        let prev = self.0.take();
        let _ = TICKET.try_with(|t| *t.borrow_mut() = prev);
    }
}

/// See [`Entered`].
pub fn enter(ticket: Option<Arc<Ticket>>) -> Entered {
    let prev = TICKET.try_with(|t| std::mem::replace(&mut *t.borrow_mut(), ticket)).ok().flatten();
    Entered(prev)
}

/// Run `f` (a one-off final render through a session's layer cache) under a
/// [`Ticket::local`], unless this thread already renders under a ticket (an export's, a frame
/// job's), which it keeps.
pub fn locally<R>(f: impl FnOnce() -> R) -> R {
    if ticket().is_some() {
        return f();
    }
    with_ticket(Ticket::local(), f)
}

/// What a frame reply (the CLI's `frame`, the MCP `render_frame` tool, the control
/// channel's `render.frame`) says when an AI step of its render under `t` failed: the frame was
/// returned without that step ("AI Depth Map: …; the frame was rendered without it").
pub fn frame_warning(t: &Ticket) -> Option<String> {
    t.first_failure().map(|why| format!("{why}; the frame was rendered without it"))
}

/// The input frames of an analysis (Track Motion, Warp Stabilizer, Roto Brush,
/// Content-Aware Fill, Scene Edit Detection, …): one ticket, the thread's if it has one, else a
/// [`Ticket::local`], that every frame render runs under ([`Analysis::run`], on whichever thread
/// renders it), so a failed AI step stops no running export and keeps no layer in the caches.
/// Dropped, a local ticket that met a failure logs its first message once (the result is kept).
pub struct Analysis {
    ticket: Arc<Ticket>,
    own: bool,
    what: String,
}

impl Analysis {
    /// `what` names the analysis in the log ("Track Motion").
    pub fn new(what: impl Into<String>) -> Analysis {
        let (ticket, own) = match ticket() {
            Some(t) => (t, false),
            None => (Ticket::local(), true),
        };
        Analysis { ticket, own, what: what.into() }
    }
    /// Run `f` (a frame render) under the analysis's ticket ([`carry`]).
    pub fn run<R>(&self, f: impl FnOnce() -> R) -> R {
        carry(Some(&self.ticket), f)
    }
    /// The analysis's ticket.
    pub fn ticket(&self) -> &Arc<Ticket> {
        &self.ticket
    }
}

impl Drop for Analysis {
    fn drop(&mut self) {
        if self.own
            && let Some(why) = self.ticket.first_failure()
        {
            log::warn!("{}: {why}; its frames were read without that step", self.what);
        }
    }
}

/// The ticket of the frame job this thread renders, if any.
pub fn ticket() -> Option<Arc<Ticket>> {
    TICKET.try_with(|t| t.borrow().clone()).ok().flatten()
}

/// The frame job this thread renders was cancelled: what it computes isn't kept (the layer
/// cache drops its inserts).
pub fn cancelled() -> bool {
    ticket().is_some_and(|t| t.cancelled())
}

/// What this thread's frame job makes shows a pending AI result (the depth
/// library's unsteadied map, a shot still being found): the layer cache keeps none of its
/// buffers from now on ([`provisional`]) and the viewer doesn't write the frame to the disk cache
/// ([`Ticket::is_provisional`]). Without a ticket (an export, which never gets a pending result)
/// nothing happens.
pub fn mark_provisional() {
    if let Some(t) = ticket() {
        t.provisional.store(true, std::sync::atomic::Ordering::SeqCst);
    }
}

/// This thread's frame job is provisional ([`mark_provisional`]).
pub fn provisional() -> bool {
    ticket().is_some_and(|t| t.is_provisional())
}

/// An AI step of this thread's frame job couldn't run outside an export (a viewer
/// or draft frame shows the layer without it, `EffectHost::ai_step_failed`): counted on its
/// ticket only ([`Ticket::failures`]; nothing process-wide moves), so the layer cache and the
/// viewer's disk cache keep nothing it makes ([`failed`]). Without a ticket nothing happens.
pub fn note_unkept_step_failure() {
    if let Some(t) = ticket() {
        t.failures.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }
}

/// This thread's frame job noted an AI failure ([`Ticket::failures`]): what it
/// makes may lack an AI step, so the layer cache keeps none of it.
pub fn failed() -> bool {
    ticket().is_some_and(|t| t.failures() > 0)
}

impl Ticket {
    /// The frame shows a pending AI result ([`mark_provisional`]).
    pub fn is_provisional(&self) -> bool {
        self.provisional.load(std::sync::atomic::Ordering::SeqCst)
    }
}

/// A request under `t` is an export's: no ticket (a render outside a frame job)
/// or an export's ([`Ticket::is_export`]).
pub fn is_export(t: Option<&Ticket>) -> bool {
    t.is_none_or(Ticket::is_export)
}

/// This thread renders for an export ([`is_export`] of its [`ticket`]).
pub fn exporting() -> bool {
    is_export(ticket().as_deref())
}

/// The rank of a request from this thread ([`Ticket::rank`], else [`RANK_UNTAGGED`]).
pub fn rank_of(t: Option<&Arc<Ticket>>) -> u64 {
    t.map_or(RANK_UNTAGGED, |t| t.rank())
}

/// `n` slots on a shared device (the ML worker's upscaler), given out by rank
/// ([`Ticket`]) and then in arrival order, instead of to whichever waiting thread wakes first.
/// A waiter whose ticket is cancelled leaves the line.
#[cfg(not(target_arch = "wasm32"))]
pub struct Gate {
    state: std::sync::Mutex<GateState>,
    freed: std::sync::Condvar,
}

#[cfg(not(target_arch = "wasm32"))]
struct GateState {
    free: Vec<usize>,
    /// Waiting: arrival number and ticket.
    waiting: Vec<(u64, Option<Arc<Ticket>>)>,
    seq: u64,
}

/// Why [`Gate::acquire`] gave no slot.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refused {
    /// The waiter's ticket was cancelled.
    Cancelled,
    /// No slot within the time limit.
    TimedOut,
}

/// A slot of a [`Gate`], given back when dropped.
#[cfg(not(target_arch = "wasm32"))]
pub struct Pass<'a> {
    gate: &'a Gate,
    slot: usize,
}

#[cfg(not(target_arch = "wasm32"))]
impl Pass<'_> {
    /// Which slot (0..n): its own files, for example.
    pub fn slot(&self) -> usize {
        self.slot
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for Pass<'_> {
    fn drop(&mut self) {
        self.gate.give(self.slot);
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Gate {
    pub fn new(n: usize) -> Gate {
        Gate { state: std::sync::Mutex::new(GateState { free: (0..n.max(1)).rev().collect(), waiting: vec![], seq: 0 }), freed: std::sync::Condvar::new() }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, GateState> {
        match self.state.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        }
    }

    /// [`Gate::take`], given back when the pass is dropped.
    pub fn acquire(&self, limit: std::time::Duration) -> Result<Pass<'_>, Refused> {
        self.take(limit).map(|slot| Pass { gate: self, slot })
    }

    /// How many threads wait for a slot.
    pub fn waiting(&self) -> usize {
        self.lock().waiting.len()
    }

    /// Give back a slot from [`Gate::take`].
    pub fn give(&self, slot: usize) {
        let mut g = self.lock();
        if !g.free.contains(&slot) {
            g.free.push(slot);
        }
        drop(g);
        self.freed.notify_all();
    }

    /// Wait for a slot for this thread's frame job ([`ticket`]): the waiter with the lowest rank
    /// (then the earliest) gets the next free one. At most `limit`. Give it back with
    /// [`Gate::give`].
    pub fn take(&self, limit: std::time::Duration) -> Result<usize, Refused> {
        let me_ticket = ticket();
        let t0 = std::time::Instant::now();
        let mut g = self.lock();
        g.seq += 1;
        let me = g.seq;
        g.waiting.push((me, me_ticket.clone()));
        loop {
            let cancelled = me_ticket.as_ref().is_some_and(|t| t.cancelled());
            // Cancelled waiters don't hold up the others.
            let best =
                g.waiting.iter().filter(|(_, t)| !t.as_ref().is_some_and(|t| t.cancelled())).min_by_key(|(s, t)| (rank_of(t.as_ref()), *s)).map(|(s, _)| *s);
            if !cancelled
                && best == Some(me)
                && let Some(slot) = g.free.pop()
            {
                g.waiting.retain(|(s, _)| *s != me);
                let more = !g.free.is_empty() && !g.waiting.is_empty();
                drop(g);
                if more {
                    // The next in line can take another free slot now.
                    self.freed.notify_all();
                }
                return Ok(slot);
            }
            let left = limit.checked_sub(t0.elapsed());
            if cancelled || left.is_none() {
                g.waiting.retain(|(s, _)| *s != me);
                drop(g);
                // The next in line may be able to go now.
                self.freed.notify_all();
                return Err(if cancelled { Refused::Cancelled } else { Refused::TimedOut });
            }
            // Ranks move and tickets get cancelled without a notification: look again soon.
            let wait = left.unwrap_or_default().min(std::time::Duration::from_millis(20));
            g = match self.freed.wait_timeout(g, wait) {
                Ok((g, _)) => g,
                Err(p) => p.into_inner().0,
            };
        }
    }
}

static SLOT: RwLock<Option<Arc<dyn FrameInterpolator>>> = RwLock::new(None);

/// Install (or remove) the process-wide interpolator.
pub fn set_interpolator(i: Option<Arc<dyn FrameInterpolator>>) {
    match SLOT.write() {
        Ok(mut g) => *g = i,
        Err(p) => *p.into_inner() = i,
    }
}

/// The installed interpolator.
pub fn interpolator() -> Option<Arc<dyn FrameInterpolator>> {
    match SLOT.read() {
        Ok(g) => g.clone(),
        Err(p) => p.into_inner().clone(),
    }
}

/// AI frames the installed interpolator couldn't make in this process, and why the last
/// one failed. Nothing stands in for them (no Pixel Motion): the renderer holds the nearest
/// frame, and an export whose frames failed stops with [`last_failure`] as its error.
static FAILURES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static FAILURE: std::sync::Mutex<String> = std::sync::Mutex::new(String::new());

/// The last failure was another AI step's ([`note_step_failure`]).
static STEP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// `n` AI frames failed because of `why` (the interpolator calls it).
pub fn note_failure(n: u64, why: &str) {
    note(n, why, false);
}

/// `n` frames of a render without a frame job (an export) lost another AI step
/// (an upscale, a depth map, a matte): counted like failed AI frames, so the export stops;
/// `message` names the step ("AI upscale failed: …").
pub fn note_step_failure(n: u64, message: &str) {
    note(n, message, true);
}

/// Failures an export counts ([`export_failures`]): noted on a thread without a
/// ticket or under an export's.
static EXPORT_FAILURES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Failures noted without a ticket or under an export's ticket (a viewer frame's
/// don't count): what the Render Queue's `AiFailWatch` watches.
pub fn export_failures() -> u64 {
    EXPORT_FAILURES.load(std::sync::atomic::Ordering::SeqCst)
}

fn note(n: u64, why: &str, step: bool) {
    // Counted on this thread's ticket. Only an export's failures (no ticket, or an
    // export's) name the last failure and count for the Render Queue's watch; the export's
    // ticket is cancelled, so its other frames stop waiting for AI (it stops anyway).
    let t = ticket();
    if let Some(t) = &t {
        t.failures.fetch_add(n, std::sync::atomic::Ordering::SeqCst);
        // The ticket keeps its first failure's message (a local one's is reported by its caller).
        if t.first.get().is_none() {
            let _ = t.first.set(why.to_owned());
        }
    }
    let export = is_export(t.as_deref());
    // A one-off render's ticket counts and is cancelled, but stops no export.
    if export && !t.as_deref().is_some_and(Ticket::is_local) {
        match FAILURE.lock() {
            Ok(mut g) => why.clone_into(&mut g),
            Err(p) => why.clone_into(&mut p.into_inner()),
        }
        STEP.store(step, std::sync::atomic::Ordering::SeqCst);
        EXPORT_FAILURES.fetch_add(n, std::sync::atomic::Ordering::SeqCst);
    }
    if export && let Some(t) = &t {
        t.cancel();
    }
    FAILURES.fetch_add(n, std::sync::atomic::Ordering::SeqCst);
}

/// Whether [`last_failure`] is another AI step's ([`note_step_failure`]), not an
/// AI frame's.
pub fn last_failure_is_step() -> bool {
    STEP.load(std::sync::atomic::Ordering::SeqCst)
}

/// AI frames failed so far in this process ([`note_failure`]).
pub fn failures() -> u64 {
    FAILURES.load(std::sync::atomic::Ordering::SeqCst)
}

/// Why the last AI frame failed.
pub fn last_failure() -> String {
    match FAILURE.lock() {
        Ok(g) => g.clone(),
        Err(p) => p.into_inner().clone(),
    }
}

/// [`FrameInterpolator::fingerprint`] of the installed interpolator (0 without one).
pub fn fingerprint() -> u64 {
    interpolator().map_or(0, |i| i.fingerprint())
}

/// [`FrameInterpolator::identity`] of the installed interpolator (0 without
/// one): the key of cached AI frames (composites use [`fingerprint`]).
pub fn identity() -> u64 {
    interpolator().map_or(0, |i| i.identity())
}

/// [`FrameInterpolator::identity_with`] of the installed interpolator (0 without
/// one).
pub fn identity_with(opts: &InterpOpts) -> u64 {
    interpolator().map_or(0, |i| i.identity_with(opts))
}

/// Whether `layer` of `comp` shows AI in-betweens, so everything holding its
/// pixels depends on the installed interpolator ([`fingerprint`]): Frame Blending ▸ AI with the
/// comp's frame blending on, or an enabled Flow Retime effect (with the layer's effects on).
/// `project` is for the composition's own AI options. Every "does this layer
/// show AI frames" test asks this (layer and disk cache keys, the viewer's key and AI wait, the
/// export's frames in flight, Protected Regions).
pub fn layer_uses_ai_frames(project: &effectcraft_project::Project, comp: &effectcraft_project::Comp, layer: &effectcraft_project::Layer) -> bool {
    // And Composition Settings ▸ AI ▸ Fill frames ▸ Auto (`comp_ai::fill_auto`).
    if comp.enable_frame_blending && crate::comp_ai::switch_of(project, comp, layer) == effectcraft_project::FrameBlend::Ai {
        return true;
    }
    layer.switches.effects
        && layer.effects().is_some_and(|fx| {
            fx.groups()
                .any(|g| g.enabled && matches!(&g.kind, effectcraft_project::GroupKind::Effect { effect } if effect == effectcraft_effects::flow_retime::ID))
        })
}

/// What a layer that may run Quality ▸ Best's fused flow (a Flow Retime
/// instance at Best or with Neural Flow ▸ Fused, keyed or not, or Fill frames ▸ Best) adds to
/// every key holding its pixels (layer, disk and viewer): the flow model's identity (0 without
/// one). Frames made without the model (Good, the model's own flow) aren't served once it is
/// installed, nor fused ones after it is gone: the interpolator, whose [`fingerprint`] the keys
/// already fold, stays the same through a download. `None` for other layers.
pub fn best_model_key(project: &effectcraft_project::Project, comp: &effectcraft_project::Comp, layer: &effectcraft_project::Layer) -> Option<u64> {
    let may = |g: &effectcraft_project::PropGroup, id: &str, v: u32| {
        g.get(id).is_some_and(|p| p.expr.is_some() || p.value.as_enum() == v || p.keys.iter().any(|k| k.value.as_enum() == v))
    };
    let explicit = layer.switches.effects
        && layer.effects().is_some_and(|fx| {
            fx.groups().any(|g| {
                g.enabled
                    && matches!(&g.kind, effectcraft_project::GroupKind::Effect { effect } if effect == effectcraft_effects::flow_retime::ID)
                    && (may(g, "quality", 2) || may(g, "neuralFlow", 1))
            })
        });
    let fill = comp.enable_frame_blending
        && comp.ai.as_ref().is_some_and(|a| a.fill_quality == effectcraft_project::comp_ai::FillQuality::Best)
        && crate::comp_ai::fill_good(project, comp, layer);
    (explicit || fill).then(|| interpolator().and_then(|i| i.flow_identity()).unwrap_or(0))
}

/// The Cel Synth identity (`effectcraft_flow::synth::cel_synth_identity`: its version and
/// its parts' versions) of a layer that may
/// show Cel Synth in-betweens (an enabled Flow Retime whose Interp is, keys or may be by an
/// expression Cel Synth; Fill frames ▸ Good / Best's implicit instance): folded into the layer key,
/// the disk cache's comp key and the viewer's frame key, so a synthesis change (the Line Layer
/// and Palette Snap on by default) is never served from frames made before it. `None` otherwise.
pub fn cel_synth_key(project: &effectcraft_project::Project, comp: &effectcraft_project::Comp, layer: &effectcraft_project::Layer) -> Option<u64> {
    let cel = effectcraft_effects::flow_retime::CEL_SYNTH;
    let may = |g: &effectcraft_project::PropGroup| {
        g.get("interp").is_some_and(|p| p.expr.is_some() || p.value.as_enum() == cel || p.keys.iter().any(|k| k.value.as_enum() == cel))
    };
    let explicit = layer.switches.effects
        && layer.effects().is_some_and(|fx| {
            fx.groups().any(|g| {
                g.enabled && matches!(&g.kind, effectcraft_project::GroupKind::Effect { effect } if effect == effectcraft_effects::flow_retime::ID) && may(g)
            })
        });
    // The identity: the version and the line layer / palette / line map parts.
    (explicit || crate::comp_ai::fill_good(project, comp, layer)).then(effectcraft_flow::synth::cel_synth_identity)
}

/// The flow options of a Flow Retime layer (an enabled Flow Retime instance, any
/// Interp; Fill frames ▸ Good / Best's implicit instance): for every Tracking Prep the layer may
/// use (its value, its keys, every prep under an expression; Fill frames: None), the Good field's
/// `FlowOpts::prepped(prep).hash()` and Best's `FuseOpts::for_prep(prep).hash()`. Folded into the
/// layer key, the disk cache's comp key and the viewer's frame key beside [`cel_synth_key`]: the
/// flow cache's keys move with the options, and so do the frames made from them (an
/// `OccOpts::on()` / `OCC_VERSION` change, Tracking Prep ▸ Lines' smoothness; the
/// warp detector's and Auto Rigidity's settings and versions). `None` otherwise.
pub fn flow_opts_key(project: &effectcraft_project::Project, comp: &effectcraft_project::Comp, layer: &effectcraft_project::Layer) -> Option<u64> {
    use effectcraft_flow::Prep;
    // Contrast appended (a layer without it keeps its key).
    const PREPS: [Prep; 4] = [Prep::None, Prep::Edge, Prep::Lines, Prep::Contrast];
    let mut used = [false; 4];
    // The same per prep with Segment Anchors on (appended after, so a layer
    // without them keeps its key).
    let mut anchored = [false; 4];
    // Quality ▸ Draft (its GPU DIS options) and a Motion Sensitivity off its
    // default somewhere (the mapping's options): folded in only then, so other layers keep their key.
    let (mut draft, mut sensitive) = (false, false);
    let mut any = false;
    if layer.switches.effects
        && let Some(fx) = layer.effects()
    {
        for g in fx.groups() {
            if !(g.enabled && matches!(&g.kind, effectcraft_project::GroupKind::Effect { effect } if effect == effectcraft_effects::flow_retime::ID)) {
                continue;
            }
            any = true;
            // (Missing in earlier versions: None.)
            let mut preps = [false; 4];
            match g.get("trackingPrep") {
                None => preps[0] = true,
                Some(p) if p.expr.is_some() => preps = [true; 4],
                Some(p) => {
                    for v in std::iter::once(p.value.as_enum()).chain(p.keys.iter().map(|k| k.value.as_enum())) {
                        // `flow_retime`'s parse: 1 Edge, 2 Lines, 3 Contrast, anything else None.
                        preps[match v {
                            1 => 1,
                            2 => 2,
                            3 => 3,
                            _ => 0,
                        }] = true;
                    }
                }
            }
            // Draft anywhere (missing: Good), Motion Sensitivity off 50 anywhere.
            draft |= g
                .get("quality")
                .is_some_and(|p| p.expr.is_some() || std::iter::once(&p.value).chain(p.keys.iter().map(|k| &k.value)).any(|v| v.as_enum() == 0));
            sensitive |= g.get(effectcraft_effects::flow_retime::MOTION_SENSITIVITY).is_some_and(|p| {
                p.expr.is_some()
                    || std::iter::once(&p.value)
                        .chain(p.keys.iter().map(|k| &k.value))
                        .any(|v| v.as_f64().round() != effectcraft_effects::flow_retime::MOTION_SENSITIVITY_DEFAULT)
            });
            // Segment Anchors (missing in earlier versions: off; an expression: either).
            let (off, on) = match g.get(effectcraft_effects::flow_retime::SEGMENT_ANCHORS) {
                None => (true, false),
                Some(p) if p.expr.is_some() => (true, true),
                Some(p) => {
                    let vals: Vec<bool> = std::iter::once(&p.value).chain(p.keys.iter().map(|k| &k.value)).map(|v| v.as_bool()).collect();
                    (vals.iter().any(|v| !v), vals.iter().any(|v| *v))
                }
            };
            for (k, p) in preps.iter().enumerate() {
                used[k] |= *p && off;
                anchored[k] |= *p && on;
            }
        }
    }
    if crate::comp_ai::fill_good(project, comp, layer) {
        any = true;
        used[0] = true;
    }
    if !any {
        return None;
    }
    let mut h = effectcraft_effects::flow_lib::KeyHasher::new();
    h.write_str("ec.flowRetime.flowOpts");
    for (prep, _) in PREPS.iter().zip(used).filter(|(_, u)| *u) {
        let (good, best) = prepped_opts(*prep);
        h.write_u64(u64::from(prep.index()));
        h.write_u64(good.hash());
        h.write_u64(best.hash());
    }
    for (prep, _) in PREPS.iter().zip(anchored).filter(|(_, u)| *u) {
        let prep = prep.with_anchors(true);
        let (good, best) = prepped_opts(prep);
        h.write_u64(u64::from(prep.index()));
        h.write_u64(good.hash());
        h.write_u64(best.hash());
    }
    // A GPU Draft's DIS options per prep used, and the sensitivity's mapping (its
    // ends' options: the parameter itself is in the layer's key already).
    if draft {
        h.write_str("draft");
        for (prep, _) in PREPS.iter().zip(used.iter().zip(anchored).map(|(u, a)| *u || a)).filter(|(_, u)| *u) {
            h.write_u64(effectcraft_flow::FlowOpts::draft(*prep).hash());
        }
    }
    if sensitive {
        h.write_str("sensitivity");
        for s in [-effectcraft_flow::SENSITIVITY_RANGE, effectcraft_flow::SENSITIVITY_RANGE] {
            h.write_u64(effectcraft_flow::FlowOpts::good().sensitive(s).hash());
        }
    }
    // The warp detector and Auto Rigidity (`WARP_VERSION`, `RIGIDITY_VERSION` and
    // their settings): Motion Weighted / Cel Synth frames are made on their field.
    // review — all of `flow_warp::identity` (the cels' and the matching's settings too).
    h.write_u64(warp_identity());
    // Warp Fix's version and settings, for a layer that has fixes (the fixes
    // themselves are a parameter of the instance: already in the keys).
    if has_fixes(layer) {
        h.write_u64(effectcraft_effects::flow_fix::identity());
    }
    // A footage layer's pairs run from their earlier file frame
    // (`classic::pair_of`), no longer from their lower identity: frames the disk cache kept from
    // before measured some pairs the other way (a shot could mix both).
    if matches!(layer.source, effectcraft_project::LayerSource::Footage { .. }) && pairs_in_file_order() {
        h.write_str("pairs in file order 2150");
    }
    let k = h.finish().0;
    Some((k as u64) ^ ((k >> 64) as u64))
}

/// [`flow_opts_key`] folds in the file-order pairs; in tests,
/// [`tests_flow_opts::BEFORE_FILE_ORDER`] gives the key from before.
fn pairs_in_file_order() -> bool {
    #[cfg(test)]
    if tests_flow_opts::BEFORE_FILE_ORDER.with(std::cell::Cell::get) {
        return false;
    }
    true
}

/// An enabled Flow Retime instance of `layer` holds Warp Fix fixes.
fn has_fixes(layer: &effectcraft_project::Layer) -> bool {
    layer.switches.effects
        && layer.effects().is_some_and(|fx| {
            fx.groups().any(|g| {
                g.enabled
                    && matches!(&g.kind, effectcraft_project::GroupKind::Effect { effect } if effect == effectcraft_effects::flow_retime::ID)
                    && g.get(effectcraft_effects::flow_fix::FIXES)
                        .is_some_and(|p| matches!(&p.value, effectcraft_keyframe::Value::Str(s) if !s.trim().is_empty()))
            })
        })
}

/// The Good / Best flow options of Tracking Prep `prep` ([`flow_opts_key`]); in
/// tests, [`tests_flow_opts::OCC`] replaces the occlusion term of the options where it is on.
fn prepped_opts(prep: effectcraft_flow::Prep) -> (effectcraft_flow::FlowOpts, effectcraft_flow::FuseOpts) {
    #[allow(unused_mut)]
    let (mut good, mut best) = (effectcraft_flow::FlowOpts::prepped(prep), effectcraft_flow::FuseOpts::for_prep(prep));
    #[cfg(test)]
    if let Some(occ) = tests_flow_opts::OCC.with(std::cell::Cell::get) {
        if good.occ.enabled() {
            good.occ = occ;
        }
        if best.occ.enabled() {
            best.occ = occ;
        }
    }
    (good, best)
}

/// `flow_warp::identity`; in tests, [`tests_flow_opts::WARP`] replaces it.
fn warp_identity() -> u64 {
    #[cfg(test)]
    if let Some(w) = tests_flow_opts::WARP.with(std::cell::Cell::get) {
        return w;
    }
    effectcraft_effects::flow_warp::identity()
}

/// The test hook of [`flow_opts_key`]: an `OccOpts::on()` other than the shipped
/// one, on this thread (and another `flow_warp::identity`).
#[cfg(test)]
pub(crate) mod tests_flow_opts {
    thread_local! {
        pub(crate) static OCC: std::cell::Cell<Option<effectcraft_flow::OccOpts>> = const { std::cell::Cell::new(None) };
        pub(crate) static WARP: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
        // The key from before the file-order pairs.
        pub(crate) static BEFORE_FILE_ORDER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }
}

// ---------------------------------------------------------------- footage processing

/// Interpret Footage ▸ AI Processing ([`effectcraft_project::Footage::ai`]): the
/// chain (restoration, upscaling) every decoded frame of a footage item goes through. Installed
/// once per process like the interpolator (the desktop app and the CLI install
/// `effectcraft-aibridge`'s, which runs the models in the ML worker); without one, footage plays
/// as it is.
///
/// The renderer calls it on a frame after frame blending (so interpolation and duplicate removal
/// work at the file's resolution) and before the interpretation (Invert Alpha, Linear Light),
/// and caches what it returns by item, source frame, chain and [`fingerprint`](Self::fingerprint)
/// (in memory and in the disk cache). An upscaled frame keeps covering the footage's declared
/// size: the layer buffer's scale says how many pixels per layer pixel it has.
pub trait FrameProcessor: Send + Sync {
    /// Identity of the processor's output (its state included: a host that failed or timed out
    /// moves it, so a fallback is never cached as a processed frame).
    fn fingerprint(&self) -> u64;

    /// Identity of what [`process`](Self::process) returns when it succeeds
    /// (the models and the chain's behaviour; not the host's state): the cache key of a processed
    /// frame. Only successes are cached, so a fallback that moves the
    /// [`fingerprint`](Self::fingerprint) needn't drop every processed frame (each would run
    /// through the models again). Defaults to the fingerprint.
    fn identity(&self) -> u64 {
        self.fingerprint()
    }

    /// `chain` run on `img` (premultiplied RGBA, any size), or `None` to use the frame as it is
    /// (the renderer doesn't cache that). `frame` identifies the source frame (0 = unknown).
    /// Steps the processor doesn't implement are skipped.
    fn process(&self, frame: u64, chain: &[effectcraft_project::FrameProcess], img: &Image) -> Option<Image>;

    /// Draft renders (scrubbing) run the chain too; otherwise they show the frame as it is.
    fn on_draft(&self) -> bool {
        true
    }
}

static PROCESSOR: RwLock<Option<Arc<dyn FrameProcessor>>> = RwLock::new(None);

/// Install (or remove) the process-wide footage processor.
pub fn set_processor(p: Option<Arc<dyn FrameProcessor>>) {
    match PROCESSOR.write() {
        Ok(mut g) => *g = p,
        Err(e) => *e.into_inner() = p,
    }
}

/// The installed footage processor.
pub fn processor() -> Option<Arc<dyn FrameProcessor>> {
    match PROCESSOR.read() {
        Ok(g) => g.clone(),
        Err(e) => e.into_inner().clone(),
    }
}

/// [`FrameProcessor::fingerprint`] of the installed processor (0 without one).
pub fn processor_fingerprint() -> u64 {
    processor().map_or(0, |p| p.fingerprint())
}

// ---------------------------------------------------------------- frame analysis

/// Frame analysis with models (the ML worker): Edit ▸ Clean Up ▸ Auto Clip's
/// accurate method and Remove Dead Frames ▸ FlowNetS. Installed once per process like the
/// interpolator (the desktop app and the CLI install `effectcraft-aibridge`'s); without one the
/// model methods report that they need the AI runtime. Called from background jobs only (it
/// blocks while the worker runs).
pub trait FrameAnalyser: Send + Sync {
    /// The probability (0..1) that each frame after the first starts a new shot: `frames.len()
    /// − 1` values, from scene-change classifier `model` (`None`: the default). The frames are
    /// premultiplied RGBA (composited over black), any size (small is fast: the classifier sees
    /// 224 × 224). `progress(done, total)` returns false to cancel.
    fn cut_scores(&self, model: Option<&str>, frames: &[Image], progress: &dyn Fn(usize, usize) -> bool) -> Result<Vec<f32>, String>;

    /// Optical-flow duplicates: `frames[0]` is the reference (the last frame kept); each later
    /// frame whose mean absolute flow against the current reference is at least `threshold`
    /// (the model's units at the frames' size) is kept and becomes the reference. Returns the
    /// kept indices (≥ 1) and each frame's flow value.
    fn motion_dedup(&self, model: Option<&str>, frames: &[Image], threshold: f32) -> Result<(Vec<usize>, Vec<f32>), String>;
}

static ANALYSER: RwLock<Option<Arc<dyn FrameAnalyser>>> = RwLock::new(None);

/// Install (or remove) the process-wide frame analyser.
pub fn set_analyser(a: Option<Arc<dyn FrameAnalyser>>) {
    match ANALYSER.write() {
        Ok(mut g) => *g = a,
        Err(e) => *e.into_inner() = a,
    }
}

/// The installed frame analyser.
pub fn analyser() -> Option<Arc<dyn FrameAnalyser>> {
    match ANALYSER.read() {
        Ok(g) => g.clone(),
        Err(e) => e.into_inner().clone(),
    }
}

// ---------------------------------------------------------------- the AI queue

/// One job in the ML worker's line, as the AI queue view shows it. Plain types:
/// this crate knows nothing of the worker's protocol.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct QueueRow {
    /// The worker's request id (what `ai.cancelJob` takes).
    pub id: u64,
    /// What it is for in words ("AI frames", "Auto Captions"; the command's name when the host
    /// has no label for it).
    pub label: String,
    /// The worker's command (`recognise`, `interp`…).
    pub command: String,
    /// `viewer`, `export`, `user` or `prefetch`.
    pub class: String,
    pub rank: u64,
    /// How long it has waited in the line (milliseconds).
    pub waited_ms: u64,
    /// The running job: how long it has run.
    pub elapsed_ms: Option<u64>,
    /// The running job: its last reported progress (0..1).
    pub fraction: Option<f64>,
    pub message: Option<String>,
}

/// What the ML worker is doing and what waits for it (the worker's line, plus
/// what waits inside Hollistic before a request reaches the worker).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct QueueView {
    pub running: Option<QueueRow>,
    /// The next to run first.
    pub waiting: Vec<QueueRow>,
    /// AI frames waiting in the interpolation bridge's queue.
    pub interp_waiting: usize,
    /// Other AI steps (upscaling, depth, mattes…) waiting for a processor slot.
    pub gate_waiting: usize,
    /// Why the worker is kept loaded (one reason per holder).
    pub kept_by: Vec<String>,
    /// The worker orders its line by priority class (false: arrival order).
    pub scheduler: bool,
    /// The worker is too old to answer `queue`.
    pub unsupported: bool,
    /// The long job paused at a checkpoint while `running` (a job of a higher
    /// class) runs inside it.
    pub outer: Option<QueueRow>,
}

/// The ML worker as the engine's commands and the AI panel see it
/// (`ai.queue`, `ai.cancelJob`, `ai.freeGpuMemory`). Installed by `effectcraft-aibridge`.
pub trait WorkerInfo: Send + Sync {
    /// The last answer of a quiet poll (re-asked at most once a second). Never waits, never
    /// starts the worker; `None` while no worker runs.
    fn queue_view(&self) -> Option<QueueView>;

    /// Ask now and wait up to `timeout`. A worker that isn't running gives an empty view.
    fn queue(&self, timeout: std::time::Duration) -> Result<QueueView, String>;

    /// Unload every model the worker holds; the ids that were loaded. A worker that isn't
    /// running isn't started: nothing was loaded.
    fn free_gpu_memory(&self) -> Result<Vec<String>, String>;

    /// Ask the worker to stop job `id`; `false` when no worker runs.
    fn cancel_job(&self, id: u64) -> Result<bool, String>;

    /// The worker's video-memory plan and measured cost table, asked now and
    /// waited for (up to `timeout`). A worker that isn't running isn't started: its view is empty.
    fn memory(&self, timeout: std::time::Duration) -> Result<MemoryView, String> {
        let _ = timeout;
        Err("this AI runtime can't report video memory".into())
    }

    /// The last answer of a quiet poll of [`Self::memory`] (re-asked at most once a
    /// second), for the AI Engine panel. Never waits, never starts the worker; `None` while no
    /// worker runs (or this runtime can't report it).
    fn memory_view(&self) -> Option<MemoryView> {
        None
    }

    /// The precision word the running worker's Whisper names its transcripts with
    /// (`f16` on a card without bf16), from that worker's `ready`; `""` for bf16, the CPU, or no
    /// worker running. The transcript cache's read guesses with it (a write takes the
    /// recognition's own). Never waits, never starts the worker.
    fn whisper_precision(&self) -> String {
        String::new()
    }

    /// `ai.chooseRuntimeFolder` / `ai.chooseModelsFolder`: write `folder` into
    /// `<config_dir>/runtime.json` (`root` / `modelsDir`) and start the worker host again with it;
    /// the file written.
    fn set_folder(&self, config_dir: &std::path::Path, which: AiFolder, folder: &std::path::Path) -> Result<std::path::PathBuf, String> {
        let _ = (config_dir, which, folder);
        Err("this AI runtime can't change its folders".into())
    }

    /// The cards and where long AI jobs run (`None`: this runtime has one worker).
    /// Never waits, never starts a worker.
    fn gpus(&self) -> Option<GpusView> {
        None
    }
}

/// Which folder [`WorkerInfo::set_folder`] sets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AiFolder {
    /// The AI runtime folder (`ort`, `cuda\bin`): `runtime.json`'s `root`.
    Runtime,
    /// The models folder: `runtime.json`'s `modelsDir`.
    Models,
}

/// A loaded model and the video memory it is taken to hold (bytes).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MemoryModel {
    pub id: String,
    pub cost: u64,
}

/// A job's measured activation peak at one frame-size bucket.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MemoryPeak {
    /// `720p`, `1080p`, `1440p`, `2160p`, `larger` or `one`.
    pub bucket: String,
    pub bytes: u64,
    pub run_ms: u64,
    pub runs: u64,
    /// The retry level jobs of this size start at (0: as asked).
    pub level: u8,
}

/// The last job retried smaller after running out of video memory.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct OomRetryView {
    /// The worker command (`upscale`).
    pub cmd: String,
    pub level: u8,
    /// What the level means (`512 px tiles`).
    pub detail: String,
    /// The retry finished.
    pub ok: bool,
    /// Seconds before the answer.
    pub ago_secs: u64,
}

/// One entry of the worker's measured cost table (a model, or a multi-model job
/// named by its ids joined by `+`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MemoryCost {
    pub id: String,
    /// What its last load took (0: not measured).
    pub weights: u64,
    pub load_ms: u64,
    /// What its last unload for room gave back in this worker process (0: not measured).
    pub resident: u64,
    pub peaks: Vec<MemoryPeak>,
}

/// The ML worker's video memory as `ai.memory` shows it. Plain types: this crate
/// knows nothing of the worker's protocol. Memory figures are bytes, absent off the GPU.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MemoryView {
    pub budget: Option<u64>,
    pub reserve: Option<u64>,
    pub free: Option<u64>,
    pub total: Option<u64>,
    pub loaded: Vec<MemoryModel>,
    pub costs: Vec<MemoryCost>,
    /// The cost table's file (`None`: kept for the worker's process only).
    pub costs_file: Option<String>,
    /// A worker is running (else the view is empty).
    pub running: bool,
    /// The worker is too old to answer `memory`.
    pub unsupported: bool,
    /// Why `reserve` is what it is (`editor peak 3.1 GB`, `budget 85 %`).
    pub reserve_why: Option<String>,
    /// The warning while the GPU's memory looks overcommitted.
    pub spill: Option<String>,
    /// The most other programs used in the last 10 minutes (bytes).
    pub others_peak: Option<u64>,
    /// Jobs retried smaller after running out of memory, and the last one.
    pub oom_retries: u64,
    pub last_oom_retry: Option<OomRetryView>,
    /// The models the worker keeps loaded for a feature in use, and who pins them.
    pub pins: Vec<PinView>,
    /// The worker's memory profile (`16 GB dedicated (CUDA)`) and the AI memory
    /// setting it follows (`automatic`, `conservative`, `generous`); `None` from an older worker.
    pub profile: Option<String>,
    pub ai_memory: Option<String>,
    /// The last job that planned more than the whole AI budget
    /// (`upscale plans 5.2 GB but this machine's AI budget is 3.2 GB (4 GB dedicated (CUDA))`).
    pub over_budget: Option<String>,
}

/// Settings ▸ Memory & CPU ▸ AI Memory (`automatic`, `conservative`, `generous`),
/// set by the engine when settings change and read by the ML worker host (each `hello` carries
/// it; a worker it starts gets it in its environment).
static AI_MEMORY: std::sync::Mutex<String> = std::sync::Mutex::new(String::new());

/// Set the AI memory setting (an unknown value reads as `automatic`).
pub fn set_ai_memory(id: &str) {
    let id = match id.trim() {
        "conservative" => "conservative",
        "generous" => "generous",
        _ => "automatic",
    };
    let mut g = AI_MEMORY.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if g.as_str() != id {
        *g = id.to_string();
    }
}

/// The AI memory setting (`automatic` until the engine sets one).
pub fn ai_memory() -> String {
    let g = AI_MEMORY.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if g.is_empty() { "automatic".to_string() } else { g.clone() }
}

/// The GPU compositor runs on an integrated adapter (its textures live in system
/// RAM): set by the compositor when it starts, read by the ML worker host for a worker it starts
/// (`EFFECTCRAFT_GPU_SHARED`, a larger editor share of RAM in its memory profile).
static GPU_SHARED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// See [`GPU_SHARED`].
pub fn set_gpu_shared(shared: bool) {
    GPU_SHARED.store(shared, std::sync::atomic::Ordering::Relaxed);
}

/// See [`GPU_SHARED`].
pub fn gpu_shared() -> bool {
    GPU_SHARED.load(std::sync::atomic::Ordering::Relaxed)
}

/// The hardware allowance the ML worker keeps to (Settings ▸ Memory & CPU ▸
/// Hardware Allowance), as the engine resolved it for this machine: bytes, a share of the card
/// when its size isn't known yet, the editor's GPU budgets, the GPU % and CPU threads. Plain
/// fields (this crate knows nothing of the worker's protocol); all `None` is Automatic.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WorkerAllowance {
    pub vram: Option<u64>,
    pub vram_permille: Option<u32>,
    pub editor_vram: Option<u64>,
    pub ram: Option<u64>,
    pub gpu_percent: Option<u8>,
    pub cpu_threads: Option<u32>,
}

static WORKER_ALLOWANCE: std::sync::Mutex<WorkerAllowance> =
    std::sync::Mutex::new(WorkerAllowance { vram: None, vram_permille: None, editor_vram: None, ram: None, gpu_percent: None, cpu_threads: None });

/// Set by the engine when the settings or the machine's facts change; the worker
/// host sends it with the worker's next `hello` and in a new worker's environment.
pub fn set_worker_allowance(a: WorkerAllowance) {
    *WORKER_ALLOWANCE.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = a;
}

/// See [`set_worker_allowance`] (Automatic until the engine sets one).
pub fn worker_allowance() -> WorkerAllowance {
    *WORKER_ALLOWANCE.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// The ML worker's device as its last `hello` named it: the GPU's name, whether it
/// runs CUDA and the card's memory. The engine's hardware facts read it (Settings ▸ Memory & CPU
/// ▸ Hardware Allowance), as the worker measured it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AiDevice {
    /// `NVIDIA GeForce RTX 5060 Ti` (`None`: the CPU).
    pub gpu: Option<String>,
    pub cuda: bool,
    pub vram_total: Option<u64>,
}

static AI_DEVICE: std::sync::Mutex<Option<AiDevice>> = std::sync::Mutex::new(None);

/// Set by the worker host when a `hello` answers.
pub fn set_ai_device(d: Option<AiDevice>) {
    *AI_DEVICE.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = d;
}

/// See [`set_ai_device`] (`None` until a worker answered).
pub fn ai_device() -> Option<AiDevice> {
    AI_DEVICE.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone()
}

/// AI Engine ▸ AI jobs GPU as the engine read it from the settings: `mode` is
/// `auto`, `primary` or `card` (then `name` and `bus` name the card).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AiJobsGpu {
    pub mode: String,
    pub name: String,
    pub bus: String,
}

static AI_JOBS_GPU: std::sync::Mutex<Option<AiJobsGpu>> = std::sync::Mutex::new(None);

/// Set by the engine when the settings are applied (`hardware::apply`).
pub fn set_ai_jobs_gpu(s: Option<AiJobsGpu>) {
    *AI_JOBS_GPU.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = s;
}

/// See [`set_ai_jobs_gpu`]; `None` until a session applied its settings (the worker
/// host then keeps every job on the primary card).
pub fn ai_jobs_gpu() -> Option<AiJobsGpu> {
    AI_JOBS_GPU.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone()
}

/// One NVIDIA card as the worker host listed it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GpuCard {
    pub name: String,
    /// PCI bus id (`00000000:05:00.0`).
    pub bus: String,
    pub uuid: String,
    pub vram_total: u64,
    /// `"7.5"`; `None`: not listed.
    pub compute_cap: Option<String>,
    /// The card the main ML worker (and the editor) use.
    pub primary: bool,
}

/// Where AI jobs run ([`WorkerInfo::gpus`]): the cards, the one long jobs go to and
/// why they don't, and the features running there now.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GpusView {
    /// The card list has been read (it is read once per session in the background).
    pub listed: bool,
    pub cards: Vec<GpuCard>,
    /// The card long AI jobs go to now (`None`: every job runs on the primary card).
    pub second: Option<GpuCard>,
    /// Why jobs stay on the primary card, or the second worker's state.
    pub state: String,
    /// The features with requests on the second card now.
    pub running: Vec<String>,
    /// The kinds of job one run of which may split across both cards.
    pub splits: Vec<String>,
}

/// The card a split job's share runs on (`0` the primary, `1` the second): set by
/// the share's thread around its requests ([`on_lane`]); the worker host sends them there.
pub type Lane = u8;

thread_local! {
    static LANE: std::cell::Cell<Option<Lane>> = const { std::cell::Cell::new(None) };
}

/// Run `f` with this thread's AI requests on `lane` (the lane before comes back
/// after, also when `f` panics in a test).
pub fn on_lane<R>(lane: Lane, f: impl FnOnce() -> R) -> R {
    struct Back(Option<Lane>);
    impl Drop for Back {
        fn drop(&mut self) {
            LANE.with(|l| l.set(self.0));
        }
    }
    let _back = Back(LANE.with(|l| l.replace(Some(lane))));
    f()
}

/// This thread's lane ([`on_lane`]); `None` outside a split.
pub fn lane() -> Option<Lane> {
    LANE.with(std::cell::Cell::get)
}

/// The editor's own GPU budgets at their defaults (bytes; 0: no GPU compositor):
/// set by the desktop app when its compositor starts, so the hardware allowance can leave them
/// room.
static EDITOR_VRAM: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// See [`EDITOR_VRAM`].
pub fn set_editor_vram(bytes: u64) {
    EDITOR_VRAM.store(bytes, std::sync::atomic::Ordering::Relaxed);
}

/// See [`EDITOR_VRAM`].
pub fn editor_vram() -> u64 {
    EDITOR_VRAM.load(std::sync::atomic::Ordering::Relaxed)
}

/// Hollistic: the editor's card as its compositor read it at startup (the NVIDIA driver or the
/// registry, before any AI worker): its name and memory. The engine's hardware facts use it until
/// the worker reports the card, so a 6 GB card's budgets are right from the first frame.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EditorCard {
    pub name: String,
    pub vram_total: u64,
}

static EDITOR_CARD: std::sync::Mutex<Option<EditorCard>> = std::sync::Mutex::new(None);

/// Hollistic: set by the desktop app when its compositor starts (see [`EditorCard`]).
pub fn set_editor_card(c: Option<EditorCard>) {
    *EDITOR_CARD.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = c;
}

/// Hollistic: see [`set_editor_card`] (`None`: no compositor, or its card's size isn't known).
pub fn editor_card() -> Option<EditorCard> {
    EDITOR_CARD.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone()
}

/// Hollistic: the share of its GPU budgets the editor keeps while an AI job runs on its card
/// (per mille of what the hardware allowance gives it; [`set_editor_yield`]).
pub const AI_YIELD_PERMILLE: u32 = 250;

/// Hollistic: how long the editor stays yielded after the last AI job on its card ended, so AI
/// frames during playback (one job a frame) don't empty and refill its caches every frame.
pub const AI_YIELD_LINGER: std::time::Duration = std::time::Duration::from_secs(5);

/// Hollistic: when the editor gives video memory to AI jobs. Pure: [`ai_gpu_job`] drives it with
/// the clock, the frontend's hook does the shrinking.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct YieldClock {
    /// AI jobs on the editor's card in flight.
    pub jobs: u32,
    /// The editor gave its memory and hasn't taken it back.
    pub yielded: bool,
    /// When the last job ended (`None`: one runs, or none ran since the editor took it back).
    pub idle_since: Option<web_time::Instant>,
}

/// Hollistic: what the frontend does after a [`YieldClock`] step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum YieldStep {
    /// Shrink the editor's GPU caches now.
    Shrink,
    /// Give the editor its budgets back.
    Restore,
}

impl YieldClock {
    /// A job starts: the editor shrinks unless it already has.
    pub fn begin(&mut self) -> Option<YieldStep> {
        self.jobs = self.jobs.saturating_add(1);
        self.idle_since = None;
        (!std::mem::replace(&mut self.yielded, true)).then_some(YieldStep::Shrink)
    }

    /// A job ended at `now`.
    pub fn end(&mut self, now: web_time::Instant) {
        self.jobs = self.jobs.saturating_sub(1);
        if self.jobs == 0 && self.yielded {
            self.idle_since = Some(now);
        }
    }

    /// At `now`: whether the editor takes its memory back ([`AI_YIELD_LINGER`] after the last job).
    pub fn tick(&mut self, now: web_time::Instant) -> Option<YieldStep> {
        let done = self.yielded && self.jobs == 0 && self.idle_since.is_some_and(|t| now.saturating_duration_since(t) >= AI_YIELD_LINGER);
        if done {
            (self.yielded, self.idle_since) = (false, None);
        }
        done.then_some(YieldStep::Restore)
    }
}

/// Hollistic: the frontend's side of the yield: `true` shrinks the editor's GPU caches, `false`
/// restores them. Called from the thread that starts or ends an AI job (or the yield's timer).
pub type YieldHook = Arc<dyn Fn(bool) + Send + Sync>;

struct YieldShared {
    clock: YieldClock,
    /// What the editor keeps while yielded (bytes; `None`: it never yields, set by the engine).
    cap: Option<u64>,
    hook: Option<YieldHook>,
    timer: bool,
}

static YIELD: std::sync::Mutex<YieldShared> =
    std::sync::Mutex::new(YieldShared { clock: YieldClock { jobs: 0, yielded: false, idle_since: None }, cap: None, hook: None, timer: false });
static YIELD_WAKE: std::sync::Condvar = std::sync::Condvar::new();

fn yield_lock() -> std::sync::MutexGuard<'static, YieldShared> {
    YIELD.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Hollistic: set by the engine when the hardware allowance is applied: what the editor keeps of
/// its GPU budgets while an AI job runs on its card (bytes; `None`: it doesn't yield: a card of 12
/// GB or more, or the AI runs on another card). Turning it off gives the memory back.
pub fn set_editor_yield(cap: Option<u64>) {
    let mut y = yield_lock();
    y.cap = cap;
    if cap.is_none() && y.clock.yielded {
        (y.clock.yielded, y.clock.idle_since) = (false, None);
        call_hook(&y, false);
    }
}

/// Hollistic: run the frontend's hook. Under the yield's lock, so a shrink and a restore never
/// swap places; the hook only touches the compositor's caches.
fn call_hook(y: &YieldShared, shrink: bool) {
    if let Some(h) = &y.hook {
        h(shrink);
    }
}

/// Hollistic: the frontend's hook ([`YieldHook`]; `None` removes it).
pub fn set_yield_hook(h: Option<YieldHook>) {
    yield_lock().hook = h;
}

/// Hollistic: what the editor keeps while it yields, as the AI worker is told (`None`: it doesn't).
pub fn editor_yield_cap() -> Option<u64> {
    yield_lock().cap
}

/// Hollistic: whether the editor has given its memory to AI jobs now.
pub fn editor_yielding() -> bool {
    yield_lock().clock.yielded
}

/// Hollistic: one AI job on the editor's card ([`ai_gpu_job`]); dropping it ends the job.
pub struct AiGpuJob {
    cap: u64,
}

impl AiGpuJob {
    /// What the editor keeps of its GPU budgets while this job runs (bytes).
    pub fn editor_cap(&self) -> u64 {
        self.cap
    }
}

impl Drop for AiGpuJob {
    fn drop(&mut self) {
        let wake = {
            let mut y = yield_lock();
            y.clock.end(web_time::Instant::now());
            y.clock.idle_since.is_some()
        };
        if wake {
            ensure_yield_timer();
            YIELD_WAKE.notify_all();
        }
    }
}

/// Hollistic: tests: the yield as if the AI jobs ended [`AI_YIELD_LINGER`] ago (the editor takes its
/// memory back now when none runs).
#[doc(hidden)]
pub fn expire_yield_for_tests() {
    let mut y = yield_lock();
    if let Some(t) = y.clock.idle_since {
        y.clock.idle_since = t.checked_sub(AI_YIELD_LINGER);
        if y.clock.tick(web_time::Instant::now()) == Some(YieldStep::Restore) {
            call_hook(&y, false);
        }
    }
}

/// Hollistic: an AI job that needs video memory on the editor's card starts: the editor shrinks
/// its GPU caches (at once, on this thread) unless it already has, and keeps them small until
/// [`AI_YIELD_LINGER`] after the last such job ends. `None` (nothing changes) when the editor doesn't
/// yield ([`set_editor_yield`]) or the AI worker said it runs on the CPU.
pub fn ai_gpu_job() -> Option<AiGpuJob> {
    if ai_device().is_some_and(|d| !d.cuda) {
        return None;
    }
    let mut y = yield_lock();
    let cap = y.cap?;
    if y.clock.begin() == Some(YieldStep::Shrink) {
        call_hook(&y, true);
    }
    Some(AiGpuJob { cap })
}

/// Hollistic: the thread that gives the editor its memory back ([`YieldClock::tick`]), started on
/// the first job's end (never on the browser, whose compositor doesn't yield).
fn ensure_yield_timer() {
    if cfg!(target_arch = "wasm32") {
        return;
    }
    {
        let mut y = yield_lock();
        if std::mem::replace(&mut y.timer, true) {
            return;
        }
    }
    let spawned = std::thread::Builder::new().name("ai-yield".into()).spawn(|| {
        let mut y = yield_lock();
        loop {
            if y.clock.tick(web_time::Instant::now()) == Some(YieldStep::Restore) {
                call_hook(&y, false);
            }
            let wait = y.clock.idle_since.map_or(std::time::Duration::from_secs(3600), |t| AI_YIELD_LINGER.saturating_sub(t.elapsed()));
            y = match YIELD_WAKE.wait_timeout(y, wait.max(std::time::Duration::from_millis(10))) {
                Ok((g, _)) => g,
                Err(e) => e.into_inner().0,
            };
        }
    });
    if spawned.is_err() {
        yield_lock().timer = false;
    }
}

/// A pinned model and the features pinning it ("Speech Studio").
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PinView {
    pub model: String,
    pub reasons: Vec<String>,
}

static WORKER_INFO: RwLock<Option<Arc<dyn WorkerInfo>>> = RwLock::new(None);

/// Install (or remove) the process-wide worker info.
pub fn set_worker_info(w: Option<Arc<dyn WorkerInfo>>) {
    match WORKER_INFO.write() {
        Ok(mut g) => *g = w,
        Err(e) => *e.into_inner() = w,
    }
}

/// The installed worker info (none in unit tests without the AI runtime).
pub fn worker_info() -> Option<Arc<dyn WorkerInfo>> {
    match WORKER_INFO.read() {
        Ok(g) => g.clone(),
        Err(e) => e.into_inner().clone(),
    }
}

#[cfg(test)]
mod tests_linked_ticket {
    use super::*;

    /// A linked ticket is cancelled once its owner's cancel source says so, and
    /// stays cancelled.
    #[test]
    fn a_linked_ticket_follows_its_cancel_source() {
        let flag = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let t = {
            let flag = flag.clone();
            Ticket::linked(RANK_UNTAGGED, move || flag.load(std::sync::atomic::Ordering::SeqCst))
        };
        assert!(t.is_export() && !t.cancelled());
        flag.store(true, std::sync::atomic::Ordering::SeqCst);
        assert!(t.cancelled());
        flag.store(false, std::sync::atomic::Ordering::SeqCst);
        assert!(t.cancelled(), "remembered");
        assert!(with_ticket(t, cancelled));
    }

    /// Pool threads run a parallel section's tasks under exactly the caller's
    /// ticket, also one that holds another job's ticket while it steals work, and none when the
    /// caller has none; the previous ticket is back afterwards.
    #[test]
    fn carry_sets_exactly_the_callers_ticket() {
        use rayon::prelude::*;
        let (viewer, other) = (Ticket::new(RANK_VIEWER), Ticket::new(rank_ahead(3)));
        let seen: Vec<bool> = with_ticket(other.clone(), || {
            let mine = Some(viewer.clone());
            (0..64).into_par_iter().map(|_| carry(mine.as_ref(), || ticket().is_some_and(|t| Arc::ptr_eq(&t, &viewer)))).collect()
        });
        assert!(seen.iter().all(|s| *s));
        assert!(with_ticket(other.clone(), || carry(None, || ticket().is_none())));
        with_ticket(other.clone(), || {
            {
                let _e = enter(Some(viewer.clone()));
                assert!(ticket().is_some_and(|t| Arc::ptr_eq(&t, &viewer)));
            }
            assert!(ticket().is_some_and(|t| Arc::ptr_eq(&t, &other)), "restored");
        });
        assert!(ticket().is_none());
    }

    /// A failure under an export's ticket counts on it, for exports and cancels
    /// it; one under a viewer frame's counts on that ticket only.
    #[test]
    fn failures_count_on_the_ticket_and_stop_only_an_export() {
        // The failure count and message are process-wide: hold the AI turn
        // (another test asserts the count doesn't move, or reads the last message).
        let _turn = crate::tests_ai::TURN.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let (export, viewer) = (Ticket::new(RANK_UNTAGGED), Ticket::new(RANK_VIEWER));
        with_ticket(viewer.clone(), || note_failure(2, "viewer"));
        assert_eq!(viewer.failures(), 2);
        assert!(!viewer.cancelled());
        let n0 = export_failures();
        with_ticket(export.clone(), || note_step_failure(1, "AI depth failed: test"));
        assert_eq!(export.failures(), 1);
        assert!(export.cancelled());
        assert!(export_failures() > n0);
        assert!(is_export(None) && is_export(Some(&export)) && !is_export(Some(&viewer)));
    }

    /// A failure under a one-off render's ticket counts on it and cancels it (its
    /// layers aren't kept) but moves no export's count or message; [`locally`] keeps a ticket the
    /// thread already has.
    #[test]
    fn a_local_tickets_failure_stops_no_export() {
        let _turn = crate::tests_ai::TURN.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let (n0, why0) = (export_failures(), last_failure());
        let local = Ticket::local();
        assert!(local.is_export() && local.is_local() && !Ticket::new(RANK_UNTAGGED).is_local());
        with_ticket(local.clone(), || {
            note_step_failure(1, "AI depth failed: 3354");
            assert!(failed());
        });
        assert_eq!(local.failures(), 1);
        assert!(local.cancelled(), "the first failure ends its other AI waits");
        assert_eq!((export_failures(), last_failure()), (n0, why0), "no export stops");
        assert!(locally(|| ticket().is_some_and(|t| t.is_local())));
        let viewer = Ticket::new(RANK_VIEWER);
        assert!(with_ticket(viewer.clone(), || locally(|| ticket().is_some_and(|t| Arc::ptr_eq(&t, &viewer)))), "kept");
    }

    /// A ticket keeps its first failure's message, whatever its kind; a local one's
    /// still moves no export's message.
    #[test]
    fn a_ticket_keeps_its_first_failures_message() {
        let _turn = crate::tests_ai::TURN.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let why0 = last_failure();
        let local = Ticket::local();
        assert_eq!(local.first_failure(), None);
        with_ticket(local.clone(), || {
            note_step_failure(1, "AI Depth Map: first");
            note_failure(1, "AI frames: second");
        });
        assert_eq!(local.first_failure().as_deref(), Some("AI Depth Map: first"));
        assert_eq!(frame_warning(&local).as_deref(), Some("AI Depth Map: first; the frame was rendered without it"));
        assert_eq!(last_failure(), why0, "a local ticket's message moves no export's");
        let viewer = Ticket::new(RANK_VIEWER);
        with_ticket(viewer.clone(), || note_failure(1, "viewer"));
        assert_eq!(viewer.first_failure().as_deref(), Some("viewer"));
        assert_eq!(frame_warning(&Ticket::local()), None);
    }

    /// An analysis's frames render under its one ticket on every thread (a
    /// parallel section's too); one started under a ticket keeps it.
    #[test]
    fn an_analysis_renders_its_frames_under_one_ticket() {
        use rayon::prelude::*;
        let a = Analysis::new("test");
        assert!(a.ticket().is_local());
        let all: Vec<bool> = (0..32).into_par_iter().map(|_| a.run(|| ticket().is_some_and(|t| Arc::ptr_eq(&t, a.ticket())))).collect();
        assert!(all.iter().all(|s| *s));
        assert!(ticket().is_none(), "nothing left on the caller's thread");
        let export = Ticket::new(RANK_UNTAGGED);
        let kept = with_ticket(export.clone(), || Analysis::new("nested").ticket().clone());
        assert!(Arc::ptr_eq(&kept, &export));
    }
}

/// Hollistic: the editor yields video memory to AI jobs on its card.
#[cfg(test)]
mod tests_yield {
    use super::*;
    use std::sync::atomic::{AtomicU32, Ordering};
    use web_time::{Duration, Instant};

    /// The editor shrinks once for overlapping jobs, stays small while jobs follow each other
    /// (AI frames during playback), and takes its memory back only after the linger.
    #[test]
    fn the_editor_shrinks_once_and_restores_after_the_linger() {
        let t0 = Instant::now();
        let mut c = YieldClock::default();
        assert_eq!(c.begin(), Some(YieldStep::Shrink));
        assert_eq!(c.begin(), None, "a second job: already small");
        c.end(t0);
        assert_eq!(c.tick(t0 + AI_YIELD_LINGER * 2), None, "one job still runs");
        c.end(t0 + Duration::from_secs(1));
        assert_eq!(c.tick(t0 + Duration::from_secs(2)), None, "within the linger");
        // The next frame's job comes before the linger: no restore, no second shrink.
        assert_eq!(c.begin(), None);
        c.end(t0 + Duration::from_secs(3));
        assert_eq!(c.tick(t0 + Duration::from_secs(3) + AI_YIELD_LINGER - Duration::from_millis(1)), None);
        assert_eq!(c.tick(t0 + Duration::from_secs(3) + AI_YIELD_LINGER), Some(YieldStep::Restore));
        assert_eq!(c, YieldClock::default(), "back to the start");
        assert_eq!(c.tick(t0 + AI_YIELD_LINGER * 10), None, "nothing to restore twice");
        // An unmatched end never underflows.
        c.end(t0);
        assert_eq!(c.jobs, 0);
        assert_eq!(c.begin(), Some(YieldStep::Shrink));
    }

    /// The global path: no cap, no yield; a cap shrinks through the hook at the first job, and
    /// turning yielding off gives the memory back at once.
    #[test]
    fn jobs_drive_the_hook_only_when_the_editor_yields() {
        static SHRINKS: AtomicU32 = AtomicU32::new(0);
        static RESTORES: AtomicU32 = AtomicU32::new(0);
        set_yield_hook(Some(Arc::new(|shrink| {
            (if shrink { &SHRINKS } else { &RESTORES }).fetch_add(1, Ordering::SeqCst);
        })));
        set_editor_yield(None);
        assert!(ai_gpu_job().is_none(), "a big card: the editor doesn't yield");
        set_editor_yield(Some(300 << 20));
        let a = ai_gpu_job().expect("a small card yields");
        assert_eq!(a.editor_cap(), 300 << 20);
        let b = ai_gpu_job().expect("a second job");
        assert_eq!((SHRINKS.load(Ordering::SeqCst), RESTORES.load(Ordering::SeqCst)), (1, 0));
        assert!(editor_yielding());
        drop((a, b));
        assert!(editor_yielding(), "the linger keeps it small");
        expire_yield_for_tests();
        assert_eq!(RESTORES.load(Ordering::SeqCst), 1);
        assert!(!editor_yielding());
        let c = ai_gpu_job().expect("yields again");
        assert_eq!(SHRINKS.load(Ordering::SeqCst), 2);
        set_editor_yield(None);
        assert_eq!(RESTORES.load(Ordering::SeqCst), 2, "turning it off restores at once");
        drop(c);
        set_yield_hook(None);
    }
}

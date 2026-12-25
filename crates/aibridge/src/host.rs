//! The interpolator renderers call for Frame Blending ▸ AI, over the ML worker.
//!
//! One worker thread talks to the process-wide [`MlHost`] (`interp`; frames as float16 files in
//! the folder the app and the worker share, [`MlHost::scratch_dir`]). Render threads queue
//! requests and wait; the thread prefers a request for the pair it just ran, so the fractions
//! of one pair run back to back. The worker keeps the last frames it was sent by id
//! ([`effectcraft_render::ai::FrameInterpolator::interpolate_frames`]): consecutive pairs of a
//! sequence send one new frame, further fractions of a pair none; this host mirrors which ids
//! the worker holds and resends both frames when the worker answers `miss` (it restarted or
//! unloaded). Every wait is bounded:
//!
//! - the thread gives the worker [`START_TIMEOUT`] to start and answer `hello`, and every
//!   `interp` its own timeout ([`FIRST_TIMEOUT`] for the first frame of a model and size, which
//!   loads the model and picks the convolution algorithms, [`FRAME_TIMEOUT`] after that); a
//!   worker that can't run AI frames (no exe, DLLs or ONNX Runtime missing, the model not
//!   installed) turns the state to Error and frames fall back to Pixel Motion;
//! - a render thread waits at most [`START_WAIT`] for a host that is still starting (then its
//!   frame, and every frame until the host is ready, falls back to Pixel Motion at once), and
//!   gives up on a request stuck past its own timeout.
//!
//! "falls back" above means the frame failed: nothing stands in for it (no Pixel
//! Motion). The renderer holds the nearest frame and every failure goes to
//! `effectcraft_render::ai::note_failure` (`Shared::failed`), which stops an export.
//!
//! The fingerprint (model + settings + an epoch) moves whenever the host's state changes the
//! pixels a request gets (an error, the host becoming ready after frames fell back while it
//! started, a request that took too long), so frames cached with a fallback never stand in for
//! AI frames. A failed frame is never cached as AI by the renderer either.
//!
//! Several timesteps of one pair (Pixel Motion Blur's samples over AI
//! frames, [`FrameInterpolator::interpolate_many`]) go to the worker as one `interp` request
//! (at most [`MAX_BATCH`] timesteps each), one output file per timestep.
//!
//! A request waiting in the worker behind a long job (Auto Captions, Generate
//! Takes) hears from it every 5 s (queued heartbeats): every progress event refreshes the
//! in-flight request's age, so the render thread's guard measures silence, not total time, and an
//! export's wait (no [`Ticket`]) is capped by silence ([`WAIT_CAP`]) and at most
//! [`EXPORT_WAIT_CAP`] in total. A frame job cancelled while its request is in the worker cancels
//! it there; that is no failure ([`Reply::Cancelled`]).
//!
//! AI frames themselves are cached by the
//! [`identity`](FrameInterpolator::identity) (the settings that change their pixels), so a
//! fallback doesn't send every cached AI frame through the model again; the fingerprint is also
//! salted per process (as the footage processor's), so composites cached on disk with a fallback
//! never pass as AI in a later session.
//!
//! While AI frames run, the models they use are pinned in the worker ("AI
//! frames", [`MlHost::pin_guard`]): another AI job's room never unloads them between frames. The
//! pin goes at the idle unload (or when the host fails).
//!
//! per-request options ([`InterpOpts`], Flow Retime's Neural Model and Hold at
//! Cuts): a request's model goes to the worker instead of the AI Engine's, and its cut guard
//! replaces the AI Engine's threshold (On: that threshold, or [`CUT_GUARD_ON`] when it is off;
//! Off: none). [`FrameInterpolator::identity_with`] is the identity those settings would have, so
//! it equals [`FrameInterpolator::identity`] for the AI Engine's own (Frame Blending ▸ AI's keys)
//! and differs for another model or threshold. A model that isn't installed fails that request
//! only; the host keeps running for the others.

use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, SyncSender, sync_channel};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use effectcraft_ml_protocol::{Command, ErrorKind, InterpParams, InterpReply};
use effectcraft_raster::Image;
use effectcraft_raster::cuts;
use effectcraft_render::ai::{FrameInterpolator, InterpOpts, Near, Ticket, set_interpolator};

use crate::worker::{MlError, MlHost, PinGuard};
use crate::{AiSettings, State, Status, pixels};

/// The reason AI frames pin their models under.
pub const PIN_REASON: &str = "AI frames";

/// AI frames pin the models they used in the last minute, not every model they ever
/// ran (pinned models are never unloaded for room: a Neural Model change left the old one's
/// memory unavailable to other jobs until the idle unload).
const PIN_RECENT: Duration = Duration::from_secs(60);

/// `id` was just used at `now` (noted for [`pinned_now`]).
fn note_used(stamps: &mut Vec<(String, Instant)>, id: &str, now: Instant) {
    match stamps.iter_mut().find(|(m, _)| m == id) {
        Some(s) => s.1 = now,
        None => stamps.push((id.to_string(), now)),
    }
}

/// The ids used within `recent` of `now`, in the order they were first used.
fn pinned_now(stamps: &[(String, Instant)], now: Instant, recent: Duration) -> Vec<String> {
    stamps.iter().filter(|(_, at)| now.saturating_duration_since(*at) <= recent).map(|(m, _)| m.clone()).collect()
}

/// Frames the worker keeps by id (its `interp::KEPT`; fewer of large frames, which it keeps
/// within a byte budget: a frame it dropped answers `miss` and is sent again).
const KEPT: usize = 8;
/// Starting the worker and its `hello`.
const START_TIMEOUT: Duration = Duration::from_secs(120);
/// The first frame of a model at a size: loading the model and picking the convolution
/// algorithms (a model download is a separate, explicit step).
const FIRST_TIMEOUT: Duration = Duration::from_secs(120);
/// Any later frame.
const FRAME_TIMEOUT: Duration = Duration::from_secs(30);
/// How long a render thread waits for a host that is starting before its frame falls back to
/// Pixel Motion.
const START_WAIT: Duration = Duration::from_secs(120);
/// Grace on top of a request's own timeout before a render thread gives up on it.
const SLACK: Duration = Duration::from_secs(10);
/// No render thread ever waits longer than this for one frame. an export's
/// render thread (no [`Ticket`]): this long without word from the worker.
const WAIT_CAP: Duration = Duration::from_secs(300);
/// An export's longest wait for one frame while the worker keeps answering (the
/// speech requests' quiet timeout).
const EXPORT_WAIT_CAP: Duration = Duration::from_secs(30 * 60);
/// How often a waiting render thread looks at the host.
const WAIT_TICK: Duration = Duration::from_millis(100);
/// Worker deaths in a row before AI frames stop (Error) instead of restarting it.
const MAX_DEATHS: u32 = 3;
/// Timesteps per batched request.
pub const MAX_BATCH: usize = 16;
/// The scene-cut guard with neighbouring frames: a pair is a cut when it is this many
/// times as different as the pairs next to it ([`Shared::is_cut`])…
const CUT_PEAK: f32 = 1.5;
/// …or more different than this many times the threshold.
const CUT_CEILING: f32 = 1.6;

/// Hold at Cuts ▸ On's threshold while the AI Engine's guard is off (its default).
pub const CUT_GUARD_ON: f32 = 0.35;

/// The options of Frame Blending ▸ AI's requests (the AI Engine's settings).
static ENGINE_OPTS: InterpOpts = InterpOpts { model: None, cut_guard: None, flow: None };

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    match m.lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    }
}

static CURRENT: Mutex<Option<Arc<Interp>>> = Mutex::new(None);
static INSTALLS: AtomicU64 = AtomicU64::new(0);

pub fn install(settings: AiSettings) {
    let interp = Arc::new(Interp::new(settings, None));
    set_interpolator(Some(interp.clone()));
    *lock(&CURRENT) = Some(interp);
}

pub fn uninstall() {
    set_interpolator(None);
    *lock(&CURRENT) = None;
}

pub fn status() -> Status {
    match lock(&CURRENT).as_ref() {
        Some(i) => lock(&i.shared.status).clone(),
        None => Status::default(),
    }
}

pub fn settings() -> Option<AiSettings> {
    lock(&CURRENT).as_ref().map(|i| i.shared.settings.clone())
}

/// AI frames waiting in the installed interpolator's queue (not the one it is
/// working on), for the AI queue view.
pub(crate) fn waiting() -> usize {
    lock(&CURRENT).as_ref().map_or(0, |i| lock(&i.shared.queue).jobs.len())
}

enum Reply {
    /// float16 frame bytes, one per timestep.
    Done(Vec<Vec<u8>>),
    /// The worker no longer holds a frame that wasn't sent: send both.
    Miss,
    Failed,
    /// The frame job was cancelled before its request ran: no AI frame, and nothing
    /// about the host changed.
    Cancelled,
}

struct Job {
    /// Unique per request (withdrawing a request the render thread gave up on).
    seq: u64,
    /// The frame job's place in line ([`Ticket`]; `None`: not a viewer frame job).
    ticket: Option<Arc<Ticket>>,
    pair: u64,
    /// The frames' ids (0: none; such a frame is always sent).
    keys: [u64; 2],
    w: u32,
    h: u32,
    c: usize,
    /// The timesteps (one or a batch).
    ts: Vec<f32>,
    /// The request's own model (`None`: the AI Engine's).
    model: Option<String>,
    /// The frames to send (encoded); `None` when the worker holds that id.
    frames: [Option<Vec<u8>>; 2],
    reply: SyncSender<Reply>,
}

#[derive(Default)]
struct Queue {
    jobs: VecDeque<Job>,
    /// Mirror of the frame ids the worker holds, oldest first.
    held: VecDeque<u64>,
    /// The pair of the last request served.
    last: u64,
    /// The frame ids of the last request served.
    last_keys: [u64; 2],
    /// The request the thread runs now, since when, and its timeout. "since
    /// when" moves with every progress event about it (the last word about it).
    running: Option<(u64, Instant, Duration)>,
    /// The last word from the worker about any request (one picked, a progress
    /// event, an answer).
    heard: Option<Instant>,
}

/// The timeouts (the constants; tests scale them down).
#[derive(Clone, Copy, Debug)]
struct Limits {
    first: Duration,
    frame: Duration,
    start_wait: Duration,
    slack: Duration,
    wait_cap: Duration,
    export_cap: Duration,
    /// How often a lasting exchange-file error moves the epoch ([`crate::process::FileRetry`]).
    file_retry: Duration,
    /// How long a model stays pinned after the frames last used it.
    pin_recent: Duration,
}

impl Default for Limits {
    fn default() -> Limits {
        Limits {
            first: FIRST_TIMEOUT,
            frame: FRAME_TIMEOUT,
            start_wait: START_WAIT,
            slack: SLACK,
            wait_cap: WAIT_CAP,
            export_cap: EXPORT_WAIT_CAP,
            file_retry: crate::process::FILE_RETRY,
            pin_recent: PIN_RECENT,
        }
    }
}

impl Queue {
    /// Note that the worker now holds `key` (its `Frames::put`).
    fn hold(&mut self, key: u64) {
        if key == 0 {
            return;
        }
        self.held.retain(|&k| k != key);
        self.held.push_back(key);
        while self.held.len() > KEPT {
            self.held.pop_front();
        }
    }
}

struct Shared {
    settings: AiSettings,
    /// The worker host; `None`: the process-wide one, looked up when needed.
    host: Option<Arc<MlHost>>,
    /// Settings and install identity, salted per process (`session_salt`:
    /// a composite cached on disk with a fallback, under the fingerprint before the fallback
    /// moved it, never passes as AI in a later session, whose fingerprint would otherwise start
    /// at the same value).
    salt: u64,
    /// [`FrameInterpolator::identity`]: the settings that change an AI
    /// frame's pixels only (not the install, the session or the epoch), so cached AI frames
    /// survive a fallback, a Restart and a new session.
    identity: u64,
    /// Install number: names this host's frame files (a replaced host may still be finishing).
    install: u64,
    epoch: AtomicU64,
    /// A frame fell back to Pixel Motion while the host was starting: becoming ready moves the
    /// epoch (and, until then, frames fall back without waiting).
    start_fallback: AtomicBool,
    seqs: AtomicU64,
    stop: AtomicBool,
    queue: Mutex<Queue>,
    wake: Condvar,
    status: Mutex<Status>,
    /// Scene-cut verdicts per pair.
    cuts: Mutex<HashMap<u64, bool>>,
    /// The last verdict per pair by the renderer's ids ([`Shared::verdict_key`]),
    /// for [`FrameInterpolator::cut_verdict`] (the depth after a Neural Flow Retime).
    verdicts: Mutex<HashMap<u64, bool>>,
    /// Scene-cut signatures of the last frames, by frame id (consecutive pairs share a frame).
    signatures: Mutex<VecDeque<(u64, Arc<cuts::Signature>)>>,
    limits: Limits,
    /// Paces the epoch moves of exchange-file errors ([`file_failed`]).
    file_retry: crate::process::FileRetry,
}

impl Shared {
    fn state(&self) -> State {
        lock(&self.status).state.clone()
    }

    fn set_state(&self, s: State) {
        let mut st = lock(&self.status);
        let ready = matches!(s, State::Ready) && self.start_fallback.swap(false, Ordering::SeqCst);
        let pixels_change = ready || matches!(s, State::Error(_)) != matches!(st.state, State::Error(_));
        st.state = s;
        if pixels_change {
            self.epoch.fetch_add(1, Ordering::SeqCst);
        }
    }

    /// `n` AI frames failed (no Pixel Motion stands in): counted in the status and
    /// reported to the renderer (`effectcraft_render::ai::note_failure`), with why: the host's
    /// error, else the last frame error, else the host not answering in time.
    fn failed(&self, n: u64) {
        let mut st = lock(&self.status);
        st.fallbacks += n;
        let why = match &st.state {
            State::Error(m) => m.clone(),
            State::Off => "AI frames are turned off (Help > AI Add-ons > Details for experts > Defaults)".to_string(),
            State::Idle | State::Starting => "the frame engine didn't start in time".to_string(),
            State::Ready if !st.last_error.is_empty() => st.last_error.clone(),
            State::Ready => "the frame engine didn't answer in time".to_string(),
        };
        drop(st);
        effectcraft_render::ai::note_failure(n, &why);
    }

    fn fail(&self, why: String) {
        log::warn!("AI frame blending: {why}");
        self.set_state(State::Error(why));
        let mut q = lock(&self.queue);
        q.held.clear();
        for j in q.jobs.drain(..) {
            let _ = j.reply.send(Reply::Failed);
        }
    }

    /// A frame falls back because the host is still starting: the host becoming ready moves the
    /// epoch. If it became ready since the caller looked at the state, its `set_state` may
    /// already have passed, so move the epoch here (else the fallback would be cached under the
    /// AI fingerprint).
    fn note_start_fallback(&self) {
        self.start_fallback.store(true, Ordering::SeqCst);
        if !matches!(self.state(), State::Idle | State::Starting) && self.start_fallback.swap(false, Ordering::SeqCst) {
            self.epoch.fetch_add(1, Ordering::SeqCst);
        }
    }

    /// Wait for the reply to request `seq`, bounded (see the module docs). `None`: fall back.
    /// A request of a cancelled frame job ([`Ticket::cancel`]) that hasn't started
    /// leaves the queue ([`Reply::Cancelled`]); one the worker runs already is waited for.
    fn wait(&self, seq: u64, rx: &Receiver<Reply>, ticket: Option<&Ticket>) -> Option<Reply> {
        let t0 = Instant::now();
        let lim = self.limits;
        let tick = if ticket.is_some() { WAIT_TICK / 4 } else { WAIT_TICK };
        loop {
            match rx.recv_timeout(tick) {
                Ok(r) => return Some(r),
                Err(RecvTimeoutError::Disconnected) => return None,
                Err(RecvTimeoutError::Timeout) => {}
            }
            let state = self.state();
            let mut q = lock(&self.queue);
            if ticket.is_some_and(Ticket::cancelled) && q.jobs.iter().any(|j| j.seq == seq) {
                q.jobs.retain(|j| j.seq != seq);
                log::debug!(target: "effectcraft::prefetch", "interp request {seq} withdrawn (its frame was cancelled)");
                return Some(Reply::Cancelled);
            }
            let (give_up, anomaly) = match state {
                State::Idle | State::Starting => {
                    let late = t0.elapsed() > lim.start_wait;
                    if late {
                        self.note_start_fallback();
                    }
                    (late, false)
                }
                State::Ready => {
                    // Requests time out on their own; this only guards against a lost one.
                    let stuck = q.running.is_some_and(|(_, at, limit)| at.elapsed() > limit + lim.slack);
                    // An export waits while the worker keeps answering.
                    // An export's ticket waits as no ticket does.
                    let capped = if effectcraft_render::ai::is_export(ticket) {
                        q.heard.map_or(t0, |h| h.max(t0)).elapsed() > lim.wait_cap || t0.elapsed() > lim.export_cap
                    } else {
                        t0.elapsed() > lim.wait_cap
                    };
                    (stuck || capped, true)
                }
                State::Off | State::Error(_) => (true, false),
            };
            if give_up {
                q.jobs.retain(|j| j.seq != seq);
                drop(q);
                if anomaly {
                    log::warn!("AI frame blending: a frame took too long; it failed");
                    self.epoch.fetch_add(1, Ordering::SeqCst);
                }
                return None;
            }
        }
    }

    /// Whether `a` → `b` crosses a scene cut (verdicts kept per pair, signatures per frame id;
    /// the two signatures are computed side by side). a verdict is kept per
    /// pair and frame keys (which digest the pixels), so a pair whose frames changed (a file
    /// replaced and reloaded) is judged again instead of keeping its old verdict.
    ///
    /// With the neighbouring frames ([`Near`]), a pair over the threshold but below
    /// [`CUT_CEILING`] times it is a cut only when it is [`CUT_PEAK`] times as different as the
    /// pairs next to it: fast motion (an animation character's hair whipping between two drawings)
    /// scored 0.36–0.43, over the default 0.35, and froze for a frame, while its neighbours
    /// scored 0.27–0.36; a hard cut (0.62) stands out.
    ///
    /// At threshold `threshold` (the AI Engine's, or a request's Hold at Cuts);
    /// verdicts are kept per threshold.
    fn is_cut_at(&self, threshold: f32, pair: u64, keys: [u64; 2], a: &Image, b: &Image, near: Option<&Near<'_>>) -> bool {
        let pair = if pair == 0 {
            0
        } else {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            (pair, keys, near.is_some()).hash(&mut h);
            // The AI Engine's threshold keeps the keys it had.
            if threshold.to_bits() != self.settings.cut_threshold.to_bits() {
                threshold.to_bits().hash(&mut h);
            }
            h.finish().max(1)
        };
        if pair != 0
            && let Some(&c) = lock(&self.cuts).get(&pair)
        {
            return c;
        }
        let kept = |k: u64| if k == 0 { None } else { lock(&self.signatures).iter().find(|(id, _)| *id == k).map(|(_, s)| s.clone()) };
        let sig = |k: u64, img: &Image| kept(k).unwrap_or_else(|| Arc::new(cuts::signature(img)));
        let (sa, sb) = rayon::join(|| sig(keys[0], a), || sig(keys[1], b));
        {
            let mut m = lock(&self.signatures);
            for (k, s) in [(keys[0], &sa), (keys[1], &sb)] {
                if k != 0 && !m.iter().any(|(id, _)| *id == k) {
                    m.push_back((k, s.clone()));
                }
            }
            while m.len() > 2 * KEPT {
                m.pop_front();
            }
        }
        let d = cuts::dissimilarity(&sa, &sb);
        let mut c = d > threshold;
        if c && d <= threshold * CUT_CEILING
            && let Some(near) = near
        {
            let before = (near.before)().map(|(_, img)| cuts::dissimilarity(&cuts::signature(&img), &sa));
            let after = (near.after)().map(|(_, img)| cuts::dissimilarity(&sb, &cuts::signature(&img)));
            let local = before.into_iter().chain(after).fold(0.0f32, f32::max);
            if local > 0.0 && d < CUT_PEAK * local {
                c = false;
            }
        }
        if pair != 0 {
            let mut m = lock(&self.cuts);
            if m.len() > 8192 {
                m.clear();
            }
            m.insert(pair, c);
        }
        c
    }

    /// The key of pair `pair`'s verdict at `threshold` by the renderer's frame ids
    /// `frames` (before the pixel digests [`frame_key`] adds), with or without the frames on each
    /// side (`near`); 0: no pair id.
    fn verdict_key(threshold: f32, pair: u64, frames: [u64; 2], near: bool) -> u64 {
        use std::hash::{Hash, Hasher};
        if pair == 0 {
            return 0;
        }
        let mut h = std::collections::hash_map::DefaultHasher::new();
        (0x3362_c0de_u64, pair, frames, near, threshold.to_bits()).hash(&mut h);
        h.finish().max(1)
    }

    /// Keep verdict `cut` of a request (the latest one wins: a replaced file's
    /// pair is judged again by the next request).
    fn note_verdict(&self, threshold: f32, pair: u64, frames: [u64; 2], near: bool, cut: bool) {
        let k = Shared::verdict_key(threshold, pair, frames, near);
        if k == 0 {
            return;
        }
        let mut m = lock(&self.verdicts);
        if m.len() > 8192 {
            m.clear();
        }
        m.insert(k, cut);
    }

    /// The scene-cut threshold of a request with `opts` (0: no guard).
    fn threshold(&self, opts: &InterpOpts) -> f32 {
        let own = self.settings.cut_threshold;
        match opts.cut_guard {
            None => own,
            Some(true) if own > 0.0 => own,
            Some(true) => CUT_GUARD_ON,
            Some(false) => 0.0,
        }
    }

    /// The model a request with `opts` sends when it isn't the AI Engine's. Lite:
    /// a model the worker no longer has (an old project's GMFSS Fortuna) runs the AI Engine's.
    fn own_model(&self, opts: &InterpOpts) -> Option<String> {
        opts.model.as_ref().filter(|m| **m != self.settings.model && !crate::RETIRED_MODELS.contains(&m.as_str())).cloned()
    }

    /// [`FrameInterpolator::identity_with`]: the identity of the settings a
    /// request with `opts` runs with (the AI Engine's own: [`Shared::identity`]). a flow of
    /// ours (`InterpOpts::flow`) no longer changes it: only GMFSS Fortuna synthesised on one.
    fn identity_with(&self, opts: &InterpOpts) -> u64 {
        self.identity_of_settings(opts)
    }

    fn identity_of_settings(&self, opts: &InterpOpts) -> u64 {
        let threshold = self.threshold(opts);
        let model = self.own_model(opts);
        if model.is_none() && threshold.to_bits() == self.settings.cut_threshold.to_bits() {
            return self.identity;
        }
        let s = AiSettings { model: model.unwrap_or_else(|| self.settings.model.clone()), cut_threshold: threshold, ..self.settings.clone() };
        identity_of(&s)
    }

    /// [`Shared::is_cut_at`] at the AI Engine's threshold (the tests' name for it).
    #[cfg(test)]
    fn is_cut(&self, pair: u64, keys: [u64; 2], a: &Image, b: &Image, near: Option<&Near<'_>>) -> bool {
        self.is_cut_at(self.settings.cut_threshold, pair, keys, a, b, near)
    }

    /// The worker host: the one given, else the process-wide one (installed by the app and the
    /// CLI at start-up; installed here from the usual places when it isn't yet).
    fn host(&self) -> Arc<MlHost> {
        match &self.host {
            Some(h) => h.clone(),
            None => MlHost::global().unwrap_or_else(|| MlHost::ensure_installed(None)),
        }
    }
}

pub struct Interp {
    shared: Arc<Shared>,
}

/// [`Shared::identity`] of settings `s` (as [`Interp::with_limits`] computes it).
fn identity_of(s: &AiSettings) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    (0x00a1_1de7_u64, s.pixel_identity()).hash(&mut h);
    h.finish()
}

impl Interp {
    /// An interpolator over `host` (`None`: the process-wide worker host).
    pub(crate) fn new(settings: AiSettings, host: Option<Arc<MlHost>>) -> Interp {
        Interp::with_limits(settings, host, Limits::default())
    }

    fn with_limits(settings: AiSettings, host: Option<Arc<MlHost>>, limits: Limits) -> Interp {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        let install = INSTALLS.fetch_add(1, Ordering::SeqCst);
        (0x00a1_1de7_u64, settings.pixel_identity()).hash(&mut h);
        let identity = h.finish();
        (crate::process::session_salt(), install).hash(&mut h);
        let state = if settings.enabled { State::Idle } else { State::Off };
        let log = host.clone().or_else(MlHost::global).map(|h| h.runtime().logs_dir.join("ml-worker.log")).unwrap_or_default();
        let shared = Arc::new(Shared {
            salt: h.finish(),
            identity,
            install,
            host,
            epoch: AtomicU64::new(0),
            start_fallback: AtomicBool::new(false),
            seqs: AtomicU64::new(1),
            stop: AtomicBool::new(false),
            queue: Mutex::new(Queue::default()),
            wake: Condvar::new(),
            status: Mutex::new(Status { state: state.clone(), log, ..Status::default() }),
            cuts: Mutex::new(HashMap::new()),
            verdicts: Mutex::new(HashMap::new()),
            signatures: Mutex::new(VecDeque::new()),
            settings,
            file_retry: crate::process::FileRetry::new(limits.file_retry),
            limits,
        });
        if state == State::Idle {
            let sh = shared.clone();
            if let Err(e) = std::thread::Builder::new().name("ai-host".into()).spawn(move || worker(sh)) {
                shared.fail(format!("could not start the AI thread: {e}"));
            }
        }
        Interp { shared }
    }
}

impl Drop for Interp {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::SeqCst);
        self.shared.wake.notify_all();
    }
}

impl FrameInterpolator for Interp {
    fn fingerprint(&self) -> u64 {
        // A file error's owed move.
        if self.shared.file_retry.due() {
            self.shared.epoch.fetch_add(1, Ordering::SeqCst);
        }
        self.shared.salt ^ self.shared.epoch.load(Ordering::SeqCst).wrapping_mul(0x9e37_79b9_7f4a_7c15)
    }

    fn identity(&self) -> u64 {
        self.shared.identity
    }

    fn on_draft(&self) -> bool {
        self.shared.settings.scrub
    }

    /// The AI Engine's interpolation model.
    fn model(&self) -> Option<String> {
        Some(self.shared.settings.model.clone())
    }

    fn interpolate(&self, pair: u64, a: &Image, b: &Image, t: f32) -> Option<Image> {
        self.interpolate_frames(pair, [0, 0], a, b, t)
    }

    fn interpolate_frames(&self, pair: u64, keys: [u64; 2], a: &Image, b: &Image, t: f32) -> Option<Image> {
        self.batch(pair, keys, a, b, &[t], None, &ENGINE_OPTS).and_then(|mut v| v.pop())
    }

    fn interpolate_near(&self, pair: u64, keys: [u64; 2], a: &Image, b: &Image, t: f32, near: &Near<'_>) -> Option<Image> {
        self.batch(pair, keys, a, b, &[t], Some(near), &ENGINE_OPTS).and_then(|mut v| v.pop())
    }

    /// One request per [`MAX_BATCH`] timesteps.
    fn interpolate_many(&self, pair: u64, keys: [u64; 2], a: &Image, b: &Image, ts: &[f32]) -> Vec<Option<Image>> {
        self.many(pair, keys, a, b, ts, None, &ENGINE_OPTS)
    }

    fn interpolate_many_near(&self, pair: u64, keys: [u64; 2], a: &Image, b: &Image, ts: &[f32], near: &Near<'_>) -> Vec<Option<Image>> {
        self.many(pair, keys, a, b, ts, Some(near), &ENGINE_OPTS)
    }

    /// The identity of the settings a request with `opts` runs with.
    fn identity_with(&self, opts: &InterpOpts) -> u64 {
        self.shared.identity_with(opts)
    }

    /// The AI Engine's scene-cut threshold (0: off).
    fn cut_threshold(&self) -> Option<f32> {
        let t = self.shared.settings.cut_threshold;
        (t.is_finite() && t > 0.0).then_some(t)
    }

    /// The verdict the last request of the pair got at `opts`' threshold; no guard:
    /// never a cut.
    fn cut_verdict(&self, pair: u64, frames: [u64; 2], near: bool, opts: &InterpOpts) -> Option<bool> {
        let threshold = self.shared.threshold(opts);
        if !threshold.is_finite() || threshold <= 0.0 {
            return Some(false);
        }
        lock(&self.shared.verdicts).get(&Shared::verdict_key(threshold, pair, frames, near)).copied()
    }

    /// No request ran for the pair (its in-between came from the stash, the blend
    /// cache or the disk tier): the scene-cut test a request runs (`is_cut_at` on the keys it
    /// sends, at its threshold, with the frames on each side), on the CPU, kept as the pair's
    /// verdict. The model is never asked. `None`: frames a request would refuse.
    fn judge_cut(&self, pair: u64, frames: [u64; 2], a: &Image, b: &Image, near: Option<&Near<'_>>, opts: &InterpOpts) -> Option<bool> {
        if let Some(kept) = self.cut_verdict(pair, frames, near.is_some(), opts) {
            return Some(kept);
        }
        if a.width != b.width || a.height != b.height || a.is_empty() {
            return None;
        }
        let sh = &self.shared;
        let threshold = sh.threshold(opts);
        let (keys, _) = sent_keys(frames, a, b);
        let cut = sh.is_cut_at(threshold, pair, keys, a, b, near);
        sh.note_verdict(threshold, pair, frames, near.is_some(), cut);
        Some(cut)
    }

    /// One in-between with the request's own model and cut guard.
    fn interpolate_with(&self, pair: u64, keys: [u64; 2], a: &Image, b: &Image, t: f32, near: Option<&Near<'_>>, opts: &InterpOpts) -> Option<Image> {
        self.batch(pair, keys, a, b, &[t], near, opts).and_then(|mut v| v.pop())
    }

    /// [`FrameInterpolator::interpolate_many_near`] with the request's options.
    fn interpolate_many_with(&self, pair: u64, keys: [u64; 2], a: &Image, b: &Image, ts: &[f32], near: &Near<'_>, opts: &InterpOpts) -> Vec<Option<Image>> {
        self.many(pair, keys, a, b, ts, Some(near), opts)
    }
}

impl Interp {
    /// [`FrameInterpolator::interpolate_many`]: one request per [`MAX_BATCH`] timesteps.
    #[allow(clippy::too_many_arguments)]
    fn many(&self, pair: u64, keys: [u64; 2], a: &Image, b: &Image, ts: &[f32], near: Option<&Near<'_>>, opts: &InterpOpts) -> Vec<Option<Image>> {
        let mut out = Vec::with_capacity(ts.len());
        for chunk in ts.chunks(MAX_BATCH) {
            match self.batch(pair, keys, a, b, chunk, near, opts) {
                Some(v) if v.len() == chunk.len() => out.extend(v.into_iter().map(Some)),
                _ => out.extend(chunk.iter().map(|_| None)),
            }
        }
        out
    }

    /// The in-betweens of `a` and `b` at `ts` from one `interp` request (every one, or `None`).
    /// With the request's model and cut guard (`opts`).
    #[allow(clippy::too_many_arguments)]
    fn batch(&self, pair: u64, keys: [u64; 2], a: &Image, b: &Image, ts: &[f32], near: Option<&Near<'_>>, opts: &InterpOpts) -> Option<Vec<Image>> {
        let sh = &self.shared;
        let (threshold, model) = (sh.threshold(opts), sh.own_model(opts));
        if !matches!(sh.state(), State::Idle | State::Starting | State::Ready) {
            // AI frames off or the host stopped: a failure, not Pixel Motion.
            sh.failed(ts.len() as u64);
            return None;
        }
        // The frame job asking (its rank in the queue, and whether it's still wanted).
        let ticket = effectcraft_render::ai::ticket();
        if ticket.as_ref().is_some_and(|t| t.cancelled()) {
            return None;
        }
        if a.width != b.width || a.height != b.height || a.is_empty() || ts.is_empty() {
            return None;
        }
        // One pass per frame finds whether it is opaque and digests every
        // value; the digest is part of the frame's key (a sample of the pixels missed a file
        // replaced or reinterpreted with changes elsewhere, and the worker reused the old frame).
        let ids = keys; // The renderer's ids, for the kept verdict
        let (keys, c) = sent_keys(ids, a, b);
        let n = ts.len() as u64;
        let cut = |sh: &Shared| {
            let c = sh.is_cut_at(threshold, pair, keys, a, b, near);
            sh.note_verdict(threshold, pair, ids, near.is_some(), c);
            if c {
                lock(&sh.status).cuts += n;
            }
            c.then(|| ts.iter().map(|t| if *t < 0.5 { a.clone() } else { b.clone() }).collect::<Vec<Image>>())
        };
        // The host is still starting and a frame already fell back: don't wait again.
        if matches!(sh.state(), State::Starting) && sh.start_fallback.load(Ordering::SeqCst) {
            if threshold > 0.0
                && let Some(held) = cut(sh)
            {
                return Some(held);
            }
            sh.failed(n);
            return None;
        }
        // The scene-cut guard runs while the model works on the request (cuts are rare); a cut
        // withdraws the request and holds the nearest frame.
        let mut cut_checked = threshold <= 0.0;
        for attempt in 0..2 {
            let held = |k: u64| attempt == 0 && k != 0 && lock(&sh.queue).held.contains(&k);
            let frames = [(!held(keys[0])).then(|| pixels::encode(a, c)), (!held(keys[1])).then(|| pixels::encode(b, c))];
            let (tx, rx) = sync_channel(1);
            let seq = sh.seqs.fetch_add(1, Ordering::SeqCst);
            let job = Job { seq, ticket: ticket.clone(), pair, keys, w: a.width, h: a.height, c, ts: ts.to_vec(), model: model.clone(), frames, reply: tx };
            lock(&sh.queue).jobs.push_back(job);
            log::debug!(target: "effectcraft::prefetch", "interp request {seq} queued (rank {})", effectcraft_render::ai::rank_of(ticket.as_ref()));
            sh.wake.notify_all();
            if !cut_checked {
                cut_checked = true;
                if let Some(held) = cut(sh) {
                    lock(&sh.queue).jobs.retain(|j| j.seq != seq);
                    return Some(held);
                }
            }
            match sh.wait(seq, &rx, ticket.as_deref()) {
                // Not a failure: the frame isn't wanted any more.
                Some(Reply::Cancelled) => return None,
                Some(Reply::Done(outs)) => {
                    let imgs: Option<Vec<Image>> = outs.iter().map(|bytes| pixels::decode(bytes, a.width, a.height, c)).collect();
                    match &imgs {
                        Some(v) if v.len() == ts.len() => lock(&sh.status).frames += n,
                        _ => {
                            lock(&sh.status).last_error = "the frame engine sent back unreadable frames".into();
                            sh.failed(n);
                        }
                    }
                    return imgs.filter(|v| v.len() == ts.len());
                }
                Some(Reply::Miss) => continue,
                _ => break,
            }
        }
        sh.failed(n);
        None
    }
}

/// The keys of frames `a`, `b` (the renderer's ids `ids`) as a request sends them, and their
/// channel count: 3 when both are opaque. Keys name the content as sent: the renderer's id, the
/// channel count (an opaque and a transparent copy of a frame are different files), the size and
/// the pixels. shared with [`FrameInterpolator::judge_cut`].
fn sent_keys(ids: [u64; 2], a: &Image, b: &Image) -> ([u64; 2], usize) {
    let ((oa, da), (ob, db)) = rayon::join(|| pixels::scan(a), || pixels::scan(b));
    let c = if oa && ob { 3 } else { 4 };
    ([frame_key(ids[0], da, a, c), frame_key(ids[1], db, b, c)], c)
}

/// The id a frame is kept under in the worker (0: not kept): the renderer's `id`, the channel
/// count, the size and the digest of the pixels ([`pixels::scan`]).
fn frame_key(id: u64, digest: u64, img: &Image, c: usize) -> u64 {
    use std::hash::{Hash, Hasher};
    if id == 0 {
        return 0;
    }
    let mut h = std::collections::hash_map::DefaultHasher::new();
    (id, c, img.width, img.height, digest).hash(&mut h);
    h.finish().max(1)
}

/// Write a frame file of the exchange folder: overwritten in place (no
/// truncation to zero first, which frees and allocates the file again for every frame) and, on
/// Windows, created temporary, so its pages stay in memory instead of being flushed to the disk
/// (a render rewrites tens of megabytes per frame). The worker writes its outputs the same way.
fn write_exchange_file(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        /// `FILE_ATTRIBUTE_TEMPORARY` (applies when the file is created).
        const TEMPORARY: u32 = 0x100;
        opts.attributes(TEMPORARY);
    }
    let mut f = opts.open(path)?;
    f.write_all(bytes)?;
    // A longer file from an earlier, larger frame is cut to this one.
    f.set_len(bytes.len() as u64)
}

/// The next job. the lowest rank first (the viewer's frame, then the frames nearest
/// the playhead in play order: [`Ticket`]); among equals one for the pair just served, else the
/// oldest. Jobs of cancelled frames leave without running.
/// Among equals, after the pair just served, one that shares a frame with it, then one
/// whose frames the worker holds (both, then one), then the oldest: frames rendered in parallel
/// interleave their requests, and following the footage keeps the worker's frames and flow in
/// use instead of sending frames again and computing their flow again.
fn pick(q: &mut Queue) -> Option<Job> {
    let cancelled = |j: &Job| j.ticket.as_ref().is_some_and(|t| t.cancelled());
    while let Some(i) = q.jobs.iter().position(cancelled) {
        if let Some(j) = q.jobs.remove(i) {
            log::debug!(target: "effectcraft::prefetch", "interp request {} dropped (its frame was cancelled)", j.seq);
            let _ = j.reply.send(Reply::Cancelled);
        }
    }
    let last = q.last;
    let affinity = |j: &Job| -> usize {
        if last != 0 && j.pair == last {
            0
        } else if j.keys.iter().any(|k| *k != 0 && q.last_keys.contains(k)) {
            1
        } else {
            4 - j.keys.iter().filter(|k| **k != 0 && q.held.contains(k)).count()
        }
    };
    let i = q.jobs.iter().enumerate().min_by_key(|(_, j)| (effectcraft_render::ai::rank_of(j.ticket.as_ref()), affinity(j), j.seq)).map(|(i, _)| i)?;
    let j = q.jobs.remove(i)?;
    log::debug!(target: "effectcraft::prefetch", "interp request {} runs (rank {}, {} waiting)", j.seq, effectcraft_render::ai::rank_of(j.ticket.as_ref()), q.jobs.len());
    Some(j)
}

/// What a request's outcome does to the host.
enum Outcome {
    Reply(Reply),
    /// The worker can't do AI frames until something changes (Restart / Apply).
    Fatal(String),
    /// The worker died: this frame falls back; the next one starts it again.
    Died(String),
}

fn worker(sh: Arc<Shared>) {
    let mut idle = Instant::now();
    let mut started = false;
    let mut deaths = 0u32;
    // Model and frame sizes already run (the first frame at a size takes longer).
    // And the model (a request's own model loads too).
    let mut warm: Vec<(u32, u32, usize, Option<String>)> = vec![];
    let mut used: Vec<String> = vec![];
    // When each of them was last used (the pin set is the recent ones).
    let mut stamps: Vec<(String, Instant)> = vec![];
    // `used` pinned while the frames run.
    let mut pin: Option<PinGuard> = None;
    let tag = format!("{}-{}", std::process::id(), sh.install);
    let mut files: Option<(PathBuf, PathBuf, Vec<PathBuf>)> = None;
    loop {
        let job = {
            let mut q = lock(&sh.queue);
            loop {
                if sh.stop.load(Ordering::SeqCst) {
                    drop(q);
                    if let Some((fa, fb, fo)) = &files {
                        for f in [fa, fb].into_iter().chain(fo) {
                            let _ = std::fs::remove_file(f);
                        }
                    }
                    return;
                }
                if let Some(j) = pick(&mut q) {
                    q.running = Some((j.seq, Instant::now(), sh.limits.first));
                    q.heard = Some(Instant::now());
                    break j;
                }
                let limit = sh.settings.idle_secs;
                if started && limit > 0 && idle.elapsed() > Duration::from_secs(limit) {
                    // Idle: give the video memory back; the next frame loads the model again.
                    started = false;
                    warm.clear();
                    drop(q);
                    // Unpinned first: the unload below doesn't force.
                    pin = None;
                    stamps.clear();
                    if !used.is_empty() {
                        let ids = std::mem::take(&mut used);
                        // From a running worker only (the slot's idle stop often came first).
                        let _ = sh.host().unload_models(ids, Duration::from_secs(10));
                    }
                    if matches!(sh.state(), State::Ready) {
                        sh.set_state(State::Idle);
                    }
                    q = lock(&sh.queue);
                    continue;
                }
                q = match sh.wake.wait_timeout(q, Duration::from_secs(5)) {
                    Ok((g, _)) => g,
                    Err(p) => p.into_inner().0,
                };
            }
        };
        if matches!(sh.state(), State::Error(_)) {
            let _ = job.reply.send(Reply::Failed);
            lock(&sh.queue).running = None;
            continue;
        }
        let host = sh.host();
        if !started {
            sh.set_state(State::Starting);
            match start(&sh, &host) {
                Ok(()) => {
                    started = true;
                    sh.set_state(State::Ready);
                }
                Err(e) => {
                    lock(&sh.queue).running = None;
                    sh.fail(e);
                    // Last: the frame's thread, woken by the reply, reads the moved fingerprint.
                    let _ = job.reply.send(Reply::Failed);
                    continue;
                }
            }
        }
        if files.is_none() {
            match host.scratch_dir() {
                Ok(d) => files = Some((d.join(format!("ai-a-{tag}.bin")), d.join(format!("ai-b-{tag}.bin")), vec![d.join(format!("ai-out-{tag}.bin"))])),
                Err(e) => {
                    lock(&sh.queue).running = None;
                    // This frame fails; the next one tries the folder again.
                    let _ = file_failed(&sh, format!("the frame exchange folder: {e}"));
                    let _ = job.reply.send(Reply::Failed);
                    continue;
                }
            }
        }
        // One output file per timestep of the request.
        if let Some((_, _, fo)) = files.as_mut()
            && let Some(first) = fo.first().cloned()
        {
            while fo.len() < job.ts.len() {
                let k = fo.len();
                fo.push(first.with_file_name(format!("ai-out-{tag}-{k}.bin")));
            }
        }
        let Some((fa, fb, fo)) = files.as_ref() else { continue };
        let size = (job.w, job.h, job.c, job.model.clone());
        let timeout = if warm.contains(&size) { sh.limits.frame } else { sh.limits.first };
        if let Some(r) = lock(&sh.queue).running.as_mut() {
            r.2 = timeout;
        }
        let outcome = run(&host, &sh, &job, [fa, fb], fo, timeout);
        {
            let mut q = lock(&sh.queue);
            q.running = None;
            q.heard = Some(Instant::now());
        }
        match outcome {
            Outcome::Reply(r) => {
                if matches!(r, Reply::Done(_)) {
                    deaths = 0;
                    if !warm.contains(&size) {
                        warm.push(size);
                    }
                    let model = lock(&sh.status).model.clone();
                    let now = Instant::now();
                    for id in model_ids(&model) {
                        if !used.contains(&id) {
                            used.push(id.clone());
                        }
                        note_used(&mut stamps, &id, now);
                    }
                    // Pin what the frames use (the new pin before the old goes).
                    // What they used in the last minute, not every model since the idle unload.
                    let recent = pinned_now(&stamps, now, sh.limits.pin_recent);
                    if pin.as_ref().is_none_or(|p| p.models() != recent.as_slice()) {
                        pin = Some(host.pin_guard(recent, PIN_REASON));
                    }
                }
                let _ = job.reply.send(r);
            }
            Outcome::Fatal(e) => {
                pin = None;
                sh.fail(e);
                let _ = job.reply.send(Reply::Failed);
            }
            Outcome::Died(e) => {
                deaths += 1;
                started = false;
                warm.clear();
                lock(&sh.queue).held.clear();
                if deaths >= MAX_DEATHS {
                    sh.fail(format!("the ML worker stopped {deaths} times in a row: {e}"));
                } else {
                    log::warn!("AI frame blending: the ML worker stopped ({e}); the next frame starts it again");
                    lock(&sh.status).last_error = e;
                    sh.set_state(State::Idle);
                    // The frame fell back after the host was ready: re-render it with AI later.
                    sh.epoch.fetch_add(1, Ordering::SeqCst);
                }
                let _ = job.reply.send(Reply::Failed);
            }
        }
        idle = Instant::now();
    }
}

/// The registry ids an `interp` reply's `model` names (one; a `+` list is split).
fn model_ids(model: &str) -> Vec<String> {
    model.split('+').map(str::trim).filter(|m| !m.is_empty()).map(str::to_string).collect()
}

/// The frame engine card's runtime line. on the CPU it warns (the card's "last … ms"
/// then shows each frame's time).
pub fn runtime_line(version: Option<&str>, cuda: bool) -> String {
    let v = version.unwrap_or("?");
    if cuda { format!("ONNX Runtime {v} (CUDA)") } else { format!("ONNX Runtime {v} (CPU: slow, seconds per frame instead of milliseconds)") }
}

/// Start the worker (if it isn't running) and check it can run frame models.
fn start(sh: &Shared, host: &MlHost) -> Result<(), String> {
    if let Some(p) = host.problem() {
        return Err(p);
    }
    let hello = host.hello(START_TIMEOUT).map_err(|e| format!("the ML worker did not start: {e}"))?;
    if !hello.ort.available {
        return Err(format!("the ML worker has no ONNX Runtime: {}", hello.ort.error.unwrap_or_default()));
    }
    if !hello.ort.cuda {
        log::warn!("AI frame blending: ONNX Runtime without CUDA ({}); RIFE runs on the CPU (slow)", hello.ort.error.clone().unwrap_or_default());
    }
    let mut st = lock(&sh.status);
    st.device = if hello.ort.cuda { hello.device.clone() } else { "cpu".into() };
    st.runtime = runtime_line(hello.ort.version.as_deref(), hello.ort.cuda);
    st.log = host.status().log;
    Ok(())
}

/// An exchange file (or the folder) couldn't be written or read: a full `%TEMP%`, a
/// scanner holding a fresh file for a moment. This frame fails (an export stops on it); the host
/// keeps going, where a `Fatal` turned AI frames off until Restart. the
/// epoch moves as [`crate::process::FileRetry`] paces it (a lasting error re-rendered and failed
/// the viewer's frames in a loop).
fn file_failed(sh: &Shared, why: String) -> Outcome {
    log::warn!("AI frame blending: {why}");
    lock(&sh.status).last_error = why;
    if sh.file_retry.failed() {
        sh.epoch.fetch_add(1, Ordering::SeqCst);
    }
    Outcome::Reply(Reply::Failed)
}

/// One request.
fn run(host: &MlHost, sh: &Shared, job: &Job, [fa, fb]: [&PathBuf; 2], fo: &[PathBuf], timeout: Duration) -> Outcome {
    let fo = fo.get(..job.ts.len()).unwrap_or(fo);
    let write = |path: &Path, bytes: &[u8]| write_exchange_file(path, bytes).map_err(|e| format!("{}: {e}", path.display()));
    let s = &sh.settings;
    let mut p = InterpParams {
        // The request's own model, else the AI Engine's.
        model: Some(job.model.clone().unwrap_or_else(|| s.model.clone())),
        width: job.w,
        height: job.h,
        channels: job.c as u8,
        a: None,
        b: None,
        a_key: (job.keys[0] != 0).then_some(job.keys[0]),
        b_key: (job.keys[1] != 0).then_some(job.keys[1]),
        t: job.ts.iter().map(|t| f64::from(*t)).collect(),
        out: fo.iter().map(|f| f.display().to_string()).collect(),
        half: s.half,
        ensemble: s.ensemble,
        scale: None,
        dynamic_scale: false,
        flow_file: None,
        flow_format: None,
        flow_replace: None,
    };
    for (k, (frame, file)) in job.frames.iter().zip([fa, fb]).enumerate() {
        if let Some(bytes) = frame {
            if let Err(e) = write(file, bytes) {
                return file_failed(sh, e);
            }
            let path = Some(file.display().to_string());
            if k == 0 {
                p.a = path;
            } else {
                p.b = path;
            }
        }
    }
    // Every word about the request (its queued heartbeats too) refreshes its age;
    // a frame job cancelled meanwhile cancels it in the worker.
    let ticket = job.ticket.as_deref();
    let mut on = |p: Option<&effectcraft_ml_protocol::Progress>| {
        if p.is_some() {
            let now = Instant::now();
            let mut q = lock(&sh.queue);
            if let Some(r) = q.running.as_mut().filter(|r| r.0 == job.seq) {
                r.1 = now;
            }
            q.heard = Some(now);
        }
        !sh.stop.load(Ordering::SeqCst) && !ticket.is_some_and(Ticket::cancelled)
    };
    // The viewer's frame first in the worker's line, then exports, then look-ahead.
    let sched = crate::sched::of(ticket, "AI frames");
    let send = |p: &InterpParams, on: &mut dyn FnMut(Option<&effectcraft_ml_protocol::Progress>) -> bool| {
        host.call_sched(&Command::Interp(p.clone()), &sched, on, timeout).and_then(|d| {
            d.decode::<InterpReply>().map_err(|e| MlError::Failed { kind: ErrorKind::Internal, message: format!("unexpected answer from the ML worker: {e}") })
        })
    };
    let reply = send(&p, &mut on);
    let mut q = lock(&sh.queue);
    q.last = job.pair;
    q.last_keys = job.keys;
    match reply {
        Ok(r) if r.miss => {
            for k in job.keys {
                q.held.retain(|&h| h != k);
            }
            Outcome::Reply(Reply::Miss)
        }
        Ok(r) => {
            for (k, sent) in job.keys.iter().zip(&job.frames) {
                if sent.is_some() {
                    q.hold(*k);
                }
            }
            drop(q);
            {
                let mut st = lock(&sh.status);
                st.last_ms = r.ms;
                st.model = r.model.clone();
                st.provider = r.provider.clone();
            }
            let mut outs = Vec::with_capacity(fo.len());
            for f in fo {
                match std::fs::read(f) {
                    Ok(bytes) => outs.push(bytes),
                    Err(e) => return file_failed(sh, format!("{}: {e}", f.display())),
                }
            }
            Outcome::Reply(Reply::Done(outs))
        }
        Err(e) => {
            drop(q);
            match e {
                MlError::Unavailable(m) => Outcome::Fatal(m),
                // A request's own model missing fails that request only.
                MlError::Failed { kind: ErrorKind::MissingModel, message } if job.model.is_some() => {
                    log::warn!("AI frame blending: {message}");
                    lock(&sh.status).last_error = format!("{message} (Help ▸ AI Add-ons)");
                    Outcome::Reply(Reply::Failed)
                }
                MlError::Failed { kind: ErrorKind::MissingModel, message } => Outcome::Fatal(format!("{message} (Help ▸ AI Add-ons)")),
                MlError::Stopped(m) => Outcome::Died(m),
                MlError::Failed { kind, message } => {
                    // The model rejected this frame (out of memory, an internal error): it falls
                    // back; the host keeps going.
                    log::warn!("AI frame blending [{kind}]: {message}");
                    lock(&sh.status).last_error = message;
                    Outcome::Reply(Reply::Failed)
                }
                MlError::Timeout(m) => {
                    log::warn!("AI frame blending: {m}");
                    lock(&sh.status).last_error = m;
                    sh.epoch.fetch_add(1, Ordering::SeqCst);
                    Outcome::Reply(Reply::Failed)
                }
                // Its frame job was cancelled: not a failure.
                MlError::Cancelled if ticket.is_some_and(Ticket::cancelled) => Outcome::Reply(Reply::Cancelled),
                MlError::Cancelled => Outcome::Reply(Reply::Failed),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::Runtime;

    /// The frame engine card warns when the frame models run on the CPU.
    #[test]
    fn the_runtime_line_warns_on_the_cpu() {
        assert_eq!(runtime_line(Some("1.28"), true), "ONNX Runtime 1.28 (CUDA)");
        assert!(runtime_line(Some("1.28"), false).starts_with("ONNX Runtime 1.28 (CPU: slow"));
        assert_eq!(runtime_line(None, true), "ONNX Runtime ? (CUDA)");
    }

    fn frame(dx: f32, w: u32, h: u32) -> Image {
        let mut img = Image::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let fx = x as f32 - dx;
                let v = 0.5 + 0.4 * (fx * 0.05).sin() * (y as f32 * 0.07).cos();
                img.data[(y * w + x) as usize] = [v, 0.3, 0.5 + 0.4 * (fx * 0.03).cos(), 1.0];
            }
        }
        img
    }

    fn err(a: &Image, b: &Image) -> f32 {
        a.data.iter().zip(&b.data).map(|(p, q)| (0..3).map(|c| (p[c] - q[c]).abs()).sum::<f32>()).sum::<f32>() / (a.data.len() * 3) as f32
    }

    /// A host whose worker can't start (no exe).
    fn no_worker() -> Arc<MlHost> {
        Arc::new(MlHost::new(Runtime::default(), Err("no ML worker here".into())))
    }

    /// The idle unload names the registry ids a reply names.
    #[test]
    fn reply_models_name_one_or_two_registry_ids() {
        assert_eq!(model_ids("rife4.25-fp16"), ["rife4.25-fp16"]);
        assert_eq!(model_ids("a-fp32+b-fp16"), ["a-fp32", "b-fp16"]);
        assert!(model_ids("").is_empty());
    }

    #[test]
    fn a_missing_worker_fails_over_to_pixel_motion() {
        let i = Interp::new(AiSettings::default(), Some(no_worker()));
        assert_eq!(i.shared.state(), State::Idle);
        let f0 = i.fingerprint();
        assert!(i.interpolate(1, &frame(0.0, 16, 8), &frame(2.0, 16, 8), 0.5).is_none());
        assert!(matches!(i.shared.state(), State::Error(ref m) if m.contains("no ML worker here")), "{:?}", i.shared.state());
        assert_ne!(i.fingerprint(), f0, "the failure moves the fingerprint");
        assert_eq!(lock(&i.shared.status).fallbacks, 1);
        // Later frames fall back at once.
        let t0 = Instant::now();
        assert!(i.interpolate(2, &frame(0.0, 16, 8), &frame(2.0, 16, 8), 0.5).is_none());
        assert!(t0.elapsed() < Duration::from_secs(1));
        // A batch answers one result per timestep.
        let many = i.interpolate_many(3, [0, 0], &frame(0.0, 16, 8), &frame(2.0, 16, 8), &[0.25; 20]);
        assert_eq!(many.len(), 20);
        assert!(many.iter().all(Option::is_none));
    }

    /// The worker runs but the interpolation model's weights aren't installed:
    /// Pixel Motion (no AI frame), and the status says which file is missing and where to get it.
    #[test]
    fn missing_weights_fail_over_to_pixel_motion_with_a_clear_status() {
        let d = crate::worker::tests::scratch("interp-noweights");
        let Some(ort) = crate::worker::tests::user_ort_dir() else {
            eprintln!("skipping: no ONNX Runtime installed here");
            return;
        };
        let rt = Runtime { ort_dir: Some(ort), ..crate::worker::tests::runtime(&d, 30) };
        let i = Interp::new(AiSettings::default(), Some(Arc::new(MlHost::new(rt, Ok(crate::worker::tests::worker_exe())))));
        let f0 = i.fingerprint();
        let deadline = Instant::now() + Duration::from_secs(60);
        let mut n = 0;
        while !matches!(i.shared.state(), State::Error(_)) {
            assert!(Instant::now() < deadline, "{:?}", i.shared.state());
            n += 1;
            assert!(i.interpolate(n, &frame(0.0, 16, 8), &frame(2.0, 16, 8), 0.5).is_none(), "no AI frame without the model");
            std::thread::sleep(Duration::from_millis(50));
        }
        assert!(matches!(i.shared.state(), State::Error(ref m) if m.contains("not downloaded") && m.contains("AI Add-ons")), "{:?}", i.shared.state());
        assert_ne!(i.fingerprint(), f0);
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A pair across a scene cut holds the nearest frame without the model (and the signatures
    /// of frames with ids are kept for the next pair).
    #[test]
    fn scene_cuts_hold_the_nearest_frame() {
        let i = Interp::new(AiSettings::default(), Some(no_worker()));
        let (a, b) = (Image::filled(16, 8, [0.9, 0.1, 0.1, 1.0]), Image::filled(16, 8, [0.1, 0.1, 0.9, 1.0]));
        let held = i.interpolate_frames(7, [1, 2], &a, &b, 0.7).expect("the nearest frame");
        assert_eq!(held.data[0], b.data[0]);
        assert_eq!(lock(&i.shared.status).cuts, 1);
        assert_eq!(lock(&i.shared.cuts).len(), 1);
        assert_eq!(lock(&i.shared.signatures).len(), 2);
        // (This host has no worker: the request that ran meanwhile failed, so AI frames are off.)
    }

    /// A frame the host can't make is reported to the renderer as a failure (an export
    /// stops on it; no Pixel Motion stands in), also once AI frames are off.
    #[test]
    fn failed_frames_are_reported_to_the_renderer() {
        let (a, b) = (Image::filled(16, 8, [0.5, 0.5, 0.5, 1.0]), Image::filled(16, 8, [0.6, 0.5, 0.5, 1.0]));
        let i = Interp::new(AiSettings { cut_threshold: 0.0, ..AiSettings::default() }, Some(no_worker()));
        let before = effectcraft_render::ai::failures();
        assert!(i.interpolate_frames(3, [1, 2], &a, &b, 0.5).is_none());
        assert!(effectcraft_render::ai::failures() > before, "the failed frame is reported");
        let off = Interp::new(AiSettings { enabled: false, ..AiSettings::default() }, Some(no_worker()));
        let before = effectcraft_render::ai::failures();
        assert!(off.interpolate_frames(3, [1, 2], &a, &b, 0.5).is_none());
        assert!(effectcraft_render::ai::failures() > before, "AI frames off: a failure too");
    }

    /// A pair whose frames changed (a file replaced and reloaded: same pair
    /// id, other pixels, so other frame keys) is judged again; the same frames keep the verdict.
    #[test]
    fn a_pair_with_changed_frames_is_judged_again() {
        let i = Interp::new(AiSettings { enabled: false, ..AiSettings::default() }, Some(no_worker()));
        let sh = &i.shared;
        let (red, blue) = (Image::filled(16, 8, [0.9, 0.1, 0.1, 1.0]), Image::filled(16, 8, [0.1, 0.1, 0.9, 1.0]));
        assert!(sh.is_cut(7, [1, 2], &red, &blue, None));
        assert!(sh.is_cut(7, [1, 2], &red, &red, None), "the same frame keys: the verdict kept");
        assert!(!sh.is_cut(7, [1, 3], &red, &red, None), "the second frame changed: judged again");
    }

    /// A request's scene-cut verdict is kept by the renderer's ids at its threshold
    /// (what the depth after a Neural Flow Retime asks): none before a request, for another pair or
    /// without the frames on each side; Hold at Cuts ▸ Off never holds.
    #[test]
    fn a_requests_cut_verdict_is_kept_for_the_depth() {
        let i = Interp::new(AiSettings::default(), Some(no_worker()));
        let (red, blue) = (Image::filled(16, 8, [0.9, 0.1, 0.1, 1.0]), Image::filled(16, 8, [0.1, 0.1, 0.9, 1.0]));
        let (before, after) = (|| None, || None);
        let near = Near { before: &before, after: &after };
        let opts = InterpOpts::default();
        assert_eq!(i.cut_verdict(7, [1, 2], true, &opts), None, "no request yet");
        let held = i.interpolate_with(7, [1, 2], &red, &blue, 0.7, Some(&near), &opts).expect("the nearest frame");
        assert_eq!(held.data[0], blue.data[0]);
        assert_eq!(i.cut_verdict(7, [1, 2], true, &opts), Some(true), "the request's verdict");
        assert_eq!(i.cut_verdict(7, [1, 2], true, &InterpOpts { cut_guard: Some(true), ..InterpOpts::default() }), Some(true), "On: the engine's threshold");
        assert_eq!(i.cut_verdict(7, [1, 2], false, &opts), None, "without the frames on each side: another verdict");
        assert_eq!(i.cut_verdict(8, [1, 2], true, &opts), None, "another pair");
        assert_eq!(i.cut_verdict(7, [1, 2], true, &InterpOpts { cut_guard: Some(false), ..InterpOpts::default() }), Some(false), "Off never holds");
    }

    /// A pair whose in-between came from a cache (no request ran, so no verdict) is
    /// judged on the CPU with exactly the verdict a request of it gets, and kept: a hard cut holds,
    /// fast motion and a flash (pairs over the threshold whose neighbours change as much) don't.
    /// The fresh host never queues a request or starts the worker.
    #[test]
    fn a_cached_pairs_cut_is_judged_as_its_request() {
        let px = |c: [f32; 3]| Arc::new(Image::filled(16, 8, [c[0], c[1], c[2], 1.0]));
        let (red, blue, green, flash) = (px([0.9, 0.1, 0.1]), px([0.1, 0.1, 0.9]), px([0.1, 0.9, 0.1]), px([1.0, 0.3, 0.3]));
        let d = cuts::dissimilarity(&cuts::signature(&red), &cuts::signature(&flash));
        assert!(d > 0.6 && d <= 0.6 * CUT_CEILING, "the flash is over the threshold, under the ceiling: {d}");
        // (before, a, b, after, cut): a hard cut between calm shots; fast motion (green before red);
        // a one-frame flash in a red shot.
        let cases = [(&red, &red, &blue, &blue, true), (&green, &red, &blue, &blue, false), (&red, &red, &flash, &red, false)];
        let settings = AiSettings { cut_threshold: 0.6, ..AiSettings::default() };
        for (n, (before, a, b, after, cut)) in cases.into_iter().enumerate() {
            let pair = 40 + n as u64;
            let some = |img: &Arc<Image>, id: u64| -> effectcraft_render::ai::NearFrame { Some((id, img.clone())) };
            let (bf, af) = (|| some(before, 1), || some(after, 4));
            let near = Near { before: &bf, after: &af };
            let opts = InterpOpts::default();
            let asked = Interp::new(settings.clone(), Some(no_worker()));
            let _ = asked.interpolate_with(pair, [2, 3], a, b, 0.5, Some(&near), &opts);
            assert_eq!(asked.cut_verdict(pair, [2, 3], true, &opts), Some(cut), "case {n}: the request's verdict");
            let fresh = Interp::new(settings.clone(), Some(no_worker()));
            let seqs = fresh.shared.seqs.load(Ordering::SeqCst);
            assert_eq!(fresh.cut_verdict(pair, [2, 3], true, &opts), None, "case {n}: no request ran");
            assert_eq!(fresh.judge_cut(pair, [2, 3], a, b, Some(&near), &opts), Some(cut), "case {n}: judged as the request");
            assert_eq!(fresh.cut_verdict(pair, [2, 3], true, &opts), Some(cut), "case {n}: kept");
            let sh = &fresh.shared;
            assert_eq!((sh.seqs.load(Ordering::SeqCst), lock(&sh.queue).jobs.len()), (seqs, 0), "case {n}: no request");
            assert!(matches!(sh.state(), State::Idle), "case {n}: the worker isn't started");
        }
        // Hold at Cuts ▸ Off: never a cut, nothing judged.
        let fresh = Interp::new(settings, Some(no_worker()));
        let off = InterpOpts { cut_guard: Some(false), ..InterpOpts::default() };
        assert_eq!(fresh.judge_cut(7, [2, 3], &red, &blue, None, &off), Some(false));
        assert!(lock(&fresh.shared.cuts).is_empty());
    }

    /// A pair over the threshold whose neighbours change as much (fast motion) is no cut;
    /// one that stands out from them, or with no neighbours to compare, is.
    #[test]
    fn the_cut_guard_compares_a_pair_with_its_neighbours() {
        // A threshold the pairs here pass but stay under 1.6 times (red → blue scores 0.75).
        let i = Interp::new(AiSettings { enabled: false, cut_threshold: 0.6, ..AiSettings::default() }, Some(no_worker()));
        let sh = &i.shared;
        let px = |c: [f32; 3]| Arc::new(Image::filled(16, 8, [c[0], c[1], c[2], 1.0]));
        let (red, blue, green) = (px([0.9, 0.1, 0.1]), px([0.1, 0.1, 0.9]), px([0.1, 0.9, 0.1]));
        let some = |img: &Arc<Image>| -> effectcraft_render::ai::NearFrame { Some((9, img.clone())) };
        // Green before red: the pair before changes even more, so red → blue is motion.
        let (before, after) = (|| some(&green), || None);
        assert!(!sh.is_cut(1, [1, 2], &red, &blue, Some(&Near { before: &before, after: &after })));
        // Calm neighbours (the same frames held): red → blue stands out.
        let (before, after) = (|| some(&red), || some(&blue));
        assert!(sh.is_cut(2, [1, 2], &red, &blue, Some(&Near { before: &before, after: &after })));
        // No neighbours: the threshold alone.
        let (before, after) = (|| None, || None);
        assert!(sh.is_cut(3, [1, 2], &red, &blue, Some(&Near { before: &before, after: &after })));
        assert!(sh.is_cut(4, [1, 2], &red, &blue, None));
        // Far over the threshold: a cut whatever the neighbours.
        let low = Interp::new(AiSettings { enabled: false, cut_threshold: 0.3, ..AiSettings::default() }, Some(no_worker()));
        let (before, after) = (|| some(&green), || None);
        assert!(low.shared.is_cut(5, [1, 2], &red, &blue, Some(&Near { before: &before, after: &after })));
    }
    #[test]
    fn disabled_settings_change_the_fingerprint_and_fall_back() {
        let on = Interp::new(AiSettings::default(), Some(no_worker()));
        let off = Interp::new(AiSettings { enabled: false, ..AiSettings::default() }, Some(no_worker()));
        assert_ne!(on.fingerprint(), off.fingerprint());
        assert_eq!(off.shared.state(), State::Off);
        assert!(off.interpolate(1, &frame(0.0, 16, 8), &frame(2.0, 16, 8), 0.5).is_none());
    }

    /// A fallback moves the fingerprint, not the identity (cached AI frames
    /// stay good); installs (Restart) share the identity but not the fingerprint; other settings
    /// are another identity. (Test-failure review: the host thread answered the failed frame
    /// before it set the error that moves the fingerprint, so a frame's thread could read the
    /// fingerprint, unmoved, right after its fallback: the failure comes first now.)
    #[test]
    fn a_fallback_keeps_the_identity() {
        let (p, q) = (Interp::new(AiSettings::default(), Some(no_worker())), Interp::new(AiSettings::default(), Some(no_worker())));
        assert_eq!(p.identity(), q.identity());
        assert_ne!(p.fingerprint(), q.fingerprint());
        let (f0, id) = (p.fingerprint(), p.identity());
        assert!(p.interpolate(1, &frame(0.0, 16, 8), &frame(2.0, 16, 8), 0.5).is_none());
        assert_ne!(p.fingerprint(), f0);
        assert_eq!(p.identity(), id);
        let off = Interp::new(AiSettings { enabled: false, ..AiSettings::default() }, Some(no_worker()));
        assert_ne!(off.identity(), id);
    }

    /// Prints this process's first interpolator fingerprint and identity (run by
    /// [`sessions_have_their_own_interp_fingerprints`]).
    #[test]
    #[ignore = "helper run as a child process by another test"]
    fn print_interp_fingerprint() {
        let i = Interp::new(AiSettings { enabled: false, ..AiSettings::default() }, Some(no_worker()));
        println!("INTERP={} {}", i.fingerprint(), i.identity());
    }

    /// Another process (another session of the app) starts at another
    /// fingerprint: a composite cached on disk with a Pixel Motion fallback in one session (under
    /// the fingerprint before the fallback moved it) is never read as AI in the next. The
    /// identity (the key of the AI frames themselves) is the same in both.
    #[test]
    fn sessions_have_their_own_interp_fingerprints() {
        let exe = std::env::current_exe().unwrap();
        let out = std::process::Command::new(exe)
            .args(["--exact", "host::tests::print_interp_fingerprint", "--ignored", "--nocapture", "--test-threads=1"])
            .output()
            .unwrap();
        let text = String::from_utf8_lossy(&out.stdout);
        let (f, id): (u64, u64) = text
            .lines()
            .find_map(|l| l.split_once("INTERP="))
            .and_then(|(_, v)| v.trim().split_once(' ').and_then(|(a, b)| Some((a.parse().ok()?, b.parse().ok()?))))
            .unwrap_or_else(|| panic!("{text}"));
        let here = Interp::new(AiSettings { enabled: false, ..AiSettings::default() }, Some(no_worker()));
        assert_ne!(f, here.fingerprint());
        assert_eq!(id, here.identity());
    }

    #[test]
    fn errors_move_the_epoch() {
        let i = Interp::new(AiSettings { enabled: false, ..AiSettings::default() }, Some(no_worker()));
        let f0 = i.fingerprint();
        i.shared.fail("gone".into());
        assert_ne!(i.fingerprint(), f0);
    }

    #[test]
    fn a_stuck_request_or_a_slow_start_falls_back_and_moves_the_epoch() {
        let i = Interp::new(AiSettings { enabled: false, ..AiSettings::default() }, Some(no_worker()));
        let sh = &i.shared;
        // Ready, but a request is stuck past its own timeout: the wait gives up at once and the
        // epoch moves (a fallback is never cached as an AI frame).
        sh.set_state(State::Ready);
        let f0 = i.fingerprint();
        lock(&sh.queue).running = Instant::now().checked_sub(FRAME_TIMEOUT + SLACK + Duration::from_secs(1)).map(|t| (99, t, FRAME_TIMEOUT));
        let (_tx, rx) = sync_channel(1);
        let t0 = Instant::now();
        assert!(sh.wait(5, &rx, None).is_none());
        assert!(t0.elapsed() < Duration::from_secs(5));
        assert_ne!(i.fingerprint(), f0);
        lock(&sh.queue).running = None;
        // A frame fell back while the host was starting: the next ones fall back without
        // waiting, and the host becoming ready moves the epoch, once.
        sh.set_state(State::Starting);
        sh.start_fallback.store(true, Ordering::SeqCst);
        let t0 = Instant::now();
        assert!(i.interpolate(1, &frame(0.0, 16, 8), &frame(2.0, 16, 8), 0.5).is_none());
        assert!(t0.elapsed() < Duration::from_secs(1));
        let f1 = i.fingerprint();
        sh.set_state(State::Ready);
        let f2 = i.fingerprint();
        assert_ne!(f2, f1);
        sh.set_state(State::Idle);
        sh.set_state(State::Ready);
        assert_eq!(i.fingerprint(), f2, "an idle restart keeps the cached AI frames");
    }

    #[test]
    fn a_start_fallback_noted_after_the_host_became_ready_still_moves_the_epoch() {
        let i = Interp::new(AiSettings { enabled: false, ..AiSettings::default() }, Some(no_worker()));
        let sh = &i.shared;
        // A render thread saw Starting, then the host became ready before it gave up.
        sh.set_state(State::Starting);
        sh.set_state(State::Ready);
        let f0 = i.fingerprint();
        sh.note_start_fallback();
        assert_ne!(i.fingerprint(), f0, "the fallback must not be cached under the AI fingerprint");
        assert!(!sh.start_fallback.load(Ordering::SeqCst));
        // Still starting: noted only; becoming ready moves the epoch once.
        sh.set_state(State::Idle);
        sh.set_state(State::Starting);
        let f1 = i.fingerprint();
        sh.note_start_fallback();
        assert_eq!(i.fingerprint(), f1);
        sh.set_state(State::Ready);
        assert_ne!(i.fingerprint(), f1);
    }

    #[test]
    fn the_thread_prefers_the_pair_just_served() {
        let (tx, _rx) = sync_channel(4);
        let job = |pair: u64| Job {
            seq: pair,
            ticket: None,
            pair,
            keys: [0, 0],
            w: 1,
            h: 1,
            c: 3,
            ts: vec![0.5],
            model: None,
            frames: [None, None],
            reply: tx.clone(),
        };
        let mut q = Queue { last: 7, ..Queue::default() };
        q.jobs.extend([job(3), job(7), job(9)]);
        assert_eq!(pick(&mut q).map(|j| j.pair), Some(7));
        assert_eq!(pick(&mut q).map(|j| j.pair), Some(3));
    }

    /// Among requests of the same rank, the pair just served, then one sharing a frame
    /// with it, then one whose frames the worker holds, then the oldest; rank still comes first.
    #[test]
    fn the_thread_follows_the_frames_it_has() {
        use effectcraft_render::ai::{RANK_VIEWER, rank_ahead};
        let (tx, _rx) = sync_channel(8);
        let job = |seq: u64, pair: u64, keys: [u64; 2], ticket: Option<Arc<Ticket>>| Job {
            seq,
            ticket,
            pair,
            keys,
            w: 1,
            h: 1,
            c: 3,
            ts: vec![0.5],
            model: None,
            frames: [None, None],
            reply: tx.clone(),
        };
        let mut q = Queue { last: 7, last_keys: [70, 71], ..Queue::default() };
        q.hold(50);
        q.hold(51);
        q.hold(60);
        q.jobs.extend([
            job(1, 3, [30, 31], None),
            job(2, 6, [60, 61], None),
            job(3, 5, [50, 51], None),
            job(4, 9, [71, 72], None),
            job(5, 7, [70, 71], None),
            job(6, 8, [80, 81], Some(Ticket::new(rank_ahead(0)))),
            job(7, 11, [110, 111], Some(Ticket::new(RANK_VIEWER))),
        ]);
        let order: Vec<u64> = std::iter::from_fn(|| pick(&mut q).map(|j| j.seq)).collect();
        assert_eq!(order, [7, 5, 4, 3, 2, 1, 6]);
    }

    /// The viewer's frame first, then frames without a ticket (exports), then the
    /// frames nearest the playhead; a cancelled frame's request never reaches the worker.
    #[test]
    fn the_thread_serves_by_rank_and_never_runs_cancelled_requests() {
        use effectcraft_render::ai::{RANK_VIEWER, rank_ahead};
        let (tx, rx) = sync_channel(8);
        let job = |seq: u64, pair: u64, ticket: Option<Arc<Ticket>>| Job {
            seq,
            ticket,
            pair,
            keys: [0, 0],
            w: 1,
            h: 1,
            c: 3,
            ts: vec![0.5],
            model: None,
            frames: [None, None],
            reply: tx.clone(),
        };
        let doomed = Ticket::new(rank_ahead(0));
        let mut q = Queue { last: 7, ..Queue::default() };
        q.jobs.extend([
            job(1, 7, Some(Ticket::new(rank_ahead(40)))),
            job(2, 3, Some(doomed.clone())),
            job(3, 9, Some(Ticket::new(rank_ahead(2)))),
            job(4, 5, None),
            job(5, 6, Some(Ticket::new(RANK_VIEWER))),
        ]);
        doomed.cancel();
        let order: Vec<u64> = std::iter::from_fn(|| pick(&mut q).map(|j| j.seq)).collect();
        assert_eq!(order, [5, 4, 3, 1]);
        assert!(matches!(rx.try_recv(), Ok(Reply::Cancelled)), "the cancelled request is answered without running");
        // A render thread waiting on a request of a cancelled frame withdraws it, and the host's
        // fingerprint doesn't move (nothing failed).
        let i = Interp::new(AiSettings { enabled: false, ..AiSettings::default() }, Some(no_worker()));
        let sh = &i.shared;
        let f0 = i.fingerprint();
        let t = Ticket::new(rank_ahead(3));
        let (tx, rx) = sync_channel(1);
        lock(&sh.queue).jobs.push_back(Job {
            seq: 11,
            ticket: Some(t.clone()),
            pair: 1,
            keys: [0, 0],
            w: 1,
            h: 1,
            c: 3,
            ts: vec![0.5],
            model: None,
            frames: [None, None],
            reply: tx,
        });
        t.cancel();
        assert!(matches!(sh.wait(11, &rx, Some(&t)), Some(Reply::Cancelled)));
        assert!(lock(&sh.queue).jobs.is_empty());
        assert_eq!(i.fingerprint(), f0);
    }

    /// Keys follow the id, the channels, the size and every pixel: a
    /// frame changed in one value (a file replaced or reinterpreted under the same id, the
    /// change away from any sample grid) is another frame, so the worker never reuses the old one.
    #[test]
    fn frame_keys_follow_the_id_the_channels_and_every_pixel() {
        let key = |id: u64, img: &Image, c: usize| frame_key(id, pixels::scan(img).1, img, c);
        let (a, b) = (frame(0.0, 64, 32), frame(5.0, 64, 32));
        assert_eq!(key(0, &a, 3), 0, "no id: not kept");
        let k = key(7, &a, 3);
        assert_ne!(k, 0);
        assert_eq!(key(7, &a.clone(), 3), k);
        assert_ne!(key(8, &a, 3), k);
        assert_ne!(key(7, &a, 4), k);
        assert_ne!(key(7, &b, 3), k, "other pixels under the same id are another frame");
        assert_ne!(key(7, &Image::new(1, 1), 3), 0);
        for i in [0, 1, 33, a.data.len() - 1] {
            let mut edited = a.clone();
            edited.data[i][1] += 1e-3;
            assert_ne!(key(7, &edited, 3), k, "a change in pixel {i}");
        }
    }

    #[test]
    fn the_mirror_of_held_frames_evicts_like_the_worker() {
        let mut q = Queue::default();
        for k in 1..=(KEPT as u64 + 2) {
            q.hold(k);
        }
        q.hold(0);
        assert_eq!(q.held.len(), KEPT);
        assert!(!q.held.contains(&1) && !q.held.contains(&2) && !q.held.contains(&0));
        // Sending a held frame again makes it the newest.
        q.hold(3);
        assert_eq!(q.held.back(), Some(&3));
        assert_eq!(q.held.len(), KEPT);
    }

    /// The timeouts scaled down: a frame gets 1 s of silence, a render thread gives up on a
    /// silent request after 1.5 s, and a viewer frame waits 1.5 s in total.
    fn scaled() -> Limits {
        let s = Duration::from_secs;
        Limits {
            first: s(1),
            frame: s(1),
            start_wait: s(20),
            slack: Duration::from_millis(500),
            wait_cap: Duration::from_millis(1500),
            export_cap: s(30),
            ..Limits::default()
        }
    }

    /// The fake worker started before the test's clock does. A request's silence
    /// limit (scaled to 1 s here) and the render thread's guard on it count from the moment the
    /// frame thread takes the request, which includes spawning the worker process on the first
    /// one: seconds on a loaded machine, so a frame failed before the worker could answer. The
    /// limits themselves, and what the tests prove about heartbeats, are unchanged.
    fn started(host: crate::worker::MlHost) -> Arc<crate::worker::MlHost> {
        let host = Arc::new(host);
        host.hello(Duration::from_secs(120)).expect("the fake worker starts");
        host
    }

    /// An interpolator over the fake frame worker, whose model lane is busy for `queue_ms` before
    /// each `interp` (sending queued heartbeats meanwhile).
    fn busy_worker(name: &'static str, queue_ms: u64) -> (Interp, PathBuf) {
        busy_worker_with(name, queue_ms, scaled())
    }

    fn busy_worker_with(name: &'static str, queue_ms: u64, limits: Limits) -> (Interp, PathBuf) {
        let d = crate::worker::tests::scratch(name);
        let host = crate::worker::tests::fake_host_env("mlframes", name, &d, vec![("EC_PROC_FAKE_QUEUE_MS", queue_ms.to_string())]);
        (Interp::with_limits(AiSettings { cut_threshold: 0.0, ..AiSettings::default() }, Some(started(host)), limits), d)
    }

    /// [`scaled`] with a viewer frame's total wait cap out of the way, for tests of something
    /// other than the cap. The cap counts from the request, so it also counts the fake worker's
    /// start (a process spawn: seconds on a loaded machine); at 1.5 s it failed such a frame
    /// before the test got to what it checks. `a_viewer_frame_keeps_its_total_wait_cap` tests the cap.
    fn scaled_without_cap() -> Limits {
        Limits { wait_cap: Duration::from_secs(60), ..scaled() }
    }

    /// An export's AI frame queued in the worker behind a long job (Auto Captions)
    /// hears its heartbeats: neither the frame's own timeout, the render thread's guard on the
    /// request nor its wait cap (all scaled well under the 3 s wait) fail it.
    #[test]
    fn an_export_frame_queued_behind_a_long_job_still_arrives() {
        let (i, d) = busy_worker("interp-queued-export", 3000);
        let t0 = Instant::now();
        let out = i.interpolate_frames(1, [1, 2], &frame(0.0, 16, 8), &frame(2.0, 16, 8), 0.5);
        let st = lock(&i.shared.status).clone();
        assert!(out.is_some(), "{st:?}");
        assert!(t0.elapsed() >= Duration::from_secs(3), "it waited for the job ahead");
        assert_eq!((st.frames, st.fallbacks), (1, 0), "{st:?}");
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A viewer frame cancelled while its request waits in the worker cancels it
    /// there (the worker answers at once) and returns no frame without counting a failure.
    #[test]
    fn a_cancelled_viewer_frame_leaves_the_worker_queue_without_failing() {
        use effectcraft_render::ai::{Ticket, rank_ahead, with_ticket};
        let (i, d) = busy_worker_with("interp-queued-cancel", 10_000, scaled_without_cap());
        let t = Ticket::new(rank_ahead(1));
        let cancel = {
            let (t, sh) = (t.clone(), i.shared.clone());
            std::thread::spawn(move || {
                let deadline = Instant::now() + Duration::from_secs(30);
                while lock(&sh.queue).running.is_none() {
                    assert!(Instant::now() < deadline, "the request never reached the worker");
                    std::thread::sleep(Duration::from_millis(20));
                }
                // Sent: in the worker's queue (heartbeating) by now.
                std::thread::sleep(Duration::from_millis(600));
                t.cancel();
            })
        };
        let t0 = Instant::now();
        let out = with_ticket(t.clone(), || i.interpolate_frames(1, [1, 2], &frame(0.0, 16, 8), &frame(2.0, 16, 8), 0.5));
        cancel.join().unwrap();
        assert!(out.is_none());
        assert!(t0.elapsed() < Duration::from_secs(8), "it didn't wait for the job ahead: {:?}", t0.elapsed());
        let st = lock(&i.shared.status).clone();
        assert_eq!(st.fallbacks, 0, "a cancelled frame is no failure: {st:?}");
        assert!(matches!(st.state, State::Ready), "{st:?}");
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A viewer frame (a ticket) keeps its total wait cap: past it, the frame fails
    /// even while the worker heartbeats (the viewer asks again; an export waits on).
    #[test]
    fn a_viewer_frame_keeps_its_total_wait_cap() {
        let i = Interp::with_limits(AiSettings { enabled: false, ..AiSettings::default() }, Some(no_worker()), scaled());
        let sh = &i.shared;
        sh.set_state(State::Ready);
        let (_tx, rx) = sync_channel(1);
        // The worker answered a moment ago (a heartbeat): an export keeps waiting…
        lock(&sh.queue).heard = Some(Instant::now());
        let t = effectcraft_render::ai::Ticket::new(effectcraft_render::ai::RANK_VIEWER);
        let t0 = Instant::now();
        let beat = {
            let sh = i.shared.clone();
            std::thread::spawn(move || {
                for _ in 0..80 {
                    lock(&sh.queue).heard = Some(Instant::now());
                    std::thread::sleep(Duration::from_millis(50));
                }
            })
        };
        assert!(sh.wait(5, &rx, Some(&t)).is_none());
        let waited = t0.elapsed();
        assert!(waited >= Duration::from_millis(1400) && waited < Duration::from_millis(1900), "{waited:?}");
        // …and an export doesn't give up while the worker keeps answering.
        let t0 = Instant::now();
        let (tx, rx) = sync_channel(1);
        let answer = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(1800));
            let _ = tx.send(Reply::Miss);
        });
        assert!(matches!(sh.wait(6, &rx, None), Some(Reply::Miss)), "past the wait cap, the worker still answering");
        assert!(t0.elapsed() >= Duration::from_millis(1700));
        answer.join().unwrap();
        beat.join().unwrap();
    }

    /// AI frames pin the model they run once a frame came back ("AI frames", one
    /// `pin` for any number of frames of that model), and unpin it at the idle unload, before the
    /// unload (which doesn't force).
    #[test]
    fn ai_frames_pin_their_model_until_the_idle_unload() {
        let name = "interp-pins";
        let d = crate::worker::tests::scratch(name);
        let (host, rec) = crate::worker::tests::recording_host(name, &d, 0);
        let settings = AiSettings { cut_threshold: 0.0, idle_secs: 1, ..AiSettings::default() };
        let i = Interp::with_limits(settings, Some(started(host)), scaled());
        for pair in [1, 2] {
            assert!(i.interpolate_frames(pair, [pair, pair + 1], &frame(0.0, 16, 8), &frame(2.0, 16, 8), 0.5).is_some());
        }
        let recorded = |cmd: &str| crate::worker::tests::recorded(&rec, cmd);
        let deadline = Instant::now() + Duration::from_secs(30);
        while recorded("unload").is_empty() {
            assert!(Instant::now() < deadline, "no idle unload");
            std::thread::sleep(Duration::from_millis(50));
        }
        let pins = recorded("pin");
        assert_eq!(pins.len(), 1, "{pins:?}");
        assert_eq!((pins[0]["models"].clone(), pins[0]["reason"].clone()), (serde_json::json!(["fake"]), serde_json::json!(PIN_REASON)));
        let unpins = recorded("unpin");
        assert_eq!(unpins.len(), 1, "{unpins:?}");
        assert_eq!(unpins[0]["models"], serde_json::json!(["fake"]));
        let lines = std::fs::read_to_string(&rec).unwrap_or_default();
        let at = |cmd: &str| lines.lines().position(|l| serde_json::from_str::<serde_json::Value>(l).is_ok_and(|v| v["cmd"] == cmd));
        assert!(at("unpin") < at("unload"), "unpinned before the unload");
        assert!(recorded("unload")[0].get("force").is_none(), "the idle unload doesn't force");
        drop(i);
        let _ = std::fs::remove_dir_all(&d);
    }

    /// The pin set is the models used within the window, in first-use order.
    #[test]
    fn the_pin_set_is_the_recently_used_models() {
        let t0 = Instant::now();
        let mut stamps = vec![];
        note_used(&mut stamps, "a", t0);
        note_used(&mut stamps, "b", t0 + Duration::from_secs(30));
        let w = Duration::from_secs(60);
        assert_eq!(pinned_now(&stamps, t0 + Duration::from_secs(50), w), ["a", "b"]);
        assert_eq!(pinned_now(&stamps, t0 + Duration::from_secs(70), w), ["b"]);
        note_used(&mut stamps, "a", t0 + Duration::from_secs(80));
        assert_eq!(pinned_now(&stamps, t0 + Duration::from_secs(85), w), ["a", "b"], "first-use order, both recent");
        assert!(pinned_now(&stamps, t0 + Duration::from_secs(500), w).is_empty());
    }

    /// Three requests on three models: AI frames used to keep all three pinned for
    /// the whole session; now only the models used within the window stay (the older ones are
    /// unpinned by the next re-pin).
    #[test]
    fn ai_frames_stop_pinning_models_they_no_longer_use() {
        let name = "interp-pin-recent";
        let d = crate::worker::tests::scratch(name);
        let rec = d.join("lines.jsonl");
        let env =
            vec![("EC_PROC_FAKE_RECORD", rec.display().to_string()), ("EC_PROC_FAKE_QUEUE_MS", "0".to_string()), ("EC_PROC_FAKE_ECHO_MODEL", "1".to_string())];
        let host = crate::worker::tests::fake_host_env("mlframes", name, &d, env);
        let settings = AiSettings { cut_threshold: 0.0, ..AiSettings::default() };
        // rife4.22 must still be inside the window when run 3 finishes, however
        // long that request takes on a loaded machine: no sleep between them (it was 400 ms of a 700 ms window).
        let limits = Limits { pin_recent: Duration::from_millis(2000), ..scaled() };
        let i = Interp::with_limits(settings, Some(started(host)), limits);
        let (a, b) = (frame(0.0, 16, 8), frame(2.0, 16, 8));
        let run = |pair: u64, model: &str, then: u64| {
            let o = InterpOpts { model: Some(model.into()), cut_guard: None, flow: None };
            assert!(i.interpolate_with(pair, [pair, pair + 1], &a, &b, 0.5, None, &o).is_some(), "{:?}", lock(&i.shared.status));
            std::thread::sleep(Duration::from_millis(then));
        };
        run(1, "rife4.25", 2100);
        run(2, "rife4.22", 0);
        // rife4.25 was last used over 2.1 s before run 2: the re-pins since no longer hold it.
        run(3, "rife4.9", 0);
        let held: Vec<String> = i.shared.host().pins().into_iter().map(|(m, _)| m).collect();
        assert_eq!(held, ["rife4.22", "rife4.9"], "the first model's pin ended with the minute (scaled)");
        let deadline = Instant::now() + Duration::from_secs(10);
        while !crate::worker::tests::recorded(&rec, "unpin").iter().any(|u| u["models"] == serde_json::json!(["rife4.25"])) {
            assert!(Instant::now() < deadline, "no unpin of the first model");
            std::thread::sleep(Duration::from_millis(20));
        }
        drop(i);
        let _ = std::fs::remove_dir_all(&d);
    }

    /// The real ML worker with RIFE (`cargo test -p effectcraft-aibridge -- --ignored live`):
    /// `EFFECTCRAFT_ML_WORKER` (a CUDA build for meaningful speed) and the AI runtime from the
    /// app's configuration folder (`%APPDATA%\Hollistic\runtime.json`).
    fn live_host() -> Arc<MlHost> {
        let config = std::env::var_os("APPDATA").map(|a| PathBuf::from(a).join("Hollistic"));
        let exe = match std::env::var_os("EFFECTCRAFT_ML_WORKER") {
            Some(p) => Ok(PathBuf::from(p)),
            None => Ok(crate::worker::tests::worker_exe()),
        };
        Arc::new(MlHost::new(Runtime::locate(config.as_deref()), exe))
    }

    #[test]
    #[ignore = "live: needs the ML worker, the models and a GPU"]
    fn live() {
        let i = Interp::new(AiSettings::default(), Some(live_host()));
        let (a, b, mid) = (frame(0.0, 320, 180), frame(16.0, 320, 180), frame(8.0, 320, 180));
        let out = i.interpolate_frames(42, [1, 2], &a, &b, 0.5).expect("an AI frame");
        let st = lock(&i.shared.status).clone();
        assert_eq!(st.state, State::Ready, "{st:?}");
        let (e_mid, e_a, e_b) = (err(&out, &mid), err(&out, &a), err(&out, &b));
        assert!(e_mid < e_a * 0.25 && e_mid < e_b * 0.25, "mid {e_mid} a {e_a} b {e_b}");
        // Another fraction of the same pair reuses the frames the worker kept.
        let q = i.interpolate_frames(42, [1, 2], &a, &b, 0.25).expect("an AI frame");
        assert!(err(&q, &frame(4.0, 320, 180)) < err(&q, &mid));
        assert_eq!(lock(&i.shared.status).frames, 2);
        // A batch of timesteps in one request (two with 20: at most 16 each)
        // gives what single requests give.
        let ts: Vec<f32> = (1..=20).map(|k| k as f32 / 21.0).collect();
        let many = i.interpolate_many(42, [1, 2], &a, &b, &ts);
        assert_eq!(many.len(), 20);
        for (t, img) in ts.iter().zip(&many) {
            let one = i.interpolate_frames(42, [1, 2], &a, &b, *t).expect("an AI frame");
            assert!(err(img.as_ref().expect("a batched AI frame"), &one) < 1e-3, "t {t}");
        }
        eprintln!("{:?}", lock(&i.shared.status));
    }

    /// Speed at 1080p through the real worker: new pairs, a sequence (consecutive pairs share a
    /// frame) and further fractions of one pair. Prints the timings.
    #[test]
    #[ignore = "live: needs the ML worker, the models and a GPU"]
    fn live_timing_1080p() {
        let i = Interp::new(AiSettings::default(), Some(live_host()));
        let frames: Vec<Image> = (0..16).map(|k| frame(k as f32 * 9.0, 1920, 1080)).collect();
        let time = |f: &mut dyn FnMut() -> bool| {
            let t0 = Instant::now();
            assert!(f());
            t0.elapsed().as_secs_f64() * 1000.0
        };
        // New pairs (no shared frames).
        let mut new = vec![];
        for k in 0..6u64 {
            let (a, b) = (&frames[(2 * k) as usize], &frames[(2 * k + 1) as usize]);
            new.push(time(&mut || i.interpolate(500 + k, a, b, 0.5).is_some()));
        }
        // A sequence: pairs (k, k+1) with frame ids.
        let mut seq = vec![];
        for k in 0..12u64 {
            let (a, b) = (&frames[k as usize], &frames[k as usize + 1]);
            seq.push(time(&mut || i.interpolate_frames(900 + k, [100 + k, 101 + k], a, b, 0.5).is_some()));
        }
        // Another fraction of the last pair.
        let same = time(&mut || i.interpolate_frames(911, [111, 112], &frames[11], &frames[12], 0.25).is_some());
        let mean = |v: &[f64]| v.iter().skip(2).sum::<f64>() / (v.len() - 2) as f64;
        eprintln!(
            "1080p host-level ms — new pairs {new:.1?} (warm mean {:.1}); sequence {seq:.1?} (warm mean {:.1}); same pair {same:.1}",
            mean(&new),
            mean(&seq)
        );
        eprintln!("{:?}", lock(&i.shared.status));
    }

    /// A viewer frame's `interp` goes to the worker as `viewer`, a frame rendered
    /// without a ticket (an export) as `export`.
    #[test]
    fn interp_requests_carry_their_frames_class() {
        use effectcraft_render::ai::{RANK_VIEWER, Ticket, with_ticket};
        let name = "interp-sched";
        let d = crate::worker::tests::scratch(name);
        let (host, rec) = crate::worker::tests::recording_host(name, &d, 0);
        let i = Interp::with_limits(AiSettings { cut_threshold: 0.0, ..AiSettings::default() }, Some(started(host)), scaled_without_cap());
        let viewer = with_ticket(Ticket::new(RANK_VIEWER), || i.interpolate_frames(1, [1, 2], &frame(0.0, 16, 8), &frame(2.0, 16, 8), 0.5));
        assert!(viewer.is_some(), "{:?}", lock(&i.shared.status));
        let export = i.interpolate_frames(1, [3, 4], &frame(5.0, 16, 8), &frame(7.0, 16, 8), 0.5);
        assert!(export.is_some(), "{:?}", lock(&i.shared.status));
        let scheds: Vec<serde_json::Value> = crate::worker::tests::recorded(&rec, "interp").iter().map(|l| l["sched"].clone()).collect();
        assert_eq!(scheds, [serde_json::json!({"class": "viewer", "rank": 0}), serde_json::json!({"class": "export", "rank": 1})]);
        let _ = std::fs::remove_dir_all(&d);
    }

    /// Flow Retime's Neural Model popup lists the worker's interpolation models in
    /// their order, with the panels' names; Hold at Cuts ▸ On's fallback is the default guard.
    #[test]
    fn neural_models_are_the_interp_models() {
        let ids: Vec<&str> = effectcraft_effects::flow_retime::NEURAL_MODELS.iter().map(|m| m.0).collect();
        // The popup keeps GMFSS Fortuna last (saved instances store the index); the worker
        // no longer has it, so such a request runs the AI Engine's model (`own_model`).
        assert_eq!(ids[..effectcraft_ml_protocol::INTERP_MODELS.len()], *effectcraft_ml_protocol::INTERP_MODELS);
        assert_eq!(ids[effectcraft_ml_protocol::INTERP_MODELS.len()..], ["gmfss-union"]);
        for (id, label) in &effectcraft_effects::flow_retime::NEURAL_MODELS[..effectcraft_ml_protocol::INTERP_MODELS.len()] {
            assert_eq!(crate::model_label(id), *label, "{id}");
        }
        assert_eq!(CUT_GUARD_ON, AiSettings::default().cut_threshold);
    }

    /// A host over the fake frame worker with `env` (the record file is `lines.jsonl` in `d`).
    fn fake_frames(name: &'static str, d: &Path, env: &[(&'static str, &str)]) -> (Arc<MlHost>, PathBuf) {
        let rec = d.join("lines.jsonl");
        let mut vars = vec![("EC_PROC_FAKE_RECORD", rec.display().to_string())];
        vars.extend(env.iter().map(|(k, v)| (*k, v.to_string())));
        (Arc::new(crate::worker::tests::fake_host_env("mlframes", name, d, vars)), rec)
    }

    /// A request's own model goes to the worker (others keep the AI Engine's), and
    /// its identity differs from the AI Engine's only when it runs with other settings.
    #[test]
    fn a_per_request_model_is_sent_and_keyed() {
        let name = "interp-own-model";
        let d = crate::worker::tests::scratch(name);
        let (host, rec) = crate::worker::tests::recording_host(name, &d, 0);
        let settings = AiSettings { cut_threshold: 0.0, ..AiSettings::default() };
        let engine = settings.model.clone();
        let i = Interp::with_limits(settings, Some(Arc::new(host)), scaled());
        let own = InterpOpts { model: Some("rife4.22".into()), cut_guard: None, flow: None };
        assert_ne!(engine, "rife4.22");
        let (a, b) = (frame(0.0, 16, 8), frame(2.0, 16, 8));
        assert!(i.interpolate_with(1, [1, 2], &a, &b, 0.5, None, &own).is_some(), "{:?}", lock(&i.shared.status));
        assert!(i.interpolate_frames(1, [1, 2], &a, &b, 0.25).is_some(), "{:?}", lock(&i.shared.status));
        let near = Near { before: &|| None, after: &|| None };
        assert_eq!(i.interpolate_many_with(1, [1, 2], &a, &b, &[0.5, 0.75], &near, &own).iter().filter(|f| f.is_some()).count(), 2);
        let models: Vec<serde_json::Value> = crate::worker::tests::recorded(&rec, "interp").iter().map(|l| l["model"].clone()).collect();
        assert_eq!(models, [serde_json::json!("rife4.22"), serde_json::json!(engine), serde_json::json!("rife4.22")]);
        let _ = std::fs::remove_dir_all(&d);

        // Keys: the AI Engine's settings keep `identity()`; another model or guard doesn't.
        let i = Interp::new(AiSettings::default(), Some(no_worker()));
        let id = i.identity();
        let with = |model: Option<&str>, cut_guard: Option<bool>| i.identity_with(&InterpOpts { model: model.map(str::to_string), cut_guard, flow: None });
        assert_eq!(with(None, None), id);
        assert_eq!(with(Some(AiSettings::default().model.as_str()), None), id, "the AI Engine's own model");
        assert_eq!(with(None, Some(true)), id, "On with the guard already on: the same threshold");
        assert_ne!(with(None, Some(false)), id, "Off: no guard");
        assert_ne!(with(Some("rife4.22"), None), id);
        assert_ne!(with(Some("rife4.22"), None), with(Some("rife4.9"), None), "two models never share a key");
        assert_eq!(with(Some("gmfss-union"), None), id, "lite: a retired model runs (and keys as) the AI Engine's");
        assert_eq!(with(Some("rife4.22"), None), with(Some("rife4.22"), None));
        // The AI Engine's guard off: On turns the default threshold on.
        let off = Interp::new(AiSettings { cut_threshold: 0.0, ..AiSettings::default() }, Some(no_worker()));
        let on = off.identity_with(&InterpOpts { model: None, cut_guard: Some(true), flow: None });
        assert_ne!(on, off.identity());
        assert_eq!(off.identity_with(&InterpOpts { model: None, cut_guard: Some(false), flow: None }), off.identity());
        assert_eq!(on, identity_of(&AiSettings { cut_threshold: CUT_GUARD_ON, ..AiSettings::default() }));
    }

    /// The AI Engine's threshold for Flow Retime's Motion Weighted / Cel Synth (0:
    /// off).
    #[test]
    fn cut_threshold_is_the_engines() {
        let i = Interp::new(AiSettings { cut_threshold: 0.6, ..AiSettings::default() }, Some(no_worker()));
        assert_eq!(FrameInterpolator::cut_threshold(&i), Some(0.6));
        let off = Interp::new(AiSettings { cut_threshold: 0.0, ..AiSettings::default() }, Some(no_worker()));
        assert_eq!(FrameInterpolator::cut_threshold(&off), None);
    }

    /// Hold at Cuts ▸ Off interpolates across a cut the AI Engine's guard holds;
    /// ▸ On holds it with the AI Engine's guard off.
    #[test]
    fn hold_at_cuts_overrides_the_engine_guard() {
        let (red, blue) = (Image::filled(16, 8, [0.9, 0.1, 0.1, 1.0]), Image::filled(16, 8, [0.1, 0.1, 0.9, 1.0]));
        let name = "interp-cut-off";
        let d = crate::worker::tests::scratch(name);
        let (host, _rec) = crate::worker::tests::recording_host(name, &d, 0);
        let i = Interp::with_limits(AiSettings::default(), Some(started(host)), scaled());
        let off = InterpOpts { model: None, cut_guard: Some(false), flow: None };
        let made = i.interpolate_with(7, [1, 2], &red, &blue, 0.7, None, &off).expect("the model's frame");
        assert_ne!(made.data[0], blue.data[0], "not held");
        assert_eq!(lock(&i.shared.status).cuts, 0);
        let _ = std::fs::remove_dir_all(&d);

        let name = "interp-cut-on";
        let d = crate::worker::tests::scratch(name);
        let (host, _rec) = crate::worker::tests::recording_host(name, &d, 0);
        let i = Interp::with_limits(AiSettings { cut_threshold: 0.0, ..AiSettings::default() }, Some(started(host)), scaled());
        let on = InterpOpts { model: None, cut_guard: Some(true), flow: None };
        let held = i.interpolate_with(7, [1, 2], &red, &blue, 0.7, None, &on).expect("the nearest frame");
        assert_eq!(held.data[0], blue.data[0], "held");
        assert_eq!(lock(&i.shared.status).cuts, 1);
        // The engine's own requests keep its guard (off): no verdict is reused across thresholds.
        let made = i.interpolate_frames(7, [1, 2], &red, &blue, 0.7).expect("the model's frame");
        assert_ne!(made.data[0], blue.data[0]);
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A frame file that can't be written (a full disk, a scanner holding it; here a
    /// folder in its place) fails that in-between only: AI frames stay on, and the next pair, with
    /// the file writable again, is made.
    #[test]
    fn an_exchange_file_that_cannot_be_written_fails_only_its_frame() {
        let name = "interp-file-error";
        let d = crate::worker::tests::scratch(name);
        let (host, _rec) = fake_frames(name, &d, &[]);
        let i = Interp::with_limits(AiSettings { cut_threshold: 0.0, ..AiSettings::default() }, Some(host.clone()), scaled_without_cap());
        let blocked = host.scratch_dir().unwrap().join(format!("ai-a-{}-{}.bin", std::process::id(), i.shared.install));
        std::fs::create_dir_all(&blocked).unwrap();
        assert!(i.interpolate_frames(1, [1, 2], &frame(0.0, 16, 8), &frame(2.0, 16, 8), 0.5).is_none());
        let st = lock(&i.shared.status).clone();
        assert!(!matches!(st.state, State::Error(_)), "{st:?}");
        assert!(st.last_error.contains("ai-a-"), "{st:?}");
        std::fs::remove_dir_all(&blocked).unwrap();
        assert!(i.interpolate_frames(2, [3, 4], &frame(0.0, 16, 8), &frame(2.0, 16, 8), 0.5).is_some(), "{:?}", lock(&i.shared.status));
        drop(i);
        host.stop();
        let _ = std::fs::remove_dir_all(&d);
    }

    /// The idle unload of AI frames doesn't start a worker to unload from: one stopped
    /// meanwhile (the slot's own idle stop, Free GPU Memory) stays stopped, and nothing is unloaded.
    #[test]
    fn the_idle_unload_starts_no_worker() {
        let name = "interp-idle-no-start";
        let d = crate::worker::tests::scratch(name);
        let (host, rec) = fake_frames(name, &d, &[]);
        let settings = AiSettings { cut_threshold: 0.0, idle_secs: 1, ..AiSettings::default() };
        let i = Interp::with_limits(settings, Some(host.clone()), scaled_without_cap());
        assert!(i.interpolate_frames(1, [1, 2], &frame(0.0, 16, 8), &frame(2.0, 16, 8), 0.5).is_some(), "{:?}", lock(&i.shared.status));
        host.stop();
        let deadline = Instant::now() + Duration::from_secs(30);
        while i.shared.state() != State::Idle {
            assert!(Instant::now() < deadline, "no idle unload: {:?}", i.shared.state());
            std::thread::sleep(Duration::from_millis(50));
        }
        assert_eq!(host.running_pid(), None, "no worker was started for the unload");
        assert!(crate::worker::tests::recorded(&rec, "unload").is_empty(), "nothing to unload from");
        drop(i);
        host.stop();
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A lasting file error moves the epoch once per retry period, not on
    /// every in-between (the viewer renders anew on each move, failed again at once and looped).
    #[test]
    fn a_lasting_file_error_moves_the_fingerprint_once_per_retry_period() {
        let name = "interp-file-retry";
        let d = crate::worker::tests::scratch(name);
        let (host, _rec) = fake_frames(name, &d, &[]);
        let limits = Limits { file_retry: Duration::from_millis(300), ..scaled_without_cap() };
        let i = Interp::with_limits(AiSettings { cut_threshold: 0.0, ..AiSettings::default() }, Some(host.clone()), limits);
        let blocked = host.scratch_dir().unwrap().join(format!("ai-a-{}-{}.bin", std::process::id(), i.shared.install));
        std::fs::create_dir_all(&blocked).unwrap();
        let f0 = i.fingerprint();
        assert!(i.interpolate_frames(1, [1, 2], &frame(0.0, 16, 8), &frame(2.0, 16, 8), 0.5).is_none());
        let f1 = i.fingerprint();
        assert_ne!(f1, f0, "the first error moves it");
        for n in 0..3u64 {
            assert!(i.interpolate_frames(2 + n, [10 + 2 * n, 11 + 2 * n], &frame(0.0, 16, 8), &frame(2.0, 16, 8), 0.5).is_none());
        }
        assert_eq!(i.fingerprint(), f1, "errors within the period don't move it");
        std::thread::sleep(Duration::from_millis(400));
        let f2 = i.fingerprint();
        assert_ne!(f2, f1, "the owed move comes after the period");
        assert_eq!(i.fingerprint(), f2, "once");
        assert!(!matches!(i.shared.state(), State::Error(_)));
        std::fs::remove_dir_all(&blocked).unwrap();
        drop(i);
        host.stop();
        let _ = std::fs::remove_dir_all(&d);
    }
}

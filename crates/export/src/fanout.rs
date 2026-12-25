//! One render for several Output Modules. A Render Queue item with two or more
//! modules (an H.264 review file and a ProRes master, say) shares its project, comp, Render
//! Settings and frame range across them; only what happens after the comp render differs (each
//! module's crop / resize, channels, depth, encoder and audio). [`export_many`] renders each
//! frame once and hands it to every module.
//!
//! - The calling thread renders: a [`Cx`] whose frames stop before the Output Module (`Role::Render`:
//!   sampled, upscaled, quantised, not cropped), through [`Cx::stream`] as any export (decode-ahead,
//!   the GPU cap, the AI ticket), into a [`Feed`] bounded by bytes ([`FEED_BYTES`]; at least one
//!   frame), in order.
//! - Each module runs today's export (`crate::export`) on its own thread; its [`Cx`]
//!   (`Role::Module`) takes the frames from the feed instead of rendering ([`stream_fed`]: its own
//!   workers crop / resize and convert them, its thread encodes in order), and mixes its own
//!   audio and loudness. A frame leaves the feed once every module still running has written it;
//!   the slowest module sets the pace.
//! - all of it counts against the frame budget ([`FeedCharges`]). A frame's permit
//!   stays with it until it leaves the feed, and a module charges its copy after [`Feed::take`], so
//!   a worker waiting for a frame holds nothing. Each keeps a floor as a stream does
//!   (`stream::State::holding`): the module frame the encoder needs next always goes, and the
//!   render's next frame once nothing of the render is left, so a frame larger than the budget
//!   runs alone instead of wedging. Everything else leaves the floors' bytes free: the floors stay
//!   inside any budget that holds them.
//! - A module that fails stops only itself (its error is its result); the others finish. A
//!   cancel (the progress callback) or a failed render stops them all: each removes its partial
//!   files as a cancelled export does.
//! - Progress is frames every module has written (each counted once); the `Timings:` line of the
//!   shared render is logged once, and each module logs its own (its encode / idle).
//!
//! Byte for byte, each module's file is its single-module export: the frame a module gets is the
//! one `Cx::frame` makes (`frame_async` before the Output Module, then the module's own
//! `crop_resize`), rendered by the same deterministic renderer.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::Duration;

use effectcraft_project::Comp;
use effectcraft_raster::Image;
use effectcraft_render::frame_budget::{FrameBudget, PIXEL_BYTES, Permit};
use web_time::Instant;

use crate::pipeline::Cx;
use crate::stream::{Shape, crop_resize_pixels, render_threads, run_stream};
use crate::{ExportError, Job, Note, Progress, Report, Result, State};

/// Frames the feed holds at most, in bytes (comp frames, f32 RGBA: 33 MB at 1080p, 133 MB at
/// 4K); one frame always fits.
pub(crate) const FEED_BYTES: usize = 1 << 30;

/// Another feed size for tests (0: [`FEED_BYTES`]).
static FEED_LIMIT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Hold at most `bytes` in a shared render's feed from now on (0: the default, [`FEED_BYTES`]).
/// Process-wide; for tests (a small feed with many frames in flight).
#[doc(hidden)]
pub fn set_feed_bytes(bytes: usize) {
    FEED_LIMIT.store(bytes, std::sync::atomic::Ordering::Relaxed);
}

fn feed_bytes() -> usize {
    match FEED_LIMIT.load(std::sync::atomic::Ordering::Relaxed) {
        0 => FEED_BYTES,
        n => n,
    }
}

/// A waiting thread looks again after this long (progress and cancel while modules encode).
const TICK: Duration = Duration::from_millis(50);

/// What a [`Cx`] is in a shared render.
#[derive(Clone, Default)]
pub(crate) enum Role {
    /// An export of its own.
    #[default]
    Alone,
    /// The shared render: its frames stop before the Output Module.
    Render,
    /// Output Module `index` of the item, fed by the shared render.
    Module(Arc<Feed>, usize),
}

impl Role {
    /// The Output Module's index in its item (0 alone; the loudness normaliser's key).
    pub(crate) fn module(&self) -> usize {
        match self {
            Role::Module(_, i) => *i,
            Role::Alone | Role::Render => 0,
        }
    }
}

thread_local! {
    /// The role of the next [`Cx`] made on this thread (a module thread sets it around its export).
    static ROLE: RefCell<Role> = const { RefCell::new(Role::Alone) };
}

/// The role of a [`Cx`] made now on this thread (`Cx::new`).
pub(crate) fn role_here() -> Role {
    ROLE.with(|r| r.borrow().clone())
}

/// The frames of the shared render that a running module still has to write (public for the
/// crate's tests only).
pub struct Feed {
    st: Mutex<FeedState>,
    cv: Condvar,
    /// Workers waiting for room or their turn in the budget wait here, so what only
    /// they care about wakes nobody else.
    room: Condvar,
    limit: usize,
    /// `None`: nothing is charged (tests of the feed alone).
    charges: Option<FeedCharges>,
}

/// What a shared render's frames count against the frame budget.
#[doc(hidden)]
pub struct FeedCharges {
    pub ledger: &'static FrameBudget,
    /// A frame while it renders (`Cx::frame_bytes`).
    pub render: u64,
    /// A rendered frame, from there until it leaves the feed.
    pub canvas: u64,
    /// Per module, what it holds of a frame besides the converted pixels: its copy and what its
    /// Crop and Resize make (`module_bytes`).
    pub work: Vec<u64>,
    /// Per module, the pixels it writes.
    pub pixels: Vec<u64>,
}

impl FeedCharges {
    /// The floors' bytes: the render's frame, and for each module still running a frame beside the
    /// one at its encoder (converted pixels at their deepest, 8 bytes a pixel).
    fn floors(&self, st: &FeedState) -> u64 {
        let module = |(m, _): (usize, &bool)| {
            let work = self.work.get(m).copied().unwrap_or(0);
            work.saturating_add(self.pixels.get(m).copied().unwrap_or(0).saturating_mul(16))
        };
        st.attached.iter().enumerate().filter(|(_, a)| **a).map(module).fold(self.render, u64::saturating_add)
    }

    /// `bytes` admitted now: always at a `floor`, else when the room left keeps the floors' bytes
    /// free. (A preview beside the export can eat into those: a floor then passes the limit, as
    /// the preview's own does.)
    fn admit(&self, st: &FeedState, bytes: u64, floor: bool) -> Option<Permit> {
        if floor {
            return self.ledger.try_admit(bytes, 0);
        }
        (self.ledger.room() >= bytes.saturating_add(self.floors(st))).then(|| self.ledger.try_admit(bytes, 1)).flatten()
    }
}

/// One module's stream (`stream_fed`), in positions of its frames, as
/// `stream::State`.
#[derive(Default)]
struct Turns {
    /// The next frame to be admitted: in order, so the one the encoder needs next is never behind
    /// a later one holding the room.
    next: u64,
    /// Frames before this one are written.
    emitted: u64,
    /// Frame `emitted` is at the encoder.
    encoding: bool,
}

struct FeedState {
    /// Each with what it holds of the budget.
    frames: BTreeMap<u64, (Arc<Image>, Option<Permit>)>,
    bytes: usize,
    /// The render's frames on their way to the feed, and the next one to admit.
    rendering: BTreeMap<u64, Permit>,
    render_next: u64,
    /// The render takes no more frames (its workers waiting for room leave).
    render_stopped: bool,
    /// Per module.
    turns: Vec<Turns>,
    /// Per module: every frame before this one is written.
    passed: Vec<u64>,
    /// Per module: still running and taking frames (audio-only modules never do).
    attached: Vec<bool>,
    /// Frames rendered so far (`0..rendered`).
    rendered: u64,
    /// The render ended: `Ok` when every frame is in, else why it stopped.
    end: Option<std::result::Result<(), String>>,
    cancelled: bool,
    /// Per module exporting again on its own (`module`): the frames it has
    /// written since; the progress counts them.
    again: Vec<Option<u64>>,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

fn image_bytes(img: &Image) -> usize {
    img.data.len().saturating_mul(std::mem::size_of::<effectcraft_raster::Px>())
}

impl Feed {
    /// A feed for modules that take frames (`attached`), holding at most `limit` bytes.
    pub fn new(attached: Vec<bool>, limit: usize) -> Feed {
        let n = attached.len();
        Feed {
            st: Mutex::new(FeedState {
                frames: BTreeMap::new(),
                bytes: 0,
                rendering: BTreeMap::new(),
                render_next: 0,
                render_stopped: false,
                turns: std::iter::repeat_with(Turns::default).take(n).collect(),
                passed: vec![0; n],
                attached,
                rendered: 0,
                end: None,
                cancelled: false,
                again: vec![None; n],
            }),
            cv: Condvar::new(),
            room: Condvar::new(),
            limit,
            charges: None,
        }
    }

    /// Everyone waiting looks again.
    fn wake(&self) {
        self.cv.notify_all();
        self.room.notify_all();
    }

    /// The frames count against the budget.
    #[doc(hidden)]
    pub fn charged(mut self, charges: FeedCharges) -> Feed {
        self.charges = Some(charges);
        self
    }

    /// The render's frame `k` may start, its permit admitted; frames are admitted
    /// in order. The floor: nothing of the render is left, in the feed or on its way. `false`: the
    /// render stops and the frame isn't to be made ([`Feed::push`] refuses anything from here on).
    #[doc(hidden)]
    pub fn admit_render(&self, k: u64) -> bool {
        let Some(c) = &self.charges else { return true };
        let mut st = lock(&self.st);
        loop {
            if st.cancelled || st.render_stopped || !st.attached.iter().any(|a| *a) {
                return false;
            }
            if st.render_next == k {
                let floor = st.frames.is_empty() && st.rendering.is_empty();
                if let Some(p) = c.admit(&st, c.render, floor) {
                    st.rendering.insert(k, p);
                    st.render_next = k.saturating_add(1);
                    drop(st);
                    self.room.notify_all();
                    return true;
                }
            }
            st = self.room.wait_timeout(st, TICK).unwrap_or_else(|e| e.into_inner()).0;
        }
    }

    /// The render's frame `k` is made: it keeps only its canvas.
    #[doc(hidden)]
    pub fn rendered(&self, k: u64) {
        let Some(c) = &self.charges else { return };
        if let Some(p) = lock(&self.st).rendering.get_mut(&k) {
            p.shrink(c.canvas);
        }
        self.room.notify_all();
    }

    /// The render takes no more frames: its workers waiting for room leave, and the
    /// frames that won't reach the feed give their bytes back.
    #[doc(hidden)]
    pub fn stop_render(&self) {
        let mut st = lock(&self.st);
        st.render_stopped = true;
        st.rendering.clear();
        drop(st);
        self.wake();
    }

    /// Module `m` starts a stream of frames (an encoder takes its first frame on
    /// its own, then the others): its positions start again.
    fn start_stream(&self, m: usize) {
        if let Some(t) = lock(&self.st).turns.get_mut(m) {
            *t = Turns::default();
        }
    }

    /// The frame at position `i` of module `m`'s stream, of `bytes`, may be copied:
    /// asked after [`Feed::take`], so a worker waiting for a frame holds nothing and the render
    /// keeps the room. Frames are admitted in order. The floor, as `stream::State::holding`: every
    /// frame before it is written or at the encoder, so a frame over the budget goes beside the
    /// encoder.
    #[doc(hidden)]
    pub fn admit_module(&self, m: usize, i: u64, bytes: u64) -> Result<Option<Permit>> {
        let Some(c) = &self.charges else { return Ok(None) };
        let mut st = lock(&self.st);
        loop {
            if st.cancelled {
                return Err(ExportError::Cancelled);
            }
            if !st.attached.get(m).copied().unwrap_or(false) {
                return Err(ExportError::Encode(format!("output module {} stopped", m + 1)));
            }
            let turn = st.turns.get(m).filter(|t| t.next == i);
            if let Some(floor) = turn.map(|t| t.next.saturating_sub(t.emitted).saturating_sub(u64::from(t.encoding)) == 0)
                && let Some(p) = c.admit(&st, bytes, floor)
            {
                if let Some(t) = st.turns.get_mut(m) {
                    t.next = i.saturating_add(1);
                }
                drop(st);
                self.room.notify_all();
                return Ok(Some(p));
            }
            st = self.room.wait_timeout(st, TICK).unwrap_or_else(|e| e.into_inner()).0;
        }
    }

    /// Position `i` of module `m`'s stream is at the encoder (the next frame's floor).
    #[doc(hidden)]
    pub fn at_encoder(&self, m: usize, i: u64) {
        if let Some(t) = lock(&self.st).turns.get_mut(m) {
            t.emitted = i;
            t.encoding = true;
        }
        self.room.notify_all();
    }

    /// Position `i` of module `m`'s stream is written ([`Feed::passed`] follows and
    /// wakes the waiters).
    #[doc(hidden)]
    pub fn written(&self, m: usize, i: u64) {
        if let Some(t) = lock(&self.st).turns.get_mut(m) {
            t.emitted = i.saturating_add(1);
            t.encoding = false;
        }
    }

    /// Add rendered frame `k` (the next in order), waiting while the feed is full; `tick` runs
    /// every [`TICK`] meanwhile (progress, cancel). `Err` when no module takes frames any more.
    pub fn push(&self, k: u64, img: Arc<Image>, tick: &mut dyn FnMut() -> Result<()>) -> Result<()> {
        let size = image_bytes(&img);
        let mut st = lock(&self.st);
        loop {
            if st.cancelled {
                return Err(ExportError::Cancelled);
            }
            if !st.attached.iter().any(|a| *a) {
                return Err(ExportError::Encode("no output module takes frames".into()));
            }
            if st.render_stopped {
                return Err(ExportError::Encode("a frame failed to render".into()));
            }
            if st.frames.is_empty() || st.bytes.saturating_add(size) <= self.limit {
                break;
            }
            st = self.cv.wait_timeout(st, TICK).unwrap_or_else(|e| e.into_inner()).0;
            drop(st);
            tick()?;
            st = lock(&self.st);
        }
        st.bytes = st.bytes.saturating_add(size);
        let permit = st.rendering.remove(&k); // It stays with the frame
        st.frames.insert(k, (img, permit));
        st.rendered = st.rendered.max(k.saturating_add(1));
        drop(st);
        self.cv.notify_all();
        Ok(())
    }

    /// Frame `k` for module `m`, waiting until it is rendered.
    pub fn take(&self, m: usize, k: u64) -> Result<Arc<Image>> {
        let mut st = lock(&self.st);
        loop {
            if st.cancelled {
                return Err(ExportError::Cancelled);
            }
            // A module that stopped (it failed) waits for no frame: its workers end.
            if !st.attached.get(m).copied().unwrap_or(false) {
                return Err(ExportError::Encode(format!("output module {} stopped", m + 1)));
            }
            if let Some((img, _)) = st.frames.get(&k) {
                return Ok(img.clone());
            }
            if k < st.rendered || st.passed.get(m).is_some_and(|p| k < *p) {
                return Err(ExportError::Encode(format!("frame {k} left the shared render before output module {} wrote it", m + 1)));
            }
            match &st.end {
                Some(Err(why)) => return Err(ExportError::Encode(why.clone())),
                Some(Ok(())) => return Err(ExportError::Encode(format!("frame {k} is not in the shared render"))),
                None => {}
            }
            st = self.cv.wait_timeout(st, TICK).unwrap_or_else(|e| e.into_inner()).0;
        }
    }

    /// Module `m` wrote frame `k` (and every one before it).
    pub fn passed(&self, m: usize, k: u64) {
        let mut st = lock(&self.st);
        if let Some(p) = st.passed.get_mut(m) {
            *p = (*p).max(k.saturating_add(1));
        }
        Self::prune(&mut st);
        drop(st);
        self.wake();
    }

    /// Module `m` takes no more frames (it finished or failed; its waiting takes end).
    pub fn detach(&self, m: usize) {
        let mut st = lock(&self.st);
        if let Some(a) = st.attached.get_mut(m) {
            *a = false;
        }
        Self::prune(&mut st);
        drop(st);
        self.wake();
    }

    /// The render ended (`Ok`: every frame is in).
    pub fn end(&self, r: std::result::Result<(), String>) {
        lock(&self.st).end.get_or_insert(r);
        self.wake();
    }

    /// The shared render returned `r`: a cancel stops every module as [`Feed::cancel`] does (in
    /// the same step, so no module sees the render's end as a failure, `Encode("cancelled")`,
    /// and keeps its partial files), any other result is its [end](Feed::end).
    pub fn ended(&self, r: &Result<()>) {
        let mut st = lock(&self.st);
        match r {
            Err(ExportError::Cancelled) => st.cancelled = true,
            Ok(()) => drop(st.end.get_or_insert(Ok(()))),
            Err(e) => drop(st.end.get_or_insert(Err(e.to_string()))),
        }
        drop(st);
        self.wake();
    }

    /// Stop every module (they remove their partial files).
    pub fn cancel(&self) {
        lock(&self.st).cancelled = true;
        self.wake();
    }

    pub fn cancelled(&self) -> bool {
        lock(&self.st).cancelled
    }

    /// Frames every module still running has written (all rendered ones once none runs).
    pub fn done(&self) -> u64 {
        let st = lock(&self.st);
        // And no more than a module exporting again has written.
        st.again.iter().flatten().fold(Self::low(&st), |d, a| d.min(*a))
    }

    /// Module `m` (detached) exports again on its own and has written `done`
    /// frames of it: the progress steps back to it and follows it.
    #[doc(hidden)]
    pub fn exporting_again(&self, m: usize, done: u64) {
        if let Some(a) = lock(&self.st).again.get_mut(m) {
            *a = Some(done);
        }
        self.cv.notify_all();
    }

    /// Bytes held now.
    pub fn bytes(&self) -> usize {
        lock(&self.st).bytes
    }

    fn low(st: &FeedState) -> u64 {
        st.passed.iter().zip(&st.attached).filter(|(_, a)| **a).map(|(p, _)| *p).min().unwrap_or(st.rendered)
    }

    fn prune(st: &mut FeedState) {
        let low = Self::low(st);
        while let Some((&k, _)) = st.frames.first_key_value() {
            if k >= low {
                break;
            }
            if let Some((img, _permit)) = st.frames.remove(&k) {
                st.bytes = st.bytes.saturating_sub(image_bytes(&img));
            }
        }
    }

    /// Wait at most [`TICK`] for a change.
    fn wait(&self) {
        let st = lock(&self.st);
        drop(self.cv.wait_timeout(st, TICK).unwrap_or_else(|e| e.into_inner()));
    }
}

/// Whether `jobs` can share one render: two or more, one project, footage source, accelerator,
/// expression host and sink, one comp with equal Render Settings, renders that don't run in
/// passes (deferred GPU readbacks) with overlap on, and no image sequence that skips existing
/// files (its modules would want other frames). Otherwise [`export_many`] exports them one by one.
pub fn can_share(jobs: &[Job]) -> bool {
    share_blocker(jobs).is_none()
}

/// Why [`can_share`] says no: the first clause that fails, or `None` when the jobs
/// share one render. The nvenc tests assert on it, so a failure names its cause (the pipeline's
/// process-wide switch, "render overlap is off", once looked like a flaky `can_share`).
pub fn share_blocker(jobs: &[Job]) -> Option<&'static str> {
    let Some(first) = jobs.first() else { return Some("no jobs") };
    if jobs.len() < 2 {
        return Some("fewer than two jobs");
    }
    let accel = |j: &Job| j.accel.map(|a| a as *const dyn effectcraft_render::Accelerator as *const ());
    let expr = |j: &Job| j.expr.map(|e| e as *const dyn effectcraft_render::ExprHost as *const ());
    let sink = |j: &Job| j.sink.map(|s| s as *const crate::Sink as *const ());
    let clauses: [(&'static str, &dyn Fn(&Job) -> bool); 8] = [
        ("different projects", &|j| std::ptr::eq(j.project, first.project)),
        ("different footage sources", &|j| std::ptr::addr_eq(j.footage, first.footage)),
        ("different accelerators", &|j| accel(j) == accel(first)),
        ("different expression hosts", &|j| expr(j) == expr(first)),
        ("different sinks", &|j| sink(j) == sink(first)),
        ("different comps", &|j| j.comp == first.comp),
        ("different Render Settings or nested switches", &|j| j.settings == first.settings && j.nested_switches == first.nested_switches),
        ("an image sequence that skips existing files", &|j| !(j.settings.skip_existing && j.output.format.is_sequence())),
    ];
    if let Some((why, _)) = clauses.iter().find(|(_, ok)| !jobs.iter().all(ok)) {
        return Some(why);
    }
    // And one of them takes frames (audio-only modules render nothing).
    if jobs.iter().all(|j| j.output.format.is_audio_only()) {
        return Some("only audio-only modules");
    }
    if effectcraft_render::passes::is_deferred(first.accel) {
        return Some("a deferred GPU render (it runs in passes)");
    }
    if !crate::pipeline::overlap() {
        return Some("render overlap is off");
    }
    if cfg!(target_arch = "wasm32") {
        return Some("wasm32");
    }
    None
}

/// Export every job (each an Output Module of one Render Queue item), rendering the frames once
/// when they [can share](can_share) a render, else one after another (a cancel stops the rest).
/// One result per job, in order; `progress` (frames every module has written) returning `false`
/// cancels all of them.
pub fn export_many(jobs: &[Job], progress: &mut dyn FnMut(&Progress) -> bool) -> Vec<Result<Report>> {
    if !can_share(jobs) {
        let mut out = Vec::with_capacity(jobs.len());
        for job in jobs {
            let stop = out.last().is_some_and(|r| matches!(r, Err(ExportError::Cancelled)));
            out.push(if stop { Err(ExportError::Cancelled) } else { crate::export(job, progress) });
        }
        return out;
    }
    shared(jobs, progress)
}

fn shared(jobs: &[Job], progress: &mut dyn FnMut(&Progress) -> bool) -> Vec<Result<Report>> {
    let t0 = Instant::now();
    let Some(first) = jobs.first() else { return vec![] };
    let mut cx = Cx::new(first);
    cx.fan = Role::Render;
    let Some(comp) = cx.comp().cloned() else { return jobs.iter().map(|_| Err(ExportError::NoComp)).collect() };
    let total = cx.settings.frame_count(&comp);
    // One ledger for the item: its render's.
    let canvas = cx.converted_bytes(&comp, false);
    let (work, pixels) = jobs.iter().map(|j| module_bytes(j, &comp, canvas)).unzip();
    let charges = FeedCharges { ledger: cx.frame_ledger(), render: cx.frame_bytes(&comp), canvas, work, pixels };
    let feed = Arc::new(Feed::new(jobs.iter().map(|j| !j.output.format.is_audio_only()).collect(), feed_bytes()).charged(charges));
    std::thread::scope(|s| {
        // A panicking progress callback: the scope joins the modules, and they
        // wait for a render that is gone.
        let _stop = OnPanic(|| feed.cancel());
        let mut threads = Vec::with_capacity(jobs.len());
        let switches = crate::nvenc::TestSwitches::here();
        for (m, job) in jobs.iter().enumerate() {
            let fed = feed.clone();
            let spawned = std::thread::Builder::new().name(format!("ec-module-{}", m + 1)).spawn_scoped(s, move || {
                switches.apply();
                // A panic outside its stream (the loudness pass, the encoder's
                // set-up): the feed would keep its frames, and the render and the others wait.
                let _stop = OnPanic(|| fed.detach(m));
                let r = module(job, &fed, m);
                fed.detach(m);
                r
            });
            threads.push(spawned.map_err(|e| {
                feed.detach(m);
                ExportError::Encode(format!("output module {} thread: {e}", m + 1))
            }));
        }
        let mut st = State { t0, total, done: 0, progress, clock: Some(&cx.clock), footage: Some(cx.footage), last_call: f64::NEG_INFINITY };
        let rendered = render(&cx, &comp, &feed, &mut st);
        feed.ended(&rendered);
        // The modules finish encoding: progress (and cancel) meanwhile.
        while threads.iter().any(|t| t.as_ref().is_ok_and(|h| !h.is_finished())) {
            feed.wait();
            if ticked(&feed, &mut st).is_err() {
                feed.cancel();
            }
        }
        let shared_notes = cx.watch.notes();
        // And its other notes (an AI upscale output that fell back) are every module's.
        let render_notes = lock(&cx.notes).clone();
        let mut times = cx.clock.finish(t0.elapsed().as_secs_f64(), cx.footage.decode_counters());
        times.decode_wait = cx.watch.wait_seconds();
        log::info!(target: "effectcraft_export", "Timings: one render for {} output modules: {}", jobs.len(), times.line());
        threads
            .into_iter()
            .map(|t| {
                let mut r = t.and_then(|h| h.join().unwrap_or_else(|_| Err(ExportError::Encode("an output module failed to encode".into()))));
                // The shared render's failed footage reads are every module's warnings.
                if let Ok(rep) = &mut r {
                    let notes = render_notes.iter().map(|n| (n, false)).chain(shared_notes.iter().map(|n| (n, true)));
                    for (n, warning) in notes {
                        if let Some(x) = rep.notes.iter_mut().find(|x| &x.text == n) {
                            x.warning |= warning;
                        } else {
                            rep.notes.push(Note { text: n.clone(), warning });
                        }
                    }
                }
                r
            })
            .collect()
    })
}

/// What module `job` holds of a frame besides the converted pixels (its copy of the
/// `canvas`, what its Crop and Resize make), and the pixels it writes.
fn module_bytes(job: &Job, comp: &Comp, canvas: u64) -> (u64, u64) {
    let (w, h) = job.output.output_size(comp, job.settings);
    let pixels = u64::from(w).saturating_mul(u64::from(h));
    // What Crop makes, before Resize: padded, it can be bigger than both.
    (canvas.saturating_add(crop_resize_pixels(job, comp).saturating_mul(PIXEL_BYTES)), pixels)
}

/// Runs when a stream's closure panics: `run_stream` ends only after its workers,
/// so those waiting in the feed must be told.
struct OnPanic<F: Fn()>(F);

impl<F: Fn()> Drop for OnPanic<F> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            (self.0)();
        }
    }
}

/// A guard that stops the render when a render panics (see [`OnPanic`]).
pub(crate) fn stop_on_panic(feed: &Feed) -> impl Drop + '_ {
    OnPanic(move || feed.stop_render())
}

/// The shared render: every frame once, into the feed, in order.
fn render(cx: &Cx, comp: &Comp, feed: &Feed, st: &mut State) -> Result<()> {
    st.advance(0)?;
    let ks: Vec<u64> = (0..st.total).collect();
    let st = std::cell::RefCell::new(st);
    effectcraft_render::passes::block_on(cx.stream_owned(
        comp,
        &ks,
        false, // The frames stay in the feed (not recycled)
        Some(feed),
        |k, img| {
            feed.rendered(k);
            Arc::new(img)
        },
        |k, img| {
            // A panicking progress callback ends in the stream's consumer, and
            // the stream then joins workers waiting for room.
            let _stop = stop_on_panic(feed);
            let mut st = st.borrow_mut();
            let r = feed.push(k, img, &mut || ticked(feed, &mut st)).and_then(|()| ticked(feed, &mut st));
            if r.is_err() {
                feed.stop_render(); // A cancel by the progress callback too
            }
            r
        },
    ))
}

/// Progress: the frames every module has written; `Err(Cancelled)` when the callback says stop.
fn ticked(feed: &Feed, st: &mut State) -> Result<()> {
    if feed.cancelled() {
        return Err(ExportError::Cancelled);
    }
    let done = feed.done().min(st.total);
    // A module exporting again from its first frame: the progress steps back.
    st.done = st.done.min(done);
    let n = done.saturating_sub(st.done);
    // (`advance(0)` always calls back: at most every TICK here)
    if n > 0 || st.t0.elapsed().as_secs_f64() - st.last_call >= TICK.as_secs_f64() { st.advance(n) } else { Ok(()) }
}

/// Output Module `m`: today's export of `job`, its frames from `feed`.
fn module(job: &Job, feed: &Arc<Feed>, m: usize) -> Result<Report> {
    ROLE.with(|r| *r.borrow_mut() = Role::Module(feed.clone(), m));
    let r = crate::export(job, &mut |_| !feed.cancelled());
    ROLE.with(|r| *r.borrow_mut() = Role::Alone);
    // NVENC failed mid-export under Automatic: the feed can't rewind, so the module
    // leaves it and exports again on its own, in software (`encode::movie` says why).
    if job.output.encoder == effectcraft_project::render_queue::VideoEncoder::Auto
        && let Err(e) = &r
        && let Some(why) = crate::nvenc::mid_export_failure(e)
        && !feed.cancelled()
    {
        log::warn!(target: "effectcraft_export", "NVENC failed mid-export ({why}); output module {} renders again on the software encoder", m + 1);
        feed.exporting_again(m, 0); // The progress follows it
        feed.detach(m);
        crate::nvenc::set_failure(Some(why));
        let again = crate::export(job, &mut |p| {
            feed.exporting_again(m, p.done);
            !feed.cancelled()
        });
        crate::nvenc::set_failure(None);
        return again;
    }
    r
}

/// A module's [`Cx::stream_deep`]: frames `ks` from the shared render, each cropped / resized
/// for the module and turned into `T` by `render` on the module's workers, then consumed in
/// order on its thread.
pub(crate) fn stream_fed<T: Send>(
    cx: &Cx,
    feed: &Feed,
    m: usize,
    ks: &[u64],
    deep: bool,
    render: &(impl Fn(u64, Image) -> T + Sync),
    consume: &mut impl FnMut(u64, T) -> Result<()>,
) -> Result<()> {
    let shape = Shape::new(render_threads(), None);
    let shape = if deep { shape.deep() } else { shape };
    cx.clock.set_threads(shape.workers);
    let at = |i: u64| usize::try_from(i).ok().and_then(|i| ks.get(i)).copied().unwrap_or(u64::MAX);
    // The frame budget, charged once the frame is here (`Feed::admit_module`).
    let (work, pixels) = feed.charges.as_ref().map_or((0, 0), |c| (c.work.get(m).copied().unwrap_or(0), c.pixels.get(m).copied().unwrap_or(0)));
    let converted = pixels.saturating_mul(if deep { 8 } else { 4 });
    let bytes = work.saturating_add(converted);
    feed.start_stream(m);
    run_stream(
        0..ks.len() as u64,
        shape,
        |i| {
            let _stop = OnPanic(|| feed.detach(m));
            let img = feed.take(m, at(i))?;
            let permit = feed.admit_module(m, i, bytes)?;
            Ok((cx.crop_resize(Arc::unwrap_or_clone(img)), permit))
        },
        |i, img: Result<(Image, Option<Permit>)>| {
            let _stop = OnPanic(|| feed.detach(m));
            img.map(|(img, mut permit)| {
                let t = render(at(i), img);
                if let Some(p) = permit.as_mut() {
                    p.shrink(converted);
                    feed.room.notify_all();
                }
                (t, permit)
            })
        },
        |i, t| {
            let _stop = OnPanic(|| feed.detach(m));
            let k = at(i);
            feed.at_encoder(m, i);
            // A module that fails stops taking frames at once. Its workers waiting
            // for later frames end, and it no longer holds frames in the feed: a feed full of
            // frames it would never write kept the render, and with it every module, waiting.
            // The converted pixels' permit goes with the encoder's work.
            match t.and_then(|(t, _permit)| consume(k, t)) {
                Ok(()) => {
                    feed.written(m, i);
                    feed.passed(m, k);
                    Ok(())
                }
                Err(e) => {
                    feed.detach(m);
                    Err(e)
                }
            }
        },
        Some(&cx.clock),
        None,
    )
}

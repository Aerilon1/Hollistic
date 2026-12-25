//! The playback simulation: the real [`EffectcraftApp`] in an egui_kittest
//! [`Harness`], stepped at a fake 60 Hz vsync paced to the wall clock, with a fake audio device
//! that pulls the app's feed on its own thread in 480-frame periods at 48 kHz (Windows' shared
//! mode), also paced to the wall clock. The frame workers, the audio feeder and the UI thread
//! therefore compete for the CPU as in the app; nothing needs a display or a sound card.
//!
//! The CPU path gives the harness a renderer that drops texture uploads (no GPU at all: the
//! viewer composites on the CPU, its texture uploads aren't timed). `--gpu` gives it egui-wgpu
//! on the adapter the headless compositor picks (as the `ui_gpu` test does), so the app sets up
//! its GPU compositor on that device as the desktop app does; textures upload, nothing is drawn
//! to a screen.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use effectcraft_engine::Session;
use effectcraft_engine::project::ItemId;
use effectcraft_ui_egui::EffectcraftApp;
use effectcraft_ui_egui::audio::{AudioDevice, AudioFeed};
use effectcraft_ui_egui::frames::FrameKey;
use effectcraft_ui_egui::playback_stats::preview_clock;
use egui_kittest::Harness;

use super::metrics::{Event, EventKind, Feed, Pull, Shown, Trace, Vsync};

/// The fake device's sample rate and period (WASAPI shared mode: 10 ms).
pub const RATE: u32 = 48_000;
pub const PERIOD: u32 = 480;
/// The fake display's default refresh interval (60 Hz).
pub const VSYNC: f64 = 1.0 / 60.0;

/// The fake display's refresh rate (Hz, as f64 bits; `perf --display-hz`).
static DISPLAY_HZ: AtomicU64 = AtomicU64::new(0x404E_0000_0000_0000); // 60.0

/// Set the fake display's refresh rate (Hz) for the process.
pub fn set_display_hz(hz: f64) {
    if hz.is_finite() && hz > 0.0 {
        DISPLAY_HZ.store(hz.to_bits(), Ordering::Relaxed);
    }
}

/// `perf --default-limits`: the `--gpu` device on egui's fixed default limits
/// (textures up to 8192 px) instead of the adapter's, as the harness had when it found the
/// effect textures over the limit.
static DEFAULT_LIMITS: AtomicBool = AtomicBool::new(false);

/// Set [`DEFAULT_LIMITS`] for the process.
pub fn set_default_limits(on: bool) {
    DEFAULT_LIMITS.store(on, Ordering::Relaxed);
}

/// Whether the `--gpu` device has egui's default limits.
pub fn default_limits() -> bool {
    DEFAULT_LIMITS.load(Ordering::Relaxed)
}

/// The `--gpu` device's uncaptured errors since the last [`take_uncaptured`]. The
/// harness records them instead of wgpu's default handler panicking the thread that met one
/// (the app's handler retires its GPU compositor): a run that has any fails.
static UNCAPTURED: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// The uncaptured GPU errors since the last call.
pub fn take_uncaptured() -> Vec<String> {
    std::mem::take(&mut *lock(&UNCAPTURED))
}

/// The fake display's refresh rate (Hz).
pub fn display_hz() -> f64 {
    f64::from_bits(DISPLAY_HZ.load(Ordering::Relaxed))
}

/// The fake display's refresh interval (s): its vsync, and what a UI hitch is
/// measured against (the app measures its display's the same way, `playback_stats::DisplayRate`).
pub fn vsync() -> f64 {
    1.0 / display_hz()
}
/// The viewer window's size (as the UI tests).
const WINDOW: [f32; 2] = [1400.0, 900.0];
/// How long a run goes on past its end for an edit's new content to show (s).
const EDIT_GRACE: f64 = 15.0;

/// The run's clock: seconds since it started.
#[derive(Clone, Copy, Debug)]
pub struct Clock(Instant);

impl Clock {
    pub fn start() -> Clock {
        Clock(Instant::now())
    }

    pub fn now(&self) -> f64 {
        self.0.elapsed().as_secs_f64()
    }

    /// Wait until `t`: sleep to within 1.5 ms of it, then yield (sleep alone can overshoot).
    pub fn wait_until(&self, t: f64) {
        loop {
            let left = t - self.now();
            if left <= 0.0 {
                return;
            }
            if left > 0.0015 {
                std::thread::sleep(Duration::from_secs_f64(left - 0.0015));
            } else {
                std::thread::yield_now();
            }
        }
    }
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// What the fake device saw: every pull and every feed it was given.
#[derive(Default)]
pub struct DeviceLog {
    pub pulls: Vec<Pull>,
    pub feeds: Vec<(Arc<AudioFeed>, f64)>,
    /// The device thread's worst lateness against its schedule (s): a harness health check.
    pub late_max: f64,
    /// Periods the thread woke too late to pull ([`catch_up`]): played as
    /// silence and not logged as pulls, so not counted as underruns. A harness health check.
    pub missed: u64,
}

/// The device thread's next period after waking at `now` for period `n` (due at
/// `started + n * period`), and how many periods it missed: a device's clock doesn't wait for a
/// late callback, so a whole period late or more skips to the current one.
pub fn catch_up(n: u64, started: f64, now: f64, period: f64) -> (u64, u64) {
    let due = started + n as f64 * period;
    if now - due < period {
        return (n, 0);
    }
    let current = ((now - started) / period).floor().max(0.0) as u64;
    (current.max(n), current.saturating_sub(n))
}

/// A fake audio output: its own thread pulls one period from the feed every 10 ms of wall time
/// and logs it. It reports a latency of two periods, as the desktop's device reports its own
/// latency plus the buffer, and its samples are heard one period after a pull ([`Trace`]).
pub struct FakeDevice {
    log: Arc<Mutex<DeviceLog>>,
    clock: Clock,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl FakeDevice {
    pub fn new(log: Arc<Mutex<DeviceLog>>, clock: Clock) -> FakeDevice {
        FakeDevice { log, clock, stop: Arc::new(AtomicBool::new(false)), thread: None }
    }
}

impl AudioDevice for FakeDevice {
    fn sample_rate(&self) -> u32 {
        RATE
    }

    fn start(&mut self, feed: Arc<AudioFeed>) -> Result<(), String> {
        self.stop();
        let stop = Arc::new(AtomicBool::new(false));
        self.stop = stop.clone();
        let started = self.clock.now();
        let index = {
            let mut l = lock(&self.log);
            l.feeds.push((feed.clone(), started));
            l.feeds.len() - 1
        };
        let (log, clock) = (self.log.clone(), self.clock);
        let period = f64::from(PERIOD) / f64::from(RATE);
        let thread = std::thread::Builder::new()
            .name("perf-audio-device".into())
            .spawn(move || {
                let mut buf = vec![0.0f32; PERIOD as usize * 2];
                let mut n: u64 = 0;
                while !stop.load(Ordering::Relaxed) {
                    let due = started + n as f64 * period;
                    clock.wait_until(due);
                    let now = clock.now();
                    let late = now - due;
                    // A device's clock doesn't wait for a late callback: the periods this thread
                    // missed played as silence.
                    let (next, missed) = catch_up(n, started, now, period);
                    n = next;
                    let before = feed.consumed();
                    feed.pull(&mut buf);
                    let real = feed.consumed().saturating_sub(before).min(u64::from(PERIOD)) as u32;
                    let finished = feed.finished();
                    let mut l = lock(&log);
                    l.late_max = l.late_max.max(late);
                    l.missed += missed;
                    let loud = super::metrics::first_loud(&buf, real as usize);
                    l.pulls.push(Pull { at: now, feed: index, before, real, frames: PERIOD, finished, loud });
                    drop(l);
                    n += 1;
                }
            })
            .map_err(|e| e.to_string())?;
        self.thread = Some(thread);
        Ok(())
    }

    fn stop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }

    fn latency_frames(&self) -> u64 {
        2 * u64::from(PERIOD)
    }
}

impl Drop for FakeDevice {
    fn drop(&mut self) {
        self.stop();
    }
}

/// The CPU path's renderer: texture uploads are dropped, nothing is drawn.
struct NoGpu;

impl egui_kittest::TestRenderer for NoGpu {
    fn handle_delta(&mut self, delta: &mut egui::TexturesDelta) {
        delta.clear();
    }

    fn render(&mut self, _: &egui::Context, _: &egui::FullOutput) -> Result<image::RgbaImage, String> {
        Err("perf: the CPU path draws nothing".into())
    }
}

/// egui_kittest's wgpu setup on the adapter named `name` (`name (Backend)`), as the `ui_gpu`
/// test: left alone it prefers a CPU adapter (WARP on Windows).
fn same_adapter(name: String) -> eframe::egui_wgpu::WgpuSetup {
    let mut setup = egui_kittest::wgpu::default_wgpu_setup();
    if let eframe::egui_wgpu::WgpuSetup::CreateNew(c) = &mut setup {
        // The desktop app's device (`apps/effectcraft/src/main.rs` `wgpu_options`): the adapter's
        // own limits with textures capped at 16384 px, and no indirect-call validation. egui's
        // fixed default limits made the compositor's large textures invalid here.
        c.instance_descriptor.flags = c.instance_descriptor.flags.difference(eframe::wgpu::InstanceFlags::VALIDATION_INDIRECT_CALL);
        // `--default-limits` keeps egui's.
        c.device_descriptor = if default_limits() {
            c.device_descriptor.clone()
        } else {
            Arc::new(|adapter| {
                let l = adapter.limits();
                eframe::wgpu::DeviceDescriptor {
                    label: Some("Hollistic device (perf)"),
                    required_limits: eframe::wgpu::Limits { max_texture_dimension_2d: l.max_texture_dimension_2d.min(16384), ..l },
                    ..Default::default()
                }
            })
        };
        let fallback = c.native_adapter_selector.take();
        c.native_adapter_selector = Some(Arc::new(move |adapters, surface| {
            let named = |a: &&eframe::wgpu::Adapter| format!("{} ({:?})", a.get_info().name, a.get_info().backend) == name;
            match (adapters.iter().find(named), &fallback) {
                (Some(a), _) => Ok(a.clone()),
                (None, Some(f)) => f(adapters, surface),
                (None, None) => adapters.first().cloned().ok_or_else(|| "No adapter found".to_owned()),
            }
        }));
    }
    setup
}

/// The adapter `--gpu` uses (the headless compositor's pick), or why there is none.
pub fn gpu_adapter() -> Result<String, String> {
    let probe = effectcraft_gpu::Gpu::headless().ok_or("--gpu: no GPU adapter")?;
    Ok(effectcraft_engine::render::Accelerator::name(&probe))
}

/// The app on `session` in a harness; `gpu`: the adapter name for the GPU path.
pub fn harness(mut session: Session, gpu: Option<String>, log: Arc<Mutex<DeviceLog>>, clock: Clock) -> Harness<'static, EffectcraftApp> {
    // The setting too (on by default now): the first settings apply sets the flag
    // from it. The prefill runs turn both on.
    session.prefs.previews.cache_frames_when_idle = false;
    // The memory readings start as the app's do at launch (the frame budget and the
    // cache budgets follow the machine, or the `--lowend` one, from the first seconds).
    session.start_memory_reading();
    // On 12 threads or fewer (an emulated run) the physical cores are read
    // before the app, which no longer waits for them: the frame pool has its core reserve from the
    // start. 16 threads never read them.
    if effectcraft_engine::hardware::render_reserve_pending(effectcraft_engine::sysinfo::cpu_cores().clamp(2, 16)) {
        let _ = effectcraft_ml_protocol::emulate::physical_cores();
    }
    let mut app = EffectcraftApp::new(session);
    app.hooks.audio_device = Some(Box::new(move |_| Some(Box::new(FakeDevice::new(log.clone(), clock)) as Box<dyn AudioDevice>)));
    // Repeatable starts: only the frame on screen is cached when Play is pressed.
    app.ui.cache_when_idle = false;
    // egui's `predicted_dt` is the fake display's interval (kittest's default step is
    // 1/4 s; eframe leaves egui's default, 1/60 s): the app aims its picture that far ahead.
    let b = Harness::builder().with_size(egui::vec2(WINDOW[0], WINDOW[1])).with_pixels_per_point(1.0).with_step_dt(vsync() as f32);
    let b = match gpu {
        // Each step also submits as eframe's paint does (the default).
        // Both through `Submitting` (it records the device's uncaptured errors).
        Some(name) => b.renderer(Submitting::new(same_adapter(name), submit_probe())),
        None => b.renderer(NoGpu),
    };
    b.build_eframe(|_| app)
}

/// `perf --no-submit` turns [`submit_probe`] off for the process.
static SUBMIT: AtomicBool = AtomicBool::new(true);

/// Model eframe's per-frame queue use in `--gpu` or not (`perf --no-submit`).
pub fn set_submit(on: bool) {
    SUBMIT.store(on, Ordering::Relaxed);
}

/// Whether `--gpu` models eframe's per-frame queue use: kittest's step never
/// submits, so the harness missed the stall of a UI-thread queue call while the compositor's work
/// held the device. on by default (it shifts every GPU number:
/// the step's time includes the submit; the history marks it, `harness.submit`); off with `perf
/// --no-submit` or `EFFECTCRAFT_PERF_SUBMIT=0`, for comparisons with runs before the change.
pub fn submit_probe() -> bool {
    SUBMIT.load(Ordering::Relaxed) && std::env::var_os("EFFECTCRAFT_PERF_SUBMIT").is_none_or(|v| v != "0")
}

/// The per-step submits' times (ms) since the last [`take_submits`].
static SUBMITS: Mutex<Vec<f64>> = Mutex::new(Vec::new());

/// The submits [`Submitting`] timed since the last call.
pub fn take_submits() -> Vec<f64> {
    std::mem::take(&mut *lock(&SUBMITS))
}

/// egui-wgpu's test renderer plus, after each step's texture uploads, a small
/// `write_buffer` and a `submit` on the app's queue, as eframe's paint does every frame (buffer
/// writes, submit, present), timed into [`SUBMITS`].
struct Submitting {
    inner: egui_kittest::wgpu::WgpuTestRenderer,
    /// `false`: only the uncaptured-error recording (`perf --no-submit`).
    submit: bool,
    state: std::sync::OnceLock<eframe::egui_wgpu::RenderState>,
    buffer: std::sync::OnceLock<eframe::wgpu::Buffer>,
}

impl Submitting {
    fn new(setup: eframe::egui_wgpu::WgpuSetup, submit: bool) -> Submitting {
        Submitting { inner: egui_kittest::wgpu::WgpuTestRenderer::from_setup(setup), submit, state: Default::default(), buffer: Default::default() }
    }
}

impl egui_kittest::TestRenderer for Submitting {
    fn setup_eframe(&self, cc: &mut eframe::CreationContext<'_>, frame: &mut eframe::Frame) {
        self.inner.setup_eframe(cc, frame);
        if let Some(rs) = &cc.wgpu_render_state {
            let _ = self.state.set(rs.clone());
            // Recorded, not wgpu's default panic ([`UNCAPTURED`]).
            rs.device.on_uncaptured_error(Arc::new(|e| {
                eprintln!("perf: uncaptured GPU error: {e}");
                lock(&UNCAPTURED).push(e.to_string());
            }));
        }
    }

    fn handle_delta(&mut self, d: &mut egui::TexturesDelta) {
        self.inner.handle_delta(d);
        let Some(rs) = self.state.get().filter(|_| self.submit) else { return };
        let buf = self.buffer.get_or_init(|| {
            rs.device.create_buffer(&eframe::wgpu::BufferDescriptor {
                label: Some("perf submit probe"),
                size: 256,
                usage: eframe::wgpu::BufferUsages::COPY_DST | eframe::wgpu::BufferUsages::VERTEX,
                mapped_at_creation: false,
            })
        });
        let t = Instant::now();
        rs.queue.write_buffer(buf, 0, &[0u8; 256]);
        rs.queue.submit(None);
        lock(&SUBMITS).push(t.elapsed().as_secs_f64() * 1000.0);
    }

    fn render(&mut self, ctx: &egui::Context, output: &egui::FullOutput) -> Result<image::RgbaImage, String> {
        self.inner.render(ctx, output)
    }
}

/// One UI step at the wall clock's time; the UI thread's ms (the frame and its tessellation, as
/// eframe does before drawing).
pub(crate) fn step(h: &mut Harness<'static, EffectcraftApp>, clock: Clock) -> f64 {
    let t0 = clock.now();
    h.input_mut().time = Some(t0);
    h.step();
    let stepped = clock.now() - t0;
    let (shapes, ppp) = (h.output().shapes.clone(), h.output().pixels_per_point);
    let t1 = clock.now();
    let _ = h.ctx.tessellate(shapes, ppp);
    (stepped + clock.now() - t1) * 1000.0
}

/// The key the viewer draws, and whether its content is out of date.
pub(crate) fn shown(app: &EffectcraftApp, comp: ItemId) -> Option<(FrameKey, bool)> {
    let key = app.perf_probe().0?;
    let current = app.frame_series(comp, f64::from(key.scale) / 1000.0);
    Some((key, key.comp != comp.0 || key.content != current.content))
}

/// The scale the pixels of `key` came from: a derived stand-in's key carries
/// the wanted scale (`frames_scale::derived_key`), its pixels the finer source's (`stand_in`:
/// [`effectcraft_ui_egui::frames::Frames::stand_in_of`]), so a derived frame never counts as the
/// sharp frame at the new scale.
pub fn pixels_scale(key: &FrameKey, stand_in: Option<(FrameKey, u32)>) -> u32 {
    stand_in.map_or(key.scale, |(_, from)| from)
}

/// Step until the viewer shows `frame` fresh with nothing rendering (up to `timeout` s).
pub fn settle(h: &mut Harness<'static, EffectcraftApp>, clock: Clock, comp: ItemId, timeout: f64) -> Result<FrameKey, String> {
    let until = clock.now() + timeout;
    let mut quiet = 0;
    loop {
        step(h, clock);
        h.state_mut().dialog = None;
        let s = shown(h.state(), comp);
        let frame = h.state().session.project.comp(comp).map(|c| c.frame_rate.frame_at(h.state().session.time()));
        match s {
            Some((k, false)) if Some(k.frame) == frame && h.state().frames.inflight() == 0 => {
                quiet += 1;
                if quiet >= 5 {
                    return Ok(k);
                }
            }
            _ => quiet = 0,
        }
        if clock.now() > until {
            return Err(format!("the viewer didn't show the first frame within {timeout:.0} s (shows {s:?})"));
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// What happens during a playback, at a fraction of its length.
pub enum Action {
    /// A command without parameters (View ▸ Resolution ▸ …) that changes the render scale to
    /// `target` (‰; `None`: back to the steady part's).
    Scale {
        cmd: &'static str,
        name: &'static str,
        target: Option<u32>,
    },
    Edit(super::workloads::Edit),
}

/// One playback: its trace and the counters read around it.
pub struct Played {
    pub trace: Trace,
    pub extra: BTreeMap<&'static str, Option<f64>>,
    pub notes: Vec<String>,
}

/// Press Play and step at the fake vsync for `seconds`, running `actions` at their fractions of
/// it; then Stop.
pub fn play(
    h: &mut Harness<'static, EffectcraftApp>,
    clock: Clock,
    log: &Arc<Mutex<DeviceLog>>,
    comp: ItemId,
    seconds: f64,
    actions: Vec<(f64, Action)>,
) -> Result<Played, String> {
    let start = settle(h, clock, comp, 180.0)?;
    play_from(h, clock, log, comp, seconds, actions, start)
}

/// [`play`] pressed right after a seek: settle at the start, move the time to `to`
/// (s), step [`COLD_PAUSE`] at the vsync (a user's click, then Space) and press Play while that
/// frame and its sound are still cold. The trace's `start_frame` is the settled frame (still on
/// screen at Play), its `first` the frame at `to`.
pub fn play_cold(
    h: &mut Harness<'static, EffectcraftApp>,
    clock: Clock,
    log: &Arc<Mutex<DeviceLog>>,
    comp: ItemId,
    seconds: f64,
    actions: Vec<(f64, Action)>,
    to: f64,
) -> Result<Played, String> {
    let start = settle(h, clock, comp, 180.0)?;
    h.state_mut().session.execute("time.set", serde_json::json!({"time": to})).map_err(|e| format!("time.set: {e}"))?;
    let until = clock.now() + COLD_PAUSE;
    while clock.now() < until {
        let due = clock.now() + vsync();
        step(h, clock);
        clock.wait_until(due);
    }
    play_from(h, clock, log, comp, seconds, actions, start)
}

/// The time between the seek and Play in [`play_cold`] (s).
pub const COLD_PAUSE: f64 = 0.2;

/// [`play`] from `start` (the key on screen), without settling first (frames may
/// still be rendering in the background).
pub fn play_from(
    h: &mut Harness<'static, EffectcraftApp>,
    clock: Clock,
    log: &Arc<Mutex<DeviceLog>>,
    comp: ItemId,
    seconds: f64,
    mut actions: Vec<(f64, Action)>,
    start: FrameKey,
) -> Result<Played, String> {
    let fps = h.state().session.project.comp(comp).map(|c| c.frame_rate).ok_or("the workload's comp is gone")?;
    let vs = vsync();
    let footage = h.state().session.footage.clone();
    let decode0 = footage.decode_counters();
    let gpu0 = h.state().perf_probe().1;
    let demoted0 = h.state().frames.readbacks_by_cause();
    let _ = take_submits();
    let _ = effectcraft_gpu::upload_probe::take();
    effectcraft_ui_egui::frames::frames_renders::start();
    actions.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut actions = actions.into_iter().peekable();
    let mut notes = vec![];
    let play_at = clock.now();
    h.state_mut().play(play_at);
    let first = h.state().playback.plan.map_or(start.frame, |p| p.first);
    let end_at = play_at + seconds;
    // The frame the app aims at: the sound expected when its picture is on screen.
    // Or, without sound, the preview's own wall clock's frame at `t`.
    let want = |app: &EffectcraftApp, t: f64| preview_clock(app, t).filter(|_| app.playback.playing);
    // The edit's cached frames: those of the shown series before it.
    let mut kept = KeptAfterEdit::default();
    let mut vsyncs = vec![];
    let mut events = vec![];
    let mut spans = BTreeMap::new();
    let mut k: u64 = 0;
    // An edit's new content not shown yet: the run goes on (up to `EDIT_GRACE`) until it is.
    let mut edit_pending = false;
    loop {
        let due = play_at + k as f64 * vs;
        if due > end_at && (!edit_pending || due > end_at + EDIT_GRACE) {
            if edit_pending {
                notes.push(format!("the edit's new content didn't show within {EDIT_GRACE:.0} s after the run's end"));
            }
            break;
        }
        clock.wait_until(due);
        while let Some((f, _)) = actions.peek() {
            if play_at + f * seconds > clock.now() {
                break;
            }
            let Some((_, a)) = actions.next() else { break };
            let at = clock.now();
            match a {
                Action::Scale { cmd, name, target } => {
                    h.state_mut().session.execute(cmd, serde_json::json!({})).map_err(|e| format!("{cmd}: {e}"))?;
                    events.push(Event { at, kind: EventKind::Scale, name, target });
                }
                Action::Edit(edit) => {
                    // `kept_after_edit_pct`: the shown series' cached frames right
                    // before the edit and after the step that follows it ([`KeptAfterEdit`]).
                    let scale = h.state().perf_probe().0.map(|k| f64::from(k.scale) / 1000.0);
                    kept.edited(scale.map(|s| (s, cached_frames(h.state(), comp, s))));
                    edit(&mut h.state_mut().session)?;
                    events.push(Event { at, kind: EventKind::Edit, name: "edit", target: None });
                    edit_pending = true;
                }
            }
        }
        let start_t = clock.now();
        let w0 = want(h.state(), start_t);
        let ui_ms = step(h, clock);
        let end = clock.now();
        let app = h.state();
        let w1 = want(app, end);
        let present = play_at + ((end - play_at) / vs).ceil().max(k as f64 + 1.0) * vs;
        kept.stepped(|s| cached_frames(app, comp, s));
        // The scale of the pixels shown ([`pixels_scale`]).
        let shown = shown(app, comp).map(|(key, stale)| Shown { frame: key.frame, scale: pixels_scale(&key, app.frames.stand_in_of(&key)), stale });
        if edit_pending && shown.is_some_and(|s| !s.stale) {
            edit_pending = false;
        }
        if let Some(a) = &app.audio {
            let l = lock(log);
            if let Some(i) = l.feeds.iter().position(|(f, _)| Arc::ptr_eq(f, &a.feed)) {
                spans.insert(i, a.span);
            }
        }
        vsyncs.push(Vsync { start: start_t, end, present, ui_ms, shown, want: w0.zip(w1) });
        if !app.playback.playing {
            notes.push(format!("playback stopped by itself after {:.2} s", end - play_at));
            break;
        }
        k = ((present - play_at) / vs).round() as u64;
    }
    let mut extra = BTreeMap::new();
    let app = h.state();
    extra.insert("frame_render_ms", Some(app.frames.avg_ms()));
    // Adaptive's scale changes up to the steady part's end.
    let steady_until = events.first().map_or(end_at + vs, |e: &Event| e.at);
    let adaptive = app.playback.adaptive.as_ref().and_then(|a| super::metrics::adaptive_counts(a.changes(), steady_until));
    extra.insert("adaptive_scale", adaptive.map(|a| f64::from(a.0)));
    extra.insert("adaptive_steps", adaptive.map(|a| a.1 as f64));
    extra.insert("adaptive_flaps", adaptive.map(|a| a.2 as f64));
    // How long Adaptive's scale took to settle after Resolution Full.
    let full = events.iter().position(|e| e.name == "res_full");
    let settle_ms = full.zip(app.playback.adaptive.as_ref()).and_then(|(i, a)| {
        let until = events.get(i + 1).map_or(end_at, |n| n.at);
        events.get(i).map(|e| super::metrics::adaptive_settle_ms(a.changes(), e.at, until))
    });
    extra.insert("adaptive_settle_ms", settle_ms);
    if events.iter().any(|e| e.kind == EventKind::Edit) {
        extra.insert("kept_after_edit_pct", kept.pct());
    }

    if let (Some(a), Some(b)) = (decode0, footage.decode_counters()) {
        let d = b.since(&a);
        extra.insert("decoded_frames", Some(d.decoded as f64));
        extra.insert("decode_s", Some(d.seconds));
        extra.insert("nvdec_frames", Some(d.hardware as f64));
        extra.insert("files_opened", Some(d.opened as f64));
        extra.insert("ahead_hits", Some(d.ahead_hits as f64));
        let (renders, again) = effectcraft_ui_egui::frames::frames_renders::take();
        extra.insert("renders", Some(renders as f64));
        extra.insert("rerenders", Some(again as f64));
        extra.insert("decode_ms_per_frame", (d.decoded > 0).then(|| d.seconds * 1000.0 / d.decoded as f64));
    }
    if let (Some(a), Some(b)) = (gpu0, app.perf_probe().1) {
        extra.insert("gpu_readbacks", Some(b.readbacks.saturating_sub(a.readbacks) as f64));
        extra.insert("gpu_uploads", Some(b.uploads.saturating_sub(a.uploads) as f64));
        // Of those, frames past the GPU frame budget read back into CPU frames.
        let demoted = app.frames.readbacks_by_cause();
        extra.insert("gpu_readbacks_demoted", Some(demoted.0.saturating_sub(demoted0.0) as f64));
    }
    // The frame threads' layer uploads (`write_texture`).
    let (uploads, upload_max, _) = effectcraft_gpu::upload_probe::take();
    if uploads > 0 {
        extra.insert("gpu_upload_write_max_ms", Some(upload_max));
    }
    // The per-step submits (`EFFECTCRAFT_PERF_SUBMIT=1`).
    let submits = take_submits();
    if !submits.is_empty() {
        extra.insert("ui_submit_max_ms", Some(submits.iter().copied().fold(0.0, f64::max)));
        extra.insert("ui_submit_slow", Some(submits.iter().filter(|ms| **ms > vs * 1000.0).count() as f64));
    }
    h.state_mut().stop();
    // Let the device threads finish their last pull.
    std::thread::sleep(Duration::from_millis(30));
    let l = lock(log);
    let (mix_ns, mixed) = l.feeds.iter().map(|(f, _)| f.mix_stats()).fold((0u64, 0u64), |(a, b), (x, y)| (a + x, b + y));
    extra.insert("feeder_rtf", (mixed > 0).then(|| (mix_ns as f64 / 1e9) / (mixed as f64 / f64::from(RATE))));
    extra.insert("device_late_max_ms", Some(l.late_max * 1000.0));
    extra.insert("device_missed_periods", Some(l.missed as f64));
    let feeds = l.feeds.iter().enumerate().map(|(i, (_, started))| Feed { started: *started, span: spans.get(&i).copied() }).collect();
    let trace = Trace {
        play_at,
        vsync: vs,
        fps,
        rate: RATE,
        device_delay: f64::from(PERIOD) / f64::from(RATE),
        steady_until: events.first().map_or(end_at + vs, |e: &Event| e.at),
        run_until: end_at,
        start_frame: start.frame,
        first,
        pulls: l.pulls.clone(),
        feeds,
        vsyncs,
        events,
    };
    Ok(Played { trace, extra, notes })
}

/// What Cache Frames When Idle did on the work area: seconds from the start of
/// the idle wait until every frame of it could play (cached at the viewer's scale, or a stand-in
/// at another scale: a proxy) and until every frame was cached at the viewer's scale (`None`:
/// not within the timeout).
#[derive(Clone, Debug, Default)]
pub struct Prefill {
    pub playable_s: Option<f64>,
    pub sharp_s: Option<f64>,
    /// What the cache held when the wait timed out.
    pub note: Option<String>,
}

/// Whether every frame `wa..=wb` of `comp` at `scale` is playable (`.0`) and
/// cached exactly (`.1`).
pub fn range_state(app: &EffectcraftApp, comp: ItemId, scale: f64, (wa, wb): (i64, i64)) -> (bool, bool) {
    let series = app.frame_series(comp, scale);
    let (mut playable, mut sharp) = (true, true);
    for f in wa..=wb {
        let k = FrameKey { frame: f, ..series };
        if !app.frames.is_cached(&k) {
            sharp = false;
            if !app.frames.playable(&k) {
                playable = false;
                break;
            }
        }
    }
    (playable, sharp)
}

/// With the viewer settled and Cache Frames When Idle on, step at the fake vsync
/// with no input until the work area `range` (frames) plays everywhere (`until_sharp == false`)
/// or is cached at the viewer's scale `scale` everywhere, up to `timeout` s.
pub fn prefill(
    h: &mut Harness<'static, EffectcraftApp>,
    clock: Clock,
    comp: ItemId,
    scale: f64,
    range: (i64, i64),
    timeout: f64,
    until_sharp: bool,
) -> Prefill {
    let t0 = clock.now();
    let mut out = Prefill::default();
    let mut k: u64 = 0;
    loop {
        clock.wait_until(t0 + k as f64 * vsync());
        step(h, clock);
        h.state_mut().dialog = None;
        k += 1;
        let now = clock.now();
        let (playable, sharp) = range_state(h.state(), comp, scale, range);
        if playable && out.playable_s.is_none() {
            out.playable_s = Some(now - t0);
        }
        if sharp && out.sharp_s.is_none() {
            out.sharp_s = Some(now - t0);
        }
        if (playable && !until_sharp) || sharp || now - t0 > timeout {
            if !sharp && now - t0 > timeout {
                let app = h.state();
                let series = app.frame_series(comp, scale);
                let n = range.1 - range.0 + 1;
                let exact = app.frames.cached_frames(&series).iter().filter(|f| (range.0..=range.1).contains(*f)).count();
                let playable = (range.0..=range.1).filter(|f| app.frames.playable(&FrameKey { frame: *f, ..series })).count();
                out.note = Some(format!(
                    "timed out: {exact} of {n} frames cached at the viewer's scale, {playable} playable; {} in flight, {} wanted ahead; budget {} MB; Cache Frames When Idle {}",
                    app.frames.inflight(),
                    app.frames.pending_ahead(),
                    app.frames.budget() >> 20,
                    app.ui.cache_when_idle
                ));
            }
            return out;
        }
    }
}

/// Stop, turn Cache Frames When Idle off and step until no frame renders (up to
/// `timeout` s): a run's leftover frames (a look-ahead's, an idle pass's) would otherwise keep
/// the CPU or GPU busy during the next run.
pub fn drain(h: &mut Harness<'static, EffectcraftApp>, clock: Clock, timeout: f64) {
    h.state_mut().stop();
    h.state_mut().session.prefs.previews.cache_frames_when_idle = false;
    h.state_mut().ui.cache_when_idle = false;
    let until = clock.now() + timeout;
    while h.state().frames.inflight() > 0 && clock.now() < until {
        step(h, clock);
        h.state_mut().dialog = None;
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// The cached frames of `comp`'s viewer series at `scale` (for the current content).
fn cached_frames(app: &EffectcraftApp, comp: ItemId, scale: f64) -> usize {
    app.frames.cached_frames(&app.frame_series(comp, scale)).len()
}

/// `kept_after_edit_pct`'s two counts: the shown series' cached frames right before
/// an edit (at the scale on screen) and after the UI step that follows it.
/// the second count is taken after that step, never between the edit and it: counting reads the
/// series' key for the new content (`frame_series` → `Frames::content_of`), whose first reading
/// for a revision is the edit's identity work (about 1 s on `captions-2h`), and taking it first
/// moved that work out of the step, so `edit_ui_ms` read 110 ms for a 1.1 s UI frame.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct KeptAfterEdit {
    /// The scale and count before the edit, until the step after it.
    before: Option<(f64, usize)>,
    /// (before, after).
    counts: Option<(usize, usize)>,
}

impl KeptAfterEdit {
    /// An edit is about to be made; `before` is (the scale on screen, its series' cached frames),
    /// `None` with nothing on screen.
    pub fn edited(&mut self, before: Option<(f64, usize)>) {
        self.before = before;
    }

    /// A UI step ended: after the first step since [`Self::edited`], `count` (the series' cached
    /// frames at a scale, for the current content) gives the second count; otherwise it isn't called.
    pub fn stepped(&mut self, count: impl FnOnce(f64) -> usize) {
        if let Some((scale, n)) = self.before.take() {
            self.counts = Some((n, count(scale)));
        }
    }

    /// The after count in % of the before count (`None`: no counts, or nothing cached before).
    pub fn pct(&self) -> Option<f64> {
        self.counts.and_then(|(before, after)| (before > 0).then(|| after as f64 * 100.0 / before as f64))
    }
}

/// What one step of a paused viewer showed: the frame of the current time with the
/// current content (`right`), at scale `scale` (‰: the paused viewer's stand-in is the frame at
/// another scale, its own key) from pixels at `pixels` (‰, [`pixels_scale`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PausedShown {
    pub right: bool,
    pub scale: u32,
    pub pixels: u32,
}

/// A paused render-scale change, from the scale `old` on screen before it: the time
/// (ms after `at`) to any frame of the right time and content (at any scale: the paused stand-in,
/// the frame at the old scale, counts) and to the sharp one (another scale, its own pixels), and
/// whether another scale showed at all.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PausedChange {
    pub any_ms: Option<f64>,
    pub sharp_ms: Option<f64>,
    pub scale_changed: bool,
}

/// [`PausedChange`] from the steps after the change at `at`: (present time, what
/// it showed).
pub fn paused_change(at: f64, old: u32, steps: &[(f64, Option<PausedShown>)]) -> PausedChange {
    let first = |ok: &dyn Fn(&PausedShown) -> bool| steps.iter().find(|(_, s)| s.as_ref().is_some_and(ok)).map(|(t, _)| (t - at) * 1000.0);
    PausedChange {
        any_ms: first(&|s| s.right),
        sharp_ms: first(&|s| s.right && s.scale != old && s.pixels == s.scale),
        scale_changed: steps.iter().any(|(_, s)| s.is_some_and(|s| s.scale != old)),
    }
}

/// The paused changes [`paused`] makes: (name, the command before it, settled
/// first, the change's commands, at once). Zoom In twice: one step from the fit zoom (about 30 %
/// for 1080p in the harness's window) lands on 33 %, which keeps Auto's scale (Third).
const PAUSED: &[(&str, Option<&str>, &[&str])] = &[("res_full", None, &["view.res.full"]), ("zoom", Some("view.res.auto"), &["view.zoomIn", "view.zoomIn"])];

/// With the preview stopped and the viewer settled: View ▸ Resolution ▸ Full, then
/// (back at Auto, settled) View ▸ Zoom In twice; each timed as [`PausedChange`] (up to `timeout` s):
/// `paused_any_after_<name>_ms` and `paused_sharp_after_<name>_ms`.
pub fn paused(h: &mut Harness<'static, EffectcraftApp>, clock: Clock, comp: ItemId, timeout: f64) -> (BTreeMap<&'static str, Option<f64>>, Vec<String>) {
    drain(h, clock, timeout);
    let mut m = BTreeMap::new();
    let mut notes = vec![];
    for (name, before, cmds) in PAUSED {
        let (any, sharp) = match *name {
            "res_full" => ("paused_any_after_res_full_ms", "paused_sharp_after_res_full_ms"),
            _ => ("paused_any_after_zoom_ms", "paused_sharp_after_zoom_ms"),
        };
        match paused_one(h, clock, comp, *before, cmds, timeout) {
            Ok((r, old)) => {
                m.insert(any, r.any_ms);
                m.insert(sharp, r.sharp_ms);
                if !r.scale_changed {
                    notes.push(format!("paused {name}: the render scale stayed at {old} ‰"));
                }
            }
            Err(e) => {
                m.insert(any, None);
                m.insert(sharp, None);
                notes.push(format!("paused {name}: {e}"));
            }
        }
    }
    (m, notes)
}

/// One paused change of [`paused`], and the scale (‰) on screen before it.
fn paused_one(
    h: &mut Harness<'static, EffectcraftApp>,
    clock: Clock,
    comp: ItemId,
    before: Option<&str>,
    cmds: &[&str],
    timeout: f64,
) -> Result<(PausedChange, u32), String> {
    if let Some(b) = before {
        h.state_mut().session.execute(b, serde_json::json!({})).map_err(|e| format!("{b}: {e}"))?;
    }
    settle(h, clock, comp, timeout)?;
    let old = h.state().perf_probe().0.map(|k| k.scale).ok_or("nothing on screen")?;
    let at = clock.now();
    for cmd in cmds {
        h.state_mut().session.execute(cmd, serde_json::json!({})).map_err(|e| format!("{cmd}: {e}"))?;
    }
    let vs = vsync();
    let mut steps = vec![];
    let mut k: u64 = 0;
    loop {
        clock.wait_until(at + k as f64 * vs);
        step(h, clock);
        h.state_mut().dialog = None;
        let end = clock.now();
        let present = at + ((end - at) / vs).ceil().max(k as f64 + 1.0) * vs;
        let app = h.state();
        let frame = app.session.project.comp(comp).map(|c| c.frame_rate.frame_at(app.session.time()));
        let s = shown(app, comp).map(|(key, stale)| PausedShown {
            right: Some(key.frame) == frame && !stale,
            scale: key.scale,
            pixels: pixels_scale(&key, app.frames.stand_in_of(&key)),
        });
        steps.push((present, s));
        let r = paused_change(at, old, &steps);
        // Done: sharp, out of time, or nothing at another scale a second on with nothing rendering.
        if r.sharp_ms.is_some() || end - at > timeout || (!r.scale_changed && end - at > 1.0 && app.frames.inflight() == 0) {
            return Ok((r, old));
        }
        k = ((present - at) / vs).round() as u64;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_derived_stand_in_reports_its_pixels_scale() {
        // A Quarter frame derived from Full is not a sharp Quarter frame.
        let quarter = FrameKey { revision: 1, content: 2, comp: 3, frame: 4, scale: 250, view: 0, opts: 5 };
        let derived = effectcraft_ui_egui::frames::frames_scale::derived_key(&quarter);
        assert_eq!(pixels_scale(&derived, Some((quarter, 1000))), 1000);
        assert_eq!(pixels_scale(&quarter, None), 250, "the exact frame");
        let full = FrameKey { scale: 1000, ..quarter };
        assert_eq!(pixels_scale(&full, Some((quarter, 1000))), 1000, "a finer stand-in");
    }

    #[test]
    fn a_late_device_thread_skips_the_periods_it_missed_and_counts_them() {
        let p = 0.01;
        // On time or late by less than a period: no skip (the next pull comes sooner).
        assert_eq!(catch_up(5, 0.0, 0.05, p), (5, 0));
        assert_eq!(catch_up(5, 0.0, 0.0599, p), (5, 0));
        // 2.5 periods late: periods 5 and 6 played as silence, period 7 is pulled now.
        assert_eq!(catch_up(5, 0.0, 0.075, p), (7, 2));
        // Exactly one period late: one missed.
        assert_eq!(catch_up(5, 1.0, 1.06, p), (6, 1));
    }

    // The ignored real-time loop test (audio-dyn's dynamics looping a 2 s range
    // ten times) is replaced by the measured `loop-fx` workload (`perf --only loop-fx`): the same
    // chains looping under frame load, with per-pass frame counts.

    /// A paused change: any frame of the right time and content counts for "any"
    /// (the stand-in at the old scale), only another scale's own pixels for "sharp"; nothing, a
    /// stale or a wrong frame is neither.
    #[test]
    fn a_paused_change_times_the_stand_in_and_the_sharp_frame() {
        let vs = 1.0 / 60.0;
        let at = 10.0;
        let shown = |right, scale, pixels| Some(PausedShown { right, scale, pixels });
        let steps = [
            (at + vs, None),
            (at + 2.0 * vs, shown(false, 1000, 1000)),
            (at + 3.0 * vs, shown(true, 250, 250)),
            (at + 4.0 * vs, shown(true, 1000, 250)),
            (at + 9.0 * vs, shown(true, 1000, 1000)),
        ];
        let r = paused_change(at, 250, &steps);
        assert!((r.any_ms.unwrap_or(0.0) - 3.0 * vs * 1000.0).abs() < 1e-6, "{r:?}");
        assert!((r.sharp_ms.unwrap_or(0.0) - 9.0 * vs * 1000.0).abs() < 1e-6, "{r:?}");
        assert!(r.scale_changed);
        // A zoom that keeps the scale: the frame stays, nothing sharp at another scale.
        let r = paused_change(at, 500, &[(at + vs, shown(true, 500, 500))]);
        assert_eq!((r.sharp_ms, r.scale_changed), (None, false));
        assert!(r.any_ms.is_some());
    }

    #[test]
    fn the_fake_display_rate_sets_the_vsync() {
        assert!((vsync() - VSYNC).abs() < 1e-12, "60 Hz by default");
        assert!((f64::from_bits(0x404E_0000_0000_0000) - 60.0).abs() < 1e-12);
    }

    /// The after-edit count is taken after the step that follows the edit,
    /// once: counting between the edit and the step moved the edit's identity work out of the
    /// step (`captions-2h` `edit_ui_ms` 1125 → 111 ms in the A/B).
    #[test]
    fn the_after_edit_count_waits_for_the_step_after_the_edit() {
        let mut k = KeptAfterEdit::default();
        k.stepped(|_| panic!("no edit yet: nothing to count"));
        assert_eq!(k.pct(), None);
        k.edited(Some((0.5, 40)));
        assert_eq!(k.pct(), None, "nothing counted between the edit and its step");
        let mut asked = vec![];
        k.stepped(|s| {
            asked.push(s);
            30
        });
        assert_eq!(asked, vec![0.5], "counted once, at the scale on screen before the edit");
        assert_eq!(k.pct(), Some(75.0));
        k.stepped(|_| panic!("counted once"));
        assert_eq!(k.pct(), Some(75.0));
        let mut none = KeptAfterEdit::default();
        none.edited(Some((1.0, 0)));
        none.stepped(|_| 0);
        assert_eq!(none.pct(), None, "nothing cached before: no percentage");
        none.edited(None);
        none.stepped(|_| panic!("nothing on screen: nothing to count"));
    }
}

//! playhead-first pre-rendering. A scripted scrub from the end of a clip to near
//! its start, then Play, over footage whose frames each go through one slow "GPU" (a mock AI
//! processor standing in for the ML worker's upscaler): the frames right in front of the
//! playhead render first, not the frames the scrub left behind.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use effectcraft_engine::Session;
use effectcraft_engine::project::{Footage, FootageKind, FrameProcess, ItemId, ItemKind};
use effectcraft_engine::render::ai::{self, FrameProcessor};
use effectcraft_engine::render::{FootageSource, Image};
use effectcraft_engine::time::Tick;
use effectcraft_ui_egui::EffectcraftApp;
use egui_kittest::Harness;
use serde_json::json;

const W: u32 = 64;
const H: u32 = 36;
/// How long the "GPU" takes per frame.
const GPU_MS: u64 = 30;

/// Footage frame `k` is a flat grey of `k / 1000`, so the processor can tell which frame it got.
struct Numbered;

impl FootageSource for Numbered {
    fn frame(&self, _: ItemId, f: &Footage, t: Tick) -> Option<Arc<Image>> {
        let k = f.frame_rate.frame_at(t).max(0) as f32;
        Some(Arc::new(Image::filled(f.width, f.height, [k / 1000.0, 0.0, 0.0, 1.0])))
    }
}

/// The frame scheduler's `effectcraft::prefetch` debug log and the GPU's own
/// events, in one timeline (thread, ms since the first event, what happened): which frames a
/// busy machine held up on their own thread ([`Trace::held_up`]), and printed when an order
/// check fails.
struct Trace(Mutex<Vec<(std::thread::ThreadId, f64, String)>>);

static TRACE: Trace = Trace(Mutex::new(Vec::new()));
static T0: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
/// How many events the trace held when the scrub's last step ran: only jobs
/// started after it can be excused as held up ([`Trace::held_up`]).
static SCRUB_END: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

impl Trace {
    fn events(&self) -> std::sync::MutexGuard<'_, Vec<(std::thread::ThreadId, f64, String)>> {
        self.0.lock().unwrap_or_else(|p| p.into_inner())
    }
    fn note(&self, s: String) {
        let ms = T0.get_or_init(std::time::Instant::now).elapsed().as_secs_f64() * 1000.0;
        self.events().push((std::thread::current().id(), ms, s));
    }
    /// Start a fresh trace (installs the logger once per process).
    fn start(&'static self) {
        if log::set_logger(self).is_ok() {
            log::set_max_level(log::LevelFilter::Debug);
        }
        self.events().clear();
        SCRUB_END.store(0, std::sync::atomic::Ordering::SeqCst);
    }
    /// The scrub's last step has run: from here on count the jobs that start.
    fn scrub_ended(&self) {
        SCRUB_END.store(self.events().len(), std::sync::atomic::Ordering::SeqCst);
    }
    fn dump(&self) -> String {
        self.events().iter().map(|(t, ms, s)| format!("{ms:8.1} {t:?} {s}")).collect::<Vec<_>>().join("\n")
    }

    /// Frames whose job fell behind on its own thread: the scheduler started it before the jobs
    /// of two (or more) frames further ahead, and those then got the GPU while this job still
    /// hadn't asked for it (it asked later, on the thread that started it; one such frame is the
    /// neighbour swap the order check allows anyway). The frame queue and the GPU's queue both
    /// kept the play order; the thread wasn't run in between (a busy machine: 76 to 124 ms from
    /// a job's start to its footage read, with three other test binaries running). Only jobs
    /// that started after the scrub's last step count (a job held up during the scrub
    /// would otherwise excuse that frame's later render too).
    fn held_up(&self) -> Vec<i64> {
        let ev = self.events();
        let from = SCRUB_END.load(std::sync::atomic::Ordering::SeqCst);
        let num = |s: &str, p: &str| s.strip_prefix(p).and_then(|r| r.split(' ').next()).and_then(|n| n.parse::<i64>().ok());
        let started = |s: &str| num(s, "frame ").filter(|_| s.contains(" started ("));
        // Each job that reached this test's GPU: its frame, when it started, when it asked.
        let jobs: Vec<(i64, usize, usize)> = ev
            .iter()
            .enumerate()
            .filter_map(|(i, (th, _, s))| {
                let f = started(s).filter(|_| i >= from)?;
                let j = ev.get(i + 1..)?.iter().position(|(t, _, s)| t == th && (started(s).is_some() || num(s, "gpu wait ").is_some()))? + i + 1;
                (num(&ev[j].2, "gpu wait ") == Some(f)).then_some((f, i, j))
            })
            .collect();
        let grants: Vec<(i64, usize)> = ev.iter().enumerate().filter_map(|(i, (_, _, s))| Some((num(s, "gpu granted ")?, i))).collect();
        let start_of = |g: i64, at: usize| jobs.iter().filter(|(f, s, _)| *f == g && *s < at).map(|(_, s, _)| *s).max();
        let mut late: Vec<i64> = jobs
            .iter()
            .filter(|(f, s, asked)| {
                grants.iter().filter(|&&(g, at)| g > *f && *s < at && at < *asked && start_of(g, at).is_some_and(|sg| *s < sg)).count() >= 2
            })
            .map(|(f, ..)| *f)
            .collect();
        late.dedup();
        late
    }
}

impl log::Log for Trace {
    fn enabled(&self, m: &log::Metadata<'_>) -> bool {
        m.target() == "effectcraft::prefetch"
    }
    fn log(&self, r: &log::Record<'_>) {
        if self.enabled(r.metadata()) {
            self.note(format!("{}", r.args()));
        }
    }
    fn flush(&self) {}
}

/// One slow GPU, logging the footage frame (and the frame job's ticket) of every job it runs. It
/// hands its one slot out the way the ML worker's upscaler does ([`ai::Gate`]: by the frame jobs'
/// ranks), and a frame job cancelled while it waits gets nothing (the frame falls back and isn't
/// cached). A frame job cancelled while it runs stops, as the worker's request does (the host
/// calls it off at the worker's next progress message): the slot is free for the next frame.
struct SlowGpu {
    gate: ai::Gate,
    log: Mutex<Vec<(i64, Option<Arc<ai::Ticket>>)>>,
    cancelled: Mutex<Vec<i64>>,
}

impl Default for SlowGpu {
    fn default() -> Self {
        SlowGpu { gate: ai::Gate::new(1), log: Mutex::default(), cancelled: Mutex::default() }
    }
}

impl SlowGpu {
    fn run(&self, frame: i64) -> bool {
        TRACE.note(format!("gpu wait {frame} (rank {})", ai::ticket().map_or(u64::MAX, |t| t.rank())));
        let Ok(_pass) = self.gate.acquire(Duration::from_secs(60)) else {
            TRACE.note(format!("gpu refused {frame}"));
            self.cancelled.lock().unwrap().push(frame);
            return false;
        };
        TRACE.note(format!("gpu granted {frame}"));
        let t0 = std::time::Instant::now();
        loop {
            if ai::cancelled() {
                TRACE.note(format!("gpu stopped {frame}"));
                self.cancelled.lock().unwrap().push(frame);
                return false;
            }
            if t0.elapsed() >= Duration::from_millis(GPU_MS) {
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        TRACE.note(format!("gpu done {frame}"));
        self.log.lock().unwrap().push((frame, ai::ticket()));
        true
    }

    /// How many jobs the GPU finished.
    fn ran(&self) -> usize {
        self.log.lock().unwrap().len()
    }

    /// The frames of the GPU's finished jobs `range` (in [`SlowGpu::ran`]'s count), less those
    /// that ran again later because their frame job was cancelled right after its GPU job
    /// finished (outside the playhead's window then: the frame wasn't cached and the viewer
    /// asked for it again). A frame job cancelled after its AI frame reached the layer cache
    /// doesn't run on the GPU again (its next render takes it from there): that job counts.
    fn kept(&self, range: std::ops::Range<usize>) -> Vec<i64> {
        let log = self.log.lock().unwrap();
        let again = |i: usize| log.get(i + 1..).is_some_and(|l| l.iter().any(|(f, _)| *f == log[i].0));
        range.filter(|i| !(log[*i].1.as_ref().is_some_and(|t| t.cancelled()) && again(*i))).map(|i| log[i].0).collect()
    }
}

struct Mock(Arc<SlowGpu>);

impl FrameProcessor for Mock {
    fn fingerprint(&self) -> u64 {
        0x5107
    }
    fn process(&self, _: u64, _: &[FrameProcess], img: &Image) -> Option<Image> {
        let frame = (img.data.first().map_or(0.0, |p| p[0]) * 1000.0).round() as i64;
        // Viewer frame jobs only: the Project panel's thumbnail of the clip renders too, at its
        // own time.
        if ai::ticket().is_none() {
            return Some(img.clone());
        }
        self.0.run(frame).then(|| img.clone())
    }
}

fn cached(h: &Harness<'_, EffectcraftApp>, comp: ItemId, frame: i64) -> bool {
    let app = h.state();
    app.frames.is_cached(&effectcraft_ui_egui::frames::FrameKey { frame, ..app.shown_series(comp) })
}

/// One test at a time: the processor is process-wide.
static TURN: crate::common::Turn = crate::common::Turn;

/// A 4 s, 24 fps comp of the numbered clip through the slow GPU, its last frame on screen,
/// then a scrub from the end to frame 20 in 20 quick steps (faster than a frame renders).
/// Returns the harness, the comp and how many GPU jobs had run when the scrub ended.
fn scrubbed(gpu: &Arc<SlowGpu>) -> (Harness<'static, EffectcraftApp>, ItemId, usize) {
    TRACE.start();
    ai::set_processor(Some(Arc::new(Mock(gpu.clone()))));
    let mut s = Session::default();
    let comp = ItemId(s.execute("comp.new", json!({"name": "Scene", "width": W, "height": H, "duration": 4, "fps": 24})).unwrap()["comp"].as_u64().unwrap());
    let clip = Footage {
        kind: FootageKind::Video,
        width: W,
        height: H,
        has_video: true,
        frame_rate: effectcraft_engine::time::FrameRate::FPS_24,
        duration: Tick::from_seconds_f64(4.0),
        ai: vec![FrameProcess::Restore { method: "mock".into(), params: Default::default() }],
        ..Default::default()
    };
    let item = Arc::make_mut(&mut s.project).add_item("clip.mov", Default::default(), None, ItemKind::Footage(clip));
    s.execute("layer.addItem", json!({"item": item.0})).unwrap();
    s.footage = Arc::new(Numbered);
    // A 60 Hz display, as the app runs: the preview's clock moves under a frame per UI frame.
    // With the harness's default 1/4 s steps it moved six frames a step, past frames still
    // rendering, onto a frame the scrub had cached: those then counted as behind the playhead.
    let mut h = Harness::builder().with_size(egui::vec2(1400.0, 900.0)).with_step_dt(1.0 / 60.0).build_eframe(|_| EffectcraftApp::new(s));
    let fr = h.state().session.project.comp(comp).unwrap().frame_rate;
    let at = |h: &mut Harness<'_, EffectcraftApp>, f: i64| h.state_mut().session.set_time(fr.tick_of(f));
    at(&mut h, 95);
    for _ in 0..300 {
        h.step();
        if cached(&h, comp, 95) && h.state().frames.inflight() == 0 {
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    let (before, off) = (gpu.ran(), gpu.cancelled.lock().unwrap().len());
    for k in 1..=20 {
        at(&mut h, 95 - k * 75 / 20);
        h.step();
        std::thread::sleep(Duration::from_millis(8));
    }
    TRACE.scrub_ended();
    let start = gpu.ran();
    let ran: Vec<i64> = gpu.log.lock().unwrap()[before..start].iter().map(|(f, _)| *f).collect();
    eprintln!(
        "scrub: {} frames went through the GPU during it ({ran:?}, kept {:?}); {} called off; {} frame jobs in flight at its end",
        start - before,
        gpu.kept(before..start),
        gpu.cancelled.lock().unwrap().len() - off,
        h.state().frames.inflight()
    );
    (h, comp, start)
}

/// Run the app until `n` more GPU jobs of kept frame jobs ran after `start`; their order.
fn run_until(h: &mut Harness<'static, EffectcraftApp>, gpu: &SlowGpu, start: usize, n: usize) -> Vec<i64> {
    let mut idle = 0;
    for _ in 0..3000 {
        h.step();
        if gpu.kept(start..gpu.ran()).len() >= n {
            break;
        }
        // Nothing more to render (the paused look-ahead is done).
        idle = if h.state().frames.inflight() == 0 { idle + 1 } else { 0 };
        if idle > 40 {
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    gpu.kept(start..gpu.ran())
}

/// The playhead's frame goes first (after at most the one job the GPU was already running when
/// the scrub ended), then the `ahead` frames in front of it that aren't rendered yet, in play
/// order (two background frames render at once, so neighbours may swap: each lands at most one
/// place off). A scrub's leftover frame cancelled while it runs stops ([`SlowGpu::run`]), and
/// one cancelled right after it ran renders again when the look-ahead wants it: neither counts
/// ([`SlowGpu::kept`]). A frame in front whose render was called off may come late: it is asked
/// for again only once that render returned (a busy machine can hold it up for a second). So may
/// a frame whose job started in play order but whose thread then fell behind
/// ([`Trace::held_up`]).
fn assert_playhead_first(gpu: &SlowGpu, start: usize, ahead: usize) {
    let checked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| check_playhead_first(gpu, start, ahead)));
    if let Err(e) = checked {
        eprintln!("the scheduler's trace:\n{}", TRACE.dump());
        std::panic::resume_unwind(e);
    }
}

fn check_playhead_first(gpu: &SlowGpu, start: usize, ahead: usize) {
    let (scrub, after) = (gpu.kept(0..start), gpu.kept(start..gpu.ran()));
    let mut excused = gpu.cancelled.lock().unwrap().clone();
    let held_up = TRACE.held_up();
    if !held_up.is_empty() {
        eprintln!("held up on their own thread (may land late): {held_up:?}");
    }
    excused.extend(held_up);
    // Its place among the GPU's jobs after the scrub (it may have gone through before the
    // scrub's last step ran), and the jobs after it.
    let (first, rest) = if scrub.contains(&20) {
        (0, 0)
    } else {
        let at = after.iter().position(|f| *f == 20).unwrap_or(usize::MAX);
        (at, at.saturating_add(1))
    };
    assert!(first <= 1, "the playhead's frame waited behind {first} others: {after:?}");
    let done: Vec<i64> = scrub.iter().chain(after.iter().take(first)).copied().collect();
    let want: Vec<i64> = (21..96).filter(|f| !done.contains(f) && !excused.contains(f)).take(ahead).collect();
    // Those called-off or held-up frames among them may land anywhere; the ones further ahead
    // may not.
    let late = |f: &i64| excused.contains(f) && want.last().is_some_and(|l| f < l);
    let next: Vec<i64> = after.iter().skip(rest).filter(|f| !late(f)).take(ahead).copied().collect();
    let mut sorted = next.clone();
    sorted.sort();
    assert_eq!(sorted, want, "the frames in front of the playhead next: {after:?}");
    for (i, f) in next.iter().enumerate() {
        let at = want.iter().position(|w| w == f).unwrap_or(usize::MAX);
        assert!(at.abs_diff(i) <= 1, "frame {f} out of play order: {after:?}");
    }
}

/// Stop, let the frame jobs still under way finish, then remove the processor: the tests share
/// it (process-wide), and a job left over from one test went through the next test's GPU.
fn settle(h: &mut Harness<'static, EffectcraftApp>) {
    h.state_mut().stop();
    let t0 = std::time::Instant::now();
    while h.state().frames.inflight() > 0 && t0.elapsed() < Duration::from_secs(60) {
        h.step();
        std::thread::sleep(Duration::from_millis(5));
    }
    ai::set_processor(None);
}

#[test]
fn a_scrub_then_play_renders_the_frames_in_front_of_the_playhead_first() {
    let _turn = TURN.lock().unwrap_or_else(|p| p.into_inner());
    let gpu = Arc::new(SlowGpu::default());
    let (mut h, _, start) = scrubbed(&gpu);
    // The app's own clock (upstream's `AppClock`), not egui's input time.
    let now = h.state().now();
    h.state_mut().play(now);
    let after = run_until(&mut h, &gpu, start, 24);
    eprintln!("GPU order after the scrub, playing: {after:?}");
    settle(&mut h);
    assert_playhead_first(&gpu, start, 10);
}

/// Paused after the scrub: the viewer's frame, then the few frames the paused look-ahead asks
/// for, come before anything the scrub left behind.
#[test]
fn a_scrub_then_pause_renders_the_frames_in_front_of_the_playhead_first() {
    let _turn = TURN.lock().unwrap_or_else(|p| p.into_inner());
    let gpu = Arc::new(SlowGpu::default());
    let (mut h, _, start) = scrubbed(&gpu);
    let after = run_until(&mut h, &gpu, start, 6);
    eprintln!("GPU order after the scrub, paused: {after:?}");
    settle(&mut h);
    assert_playhead_first(&gpu, start, 2);
}

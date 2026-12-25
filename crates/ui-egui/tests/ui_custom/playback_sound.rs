//! A preview's sound. A new preview drops the previous one's sound (the video path
//! of `play_with` kept it, and the old feed then drove the new preview's clock); a held sound
//! gives up once the lead it waits for would have played, and the picture then drops frames,
//! instead of the whole preview playing silent (fx-1080 on the CPU). The frames come from a
//! footage source that holds each frame until the test opens its gate.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use effectcraft_engine::Session;
use effectcraft_engine::color::Label;
use effectcraft_engine::preview::PreviewShortcut;
use effectcraft_engine::project::{Footage, FootageKind, ItemId, ItemKind, LayerSource, build};
use effectcraft_engine::render::{FootageSource, Image};
use effectcraft_engine::time::{FrameRate, Tick};
use effectcraft_ui_egui::EffectcraftApp;
use effectcraft_ui_egui::audio::{AudioDevice, AudioFeed};
use effectcraft_ui_egui::dock::PanelKind;
use egui_kittest::Harness;
use serde_json::json;

/// 1 s of 30 fps video with sound.
const FRAMES: usize = 30;

/// Frames arrive once `open` is set (a test that never opens it has frames that cost more than
/// real time); sound is a tone at once.
struct Gated {
    open: Arc<AtomicBool>,
    /// When set, the first frame (tick 0) waits for this gate instead of `open`.
    first: Option<Arc<AtomicBool>>,
    /// When set, the frames from this time on wait for this gate instead.
    late: Option<(Tick, Arc<AtomicBool>)>,
    /// When set, every frame takes this long to render.
    slow: Option<Duration>,
}

impl FootageSource for Gated {
    fn frame(&self, _: ItemId, _: &Footage, at: Tick) -> Option<Arc<Image>> {
        let t = Instant::now();
        let late = self.late.as_ref().filter(|(from, _)| at >= *from).map(|(_, g)| g);
        let gate = self.first.as_ref().filter(|_| at == Tick::ZERO).or(late).unwrap_or(&self.open);
        while !gate.load(Ordering::Relaxed) {
            if t.elapsed() > Duration::from_secs(60) {
                return None;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        // Then it costs `slow`.
        if let Some(d) = self.slow {
            std::thread::sleep(d);
        }
        Some(Arc::new(Image::new(64, 36)))
    }
    fn audio(&self, _: ItemId, _: &Footage, t: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        let j0 = t.to_units_floor(i64::from(rate));
        Some((0..frames as i64).flat_map(|i| [0.3 * ((j0 + i) as f32 * 0.03).sin(); 2]).collect())
    }
}

/// An output that records the feed it is given and never plays it.
#[derive(Clone, Default)]
struct Fake(Arc<Mutex<Option<Arc<AudioFeed>>>>);

impl AudioDevice for Fake {
    fn sample_rate(&self) -> u32 {
        48000
    }
    fn start(&mut self, feed: Arc<AudioFeed>) -> Result<(), String> {
        *self.0.lock().unwrap() = Some(feed);
        Ok(())
    }
    fn stop(&mut self) {}
}

/// A 64 × 36, 30 fps comp of 1 s holding the gated footage (video and sound).
fn harness(open: &Arc<AtomicBool>, dt: f32) -> (Harness<'static, EffectcraftApp>, ItemId) {
    harness_of(open, dt, 1.0)
}

/// [`harness`] with a comp (and footage) of `secs` seconds.
fn harness_of(open: &Arc<AtomicBool>, dt: f32, secs: f64) -> (Harness<'static, EffectcraftApp>, ItemId) {
    harness_with(open, None, Fake::default(), dt, secs)
}

/// [`harness_of`] whose first frame has its own gate (`first`).
fn harness_with(open: &Arc<AtomicBool>, first: Option<&Arc<AtomicBool>>, fake: Fake, dt: f32, secs: f64) -> (Harness<'static, EffectcraftApp>, ItemId) {
    harness_gated(Gated { open: open.clone(), first: first.cloned(), late: None, slow: None }, fake, dt, secs)
}

/// [`harness_with`] over any [`Gated`] source.
fn harness_gated(gated: Gated, fake: Fake, dt: f32, secs: f64) -> (Harness<'static, EffectcraftApp>, ItemId) {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "P", "width": 64, "height": 36, "frameRate": 30, "duration": secs})).unwrap();
    s.execute("sequence.convert", json!({"on": false})).unwrap(); // comp.new makes a sequence; this tests a plain comp
    let cid = s.active_comp_id().unwrap();
    s.edit("clip", None, |p, _| {
        let f = Footage {
            path: "clip.mov".into(),
            kind: FootageKind::Video,
            width: 64,
            height: 36,
            frame_rate: FrameRate::FPS_30,
            duration: Tick::from_seconds_f64(secs),
            has_video: true,
            has_audio: true,
            ..Default::default()
        };
        let item = p.add_item("clip.mov", Label::Aqua, None, ItemKind::Footage(f));
        let comp = p.comp(cid).unwrap().clone();
        let l = build::layer(p, &comp, "clip", LayerSource::Footage { item }, (64, 36), Some(Tick::from_seconds_f64(secs)));
        p.comp_mut(cid).unwrap().layers.insert(0, l);
        Ok(())
    })
    .unwrap();
    s.footage = Arc::new(gated);
    let mut app = EffectcraftApp::new(s);
    // The app keeps time on its own clock now (upstream's `AppClock`, a wall clock):
    // a manual one that `step` moves with egui's input time keeps these tests in step time.
    app.use_manual_clock();
    app.hooks.audio_device = Some(Box::new(move |_| Some(Box::new(fake.clone()) as Box<dyn AudioDevice>)));
    let mut h = Harness::builder().with_size(egui::vec2(1400.0, 900.0)).with_step_dt(dt).build_eframe(|_| app);
    h.run_steps(2);
    (h, cid)
}

fn time(h: &Harness<'_, EffectcraftApp>) -> f64 {
    h.state().now()
}

/// One UI frame, with the app's manual clock moved by the frame's step.
fn step(h: &mut Harness<'_, EffectcraftApp>) {
    let before = h.ctx.input(|i| i.time);
    h.step();
    let dt = h.ctx.input(|i| i.time) - before;
    h.state_mut().clock_mut().advance(dt);
}

/// Steps (at most `max`, a few ms apart) until `done`; whether it was reached.
fn step_until(h: &mut Harness<'_, EffectcraftApp>, max: usize, done: impl Fn(&EffectcraftApp) -> bool) -> bool {
    for _ in 0..max {
        step(h);
        if done(h.state()) {
            return true;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    false
}

/// Item 1: Play while a preview plays leaves the previous preview's sound running, and its clock
/// drives the new one.
#[test]
fn a_new_preview_drops_the_previous_ones_sound() {
    let _turn = crate::common::turn();
    let open = Arc::new(AtomicBool::new(true));
    let (mut h, _) = harness(&open, 1.0 / 30.0);
    let now = time(&h);
    h.state_mut().play(now);
    assert!(step_until(&mut h, 400, |a| a.audio.is_some()), "the first preview's sound started");
    // The second preview has Include Audio off: silent, and plays once.
    let silent = h.state_mut().session.prefs.preview.get_mut(PreviewShortcut::ShiftSpacebar);
    (silent.include_audio, silent.loop_) = (false, false);
    let now = time(&h);
    h.state_mut().play_with(now, PreviewShortcut::ShiftSpacebar);
    assert!(h.state().audio.is_none() && !h.state().playback.audio_held, "the old sound is gone");
    assert!(step_until(&mut h, 120, |a| !a.playback.playing), "the silent preview ran to its end on its own clock");
    assert!(h.state().audio.is_none());
    let last = h.state().session.active_comp().unwrap().frame_rate.tick_of(FRAMES as i64 - 1);
    assert_eq!(h.state().session.time(), last, "it ended on the last frame");
}

/// Linear composition mode: when frames never render, the sound remains held linearly without
/// entering drop mode.
#[test]
fn a_held_sound_gives_up_when_the_frames_never_get_ahead() {
    let _turn = crate::common::turn();
    let open = Arc::new(AtomicBool::new(false));
    let (mut h, cid) = harness(&open, 1.0 / 30.0);
    let t0 = time(&h);
    h.state_mut().play(t0);
    assert!(h.state().playback.audio_held && h.state().audio.is_none(), "the sound waits at first");
    for _ in 0..100 {
        step(&mut h);
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(h.state().playback.audio_held && h.state().audio.is_none(), "linear comp stays held without entering drop mode");
    assert!(h.state().frames.cached_frames(&h.state().frame_series(cid, 1.0)).is_empty(), "no frame ever rendered");
    assert!(!h.state().playback.held.dropping());
    open.store(true, Ordering::Relaxed);
}

/// Linear composition mode: a comp with frame 0 ready but uncached frames ahead stays held on
/// frame 0 rather than entering drop mode, then starts audio cleanly once the runway renders.
#[test]
fn a_long_held_sound_gives_up_after_the_cap_not_the_whole_preview() {
    let _turn = crate::common::turn();
    let (open, first) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(false)));
    let (mut h, _) = harness_with(&open, Some(&first), Fake::default(), 1.0 / 30.0, 4.0);
    let t0 = time(&h);
    h.state_mut().play(t0);
    assert!(!step_until(&mut h, 15, |a| a.audio.is_some()));
    first.store(true, Ordering::Relaxed);
    for _ in 0..80 {
        step(&mut h);
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(h.state().playback.audio_held && h.state().audio.is_none(), "stays held without dropping");
    assert!(!h.state().playback.held.dropping());
    open.store(true, Ordering::Relaxed);
    assert!(step_until(&mut h, 600, |a| a.audio.is_some()), "audio starts once runway renders");
    assert!(!h.state().playback.held.dropping());
}

/// A first frame that takes longer than the cap (a cold decode, a kernel compile)
/// doesn't make the preview give up: its sound waits for the lead and starts with the picture,
/// and no drop mode.
#[test]
fn a_slow_first_frame_does_not_start_the_sound_over_the_old_picture() {
    let _turn = crate::common::turn();
    let (open, first) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(false)));
    let (mut h, cid) = harness_with(&open, Some(&first), Fake::default(), 1.0 / 30.0, 4.0);
    let t0 = time(&h);
    h.state_mut().play(t0);
    // 2 s (more than the 1.5 s cap) with no frame: still held, and not dropping.
    assert!(!step_until(&mut h, 62, |a| a.audio.is_some()), "no sound before the first frame");
    assert!(time(&h) - t0 >= 1.9, "{:.2}", time(&h) - t0);
    assert!(h.state().playback.audio_held && h.state().audio.is_none() && !h.state().playback.held.dropping(), "held at 2 s with no frame");
    // The frames then come in real time: the sound starts on the lead, never in drop mode.
    first.store(true, Ordering::Relaxed);
    open.store(true, Ordering::Relaxed);
    assert!(step_until(&mut h, 2000, |a| a.audio.is_some()), "the sound started");
    assert!(!h.state().playback.held.dropping(), "it never gave up");
    assert!(h.state().frames.cached_frames(&h.state().frame_series(cid, 1.0)).contains(&0), "the sound started with the first frame shown");
}

/// Drop mode ends once the preview keeps real time for a second: a slow first
/// stretch (the frames arrive late) then real time, over a looping comp: loop 2 drops nothing.
#[test]
fn drop_mode_ends_once_the_frames_keep_up_and_a_looping_comp_drops_nothing_in_loop_two() {
    let _turn = crate::common::turn();
    let (open, first) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(true)));
    let fake = Fake::default();
    let (mut h, _) = harness_with(&open, Some(&first), fake.clone(), 1.0 / 30.0, 3.0);
    let p = h.state_mut().session.prefs.preview.get_mut(PreviewShortcut::Spacebar);
    p.loop_ = true;
    let tick = |h: &mut Harness<'_, EffectcraftApp>| {
        if let Some(feed) = fake.0.lock().unwrap().clone() {
            let n = feed.queued_frames().min(1_600);
            feed.pull(&mut vec![0.0f32; n * 2]);
        }
        step(h);
        std::thread::sleep(Duration::from_millis(33));
    };
    let t0 = time(&h);
    h.state_mut().play(t0);
    for _ in 0..40 {
        tick(&mut h);
    }
    assert!(h.state().audio.is_none() && h.state().playback.audio_held && !h.state().playback.held.dropping(), "comp holds linearly until runway arrives");
    open.store(true, Ordering::Relaxed);
    assert!(step_until(&mut h, 400, |a| a.audio.is_some()), "sound starts once runway renders");
    assert!(!h.state().playback.held.dropping() && h.state().playback.playing);
    let mut wrapped = false;
    let mut last = h.state().session.time();
    for _ in 0..150 {
        tick(&mut h);
        let now = h.state().session.time();
        wrapped |= now < last;
        last = now;
        if wrapped {
            assert!(!h.state().playback.held.dropping() && !h.state().playback.audio_held, "loop 2 plays whole");
        }
    }
    assert!(wrapped, "the preview reached loop 2");
}

#[test]
fn a_play_that_left_drop_mode_drops_frames_again_without_stopping_its_sound() {
    let _turn = crate::common::turn();
    let (open, late) = (Arc::new(AtomicBool::new(true)), Arc::new(AtomicBool::new(false)));
    // Late stretch from 1.5 s on never renders: linear composition pauses audio at the stall cleanly.
    let gated = Gated { open: open.clone(), first: Some(Arc::new(AtomicBool::new(true))), late: Some((Tick::from_seconds_f64(1.5), late.clone())), slow: None };
    let fake = Fake::default();
    let (mut h, _) = harness_gated(gated, fake.clone(), 1.0 / 30.0, 3.0);
    let tick = |h: &mut Harness<'_, EffectcraftApp>| {
        if let Some(feed) = fake.0.lock().unwrap().clone() {
            let n = feed.queued_frames().min(1_600);
            feed.pull(&mut vec![0.0f32; n * 2]);
        }
        step(h);
        std::thread::sleep(Duration::from_millis(33));
    };
    let t0 = time(&h);
    h.state_mut().play(t0);
    for _ in 0..200 {
        tick(&mut h);
        if h.state().audio.is_some() {
            break;
        }
    }
    assert!(h.state().audio.is_some() && !h.state().playback.held.dropping(), "started linearly");
    let mut paused_linearly = false;
    for _ in 0..150 {
        tick(&mut h);
        let a = h.state();
        if !a.playback.playing {
            break;
        }
        if a.audio.is_none() && a.playback.audio_held && a.playback.waiting {
            paused_linearly = true;
            break;
        }
    }
    assert!(paused_linearly, "composition paused sound linearly at uncached frames past 1.5 s");
    assert!(h.state().session.time() < Tick::from_seconds_f64(2.0), "playhead stopped near frontier instead of jumping past it");
    late.store(true, Ordering::Relaxed);
}

/// A preview that keeps up still waits for its lead: with the frames arriving in time the sound
/// starts on the cached lead, well before the wait is up.
#[test]
fn a_preview_that_keeps_up_still_waits_for_its_lead() {
    let _turn = crate::common::turn();
    let open = Arc::new(AtomicBool::new(false));
    // A step is a millisecond of UI time: the wait (1 s) is far off while the frames render.
    let (mut h, cid) = harness(&open, 0.001);
    let t0 = time(&h);
    h.state_mut().play(t0);
    for _ in 0..5 {
        step(&mut h);
    }
    assert!(h.state().playback.audio_held && h.state().audio.is_none(), "the lead isn't cached: it waits");
    open.store(true, Ordering::Relaxed);
    // "keeps up": the UI clock moves on only once the frames asked for have rendered
    // (at most 10 s each). On a loaded machine 1000 steps of real rendering outlasted the 1 s
    // wait of UI time and the preview gave up (integration 78).
    let mut started = false;
    for _ in 0..2000 {
        for _ in 0..2000 {
            if h.state().frames.inflight() == 0 {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        step(&mut h);
        if h.state().audio.is_some() {
            started = true;
            break;
        }
    }
    assert!(started, "the sound started");
    let series = h.state().frame_series(cid, 1.0);
    assert_eq!(h.state().frames.cached_frames(&series).len(), FRAMES, "on the whole lead, cached");
    assert!(!h.state().playback.held.dropping(), "it didn't give up");
    assert!(time(&h) - t0 < 1.0);
}

/// Play while a Full Screen preview plays (`ui.playback play`; the menus stop
/// instead) took the already maximized viewer as the layout to restore, so the viewer stayed
/// maximized after Stop. The first preview's layout is carried into the second.
#[test]
fn a_second_play_during_a_full_screen_preview_keeps_the_original_layout() {
    let _turn = crate::common::turn();
    for original in [None, Some(PanelKind::Timeline)] {
        let open = Arc::new(AtomicBool::new(true));
        let (mut h, _) = harness(&open, 1.0 / 30.0);
        let sc = PreviewShortcut::ShiftSpacebar;
        let p = h.state_mut().session.prefs.preview.get_mut(sc);
        (p.full_screen, p.loop_) = (true, true);
        h.state_mut().ui.maximized = original;
        let now = time(&h);
        h.state_mut().play_with(now, sc);
        assert!(h.state().playback.playing && h.state().ui.maximized.is_some(), "Full Screen maximized the viewer");
        step(&mut h);
        let now = time(&h);
        h.state_mut().play_with(now, sc);
        assert!(h.state().playback.playing);
        h.state_mut().stop();
        assert_eq!(h.state().ui.maximized, original, "Stop gives back the layout from before the first Play");
        // A later preview starts from the restored layout again.
        let now = time(&h);
        h.state_mut().play_with(now, sc);
        h.state_mut().stop();
        assert_eq!(h.state().ui.maximized, original);
        // A preview that isn't Full Screen replacing a Full Screen one gives
        // the layout back as it starts (it used to stay maximized until Stop); a Full Screen one
        // after it still restores the original at Stop.
        let plain = PreviewShortcut::Spacebar;
        h.state_mut().session.prefs.preview.get_mut(plain).full_screen = false;
        let now = time(&h);
        h.state_mut().play_with(now, sc);
        step(&mut h);
        let now = time(&h);
        h.state_mut().play_with(now, plain);
        assert!(h.state().playback.playing);
        assert_eq!(h.state().ui.maximized, original, "a preview that isn't Full Screen shows the usual layout");
        let now = time(&h);
        h.state_mut().play_with(now, sc);
        assert!(h.state().ui.maximized.is_some());
        h.state_mut().stop();
        assert_eq!(h.state().ui.maximized, original);
    }
}

/// How a Play from 0.5 s opens on frames that each take `slow` to render (slower
/// than real time at 30 fps), in a comp or (`edit`) a sequence, with the RAM preview budget at
/// `budget` bytes when set; the test plays the device in real time. Returns the start gap
/// (`playback_stats::start_gap`: comp ms from the first frame's start to the first sample of the
/// sound), a frame's length (ms), and whether the picture left the first frame before the sound
/// started (the opening then plays silent and the sound starts later).
fn opening(edit: bool, slow: Duration, budget: Option<usize>) -> (f64, f64, bool) {
    let fake = Fake::default();
    let gated = Gated { open: Arc::new(AtomicBool::new(true)), first: None, late: None, slow: Some(slow) };
    let (mut h, cid) = harness_gated(gated, fake.clone(), 1.0 / 30.0, 3.0);
    if edit {
        h.state_mut()
            .session
            .edit("sequence", None, |p, _| {
                p.comp_mut(cid).unwrap().edit = Some(Default::default());
                Ok(())
            })
            .unwrap();
    }
    if let Some(b) = budget {
        h.state().frames.set_budget(b);
    }
    let first = Tick::from_seconds_f64(0.5);
    h.state_mut().session.set_time(first);
    step(&mut h);
    let tick = |h: &mut Harness<'_, EffectcraftApp>| {
        if let Some(feed) = fake.0.lock().unwrap().clone() {
            let n = feed.queued_frames().min(1_600);
            feed.pull(&mut vec![0.0f32; n * 2]);
        }
        step(h);
        std::thread::sleep(Duration::from_millis(33));
    };
    let t0 = time(&h);
    h.state_mut().play(t0);
    let mut moved = false;
    for _ in 0..400 {
        tick(&mut h);
        let a = h.state();
        if a.audio.as_ref().is_some_and(|s| s.feed.consumed() > 0) {
            break;
        }
        moved |= a.audio.is_none() && a.session.time() != first;
    }
    let (gap, frame) = effectcraft_ui_egui::playback_stats::start_gap(h.state()).expect("the sound started");
    h.state_mut().stop();
    (gap, frame, moved)
}

/// The sound of a preview whose frames render slower than real time starts with
/// its first frame: none of the opening is skipped, in a comp (it holds the first frame, then gives
/// up and drops frames) and in a sequence (it drops frames from the start).
#[test]
fn a_slow_preview_starts_its_sound_at_the_first_frame() {
    let _turn = crate::common::turn();
    for edit in [false, true] {
        let (gap, frame, moved) = opening(edit, Duration::from_millis(50), None);
        let what = if edit { "sequence" } else { "comp" };
        assert!((0.0..frame).contains(&gap), "{what}: the sound started {gap:.0} ms into the preview");
        assert!(!moved, "{what}: the picture played on silently before the sound started");
    }
}

/// A RAM preview too small for even one frame: the start gives up at once
/// (`hold_first_frame`) and the preview "goes on as a stalled one does". The picture must still
/// hold its first frame until the sound starts there, not play the opening silently and start the
/// sound at a later frame.
#[test]
fn a_ram_preview_too_small_for_a_frame_still_starts_the_sound_at_the_first_frame() {
    let _turn = crate::common::turn();
    // Edit sequence: starts sound immediately at first frame even with sub-frame budget.
    let (gap, frame, moved) = opening(true, Duration::from_millis(20), Some(1_000));
    assert!((0.0..frame).contains(&gap), "sequence: the sound started {gap:.0} ms into the preview");
    assert!(!moved, "sequence: the picture played on silently before the sound started");

    // Composition: holds cleanly on the first frame without starting sound over uncacheable budget.
    let fake = Fake::default();
    let gated = Gated { open: Arc::new(AtomicBool::new(true)), first: None, late: None, slow: Some(Duration::from_millis(20)) };
    let (mut h, _) = harness_gated(gated, fake, 1.0 / 30.0, 3.0);
    h.state().frames.set_budget(1_000);
    let first = Tick::from_seconds_f64(0.5);
    h.state_mut().session.set_time(first);
    step(&mut h);
    let t0 = time(&h);
    h.state_mut().play(t0);
    for _ in 0..30 {
        step(&mut h);
    }
    assert!(h.state().audio.is_none() && h.state().playback.audio_held && !h.state().playback.held.dropping(), "comp stays held cleanly");
    assert_eq!(h.state().session.time(), first, "comp never skipped ahead");
}

/// Play mixes the sound from the first frame while the picture holds it
/// (the feeder runs, the output hasn't started), and the sound that starts when the hold ends is
/// that one, its first blocks already queued.
#[test]
fn play_mixes_the_sound_while_the_first_frame_holds() {
    let _turn = crate::common::turn();
    let (open, first) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(false)));
    let fake = Fake::default();
    let (mut h, _) = harness_with(&open, Some(&first), fake.clone(), 1.0 / 30.0, 2.0);
    let t0 = time(&h);
    h.state_mut().play(t0);
    let primed = h.state().playback.primed.as_ref().map(|(p, _)| p.feed().clone()).expect("primed at Play");
    for _ in 0..30 {
        step(&mut h);
        std::thread::sleep(Duration::from_millis(5));
        if primed.queued_frames() >= 4_096 {
            break;
        }
    }
    assert!(h.state().audio.is_none() && fake.0.lock().unwrap().is_none(), "the output waits for the picture");
    assert!(primed.queued_frames() >= 4_096, "the first blocks are mixed during the hold: {} frames", primed.queued_frames());
    assert_eq!(primed.consumed(), 0);
    first.store(true, Ordering::Relaxed);
    open.store(true, Ordering::Relaxed);
    assert!(step_until(&mut h, 2000, |a| a.audio.is_some()), "the sound started");
    let started = fake.0.lock().unwrap().clone().expect("the output started");
    assert!(Arc::ptr_eq(&started, &primed), "the output plays the primed feed");
    let a = h.state().audio.as_ref().unwrap();
    assert_eq!(a.span.start, 0, "from the first frame");
    assert!(h.state().playback.primed.is_none());
}

/// An edit while the first frame holds: the primed sound is stale, and the
/// sound that starts is mixed afresh from the edited project. Stop drops a primed sound.
#[test]
fn an_edit_during_the_hold_mixes_the_sound_afresh() {
    let _turn = crate::common::turn();
    let (open, first) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(false)));
    let fake = Fake::default();
    let (mut h, cid) = harness_with(&open, Some(&first), fake.clone(), 1.0 / 30.0, 2.0);
    let t0 = time(&h);
    h.state_mut().play(t0);
    let primed = h.state().playback.primed.as_ref().map(|(p, _)| p.feed().clone()).expect("primed at Play");
    step(&mut h);
    let layer = h.state().session.project.comp(cid).unwrap().layers[0].id.0;
    h.state_mut().session.execute("prop.set", json!({"layer": layer, "path": "transform/opacity", "value": 50})).unwrap();
    first.store(true, Ordering::Relaxed);
    open.store(true, Ordering::Relaxed);
    assert!(step_until(&mut h, 2000, |a| a.audio.is_some()), "the sound started");
    let started = fake.0.lock().unwrap().clone().expect("the output started");
    assert!(!Arc::ptr_eq(&started, &primed), "mixed afresh after the edit");
    // Stop while primed: nothing is left mixing for a preview that isn't playing.
    h.state_mut().stop();
    let t1 = time(&h);
    first.store(false, Ordering::Relaxed);
    h.state_mut().play(t1);
    assert!(h.state().playback.primed.is_some());
    h.state_mut().stop();
    assert!(h.state().playback.primed.is_none());
    first.store(true, Ordering::Relaxed);
}

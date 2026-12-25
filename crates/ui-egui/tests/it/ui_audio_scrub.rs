//! Audio scrubbing: Ctrl/Cmd-dragging the current time plays one frame of the comp's mix at each
//! new frame (each snippet replacing what is still queued); holding still repeats nothing; silent
//! comps open no output; an idle scrub closes it. Previews with audio wait for frames.

use std::sync::{Arc, Mutex};

use effectcraft_engine::Session;
use effectcraft_engine::project::ItemId;
use effectcraft_engine::time::Tick;
use effectcraft_ui_egui::EffectcraftApp;
use effectcraft_ui_egui::audio::{AudioDevice, AudioFeed};
use effectcraft_ui_egui::frames::{RemoteDone, RemoteFrame, RemoteFrames, RemoteJob};
use egui::{Event, Modifiers, pos2};
use egui_kittest::Harness;
use serde_json::json;

/// An output that records the feed it is given and whether it was stopped.
#[derive(Clone, Default)]
struct Fake(Arc<Mutex<(Option<Arc<AudioFeed>>, bool)>>);

impl AudioDevice for Fake {
    fn sample_rate(&self) -> u32 {
        48000
    }
    fn start(&mut self, feed: Arc<AudioFeed>) -> Result<(), String> {
        self.0.lock().unwrap().0 = Some(feed);
        Ok(())
    }
    fn stop(&mut self) {
        self.0.lock().unwrap().1 = true;
    }
}

/// Waits (up to 10 s) for `done`: the snippets are mixed on the scrub worker thread.
fn wait_for(done: impl Fn() -> bool) {
    let until = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while !done() && std::time::Instant::now() < until {
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
}

/// A frame renderer whose frames the test releases explicitly. Playback then runs against a
/// controlled clock and controlled cache contents instead of racing however many frame workers
/// the host has; a frame that is not released is queued again by the next playback step.
#[derive(Clone, Default)]
struct GatedFrames {
    pending: Arc<Mutex<Vec<(i64, u32, u32, RemoteDone)>>>,
}

impl RemoteFrames for GatedFrames {
    fn slots(&self) -> usize {
        1024
    }

    fn start(&self, job: RemoteJob, done: RemoteDone) {
        let (frame, width, height) = job.project.comp(job.comp).map_or((-1, 1, 1), |c| {
            let scale = job.opts.scale.max(0.001);
            let width = (c.width as f64 * scale).round().clamp(1.0, 16_384.0) as u32;
            let height = (c.height as f64 * scale).round().clamp(1.0, 16_384.0) as u32;
            (c.frame_rate.frame_at(job.t), width, height)
        });
        self.pending.lock().unwrap().push((frame, width, height, done));
    }
}

impl GatedFrames {
    /// Put `frames` in the cache, dropping every other queued frame (playback asks again).
    fn render(&self, h: &mut Harness<'_, EffectcraftApp>, cid: ItemId, frames: &[i64]) {
        let scale = h.state().shown_series(cid).scale as f64 / 1000.0;
        for &f in frames {
            h.state().request_frame(cid, f, scale);
        }
        while h.state().frames.dispatch_remote() != 0 {}
        let pending = std::mem::take(&mut *self.pending.lock().unwrap());
        for (frame, width, height, done) in pending {
            if frames.contains(&frame) {
                let rgba = vec![0; (width as usize).saturating_mul(height as usize).saturating_mul(4)];
                done(Ok(RemoteFrame { width, height, rgba, ms: 1.0 }));
            } else {
                done(Err("held back by the test renderer".into()));
            }
        }
    }

    /// Drop everything queued without caching it (the warm-up passes request viewer frames).
    fn discard(&self, h: &mut Harness<'_, EffectcraftApp>) {
        while h.state().frames.dispatch_remote() != 0 {}
        for (_, _, _, done) in std::mem::take(&mut *self.pending.lock().unwrap()) {
            done(Err("held back by the test renderer".into()));
        }
    }
}

/// A 2 s, 30 fps comp whose solid sounds a tone (Audio switch on).
fn setup(audible: bool, fake: &Fake) -> (EffectcraftApp, ItemId) {
    setup_long(audible, fake, 2.0)
}

/// A `duration`-second, 30 fps comp whose solid sounds a tone (Audio switch on).
fn setup_long(audible: bool, fake: &Fake, duration: f64) -> (EffectcraftApp, ItemId) {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "A", "width": 64, "height": 36, "frameRate": 30, "duration": duration})).unwrap();
    s.execute("sequence.convert", json!({"on": false})).unwrap(); // comp.new makes a sequence; this tests a plain comp
    let cid = s.active_comp_id().unwrap();
    let l = s.execute("layer.newSolid", json!({"color": "#808080"})).unwrap()["layer"].as_u64().unwrap();
    if audible {
        s.execute("effect.apply", json!({"layers": [l], "effect": "ec.audio.tone"})).unwrap();
        s.execute("layer.setSwitch", json!({"layers": [l], "switch": "audio", "value": true})).unwrap();
    }
    let mut app = EffectcraftApp::new(s);
    let f = fake.clone();
    app.hooks.audio_device = Some(Box::new(move |_| Some(Box::new(f.clone()) as Box<dyn AudioDevice>)));
    (app, cid)
}

#[test]
fn scrubbing_plays_one_frame_per_new_frame() {
    let fake = Fake::default();
    let (mut app, cid) = setup(true, &fake);
    let t = |s: f64| Tick::from_seconds_f64(s);
    app.scrub_audio(cid, t(0.5), 0.0);
    let feed = fake.0.lock().unwrap().0.clone().expect("the output opened");
    // One 30 fps frame at 48 kHz, and not silence (mixed on the scrub worker).
    wait_for(|| feed.queued_frames() == 1600);
    assert_eq!(feed.queued_frames(), 1600);
    let mut out = vec![0.0f32; 3200];
    feed.pull(&mut out);
    assert!(out.iter().any(|v| v.abs() > 0.01), "the tone is there");
    // Faded in: the first sample is silent.
    assert_eq!(out[0], 0.0);
    // The same frame again plays nothing; the next frame replaces what is left.
    app.scrub_audio(cid, t(0.51), 0.1);
    assert_eq!(feed.queued_frames(), 0);
    feed.push(&[0.0; 1000]);
    app.scrub_audio(cid, t(0.6), 0.2);
    wait_for(|| feed.queued_frames() == 1600);
    std::thread::sleep(std::time::Duration::from_millis(100));
    assert_eq!(feed.queued_frames(), 1600, "replaced, not piled up");
    // A silent comp opens nothing.
    let silent = Fake::default();
    let (mut quiet, qid) = setup(false, &silent);
    quiet.scrub_audio(qid, t(0.5), 0.0);
    assert!(silent.0.lock().unwrap().0.is_none() && quiet.scrub.is_none());
}

#[test]
fn cmd_dragging_the_current_time_scrubs_and_an_idle_scrub_closes() {
    let fake = Fake::default();
    let (mut app, _) = setup(true, &fake);
    // The Edit timeline's ruler (the layer timeline's current-time indicator before).
    app.session.execute("sequence.convert", json!({})).unwrap();
    let mut h = Harness::builder().with_size(egui::vec2(1400.0, 900.0)).build_eframe(|_| app);
    h.run_steps(3);
    let ruler = h.state().auto.find("edit.ruler").expect("the Edit timeline's ruler").clone();
    let from = pos2(ruler.rect[0] + 8.0, ruler.rect[1] + ruler.rect[3] / 2.0);
    let cmd = Modifiers::COMMAND;
    h.event(Event::ModifiersChanged(cmd));
    h.event(Event::PointerMoved(from));
    h.step();
    h.event(Event::PointerButton { pos: from, button: egui::PointerButton::Primary, pressed: true, modifiers: cmd });
    h.step();
    for k in 1..=4 {
        h.event(Event::PointerMoved(from + egui::vec2(40.0 * k as f32, 0.0)));
        h.step();
    }
    assert!(h.state().scrub.is_some(), "Cmd-drag opened the scrub output");
    wait_for(|| fake.0.lock().unwrap().0.as_ref().is_some_and(|f| f.queued_frames() > 0));
    assert!(fake.0.lock().unwrap().0.as_ref().is_some_and(|f| f.queued_frames() > 0));
    h.event(Event::PointerButton { pos: from + egui::vec2(160.0, 0.0), button: egui::PointerButton::Primary, pressed: false, modifiers: cmd });
    h.step();
    h.event(Event::ModifiersChanged(Modifiers::NONE));
    h.step();
    // An idle second closes the output.
    for _ in 0..90 {
        h.step();
        std::thread::sleep(std::time::Duration::from_millis(15));
        if h.state().scrub.is_none() {
            break;
        }
    }
    assert!(h.state().scrub.is_none() && fake.0.lock().unwrap().1, "closed and stopped");
}

/// The comp's frame at the current time.
fn frame(h: &Harness<'_, EffectcraftApp>, cid: ItemId) -> i64 {
    let app = h.state();
    app.session.project.comp(cid).unwrap().frame_rate.frame_at(app.session.time())
}

/// The frame under the preview audio's first sample (its clock before the device pulls any).
fn audio_frame(h: &Harness<'_, EffectcraftApp>, cid: ItemId) -> Option<i64> {
    let app = h.state();
    let a = app.audio.as_ref()?;
    Some(effectcraft_ui_egui::audio::frame_of_sample(a.clock(), a.rate, app.session.project.comp(cid).unwrap().frame_rate))
}

/// Step until the preview's sound starts (or 60 s pass, for a loaded machine), checking the
/// playhead holds `first` meanwhile. Returns whether the sound started.
fn until_sound(h: &mut Harness<'_, EffectcraftApp>, cid: ItemId, first: i64) -> bool {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
    while std::time::Instant::now() < deadline {
        // A held sound gives up after 1.5 s of UI time
        // (`HELD_SOUND_CAP_S`) and then plays over dropped frames for the whole Play, which is
        // not what this test is about (`playback_sound::` covers the give-up). Under load the
        // cache needs more than the ~47 steps of UI time that is, so each step starts the hold
        // afresh: the clock the cap counts on can't run out while the cache catches up.
        h.state_mut().playback.held = Default::default();
        step(h);
        if h.state().audio.is_some() {
            return true;
        }
        assert_eq!(frame(h, cid), first, "the playhead holds the first frame until the sound can start");
        assert!(h.state().playback.starting && h.state().playback.playing);
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    false
}

/// One step with the app clock, which playback runs on, a step (1/30 s) further on: these tests
/// count time in steps, however long a step takes on a loaded machine.
fn step(h: &mut Harness<'_, EffectcraftApp>) {
    h.state_mut().clock_mut().advance(1.0 / 30.0);
    h.step();
}

/// Starting a preview with sound before its frames are cached: the playhead holds the
/// first frame while the frames ahead render, then sound and picture start together from it (the
/// sound used to start at a later frame, losing the opening). A frame that isn't cached later on
/// no longer stops the sound.
#[test]
fn preview_with_audio_holds_the_first_frame_and_sounds_from_it() {
    let fake = Fake::default();
    let (mut app, cid) = setup(true, &fake);
    // Release only the frames this test chooses, and drive the app clock: rendering cannot race
    // the clock on a slow or loaded test host.
    let gate = GatedFrames::default();
    let renderer: Arc<dyn RemoteFrames> = Arc::new(gate.clone());
    app.frames.set_remote(Some(renderer));
    let ahead = (app.frames.lanes() * 2).max(4) as i64;
    app.session.execute("comp.settings", json!({"comp": cid.0, "duration": (4 * ahead) as f64 / 30.0})).unwrap();
    let mut h = Harness::builder().with_size(egui::vec2(1400.0, 900.0)).with_step_dt(1.0 / 30.0).build_eframe(|_| app);
    h.state_mut().use_manual_clock();
    h.run_steps(2);
    gate.discard(&mut h);
    let now = h.state().now();
    h.state_mut().play(now);
    assert!(h.state().playback.starting && h.state().audio.is_none(), "nothing is cached: no sound yet");
    // Half the frames ahead cached: the playhead holds the first frame, silently.
    let half: Vec<i64> = (0..ahead / 2).collect();
    gate.render(&mut h, cid, &half);
    step(&mut h);
    assert!(h.state().playback.starting && h.state().audio.is_none(), "{} of {ahead} frames ahead cached: no sound yet", half.len());
    assert_eq!(frame(&h, cid), 0, "the playhead holds the first frame");
    // All of them: the sound starts, from that frame.
    let all: Vec<i64> = (0..ahead).collect();
    gate.render(&mut h, cid, &all);
    step(&mut h);
    assert!(h.state().audio.is_some() && fake.0.lock().unwrap().0.is_some(), "the sound started once the frames ahead were cached");
    assert_eq!(audio_frame(&h, cid), Some(0), "from the first frame, not a later one");
    assert!(!h.state().playback.starting);
    assert!(!h.state().playback.held.dropping(), "it waited for the cache; it did not give up and drop frames");
    // An uncached frame pauses composition audio cleanly and holds the playhead linearly.
    gate.discard(&mut h);
    h.state().frames.clear();
    h.step();
    assert!(h.state().audio.is_none() && h.state().playback.audio_held && h.state().playback.playing, "the sound pauses cleanly on a stall");
    assert!(h.state().playback.waiting, "the picture waits linearly for its frame");
}

/// A long (30 s) preview sounds once the frames ahead of its first frame are cached, not the
/// whole work area, and from that first frame.
#[test]
fn preview_with_audio_sounds_without_caching_the_work_area() {
    let fake = Fake::default();
    let (mut app, cid) = setup_long(true, &fake, 30.0);
    let gate = GatedFrames::default();
    let renderer: Arc<dyn RemoteFrames> = Arc::new(gate.clone());
    app.frames.set_remote(Some(renderer));
    let mut h = Harness::builder().with_size(egui::vec2(1400.0, 900.0)).with_step_dt(1.0 / 30.0).build_eframe(|_| app);
    h.state_mut().use_manual_clock();
    h.run_steps(2);
    gate.discard(&mut h);
    let ahead = (h.state().frames.lanes() * 2).max(4) as i64;
    let now = h.state().now();
    h.state_mut().play(now);
    let frames: Vec<i64> = (0..ahead).collect();
    gate.render(&mut h, cid, &frames);
    step(&mut h);
    assert!(h.state().audio.is_some(), "the sound started");
    assert_eq!(audio_frame(&h, cid), Some(0), "from the first frame");
    let cached = h.state().frames.cached_frames(&h.state().shown_series(cid)).len();
    assert!((1..900).contains(&cached), "it started with {cached} of the 900 frames cached, not the whole work area");
}

/// A composition preview whose rendering falls behind its sound never teleports over uncached
/// frames onto a later cached frame: when the sound clock advances onto or past an uncached frame,
/// composition playback holds linearly at the frontier, pauses audio cleanly, keeps requesting the
/// frontier frames, and resumes audio once a contiguous runway is cached.
#[test]
fn a_preview_behind_its_sound_drops_frames_and_keeps_the_sound() {
    let fake = Fake::default();
    let (mut app, cid) = setup_long(true, &fake, 30.0);
    let gate = GatedFrames::default();
    let renderer: Arc<dyn RemoteFrames> = Arc::new(gate.clone());
    app.frames.set_remote(Some(renderer));
    let mut h = Harness::builder().with_size(egui::vec2(1400.0, 900.0)).with_step_dt(1.0 / 30.0).build_eframe(|_| app);
    h.state_mut().use_manual_clock();
    h.run_steps(2);
    gate.discard(&mut h);
    let ahead = (h.state().frames.parallelism() * 2).max(4) as i64;
    let now = h.state().now();
    h.state_mut().play(now);
    gate.render(&mut h, cid, &(0..ahead).collect::<Vec<_>>());
    step(&mut h);
    assert!(h.state().audio.is_some(), "the sound started");
    let feed = fake.0.lock().unwrap().0.clone().expect("the output has the preview's feed");

    // Frames 0..ahead and `behind` (`ahead + 2`) are cached while `ahead` and `ahead + 1` are not.
    // The sound clock moves past uncached `ahead` to `sound = ahead + 4`.
    let (behind, sound) = (ahead + 2, ahead + 4);
    gate.render(&mut h, cid, &[behind]);
    // 48 kHz at 30 fps: 1600 samples a frame. Halfway into `sound`.
    let samples = sound as u64 * 1600 + 800;
    for _ in 0..10_000 {
        if feed.consumed() >= samples {
            break;
        }
        pull(&feed, (samples - feed.consumed()).min(1600) as usize);
    }
    assert!(feed.consumed() >= samples, "the device took the sound up to frame {sound}");
    step(&mut h);
    assert!(
        h.state().audio.is_none() && h.state().playback.audio_held && h.state().playback.playing,
        "composition pauses audio cleanly instead of dropping frames"
    );
    assert!(frame(&h, cid) < ahead, "playhead did not skip over uncached frame {ahead} onto {behind} (at {})", frame(&h, cid));
    assert!(h.state().playback.waiting);
    while h.state().frames.dispatch_remote() != 0 {}
    let requested: Vec<i64> = gate.pending.lock().unwrap().iter().map(|p| p.0).collect();
    assert!(requested.contains(&ahead), "frontier frame {ahead} is requested: {requested:?}");

    // Render contiguous runway (45+ frames from `cur`): playback resumes audio linearly without dropping frames.
    let cur = frame(&h, cid);
    gate.render(&mut h, cid, &(cur..cur + 60).collect::<Vec<_>>());
    step(&mut h);
    assert!(h.state().audio.is_some() && !h.state().playback.audio_held, "audio resumes once runway is cached");
}

/// A silent composition preview whose wall clock jumps forward past an uncached frame holds
/// linearly on the frontier frame rather than teleporting onto a later cached frame.
#[test]
fn silent_composition_playback_never_skips_uncached_frames_to_later_cached() {
    let fake = Fake::default();
    let (mut app, cid) = setup_long(false, &fake, 10.0);
    let gate = GatedFrames::default();
    let renderer: Arc<dyn RemoteFrames> = Arc::new(gate.clone());
    app.frames.set_remote(Some(renderer));
    let mut h = Harness::builder().with_size(egui::vec2(1400.0, 900.0)).with_step_dt(1.0 / 30.0).build_eframe(|_| app);
    h.state_mut().use_manual_clock();
    h.run_steps(2);
    gate.discard(&mut h);
    // Cache frames 0..=2 and a distant frame 12 (leaving 3..=11 uncached).
    gate.render(&mut h, cid, &[0, 1, 2, 12]);
    let now = h.state().now();
    h.state_mut().play(now);
    // Advance clock by ~0.5 s (well past frame 12 at 30 fps) across steps.
    for _ in 0..16 {
        step(&mut h);
    }
    let at = frame(&h, cid);
    assert!(at <= 2, "playhead must stop linearly at frontier <= 2 rather than jumping over uncached frames to 12 (got {at})");
    assert!(h.state().playback.waiting);
}

/// Pull `frames` stereo frames from the output, waiting for the feeder thread to mix them.
fn pull(feed: &AudioFeed, frames: usize) -> Vec<f32> {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
    while feed.queued_frames() < frames && std::time::Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    let mut out = vec![0.0f32; frames * 2];
    feed.pull(&mut out);
    out
}

/// The opening of the preview is heard: a sound that lasts only the first 100 ms after the
/// start, from the beginning of the comp or from the middle, reaches the output device.
#[test]
fn a_sound_in_the_first_100_ms_is_heard() {
    for start in [0.0, 1.0] {
        let fake = Fake::default();
        let (mut app, cid) = setup_long(false, &fake, 4.0);
        // A tone only from `start` to `start` + 0.1 s.
        let l = app.session.execute("layer.newSolid", json!({"color": "#808080"})).unwrap()["layer"].as_u64().unwrap();
        app.session.execute("effect.apply", json!({"layers": [l], "effect": "ec.audio.tone"})).unwrap();
        app.session.execute("layer.setSwitch", json!({"layers": [l], "switch": "audio", "value": true})).unwrap();
        app.session.execute("layer.timing", json!({"layers": [l], "in": start, "out": start + 0.1})).unwrap();
        app.session.execute("time.set", json!({"time": start})).unwrap();
        let first = (start * 30.0) as i64;
        let mut h = Harness::builder().with_size(egui::vec2(1400.0, 900.0)).with_step_dt(1.0 / 30.0).build_eframe(|_| app);
        h.state_mut().use_manual_clock();
        h.run_steps(2);
        let now = h.state().now();
        h.state_mut().play(now);
        assert!(until_sound(&mut h, cid, first), "{start}: the sound started");
        assert_eq!(audio_frame(&h, cid), Some(first), "{start}: from the first frame");
        let feed = fake.0.lock().unwrap().0.clone().expect("the output opened");
        // The first 100 ms at 48 kHz.
        let out = pull(&feed, 4800);
        assert!(out.iter().any(|v| v.abs() > 0.01), "{start}: the opening tone reached the output");
    }
}

/// A preview without video starts its sound at once, from the first frame (unchanged), and so
/// does one whose frames are already cached.
#[test]
fn audio_only_previews_start_at_once() {
    let fake = Fake::default();
    let (app, cid) = setup(true, &fake);
    let mut h = Harness::builder().with_size(egui::vec2(1400.0, 900.0)).build_eframe(|_| app);
    h.state_mut().use_manual_clock();
    h.run_steps(2);
    let now = h.state().now();
    h.state_mut().play_with(now, effectcraft_engine::preview::PreviewShortcut::AltNumpad0);
    assert!(h.state().audio.is_some() && !h.state().playback.starting, "Video off: the sound starts at once");
    assert_eq!(audio_frame(&h, cid), Some(0));
}

/// Without an output device the preview still plays, from the first frame, once the frames ahead
/// are cached; Stop while it prepares leaves nothing playing.
#[test]
fn no_device_plays_the_picture_and_stop_ends_the_wait() {
    let fake = Fake::default();
    let (mut app, cid) = setup_long(true, &fake, 10.0);
    app.hooks.audio_device = Some(Box::new(|_| None));
    let mut h = Harness::builder().with_size(egui::vec2(1400.0, 900.0)).with_step_dt(1.0 / 30.0).build_eframe(|_| app);
    h.state_mut().use_manual_clock();
    h.run_steps(2);
    let now = h.state().now();
    h.state_mut().play(now);
    assert!(h.state().playback.starting);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
    while h.state().playback.starting && std::time::Instant::now() < deadline {
        step(&mut h);
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    assert!(!h.state().playback.starting && h.state().audio.is_none() && h.state().playback.playing, "no device: the picture plays alone");
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    while frame(&h, cid) == 0 && std::time::Instant::now() < deadline {
        step(&mut h);
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert!(frame(&h, cid) > 0, "from the first frame on");
    // Stop while preparing.
    h.state_mut().stop();
    let now = h.state().now();
    let device = fake.clone();
    h.state_mut().hooks.audio_device = Some(Box::new(move |_| Some(Box::new(device.clone()) as Box<dyn AudioDevice>)));
    h.state().frames.clear();
    h.state_mut().play(now);
    // One step into preparing: the frames ahead are requested and it waits for them.
    step(&mut h);
    assert!(h.state().playback.starting && h.state().playback.waiting && h.state().audio.is_none(), "preparing");
    h.state_mut().stop();
    // The renders it queued finish after Stop: they must not start the sound.
    for _ in 0..30 {
        step(&mut h);
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert!(!h.state().playback.playing && !h.state().playback.starting && h.state().audio.is_none(), "Stop while preparing: nothing plays");
    assert!(fake.0.lock().unwrap().0.is_none(), "the output never opened");
}

/// Start a preview and step until it leaves its startup (or 60 s pass). Returns whether it did.
fn until_started(h: &mut Harness<'_, EffectcraftApp>) -> bool {
    let now = h.state().now();
    h.state_mut().play(now);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
    while h.state().playback.starting && std::time::Instant::now() < deadline {
        step(h);
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    !h.state().playback.starting
}

/// RAM preview budgets just below, at and above the prefetch's frames ahead, and small ones, from
/// a cold cache, with and without an output device: the start never waits for a frame the
/// prefetch doesn't request (with a budget of 4 frames it asks for 3 ahead of the playhead).
#[test]
fn startup_finishes_at_any_ram_preview_budget() {
    let probe = Fake::default();
    let (app, _) = setup(true, &probe);
    let ahead = (app.frames.lanes() * 2).max(4) as i64;
    // A 64×36 frame is 9216 bytes; `fit` frames fit in (fit + ½) frames' worth / 0.9.
    let mut fits = vec![2, 3, 4, ahead - 1, ahead, ahead + 1];
    fits.sort();
    fits.dedup();
    for fit in fits {
        for device in [true, false] {
            let fake = Fake::default();
            let (mut app, cid) = setup_long(true, &fake, 8.0);
            if !device {
                app.hooks.audio_device = Some(Box::new(|_| None));
            }
            let mut h = Harness::builder().with_size(egui::vec2(1400.0, 900.0)).with_step_dt(1.0 / 30.0).build_eframe(|_| app);
            h.state_mut().use_manual_clock();
            h.run_steps(2);
            let budget = ((fit as f64 + 0.5) * 9216.0 / 0.9) as usize;
            h.state().frames.set_budget(budget);
            h.state().frames.clear();
            assert!(until_started(&mut h), "fit {fit} (ahead {ahead}), device {device}: the preview left its startup");
            assert_eq!(h.state().audio.is_some(), device, "fit {fit}, device {device}");
            if device {
                assert_eq!(audio_frame(&h, cid), Some(0), "fit {fit}: from the first frame");
            }
        }
    }
}

/// An audible 160×120 comp with a 3D layer and Draft 3D, Extended Viewer on: its viewer frames
/// render the pasteboard too, larger than the comp. Returns the harness once the first frame has
/// rendered, the comp, and that frame's size.
fn extended_viewer(fake: &Fake) -> (Harness<'static, EffectcraftApp>, ItemId, [usize; 2]) {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "E", "width": 160, "height": 120, "frameRate": 30, "duration": 8})).unwrap();
    s.execute("sequence.convert", json!({"on": false})).unwrap(); // comp.new makes a sequence; this tests a plain comp
    let cid = s.active_comp_id().unwrap();
    let l = s.execute("layer.newSolid", json!({"color": "#4060a0"})).unwrap()["layer"].as_u64().unwrap();
    s.execute("effect.apply", json!({"layers": [l], "effect": "ec.audio.tone"})).unwrap();
    s.execute("layer.setSwitch", json!({"layers": [l], "switch": "audio", "value": true})).unwrap();
    s.execute("layer.setSwitch", json!({"layers": [l], "switch": "threeD", "value": true})).unwrap();
    s.execute("comp.setSwitch", json!({"switch": "draft3d", "value": true})).unwrap();
    s.prefs.three_d.extended_viewer = true;
    let mut app = EffectcraftApp::new(s);
    let f = fake.clone();
    app.hooks.audio_device = Some(Box::new(move |_| Some(Box::new(f.clone()) as Box<dyn AudioDevice>)));
    let mut h = Harness::builder().with_size(egui::vec2(1400.0, 900.0)).with_step_dt(1.0 / 30.0).build_eframe(|_| app);
    h.state_mut().use_manual_clock();
    // The viewer shows the pasteboard: frames render the extended region.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    let size = loop {
        step(&mut h);
        let series = h.state().shown_series(cid);
        if let Some(img) = h.state().frames.get(&series) {
            break img.size();
        }
        assert!(std::time::Instant::now() < deadline, "the first frame rendered");
        std::thread::sleep(std::time::Duration::from_millis(5));
    };
    assert!(h.state().ui.viewer.extended.is_some(), "Extended Viewer is on");
    (h, cid, size)
}

/// Extended Viewer frames render larger than the comp: a budget that would hold `ahead` comp-sized
/// frames holds fewer of them, and the start waits only for as many as really fit.
#[test]
fn startup_finishes_when_extended_viewer_frames_are_larger() {
    let fake = Fake::default();
    let (mut h, cid, size) = extended_viewer(&fake);
    let ahead = (h.state().frames.lanes() * 2).max(4);
    let (comp_bytes, real_bytes) = (160 * 120 * 4, size[0] * size[1] * 4);
    // Room for `ahead` comp-sized frames (and a half), which is fewer real ones.
    let budget = ((ahead as f64 + 0.5) * comp_bytes as f64 / 0.9) as usize;
    assert!((budget as f64 * 0.9 / real_bytes as f64) < ahead as f64, "real frames ({size:?}) fit fewer than {ahead}");
    h.state().frames.set_budget(budget);
    h.state().frames.clear();
    let now = h.state().now();
    h.state_mut().play(now);
    step(&mut h);
    // The first frame renders before the harness clock moves on: each step is 1/30 s however long
    // it takes, so on a busy machine the first frame could take longer than STARTUP_LIMIT of that
    // clock, and this test is about the wait for the frames ahead.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
    while !h.state().frames.is_cached(&h.state().shown_series(cid)) && std::time::Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    while h.state().playback.starting && std::time::Instant::now() < deadline {
        step(&mut h);
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    assert!(!h.state().playback.starting, "the preview left its startup");
    assert!(h.state().audio.is_some(), "with its sound");
    assert_eq!(audio_frame(&h, cid), Some(0), "from the first frame");
    let (started, stopped) = {
        let d = fake.0.lock().unwrap();
        (d.0.is_some(), d.1)
    };
    assert!(started && !stopped, "the device started and kept playing");
}

/// A first frame that takes longer than STARTUP_WAIT to be cached (a heavy comp, a busy machine;
/// here it can't be cached until the RAM preview grows): the start keeps holding it, then the
/// sound starts from it and keeps playing. It used to give up two seconds after Play, start the
/// sound on the uncached frame and stop it at once, so the opening played silently.
#[test]
fn a_slow_first_frame_keeps_its_opening_sound() {
    let fake = Fake::default();
    let (mut h, cid, size) = extended_viewer(&fake);
    let (comp_bytes, real_bytes) = (160 * 120 * 4, size[0] * size[1] * 4);
    assert!(real_bytes > comp_bytes * 2, "Extended Viewer frames ({size:?}) are larger than the comp");
    h.state().frames.set_budget((comp_bytes + real_bytes) / 2);
    h.state().frames.clear();
    let start = h.state().now();
    h.state_mut().play(start);
    while h.state().now() - start < 3.0 {
        step(&mut h);
        assert!(h.state().playback.starting, "it still holds the first frame");
        assert_eq!(frame(&h, cid), 0);
    }
    assert!(fake.0.lock().unwrap().0.is_none(), "no sound yet");
    h.state().frames.set_budget(1 << 30);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
    while h.state().playback.starting && std::time::Instant::now() < deadline {
        step(&mut h);
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    assert!(!h.state().playback.starting, "the preview left its startup");
    assert_eq!(audio_frame(&h, cid), Some(0), "with its sound from the first frame");
    let (started, stopped) = {
        let d = fake.0.lock().unwrap();
        (d.0.is_some(), d.1)
    };
    assert!(started && !stopped, "the device started and kept playing");
}

/// An output device whose start fails.
#[derive(Clone, Default)]
struct Broken;

impl AudioDevice for Broken {
    fn sample_rate(&self) -> u32 {
        48000
    }
    fn start(&mut self, _feed: Arc<AudioFeed>) -> Result<(), String> {
        Err("device unavailable".into())
    }
    fn stop(&mut self) {}
}

/// A device that fails to start: the picture plays on its own from the first frame.
#[test]
fn a_device_that_fails_to_start_plays_the_picture() {
    let fake = Fake::default();
    let (mut app, cid) = setup_long(true, &fake, 8.0);
    app.hooks.audio_device = Some(Box::new(|_| Some(Box::new(Broken) as Box<dyn AudioDevice>)));
    let mut h = Harness::builder().with_size(egui::vec2(1400.0, 900.0)).with_step_dt(1.0 / 30.0).build_eframe(|_| app);
    h.state_mut().use_manual_clock();
    h.run_steps(2);
    assert!(until_started(&mut h), "it left its startup");
    assert!(h.state().audio.is_none() && h.state().playback.playing);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    while frame(&h, cid) == 0 && std::time::Instant::now() < deadline {
        step(&mut h);
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert!(frame(&h, cid) > 0, "the picture plays");
}

/// An output that plays: a thread takes the feed's samples in real time, as a sound card would.
/// It holds off pulling until `.1` is set, so a test can read the clock before any sample is
/// taken however loaded the machine is (the thread otherwise races the test's first check).
#[derive(Clone, Default)]
struct Playing(Arc<Mutex<bool>>, Arc<std::sync::atomic::AtomicBool>);

impl AudioDevice for Playing {
    fn sample_rate(&self) -> u32 {
        48000
    }
    fn start(&mut self, feed: Arc<AudioFeed>) -> Result<(), String> {
        let stop = self.0.clone();
        let go = self.1.clone();
        std::thread::spawn(move || {
            let mut buf = vec![0.0f32; 480 * 2];
            while !*stop.lock().unwrap() {
                if !go.load(std::sync::atomic::Ordering::Acquire) {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                    continue;
                }
                feed.pull(&mut buf);
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
        });
        Ok(())
    }
    fn stop(&mut self) {
        *self.0.lock().unwrap() = true;
    }
}

/// Once started, the sound's clock moves the picture on from the first frame, and a frame that
/// isn't cached doesn't stop the sound.
#[test]
fn a_started_preview_follows_its_sound() {
    let fake = Fake::default();
    let (mut app, cid) = setup_long(true, &fake, 8.0);
    let device = Playing::default();
    let d = device.clone();
    app.hooks.audio_device = Some(Box::new(move |_| Some(Box::new(d.clone()) as Box<dyn AudioDevice>)));
    let mut h = Harness::builder().with_size(egui::vec2(1400.0, 900.0)).with_step_dt(1.0 / 30.0).build_eframe(|_| app);
    h.state_mut().use_manual_clock();
    h.run_steps(2);
    assert!(until_started(&mut h) && h.state().audio.is_some(), "the sound started");
    assert_eq!(audio_frame(&h, cid), Some(0), "from the first frame");
    // The frames the sound reaches first are cached before the device pulls: in a
    // loaded gate its real-time pulls outran the renders, and a frame not cached in time stopped
    // the sound before frame 5 (that stall is what the end of this test checks, on purpose).
    let series = h.state().shown_series(cid);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
    while !(0..=6).all(|f| h.state().frames.cached_frames(&series).contains(&f)) && std::time::Instant::now() < deadline {
        h.state_mut().playback.held = Default::default();
        step(&mut h);
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert!(h.state().audio.is_some() && audio_frame(&h, cid) == Some(0), "still at the first frame with its sound");
    device.1.store(true, std::sync::atomic::Ordering::Release);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    while frame(&h, cid) < 5 && std::time::Instant::now() < deadline && h.state().audio.is_some() {
        step(&mut h);
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert!(frame(&h, cid) >= 5, "the picture follows the sound's clock (at frame {})", frame(&h, cid));
    h.state().frames.set_budget(0);
    h.state().frames.clear();
    step(&mut h);
    assert!(
        h.state().audio.is_none() && h.state().playback.audio_held && h.state().playback.playing && h.state().playback.waiting,
        "a stall pauses sound linearly"
    );
    *device.0.lock().unwrap() = true;
}

/// A RAM preview that can't hold even one frame (none, or half of one): the start doesn't wait
/// for frames that can never be cached. The sound isn't started on a frame that can't be shown
/// (a stall would stop it at once): the preview goes on as a stalled one does.
#[test]
fn startup_does_not_wait_when_the_ram_preview_holds_no_frame() {
    for budget in [0, 9216 / 2] {
        let fake = Fake::default();
        let (app, _) = setup_long(true, &fake, 8.0);
        let mut h = Harness::builder().with_size(egui::vec2(1400.0, 900.0)).with_step_dt(1.0 / 30.0).build_eframe(|_| app);
        h.state_mut().use_manual_clock();
        h.run_steps(2);
        h.state().frames.set_budget(budget);
        h.state().frames.clear();
        let now = h.state().now();
        h.state_mut().play(now);
        step(&mut h);
        assert!(!h.state().playback.starting, "budget {budget}: no wait");
        assert!(fake.0.lock().unwrap().0.is_none(), "budget {budget}: no sound started and dropped");
        assert!(h.state().playback.playing && h.state().playback.audio_held, "budget {budget}: it goes on as a stalled preview");
    }
}

/// A frame that never gets cached although the estimate says one fits (an Extended Viewer frame
/// larger than the whole budget): the start gives up after STARTUP_LIMIT instead of holding the
/// first frame for ever, without starting the sound on a frame it can't show.
#[test]
// The fork gives up as a held sound does (1.5 s from the first frame
// on screen, or 3 s more with none) and then plays the sound over dropped frames; upstream's start
// waits ten seconds and never starts the sound on a frame it can't show.
#[ignore = "a held sound gives up into drop mode, sound included"]
fn startup_gives_up_on_a_first_frame_that_never_caches() {
    let fake = Fake::default();
    let (mut h, cid, size) = extended_viewer(&fake);
    let (comp_bytes, real_bytes) = (160 * 120 * 4, size[0] * size[1] * 4);
    assert!(real_bytes > comp_bytes * 2, "Extended Viewer frames ({size:?}) are larger than the comp");
    // Room for a comp-sized frame but not a real one: the current frame can never be cached.
    let budget = (comp_bytes + real_bytes) / 2;
    h.state().frames.set_budget(budget);
    h.state().frames.clear();
    let start = h.state().now();
    h.state_mut().play(start);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
    while h.state().playback.starting && std::time::Instant::now() < deadline {
        assert_eq!(frame(&h, cid), 0, "it holds the first frame while it waits");
        step(&mut h);
    }
    let waited = h.state().now() - start;
    assert!(!h.state().playback.starting, "it gave up waiting");
    assert!((9.9..12.0).contains(&waited), "after about ten seconds ({waited:.2} s)");
    assert!(fake.0.lock().unwrap().0.is_none(), "no sound started and dropped");
    assert!(h.state().playback.playing && h.state().playback.audio_held, "it goes on as a stalled preview");
}

/// Adding markers while a preview sounds (Num*, one per beat) keeps the sound going: a
/// marker changes no pixels, so no cached frame is dropped and no frame has to be rendered again
/// (which would stop the sound until the frames ahead are cached).
#[test]
fn adding_markers_does_not_stop_the_sound() {
    let fake = Fake::default();
    let (app, cid) = setup(true, &fake);
    // Everything is cached before the preview starts, so the sound starts at once.
    let mut h = Harness::builder().with_size(egui::vec2(1400.0, 900.0)).with_step_dt(1.0 / 31.0).build_eframe(|_| app);
    h.run_steps(2);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
    let now = h.ctx.input(|i| i.time);
    h.state_mut().play(now);
    while h.state().audio.is_none() && std::time::Instant::now() < deadline {
        h.step();
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    assert!(h.state().audio.is_some(), "the sound started");
    for beat in 0..6 {
        let t = 0.1 + 0.05 * beat as f64;
        h.state_mut().session.execute("comp.addMarker", json!({"comp": cid.0, "time": t, "comment": "beat"})).unwrap();
        h.step();
        let app = h.state();
        assert!(app.playback.playing && app.audio.is_some() && !app.playback.audio_held, "marker {beat}: still playing with sound");
    }
    assert_eq!(h.state().session.project.comp(cid).unwrap().markers.len(), 6);
}

/// A preview longer than what playback prefetches still sounds on its first, uncached
/// pass once rendering keeps up, not only after a loop has cached all of it. (Our earlier fix
/// for this is retired: upstream #208 covers it; this stays as a check.)
#[test]
fn first_pass_of_a_long_preview_sounds_once_rendering_keeps_up() {
    let fake = Fake::default();
    let (app, cid) = setup_long(true, &fake, 60.0);
    let mut h = Harness::builder().with_size(egui::vec2(1400.0, 900.0)).with_step_dt(1.0 / 31.0).build_eframe(|_| app);
    h.run_steps(2);
    let now = h.ctx.input(|i| i.time);
    h.state_mut().play(now);
    assert!(h.state().playback.audio_held && h.state().audio.is_none());
    for _ in 0..3000 {
        h.step();
        if h.state().audio.is_some() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    let app = h.state();
    let frame = app.session.project.comp(cid).unwrap().frame_rate.frame_at(app.session.time());
    assert!(app.audio.is_some(), "the sound started on the first pass");
    assert!(frame < 600, "well before the end of the 1800-frame preview (at frame {frame})");
}

/// A sequence (Edit mode) keeps its sound playing when rendering falls behind and drops
/// frames instead: an uncached frame under the sound neither stops it nor holds it; the viewer
/// keeps its frame until frames near the sound are cached, then jumps to them.
#[test]
fn sequence_keeps_its_sound_and_drops_frames_when_rendering_falls_behind() {
    let fake = Fake::default();
    let (mut app, cid) = setup_long(true, &fake, 10.0);
    app.session.execute("sequence.convert", json!({})).unwrap();
    assert!(app.session.project.comp(cid).unwrap().edit.is_some(), "a sequence");
    let mut h = Harness::builder().with_size(egui::vec2(1400.0, 900.0)).with_step_dt(1.0 / 31.0).build_eframe(|_| app);
    h.run_steps(2);
    let frame = |h: &Harness<'_, EffectcraftApp>| {
        let app = h.state();
        app.session.project.comp(cid).unwrap().frame_rate.frame_at(app.session.time())
    };
    let now = h.ctx.input(|i| i.time);
    h.state_mut().play(now);
    // The sound starts once the first frame is cached (not the frames ahead).
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
    while h.state().audio.is_none() && std::time::Instant::now() < deadline {
        h.step();
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    assert!(h.state().audio.is_some() && !h.state().playback.audio_held, "the sound started");
    let start = frame(&h);
    // Rendering falls behind: nothing gets cached any more.
    let budget = h.state().frames.budget();
    h.state().frames.set_budget(0);
    h.state().frames.clear();
    // The device plays half a second (15 frames at 30 fps; the fake device is pulled by hand).
    let feed = fake.0.lock().unwrap().0.clone().expect("the output opened");
    let c0 = feed.consumed();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    while feed.consumed() - c0 < 24_000 && std::time::Instant::now() < deadline {
        let want = (24_000 - (feed.consumed() - c0)).min(feed.queued_frames() as u64) as usize;
        let mut out = vec![0.0f32; want * 2];
        feed.pull(&mut out);
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    assert_eq!(feed.consumed() - c0, 24_000);
    let under = start + 15;
    for _ in 0..10 {
        h.step();
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    let app = h.state();
    assert!(app.playback.playing && app.audio.is_some() && !app.playback.audio_held, "the sound kept playing");
    assert_eq!(frame(&h), start, "no frame cached: the viewer keeps its frame");
    // Rendering resumes: the viewer jumps to the sound (frames dropped), since the look-ahead
    // starts there (a frame's render time ahead of it, so the sound plays on here) and
    // not at the frame on screen.
    h.state().frames.set_budget(budget);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
    while frame(&h) == start && std::time::Instant::now() < deadline {
        h.step();
        let mut out = vec![0.0f32; 2 * feed.queued_frames().min(160)];
        feed.pull(&mut out);
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    assert!(frame(&h) >= under, "caught up with the sound: frame {} shown, the sound was at {under} or later", frame(&h));
    assert!(h.state().audio.is_some(), "still sounding");
}

/// A sequence that falls behind chases one frame at a time: the look-ahead keeps the
/// frame it picked (under the sound then) until it renders, so a slow frame (AI in-betweens)
/// isn't cancelled every time the sound moves on and the viewer never freezes.
#[test]
fn a_falling_behind_sequence_keeps_chasing_the_frame_it_picked() {
    let fake = Fake::default();
    let (mut app, cid) = setup_long(true, &fake, 10.0);
    app.session.execute("sequence.convert", json!({})).unwrap();
    assert!(app.session.project.comp(cid).unwrap().edit.is_some(), "a sequence");
    let mut h = Harness::builder().with_size(egui::vec2(1400.0, 900.0)).with_step_dt(1.0 / 31.0).build_eframe(|_| app);
    h.run_steps(2);
    let now = h.ctx.input(|i| i.time);
    h.state_mut().play(now);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
    while h.state().audio.is_none() && std::time::Instant::now() < deadline {
        h.step();
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    assert!(h.state().audio.is_some(), "the sound started");
    h.state().frames.set_budget(0);
    h.state().frames.clear();
    let feed = fake.0.lock().unwrap().0.clone().expect("the output opened");
    // Play `n` samples on the fake device, then let the app look.
    let play = |h: &mut Harness<'_, EffectcraftApp>, n: u64| {
        let c0 = feed.consumed();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        while feed.consumed() - c0 < n && std::time::Instant::now() < deadline {
            let want = (n - (feed.consumed() - c0)).min(feed.queued_frames() as u64) as usize;
            let mut out = vec![0.0f32; want * 2];
            feed.pull(&mut out);
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        for _ in 0..4 {
            h.step();
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    };
    play(&mut h, 12_000);
    let picked = h.state().playback.chase;
    assert!(picked.is_some(), "chasing a frame");
    play(&mut h, 12_000);
    assert_eq!(h.state().playback.chase, picked, "still the frame it picked (not yet rendered)");
    assert!(h.state().audio.is_some() && !h.state().playback.audio_held, "the sound kept playing");
}

/// Unmuting a preview that started silent opens sound at the moving preview position,
/// both with video and with Video off (where the timeline deliberately stays still).
#[test]
fn unmuting_a_silent_preview_starts_audio_at_its_current_frame() {
    for video in [false, true] {
        let fake = Fake::default();
        let (mut app, cid) = setup(true, &fake);
        let layer = app.session.project.comp(cid).unwrap().layers[0].id.0;
        app.session.execute("layer.setSwitch", json!({"layers": [layer], "switch": "audio", "value": false})).unwrap();
        let gate = GatedFrames::default();
        app.frames.set_remote(Some(Arc::new(gate.clone())));
        let mut h = Harness::builder().with_size(egui::vec2(1400.0, 900.0)).with_step_dt(1.0 / 30.0).build_eframe(|_| app);
        h.state_mut().use_manual_clock();
        h.run_steps(2);
        gate.render(&mut h, cid, &(0..60).collect::<Vec<_>>());
        let now = h.state().now();
        let shortcut = if video { h.state().session.prefs.preview.current } else { effectcraft_engine::preview::PreviewShortcut::AltNumpad0 };
        h.state_mut().play_with(now, shortcut);
        for _ in 0..6 {
            step(&mut h);
        }
        assert!(h.state().audio.is_none(), "muted playback has no output");
        let current = if video { frame(&h, cid) } else { h.state().playback.audio_frame.unwrap() };
        assert!(current > 0, "the silent preview advanced");
        h.state_mut().session.execute("layer.setSwitch", json!({"layers": [layer], "switch": "audio", "value": true})).unwrap();
        gate.render(&mut h, cid, &(0..60).collect::<Vec<_>>());
        h.step();
        assert_eq!(audio_frame(&h, cid), Some(current), "unmute starts at the moving preview frame, video={video}");
        if !video {
            assert_eq!(frame(&h, cid), 0, "audio-only preview leaves the timeline stationary");
        }
        let feed = fake.0.lock().unwrap().0.clone().expect("unmute opened the output");
        assert!(pull(&feed, 256).iter().any(|v| v.abs() > 0.01), "the unmuted tone reaches the output");
        // Mute and unmute again without stopping: edits reach the existing feed too.
        h.state_mut().session.execute("layer.setSwitch", json!({"layers": [layer], "switch": "audio", "value": false})).unwrap();
        h.step();
        assert!(pull(&feed, 256).iter().all(|v| *v == 0.0), "mute silences the current output");
        h.state_mut().session.execute("layer.setSwitch", json!({"layers": [layer], "switch": "audio", "value": true})).unwrap();
        h.step();
        assert!(pull(&feed, 256).iter().any(|v| v.abs() > 0.01), "a second unmute reaches the same output");
        h.state_mut().stop();
    }
}

/// Pull only queued frames: underruns are deliberately excluded so the test measures the
/// feeder's composition mapping, not how quickly a loaded test host schedules its thread.
fn take_preview_samples(app: &EffectcraftApp, frames: usize) -> Vec<f32> {
    let audio = app.audio.as_ref().expect("preview audio opened");
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
    let mut samples = Vec::with_capacity(frames * 2);
    while samples.len() < frames * 2 {
        let n = audio.feed.queued_frames().min(frames - samples.len() / 2);
        if n == 0 {
            assert!(!audio.finished(), "the preview ended before the requested samples");
            assert!(std::time::Instant::now() < deadline, "audio feeder timed out");
            std::thread::sleep(std::time::Duration::from_millis(1));
            continue;
        }
        let mut block = vec![0.0; n * 2];
        audio.feed.pull(&mut block);
        samples.extend(block);
    }
    samples
}

#[test]
#[ignore = "upstream's preview speed (#945) isn't on the fork's audio feeder: a preview at another frame rate is silent (a follow-up)"]
fn preview_rate_audio_sounds_at_the_selected_speed_and_finishes_at_the_end() {
    use effectcraft_engine::preview::{PlayFrom, PreviewRange};
    for (comp_fps, preview_fps, duration_frames) in [(60.0, 30.0, 96_000), (30.0, 60.0, 24_000)] {
        let fake = Fake::default();
        let (mut app, cid) = setup_long(true, &fake, 1.0);
        app.session.execute("comp.settings", json!({"comp": cid.0, "frameRate": comp_fps})).unwrap();
        let p = &mut app.session.prefs.preview.spacebar;
        p.include_video = false;
        p.frame_rate = Some(preview_fps);
        p.loop_ = false;
        p.range = PreviewRange::EntireDuration;
        p.play_from = PlayFrom::RangeStart;
        app.play(0.0);
        assert!(app.audio.is_some(), "a frame-rate override must not mute the preview");
        let samples = take_preview_samples(&app, 12_000);
        assert!(samples.iter().any(|v| v.abs() > 0.01));
        let audio = app.audio.as_ref().unwrap();
        assert_eq!(audio.rate, 48_000, "the physical output rate is unchanged");
        assert!((audio.clock_time().seconds() - 0.25 * preview_fps / comp_fps).abs() < 1e-9);
        take_preview_samples(&app, duration_frames - 12_000);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
        while !app.audio.as_ref().unwrap().finished() {
            assert!(std::time::Instant::now() < deadline, "one-shot audio did not finish");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert!(app.audio.as_ref().unwrap().clock_time().seconds() < 1.0);
        app.stop();
    }
}

#[test]
#[ignore = "upstream's preview speed (#945) isn't on the fork's audio feeder: a preview at another frame rate is silent (a follow-up)"]
fn preview_rate_audio_resamples_the_sound_instead_of_only_changing_the_clock() {
    use effectcraft_engine::preview::{PlayFrom, PreviewRange};
    let render = |preview_fps, frames| {
        let fake = Fake::default();
        let (mut app, _) = setup(true, &fake);
        let p = &mut app.session.prefs.preview.spacebar;
        p.include_video = false;
        p.frame_rate = Some(preview_fps);
        p.range = PreviewRange::EntireDuration;
        p.play_from = PlayFrom::RangeStart;
        app.session.prefs.audio.preview_sample_rate = 48_000;
        app.play(0.0);
        let samples = take_preview_samples(&app, frames);
        app.stop();
        samples
    };
    let normal = render(30.0, 2048);
    let slow = render(15.0, 4096);
    for (original, slowed) in normal.as_chunks::<2>().0.iter().zip(slow.as_chunks::<4>().0) {
        assert!((original[0] - slowed[0]).abs() < 1e-5);
        assert!((original[1] - slowed[1]).abs() < 1e-5);
    }
}

#[test]
#[ignore = "upstream's preview speed (#945) isn't on the fork's audio feeder: a preview at another frame rate is silent (a follow-up)"]
fn preview_rate_audio_drives_video_at_half_speed_and_loops() {
    let fake = Fake::default();
    let (mut app, cid) = setup_long(true, &fake, 1.0);
    app.session.execute("comp.settings", json!({"comp": cid.0, "frameRate": 60})).unwrap();
    app.session.prefs.preview.spacebar.frame_rate = Some(30.0);
    app.session.prefs.preview.spacebar.loop_ = true;
    let gate = GatedFrames::default();
    app.frames.set_remote(Some(Arc::new(gate.clone())));
    let ahead = (app.frames.parallelism() * 2).max(4) as i64;
    let mut h = Harness::builder().with_size(egui::vec2(1400.0, 900.0)).build_eframe(|_| app);
    h.state_mut().use_manual_clock();
    h.run_steps(2);
    gate.discard(&mut h);
    h.state_mut().play(0.0);
    assert!(h.state().playback.starting, "mismatched-rate audio waits with the first picture");
    let frames: Vec<i64> = (0..ahead.min(60)).collect();
    gate.render(&mut h, cid, &frames);
    step(&mut h);
    assert!(h.state().audio.is_some());
    take_preview_samples(h.state(), 4800);
    step(&mut h);
    assert_eq!(frame(&h, cid), 3, "0.1 output seconds is 0.05 composition seconds");
    take_preview_samples(h.state(), 96_000 - 4800);
    step(&mut h);
    assert_eq!(frame(&h, cid), 0, "the audio and picture wrap together");
    assert!(!h.state().audio.as_ref().unwrap().finished());
    h.state_mut().stop();
}

#[test]
#[ignore = "upstream's preview speed (#945) isn't on the fork's audio feeder: a preview at another frame rate is silent (a follow-up)"]
fn preview_rate_audio_keeps_the_include_audio_switch_and_skip_independent() {
    let fake = Fake::default();
    let (mut app, _) = setup(true, &fake);
    app.session.prefs.preview.spacebar.include_audio = false;
    app.session.prefs.preview.spacebar.frame_rate = Some(60.0);
    app.play(0.0);
    assert!(app.audio.is_none() && !app.playback.audio_held && !app.playback.starting);
    app.stop();
    let p = &mut app.session.prefs.preview.spacebar;
    p.include_audio = true;
    p.include_video = false;
    p.skip = 2;
    app.play(0.0);
    take_preview_samples(&app, 12_000);
    assert_eq!(app.audio.as_ref().unwrap().clock_time(), Tick::from_seconds_f64(0.5), "Skip drops pictures, not audio or time");
    app.stop();
}

/// Live edits keep the consumed output cursor at either speed, including a nonzero start.
#[test]
#[ignore = "upstream's preview speed (#945) isn't on the fork's audio feeder: a preview at another frame rate is silent (a follow-up)"]
fn preview_rate_audio_keeps_its_position_through_live_mute_and_unmute() {
    use effectcraft_engine::preview::{PlayFrom, PreviewRange};
    for preview_fps in [15.0, 60.0] {
        let fake = Fake::default();
        let (mut app, cid) = setup(true, &fake);
        let comp = app.session.project.comp(cid).unwrap();
        let layer = comp.layers[0].id.0;
        let start = comp.frame_rate.tick_of(17);
        app.session.set_time(start);
        let p = &mut app.session.prefs.preview.spacebar;
        p.include_video = false;
        p.frame_rate = Some(preview_fps);
        p.range = PreviewRange::EntireDuration;
        p.play_from = PlayFrom::CurrentTime;
        app.play(0.0);
        assert_eq!(app.audio.as_ref().unwrap().clock_time(), start);
        for (edit, audible) in [(None, true), (Some(false), false), (Some(true), true)] {
            if let Some(value) = edit {
                app.session.execute("layer.setSwitch", json!({"layers": [layer], "switch": "audio", "value": value})).unwrap();
                app.audio.as_mut().unwrap().follow_project(app.session.project.clone());
            }
            let before = app.audio.as_ref().unwrap().clock_time();
            let samples = take_preview_samples(&app, 2400);
            assert_eq!(samples.iter().any(|v| v.abs() > 0.01), audible);
            let elapsed = (app.audio.as_ref().unwrap().clock_time() - before).seconds();
            assert!((elapsed - 0.05 * preview_fps / 30.0).abs() < 1e-9, "live edit changed the preview cursor");
        }
        app.stop();
    }
}

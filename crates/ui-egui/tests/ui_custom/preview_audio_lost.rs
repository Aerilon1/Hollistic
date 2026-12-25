//! A preview's output device goes away mid-preview (headphones unplugged, a device
//! that stops calling back): the preview says so on the status line and plays on, silent, on the
//! wall clock. Before, the clock followed the device's pulls, so picture and playhead froze with
//! `playing` on until Stop.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use effectcraft_engine::Session;
use effectcraft_engine::color::Label;
use effectcraft_engine::project::{Footage, FootageKind, ItemId, ItemKind, LayerSource, build};
use effectcraft_engine::render::{FootageSource, Image};
use effectcraft_engine::time::{FrameRate, Tick};
use effectcraft_ui_egui::EffectcraftApp;
use effectcraft_ui_egui::audio::{AudioDevice, AudioFeed, DEVICE_LOST_MS};
use egui_kittest::Harness;
use serde_json::json;

/// Video frames at once, a tone for sound.
struct Clip;

impl FootageSource for Clip {
    fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<Image>> {
        Some(Arc::new(Image::new(64, 36)))
    }
    fn audio(&self, _: ItemId, _: &Footage, t: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        let j0 = t.to_units_floor(i64::from(rate));
        Some((0..frames as i64).flat_map(|i| [0.3 * ((j0 + i) as f32 * 0.03).sin(); 2]).collect())
    }
}

/// An output the test plays by hand ([`Fake::play`]); `failed` is what it reports.
#[derive(Clone, Default)]
struct Fake {
    feed: Arc<Mutex<Option<Arc<AudioFeed>>>>,
    failed: Arc<Mutex<Option<String>>>,
    /// The device takes samples (cleared: it stopped calling back).
    pulling: Arc<AtomicBool>,
}

impl Fake {
    /// One UI frame's worth (1/30 s at 48 kHz) of the queue, while it pulls.
    fn play(&self) {
        if !self.pulling.load(Ordering::Relaxed) {
            return;
        }
        if let Some(feed) = self.feed.lock().unwrap().clone() {
            let n = feed.queued_frames().min(1_600);
            feed.pull(&mut vec![0.0f32; n * 2]);
        }
    }
}

impl AudioDevice for Fake {
    fn sample_rate(&self) -> u32 {
        48_000
    }
    fn start(&mut self, feed: Arc<AudioFeed>) -> Result<(), String> {
        *self.feed.lock().unwrap() = Some(feed);
        Ok(())
    }
    fn stop(&mut self) {}
    fn failed(&self) -> Option<String> {
        self.failed.lock().unwrap().clone()
    }
}

/// A 64 × 36, 30 fps comp of 4 s holding the clip (video and sound), played into `fake`.
fn harness(fake: &Fake) -> Harness<'static, EffectcraftApp> {
    let secs = 4.0;
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "P", "width": 64, "height": 36, "frameRate": 30, "duration": secs})).unwrap();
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
    s.footage = Arc::new(Clip);
    let mut app = EffectcraftApp::new(s);
    app.use_manual_clock();
    let fake = fake.clone();
    fake.pulling.store(true, Ordering::Relaxed);
    app.hooks.audio_device = Some(Box::new(move |_| Some(Box::new(fake.clone()) as Box<dyn AudioDevice>)));
    let mut h = Harness::builder().with_size(egui::vec2(1400.0, 900.0)).with_step_dt(1.0 / 30.0).build_eframe(|_| app);
    h.run_steps(2);
    h
}

/// One UI frame: the device plays its share, the app's manual clock moves by the frame's step.
fn tick(h: &mut Harness<'_, EffectcraftApp>, fake: &Fake) {
    fake.play();
    let before = h.ctx.input(|i| i.time);
    h.step();
    let dt = h.ctx.input(|i| i.time) - before;
    h.state_mut().clock_mut().advance(dt);
    std::thread::sleep(Duration::from_millis(5));
}

/// Play until the sound runs and the playhead has moved on it.
fn playing_with_sound(h: &mut Harness<'_, EffectcraftApp>, fake: &Fake) -> Tick {
    let now = h.state().now();
    h.state_mut().play(now);
    for _ in 0..600 {
        tick(h, fake);
        if h.state().audio.is_some() && h.state().session.time() > Tick::from_seconds_f64(0.2) {
            return h.state().session.time();
        }
    }
    panic!("the preview never played with sound: audio {}, at {:?}", h.state().audio.is_some(), h.state().session.time());
}

/// After the sound is gone: the playhead goes on (the wall clock), still playing.
fn plays_on(h: &mut Harness<'_, EffectcraftApp>, fake: &Fake) {
    let at = h.state().session.time();
    for _ in 0..15 {
        tick(h, fake);
    }
    assert!(h.state().playback.playing, "still playing");
    assert!(h.state().audio.is_none(), "no sound restarted on the lost device");
    let later = h.state().session.time();
    assert!(later.seconds() - at.seconds() > 0.3, "the playhead went on: {:.3} s → {:.3} s", at.seconds(), later.seconds());
}

/// The device reports that it is gone (cpal's error callback): the status names it, the sound is
/// dropped and the preview plays on.
#[test]
fn an_output_that_reports_it_is_gone_leaves_the_preview_playing_and_says_so() {
    let _turn = crate::common::turn();
    let fake = Fake::default();
    let mut h = harness(&fake);
    playing_with_sound(&mut h, &fake);
    fake.pulling.store(false, Ordering::Relaxed);
    *fake.failed.lock().unwrap() = Some("the audio output \"Headphones (USB)\" is no longer available (unplugged or switched off)".into());
    tick(&mut h, &fake);
    assert!(h.state().audio.is_none(), "the sound was dropped");
    let status = h.state().ui.status.clone();
    assert!(status.contains("Headphones (USB)") && status.contains("without sound"), "{status}");
    plays_on(&mut h, &fake);
}

/// A device that just stops calling back (cpal waits for it forever, no error comes): after
/// [`DEVICE_LOST_MS`] without a pull the preview takes it as gone.
#[test]
fn an_output_that_stops_pulling_trips_the_watchdog_and_the_preview_plays_on() {
    let _turn = crate::common::turn();
    let fake = Fake::default();
    let mut h = harness(&fake);
    let at = playing_with_sound(&mut h, &fake);
    fake.pulling.store(false, Ordering::Relaxed);
    let stopped = Instant::now();
    let mut lost = None;
    for _ in 0..1_000 {
        tick(&mut h, &fake);
        if h.state().audio.is_none() {
            lost = Some(stopped.elapsed());
            break;
        }
    }
    let lost = lost.expect("the watchdog dropped the sound");
    assert!(lost >= Duration::from_millis(DEVICE_LOST_MS), "not before {DEVICE_LOST_MS} ms: {lost:?}");
    let status = h.state().ui.status.clone();
    assert!(status.contains("stopped responding"), "{status}");
    // Frozen until then (the clock follows the pulls), then on again.
    assert!(h.state().session.time().seconds() - at.seconds() < 0.2, "the playhead waited for the device");
    plays_on(&mut h, &fake);
}

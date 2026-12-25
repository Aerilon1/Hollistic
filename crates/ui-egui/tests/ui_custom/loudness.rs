//! The Audio panel's loudness section (readouts, Reset, Analyze Composition), the
//! `audio.meter` command, and the Edit view's master meter, driven with real events (egui_kittest).
//! The audio output is a fake device the test drains itself, like a device callback would.

use std::sync::{Arc, Mutex};

use effectcraft_engine::Session;
use effectcraft_engine::effects::loudness::LoudnessMeter;
use effectcraft_engine::project::ItemId;
use effectcraft_engine::time::Tick;
use effectcraft_ui_egui::EffectcraftApp;
use effectcraft_ui_egui::audio::{AudioDevice, AudioFeed, AudioPlayback};
use effectcraft_ui_egui::dock::PanelKind;
use egui::{Event, Modifiers, Pos2, Rect, pos2, vec2};
use egui_kittest::Harness;
use serde_json::{Value, json};

/// The preview meter's snapshot (`audio.meter`) is shared by the whole process, and rendering
/// tests crash when they run side by side: one test at a time.
fn serial() -> std::sync::MutexGuard<'static, ()> {
    crate::common::turn()
}

/// An output that hands over the feed it is given; the test plays the device.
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

/// A 20 s comp whose solid sounds a tone; the Audio panel maximized so every part of the
/// loudness section has room.
fn audio_harness() -> (Harness<'static, EffectcraftApp>, ItemId) {
    audio_harness_sized(vec2(1600.0, 1000.0))
}

fn audio_harness_sized(size: egui::Vec2) -> (Harness<'static, EffectcraftApp>, ItemId) {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Tone", "width": 64, "height": 36, "frameRate": 30, "duration": 20})).unwrap();
    let cid = s.active_comp_id().unwrap();
    let l = s.execute("layer.newSolid", json!({"color": "#808080"})).unwrap()["layer"].as_u64().unwrap();
    s.execute("effect.apply", json!({"layers": [l], "effect": "ec.audio.tone"})).unwrap();
    s.execute("layer.setSwitch", json!({"layers": [l], "switch": "audio", "value": true})).unwrap();
    let mut h = Harness::builder().with_size(size).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(3);
    h.state_mut().show_panel(PanelKind::Audio);
    h.state_mut().ui.maximized = Some(PanelKind::Audio);
    h.run_steps(3);
    (h, cid)
}

fn rect(h: &Harness<'_, EffectcraftApp>, id: &str) -> Rect {
    let e = h.state().auto.find(id).unwrap_or_else(|| panic!("no {id}")).clone();
    Rect::from_min_size(pos2(e.rect[0], e.rect[1]), vec2(e.rect[2], e.rect[3]))
}

fn label(h: &Harness<'_, EffectcraftApp>, id: &str) -> String {
    h.state().auto.find(id).unwrap_or_else(|| panic!("no {id}")).label.clone()
}

fn click(h: &mut Harness<'_, EffectcraftApp>, at: Pos2) {
    h.event(Event::PointerMoved(at));
    h.step();
    h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.step();
    h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(2);
}

/// The number at the start of a readout label ("-23.0 LUFS").
fn number(text: &str) -> f64 {
    text.split_whitespace().next().and_then(|n| n.parse().ok()).unwrap_or_else(|| panic!("no number in {text:?}"))
}

#[test]
fn the_audio_panel_shows_what_the_preview_plays_and_reset_clears_it() {
    let _one_at_a_time = serial();
    let (mut h, cid) = audio_harness();
    let fake = Fake::default();
    let src = h.state().render_source();
    let playback =
        AudioPlayback::start(Box::new(fake.clone()), src, cid, Tick::ZERO, Tick::ZERO, Tick::from_seconds_f64(20.0), true, 0, 1.0).expect("the preview starts");
    h.state_mut().audio = Some(playback);
    let feed = fake.0.lock().unwrap().clone().expect("the output opened");

    // Play the device: take what the feeder pushed, a frame's worth per step, for 1.5 s.
    let mut heard: Vec<f32> = Vec::new();
    let started = std::time::Instant::now();
    while feed.consumed() < 72_000 {
        assert!(started.elapsed() < std::time::Duration::from_secs(60), "the feeder never delivered 1.5 s");
        let n = feed.queued_frames().min(1_600);
        if n > 0 {
            let mut buf = vec![0.0f32; n * 2];
            feed.pull(&mut buf);
            heard.extend_from_slice(&buf);
        }
        h.step();
        std::thread::sleep(std::time::Duration::from_millis(8));
    }
    h.run_steps(2);
    let mut want = LoudnessMeter::new(48_000, 2, false).unwrap();
    want.push(&heard);
    let want = want.snapshot().integrated.expect("the tone is audible");

    let shown = number(&label(&h, "audio.loudness.integrated"));
    assert!((shown - want).abs() < 0.25, "the panel reads {shown} LUFS, a meter over the same samples {want}");
    // (Short-term loudness needs a 3 s window: after 1.5 s it still reads "—".)
    for id in ["audio.loudness.momentary", "audio.loudness.truePeak"] {
        assert_ne!(label(&h, id), "—", "{id} has a value");
    }
    assert_eq!(label(&h, "audio.loudness.shortTerm"), "—", "no 3 s window yet");
    // The same snapshot through the command path.
    let m = h.state_mut().session.execute("audio.meter", json!({})).unwrap();
    let integrated = m["integrated"].as_f64().expect("audio.meter reports the integrated loudness");
    assert!((integrated - shown).abs() < 0.06, "audio.meter {integrated} against the panel {shown}");

    // Reset clears the measurement until the device has heard new audio.
    let at = rect(&h, "audio.loudness.reset").center();
    click(&mut h, at);
    h.run_steps(3);
    assert_eq!(label(&h, "audio.loudness.integrated"), "—");
    assert_eq!(label(&h, "audio.loudness.shortTerm"), "—");
    assert_eq!(h.state_mut().session.execute("audio.meter", json!({})).unwrap(), Value::Null);
}

#[test]
fn analyze_composition_measures_the_comp_and_goes_stale_after_an_edit() {
    let _one_at_a_time = serial();
    let (mut h, cid) = audio_harness();
    assert!(label(&h, "audio.loudness.last").starts_with("No analysis"), "{}", label(&h, "audio.loudness.last"));
    let at = rect(&h, "audio.loudness.analyze").center();
    click(&mut h, at);
    h.state_mut().session.wait_jobs();
    h.run_steps(3);
    let line = label(&h, "audio.loudness.last");
    assert!(line.starts_with("Analysis: I -"), "{line}");
    assert!(!line.contains("stale"), "{line}");
    // An edit makes the result stale.
    h.state_mut().session.execute("comp.settings", json!({"comp": cid.0, "duration": 21.0})).unwrap();
    h.run_steps(3);
    assert!(label(&h, "audio.loudness.last").contains("stale"), "{}", label(&h, "audio.loudness.last"));
}

/// The Edit view's master meter: a band under the track headers; the last track scrolls fully
/// above it; a click focuses the Audio panel.
#[test]
fn the_edit_view_master_meter_sits_under_the_track_headers() {
    let _one_at_a_time = serial();
    let mut s = Session::default();
    s.execute("project.setup", json!({"name": "Master", "width": 320, "height": 180, "frameRate": 30, "duration": 30})).unwrap();
    for _ in 0..24 {
        s.execute("tracks.add", json!({})).unwrap();
    }
    let mut h = Harness::builder().with_size(vec2(1600.0, 1000.0)).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(4);
    assert!(effectcraft_ui_egui::panels::edit_timeline::edit_view(h.state()));
    let area = rect(&h, "edit.timeline.area");
    let band = rect(&h, "edit.masterMeter");
    assert!((band.max.y - area.max.y).abs() < 1.0, "the band is at the bottom of the lane area: {band:?} / {area:?}");
    assert!(band.max.x <= area.min.x + 1.0, "in the header column: {band:?} / {area:?}");
    assert!(band.height() > 30.0 && band.height() < 60.0, "{band:?}");

    // Scroll to the bottom: the last track's header ends above the band.
    h.event(Event::PointerMoved(area.center()));
    for _ in 0..60 {
        h.event(Event::MouseWheel {
            unit: egui::MouseWheelUnit::Point,
            delta: vec2(0.0, -200.0),
            phase: egui::TouchPhase::Move,
            modifiers: Modifiers::NONE,
            source: egui::MouseWheelSource::Wheel,
        });
        h.run_steps(2);
    }
    h.run_steps(6); // the smoothed wheel settles
    let scroll = label(&h, "edit.timeline.vscroll");
    let (at, max) = scroll.split_once('/').map(|(a, b)| (a.parse::<f32>().unwrap(), b.parse::<f32>().unwrap())).unwrap();
    assert!(max > 0.0 && (max - at).abs() < 1.0, "scrolled to the end: {scroll}");
    let last = rect(&h, "edit.track.a.0");
    assert!(last.max.y <= band.min.y + 0.5, "the last track ({last:?}) is fully above the meter band ({band:?})");

    // A click opens the Audio panel.
    // Integration 17 — a notice in the bottom-left corner covers the band: with C: below
    // its free-space floor the cache budget's "Disk space is low" toast did (a machine state, the
    // click hit the toast). A stand-in notice pins it; dismissed as a user would, by clicking it.
    h.state_mut().ui.status = "Disk space is low: AI and audio caches stopped writing (C: 45.5 GB free)".into();
    h.run_steps(2);
    for _ in 0..3 {
        if h.state().auto.find("toast").is_none() {
            break;
        }
        let at = rect(&h, "toast").center();
        click(&mut h, at);
    }
    assert!(h.state().auto.find("toast").is_none(), "the corner notice is dismissed");
    h.state_mut().ui.focused = PanelKind::Timeline;
    click(&mut h, band.center());
    assert_eq!(h.state().ui.focused, PanelKind::Audio);
}

/// A queued Render Queue item of the comp with Output Module ▸ Loudness on shows
/// its target next to the integrated readout; Off (or a rendered item) shows nothing.
#[test]
fn the_audio_panel_shows_the_export_target_of_a_queued_item() {
    let _one_at_a_time = serial();
    let (mut h, cid) = audio_harness();
    assert!(h.state().auto.find("audio.loudness.exportHint").is_none(), "no queued item yet");
    let item = h.state_mut().session.execute("renderQueue.add", json!({"comp": cid.0, "format": "wav", "loudness": "streaming"})).unwrap()["item"].clone();
    h.run_steps(3);
    assert_eq!(label(&h, "audio.loudness.exportHint"), "export: normalised to -14 LUFS");
    let hint = rect(&h, "audio.loudness.exportHint");
    let i = rect(&h, "audio.loudness.integrated");
    assert!(hint.min.x >= i.min.x && hint.max.x <= i.max.x + 0.5 && (hint.center().y - i.center().y).abs() < 1.0, "next to I: {hint:?} / {i:?}");
    h.state_mut().session.execute("renderQueue.setOutputModule", json!({"item": item, "loudness": "off"})).unwrap();
    h.run_steps(3);
    assert!(h.state().auto.find("audio.loudness.exportHint").is_none(), "Off: no hint");
}

/// A short Audio panel (only the one-line readouts fit) still shows the last
/// analysis after Analyze Composition, so the result stays readable once the toast is gone.
#[test]
fn a_short_audio_panel_still_shows_the_last_analysis() {
    let _one_at_a_time = serial();
    let mut checked = 0;
    for height in [260.0, 280.0, 300.0, 320.0, 340.0, 360.0] {
        let (mut h, _cid) = audio_harness_sized(vec2(1600.0, height));
        // Only the compact layout has no Analyze button.
        if h.state().auto.find("audio.loudness.analyze").is_some() || h.state().auto.find("audio.loudness.momentary").is_none() {
            continue;
        }
        h.state_mut().session.execute("audio.analyzeLoudness", json!({})).unwrap();
        h.state_mut().session.wait_jobs();
        h.run_steps(3);
        let line = label(&h, "audio.loudness.last");
        assert!(line.starts_with("Analysis: I -"), "height {height}: {line}");
        checked += 1;
    }
    assert!(checked > 0, "no window height gave the compact layout");
}

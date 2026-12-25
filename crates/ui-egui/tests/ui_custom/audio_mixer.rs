//! Window ▸ Audio Mixer: a strip per audio track and the Master, faders and pan as
//! single undo steps, the "+" menu, mute / solo, FX slot reordering, the menu check mark, and the
//! meter reading a playing mix (egui_kittest).
//!
//! These draw the viewer: run them with `-- --test-threads=1`.

use std::sync::Arc;

use effectcraft_engine::Session;
use effectcraft_engine::project::audio_mix::AudioBus;
use effectcraft_engine::project::{Footage, FootageKind, ItemId, Layer, LayerId};
use effectcraft_engine::render::FootageSource;
use effectcraft_engine::time::{FrameRate, Tick};
use effectcraft_ui_egui::EffectcraftApp;
use effectcraft_ui_egui::audio::{AudioDevice, AudioFeed, AudioPlayback};
use effectcraft_ui_egui::dock::PanelKind;
use effectcraft_ui_egui::panels::audio_mixer::fader_pos;
use egui::{Event, Key, Modifiers, Pos2, Rect, pos2, vec2};
use egui_kittest::Harness;
use serde_json::json;

/// `*.wav`: 10 s of sound.
struct Media;
impl effectcraft_engine::Importer for Media {
    fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
        Ok(Footage {
            path: path.to_string(),
            kind: FootageKind::Audio,
            width: 64,
            height: 36,
            frame_rate: FrameRate::FPS_30,
            duration: Tick::from_seconds_f64(10.0),
            has_video: false,
            has_audio: true,
            loop_count: 1,
            ..Default::default()
        })
    }
}

/// A 60 s sequence with two audio tracks and a sound clip on each (both from 0 s), the Audio Mixer
/// docked.
fn harness() -> Harness<'static, EffectcraftApp> {
    let mut s = Session { importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Master", "width": 320, "height": 180, "frameRate": 30, "duration": 60, "videoTracks": 1, "audioTracks": 2}))
        .unwrap();
    let item = s.execute("file.import", json!({"paths": ["/m/voice.wav"]})).unwrap()["items"][0].as_u64().unwrap();
    s.execute("clip.add", json!({"item": item, "lane": 0, "time": 0})).unwrap();
    s.execute("clip.add", json!({"item": item, "lane": 1, "time": 0})).unwrap();
    s.execute("layer.select", json!({"layers": []})).unwrap();
    let mut app = EffectcraftApp::new(s);
    app.show_page(effectcraft_ui_egui::dock::Page::Mixer);
    let mut h = Harness::builder().with_size(vec2(1700.0, 1100.0)).build_eframe(|_| app);
    h.run_steps(5);
    h
}

fn rect(h: &Harness<'_, EffectcraftApp>, id: &str) -> Rect {
    let e = h.state().auto.find(id).unwrap_or_else(|| panic!("no {id}")).clone();
    Rect::from_min_size(pos2(e.rect[0], e.rect[1]), vec2(e.rect[2], e.rect[3]))
}

fn label(h: &Harness<'_, EffectcraftApp>, id: &str) -> String {
    h.state().auto.find(id).unwrap_or_else(|| panic!("no {id}")).label.clone()
}

fn undo_len(h: &Harness<'_, EffectcraftApp>) -> usize {
    h.state().session.history.undo.len()
}

fn click(h: &mut Harness<'_, EffectcraftApp>, at: Pos2) {
    h.event(Event::PointerMoved(at));
    h.step();
    h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.step();
    h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(2);
}

fn drag(h: &mut Harness<'_, EffectcraftApp>, from: Pos2, to: Pos2) {
    h.event(Event::PointerMoved(from));
    h.step();
    h.event(Event::PointerButton { pos: from, button: egui::PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.step();
    for k in 1..=12 {
        h.event(Event::PointerMoved(from + (to - from) * (k as f32 / 12.0)));
        h.step();
    }
    h.event(Event::PointerButton { pos: to, button: egui::PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(3);
}

fn menu_pick(h: &mut Harness<'_, EffectcraftApp>, labels: &[&str]) {
    for l in labels {
        egui_kittest::kittest::Queryable::query_by_label(h, l).unwrap_or_else(|| panic!("no menu row {l}")).click();
        h.run_steps(3);
    }
}

fn close_menu(h: &mut Harness<'_, EffectcraftApp>) {
    h.event(Event::Key { key: Key::Escape, physical_key: None, pressed: true, repeat: false, modifiers: Modifiers::NONE });
    h.run_steps(3);
}

fn bus_of(h: &Harness<'_, EffectcraftApp>, key: AudioBus) -> Option<Layer> {
    h.state().session.active_comp().and_then(|c| c.layers.iter().find(|l| l.audio_bus == Some(key)).cloned())
}

fn effect_ids(l: &Layer) -> Vec<String> {
    l.effects()
        .map(|fx| {
            fx.groups()
                .filter_map(|g| match &g.kind {
                    effectcraft_engine::project::GroupKind::Effect { effect } => Some(effect.clone()),
                    _ => None,
                })
                .collect()
        })
        .unwrap_or_default()
}

/// The screen y of `db` on the fader whose hit rect is `hit` (the fader's track spans its height).
fn fader_y(hit: Rect, db: f64) -> f32 {
    hit.max.y - hit.height() * fader_pos(db)
}

#[test]
fn a_sequence_shows_a_strip_per_audio_track_and_the_master() {
    let h = harness();
    for id in ["mixer.track.0", "mixer.track.1", "mixer.master", "mixer.track.0.fader", "mixer.track.1.pan", "mixer.track.0.mute", "mixer.master.fader"] {
        assert!(h.state().auto.find(id).is_some(), "{id}");
    }
    assert!(h.state().auto.find("mixer.track.2").is_none() && h.state().auto.find("mixer.master.pan").is_none());
    assert!(h.state().auto.find("mixer.master.loudness").is_some(), "the Master strip has the loudness readouts");
    // A plain composition: the Master only.
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Plain", "width": 64, "height": 36, "duration": 2, "frameRate": 30})).unwrap();
    s.execute("sequence.convert", json!({"on": false})).unwrap(); // comp.new makes a sequence; this tests a plain comp
    let mut app = EffectcraftApp::new(s);
    app.show_page(effectcraft_ui_egui::dock::Page::Mixer);
    let mut h = Harness::builder().with_size(vec2(1700.0, 1100.0)).build_eframe(|_| app);
    h.run_steps(4);
    assert!(h.state().auto.find("mixer.master").is_some() && h.state().auto.find("mixer.track.0").is_none());
}

#[test]
fn dragging_a_track_fader_is_one_undo_step_and_sets_the_track_volume() {
    let mut h = harness();
    let hit = rect(&h, "mixer.track.1.fader");
    let (x, y0) = (hit.center().x, fader_y(hit, 0.0));
    let n = undo_len(&h);
    drag(&mut h, pos2(x, y0), pos2(x, y0 + 60.0));
    let gain = h.state().session.active_comp().unwrap().edit.as_ref().unwrap().audio_tracks[1].gain_db;
    assert!(gain < -3.0 && gain > -60.0, "pulled down: {gain}");
    assert_eq!(undo_len(&h), n + 1, "a drag is one undo step");
    assert_eq!(h.state().session.active_comp().unwrap().edit.as_ref().unwrap().audio_tracks[0].gain_db, 0.0, "A1 is untouched");
    h.state_mut().session.execute("edit.undo", json!({})).unwrap();
    assert_eq!(h.state().session.active_comp().unwrap().edit.as_ref().unwrap().audio_tracks[1].gain_db, 0.0);
}

#[test]
fn the_master_faders_first_drag_makes_the_master_bus_in_one_undo_step() {
    let mut h = harness();
    assert!(bus_of(&h, AudioBus::Master).is_none());
    let hit = rect(&h, "mixer.master.fader");
    let (x, y0) = (hit.center().x, fader_y(hit, 0.0));
    let n = undo_len(&h);
    drag(&mut h, pos2(x, y0), pos2(x, y0 + 50.0));
    let bus = bus_of(&h, AudioBus::Master).expect("the master bus was made");
    let db = effectcraft_engine::project::edit_sequence::level_db(&bus).unwrap();
    assert!(db < -3.0 && db > -60.0, "the Master fader is down: {db}");
    assert_eq!(undo_len(&h), n + 1, "making the bus and the whole drag are one step");
    h.state_mut().session.execute("edit.undo", json!({})).unwrap();
    assert!(bus_of(&h, AudioBus::Master).is_none());
}

#[test]
fn the_plus_menu_adds_an_effect_to_the_strips_bus() {
    let mut h = harness();
    let at = rect(&h, "mixer.track.0.fx.add").center();
    let n = undo_len(&h);
    click(&mut h, at);
    menu_pick(&mut h, &["Compressor"]);
    let bus = bus_of(&h, AudioBus::Track(0)).expect("the A1 bus");
    assert_eq!(effect_ids(&bus), vec!["ec.audio.compressor".to_string()]);
    assert_eq!(undo_len(&h), n + 1, "one undo step");
    assert!(h.state().auto.find("mixer.track.0.fx.0").is_some(), "the slot shows");
    assert!(h.state().auto.find("mixer.track.1.fx.0").is_none(), "A2 has no effects");
    close_menu(&mut h);
}

#[test]
fn mute_and_solo_toggle_the_track() {
    let mut h = harness();
    let track = |h: &Harness<'_, EffectcraftApp>| h.state().session.active_comp().unwrap().edit.as_ref().unwrap().audio_tracks[1].clone();
    // The docked mixer is shorter than a strip (MIN_H) here, so it scrolls: bring the buttons up.
    let over = rect(&h, "mixer.track.1.meter").center_top() + vec2(0.0, 4.0);
    h.event(Event::PointerMoved(over));
    for _ in 0..10 {
        if rect(&h, "mixer.track.1.mute").max.y < 1100.0 {
            break;
        }
        h.event(Event::MouseWheel {
            unit: egui::MouseWheelUnit::Point,
            delta: vec2(0.0, -120.0),
            modifiers: Modifiers::NONE,
            phase: egui::TouchPhase::Move,
            source: egui::MouseWheelSource::Wheel,
        });
        h.run_steps(2);
    }
    let at = rect(&h, "mixer.track.1.mute").center();
    assert!(at.y < 1100.0, "the Mute button is on screen: {at:?}");
    click(&mut h, at);
    assert!(track(&h).off && !track(&h).solo);
    click(&mut h, at);
    assert!(!track(&h).off, "again unmutes");
    let at = rect(&h, "mixer.track.1.solo").center();
    click(&mut h, at);
    assert!(track(&h).solo);
}

#[test]
fn dragging_a_slot_onto_another_reorders_the_bus_effects() {
    let mut h = harness();
    for fx in ["ec.audio.compressor", "ec.audio.limiter"] {
        h.state_mut().session.execute("audio.bus.addEffect", json!({"track": 0, "effect": fx})).unwrap();
    }
    h.run_steps(3);
    let order = |h: &Harness<'_, EffectcraftApp>| effect_ids(&bus_of(h, AudioBus::Track(0)).unwrap());
    assert_eq!(order(&h), ["ec.audio.compressor", "ec.audio.limiter"]);
    let (from, to) = (rect(&h, "mixer.track.0.fx.0").center(), rect(&h, "mixer.track.0.fx.1").center());
    let n = undo_len(&h);
    drag(&mut h, from, to);
    assert_eq!(order(&h), ["ec.audio.limiter", "ec.audio.compressor"], "the Limiter moved up");
    assert_eq!(undo_len(&h), n + 1);
}

#[test]
fn a_click_on_a_slot_opens_the_bus_with_that_effect_selected() {
    let mut h = harness();
    let r = h.state_mut().session.execute("audio.bus.addEffect", json!({"track": 1, "effect": "ec.audio.limiter"})).unwrap();
    let (layer, uid) = (r["layer"].as_u64().unwrap(), r["effects"][0].as_u64().unwrap());
    h.state_mut().session.execute("layer.select", json!({"layers": []})).unwrap();
    h.run_steps(2);
    let at = rect(&h, "mixer.track.1.fx.0").center();
    click(&mut h, at);
    assert_eq!(h.state().session.state.selected_layers, vec![LayerId(layer)]);
    assert!(h.state().session.state.selected_props.contains(&(LayerId(layer), uid)), "the Limiter is selected");
}

#[test]
fn window_audio_is_checked_while_the_mixer_is_docked() {
    // The Audio Mixer is the Audio panel's Mixer page; its old name opens it.
    let h = harness();
    let items = effectcraft_ui_egui::menus::menu_items(h.state());
    let row = items.iter().find(|i| i.label == "Audio" && i.path.last().map(String::as_str) == Some("Window")).expect("Window > Audio");
    assert_eq!(row.checked, Some(true), "{row:?}");
    assert!(!items.iter().any(|i| i.label == "Audio Mixer"), "no Window > Audio Mixer");
    assert_eq!(PanelKind::from_name("audioMixer"), Some(PanelKind::Audio));
    assert_eq!(effectcraft_ui_egui::panels::pages::front(&h.state().ui, PanelKind::Audio), Some(effectcraft_ui_egui::dock::Page::Mixer));
}

/// A footage source whose every sound is a constant 0.1 on both channels.
struct Dc;
impl FootageSource for Dc {
    fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<effectcraft_engine::raster::Image>> {
        None
    }
    fn audio(&self, _: ItemId, _: &Footage, _: Tick, frames: usize, _: u32) -> Option<Vec<f32>> {
        Some(vec![0.1; frames * 2])
    }
}

/// A device nobody pulls from: the test advances the clock itself.
struct Silent;
impl AudioDevice for Silent {
    fn sample_rate(&self) -> u32 {
        48_000
    }
    fn start(&mut self, _: Arc<AudioFeed>) -> Result<(), String> {
        Ok(())
    }
    fn stop(&mut self) {}
}

/// The meters of a playing mix read its levels: each track plays a constant 0.1 (−20 dBFS) at 0 dB.
#[test]
fn the_meters_read_the_playing_mix() {
    use std::time::{Duration, Instant};
    // The playing preview writes the process-wide meter (`audio.meter`)
    // every frame, which `loudness` reads.
    let _turn = crate::common::turn();
    let mut h = harness();
    let mut src = h.state().render_source();
    src.footage = Arc::new(Dc);
    let cid = h.state().session.active_comp_id().unwrap();
    let playback =
        AudioPlayback::start(Box::new(Silent), src, cid, Tick::ZERO, Tick::ZERO, Tick::from_seconds_f64(20.0), true, 0, 1.0).expect("the preview starts");
    h.state_mut().audio = Some(playback);
    // The panel is on screen, so the next blocks come with taps; play through what was mixed
    // before the first frame asked for them.
    h.run_steps(3);
    let wait = |h: &Harness<'_, EffectcraftApp>, frames: usize| {
        let t = Instant::now();
        while h.state().audio.as_ref().unwrap().feed.queued_frames() < frames {
            assert!(t.elapsed() < Duration::from_secs(30), "the feeder never delivered");
            std::thread::sleep(Duration::from_millis(5));
        }
    };
    for _ in 0..3 {
        wait(&h, 24_000);
        let mut out = vec![0.0f32; 48_000];
        h.state().audio.as_ref().unwrap().feed.pull(&mut out);
        h.run_steps(2);
    }
    let db = |id: &str| -> Vec<f32> { label(&h, id).split_whitespace().map(|v| v.parse().unwrap()).collect() };
    for id in ["mixer.track.0.meter", "mixer.track.0.meter.rms", "mixer.track.1.meter"] {
        let v = db(id);
        assert!(v.iter().all(|x| (x - -20.0).abs() <= 1.0), "{id} reads {v:?} (-20 dB expected)");
    }
    // Both clips sum on the Master: 0.2 = -14 dBFS.
    for id in ["mixer.master.meter", "mixer.master.meter.rms"] {
        let v = db(id);
        assert!(v.iter().all(|x| (x - -14.0).abs() <= 1.0), "{id} reads {v:?} (-14 dB expected)");
    }
    h.state_mut().audio = None;
}

/// A bus with seven effects shows five slots and a "+2" chip; clicking the chip
/// opens the bus in Effect Controls (selects the bus layer).
#[test]
fn a_bus_with_more_than_five_effects_shows_a_plus_n_chip_that_opens_the_bus() {
    let _turn = crate::common::turn();
    let mut h = harness();
    for _ in 0..5 {
        h.state_mut().session.execute("audio.bus.addEffect", json!({"track": 0, "effect": "ec.audio.limiter"})).unwrap();
    }
    h.run_steps(3);
    assert!(h.state().auto.find("mixer.track.0.fx.more").is_none(), "five effects fill the slots: no chip");
    for _ in 0..2 {
        h.state_mut().session.execute("audio.bus.addEffect", json!({"track": 0, "effect": "ec.audio.compressor"})).unwrap();
    }
    h.run_steps(3);
    assert!(h.state().auto.find("mixer.track.0.fx.4").is_some() && h.state().auto.find("mixer.track.0.fx.5").is_none(), "five slots");
    assert_eq!(label(&h, "mixer.track.0.fx.more"), "+2");
    assert!(h.state().auto.find("mixer.track.1.fx.more").is_none(), "A2 has no bus");
    let bus = bus_of(&h, AudioBus::Track(0)).expect("the A1 bus").id;
    h.state_mut().session.execute("layer.select", json!({"layers": []})).unwrap();
    h.run_steps(2);
    let at = rect(&h, "mixer.track.0.fx.more").center();
    click(&mut h, at);
    assert_eq!(h.state().session.state.selected_layers, vec![bus], "the chip focuses Effect Controls on the bus");
    assert!(h.state().auto.find("mixer.track.0.fx.add").is_some(), "the + button keeps its place beside the chip");
}

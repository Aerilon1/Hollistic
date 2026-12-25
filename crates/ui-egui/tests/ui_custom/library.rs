//! Window ▸ Library: the Sounds and Stickers tabs, double-click adding at the playhead,
//! dragging a sound as its WAV file, and previewing a sound on the audio output (egui_kittest).

use std::sync::Arc;

use effectcraft_engine::Session;
use effectcraft_engine::project::{Footage, FootageKind};
use effectcraft_engine::time::{FrameRate, Tick};
use effectcraft_ui_egui::EffectcraftApp;
use effectcraft_ui_egui::audio::{AudioDevice, AudioFeed};
use effectcraft_ui_egui::dock::PanelKind;
use effectcraft_ui_egui::panels::DragPayload;
use egui::{Event, Modifiers, Pos2, pos2, vec2};
use egui_kittest::Harness;
use serde_json::json;

/// `*.wav`: half a second of sound.
struct Media;
impl effectcraft_engine::Importer for Media {
    fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
        Ok(Footage {
            path: path.to_string(),
            kind: FootageKind::Audio,
            width: 64,
            height: 36,
            frame_rate: FrameRate::FPS_30,
            duration: Tick::from_seconds_f64(0.5),
            has_video: false,
            has_audio: true,
            loop_count: 1,
            ..Default::default()
        })
    }
}

/// An audio output that takes what it is given and never plays it.
struct Silent;
impl AudioDevice for Silent {
    fn sample_rate(&self) -> u32 {
        48_000
    }
    fn start(&mut self, _feed: Arc<AudioFeed>) -> Result<(), String> {
        Ok(())
    }
    fn stop(&mut self) {}
}

fn harness() -> Harness<'static, EffectcraftApp> {
    let mut s = Session { importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Master", "width": 320, "height": 180, "frameRate": 30, "duration": 60})).unwrap();
    s.execute("time.set", json!({"time": 3.0})).unwrap();
    let mut app = EffectcraftApp::new(s);
    app.hooks.audio_device = Some(Box::new(|_| Some(Box::new(Silent))));
    app.show_page(effectcraft_ui_egui::dock::Page::Library);
    let mut h = Harness::builder().with_size(vec2(1200.0, 900.0)).build_eframe(|_| app);
    h.run_steps(5);
    h
}

fn has(h: &Harness<'_, EffectcraftApp>, id: &str) -> bool {
    h.state().auto.find(id).is_some()
}

fn centre(h: &Harness<'_, EffectcraftApp>, id: &str) -> Pos2 {
    let e = h.state().auto.find(id).unwrap_or_else(|| panic!("no {id}")).clone();
    pos2(e.rect[0] + e.rect[2] / 2.0, e.rect[1] + e.rect[3] / 2.0)
}

fn click(h: &mut Harness<'_, EffectcraftApp>, id: &str) {
    let at = centre(h, id);
    h.event(Event::PointerMoved(at));
    h.step();
    h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.step();
    h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(3);
}

/// Two clicks in one frame: a double click (queued events each get a frame, 0.25 s apart).
fn double_click(h: &mut Harness<'_, EffectcraftApp>, id: &str) {
    let at = centre(h, id);
    h.event(Event::PointerMoved(at));
    h.step();
    for pressed in [true, false, true, false] {
        h.input_mut().events.push(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed, modifiers: Modifiers::NONE });
    }
    h.run_steps(3);
}

fn layers(h: &Harness<'_, EffectcraftApp>) -> usize {
    h.state().session.active_comp().map_or(0, |c| c.layers.len())
}

fn undo_len(h: &Harness<'_, EffectcraftApp>) -> usize {
    h.state().session.history.undo.len()
}

#[test]
fn the_sounds_tab_lists_the_eight_sounds_with_named_controls() {
    let _turn = crate::common::turn();
    let h = harness();
    assert!(has(&h, "library.tab.sounds") && has(&h, "library.tab.stickers"));
    for id in ["whoosh", "swoosh", "pop", "ding", "riser", "record-scratch", "click", "boom"] {
        assert!(has(&h, &format!("library.sound.{id}")), "{id}");
        let play = h.state().auto.find(&format!("library.sound.{id}.play")).unwrap_or_else(|| panic!("no play {id}"));
        assert!(play.label.starts_with("Preview "), "{id}: {}", play.label);
        assert!(!h.state().auto.find(&format!("library.sound.{id}")).unwrap().label.is_empty());
    }
    // The Library is a page of the Effects panel; its old name opens it.
    assert_eq!(PanelKind::from_name("library"), Some(PanelKind::EffectsPresets));
}

#[test]
fn double_clicking_a_sound_adds_it_at_the_playhead_in_one_undo_step() {
    let _turn = crate::common::turn();
    let mut h = harness();
    let undo = undo_len(&h);
    double_click(&mut h, "library.sound.pop");
    assert_eq!(layers(&h), 1, "{:?}", h.state().ui.status);
    let c = h.state().session.active_comp().unwrap();
    let l = c.layers.first().unwrap();
    assert_eq!(l.in_point, Tick::from_seconds_f64(3.0), "at the playhead");
    assert_eq!(undo_len(&h), undo + 1, "one undo step (the import and the clip)");
}

#[test]
fn the_stickers_tab_adds_vector_and_emoji_stickers_at_the_playhead() {
    let _turn = crate::common::turn();
    let mut h = harness();
    click(&mut h, "library.tab.stickers");
    assert!(!has(&h, "library.sound.pop"));
    for id in ["arrow", "circle", "star-burst", "speech-bubble", "underline", "fire", "star", "thumbs-up", "laugh", "party", "hundred"] {
        assert!(has(&h, &format!("library.sticker.{id}")), "{id}");
    }
    double_click(&mut h, "library.sticker.circle");
    assert_eq!(layers(&h), 1, "{:?}", h.state().ui.status);
    double_click(&mut h, "library.sticker.fire");
    assert_eq!(layers(&h), 2, "{:?}", h.state().ui.status);
    let c = h.state().session.active_comp().unwrap();
    for l in &c.layers {
        assert_eq!(l.in_point, Tick::from_seconds_f64(3.0));
        assert!(l.props.prop("transform/scale").is_some_and(|p| p.keys.len() >= 3), "{} pops", l.name);
    }
}

#[test]
fn dragging_a_sound_carries_its_wav_file() {
    let _turn = crate::common::turn();
    let mut h = harness();
    let from = centre(&h, "library.sound.whoosh") + vec2(40.0, 0.0);
    h.event(Event::PointerMoved(from));
    h.step();
    h.event(Event::PointerButton { pos: from, button: egui::PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.step();
    for k in 1..=6 {
        h.event(Event::PointerMoved(from + vec2(30.0 * k as f32, 20.0 * k as f32)));
        h.step();
    }
    let payload = egui::DragAndDrop::payload::<DragPayload>(&h.ctx);
    match payload.as_deref() {
        Some(DragPayload::Files(paths)) => {
            assert_eq!(paths.len(), 1);
            assert!(paths[0].ends_with("whoosh.wav") && std::path::Path::new(&paths[0]).exists(), "{}", paths[0]);
        }
        other => panic!("payload {other:?}"),
    }
}

#[test]
fn the_preview_button_plays_a_sound_and_a_second_press_stops_it() {
    let _turn = crate::common::turn();
    let mut h = harness();
    assert!(!effectcraft_ui_egui::panels::library::previewing("pop"));
    click(&mut h, "library.sound.pop.play");
    assert!(effectcraft_ui_egui::panels::library::previewing("pop"), "{:?}", h.state().ui.status);
    assert_eq!(layers(&h), 0, "a preview adds nothing");
    click(&mut h, "library.sound.pop.play");
    assert!(!effectcraft_ui_egui::panels::library::previewing("pop"));
}

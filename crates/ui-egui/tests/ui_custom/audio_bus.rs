//! The audio bus UI in the Edit view: the track header's FX button and pan field, its
//! menu rows, the Composition menu rows, the clip menu's Normalize Audio row, and the buses in the
//! Layer view; Duck Under Track ▸, the sidechain badges and the Auto Duck dialog
//! (egui_kittest).
//!
//! These draw the viewer: run them with `-- --test-threads=1`.

use std::sync::Arc;

use effectcraft_engine::Session;
use effectcraft_engine::project::audio_mix::AudioBus;
use effectcraft_engine::project::{Footage, FootageKind, Layer, LayerId};
use effectcraft_engine::time::{FrameRate, Tick};
use effectcraft_ui_egui::{Dialog, EffectcraftApp};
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

/// A 60 s sequence with two audio tracks and a sound clip on each (A1 at 0 s, A2 at 2 s), nothing
/// selected, in the Editing workspace: (harness, the A1 clip, the A2 clip).
fn harness() -> (Harness<'static, EffectcraftApp>, LayerId, LayerId) {
    let mut s = Session { importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Master", "width": 320, "height": 180, "frameRate": 30, "duration": 60, "videoTracks": 1, "audioTracks": 2}))
        .unwrap();
    let item = s.execute("file.import", json!({"paths": ["/m/voice.wav"]})).unwrap()["items"][0].as_u64().unwrap();
    let a = LayerId(s.execute("clip.add", json!({"item": item, "lane": 0, "time": 0})).unwrap()["layer"].as_u64().unwrap());
    let b = LayerId(s.execute("clip.add", json!({"item": item, "lane": 1, "time": 2})).unwrap()["layer"].as_u64().unwrap());
    s.execute("layer.select", json!({"layers": []})).unwrap();
    let mut h = Harness::builder().with_size(vec2(1600.0, 1000.0)).build_eframe(|_| EffectcraftApp::new(s));
    h.state_mut().set_workspace("Editing");
    h.run_steps(5);
    (h, a, b)
}

fn rect(h: &Harness<'_, EffectcraftApp>, id: &str) -> Rect {
    let e = h.state().auto.find(id).unwrap_or_else(|| panic!("no {id}")).clone();
    Rect::from_min_size(pos2(e.rect[0], e.rect[1]), vec2(e.rect[2], e.rect[3]))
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

/// Right-click `at` and wait for the menu.
fn right_click(h: &mut Harness<'_, EffectcraftApp>, at: Pos2) {
    for pressed in [true, false] {
        h.event(Event::PointerMoved(at));
        h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Secondary, pressed, modifiers: Modifiers::NONE });
        h.step();
    }
    h.run_steps(3);
}

/// A menu row by its text, or by its text followed by its shortcut hint.
fn menu_row<'a>(h: &'a Harness<'_, EffectcraftApp>, label: &'a str) -> Option<egui_kittest::Node<'a>> {
    egui_kittest::kittest::Queryable::query_by_label(h, label).or_else(|| {
        egui_kittest::kittest::Queryable::query_all_by(h, move |n| {
            n.label().is_some_and(|l| l.strip_prefix(label).is_some_and(|rest| rest.starts_with(' ') && !rest.trim().contains(' ')))
        })
        .next()
    })
}

fn menu_pick(h: &mut Harness<'_, EffectcraftApp>, labels: &[&str]) {
    for l in labels {
        menu_row(h, l).unwrap_or_else(|| panic!("no menu row {l}")).click();
        h.run_steps(3);
    }
}

fn menu_has(h: &Harness<'_, EffectcraftApp>, label: &str) -> bool {
    menu_row(h, label).is_some()
}

fn close_menu(h: &mut Harness<'_, EffectcraftApp>) {
    h.event(Event::Key { key: Key::Escape, physical_key: None, pressed: true, repeat: false, modifiers: Modifiers::NONE });
    h.run_steps(3);
}

fn bus_of(h: &Harness<'_, EffectcraftApp>, key: AudioBus) -> Option<Layer> {
    h.state().session.active_comp().and_then(|c| c.layers.iter().find(|l| l.audio_bus == Some(key)).cloned())
}

/// The audio effect ids on a bus, in order.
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

/// Item 1: the FX button makes the track's bus, selects it and shows Effect Controls (no effects
/// yet); once the bus has an effect the button is lit and Effect Controls lists the effect.
#[test]
fn the_fx_button_opens_the_track_bus_and_lights_with_an_effect() {
    let (mut h, _, _) = harness();
    assert!(h.state().auto.find("edit.track.a.0.fx").is_some() && h.state().auto.find("edit.track.a.1.fx").is_some());
    assert!(h.state().auto.find("edit.track.a.0.fx.lit").is_none() && bus_of(&h, AudioBus::Track(0)).is_none(), "no bus yet");
    let n = undo_len(&h);
    let at = rect(&h, "edit.track.a.0.fx").center();
    click(&mut h, at);
    let bus = bus_of(&h, AudioBus::Track(0)).expect("the A1 bus");
    assert_eq!(h.state().session.state.selected_layers, vec![bus.id]);
    assert_eq!(undo_len(&h), n + 1, "one undo step");
    assert!(h.state().auto.query("effectControls.effect.").is_empty(), "Effect Controls shows the bus with no effects");
    assert!(h.state().auto.find("edit.track.a.0.fx.lit").is_none(), "an empty bus is not lit");
    let r = h.state_mut().session.execute("audio.bus.addEffect", json!({"track": 0, "effect": "ec.audio.limiter"})).unwrap();
    let uid = r["effects"][0].as_u64().unwrap();
    h.run_steps(3);
    assert!(h.state().auto.find("edit.track.a.0.fx.lit").is_some(), "lit with an effect");
    assert!(h.state().auto.find("edit.track.a.1.fx.lit").is_none(), "A2 has no bus");
    assert!(h.state().auto.find(&format!("effectControls.effect.{uid}.fx")).is_some(), "Effect Controls lists the Limiter");
}

/// Item 2: the pan field sits inside the row beside the volume field (which keeps its place), and a
/// drag is one undo step.
#[test]
fn a_pan_drag_is_one_undo_step_and_the_field_stays_in_its_row() {
    let (mut h, _, _) = harness();
    let row = rect(&h, "edit.track.a.0");
    let (gain, pan) = (rect(&h, "edit.track.a.0.gain"), rect(&h, "edit.track.a.0.pan"));
    assert!(pan.min.y >= row.min.y && pan.max.y <= row.max.y - 1.0 && pan.max.x <= row.max.x, "{pan:?} in {row:?}");
    assert!(gain.max.x <= pan.min.x, "the pan field is beside the volume field: {gain:?} {pan:?}");
    assert!((pan.width() - 44.0).abs() < 0.5, "44 px wide: {pan:?}");
    assert!((gain.width() - 64.0).abs() < 0.5 && gain.min.x < row.min.x + 9.0, "the volume field keeps its rect: {gain:?}");
    let pan_of = |h: &Harness<'_, EffectcraftApp>| h.state().session.active_comp().unwrap().edit.as_ref().unwrap().audio_tracks[0].pan;
    assert_eq!(pan_of(&h), 0.0);
    let n = undo_len(&h);
    drag(&mut h, pan.center(), pan.center() + vec2(40.0, 0.0));
    let p = pan_of(&h);
    assert!(p > 5.0 && p <= 100.0, "dragged right: {p}");
    assert_eq!(undo_len(&h), n + 1, "a drag is one undo step");
    h.state_mut().session.execute("edit.undo", json!({})).unwrap();
    assert_eq!(pan_of(&h), 0.0);
}

/// Item 3: the audio track header menu adds an audio effect to the track's bus (one undo step) and
/// removes the bus again.
#[test]
fn the_header_menu_adds_and_removes_track_effects() {
    let (mut h, _, _) = harness();
    let hdr = rect(&h, "edit.track.a.0");
    right_click(&mut h, pos2(hdr.min.x + 30.0, hdr.center().y));
    assert!(menu_has(&h, "Track Audio Effects…") && menu_has(&h, "Add Audio Effect") && menu_has(&h, "Remove Track Effects"));
    let n = undo_len(&h);
    menu_pick(&mut h, &["Add Audio Effect", "Compressor"]);
    let bus = bus_of(&h, AudioBus::Track(0)).expect("the bus was made");
    assert_eq!(effect_ids(&bus), vec!["ec.audio.compressor".to_string()]);
    assert_eq!(undo_len(&h), n + 1, "making the bus and adding the effect is one step");
    right_click(&mut h, pos2(hdr.min.x + 30.0, hdr.center().y));
    let n = undo_len(&h);
    menu_pick(&mut h, &["Remove Track Effects"]);
    assert!(bus_of(&h, AudioBus::Track(0)).is_none(), "the bus is gone");
    assert_eq!(undo_len(&h), n + 1);
    // A video track has none of these rows.
    let v = rect(&h, "edit.track.v.0");
    right_click(&mut h, pos2(v.min.x + 30.0, v.center().y));
    assert!(!menu_has(&h, "Add Audio Effect"));
    close_menu(&mut h);
}

/// Item 4: Composition ▸ Master Audio Effects is always there, Track Audio Effects... needs a clip
/// on an audio track selected and then opens that track's bus.
#[test]
fn the_composition_menu_rows_open_the_master_and_the_selected_clips_track_bus() {
    let (mut h, _, b) = harness();
    let items = |h: &Harness<'_, EffectcraftApp>| effectcraft_ui_egui::menus::menu_items(h.state());
    let find =
        |v: &[effectcraft_ui_egui::menus::MenuItem], label: &str| v.iter().find(|i| i.label == label).cloned().unwrap_or_else(|| panic!("no menu row {label}"));
    let v = items(&h);
    let (master, track) = (find(&v, "Master Audio Effects"), find(&v, "Track Audio Effects..."));
    assert!(master.enabled && master.params["master"] == json!(true), "{master:?}");
    assert!(!track.enabled, "nothing selected");
    h.state_mut().session.execute("layer.select", json!({"layers": [b.0]})).unwrap();
    h.run_steps(2);
    assert!(find(&items(&h), "Track Audio Effects...").enabled, "a clip on A2 is selected");
    let id = h.state_mut().session.execute("audio.bus.select", json!({})).unwrap()["layer"].as_u64().unwrap();
    assert_eq!(bus_of(&h, AudioBus::Track(1)).map(|l| l.id.0), Some(id), "opened the A2 bus");
    // The master row opens the master bus.
    let id = h.state_mut().session.execute("audio.bus.select", master.params.clone()).unwrap()["layer"].as_u64().unwrap();
    assert_eq!(bus_of(&h, AudioBus::Master).map(|l| l.id.0), Some(id));
}

/// The clip menu's Audio ▸ Normalize Audio… row opens the dialog on the clip.
#[test]
fn the_clip_menu_opens_the_normalize_dialog() {
    let (mut h, a, _) = harness();
    let bar = rect(&h, &format!("edit.clip.{}.audio", a.0)).center();
    right_click(&mut h, bar);
    // The clip menu's Audio submenu (the Audio panel's tab says "Audio" too: the row is a button).
    egui_kittest::kittest::Queryable::query_all_by(&h, |n| n.label().as_deref() == Some("Audio") && n.role() == egui::accesskit::Role::Button)
        .last()
        .expect("the Audio submenu")
        .click();
    h.run_steps(3);
    menu_pick(&mut h, &["Normalize Audio…"]);
    assert_eq!(h.state().dialog, Some(Dialog::NormalizeAudio));
    assert_eq!(h.state().session.state.selected_layers, vec![a]);
    assert!(h.state().auto.find("dialog.normalize.ok").is_some(), "the dialog is up");
}

/// The Auto Duck effects of a bus: their sidechain keys.
fn duck_keys(l: &Layer) -> Vec<Option<u64>> {
    l.effects()
        .into_iter()
        .flat_map(|fx| fx.groups())
        .filter(|g| g.match_id == "ec.audio.autoduck")
        .map(|g| g.get("sidechain").and_then(|p| p.value.as_layer()))
        .collect()
}

fn track_name(h: &Harness<'_, EffectcraftApp>, n: usize) -> String {
    h.state().session.active_comp().and_then(|c| c.edit.as_ref()).map(|e| e.audio_tracks[n].name.clone()).unwrap_or_default()
}

/// The A2 header's Duck Under Track ▸ A1 adds Auto Duck to the A2 bus listening
/// to the A1 bus in one undo step, and the "◂A1" badge shows on A2's FX button and in its mixer
/// strip (not on A1's).
#[test]
fn duck_under_track_adds_auto_duck_in_one_step_and_shows_the_badges() {
    let (mut h, _, _) = harness();
    let a1 = track_name(&h, 0);
    let hdr = rect(&h, "edit.track.a.1");
    right_click(&mut h, pos2(hdr.min.x + 30.0, hdr.center().y));
    assert!(menu_has(&h, "Duck Under Track"));
    let n = undo_len(&h);
    menu_pick(&mut h, &["Duck Under Track", &a1]);
    assert_eq!(undo_len(&h), n + 1, "both buses and the effect: one step");
    let (k, m) = (bus_of(&h, AudioBus::Track(0)).expect("the A1 bus"), bus_of(&h, AudioBus::Track(1)).expect("the A2 bus"));
    assert_eq!(duck_keys(&m), vec![Some(k.id.0)]);
    h.run_steps(3);
    assert!(h.state().auto.find("edit.track.a.1.duck").is_some(), "the badge on A2's FX button");
    assert!(h.state().auto.find("edit.track.a.0.duck").is_none());
    let (fx, badge) = (rect(&h, "edit.track.a.1.fx"), rect(&h, "edit.track.a.1.duck"));
    assert!(fx.intersects(badge), "on the button: {fx:?} {badge:?}");
    h.state_mut().show_page(effectcraft_ui_egui::dock::Page::Mixer);
    h.run_steps(4);
    assert!(h.state().auto.find("mixer.track.1.duck").is_some(), "the badge in A2's strip");
    assert!(h.state().auto.find("mixer.track.0.duck").is_none());
    // Undo takes it all back.
    h.state_mut().session.execute("edit.undo", json!({})).unwrap();
    h.run_steps(3);
    assert!(bus_of(&h, AudioBus::Track(1)).is_none() && h.state().auto.find("edit.track.a.1.duck").is_none());
}

/// Composition ▸ Sequence ▸ Duck Music Under Dialogue... opens the dialog
/// (music A2, dialogue A1); OK does what the header row does, in one undo step.
#[test]
fn the_duck_dialog_ducks_the_music_under_the_dialogue_in_one_step() {
    let (mut h, _, _) = harness();
    let items = effectcraft_ui_egui::menus::menu_items(h.state());
    let row = items.iter().find(|i| i.label == "Duck Music Under Dialogue...").cloned().expect("the menu row");
    assert!(row.enabled, "{row:?}");
    assert!(effectcraft_ui_egui::panels::audio_normalize_ui::route(h.state_mut(), "audio.duck", &json!({})).unwrap());
    assert_eq!(h.state().dialog, Some(Dialog::DuckAudio));
    assert_eq!(effectcraft_ui_egui::panels::audio_normalize_ui::opened(h.state()), "duckAudio");
    h.run_steps(3);
    for id in ["dialog.duck.music.1", "dialog.duck.dialogue.0", "dialog.duck.amount", "dialog.duck.ok", "dialog.duck.cancel"] {
        assert!(h.state().auto.find(id).is_some(), "{id}");
    }
    let n = undo_len(&h);
    let ok = rect(&h, "dialog.duck.ok").center();
    click(&mut h, ok);
    assert!(h.state().dialog.is_none());
    assert_eq!(undo_len(&h), n + 1);
    let (k, m) = (bus_of(&h, AudioBus::Track(0)).expect("the A1 bus"), bus_of(&h, AudioBus::Track(1)).expect("the A2 bus"));
    assert_eq!(duck_keys(&m), vec![Some(k.id.0)]);
    // With parameters the menu route leaves the command alone (it runs without the dialog).
    assert!(!effectcraft_ui_egui::panels::audio_normalize_ui::route(h.state_mut(), "audio.duck", &json!({"track": 0, "key": 1})).unwrap());
}

/// An inert duplicate bus is marked on its track's FX button and in the mixer
/// strip; "Remove inert buses" (header menu) deletes the duplicate in one undo step and the marks go.
#[test]
fn an_inert_duplicate_bus_is_marked_and_the_header_menu_removes_it() {
    let _turn = crate::common::turn();
    let (mut h, _, _) = harness();
    h.state_mut().show_page(effectcraft_ui_egui::dock::Page::Mixer);
    let bus = h.state_mut().session.execute("audio.bus.addEffect", json!({"track": 0, "effect": "ec.audio.limiter"})).unwrap()["layer"].as_u64().unwrap();
    h.run_steps(4);
    assert!(h.state().auto.find("edit.track.a.0.inert").is_none() && h.state().auto.find("mixer.track.0.inert").is_none(), "no duplicate yet");
    h.state_mut().session.state.selected_props.clear();
    h.state_mut().session.execute("edit.duplicate", json!({"layers": [bus]})).unwrap();
    h.run_steps(4);
    assert!(h.state().auto.find("edit.track.a.0.inert").is_some(), "marked on the FX button");
    assert!(h.state().auto.find("mixer.track.0.inert").is_some(), "marked in the strip");
    assert!(h.state().auto.find("edit.track.a.1.inert").is_none(), "A2 has no duplicate");
    let hdr = rect(&h, "edit.track.a.0");
    right_click(&mut h, pos2(hdr.min.x + 30.0, hdr.center().y));
    assert!(menu_has(&h, "Remove inert buses"));
    let n = undo_len(&h);
    let count =
        |h: &Harness<'_, EffectcraftApp>| h.state().session.active_comp().unwrap().layers.iter().filter(|l| l.audio_bus == Some(AudioBus::Track(0))).count();
    assert_eq!(count(&h), 2);
    menu_pick(&mut h, &["Remove inert buses"]);
    assert_eq!(count(&h), 1, "the duplicate is gone");
    assert_eq!(undo_len(&h), n + 1, "one undo step");
    h.run_steps(3);
    assert!(h.state().auto.find("edit.track.a.0.inert").is_none() && h.state().auto.find("mixer.track.0.inert").is_none(), "the marks go");
    right_click(&mut h, pos2(hdr.min.x + 30.0, hdr.center().y));
    assert!(!menu_has(&h, "Remove inert buses"), "no row without an inert bus");
    close_menu(&mut h);
}

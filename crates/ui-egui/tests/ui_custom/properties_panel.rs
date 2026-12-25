//! The Properties panel: sections, Tab, labels, defaults.

use std::sync::Arc;

use effectcraft_engine::Session;
use effectcraft_engine::project::{Footage, FootageKind};
use effectcraft_engine::time::{FrameRate, Tick};
use effectcraft_ui_egui::EffectcraftApp;
use effectcraft_ui_egui::dock::PanelKind;
use egui::{Event, Key, Modifiers, PointerButton, Pos2, pos2, vec2};
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use serde_json::json;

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

fn harness(setup: impl FnOnce(&mut Session)) -> Harness<'static, EffectcraftApp> {
    let mut s = Session { importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("comp.new", json!({"name": "Main", "width": 320, "height": 180, "duration": 4, "fps": 24})).unwrap();
    setup(&mut s);
    let mut app = EffectcraftApp::new(s);
    app.show_page(effectcraft_ui_egui::dock::Page::Properties);
    let mut h = Harness::builder().with_size(vec2(1600.0, 1000.0)).build_eframe(|_| app);
    h.run_steps(5);
    h
}

fn has(h: &Harness<'_, EffectcraftApp>, id: &str) -> bool {
    h.state().auto.find(id).is_some()
}

fn center(h: &Harness<'_, EffectcraftApp>, id: &str) -> Pos2 {
    let e = h.state().auto.find(id).unwrap_or_else(|| panic!("no {id}"));
    pos2(e.rect[0] + e.rect[2] / 2.0, e.rect[1] + e.rect[3] / 2.0)
}

fn click(h: &mut Harness<'_, EffectcraftApp>, p: Pos2) {
    h.input_mut().events.push(Event::PointerMoved(p));
    h.step();
    h.input_mut().events.push(Event::PointerButton { pos: p, button: PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.input_mut().events.push(Event::PointerButton { pos: p, button: PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(3);
}

fn key(h: &mut Harness<'_, EffectcraftApp>, key: Key) {
    h.input_mut().events.push(Event::Key { key, physical_key: None, pressed: true, repeat: false, modifiers: Modifiers::NONE });
    h.input_mut().events.push(Event::Key { key, physical_key: None, pressed: false, repeat: false, modifiers: Modifiers::NONE });
    h.run_steps(2);
}

fn prop_uid(h: &Harness<'_, EffectcraftApp>, layer: u64, path: &str) -> u64 {
    let c = h.state().session.active_comp().unwrap();
    c.layer(effectcraft_engine::project::LayerId(layer)).unwrap().props.prop(path).unwrap().uid
}

/// A 3D layer's Properties panel shows its Material Options, and an edit there is the
/// Timeline's `prop.set`.
#[test]
fn properties_show_the_material_options_of_a_3d_layer() {
    let _turn = crate::common::turn();
    let mut layer = 0;
    let mut h = harness(|s| {
        layer = s.execute("layer.newSolid", json!({"name": "Plate", "color": "#406080"})).unwrap()["layer"].as_u64().unwrap();
        s.execute("layer.setSwitch", json!({"layer": layer, "switch": "threeD", "value": true})).unwrap();
        s.execute("layer.select", json!({"layers": [layer]})).unwrap();
    });
    assert!(has(&h, "properties.materialOptions"), "the section is there");
    let ambient = prop_uid(&h, layer, "materialOptions/ambient");
    let p = center(&h, &format!("properties.prop.{ambient}.value"));
    click(&mut h, p);
    h.input_mut().events.push(Event::Text("60".into()));
    h.step();
    key(&mut h, Key::Enter);
    let v = h
        .state()
        .session
        .active_comp()
        .unwrap()
        .layer(effectcraft_engine::project::LayerId(layer))
        .unwrap()
        .props
        .prop("materialOptions/ambient")
        .unwrap()
        .value
        .components();
    assert_eq!(v, [60.0]);
}

/// A 2D layer has no Material Options section.
#[test]
fn properties_hide_material_options_on_a_flat_layer() {
    let _turn = crate::common::turn();
    let h = harness(|s| {
        let l = s.execute("layer.newSolid", json!({"name": "Plate", "color": "#406080"})).unwrap()["layer"].as_u64().unwrap();
        s.execute("layer.select", json!({"layers": [l]})).unwrap();
    });
    assert!(!has(&h, "properties.materialOptions"));
}

/// A light's Properties panel shows Light Options (Ambient included: Intensity and Color).
#[test]
fn properties_show_the_light_options_of_a_light() {
    let _turn = crate::common::turn();
    let mut layer = 0;
    let h = harness(|s| {
        layer = s.execute("layer.newLight", json!({"kind": "Ambient"})).unwrap()["layer"].as_u64().unwrap();
        s.execute("layer.select", json!({"layers": [layer]})).unwrap();
    });
    assert!(has(&h, "properties.lightOptions"));
    let intensity = prop_uid(&h, layer, "lightOptions/intensity");
    assert!(has(&h, &format!("properties.prop.{intensity}.value")));
    let color = prop_uid(&h, layer, "lightOptions/color");
    assert!(has(&h, &format!("properties.prop.{color}.value")));
}

/// A layer with sound and no picture shows Audio Levels and no Layer Transform.
#[test]
fn properties_of_a_sound_layer_show_audio_levels_not_a_transform() {
    let _turn = crate::common::turn();
    let mut layer = 0;
    let h = harness(|s| {
        let item = s.execute("file.import", json!({"paths": ["/m/voice.wav"]})).unwrap()["items"][0].as_u64().unwrap();
        layer = s.execute("layer.addItem", json!({"item": item, "time": 0.0})).map(|v| v["layer"].as_u64().unwrap()).unwrap_or(0);
        s.execute("layer.select", json!({"layers": [layer]})).unwrap();
    });
    assert!(layer != 0, "the sound layer exists");
    assert!(has(&h, "properties.audio"), "Audio section");
    assert!(!has(&h, "properties.transform"), "no Layer Transform");
}

/// A sound layer's Properties shows its waveform under Audio Levels, and the
/// Audio Levels stopwatch starts animating the property (a key at the CTI).
#[test]
fn a_sound_layers_properties_draw_the_waveform_and_the_stopwatch_adds_a_key() {
    let _turn = crate::common::turn();
    let mut layer = 0;
    let mut h = harness(|s| {
        let item = s.execute("file.import", json!({"paths": ["/m/voice.wav"]})).unwrap()["items"][0].as_u64().unwrap();
        layer = s.execute("layer.addItem", json!({"item": item, "time": 0.0})).map(|v| v["layer"].as_u64().unwrap()).unwrap_or(0);
        s.execute("layer.select", json!({"layers": [layer]})).unwrap();
    });
    assert!(has(&h, "properties.waveform"), "the waveform strip");
    let uid = prop_uid(&h, layer, "audio/levels");
    let sw = center(&h, &format!("properties.prop.{uid}.stopwatch"));
    click(&mut h, sw);
    h.run_steps(2);
    let keys =
        h.state().session.active_comp().unwrap().layer(effectcraft_engine::project::LayerId(layer)).unwrap().props.prop("audio/levels").unwrap().keys.len();
    assert_eq!(keys, 1, "the stopwatch added a key");
}

/// A property that can't be animated (Preserve Pitch) has no stopwatch in
/// Properties, as in the Timeline; Audio Levels keeps its own.
#[test]
fn a_static_audio_row_has_no_stopwatch_in_properties() {
    let _turn = crate::common::turn();
    let mut layer = 0;
    let h = harness(|s| {
        let item = s.execute("file.import", json!({"paths": ["/m/voice.wav"]})).unwrap()["items"][0].as_u64().unwrap();
        layer = s.execute("layer.addItem", json!({"item": item, "time": 0.0})).map(|v| v["layer"].as_u64().unwrap()).unwrap_or(0);
        s.execute("layer.setPreservePitch", json!({"layers": [layer], "on": true})).unwrap();
        s.execute("layer.select", json!({"layers": [layer]})).unwrap();
    });
    let pitch = prop_uid(&h, layer, "audio/preservePitch");
    let levels = prop_uid(&h, layer, "audio/levels");
    assert!(has(&h, &format!("properties.prop.{levels}.stopwatch")), "Audio Levels' stopwatch");
    assert!(has(&h, &format!("properties.prop.{pitch}.value")), "the Preserve Pitch row is drawn");
    assert!(!has(&h, &format!("properties.prop.{pitch}.stopwatch")), "no stopwatch on Preserve Pitch");
}

/// Tab in a Properties number field commits it and types in the next one.
#[test]
fn tab_commits_a_properties_field_and_moves_on() {
    let _turn = crate::common::turn();
    let mut layer = 0;
    let mut h = harness(|s| {
        layer = s.execute("layer.newSolid", json!({"name": "Plate", "color": "#406080"})).unwrap()["layer"].as_u64().unwrap();
        s.execute("layer.select", json!({"layers": [layer]})).unwrap();
    });
    let pos = prop_uid(&h, layer, "transform/position");
    let p = center(&h, &format!("properties.prop.{pos}.value.0"));
    click(&mut h, p);
    h.input_mut().events.push(Event::Text("100".into()));
    h.step();
    key(&mut h, Key::Tab);
    h.input_mut().events.push(Event::Text("50".into()));
    h.step();
    key(&mut h, Key::Enter);
    let v = h
        .state()
        .session
        .active_comp()
        .unwrap()
        .layer(effectcraft_engine::project::LayerId(layer))
        .unwrap()
        .props
        .prop("transform/position")
        .unwrap()
        .value
        .components();
    assert_eq!(v[..2], [100.0, 50.0]);
}

/// Speed % beside Stretch Factor: typing 50 means half speed (stretch 200 %).
#[test]
fn speed_percent_and_stretch_factor_convert_both_ways() {
    use effectcraft_ui_egui::panels::key_dialogs::{speed_of_stretch, stretch_of_speed};
    assert_eq!(speed_of_stretch(100.0), 100.0);
    assert_eq!(speed_of_stretch(200.0), 50.0);
    assert_eq!(speed_of_stretch(-100.0), -100.0, "reverse stays reverse");
    assert_eq!(speed_of_stretch(0.0), 0.0);
    assert_eq!(stretch_of_speed(50.0), Some(200.0));
    assert_eq!(stretch_of_speed(200.0), Some(50.0));
    assert_eq!(stretch_of_speed(0.0), None, "no stretch for a stopped clip");
}

/// Clip Settings is Color Clip Settings on a color clip, Helper Settings on a helper.
#[test]
fn layer_settings_is_named_for_the_selected_layer() {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Main", "width": 320, "height": 180, "duration": 4, "fps": 24})).unwrap();
    let entry = effectcraft_engine::menus::entries().into_iter().map(|(_, e)| e).find(|e| e.command == "layer.settings").unwrap();
    assert_eq!(effectcraft_engine::menus::entry_label(&s, entry), "Clip Settings...", "nothing selected");
    let solid = s.execute("layer.newSolid", json!({"name": "Plate", "color": "#406080"})).unwrap()["layer"].as_u64().unwrap();
    s.execute("layer.select", json!({"layers": [solid]})).unwrap();
    assert_eq!(effectcraft_engine::menus::entry_label(&s, entry), "Color Clip Settings...");
    let null = s.execute("layer.newNull", json!({})).unwrap()["layer"].as_u64().unwrap();
    s.state.selected_layers = vec![effectcraft_engine::project::LayerId(null)];
    assert_eq!(effectcraft_engine::menus::entry_label(&s, entry), "Helper Settings...");
}

/// The renderer note and the empty Effect Controls hint differ by case.
#[test]
fn renderer_note_and_effect_hint_follow_the_case() {
    use effectcraft_ui_egui::panels::comp_settings::renderer_note;
    assert!(renderer_note(false).contains("No extrusion"));
    assert!(renderer_note(true).contains("extruded"));
    let _turn = crate::common::turn();
    let mut layer = 0;
    let h = harness(|s| {
        layer = s.execute("layer.new3dPrimitive", json!({"kind": "cylinder"})).map(|v| v["layer"].as_u64().unwrap_or(0)).unwrap_or(0);
        s.execute("layer.select", json!({"layers": [layer]})).unwrap();
    });
    assert!(layer != 0, "a primitive layer");
    assert!(effectcraft_ui_egui::panels::effects_presets::takes_no_effects(h.state()), "the Effects list is greyed");
    let c = h.state().session.active_comp().unwrap();
    let l = c.layer(effectcraft_engine::project::LayerId(layer)).unwrap();
    assert!(effectcraft_ui_egui::panels::effect_controls::empty_hint(l).starts_with("3D primitives take no effects"));
}

/// With two lights selected, a drag in the Light Options colour picker sets the same
/// colour on both: the drag picks a colour, it isn't a scrub that adds the change to
/// the other light's own colour.
#[test]
fn a_colour_picker_drag_in_properties_sets_every_selected_light() {
    let _turn = crate::common::turn();
    let (mut a, mut b) = (0, 0);
    let color = |s: &Session, l: u64| {
        s.active_comp().unwrap().layer(effectcraft_engine::project::LayerId(l)).unwrap().props.prop("lightOptions/color").unwrap().clone()
    };
    let mut h = harness(|s| {
        a = s.execute("layer.newLight", json!({"kind": "Point"})).unwrap()["layer"].as_u64().unwrap();
        b = s.execute("layer.newLight", json!({"kind": "Point"})).unwrap()["layer"].as_u64().unwrap();
        // The other light starts from another colour: a scrub would move it off the picked one.
        s.execute("prop.set", json!({"layer": b, "prop": color(s, b).uid, "value": [0.1, 0.1, 0.1, 1.0]})).unwrap();
        // Pure red: its marker at the square's top right corner.
        s.execute("prop.set", json!({"layer": a, "prop": color(s, a).uid, "value": [1.0, 0.0, 0.0, 1.0]})).unwrap();
        s.state.selected_layers = vec![effectcraft_engine::project::LayerId(a), effectcraft_engine::project::LayerId(b)];
    });
    let uid = color(&h.state().session, a).uid;
    let p = center(&h, &format!("properties.prop.{uid}.value"));
    click(&mut h, p);
    let square = h.get_by_label("Color field").rect();
    let from = square.right_top();
    h.input_mut().events.push(Event::PointerMoved(from));
    h.step();
    h.input_mut().events.push(Event::PointerButton { pos: from, button: PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.step();
    let to = from + vec2(0.0, 30.0);
    h.input_mut().events.push(Event::PointerMoved(to));
    h.step();
    h.input_mut().events.push(Event::PointerButton { pos: to, button: PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(3);
    let ok = h.get_by_label("OK").rect().center();
    click(&mut h, ok);
    let s = &h.state().session;
    let (va, vb) = (color(s, a).value.components(), color(s, b).value.components());
    assert!(va[0] < 0.95 && va[1] < 1e-6, "the drag picked a darker red: {va:?}");
    for (x, y) in va.iter().zip(&vb) {
        assert!((x - y).abs() < 1e-6, "both lights get the picked colour: {va:?} vs {vb:?}");
    }
}

/// The primitive's Effect Controls hint is longer than a narrow panel (300 pt in the
/// default workspace): it wraps inside the panel instead of running off both sides.
#[test]
fn the_primitive_hint_wraps_inside_a_narrow_effect_controls() {
    let _turn = crate::common::turn();
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Main", "width": 320, "height": 180, "duration": 4, "fps": 24})).unwrap();
    let l = s.execute("layer.new3dPrimitive", json!({"kind": "cube"})).unwrap()["layer"].as_u64().unwrap();
    s.execute("layer.select", json!({"layers": [l]})).unwrap();
    let mut app = EffectcraftApp::new(s);
    app.show_panel(PanelKind::EffectControls);
    app.toggle_maximize(PanelKind::EffectControls);
    let mut h = Harness::builder().with_size(vec2(300.0, 600.0)).build_eframe(|_| app);
    h.run_steps(4);
    let panel = h.state().auto.find("panel.EffectControls").expect("the panel").rect;
    let hint = h.state().auto.find("effectControls.emptyHint").expect("the hint").rect;
    assert!(hint[0] >= panel[0] && hint[0] + hint[2] <= panel[0] + panel[2], "the hint {hint:?} stays inside the panel {panel:?}");
}

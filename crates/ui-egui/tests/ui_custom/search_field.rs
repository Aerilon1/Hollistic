//! The text in a rounded search field (Effects & Presets, Project, Timeline, Home) is
//! vertically centred in the field, like its hint and magnifier icon. The frameless TextEdit was
//! only one row high, so the typed text sat on the field's top edge.

use effectcraft_engine::Session;
use effectcraft_ui_egui::EffectcraftApp;
use egui::{Event, Modifiers, PointerButton, Rect, pos2, vec2};
use egui_kittest::Harness;
use serde_json::json;

/// The vertical centre of the first galley painted this frame whose text is `text`.
fn text_center_y(h: &Harness<'_, EffectcraftApp>, text: &str) -> Option<f32> {
    fn walk(s: &egui::Shape, text: &str) -> Option<f32> {
        match s {
            egui::Shape::Text(t) if t.galley.text() == text => Some((t.pos.y + t.galley.rect.center().y).max(0.0)),
            egui::Shape::Vec(v) => v.iter().find_map(|s| walk(s, text)),
            _ => None,
        }
    }
    h.output().shapes.iter().find_map(|c| walk(&c.shape, text))
}

#[test]
fn typed_and_hint_text_are_centred_in_the_search_field() {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Main", "width": 320, "height": 180, "duration": 4})).unwrap();
    let mut h = Harness::builder().with_size(vec2(1600.0, 1000.0)).build_eframe(|_| EffectcraftApp::new(s));
    // The Effects panel is a tab behind the Media panel in the Editing workspace.
    h.state_mut().show_panel(effectcraft_ui_egui::dock::PanelKind::EffectsPresets);
    h.run_steps(3);
    let e = h.state().auto.find("effects.search").expect("the Effects & Presets search field is on screen").clone();
    let field = Rect::from_min_size(pos2(e.rect[0], e.rect[1]), vec2(e.rect[2], e.rect[3]));
    let hint = text_center_y(&h, "Search effects and presets").expect("hint text painted");
    assert!((hint - field.center().y).abs() <= 1.5, "hint {hint} vs field centre {}", field.center().y);
    let at = field.center();
    h.input_mut().events.push(Event::PointerMoved(at));
    h.run_steps(1);
    h.input_mut().events.push(Event::PointerButton { pos: at, button: PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.run_steps(1);
    h.input_mut().events.push(Event::PointerButton { pos: at, button: PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(2);
    h.input_mut().events.push(Event::Text("Blur".into()));
    h.run_steps(3);
    assert_eq!(h.state().ui.effects_search, "Blur");
    let typed = text_center_y(&h, "Blur").expect("typed text painted");
    assert!((typed - field.center().y).abs() <= 1.5, "typed text {typed} vs field centre {}", field.center().y);
}

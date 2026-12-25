//! A value-field edit in Effect Controls with the playhead on one of a
//! property's selected keys moves the other selected keys by the same change, in one undo step.

use effectcraft_engine::Session;
use effectcraft_project::LayerId;
use effectcraft_ui_egui::EffectcraftApp;
use effectcraft_ui_egui::dock::PanelKind;
use egui::{Event, Modifiers, vec2};
use egui_kittest::Harness;
use serde_json::json;

fn keys(s: &Session, id: LayerId) -> Vec<f64> {
    let p = s.active_comp().unwrap().layer(id).unwrap().props.prop("effects/#1/slider").unwrap().clone();
    p.keys.iter().map(|k| k.value.components()[0]).collect()
}

#[test]
fn a_value_field_edit_on_a_selected_key_moves_the_other_selected_keys() {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Keys", "width": 320, "height": 180, "frameRate": 30, "duration": 4})).unwrap();
    s.execute("layer.newSolid", json!({"name": "Box", "color": "#e04020", "width": 80, "height": 80})).unwrap();
    let id = s.active_comp().unwrap().layers[0].id;
    s.execute("effect.apply", json!({"layers": [id.0], "effect": "Slider Control"})).unwrap();
    for (t, v) in [(0.0, 10.0), (1.0, 20.0), (2.0, 30.0), (3.0, 40.0)] {
        s.execute("prop.addKey", json!({"layer": id.0, "path": "effects/#1/slider", "time": t, "value": v})).unwrap();
    }
    let uid = s.active_comp().unwrap().layer(id).unwrap().props.prop("effects/#1/slider").unwrap().uid;
    s.execute("layer.select", json!({"layers": [id.0]})).unwrap();
    let sel: Vec<_> = [0.0, 1.0, 2.0].iter().map(|t| json!({"layer": id.0, "path": "effects/#1/slider", "time": t})).collect();
    s.execute("keys.select", json!({"keys": sel})).unwrap();
    s.execute("time.set", json!({"time": 1.0})).unwrap();
    let mut h = Harness::builder().with_size(vec2(1680.0, 1000.0)).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(4);
    h.state_mut().show_panel(PanelKind::EffectControls);
    h.run_steps(3);
    let e = h.state().auto.find(&format!("effectControls.prop.{uid}.value")).expect("the value field").clone();
    let at = egui::pos2(e.rect[0] + e.rect[2] / 2.0, e.rect[1] + e.rect[3] / 2.0);
    let steps = h.state().session.history.undo.len();
    h.event(Event::PointerMoved(at));
    h.step();
    for pressed in [true, false] {
        h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed, modifiers: Modifiers::NONE });
        h.step();
    }
    h.run_steps(3);
    h.event(Event::Text("25".into()));
    h.step();
    h.key_press(egui::Key::Enter);
    h.run_steps(4);
    assert_eq!(keys(&h.state().session, id), [15.0, 25.0, 35.0, 40.0], "the selected keys moved by +5, the unselected one stayed");
    assert_eq!(h.state().session.history.undo.len(), steps + 1, "one undo step");
}

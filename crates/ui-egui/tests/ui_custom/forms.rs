//! Forms size themselves for their longest label. Remove Dead Frames' "Sensitivity
//! (0–100, higher removes more)" pushed the value column, the note and OK past the dialog's
//! edge, where a click on OK did nothing.

use effectcraft_engine::Session;
use effectcraft_ui_egui::Dialog;
use effectcraft_ui_egui::EffectcraftApp;
use egui::{Event, Modifiers, pos2, vec2};
use egui_kittest::Harness;
use serde_json::json;

#[test]
fn a_form_with_long_labels_keeps_ok_clickable() {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Forms", "width": 64, "height": 36, "frameRate": 24, "duration": 1})).unwrap();
    let mut h = Harness::builder().with_size(vec2(1600.0, 1000.0)).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(4);
    h.state_mut().dialog = None;
    h.run_steps(2);
    assert!(effectcraft_ui_egui::panels::forms::open_form(h.state_mut(), "footage.removeDeadFrames", &json!({})));
    h.run_steps(6);
    assert_eq!(h.state().dialog, Some(Dialog::Form));
    // Every field's value and the note end left of OK's right edge (nothing wider than the dialog).
    let find = |h: &Harness<'_, EffectcraftApp>, id: &str| h.state().auto.find(id).unwrap_or_else(|| panic!("no {id}")).rect;
    let ok = find(&h, "form.ok");
    for id in ["form.field.method", "form.field.step", "form.field.note"] {
        let r = find(&h, id);
        assert!(r[0] + r[2] <= ok[0] + ok[2] + 0.5, "{id} {r:?} runs past OK {ok:?}");
    }
    // Clicking OK's centre confirms the form.
    let at = pos2(ok[0] + ok[2] / 2.0, ok[1] + ok[3] / 2.0);
    h.event(Event::PointerMoved(at));
    h.step();
    h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.step();
    h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(3);
    assert_ne!(h.state().dialog, Some(Dialog::Form), "OK closed the form");
}

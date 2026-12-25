//! The Left / Right arrow keys move the playhead 1 frame (Shift: 10), like PageUp /
//! PageDown; Ctrl+Left / Right nudge the selected layers sideways instead.

use effectcraft_engine::Session;
use effectcraft_ui_egui::EffectcraftApp;
use egui::{Event, Key, Modifiers};
use egui_kittest::Harness;
use serde_json::json;

fn harness() -> Harness<'static, EffectcraftApp> {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Main", "width": 320, "height": 180, "frameRate": 30, "duration": 10})).unwrap();
    s.execute("layer.newSolid", json!({"name": "Box", "color": "#ff0000", "width": 40, "height": 40})).unwrap();
    let mut h = Harness::builder().with_size(egui::vec2(1600.0, 1000.0)).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(3);
    h
}

fn key(h: &mut Harness<'_, EffectcraftApp>, key: Key, modifiers: Modifiers) {
    h.input_mut().events.push(Event::Key { key, physical_key: None, pressed: true, repeat: false, modifiers });
    h.input_mut().events.push(Event::Key { key, physical_key: None, pressed: false, repeat: false, modifiers });
    h.run_steps(2);
}

fn frame(h: &Harness<'_, EffectcraftApp>) -> i64 {
    let s = &h.state().session;
    s.active_comp().unwrap().frame_rate.frame_at(s.time())
}

fn position(h: &Harness<'_, EffectcraftApp>) -> [f64; 3] {
    h.state().session.active_comp().unwrap().layers[0].props.prop("transform/position").unwrap().value.as_vec3()
}

#[test]
fn arrow_keys_step_frames_and_ctrl_arrows_nudge() {
    let mut h = harness();
    h.state_mut().session.execute("layer.select", json!({"layers": ["Box"]})).unwrap();
    h.run_steps(2);
    let start = position(&h);
    key(&mut h, Key::ArrowRight, Modifiers::NONE);
    assert_eq!(frame(&h), 1, "Right: next frame");
    key(&mut h, Key::ArrowRight, Modifiers::SHIFT);
    assert_eq!(frame(&h), 11, "Shift+Right: 10 frames on");
    key(&mut h, Key::ArrowLeft, Modifiers::NONE);
    assert_eq!(frame(&h), 10, "Left: previous frame");
    key(&mut h, Key::ArrowLeft, Modifiers::SHIFT);
    assert_eq!(frame(&h), 0, "Shift+Left: 10 frames back");
    key(&mut h, Key::PageDown, Modifiers::NONE);
    assert_eq!(frame(&h), 1, "PageDown still steps");
    assert_eq!(position(&h), start, "plain arrows don't move the layer");
    // Ctrl+Left / Right nudge the selected layer (over the Timeline, which has the focus).
    key(&mut h, Key::ArrowRight, Modifiers::COMMAND);
    assert_eq!(frame(&h), 1, "Ctrl+Right doesn't step");
    assert!(position(&h)[0] > start[0], "Ctrl+Right nudges right: {:?}", position(&h));
}

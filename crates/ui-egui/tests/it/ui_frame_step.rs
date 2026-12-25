//! Stepping the current time from the keyboard: Page Down / Page Up and Cmd+Right / Cmd+Left
//! Arrow move one frame, with Shift ten.
//!
//! In this build the plain Left / Right arrows step frames (Shift: ten) and Cmd+arrows
//! nudge the selected layers sideways; the
//! tests below check that mapping under upstream's names.

use effectcraft_engine::Session;
use effectcraft_ui_egui::EffectcraftApp;
use effectcraft_ui_egui::dock::PanelKind;
use egui::{Event, Key, Modifiers};
use egui_kittest::Harness;
use serde_json::json;

fn key(h: &mut Harness<'_, EffectcraftApp>, key: Key, modifiers: Modifiers) {
    h.event(Event::Key { key, physical_key: None, pressed: true, repeat: false, modifiers });
    h.step();
    h.event(Event::Key { key, physical_key: None, pressed: false, repeat: false, modifiers });
    h.step();
}

#[test]
fn cmd_arrows_step_the_current_frame() {
    let mut session = Session::default();
    session.execute("comp.new", json!({"name": "Main", "width": 320, "height": 180, "frameRate": 30.0, "duration": 4.0})).unwrap();
    session.execute("sequence.convert", json!({"on": false})).unwrap(); // comp.new makes a sequence; this tests a plain comp
    let cid = session.state.active_comp.unwrap();
    let mut h = Harness::builder().with_size(egui::vec2(1400.0, 900.0)).build_eframe(|_| EffectcraftApp::new(session));
    h.run_steps(2);
    let frame = |h: &Harness<'_, EffectcraftApp>| {
        let app = h.state();
        app.session.project.comp(cid).unwrap().frame_rate.frame_at(app.session.time())
    };
    assert_eq!(frame(&h), 0);
    let cmd = Modifiers::COMMAND;
    let cmd_shift = Modifiers::COMMAND | Modifiers::SHIFT;
    key(&mut h, Key::ArrowRight, Modifiers::NONE);
    assert_eq!(frame(&h), 1);
    key(&mut h, Key::PageDown, Modifiers::NONE);
    assert_eq!(frame(&h), 2);
    key(&mut h, Key::ArrowRight, Modifiers::SHIFT);
    assert_eq!(frame(&h), 12);
    key(&mut h, Key::ArrowLeft, Modifiers::NONE);
    assert_eq!(frame(&h), 11);
    key(&mut h, Key::ArrowLeft, Modifiers::SHIFT);
    assert_eq!(frame(&h), 1);
    // Cmd(+Shift)+arrows nudge layers, not the time.
    key(&mut h, Key::ArrowRight, cmd);
    key(&mut h, Key::ArrowRight, cmd_shift);
    assert_eq!(frame(&h), 1);
}

/// With a layer selected, the plain arrow keys nudge it (1 screen pixel at the viewer
/// magnification, 10 with Shift), as After Effects does.
#[test]
fn plain_arrows_nudge_the_selected_layer() {
    use effectcraft_engine::project::LayerId;
    let mut session = Session::default();
    session.execute("comp.new", json!({"name": "Main", "width": 320, "height": 180, "frameRate": 30.0, "duration": 4.0})).unwrap();
    session.execute("sequence.convert", json!({"on": false})).unwrap(); // comp.new makes a sequence; this tests a plain comp
    let lid = session.execute("layer.newSolid", json!({"name": "Box", "width": 40, "height": 40, "color": "#ff0000"})).unwrap()["layer"].as_u64().unwrap();
    session.execute("layer.select", json!({"layers": [lid]})).unwrap();
    let mut h = Harness::builder().with_size(egui::vec2(1400.0, 900.0)).build_eframe(|_| EffectcraftApp::new(session));
    h.run_steps(2);
    let x = |h: &Harness<'_, EffectcraftApp>| {
        h.state().session.active_comp().unwrap().layer(LayerId(lid)).unwrap().props.prop("transform/position").unwrap().value.as_vec3()[0]
    };
    let frame = |h: &Harness<'_, EffectcraftApp>| {
        let app = h.state();
        app.session.time()
    };
    let (x0, t0) = (x(&h), frame(&h));
    // Sideways nudges are Cmd+arrows.
    key(&mut h, Key::ArrowRight, Modifiers::COMMAND);
    assert!(x(&h) > x0, "Cmd+ArrowRight nudges the layer right (from {x0})");
    assert_eq!(frame(&h), t0, "nudging does not move the time");
    let x1 = x(&h);
    key(&mut h, Key::ArrowRight, Modifiers::COMMAND | Modifiers::SHIFT);
    let x2 = x(&h);
    assert!(x2 > x1 + (x1 - x0) * 5.0, "Cmd+Shift+ArrowRight nudges ten times further (from {x1})");
    key(&mut h, Key::ArrowLeft, Modifiers::COMMAND);
    assert!(x(&h) < x2, "Cmd+ArrowLeft nudges back (from {x2})");
}

/// The arrows nudge the selected layer from any panel except Project, which owns them for
/// its own keyboard navigation.
#[test]
fn arrows_nudge_from_any_panel_but_project() {
    use effectcraft_engine::project::LayerId;
    let mut session = Session::default();
    session.execute("comp.new", json!({"name": "Main", "width": 320, "height": 180, "frameRate": 30.0, "duration": 4.0})).unwrap();
    session.execute("sequence.convert", json!({"on": false})).unwrap(); // comp.new makes a sequence; this tests a plain comp
    let lid = session.execute("layer.newSolid", json!({"name": "Box", "width": 40, "height": 40, "color": "#ff0000"})).unwrap()["layer"].as_u64().unwrap();
    session.execute("layer.select", json!({"layers": [lid]})).unwrap();
    let mut h = Harness::builder().with_size(egui::vec2(1400.0, 900.0)).build_eframe(|_| EffectcraftApp::new(session));
    h.run_steps(2);
    let x = |h: &Harness<'_, EffectcraftApp>| {
        h.state().session.active_comp().unwrap().layer(LayerId(lid)).unwrap().props.prop("transform/position").unwrap().value.as_vec3()[0]
    };
    h.state_mut().ui.focused = PanelKind::EffectControls;
    h.run_steps(2);
    let x0 = x(&h);
    key(&mut h, Key::ArrowRight, Modifiers::COMMAND);
    assert!(x(&h) > x0, "arrows nudge with Effect Controls focused (from {x0})");
    // Project owns the arrows for its item navigation: the layer stays put.
    h.state_mut().ui.focused = PanelKind::Project;
    h.run_steps(2);
    let x1 = x(&h);
    key(&mut h, Key::ArrowRight, Modifiers::COMMAND);
    assert_eq!(x(&h), x1, "arrows do not nudge with Project focused");
    // Nor step the time.
    let t = h.state().session.time();
    key(&mut h, Key::ArrowRight, Modifiers::NONE);
    assert_eq!(h.state().session.time(), t, "the plain arrows don't step frames with Project focused");
}

//! The Brush, Clone Stamp and Eraser paint in the Layer panel only. Dragged in the
//! viewer they used to do nothing at all; now the status bar says where to paint.

use effectcraft_engine::Session;
use effectcraft_ui_egui::EffectcraftApp;
use effectcraft_ui_egui::panels::viewer::comp_to_screen;
use effectcraft_ui_egui::state::Tool;
use egui::{Event, Modifiers, vec2};
use egui_kittest::Harness;
use serde_json::json;

#[test]
fn a_paint_drag_in_the_viewer_says_to_paint_in_the_layer_panel() {
    for tool in [Tool::Brush, Tool::Clone, Tool::Eraser] {
        let mut s = Session::default();
        s.execute("comp.new", json!({"name": "Main", "width": 640, "height": 360, "duration": 4})).unwrap();
        let solid = s.execute("layer.newSolid", json!({"name": "A", "color": "#e04020"})).unwrap()["layer"].as_u64().unwrap();
        s.execute("layer.select", json!({"layers": [solid]})).unwrap();
        let mut h = Harness::builder().with_size(vec2(1600.0, 1000.0)).build_eframe(|_| EffectcraftApp::new(s));
        h.run_steps(4);
        h.state_mut().ui.tool = tool;
        h.run_steps(4);
        h.state_mut().ui.status.clear();
        let from = comp_to_screen(&h.ctx, [300.0, 180.0]).unwrap();
        let to = comp_to_screen(&h.ctx, [380.0, 220.0]).unwrap();
        let undo = h.state().session.history.undo.len();
        h.input_mut().events.push(Event::PointerMoved(from));
        h.step();
        h.input_mut().events.push(Event::PointerButton { pos: from, button: egui::PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
        h.step();
        for i in 1..=10 {
            h.input_mut().events.push(Event::PointerMoved(from + (to - from) * (i as f32 / 10.0)));
            h.step();
        }
        h.input_mut().events.push(Event::PointerButton { pos: to, button: egui::PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
        h.run_steps(3);
        let status = h.state().ui.status.clone();
        assert!(status.contains("Clip Viewer") && status.contains("double-click"), "{tool:?}: {status:?}");
        assert_eq!(h.state().session.history.undo.len(), undo, "{tool:?}: nothing was painted or moved");
    }
}

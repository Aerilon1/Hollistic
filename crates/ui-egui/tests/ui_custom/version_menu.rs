//! The Edit toolbar's Version drop-down makes a 9:16 / 1:1 / 4:5 copy of the sequence.

use effectcraft_engine::Session;
use effectcraft_ui_egui::EffectcraftApp;
use egui::{Event, Modifiers, PointerButton, Pos2, pos2, vec2};
use egui_kittest::Harness;
use serde_json::json;

fn center(h: &Harness<'_, EffectcraftApp>, id: &str) -> Pos2 {
    let r = h.state().auto.find(id).unwrap_or_else(|| panic!("no {id}")).rect;
    pos2(r[0] + r[2] / 2.0, r[1] + r[3] / 2.0)
}

fn click(h: &mut Harness<'_, EffectcraftApp>, p: Pos2) {
    h.input_mut().events.push(Event::PointerMoved(p));
    h.step();
    h.input_mut().events.push(Event::PointerButton { pos: p, button: PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.step();
    h.input_mut().events.push(Event::PointerButton { pos: p, button: PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(3);
}

/// Item 5: the Version button opens a menu whose rows run `sequence.makeVersion`.
#[test]
fn the_version_button_makes_a_copy_in_each_aspect() {
    let _turn = crate::common::turn();
    let mut s = Session::default();
    s.execute("project.setup", json!({"name": "Master", "width": 1280, "height": 720, "frameRate": 30, "duration": 30})).unwrap();
    s.execute("layer.newSolid", json!({"width": 1280, "height": 720})).unwrap();
    let mut h = Harness::builder().with_size(vec2(2000.0, 1000.0)).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(5);
    let master = h.state().session.active_comp_id().unwrap();
    for (row, size) in [(0usize, (720, 1280)), (1, (720, 720)), (2, (720, 900))] {
        h.state_mut().session.open_comp(master);
        h.run_steps(3);
        let at = center(&h, "edit.toolbar.version");
        click(&mut h, at);
        let at = center(&h, &format!("edit.toolbar.version.{row}"));
        click(&mut h, at);
        h.run_steps(3);
        let ran: Vec<String> = h.state().session.journal.iter().map(|(id, _)| id.clone()).collect();
        assert!(ran.iter().any(|i| i == "sequence.makeVersion"), "row {row}: {ran:?} {:?}", h.state().ui.status);
        let c = h.state().session.active_comp().unwrap();
        assert_eq!((c.width, c.height), size, "row {row}");
    }
}

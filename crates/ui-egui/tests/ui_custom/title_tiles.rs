//! The Edit toolbar's Title drop-down and the Properties panel's text field.

use effectcraft_engine::Session;
use effectcraft_engine::keyframe::{TextDoc, Value as KV};
use effectcraft_engine::project::LayerId;
use effectcraft_ui_egui::EffectcraftApp;
use effectcraft_ui_egui::dock::PanelKind;
use egui::{Event, Modifiers, PointerButton, Pos2, pos2, vec2};
use egui_kittest::Harness;
use serde_json::json;

fn rect(h: &Harness<'_, EffectcraftApp>, id: &str) -> [f32; 4] {
    h.state().auto.find(id).unwrap_or_else(|| panic!("no {id}")).rect
}

fn center(h: &Harness<'_, EffectcraftApp>, id: &str) -> Pos2 {
    let r = rect(h, id);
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

fn sequence_harness() -> Harness<'static, EffectcraftApp> {
    let mut s = Session::default();
    s.execute("project.setup", json!({"name": "Master", "width": 1280, "height": 720, "frameRate": 30, "duration": 30})).unwrap();
    let mut h = Harness::builder().with_size(vec2(1700.0, 1000.0)).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(5);
    h
}

/// The Title button opens a menu whose rows run the commands.
#[test]
fn the_title_button_opens_a_menu_whose_rows_run_the_title_commands() {
    let _turn = crate::common::turn();
    let mut h = sequence_harness();
    // (row, the layers a row adds)
    // Hollistic: Title, Lower Third, Credits (roll), Adjustment Layer.
    for (row, added) in [(0usize, 1usize), (1, 1), (2, 3)] {
        let before = h.state().session.active_comp().unwrap().layers.len();
        let at = center(&h, "edit.toolbar.title");
        click(&mut h, at);
        let at = center(&h, &format!("edit.toolbar.title.{row}"));
        click(&mut h, at);
        h.run_steps(3);
        let comp = h.state().session.active_comp().unwrap();
        assert_eq!(comp.layers.len(), before + added, "row {row}: {:?}", h.state().ui.status);
        // The playhead stays at 0 and the next title would overlap: move it on.
        h.state_mut().session.execute("time.set", json!({"time": 40.0 * (row as f64)})).ok();
    }
    let ran: Vec<String> = h.state().session.journal.iter().map(|(id, _)| id.clone()).collect();
    assert!(ran.iter().any(|i| i == "clip.addCredits") && ran.iter().any(|i| i == "clip.addTitle"), "{ran:?}");
}

/// a title added from the toolbar is ready to type in, its words selected.
#[test]
fn a_new_title_is_ready_to_type_in() {
    let _turn = crate::common::turn();
    let mut h = sequence_harness();
    let at = center(&h, "edit.toolbar.title");
    click(&mut h, at);
    let at = center(&h, "edit.toolbar.title.0");
    click(&mut h, at);
    h.run_steps(3);
    let s = &h.state().session;
    let edit = s.state.text_edit.clone().expect("the title is being edited");
    assert_eq!(edit.anchor, 0);
    assert!(edit.caret > 0, "all its words are selected");
    assert_eq!(s.state.selected_layers, vec![edit.layer]);
}

/// Typing in the Properties text field changes the layer's text once, on commit.
#[test]
fn typing_in_the_properties_text_field_commits_one_edit_when_it_loses_focus() {
    let _turn = crate::common::turn();
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "T", "width": 1920, "height": 1080, "duration": 10, "fps": 30})).unwrap();
    let layer = s.execute("layer.newText", json!({"text": "Old"})).unwrap()["layer"].as_u64().unwrap();
    s.execute("layer.select", json!({"layers": [layer]})).unwrap();
    let mut app = EffectcraftApp::new(s);
    app.show_page(effectcraft_ui_egui::dock::Page::Properties);
    let mut h = Harness::builder().with_size(vec2(1600.0, 1000.0)).build_eframe(|_| app);
    h.run_steps(5);
    let at = center(&h, "properties.text.text");
    click(&mut h, at);
    let steps = h.state().session.history.undo.len();
    for ch in ["N", "e", "w"] {
        h.event(Event::Text(ch.into()));
        h.run_steps(2);
    }
    assert_eq!(h.state().session.history.undo.len(), steps, "typing alone changes nothing");
    click(&mut h, pos2(5.0, 500.0));
    h.run_steps(3);
    let l = h.state().session.active_comp().unwrap().layer(LayerId(layer)).unwrap().clone();
    let KV::Text(d): &KV = &l.props.prop("text/sourceText").unwrap().value else { panic!("text") };
    let d: TextDoc = d.as_ref().clone();
    assert!(d.text.contains("New"), "{:?}", d.text);
    let sets = h.state().session.journal.iter().filter(|(id, p)| id == "layer.setText" && p.get("text").is_some()).count();
    assert_eq!(sets, 1, "one commit");
    assert_eq!(h.state().session.history.undo.len(), steps + 1, "one undo step");
}

// ----------------------------------------------------------------

/// Two text layers, `a` selected, the Properties panel open: (harness, a, b).
fn two_text_layers() -> (Harness<'static, EffectcraftApp>, u64, u64) {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "T", "width": 1920, "height": 1080, "duration": 10, "fps": 30})).unwrap();
    let b = s.execute("layer.newText", json!({"text": "Bee"})).unwrap()["layer"].as_u64().unwrap();
    let a = s.execute("layer.newText", json!({"text": "Old"})).unwrap()["layer"].as_u64().unwrap();
    s.execute("layer.select", json!({"layers": [a]})).unwrap();
    let mut app = EffectcraftApp::new(s);
    app.show_page(effectcraft_ui_egui::dock::Page::Properties);
    let mut h = Harness::builder().with_size(vec2(1600.0, 1000.0)).build_eframe(|_| app);
    h.run_steps(5);
    (h, a, b)
}

fn text_of(h: &Harness<'_, EffectcraftApp>, id: u64) -> String {
    let l = h.state().session.active_comp().unwrap().layer(LayerId(id)).unwrap().clone();
    let KV::Text(d): &KV = &l.props.prop("text/sourceText").unwrap().value else { panic!("text") };
    d.text.clone()
}

fn type_new(h: &mut Harness<'_, EffectcraftApp>) {
    let at = center(h, "properties.text.text");
    click(h, at);
    for ch in ["N", "e", "w"] {
        h.event(Event::Text(ch.into()));
        h.run_steps(2);
    }
}

/// Review: another layer selected mid-edit: the typing goes to the layer it was typed for, once,
/// and never to the newly selected one.
#[test]
fn selecting_another_layer_mid_edit_commits_the_typing_to_the_first_layer() {
    let _turn = crate::common::turn();
    let (mut h, a, b) = two_text_layers();
    type_new(&mut h);
    h.state_mut().session.execute("layer.select", json!({"layers": [b]})).unwrap();
    h.run_steps(5);
    assert!(text_of(&h, a).contains("New"), "{:?}", text_of(&h, a));
    assert_eq!(text_of(&h, b), "Bee", "no write to the other layer");
    let sets = h.state().session.journal.iter().filter(|(id, p)| id == "layer.setText" && p.get("text").is_some()).count();
    assert_eq!(sets, 1, "one commit");
    // Going back to the first layer shows its committed text, and nothing commits again.
    h.state_mut().session.execute("layer.select", json!({"layers": [a]})).unwrap();
    h.run_steps(5);
    let sets = h.state().session.journal.iter().filter(|(id, p)| id == "layer.setText" && p.get("text").is_some()).count();
    assert_eq!(sets, 1);
}

/// Review: the Properties panel (the Inspector) closed mid-edit: the typing is committed, not lost.
#[test]
fn closing_the_properties_panel_mid_edit_keeps_the_typing() {
    let _turn = crate::common::turn();
    let (mut h, a, _) = two_text_layers();
    type_new(&mut h);
    h.state_mut().close_panel(PanelKind::EffectControls);
    h.run_steps(5);
    assert!(text_of(&h, a).contains("New"), "{:?}", text_of(&h, a));
}

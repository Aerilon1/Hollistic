//! Hollistic: the Inspector's effect controls take a pointer click however it arrives, keep the
//! keyboard inside an open drop-down list, and are named for UI Automation (AccessKit), as an agent
//! driving the app found them on 2026-11-16 with the Warp Stabilizer's Method and Preserve Scale.

use effectcraft_engine::Session;
use effectcraft_ui_egui::EffectcraftApp;
use effectcraft_ui_egui::dock::PanelKind;
use egui::accesskit::{Action, ActionRequest, Role, Toggled};
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use serde_json::{Value, json};

/// The Warp Stabilizer's settings used here (their uids).
struct Warp {
    layer: u64,
    method: u64,
    preserve: u64,
    framing: u64,
}

fn uid(s: &mut Session, layer: u64, path: &str) -> u64 {
    s.execute("prop.get", json!({"layer": layer, "path": path})).unwrap()["uid"].as_u64().unwrap()
}

fn harness() -> (Harness<'static, EffectcraftApp>, Warp) {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Stabilize", "width": 64, "height": 36, "frameRate": 30, "duration": 2})).unwrap();
    s.execute("sequence.convert", json!({"on": false})).unwrap(); // a plain comp, as the other Effect Controls tests
    let layer = s.execute("layer.newSolid", json!({"name": "Ride", "color": "#406080"})).unwrap()["layer"].as_u64().unwrap();
    s.execute("effect.apply", json!({"layers": [layer], "effect": "ec.distort.warpstabilizer"})).unwrap();
    let w = Warp {
        layer,
        method: uid(&mut s, layer, "effects/#1/stabilization/method"),
        preserve: uid(&mut s, layer, "effects/#1/stabilization/preserveScale"),
        framing: uid(&mut s, layer, "effects/#1/borders/framing"),
    };
    s.state.selected_layers = vec![effectcraft_engine::project::LayerId(layer)];
    s.state.selected_props.clear();
    let mut app = EffectcraftApp::new(s);
    app.show_panel(PanelKind::EffectControls);
    app.toggle_maximize(PanelKind::EffectControls);
    let mut h = Harness::builder().with_size(egui::vec2(900.0, 800.0)).with_step_dt(1.0 / 60.0).build_eframe(|_| app);
    h.run_steps(6);
    (h, w)
}

fn value(h: &mut Harness<'_, EffectcraftApp>, w: &Warp, prop: u64) -> Value {
    h.state_mut().session.execute("prop.get", json!({"layer": w.layer, "prop": prop})).unwrap()["value"].clone()
}

fn rect_of(h: &Harness<'_, EffectcraftApp>, id: &str) -> egui::Rect {
    let e = h.state().auto.previous.iter().chain(h.state().auto.elements.iter()).find(|e| e.id == id).unwrap_or_else(|| panic!("no {id}")).clone();
    egui::Rect::from_min_size(egui::pos2(e.rect[0], e.rect[1]), egui::vec2(e.rect[2], e.rect[3]))
}

fn button(pos: egui::Pos2, pressed: bool) -> egui::Event {
    egui::Event::PointerButton { pos, button: egui::PointerButton::Primary, pressed, modifiers: Default::default() }
}

/// A click spread over frames, as a hand makes it.
fn click(h: &mut Harness<'_, EffectcraftApp>, pos: egui::Pos2) {
    h.event(egui::Event::PointerMoved(pos));
    h.step();
    h.event(button(pos, true));
    h.step();
    h.event(button(pos, false));
    h.run_steps(3);
}

/// A click as injected input often arrives in a busy frame (Windows `SendInput`): the pointer
/// jumps from far away, presses and releases, all in one frame.
fn instant_click(h: &mut Harness<'_, EffectcraftApp>, pos: egui::Pos2) {
    h.event(egui::Event::PointerMoved(egui::pos2(5.0, 795.0)));
    h.run_steps(2);
    h.event(egui::Event::PointerMoved(pos));
    h.event(button(pos, true));
    h.event(button(pos, false));
    h.run_steps(3);
}

fn list_open(h: &Harness<'_, EffectcraftApp>) -> bool {
    h.query_by_role_and_label(Role::ListItem, "Perspective").is_some()
}

fn focused_label(h: &Harness<'_, EffectcraftApp>) -> Option<String> {
    h.root().children_recursive().find(|n| n.is_focused()).and_then(|n| n.accesskit_node().label())
}

/// Issue 1: a pointer click reaches the effect's checkbox and drop-down, both as a hand clicks
/// and as injected input (one frame). (A real `SendInput` click in the live app could not be
/// tried in the session that fixed this; see the commit.)
#[test]
fn inspector_checkbox_and_dropdown_take_pointer_clicks() {
    let (mut h, w) = harness();
    let check = rect_of(&h, &format!("effectControls.prop.{}.value", w.preserve)).center();
    click(&mut h, check);
    assert_eq!(value(&mut h, &w, w.preserve), json!(true));
    instant_click(&mut h, check);
    assert_eq!(value(&mut h, &w, w.preserve), json!(false));

    let method = rect_of(&h, &format!("effectControls.prop.{}.value", w.method)).center();
    instant_click(&mut h, method);
    assert!(list_open(&h), "the Method list opens on a one-frame click");
    let entry = h.get_by_role_and_label(Role::ListItem, "Position, Scale, Rotation").rect().center();
    instant_click(&mut h, entry);
    assert_eq!(value(&mut h, &w, w.method), json!(1));
    assert!(!list_open(&h));
    click(&mut h, method);
    assert!(list_open(&h), "the Method list opens on a click");
    let entry = h.get_by_role_and_label(Role::ListItem, "Perspective").rect().center();
    click(&mut h, entry);
    assert_eq!(value(&mut h, &w, w.method), json!(2));
}

/// Issue 2: with the list open, Up / Down move within it (not to the Inspector's next controls
/// under it) and Enter picks the entry; the keyboard then goes back to the drop-down.
#[test]
fn arrows_stay_in_an_open_inspector_list_and_enter_picks() {
    let (mut h, w) = harness();
    h.get_by_role_and_label(Role::ComboBox, "Method").focus();
    h.run_steps(2);
    h.key_press(egui::Key::Space);
    h.run_steps(2);
    assert!(list_open(&h), "Space opens the focused drop-down");
    assert_eq!(focused_label(&h).as_deref(), Some("Subspace Warp"), "the keyboard starts on the current entry");
    for (key, expect) in [
        (egui::Key::ArrowUp, "Perspective"),
        (egui::Key::ArrowUp, "Position, Scale, Rotation"),
        (egui::Key::ArrowDown, "Perspective"),
        (egui::Key::ArrowUp, "Position, Scale, Rotation"),
    ] {
        h.key_press(key);
        h.run_steps(2);
        assert_eq!(focused_label(&h).as_deref(), Some(expect), "after {key:?}");
        assert!(list_open(&h));
    }
    h.key_press(egui::Key::Enter);
    h.run_steps(3);
    assert_eq!(value(&mut h, &w, w.method), json!(1), "Enter picks the focused entry");
    assert_eq!(value(&mut h, &w, w.framing), json!(2), "Framing is untouched");
    assert!(!list_open(&h));
    assert_eq!(focused_label(&h).as_deref(), Some("Method"), "the keyboard is back on the drop-down");

    // Home / End, and the ends hold.
    h.key_press(egui::Key::Space);
    h.run_steps(2);
    for (key, expect) in
        [(egui::Key::End, "Subspace Warp"), (egui::Key::ArrowDown, "Subspace Warp"), (egui::Key::Home, "Position"), (egui::Key::ArrowUp, "Position")]
    {
        h.key_press(key);
        h.run_steps(2);
        assert_eq!(focused_label(&h).as_deref(), Some(expect), "after {key:?}");
    }
    h.key_press(egui::Key::Escape);
    h.run_steps(2);
    assert!(!list_open(&h));
    assert_eq!(value(&mut h, &w, w.method), json!(1), "Escape picks nothing");

    // Opened with the mouse, the first arrow starts at the current entry.
    let method = rect_of(&h, &format!("effectControls.prop.{}.value", w.method)).center();
    click(&mut h, method);
    assert!(list_open(&h));
    h.key_press(egui::Key::ArrowDown);
    h.run_steps(2);
    assert_eq!(focused_label(&h).as_deref(), Some("Position, Scale, Rotation"));
    h.key_press(egui::Key::ArrowDown);
    h.run_steps(2);
    h.key_press(egui::Key::Enter);
    h.run_steps(3);
    assert_eq!(value(&mut h, &w, w.method), json!(2));
    assert_eq!(value(&mut h, &w, w.framing), json!(2));
}

fn accesskit(h: &mut Harness<'_, EffectcraftApp>, role: Role, label: &str, action: Action) {
    let (target_node, target_tree) = h.get_by_role_and_label(role, label).accesskit_node().locate();
    h.event(egui::Event::AccessKitActionRequest(ActionRequest { action, target_node, target_tree, data: None }));
    h.run_steps(3);
}

/// Issue 3: effect checkboxes and stopwatches have roles and names, a drop-down's ExpandCollapse
/// works, and its entries are list items that Select() picks.
#[test]
fn inspector_controls_are_named_for_ui_automation() {
    let (mut h, w) = harness();
    let check = h.get_by_role_and_label(Role::CheckBox, "Preserve Scale");
    assert_eq!(check.accesskit_node().toggled(), Some(Toggled::False));
    let stopwatch = h.get_by_role_and_label(Role::Button, "Animate Preserve Scale");
    assert_eq!(stopwatch.accesskit_node().toggled(), Some(Toggled::False));
    accesskit(&mut h, Role::CheckBox, "Preserve Scale", Action::Click);
    assert_eq!(value(&mut h, &w, w.preserve), json!(true));
    assert_eq!(h.get_by_role_and_label(Role::CheckBox, "Preserve Scale").accesskit_node().toggled(), Some(Toggled::True));

    let combo = h.get_by_role_and_label(Role::ComboBox, "Method");
    assert_eq!(combo.accesskit_node().value().as_deref(), Some("Subspace Warp"));
    assert_eq!(combo.accesskit_node().data().is_expanded(), Some(false));
    assert!(combo.accesskit_node().data().supports_action(Action::Expand));
    accesskit(&mut h, Role::ComboBox, "Method", Action::Expand);
    assert!(list_open(&h), "Expand opens the list");
    let combo = h.get_by_role_and_label(Role::ComboBox, "Method");
    assert_eq!(combo.accesskit_node().data().is_expanded(), Some(true));
    assert!(combo.accesskit_node().data().supports_action(Action::Collapse));
    let current = h.get_by_role_and_label(Role::ListItem, "Subspace Warp");
    assert_eq!(current.accesskit_node().is_selected(), Some(true));
    accesskit(&mut h, Role::ComboBox, "Method", Action::Collapse);
    assert!(!list_open(&h), "Collapse closes it");
    assert_eq!(h.get_by_role_and_label(Role::ComboBox, "Method").accesskit_node().data().is_expanded(), Some(false));

    // SelectionItem.Select() is a click on the entry.
    accesskit(&mut h, Role::ComboBox, "Method", Action::Expand);
    accesskit(&mut h, Role::ListItem, "Position", Action::Click);
    assert_eq!(value(&mut h, &w, w.method), json!(0));
    assert!(!list_open(&h));
}

//! Hollistic: a property's right-click menu in the inspector (the Properties page's
//! rows and Effect Controls' rows): Add Expression with its editor row, Remove Expression, Reset,
//! Separate Dimensions and the Keyframes submenu, all without the layer timeline.
//!
//! These draw the viewer, so they take turns (`render_turn`).

use effectcraft_engine::Session;
use effectcraft_engine::keyframe::Value as KV;
use effectcraft_engine::project::LayerId;
use effectcraft_ui_egui::EffectcraftApp;
use egui::{Event, Key, Modifiers, PointerButton, Pos2, pos2, vec2};
use egui_kittest::Harness;
use serde_json::json;

fn render_turn() -> std::sync::MutexGuard<'static, ()> {
    crate::common::turn()
}

/// A sequence with one selected colour clip, in the Editing workspace, the Inspector on `page`.
fn harness(page: &str) -> (Harness<'static, EffectcraftApp>, LayerId) {
    let mut s = Session::default();
    s.execute("project.setup", json!({"name": "Master", "width": 320, "height": 180, "frameRate": 30, "duration": 10})).unwrap();
    let id = LayerId(
        s.execute("clip.addLayer", json!({"kind": "solid", "color": "#00a0ff", "lane": 0, "time": 0.0, "duration": 5.0})).unwrap()["layer"].as_u64().unwrap(),
    );
    s.execute("layer.select", json!({"layers": [id.0]})).unwrap();
    let mut h = Harness::builder().with_size(vec2(1600.0, 1000.0)).build_eframe(|_| EffectcraftApp::new(s));
    h.state_mut().set_workspace("Editing");
    h.run_steps(5);
    click(&mut h, &format!("page.{page}"));
    (h, id)
}

fn center(h: &Harness<'_, EffectcraftApp>, id: &str) -> Pos2 {
    let e = h.state().auto.find(id).unwrap_or_else(|| panic!("no {id}"));
    pos2(e.rect[0] + e.rect[2] / 2.0, e.rect[1] + e.rect[3] / 2.0)
}

fn has(h: &Harness<'_, EffectcraftApp>, id: &str) -> bool {
    h.state().auto.find(id).is_some()
}

fn press(h: &mut Harness<'_, EffectcraftApp>, id: &str, button: PointerButton) {
    let p = center(h, id);
    h.input_mut().events.push(Event::PointerMoved(p));
    h.step();
    for pressed in [true, false] {
        h.input_mut().events.push(Event::PointerButton { pos: p, button, pressed, modifiers: Modifiers::NONE });
        h.step();
    }
    h.run_steps(4);
}

fn click(h: &mut Harness<'_, EffectcraftApp>, id: &str) {
    press(h, id, PointerButton::Primary);
}

/// Right-click `row` and pick `item` from its menu.
fn menu(h: &mut Harness<'_, EffectcraftApp>, row: &str, base: &str, item: &str) {
    press(h, row, PointerButton::Secondary);
    click(h, &format!("{base}.menu.{item}"));
}

fn key(h: &mut Harness<'_, EffectcraftApp>, key: Key, modifiers: Modifiers) {
    h.input_mut().events.push(Event::Key { key, physical_key: None, pressed: true, repeat: false, modifiers });
    h.input_mut().events.push(Event::Key { key, physical_key: None, pressed: false, repeat: false, modifiers });
    h.run_steps(3);
}

fn uid(h: &Harness<'_, EffectcraftApp>, id: LayerId, path: &str) -> u64 {
    h.state().session.active_comp().unwrap().layer(id).unwrap().props.prop(path).unwrap_or_else(|| panic!("no {path}")).uid
}

fn prop(h: &Harness<'_, EffectcraftApp>, id: LayerId, path: &str) -> effectcraft_engine::project::Property {
    h.state().session.active_comp().unwrap().layer(id).unwrap().props.prop(path).unwrap().clone()
}

fn value_at(h: &mut Harness<'_, EffectcraftApp>, id: LayerId, path: &str, t: f64) -> serde_json::Value {
    h.state_mut().session.execute("prop.get", json!({"layer": id.0, "path": path, "time": t})).unwrap()
}

/// Right-click Rotation ▸ Add Expression: the expression row opens with its text selected, typing
/// replaces it and Ctrl+Enter sets it; the value follows. Then Disable, Remove Expression.
#[test]
fn add_expression_from_the_menu_and_type_it() {
    let _turn = render_turn();
    let (mut h, id) = harness("properties");
    let rot = uid(&h, id, "transform/rotation");
    let base = format!("properties.prop.{rot}");
    assert!(!has(&h, &format!("{base}.expression")), "no expression row yet");
    menu(&mut h, &format!("{base}.label"), &base, "addExpression");
    assert!(prop(&h, id, "transform/rotation").expr.is_some(), "Add Expression adds one");
    assert!(has(&h, &format!("{base}.expression")), "the expression row under the property");
    assert!(h.ctx.memory(|m| m.focused()).is_some(), "the expression editor has the keyboard");
    h.input_mut().events.push(Event::Text("time * 90".into()));
    h.run_steps(2);
    key(&mut h, Key::Enter, Modifiers::COMMAND);
    let e = prop(&h, id, "transform/rotation").expr.unwrap();
    assert_eq!(e.text, "time * 90");
    assert!(e.enabled);
    let v = value_at(&mut h, id, "transform/rotation", 1.0);
    assert!(v.to_string().contains("90"), "the expression drives the value: {v}");

    // "=" turns it off, the menu back on; Remove Expression takes it away.
    click(&mut h, &format!("{base}.exprEnable"));
    assert!(!prop(&h, id, "transform/rotation").expr.unwrap().enabled);
    menu(&mut h, &format!("{base}.label"), &base, "toggleExpression");
    assert!(prop(&h, id, "transform/rotation").expr.unwrap().enabled);
    menu(&mut h, &format!("{base}.label"), &base, "removeExpression");
    assert!(prop(&h, id, "transform/rotation").expr.is_none());
    assert!(!has(&h, &format!("{base}.expression")), "the row went with it");
}

/// Reset puts a property back; Separate Dimensions splits Position into X and Y rows.
#[test]
fn reset_and_separate_dimensions_from_the_menu() {
    let _turn = render_turn();
    let (mut h, id) = harness("properties");
    h.state_mut().session.execute("prop.set", json!({"layer": id.0, "path": "transform/opacity", "value": 30})).unwrap();
    h.run_steps(3);
    let op = uid(&h, id, "transform/opacity");
    let base = format!("properties.prop.{op}");
    menu(&mut h, &format!("{base}.label"), &base, "reset");
    assert_eq!(prop(&h, id, "transform/opacity").value, KV::Scalar(100.0));

    let pos = uid(&h, id, "transform/position");
    let base = format!("properties.prop.{pos}");
    menu(&mut h, &format!("{base}.label"), &base, "separateDimensions");
    let x = uid(&h, id, "transform/positionX");
    assert!(has(&h, &format!("properties.prop.{x}.value")), "X Position has its row");
    assert!(!has(&h, &format!("{base}.value.0")), "Position itself is hidden once separated");
    let base = format!("properties.prop.{x}");
    menu(&mut h, &format!("{base}.label"), &base, "separateDimensions");
    assert!(h.state().session.active_comp().unwrap().layer(id).unwrap().props.prop("transform/positionX").is_none(), "joined again");
}

/// Effect Controls' rows have the menu too: a mask's Feather gets an expression and its keys turn
/// Hold from the Keyframes submenu.
#[test]
fn effect_controls_rows_have_the_menu() {
    use effectcraft_engine::keyframe::Interp;
    let _turn = render_turn();
    let (mut h, id) = harness("effectControls");
    h.state_mut().session.execute("layer.addMask", json!({"layer": id.0, "shape": "rect"})).unwrap();
    for (t, v) in [(0.0, 0.0), (1.0, 20.0)] {
        h.state_mut().session.execute("prop.addKey", json!({"layer": id.0, "path": "masks/#1/feather", "value": [v, v], "time": t})).unwrap();
    }
    let masks = h.state().session.active_comp().unwrap().layer(id).unwrap().masks().unwrap().clone();
    let mask = masks.groups().next().unwrap().uid;
    h.state_mut().ui.inspector_open.extend([masks.uid, mask]);
    h.run_steps(4);
    let f = uid(&h, id, "masks/#1/feather");
    let base = format!("effectControls.prop.{f}");
    assert!(has(&h, &format!("{base}.name")), "Feather's row");
    press(&mut h, &format!("{base}.name"), PointerButton::Secondary);
    // The submenu opens under the pointer.
    let at = center(&h, &format!("{base}.menu.keys"));
    h.input_mut().events.push(Event::PointerMoved(at));
    h.run_steps(4);
    click(&mut h, &format!("{base}.menu.keys.hold"));
    assert!(prop(&h, id, "masks/#1/feather").keys.iter().all(|k| k.out_interp == Interp::Hold), "every key Hold");
    menu(&mut h, &format!("{base}.name"), &base, "addExpression");
    assert!(prop(&h, id, "masks/#1/feather").expr.is_some());
    assert!(has(&h, &format!("{base}.expression")), "the expression row in Effect Controls");
    assert!(has(&h, &format!("{base}.pickWhip")), "with its pick whip");
}

/// Hollistic: the inspector's search narrows Effect Controls to the settings named
/// so: "feather" shows the masks' Feather rows (their sections open) and hides the blur; "blur"
/// shows the effect and hides the masks.
#[test]
fn the_inspector_search_narrows_the_rows() {
    let _turn = render_turn();
    let (mut h, id) = harness("effectControls");
    h.state_mut().session.execute("layer.addMask", json!({"layer": id.0, "shape": "rect"})).unwrap();
    h.state_mut().session.execute("effect.apply", json!({"effect": "ec.blur.gaussian", "layers": [id.0]})).unwrap();
    h.run_steps(4);
    let feather = uid(&h, id, "masks/#1/feather");
    let blur = h.state().session.active_comp().unwrap().layer(id).unwrap().effects().unwrap().groups().next().unwrap().clone();
    let blurriness = blur.props().next().unwrap().uid;
    let row = |p: u64| format!("effectControls.prop.{p}.name");
    assert!(has(&h, &row(blurriness)) && !has(&h, &row(feather)), "the masks start closed");
    click(&mut h, "effectControls.filter");
    h.input_mut().events.push(Event::Text("feather".into()));
    h.run_steps(4);
    assert!(has(&h, &row(feather)), "the mask's Feather, its section opened");
    assert!(!has(&h, &row(blurriness)) && !has(&h, &format!("effectControls.effect.{}", blur.uid)), "the blur is hidden");
    key(&mut h, Key::A, Modifiers::COMMAND);
    h.input_mut().events.push(Event::Text("blur".into()));
    h.run_steps(4);
    assert!(has(&h, &row(blurriness)), "the blur's rows");
    assert!(!has(&h, "effectControls.section.masks"), "no masks match");
}

fn drag_pts(h: &mut Harness<'_, EffectcraftApp>, from: Pos2, to: Pos2, mid: impl FnOnce(&mut Harness<'_, EffectcraftApp>)) {
    h.input_mut().events.push(Event::PointerMoved(from));
    h.step();
    h.input_mut().events.push(Event::PointerButton { pos: from, button: PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.step();
    for k in 1..=3 {
        h.input_mut().events.push(Event::PointerMoved(from + (to - from) * (k as f32 / 6.0)));
        h.step();
    }
    mid(h);
    for k in 4..=6 {
        h.input_mut().events.push(Event::PointerMoved(from + (to - from) * (k as f32 / 6.0)));
        h.step();
    }
    h.run_steps(2);
    h.input_mut().events.push(Event::PointerButton { pos: to, button: PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(4);
}

#[test]
fn escape_cancels_the_expression_pick_whip() {
    let _turn = render_turn();
    let (mut h, id) = harness("effectControls");
    h.state_mut().session.execute("effect.apply", json!({"layers": [id.0], "effect": "Slider Control"})).unwrap();
    h.state_mut().session.execute("effect.apply", json!({"layers": [id.0], "effect": "ec.blur.gaussian"})).unwrap();
    h.run_steps(4);
    let u = uid(&h, id, "effects/#1/slider");
    let target = uid(&h, id, "effects/#2/blurriness");
    let base = format!("effectControls.prop.{u}");
    menu(&mut h, &format!("{base}.name"), &base, "addExpression");
    key(&mut h, Key::Escape, Modifiers::NONE);
    let before = h.state().session.active_comp().unwrap().layer(id).unwrap().props.prop("effects/#1/slider").unwrap().expr.clone().unwrap().text;
    let (from, to) = (center(&h, &format!("{base}.pickWhip")), center(&h, &format!("effectControls.row.{target}")));
    drag_pts(&mut h, from, to, |h| {
        h.input_mut().events.push(Event::Key { key: Key::Escape, physical_key: None, pressed: true, repeat: false, modifiers: Modifiers::NONE });
        h.step();
    });
    let after = h.state().session.active_comp().unwrap().layer(id).unwrap().props.prop("effects/#1/slider").unwrap().expr.clone().unwrap().text;
    assert_eq!(after, before, "Escape cancelled the whip");
}

#[test]
fn dragging_an_effect_while_searching_keeps_the_hidden_ones_in_place() {
    let _turn = render_turn();
    let (mut h, id) = harness("effectControls");
    for fx in ["Slider Control", "ec.blur.gaussian", "Slider Control"] {
        h.state_mut().session.execute("effect.apply", json!({"layers": [id.0], "effect": fx})).unwrap();
    }
    h.run_steps(4);
    let order = |h: &Harness<'_, EffectcraftApp>| -> Vec<u64> {
        h.state().session.active_comp().unwrap().layer(id).unwrap().effects().unwrap().groups().map(|g| g.uid).collect()
    };
    let [a, b, c] = order(&h)[..] else { panic!("three effects") };
    click(&mut h, "effectControls.filter");
    h.input_mut().events.push(Event::Text("slider".into()));
    h.run_steps(4);
    let last = uid(&h, id, "effects/#3/slider");
    assert!(!has(&h, &format!("effectControls.effect.{b}.name")), "the blur is hidden by the search");
    let (from, to) = (center(&h, &format!("effectControls.effect.{a}.name")), center(&h, &format!("effectControls.prop.{last}.name")));
    drag_pts(&mut h, from, to, |_| {});
    assert_eq!(order(&h), [b, c, a], "moved after the last slider; the blur stayed first");
}

#[test]
fn move_up_on_a_shape_item_moves_it_in_its_group() {
    let _turn = render_turn();
    let (mut h, _) = harness("effectControls");
    let l = LayerId(h.state_mut().session.execute("layer.newShape", json!({"kind": "rect", "size": [40, 40]})).unwrap()["layer"].as_u64().unwrap());
    h.state_mut().session.execute("layer.select", json!({"layers": [l.0]})).unwrap();
    h.run_steps(4);
    let items = |h: &Harness<'_, EffectcraftApp>| -> (u64, Vec<u64>) {
        let layer = h.state().session.active_comp().unwrap().layer(l).unwrap().clone();
        let g = layer.props.sub("contents").and_then(|c| c.groups().next()).expect("a shape group").clone();
        let items = g.sub("contents").map(|c| c.groups().map(|i| i.uid).collect()).unwrap_or_default();
        (g.uid, items)
    };
    let (group, before) = items(&h);
    assert!(before.len() >= 2, "the group has a path and a fill: {before:?}");
    click(&mut h, "effectControls.section.shapes.twirl");
    click(&mut h, &format!("effectControls.group.{group}.twirl"));
    let second = before[1];
    menu(&mut h, &format!("effectControls.group.{second}.name"), &format!("effectControls.group.{second}"), "moveUp");
    assert_eq!(items(&h).1.first(), Some(&second), "the second item moved up to the top: {:?}", items(&h).1);
}

#[test]
fn a_narrow_panel_drops_the_search() {
    let _turn = render_turn();
    let (mut h, id) = harness("effectControls");
    h.state_mut().session.execute("effect.apply", json!({"layers": [id.0], "effect": "Slider Control"})).unwrap();
    h.state_mut().session.execute("effect.apply", json!({"layers": [id.0], "effect": "ec.blur.gaussian"})).unwrap();
    h.run_steps(4);
    let slider = format!("effectControls.prop.{}.name", uid(&h, id, "effects/#1/slider"));
    click(&mut h, "effectControls.filter");
    h.input_mut().events.push(Event::Text("blurri".into()));
    h.run_steps(4);
    assert!(!has(&h, &slider), "the search hides the slider");
    let e = h.state().auto.find("panel.Inspector").or_else(|| h.state().auto.find("panel.EffectControls")).expect("the panel").rect;
    let right = e[0] + e[2];
    let left = e[0];
    let gutter = h
        .state()
        .auto
        .query("dock.gutter.")
        .into_iter()
        .filter(|g| g.rect[3] > g.rect[2])
        .min_by(|a, b| ((a.rect[0] - left).abs().min((a.rect[0] - right).abs())).total_cmp(&(b.rect[0] - left).abs().min((b.rect[0] - right).abs())))
        .expect("the column's divider")
        .rect;
    let from = pos2(gutter[0] + gutter[2] / 2.0, gutter[1] + gutter[3] / 2.0);
    let delta = (e[2] - 245.0).max(20.0);
    let dir = if (gutter[0] - right).abs() < (gutter[0] - left).abs() { -delta } else { delta };
    drag_pts(&mut h, from, from + vec2(dir, 0.0), |_| {});
    let e2 = h.state().auto.find("panel.Inspector").or_else(|| h.state().auto.find("panel.EffectControls")).expect("the panel").rect;
    assert!(e2[2] <= 260.0, "the panel is narrow: {e2:?}");
    assert!(!has(&h, "effectControls.filter"), "no room for the field");
    assert!(has(&h, &slider), "the slider shows again");
}

//! click-to-jump markers, Go to Next / Previous Marker on Alt+K / Alt+J, and the
//! Markers panel, driven with real pointer and key events (egui_kittest).

use effectcraft_engine::Session;
use effectcraft_engine::project::LayerId;
use effectcraft_ui_egui::EffectcraftApp;
use effectcraft_ui_egui::dock::PanelKind;
use egui::{Event, Key, Modifiers, Pos2, Rect, pos2, vec2};
use egui_kittest::Harness;
use serde_json::json;

fn harness_with(s: Session) -> Harness<'static, EffectcraftApp> {
    let mut h = Harness::builder().with_size(vec2(1600.0, 1000.0)).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(4);
    h
}

/// A 20 s comp with one solid; returns the layer id.
fn layer_session() -> (Session, u64) {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "M", "width": 320, "height": 180, "frameRate": 30, "duration": 20})).unwrap();
    s.execute("sequence.convert", json!({"on": false})).unwrap(); // comp.new makes a sequence; this tests a plain comp
    let layer = s.execute("layer.newSolid", json!({"name": "Plate", "color": "#406080"})).unwrap()["layer"].as_u64().unwrap();
    (s, layer)
}

fn rect(h: &Harness<'_, EffectcraftApp>, id: &str) -> Rect {
    let e = h.state().auto.find(id).unwrap_or_else(|| panic!("no {id}")).clone();
    Rect::from_min_size(pos2(e.rect[0], e.rect[1]), vec2(e.rect[2], e.rect[3]))
}

fn press(h: &mut Harness<'_, EffectcraftApp>, at: Pos2, modifiers: Modifiers) {
    h.event(Event::PointerMoved(at));
    h.step();
    h.event(Event::ModifiersChanged(modifiers));
    h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: true, modifiers });
    h.step();
}

fn release(h: &mut Harness<'_, EffectcraftApp>, at: Pos2, modifiers: Modifiers) {
    h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: false, modifiers });
    h.run_steps(2);
    h.event(Event::ModifiersChanged(Modifiers::NONE));
    h.step();
}

fn click_with(h: &mut Harness<'_, EffectcraftApp>, at: Pos2, modifiers: Modifiers) {
    press(h, at, modifiers);
    release(h, at, modifiers);
}

fn click(h: &mut Harness<'_, EffectcraftApp>, at: Pos2) {
    click_with(h, at, Modifiers::NONE);
}

fn drag(h: &mut Harness<'_, EffectcraftApp>, from: Pos2, to: Pos2) {
    press(h, from, Modifiers::NONE);
    for k in 1..=12 {
        h.event(Event::PointerMoved(from + (to - from) * (k as f32 / 12.0)));
        h.step();
    }
    release(h, to, Modifiers::NONE);
}

fn key(h: &mut Harness<'_, EffectcraftApp>, k: Key, modifiers: Modifiers) {
    h.event(Event::Key { key: k, physical_key: None, pressed: true, repeat: false, modifiers });
    h.step();
    h.event(Event::Key { key: k, physical_key: None, pressed: false, repeat: false, modifiers });
    h.run_steps(2);
}

fn now(h: &Harness<'_, EffectcraftApp>) -> f64 {
    h.state().session.time().seconds()
}

fn comp_markers(h: &Harness<'_, EffectcraftApp>) -> Vec<f64> {
    h.state().session.active_comp().unwrap().markers.iter().map(|m| m.time.seconds()).collect()
}

// ---------------------------------------------------------------- Layer view

// ---------------------------------------------------------------- Alt+K / Alt+J

#[test]
fn alt_k_and_alt_j_step_through_the_markers() {
    let (mut s, _) = layer_session();
    for t in [1.0, 4.0, 9.0] {
        s.execute("markers.set", json!({"new": true, "time": t})).unwrap();
    }
    let mut h = harness_with(s);
    let alt = Modifiers::ALT;
    key(&mut h, Key::K, alt);
    assert_eq!(now(&h), 1.0);
    key(&mut h, Key::K, alt);
    key(&mut h, Key::K, alt);
    assert_eq!(now(&h), 9.0);
    key(&mut h, Key::K, alt);
    assert_eq!(now(&h), 9.0, "no next marker: no wrap");
    key(&mut h, Key::J, alt);
    assert_eq!(now(&h), 4.0);
}

// ---------------------------------------------------------------- Markers panel

fn panel_harness(markers: &[(f64, &str)]) -> Harness<'static, EffectcraftApp> {
    let (mut s, _) = layer_session();
    for (t, c) in markers {
        s.execute("markers.set", json!({"new": true, "time": t, "comment": c})).unwrap();
    }
    let mut h = harness_with(s);
    h.state_mut().show_panel(PanelKind::Markers);
    h.run_steps(4);
    h
}

#[test]
fn two_markers_at_one_time_are_two_clickable_rows() {
    let mut h = panel_harness(&[(2.0, "first"), (2.0, "second"), (5.0, "later")]);
    assert_eq!(comp_markers(&h), vec![2.0, 2.0, 5.0]);
    // Each row reacts on its own: a double-click opens that marker's dialog.
    for index in [1usize, 0] {
        let at = rect(&h, &format!("markers.row.comp.{index}")).center();
        double_click(&mut h, at);
        assert_eq!(now(&h), 2.0);
        assert_eq!(h.state().dialog, Some(effectcraft_ui_egui::Dialog::Marker));
        // Its Delete button removes that very marker (not the other one at the same time).
        let del = rect(&h, "dialog.marker.delete").center();
        click(&mut h, del);
        let left: Vec<String> = h.state().session.active_comp().unwrap().markers.iter().map(|m| m.comment.clone()).collect();
        let gone = ["first", "second"][index];
        assert!(!left.iter().any(|c| c == gone) && left.len() == 2, "row {index} deleted `{gone}`: {left:?}");
        h.state_mut().session.execute("edit.undo", json!({})).unwrap();
        h.run_steps(2);
    }
    // A row at another time jumps there.
    let at = rect(&h, "markers.row.comp.2").center();
    click(&mut h, at);
    assert_eq!(now(&h), 5.0);
}

#[test]
fn the_panel_lists_layer_markers_too() {
    let (mut s, layer) = layer_session();
    s.execute("markers.set", json!({"new": true, "time": 1.0, "comment": "comp one"})).unwrap();
    s.execute("markers.set", json!({"layer": layer, "new": true, "time": 3.0, "comment": "on the plate"})).unwrap();
    let mut h = harness_with(s);
    h.state_mut().show_panel(PanelKind::Markers);
    h.run_steps(4);
    let at = rect(&h, &format!("markers.row.layer.{layer}.0")).center();
    click(&mut h, at);
    assert_eq!(now(&h), 3.0);
    assert!(h.state().auto.find("markers.row.comp.0").is_some());
}

#[test]
fn the_filter_hides_rows_whose_comment_does_not_match() {
    let mut h = panel_harness(&[(1.0, "Intro cut"), (2.0, "Outro"), (3.0, "intro again")]);
    for id in ["markers.row.comp.0", "markers.row.comp.1", "markers.row.comp.2"] {
        assert!(h.state().auto.find(id).is_some(), "{id}");
    }
    let field = rect(&h, "markers.filter").center();
    click(&mut h, field);
    h.event(Event::Text("INTRO".into()));
    h.run_steps(3);
    assert!(h.state().auto.find("markers.row.comp.0").is_some());
    assert!(h.state().auto.find("markers.row.comp.1").is_none(), "Outro is filtered out");
    assert!(h.state().auto.find("markers.row.comp.2").is_some());
}

#[test]
fn delete_removes_the_selected_rows_marker() {
    let mut h = panel_harness(&[(1.0, "a"), (2.0, "b"), (3.0, "c")]);
    let at = rect(&h, "markers.row.comp.1").center();
    click(&mut h, at);
    assert_eq!(h.state().ui.focused, PanelKind::Markers);
    key(&mut h, Key::Delete, Modifiers::NONE);
    assert_eq!(comp_markers(&h), vec![1.0, 3.0]);
    // Nothing selected now: Delete leaves the markers (and the layers) alone.
    key(&mut h, Key::Delete, Modifiers::NONE);
    assert_eq!(comp_markers(&h), vec![1.0, 3.0]);
    assert_eq!(h.state().session.active_comp().unwrap().layers.len(), 1);
}

// ---------------------------------------------------------------- Edit view

fn edit_harness() -> (Harness<'static, EffectcraftApp>, u64) {
    let mut s = Session::default();
    s.execute("project.setup", json!({"name": "Master", "width": 320, "height": 180, "frameRate": 30, "duration": 30})).unwrap();
    let master = s.active_comp_id().unwrap().0;
    let a = s.execute("comp.new", json!({"name": "A", "width": 160, "height": 90, "frameRate": 30, "duration": 8, "open": false})).unwrap()["comp"]
        .as_u64()
        .unwrap();
    s.execute("comp.open", json!({"comp": master})).unwrap();
    s.execute("clip.add", json!({"item": a, "lane": 0, "time": 0})).unwrap();
    s.execute("layer.select", json!({"layers": []})).unwrap();
    (harness_with(s), a)
}

/// Screen x of comp time `t` on the Edit ruler (its automation label carries "start,pps").
fn x_of(h: &Harness<'_, EffectcraftApp>, t: f64) -> f32 {
    let e = h.state().auto.find("edit.ruler").unwrap().clone();
    let (start, pps) = e.label.split_once(',').map(|(a, b)| (a.parse::<f64>().unwrap(), b.parse::<f64>().unwrap())).unwrap();
    e.rect[0] + 6.0 + ((t - start) * pps) as f32
}

#[test]
fn an_edit_ruler_click_on_a_marker_lands_exactly_without_snapping() {
    let (mut h, _) = edit_harness();
    h.state_mut().session.execute("markers.set", json!({"new": true, "time": 10.0})).unwrap();
    h.state_mut().session.state.snapping = false;
    h.run_steps(3);
    let ruler = rect(&h, "edit.ruler");
    // 3 px off the marker: inside its 5 px, but not on its time.
    let at = pos2(x_of(&h, 10.0) + 3.0, ruler.center().y);
    click(&mut h, at);
    assert_eq!(now(&h), 10.0, "on the marker, not under the pointer");
    // Away from every marker the playhead follows the pointer as before.
    let away = pos2(x_of(&h, 20.0) + 3.0, ruler.center().y);
    click(&mut h, away);
    assert!((now(&h) - 20.0).abs() > 1e-6 && (now(&h) - 20.0).abs() < 0.2, "{}", now(&h));
    // A press that becomes a drag still moves the marker.
    let from = pos2(x_of(&h, 10.0), ruler.center().y);
    drag(&mut h, from, from + vec2(60.0, 0.0));
    let m = comp_markers(&h);
    assert!(m.len() == 1 && m[0] > 10.2, "dragged: {m:?}");
}

#[test]
fn a_layer_marker_shows_on_its_clip_bar_and_a_click_jumps_to_it() {
    let (mut h, a) = edit_harness();
    let layer = {
        let c = h.state().session.active_comp().unwrap();
        c.layers.iter().find(|l| l.source.item().map(|i| i.0) == Some(a)).unwrap().id.0
    };
    h.state_mut().session.execute("markers.set", json!({"layer": layer, "new": true, "time": 3.0, "comment": "beat"})).unwrap();
    h.run_steps(3);
    let bar = rect(&h, &format!("edit.clip.{layer}.video"));
    let at = pos2(x_of(&h, 3.0), bar.min.y + 4.0);
    assert!(bar.contains(at), "{at:?} on {bar:?}");
    click(&mut h, at);
    assert_eq!(now(&h), 3.0);
    // The click also picked the clip, as a click on a bar does.
    assert_eq!(h.state().session.state.selected_layers, vec![LayerId(layer)]);
}

#[test]
fn shift_m_steps_to_the_next_marker_over_the_edit_timeline() {
    let (mut h, _) = edit_harness();
    for t in [2.0, 6.0] {
        h.state_mut().session.execute("markers.set", json!({"new": true, "time": t})).unwrap();
    }
    h.state_mut().show_panel(PanelKind::Timeline);
    h.run_steps(2);
    key(&mut h, Key::M, Modifiers::SHIFT);
    assert_eq!(now(&h), 2.0);
    key(&mut h, Key::M, Modifiers::SHIFT);
    assert_eq!(now(&h), 6.0);
    key(&mut h, Key::M, Modifiers::COMMAND | Modifiers::SHIFT);
    assert_eq!(now(&h), 2.0);
}

/// Two clicks in one frame (the harness steps are a quarter second, longer than a double-click).
fn double_click(h: &mut Harness<'_, EffectcraftApp>, pos: Pos2) {
    h.event(Event::PointerMoved(pos));
    h.step();
    for pressed in [true, false, true, false] {
        h.input_mut().events.push(Event::PointerButton { pos, button: egui::PointerButton::Primary, pressed, modifiers: Modifiers::NONE });
    }
    h.step();
    h.run_steps(2);
}

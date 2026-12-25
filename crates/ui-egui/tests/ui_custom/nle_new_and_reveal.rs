//! The Edit timeline's empty-lane New ▸
//! Helper / Camera / Light (bars on the FX lane), parent links between clips, the clip menu's
//! Open in Clip Viewer, and the reveals that open the keyframe lane (Effect Controls' double-click
//! on a setting's name, the T / P reveal keys), driven with real pointer and key events.

use effectcraft_engine::Session;
use effectcraft_engine::project::edit_sequence::{self, BarKind};
use effectcraft_engine::project::{LayerId, LayerSource};
use effectcraft_ui_egui::EffectcraftApp;
use effectcraft_ui_egui::dock::PanelKind;
use effectcraft_ui_egui::dock::WorkspaceExt as _;
use egui::{Event, Key, Modifiers, Pos2, Rect, pos2, vec2};
use egui_kittest::Harness;
use egui_kittest::kittest::NodeT as _;
use serde_json::json;

const FPS: f64 = 30.0;

fn layer_of(v: &serde_json::Value) -> u64 {
    v["layer"].as_u64().unwrap_or_else(|| panic!("no layer in {v}"))
}

/// A 30 s sequence: clip A (red, V1, 2-7 s) with Opacity keys at layer time 0.5 s and 2 s and a
/// Gaussian Blur whose Blurriness has keys at 0 s and 1 s; clip B (green, V2, 0-6 s), no keys.
/// Nothing is selected.
fn harness() -> (Harness<'static, EffectcraftApp>, u64, u64) {
    let mut s = Session::default();
    s.execute("project.setup", json!({"name": "NLE", "width": 320, "height": 180, "frameRate": FPS, "duration": 30, "kind": "sequence"})).unwrap();
    let a = layer_of(&s.execute("clip.addLayer", json!({"kind": "solid", "color": "#ff0000", "lane": 0, "time": 2.0, "duration": 5.0})).unwrap());
    let b = layer_of(&s.execute("clip.addLayer", json!({"kind": "solid", "color": "#00ff00", "lane": 1, "time": 0.0, "duration": 6.0})).unwrap());
    s.execute("effect.apply", json!({"layers": [a], "effect": "ec.blur.gaussian"})).unwrap();
    for (path, t, v) in [
        ("transform/opacity", 0.5, json!(0)),
        ("transform/opacity", 2.0, json!(100)),
        ("effects/#1/blurriness", 0.0, json!(0)),
        ("effects/#1/blurriness", 1.0, json!(20)),
    ] {
        s.execute("prop.addKey", json!({"layer": a, "path": path, "time": t, "value": v})).unwrap();
    }
    s.execute("layer.select", json!({"layers": []})).unwrap();
    // Tall enough for the whole clip menu.
    let mut h = Harness::builder().with_size(vec2(1600.0, 1300.0)).with_step_dt(1.0 / 60.0).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(4);
    (h, a, b)
}

fn find(h: &Harness<'_, EffectcraftApp>, id: &str) -> Option<Rect> {
    h.state().auto.find(id).map(|e| Rect::from_min_size(pos2(e.rect[0], e.rect[1]), vec2(e.rect[2], e.rect[3])))
}

fn rect(h: &Harness<'_, EffectcraftApp>, id: &str) -> Rect {
    find(h, id).unwrap_or_else(|| panic!("no {id}"))
}

/// Screen x of comp time `t` (the ruler's automation label carries "start,pps").
fn x_of(h: &Harness<'_, EffectcraftApp>, t: f64) -> f32 {
    let e = h.state().auto.find("edit.ruler").unwrap().clone();
    let (start, pps) = e.label.split_once(',').map(|(a, b)| (a.parse::<f64>().unwrap(), b.parse::<f64>().unwrap())).unwrap();
    e.rect[0] + 6.0 + ((t - start) * pps) as f32
}

fn uid(h: &Harness<'_, EffectcraftApp>, layer: u64, path: &str) -> u64 {
    h.state().session.active_comp().unwrap().layer(LayerId(layer)).unwrap().props.prop(path).unwrap().uid
}

fn press(h: &mut Harness<'_, EffectcraftApp>, at: Pos2, button: egui::PointerButton) {
    for pressed in [true, false] {
        h.event(Event::PointerMoved(at));
        h.event(Event::PointerButton { pos: at, button, pressed, modifiers: Modifiers::NONE });
        h.step();
    }
    h.run_steps(3);
}

fn double_click(h: &mut Harness<'_, EffectcraftApp>, at: Pos2) {
    h.event(Event::PointerMoved(at));
    h.step();
    for pressed in [true, false, true, false] {
        h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed, modifiers: Modifiers::NONE });
        h.step();
    }
    h.run_steps(4);
}

fn key(h: &mut Harness<'_, EffectcraftApp>, k: Key) {
    for pressed in [true, false] {
        h.event(Event::Key { key: k, physical_key: None, pressed, repeat: false, modifiers: Modifiers::NONE });
        h.step();
    }
    h.run_steps(4);
}

/// A row of an open popup or menu by its text (the Inspector beside the timeline has rows of
/// the same names).
fn menu_row<'a>(h: &'a Harness<'_, EffectcraftApp>, label: &'a str) -> Option<egui_kittest::Node<'a>> {
    egui_kittest::kittest::Queryable::query_all_by_label(h, label).rfind(in_popup).or_else(|| {
        egui_kittest::kittest::Queryable::query_all_by(h, move |n| {
            n.label().is_some_and(|l| l.strip_prefix(label).is_some_and(|rest| rest.starts_with(' ') && !rest.trim().contains(' ')))
        })
        .find(in_popup)
    })
}

fn in_popup(n: &egui_kittest::Node<'_>) -> bool {
    use egui::accesskit::Role;
    let mut up = n.accesskit_node().parent();
    for _ in 0..64 {
        let Some(p) = up else { return false };
        if matches!(p.role(), Role::Menu | Role::MenuListPopup | Role::Dialog) {
            return true;
        }
        up = p.parent();
    }
    false
}

fn menu_pick(h: &mut Harness<'_, EffectcraftApp>, labels: &[&str]) {
    for l in labels {
        menu_row(h, l).unwrap_or_else(|| panic!("no menu row {l}")).click();
        h.run_steps(3);
    }
}

// ------------------------------------------------------------------------------------------ C6

/// Right-click an empty part of V1 at 10 s ▸ New ▸ Helper / Camera / Light: each makes a layer of
/// that kind from 10 s, drawn as a bar on the FX lane, one undo step each.
#[test]
fn new_helper_camera_and_light_from_an_empty_lane_go_on_the_fx_lane() {
    let (mut h, _, _) = harness();
    for (label, kind, id) in [("Helper", "Null", "null"), ("Camera", "Camera", "camera"), ("Light", "Light", "light")] {
        let before: Vec<LayerId> = h.state().session.active_comp().unwrap().layers.iter().map(|l| l.id).collect();
        let undo = h.state().session.history.undo.len();
        // V1 moves down once the FX lane appears: measured each time.
        let v1 = rect(&h, "edit.track.v.0");
        let at = pos2(x_of(&h, 10.0), v1.center().y);
        press(&mut h, at, egui::PointerButton::Secondary);
        menu_pick(&mut h, &["New"]);
        assert!(find(&h, &format!("edit.newMenu.{id}")).is_some(), "{label} is registered");
        menu_pick(&mut h, &[label]);
        h.run_steps(2);
        let c = h.state().session.active_comp().unwrap();
        let made: Vec<_> = c.layers.iter().filter(|l| !before.contains(&l.id)).collect();
        assert_eq!(made.len(), 1, "{label}: one new layer");
        let l = made[0];
        assert!(format!("{:?}", l.source).starts_with(kind), "{label}: {:?}", l.source);
        assert!((l.in_point.seconds() - 10.0).abs() <= 1.0 / FPS + 1e-6, "{label} starts at the pointer: {}", l.in_point.seconds());
        let lay = edit_sequence::layout(&h.state().session.project, c);
        assert!(lay.bar(l.id, BarKind::Fx).is_some(), "{label} on the FX lane");
        assert!(find(&h, &format!("edit.clip.{}.fx", l.id.0)).is_some(), "{label}'s bar is drawn on the FX lane");
        assert_eq!(h.state().session.history.undo.len(), undo + 1, "{label}: one undo step");
    }
    let c = h.state().session.active_comp().unwrap();
    assert!(c.layers.iter().any(|l| l.name == "Helper" && matches!(l.source, LayerSource::Null)), "the Helper is named Helper");
}

/// A clip parented to a Helper shows a link to it while selected, none when not.
#[test]
fn a_selected_clip_shows_a_link_to_its_parent() {
    let (mut h, a, b) = harness();
    let helper = layer_of(&h.state_mut().session.execute("clip.addLayer", json!({"kind": "null", "time": 0.0, "duration": 8.0})).unwrap());
    h.state_mut().session.execute("layer.setParent", json!({"layers": [b], "parent": helper})).unwrap();
    h.state_mut().session.execute("layer.select", json!({"layers": [a]})).unwrap();
    h.run_steps(3);
    assert!(find(&h, &format!("edit.clip.{b}.parentLink")).is_none(), "no link while B is not selected or hovered");
    assert!(find(&h, &format!("edit.clip.{a}.parentLink")).is_none(), "A has no parent");
    h.state_mut().session.execute("layer.select", json!({"layers": [b]})).unwrap();
    h.run_steps(3);
    let link = rect(&h, &format!("edit.clip.{b}.parentLink"));
    let (bb, hb) = (rect(&h, &format!("edit.clip.{b}.video")), rect(&h, &format!("edit.clip.{helper}.fx")));
    assert!(link.min.y <= hb.max.y && link.max.y >= bb.min.y, "the link joins B's bar {bb:?} and the Helper's {hb:?}: {link:?}");
    assert_eq!(h.state().auto.find(&format!("edit.clip.{b}.parentLink")).unwrap().label, "Parent: Helper");
}

// ------------------------------------------------------------------------------------------ C7

/// The clip menu's Open in Clip Viewer opens the Layer panel on that clip.
#[test]
fn the_clip_menu_opens_the_clip_in_the_layer_panel() {
    let (mut h, a, _) = harness();
    let at = rect(&h, &format!("edit.clip.{a}.video")).center();
    press(&mut h, at, egui::PointerButton::Secondary);
    assert!(find(&h, "edit.clipMenu.openLayer").is_some(), "the row is registered");
    menu_pick(&mut h, &["Open in Clip Viewer"]);
    h.run_steps(3);
    assert_eq!(h.state().ui.layer_panel, Some(a), "the Layer panel shows A");
    assert!(h.state().ui.dock.is_open(PanelKind::Layer), "the Layer panel is open");
    assert_eq!(h.state().session.state.selected_layers, vec![LayerId(a)]);
}

/// Double-clicking a setting's name in Effect Controls opens the clip's keyframe lane at that
/// setting's row (the layer timeline's reveal, in the Edit view).
#[test]
fn effect_controls_reveal_opens_the_keyframe_lane_at_the_setting() {
    let (mut h, a, _) = harness();
    h.state_mut().session.execute("layer.select", json!({"layers": [a]})).unwrap();
    h.state_mut().show_panel(PanelKind::EffectControls);
    h.run_steps(4);
    let blur = uid(&h, a, "effects/#1/blurriness");
    assert!(!h.state().ui.timeline.key_lanes.contains(&a), "the lane starts closed");
    assert!(find(&h, &format!("edit.keys.{a}.prop.{blur}")).is_none(), "no row yet");
    let name = rect(&h, &format!("effectControls.prop.{blur}.name"));
    // Near the name's start (an animated setting's ease thumbnail sits after it).
    double_click(&mut h, pos2(name.min.x + 8.0, name.center().y));
    assert!(h.state().ui.timeline.key_lanes.contains(&a), "the lane opened");
    let row = rect(&h, &format!("edit.keys.{a}.prop.{blur}"));
    let area = rect(&h, "edit.timeline.area");
    assert!(row.min.y >= area.min.y && row.max.y <= area.max.y, "the Blurriness row {row:?} is in view {area:?}");
}

/// T (Reveal Opacity) opens the selected clip's keyframe lane at Opacity; P (Position, not
/// animated) says so in the status bar instead of the old "open the Layer view" note.
#[test]
fn a_reveal_key_opens_the_keyframe_lane_at_its_property() {
    let (mut h, a, _) = harness();
    h.state_mut().session.execute("layer.select", json!({"layers": [a]})).unwrap();
    h.run_steps(3);
    let opacity = uid(&h, a, "transform/opacity");
    // The keys go to the timeline.
    let empty = pos2(x_of(&h, 20.0), rect(&h, "edit.track.v.0").center().y);
    h.event(Event::PointerMoved(empty));
    h.step();
    h.state_mut().ui.focused = PanelKind::Timeline;
    key(&mut h, Key::T);
    assert!(h.state().ui.timeline.key_lanes.contains(&a), "T opened the lane");
    let row = rect(&h, &format!("edit.keys.{a}.prop.{opacity}"));
    let area = rect(&h, "edit.timeline.area");
    assert!(row.min.y >= area.min.y && row.max.y <= area.max.y, "the Opacity row {row:?} is in view {area:?}");
    assert_eq!(h.state().session.state.selected_layers, vec![LayerId(a)], "the clip stays selected");
    h.state_mut().ui.status.clear();
    h.state_mut().ui.focused = PanelKind::Timeline;
    key(&mut h, Key::P);
    assert_eq!(h.state().ui.status, "No keyframes on that setting yet");
}

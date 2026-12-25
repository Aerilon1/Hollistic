//! Logging in the Footage panel: M and the "+ Marker" button add a marker at the
//! panel's time, ticks show on its ruler, and the Markers panel lists the log (also with no
//! composition open): a click on a row goes to the marker.

use effectcraft_engine::Session;
use effectcraft_engine::project::{Footage, FootageKind, ItemId, ItemKind};
use effectcraft_engine::time::FrameRate;
use effectcraft_ui_egui::EffectcraftApp;
use effectcraft_ui_egui::dock::PanelKind;
use egui::{Event, Key, Modifiers};
use egui_kittest::Harness;
use serde_json::json;

const FPS: FrameRate = FrameRate { num: 24, den: 1 };

fn session() -> (Session, ItemId) {
    let mut s = Session::default();
    let f = Footage {
        path: "/generated/seq_0001.png".into(),
        kind: FootageKind::Sequence,
        width: 64,
        height: 36,
        frame_rate: FPS,
        duration: FPS.tick_of(240),
        has_video: true,
        codec: "PNG".into(),
        ..Default::default()
    };
    let item = s.edit("add", None, |p, _| Ok(p.add_item("seq", Default::default(), None, ItemKind::Footage(f)))).unwrap();
    (s, item)
}

fn harness(s: Session) -> Harness<'static, EffectcraftApp> {
    let mut h = Harness::builder().with_size(egui::vec2(1600.0, 1000.0)).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(3);
    h
}

fn logged(h: &Harness<'_, EffectcraftApp>, item: ItemId) -> Vec<String> {
    match h.state().session.project.item(item).map(|i| &i.kind) {
        Some(ItemKind::Footage(f)) => f.user_markers.0.iter().map(|m| m.comment.clone()).collect(),
        _ => vec![],
    }
}

fn click_id(h: &mut Harness<'_, EffectcraftApp>, id: &str) {
    let [x, y, w, hh] = h.state().auto.find(id).unwrap_or_else(|| panic!("{id} is registered")).rect;
    let p = egui::pos2(x + w / 2.0, y + hh / 2.0);
    h.input_mut().events.push(Event::PointerMoved(p));
    h.input_mut().events.push(Event::PointerButton { pos: p, button: egui::PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.step();
    h.input_mut().events.push(Event::PointerButton { pos: p, button: egui::PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(3);
}

fn open_maximized(h: &mut Harness<'_, EffectcraftApp>, item: ItemId) {
    let ctx = h.ctx.clone();
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "footage.open", json!({"item": item.0})).unwrap();
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "window.maximizePanel", json!({"panel": "footage"})).unwrap();
    h.run_steps(4);
    h.state_mut().ui.focused = PanelKind::Footage;
}

#[test]
fn m_and_the_button_log_markers_at_the_panels_time() {
    let _turn = crate::common::turn();
    let (s, item) = session();
    let mut h = harness(s);
    open_maximized(&mut h, item);
    h.state_mut().session.execute("footage.setTime", json!({"frame": 30})).unwrap();
    h.run_steps(2);
    h.input_mut().events.push(Event::Key { key: Key::M, physical_key: None, pressed: true, repeat: false, modifiers: Modifiers::NONE });
    h.input_mut().events.push(Event::Key { key: Key::M, physical_key: None, pressed: false, repeat: false, modifiers: Modifiers::NONE });
    h.run_steps(3);
    assert_eq!(logged(&h, item).len(), 1, "M logs a marker");
    h.state_mut().session.execute("footage.setTime", json!({"frame": 90})).unwrap();
    h.run_steps(2);
    click_id(&mut h, "footage.addMarker");
    assert_eq!(logged(&h, item).len(), 2, "the + Marker button logs one too");
    assert!(h.state().auto.find("footage.marker.1").is_some(), "its tick is on the ruler");
}

#[test]
fn the_markers_panel_lists_the_log_without_a_composition_and_a_click_goes_there() {
    let _turn = crate::common::turn();
    let (s, item) = session();
    let mut h = harness(s);
    for (f, note) in [(24, "one"), (72, "two")] {
        h.state_mut().session.execute("footage.addMarker", json!({"item": item.0, "frame": f, "comment": note})).unwrap();
    }
    let ctx = h.ctx.clone();
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "footage.open", json!({"item": item.0})).unwrap();
    h.state_mut().show_panel(PanelKind::Markers);
    h.run_steps(4);
    assert!(h.state().session.active_comp().is_none());
    click_id(&mut h, "markers.row.footage.1");
    let v = h.state().session.state.footage_panel.clone().unwrap();
    assert_eq!(FPS.frame_at(v.time), 72);
}

/// Review: with the Footage panel focused, the numpad * logs on the footage even with comp layers
/// selected (it no longer marks the selected layer), M is the Footage scope's own row (rebindable
/// there), and outside the panel M and * keep their comp meaning.
#[test]
fn numpad_star_with_layers_selected_and_the_rebindable_m_stay_in_the_footage_panel() {
    let _turn = crate::common::turn();
    let (mut s, item) = session();
    s.execute("comp.new", json!({"name": "Main", "width": 320, "height": 180, "frameRate": 24, "duration": 10})).unwrap();
    s.execute("layer.newSolid", json!({"name": "Box", "color": "#ff0000", "width": 40, "height": 40})).unwrap();
    s.execute("layer.select", json!({"layers": ["Box"]})).unwrap();
    let layer_markers =
        |h: &Harness<'_, EffectcraftApp>| h.state().session.active_comp().map_or(0, |c| c.layers.iter().map(|l| l.markers.len()).sum::<usize>());
    let mut h = harness(s);
    open_maximized(&mut h, item);
    h.input_mut().events.push(Event::Text("*".into()));
    h.run_steps(3);
    assert_eq!((logged(&h, item).len(), layer_markers(&h)), (1, 0), "* logs on the footage, not on the selected layer");
    // M is a Footage-scope row: rebound to Q, M no longer logs there and Q does.
    h.state_mut().session.execute("shortcuts.set", json!({"command": "Footage: footage.addMarker", "keys": ["Q"]})).unwrap();
    h.state_mut().session.execute("footage.setTime", json!({"frame": 50})).unwrap();
    h.run_steps(2);
    for k in [Key::M, Key::Q] {
        h.input_mut().events.push(Event::Key { key: k, physical_key: None, pressed: true, repeat: false, modifiers: Modifiers::NONE });
        h.input_mut().events.push(Event::Key { key: k, physical_key: None, pressed: false, repeat: false, modifiers: Modifiers::NONE });
        h.run_steps(3);
    }
    assert_eq!(logged(&h, item).len(), 2, "Q logs, M no longer does in the Footage panel");
    assert_eq!(layer_markers(&h), 0);
    // Elsewhere * marks the selected layer again.
    h.state_mut().ui.focused = PanelKind::Timeline;
    h.input_mut().events.push(Event::Text("*".into()));
    h.run_steps(3);
    assert_eq!((logged(&h, item).len(), layer_markers(&h)), (2, 1), "outside the Footage panel * is the layer's");
}

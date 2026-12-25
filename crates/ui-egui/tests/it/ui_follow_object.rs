//! Hollistic: Follow an Object from the clip menu. A right-click on a shape clip offers
//! "Follow an Object..."; with two clips under it the viewer asks which one, then for a box; the
//! box starts the follow as a background job on that clip, and the shape gets Position keys in one
//! undo step. Esc ends a pick without a change.

use effectcraft_engine::Session;
use effectcraft_engine::project::LayerId;
use effectcraft_ui_egui::EffectcraftApp;
use egui::{Event, Key, Modifiers, PointerButton, Pos2, pos2};
use egui_kittest::Harness;
use serde_json::{Value, json};

fn layer_of(v: &Value) -> u64 {
    v["layer"].as_u64().or_else(|| v["layers"][0].as_u64()).unwrap_or_else(|| panic!("no layer in {v}"))
}

/// A 4 s sequence: two colour clips (V1, V2) and a shape clip on V3 over them, the shape selected.
fn harness() -> (Harness<'static, EffectcraftApp>, u64, u64, u64) {
    let mut s = Session::default();
    s.execute("project.setup", json!({"name": "Follow", "width": 320, "height": 180, "frameRate": 30, "duration": 4, "kind": "sequence"})).unwrap();
    let a = layer_of(&s.execute("clip.addLayer", json!({"kind": "solid", "color": "#336699", "lane": 0, "time": 0.0, "duration": 4.0})).unwrap());
    let b = layer_of(&s.execute("clip.addLayer", json!({"kind": "solid", "color": "#993366", "lane": 1, "time": 0.0, "duration": 4.0})).unwrap());
    let shape = layer_of(&s.execute("clip.addLayer", json!({"kind": "shape", "lane": 2, "time": 0.0, "duration": 4.0, "shape": "ellipse"})).unwrap());
    s.execute("time.set", json!({"time": 0.0})).unwrap();
    s.execute("layer.select", json!({"layers": [shape]})).unwrap();
    let mut h = Harness::builder().with_size(egui::vec2(1600.0, 1000.0)).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(4);
    (h, a, b, shape)
}

fn center(h: &Harness<'_, EffectcraftApp>, id: &str) -> Pos2 {
    let e = h.state().auto.find(id).unwrap_or_else(|| panic!("no {id}"));
    pos2(e.rect[0] + e.rect[2] / 2.0, e.rect[1] + e.rect[3] / 2.0)
}

fn click_at(h: &mut Harness<'_, EffectcraftApp>, p: Pos2, button: PointerButton) {
    h.event(Event::PointerMoved(p));
    h.step();
    h.event(Event::PointerButton { pos: p, button, pressed: true, modifiers: Modifiers::NONE });
    h.step();
    h.event(Event::PointerButton { pos: p, button, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(3);
}

fn drag(h: &mut Harness<'_, EffectcraftApp>, from: Pos2, to: Pos2) {
    h.event(Event::PointerMoved(from));
    h.step();
    h.event(Event::PointerButton { pos: from, button: PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.step();
    for i in 1..=10 {
        h.event(Event::PointerMoved(from + (to - from) * (i as f32 / 10.0)));
        h.step();
    }
    h.event(Event::PointerButton { pos: to, button: PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(3);
}

fn trackers(h: &Harness<'_, EffectcraftApp>, l: u64) -> usize {
    h.state().session.active_comp().unwrap().layer(LayerId(l)).unwrap().trackers().count()
}

fn pos_keys(h: &Harness<'_, EffectcraftApp>, l: u64) -> usize {
    h.state().session.active_comp().unwrap().layer(LayerId(l)).unwrap().props.prop("transform/position").map_or(0, |p| p.keys.len())
}

#[test]
fn follow_an_object_from_the_clip_menu_asks_for_the_clip_then_a_box() {
    let (mut h, a, b, shape) = harness();
    // The Clip menu has it too.
    assert!(effectcraft_engine::menus::entries().iter().any(|(p, e)| p.first().map(String::as_str) == Some("Clip") && e.command == "track.followObject"));
    // Right-click the shape clip: the menu offers Follow an Object...
    let bar = center(&h, &format!("edit.clip.{shape}.video"));
    click_at(&mut h, bar, PointerButton::Secondary);
    h.run_steps(2);
    let row = center(&h, "edit.clipMenu.followObject");
    click_at(&mut h, row, PointerButton::Primary);
    h.run_steps(2);
    // Two clips under it: the viewer asks which one first.
    assert!(h.state().auto.find("viewer.follow.area").is_none());
    let names: Vec<String> = (0..2).map(|i| h.state().auto.find(&format!("viewer.follow.source.{i}")).unwrap().label.clone()).collect();
    assert_eq!(names.len(), 2, "{names:?}");
    // Esc ends the pick without a change.
    h.event(Event::Key { key: Key::Escape, physical_key: None, pressed: true, repeat: false, modifiers: Modifiers::NONE });
    h.run_steps(3);
    assert!(h.state().auto.find("viewer.follow.source.0").is_none(), "the pick ended");
    assert_eq!(trackers(&h, a) + trackers(&h, b), 0);
    // Again, from the menu bar's command, then the lower clip (the second one listed) and a box.
    let steps = h.state().session.history.undo.len();
    let ctx = h.ctx.clone();
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "track.followObject", json!({})).unwrap();
    h.run_steps(3);
    let pick = center(&h, "viewer.follow.source.1");
    click_at(&mut h, pick, PointerButton::Primary);
    h.run_steps(2);
    let area = center(&h, "viewer.follow.area");
    drag(&mut h, area - egui::vec2(25.0, 20.0), area + egui::vec2(25.0, 20.0));
    // The follow runs on the chosen clip (V1, `a`) as a background job; wait for it.
    let t0 = std::time::Instant::now();
    while h.state().session.is_tracking() || h.state().session.following().is_some() {
        assert!(t0.elapsed().as_secs() < 60, "the follow never ended");
        std::thread::sleep(std::time::Duration::from_millis(10));
        h.run_steps(1);
    }
    h.run_steps(2);
    assert_eq!(trackers(&h, a), 1, "the tracker is on the clip picked: {}", h.state().ui.status);
    assert_eq!(trackers(&h, b), 0);
    assert!(pos_keys(&h, shape) > 1, "the shape follows: {} keys ({})", pos_keys(&h, shape), h.state().ui.status);
    assert_eq!(h.state().session.history.undo.len(), steps + 1, "one undo step");
    assert_eq!(h.state().session.history.undo.last().map(|(n, _)| n.clone()).as_deref(), Some("Follow an Object"));
    assert_eq!(h.state().session.state.selected_layers, vec![LayerId(shape)], "the shape stays selected");
}

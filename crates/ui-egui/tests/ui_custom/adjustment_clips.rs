//! Adjustment clips — the Edit toolbar's Title menu adds one, it is drawn as a clip on a
//! video track (its own bar, registered like any clip's), and the clip menu disables what it can't do.

use effectcraft_engine::Session;
use effectcraft_engine::project::edit_sequence;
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

#[test]
fn the_title_menu_adds_an_adjustment_clip_drawn_on_a_track() {
    let _turn = crate::common::turn();
    let mut s = Session::default();
    s.execute("project.setup", json!({"name": "Master", "width": 1280, "height": 720, "frameRate": 30, "duration": 30})).unwrap();
    s.execute("clip.addLayer", json!({"kind": "solid", "color": "#ff0000", "lane": 0, "time": 0.0, "duration": 10.0})).unwrap();
    s.execute("layer.select", json!({"layers": []})).unwrap();
    s.execute("time.set", json!({"time": 2.0})).unwrap();
    let mut h = Harness::builder().with_size(vec2(1700.0, 1000.0)).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(5);
    let at = center(&h, "edit.toolbar.title");
    click(&mut h, at);
    let at = center(&h, "edit.toolbar.title.3");
    click(&mut h, at);
    h.run_steps(3);
    let comp = h.state().session.active_comp().unwrap().clone();
    let adj = comp.layers.iter().find(|l| l.switches.adjustment).unwrap_or_else(|| panic!("made: {:?}", h.state().ui.status));
    assert!(edit_sequence::is_adjustment_clip(adj));
    assert_eq!(adj.clip.as_ref().and_then(|c| c.video), Some(1), "V2, above the red clip");
    assert_eq!((adj.in_point.seconds(), adj.out_point.seconds()), (2.0, 7.0));
    // Its bar is a clip bar on V2 like any other.
    assert!(h.state().auto.find(&format!("edit.clip.{}.video", adj.id.0)).is_some(), "drawn as a clip");
}

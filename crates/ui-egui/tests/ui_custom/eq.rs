//! The EQ's response graph in Effect Controls: dragging band 2's node up 6 dB is one
//! undo step; a double-click adds band 5 at the pointer and its right-click menu deletes it again;
//! the presets run from the header's menu (egui_kittest; Effects & Presets lists them as looks only).
//! Nothing here renders (no `h.render()`).

use effectcraft_engine::Session;
use effectcraft_engine::effects::audio_eq::{self, BAND_IDS, ENABLE, FREQUENCY, GAIN, TYPE};
use effectcraft_engine::keyframe::Value as KV;
use effectcraft_engine::project::{LayerId, PropGroup};
use effectcraft_ui_egui::EffectcraftApp;
use effectcraft_ui_egui::dock::PanelKind;
use egui::{Event, Modifiers, PointerButton, Pos2, Rect, pos2, vec2};
use egui_kittest::{Harness, kittest::Queryable as _};
use serde_json::json;

/// A comp with a solid carrying an EQ, selected; Effect Controls maximized.
fn setup() -> (Harness<'static, EffectcraftApp>, u64, u64) {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Main", "width": 320, "height": 180, "frameRate": 30, "duration": 4})).unwrap();
    let lid = s.execute("layer.newSolid", json!({"name": "Voice", "color": "#406080"})).unwrap()["layer"].as_u64().unwrap();
    let fx = s.execute("effect.apply", json!({"layer": lid, "effect": audio_eq::ID})).unwrap()["effects"][0].as_u64().unwrap();
    s.state.selected_layers = vec![LayerId(lid)];
    s.state.selected_props = vec![(LayerId(lid), fx)];
    let mut app = EffectcraftApp::new(s);
    app.show_panel(PanelKind::EffectControls);
    app.ui.maximized = Some(PanelKind::EffectControls);
    let mut h = Harness::builder().with_size(vec2(1400.0, 1000.0)).build_eframe(|_| app);
    h.run_steps(4);
    (h, lid, fx)
}

fn rect(h: &Harness<'_, EffectcraftApp>, id: &str) -> Rect {
    let e = h.state().auto.previous.iter().chain(h.state().auto.elements.iter()).find(|e| e.id == id).unwrap_or_else(|| {
        let have: Vec<&String> = h.state().auto.elements.iter().map(|e| &e.id).filter(|i| i.contains("eq")).collect();
        panic!("no {id}; have {have:?}")
    });
    Rect::from_min_size(pos2(e.rect[0], e.rect[1]), vec2(e.rect[2], e.rect[3]))
}

fn eq(h: &Harness<'_, EffectcraftApp>, lid: u64) -> PropGroup {
    let l = h.state().session.active_comp().unwrap().layer(LayerId(lid)).unwrap().clone();
    l.effects().unwrap().groups().find(|g| g.match_id == audio_eq::ID).unwrap().clone()
}

fn val(g: &PropGroup, id: &str) -> KV {
    g.get(id).unwrap().value.clone()
}

fn num(g: &PropGroup, id: &str) -> f64 {
    match val(g, id) {
        KV::Scalar(v) => v,
        other => panic!("{id} is {other:?}"),
    }
}

fn drag(h: &mut Harness<'_, EffectcraftApp>, from: Pos2, to: Pos2) {
    h.event(Event::PointerMoved(from));
    h.step();
    h.event(Event::PointerButton { pos: from, button: PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.step();
    for k in 1..=8 {
        h.event(Event::PointerMoved(from + (to - from) * (k as f32 / 8.0)));
        h.step();
    }
    h.event(Event::PointerButton { pos: to, button: PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(3);
}

fn double_click(h: &mut Harness<'_, EffectcraftApp>, p: Pos2) {
    h.event(Event::PointerMoved(p));
    h.step();
    for _ in 0..2 {
        h.input_mut().events.push(Event::PointerButton { pos: p, button: PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
        h.input_mut().events.push(Event::PointerButton { pos: p, button: PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    }
    h.step();
    h.run_steps(3);
}

fn right_click(h: &mut Harness<'_, EffectcraftApp>, p: Pos2) {
    for pressed in [true, false] {
        h.input_mut().events.push(Event::PointerMoved(p));
        h.input_mut().events.push(Event::PointerButton { pos: p, button: PointerButton::Secondary, pressed, modifiers: Modifiers::NONE });
        h.step();
    }
    h.run_steps(3);
}

/// The screen point of (`hz`, `db`) on the graph (log 20 Hz – 20 kHz across, ±24 dB up).
fn graph_point(h: &Harness<'_, EffectcraftApp>, fx: u64, hz: f64, db: f64) -> Pos2 {
    let g = rect(h, &format!("effectControls.eq.{fx}.graph"));
    let ux = (hz / 20.0).log10() / 3.0;
    let uy = (db + 24.0) / 48.0;
    pos2(g.min.x + (ux as f32) * g.width(), g.max.y - (uy as f32) * g.height())
}

#[test]
fn dragging_node_2_up_6_db_is_one_undo_step() {
    let (mut h, lid, fx) = setup();
    let node = rect(&h, &format!("effectControls.eq.{fx}.node.2")).center();
    let before = eq(&h, lid);
    assert_eq!(num(&before, BAND_IDS[1][GAIN]), 0.0);
    let freq = num(&before, BAND_IDS[1][FREQUENCY]);
    let undo = h.state().session.history.undo.len();
    let px_per_db = rect(&h, &format!("effectControls.eq.{fx}.graph")).height() / 48.0;
    drag(&mut h, node, node - vec2(0.0, 6.0 * px_per_db));
    let after = eq(&h, lid);
    let gain = num(&after, BAND_IDS[1][GAIN]);
    assert!((gain - 6.0).abs() < 0.3, "band 2 gain {gain}");
    assert!((num(&after, BAND_IDS[1][FREQUENCY]) - freq).abs() < 1e-6, "a vertical drag keeps the frequency");
    assert_eq!(h.state().session.history.undo.len(), undo + 1, "the drag is one undo step");
    h.state_mut().session.execute("edit.undo", json!({})).unwrap();
    assert_eq!(num(&eq(&h, lid), BAND_IDS[1][GAIN]), 0.0, "one undo restores it");
}

#[test]
fn double_click_adds_band_5_and_its_menu_deletes_it() {
    let (mut h, lid, fx) = setup();
    assert_eq!(val(&eq(&h, lid), BAND_IDS[4][ENABLE]), KV::Bool(false));
    // Empty space: 100 Hz, +12 dB (the default nodes sit on the 0 dB line at 250 Hz, 1k and 4k).
    let at = graph_point(&h, fx, 100.0, 12.0);
    let undo = h.state().session.history.undo.len();
    double_click(&mut h, at);
    let g = eq(&h, lid);
    assert_eq!(val(&g, BAND_IDS[4][ENABLE]), KV::Bool(true), "band 5 is the new band");
    assert_eq!(val(&g, BAND_IDS[4][TYPE]), KV::Enum(audio_eq::BandType::Bell.index()));
    assert!((num(&g, BAND_IDS[4][FREQUENCY]) / 100.0 - 1.0).abs() < 0.05, "at the pointer's frequency");
    assert!((num(&g, BAND_IDS[4][GAIN]) - 12.0).abs() < 0.5, "at the pointer's gain");
    assert_eq!(val(&g, BAND_IDS[0][ENABLE]), KV::Bool(false), "the Low Cut slot stays free");
    assert_eq!(h.state().session.history.undo.len(), undo + 1, "adding is one undo step");
    // Its right-click menu ▸ Delete Band disables the slot.
    h.run_steps(2);
    let node = rect(&h, &format!("effectControls.eq.{fx}.node.5")).center();
    right_click(&mut h, node);
    h.get_by_label("Delete Band").click();
    h.run_steps(3);
    assert_eq!(val(&eq(&h, lid), BAND_IDS[4][ENABLE]), KV::Bool(false), "Delete Band disables band 5");
    assert!(h.state().auto.elements.iter().all(|e| e.id != format!("effectControls.eq.{fx}.node.5")));
    // The effect itself is still there.
    assert_eq!(eq(&h, lid).match_id, audio_eq::ID);
}

#[test]
fn presets_run_from_the_header_menu() {
    let (mut h, lid, fx) = setup();
    // The header's Presets menu.
    let button = rect(&h, &format!("effectControls.eq.{fx}.presets")).center();
    h.event(Event::PointerMoved(button));
    h.step();
    h.event(Event::PointerButton { pos: button, button: PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.event(Event::PointerButton { pos: button, button: PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(3);
    let undo = h.state().session.history.undo.len();
    h.get_by_label("Voice: Low Rolloff for Speech").click();
    h.run_steps(3);
    let g = eq(&h, lid);
    assert_eq!(g.uid, fx, "the preset sets this EQ");
    assert_eq!(val(&g, BAND_IDS[0][ENABLE]), KV::Bool(true));
    assert_eq!(num(&g, BAND_IDS[0][FREQUENCY]), 100.0);
    assert_eq!(h.state().session.history.undo.len(), undo + 1);

    // Effects & Presets has no Audio ▸ EQ folder any more: the presets are looks
    // (`ui_custom looks::eq_presets_are_listed_once_in_effects_and_presets`).
}

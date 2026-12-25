//! The Graphic EQ's slider graph in Effect Controls: dragging band 5 (500 Hz in the
//! ten-band layout) to +4 dB is one undo step and edits one slider; a Shift-drag paints a curve over
//! the sliders it crosses in one undo step; right-click ▸ Flatten sets every slider to 0 in one undo
//! step (egui_kittest). Nothing here renders (no `h.render()`).

use effectcraft_engine::Session;
use effectcraft_engine::effects::audio_geq::{self, IDS};
use effectcraft_engine::project::{LayerId, PropGroup};
use effectcraft_ui_egui::EffectcraftApp;
use effectcraft_ui_egui::dock::PanelKind;
use egui::{Event, Modifiers, PointerButton, Pos2, Rect, pos2, vec2};
use egui_kittest::{Harness, kittest::Queryable as _};
use serde_json::json;

/// A comp with a solid carrying a Graphic EQ, selected; Effect Controls maximized.
fn setup() -> (Harness<'static, EffectcraftApp>, u64, u64) {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Main", "width": 320, "height": 180, "frameRate": 30, "duration": 4})).unwrap();
    let lid = s.execute("layer.newSolid", json!({"name": "Voice", "color": "#406080"})).unwrap()["layer"].as_u64().unwrap();
    let fx = s.execute("effect.apply", json!({"layer": lid, "effect": audio_geq::ID})).unwrap()["effects"][0].as_u64().unwrap();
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
        let have: Vec<&String> = h.state().auto.elements.iter().map(|e| &e.id).filter(|i| i.contains("geq")).collect();
        panic!("no {id}; have {have:?}")
    });
    Rect::from_min_size(pos2(e.rect[0], e.rect[1]), vec2(e.rect[2], e.rect[3]))
}

fn geq(h: &Harness<'_, EffectcraftApp>, lid: u64) -> PropGroup {
    let l = h.state().session.active_comp().unwrap().layer(LayerId(lid)).unwrap().clone();
    l.effects().unwrap().groups().find(|g| g.match_id == audio_geq::ID).unwrap().clone()
}

fn num(g: &PropGroup, id: &str) -> f64 {
    match g.get(id).unwrap().value.clone() {
        effectcraft_engine::keyframe::Value::Scalar(v) => v,
        other => panic!("{id} is {other:?}"),
    }
}

fn drag(h: &mut Harness<'_, EffectcraftApp>, from: Pos2, to: Pos2, mods: Modifiers) {
    h.event(Event::ModifiersChanged(mods));
    h.event(Event::PointerMoved(from));
    h.step();
    h.event(Event::PointerButton { pos: from, button: PointerButton::Primary, pressed: true, modifiers: mods });
    h.step();
    for k in 1..=12 {
        h.event(Event::PointerMoved(from + (to - from) * (k as f32 / 12.0)));
        h.step();
    }
    h.event(Event::PointerButton { pos: to, button: PointerButton::Primary, pressed: false, modifiers: mods });
    h.step();
    h.event(Event::ModifiersChanged(Modifiers::NONE));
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

/// Pixels per dB on the graph (±14 dB across its height).
fn px_per_db(h: &Harness<'_, EffectcraftApp>, fx: u64) -> f32 {
    rect(h, &format!("effectControls.geq.{fx}.graph")).height() / 28.0
}

#[test]
fn dragging_band_5_to_plus_4_db_is_one_undo_step_and_edits_one_slider() {
    let (mut h, lid, fx) = setup();
    // Ten bands by default: band 5 is the 500 Hz slider, g15.
    let node = rect(&h, &format!("effectControls.geq.{fx}.band.5")).center();
    let undo = h.state().session.history.undo.len();
    let before = geq(&h, lid);
    assert_eq!(num(&before, "g15"), 0.0);
    let k = px_per_db(&h, fx);
    drag(&mut h, node, node - vec2(0.0, 4.0 * k), Modifiers::NONE);
    let after = geq(&h, lid);
    let g = num(&after, "g15");
    assert!((g - 4.0).abs() < 0.3, "band 5 reads {g} dB");
    for (i, id) in IDS.iter().enumerate() {
        if i != 14 {
            assert_eq!(num(&after, id), 0.0, "{id} stays at 0");
        }
    }
    assert_eq!(h.state().session.history.undo.len(), undo + 1, "the drag is one undo step");
    h.state_mut().session.execute("edit.undo", json!({})).unwrap();
    assert_eq!(num(&geq(&h, lid), "g15"), 0.0, "one undo restores it");
}

#[test]
fn shift_drag_paints_a_curve_in_one_undo_step() {
    let (mut h, lid, fx) = setup();
    let (from, to) = (rect(&h, &format!("effectControls.geq.{fx}.band.4")).center(), rect(&h, &format!("effectControls.geq.{fx}.band.8")).center());
    let undo = h.state().session.history.undo.len();
    let k = px_per_db(&h, fx);
    // From band 4 (250 Hz) at 0 dB to band 8 (4 kHz) at +6 dB, with Shift held.
    drag(&mut h, from, pos2(to.x, from.y - 6.0 * k), Modifiers::SHIFT);
    let g = geq(&h, lid);
    // The ten sliders are g03, g06, g09, g12, g15, g18, g21, g24, g27, g30: band 4 = g12 … band 8 = g24.
    let painted: Vec<f64> = ["g12", "g15", "g18", "g21", "g24"].iter().map(|id| num(&g, id)).collect();
    assert!(painted.windows(2).all(|w| w[1] > w[0]), "a rising curve: {painted:?}");
    assert!((painted[4] - 6.0).abs() < 0.5, "band 8 reads {} dB", painted[4]);
    assert!(num(&g, "g09").abs() < 0.2 && num(&g, "g27").abs() < 0.2, "the sliders outside the stroke stay put");
    assert_eq!(h.state().session.history.undo.len(), undo + 1, "the stroke is one undo step");
}

#[test]
fn flatten_resets_every_slider_in_one_undo_step() {
    let (mut h, lid, fx) = setup();
    for (id, db) in [("g05", 3.0), ("g15", 4.0), ("g27", -7.0)] {
        let uid = geq(&h, lid).get(id).unwrap().uid;
        h.state_mut().session.execute("prop.set", json!({"layer": lid, "prop": uid, "value": db})).unwrap();
    }
    h.run_steps(3);
    assert_eq!(num(&geq(&h, lid), "g15"), 4.0);
    let undo = h.state().session.history.undo.len();
    // Right-click on empty graph space (below the nodes, left of 100 Hz).
    let g = rect(&h, &format!("effectControls.geq.{fx}.graph"));
    right_click(&mut h, pos2(g.min.x + 10.0, g.max.y - 12.0));
    h.get_by_label("Flatten").click();
    h.run_steps(3);
    let after = geq(&h, lid);
    assert!(IDS.iter().all(|id| num(&after, id) == 0.0), "every slider is back at 0 dB");
    assert_eq!(h.state().session.history.undo.len(), undo + 1, "Flatten is one undo step");
    h.state_mut().session.execute("edit.undo", json!({})).unwrap();
    assert_eq!(num(&geq(&h, lid), "g15"), 4.0, "one undo brings them back");
}

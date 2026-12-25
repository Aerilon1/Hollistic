//! The declared effect handles in the Composition viewer. Generate > Circle has a
//! draggable radius ring (`viewer.effectHandle.<effect uid>.0.edge`) in place of the generic
//! centre crosshair; an effect without a row keeps its `viewer.effectPoint.*` crosshairs; no handle
//! takes a click while an eyedropper pick is armed.

use effectcraft_engine::Session;
use effectcraft_engine::keyframe::Value as KV;
use effectcraft_engine::project::{Layer, LayerId};
use effectcraft_ui_egui::EffectcraftApp;
use effectcraft_ui_egui::dock::PanelKind;
use effectcraft_ui_egui::panels::viewer::comp_to_screen;
use effectcraft_ui_egui::state::FxPick;
use egui::{Event, Modifiers, PointerButton, Pos2, pos2, vec2};
use egui_kittest::Harness;
use serde_json::json;

fn layer(s: &Session, id: u64) -> Layer {
    s.active_comp().unwrap().layer(LayerId(id)).unwrap().clone()
}

struct Circle {
    layer: u64,
    fx: u64,
    center: u64,
    radius: u64,
    color: u64,
}

/// A 640×360 comp with a 200×100 solid, rotated 30° and scaled 200 %, carrying a selected Circle.
fn setup(effect: &str) -> (Session, u64, u64) {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Main", "width": 640, "height": 360, "frameRate": 30, "duration": 4})).unwrap();
    let lid = s.execute("layer.newSolid", json!({"name": "Solid", "color": "#406080", "width": 200, "height": 100})).unwrap()["layer"].as_u64().unwrap();
    s.execute("prop.set", json!({"layer": lid, "path": "transform/scale", "value": [200.0, 200.0]})).unwrap();
    s.execute("prop.set", json!({"layer": lid, "path": "transform/rotation", "value": 30.0})).unwrap();
    let fx = s.execute("effect.apply", json!({"layer": lid, "effect": effect})).unwrap()["effects"][0].as_u64().unwrap();
    s.state.selected_layers = vec![LayerId(lid)];
    s.state.selected_props = vec![(LayerId(lid), fx)];
    (s, lid, fx)
}

fn circle() -> (Session, Circle) {
    let (s, lid, fx) = setup("ec.generate.circle");
    let l = layer(&s, lid);
    let g = l.effects().unwrap().find_group(fx).unwrap();
    let c = Circle { layer: lid, fx, center: g.get("center").unwrap().uid, radius: g.get("radius").unwrap().uid, color: g.get("color").unwrap().uid };
    (s, c)
}

fn harness(s: Session) -> Harness<'static, EffectcraftApp> {
    let mut app = EffectcraftApp::new(s);
    app.show_panel(PanelKind::EffectControls);
    let mut h = Harness::builder().with_size(vec2(1700.0, 1100.0)).build_eframe(|_| app);
    settle(&mut h);
    h
}

fn settle(h: &mut Harness<'_, EffectcraftApp>) {
    for _ in 0..600 {
        h.step();
        if h.state().frames.inflight() == 0 && h.state().frames.last_ms.lock().map(|v| *v > 0.0).unwrap_or(false) {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    for _ in 0..4 {
        h.step();
    }
}

fn ids(h: &Harness<'_, EffectcraftApp>) -> Vec<String> {
    h.state().auto.previous.iter().chain(h.state().auto.elements.iter()).map(|e| e.id.clone()).collect()
}

fn centre_of(h: &Harness<'_, EffectcraftApp>, id: &str) -> Pos2 {
    let e = h.state().auto.previous.iter().chain(h.state().auto.elements.iter()).find(|e| e.id == id).unwrap_or_else(|| panic!("no {id}"));
    pos2(e.rect[0] + e.rect[2] / 2.0, e.rect[1] + e.rect[3] / 2.0)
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

fn click(h: &mut Harness<'_, EffectcraftApp>, pos: Pos2) {
    h.event(Event::PointerMoved(pos));
    h.step();
    h.event(Event::PointerButton { pos, button: PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.step();
    h.event(Event::PointerButton { pos, button: PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(3);
}

fn value(h: &Harness<'_, EffectcraftApp>, c: &Circle, prop: u64) -> KV {
    layer(&h.state().session, c.layer).props.find(prop).unwrap().value.clone()
}

/// The screen position of an effect-space point of the test layer (anchor at the layer centre,
/// position at the comp centre, rotation 30°, scale 200 %).
fn screen_of(h: &Harness<'_, EffectcraftApp>, p: [f64; 2]) -> Pos2 {
    let (s, c) = 30f64.to_radians().sin_cos();
    let (dx, dy) = ((p[0] - 100.0) * 2.0, (p[1] - 50.0) * 2.0);
    comp_to_screen(&h.ctx, [(320.0 + dx * c - dy * s) as f32, (180.0 + dx * s + dy * c) as f32]).unwrap()
}

#[test]
fn circle_radius_ring_drags_in_one_undo_step() {
    let (s, c) = circle();
    let mut h = harness(s);
    let edge = format!("viewer.effectHandle.{}.0.edge", c.fx);
    assert!(ids(&h).contains(&edge), "the radius ring's grip is registered");
    assert!(!ids(&h).contains(&format!("viewer.effectPoint.{}", c.center)), "the handle owns the centre: no generic crosshair");
    assert!(ids(&h).contains(&format!("viewer.effectHandle.{}.0.center", c.fx)), "and the centre is still draggable");
    assert_eq!(value(&h, &c, c.radius), KV::Scalar(75.0));
    let centre = value(&h, &c, c.center);
    let undo = h.state().session.history.undo.len();
    // The ring's grip rests at the ring's right (effect-space angle 0); drag it to (190, 80):
    // 90 across and 30 down from the centre (100, 50), whatever the layer's rotation and scale.
    let from = centre_of(&h, &edge);
    let want = (90f64).hypot(30.0);
    let to = screen_of(&h, [190.0, 80.0]);
    drag(&mut h, from, to);
    let KV::Scalar(r) = value(&h, &c, c.radius) else { panic!("radius is not a number") };
    assert!((r - want).abs() < 1.0, "radius {r} vs {want}");
    assert_eq!(value(&h, &c, c.center), centre, "the ring drag leaves the centre");
    assert_eq!(h.state().session.history.undo.len(), undo + 1, "the drag is one undo step");
    h.state_mut().session.execute("edit.undo", json!({})).unwrap();
    assert_eq!(value(&h, &c, c.radius), KV::Scalar(75.0), "one undo restores the radius");
    // The centre handle moves the centre (also one step) and leaves the radius.
    h.run_steps(3);
    let at = centre_of(&h, &format!("viewer.effectHandle.{}.0.center", c.fx));
    let undo = h.state().session.history.undo.len();
    let to = screen_of(&h, [140.0, 70.0]);
    drag(&mut h, at, to);
    let KV::Vec2(now) = value(&h, &c, c.center) else { panic!("centre is not a point") };
    assert!((now[0] - 140.0).abs() < 1.0 && (now[1] - 70.0).abs() < 1.0, "centre follows the pointer: {now:?}");
    assert_eq!(value(&h, &c, c.radius), KV::Scalar(75.0));
    assert_eq!(h.state().session.history.undo.len(), undo + 1, "one step");
}

#[test]
fn effects_without_a_row_keep_todays_points() {
    let (s, lid, fx) = setup("ec.generate.gradientramp");
    let l = layer(&s, lid);
    let g = l.effects().unwrap().find_group(fx).unwrap();
    let (start, end) = (g.get("start").unwrap().uid, g.get("end").unwrap().uid);
    let h = harness(s);
    let have = ids(&h);
    assert!(have.contains(&format!("viewer.effectPoint.{start}")) && have.contains(&format!("viewer.effectPoint.{end}")), "Gradient Ramp's two points");
    assert!(!have.iter().any(|i| i.starts_with("viewer.effectHandle.")), "no declared handles");
}

#[test]
fn handles_ignore_clicks_while_picking() {
    let (s, c) = circle();
    let mut h = harness(s);
    let edge = format!("viewer.effectHandle.{}.0.edge", c.fx);
    let on_ring = centre_of(&h, &edge);
    let radius = value(&h, &c, c.radius);
    let undo = h.state().session.history.undo.len();
    h.state_mut().ui.fx_pick = Some(FxPick { kind: "color".into(), layer: c.layer, prop: c.color, name: "Color".into() });
    h.run_steps(3);
    assert!(!ids(&h).iter().any(|i| i.starts_with("viewer.effectHandle.")), "no handle hit testing while a pick is armed");
    click(&mut h, on_ring);
    if h.state().ui.fx_pick.is_some() {
        // The frame to sample wasn't ready: wait for it and click again.
        settle(&mut h);
        click(&mut h, on_ring);
    }
    assert!(h.state().ui.fx_pick.is_none(), "the click is the pick's");
    assert_eq!(value(&h, &c, c.radius), radius, "and did not drag the ring");
    // (The sampled colour is the disk's own colour, so the value itself can't tell a sample from no sample.)
    assert!(h.state().session.history.undo.len() <= undo + 1, "the pick is the only edit");
}

/// An audio effect that only works on layers shows "Works on layers only" under its
/// name on an audio bus and not on a clip layer (when written, no shipping effect was layers-only, so a
/// test effect stands in: installed in the rack registry and put on the layers by hand).
#[test]
fn the_layers_only_note_shows_on_a_bus_and_not_on_a_layer() {
    use effectcraft_engine::effects::audio_rack::{self, RackEffect, Step, passthrough};
    use effectcraft_engine::effects::{EffectSpec, Params};
    use effectcraft_engine::project::{GroupKind, PropGroup};

    const ID: &str = "ec.audio.test.uilayersonly";
    struct LayersOnly;
    impl RackEffect for LayersOnly {
        fn spec(&self) -> EffectSpec {
            EffectSpec { id: ID, name: "Layers Only", category: "Audio", params: vec![], render: passthrough, gpu: false, float: true }
        }
        fn preroll(&self, _: &Params, _: u32) -> f64 {
            0.0
        }
        fn layers_only(&self) -> bool {
            true
        }
        fn process(&self, _: &[Step], _: &mut [f32], _: u32, _: f64) {}
    }
    static LAYERS_ONLY: LayersOnly = LayersOnly;
    audio_rack::install_test_effect(&LAYERS_ONLY);

    let (mut s, lid, _) = setup("ec.generate.circle");
    let bus = s.execute("audio.bus.addEffect", json!({"master": true, "effect": "ec.audio.limiter"})).unwrap()["layer"].as_u64().unwrap();
    let cid = s.active_comp_id().unwrap();
    for (layer, uid) in [(bus, 9001u64), (lid, 9002)] {
        s.edit("test: add the layers-only effect", None, |p, _| {
            let mut g = PropGroup::new(uid, ID, "Layers Only");
            g.kind = GroupKind::Effect { effect: ID.into() };
            let comp = p.comp_mut(cid).ok_or(effectcraft_engine::EngineError::NoComp)?;
            let l = comp.layers.iter_mut().find(|l| l.id.0 == layer).ok_or(effectcraft_engine::EngineError::NoComp)?;
            l.props.sub_mut("effects").ok_or(effectcraft_engine::EngineError::NoComp)?.children.push(g.into());
            Ok(())
        })
        .unwrap();
    }
    s.state.selected_layers = vec![LayerId(bus)];
    let mut h = harness(s);
    assert!(ids(&h).contains(&"effectControls.busNote.9001".to_string()), "the note on the master bus");
    h.state_mut().session.execute("layer.select", json!({"layers": [lid]})).unwrap();
    h.run_steps(4);
    assert!(!ids(&h).iter().any(|i| i.starts_with("effectControls.busNote.")), "no note on a clip layer");
}

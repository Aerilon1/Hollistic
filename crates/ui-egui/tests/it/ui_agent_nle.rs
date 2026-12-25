//! The control channel's NLE contract, which replaced the layer timeline's
//! `ui.timeline.locate` and `timeline.layer.*` / `timeline.prop.*` ids. An agent finds a clip on
//! the Edit timeline (`ui.edit.locate`), selects it with a click at that point, opens its keyframe
//! lane and finds a property's row and keys (`ui.keys.reveal`), opens Curves on the property
//! (`ui.curves.show`) and finds Inspector rows (`ui.inspector.reveal`). The old method and ids
//! answer with an error naming their replacement.

use effectcraft_engine::Session;
use effectcraft_engine::project::LayerId;
use effectcraft_ui_egui::EffectcraftApp;
use effectcraft_ui_egui::control::{self, ControlRequest, Outcome};
use egui::{Event, Modifiers, PointerButton, Pos2, pos2, vec2};
use egui_kittest::Harness;
use serde_json::{Value, json};

const FPS: f64 = 30.0;

fn layer_of(v: &Value) -> u64 {
    v["layer"].as_u64().or_else(|| v["layers"][0].as_u64()).unwrap_or_else(|| panic!("no layer in {v}"))
}

/// A 10 s sequence: clip A (V1, 2-7 s) with Opacity keys at layer time 0.5 s and 2 s, a Rotation
/// key at 1 s and a Gaussian Blur; clip B (V2, 0-6 s) without keys. Nothing is selected.
fn harness() -> (Harness<'static, EffectcraftApp>, u64, u64) {
    let mut s = Session::default();
    s.execute("project.setup", json!({"name": "Agent", "width": 320, "height": 180, "frameRate": FPS, "duration": 10, "kind": "sequence"})).unwrap();
    let a = layer_of(&s.execute("clip.addLayer", json!({"kind": "solid", "color": "#ff0000", "lane": 0, "time": 2.0, "duration": 5.0})).unwrap());
    let b = layer_of(&s.execute("clip.addLayer", json!({"kind": "solid", "color": "#00ff00", "lane": 1, "time": 0.0, "duration": 6.0})).unwrap());
    for (path, t, v) in [("transform/opacity", 0.5, json!(0)), ("transform/opacity", 2.0, json!(100)), ("transform/rotation", 1.0, json!(45))] {
        s.execute("prop.addKey", json!({"layer": a, "path": path, "time": t, "value": v})).unwrap();
    }
    s.execute("effect.apply", json!({"layers": [a], "effect": "Gaussian Blur"})).unwrap();
    s.execute("layer.select", json!({"layers": []})).unwrap();
    let mut h = Harness::builder().with_size(vec2(1600.0, 1000.0)).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(4);
    (h, a, b)
}

/// Sends one control request as the app's frame loop does: a `Retry` is asked again after the
/// next frame (up to 40 frames), and the reply is returned.
fn send(h: &mut Harness<'_, EffectcraftApp>, method: &str, params: Value) -> Value {
    for _ in 0..40 {
        let ctx = h.ctx.clone();
        let (req, _rx) = ControlRequest::new(method, params.clone());
        let now = h.state().now();
        match control::handle(h.state_mut(), &ctx, &req, now) {
            Outcome::Done(v) => return v,
            Outcome::Retry(_) => h.run_steps(1),
            _ => panic!("{method}: an unexpected outcome"),
        }
    }
    panic!("{method} {params}: still retrying after 40 frames")
}

fn result(h: &mut Harness<'_, EffectcraftApp>, method: &str, params: Value) -> Value {
    let v = send(h, method, params.clone());
    assert_eq!(v["ok"], true, "{method} {params}: {v}");
    v["result"].clone()
}

fn error(h: &mut Harness<'_, EffectcraftApp>, method: &str, params: Value) -> String {
    let v = send(h, method, params.clone());
    assert_eq!(v["ok"], false, "{method} {params} should fail: {v}");
    v["error"].as_str().unwrap_or_default().to_string()
}

fn at(v: &Value) -> Pos2 {
    pos2(v["x"].as_f64().unwrap() as f32, v["y"].as_f64().unwrap() as f32)
}

fn click(h: &mut Harness<'_, EffectcraftApp>, p: Pos2) {
    h.event(Event::PointerMoved(p));
    h.step();
    h.event(Event::PointerButton { pos: p, button: PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.step();
    h.event(Event::PointerButton { pos: p, button: PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(3);
}

fn uid(h: &Harness<'_, EffectcraftApp>, layer: u64, path: &str) -> u64 {
    h.state().session.active_comp().unwrap().layer(LayerId(layer)).unwrap().props.prop(path).unwrap().uid
}

/// The x of comp time `t` on the Edit ruler.
fn ruler_x(h: &Harness<'_, EffectcraftApp>, t: f64) -> f32 {
    let e = h.state().auto.find("edit.ruler").expect("the ruler");
    let (start, pps) = e.label.split_once(',').map(|(a, b)| (a.parse::<f64>().unwrap(), b.parse::<f64>().unwrap())).unwrap();
    e.rect[0] + 6.0 + ((t - start) * pps) as f32
}

fn ids(v: &Value) -> Vec<String> {
    v.as_array().unwrap().iter().map(|e| e["id"].as_str().unwrap().to_string()).collect()
}

/// Ctrl+wheel over the Curves graph zooms its values about the pointer (egui hands that
/// gesture over as a zoom with no scroll, so it did nothing) and turns auto-zoom off, without
/// zooming time.
#[test]
fn ctrl_wheel_over_the_curves_graph_zooms_the_values() {
    let (mut h, a, _) = harness();
    result(&mut h, "ui.curves.show", json!({"clip": a, "path": "transform/opacity"}));
    h.run_steps(3);
    let e = h.state().auto.find("curves.graph").expect("the graph").clone();
    let plot = egui::Rect::from_min_size(pos2(e.rect[0], e.rect[1]), vec2(e.rect[2], e.rect[3]));
    let view = |h: &Harness<'_, EffectcraftApp>| {
        let v = &h.state().ui.curves.view;
        (v.graph_auto_zoom, v.graph_range, v.pps, v.start)
    };
    let (_, _, pps0, start0) = view(&h);
    for (delta, zoomed_in) in [(3.0, true), (-6.0, false)] {
        let before = view(&h).1;
        h.event(Event::ModifiersChanged(Modifiers::COMMAND));
        h.event(Event::PointerMoved(plot.center()));
        h.event(Event::MouseWheel {
            unit: egui::MouseWheelUnit::Line,
            delta: vec2(0.0, delta),
            modifiers: Modifiers::COMMAND,
            phase: egui::TouchPhase::Move,
            source: egui::MouseWheelSource::Wheel,
        });
        h.run_steps(20);
        h.event(Event::ModifiersChanged(Modifiers::NONE));
        h.run_steps(2);
        let (auto, range, pps, start) = view(&h);
        let (lo, hi) = range.expect("Ctrl+wheel set a value range");
        assert!(!auto, "a manual value zoom turns auto-zoom off");
        assert_eq!((pps, start), (pps0, start0), "time is not zoomed");
        if let Some((blo, bhi)) = before {
            assert_eq!(hi - lo < bhi - blo, zoomed_in, "{delta}: {before:?} → {range:?}");
        }
    }
}

/// Dragging the playhead back and forth over the ruler and the clips while the sequence
/// plays (and with playback stopped and restarted under the drag) never crashes, and the
/// playhead stays in the sequence.
#[test]
fn scrubbing_while_playing_never_crashes() {
    let (mut h, a, _) = harness();
    let bar = result(&mut h, "ui.edit.locate", json!({"clip": a}));
    click(&mut h, at(&bar));
    let e = h.state().auto.find("edit.ruler").expect("the ruler").clone();
    let ruler = egui::Rect::from_min_size(pos2(e.rect[0], e.rect[1]), vec2(e.rect[2], e.rect[3]));
    let now = h.state().now();
    h.state_mut().toggle_play(now);
    h.run_steps(2);
    for (round, y) in [ruler.center().y, at(&bar).y, ruler.center().y].into_iter().enumerate() {
        let from = pos2(ruler.min.x + 8.0, y);
        h.event(Event::PointerMoved(from));
        h.event(Event::PointerButton { pos: from, button: PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
        h.step();
        for k in 0..60 {
            // Out past both ends of the ruler and back.
            let f = (k as f32 / 15.0 * std::f32::consts::PI).sin() * 0.5 + 0.5;
            let x = ruler.min.x - 40.0 + (ruler.width() + 80.0) * f;
            h.event(Event::PointerMoved(pos2(x, y)));
            if k == 30 {
                let now = h.state().now();
                h.state_mut().toggle_play(now);
            }
            h.step();
            let t = h.state().session.time().seconds();
            assert!((0.0..=10.0).contains(&t), "round {round}: {t}");
        }
        h.event(Event::PointerButton { pos: pos2(ruler.center().x, y), button: PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
        h.run_steps(3);
    }
    h.state_mut().stop();
    h.run_steps(2);
}

/// The fill colours painted inside `area` in the last frame (paths, and the hairlines keyframe
/// glyphs draw in their fill colour).
fn fills(h: &Harness<'_, EffectcraftApp>, area: egui::Rect) -> Vec<egui::Color32> {
    use egui::epaint::Shape;
    fn walk(s: &Shape, area: egui::Rect, out: &mut Vec<egui::Color32>) {
        match s {
            Shape::Vec(v) => v.iter().for_each(|s| walk(s, area, out)),
            Shape::Path(p) if !p.points.is_empty() && p.points.iter().all(|q| area.contains(*q)) => out.push(p.fill),
            _ => {}
        }
    }
    let mut out = vec![];
    for c in &h.output().shapes {
        walk(&c.shape, area, &mut out);
    }
    out
}

/// While a selection box is dragged over a keyframe lane, the keys it touches already show
/// as selected; the release then selects them.
#[test]
fn keys_inside_a_lane_selection_box_show_selected_while_it_is_drawn() {
    let (mut h, a, _) = harness();
    let bar = result(&mut h, "ui.edit.locate", json!({"clip": a}));
    click(&mut h, at(&bar));
    let row = result(&mut h, "ui.keys.reveal", json!({"clip": a, "path": "transform/opacity"}));
    h.run_steps(3);
    let keys: Vec<Pos2> = row["keys"].as_array().unwrap().iter().map(at).collect();
    assert_eq!(keys.len(), 2, "{row}");
    assert!(h.state().session.state.selected_keys.is_empty());
    let t = h.state().tokens;
    let glyph = |p: Pos2| egui::Rect::from_center_size(p, vec2(16.0, 16.0));
    assert!(!fills(&h, glyph(keys[0])).contains(&t.keyframe_selected), "not selected to begin with");
    // A box from empty lane space left of the first key, over both keys, the button still down.
    let from = keys[0] + vec2(-25.0, -6.0);
    h.event(Event::PointerMoved(from));
    h.step();
    h.event(Event::PointerButton { pos: from, button: PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.step();
    let to = keys[1] + vec2(12.0, 6.0);
    for k in 1..=10 {
        h.event(Event::PointerMoved(from + (to - from) * (k as f32 / 10.0)));
        h.step();
    }
    assert!(h.state().auto.find("edit.keys.marquee").is_some(), "the selection box is drawn");
    for k in &keys {
        assert!(fills(&h, glyph(*k)).contains(&t.keyframe_selected), "a key inside the box shows selected while it is drawn");
    }
    h.event(Event::PointerButton { pos: to, button: PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(3);
    assert_eq!(h.state().session.state.selected_keys.len(), 2, "the release selects them");
}

#[test]
fn an_agent_selects_a_clip_and_reaches_its_keys_curves_and_inspector_rows() {
    let (mut h, a, _) = harness();
    // Find the clip on the Edit timeline (by id, and by name) and select it with a click there.
    let bar = result(&mut h, "ui.edit.locate", json!({"clip": a}));
    assert_eq!(bar["id"], format!("edit.clip.{a}.video"));
    let name = h.state().session.active_comp().unwrap().layer(LayerId(a)).unwrap().name.clone();
    assert_eq!(result(&mut h, "ui.edit.locate", json!({"clip": name}))["id"], bar["id"], "a clip can be named");
    let at3 = result(&mut h, "ui.edit.locate", json!({"clip": a, "time": 3.0}));
    assert!((at3["x"].as_f64().unwrap() as f32 - ruler_x(&h, 3.0)).abs() < 0.5, "the point sits at 3 s on the ruler: {at3}");
    assert_eq!(at3["y"], bar["y"]);
    click(&mut h, at(&at3));
    assert_eq!(h.state().session.state.selected_layers, vec![LayerId(a)], "a click at the located point selects the clip");

    // Its keyframe lane: the strip with the merged keys (3 frames) and a row per animated setting.
    let lane = result(&mut h, "ui.keys.reveal", json!({"clip": a}));
    assert!(h.state().ui.timeline.key_lanes.contains(&a), "the lane opened");
    assert_eq!(lane["id"], format!("edit.keys.{a}.strip"));
    assert_eq!(lane["toggle"], format!("edit.keys.{a}.toggle"));
    let (op, rot) = (uid(&h, a, "transform/opacity"), uid(&h, a, "transform/rotation"));
    assert_eq!(ids(&lane["props"]), vec![format!("edit.keys.{a}.prop.{rot}"), format!("edit.keys.{a}.prop.{op}")], "tree order");
    assert_eq!(lane["keys"].as_array().unwrap().len(), 3, "{lane}");

    // A property's row and its keys, by path; the point at a time sits on the row.
    let row = result(&mut h, "ui.keys.reveal", json!({"clip": a, "path": "transform/opacity", "time": 4.0}));
    assert_eq!(row["id"], format!("edit.keys.{a}.prop.{op}"));
    assert_eq!(row["uid"], op);
    let frame = |secs: f64| (secs * FPS).round() as i64;
    assert_eq!(ids(&row["keys"]), vec![format!("edit.keys.{a}.key.{op}.{}", frame(2.5)), format!("edit.keys.{a}.key.{op}.{}", frame(4.0))]);
    assert!((row["x"].as_f64().unwrap() as f32 - ruler_x(&h, 4.0)).abs() < 0.5);
    // A click on the second key's point selects that key.
    let key = row["keys"][1].clone();
    click(&mut h, at(&key));
    let sel = &h.state().session.state.selected_keys;
    assert_eq!(sel.len(), 1, "one key selected: {sel:?}");
    assert_eq!(sel[0].prop, op);

    // Curves on the property: its keys on the graph; then the Ease tab.
    let curves = result(&mut h, "ui.curves.show", json!({"clip": a, "path": "transform/opacity"}));
    assert_eq!(curves["tab"], "graph");
    let graph_keys = ids(&curves["keys"]);
    assert!(!graph_keys.is_empty() && graph_keys.iter().all(|k| k.starts_with(&format!("curves.graph.key.{op}."))), "{curves}");
    assert_eq!(result(&mut h, "ui.curves.show", json!({"tab": "ease"}))["tab"], "ease");
    assert!(h.state().auto.find("curves.tab.ease").is_some());

    // Inspector rows: a transform setting on Properties, an effect's on Effect Controls.
    let opacity = result(&mut h, "ui.inspector.reveal", json!({"clip": a, "path": "transform/opacity"}));
    assert_eq!(opacity["page"], "properties", "{opacity}");
    assert_eq!(opacity["uid"], op);
    assert_eq!(opacity["addKey"], format!("properties.prop.{op}.keyKey"), "an animated setting has its ◆: {opacity}");
    assert_eq!(opacity["stopwatch"], Value::Null);
    let scale = result(&mut h, "ui.inspector.reveal", json!({"clip": a, "path": "transform/scale"}));
    assert_eq!(scale["stopwatch"], format!("properties.prop.{}.stopwatch", uid(&h, a, "transform/scale")), "{scale}");
    let blur = uid(&h, a, "effects/#1/blurriness");
    let row = result(&mut h, "ui.inspector.reveal", json!({"clip": a, "prop": blur}));
    assert_eq!(row["page"], "effectControls", "{row}");
    assert_eq!(row["id"], format!("effectControls.row.{blur}"));
    assert!(h.state().auto.find(&format!("effectControls.prop.{blur}.value")).is_some());
}

#[test]
fn a_reveal_selects_the_clip_and_says_why_nothing_can_show() {
    let (mut h, a, b) = harness();
    // Not selected yet: the reveal selects the clip and opens its lane.
    let row = result(&mut h, "ui.keys.reveal", json!({"clip": a, "path": "transform/rotation"}));
    assert_eq!(h.state().session.state.selected_layers, vec![LayerId(a)]);
    assert_eq!(row["keys"].as_array().unwrap().len(), 1);
    let e = error(&mut h, "ui.keys.reveal", json!({"clip": b}));
    assert!(e.contains("no keyframes"), "{e}");
    let e = error(&mut h, "ui.keys.reveal", json!({"clip": a, "path": "transform/scale"}));
    assert!(e.contains("no keyframes"), "{e}");
    let e = error(&mut h, "ui.keys.reveal", json!({"clip": a, "path": "transform/nothing"}));
    assert!(e.contains("no property"), "{e}");
    assert!(error(&mut h, "ui.keys.reveal", json!({})).contains("need `clip`"));
    assert!(error(&mut h, "ui.inspector.reveal", json!({"clip": a})).contains("need `prop`"));
    assert!(error(&mut h, "ui.curves.show", json!({"tab": "speed"})).contains("unknown tab"));
}

#[test]
fn the_layer_timelines_ids_and_method_name_their_replacements() {
    let (mut h, a, _) = harness();
    let e = error(&mut h, "ui.timeline.locate", json!({"layer": a}));
    assert!(e.contains("ui.edit.locate"), "{e}");
    let e = error(&mut h, "ui.click", json!({"id": format!("timeline.layer.{a}.row")}));
    assert!(e.contains(&format!("timeline.layer.{a}.row")) && e.contains("edit.clip.<id>.video"), "{e}");
    let e = error(&mut h, "ui.drag", json!({"from": {"id": "timeline.key.7.0"}, "to": {"x": 10, "y": 10}}));
    assert!(e.contains("edit.keys.<id>.key"), "{e}");
    let e = error(&mut h, "ui.elements", json!({"prefix": "timeline.prop."}));
    assert!(e.contains("effectControls.prop.<uid>") && e.contains("ui.inspector.reveal"), "{e}");
    let e = error(&mut h, "ui.screenshot", json!({"id": "timeline.graph.key.1.0.0"}));
    assert!(e.contains("curves.graph"), "{e}");
    let e = error(&mut h, "ui.move", json!({"id": "edit.toolbar.view.layer"}));
    assert!(e.contains("every composition shows on tracks"), "{e}");
    // The ids that live on are unaffected.
    assert_eq!(send(&mut h, "ui.elements", json!({"prefix": "timeline."}))["ok"], true);
    assert_eq!(send(&mut h, "ui.elements", json!({"prefix": "edit.clip."}))["ok"], true);
    // Every replacement the table names is spelled as a live family.
    for (old, new) in control::REMOVED_IDS {
        assert!(old.starts_with("timeline.") || old.starts_with("edit.toolbar.view"), "{old}");
        assert!(!new.contains("timeline.layer") && !new.contains("timeline.prop"), "{old} → {new}");
    }
}

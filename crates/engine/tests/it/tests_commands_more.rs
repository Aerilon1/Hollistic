//! commands an agent drives touch only the key, comp or effect parameter it names.

use serde_json::json;

use effectcraft_engine::Session;
use effectcraft_project::Property;

fn prop(s: &Session, layer: u64, path: &str) -> Property {
    s.active_comp().unwrap().layer(effectcraft_project::LayerId(layer)).unwrap().props.prop(path).unwrap().clone()
}

// ---------------------------------------------------------------- item 1: key reach

/// A 30 fps comp with an Opacity layer keyed at 0 s (0) and 4 s (100).
fn keyed() -> (Session, u64) {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Keys", "duration": 10, "frameRate": 30})).unwrap();
    let layer = s.execute("layer.newSolid", json!({"name": "A", "color": "#ffffff"})).unwrap()["layer"].as_u64().unwrap();
    for (t, v) in [(0.0, 0), (4.0, 100)] {
        s.execute("prop.addKey", json!({"layer": layer, "path": "transform/opacity", "time": t, "value": v})).unwrap();
    }
    (s, layer)
}

fn ease(layer: u64, t: f64) -> serde_json::Value {
    json!({"layer": layer, "path": "transform/opacity", "time": t, "side": "in", "speed": 5, "influence": 50})
}

#[test]
fn keys_set_ease_between_two_keys_is_refused_and_changes_nothing() {
    let (mut s, layer) = keyed();
    let before = prop(&s, layer, "transform/opacity").keys.clone();
    let steps = s.history.undo.len();
    let err = s.execute("keys.setEase", ease(layer, 2.9)).unwrap_err().to_string();
    assert!(err.contains("no keyframe at 2.900 s") && err.contains("nearest: 4 s") && err.contains("prop.addKey"), "{err}");
    assert_eq!(prop(&s, layer, "transform/opacity").keys, before);
    assert_eq!(s.history.undo.len(), steps, "a refused edit leaves no undo step");
}

#[test]
fn keys_set_ease_at_a_key_within_a_quarter_frame_works() {
    for dt in [0.0, 0.25 / 30.0, -0.25 / 30.0] {
        let (mut s, layer) = keyed();
        s.execute("keys.setEase", ease(layer, 4.0 + dt)).unwrap_or_else(|e| panic!("{dt}: {e}"));
        let k = &prop(&s, layer, "transform/opacity").keys[1];
        assert!((k.in_ease[0].speed - 5.0).abs() < 1e-9 && (k.in_ease[0].influence - 0.5).abs() < 1e-9, "{dt}: {:?}", k.in_ease);
    }
}

#[test]
fn keys_select_between_two_keys_is_refused() {
    let (mut s, layer) = keyed();
    s.execute("keys.select", json!({"keys": [{"layer": layer, "path": "transform/opacity", "time": 0.0}]})).unwrap();
    let err = s.execute("keys.select", json!({"keys": [{"layer": layer, "path": "transform/opacity", "time": 2.5}]})).unwrap_err().to_string();
    assert!(err.contains("no keyframe at 2.500 s") && err.contains("prop.addKey"), "{err}");
    assert_eq!(s.state.selected_keys.len(), 1, "the selection is unchanged");
    assert_eq!(s.state.selected_keys[0].time.seconds(), 0.0);
}

#[test]
fn keys_select_at_a_key_within_a_quarter_frame_works() {
    for dt in [0.0, 0.25 / 30.0, -0.25 / 30.0] {
        let (mut s, layer) = keyed();
        s.execute("keys.select", json!({"keys": [{"layer": layer, "path": "transform/opacity", "time": 4.0 + dt}]})).unwrap_or_else(|e| panic!("{dt}: {e}"));
        assert_eq!(s.state.selected_keys.len(), 1);
        assert!((s.state.selected_keys[0].time.seconds() - 4.0).abs() < 1e-9);
    }
}

#[test]
fn keys_select_in_comp_time_names_comp_seconds() {
    let (mut s, layer) = keyed();
    s.execute("layer.timing", json!({"layer": layer, "start": 2.0})).unwrap();
    let err =
        s.execute("keys.select", json!({"keys": [{"layer": layer, "path": "transform/opacity", "time": 5.0}], "timeBase": "comp"})).unwrap_err().to_string();
    assert!(err.contains("no keyframe at 5.000 s") && err.contains("nearest: 6 s"), "{err}");
    s.execute("keys.select", json!({"keys": [{"layer": layer, "path": "transform/opacity", "time": 6.0}], "timeBase": "comp"})).unwrap();
}

/// On a 200% (or reversed) layer half a comp frame is a quarter of a layer frame:
/// the reach is scaled, and the refusal names comp seconds.
#[test]
fn keys_select_reach_is_half_a_comp_frame_on_stretched_and_reversed_layers() {
    for (start, stretch, key_comp) in [(0.0, 200.0, 8.0), (10.0, -200.0, 2.0)] {
        let (mut s, layer) = keyed();
        let cid = s.active_comp_id().unwrap();
        s.execute("layer.timing", json!({"layer": layer, "start": start})).unwrap();
        std::sync::Arc::make_mut(&mut s.project).comp_mut(cid).unwrap().layer_mut(effectcraft_engine::project::LayerId(layer)).unwrap().stretch = stretch;
        let pick =
            |s: &mut Session, t: f64| s.execute("keys.select", json!({"keys": [{"layer": layer, "path": "transform/opacity", "time": t}], "timeBase": "comp"}));
        pick(&mut s, key_comp + 0.4 / 30.0).unwrap_or_else(|e| panic!("{stretch}: {e}"));
        assert!((s.state.selected_keys[0].time.seconds() - 4.0).abs() < 1e-9, "{stretch}");
        let err = pick(&mut s, key_comp + 0.6 / 30.0).unwrap_err().to_string();
        assert!(err.contains(&format!("nearest: {key_comp} s")), "{stretch}: {err}");
    }
}

#[test]
fn keys_info_describes_no_key_for_a_time_between_keys() {
    let (mut s, layer) = keyed();
    let uid = prop(&s, layer, "transform/opacity").uid;
    let info = |s: &mut Session, t: f64| s.execute("keys.info", json!({"keys": [{"layer": layer, "prop": uid, "time": t}]})).unwrap();
    let between = info(&mut s, 2.5);
    let at = info(&mut s, 4.0 + 0.25 / 30.0);
    assert_eq!(between.as_array().map(Vec::len).or_else(|| between["keys"].as_array().map(Vec::len)), Some(0), "{between}");
    assert_eq!(at.as_array().map(Vec::len).or_else(|| at["keys"].as_array().map(Vec::len)), Some(1), "{at}");
}

// ---------------------------------------------------------------- item 2: a comp's own time

use effectcraft_project::{ItemId, LayerId};
use effectcraft_time::Tick;

fn t(s: f64) -> Tick {
    Tick::from_seconds_f64(s)
}

/// "Main" (10 s, 10 fps, time 3 s, not active) and "Active" (time 1 s, the active comp).
struct Two {
    s: Session,
    main: ItemId,
    active: ItemId,
    /// Source Text "I" from 0 s, "I8" from 2 s (hold keys).
    text: u64,
    /// A 20 × 20 solid whose Position goes from (10, 10) at 0 s to (90, 10) at 8 s.
    parent: u64,
    /// A 20 × 20 solid at (100, 50).
    child: u64,
}

fn two() -> Two {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Main", "width": 200, "height": 100, "duration": 10, "frameRate": 10})).unwrap();
    let main = s.active_comp_id().unwrap();
    let text = s.execute_checked("layer.newText", json!({"text": "I", "size": 40, "position": [100, 60]})).unwrap()["layer"].as_u64().unwrap();
    s.execute("prop.addKey", json!({"layer": text, "path": "text/sourceText", "time": 0.0})).unwrap();
    s.execute("time.set", json!({"time": 2.0})).unwrap();
    s.execute("layer.setText", json!({"layer": text, "text": "I8"})).unwrap();
    let solid = |s: &mut Session, name: &str, pos: [f64; 2]| {
        let id = s.execute("layer.newSolid", json!({"name": name, "color": "#ffffff", "width": 20, "height": 20})).unwrap()["layer"].as_u64().unwrap();
        s.execute("prop.set", json!({"layer": id, "path": "transform/position", "value": [pos[0], pos[1], 0]})).unwrap();
        id
    };
    let parent = solid(&mut s, "P", [10.0, 10.0]);
    for (time, x) in [(0.0, 10), (8.0, 90)] {
        s.execute("prop.addKey", json!({"layer": parent, "path": "transform/position", "time": time, "value": [x, 10, 0]})).unwrap();
    }
    let child = solid(&mut s, "C", [100.0, 50.0]);
    s.execute("comp.new", json!({"name": "Active", "width": 200, "height": 100, "duration": 10, "frameRate": 10})).unwrap();
    let active = s.active_comp_id().unwrap();
    s.execute("time.set", json!({"comp": main.0, "time": 3.0})).unwrap();
    s.execute("time.set", json!({"time": 1.0})).unwrap();
    assert_eq!((s.active_comp_id(), s.time_of(active), s.time_of(main)), (Some(active), t(1.0), t(3.0)));
    Two { s, main, active, text, parent, child }
}

fn layer_in(s: &Session, comp: ItemId, id: u64) -> effectcraft_project::Layer {
    s.project.comp(comp).unwrap().layer(LayerId(id)).unwrap().clone()
}

#[test]
fn time_step_with_comp_moves_that_comps_time_and_keeps_the_active_comp() {
    let Two { mut s, main, active, .. } = two();
    let r = s.execute("time.step", json!({"comp": main.0, "frames": 2})).unwrap();
    assert_eq!((s.time_of(main), s.time_of(active), s.active_comp_id()), (t(3.2), t(1.0), Some(active)));
    assert_eq!(r["frame"], 32, "the reply is about the comp that moved: {r}");
    s.execute("time.step", json!({"comp": "Main", "frames": -12})).unwrap();
    assert_eq!(s.time_of(main), t(2.0));
    assert!(s.execute("time.step", json!({"comp": 987654, "frames": 1})).is_err());
    // Without `comp`: the active comp, as before.
    s.execute("time.step", json!({"frames": 1})).unwrap();
    assert_eq!((s.time_of(active), s.time_of(main)), (t(1.1), t(2.0)));
}

#[test]
fn time_go_with_comp_moves_that_comps_time_and_keeps_the_active_comp() {
    let Two { mut s, main, active, .. } = two();
    s.execute("time.go", json!({"comp": main.0, "to": "start"})).unwrap();
    assert_eq!((s.time_of(main), s.time_of(active), s.active_comp_id()), (t(0.0), t(1.0), Some(active)));
    // Main's keys (Source Text at 2 s): Active has none, so this is Main's own.
    let r = s.execute("time.go", json!({"comp": main.0, "to": "nextKey"})).unwrap();
    assert_eq!((s.time_of(main), r["time"].as_f64()), (t(2.0), Some(2.0)), "{r}");
    s.execute("time.go", json!({"comp": main.0, "to": "end"})).unwrap();
    assert_eq!(s.time_of(main), t(9.9));
    assert_eq!(s.time_of(active), t(1.0));
    s.execute("time.go", json!({"to": "start"})).unwrap();
    assert_eq!((s.time_of(active), s.time_of(main)), (t(0.0), t(9.9)));
}

#[test]
fn layer_set_text_keys_at_the_comps_own_time() {
    let Two { mut s, main, text, .. } = two();
    s.execute("layer.setText", json!({"comp": main.0, "layer": text, "text": "Z"})).unwrap();
    let times: Vec<f64> = layer_in(&s, main, text).props.prop("text/sourceText").unwrap().keys.iter().map(|k| k.time.seconds()).collect();
    assert_eq!(times, [0.0, 2.0, 3.0]);
}

#[test]
fn re_parenting_keeps_the_child_in_place_at_the_comps_own_time() {
    let Two { mut s, main, parent, child, .. } = two();
    s.execute("layer.setParent", json!({"comp": main.0, "layers": [child], "parent": parent})).unwrap();
    let l = layer_in(&s, main, child);
    let pos = l.props.prop("transform/position").unwrap().value.as_vec3();
    // The parent is at x = 40 at Main's 3 s (anchor 10): 100 − 40 + 10 = 70 (Active's 1 s: 90).
    assert!((pos[0] - 70.0).abs() < 1e-6 && (pos[1] - 50.0).abs() < 1e-6, "{pos:?}");
}

// ---------------------------------------------------------------- item 3: effect match paths

const BLUR: &str = "effects/ec.blur.gaussian/blurriness";
const TONER: &str = "effects/ec.color.cctoner/midtones";

/// Two solids, each with Gaussian Blur then CC Toner; A's Blurriness is keyed at 0 s (5) and
/// 1 s (25), A's Midtones at 0 s and 1 s.
fn effect_pair() -> (Session, u64, u64) {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Fx", "width": 64, "height": 64, "duration": 4, "frameRate": 30})).unwrap();
    let mut ids = vec![];
    for name in ["A", "B"] {
        let l = s.execute("layer.newSolid", json!({"name": name, "color": "#808080", "width": 64, "height": 64})).unwrap()["layer"].as_u64().unwrap();
        for fx in ["ec.blur.gaussian", "ec.color.cctoner"] {
            s.execute("effect.apply", json!({"layers": [l], "effect": fx})).unwrap();
        }
        ids.push(l);
    }
    let (a, b) = (ids[0], ids[1]);
    for (t, v) in [(0.0, 5.0), (1.0, 25.0)] {
        s.execute("prop.addKey", json!({"layer": a, "path": "effects/#1/blurriness", "time": t, "value": v})).unwrap();
        s.execute("prop.addKey", json!({"layer": a, "path": "effects/#2/midtones", "time": t, "value": [t, 0.5, 0.5, 1.0]})).unwrap();
    }
    (s, a, b)
}

/// Select `paths`' keys on `from`, copy them, then make `to` the only selected layer.
fn copy_keys(s: &mut Session, from: u64, paths: &[&str], to: u64) {
    let keys: Vec<_> = paths.iter().flat_map(|p| [0.0, 1.0].map(|t| json!({"layer": from, "path": p, "time": t}))).collect();
    s.execute("keys.select", json!({"keys": keys})).unwrap();
    s.execute("keys.copy", json!({})).unwrap();
    s.execute("layer.select", json!({"layers": [to]})).unwrap();
    s.state.selected_props.clear();
    s.execute("time.set", json!({"time": 0.0})).unwrap();
}

#[test]
fn commands_take_the_match_path_replies_report_for_an_effect_parameter() {
    let (mut s, a, _) = effect_pair();
    // prop_ref (prop.set and every `{layer, path}` command) and keys.select.
    s.execute("prop.set", json!({"layer": a, "path": BLUR, "time": 2.0, "value": 40})).unwrap();
    assert_eq!(prop(&s, a, "effects/#1/blurriness").keys.len(), 3);
    s.execute("keys.select", json!({"keys": [{"layer": a, "path": BLUR, "time": 1.0}]})).unwrap();
    assert_eq!(s.state.selected_keys.len(), 1);
    // A path to an effect that is not on the layer still fails.
    assert!(s.execute("prop.set", json!({"layer": a, "path": "effects/ec.blur.box/blurRadius", "value": 1})).is_err());
}

#[test]
fn keys_paste_finds_one_copied_effect_parameter_by_its_match_path() {
    let (mut s, a, b) = effect_pair();
    copy_keys(&mut s, a, &["effects/#1/blurriness"], b);
    s.execute("keys.paste", json!({})).unwrap();
    let keys = &prop(&s, b, "effects/#1/blurriness").keys;
    assert_eq!(keys.iter().map(|k| k.value.as_f64()).collect::<Vec<_>>(), [5.0, 25.0]);
}

#[test]
fn keys_paste_finds_several_copied_effect_parameters_by_their_match_paths() {
    let (mut s, a, b) = effect_pair();
    copy_keys(&mut s, a, &["effects/#1/blurriness", "effects/#2/midtones"], b);
    s.execute("keys.paste", json!({})).unwrap();
    assert_eq!(prop(&s, b, "effects/#1/blurriness").keys.len(), 2);
    assert_eq!(prop(&s, b, "effects/#2/midtones").keys.len(), 2);
}

#[test]
fn keys_paste_with_an_effect_match_path_targets_that_parameter() {
    let (mut s, a, b) = effect_pair();
    copy_keys(&mut s, a, &["effects/#1/blurriness"], b);
    s.execute("keys.paste", json!({"layers": [b], "path": BLUR})).unwrap();
    assert_eq!(prop(&s, b, "effects/#1/blurriness").keys.len(), 2);
}

#[test]
fn paste_properties_values_of_an_effect_parameter() {
    let (mut s, a, b) = effect_pair();
    s.execute("prop.set", json!({"layer": b, "path": "effects/#2/midtones", "value": [0.2, 0.3, 0.4, 1.0]})).unwrap();
    s.execute("prop.select", json!({"layer": b, "path": "effects/#2/midtones"})).unwrap();
    s.execute("edit.copy", json!({})).unwrap();
    s.execute("layer.select", json!({"layers": [a]})).unwrap();
    // A's Midtones is keyed: pasting the value sets it at the CTI (1 s here).
    s.execute("time.set", json!({"time": 1.0})).unwrap();
    s.execute("edit.paste", json!({})).unwrap();
    let c = prop(&s, a, "effects/#2/midtones").keys[1].value.components();
    assert!((c[0] - 0.2).abs() < 1e-9 && (c[2] - 0.4).abs() < 1e-9, "{c:?}");
}

#[test]
fn copied_expressions_and_property_links_of_an_effect_parameter_paste() {
    let (mut s, a, b) = effect_pair();
    s.execute("prop.setExpression", json!({"layer": a, "path": "effects/#1/blurriness", "expression": "time * 3"})).unwrap();
    s.execute("prop.select", json!({"layer": a, "path": "effects/#1/blurriness"})).unwrap();
    s.execute("edit.copyExpressionOnly", json!({})).unwrap();
    s.execute("layer.select", json!({"layers": [b]})).unwrap();
    s.execute("edit.paste", json!({})).unwrap();
    assert_eq!(prop(&s, b, "effects/#1/blurriness").expr.as_ref().map(|e| e.text.as_str()), Some("time * 3"));
    // Copy With Property Links: the link names the effect by its name.
    let (mut s, a, b) = effect_pair();
    s.execute("prop.select", json!({"layer": a, "path": "effects/#2/midtones"})).unwrap();
    s.execute("edit.copyWithPropertyLinks", json!({})).unwrap();
    s.execute("layer.select", json!({"layers": [b]})).unwrap();
    s.execute("edit.paste", json!({})).unwrap();
    let e = prop(&s, b, "effects/#2/midtones").expr.clone().map(|e| e.text).unwrap_or_default();
    // Upstream names a new instance by its display name (`display_names`).
    assert!(e.contains(".effect(\"Multi-Tone Tint\")(\"Midtones\")"), "{e}");
}

#[test]
fn essential_graphics_controls_of_an_effect_parameter_resolve_by_uid() {
    let (mut s, _, b) = effect_pair();
    let fx = s.active_comp_id().unwrap();
    s.execute("prop.set", json!({"layer": b, "path": "effects/#2/midtones", "value": [0.1, 0.2, 0.3, 1.0]})).unwrap();
    let r = s.execute("essential.addProperty", json!({"layer": b, "path": TONER, "name": "Tone"})).unwrap();
    let control = r["controls"][0].clone();
    let list = s.execute("essential.list", json!({})).unwrap();
    assert_eq!(list["controls"][0]["name"], "Tone", "{list}");
    // Nested: the instance shows B's Midtones and an override reaches it.
    s.execute("comp.new", json!({"name": "Main", "width": 64, "height": 64, "duration": 4, "frameRate": 30})).unwrap();
    let inst = s.execute("layer.addItem", json!({"item": fx.0})).unwrap()["layer"].as_u64().unwrap();
    let value = |s: &mut Session| s.execute("essential.instance", json!({"layer": inst})).unwrap()["controls"][0]["value"].clone();
    assert_eq!(value(&mut s), json!([0.1, 0.2, 0.3, 1.0]));
    s.execute("essential.set", json!({"layer": inst, "control": control, "value": [0.6, 0.5, 0.4, 1.0]})).unwrap();
    assert_eq!(value(&mut s), json!([0.6, 0.5, 0.4, 1.0]));
}

#[test]
fn a_new_shape_items_reported_path_resolves() {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Sh", "width": 64, "height": 64, "duration": 2, "frameRate": 30})).unwrap();
    let l = s.execute("layer.newShape", json!({})).unwrap()["layer"].as_u64().unwrap();
    s.execute("layer.addShapeItem", json!({"layer": l, "kind": "trim"})).unwrap();
    let r = s.execute("layer.addShapeItem", json!({"layer": l, "kind": "trim"})).unwrap();
    let path = format!("{}/end", r["path"].as_str().unwrap());
    s.execute("prop.set", json!({"layer": l, "path": path, "value": 40})).unwrap();
    assert_eq!(prop(&s, l, &path).value.as_f64(), 40.0);
}

#[test]
fn a_selected_offset_keeps_other_layers_colour_components_in_range() {
    let (mut s, a, b) = effect_pair();
    s.execute("prop.set", json!({"layer": a, "path": "effects/#2/midtones", "time": 0.0, "value": [0.5, 0.5, 0.5, 1.0]})).unwrap();
    s.execute("prop.set", json!({"layer": b, "path": "effects/#2/midtones", "value": [0.1, 0.95, 0.5, 1.0]})).unwrap();
    s.execute("time.set", json!({"time": 0.0})).unwrap();
    s.execute("layer.select", json!({"layers": [a, b]})).unwrap();
    // A scrub of A's Midtones by (-0.15, +0.15, 0, 0).
    s.execute("prop.set", json!({"layer": a, "path": TONER, "value": [0.35, 0.65, 0.5, 1.0], "selected": true, "offset": true})).unwrap();
    let c = prop(&s, b, "effects/#2/midtones").value.components();
    assert!(c[0].abs() < 1e-9 && (c[1] - 1.0).abs() < 1e-9 && (c[2] - 0.5).abs() < 1e-9, "{c:?}");
}

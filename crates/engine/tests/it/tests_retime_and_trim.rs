//! Retiming, trimming and replacing footage.
use effectcraft_engine::Session;
use effectcraft_project::{LayerId, Property};
use serde_json::{Value, json};

fn setup() -> (Session, u64) {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "T", "width": 400, "height": 300, "frameRate": 30, "duration": 4})).unwrap();
    let r = s.execute("layer.newSolid", json!({"color": "#ffffff", "width": 100, "height": 100})).unwrap();
    (s, r["layer"].as_u64().unwrap())
}

fn prop(s: &Session, layer: u64, path: &str) -> Property {
    s.active_comp().unwrap().layer(LayerId(layer)).unwrap().props.prop(path).unwrap().clone()
}

fn key_times(s: &Session, layer: u64, path: &str) -> Vec<f64> {
    prop(s, layer, path).keys.iter().map(|k| k.time.seconds()).collect()
}

fn select(s: &mut Session, layer: u64, path: &str, times: &[f64]) {
    let keys: Vec<Value> = times.iter().map(|t| json!({"layer": layer, "path": path, "time": t})).collect();
    s.execute("keys.select", json!({"keys": keys})).unwrap();
}

/// A value-only Graph Editor drag must not touch key times. Keys of a layer that starts
/// before the comp sit at negative comp time; re-mapping them clamped both onto 0, where they
/// merged into one key.
#[test]
fn a_value_only_key_drag_keeps_keys_before_comp_start() {
    let (mut s, l) = setup();
    s.execute("layer.timing", json!({"layers": [l], "start": -1.0})).unwrap();
    for (t, v) in [(0.0, 0.0), (0.5, 50.0), (2.0, 100.0)] {
        s.execute("prop.addKey", json!({"layer": l, "path": "transform/opacity", "time": t, "value": v})).unwrap();
    }
    select(&mut s, l, "transform/opacity", &[0.0, 0.5]);
    s.execute("keys.transform", json!({"valueOffset": -10.0})).unwrap();
    assert_eq!(key_times(&s, l, "transform/opacity"), vec![0.0, 0.5, 2.0]);
    let vals: Vec<f64> = prop(&s, l, "transform/opacity").keys.iter().map(|k| k.value.components()[0]).collect();
    assert_eq!(vals, vec![-10.0, 40.0, 100.0]);
}

/// Reduce Project removes queued renders of the comps it removes, like Delete does.
#[test]
fn reduce_project_drops_render_items_of_removed_comps() {
    let mut s = Session::default();
    let a = s.execute("comp.new", json!({"name": "Keep", "width": 64, "height": 64, "frameRate": 30, "duration": 1})).unwrap()["comp"].as_u64().unwrap();
    let b = s.execute("comp.new", json!({"name": "Drop", "width": 64, "height": 64, "frameRate": 30, "duration": 1})).unwrap()["comp"].as_u64().unwrap();
    s.execute("renderQueue.add", json!({"comp": a, "format": "png", "output": "keep.png"})).unwrap();
    s.execute("renderQueue.add", json!({"comp": b, "format": "png", "output": "drop.png"})).unwrap();
    s.execute("project.select", json!({"items": [a]})).unwrap();
    s.execute("file.reduceProject", json!({})).unwrap();
    assert!(s.project.comp(effectcraft_project::ItemId(b)).is_none());
    let comps: Vec<u64> = s.project.render_queue.iter().map(|r| r.comp.0).collect();
    assert_eq!(comps, vec![a], "the removed comp's render item went with it");
}

/// Trim Comp to Work Area moves comp markers with the picture (and drops the ones cut
/// off), and a layer that ended before the work area keeps its in point at or before its out.
#[test]
fn trim_comp_to_work_area_moves_markers_and_keeps_layers_ordered() {
    let (mut s, l) = setup();
    s.execute("layer.timing", json!({"layers": [l], "in": 0.0, "out": 0.5})).unwrap();
    s.execute("comp.addMarker", json!({"time": 0.5})).unwrap();
    s.execute("comp.addMarker", json!({"time": 2.0})).unwrap();
    s.execute("comp.workArea", json!({"start": 1.0, "end": 3.0})).unwrap();
    s.execute("comp.trimToWorkArea", json!({})).unwrap();
    let c = s.active_comp().unwrap();
    let marks: Vec<f64> = c.markers.iter().map(|m| m.time.seconds()).collect();
    assert_eq!(marks, vec![1.0], "the 2 s marker is now at 1 s; the 0.5 s one is gone");
    let layer = c.layer(LayerId(l)).unwrap();
    assert!(layer.in_point <= layer.out_point, "in {:?} out {:?}", layer.in_point, layer.out_point);
}

/// Apply (paste) Interpretation re-times layers that ran to the footage's end, as Interpret
/// Footage does: a looped interpretation makes them run to the new end.
#[test]
fn apply_interpretation_retimes_layers_that_ran_to_the_end() {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "T", "width": 64, "height": 64, "frameRate": 30, "duration": 10})).unwrap();
    let a = s.execute("file.importPlaceholder", json!({"name": "A", "duration": 2})).unwrap();
    let b = s.execute("file.importPlaceholder", json!({"name": "B", "duration": 2})).unwrap();
    let id = |v: &Value| v["item"].as_u64().or_else(|| v.as_u64()).unwrap();
    let (a, b) = (id(&a), id(&b));
    let l = s.execute("layer.addItem", json!({"item": b})).unwrap()["layer"].as_u64().unwrap();
    let out_before = s.active_comp().unwrap().layer(LayerId(l)).unwrap().out_point.seconds();
    assert!((out_before - 2.0).abs() < 1e-6);
    s.execute("file.interpretFootage", json!({"item": a, "loop": 2})).unwrap();
    s.execute("file.rememberInterpretation", json!({"item": a})).unwrap();
    s.execute("file.applyInterpretation", json!({"item": b})).unwrap();
    let out = s.active_comp().unwrap().layer(LayerId(l)).unwrap().out_point.seconds();
    assert!((out - 4.0).abs() < 1e-6, "the layer runs to the looped end: {out}");
}

/// Replace Footage, Replace with Solid and Replace with Placeholder refuse a comp passed as
/// `item` (it would lose its layers); Composition Settings refuses an empty name.
#[test]
fn replace_commands_refuse_a_comp_and_comps_need_a_name() {
    let mut s = Session::default();
    let c = s.execute("comp.new", json!({"name": "Main", "width": 64, "height": 64, "frameRate": 30, "duration": 1})).unwrap()["comp"].as_u64().unwrap();
    s.execute("layer.newSolid", json!({"color": "#ff0000"})).unwrap();
    assert!(s.execute("file.replaceWithSolid", json!({"item": c, "color": "#00ff00"})).is_err());
    assert!(s.execute("file.replaceWithPlaceholder", json!({"item": c})).is_err());
    assert!(s.execute("file.replaceFootage", json!({"item": c, "path": "x.mov"})).is_err());
    assert_eq!(s.active_comp().map(|c| c.layers.len()), Some(1), "the comp keeps its layer");
    assert!(s.execute("comp.settings", json!({"name": "   "})).is_err());
    assert_eq!(s.project.item(effectcraft_project::ItemId(c)).unwrap().name, "Main");
}

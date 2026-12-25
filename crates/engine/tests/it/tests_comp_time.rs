//! Commands given another composition act at that composition's time (not the
//! active comp's), and `time.set {comp}` sets one comp's time without changing the active comp.

use std::sync::Arc;

use effectcraft_keyframe::Value as KV;
use effectcraft_project::{Comp, ItemId, ItemKind, LayerId};
use effectcraft_time::{FrameRate, Tick};
use serde_json::{Value, json};

use effectcraft_engine::Session;

fn t(s: f64) -> Tick {
    Tick::from_seconds_f64(s)
}

/// What the scene holds.
struct Two {
    s: Session,
    /// "Main" (10 s, 10 fps): current time 3 s, not the active comp.
    b: ItemId,
    /// "Active" (10 s, 10 fps): current time 1 s, the active comp.
    a: ItemId,
    /// A 10 s precomp layer and a solid in Main; position, anchor and opacity are keyed at 0 and 8 s.
    inner: u64,
    solid: u64,
}

fn animate(s: &mut Session, layer: u64, path: &str, keys: [(f64, Value); 2]) {
    for (time, v) in keys {
        s.execute("prop.addKey", json!({"layer": layer, "path": path, "time": time, "value": v})).unwrap();
    }
}

/// Main (with the layers) is built while it is active; then "Active" takes over.
fn two_with(mut s: Session) -> Two {
    s.execute("comp.new", json!({"name": "Main", "width": 64, "height": 48, "duration": 10, "frameRate": 10})).unwrap();
    let b = s.active_comp_id().unwrap();
    let inner_comp = Comp::new(32, 32, FrameRate::new(10, 1), t(10.0));
    let iid = Arc::make_mut(&mut s.project).add_item("Inner", effectcraft_color::Label::Red, None, ItemKind::Comp(inner_comp.into()));
    let inner = s.execute("layer.addItem", json!({"item": iid.0})).unwrap()["layer"].as_u64().unwrap();
    let solid = s.execute("layer.newSolid", json!({"name": "S", "color": "#ffffff", "width": 20, "height": 20})).unwrap()["layer"].as_u64().unwrap();
    animate(&mut s, solid, "transform/position", [(0.0, json!([10, 10, 0])), (8.0, json!([50, 10, 0]))]);
    animate(&mut s, solid, "transform/anchor", [(0.0, json!([0, 0, 0])), (8.0, json!([4, 4, 0]))]);
    animate(&mut s, solid, "transform/opacity", [(0.0, json!(100)), (8.0, json!(50))]);
    animate(&mut s, solid, "transform/scale", [(0.0, json!([100, 100, 100])), (8.0, json!([80, 80, 80]))]);
    s.execute("comp.new", json!({"name": "Active", "width": 64, "height": 48, "duration": 10, "frameRate": 10})).unwrap();
    let a = s.active_comp_id().unwrap();
    assert_ne!(a, b);
    s.execute("time.set", json!({"comp": b.0, "time": 3.0})).unwrap();
    s.execute("time.set", json!({"time": 1.0})).unwrap();
    assert_eq!((s.active_comp_id(), s.time_of(a), s.time_of(b)), (Some(a), t(1.0), t(3.0)));
    Two { s, b, a, inner, solid }
}

fn two() -> Two {
    two_with(Session::default())
}

fn layer_in(s: &Session, comp: ItemId, id: u64) -> effectcraft_project::Layer {
    s.project.comp(comp).unwrap().layer(LayerId(id)).unwrap().clone()
}

fn key_times(s: &Session, comp: ItemId, layer: u64, path: &str) -> Vec<f64> {
    layer_in(s, comp, layer).props.prop(path).unwrap().keys.iter().map(|k| k.time.seconds()).collect()
}

#[test]
fn time_set_with_comp_moves_that_comps_time_and_keeps_the_active_comp() {
    let Two { mut s, b, a, .. } = two();
    let r = s.execute("time.set", json!({"comp": b.0, "time": 5.0})).unwrap();
    assert_eq!((s.time_of(b), s.time_of(a), s.active_comp_id()), (t(5.0), t(1.0), Some(a)));
    assert_eq!(r["time"], 5.0, "the reply is about the comp that moved: {r}");
    assert_eq!(r["frame"], 50);
    // By name, by frame and by timecode; past the end it stops at the last frame.
    s.execute("time.set", json!({"comp": "Main", "frame": 20})).unwrap();
    assert_eq!(s.time_of(b), t(2.0));
    s.execute("time.set", json!({"comp": b.0, "timecode": "0:00:04:00"})).unwrap();
    assert_eq!(s.time_of(b), t(4.0));
    s.execute("time.set", json!({"comp": b.0, "time": 99.0})).unwrap();
    assert_eq!(s.time_of(b), t(9.9));
    assert!(s.execute("time.set", json!({"comp": 987654, "time": 1.0})).is_err());
    // Without `comp`: the active comp, as before.
    let r = s.execute("time.set", json!({"time": 2.0})).unwrap();
    assert_eq!((s.time_of(a), s.time_of(b), r["time"].as_f64()), (t(2.0), t(9.9), Some(2.0)));
}

#[test]
fn split_and_trim_use_the_comps_own_time() {
    let Two { mut s, b, a, inner, solid } = two();
    let new = s.execute("edit.splitLayer", json!({"comp": b.0, "layers": [inner]})).unwrap();
    assert_eq!(new.as_array().unwrap().len(), 1, "{new}");
    assert_eq!(layer_in(&s, b, inner).out_point, t(3.0), "split at Main's 3 s, not Active's 1 s");
    s.execute("layer.timing", json!({"comp": b.0, "layers": [solid], "op": "trimOutToTime"})).unwrap();
    // upstream's trim keeps the playhead's frame (ce6b5fa99): one 10 fps frame on.
    assert_eq!(layer_in(&s, b, solid).out_point, t(3.1));
    assert_eq!(s.time_of(a), t(1.0));
    let Two { mut s, b, solid, .. } = two();
    s.execute("layer.timing", json!({"comp": b.0, "layers": [solid], "op": "trimInToTime"})).unwrap();
    assert_eq!(layer_in(&s, b, solid).in_point, t(3.0));
}

#[test]
fn freeze_and_time_stretch_use_the_comps_own_time() {
    let Two { mut s, b, inner, .. } = two();
    s.execute("layer.freezeFrame", json!({"comp": b.0, "layers": [inner]})).unwrap();
    let l = layer_in(&s, b, inner);
    let pr = l.props.get("timeRemap").expect("Time Remap hold");
    assert!(!pr.keys.is_empty());
    for k in &pr.keys {
        assert_eq!(k.value, KV::Scalar(3.0), "frozen on Main's 3 s");
    }
    // Stretch so the Out point lands on the current time (3 s of Main).
    let Two { mut s, b, inner, .. } = two();
    s.execute("layer.timeStretch", json!({"comp": b.0, "layers": [inner], "to": "out"})).unwrap();
    let l = layer_in(&s, b, inner);
    assert_eq!(l.out_point, t(3.0));
    assert!((l.stretch - 30.0).abs() < 1e-6, "{}", l.stretch);
}

#[test]
fn transform_commands_key_at_the_comps_own_time() {
    let Two { mut s, b, solid, .. } = two();
    let at3 = |s: &Session, path: &str| {
        let k = key_times(s, b, solid, path);
        assert!(k.contains(&3.0) && !k.contains(&1.0), "{path}: {k:?}");
    };
    s.execute("layer.nudge", json!({"comp": b.0, "layers": [solid], "x": 5.0})).unwrap();
    at3(&s, "transform/position");
    s.execute("layer.setTransform", json!({"comp": b.0, "layers": [solid], "prop": "opacity", "value": 20})).unwrap();
    at3(&s, "transform/opacity");
    s.execute("layer.centerAnchor", json!({"comp": b.0, "layers": [solid]})).unwrap();
    at3(&s, "transform/anchor");
    s.execute("layer.transform", json!({"comp": b.0, "layers": [solid], "op": "flipH"})).unwrap();
    at3(&s, "transform/scale");
}

#[test]
fn poster_frame_and_work_area_use_the_comps_own_time() {
    let Two { mut s, b, a, .. } = two();
    s.execute("comp.setPosterTime", json!({"comp": b.0})).unwrap();
    assert_eq!(s.project.comp(b).unwrap().poster_time, t(3.0));
    assert_ne!(s.project.comp(a).unwrap().poster_time, t(3.0));
    s.execute("comp.workArea", json!({"comp": b.0, "set": "begin"})).unwrap();
    assert_eq!(s.project.comp(b).unwrap().work_area.0, t(3.0));
    s.execute("comp.workArea", json!({"comp": b.0, "set": "end"})).unwrap();
    assert_eq!(s.project.comp(b).unwrap().work_area.1, t(3.1));
    assert_eq!(s.project.comp(a).unwrap().work_area, (Tick::ZERO, t(10.0)), "Active is untouched");
}

#[test]
fn mask_settings_key_at_the_comps_own_time() {
    let Two { mut s, b, solid, .. } = two();
    s.execute("layer.addMask", json!({"comp": b.0, "layer": solid, "shape": "rect"})).unwrap();
    for (time, v) in [(0.0, 100), (8.0, 50)] {
        s.execute("prop.addKey", json!({"comp": b.0, "layer": solid, "path": "masks/#1/opacity", "time": time, "value": v})).unwrap();
    }
    s.execute("layer.mask.set", json!({"comp": b.0, "layer": solid, "field": "opacity", "value": 40})).unwrap();
    assert_eq!(key_times(&s, b, solid, "masks/#1/opacity"), vec![0.0, 3.0, 8.0]);
}

/// The shared `time` fallback (`time_p`: markers, Lip Flap, 3D, effect probes…)
/// and the other commands that named a comp but read the active one's time act at Main's 3 s.
#[test]
fn time_p_and_layer_tree_use_the_named_comps_time() {
    let Two { mut s, b, a, solid, .. } = two();
    assert_eq!(s.execute("comp.addMarker", json!({"comp": b.0})).unwrap()["time"].as_f64(), Some(3.0));
    assert_eq!(s.execute("layer.addMarker", json!({"comp": b.0})).unwrap()["time"].as_f64(), Some(3.0));
    assert!(s.project.comp(a).unwrap().markers.is_empty(), "nothing lands in the active comp");
    let tree = s.execute("layer.tree", json!({"comp": b.0, "layer": solid})).unwrap();
    assert_eq!(tree["time"].as_f64(), Some(3.0));
    // No `comp`: still the active comp's time.
    assert_eq!(s.execute("comp.addMarker", json!({})).unwrap()["time"].as_f64(), Some(1.0));
}

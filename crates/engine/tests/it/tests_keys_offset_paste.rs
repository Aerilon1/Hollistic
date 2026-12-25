//! `prop.set` `offsetSelected` (opt-in) and keys pasted back onto their
//! own layers.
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

fn animate(s: &mut Session, layer: u64, path: &str, keys: &[(f64, Value)]) {
    for (t, v) in keys {
        s.execute("prop.addKey", json!({"layer": layer, "path": path, "time": t, "value": v})).unwrap();
    }
}

fn values(s: &Session, l: u64) -> Vec<Vec<f64>> {
    prop(s, l, "transform/position").keys.iter().map(|k| k.value.components()).collect()
}

/// Position keys at 0, 1, 2 and 3 s; the first three selected, the playhead on the second.
fn selected_path() -> (Session, u64) {
    let (mut s, l) = setup();
    animate(&mut s, l, "transform/position", &[(0.0, json!([0, 0])), (1.0, json!([100, 50])), (2.0, json!([200, 0])), (3.0, json!([300, 0]))]);
    animate(&mut s, l, "transform/rotation", &[(0.0, json!(0)), (1.0, json!(90))]);
    let sel: Vec<Value> = [0.0, 1.0, 2.0].iter().map(|t| json!({"layer": l, "path": "transform/position", "time": t})).collect();
    s.execute("keys.select", json!({"keys": sel})).unwrap();
    s.execute("time.set", json!({"time": 1.0})).unwrap();
    (s, l)
}

/// An agent / script `prop.set` (no `offsetSelected`) changes the one key, as before.
#[test]
fn a_plain_prop_set_on_a_selected_key_moves_no_other_key() {
    let (mut s, l) = selected_path();
    let before = values(&s, l);
    s.execute("prop.set", json!({"layer": l, "path": "transform/position", "value": [110, 40]})).unwrap();
    let after = values(&s, l);
    assert_eq!(after[1][..2], [110.0, 40.0]);
    for i in [0, 2, 3] {
        assert_eq!(after[i], before[i]);
    }
    let off = s.execute("prop.set", json!({"layer": l, "path": "transform/position", "value": [120, 40], "offsetSelected": false})).unwrap();
    assert!(off.is_array());
    assert_eq!(values(&s, l)[0], before[0]);
}

/// With `offsetSelected`, the other selected keys of the property move by the same change, in
/// one undo step; unselected keys and other properties stay.
#[test]
fn offset_selected_moves_only_the_selected_keys_in_one_undo_step() {
    let (mut s, l) = selected_path();
    let before = values(&s, l);
    let steps = s.history.undo.len();
    s.execute("prop.set", json!({"layer": l, "path": "transform/position", "value": [110, 40], "offsetSelected": true})).unwrap();
    assert_eq!(s.history.undo.len(), steps + 1);
    let v = values(&s, l);
    assert_eq!(v[0][..2], [10.0, -10.0]);
    assert_eq!(v[1][..2], [110.0, 40.0]);
    assert_eq!(v[2][..2], [210.0, -10.0]);
    assert_eq!(v[3], before[3]);
    assert_eq!(prop(&s, l, "transform/rotation").keys[1].value.components(), [90.0]);
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(values(&s, l), before);
    // Between keys: a new key, the others stay.
    s.execute("time.set", json!({"time": 0.5})).unwrap();
    s.execute("prop.set", json!({"layer": l, "path": "transform/position", "value": [5, 5], "offsetSelected": true})).unwrap();
    let v = values(&s, l);
    assert_eq!(v.len(), 5);
    assert_eq!(v[1][..2], [5.0, 5.0]);
    assert_eq!(&v[0], &before[0]);
    assert_eq!(&v[2], &before[1]);
}

/// Keys of several properties and layers, copied and pasted later: each property gets its keys
/// back, the sliders' too.
#[test]
fn keys_of_several_layers_paste_back_onto_their_own_layers() {
    let (mut s, _) = setup();
    let ctl = s.execute("layer.newNull", json!({"name": "Controls"})).unwrap()["layer"].as_u64().unwrap();
    for _ in 0..2 {
        s.execute("effect.apply", json!({"layers": [ctl], "effect": "ec.control.slider"})).unwrap();
    }
    let cam = s.execute("layer.newCamera", json!({})).unwrap()["layer"].as_u64().unwrap();
    animate(&mut s, ctl, "effects/#1/slider", &[(0.0, json!(10)), (1.0, json!(20))]);
    animate(&mut s, ctl, "effects/#2/slider", &[(0.0, json!(30)), (1.0, json!(40))]);
    animate(&mut s, cam, "transform/position", &[(0.0, json!([0, 0, -500])), (1.0, json!([50, 0, -500]))]);
    let keys = |layer: u64, path: &str| [0.0, 1.0].map(|t| json!({"layer": layer, "path": path, "time": t}));
    // The camera's Position keys clicked first, then the null's slider: each layer gets its own
    // keys back (paired in the copied order, the camera's Position went to the null).
    s.execute("keys.select", json!({"keys": keys(cam, "transform/position"), "selectProperties": true})).unwrap();
    s.execute("keys.select", json!({"keys": keys(ctl, "effects/#1/slider"), "selectProperties": true, "add": true})).unwrap();
    s.execute("keys.copy", json!({})).unwrap();
    s.execute("keys.paste", json!({"time": 2})).unwrap();
    assert_eq!(prop(&s, ctl, "effects/#1/slider").keys.len(), 4);
    assert_eq!(prop(&s, cam, "transform/position").keys.len(), 4);
    assert!(prop(&s, ctl, "transform/position").keys.is_empty());
    assert_eq!(prop(&s, ctl, "effects/#2/slider").keys.len(), 2);
}

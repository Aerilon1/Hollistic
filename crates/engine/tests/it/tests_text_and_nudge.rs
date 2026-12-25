//! Small fixes (an empty Type-tool layer removes itself; sub-frame clip
//! moves; a still's head).

use std::sync::Arc;

use effectcraft_engine::Session;
use effectcraft_engine::config::MemoryConfig;
use serde_json::json;

fn type_tool_session(with_store: bool) -> (Session, u64) {
    let mut s = Session::default();
    if with_store {
        s.config = Some(Arc::new(MemoryConfig::default()));
    }
    s.execute("comp.new", json!({"name": "C", "width": 640, "height": 360, "duration": 4})).unwrap();
    let t = s.execute("layer.newText", json!({"text": "", "position": [100, 200], "edit": true})).unwrap()["layer"].as_u64().unwrap();
    (s, t)
}

fn layers(s: &Session) -> usize {
    s.active_comp().unwrap().layers.len()
}

#[test]
fn an_empty_type_tool_layer_is_removed_when_its_edit_ends_and_undo_brings_it_back() {
    let (mut s, _) = type_tool_session(true);
    assert_eq!(layers(&s), 1);
    s.execute("text.endEdit", json!({})).unwrap();
    assert_eq!(layers(&s), 0, "the empty layer went");
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(layers(&s), 1, "one Undo brings it back");
}

#[test]
fn a_typed_type_tool_layer_stays_and_so_does_an_empty_one_with_the_pref_off_or_without_a_store() {
    let (mut s, _) = type_tool_session(true);
    s.execute("text.insert", json!({"text": "Hi"})).unwrap();
    s.execute("text.endEdit", json!({})).unwrap();
    assert_eq!(layers(&s), 1, "a layer with text is kept");

    let (mut s, _) = type_tool_session(true);
    s.execute("prefs.set", json!({"key": "editing.removeEmptyText", "value": false})).unwrap();
    s.execute("text.endEdit", json!({})).unwrap();
    assert_eq!(layers(&s), 1, "pref off keeps it");

    let (mut s, _) = type_tool_session(false);
    s.execute("text.endEdit", json!({})).unwrap();
    assert_eq!(layers(&s), 1, "a headless session keeps upstream's behaviour");
}

fn secs(t: effectcraft_engine::time::Tick) -> f64 {
    t.seconds()
}

/// A still (no source span) has a head that extends left, rippled or not.
#[test]
fn a_solids_head_extends_left_with_ripple_on_and_off() {
    for ripple in [true, false] {
        let mut s = Session::default();
        s.execute("project.setup", json!({"name": "Master", "width": 64, "height": 36, "frameRate": 30, "duration": 60})).unwrap();
        let id = s.execute("clip.addLayer", json!({"kind": "solid", "time": 4.0, "duration": 4.0})).unwrap()["layer"].as_u64().unwrap();
        let before = s.active_comp().unwrap().layers.iter().find(|l| l.id.0 == id).map(|l| (secs(l.in_point), secs(l.out_point))).unwrap();
        assert_eq!(before, (4.0, 8.0));
        s.execute("clip.trim", json!({"layers": [id], "edge": "in", "delta": -1.0, "ripple": ripple})).unwrap();
        let after = s.active_comp().unwrap().layers.iter().find(|l| l.id.0 == id).map(|l| (secs(l.in_point), secs(l.out_point))).unwrap();
        let len = after.1 - after.0;
        assert!((len - 5.0).abs() < 1e-6, "ripple {ripple}: the head extended by a second: {after:?}");
    }
}

/// Duplicate during the edit of an empty Type-tool layer copies the layer (it ends
/// the edit first); the removal must not take the layer it was asked to copy.
#[test]
fn duplicate_while_editing_an_empty_type_tool_layer_keeps_and_copies_it() {
    let (mut s, t) = type_tool_session(true);
    let copies = s.execute("edit.duplicate", json!({})).unwrap();
    assert_eq!(layers(&s), 2, "the layer and its copy: {copies}");
    assert!(s.active_comp().unwrap().layers.iter().any(|l| l.id.0 == t), "the edited layer stays");
}

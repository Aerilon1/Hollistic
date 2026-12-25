//! `timeline.editSpeedCurve`: select a layer's Time Remap property (turning Time
//! Remap on when it is off) and tell the UI to open the Graph Editor's speed graph on it.

use effectcraft_project::LayerId;
use serde_json::json;

use effectcraft_engine::{Event, Session};

/// Comp "Main" (4 s) with a precomp layer "Pre" (a layer with Time Remap can be a precomp or footage)
/// and a solid "Plain". Returns the session and the two layer ids.
fn session() -> (Session, LayerId, LayerId) {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Main", "width": 64, "height": 36, "frameRate": 30, "duration": 4})).unwrap();
    let inner = s.execute("layer.newSolid", json!({"name": "Inner", "color": [1.0, 1.0, 0.0, 1.0]})).unwrap()["layer"].as_u64().unwrap();
    s.execute("layer.precompose", json!({"layers": [inner], "name": "Pre"})).unwrap();
    let plain = s.execute("layer.newSolid", json!({"name": "Plain", "color": [0.0, 1.0, 0.0, 1.0]})).unwrap()["layer"].as_u64().unwrap();
    let pre = s.active_comp().unwrap().layers.iter().find(|l| l.name == "Pre").unwrap().id;
    s.drain_events();
    (s, pre, LayerId(plain))
}

fn remap_uid(s: &Session, l: LayerId) -> Option<u64> {
    s.active_comp()?.layer(l)?.props.get("timeRemap").map(|p| p.uid)
}

#[test]
fn edit_speed_curve_turns_time_remap_on_selects_it_and_asks_the_ui_to_open_the_graph() {
    let (mut s, pre, _) = session();
    assert_eq!(remap_uid(&s, pre), None);
    let depth = s.history.undo.len();
    let r = s.execute("timeline.editSpeedCurve", json!({"layer": pre.0})).unwrap();
    assert_eq!(r["frontend"], "timeline.editSpeedCurve");
    let uid = remap_uid(&s, pre).expect("Time Remap is on");
    // The layer and its Time Remap property are selected, with none of its keys.
    assert_eq!(s.state.selected_layers, vec![pre]);
    assert_eq!(s.state.selected_props, vec![(pre, uid)]);
    assert!(s.state.selected_keys.is_empty());
    // The UI is told which layer and property.
    let events = s.drain_events();
    let sent = events.iter().find_map(|e| match e {
        Event::Frontend { command, params } if command == "timeline.editSpeedCurve" => Some(params.clone()),
        _ => None,
    });
    let sent = sent.expect("a frontend event");
    assert_eq!((sent["layer"].as_u64(), sent["prop"].as_u64()), (Some(pre.0), Some(uid)));
    // Turning Time Remap on is the one undo step; running it again changes nothing.
    assert_eq!(s.history.undo.len(), depth + 1);
    s.execute("timeline.editSpeedCurve", json!({"layer": pre.0})).unwrap();
    assert_eq!(s.history.undo.len(), depth + 1);
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(remap_uid(&s, pre), None);
}

#[test]
fn edit_speed_curve_uses_the_selected_layer_and_refuses_a_layer_without_a_source_time() {
    let (mut s, pre, plain) = session();
    s.execute("layer.select", json!({"layers": [pre.0]})).unwrap();
    s.execute("timeline.editSpeedCurve", json!({})).unwrap();
    assert!(remap_uid(&s, pre).is_some(), "the selected layer");
    // A solid has no source time to remap: an error, and nothing selected or emitted.
    s.drain_events();
    let err = s.execute("timeline.editSpeedCurve", json!({"layer": plain.0})).unwrap_err().to_string();
    assert!(err.contains("footage or composition"), "{err}");
    assert!(remap_uid(&s, plain).is_none());
    assert!(!s.drain_events().iter().any(|e| matches!(e, Event::Frontend { command, .. } if command == "timeline.editSpeedCurve")));
    // No layer at all.
    s.execute("layer.select", json!({"layers": []})).unwrap();
    assert!(s.execute("timeline.editSpeedCurve", json!({})).is_err());
}

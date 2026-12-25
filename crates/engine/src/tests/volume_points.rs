//! Hollistic: the commands behind the Edit timeline's volume points put their keys on the
//! clip's Audio Levels (`audio/levels`) at the right layer time, as hand-made keys next to a fade's
//! baked ones; the line's drag moves them; the mix hears them.

use std::sync::Arc;

use effectcraft_color::Label;
use effectcraft_project::edit_sequence::{self, LEVELS};
use effectcraft_project::{Footage, FootageKind, ItemKind, LayerId};
use effectcraft_time::{FrameRate, Tick};
use serde_json::json;

use crate::Session;

/// A sequence with an 8 s sound clip starting at 2 s, a 1 s fade in on it.
fn session() -> (Session, LayerId) {
    let mut s = Session::default();
    s.execute("project.setup", json!({"name": "V", "width": 64, "height": 36, "frameRate": 30, "duration": 12, "kind": "sequence"})).unwrap();
    let f = Footage {
        path: "tone.wav".into(),
        kind: FootageKind::Audio,
        frame_rate: FrameRate::new(30, 1),
        duration: Tick::from_seconds_f64(8.0),
        has_audio: true,
        loop_count: 1,
        ..Default::default()
    };
    let item = Arc::make_mut(&mut s.project).add_item("Tone", Label::SeaFoam, None, ItemKind::Footage(f));
    s.execute("clip.add", json!({"item": item.0, "time": 2.0})).unwrap();
    let l = s.active_comp().unwrap().layers.iter().find(|l| l.props.prop(LEVELS).is_some()).unwrap().id;
    s.execute("clip.fade", json!({"layers": [l.0], "edge": "in", "length": 1.0})).unwrap();
    (s, l)
}

fn hand_keys(s: &Session, l: LayerId) -> Vec<(f64, [f64; 2])> {
    let layer = s.active_comp().unwrap().layer(l).unwrap().clone();
    let baked = layer.clip.as_ref().map(|c| c.baked.clone()).unwrap_or_default();
    layer.props.prop(LEVELS).unwrap().keys.iter().filter(|k| !baked.iter().any(|b| b.is(LEVELS, k))).map(|k| (k.time.seconds(), k.value.as_vec2())).collect()
}

#[test]
fn volume_points_are_audio_levels_keys_at_the_clips_layer_time() {
    let (mut s, l) = session();
    let baked = s.active_comp().unwrap().layer(l).unwrap().clip.as_ref().unwrap().baked.iter().filter(|b| b.path == LEVELS).count();
    assert!(baked > 0, "the fade baked its keys");
    assert!(hand_keys(&s, l).is_empty());
    // A click on the line at 5 s (comp time) and one at 7 s: keys at layer time 3 s and 5 s.
    let steps = s.history.undo.len();
    for (t, v) in [(5.0, [0.0, 0.0]), (7.0, [0.0, 0.0])] {
        s.execute("prop.addKey", json!({"layer": l.0, "path": LEVELS, "time": t, "timeBase": "comp", "value": v})).unwrap();
    }
    assert_eq!(s.history.undo.len(), steps + 2, "one undo step a point");
    let k = hand_keys(&s, l);
    assert_eq!(k.iter().map(|(t, _)| (t * 1000.0).round() / 1000.0).collect::<Vec<_>>(), vec![3.0, 5.0], "{k:?}");
    assert!(edit_sequence::hand_keyed(s.active_comp().unwrap().layer(l).unwrap()), "the clip reads as keyed by hand");
    // A drag on the second point: to -12 dB at comp time 7.5 s, as one undo step.
    let steps = s.history.undo.len();
    for (nt, db) in [(5.2, -4.0), (5.5, -12.0)] {
        s.execute("keys.set", json!({"layer": l.0, "path": LEVELS, "time": hand_keys(&s, l)[1].0, "newTime": nt, "value": [db, db], "merge": "drag-1"}))
            .unwrap();
    }
    assert_eq!(s.history.undo.len(), steps + 1, "the drag is one step");
    let k = hand_keys(&s, l);
    assert!((k[1].0 - 5.5).abs() < 1e-3 && (k[1].1[0] + 12.0).abs() < 1e-9, "{k:?}");
    // The fade's keys are still the fade's.
    let still = s.active_comp().unwrap().layer(l).unwrap().clip.as_ref().unwrap().baked.iter().filter(|b| b.path == LEVELS).count();
    assert_eq!(still, baked);
    // The level the mix uses at the point (comp 7.5 s) is the point's.
    let layer = s.active_comp().unwrap().layer(l).unwrap().clone();
    let at = layer.props.prop(LEVELS).unwrap().value_at(layer.layer_time(Tick::from_seconds_f64(7.5))).as_vec2();
    assert!((at[0] + 12.0).abs() < 1e-6, "{at:?}");
    // The line's drag (`clip.gain` by a change) moves the points along, not the fade's keys.
    s.execute("clip.gain", json!({"layers": [l.0], "delta": 3.0, "unlinked": true})).unwrap();
    let k = hand_keys(&s, l);
    assert!((k[0].1[0] - 3.0).abs() < 1e-9 && (k[1].1[0] + 9.0).abs() < 1e-9, "{k:?}");
    // Removing a point (select + delete) leaves the other.
    s.execute("keys.select", json!({"keys": [{"layer": l.0, "path": LEVELS, "time": k[0].0}]})).unwrap();
    s.execute("keys.delete", json!({})).unwrap();
    assert_eq!(hand_keys(&s, l).len(), 1);
}

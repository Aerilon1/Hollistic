//! An Edit-view sequence that ended where its content did ends at the new content end
//! after a delete or a trim; a tail added on purpose, or a length set by hand, stays.

use std::sync::Arc;

use effectcraft_project::{Footage, FootageKind, LayerId};
use effectcraft_time::{FrameRate, Tick};
use serde_json::json;

use effectcraft_engine::Session;

struct Media;
impl effectcraft_engine::Importer for Media {
    fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
        Ok(Footage {
            path: path.to_string(),
            kind: FootageKind::Video,
            width: 64,
            height: 36,
            frame_rate: FrameRate::FPS_30,
            duration: Tick::from_seconds_f64(10.0),
            has_video: true,
            has_audio: false,
            loop_count: 1,
            ..Default::default()
        })
    }
}

fn t(s: f64) -> Tick {
    FrameRate::FPS_30.snap_nearest(Tick::from_seconds_f64(s))
}

/// Three 2 s clips at 0, 2 and 4 s; the sequence trimmed to them (6 s).
fn session() -> (Session, Vec<LayerId>) {
    let (mut s, k) = untrimmed();
    s.execute("sequence.trimToContent", json!({})).unwrap();
    (s, k)
}

/// The same clips in the 60 s sequence `project.setup` made: a tail nobody trimmed.
fn untrimmed() -> (Session, Vec<LayerId>) {
    let mut s = Session { importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Master", "width": 64, "height": 36, "frameRate": 30, "duration": 60})).unwrap();
    let mp4 = s.execute("file.import", json!({"paths": ["/m/a.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    let k: Vec<LayerId> = (0..3)
        .map(|i| {
            LayerId(s.execute("clip.add", json!({"item": mp4, "lane": 0, "time": i as f64 * 2.0, "in": 1.0, "out": 3.0})).unwrap()["layer"].as_u64().unwrap())
        })
        .collect();
    (s, k)
}

fn end(s: &Session) -> Tick {
    s.active_comp().unwrap().duration
}

#[test]
fn deleting_the_last_clip_ends_the_sequence_at_the_new_last_clip() {
    let (mut s, k) = session();
    assert_eq!(end(&s), t(6.0));
    s.execute("clip.delete", json!({"layers": [k[2].0]})).unwrap();
    assert_eq!(end(&s), t(4.0));
    let c = s.active_comp().unwrap();
    assert!(c.work_area.1 <= c.duration && c.work_area.1 == t(4.0), "the work area that ran to the end follows");
    // Undo restores the clip and the length together.
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(end(&s), t(6.0));
    assert!(s.active_comp().unwrap().layer(k[2]).is_some());
}

#[test]
fn a_ripple_delete_and_a_trim_of_the_last_clip_shrink_with_it() {
    let (mut s, k) = session();
    s.execute("clip.rippleDelete", json!({"layers": [k[1].0]})).unwrap();
    assert_eq!(end(&s), t(4.0), "the later clip came left by 2 s");
    s.execute("clip.trim", json!({"layers": [k[2].0], "edge": "out", "delta": -0.5})).unwrap();
    assert_eq!(end(&s), t(3.5));
    s.execute("clip.trim", json!({"layers": [k[2].0], "edge": "out", "delta": 1.0})).unwrap();
    assert_eq!(end(&s), t(4.5), "and grows with it");
}

#[test]
fn a_tail_added_on_purpose_stays() {
    // A sequence longer than its content (the starting length, or a project from before this rule).
    let (mut s, k) = untrimmed();
    assert_eq!(end(&s), t(60.0));
    s.execute("clip.delete", json!({"layers": [k[2].0]})).unwrap();
    assert_eq!(end(&s), t(60.0));
}

#[test]
fn a_length_set_by_hand_survives_a_delete_until_trim_to_content() {
    let (mut s, k) = untrimmed();
    // Composition Settings sets the length (60 s to exactly the content's end): still by hand.
    s.execute("comp.settings", json!({"duration": 6.0})).unwrap();
    s.execute("clip.delete", json!({"layers": [k[2].0]})).unwrap();
    assert_eq!(end(&s), t(6.0));
    s.execute("sequence.trimToContent", json!({})).unwrap();
    assert_eq!(end(&s), t(4.0));
    s.execute("clip.delete", json!({"layers": [k[1].0]})).unwrap();
    assert_eq!(end(&s), t(2.0), "it follows the content again");
}

#[test]
fn deleting_every_clip_keeps_the_length() {
    let (mut s, k) = session();
    s.execute("clip.delete", json!({"layers": [k[0].0, k[1].0, k[2].0]})).unwrap();
    assert_eq!(end(&s), t(6.0));
}

/// A New Solid is made at the sequence's full length and then placed: it must not make the
/// sequence "end at its content" and shrink with it.
#[test]
fn a_new_layer_placed_inside_an_untrimmed_sequence_keeps_its_length() {
    let (mut s, _) = untrimmed();
    s.execute("clip.addLayer", json!({"kind": "solid", "lane": 1, "time": 1.0, "duration": 2.0})).unwrap();
    assert_eq!(end(&s), t(60.0));
}

/// Sequence Settings' OK sends the duration with every other field: an
/// unchanged length (a rename) isn't one set by hand, and the sequence still follows its content.
#[test]
fn a_settings_ok_that_keeps_the_length_still_follows_the_content() {
    let (mut s, k) = session();
    s.execute("comp.settings", json!({"name": "Renamed", "duration": 6.0})).unwrap();
    s.execute("clip.delete", json!({"layers": [k[2].0]})).unwrap();
    assert_eq!(end(&s), t(4.0));
}

/// A drag decides "follows the content" once, at its start: taking the last clip to
/// the end of an untrimmed 60 s sequence and back (incremental steps, one merge key) left 6 s.
#[test]
fn a_drag_to_the_sequence_end_and_back_keeps_the_tail() {
    let (mut s, k) = untrimmed();
    s.execute("clip.move", json!({"layers": [k[2].0], "delta": 54.0, "merge": "g"})).unwrap();
    assert_eq!(end(&s), t(60.0), "the clip ends at the sequence's end");
    s.execute("clip.move", json!({"layers": [k[2].0], "delta": -54.0, "merge": "g"})).unwrap();
    assert_eq!(end(&s), t(60.0), "the way back keeps the tail");
    s.execute("clip.move", json!({"layers": [k[2].0], "resolve": true, "merge": "g"})).unwrap();
    assert_eq!(end(&s), t(60.0), "and so does the drop");
    assert_eq!(s.active_comp().unwrap().layer(k[2]).unwrap().out_point, t(6.0));
}

/// A trim drag of the last clip of a trimmed sequence still shrinks (and grows) live.
#[test]
fn a_trim_drag_of_the_last_clip_still_shrinks_live() {
    let (mut s, k) = session();
    for (d, want) in [(-0.5, 5.5), (-0.5, 5.0), (0.5, 5.5)] {
        s.execute("clip.trim", json!({"layers": [k[2].0], "edge": "out", "delta": d, "merge": "t"})).unwrap();
        assert_eq!(end(&s), t(want));
    }
    s.execute("clip.trim", json!({"layers": [k[2].0], "edge": "out", "delta": 0, "resolve": true, "merge": "t"})).unwrap();
    assert_eq!(end(&s), t(5.5));
}

/// A gesture that ended without its drop doesn't steer the next edit: the next one
/// that isn't part of it decides afresh.
#[test]
fn a_gesture_without_a_drop_leaves_no_memo() {
    let (mut s, k) = untrimmed();
    s.execute("clip.move", json!({"layers": [k[2].0], "delta": 1.0, "merge": "a"})).unwrap();
    s.execute("sequence.trimToContent", json!({})).unwrap();
    assert_eq!(end(&s), t(7.0));
    s.execute("clip.delete", json!({"layers": [k[2].0]})).unwrap();
    assert_eq!(end(&s), t(4.0), "the trimmed sequence follows its content again");
}

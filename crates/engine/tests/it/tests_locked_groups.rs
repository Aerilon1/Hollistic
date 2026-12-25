//! No edit moves a clip while a locked part of its link group stays behind (a
//! picture pushed right by a ripple left its locked sound: out of sync); such edits are refused.

use std::sync::Arc;

use effectcraft_project::{Footage, FootageKind, LayerId};
use effectcraft_time::{FrameRate, Tick};
use serde_json::json;

use effectcraft_engine::Session;

/// `*.mp4`: 10 s of picture and sound; `*.wav`: 30 s of sound; `*.png`: a still.
struct Media;
impl effectcraft_engine::Importer for Media {
    fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
        let (kind, video, audio, secs) = if path.ends_with(".wav") {
            (FootageKind::Audio, false, true, 30.0)
        } else if path.ends_with(".png") {
            (FootageKind::Still, false, false, 0.0)
        } else {
            (FootageKind::Video, true, true, 10.0)
        };
        Ok(Footage {
            path: path.to_string(),
            kind,
            width: 64,
            height: 36,
            frame_rate: FrameRate::FPS_30,
            duration: Tick::from_seconds_f64(secs),
            has_video: video,
            has_audio: audio,
            loop_count: 1,
            ..Default::default()
        })
    }
}

fn t(s: f64) -> Tick {
    Tick::from_seconds_f64(s)
}

/// A 30 fps master sequence, ripple off while the test builds it; stills last 5 s.
fn session() -> Session {
    let mut s = Session { importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Master", "width": 64, "height": 36, "frameRate": 30, "duration": 60})).unwrap();
    s.execute("sequence.settings", json!({"ripple": "off"})).unwrap();
    s.prefs.import.still_seconds = 5.0;
    s
}

fn import(s: &mut Session, path: &str) -> u64 {
    s.execute("file.import", json!({"paths": [path]})).unwrap()["items"][0].as_u64().unwrap()
}

fn add(s: &mut Session, p: serde_json::Value) -> LayerId {
    LayerId(s.execute("clip.add", p).unwrap()["layer"].as_u64().unwrap())
}

fn detach(s: &mut Session, id: LayerId) -> LayerId {
    LayerId(s.execute("clip.detachAudio", json!({"layers": [id.0], "keepLink": true})).unwrap()["audio"][0].as_u64().unwrap())
}

fn lock(s: &mut Session, id: LayerId) {
    s.execute("layer.setSwitch", json!({"layers": [id.0], "switch": "lock", "value": true})).unwrap();
}

fn trim(s: &mut Session, id: LayerId, edge: &str, delta: f64) {
    s.execute("clip.trim", json!({"layers": [id.0], "edge": edge, "delta": delta, "unlinked": true})).unwrap();
}

/// Every clip's (id, in, out), by id.
fn spans(s: &Session) -> Vec<(u64, Tick, Tick)> {
    let mut v: Vec<(u64, Tick, Tick)> = s.active_comp().unwrap().layers.iter().map(|l| (l.id.0, l.in_point, l.out_point)).collect();
    v.sort();
    v
}

fn span(s: &Session, id: LayerId) -> (Tick, Tick) {
    let l = s.active_comp().unwrap().layer(id).unwrap();
    (l.in_point, l.out_point)
}

/// A on V1 0-4 s, B on V1 at 5 s with its detached sound BB on A1, BB locked: a rippled out-edge
/// trim of A pushed B right and left BB at 5 s. Refused, a drag step too, and nothing moves.
#[test]
fn a_rippled_trim_never_leaves_a_locked_sound_behind() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let a = add(&mut s, json!({"item": mp4, "lane": 0, "time": 0}));
    trim(&mut s, a, "out", -6.0);
    let b = add(&mut s, json!({"item": mp4, "lane": 0, "time": 5}));
    let bb = detach(&mut s, b);
    lock(&mut s, bb);
    s.execute("sequence.settings", json!({"ripple": "track"})).unwrap();
    let before = spans(&s);
    let steps = s.history.undo.len();
    let e = s.execute("clip.trim", json!({"layers": [a.0], "edge": "out", "delta": 0.5, "unlinked": true})).unwrap_err().to_string();
    assert!(e.contains("locked clip") && e.contains("linked"), "{e}");
    let e = s.execute("clip.trim", json!({"layers": [a.0], "edge": "out", "delta": 0.5, "unlinked": true, "merge": "drag"})).unwrap_err();
    assert!(e.to_string().contains("locked clip"), "a drag step is refused too: {e}");
    assert_eq!(spans(&s), before, "nothing moved");
    assert_eq!(s.history.undo.len(), steps);
    assert_eq!((span(&s, b), span(&s, bb)), ((t(5.0), t(15.0)), (t(5.0), t(15.0))));
    // A shorter A still trims: a ripple close keeps the group with a locked part where it is.
    s.execute("clip.trim", json!({"layers": [a.0], "edge": "out", "delta": -1.0, "unlinked": true})).unwrap();
    assert_eq!((span(&s, a), span(&s, b), span(&s, bb)), ((t(0.0), t(3.0)), (t(5.0), t(15.0)), (t(5.0), t(15.0))));
}

/// A locked member of B's group that ends at or before the trimmed edge stays where it is anyway
/// (the rippled trim still pushes B, as before).
#[test]
fn a_locked_group_member_before_the_edit_point_still_allows_the_trim() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let png = import(&mut s, "/m/still.png");
    let a = add(&mut s, json!({"item": mp4, "lane": 0, "time": 0}));
    trim(&mut s, a, "out", -6.0);
    let b = add(&mut s, json!({"item": mp4, "lane": 0, "time": 5}));
    // A title on V2 at 0-3 s grouped with B, locked.
    let title = add(&mut s, json!({"item": png, "lane": 1, "time": 0}));
    trim(&mut s, title, "out", -2.0);
    s.execute("clip.group", json!({"layers": [b.0, title.0]})).unwrap();
    lock(&mut s, title);
    s.execute("sequence.settings", json!({"ripple": "track"})).unwrap();
    s.execute("clip.trim", json!({"layers": [a.0], "edge": "out", "delta": 0.5, "unlinked": true})).unwrap();
    assert_eq!((span(&s, a), span(&s, b), span(&s, title)), ((t(0.0), t(4.5)), (t(5.5), t(15.5)), (t(0.0), t(3.0))));
}

/// An insert on V1 moves a clip's detached sound on A1 along, and that pushes the sound clips
/// after it on A1 (which doesn't ripple), but a locked one there stays: the unlocked clip before
/// it ran onto it. Refused, nothing moves.
#[test]
fn an_insert_never_pushes_a_linked_part_onto_a_locked_clip() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let wav = import(&mut s, "/m/s.wav");
    let png = import(&mut s, "/m/still.png");
    let p = add(&mut s, json!({"item": mp4, "lane": 0, "time": 10}));
    let ps = detach(&mut s, p);
    let free = add(&mut s, json!({"item": wav, "lane": 0, "audioLane": 0, "time": 21}));
    trim(&mut s, free, "out", -27.0);
    let held = add(&mut s, json!({"item": wav, "lane": 0, "audioLane": 0, "time": 25}));
    trim(&mut s, held, "out", -25.0);
    lock(&mut s, held);
    assert_eq!((span(&s, ps), span(&s, free), span(&s, held)), ((t(10.0), t(20.0)), (t(21.0), t(24.0)), (t(25.0), t(30.0))));
    s.execute("sequence.settings", json!({"ripple": "track"})).unwrap();
    let before = spans(&s);
    let steps = s.history.undo.len();
    let e = s.execute("clip.add", json!({"item": png, "lane": 0, "time": 5, "mode": "insert"})).unwrap_err().to_string();
    assert!(e.contains("locked clip"), "{e}");
    assert_eq!(spans(&s), before, "nothing moved");
    assert_eq!(s.history.undo.len(), steps);
    // Paste Insert and New ▸ Solid with ripple refuse the same way.
    s.execute("layer.select", json!({"layers": [p.0]})).unwrap();
    s.execute("clip.copy", json!({})).unwrap();
    s.execute("time.set", json!({"time": 5.0})).unwrap();
    assert!(s.execute("clip.pasteInsert", json!({})).unwrap_err().to_string().contains("locked clip"));
    assert!(s.execute("clip.addLayer", json!({"kind": "solid", "time": 5.0, "lane": 0})).unwrap_err().to_string().contains("locked clip"));
    assert_eq!(spans(&s), before, "nothing moved");
}

/// An insert through a clip whose locked L-cut sound starts after the insert point: the sound
/// stayed while the picture's tail moved on. Refused, nothing moves; unlocked, the sound follows.
#[test]
fn an_insert_never_leaves_a_locked_l_cut_sound_behind() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let png = import(&mut s, "/m/still.png");
    let p = add(&mut s, json!({"item": mp4, "lane": 0, "time": 0}));
    let ps = detach(&mut s, p);
    trim(&mut s, ps, "in", 6.0);
    assert_eq!(span(&s, ps), (t(6.0), t(10.0)));
    lock(&mut s, ps);
    s.execute("sequence.settings", json!({"ripple": "track"})).unwrap();
    let before = spans(&s);
    let e = s.execute("clip.add", json!({"item": png, "lane": 0, "time": 4, "mode": "insert"})).unwrap_err().to_string();
    assert!(e.contains("locked clip") && e.contains("linked"), "{e}");
    assert_eq!(spans(&s), before, "nothing moved");
    // Unlocked, the insert goes through and the sound moves with the tail.
    s.execute("layer.setSwitch", json!({"layers": [ps.0], "switch": "lock", "value": false})).unwrap();
    s.execute("clip.add", json!({"item": png, "lane": 0, "time": 4, "mode": "insert"})).unwrap();
    assert_eq!(span(&s, ps), (t(11.0), t(15.0)));
}

/// Close Gap on a gap whose closing would move a group with a locked part: nothing moves, so it
/// says no gap can close (it answered `closed`) and leaves no undo step.
#[test]
fn close_gap_held_by_a_locked_part_is_an_error() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let a = add(&mut s, json!({"item": mp4, "lane": 0, "time": 0}));
    trim(&mut s, a, "out", -6.0);
    let b = add(&mut s, json!({"item": mp4, "lane": 0, "time": 6}));
    let bb = detach(&mut s, b);
    lock(&mut s, bb);
    let steps = s.history.undo.len();
    let e = s.execute("clip.closeGap", json!({"lane": 0, "time": 5.0})).unwrap_err().to_string();
    assert!(e.contains("no gap can close"), "{e}");
    assert_eq!(s.history.undo.len(), steps, "no undo step");
    assert_eq!(span(&s, b), (t(6.0), t(16.0)));
    // Unlocked, it closes and says by how much.
    s.execute("layer.setSwitch", json!({"layers": [bb.0], "switch": "lock", "value": false})).unwrap();
    let r = s.execute("clip.closeGap", json!({"lane": 0, "time": 5.0})).unwrap();
    assert!((r["closed"].as_f64().unwrap() - 2.0).abs() < 1e-9, "{r}");
    assert_eq!((span(&s, b), span(&s, bb)), ((t(4.0), t(14.0)), (t(4.0), t(14.0))));
}

/// With ripple All the other tracks closed up while the group with a locked
/// part kept the gap on its track, and the reply said `closed`: refused, nothing moves.
#[test]
fn close_gap_with_ripple_all_held_by_a_locked_part_is_an_error() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let wav = import(&mut s, "/m/s.wav");
    let a = add(&mut s, json!({"item": mp4, "lane": 0, "time": 0}));
    trim(&mut s, a, "out", -6.0);
    let b = add(&mut s, json!({"item": mp4, "lane": 0, "time": 6}));
    let bb = detach(&mut s, b);
    lock(&mut s, bb);
    let other = add(&mut s, json!({"item": wav, "lane": 0, "audioLane": 1, "time": 7}));
    trim(&mut s, other, "out", -27.0);
    s.execute("sequence.settings", json!({"ripple": "all"})).unwrap();
    let before = spans(&s);
    let steps = s.history.undo.len();
    let e = s.execute("clip.closeGap", json!({"lane": 0, "time": 5.0})).unwrap_err().to_string();
    assert!(e.contains("no gap can close"), "{e}");
    assert_eq!(spans(&s), before, "nothing moved");
    assert_eq!(s.history.undo.len(), steps, "no undo step");
    // Unlocked, every track closes up.
    s.execute("layer.setSwitch", json!({"layers": [bb.0], "switch": "lock", "value": false})).unwrap();
    let r = s.execute("clip.closeGap", json!({"lane": 0, "time": 5.0})).unwrap();
    assert!((r["closed"].as_f64().unwrap() - 2.0).abs() < 1e-9, "{r}");
    assert_eq!((span(&s, b), span(&s, other)), ((t(4.0), t(14.0)), (t(5.0), t(8.0))));
}

/// Hold Last Frame with ripple on pushes the clip after it right; that clip's
/// locked detached sound stayed. Refused, nothing moves.
#[test]
fn hold_last_frame_never_leaves_a_locked_sound_behind() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let a = add(&mut s, json!({"item": mp4, "lane": 0, "time": 0}));
    let a_sound = detach(&mut s, a);
    let b = add(&mut s, json!({"item": mp4, "lane": 0, "time": 10}));
    let bb = detach(&mut s, b);
    s.execute("clip.move", json!({"layers": [bb.0], "audioLanes": 1, "unlinked": true})).unwrap();
    lock(&mut s, bb);
    s.execute("sequence.settings", json!({"ripple": "track"})).unwrap();
    let before = spans(&s);
    let steps = s.history.undo.len();
    let e = s.execute("clip.holdLastFrame", json!({"layers": [a.0], "length": 2.0})).unwrap_err().to_string();
    assert!(e.contains("locked clip") && e.contains("linked"), "{e}");
    assert_eq!(spans(&s), before, "nothing moved");
    assert_eq!(s.history.undo.len(), steps, "no undo step");
    // Unlocked, B and its sound move on together.
    s.execute("layer.setSwitch", json!({"layers": [bb.0], "switch": "lock", "value": false})).unwrap();
    s.execute("clip.holdLastFrame", json!({"layers": [a.0], "length": 2.0})).unwrap();
    assert_eq!((span(&s, a), span(&s, a_sound), span(&s, b), span(&s, bb)), ((t(0.0), t(12.0)), (t(0.0), t(10.0)), (t(12.0), t(22.0)), (t(12.0), t(22.0))));
}

/// Speed / Duration with ripple on and a shorter transition push the clip after them right; that
/// clip's locked detached sound (on A2, clear of every overlap) stayed. Both refused.
#[test]
fn speed_duration_and_a_shorter_transition_never_leave_a_locked_sound_behind() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let a = add(&mut s, json!({"item": mp4, "lane": 0, "time": 0}));
    let b = add(&mut s, json!({"item": mp4, "lane": 0, "time": 10}));
    let bb = detach(&mut s, b);
    s.execute("clip.move", json!({"layers": [bb.0], "audioLanes": 1, "unlinked": true})).unwrap();
    s.execute("sequence.settings", json!({"ripple": "track"})).unwrap();
    s.execute("clip.transition", json!({"ripple": true, "layer": b.0, "length": 2.0})).unwrap();
    assert_eq!((span(&s, b), span(&s, bb)), ((t(8.0), t(18.0)), (t(8.0), t(18.0))));
    lock(&mut s, bb);
    let before = spans(&s);
    let e = s.execute("clip.transition", json!({"ripple": true, "layer": b.0, "length": 1.0})).unwrap_err().to_string();
    assert!(e.contains("locked clip") && e.contains("linked"), "{e}");
    let e = s.execute("layer.timeStretch", json!({"layers": [a.0], "percent": 150.0})).unwrap_err().to_string();
    assert!(e.contains("locked clip") && e.contains("linked"), "{e}");
    assert_eq!(spans(&s), before, "nothing moved");
}

/// A longer transition moves B and the clips after it left; a locked clip
/// that would have to follow (the next clip on B's track, or B's detached sound) refuses it by
/// name and changes nothing (a locked next clip stayed while B moved: black in front of it).
#[test]
fn a_longer_transition_never_leaves_a_locked_follower_behind() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    add(&mut s, json!({"item": mp4, "lane": 0, "time": 0}));
    let b = add(&mut s, json!({"item": mp4, "lane": 0, "time": 10}));
    let c = add(&mut s, json!({"item": mp4, "lane": 0, "time": 20}));
    let refused = |s: &mut Session| {
        let (before, steps) = (spans(s), s.history.undo.len());
        let e = s.execute("clip.transition", json!({"ripple": true, "layer": b.0, "length": 1.0})).unwrap_err().to_string();
        assert!(e.contains("locked clip"), "{e}");
        assert_eq!((spans(s), s.history.undo.len()), (before, steps), "nothing changed, no undo step");
    };
    lock(&mut s, c);
    refused(&mut s);
    s.execute("layer.setSwitch", json!({"layers": [c.0], "switch": "lock", "value": false})).unwrap();
    let bb = detach(&mut s, b);
    lock(&mut s, bb);
    refused(&mut s);
    s.execute("layer.setSwitch", json!({"layers": [bb.0], "switch": "lock", "value": false})).unwrap();
    s.execute("clip.transition", json!({"ripple": true, "layer": b.0, "length": 1.0})).unwrap();
    assert_eq!((span(&s, b).0, span(&s, bb).0, span(&s, c).0), (t(9.0), t(9.0), t(19.0)), "unlocked, everything follows");
}

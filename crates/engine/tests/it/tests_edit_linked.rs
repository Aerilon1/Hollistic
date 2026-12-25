//! Linked clips, transitions and Match Frame in the Edit timeline.

use effectcraft_engine::Session;
use effectcraft_project::LayerId;
use serde_json::{Value, json};

/// A 30 fps, 60 s sequence and two 5 s precomps to cut with.
fn sequence() -> (Session, u64, u64) {
    let mut s = Session::default();
    s.execute("project.setup", json!({"name": "Master", "width": 64, "height": 36, "frameRate": 30, "duration": 60})).unwrap();
    let master = s.active_comp_id().unwrap().0;
    let mut make = |name: &str| {
        s.execute("comp.new", json!({"name": name, "width": 64, "height": 36, "frameRate": 30, "duration": 5, "open": false})).unwrap()["comp"]
            .as_u64()
            .unwrap()
    };
    let (a, b) = (make("A"), make("B"));
    s.execute("comp.open", json!({"comp": master})).unwrap();
    (s, a, b)
}

fn add(s: &mut Session, item: u64, lane: u16, time: f64) -> u64 {
    s.execute("clip.add", json!({"item": item, "lane": lane, "time": time})).unwrap()["layer"].as_u64().unwrap()
}

fn span(s: &Session, layer: u64) -> (f64, f64) {
    let l = s.active_comp().unwrap().layer(LayerId(layer)).unwrap();
    (l.in_point.seconds(), l.out_point.seconds())
}

fn marker(s: &mut Session, time: f64) {
    let cid = s.active_comp_id().unwrap();
    s.edit("marker", None, |p, _| {
        let m = effectcraft_project::Marker { time: effectcraft_time::Tick::from_seconds_f64(time), ..Default::default() };
        p.comp_mut(cid).unwrap().markers.push(m);
        Ok(())
    })
    .unwrap();
}

fn marker_time(s: &Session) -> f64 {
    s.active_comp().unwrap().markers[0].time.seconds()
}

/// Lift / Extract Work Area cut the unlocked half of a linked pair and left the locked one.
#[test]
fn a_work_area_cut_refuses_a_pair_with_a_locked_part() {
    for cmd in ["edit.liftWorkArea", "edit.extractWorkArea"] {
        let (mut s, a, b) = sequence();
        let (v, w) = (add(&mut s, a, 0, 0.0), add(&mut s, b, 1, 0.0));
        s.execute("clip.group", json!({"layers": [v, w]})).unwrap();
        s.execute("layer.setSwitch", json!({"layers": [w], "switch": "lock", "value": true})).unwrap();
        s.execute("comp.workArea", json!({"start": 1.0, "end": 2.0})).unwrap();
        s.execute("layer.select", json!({"layers": []})).unwrap();
        let before = s.project.clone();
        let e = s.execute(cmd, json!({})).unwrap_err().to_string();
        assert!(e.contains("linked clip is locked"), "{cmd}: {e}");
        assert_eq!(s.project, before, "{cmd}: nothing moved");
        s.execute("layer.setSwitch", json!({"layers": [w], "switch": "lock", "value": false})).unwrap();
        s.execute(cmd, json!({})).unwrap();
    }
}

/// With Ripple All a new transition moved only the clips on its own tracks.
#[test]
fn a_transition_with_ripple_all_moves_every_track_and_the_markers() {
    let (mut s, a, b) = sequence();
    let _v1 = add(&mut s, a, 0, 0.0);
    let v2 = add(&mut s, b, 0, 5.0);
    let upper = add(&mut s, a, 1, 12.0);
    let touching = (add(&mut s, b, 2, 1.0), add(&mut s, b, 2, 6.0));
    marker(&mut s, 20.0);
    s.execute("sequence.settings", json!({"ripple": "all"})).unwrap();
    s.execute("clip.transition", json!({"layer": v2, "length": 1.0})).unwrap();
    assert_eq!(span(&s, v2).0, 4.0);
    assert_eq!(span(&s, upper).0, 11.0, "the clip on V2 follows");
    assert_eq!(marker_time(&s), 19.0, "and the markers");
    assert_eq!((span(&s, touching.0).0, span(&s, touching.1).0), (1.0, 6.0), "a clip that can't move stays, and doesn't refuse the transition");
    s.execute("edit.undo", json!({})).unwrap();
    s.execute("sequence.settings", json!({"ripple": "track"})).unwrap();
    s.execute("clip.transition", json!({"layer": v2, "length": 1.0})).unwrap();
    assert_eq!((span(&s, v2).0, span(&s, upper).0, marker_time(&s)), (4.0, 12.0, 20.0), "Ripple Track: its own tracks only");
}

/// A length in beats did nothing on a cut that already had a transition.
#[test]
fn a_transition_takes_a_new_length_in_beats() {
    let (mut s, a, b) = sequence();
    add(&mut s, a, 0, 0.0);
    let v = add(&mut s, b, 0, 5.0);
    let cid = s.active_comp_id().unwrap();
    s.edit("Beats", None, |p, _| {
        for k in 1..=40u32 {
            p.comp_mut(cid).unwrap().markers.push(effectcraft_project::Marker {
                time: effectcraft_time::Tick::from_seconds_f64(k as f64 * 0.5),
                comment: effectcraft_cuts::beats::comment(i64::from(1 + (k - 1) / 4), 1 + (k - 1) % 4, false),
                label: effectcraft_cuts::beats::BEAT_LABEL,
                ..Default::default()
            });
        }
        Ok(())
    })
    .unwrap();
    s.execute("clip.transition", json!({"ripple": true, "layer": v, "length": 0.5})).unwrap();
    assert_eq!(span(&s, v).0, 4.5);
    s.execute("clip.transition", json!({"ripple": true, "layer": v, "length": "2 beats"})).unwrap();
    assert!((span(&s, v).0 - 4.0).abs() < 1e-6, "2 beats at 120 bpm are 1 s: {:?}", span(&s, v));
    s.execute("clip.transition", json!({"ripple": true, "layer": v, "curve": "smooth"})).unwrap();
    assert!((span(&s, v).0 - 4.0).abs() < 1e-6, "a new curve alone keeps the length");
}

/// Match Frame opens the source of the clip under the playhead at the frame shown there.
#[test]
fn match_frame_opens_the_source_at_the_frame_shown() {
    let (mut s, a, _) = sequence();
    let id = |v: &Value| v["item"].as_u64().or_else(|| v.as_u64()).unwrap();
    let f = s.execute("file.importPlaceholder", json!({"name": "Shot", "duration": 10, "frameRate": 24, "width": 64, "height": 36})).unwrap();
    let f = id(&f);
    let low = add(&mut s, f, 0, 2.0);
    s.execute("clip.trim", json!({"layers": [low], "edge": "in", "delta": 1.0})).unwrap();
    s.execute("time.set", json!({"time": 5.0})).unwrap();
    let steps = s.history.undo.len();
    let r = s.execute("clip.matchFrame", json!({})).unwrap();
    // The clip starts at 2 s with the source's first frame: 5 s shows 3 s of it, frame 72 at 24 fps.
    assert_eq!((r["item"].as_u64(), r["frame"].as_i64()), (Some(f), Some(72)), "{r}");
    let v = s.state.footage_panel.clone().unwrap();
    assert_eq!((v.item.0, v.time.seconds()), (f, 3.0));
    assert_eq!(s.history.undo.len(), steps, "looking at the source changes nothing");
    // Retimed: at 200 % stretch the same moment shows half as far into the source.
    s.execute("layer.timeStretch", json!({"layers": [low], "percent": 200.0, "hold": "in"})).unwrap();
    let (l, t) = {
        let c = s.active_comp().unwrap();
        (c.layer(LayerId(low)).unwrap().clone(), s.time())
    };
    let want = (l.layer_time(t).seconds() * 24.0 + 1e-6).floor() as i64;
    assert_eq!(s.execute("clip.matchFrame", json!({})).unwrap()["frame"].as_i64(), Some(want));
    // The topmost clip, unless a selected one is there; a nested composition opens itself.
    let top = add(&mut s, a, 1, 4.0);
    s.execute("time.set", json!({"time": 5.0})).unwrap();
    s.execute("layer.select", json!({"layers": [low]})).unwrap();
    assert_eq!(s.execute("clip.matchFrame", json!({})).unwrap()["layer"], low);
    s.execute("layer.select", json!({"layers": []})).unwrap();
    let r = s.execute("clip.matchFrame", json!({})).unwrap();
    assert_eq!((r["layer"].as_u64(), r["comp"].as_u64()), (Some(top), Some(a)), "{r}");
    assert_eq!((s.active_comp_id().unwrap().0, s.time().seconds()), (a, 1.0));
    // Nothing there: an error, not another clip.
    assert!(s.execute("clip.matchFrame", json!({"time": 15.0})).is_err());
}

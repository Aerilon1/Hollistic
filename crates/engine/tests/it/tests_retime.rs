//! Stretch to Playhead, Add Speed Point and Reset Time (commands/retime.rs).

use std::sync::Arc;

use effectcraft_keyframe::{Ease, Interp, Keyframe, Value as KV};
use effectcraft_project::{Footage, FootageKind, FrameBlend, GroupKind, Layer, LayerId, Node, PropGroup, Property};
use effectcraft_time::{FrameRate, Tick};
use serde_json::{Value, json};

use effectcraft_engine::Session;

/// `*.mp4`: 10 s of picture and sound at 30 fps; `*_23976.mp4`: 241 frames at 23.976 fps.
struct Media;
impl effectcraft_engine::Importer for Media {
    fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
        let (frame_rate, duration) = if path.ends_with("_23976.mp4") {
            (FrameRate::FPS_23_976, FrameRate::FPS_23_976.tick_of(241))
        } else if path.ends_with("_24.mp4") {
            // 542 frames at 24 fps: 22.583 s, not a whole number of 30 fps frames.
            (FrameRate::new(24, 1), FrameRate::new(24, 1).tick_of(542))
        } else {
            (FrameRate::FPS_30, Tick::from_seconds_f64(10.0))
        };
        Ok(Footage {
            path: path.to_string(),
            kind: FootageKind::Video,
            width: 64,
            height: 36,
            frame_rate,
            duration,
            has_video: true,
            has_audio: true,
            loop_count: 1,
            ..Default::default()
        })
    }
}

fn t(s: f64) -> Tick {
    Tick::from_seconds_f64(s)
}

/// A plain comp at `fps`, 60 s long, with a clip of `path` at 0 s.
fn comp_with(fps: f64, path: &str) -> (Session, LayerId) {
    let mut s = Session { importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("comp.new", json!({"name": "Main", "width": 64, "height": 36, "frameRate": fps, "duration": 60})).unwrap();
    let item = s.execute("file.import", json!({"paths": [path]})).unwrap()["items"][0].as_u64().unwrap();
    let l = LayerId(s.execute("layer.addItem", json!({"item": item, "time": 0.0})).unwrap()["layer"].as_u64().unwrap());
    s.execute("layer.select", json!({"layers": [l.0]})).unwrap();
    (s, l)
}

fn comp() -> (Session, LayerId) {
    comp_with(30.0, "/m/a.mp4")
}

fn layer(s: &Session, id: LayerId) -> Layer {
    s.active_comp().unwrap().layer(id).unwrap().clone()
}

fn remap(s: &Session, id: LayerId) -> Option<Property> {
    layer(s, id).props.get("timeRemap").cloned()
}

fn snapshot(s: &Session, id: LayerId) -> Value {
    serde_json::to_value(layer(s, id)).unwrap()
}

/// Source time (s) the layer shows at comp time `at`.
fn src(s: &Session, id: LayerId, at: f64) -> f64 {
    let cid = s.active_comp_id().unwrap();
    let comp = s.project.comp(cid).unwrap();
    let ectx = effectcraft_render::EvalCtx {
        project: &s.project,
        property_overrides: &[],
        media_overrides: &[],
        comp_id: cid,
        comp,
        time: t(at),
        expr: None,
        footage: None,
        reads: None,
    };
    ectx.source_time(comp.layer(id).unwrap()).seconds()
}

fn close(a: f64, b: f64, what: &str) {
    assert!((a - b).abs() < 1e-6, "{what}: {a} vs {b}");
}

/// Set the layer's Time Remap keys (turning it on first).
fn set_remap(s: &mut Session, id: LayerId, keys: Vec<Keyframe>) {
    if remap(s, id).is_none() {
        s.execute("layer.enableTimeRemap", json!({"layers": [id.0], "value": true})).unwrap();
    }
    let cid = s.active_comp_id().unwrap();
    s.edit("keys", None, |p, _| {
        p.comp_mut(cid).unwrap().layer_mut(id).unwrap().props.get_mut("timeRemap").unwrap().keys = keys;
        Ok(())
    })
    .unwrap();
}

/// Move the layer: `start` time, in and out point (s).
fn place(s: &mut Session, id: LayerId, start: f64, a: f64, b: f64) {
    let cid = s.active_comp_id().unwrap();
    s.edit("place", None, |p, _| {
        let ly = p.comp_mut(cid).unwrap().layer_mut(id).unwrap();
        (ly.start_time, ly.in_point, ly.out_point) = (t(start), t(a), t(b));
        Ok(())
    })
    .unwrap();
}

fn key(at: f64, v: f64) -> Keyframe {
    Keyframe::new(t(at), KV::Scalar(v))
}

/// A shaped remap: an eased start, an auto-Bezier middle key and an overshooting end.
fn shaped() -> Vec<Keyframe> {
    let mut a = key(0.0, 0.0);
    a.out_interp = Interp::Bezier;
    a.out_ease = vec![Ease { speed: 0.0, influence: 0.6 }];
    let mut b = key(4.0, 6.0);
    b.in_interp = Interp::Bezier;
    b.out_interp = Interp::Bezier;
    b.auto_bezier = true;
    let mut c = key(10.0, 10.0);
    c.in_interp = Interp::Bezier;
    c.in_ease = vec![Ease { speed: -3.0, influence: 0.25 }];
    vec![a, b, c]
}

// ---------------------------------------------------------------- Stretch to Playhead

#[test]
fn stretch_to_playhead_turns_remap_on_and_ends_at_the_playhead() {
    let (mut s, l) = comp();
    let before = snapshot(&s, l);
    s.set_time(t(20.0));
    let r = s.execute("layer.retimeToTime", json!({})).unwrap();
    close(r["factor"].as_f64().unwrap(), 2.0, "factor");
    let ly = layer(&s, l);
    assert_eq!((ly.in_point, ly.out_point, ly.stretch), (t(0.0), t(20.0), 100.0));
    let pr = remap(&s, l).expect("Time Remap is on");
    let keys: Vec<(Tick, f64)> = pr.keys.iter().map(|k| (k.time, k.value.as_f64())).collect();
    assert_eq!(keys, vec![(t(0.0), 0.0), (t(20.0), 10.0)], "the last key holds the source end");
    close(src(&s, l, 0.0), 0.0, "first frame at the in point");
    close(src(&s, l, 10.0), 5.0, "half speed");
    // One undo step back to the layer exactly.
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(snapshot(&s, l), before);
}

#[test]
fn stretch_to_playhead_start_edge_mirrors() {
    let (mut s, l) = comp();
    place(&mut s, l, 10.0, 10.0, 20.0);
    s.execute("layer.retimeToTime", json!({"edge": "start", "time": 5.0})).unwrap();
    let ly = layer(&s, l);
    assert_eq!((ly.in_point, ly.out_point, ly.start_time), (t(5.0), t(20.0), t(10.0)));
    close(src(&s, l, 5.0), 0.0, "the first source frame lands at the new in point");
    close(src(&s, l, 20.0), 10.0, "the out point still shows the source end");
    close(src(&s, l, 12.5), 5.0, "slower: 15 s for 10 s of source");
    // The playhead on the wrong side of the edge that stays is refused.
    assert!(s.execute("layer.retimeToTime", json!({"edge": "start", "time": 25.0})).is_err());
    assert!(s.execute("layer.retimeToTime", json!({"edge": "middle"})).is_err());
}

#[test]
fn stretch_to_playhead_keeps_a_bezier_curve_scaled() {
    let (mut s, l) = comp();
    set_remap(&mut s, l, shaped());
    let old: Vec<f64> = (0..=100).map(|i| src(&s, l, i as f64 * 0.1)).collect();
    s.execute("layer.retimeToTime", json!({"time": 25.0})).unwrap();
    assert_eq!(layer(&s, l).out_point, t(25.0));
    for (i, v) in old.iter().enumerate() {
        close(src(&s, l, i as f64 * 0.1 * 2.5), *v, &format!("value at {}", i as f64 * 0.1));
    }
    let pr = remap(&s, l).unwrap();
    assert_eq!(pr.keys.iter().map(|k| k.time).collect::<Vec<_>>(), vec![t(0.0), t(10.0), t(25.0)]);
    close(pr.keys[2].in_ease[0].speed, -3.0 / 2.5, "speeds divide by the factor");
    close(pr.keys[2].in_ease[0].influence, 0.25, "influence kept");
    // Linear: two linear keys from what the in point showed to what the out point showed.
    s.execute("edit.undo", json!({})).unwrap();
    s.execute("layer.retimeToTime", json!({"time": 25.0, "curve": "linear"})).unwrap();
    let pr = remap(&s, l).unwrap();
    let keys: Vec<(Tick, f64, Interp)> = pr.keys.iter().map(|k| (k.time, k.value.as_f64(), k.out_interp)).collect();
    assert_eq!(keys, vec![(t(0.0), 0.0, Interp::Linear), (t(25.0), 10.0, Interp::Linear)]);
    close(src(&s, l, 12.5), 5.0, "linear");
}

#[test]
fn stretch_to_playhead_on_a_half_stretched_layer() {
    let (mut s, l) = comp();
    s.execute("layer.timeStretch", json!({"layers": [l.0], "percent": 50.0})).unwrap();
    assert_eq!(layer(&s, l).out_point, t(5.0));
    s.execute("layer.retimeToTime", json!({"time": 10.0})).unwrap();
    let ly = layer(&s, l);
    assert_eq!((ly.out_point, ly.stretch), (t(10.0), 50.0));
    for at in [0.0, 2.5, 5.0, 7.5, 9.9] {
        close(src(&s, l, at), at, "normal speed again");
    }
}

#[test]
fn stretch_to_playhead_keeps_a_reversed_remap_and_keys_outside_the_layer() {
    let (mut s, l) = comp();
    set_remap(&mut s, l, vec![key(0.0, 10.0), key(10.0, 0.0)]);
    s.execute("layer.retimeToTime", json!({"time": 20.0})).unwrap();
    close(src(&s, l, 5.0), 7.5, "still decreasing");
    close(src(&s, l, 15.0), 2.5, "still decreasing");
    // A trimmed layer: keys outside in..out are scaled too, about the in point.
    let (mut s, l) = comp();
    s.execute("layer.enableTimeRemap", json!({"layers": [l.0]})).unwrap();
    place(&mut s, l, 0.0, 2.0, 8.0);
    s.execute("layer.retimeToTime", json!({"time": 14.0})).unwrap();
    let pr = remap(&s, l).unwrap();
    assert_eq!(pr.keys.iter().map(|k| k.time).collect::<Vec<_>>(), vec![t(-2.0), t(18.0)]);
    close(src(&s, l, 2.0), 2.0, "the in point shows what it showed");
    close(src(&s, l, 14.0), 8.0, "the playhead shows what the out point showed");
}

#[test]
fn stretch_to_playhead_merges_into_one_undo_step() {
    let (mut s, l) = comp();
    let before = snapshot(&s, l);
    for at in [12.0, 14.0, 16.0] {
        s.execute("layer.retimeToTime", json!({"time": at, "merge": "drag-1"})).unwrap();
    }
    assert_eq!(layer(&s, l).out_point, t(16.0));
    close(src(&s, l, 8.0), 5.0, "the factor is from the clip as it was each time");
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(snapshot(&s, l), before);
}

#[test]
fn stretch_to_playhead_23976_clip_in_a_60_fps_comp() {
    let (mut s, l) = comp_with(60.0, "/m/a_23976.mp4");
    let out = layer(&s, l).out_point.seconds();
    s.execute("layer.retimeToTime", json!({"time": 20.0})).unwrap();
    assert_eq!(layer(&s, l).out_point, t(20.0));
    close(src(&s, l, 0.0), 0.0, "first frame");
    close(src(&s, l, 10.0), out / 2.0, "the whole clip spread over 20 s");
    assert!(src(&s, l, 20.0 - 1.0 / 60.0) > 241.0 / (24000.0 / 1001.0) - 1.0 / 23.0, "its last frame shows at the end");
}

// ---------------------------------------------------------------- sequences

fn sequence() -> Session {
    let mut s = Session { importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Master", "width": 64, "height": 36, "frameRate": 30, "duration": 60})).unwrap();
    s
}

fn clip(s: &mut Session, item: u64, time: f64) -> LayerId {
    LayerId(s.execute("clip.add", json!({"item": item, "lane": 0, "time": time})).unwrap()["layer"].as_u64().unwrap())
}

fn span(s: &Session, id: LayerId) -> (Tick, Tick) {
    let l = layer(s, id);
    (l.in_point, l.out_point)
}

#[test]
fn stretch_to_playhead_in_a_sequence_keeps_off_the_next_clip_and_retimes_its_sound() {
    let mut s = sequence();
    let mp4 = s.execute("file.import", json!({"paths": ["/m/a.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    let a = clip(&mut s, mp4, 0.0);
    let b = clip(&mut s, mp4, 15.0);
    let aa = LayerId(s.execute("clip.detachAudio", json!({"layers": [a.0], "keepLink": true})).unwrap()["audio"][0].as_u64().unwrap());
    let before = (snapshot(&s, a), snapshot(&s, aa), snapshot(&s, b));
    s.execute("layer.select", json!({"layers": [a.0]})).unwrap();
    s.execute("layer.retimeToTime", json!({"layers": [a.0], "time": 20.0})).unwrap();
    // Ripple off: the clip stops at the next one.
    assert_eq!(span(&s, a), (t(0.0), t(15.0)));
    assert_eq!(span(&s, b), (t(15.0), t(25.0)), "B didn't move");
    assert_eq!(span(&s, aa), span(&s, a), "its sound followed");
    let keys = |id| remap(&s, id).map(|p| p.keys.iter().map(|k| (k.time, k.value.as_f64())).collect::<Vec<_>>());
    assert_eq!(keys(a), Some(vec![(t(0.0), 0.0), (t(20.0), 10.0)]), "keys for the whole stretch");
    assert_eq!(keys(aa), keys(a), "the sound's remap is the picture's");
    close(src(&s, a, 10.0), 5.0, "half speed");
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!((snapshot(&s, a), snapshot(&s, aa), snapshot(&s, b)), before);
    // Ripple on: the clips after it follow once.
    s.execute("sequence.settings", json!({"ripple": "track"})).unwrap();
    s.execute("layer.retimeToTime", json!({"layers": [a.0], "time": 20.0})).unwrap();
    assert_eq!((span(&s, a), span(&s, aa)), ((t(0.0), t(20.0)), (t(0.0), t(20.0))));
    assert_eq!(span(&s, b), (t(25.0), t(35.0)));
}

// ---------------------------------------------------------------- Add Speed Point

#[test]
fn add_speed_point_keeps_the_curve_and_undo_removes_it() {
    let (mut s, l) = comp();
    let before = snapshot(&s, l);
    let old: Vec<f64> = (0..300).map(|f| src(&s, l, f as f64 / 30.0)).collect();
    s.set_time(t(4.0));
    s.execute("layer.addSpeedPoint", json!({})).unwrap();
    let pr = remap(&s, l).expect("Time Remap turned on");
    assert_eq!(pr.keys.len(), 3);
    assert_eq!((pr.keys[1].time, pr.keys[1].in_interp, pr.keys[1].out_interp), (t(4.0), Interp::Linear, Interp::Linear));
    close(pr.keys[1].value.as_f64(), 4.0, "it holds the current source time");
    for (f, v) in old.iter().enumerate() {
        close(src(&s, l, f as f64 / 30.0), *v, "unchanged");
    }
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(snapshot(&s, l), before);
}

#[test]
fn add_speed_point_splits_a_bezier_segment_exactly() {
    let (mut s, l) = comp();
    set_remap(&mut s, l, shaped());
    let keys_before = remap(&s, l).unwrap().keys;
    let samples = |s: &Session| (0..=1000).map(|i| src(s, l, i as f64 * 0.01)).collect::<Vec<_>>();
    let old = samples(&s);
    // Inside the eased first segment, next to the auto-Bezier key, then in the last segment.
    for at in [2.5, 7.0] {
        s.execute("layer.addSpeedPoint", json!({"time": at})).unwrap();
        for (i, (a, b)) in old.iter().zip(samples(&s)).enumerate() {
            close(b, *a, &format!("after a point at {at}: value at {}", i as f64 * 0.01));
        }
    }
    assert_eq!(remap(&s, l).unwrap().keys.len(), 5);
    // A point where a key already is changes nothing.
    assert_eq!(s.execute("layer.addSpeedPoint", json!({"time": 4.0})).unwrap()["layers"], json!([]));
    s.execute("edit.undo", json!({})).unwrap();
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(remap(&s, l).unwrap().keys, keys_before);
    // Outside the layer it is refused.
    assert!(s.execute("layer.addSpeedPoint", json!({"time": 30.0})).is_err());
}

// ---------------------------------------------------------------- Reset Time

#[test]
fn reset_time_returns_a_retimed_layer_to_a_fresh_one() {
    let (mut s, l) = comp();
    place(&mut s, l, 2.0, 2.0, 12.0);
    let fresh = layer(&s, l);
    s.execute("layer.enableTimeRemap", json!({"layers": [l.0]})).unwrap();
    s.execute("layer.timeStretch", json!({"layers": [l.0], "percent": 200.0})).unwrap();
    s.execute("layer.timeReverse", json!({"layers": [l.0]})).unwrap();
    close(src(&s, l, 2.0), 10.0 - 1.0 / 60.0, "reversed at half speed");
    s.execute("layer.frameBlending", json!({"layers": [l.0], "mode": "frameMix"})).unwrap();
    let uid = remap(&s, l).unwrap().uid;
    s.state.selected_props.push((l, uid));
    let retimed = snapshot(&s, l);
    s.execute("layer.resetTime", json!({})).unwrap();
    let ly = layer(&s, l);
    assert_eq!((ly.in_point, ly.out_point, ly.start_time, ly.stretch), (fresh.in_point, fresh.out_point, fresh.start_time, fresh.stretch));
    assert_eq!(ly.switches.frame_blend, FrameBlend::Off);
    assert_eq!(ly.props, fresh.props, "Time Remap removed, nothing else changed");
    assert!(s.state.selected_props.is_empty(), "the removed property left the selection");
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(snapshot(&s, l), retimed);
}

#[test]
fn reset_time_keeps_a_trimmed_range_or_takes_the_whole_source() {
    let (mut s, l) = comp();
    // Trimmed at 100 %: nothing to do.
    place(&mut s, l, -1.0, 1.0, 5.0);
    let trimmed = snapshot(&s, l);
    s.execute("layer.resetTime", json!({})).unwrap();
    assert_eq!(snapshot(&s, l), trimmed);
    // Trimmed to 1..3 at 50 %: it showed source 2 s to 6 s less two frames (every other frame),
    // so at 100 % it runs to the frame after the last one shown.
    place(&mut s, l, 0.0, 0.0, 10.0);
    s.execute("layer.timeStretch", json!({"layers": [l.0], "percent": 50.0})).unwrap();
    place(&mut s, l, 0.0, 1.0, 3.0);
    s.execute("layer.resetTime", json!({})).unwrap();
    let ly = layer(&s, l);
    let f = |n| FrameRate::FPS_30.tick_of(n);
    assert_eq!((ly.in_point, ly.out_point, ly.start_time, ly.stretch), (t(1.0), f(30 + 119), t(-1.0), 100.0));
    close(src(&s, l, 1.0), 2.0, "same first frame");
    s.execute("edit.undo", json!({})).unwrap();
    s.execute("layer.resetTime", json!({"range": "full"})).unwrap();
    let ly = layer(&s, l);
    assert_eq!((ly.in_point, ly.out_point, ly.start_time), (t(1.0), t(11.0), t(1.0)));
    assert!(s.execute("layer.resetTime", json!({"range": "half"})).is_err());
}

#[test]
fn reset_time_of_a_freeze_frame_gives_back_the_layer_span() {
    let (mut s, l) = comp();
    let fresh = layer(&s, l);
    s.set_time(t(4.0));
    s.execute("layer.freezeFrame", json!({})).unwrap();
    s.execute("layer.resetTime", json!({})).unwrap();
    let ly = layer(&s, l);
    assert_eq!((ly.in_point, ly.out_point, ly.start_time), (fresh.in_point, fresh.out_point, fresh.start_time));
    assert!(remap(&s, l).is_none());
}

#[test]
fn reset_time_removes_flow_retime_unless_kept() {
    let (mut s, l) = comp();
    let cid = s.active_comp_id().unwrap();
    s.edit("fx", None, |p, _| {
        let ly = p.comp_mut(cid).unwrap().layer_mut(l).unwrap();
        let fx = ly.props.sub_mut("effects").unwrap();
        let mut g = PropGroup::new(9_000_001, "ec.time.flowRetime", "Flow Retime");
        g.kind = GroupKind::Effect { effect: "ec.time.flowRetime".into() };
        fx.children.push(Node::Group(g));
        Ok(())
    })
    .unwrap();
    let flows = |s: &Session| layer(s, l).props.sub("effects").map(|g| g.children.len()).unwrap_or(0);
    assert_eq!(flows(&s), 1);
    s.execute("layer.resetTime", json!({"keepFlowRetime": true})).unwrap();
    assert_eq!(flows(&s), 1);
    s.execute("layer.resetTime", json!({})).unwrap();
    assert_eq!(flows(&s), 0);
}

#[test]
fn reset_time_in_a_sequence_retimes_the_detached_sound_too() {
    let mut s = sequence();
    let mp4 = s.execute("file.import", json!({"paths": ["/m/a.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    let a = clip(&mut s, mp4, 0.0);
    let b = clip(&mut s, mp4, 25.0);
    let aa = LayerId(s.execute("clip.detachAudio", json!({"layers": [a.0], "keepLink": true})).unwrap()["audio"][0].as_u64().unwrap());
    s.execute("sequence.settings", json!({"ripple": "track"})).unwrap();
    s.execute("layer.select", json!({"layers": [a.0]})).unwrap();
    s.execute("layer.retimeToTime", json!({"layers": [a.0], "time": 20.0})).unwrap();
    assert_eq!((span(&s, a), span(&s, aa)), ((t(0.0), t(20.0)), (t(0.0), t(20.0))));
    let b_moved = span(&s, b);
    s.execute("layer.resetTime", json!({"layers": [a.0]})).unwrap();
    assert_eq!((span(&s, a), span(&s, aa)), ((t(0.0), t(10.0)), (t(0.0), t(10.0))));
    assert!(remap(&s, a).is_none() && remap(&s, aa).is_none());
    assert_eq!(span(&s, b).0, b_moved.0 - t(10.0), "the clips after it closed up once");
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!((span(&s, a), span(&s, aa)), ((t(0.0), t(20.0)), (t(0.0), t(20.0))));
}

#[test]
/// A time-reversed layer (stretch −100 %) keeps playing backwards over the new span.
fn stretch_to_playhead_on_a_time_reversed_layer() {
    let (mut s, l) = comp();
    s.execute("layer.timeReverse", json!({"layers": [l.0]})).unwrap();
    let old: Vec<f64> = (0..300).map(|f| src(&s, l, f as f64 / 30.0)).collect();
    s.execute("layer.retimeToTime", json!({"time": 20.0})).unwrap();
    assert_eq!(layer(&s, l).out_point, t(20.0));
    for (f, v) in old.iter().enumerate() {
        let at = f as f64 / 30.0;
        assert!((src(&s, l, at * 2.0) - v).abs() < 1.0 / 30.0, "at {at}: {} vs {v}", src(&s, l, at * 2.0));
    }
}

#[test]
/// The start edge on a 200 % layer: keys are scaled about the out point in layer time.
fn stretch_to_playhead_start_edge_on_a_slowed_layer() {
    let (mut s, l) = comp();
    s.execute("layer.timeStretch", json!({"layers": [l.0], "percent": 200.0})).unwrap();
    place(&mut s, l, 10.0, 10.0, 30.0);
    let old: Vec<f64> = (0..600).map(|f| src(&s, l, 10.0 + f as f64 / 30.0)).collect();
    s.execute("layer.retimeToTime", json!({"edge": "start", "time": 0.0})).unwrap();
    assert_eq!((layer(&s, l).in_point, layer(&s, l).out_point), (t(0.0), t(30.0)));
    for (f, v) in old.iter().enumerate() {
        let at = f as f64 / 30.0;
        close(src(&s, l, at * 1.5), *v, &format!("at {at}"));
    }
}

#[test]
/// Review: an auto-Bezier end key plays its stored eases; a point past it (or before the first
/// key) made it an inner key, which then took its neighbours' slope and bent the curve.
fn add_speed_point_past_an_auto_bezier_end_key_keeps_the_curve() {
    let (mut s, l) = comp();
    let a = key(0.0, 0.0);
    let mut b = key(10.0, 10.0);
    b.in_interp = Interp::Bezier;
    b.auto_bezier = true;
    b.in_ease = vec![Ease { speed: 0.0, influence: 0.5 }];
    set_remap(&mut s, l, vec![a, b]);
    place(&mut s, l, 0.0, 0.0, 15.0);
    let old: Vec<f64> = (0..450).map(|f| src(&s, l, f as f64 / 30.0)).collect();
    s.execute("layer.addSpeedPoint", json!({"time": 12.0})).unwrap();
    for (f, v) in old.iter().enumerate() {
        close(src(&s, l, f as f64 / 30.0), *v, &format!("frame {f}"));
    }
}

#[test]
fn add_speed_point_before_an_auto_bezier_first_key_keeps_the_curve() {
    let (mut s, l) = comp();
    let mut a = key(2.0, 2.0);
    a.out_interp = Interp::Bezier;
    a.auto_bezier = true;
    a.out_ease = vec![Ease { speed: 0.0, influence: 0.5 }];
    let b = key(10.0, 10.0);
    set_remap(&mut s, l, vec![a, b]);
    let old: Vec<f64> = (0..300).map(|f| src(&s, l, f as f64 / 30.0)).collect();
    s.execute("layer.addSpeedPoint", json!({"time": 1.0})).unwrap();
    for (f, v) in old.iter().enumerate() {
        close(src(&s, l, f as f64 / 30.0), *v, &format!("frame {f}"));
    }
}

// ---------------------------------------------------------------- reversed layers

/// Source times of every frame of the layer, comp frame by comp frame between its in and out point.
fn frames_of(s: &Session, id: LayerId) -> Vec<f64> {
    let ly = layer(s, id);
    let (a, b) = ((ly.in_point.seconds() * 30.0).round() as i64, (ly.out_point.seconds() * 30.0).round() as i64);
    (a..b).map(|f| src(s, id, f as f64 / 30.0)).collect()
}

#[test]
fn enable_time_remap_on_a_reversed_layer_keeps_every_frame() {
    for percent in [100.0, 200.0, 50.0] {
        let (mut s, l) = comp();
        if percent != 100.0 {
            s.execute("layer.timeStretch", json!({"layers": [l.0], "percent": percent})).unwrap();
        }
        s.execute("layer.timeReverse", json!({"layers": [l.0]})).unwrap();
        assert!(layer(&s, l).stretch < 0.0);
        let before = frames_of(&s, l);
        assert!(before.len() > 100);
        s.execute("layer.enableTimeRemap", json!({"layers": [l.0], "value": true})).unwrap();
        let after = frames_of(&s, l);
        assert_eq!(before.len(), after.len());
        for (f, (x, y)) in before.iter().zip(&after).enumerate() {
            close(*y, *x, &format!("{percent} %, frame {f}"));
        }
        // The curve is the identity between its two keys: the first sits at the out point's layer time.
        let pr = remap(&s, l).unwrap();
        for k in &pr.keys {
            close(k.value.as_f64(), k.time.seconds(), "identity key");
        }
    }
}

#[test]
fn add_speed_point_on_a_reversed_layer_keeps_every_frame() {
    // Add Speed Point and Stretch to Playhead turn Time Remap on with the same keys.
    for percent in [100.0, 200.0] {
        let (mut s, l) = comp();
        if percent != 100.0 {
            s.execute("layer.timeStretch", json!({"layers": [l.0], "percent": percent})).unwrap();
        }
        s.execute("layer.timeReverse", json!({"layers": [l.0]})).unwrap();
        let before = frames_of(&s, l);
        let at = layer(&s, l).in_point.seconds() + 3.0;
        s.execute("layer.addSpeedPoint", json!({"time": at})).unwrap();
        assert!(remap(&s, l).is_some());
        for (f, (x, y)) in before.iter().zip(&frames_of(&s, l)).enumerate() {
            close(*y, *x, &format!("{percent} %, frame {f}"));
        }
    }
    let (mut s, l) = comp();
    s.execute("layer.timeReverse", json!({"layers": [l.0]})).unwrap();
    let ly = layer(&s, l);
    let last = ly.out_point - Tick::from_seconds_f64(1.0 / 30.0);
    let shown = src(&s, l, last.seconds());
    s.execute("layer.retimeToTime", json!({"time": ly.out_point.seconds() * 2.0})).unwrap();
    // At half speed the new last frame still shows the old last frame (within one source frame).
    let ly = layer(&s, l);
    let now = src(&s, l, (ly.out_point - Tick::from_seconds_f64(1.0 / 30.0)).seconds());
    assert!((now - shown).abs() <= 1.0 / 30.0 + 1e-6, "{now} vs {shown}");
}

/// Hollistic: a speed change never runs a clip past the end of its media (the source span
/// rounded to whole frames and the frame snap once added a frame: back at 100 % a 22.583 s file
/// played to 22.625 s), every frame shown is one the file has, and going back to 100 % gives the
/// clip back its length (no drift), at 30 and 24 fps.
#[test]
fn speed_changes_never_run_past_the_end_of_the_media() {
    for fps in [30.0, 24.0] {
        let mut s = Session { importer: Some(Arc::new(Media)), ..Default::default() };
        s.execute("project.setup", json!({"name": "Master", "width": 64, "height": 36, "frameRate": fps, "duration": 120})).unwrap();
        let item = s.execute("file.import", json!({"paths": ["/m/tv_24.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
        let a = clip(&mut s, item, 0.0);
        let media = FrameRate::new(24, 1).tick_of(542);
        let frame = FrameRate::new(fps as i64, 1).frame_duration();
        let start = span(&s, a);
        let slack = Tick::from_seconds_f64(0.0005);
        let shown = |s: &Session, what: &str| {
            let l = layer(s, a);
            for t in [l.in_point, l.out_point - frame] {
                let src = l.layer_time(t);
                assert!(
                    src >= Tick::ZERO - slack && src < media - slack,
                    "{fps} fps, {what}: a frame shows {:.4} s of a {:.4} s file",
                    src.seconds(),
                    media.seconds()
                );
            }
        };
        shown(&s, "added");
        for speed in [300.0, 100.0, 50.0, 100.0, 37.0, 100.0, 250.0, 100.0] {
            s.execute("layer.select", json!({"layers": [a.0]})).unwrap();
            s.execute("layer.timeStretch", json!({"layers": [a.0], "speed": speed})).unwrap();
            shown(&s, &format!("at {speed} %"));
            if speed == 100.0 {
                assert_eq!(span(&s, a), start, "{fps} fps: back at 100 % the clip has its length again (no drift)");
                let l = layer(&s, a);
                assert!(l.layer_time(l.out_point) < media + frame, "{fps} fps: ends {:.4} s into the file", l.layer_time(l.out_point).seconds());
                if fps == 24.0 {
                    assert!((l.layer_time(l.out_point) - media).0.abs() < slack.0, "the file's own end, not a frame past it");
                }
            }
        }
    }
}

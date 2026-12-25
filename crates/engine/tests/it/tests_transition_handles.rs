//! `clip.transition` with Ripple off makes its overlap from the clips' handles and
//! moves nothing (it moved the incoming clip and every later one left: a cut-to-music edit lost
//! its sync); with Ripple on it still moves them.

use std::sync::Arc;

use effectcraft_project::edit_sequence::TransitionKind;
use effectcraft_project::{Footage, FootageKind, Layer, LayerId};
use effectcraft_time::{FrameRate, Tick};
use serde_json::json;

use effectcraft_engine::Session;

/// `*.mp4`: 10 s of picture and sound at 30 fps.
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
            has_audio: true,
            loop_count: 1,
            ..Default::default()
        })
    }
}

const FR: FrameRate = FrameRate::FPS_30;

fn f(n: i64) -> Tick {
    FR.tick_of(n)
}

fn session() -> (Session, u64) {
    let mut s = Session { importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Master", "width": 64, "height": 36, "frameRate": 30, "duration": 60})).unwrap();
    let mp4 = s.execute("file.import", json!({"paths": ["/m/a.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    (s, mp4)
}

/// Butted 1 s clips on V1 at 0, 1, 2, … s, each source 2-3 s (2 s of handle before, 7 s after).
fn butted(s: &mut Session, mp4: u64, n: usize) -> Vec<LayerId> {
    (0..n)
        .map(|i| {
            let r = s.execute("clip.add", json!({"item": mp4, "lane": 0, "time": i as f64, "in": 2.0, "out": 3.0})).unwrap();
            LayerId(r["layer"].as_u64().unwrap())
        })
        .collect()
}

fn layer(s: &Session, id: LayerId) -> Layer {
    s.active_comp().unwrap().layer(id).unwrap().clone()
}

/// Every layer's (id, start time, in, out), and the sequence's length.
fn snapshot(s: &Session) -> (Vec<(LayerId, Tick, Tick, Tick)>, Tick) {
    let c = s.active_comp().unwrap();
    let mut v: Vec<_> = c.layers.iter().map(|l| (l.id, l.start_time, l.in_point, l.out_point)).collect();
    v.sort_by_key(|x| x.0.0);
    (v, c.duration)
}

#[test]
fn ripple_off_a_transition_uses_the_handles_and_moves_nothing_else() {
    let (mut s, mp4) = session();
    let k = butted(&mut s, mp4, 4);
    let (before, end) = snapshot(&s);
    s.execute("clip.transition", json!({"layer": k[1].0, "kind": "dissolve", "length": 0.5})).unwrap();
    // 15 frames centred on the cut at 1 s: 8 from the outgoing clip's tail, 7 from the incoming's head.
    assert_eq!(layer(&s, k[0]).out_point, f(38));
    assert_eq!(layer(&s, k[1]).in_point, f(23));
    assert_eq!(layer(&s, k[1]).clip.unwrap().transition_in.map(|t| t.kind), Some(TransitionKind::Dissolve));
    let (after, end2) = snapshot(&s);
    assert_eq!(end2, end, "the sequence keeps its length");
    for (b, a) in before.iter().zip(&after) {
        assert_eq!((b.0, b.1), (a.0, a.1), "no clip moved (its source timing is the same)");
        if a.0 == k[0] {
            assert_eq!((a.2, a.3), (b.2, f(38)));
        } else if a.0 == k[1] {
            assert_eq!((a.2, a.3), (f(23), b.3));
        } else {
            assert_eq!(a, b, "every other clip is untouched");
        }
    }
    // Every later cut stays where it was put.
    assert_eq!((layer(&s, k[2]).in_point, layer(&s, k[3]).in_point, layer(&s, k[3]).out_point), (f(60), f(90), f(120)));
}

#[test]
fn a_changed_length_or_kind_keeps_the_cut() {
    let (mut s, mp4) = session();
    let k = butted(&mut s, mp4, 3);
    s.execute("clip.transition", json!({"layer": k[1].0, "length": 0.2})).unwrap();
    assert_eq!((layer(&s, k[1]).in_point, layer(&s, k[0]).out_point), (f(27), f(33)), "6 frames centred on 1 s");
    s.execute("clip.transition", json!({"layer": k[1].0, "length": 0.5})).unwrap();
    assert_eq!((layer(&s, k[1]).in_point, layer(&s, k[0]).out_point), (f(23), f(38)), "15 frames centred on 1 s");
    let before = snapshot(&s);
    s.execute("clip.transition", json!({"layer": k[1].0, "kind": "push", "direction": "left"})).unwrap();
    assert_eq!(snapshot(&s), before, "a new kind moves no edge");
    // A shorter one comes back in from both sides, still on the cut.
    s.execute("clip.transition", json!({"layer": k[1].0, "length": 0.2})).unwrap();
    assert_eq!((layer(&s, k[1]).in_point, layer(&s, k[0]).out_point), (f(27), f(33)));
    assert_eq!(layer(&s, k[2]).in_point, f(60));
}

#[test]
fn align_start_and_end_take_one_side_s_handle() {
    let (mut s, mp4) = session();
    let k = butted(&mut s, mp4, 3);
    s.execute("clip.transition", json!({"layer": k[1].0, "length": 0.5, "align": "start"})).unwrap();
    assert_eq!((layer(&s, k[1]).in_point, layer(&s, k[0]).out_point), (f(30), f(45)), "starts at the cut");
    s.execute("clip.transition", json!({"layer": k[2].0, "length": 0.5, "align": "end"})).unwrap();
    assert_eq!((layer(&s, k[2]).in_point, layer(&s, k[1]).out_point), (f(45), f(60)), "ends at the cut");
    assert!(s.execute("clip.transition", json!({"layer": k[2].0, "align": "middle"})).is_err());
}

#[test]
fn without_handles_the_transition_is_refused_and_nothing_moves() {
    let (mut s, mp4) = session();
    // The whole source: no spare frame on either side of the cut at 10 s.
    let a = LayerId(s.execute("clip.add", json!({"item": mp4, "lane": 0, "time": 0.0})).unwrap()["layer"].as_u64().unwrap());
    let b = LayerId(s.execute("clip.add", json!({"item": mp4, "lane": 0, "time": 10.0})).unwrap()["layer"].as_u64().unwrap());
    let before = snapshot(&s);
    let steps = s.history.undo.len();
    let e = s.execute("clip.transition", json!({"layer": b.0, "length": 0.5})).unwrap_err().to_string();
    assert!(e.contains("no spare frames") && e.contains("Ripple"), "{e}");
    assert_eq!(snapshot(&s), before, "nothing moved");
    assert_eq!(s.history.undo.len(), steps, "no undo step");
    assert!(layer(&s, b).clip.unwrap().transition_in.is_none() && layer(&s, a).clip.unwrap().transition_in.is_none());
}

#[test]
fn one_sided_handles_put_the_whole_transition_on_that_side() {
    let (mut s, mp4) = session();
    // The outgoing clip plays its source to the end (no tail); the incoming one starts at 2 s.
    let a = LayerId(s.execute("clip.add", json!({"item": mp4, "lane": 0, "time": 0.0})).unwrap()["layer"].as_u64().unwrap());
    let b = LayerId(s.execute("clip.add", json!({"item": mp4, "lane": 0, "time": 10.0, "in": 2.0, "out": 3.0})).unwrap()["layer"].as_u64().unwrap());
    // Centred on purpose: the outgoing side is short, and it says so.
    let e = s.execute("clip.transition", json!({"layer": b.0, "length": 0.5, "align": "centre"})).unwrap_err().to_string();
    assert!(e.contains("after its end") && !e.contains("before its start"), "{e}");
    s.execute("clip.transition", json!({"layer": b.0, "length": 0.5})).unwrap();
    assert_eq!((layer(&s, b).in_point, layer(&s, a).out_point), (f(285), f(300)), "ends at the cut");
    assert_eq!(layer(&s, b).out_point, f(330));
}

#[test]
fn detached_sound_follows_the_handle_edges() {
    let (mut s, mp4) = session();
    let k = butted(&mut s, mp4, 2);
    let starts: Vec<Tick> = k.iter().map(|id| layer(&s, *id).start_time).collect();
    let snd: Vec<LayerId> =
        k.iter().map(|id| LayerId(s.execute("clip.detachAudio", json!({"layers": [id.0], "keepLink": true})).unwrap()["audio"][0].as_u64().unwrap())).collect();
    s.execute("clip.transition", json!({"layer": k[1].0, "length": 0.5})).unwrap();
    assert_eq!((layer(&s, snd[0]).out_point, layer(&s, snd[1]).in_point), (f(38), f(23)), "the sound parts take the same edges");
    assert!(layer(&s, snd[1]).clip.unwrap().transition_in.is_some(), "and crossfade");
    assert_eq!((layer(&s, k[1]).start_time, layer(&s, snd[1]).start_time), (starts[1], starts[1]), "nothing slid");
}

#[test]
fn ripple_true_moves_the_later_clips_with_ripple_off() {
    let (mut s, mp4) = session();
    let k = butted(&mut s, mp4, 3);
    s.execute("clip.transition", json!({"layer": k[1].0, "length": 0.5, "ripple": true})).unwrap();
    assert_eq!((layer(&s, k[0]).out_point, layer(&s, k[1]).in_point, layer(&s, k[2]).in_point), (f(30), f(15), f(45)));
}

#[test]
fn ripple_on_still_moves_the_later_clips() {
    let (mut s, mp4) = session();
    s.execute("sequence.settings", json!({"ripple": "track"})).unwrap();
    let k = butted(&mut s, mp4, 3);
    s.execute("clip.transition", json!({"layer": k[1].0, "length": 0.5})).unwrap();
    assert_eq!(layer(&s, k[0]).out_point, f(30), "the outgoing clip keeps its end");
    assert_eq!((layer(&s, k[1]).in_point, layer(&s, k[2]).in_point), (f(15), f(45)), "the incoming clip and the later ones move left");
}

/// An off-centre transition (the outgoing clip had no tail) keeps its cut
/// when its length changes, by command or by dragging: it was re-centred on the middle of its
/// overlap, so the cut moved 7 frames early and the outgoing clip lost 5 frames of its end.
#[test]
fn an_off_centre_transition_keeps_its_cut_on_a_new_length() {
    let (mut s, mp4) = session();
    let a = LayerId(s.execute("clip.add", json!({"item": mp4, "lane": 0, "time": 0.0})).unwrap()["layer"].as_u64().unwrap());
    let b = LayerId(s.execute("clip.add", json!({"item": mp4, "lane": 0, "time": 10.0, "in": 2.0, "out": 3.0})).unwrap()["layer"].as_u64().unwrap());
    s.execute("clip.transition", json!({"layer": b.0, "length": 0.5})).unwrap();
    assert_eq!((layer(&s, b).in_point, layer(&s, a).out_point), (f(285), f(300)));
    s.execute("clip.transition", json!({"layer": b.0, "length": 0.2})).unwrap();
    assert_eq!((layer(&s, b).in_point, layer(&s, a).out_point), (f(294), f(300)), "still ends at the cut");
    for (i, len) in [0.3, 0.4, 0.1, 0.5].into_iter().enumerate() {
        s.execute("clip.transition", json!({"layer": b.0, "length": len, "merge": "edit-transition-1"})).unwrap();
        let n = (len * 30.0f64).round() as i64;
        assert_eq!((layer(&s, b).in_point, layer(&s, a).out_point), (f(300 - n), f(300)), "drag step {i}");
    }
    // Removed: the cut is back at 10 s.
    s.execute("clip.transition", json!({"layer": b.0, "remove": true})).unwrap();
    assert_eq!((layer(&s, a).out_point, layer(&s, b).in_point), (f(300), f(300)));
}

/// Add then Remove Transition with Ripple off leaves every edge where it
/// was (the outgoing clip was cut at the incoming in point, 7 frames before the cut of a centred
/// 0.5 s transition), the detached sound's too.
#[test]
fn add_then_remove_leaves_every_edge_as_before() {
    let (mut s, mp4) = session();
    let k = butted(&mut s, mp4, 3);
    for id in &k {
        s.execute("clip.detachAudio", json!({"layers": [id.0], "keepLink": true})).unwrap();
    }
    let before = snapshot(&s);
    s.execute("clip.transition", json!({"layer": k[1].0, "length": 0.5})).unwrap();
    assert_eq!((layer(&s, k[1]).in_point, layer(&s, k[0]).out_point), (f(23), f(38)));
    s.execute("clip.transition", json!({"layer": k[1].0, "remove": true})).unwrap();
    assert_eq!(snapshot(&s), before);
    assert!(layer(&s, k[1]).clip.unwrap().transition_in.is_none());
}

/// A transition made by moving the clips (Ripple on) is still cut at the
/// incoming clip's in point when it is removed.
#[test]
fn a_ripple_transition_is_removed_at_the_incoming_in_point() {
    let (mut s, mp4) = session();
    let k = butted(&mut s, mp4, 3);
    s.execute("clip.transition", json!({"layer": k[1].0, "length": 0.5, "ripple": true})).unwrap();
    assert!(layer(&s, k[1]).clip.unwrap().transition_in.is_some_and(|t| t.cut.is_none()));
    s.execute("clip.transition", json!({"layer": k[1].0, "remove": true})).unwrap();
    assert_eq!((layer(&s, k[0]).out_point, layer(&s, k[1]).in_point, layer(&s, k[2]).in_point), (f(15), f(15), f(45)));
}

// ---- many cuts at once, and the choices when the handles are short

fn shown(s: &Session, id: LayerId, at: Tick) -> f64 {
    let cid = s.active_comp_id().unwrap();
    let c = s.active_comp().unwrap();
    effectcraft_render::EvalCtx::new(&s.project, cid, c, at).source_time(c.layer(id).unwrap()).seconds()
}

#[test]
fn every_selected_cut_gets_a_transition_in_one_undo_step() {
    let (mut s, mp4) = session();
    let k = butted(&mut s, mp4, 5);
    let steps = s.history.undo.len();
    let ids: Vec<u64> = k[1..].iter().map(|l| l.0).collect();
    let r = s.execute("clip.transition", json!({"layers": ids, "length": 0.5, "align": "end"})).unwrap();
    assert_eq!((r["applied"].as_u64(), r["cuts"].as_u64(), r["message"].is_null()), (Some(4), Some(4), true));
    for (i, id) in k[1..].iter().enumerate() {
        assert!(layer(&s, *id).clip.unwrap().transition_in.is_some(), "cut {i}");
        assert_eq!((layer(&s, *id).in_point, layer(&s, k[i]).out_point), (f(30 * (i as i64 + 1) - 15), f(30 * (i as i64 + 1))), "ends at cut {i}");
    }
    assert_eq!(s.history.undo.len(), steps + 1, "one undo step");
    s.execute("edit.undo", json!({})).unwrap();
    assert!(k.iter().all(|id| layer(&s, *id).clip.unwrap().transition_in.is_none()));
    assert_eq!(layer(&s, k[1]).in_point, f(30));
}

#[test]
fn cuts_with_short_handles_are_skipped_and_counted() {
    let (mut s, mp4) = session();
    // Two butted clips with handles, then a pair that uses the whole source (no handles at 10 s / 20 s).
    let k = butted(&mut s, mp4, 2);
    let c = LayerId(s.execute("clip.add", json!({"item": mp4, "lane": 0, "time": 20.0})).unwrap()["layer"].as_u64().unwrap());
    let d = LayerId(s.execute("clip.add", json!({"item": mp4, "lane": 0, "time": 30.0})).unwrap()["layer"].as_u64().unwrap());
    let r = s.execute("clip.transition", json!({"layers": [k[1].0, d.0], "length": 0.5})).unwrap();
    assert_eq!((r["applied"].as_u64(), r["cuts"].as_u64()), (Some(1), Some(2)));
    assert_eq!(r["message"], json!("1 of 2 cuts need longer handles"));
    assert_eq!(r["skipped"], json!([d.0]));
    assert!(layer(&s, k[1]).clip.unwrap().transition_in.is_some() && layer(&s, d).clip.unwrap().transition_in.is_none());
    // Nothing possible at all: the refusal itself.
    let e = s.execute("clip.transition", json!({"layers": [d.0, c.0], "length": 0.5})).unwrap_err().to_string();
    assert!(e.contains("no spare frames"), "{e}");
}

#[test]
fn shorten_to_fit_makes_the_longest_transition_the_handles_allow() {
    let (mut s, mp4) = session();
    // The outgoing clip has 3 spare frames after its out point (the source ends at 10 s), the incoming 2 s before.
    let a = LayerId(s.execute("clip.add", json!({"item": mp4, "lane": 0, "time": 0.0, "in": 8.9, "out": 9.9})).unwrap()["layer"].as_u64().unwrap());
    let b = LayerId(s.execute("clip.add", json!({"item": mp4, "lane": 0, "time": 1.0, "in": 2.0, "out": 3.0})).unwrap()["layer"].as_u64().unwrap());
    let _ = a;
    assert!(s.execute("clip.transition", json!({"layer": b.0, "length": 0.5, "align": "start"})).is_err());
    let others = snapshot(&s).0.into_iter().filter(|x| x.0 != a && x.0 != b).collect::<Vec<_>>();
    s.execute("clip.transition", json!({"layer": b.0, "length": 0.5, "align": "start", "fit": "shorten"})).unwrap();
    let (bi, ao) = (layer(&s, b).in_point, layer(&s, a).out_point);
    assert_eq!((bi, ao), (f(30), f(33)), "starts at the cut and takes the 3 spare frames");
    let after = snapshot(&s).0.into_iter().filter(|x| x.0 != a && x.0 != b).collect::<Vec<_>>();
    assert_eq!(after, others, "no other clip moved");
}

#[test]
fn a_frame_hold_fills_the_missing_frames_of_the_short_side() {
    let (mut s, mp4) = session();
    // The outgoing clip plays the source to its end (10 s): no tail; the incoming one has handles.
    let a = LayerId(s.execute("clip.add", json!({"item": mp4, "lane": 0, "time": 0.0})).unwrap()["layer"].as_u64().unwrap());
    let b = LayerId(s.execute("clip.add", json!({"item": mp4, "lane": 0, "time": 10.0, "in": 2.0, "out": 3.0})).unwrap()["layer"].as_u64().unwrap());
    let c = LayerId(s.execute("clip.add", json!({"item": mp4, "lane": 1, "time": 3.0, "in": 0.0, "out": 1.0})).unwrap()["layer"].as_u64().unwrap());
    let others = snapshot(&s).0.into_iter().filter(|x| x.0 != a && x.0 != b).collect::<Vec<_>>();
    let e = s.execute("clip.transition", json!({"layer": b.0, "length": 0.5, "align": "centre"})).unwrap_err().to_string();
    assert!(e.contains("after its end"), "{e}");
    s.execute("clip.transition", json!({"layer": b.0, "length": 0.5, "align": "centre", "fit": "hold"})).unwrap();
    // 15 frames centred on 10 s: 8 from the outgoing clip's tail (held), 7 from the incoming's head.
    assert_eq!((layer(&s, b).in_point, layer(&s, a).out_point), (f(293), f(308)));
    // The held tail shows the source's last frame; before the overlap the clip plays as it did.
    let last = shown(&s, a, f(299));
    assert!((shown(&s, a, f(307)) - last).abs() < 1e-6, "the last frame holds");
    assert!((shown(&s, a, f(150)) - 5.0).abs() < 1e-3, "and the rest plays as before");
    let after = snapshot(&s).0.into_iter().filter(|x| x.0 != a && x.0 != b).collect::<Vec<_>>();
    assert_eq!(after, others, "no other clip moved");
    let _ = c;
    // Undo takes the hold and the transition together.
    s.execute("edit.undo", json!({})).unwrap();
    assert!(layer(&s, a).props.get("timeRemap").is_none() && layer(&s, a).out_point == f(300));
}

#[test]
fn the_ui_can_send_the_alignment_and_the_fit() {
    let (mut s, mp4) = session();
    let k = butted(&mut s, mp4, 2);
    for bad in [json!({"fit": "stretch"}), json!({"align": "left"})] {
        let mut p = json!({"layer": k[1].0});
        p.as_object_mut().unwrap().extend(bad.as_object().unwrap().clone());
        assert!(s.execute("clip.transition", p).is_err());
    }
}

/// Grouped clips share one link id: a cut's transition used to mark the whole
/// group done, so the other cuts of a selected group got none.
#[test]
fn every_cut_of_a_selected_group_gets_its_transition() {
    let (mut s, mp4) = session();
    let k = butted(&mut s, mp4, 4);
    let ids: Vec<u64> = k[1..].iter().map(|l| l.0).collect();
    s.execute("clip.group", json!({"layers": ids})).unwrap();
    let r = s.execute("clip.transition", json!({"layers": ids, "length": 0.5})).unwrap();
    assert_eq!((r["applied"].as_u64(), r["cuts"].as_u64()), (Some(3), Some(3)), "{r}");
    for id in &k[1..] {
        assert!(layer(&s, *id).clip.unwrap().transition_in.is_some(), "{id:?}");
    }
}

/// A cut whose picture and detached sound are both selected is one cut, also
/// when it is skipped ("2 of 3" for one short cut of two).
#[test]
fn a_skipped_cut_with_its_sound_selected_counts_once() {
    let (mut s, mp4) = session();
    let k = butted(&mut s, mp4, 2);
    let c = LayerId(s.execute("clip.add", json!({"item": mp4, "lane": 0, "time": 20.0})).unwrap()["layer"].as_u64().unwrap());
    let d = LayerId(s.execute("clip.add", json!({"item": mp4, "lane": 0, "time": 30.0})).unwrap()["layer"].as_u64().unwrap());
    s.execute("clip.detachAudio", json!({"layers": [k[0].0, k[1].0, c.0, d.0], "keepLink": true})).unwrap();
    let sound = |s: &Session, v: LayerId| {
        let comp = s.active_comp().unwrap();
        let link = comp.layer(v).unwrap().clip.as_ref().unwrap().link;
        comp.layers.iter().find(|l| l.id != v && l.clip.as_ref().is_some_and(|m| m.link == link)).unwrap().id
    };
    let (k1a, da) = (sound(&s, k[1]), sound(&s, d));
    let r = s.execute("clip.transition", json!({"layers": [k[1].0, k1a.0, d.0, da.0], "length": 0.5})).unwrap();
    assert_eq!((r["applied"].as_u64(), r["cuts"].as_u64()), (Some(1), Some(2)), "{r}");
    assert_eq!(r["message"], json!("1 of 2 cuts need longer handles"));
}

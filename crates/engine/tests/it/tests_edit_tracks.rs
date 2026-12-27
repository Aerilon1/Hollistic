//! Edit mode commands (sequences, clips, tracks, ripple, fades, transitions).

use std::sync::Arc;

use effectcraft_project::edit_sequence::{self, BarKind, RippleMode, TransitionKind};
use effectcraft_project::{Footage, FootageKind, Layer, LayerId};
use effectcraft_time::{FrameRate, Tick};
use serde_json::{Value, json};

use effectcraft_engine::Session;

/// `*.mp4`: 10 s of picture and sound; `*.wav`: 30 s of sound; `*.png`: a still.
struct Media;
impl effectcraft_engine::Importer for Media {
    fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
        let (kind, video, audio, secs) = if path.ends_with(".wav") {
            (FootageKind::Audio, false, true, 30.0)
        } else if path.ends_with(".png") {
            (FootageKind::Still, false, false, 0.0)
        } else if path.ends_with("_silent.mp4") {
            // 10 s of picture only.
            (FootageKind::Video, true, false, 10.0)
        } else {
            (FootageKind::Video, true, true, 10.0)
        };
        // `*_23976.mp4`: 241 frames at 23.976 fps, ending between a 30 fps
        // sequence's frames.
        let (frame_rate, duration) = if path.ends_with("_23976.mp4") {
            (FrameRate::FPS_23_976, FrameRate::FPS_23_976.tick_of(241))
        } else {
            (FrameRate::FPS_30, Tick::from_seconds_f64(secs))
        };
        Ok(Footage {
            path: path.to_string(),
            kind,
            width: 64,
            height: 36,
            frame_rate,
            duration,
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

fn session() -> Session {
    let mut s = Session { importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Master", "width": 64, "height": 36, "frameRate": 30, "duration": 60})).unwrap();
    s
}

fn import(s: &mut Session, path: &str) -> u64 {
    s.execute("file.import", json!({"paths": [path]})).unwrap()["items"][0].as_u64().unwrap()
}

fn add(s: &mut Session, item: u64, lane: u64, time: f64) -> LayerId {
    LayerId(s.execute("clip.add", json!({"item": item, "lane": lane, "time": time})).unwrap()["layer"].as_u64().unwrap())
}

fn layer(s: &Session, id: LayerId) -> Layer {
    s.active_comp().unwrap().layer(id).unwrap().clone()
}

fn span(s: &Session, id: LayerId) -> (Tick, Tick) {
    let l = layer(s, id);
    (l.in_point, l.out_point)
}

fn info(s: &mut Session) -> Value {
    s.execute("sequence.info", json!({})).unwrap()
}

#[test]
fn project_setup_makes_and_opens_a_master_sequence() {
    let s = session();
    let cid = s.active_comp_id().unwrap();
    let c = s.active_comp().unwrap();
    assert!(c.edit.is_some());
    assert_eq!((c.width, c.height, c.duration), (64, 36, t(60.0)));
    assert_eq!(s.project.settings.master, Some(cid));
    assert!(effectcraft_engine::commands::edit_tracks::edit_view(&s));
    // The classic start makes a sequence (every comp is a sequence; shown on
    // its tracks), not the master.
    let mut s2 = Session::default();
    s2.execute("project.setup", json!({"kind": "comp"})).unwrap();
    assert!(s2.active_comp().unwrap().edit.is_some());
    assert!(effectcraft_engine::commands::edit_tracks::edit_view(&s2));
    assert_eq!(s2.project.settings.master, None);
}

#[test]
fn joined_clips_have_a_video_and_an_audio_bar() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let wav = import(&mut s, "/m/music.wav");
    let png = import(&mut s, "/m/still.png");
    let a = add(&mut s, mp4, 0, 0.0);
    let m = add(&mut s, wav, 1, 0.0);
    let p = add(&mut s, png, 1, 0.0);
    let c = s.active_comp().unwrap();
    let lay = edit_sequence::layout(&s.project, c);
    assert_eq!(lay.bar(a, BarKind::Video).map(|b| b.lane), Some(0));
    assert_eq!(lay.bar(a, BarKind::Audio).map(|b| b.lane), Some(0));
    // Audio-only footage dropped on V2 lands on A2.
    assert_eq!(lay.bar(m, BarKind::Video), None);
    assert_eq!(lay.bar(m, BarKind::Audio).map(|b| b.lane), Some(1));
    // Stills get Settings ▸ Import ▸ Still Footage's length (5 s by default) and no audio bar.
    assert_eq!(lay.bar(p, BarKind::Audio), None);
    assert_eq!(span(&s, p).1 - span(&s, p).0, t(s.prefs.import.still_seconds));
    // Stack: V2 above V1, audio-only last.
    let order: Vec<LayerId> = c.layers.iter().map(|l| l.id).collect();
    assert_eq!(order, vec![p, a, m]);
}

#[test]
fn drops_overwrite_without_ripple_and_insert_with_it() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let a = add(&mut s, mp4, 0, 0.0);
    let b = add(&mut s, mp4, 0, 10.0);
    // Overwrite at 4 s: a is cut at 4, b's head is cut at 14.
    let c = add(&mut s, mp4, 0, 4.0);
    assert_eq!(span(&s, a), (t(0.0), t(4.0)));
    assert_eq!(span(&s, c), (t(4.0), t(14.0)));
    assert_eq!(span(&s, b), (t(14.0), t(20.0)));
    // Ripple on: inserting at 2 s splits `a` and pushes everything after by 10 s.
    s.execute("sequence.settings", json!({"ripple": "track"})).unwrap();
    let d = add(&mut s, mp4, 0, 2.0);
    assert_eq!(span(&s, a), (t(0.0), t(2.0)));
    assert_eq!(span(&s, d), (t(2.0), t(12.0)));
    assert_eq!(span(&s, c), (t(14.0), t(24.0)));
    assert_eq!(span(&s, b), (t(24.0), t(30.0)));
    // `a`'s tail is a new clip right after the inserted one.
    let tail = s.active_comp().unwrap().layers.iter().find(|l| l.in_point == t(12.0)).map(|l| l.id).unwrap();
    assert_eq!(span(&s, tail), (t(12.0), t(14.0)));
}

#[test]
fn ripple_delete_closes_gaps_per_track_or_everywhere() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let wav = import(&mut s, "/m/music.wav");
    let a = add(&mut s, mp4, 0, 0.0);
    let b = add(&mut s, mp4, 0, 10.0);
    let m = add(&mut s, wav, 1, 12.0);
    // Ripple off: a plain delete leaves the gap.
    s.execute("clip.delete", json!({"layers": [a.0]})).unwrap();
    assert_eq!(span(&s, b), (t(10.0), t(20.0)));
    s.execute("edit.undo", json!({})).unwrap();
    // Shift+Delete: b moves left on V1/A1, the music on A2 doesn't.
    s.execute("clip.rippleDelete", json!({"layers": [a.0]})).unwrap();
    assert_eq!(span(&s, b), (t(0.0), t(10.0)));
    assert_eq!(span(&s, m), (t(12.0), t(42.0)));
    s.execute("edit.undo", json!({})).unwrap();
    // Ripple All: everything after moves, markers too.
    s.execute("sequence.settings", json!({"ripple": "all"})).unwrap();
    s.edit("marker", None, |p, st| {
        let cid = st.active_comp.unwrap();
        p.comp_mut(cid).unwrap().markers.push(effectcraft_project::Marker { time: t(15.0), ..Default::default() });
        Ok(())
    })
    .unwrap();
    s.execute("clip.delete", json!({"layers": [a.0]})).unwrap();
    assert_eq!(span(&s, b), (t(0.0), t(10.0)));
    assert_eq!(span(&s, m), (t(2.0), t(32.0)));
    assert_eq!(s.active_comp().unwrap().markers[0].time, t(5.0));
}

#[test]
fn trims_respect_neighbours_and_ripple() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let a = add(&mut s, mp4, 0, 0.0);
    let b = add(&mut s, mp4, 0, 12.0);
    // The source is 10 s: the out edge can't grow past it.
    let r = s.execute("clip.trim", json!({"layers": [a.0], "edge": "out", "delta": 5.0})).unwrap();
    assert_eq!(r["delta"].as_f64(), Some(0.0));
    s.execute("clip.trim", json!({"layers": [a.0], "edge": "out", "delta": -4.0})).unwrap();
    assert_eq!(span(&s, a), (t(0.0), t(6.0)));
    // Without ripple, extending stops at the neighbour… b starts at 12, so +4 fits.
    s.execute("clip.trim", json!({"layers": [a.0], "edge": "out", "delta": 4.0})).unwrap();
    assert_eq!(span(&s, a), (t(0.0), t(10.0)));
    assert_eq!(span(&s, b), (t(12.0), t(22.0)));
    // In edge, no ripple: the clip's start moves.
    s.execute("clip.trim", json!({"layers": [b.0], "edge": "in", "delta": 2.0})).unwrap();
    assert_eq!(span(&s, b), (t(14.0), t(22.0)));
    // Ripple: trimming a's in edge keeps a at 0 and pulls b left.
    s.execute("sequence.settings", json!({"ripple": "track"})).unwrap();
    s.execute("clip.trim", json!({"layers": [a.0], "edge": "in", "delta": 3.0})).unwrap();
    let la = layer(&s, a);
    assert_eq!((la.in_point, la.out_point, la.start_time), (t(0.0), t(7.0), t(-3.0)));
    assert_eq!(span(&s, b), (t(11.0), t(19.0)));
}

#[test]
fn split_tails_of_a_detached_pair_stay_linked_to_each_other() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let a = add(&mut s, mp4, 0, 0.0);
    let audio = LayerId(s.execute("clip.detachAudio", json!({"layers": [a.0], "keepLink": true})).unwrap()["audio"][0].as_u64().unwrap());
    let link = layer(&s, a).clip.unwrap().link;
    assert!(link.is_some());
    assert_eq!(layer(&s, audio).clip.unwrap().link, link);
    assert!(!layer(&s, a).switches.audio && !layer(&s, audio).switches.video);
    // Splitting one splits both (link expansion); the tails form their own group.
    s.execute("layer.select", json!({"layers": [a.0]})).unwrap();
    let tails: Vec<LayerId> = s.execute("clip.split", json!({"time": 4.0})).unwrap().as_array().unwrap().iter().map(|v| LayerId(v.as_u64().unwrap())).collect();
    assert_eq!(tails.len(), 2);
    let tl: Vec<Option<u64>> = tails.iter().map(|id| layer(&s, *id).clip.unwrap().link).collect();
    assert!(tl[0].is_some() && tl[0] == tl[1] && tl[0] != link);
    assert_eq!(span(&s, a), (t(0.0), t(4.0)));
    assert_eq!(span(&s, audio), (t(0.0), t(4.0)));
    // Re-link the heads back into one clip.
    s.execute("clip.relink", json!({"layers": [a.0, audio.0]})).unwrap();
    let la = layer(&s, a);
    assert!(la.switches.audio && la.clip.as_ref().unwrap().audio == Some(0));
    assert!(s.active_comp().unwrap().layer(audio).is_none());
}

#[test]
fn dropping_over_a_clip_edge_makes_a_crossfade() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let a = add(&mut s, mp4, 0, 0.0);
    let b = add(&mut s, mp4, 0, 20.0);
    // Drag b to start at 9 s (1 s over a's tail): a crossfade, a untouched.
    s.execute("clip.move", json!({"layers": [b.0], "delta": -11.0, "merge": "drag"})).unwrap();
    s.execute("clip.move", json!({"layers": [b.0], "resolve": true, "merge": "drag"})).unwrap();
    assert_eq!(span(&s, a), (t(0.0), t(10.0)));
    assert_eq!(layer(&s, b).clip.unwrap().transition_in.map(|t| t.kind), Some(TransitionKind::Dissolve));
    // One undo step for the whole drag.
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(span(&s, b), (t(20.0), t(30.0)));
    // Dragging it 6 s over a overwrites a's tail instead.
    s.execute("clip.move", json!({"layers": [b.0], "delta": -16.0, "resolve": true})).unwrap();
    assert_eq!(span(&s, a), (t(0.0), t(4.0)));
    assert!(layer(&s, b).clip.unwrap().transition_in.is_none());
}

#[test]
fn transitions_overlap_adjacent_clips_and_bake() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let a = add(&mut s, mp4, 0, 0.0);
    let b = add(&mut s, mp4, 0, 10.0);
    let c = add(&mut s, mp4, 0, 20.0);
    s.execute("clip.transition", json!({"ripple": true, "layer": b.0, "length": 1.0})).unwrap();
    // b and c move 1 s left so b overlaps a by 1 s.
    assert_eq!(span(&s, b), (t(9.0), t(19.0)));
    assert_eq!(span(&s, c), (t(19.0), t(29.0)));
    let lb = layer(&s, b);
    let op = lb.props.prop(edit_sequence::OPACITY).unwrap();
    assert_eq!(op.keys.len(), 2);
    assert_eq!(layer(&s, a).props.prop(edit_sequence::LEVELS).unwrap().keys.len(), 9);
    // b sits above a in the stack.
    let order: Vec<LayerId> = s.active_comp().unwrap().layers.iter().map(|l| l.id).collect();
    assert!(order.iter().position(|x| *x == b) < order.iter().position(|x| *x == a));
    // Removing it cuts a at b's in point and removes every key it made.
    s.execute("clip.transition", json!({"layer": b.0, "remove": true})).unwrap();
    assert_eq!(span(&s, a), (t(0.0), t(9.0)));
    assert!(layer(&s, b).props.prop(edit_sequence::OPACITY).unwrap().keys.is_empty());
    assert!(layer(&s, a).props.prop(edit_sequence::LEVELS).unwrap().keys.is_empty());
}

#[test]
fn fades_are_keys_that_follow_the_clip() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let a = add(&mut s, mp4, 0, 0.0);
    s.execute("clip.fade", json!({"layers": [a.0], "edge": "out", "length": 2.0, "curve": "linear"})).unwrap();
    let keys = |s: &Session| layer(s, a).props.prop(edit_sequence::OPACITY).unwrap().keys.iter().map(|k| k.time).collect::<Vec<_>>();
    assert_eq!(keys(&s), vec![t(8.0), t(10.0)]);
    // Trim the out edge (plain Layer-view command): the fade follows.
    s.execute("layer.select", json!({"layers": [a.0]})).unwrap();
    s.set_time(t(6.0));
    s.execute("clip.trim", json!({"layers": [a.0], "edge": "out", "delta": -4.0})).unwrap();
    assert_eq!(keys(&s), vec![t(4.0), t(6.0)]);
    // Video-only fade: no level keys.
    assert_eq!(layer(&s, a).props.prop(edit_sequence::LEVELS).unwrap().keys.len(), 9);
    s.execute("clip.fade", json!({"layers": [a.0], "edge": "out", "audio": false})).unwrap();
    assert!(layer(&s, a).props.prop(edit_sequence::LEVELS).unwrap().keys.is_empty());
    s.execute("clip.fade", json!({"layers": [a.0], "edge": "out", "length": 0})).unwrap();
    assert!(keys(&s).is_empty());
}

#[test]
fn track_switches_reach_the_clips() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let a = add(&mut s, mp4, 0, 0.0);
    s.execute("tracks.set", json!({"index": 0, "off": true})).unwrap();
    assert!(!layer(&s, a).switches.video && layer(&s, a).switches.audio);
    s.execute("tracks.set", json!({"index": 0, "audio": true, "locked": true})).unwrap();
    assert!(layer(&s, a).switches.locked);
    // Locked clips don't move.
    assert!(s.execute("clip.move", json!({"layers": [a.0], "delta": 1.0})).is_err());
    s.execute("tracks.set", json!({"index": 0, "off": false})).unwrap();
    s.execute("tracks.set", json!({"index": 0, "audio": true, "locked": false})).unwrap();
    let l = layer(&s, a);
    assert!(l.switches.video && !l.switches.locked);
}

#[test]
fn tracks_can_be_added_and_deleted() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let a = add(&mut s, mp4, 1, 0.0);
    s.execute("tracks.add", json!({"at": 0})).unwrap();
    assert_eq!(layer(&s, a).clip.unwrap().video, Some(2));
    assert!(s.execute("tracks.delete", json!({"index": 2})).is_err());
    s.execute("tracks.delete", json!({"index": 2, "clips": true})).unwrap();
    // The joined clip keeps its audio.
    let l = layer(&s, a);
    assert_eq!(l.clip.as_ref().unwrap().video, None);
    assert!(!l.switches.video);
    assert_eq!(info(&mut s)["videoTracks"].as_array().unwrap().len(), 2);
}

#[test]
fn sequences_grow_and_plain_comps_convert() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    add(&mut s, mp4, 0, 55.0);
    assert_eq!(s.active_comp().unwrap().duration, t(65.0));
    s.execute("comp.new", json!({"name": "Plain"})).unwrap();
    s.execute("sequence.convert", json!({"on": false})).unwrap(); // comp.new makes a sequence; this tests a plain comp
    assert!(!effectcraft_engine::commands::edit_tracks::edit_view(&s));
    s.execute("layer.addItem", json!({"item": mp4})).unwrap();
    s.execute("sequence.convert", json!({})).unwrap(); // What `sequence.view edit` did to a plain comp
    assert!(effectcraft_engine::commands::edit_tracks::edit_view(&s));
    // Its layer shows on a virtual lane until an Edit-mode command stores it.
    assert_eq!(info(&mut s)["clips"][0]["video"]["virtual"], json!(true));
}

#[test]
fn ripple_toggle_and_info() {
    let mut s = session();
    s.execute("sequence.toggleRipple", json!({})).unwrap();
    assert_eq!(s.active_comp().unwrap().edit.as_ref().unwrap().ripple, RippleMode::Track);
    s.execute("sequence.toggleRipple", json!({})).unwrap();
    assert_eq!(s.active_comp().unwrap().edit.as_ref().unwrap().ripple, RippleMode::Off);
    assert_eq!(info(&mut s)["master"], json!(true));
}

#[test]
fn rate_stretch_roll_and_titles() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let a = add(&mut s, mp4, 0, 0.0);
    let b = add(&mut s, mp4, 0, 10.0);
    // Stretch a's out edge to 20 s: half speed, b pushed with ripple on.
    s.execute("sequence.settings", json!({"ripple": "track"})).unwrap();
    s.execute("clip.stretch", json!({"layers": [a.0], "edge": "out", "delta": 10.0})).unwrap();
    let la = layer(&s, a);
    assert_eq!((la.in_point, la.out_point), (t(0.0), t(20.0)));
    assert!((la.stretch - 200.0).abs() < 1e-9);
    assert_eq!(span(&s, b), (t(20.0), t(30.0)));
    // Roll: c keeps 6 s of its source after the cut (overwritten by d), d has none before it.
    s.execute("sequence.settings", json!({"ripple": "off"})).unwrap();
    let c = add(&mut s, mp4, 0, 40.0);
    let d = add(&mut s, mp4, 0, 44.0);
    assert_eq!(span(&s, c), (t(40.0), t(44.0)));
    s.execute("clip.roll", json!({"layers": [c.0], "delta": 2.0})).unwrap();
    assert_eq!(span(&s, c), (t(40.0), t(46.0)));
    assert_eq!(span(&s, d), (t(46.0), t(54.0)));
    // Back past d's source head: clamped at it.
    let r = s.execute("clip.roll", json!({"layers": [c.0], "delta": -5.0})).unwrap();
    assert_eq!(r["delta"].as_f64(), Some(-2.0));
    assert_eq!(span(&s, d), (t(44.0), t(54.0)));
    // A title at 5 s goes on the track above the clip under the playhead.
    s.set_time(t(5.0));
    let r = s.execute("clip.addTitle", json!({"text": "Hello"})).unwrap();
    assert_eq!(r["lane"], json!(1));
    let title = LayerId(r["layer"].as_u64().unwrap());
    assert_eq!(span(&s, title), (t(5.0), t(10.0)));
    // One undo removes it entirely.
    s.execute("edit.undo", json!({})).unwrap();
    assert!(s.active_comp().unwrap().layer(title).is_none());
}

#[test]
fn audio_track_volume_scales_the_mix() {
    let mut s = session();
    let wav = import(&mut s, "/m/music.wav");
    let m = add(&mut s, wav, 0, 0.0);
    let comp = s.active_comp().unwrap().clone();
    let l = layer(&s, m);
    assert_eq!(edit_sequence::track_gain_db(&comp, &l), 0.0);
    s.execute("tracks.set", json!({"audio": true, "index": 0, "gain": -6.0})).unwrap();
    let comp = s.active_comp().unwrap().clone();
    assert_eq!(edit_sequence::track_gain_db(&comp, &layer(&s, m)), -6.0);
    assert!(s.execute("tracks.set", json!({"audio": true, "index": 0, "gain": 99.0})).is_ok());
    assert_eq!(s.active_comp().unwrap().edit.as_ref().unwrap().audio_tracks[0].gain_db, 12.0);
}

// ---- regressions from the review of the first implementation

#[test]
fn close_gap_and_ripple_move_joined_clips_and_linked_audio() {
    let mut s = session();
    s.prefs.import.still_seconds = 5.0;
    let mp4 = import(&mut s, "/m/a.mp4");
    let png = import(&mut s, "/m/still.png");
    let a = add(&mut s, mp4, 0, 0.0);
    let b = add(&mut s, mp4, 0, 15.0);
    // Close Gap on V1 moves the joined clip (picture and sound).
    s.execute("clip.closeGap", json!({"lane": 0, "time": 12.0})).unwrap();
    assert_eq!(span(&s, b), (t(10.0), t(20.0)));
    // A still between a and a detached clip: ripple-deleting it keeps picture and sound together.
    s.execute("clip.delete", json!({"layers": [b.0]})).unwrap();
    let p = add(&mut s, png, 0, 10.0);
    let c = add(&mut s, mp4, 0, 15.0);
    let ca = LayerId(s.execute("clip.detachAudio", json!({"layers": [c.0], "keepLink": true})).unwrap()["audio"][0].as_u64().unwrap());
    s.execute("clip.rippleDelete", json!({"layers": [p.0]})).unwrap();
    assert_eq!(span(&s, c), (t(10.0), t(20.0)));
    assert_eq!(span(&s, ca), (t(10.0), t(20.0)));
    assert_eq!(span(&s, a), (t(0.0), t(10.0)));
}

#[test]
fn ripple_all_never_stacks_clips_on_another_track() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let png = import(&mut s, "/m/still.png");
    s.prefs.import.still_seconds = 2.0;
    let a = add(&mut s, mp4, 0, 0.0);
    let pp = add(&mut s, png, 1, 2.0);
    let q = add(&mut s, png, 1, 5.0);
    let r = add(&mut s, mp4, 0, 10.0);
    s.execute("sequence.settings", json!({"ripple": "all"})).unwrap();
    s.execute("clip.delete", json!({"layers": [a.0]})).unwrap();
    // V2 can only close by 2 s (P started 2 s into the cut); V1 closes by 10 s.
    assert_eq!(span(&s, pp), (t(0.0), t(2.0)));
    assert_eq!(span(&s, q), (t(3.0), t(5.0)));
    assert_eq!(span(&s, r), (t(0.0), t(10.0)));
}

#[test]
fn a_drag_keeps_the_transition_it_passes_over() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let _a = add(&mut s, mp4, 0, 0.0);
    let b = add(&mut s, mp4, 0, 10.0);
    s.execute("clip.transition", json!({"ripple": true, "layer": b.0, "kind": "dip", "length": 1.0})).unwrap();
    // Mid-drag the overlap disappears, then comes back: still a Dip.
    s.execute("clip.move", json!({"layers": [b.0], "delta": 3.0, "merge": "d"})).unwrap();
    s.execute("clip.move", json!({"layers": [b.0], "delta": -3.0, "merge": "d"})).unwrap();
    s.execute("clip.move", json!({"layers": [b.0], "resolve": true, "merge": "d"})).unwrap();
    assert_eq!(layer(&s, b).clip.unwrap().transition_in.map(|t| t.kind), Some(TransitionKind::DipToColour));
    // With Auto Crossfade off, nudging B keeps the crossfade too.
    s.execute("sequence.settings", json!({"autoCrossfade": false})).unwrap();
    s.execute("clip.move", json!({"layers": [b.0], "delta": -0.2, "resolve": true})).unwrap();
    assert!(layer(&s, b).clip.unwrap().transition_in.is_some());
}

#[test]
fn a_still_over_a_joined_clip_cuts_only_its_picture() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let png = import(&mut s, "/m/still.png");
    let a = add(&mut s, mp4, 0, 0.0);
    let p = add(&mut s, png, 0, 3.0);
    // The picture is split around the still; the sound plays on uninterrupted.
    let comp = s.active_comp().unwrap();
    let sound: Vec<&effectcraft_project::Layer> =
        comp.layers.iter().filter(|l| l.source.item().map(|i| i.0) == Some(mp4) && l.clip.as_ref().is_some_and(|c| c.audio.is_some())).collect();
    assert_eq!(sound.len(), 1);
    assert_eq!((sound[0].in_point, sound[0].out_point), (t(0.0), t(10.0)));
    assert_eq!(span(&s, a), (t(0.0), t(3.0)));
    assert!(!layer(&s, a).switches.audio);
    assert_eq!(span(&s, p), (t(3.0), t(8.0)));
}

#[test]
fn agents_cant_make_absurd_track_counts() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let a = add(&mut s, mp4, 0, 0.0);
    // Hollistic: refused, rather than clamped to lane 64 (which made dozens of empty tracks).
    let n = s.active_comp().unwrap().edit.as_ref().unwrap().video_tracks.len();
    assert!(s.execute("clip.move", json!({"layers": [a.0], "lanes": i64::MAX})).is_err());
    assert_eq!(layer(&s, a).clip.unwrap().video, Some(0));
    assert!(s.execute("clip.addTitle", json!({"lane": 60000})).is_err());
    assert_eq!(s.active_comp().unwrap().edit.as_ref().unwrap().video_tracks.len(), n);
}

/// Ripple moves a group (or detached audio) together, by its member's largest
/// shift; an earlier member then moved left by a later member's gap and could land before the
/// sequence start (or on the clip before it). A group now moves only as far as every member can.
#[test]
fn a_ripple_never_pushes_a_grouped_clip_before_the_start() {
    let mut s = session();
    let png = import(&mut s, "/m/still.png");
    let a = add(&mut s, png, 0, 0.0);
    let c = add(&mut s, png, 1, 0.0);
    let b = add(&mut s, png, 1, 5.0);
    s.execute("clip.group", json!({"layers": [a.0, b.0]})).unwrap();
    s.execute("clip.rippleDelete", json!({"layers": [c.0]})).unwrap();
    // `a` can't move left, so its group stays: the gap on V2 stays open.
    assert_eq!(span(&s, a), (t(0.0), t(5.0)));
    assert_eq!(span(&s, b), (t(5.0), t(10.0)));
    s.execute("edit.undo", json!({})).unwrap();
    // With room before `a` (a clip X on V1 ending 2 s before it), the group moves those 2 s.
    s.execute("clip.move", json!({"layers": [a.0, b.0], "delta": 7.0, "resolve": true})).unwrap();
    let x = add(&mut s, png, 0, 0.0);
    let c2 = add(&mut s, png, 1, 5.0);
    assert_eq!((span(&s, a), span(&s, b), span(&s, x), span(&s, c2)), ((t(7.0), t(12.0)), (t(12.0), t(17.0)), (t(0.0), t(5.0)), (t(5.0), t(10.0))));
    s.execute("clip.rippleDelete", json!({"layers": [c2.0]})).unwrap();
    assert_eq!(span(&s, a), (t(5.0), t(10.0)));
    assert_eq!(span(&s, b), (t(10.0), t(15.0)));
    // Detached audio still follows its picture all the way.
    let mp4 = import(&mut s, "/m/a.mp4");
    let v = add(&mut s, mp4, 2, 30.0);
    let d = add(&mut s, mp4, 2, 20.0);
    let audio = s.execute("clip.detachAudio", json!({"layers": [v.0], "keepLink": true})).unwrap()["audio"][0].as_u64().map(LayerId).unwrap();
    s.execute("clip.rippleDelete", json!({"layers": [d.0]})).unwrap();
    assert_eq!(span(&s, v), (t(20.0), t(30.0)));
    assert_eq!(span(&s, audio), (t(20.0), t(30.0)));
}

/// Convert to Composition gives clips back the switches a hidden, muted or locked
/// track had forced (they stayed hidden and locked with no track to explain it).
#[test]
fn converting_back_to_a_comp_restores_the_clips_own_switches() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let a = add(&mut s, mp4, 0, 0.0);
    let b = add(&mut s, mp4, 0, 10.0);
    s.execute("clip.enable", json!({"layers": [b.0], "audio": true, "on": false})).unwrap();
    s.execute("tracks.set", json!({"index": 0, "off": true})).unwrap();
    s.execute("tracks.set", json!({"index": 0, "audio": true, "off": true, "locked": true})).unwrap();
    assert!(!layer(&s, a).switches.video && layer(&s, a).switches.locked);
    s.execute("sequence.convert", json!({"on": false})).unwrap();
    let (la, lb) = (layer(&s, a), layer(&s, b));
    assert!(la.clip.is_none() && s.active_comp().unwrap().edit.is_none());
    assert!(la.switches.video && la.switches.audio && !la.switches.locked);
    // The clip's own mute stays.
    assert!(lb.switches.video && !lb.switches.audio && !lb.switches.locked);
    s.execute("edit.undo", json!({})).unwrap();
    assert!(!layer(&s, a).switches.video && layer(&s, a).switches.locked);
}

/// `sequence.new` names, opens and (only when there is none) makes the master;
/// one undo takes it away.
#[test]
fn new_sequences_get_unique_names_and_the_first_is_master() {
    let mut s = session();
    let master = s.active_comp_id().unwrap();
    let r = s.execute("sequence.new", json!({"width": 1280, "height": 720, "frameRate": 25, "duration": 10})).unwrap();
    let one = effectcraft_project::ItemId(r["comp"].as_u64().unwrap());
    assert_eq!(s.active_comp_id(), Some(one), "opened");
    let c = s.active_comp().unwrap();
    assert!(c.edit.is_some() && (c.width, c.height, c.duration) == (1280, 720, t(10.0)));
    assert_eq!(c.frame_rate, FrameRate::new(25, 1));
    assert_eq!(s.project.settings.master, Some(master), "the master stays");
    let r = s.execute("sequence.new", json!({"open": false})).unwrap();
    let two = effectcraft_project::ItemId(r["comp"].as_u64().unwrap());
    assert_eq!(s.active_comp_id(), Some(one), "not opened");
    let names: Vec<&str> = [one, two].iter().map(|i| s.project.item(*i).unwrap().name.as_str()).collect();
    assert_eq!(names, ["Sequence 1", "Sequence 2"]);
    assert!(s.execute("sequence.new", json!({"frameRate": 0})).is_err());
    s.execute("edit.undo", json!({})).unwrap();
    assert!(s.project.item(two).is_none());
    // With the master gone, the next new sequence becomes the master.
    s.edit("drop master", None, |p, _| {
        p.items.remove(&master);
        Ok(())
    })
    .unwrap();
    let r = s.execute("sequence.new", json!({})).unwrap();
    assert_eq!(s.project.settings.master.map(|m| m.0), r["comp"].as_u64());
}

/// `app.projectSetup` only asks the front end for the Project Setup dialog;
/// `sequence.setMaster` needs a sequence and is undoable.
#[test]
fn project_setup_dialog_and_set_master() {
    let mut s = session();
    let first = s.active_comp_id().unwrap();
    s.drain_events();
    let before = s.project.clone();
    assert_eq!(s.execute("app.projectSetup", json!({})).unwrap(), json!({"frontend": "app.projectSetup"}));
    assert!(s.drain_events().iter().any(|e| matches!(e, effectcraft_engine::Event::Frontend { command, .. } if command == "app.projectSetup")));
    assert!(Arc::ptr_eq(&before, &s.project), "the project is untouched");
    let other = effectcraft_project::ItemId(s.execute("sequence.new", json!({})).unwrap()["comp"].as_u64().unwrap());
    s.execute("sequence.setMaster", json!({})).unwrap();
    assert_eq!(s.project.settings.master, Some(other));
    assert_eq!(info(&mut s)["master"], json!(true));
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(s.project.settings.master, Some(first));
    s.execute("comp.new", json!({"name": "Plain"})).unwrap();
    s.execute("sequence.convert", json!({"on": false})).unwrap(); // comp.new makes a sequence; this tests a plain comp
    assert!(!s.is_enabled("sequence.setMaster"));
    let plain = s.active_comp_id().unwrap();
    assert!(s.execute("sequence.setMaster", json!({"comp": plain.0})).is_err());
}

/// Trim Sequence to Content ends the sequence (and its work area) at the last clip;
/// an empty sequence keeps one frame.
#[test]
fn trim_to_content_ends_at_the_last_clip() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let cid = s.active_comp_id().unwrap();
    s.edit("work area", None, |p, _| {
        p.comp_mut(cid).unwrap().work_area = (t(30.0), t(60.0));
        Ok(())
    })
    .unwrap();
    add(&mut s, mp4, 0, 2.0);
    add(&mut s, mp4, 1, 5.0);
    let r = s.execute("sequence.trimToContent", json!({})).unwrap();
    assert_eq!(r["duration"].as_f64(), Some(15.0));
    let c = s.active_comp().unwrap();
    assert_eq!(c.duration, t(15.0));
    let frame = c.frame_duration();
    assert_eq!(c.work_area, (t(15.0) - frame, t(15.0)), "the work area stays inside");
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(s.active_comp().unwrap().duration, t(60.0));
    // Nothing in it: one frame.
    s.execute("sequence.new", json!({})).unwrap();
    s.execute("sequence.trimToContent", json!({})).unwrap();
    assert_eq!(s.active_comp().unwrap().duration, frame);
}

/// Grouped clips move, trim-select and delete together; ungroup separates them;
/// each is one undo step.
#[test]
fn grouped_clips_move_together_until_ungrouped() {
    let mut s = session();
    let png = import(&mut s, "/m/still.png");
    let a = add(&mut s, png, 0, 0.0);
    let b = add(&mut s, png, 1, 10.0);
    assert!(s.execute("clip.group", json!({"layers": [a.0]})).is_err());
    s.execute("clip.group", json!({"layers": [a.0, b.0]})).unwrap();
    let k = layer(&s, a).clip.unwrap().link;
    assert!(k.is_some() && k == layer(&s, b).clip.unwrap().link);
    s.execute("clip.move", json!({"layers": [a.0], "delta": 2.0})).unwrap();
    assert_eq!((span(&s, a).0, span(&s, b).0), (t(2.0), t(12.0)));
    // Two groups joined into one.
    let c = add(&mut s, png, 2, 20.0);
    let d = add(&mut s, png, 2, 30.0);
    s.execute("clip.group", json!({"layers": [c.0, d.0]})).unwrap();
    s.execute("clip.group", json!({"layers": [a.0, c.0]})).unwrap();
    let links: Vec<Option<u64>> = [a, b, c, d].iter().map(|id| layer(&s, *id).clip.unwrap().link).collect();
    assert!(links.iter().all(|l| l.is_some() && *l == links[0]), "{links:?}");
    s.execute("edit.undo", json!({})).unwrap();
    assert_ne!(layer(&s, a).clip.unwrap().link, layer(&s, c).clip.unwrap().link);
    s.execute("clip.ungroup", json!({"layers": [b.0]})).unwrap();
    assert!(layer(&s, a).clip.unwrap().link.is_none() && layer(&s, b).clip.unwrap().link.is_none());
    s.execute("clip.move", json!({"layers": [a.0], "delta": 1.0})).unwrap();
    assert_eq!((span(&s, a).0, span(&s, b).0), (t(3.0), t(12.0)));
    // A grouped delete takes both; one undo brings both back.
    s.execute("clip.delete", json!({"layers": [c.0]})).unwrap();
    assert!(s.active_comp().unwrap().layer(d).is_none());
    s.execute("edit.undo", json!({})).unwrap();
    assert!(s.active_comp().unwrap().layer(c).is_some() && s.active_comp().unwrap().layer(d).is_some());
}

/// A ripple delete of overlapping clips (a crossfade) closes their union, not the
/// sum of their lengths; trims and stretches never make a clip shorter than a frame.
#[test]
fn overlapping_cuts_close_their_union_and_clips_keep_a_frame() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let a = add(&mut s, mp4, 0, 0.0);
    let b = add(&mut s, mp4, 0, 10.0);
    let c = add(&mut s, mp4, 0, 20.0);
    s.execute("clip.transition", json!({"ripple": true, "layer": b.0, "length": 2.0})).unwrap();
    let (b0, b1) = span(&s, b);
    assert!(b0 < span(&s, a).1, "a and b overlap");
    let c0 = span(&s, c).0;
    s.execute("clip.rippleDelete", json!({"layers": [a.0, b.0]})).unwrap();
    assert_eq!(span(&s, c).0, c0 - b1.max(t(10.0)), "c closes up to 0");
    assert_eq!(span(&s, c).0, t(0.0));
    let frame = s.active_comp().unwrap().frame_duration();
    s.execute("clip.trim", json!({"layers": [c.0], "edge": "out", "delta": -100.0})).unwrap();
    assert_eq!(span(&s, c).1 - span(&s, c).0, frame);
    s.execute("clip.trim", json!({"layers": [c.0], "edge": "in", "delta": 100.0})).unwrap();
    assert_eq!(span(&s, c).1 - span(&s, c).0, frame);
    s.execute("clip.stretch", json!({"layers": [c.0], "edge": "out", "delta": -100.0})).unwrap();
    assert_eq!(span(&s, c).1 - span(&s, c).0, frame);
    assert!(layer(&s, c).stretch > 0.0);
}

/// A group that can't move as far as its track's ripple doesn't get run
/// over by the clips after it on that track.
#[test]
fn a_held_back_group_isnt_overlapped_by_the_clips_after_it() {
    let mut s = session();
    let png = import(&mut s, "/m/still.png");
    let a = add(&mut s, png, 0, 0.0);
    let c = add(&mut s, png, 1, 0.0);
    let b = add(&mut s, png, 1, 5.0);
    let d = add(&mut s, png, 1, 10.0);
    s.execute("clip.group", json!({"layers": [a.0, b.0]})).unwrap();
    s.execute("clip.rippleDelete", json!({"layers": [c.0]})).unwrap();
    let (sb, sd) = (span(&s, b), span(&s, d));
    assert!(sd.0 >= sb.1 || sd.1 <= sb.0, "b {sb:?} and d {sd:?} overlap on V2");
    assert_eq!(span(&s, a), (t(0.0), t(5.0)));
}

// ---------------------------------------------------------------- reaching the Edit view (Chunk E)

/// Chunk E: `sequence.fromFootage` makes a sequence sized, rated and as long as the
/// footage, with the clip on video track 1 (and audio track 1 when it has sound), opened in Edit
/// view, in one undo step.
#[test]
fn sequence_from_footage_is_sized_to_the_item_with_its_clip_on_track_one() {
    let mut s = Session { importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"kind": "comp", "width": 1280, "height": 720, "frameRate": 25, "duration": 5})).unwrap();
    let plain = s.active_comp_id().unwrap();
    let mp4 = import(&mut s, "/m/a.mp4");
    let steps = s.history.undo.len();
    let r = s.execute("sequence.fromFootage", json!({"item": mp4})).unwrap();
    assert_eq!(s.history.undo.len(), steps + 1, "one undo step");
    assert_eq!(s.history.undo.last().map(|(n, _)| n.as_str()), Some("New Timeline from Media"));
    let cid = effectcraft_project::ItemId(r["comp"].as_u64().unwrap());
    assert_eq!(s.active_comp_id(), Some(cid), "opened");
    assert!(effectcraft_engine::commands::edit_tracks::edit_view(&s), "in Edit view");
    let c = s.active_comp().unwrap();
    assert_eq!((c.width, c.height, c.frame_rate, c.duration), (64, 36, FrameRate::FPS_30, t(10.0)));
    assert!(c.edit.is_some());
    assert_eq!(s.project.item(cid).unwrap().name, "a");
    assert_eq!(c.layers.len(), 1);
    let l = layer(&s, LayerId(r["layer"].as_u64().unwrap()));
    let clip = l.clip.as_ref().unwrap();
    assert_eq!((clip.video, clip.audio), (Some(0), Some(0)), "picture on video track 1, sound on audio track 1");
    assert_eq!((l.in_point, l.out_point), (Tick::ZERO, t(10.0)));
    assert_eq!(s.state.selected_layers, vec![l.id]);
    // Undo takes the sequence away; the plain comp is still there.
    s.execute("edit.undo", json!({})).unwrap();
    assert!(s.project.item(cid).is_none());
    assert!(s.project.comp(plain).is_some());
    // Redo brings it back whole.
    s.execute("edit.redo", json!({})).unwrap();
    assert_eq!(s.project.comp(cid).unwrap().layers.len(), 1);
}

/// Chunk E: sound only, a still, the project selection, and what can't be a clip.
#[test]
fn sequence_from_footage_handles_sound_stills_and_refusals() {
    let mut s = Session { importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"width": 1280, "height": 720, "frameRate": 25, "duration": 5})).unwrap();
    let wav = import(&mut s, "/m/a.wav");
    let png = import(&mut s, "/m/a.png");
    // Sound only: 1920×1080 at the default rate, as long as the file, on audio track 1 only.
    let r = s.execute("sequence.fromFootage", json!({"item": wav})).unwrap();
    let c = s.active_comp().unwrap();
    assert_eq!((c.width, c.height, c.frame_rate, c.duration), (1920, 1080, FrameRate::FPS_30, t(30.0)));
    let clip = layer(&s, LayerId(r["layer"].as_u64().unwrap())).clip.unwrap();
    assert_eq!((clip.video, clip.audio), (None, Some(0)));
    // A still takes Settings ▸ Import ▸ Still Footage's length and has no sound.
    let still = s.prefs.import.still_seconds;
    let r = s.execute("sequence.fromFootage", json!({"item": png})).unwrap();
    let c = s.active_comp().unwrap();
    assert_eq!((c.width, c.height), (64, 36));
    assert_eq!(c.duration, FrameRate::FPS_30.snap_nearest(t(still)));
    let clip = layer(&s, LayerId(r["layer"].as_u64().unwrap())).clip.unwrap();
    assert_eq!((clip.video, clip.audio), (Some(0), None));
    // No `item`: the first selected one that isn't a folder.
    s.state.project_selection = vec![effectcraft_project::ItemId(png)];
    s.execute("sequence.fromFootage", json!({})).unwrap();
    assert_eq!(s.active_comp().unwrap().layers.len(), 1);
    // Nothing selected, a missing item and a folder change nothing.
    s.execute("project.newFolder", json!({})).unwrap();
    let folder = s.project.items.values().find(|i| i.is_folder()).map(|i| i.id.0).unwrap();
    s.state.project_selection.clear();
    let before = s.project.clone();
    let n = s.history.undo.len();
    assert!(s.execute("sequence.fromFootage", json!({})).is_err());
    assert!(s.execute("sequence.fromFootage", json!({"item": 9999})).is_err());
    assert!(s.execute("sequence.fromFootage", json!({"item": folder})).is_err());
    assert!(Arc::ptr_eq(&before, &s.project) || *s.project == *before);
    assert_eq!(s.history.undo.len(), n);
}

/// `sequence.fromFootage {items}`: one sequence sized by the first clip-able item,
/// every item (data files and folders left out) end to end in the given order, one undo step.
#[test]
fn sequence_from_footage_takes_several_items_end_to_end() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let wav = import(&mut s, "/m/a.wav");
    let png = import(&mut s, "/m/a.png");
    s.execute("project.newFolder", json!({})).unwrap();
    let folder = s.project.items.values().find(|i| i.is_folder()).map(|i| i.id.0).unwrap();
    let steps = s.history.undo.len();
    let r = s.execute("sequence.fromFootage", json!({"item": png, "items": [folder, mp4, wav, png]})).unwrap();
    assert_eq!(s.history.undo.len(), steps + 1, "one undo step");
    let cid = effectcraft_project::ItemId(r["comp"].as_u64().unwrap());
    let c = s.project.comp(cid).unwrap();
    assert_eq!((c.width, c.height), (64, 36), "sized by the first item that can be a clip");
    let mut spans: Vec<(u64, Tick, Tick)> = c.layers.iter().filter_map(|l| l.source.item().map(|i| (i.0, l.in_point, l.out_point))).collect();
    spans.sort_by_key(|x| x.1);
    assert_eq!(spans.iter().map(|x| x.0).collect::<Vec<_>>(), vec![mp4, wav, png]);
    assert_eq!(spans[0].1, Tick::ZERO);
    assert_eq!(spans[1].1, spans[0].2, "butted");
    assert_eq!(spans[2].1, spans[1].2, "butted");
}

/// A bar whose position follows the footage time (so a time remap shows in the picture).
struct Bar;
impl effectcraft_engine::render::FootageSource for Bar {
    fn frame(&self, _: effectcraft_project::ItemId, f: &Footage, t: Tick) -> Option<Arc<effectcraft_engine::render::Image>> {
        let mut img = effectcraft_engine::render::Image::filled(f.width, f.height, [0.1, 0.1, 0.1, 1.0]);
        let x0 = ((t.seconds() * 16.0) as u32).min(f.width.saturating_sub(8));
        for y in 4..30 {
            for x in x0..x0 + 8 {
                img.data[(y * f.width + x) as usize] = [0.9, 0.6, 0.2, 1.0];
            }
        }
        Some(Arc::new(img))
    }
}

/// Chunk E: converting a plain comp to a sequence and back (what the removed
/// Edit | Layers switch did) must leave the picture and every layer's timing as it was, for a
/// comp with a time-remapped layer, an effect and a parented layer.
#[test]
fn edit_then_layers_round_trip_changes_neither_the_picture_nor_the_timing() {
    use effectcraft_color::Label;
    use effectcraft_project::{ItemKind, LayerSource, Solid, build};
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Plain", "width": 64, "height": 36, "frameRate": 24, "duration": 4})).unwrap();
    s.execute("sequence.convert", json!({"on": false})).unwrap(); // comp.new makes a sequence; this tests a plain comp
    let cid = s.active_comp_id().unwrap();
    s.footage = Arc::new(Bar);
    let clip = s
        .edit("setup", None, |p, _| {
            let f = Footage {
                path: "bar.mov".into(),
                kind: FootageKind::Video,
                width: 64,
                height: 36,
                frame_rate: FrameRate::FPS_24,
                duration: t(4.0),
                has_video: true,
                ..Default::default()
            };
            let item = p.add_item("bar", Label::Aqua, None, ItemKind::Footage(f));
            let red = p.add_item("red", Label::Red, None, ItemKind::Solid(Solid { color: [0.8, 0.1, 0.1], width: 12, height: 12, pixel_aspect: 1.0 }));
            let comp = p.comp(cid).unwrap().clone();
            let mut a = build::layer(p, &comp, "bar", LayerSource::Footage { item }, (64, 36), Some(t(4.0)));
            a.in_point = t(0.25);
            a.out_point = t(3.5);
            let a_id = a.id;
            let mut b = build::layer(p, &comp, "red", LayerSource::Solid { item: red }, (12, 12), Some(t(3.0)));
            b.start_time = t(0.5);
            b.in_point = t(0.5);
            b.out_point = t(3.0);
            b.parent = Some(a_id);
            let c = p.comp_mut(cid).unwrap();
            c.layers.insert(0, a);
            c.layers.insert(0, b);
            Ok(a_id)
        })
        .unwrap();
    // Time remap (eased, so source time is not the layer time), a blur on the footage.
    s.execute("layer.enableTimeRemap", json!({"layers": [clip.0], "value": true})).unwrap();
    let remap = s.project.comp(cid).unwrap().layer(clip).unwrap().props.get("timeRemap").unwrap().clone();
    s.state.selected_keys = remap.keys.iter().map(|k| effectcraft_engine::KeyRef { layer: clip, prop: remap.uid, time: k.time }).collect();
    s.execute("keys.easePreset", json!({"bezier": "cubic-bezier(0.4, 0, 0.2, 1)"})).unwrap();
    s.execute("effect.apply", json!({"layers": [clip.0], "effect": "Gaussian Blur"})).unwrap();
    let times = [0.3, 0.9, 1.7, 2.6, 3.4];
    let render = |s: &Session| times.map(|x| s.render(cid, t(x), Default::default()));
    let (layers_before, pic_before) = (s.project.comp(cid).unwrap().layers.clone(), render(&s));
    assert!(pic_before[0] != pic_before[4], "the pictures differ over time (so the test sees a change)");
    for round in 0..2 {
        s.execute("sequence.convert", json!({})).unwrap();
        assert!(effectcraft_engine::commands::edit_tracks::edit_view(&s), "round {round}: a sequence");
        assert!(render(&s) == pic_before, "round {round}: the same frames as a sequence");
        s.execute("sequence.convert", json!({"on": false})).unwrap();
        assert!(!effectcraft_engine::commands::edit_tracks::edit_view(&s), "round {round}: a plain comp again");
        let c = s.project.comp(cid).unwrap();
        assert_eq!(c.layers, layers_before, "round {round}: every layer (timing, remap, parent, effects) is as it was");
        assert!(render(&s) == pic_before, "round {round}: the rendered frames are identical");
    }
}

/// A plain composition like a real retime job, top to bottom: an adjustment layer (Invert), a
/// hidden matte layer, an inverted copy of the footage matted by it (time remapped), a hidden
/// depth layer parented to the footage, the footage (time remapped, eased; frame blending; Camera
/// Lens Blur driven by the depth layer), a second adjustment layer (blur), and two backgrounds
/// one after the other, the second running past the composition's end.
fn retime_comp() -> (Session, effectcraft_project::ItemId, Vec<(&'static str, LayerId)>) {
    use effectcraft_color::Label;
    use effectcraft_project::{ItemKind, LayerSource, MatteKind, Project, Solid, TrackMatte, build};
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Plain", "width": 64, "height": 36, "frameRate": 24, "duration": 6})).unwrap();
    s.execute("sequence.convert", json!({"on": false})).unwrap(); // comp.new makes a sequence; this tests a plain comp
    let cid = s.active_comp_id().unwrap();
    s.footage = Arc::new(Bar);
    let names = s
        .edit("setup", None, |p, _| {
            let f = Footage {
                path: "bar.mov".into(),
                kind: FootageKind::Video,
                width: 64,
                height: 36,
                frame_rate: FrameRate::FPS_24,
                duration: t(6.0),
                has_video: true,
                has_audio: true,
                ..Default::default()
            };
            let item = p.add_item("bar", Label::Aqua, None, ItemKind::Footage(f));
            let solid = |p: &mut Project, n: &str, color: [f32; 3], width: u32, height: u32| {
                p.add_item(n, Label::Red, None, ItemKind::Solid(Solid { color, width, height, pixel_aspect: 1.0 }))
            };
            let white = solid(p, "white", [1.0, 1.0, 1.0], 64, 36);
            let mask_i = solid(p, "mask", [1.0, 1.0, 1.0], 30, 20);
            let depth_i = solid(p, "depth", [0.5, 0.5, 0.5], 64, 36);
            let bg_i = solid(p, "bg", [0.1, 0.2, 0.8], 64, 36);
            let bg2_i = solid(p, "bg2", [0.1, 0.8, 0.2], 64, 36);
            let comp = p.comp(cid).unwrap().clone();
            let mut grade = build::layer(p, &comp, "Grade", LayerSource::Solid { item: white }, (64, 36), Some(t(6.0)));
            grade.switches.adjustment = true;
            let mut mask = build::layer(p, &comp, "Mask", LayerSource::Solid { item: mask_i }, (30, 20), Some(t(6.0)));
            mask.switches.video = false;
            let mut chars = build::layer(p, &comp, "Chars", LayerSource::Footage { item }, (64, 36), Some(t(6.0)));
            (chars.in_point, chars.out_point) = (t(0.25), t(5.5));
            chars.track_matte = Some(TrackMatte { layer: mask.id, kind: MatteKind::Alpha });
            let mut depth = build::layer(p, &comp, "Depth", LayerSource::Solid { item: depth_i }, (64, 36), Some(t(6.0)));
            depth.switches.video = false;
            let mut foot = build::layer(p, &comp, "Footage", LayerSource::Footage { item }, (64, 36), Some(t(6.0)));
            (foot.in_point, foot.out_point) = (t(0.25), t(5.5));
            foot.switches.frame_blend = effectcraft_project::FrameBlend::FrameMix;
            depth.parent = Some(foot.id);
            let mut fix = build::layer(p, &comp, "Fix", LayerSource::Solid { item: white }, (64, 36), Some(t(6.0)));
            fix.switches.adjustment = true;
            let mut bg = build::layer(p, &comp, "BG", LayerSource::Solid { item: bg_i }, (64, 36), Some(t(6.0)));
            bg.out_point = t(3.0);
            let mut bg2 = build::layer(p, &comp, "BG2", LayerSource::Solid { item: bg2_i }, (64, 36), Some(t(8.0)));
            (bg2.in_point, bg2.out_point) = (t(3.0), t(8.0));
            let names = vec![
                ("Grade", grade.id),
                ("Mask", mask.id),
                ("Chars", chars.id),
                ("Depth", depth.id),
                ("Footage", foot.id),
                ("Fix", fix.id),
                ("BG", bg.id),
                ("BG2", bg2.id),
            ];
            p.comp_mut(cid).unwrap().layers = vec![grade, mask, chars, depth, foot, fix, bg, bg2].into();
            Ok(names)
        })
        .unwrap();
    let id = |n: &str| names.iter().find(|(m, _)| *m == n).unwrap().1;
    for l in [id("Footage"), id("Chars")] {
        s.execute("layer.enableTimeRemap", json!({"layers": [l.0], "value": true})).unwrap();
        let remap = s.project.comp(cid).unwrap().layer(l).unwrap().props.get("timeRemap").unwrap().clone();
        s.state.selected_keys = remap.keys.iter().map(|k| effectcraft_engine::KeyRef { layer: l, prop: remap.uid, time: k.time }).collect();
        s.execute("keys.easePreset", json!({"bezier": "cubic-bezier(0.4, 0, 0.2, 1)"})).unwrap();
    }
    s.execute("effect.apply", json!({"layers": [id("Grade").0], "effect": "Invert"})).unwrap();
    s.execute("effect.apply", json!({"layers": [id("Chars").0], "effect": "Invert"})).unwrap();
    s.execute("effect.apply", json!({"layers": [id("Fix").0], "effect": "Gaussian Blur"})).unwrap();
    s.execute("prop.set", json!({"layer": id("Fix").0, "path": "effects/#1/blurriness", "value": 3})).unwrap();
    s.execute("effect.apply", json!({"layers": [id("Footage").0], "effect": "Camera Lens Blur"})).unwrap();
    s.execute("prop.set", json!({"layer": id("Footage").0, "path": "effects/#1/blurMap/blurMapLayer", "value": id("Depth").0})).unwrap();
    s.state.selected_layers.clear();
    s.state.selected_keys.clear();
    (s, cid, names)
}

/// Chunk E review: a composition switched to Edit view keeps compositing as it did
/// through typical Edit-view commands: layers that overlap keep their stacking order (the
/// adjustment layers keep what they cover), parents, track mattes, time remap keys, effects and
/// their layer references survive, Add Track / Tidy / a split change no frame, and a layer
/// that already ran past the end doesn't lengthen the composition. Each command is undone
/// before the next.
#[test]
fn a_converted_composition_composites_the_same_through_edit_view_commands() {
    let (mut s, cid, names) = retime_comp();
    let id = |n: &str| names.iter().find(|(m, _)| *m == n).unwrap().1;
    let times = [0.5, 1.5, 2.5, 3.5, 4.5, 5.25];
    let render = |s: &Session| times.map(|x| s.render(cid, t(x), Default::default()));
    let pic0 = render(&s);
    let comp0 = s.project.comp(cid).unwrap().clone();
    s.execute("sequence.convert", json!({})).unwrap();
    assert!(render(&s) == pic0, "the conversion itself changes nothing");
    // (command, params, frames expected unchanged)
    let all = [true; 6];
    let gestures: Vec<(&str, Value, [bool; 6])> = vec![
        ("tracks.add", json!({}), all),
        ("tracks.add", json!({"at": 0}), all),
        ("sequence.tidy", json!({}), all),
        ("clip.trim", json!({"layers": [id("BG2").0], "edge": "out", "delta": -0.5}), all),
        ("clip.trim", json!({"layers": [id("Footage").0], "edge": "out", "delta": -0.5}), [true, true, true, true, true, false]),
        ("clip.move", json!({"layers": [id("Mask").0], "lanes": 1, "resolve": true}), all),
        ("clip.move", json!({"layers": [id("Footage").0], "delta": 0.5, "resolve": true}), [false, false, false, true, true, true]),
        ("clip.split", json!({"time": 2.0}), all),
        ("clip.delete", json!({"layers": [id("BG").0], "ripple": true}), [false, false, false, true, true, false]),
    ];
    for (cmd, p, same) in gestures {
        s.execute(cmd, p.clone()).unwrap();
        let c = s.project.comp(cid).unwrap().clone();
        let pic = render(&s);
        let got: Vec<bool> = pic.iter().zip(pic0.iter()).map(|(a, b)| a == b).collect();
        assert_eq!(got, same, "{cmd} {p}: frames at {times:?} unchanged");
        assert_eq!(c.duration, comp0.duration, "{cmd} {p}: BG2 already ran past the end; the composition keeps its length");
        // Every pair of layers that overlap in time, before and after, keeps its order.
        let pos = |c: &effectcraft_project::Comp, l: LayerId| c.layers.iter().position(|x| x.id == l);
        for a in &comp0.layers {
            for b in &comp0.layers {
                let (Some(na), Some(nb)) = (c.layer(a.id), c.layer(b.id)) else { continue };
                if a.id != b.id && edit_sequence_overlap(a, b) && edit_sequence_overlap(na, nb) {
                    assert_eq!(pos(&c, a.id) < pos(&c, b.id), pos(&comp0, a.id) < pos(&comp0, b.id), "{cmd} {p}: {} / {} order", a.name, b.name);
                }
            }
        }
        for l in &c.layers {
            let o = comp0.layer(l.id).or_else(|| comp0.layers.iter().find(|o| o.name == l.name)).unwrap();
            assert_eq!(l.props.get("timeRemap").map(|p| &p.keys), o.props.get("timeRemap").map(|p| &p.keys), "{cmd} {p}: {} remap", l.name);
            assert_eq!(l.props.get("effects"), o.props.get("effects"), "{cmd} {p}: {} effects", l.name);
            assert_eq!(
                (l.switches.video, l.switches.audio, l.switches.adjustment, l.switches.frame_blend),
                (o.switches.video, o.switches.audio, o.switches.adjustment, o.switches.frame_blend),
                "{cmd} {p}: {} switches",
                l.name
            );
            // A split piece's parent / matte is the same-named layer's piece that covers it.
            let named = |r: Option<LayerId>| r.and_then(|r| c.layer(r)).map(|r| r.name.clone());
            let named0 = |r: Option<LayerId>| r.and_then(|r| comp0.layer(r)).map(|r| r.name.clone());
            assert_eq!(named(l.parent), named0(o.parent), "{cmd} {p}: {} parent", l.name);
            assert_eq!(named(l.track_matte.map(|m| m.layer)), named0(o.track_matte.map(|m| m.layer)), "{cmd} {p}: {} matte", l.name);
            if let Some(m) = l.track_matte.and_then(|m| c.layer(m.layer)) {
                assert!(m.in_point <= l.in_point && m.out_point >= l.out_point, "{cmd} {p}: {}'s matte covers it", l.name);
            }
        }
        s.execute("edit.undo", json!({})).unwrap();
        assert!(render(&s) == pic0, "{cmd}: undone");
    }
    // Add Track on top goes above the clips the conversion placed (not between them).
    let r = s.execute("tracks.add", json!({})).unwrap();
    let top = r["index"].as_u64().unwrap() as u16;
    let c = s.project.comp(cid).unwrap();
    assert!(c.layers.iter().filter_map(|l| l.clip.as_ref()?.video).all(|v| v < top), "the new track {top} is the top one");
    assert_eq!(c.edit.as_ref().unwrap().video_tracks.len(), top as usize + 1);
    assert!(render(&s) == pic0, "the same picture");
}

fn edit_sequence_overlap(a: &Layer, b: &Layer) -> bool {
    a.in_point < b.out_point && b.in_point < a.out_point
}

/// Chunk E review: New Sequence from Footage of a composition keeps its whole name, and
/// footage that has no size or pixel aspect yet (missing, a placeholder) gets a usable sequence.
#[test]
fn sequence_from_footage_of_a_comp_and_of_unprobed_footage() {
    use effectcraft_color::Label;
    use effectcraft_project::ItemKind;
    let mut s = session();
    s.execute("comp.new", json!({"name": "Shot 1.5", "width": 48, "height": 20, "frameRate": 25, "duration": 3})).unwrap();
    let shot = s.active_comp_id().unwrap();
    let r = s.execute("sequence.fromFootage", json!({"item": shot.0})).unwrap();
    let cid = effectcraft_project::ItemId(r["comp"].as_u64().unwrap());
    assert_eq!(s.project.item(cid).unwrap().name, "Shot 1.5 2", "the whole name, numbered");
    let c = s.project.comp(cid).unwrap();
    assert_eq!((c.width, c.height, c.frame_rate, c.duration), (48, 20, FrameRate::new(25, 1), t(3.0)));
    let ghost = s
        .edit("ghost", None, |p, _| {
            let f = Footage {
                path: "gone.mov".into(),
                kind: FootageKind::Video,
                has_video: true,
                width: 0,
                height: 0,
                pixel_aspect: 0.0,
                duration: t(2.0),
                ..Default::default()
            };
            Ok(p.add_item("gone.mov", Label::Aqua, None, ItemKind::Footage(f)))
        })
        .unwrap();
    let r = s.execute("sequence.fromFootage", json!({"item": ghost.0})).unwrap();
    let c = s.project.comp(effectcraft_project::ItemId(r["comp"].as_u64().unwrap())).unwrap();
    assert_eq!((c.width, c.height, c.pixel_aspect), (1920, 1080, 1.0));
}

/// End in a sequence goes to its last clip's last frame first (the sequence keeps the
/// empty tail of its set-up length), then on to the sequence's own end; Home goes to the start.
#[test]
fn end_goes_to_the_last_clip_then_the_sequence_end() {
    let mut s = session();
    let v = import(&mut s, "a.mp4");
    add(&mut s, v, 0, 0.0);
    add(&mut s, v, 0, 10.0);
    let fd = s.active_comp().unwrap().frame_duration();
    s.execute("time.end", json!({})).unwrap();
    assert_eq!(s.time(), t(20.0) - fd);
    s.execute("time.end", json!({})).unwrap();
    assert_eq!(s.time(), t(60.0) - fd);
    s.execute("time.start", json!({})).unwrap();
    assert_eq!(s.time(), Tick::ZERO);
}

/// A last clip ending between frames (footage of another rate, audio): End lands on the
/// frame that still shows it, and a second End goes on to the sequence end instead of landing
/// on that frame again.
#[test]
fn end_steps_past_a_last_clip_ending_between_frames() {
    let mut s = session();
    let v = import(&mut s, "a.mp4");
    let id = add(&mut s, v, 0, 0.0);
    let cid = s.active_comp_id().unwrap();
    Arc::make_mut(&mut s.project).comp_mut(cid).unwrap().layer_mut(id).unwrap().out_point = t(9.98);
    let fd = s.active_comp().unwrap().frame_duration();
    s.execute("time.end", json!({})).unwrap();
    assert_eq!(s.time(), FrameRate::FPS_30.tick_of(299), "the frame showing the clip's end");
    s.execute("time.end", json!({})).unwrap();
    assert_eq!(s.time(), t(60.0) - fd, "on to the sequence end");
}

// ---- Edit-mode bugs (2026-10-12)

fn detach(s: &mut Session, id: LayerId) -> LayerId {
    LayerId(s.execute("clip.detachAudio", json!({"layers": [id.0], "keepLink": true})).unwrap()["audio"][0].as_u64().unwrap())
}

fn video_lane(s: &Session, id: LayerId) -> Option<u16> {
    layer(s, id).clip.and_then(|c| c.video)
}

/// A transition on a linked clip (detached audio) touching the clip before it moved
/// nothing: the clip before it held the group back as an obstacle.
#[test]
fn a_transition_on_a_detached_clip_makes_its_overlap() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let a = add(&mut s, mp4, 0, 0.0);
    let b = add(&mut s, mp4, 0, 10.0);
    let ba = detach(&mut s, b);
    let aa = detach(&mut s, a);
    s.execute("clip.transition", json!({"ripple": true, "layer": b.0, "length": 1.0})).unwrap();
    assert_eq!(span(&s, b), (t(9.0), t(19.0)));
    assert_eq!(span(&s, ba), (t(9.0), t(19.0)));
    assert_eq!((span(&s, a), span(&s, aa)), ((t(0.0), t(10.0)), (t(0.0), t(10.0))));
    assert!(layer(&s, b).clip.unwrap().transition_in.is_some());
}

/// A rate stretch stops at the clips around it (ripple off) and at the start, and
/// within the speed limit (past it the clip grew while its speed stayed).
#[test]
fn rate_stretch_stops_at_neighbours_the_start_and_the_speed_limit() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let a = add(&mut s, mp4, 0, 2.0);
    let _b = add(&mut s, mp4, 0, 15.0);
    s.execute("clip.stretch", json!({"layers": [a.0], "edge": "out", "delta": 10.0})).unwrap();
    assert_eq!(span(&s, a), (t(2.0), t(15.0)));
    s.execute("edit.undo", json!({})).unwrap();
    s.execute("clip.stretch", json!({"layers": [a.0], "edge": "in", "delta": -5.0})).unwrap();
    assert_eq!(span(&s, a), (t(0.0), t(12.0)));
    // Already at 5000 %: it can only get twice as long.
    let c = add(&mut s, mp4, 1, 30.0);
    let cid = s.active_comp_id().unwrap();
    Arc::make_mut(&mut s.project).comp_mut(cid).unwrap().layer_mut(c).unwrap().stretch = 5000.0;
    s.execute("clip.stretch", json!({"layers": [c.0], "edge": "out", "delta": 100.0})).unwrap();
    let lc = layer(&s, c);
    assert_eq!((lc.in_point, lc.out_point), (t(30.0), t(50.0)));
    assert!((lc.stretch - 10_000.0).abs() < 1e-6, "{}", lc.stretch);
}

/// An in-edge trim without ripple stops at the start, and inside the clip it
/// crossfades with (it ran over the whole earlier clip).
#[test]
fn in_edge_trims_stop_at_the_start_and_inside_a_crossfade() {
    let mut s = session();
    s.prefs.import.still_seconds = 5.0;
    let png = import(&mut s, "/m/still.png");
    let p = add(&mut s, png, 0, 2.0);
    s.execute("clip.trim", json!({"layers": [p.0], "edge": "in", "delta": -5.0})).unwrap();
    assert_eq!(span(&s, p), (t(0.0), t(7.0)));
    let _a = add(&mut s, png, 1, 10.0);
    let b = add(&mut s, png, 1, 15.0);
    s.execute("clip.transition", json!({"ripple": true, "layer": b.0, "length": 1.0})).unwrap();
    assert_eq!(span(&s, b), (t(14.0), t(19.0)));
    s.execute("clip.trim", json!({"layers": [b.0], "edge": "in", "delta": -10.0})).unwrap();
    let fd = s.active_comp().unwrap().frame_duration();
    assert_eq!(span(&s, b).0, t(10.0) + fd);
    assert!(layer(&s, b).clip.unwrap().transition_in.is_some());
}

/// Detach Audio and a still dropped over a joined clip's picture kept the parts
/// linked to each other but took them out of the clip's group.
#[test]
fn detaching_or_covering_a_grouped_clip_keeps_its_group() {
    let mut s = session();
    s.prefs.import.still_seconds = 2.0;
    let mp4 = import(&mut s, "/m/a.mp4");
    let png = import(&mut s, "/m/still.png");
    let link = |s: &Session, id: LayerId| layer(s, id).clip.unwrap().link;
    let a = add(&mut s, mp4, 0, 0.0);
    let q = add(&mut s, png, 1, 20.0);
    s.execute("clip.group", json!({"layers": [a.0, q.0]})).unwrap();
    let aa = detach(&mut s, a);
    assert!(link(&s, a).is_some());
    assert_eq!((link(&s, aa), link(&s, q)), (link(&s, a), link(&s, a)));
    s.execute("clip.move", json!({"layers": [q.0], "delta": 1.0})).unwrap();
    assert_eq!((span(&s, a), span(&s, aa)), ((t(1.0), t(11.0)), (t(1.0), t(11.0))));
    // A still over another grouped clip's picture: picture pieces and sound stay in the group.
    let b = add(&mut s, mp4, 0, 30.0);
    let r = add(&mut s, png, 1, 50.0);
    s.execute("clip.group", json!({"layers": [b.0, r.0]})).unwrap();
    add(&mut s, png, 0, 33.0);
    let comp = s.active_comp().unwrap();
    let parts: Vec<Option<u64>> =
        comp.layers.iter().filter(|l| l.source.item().map(|i| i.0) == Some(mp4) && l.in_point >= t(30.0)).map(|l| l.clip.as_ref().unwrap().link).collect();
    assert_eq!(parts.len(), 3, "picture head, picture tail, sound");
    assert!(parts.iter().all(|k| k.is_some() && *k == link(&s, r)), "{parts:?} vs {:?}", link(&s, r));
}

/// A selection on several tracks changes tracks as one (a clip on V1 stayed while
/// the one on V2 moved down onto it).
#[test]
fn a_multi_track_move_keeps_the_arrangement() {
    let mut s = session();
    s.prefs.import.still_seconds = 2.0;
    let png = import(&mut s, "/m/still.png");
    let a = add(&mut s, png, 0, 0.0);
    let b = add(&mut s, png, 1, 0.0);
    let r = s.execute("clip.move", json!({"layers": [a.0, b.0], "lanes": -1})).unwrap();
    assert_eq!(r["lanes"], json!(0));
    assert_eq!((video_lane(&s, a), video_lane(&s, b)), (Some(0), Some(1)));
    assert_eq!((span(&s, a), span(&s, b)), ((t(0.0), t(2.0)), (t(0.0), t(2.0))));
    s.execute("clip.move", json!({"layers": [a.0, b.0], "lanes": 2})).unwrap();
    assert_eq!((video_lane(&s, a), video_lane(&s, b)), (Some(2), Some(3)));
}

/// Alt-drag slip: linked parts slip by the same amount (each stopped at its own
/// source end), and not at all while one of them is locked.
#[test]
fn a_slip_moves_linked_parts_together_and_not_when_locked() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let a = add(&mut s, mp4, 0, 0.0);
    let b = add(&mut s, mp4, 1, 20.0);
    // 3 s of source after a's out point, 1 s after b's.
    s.execute("clip.trim", json!({"layers": [a.0], "edge": "out", "delta": -3.0})).unwrap();
    s.execute("clip.trim", json!({"layers": [b.0], "edge": "out", "delta": -1.0})).unwrap();
    s.execute("clip.group", json!({"layers": [a.0, b.0]})).unwrap();
    let r = s.execute("clip.slip", json!({"layers": [a.0], "delta": -2.0})).unwrap();
    assert_eq!(r["delta"].as_f64(), Some(-1.0));
    assert_eq!((layer(&s, a).start_time, layer(&s, b).start_time), (t(-1.0), t(19.0)));
    assert_eq!(span(&s, a), (t(0.0), t(7.0)));
    s.execute("tracks.set", json!({"index": 1, "locked": true})).unwrap();
    assert!(s.execute("clip.slip", json!({"layers": [a.0], "delta": 1.0})).is_err());
    assert_eq!(layer(&s, a).start_time, t(-1.0));
}

/// Clips aren't moved or dropped onto a locked track (they landed on its locked
/// clips, then locked themselves).
#[test]
fn nothing_moves_or_drops_onto_a_locked_track() {
    let mut s = session();
    s.prefs.import.still_seconds = 2.0;
    let png = import(&mut s, "/m/still.png");
    let a = add(&mut s, png, 0, 0.0);
    let b = add(&mut s, png, 1, 0.0);
    s.execute("tracks.set", json!({"index": 1, "locked": true})).unwrap();
    let e = s.execute("clip.move", json!({"layers": [a.0], "lanes": 1, "resolve": true})).unwrap_err();
    assert!(e.to_string().contains("V2 is locked"), "{e}");
    assert_eq!((video_lane(&s, a), span(&s, b)), (Some(0), (t(0.0), t(2.0))));
    assert!(s.execute("clip.add", json!({"item": png, "lane": 1, "time": 1.0})).is_err());
    assert_eq!(s.active_comp().unwrap().layers.len(), 2);
    s.execute("clip.move", json!({"layers": [a.0], "delta": 1.0})).unwrap();
    assert_eq!(span(&s, a), (t(1.0), t(3.0)));
}

/// A split inside a crossfade is refused (the tail lost the transition and the
/// earlier clip's sound came back at full volume).
#[test]
fn a_split_inside_a_transition_is_refused() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let a = add(&mut s, mp4, 0, 0.0);
    let b = add(&mut s, mp4, 0, 10.0);
    s.execute("clip.transition", json!({"ripple": true, "layer": b.0, "length": 1.0})).unwrap();
    s.execute("layer.select", json!({"layers": []})).unwrap();
    let e = s.execute("clip.split", json!({"time": 9.5})).unwrap_err();
    assert!(e.to_string().contains("transition"), "{e}");
    assert!(s.execute("clip.split", json!({"layers": [a.0], "time": 9.5})).is_err());
    assert_eq!(s.active_comp().unwrap().layers.len(), 2);
    s.execute("clip.split", json!({"layers": [b.0], "time": 12.0})).unwrap();
    assert_eq!(s.active_comp().unwrap().layers.len(), 3);
}

/// The drop at the end of a trim drag settles: a transition the trim took the overlap
/// from is cleared (it stayed as inert metadata and came back on a later move).
#[test]
fn a_trim_drag_settles_when_it_stops() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let _a = add(&mut s, mp4, 0, 0.0);
    let b = add(&mut s, mp4, 0, 10.0);
    s.execute("clip.transition", json!({"ripple": true, "layer": b.0, "length": 1.0})).unwrap();
    s.execute("clip.trim", json!({"layers": [b.0], "edge": "in", "delta": 2.0, "merge": "trim"})).unwrap();
    assert!(layer(&s, b).clip.unwrap().transition_in.is_some(), "kept while dragging");
    s.execute("clip.trim", json!({"layers": [b.0], "edge": "in", "delta": 0.0, "resolve": true, "merge": "trim"})).unwrap();
    assert!(layer(&s, b).clip.unwrap().transition_in.is_none());
}

/// Speed / Duration (Layer ▸ Time ▸ Time Stretch) in Edit view: a slower clip stops
/// at the next clip with ripple off and pushes it with ripple on (it overlapped it).
#[test]
fn speed_duration_keeps_a_clip_off_the_next_one() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let a = add(&mut s, mp4, 0, 0.0);
    let b = add(&mut s, mp4, 0, 15.0);
    s.execute("layer.timeStretch", json!({"layers": [a.0], "percent": 200.0})).unwrap();
    assert_eq!((span(&s, a), span(&s, b)), ((t(0.0), t(15.0)), (t(15.0), t(25.0))));
    s.execute("edit.undo", json!({})).unwrap();
    s.execute("sequence.settings", json!({"ripple": "track"})).unwrap();
    s.execute("layer.timeStretch", json!({"layers": [a.0], "percent": 200.0})).unwrap();
    assert_eq!((span(&s, a), span(&s, b)), ((t(0.0), t(20.0)), (t(25.0), t(35.0))));
}

/// Close Gap at a time inside a clip is refused (the gaps around the clip closed
/// over it).
#[test]
fn close_gap_inside_a_clip_is_refused() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let a = add(&mut s, mp4, 0, 0.0);
    let b = add(&mut s, mp4, 0, 15.0);
    let e = s.execute("clip.closeGap", json!({"lane": 0, "time": 5.0})).unwrap_err();
    assert!(e.to_string().contains("inside a clip"), "{e}");
    assert_eq!((span(&s, a), span(&s, b)), ((t(0.0), t(10.0)), (t(15.0), t(25.0))));
    s.execute("clip.closeGap", json!({"lane": 0, "time": 12.0})).unwrap();
    assert_eq!(span(&s, b), (t(10.0), t(20.0)));
}

// ---- A1 review (2026-10-12)

/// A transition on a clip with detached sound crossfades the sound too (only
/// the picture took the transition, so the earlier clip's sound played on at full volume under
/// the later one's), and removing it takes it off both.
#[test]
fn a_transition_on_a_detached_clip_crossfades_its_sound() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let a = add(&mut s, mp4, 0, 0.0);
    let b = add(&mut s, mp4, 0, 10.0);
    let ba = detach(&mut s, b);
    let aa = detach(&mut s, a);
    s.execute("clip.transition", json!({"ripple": true, "layer": b.0, "length": 1.0})).unwrap();
    assert_eq!(span(&s, ba), (t(9.0), t(19.0)));
    assert!(layer(&s, ba).clip.unwrap().transition_in.is_some(), "the sound crossfades");
    let comp = s.active_comp().unwrap();
    let i = comp.layers.iter().position(|l| l.id == ba).unwrap();
    let j = edit_sequence::partner(comp, i, true).map(|j| comp.layers[j].id);
    assert_eq!(j, Some(aa));
    // The sound part selected works the same way.
    s.execute("clip.transition", json!({"layer": b.0, "remove": true})).unwrap();
    assert!(layer(&s, b).clip.unwrap().transition_in.is_none());
    assert!(layer(&s, ba).clip.unwrap().transition_in.is_none());
    assert_eq!((span(&s, a).1, span(&s, aa).1), (t(9.0), t(9.0)), "both outgoing parts end at the cut");
    s.execute("clip.transition", json!({"ripple": true, "layer": ba.0, "length": 1.0, "kind": "dip"})).unwrap();
    let (tb, tba) = (layer(&s, b).clip.unwrap().transition_in, layer(&s, ba).clip.unwrap().transition_in);
    assert!(tb.is_some() && tb == tba, "{tb:?} {tba:?}");
    assert_eq!(tb.map(|t| t.kind), Some(TransitionKind::DipToColour));
}

/// A transition between two clips of one group overlaps them (the group moved
/// as one, so the earlier clip went along and no overlap was made).
#[test]
fn a_transition_inside_a_group_makes_its_overlap() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let a = add(&mut s, mp4, 0, 0.0);
    let b = add(&mut s, mp4, 0, 10.0);
    s.execute("clip.group", json!({"layers": [a.0, b.0]})).unwrap();
    s.execute("clip.transition", json!({"ripple": true, "layer": b.0, "length": 1.0})).unwrap();
    assert_eq!((span(&s, a), span(&s, b)), ((t(0.0), t(10.0)), (t(9.0), t(19.0))));
    assert!(layer(&s, b).clip.unwrap().transition_in.is_some());
}

/// An insert drop inside a transition is refused like a split there (the
/// pieces after the insert lost the transition and the earlier clip's sound came back at full
/// volume).
#[test]
fn an_insert_inside_a_transition_is_refused() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let _a = add(&mut s, mp4, 0, 0.0);
    let b = add(&mut s, mp4, 0, 10.0);
    s.execute("clip.transition", json!({"ripple": true, "layer": b.0, "length": 1.0})).unwrap();
    let n = s.active_comp().unwrap().layers.len();
    let e = s.execute("clip.add", json!({"item": mp4, "lane": 0, "time": 9.5, "mode": "insert"})).unwrap_err();
    assert!(e.to_string().contains("transition"), "{e}");
    assert_eq!(s.active_comp().unwrap().layers.len(), n);
    assert!(layer(&s, b).clip.unwrap().transition_in.is_some());
    // At either end of the overlap, or elsewhere, it inserts.
    s.execute("clip.add", json!({"item": mp4, "lane": 0, "time": 15.0, "mode": "insert"})).unwrap();
    assert!(s.active_comp().unwrap().layers.len() > n);
}

// ---- A2 Edit-mode features (2026-10-12)

fn lanes_of(s: &Session, id: LayerId) -> (Option<u16>, Option<u16>) {
    let m = layer(s, id).clip.unwrap();
    (m.video, m.audio)
}

/// Trim to Playhead (`[` / `]`): the selected clip's in or out point goes to the
/// playhead, its detached sound with it; the sequence's ripple mode applies; Ripple Trim ripples
/// anyway; with nothing selected the clips under the playhead trim; a clip it isn't over stays.
#[test]
fn trim_to_the_playhead_is_link_aware_and_follows_ripple() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let a = add(&mut s, mp4, 0, 0.0);
    let b = add(&mut s, mp4, 0, 10.0);
    let aa = detach(&mut s, a);
    s.execute("time.set", json!({"time": 8.0})).unwrap();
    s.execute("layer.select", json!({"layers": [a.0]})).unwrap();
    s.execute("clip.trimToTime", json!({"edge": "out"})).unwrap();
    assert_eq!((span(&s, a), span(&s, aa), span(&s, b)), ((t(0.0), t(8.0)), (t(0.0), t(8.0)), (t(10.0), t(20.0))), "ripple off: a gap");
    s.execute("time.set", json!({"time": 2.0})).unwrap();
    s.execute("clip.trimToTime", json!({"edge": "in"})).unwrap();
    assert_eq!((span(&s, a), span(&s, aa)), ((t(2.0), t(8.0)), (t(2.0), t(8.0))));
    // Ripple Trim: the head goes and everything after it closes up.
    s.execute("time.set", json!({"time": 4.0})).unwrap();
    s.execute("clip.rippleTrimIn", json!({})).unwrap();
    assert_eq!((span(&s, a), span(&s, aa), span(&s, b)), ((t(2.0), t(6.0)), (t(2.0), t(6.0)), (t(8.0), t(18.0))));
    assert_eq!(layer(&s, a).layer_time(t(2.0)), t(4.0), "it shows the source from the playhead");
    // Nothing selected: the clip under the playhead; one undo step.
    s.execute("layer.select", json!({"layers": []})).unwrap();
    s.execute("time.set", json!({"time": 12.0})).unwrap();
    s.execute("clip.trimToTime", json!({"edge": "out"})).unwrap();
    assert_eq!(span(&s, b), (t(8.0), t(12.0)));
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(span(&s, b), (t(8.0), t(18.0)));
    // A playhead over no selected clip: refused.
    s.execute("layer.select", json!({"layers": [a.0]})).unwrap();
    assert!(s.execute("clip.trimToTime", json!({"edge": "out"})).is_err());
    // A plain comp: not available.
    s.execute("sequence.convert", json!({"on": false})).unwrap();
    assert!(s.execute("clip.rippleTrimOut", json!({})).is_err());
}

/// Up / Down's edit points: every clip's in and out point, and the start.
#[test]
fn edit_points_step_through_clip_edges() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    add(&mut s, mp4, 0, 2.0);
    add(&mut s, mp4, 1, 5.0);
    let at = |s: &mut Session, cmd: &str| s.execute(cmd, json!({})).unwrap()["time"].as_f64().unwrap();
    let next: Vec<f64> = (0..5).map(|_| at(&mut s, "time.nextEdit")).collect();
    assert_eq!(next, vec![2.0, 5.0, 12.0, 15.0, 15.0]);
    assert_eq!(at(&mut s, "time.previousEdit"), 12.0);
    s.execute("time.set", json!({"time": 1.0})).unwrap();
    assert_eq!(at(&mut s, "time.previousEdit"), 0.0);
}

/// A nudge moves the selected clip and its linked parts a frame (10), and overwrites
/// the clip it runs onto instead of making a crossfade.
#[test]
fn a_nudge_moves_linked_clips_by_frames_and_overwrites() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let a = add(&mut s, mp4, 0, 0.0);
    let b = add(&mut s, mp4, 0, 10.0);
    let aa = detach(&mut s, a);
    s.execute("layer.select", json!({"layers": [a.0]})).unwrap();
    s.execute("clip.nudge", json!({"frames": 10})).unwrap();
    let f = |n: i64| Tick(FrameRate::FPS_30.frame_duration().0 * n);
    assert_eq!((span(&s, a), span(&s, aa)), ((f(10), t(10.0) + f(10)), (f(10), t(10.0) + f(10))));
    assert_eq!(span(&s, b), (t(10.0) + f(10), t(20.0)), "overwritten, no crossfade");
    assert!(layer(&s, b).clip.unwrap().transition_in.is_none());
    s.execute("clip.nudge", json!({"frames": -30})).unwrap();
    assert_eq!(span(&s, a).0, t(0.0), "not before the start");
}

/// Copy / Paste in Edit view: the copies land at the playhead on the original tracks
/// (or the track asked for), overwriting; Paste Insert pushes the later clips; Duplicate puts
/// the copies after the originals when the playhead is over them; Cut closes the gap with ripple.
#[test]
fn paste_and_duplicate_land_at_the_playhead_on_the_tracks() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let a = add(&mut s, mp4, 0, 0.0);
    let b = add(&mut s, mp4, 0, 20.0);
    let aa = detach(&mut s, a);
    s.execute("layer.select", json!({"layers": [a.0]})).unwrap();
    s.execute("clip.copy", json!({})).unwrap();
    assert_eq!(s.state.clipboard.len(), 2, "with its detached sound");
    s.execute("time.set", json!({"time": 15.0})).unwrap();
    let r = s.execute("clip.paste", json!({})).unwrap();
    let new: Vec<LayerId> = r["layers"].as_array().unwrap().iter().map(|v| LayerId(v.as_u64().unwrap())).collect();
    assert_eq!(new.len(), 2);
    for id in &new {
        assert_eq!(span(&s, *id), (t(15.0), t(25.0)));
    }
    assert_eq!(span(&s, b), (t(25.0), t(30.0)), "overwritten");
    let links: Vec<Option<u64>> = new.iter().map(|id| layer(&s, *id).clip.unwrap().link).collect();
    assert!(links[0].is_some() && links[0] == links[1] && links[0] != layer(&s, a).clip.unwrap().link, "linked to each other, not to the originals");
    assert_eq!(s.state.selected_layers.len(), 2);
    s.execute("edit.undo", json!({})).unwrap();
    // Onto V2 (its sound to A2).
    s.execute("clip.paste", json!({"lane": 1})).unwrap();
    let c = s.active_comp().unwrap().clone();
    let pasted: Vec<&Layer> = c.layers.iter().filter(|l| l.in_point == t(15.0)).collect();
    assert_eq!(pasted.len(), 2);
    assert!(pasted.iter().all(|l| l.clip.as_ref().is_some_and(|m| m.video.unwrap_or(1) == 1 && m.audio.unwrap_or(1) == 1)));
    assert_eq!(span(&s, b), (t(20.0), t(30.0)), "B is on V1: untouched");
    s.execute("edit.undo", json!({})).unwrap();
    // Paste Insert at 20 s: B moves right by the copies' 10 s.
    s.execute("time.set", json!({"time": 20.0})).unwrap();
    s.execute("clip.pasteInsert", json!({})).unwrap();
    assert_eq!(span(&s, b), (t(30.0), t(40.0)));
    s.execute("edit.undo", json!({})).unwrap();
    // Duplicate with the playhead over A: right after it, on its tracks.
    s.execute("time.set", json!({"time": 3.0})).unwrap();
    s.execute("layer.select", json!({"layers": [aa.0]})).unwrap();
    let r = s.execute("clip.duplicate", json!({})).unwrap();
    for v in r["layers"].as_array().unwrap() {
        let id = LayerId(v.as_u64().unwrap());
        assert_eq!(span(&s, id), (t(10.0), t(20.0)));
    }
    assert_eq!(span(&s, a), (t(0.0), t(10.0)));
    assert_eq!(s.state.clipboard.len(), 2, "the clipboard is left alone");
    s.execute("edit.undo", json!({})).unwrap();
    // Cut with ripple: the gap closes.
    s.execute("sequence.settings", json!({"ripple": "track"})).unwrap();
    s.execute("layer.select", json!({"layers": [a.0]})).unwrap();
    s.execute("clip.cut", json!({})).unwrap();
    assert!(s.active_comp().unwrap().layer(a).is_none() && s.active_comp().unwrap().layer(aa).is_none());
    assert_eq!(span(&s, b), (t(10.0), t(20.0)));
    assert_eq!(s.state.clipboard.len(), 2);
}

/// Close All Gaps closes every gap before each track's last clip; a joined clip moves
/// only as far as both its tracks allow; `lane` closes one track.
#[test]
fn close_all_gaps_keeps_joined_clips_in_sync() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let wav = import(&mut s, "/m/s.wav");
    let a = add(&mut s, mp4, 0, 2.0);
    let b = add(&mut s, mp4, 0, 15.0);
    let v2 = add(&mut s, mp4, 1, 30.0);
    // A sound on A1 at 12–13 s.
    let w = add(&mut s, wav, 0, 40.0);
    s.execute("clip.trim", json!({"layers": [w.0], "edge": "out", "delta": -29.0})).unwrap();
    s.execute("clip.move", json!({"layers": [w.0], "delta": -28.0})).unwrap();
    assert_eq!(span(&s, w), (t(12.0), t(13.0)));
    s.execute("clip.closeGaps", json!({"lane": 1})).unwrap();
    assert_eq!(span(&s, v2), (t(0.0), t(10.0)), "V2 alone");
    assert_eq!(span(&s, a), (t(2.0), t(12.0)));
    s.execute("edit.undo", json!({})).unwrap();
    s.execute("clip.closeGaps", json!({})).unwrap();
    assert_eq!(span(&s, a), (t(0.0), t(10.0)));
    assert_eq!(span(&s, w), (t(10.0), t(11.0)));
    assert_eq!(span(&s, b), (t(11.0), t(21.0)), "both its tracks closed");
    assert_eq!(span(&s, v2), (t(0.0), t(10.0)));
    assert!(s.execute("clip.closeGaps", json!({})).is_err(), "nothing left to close");
}

/// Select Clips After Playhead (every track, or one), Mark Clip, and a transition put
/// on a clip's out point (on the next clip's in edge).
#[test]
fn select_after_playhead_mark_clip_and_transition_at_out() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let a = add(&mut s, mp4, 0, 0.0);
    let b = add(&mut s, mp4, 0, 10.0);
    let c2 = add(&mut s, mp4, 1, 12.0);
    s.execute("time.set", json!({"time": 10.0})).unwrap();
    s.execute("tracks.selectAll", json!({"all": true, "from": "playhead"})).unwrap();
    let mut sel = s.state.selected_layers.clone();
    sel.sort();
    let mut want = vec![b, c2];
    want.sort();
    assert_eq!(sel, want);
    s.execute("tracks.selectAll", json!({"lane": 1, "from": 0.0})).unwrap();
    assert_eq!(s.state.selected_layers, vec![c2]);
    s.execute("layer.select", json!({"layers": [a.0, b.0]})).unwrap();
    s.execute("clip.markClip", json!({})).unwrap();
    assert_eq!(s.active_comp().unwrap().work_area, (t(0.0), t(20.0)));
    s.execute("clip.transition", json!({"ripple": true, "layer": a.0, "edge": "out", "length": 1.0})).unwrap();
    assert!(layer(&s, b).clip.unwrap().transition_in.is_some(), "on the next clip");
    assert_eq!(span(&s, b), (t(9.0), t(19.0)));
    assert!(s.execute("clip.transition", json!({"ripple": true, "layer": c2.0, "edge": "out"})).is_err(), "nothing follows on V2");
}

/// Lift / Extract Work Area in Edit view split clips like Split (the tail keeps its
/// detached sound linked, fades stay at their ends) and Extract closes the gap on every track.
#[test]
fn work_area_lift_and_extract_cut_sequences_like_split() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let a = add(&mut s, mp4, 0, 0.0);
    let b = add(&mut s, mp4, 0, 10.0);
    let aa = detach(&mut s, a);
    s.execute("clip.fade", json!({"layers": [a.0], "edge": "in", "length": 1.0})).unwrap();
    s.execute("comp.workArea", json!({"start": 4.0, "end": 6.0})).unwrap();
    assert_eq!(s.active_comp().unwrap().work_area, (t(4.0), t(6.0)));
    s.execute("edit.liftWorkArea", json!({})).unwrap();
    let c = s.active_comp().unwrap().clone();
    let mut on_v1: Vec<(Tick, Tick)> =
        c.layers.iter().filter(|l| l.clip.as_ref().is_some_and(|m| m.video == Some(0))).map(|l| (l.in_point, l.out_point)).collect();
    on_v1.sort();
    assert_eq!(on_v1, vec![(t(0.0), t(4.0)), (t(6.0), t(10.0)), (t(10.0), t(20.0))]);
    let tails: Vec<&Layer> = c.layers.iter().filter(|l| l.in_point == t(6.0)).collect();
    assert_eq!(tails.len(), 2, "picture and sound tails");
    let link = |l: &Layer| l.clip.as_ref().and_then(|m| m.link);
    assert!(link(tails[0]).is_some() && link(tails[0]) == link(tails[1]), "the tails stay linked to each other");
    assert!(layer(&s, a).clip.unwrap().fade_in.is_some() && tails.iter().all(|l| l.clip.as_ref().is_some_and(|m| m.fade_in.is_none())));
    s.execute("edit.undo", json!({})).unwrap();
    s.execute("edit.extractWorkArea", json!({})).unwrap();
    assert_eq!((span(&s, a), span(&s, aa)), ((t(0.0), t(4.0)), (t(0.0), t(4.0))));
    assert_eq!(span(&s, b), (t(8.0), t(18.0)), "closed up");
}

/// Speed / Duration in Edit view retimes a clip's detached sound with it (it went
/// out of sync), and the clips after them ripple once.
#[test]
fn speed_duration_retimes_linked_parts_together() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let a = add(&mut s, mp4, 0, 0.0);
    let b = add(&mut s, mp4, 0, 15.0);
    let aa = detach(&mut s, a);
    s.execute("sequence.settings", json!({"ripple": "track"})).unwrap();
    s.execute("layer.timeStretch", json!({"layers": [a.0], "percent": 200.0})).unwrap();
    let (la, laa) = (layer(&s, a), layer(&s, aa));
    assert_eq!((span(&s, a), span(&s, aa)), ((t(0.0), t(20.0)), (t(0.0), t(20.0))));
    assert!((la.stretch - 200.0).abs() < 1e-9 && (laa.stretch - 200.0).abs() < 1e-9);
    assert_eq!(la.start_time, laa.start_time);
    assert_eq!(span(&s, b), (t(25.0), t(35.0)), "B moved once (10 s), not once per part");
    // Duration: the selected clip's speed change goes to its sound too.
    s.execute("edit.undo", json!({})).unwrap();
    s.execute("layer.timeStretch", json!({"layers": [aa.0], "duration": 5.0})).unwrap();
    assert!((layer(&s, a).stretch - 50.0).abs() < 1e-6, "{}", layer(&s, a).stretch);
    assert_eq!((span(&s, a), span(&s, aa)), ((t(0.0), t(5.0)), (t(0.0), t(5.0))));
    assert_eq!(lanes_of(&s, aa), (None, Some(0)));
}

/// Close All Gaps stops a clip at a locked clip on its track (it jumped over
/// it), and Extract with ripple All doesn't run a clip onto one.
#[test]
fn gaps_close_up_to_a_locked_clip_not_past_or_onto_it() {
    let mut s = session();
    s.prefs.import.still_seconds = 2.0;
    let png = import(&mut s, "/m/still.png");
    let a = add(&mut s, png, 0, 0.0);
    let l = add(&mut s, png, 0, 4.0);
    let b = add(&mut s, png, 0, 8.0);
    s.execute("layer.setSwitch", json!({"layers": [l.0], "switch": "lock", "value": true})).unwrap();
    s.execute("clip.closeGaps", json!({})).unwrap();
    assert_eq!((span(&s, a), span(&s, l), span(&s, b)), ((t(0.0), t(2.0)), (t(4.0), t(6.0)), (t(6.0), t(8.0))));
    s.execute("edit.undo", json!({})).unwrap();
    // Extract on every track (nothing selected): V2's cut doesn't pull V1's clip onto the lock.
    let x = add(&mut s, png, 1, 10.0);
    let c = add(&mut s, png, 0, 14.0);
    s.execute("layer.setSwitch", json!({"layers": [l.0], "switch": "lock", "value": false})).unwrap();
    s.execute("clip.move", json!({"layers": [l.0], "delta": 8.0})).unwrap();
    s.execute("layer.setSwitch", json!({"layers": [l.0], "switch": "lock", "value": true})).unwrap();
    assert_eq!(span(&s, l), (t(12.0), t(14.0)));
    s.execute("layer.select", json!({"layers": []})).unwrap();
    s.execute("comp.workArea", json!({"start": 10.0, "end": 12.0})).unwrap();
    s.execute("edit.extractWorkArea", json!({})).unwrap();
    assert!(s.active_comp().unwrap().layer(x).is_none());
    assert_eq!((span(&s, l), span(&s, c)), ((t(12.0), t(14.0)), (t(14.0), t(16.0))), "c stays behind the locked clip");
}

/// An insert (a drop, Paste Insert) that would land on a locked clip or push a clip
/// into one is refused; a locked track stays put as before (nothing runs onto it).
#[test]
fn inserts_refuse_to_run_onto_a_locked_clip() {
    let mut s = session();
    s.prefs.import.still_seconds = 2.0;
    let mp4 = import(&mut s, "/m/a.mp4");
    let png = import(&mut s, "/m/still.png");
    let a = add(&mut s, mp4, 0, 0.0);
    let l = add(&mut s, png, 0, 12.0);
    s.execute("layer.setSwitch", json!({"layers": [l.0], "switch": "lock", "value": true})).unwrap();
    let insert = |s: &mut Session, item: u64, time: f64| s.execute("clip.add", json!({"item": item, "lane": 0, "time": time, "mode": "insert"}));
    // A 2 s still at 5 s: the tail of A moves to 7-12 s, up to the locked clip: fine.
    insert(&mut s, png, 5.0).unwrap();
    s.execute("edit.undo", json!({})).unwrap();
    // A 10 s clip at 5 s would push the tail onto it; one at 11 s would land on it.
    let e = insert(&mut s, mp4, 5.0).unwrap_err().to_string();
    assert!(e.contains("locked clip"), "{e}");
    assert!(insert(&mut s, mp4, 11.0).is_err());
    assert_eq!((span(&s, a), span(&s, l)), ((t(0.0), t(10.0)), (t(12.0), t(14.0))), "nothing changed");
    // Paste Insert the same way.
    s.execute("layer.select", json!({"layers": [a.0]})).unwrap();
    s.execute("clip.copy", json!({})).unwrap();
    s.execute("time.set", json!({"time": 5.0})).unwrap();
    assert!(s.execute("clip.pasteInsert", json!({})).unwrap_err().to_string().contains("locked clip"));
    // A locked track stays as before: a ripple-All insert on V1 leaves V2 alone.
    let v2 = add(&mut s, png, 1, 20.0);
    s.execute("layer.setSwitch", json!({"layers": [l.0], "switch": "lock", "value": false})).unwrap();
    s.execute("tracks.set", json!({"index": 1, "locked": true})).unwrap();
    s.execute("sequence.settings", json!({"ripple": "all"})).unwrap();
    insert(&mut s, png, 5.0).unwrap();
    assert_eq!(span(&s, v2), (t(20.0), t(22.0)));
}

/// Cut refuses a locked clip (or linked part) before the clipboard changes; a trim
/// (drag, `clip.trim`, Trim to Playhead) refuses while a linked part is locked, as a slip does.
#[test]
fn cut_and_trim_refuse_locked_linked_parts() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let a = add(&mut s, mp4, 0, 0.0);
    let b = add(&mut s, mp4, 0, 10.0);
    let aa = detach(&mut s, a);
    s.execute("layer.select", json!({"layers": [b.0]})).unwrap();
    s.execute("clip.copy", json!({})).unwrap();
    let before: Vec<LayerId> = s.state.clipboard.iter().map(|l| l.id).collect();
    s.execute("layer.setSwitch", json!({"layers": [aa.0], "switch": "lock", "value": true})).unwrap();
    s.execute("layer.select", json!({"layers": [a.0]})).unwrap();
    assert!(s.execute("clip.cut", json!({})).unwrap_err().to_string().contains("locked"));
    assert_eq!(s.state.clipboard.iter().map(|l| l.id).collect::<Vec<_>>(), before, "the clipboard is untouched");
    assert!(s.active_comp().unwrap().layer(a).is_some());
    // Trims.
    assert!(s.execute("clip.trim", json!({"layers": [a.0], "edge": "out", "delta": -2.0})).unwrap_err().to_string().contains("locked"));
    s.execute("time.set", json!({"time": 8.0})).unwrap();
    assert!(s.execute("clip.trimToTime", json!({"edge": "out"})).is_err());
    assert_eq!((span(&s, a), span(&s, aa)), ((t(0.0), t(10.0)), (t(0.0), t(10.0))), "in sync");
    // Alt (unlinked) still trims the picture alone.
    s.execute("clip.trim", json!({"layers": [a.0], "edge": "out", "delta": -2.0, "unlinked": true})).unwrap();
    assert_eq!(span(&s, a), (t(0.0), t(8.0)));
}

/// A slide moves a clip (with its detached sound) while the clips before and after it
/// trim to follow, within their sources; one undo step for a drag; refused next to a locked clip.
#[test]
fn a_slide_moves_a_clip_and_trims_its_neighbours() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let a = add(&mut s, mp4, 0, 0.0);
    s.execute("clip.trim", json!({"layers": [a.0], "edge": "out", "delta": -5.0})).unwrap();
    let b = add(&mut s, mp4, 0, 5.0);
    s.execute("clip.trim", json!({"layers": [b.0], "edge": "out", "delta": -5.0})).unwrap();
    let c = add(&mut s, mp4, 0, 10.0);
    // C shows its source from 2 s, so its head can come 2 s earlier.
    s.execute("clip.trim", json!({"layers": [c.0], "edge": "in", "delta": 2.0})).unwrap();
    s.execute("clip.move", json!({"layers": [c.0], "delta": -2.0})).unwrap();
    assert_eq!((span(&s, a), span(&s, b), span(&s, c)), ((t(0.0), t(5.0)), (t(5.0), t(10.0)), (t(10.0), t(18.0))));
    let bb = detach(&mut s, b);
    let slide =
        |s: &mut Session, d: f64, key: &str| s.execute("clip.slide", json!({"layers": [b.0], "delta": d, "merge": key})).unwrap()["delta"].as_f64().unwrap();
    assert_eq!(slide(&mut s, 1.0, "k1"), 1.0);
    assert_eq!((span(&s, a), span(&s, b), span(&s, bb), span(&s, c)), ((t(0.0), t(6.0)), (t(6.0), t(11.0)), (t(6.0), t(11.0)), (t(11.0), t(18.0))));
    assert_eq!(layer(&s, b).layer_time(t(6.0)), t(0.0), "B keeps its own frames");
    // Back past the start of the source of C (2 s before its head then).
    assert!((slide(&mut s, -4.0, "k1") + 3.0).abs() < 1e-9);
    assert_eq!((span(&s, a), span(&s, b), span(&s, c)), ((t(0.0), t(3.0)), (t(3.0), t(8.0)), (t(8.0), t(18.0))));
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!((span(&s, a), span(&s, b), span(&s, c)), ((t(0.0), t(5.0)), (t(5.0), t(10.0)), (t(10.0), t(18.0))), "one undo step");
    // Forward: the source of A ends at 10 s.
    assert_eq!(slide(&mut s, 9.0, "k2"), 5.0);
    assert_eq!((span(&s, a), span(&s, c)), ((t(0.0), t(10.0)), (t(15.0), t(18.0))));
    s.execute("edit.undo", json!({})).unwrap();
    s.execute("layer.setSwitch", json!({"layers": [c.0], "switch": "lock", "value": true})).unwrap();
    assert!(s.execute("clip.slide", json!({"layers": [b.0], "delta": 1.0})).is_err(), "the clip after it is locked");
}

/// Replace Clip swaps the source and keeps the place, fades and effects of the clip;
/// a shorter source fits (moved under the clip, else cut short); detached sound of the same source
/// follows when the new item has sound; a still keeps only the picture.
#[test]
fn replace_clip_swaps_the_source_and_keeps_the_clip() {
    let mut s = session();
    s.prefs.import.still_seconds = 2.0;
    let mp4 = import(&mut s, "/m/a.mp4");
    let mp4b = import(&mut s, "/m/b.mp4");
    let png = import(&mut s, "/m/still.png");
    let wav = import(&mut s, "/m/s.wav");
    let short = s.execute("comp.new", json!({"name": "Short", "width": 64, "height": 36, "frameRate": 30, "duration": 4, "open": false})).unwrap()["comp"]
        .as_u64()
        .unwrap();
    let a = add(&mut s, mp4, 0, 0.0);
    s.execute("clip.fade", json!({"layers": [a.0], "edge": "in", "length": 1.0})).unwrap();
    s.execute("effect.apply", json!({"layers": [a.0], "effect": "Gaussian Blur"})).unwrap();
    let steps = s.history.undo.len();
    s.execute("clip.replace", json!({"layers": [a.0], "item": mp4b})).unwrap();
    assert_eq!(s.history.undo.len(), steps + 1, "one undo step");
    let l = layer(&s, a);
    assert_eq!(l.source.item().map(|i| i.0), Some(mp4b));
    assert_eq!((l.in_point, l.out_point), (t(0.0), t(10.0)));
    let m = l.clip.clone().unwrap();
    assert!(m.fade_in.is_some() && m.video == Some(0) && m.audio == Some(0));
    assert!(l.effects().is_some_and(|fx| fx.groups().next().is_some()), "the effect stays");
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(layer(&s, a).source.item().map(|i| i.0), Some(mp4));
    // A 4 s precomp under a 10 s clip: from its start, cut short.
    s.execute("clip.replace", json!({"layers": [a.0], "item": short})).unwrap();
    assert_eq!(span(&s, a), (t(0.0), t(4.0)));
    s.execute("edit.undo", json!({})).unwrap();
    // Under 2-5 s of the clip: moved so it covers it.
    s.execute("clip.trim", json!({"layers": [a.0], "edge": "in", "delta": 2.0})).unwrap();
    s.execute("clip.trim", json!({"layers": [a.0], "edge": "out", "delta": -5.0})).unwrap();
    s.execute("clip.replace", json!({"layers": [a.0], "item": short})).unwrap();
    assert_eq!(span(&s, a), (t(2.0), t(5.0)));
    assert_eq!(layer(&s, a).layer_time(t(5.0)), t(4.0), "it ends where the precomp does");
    for _ in 0..3 {
        s.execute("edit.undo", json!({})).unwrap();
    }
    assert_eq!(span(&s, a), (t(0.0), t(10.0)));
    // Detached sound follows a new source with sound, not a still.
    let aa = detach(&mut s, a);
    s.execute("clip.replace", json!({"layers": [a.0], "item": mp4b})).unwrap();
    assert_eq!(layer(&s, aa).source.item().map(|i| i.0), Some(mp4b));
    s.execute("edit.undo", json!({})).unwrap();
    s.execute("clip.replace", json!({"layers": [a.0], "item": png})).unwrap();
    assert_eq!((layer(&s, a).source.item().map(|i| i.0), layer(&s, aa).source.item().map(|i| i.0)), (Some(png), Some(mp4)));
    s.execute("edit.undo", json!({})).unwrap();
    // A joined clip replaced by a still keeps only its picture; a sound clip refuses a still.
    s.execute("edit.undo", json!({})).unwrap();
    s.execute("clip.replace", json!({"layers": [a.0], "item": png})).unwrap();
    assert_eq!(lanes_of(&s, a), (Some(0), None));
    let w = add(&mut s, wav, 0, 20.0);
    assert!(s.execute("clip.replace", json!({"layers": [w.0], "item": png})).unwrap_err().to_string().contains("no sound"));
    // Not with itself, not a locked clip.
    let me = s.active_comp_id().unwrap().0;
    assert!(s.execute("clip.replace", json!({"layers": [w.0], "item": me})).is_err());
    s.execute("layer.setSwitch", json!({"layers": [w.0], "switch": "lock", "value": true})).unwrap();
    assert!(s.execute("clip.replace", json!({"layers": [w.0], "item": wav})).is_err());
}

/// Two slid clips with one clip between them: that clip would have to trim
/// on both sides at once (it ended later and kept its head, so the first slid clip ran onto it);
/// the slide is refused, and with the clip between them selected too the three move together.
#[test]
fn a_slide_of_two_clips_around_an_unselected_one_is_refused() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let a = add(&mut s, mp4, 0, 0.0);
    s.execute("clip.trim", json!({"layers": [a.0], "edge": "out", "delta": -5.0})).unwrap();
    let s1 = add(&mut s, mp4, 0, 5.0);
    s.execute("clip.trim", json!({"layers": [s1.0], "edge": "out", "delta": -5.0})).unwrap();
    let b = add(&mut s, mp4, 0, 10.0);
    s.execute("clip.trim", json!({"layers": [b.0], "edge": "out", "delta": -5.0})).unwrap();
    let s2 = add(&mut s, mp4, 0, 15.0);
    s.execute("clip.trim", json!({"layers": [s2.0], "edge": "out", "delta": -5.0})).unwrap();
    let c = add(&mut s, mp4, 0, 20.0);
    s.execute("clip.trim", json!({"layers": [c.0], "edge": "in", "delta": 2.0})).unwrap();
    s.execute("clip.move", json!({"layers": [c.0], "delta": -2.0})).unwrap();
    let before = [span(&s, a), span(&s, s1), span(&s, b), span(&s, s2), span(&s, c)];
    assert_eq!(before, [(t(0.0), t(5.0)), (t(5.0), t(10.0)), (t(10.0), t(15.0)), (t(15.0), t(20.0)), (t(20.0), t(28.0))]);
    let e = s.execute("clip.slide", json!({"layers": [s1.0, s2.0], "delta": 1.0})).unwrap_err().to_string();
    assert!(e.contains("between"), "{e}");
    assert_eq!([span(&s, a), span(&s, s1), span(&s, b), span(&s, s2), span(&s, c)], before, "nothing changed");
    // With the clip between them: the three slide as one.
    s.execute("clip.slide", json!({"layers": [s1.0, b.0, s2.0], "delta": 1.0})).unwrap();
    assert_eq!(
        [span(&s, a), span(&s, s1), span(&s, b), span(&s, s2), span(&s, c)],
        [(t(0.0), t(6.0)), (t(6.0), t(11.0)), (t(11.0), t(16.0)), (t(16.0), t(21.0)), (t(21.0), t(28.0))]
    );
}

// ---- linked-clip and transition edits

fn links_of(s: &Session, ids: &[LayerId]) -> Vec<Option<u64>> {
    ids.iter().map(|id| layer(s, *id).clip.unwrap().link).collect()
}

/// The clips (both parts of a detached pair) starting at `at`.
fn starting_at(s: &Session, at: f64) -> Vec<LayerId> {
    s.active_comp().unwrap().layers.iter().filter(|l| l.in_point == t(at)).map(|l| l.id).collect()
}

/// An insert through a clip with detached sound split it, and its tail, still linked
/// to the head, dragged the head and its sound onto the inserted clip.
#[test]
fn an_insert_through_a_detached_clip_keeps_its_head_in_place() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let a = add(&mut s, mp4, 0, 0.0);
    let aa = detach(&mut s, a);
    s.execute("sequence.settings", json!({"ripple": "track"})).unwrap();
    let new = LayerId(s.execute("clip.add", json!({"item": mp4, "lane": 0, "time": 4.0, "mode": "insert"})).unwrap()["layer"].as_u64().unwrap());
    assert_eq!((span(&s, a), span(&s, aa)), ((t(0.0), t(4.0)), (t(0.0), t(4.0))), "the head and its sound stay put");
    assert_eq!(span(&s, new), (t(4.0), t(14.0)));
    let tails = starting_at(&s, 14.0);
    assert_eq!(tails.len(), 2, "picture and sound tails after the inserted clip");
    assert!(tails.iter().all(|id| span(&s, *id) == (t(14.0), t(20.0))));
    let (heads, tl) = (links_of(&s, &[a, aa]), links_of(&s, &tails));
    assert!(heads[0].is_some() && heads[0] == heads[1], "{heads:?}");
    assert!(tl[0].is_some() && tl[0] == tl[1] && tl[0] != heads[0], "the tails are linked to each other only: {tl:?}");
}

/// The same through Paste Insert.
#[test]
fn a_paste_insert_through_a_detached_clip_keeps_its_head_in_place() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let a = add(&mut s, mp4, 0, 0.0);
    let b = add(&mut s, mp4, 0, 20.0);
    let aa = detach(&mut s, a);
    s.execute("sequence.settings", json!({"ripple": "track"})).unwrap();
    s.execute("layer.select", json!({"layers": [b.0]})).unwrap();
    s.execute("clip.copy", json!({})).unwrap();
    s.execute("time.set", json!({"time": 4.0})).unwrap();
    let r = s.execute("clip.pasteInsert", json!({})).unwrap();
    let new: Vec<LayerId> = r["layers"].as_array().unwrap().iter().map(|v| LayerId(v.as_u64().unwrap())).collect();
    assert!(new.iter().all(|id| span(&s, *id) == (t(4.0), t(14.0))), "{new:?}");
    assert_eq!((span(&s, a), span(&s, aa)), ((t(0.0), t(4.0)), (t(0.0), t(4.0))), "the head and its sound stay put");
    let tails = starting_at(&s, 14.0);
    assert_eq!(tails.len(), 2);
    assert!(tails.iter().all(|id| span(&s, *id) == (t(14.0), t(20.0))));
    let tl = links_of(&s, &tails);
    assert!(tl[0].is_some() && tl[0] == tl[1] && tl[0] != links_of(&s, &[a])[0]);
    assert_eq!(span(&s, b), (t(30.0), t(40.0)));
}

/// A rippled trim moves the clips after the edit point; a clip grouped with one of
/// them but ending before the edit point stays (it was dragged along, or, shortening, held the
/// group back so nothing closed up). A linked part overlapping the edit point still follows.
#[test]
fn a_ripple_trim_does_not_pull_an_earlier_linked_clip() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let png = import(&mut s, "/m/still.png");
    let a = add(&mut s, mp4, 0, 0.0);
    let b = add(&mut s, mp4, 0, 10.0);
    let x = add(&mut s, png, 1, 0.0);
    s.execute("clip.group", json!({"layers": [x.0, b.0]})).unwrap();
    s.execute("clip.trim", json!({"layers": [a.0], "edge": "out", "delta": -3.0, "ripple": false})).unwrap();
    assert_eq!((span(&s, a), span(&s, b), span(&s, x)), ((t(0.0), t(7.0)), (t(10.0), t(20.0)), (t(0.0), t(5.0))));
    // Longer: b moves right, x stays.
    s.execute("clip.trim", json!({"layers": [a.0], "edge": "out", "delta": 2.0, "ripple": true})).unwrap();
    assert_eq!((span(&s, a), span(&s, b), span(&s, x)), ((t(0.0), t(9.0)), (t(12.0), t(22.0)), (t(0.0), t(5.0))));
    // Shorter: b moves left, x stays.
    s.execute("clip.trim", json!({"layers": [a.0], "edge": "out", "delta": -2.0, "ripple": true})).unwrap();
    assert_eq!((span(&s, a), span(&s, b), span(&s, x)), ((t(0.0), t(7.0)), (t(10.0), t(20.0)), (t(0.0), t(5.0))));
    // A clip with detached sound overlapping a still through a transition: its sound starts before
    // the still's end and still follows its picture.
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let png = import(&mut s, "/m/still.png");
    let p = add(&mut s, png, 0, 0.0);
    let v = add(&mut s, mp4, 0, 5.0);
    let va = detach(&mut s, v);
    s.execute("clip.transition", json!({"ripple": true, "layer": v.0, "length": 1.0})).unwrap();
    assert_eq!((span(&s, v), span(&s, va)), ((t(4.0), t(14.0)), (t(4.0), t(14.0))));
    s.execute("clip.trim", json!({"layers": [p.0], "edge": "out", "delta": 1.0, "ripple": true})).unwrap();
    assert_eq!((span(&s, p), span(&s, v), span(&s, va)), ((t(0.0), t(6.0)), (t(5.0), t(15.0)), (t(5.0), t(15.0))));
}

/// Changing a transition's kind or curve (the clip menu sends no length, nor does
/// Transition at Out Point) reset it to the default length and moved the clips after it.
#[test]
fn changing_a_transitions_kind_keeps_its_length() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let a = add(&mut s, mp4, 0, 0.0);
    let b = add(&mut s, mp4, 0, 10.0);
    let c = add(&mut s, mp4, 0, 20.0);
    s.execute("clip.transition", json!({"ripple": true, "layer": b.0, "length": 2.0})).unwrap();
    let want = ((t(0.0), t(10.0)), (t(8.0), t(18.0)), (t(18.0), t(28.0)));
    assert_eq!((span(&s, a), span(&s, b), span(&s, c)), want);
    s.execute("clip.transition", json!({"ripple": true, "layer": b.0, "kind": "dip"})).unwrap();
    assert_eq!((span(&s, a), span(&s, b), span(&s, c)), want, "kind");
    assert_eq!(layer(&s, b).clip.unwrap().transition_in.map(|t| t.kind), Some(TransitionKind::DipToColour));
    s.execute("clip.transition", json!({"ripple": true, "layer": b.0, "curve": "fast"})).unwrap();
    assert_eq!((span(&s, a), span(&s, b), span(&s, c)), want, "curve");
    s.execute("clip.transition", json!({"ripple": true, "layer": a.0, "edge": "out", "kind": "dissolve"})).unwrap();
    assert_eq!((span(&s, a), span(&s, b), span(&s, c)), want, "at the out point");
    assert_eq!(layer(&s, b).clip.unwrap().transition_in.map(|t| t.kind), Some(TransitionKind::Dissolve));
    // An explicit length still wins; a new transition gets the default (1 s).
    s.execute("clip.transition", json!({"ripple": true, "layer": b.0, "length": 1.0})).unwrap();
    assert_eq!((span(&s, b), span(&s, c)), ((t(9.0), t(19.0)), (t(19.0), t(29.0))));
    s.execute("clip.transition", json!({"ripple": true, "layer": c.0, "kind": "dissolve"})).unwrap();
    assert_eq!(span(&s, c), (t(18.0), t(28.0)));
}

/// A split, insert or lift exactly at a transition's start (where ruler snapping
/// lands) dropped the transition and left the outgoing tail under the incoming clip; at its end
/// it's fine.
#[test]
fn a_split_at_the_start_of_a_transition_is_refused() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let a = add(&mut s, mp4, 0, 0.0);
    let b = add(&mut s, mp4, 0, 10.0);
    s.execute("clip.transition", json!({"ripple": true, "layer": b.0, "length": 1.0})).unwrap();
    assert_eq!(span(&s, b), (t(9.0), t(19.0)));
    s.execute("layer.select", json!({"layers": []})).unwrap();
    let n = s.active_comp().unwrap().layers.len();
    let e = s.execute("clip.split", json!({"time": 9.0})).unwrap_err();
    assert!(e.to_string().contains("transition"), "{e}");
    let e = s.execute("clip.add", json!({"item": mp4, "lane": 0, "time": 9.0, "mode": "insert"})).unwrap_err();
    assert!(e.to_string().contains("transition"), "{e}");
    // A lift ending there too; one starting there removes the transition with the pieces after it.
    s.execute("comp.workArea", json!({"start": 5.0, "end": 9.0})).unwrap();
    let e = s.execute("edit.liftWorkArea", json!({})).unwrap_err();
    assert!(e.to_string().contains("transition"), "{e}");
    assert_eq!(s.active_comp().unwrap().layers.len(), n);
    assert!(layer(&s, b).clip.unwrap().transition_in.is_some());
    assert_eq!(span(&s, a), (t(0.0), t(10.0)));
    s.execute("comp.workArea", json!({"start": 9.0, "end": 15.0})).unwrap();
    s.execute("edit.liftWorkArea", json!({})).unwrap();
    let mut left: Vec<(Tick, Tick)> = s.active_comp().unwrap().layers.iter().map(|l| (l.in_point, l.out_point)).collect();
    left.sort();
    assert_eq!(left, vec![(t(0.0), t(9.0)), (t(15.0), t(19.0))], "nothing left under another clip");
    s.execute("edit.undo", json!({})).unwrap();
    // At its end (the outgoing clip's out point) the incoming clip splits.
    s.execute("clip.split", json!({"time": 10.0})).unwrap();
    assert_eq!(span(&s, b), (t(9.0), t(10.0)));
    assert!(layer(&s, b).clip.unwrap().transition_in.is_some());
}

/// A fade in on a clip with a transition dropped the transition and left both clips
/// overlapping at full (doubled sound); it's refused now. Removing a fade there still works.
#[test]
fn a_fade_in_on_a_transitioned_clip_is_refused() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let a = add(&mut s, mp4, 0, 0.0);
    let b = add(&mut s, mp4, 0, 10.0);
    s.execute("clip.transition", json!({"ripple": true, "layer": b.0, "length": 1.0})).unwrap();
    let e = s.execute("clip.fade", json!({"layers": [b.0], "edge": "in", "length": 1.0})).unwrap_err();
    assert!(e.to_string().contains("remove the transition first"), "{e}");
    assert!(layer(&s, b).clip.unwrap().transition_in.is_some());
    assert!(layer(&s, b).clip.unwrap().fade_in.is_none());
    assert_eq!((span(&s, a), span(&s, b)), ((t(0.0), t(10.0)), (t(9.0), t(19.0))));
    s.execute("clip.fade", json!({"layers": [b.0], "edge": "in", "length": 0.0})).unwrap();
    assert!(layer(&s, b).clip.unwrap().transition_in.is_some(), "a length-0 fade in removes nothing");
    s.execute("clip.fade", json!({"layers": [b.0], "edge": "out", "length": 1.0})).unwrap();
    assert!(layer(&s, b).clip.unwrap().fade_out.is_some());
    s.execute("clip.fade", json!({"layers": [a.0], "edge": "in", "length": 1.0})).unwrap();
    assert!(layer(&s, a).clip.unwrap().fade_in.is_some());
}

/// Transform ▸ Reset on a clip (the Edit view's menu sends `keepOpacity`) leaves
/// Opacity alone: the key it put at the playhead on a faded clip counted as hand-made (the
/// "keyed" badge, the fade re-planned around it). Without the param the Layer view resets Opacity
/// as before.
#[test]
fn a_clip_transform_reset_keeps_the_fade_keys() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let a = add(&mut s, mp4, 0, 0.0);
    s.execute("clip.fade", json!({"layers": [a.0], "edge": "in", "length": 1.0})).unwrap();
    let keys = |s: &Session| layer(s, a).props.prop(edit_sequence::OPACITY).unwrap().keys.clone();
    let before = keys(&s);
    assert!(!before.is_empty() && !edit_sequence::hand_keyed(&layer(&s, a)));
    s.execute("layer.transform", json!({"layers": [a.0], "op": "flipH"})).unwrap();
    s.set_time(t(5.0));
    s.execute("layer.transform", json!({"layers": [a.0], "op": "reset", "keepOpacity": true})).unwrap();
    let l = layer(&s, a);
    assert!(!edit_sequence::hand_keyed(&l), "no hand-made Opacity key");
    assert_eq!(keys(&s), before, "the bake's keys");
    assert_eq!(l.props.prop("transform/scale").unwrap().value_at(t(5.0)).as_vec3()[0], 100.0, "the rest of the transform still resets");
    // The Layer view's Reset (no param) resets Opacity too, as before.
    s.execute("layer.transform", json!({"layers": [a.0], "op": "reset"})).unwrap();
    assert!(edit_sequence::hand_keyed(&layer(&s, a)), "today's behaviour without keepOpacity");
}

/// The clip menu's Move to Track Above / Below send `clip.move {lanes: ±1}`: up is
/// a higher video track, and the move stops at the first track.
#[test]
fn clip_move_lanes_go_up_the_video_tracks() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let a = add(&mut s, mp4, 0, 0.0);
    let lane = |s: &Session| layer(s, a).clip.unwrap().video;
    s.execute("clip.move", json!({"layers": [a.0], "lanes": 1})).unwrap();
    assert_eq!(lane(&s), Some(1));
    s.execute("clip.move", json!({"layers": [a.0], "lanes": -1})).unwrap();
    s.execute("clip.move", json!({"layers": [a.0], "lanes": -1})).unwrap();
    assert_eq!(lane(&s), Some(0), "no track below V1");
}

/// What `id` shows (source seconds) at comp time `at`.
fn shown(s: &Session, id: LayerId, at: f64) -> f64 {
    let cid = s.active_comp_id().unwrap();
    let c = s.active_comp().unwrap();
    effectcraft_render::EvalCtx::new(&s.project, cid, c, t(at)).source_time(c.layer(id).unwrap()).seconds()
}

const FPS: f64 = 30.0;

/// A at 0-6 s (trimmed from its 10 s) and B at 7 s: a 1 s gap between them.
fn gap_session() -> (Session, LayerId, LayerId) {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let a = add(&mut s, mp4, 0, 0.0);
    s.execute("clip.trim", json!({"layers": [a.0], "edge": "out", "delta": -4.0})).unwrap();
    let b = add(&mut s, mp4, 0, 7.0);
    (s, a, b)
}

/// Hold Last Frame grows the clip to the next clip and holds its last picture
/// through Time Remap; its sound is detached first and stays as it was; one undo step.
#[test]
fn hold_last_frame_fills_the_gap_with_the_last_picture() {
    let (mut s, a, b) = gap_session();
    let steps = s.history.undo.len();
    s.execute("clip.holdLastFrame", json!({"layers": [a.0]})).unwrap();
    assert_eq!(span(&s, a), (t(0.0), t(7.0)), "ends where B starts");
    assert_eq!(span(&s, b), (t(7.0), t(17.0)), "B stays");
    assert!(layer(&s, a).props.get("timeRemap").is_some());
    let last = 6.0 - 1.0 / FPS;
    assert!((shown(&s, a, 3.0) - 3.0).abs() < 1e-3, "plays normally before the hold");
    assert!((shown(&s, a, 6.5) - last).abs() < 1e-3, "the last frame holds: {}", shown(&s, a, 6.5));
    assert!((shown(&s, a, 6.99) - last).abs() < 1e-3);
    // The sound is its own clip and keeps its length.
    let c = s.active_comp().unwrap();
    let sound: Vec<_> = c.layers.iter().filter(|l| l.id != a && l.id != b && l.clip.as_ref().is_some_and(|m| m.audio.is_some() && m.video.is_none())).collect();
    assert_eq!(sound.len(), 1);
    assert_eq!((sound[0].in_point, sound[0].out_point), (t(0.0), t(6.0)));
    assert_eq!(s.history.undo.len(), steps + 1, "one undo step");
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(span(&s, a), (t(0.0), t(6.0)));
    assert!(layer(&s, a).props.get("timeRemap").is_none());
    assert!(layer(&s, a).clip.unwrap().audio.is_some(), "joined again");
}

#[test]
fn hold_last_frame_without_room_is_refused_unless_ripple_is_on() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let a = add(&mut s, mp4, 0, 0.0);
    let b = add(&mut s, mp4, 0, 10.0);
    let steps = s.history.undo.len();
    let e = s.execute("clip.holdLastFrame", json!({"layers": [a.0]})).unwrap_err();
    assert!(e.to_string().contains("no room after the clip"), "{e}");
    assert_eq!((span(&s, a), span(&s, b), s.history.undo.len()), ((t(0.0), t(10.0)), (t(10.0), t(20.0)), steps), "nothing changed, not even the sound");
    // Ripple on: `length` is inserted and the clips after it move by it.
    s.execute("sequence.settings", json!({"ripple": "track"})).unwrap();
    s.execute("clip.holdLastFrame", json!({"layers": [a.0], "length": 2.0})).unwrap();
    assert_eq!(span(&s, a), (t(0.0), t(12.0)));
    assert_eq!(span(&s, b), (t(12.0), t(22.0)));
    assert!((shown(&s, a, 11.0) - (10.0 - 1.0 / FPS)).abs() < 1e-3);
    // A given length is cut to the gap when ripple is off.
    let (mut s, a, b) = gap_session();
    s.execute("clip.holdLastFrame", json!({"layers": [a.0], "length": 5.0})).unwrap();
    assert_eq!((span(&s, a).1, span(&s, b).0), (t(7.0), t(7.0)), "never overlaps B");
}

#[test]
fn hold_last_frame_at_the_end_of_the_track_grows_the_sequence() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let a = add(&mut s, mp4, 0, 55.0);
    assert_eq!(span(&s, a).1, t(65.0));
    s.execute("clip.holdLastFrame", json!({"layers": [a.0]})).unwrap();
    assert_eq!(span(&s, a).1, t(67.0), "2 s more");
    assert!(s.active_comp().unwrap().duration >= t(67.0));
}

/// A reversed clip shows the start of its source last: that frame holds.
#[test]
fn hold_last_frame_of_a_reversed_clip_holds_what_it_showed_last() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let a = add(&mut s, mp4, 0, 0.0);
    let _b = add(&mut s, mp4, 0, 12.0);
    s.execute("layer.timeReverse", json!({"layers": [a.0]})).unwrap();
    let last = shown(&s, a, 10.0 - 1.0 / FPS);
    assert!(last.abs() < 0.05, "reversed: the source's start is last, {last}");
    s.execute("clip.holdLastFrame", json!({"layers": [a.0]})).unwrap();
    assert_eq!(span(&s, a).1, t(12.0));
    assert!((shown(&s, a, 11.0) - last).abs() < 1e-3, "{} vs {last}", shown(&s, a, 11.0));
    assert!((shown(&s, a, 5.0) - 5.0).abs() < 0.05, "still plays backwards before the end");
}

#[test]
fn hold_last_frame_refuses_stills_locked_clips_and_a_transition_at_the_out_point() {
    let (mut s, a, b) = gap_session();
    let png = import(&mut s, "/m/still.png");
    let p = add(&mut s, png, 1, 0.0);
    assert!(s.execute("clip.holdLastFrame", json!({"layers": [p.0]})).is_err(), "a still already holds");
    s.execute("tracks.set", json!({"index": 0, "locked": true})).unwrap();
    let e = s.execute("clip.holdLastFrame", json!({"layers": [a.0]})).unwrap_err();
    assert!(e.to_string().contains("locked"), "{e}");
    s.execute("tracks.set", json!({"index": 0, "locked": false})).unwrap();
    // B dissolves in over A's tail.
    s.execute("clip.move", json!({"layers": [b.0], "delta": -1.0})).unwrap();
    s.execute("clip.transition", json!({"ripple": true, "layer": b.0, "length": 0.5})).unwrap();
    let e = s.execute("clip.holdLastFrame", json!({"layers": [a.0]})).unwrap_err();
    assert!(e.to_string().contains("transition"), "{e}");
}

/// New ▸ Solid / Adjustment Layer in an empty lane: a clip at the time and track,
/// one undo step each.
#[test]
fn add_layer_places_a_solid_and_an_adjustment_layer() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let a = add(&mut s, mp4, 0, 0.0);
    let steps = s.history.undo.len();
    let r = s.execute("clip.addLayer", json!({"kind": "solid", "time": 3.0, "lane": 1})).unwrap();
    let id = LayerId(r["layer"].as_u64().unwrap());
    assert_eq!(span(&s, id), (t(3.0), t(8.0)));
    assert_eq!(layer(&s, id).clip.unwrap().video, Some(1), "on V2");
    assert!(matches!(layer(&s, id).source, effectcraft_project::LayerSource::Solid { .. }));
    assert_eq!(s.history.undo.len(), steps + 1, "one undo step");
    // V2 is above V1 in the stack.
    let order: Vec<LayerId> = s.active_comp().unwrap().layers.iter().map(|l| l.id).collect();
    assert_eq!(order, vec![id, a]);
    s.execute("edit.undo", json!({})).unwrap();
    assert!(s.active_comp().unwrap().layer(id).is_none(), "the layer is gone with the placement");
    // Adjustment clips — an adjustment layer takes a free video track above the clips.
    let steps = s.history.undo.len();
    let r = s.execute("clip.addLayer", json!({"kind": "adjustment", "time": 3.0, "duration": 2.0})).unwrap();
    let adj = LayerId(r["layer"].as_u64().unwrap());
    assert_eq!(span(&s, adj), (t(3.0), t(5.0)));
    assert!(layer(&s, adj).switches.adjustment);
    let c = s.active_comp().unwrap();
    let lay = edit_sequence::layout(&s.project, c);
    assert!(lay.bar(adj, BarKind::Video).is_some_and(|b| b.lane == 1), "on V2");
    assert_eq!(c.layers.first().map(|l| l.id), Some(adj), "above the clip under it");
    assert_eq!(span(&s, a), (t(0.0), t(10.0)), "nothing underneath is cut");
    assert_eq!(s.history.undo.len(), steps + 1);
    s.execute("edit.undo", json!({})).unwrap();
    assert!(s.active_comp().unwrap().layer(adj).is_none());
    // A shape layer.
    let r = s.execute("clip.addLayer", json!({"kind": "shape", "time": 1.0, "lane": 1})).unwrap();
    assert_eq!(span(&s, LayerId(r["layer"].as_u64().unwrap())), (t(1.0), t(6.0)));
}

#[test]
fn add_layer_overwrites_or_inserts_by_ripple_and_refuses_a_locked_track() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let a = add(&mut s, mp4, 0, 0.0);
    // Over the clip on V1 without ripple: A is cut where the solid starts.
    let r = s.execute("clip.addLayer", json!({"kind": "solid", "time": 4.0, "lane": 0, "duration": 2.0})).unwrap();
    let id = LayerId(r["layer"].as_u64().unwrap());
    assert_eq!(span(&s, id), (t(4.0), t(6.0)));
    assert_eq!(span(&s, a), (t(0.0), t(4.0)));
    // Ripple on: inserted at 1 s, the clips after it move by its length.
    s.execute("sequence.settings", json!({"ripple": "track"})).unwrap();
    let r = s.execute("clip.addLayer", json!({"kind": "solid", "time": 1.0, "lane": 0, "duration": 2.0})).unwrap();
    let ins = LayerId(r["layer"].as_u64().unwrap());
    assert_eq!(span(&s, ins), (t(1.0), t(3.0)));
    assert_eq!(span(&s, id), (t(6.0), t(8.0)), "pushed by 2 s");
    // A locked track takes no new clip, and nothing is made.
    s.execute("tracks.set", json!({"index": 1, "locked": true})).unwrap();
    let n = s.active_comp().unwrap().layers.len();
    let e = s.execute("clip.addLayer", json!({"kind": "solid", "time": 0.0, "lane": 1})).unwrap_err();
    assert!(e.to_string().contains("locked"), "{e}");
    assert_eq!(s.active_comp().unwrap().layers.len(), n);
    assert!(s.execute("clip.addLayer", json!({"kind": "star"})).is_err());
}

/// The clip menu's Transition ▸ Duration sends `clip.transition {layer, length}`:
/// the overlap becomes that long, a curve change afterwards keeps it, and undo restores it.
#[test]
fn a_transition_duration_sets_the_overlap_and_a_curve_change_keeps_it() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let a = add(&mut s, mp4, 0, 0.0);
    let b = add(&mut s, mp4, 0, 10.0);
    let overlap = |s: &Session| span(s, a).1 - span(s, b).0;
    s.execute("clip.transition", json!({"ripple": true, "layer": b.0, "length": 0.5})).unwrap();
    assert_eq!(overlap(&s), t(0.5));
    s.execute("clip.transition", json!({"ripple": true, "layer": b.0, "length": 1.0})).unwrap();
    assert_eq!(overlap(&s), t(1.0));
    s.execute("clip.transition", json!({"ripple": true, "layer": b.0, "curve": "sharp"})).unwrap();
    assert_eq!(overlap(&s), t(1.0), "a curve change keeps the length");
    s.execute("edit.undo", json!({})).unwrap();
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(overlap(&s), t(0.5));
    // The out-point form.
    s.execute("clip.transition", json!({"ripple": true, "layer": a.0, "edge": "out", "length": 2.0})).unwrap();
    assert_eq!(overlap(&s), t(2.0));
}

/// The ruler marker menu's Convert to Layer Marker puts the comp marker on the
/// selected clip's layer at the same comp time.
#[test]
fn a_comp_marker_converts_to_a_marker_on_the_selected_clip() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let _ = add(&mut s, mp4, 0, 0.0);
    let b = add(&mut s, mp4, 0, 10.0);
    s.set_time(t(12.0));
    s.execute("comp.addMarker", json!({})).unwrap();
    s.execute("layer.select", json!({"layers": [b.0]})).unwrap();
    s.execute("markers.convert", json!({"index": 0})).unwrap();
    assert!(s.active_comp().unwrap().markers.is_empty());
    let l = layer(&s, b);
    assert_eq!(l.markers.len(), 1);
    assert_eq!(l.comp_time(l.markers[0].time), t(12.0));
}

/// A rippled Hold Last Frame refuses to run the held clip onto a locked clip
/// after it (locked clips stay where a ripple leaves them; the hold overlapped it).
#[test]
fn rippled_hold_last_frame_refuses_a_locked_clip_in_the_way() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let a = add(&mut s, mp4, 0, 0.0);
    let b = add(&mut s, mp4, 0, 10.0);
    s.execute("layer.setSwitch", json!({"layers": [b.0], "switch": "lock", "value": true})).unwrap();
    s.execute("sequence.settings", json!({"ripple": "track"})).unwrap();
    let steps = s.history.undo.len();
    let e = s.execute("clip.holdLastFrame", json!({"layers": [a.0], "length": 2.0})).unwrap_err();
    assert!(e.to_string().contains("locked clip"), "{e}");
    assert_eq!((span(&s, a), span(&s, b), s.history.undo.len()), ((t(0.0), t(10.0)), (t(10.0), t(20.0)), steps), "nothing changed, not even the sound");
    let c = s.active_comp().unwrap();
    assert!(effectcraft_engine::commands::edit_tracks::hold_refusal(&s.project, c, &[a]).is_some(), "the menu row is disabled");
}

/// A rippled Hold Last Frame moves the clips after it on its sound's track
/// too, as a rippled trim of it does: the next clip's sound ran onto the music after it there.
#[test]
fn rippled_hold_last_frame_ripples_the_sound_track_too() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let wav = import(&mut s, "/m/b.wav");
    let a = add(&mut s, mp4, 0, 0.0);
    let b = add(&mut s, mp4, 0, 10.0);
    let w = add(&mut s, wav, 0, 20.0);
    assert_eq!(layer(&s, w).clip.unwrap().audio, layer(&s, b).clip.unwrap().audio, "B's sound and the music share A1");
    s.execute("sequence.settings", json!({"ripple": "track"})).unwrap();
    s.execute("clip.holdLastFrame", json!({"layers": [a.0], "length": 2.0})).unwrap();
    assert_eq!(span(&s, a), (t(0.0), t(12.0)));
    assert_eq!(span(&s, b), (t(12.0), t(22.0)));
    assert_eq!(span(&s, w).0, t(22.0), "the music follows B's sound");
    // A's own sound stays as it was.
    let c = s.active_comp().unwrap();
    let sound: Vec<_> = c.layers.iter().filter(|l| ![a, b, w].contains(&l.id)).collect();
    assert_eq!(sound.len(), 1);
    assert_eq!((sound[0].in_point, sound[0].out_point), (t(0.0), t(10.0)));
}

/// New ▸ Solid refused by the insert (a locked clip in the way) leaves no
/// layer and no undo step behind (the solid was made before the placement was refused).
#[test]
fn a_refused_add_layer_leaves_no_layer_behind() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let _a = add(&mut s, mp4, 0, 0.0);
    let b = add(&mut s, mp4, 0, 10.0);
    s.execute("layer.setSwitch", json!({"layers": [b.0], "switch": "lock", "value": true})).unwrap();
    s.execute("sequence.settings", json!({"ripple": "track"})).unwrap();
    let n = s.active_comp().unwrap().layers.len();
    let steps = s.history.undo.len();
    let e = s.execute("clip.addLayer", json!({"kind": "solid", "time": 9.0, "lane": 0, "duration": 2.0})).unwrap_err();
    assert!(e.to_string().contains("locked clip"), "{e}");
    assert_eq!(s.active_comp().unwrap().layers.len(), n, "no stray layer");
    assert_eq!(s.history.undo.len(), steps, "no undo step");
}

/// The clip menu's Hold Last Frame row is disabled exactly when the command
/// refuses: no room with ripple off, a transition at the out point, a locked clip.
#[test]
fn hold_refusal_matches_the_command() {
    use effectcraft_engine::commands::edit_tracks::hold_refusal;
    let (mut s, a, b) = gap_session();
    let why = |s: &Session, id: LayerId| hold_refusal(&s.project, s.active_comp().unwrap(), &[id]);
    assert_eq!(why(&s, a), None, "a gap after A");
    assert_eq!(why(&s, b), None, "the end of the track");
    s.execute("clip.move", json!({"layers": [b.0], "delta": -1.0})).unwrap();
    assert!(why(&s, a).is_some_and(|w| w.contains("no room")), "{:?}", why(&s, a));
    assert!(s.execute("clip.holdLastFrame", json!({"layers": [a.0]})).is_err());
    s.execute("clip.transition", json!({"ripple": true, "layer": b.0, "length": 0.5})).unwrap();
    assert!(why(&s, a).is_some_and(|w| w.contains("transition")), "{:?}", why(&s, a));
    s.execute("layer.setSwitch", json!({"layers": [b.0], "switch": "lock", "value": true})).unwrap();
    assert!(why(&s, b).is_some_and(|w| w.contains("locked")), "{:?}", why(&s, b));
}

// ---- locked clips and the frame grid

fn lock(s: &mut Session, id: LayerId, on: bool) {
    s.execute("layer.setSwitch", json!({"layers": [id.0], "switch": "lock", "value": on})).unwrap();
}

fn err(r: effectcraft_engine::Result<Value>) -> String {
    match r {
        Ok(v) => panic!("expected a refusal, got {v}"),
        Err(e) => e.to_string(),
    }
}

/// An overwrite (a drop, Paste, a nudge, a one-shot move, New ▸ Solid) refuses to
/// land on a locked clip: it left locked clips alone, so both stayed stacked on the track.
#[test]
fn overwrites_refuse_to_land_on_a_locked_clip() {
    let mut s = session();
    s.prefs.import.still_seconds = 2.0;
    let png = import(&mut s, "/m/still.png");
    let a = add(&mut s, png, 0, 0.0);
    let l = add(&mut s, png, 0, 4.0);
    let x = add(&mut s, png, 1, 10.0);
    s.execute("clip.move", json!({"layers": [a.0], "delta": 2.0})).unwrap();
    lock(&mut s, l, true);
    let n = s.active_comp().unwrap().layers.len();
    let steps = s.history.undo.len();
    assert!(err(s.execute("clip.add", json!({"item": png, "lane": 0, "time": 5.0}))).contains("locked clip `"));
    s.execute("layer.select", json!({"layers": [x.0]})).unwrap();
    s.execute("clip.copy", json!({})).unwrap();
    s.execute("time.set", json!({"time": 5.0})).unwrap();
    assert!(err(s.execute("clip.paste", json!({"lane": 0}))).contains("locked clip"));
    s.execute("layer.select", json!({"layers": [a.0]})).unwrap();
    assert!(err(s.execute("clip.nudge", json!({"frames": 1}))).contains("locked clip"));
    assert!(err(s.execute("clip.move", json!({"layers": [a.0], "delta": 1.0}))).contains("locked clip"));
    assert!(err(s.execute("clip.addLayer", json!({"kind": "solid", "time": 3.0, "lane": 0, "duration": 2.0}))).contains("locked clip"));
    assert_eq!((span(&s, a), span(&s, l)), ((t(2.0), t(4.0)), (t(4.0), t(6.0))), "nothing moved");
    assert_eq!((s.active_comp().unwrap().layers.len(), s.history.undo.len()), (n, steps), "no stray layer, no undo step");
    // Up to it, or on another track, is fine.
    s.execute("clip.add", json!({"item": png, "lane": 0, "time": 6.0})).unwrap();
    s.execute("clip.paste", json!({"lane": 1})).unwrap();
}

/// A move drag stops at a locked clip's edge (the drop's overwrite leaves locked
/// clips alone, so the clips stayed stacked), from either side; a track change onto it is refused
/// (the timeline then moves the clip in time only).
#[test]
fn a_move_drag_stops_at_a_locked_clip() {
    let mut s = session();
    s.prefs.import.still_seconds = 2.0;
    let png = import(&mut s, "/m/still.png");
    let a = add(&mut s, png, 0, 0.0);
    let l = add(&mut s, png, 0, 4.0);
    let b = add(&mut s, png, 0, 8.0);
    let c = add(&mut s, png, 1, 4.5);
    lock(&mut s, l, true);
    let step = |s: &mut Session, id: LayerId, d: f64, key: &str| {
        s.execute("clip.move", json!({"layers": [id.0], "delta": d, "merge": key})).unwrap()["delta"].as_f64().unwrap()
    };
    assert!((step(&mut s, a, 1.5, "drag-a") - 1.5).abs() < 1e-9);
    assert!((step(&mut s, a, 1.5, "drag-a") - 0.5).abs() < 1e-9, "stops at the locked clip's start");
    assert_eq!(step(&mut s, a, 1.0, "drag-a"), 0.0);
    s.execute("clip.move", json!({"layers": [a.0], "resolve": true, "merge": "drag-a"})).unwrap();
    assert!((step(&mut s, b, -3.0, "drag-b") + 2.0).abs() < 1e-9, "stops at its end");
    s.execute("clip.move", json!({"layers": [b.0], "resolve": true, "merge": "drag-b"})).unwrap();
    assert_eq!((span(&s, a), span(&s, l), span(&s, b)), ((t(2.0), t(4.0)), (t(4.0), t(6.0)), (t(6.0), t(8.0))));
    assert!(err(s.execute("clip.move", json!({"layers": [c.0], "lanes": -1, "merge": "drag-c"}))).contains("locked clip"));
    assert_eq!(video_lane(&s, c), Some(1));
    // Unlocked, the drag runs on (the drop makes a crossfade there, as before).
    lock(&mut s, l, false);
    assert!((step(&mut s, a, 1.0, "drag-a2") - 1.0).abs() < 1e-9);
    s.execute("clip.move", json!({"layers": [a.0], "resolve": true, "merge": "drag-a2"})).unwrap();
    assert_eq!(span(&s, a), (t(3.0), t(5.0)));
}

/// A rippled edit that lengthens a clip (an out-edge or in-edge trim, its drag, a
/// rate stretch, Speed / Duration) doesn't run the clip, or a clip it pushes, onto a locked clip
/// (it stays where a ripple leaves it): a drag stops before it, a one-shot edit is refused. 0070
/// review: `clip.trim {edge: out, delta: +2}` ran A over the locked clip after it.
#[test]
fn a_ripple_extension_stops_before_a_locked_clip() {
    let mut s = session();
    s.prefs.import.still_seconds = 2.0;
    let mp4 = import(&mut s, "/m/a.mp4");
    let png = import(&mut s, "/m/still.png");
    let a = add(&mut s, mp4, 0, 0.0);
    s.execute("clip.trim", json!({"layers": [a.0], "edge": "in", "delta": 2.0})).unwrap();
    s.execute("clip.trim", json!({"layers": [a.0], "edge": "out", "delta": -4.0})).unwrap();
    let c = add(&mut s, png, 0, 6.0);
    let l = add(&mut s, png, 0, 9.0);
    lock(&mut s, l, true);
    s.execute("sequence.settings", json!({"ripple": "track"})).unwrap();
    let start = ((t(2.0), t(6.0)), (t(6.0), t(8.0)), (t(9.0), t(11.0)));
    let now = |s: &Session| (span(s, a), span(s, c), span(s, l));
    let trim = |s: &mut Session, edge: &str, d: f64, merge: Option<&str>| {
        let mut p = json!({"layers": [a.0], "edge": edge, "delta": d});
        if let Some(k) = merge {
            p["merge"] = json!(k);
        }
        s.execute("clip.trim", p)
    };
    // Out edge: +1 fits (C ends at the locked clip's start), +2 is refused, a drag stops at +1.
    trim(&mut s, "out", 1.0, None).unwrap();
    assert_eq!((span(&s, a), span(&s, c)), ((t(2.0), t(7.0)), (t(7.0), t(9.0))));
    s.execute("edit.undo", json!({})).unwrap();
    assert!(err(trim(&mut s, "out", 2.0, None)).contains("locked clip `"));
    assert_eq!(now(&s), start, "nothing changed");
    assert!((trim(&mut s, "out", 2.0, Some("t-out")).unwrap()["delta"].as_f64().unwrap() - 1.0).abs() < 1e-9);
    trim(&mut s, "out", 0.0, Some("t-out")).unwrap();
    assert_eq!(span(&s, c), (t(7.0), t(9.0)));
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(now(&s), start);
    // In edge (rippled: the clip keeps its place and grows at the end): the same.
    assert!(err(trim(&mut s, "in", -2.0, None)).contains("locked clip"));
    assert!((trim(&mut s, "in", -2.0, Some("t-in")).unwrap()["delta"].as_f64().unwrap() + 1.0).abs() < 1e-9);
    assert_eq!((span(&s, a), span(&s, c)), ((t(2.0), t(7.0)), (t(7.0), t(9.0))));
    s.execute("edit.undo", json!({})).unwrap();
    // Rate stretch and Speed / Duration.
    assert!(err(s.execute("clip.stretch", json!({"layers": [a.0], "edge": "out", "delta": 2.0}))).contains("locked clip"));
    let r = s.execute("clip.stretch", json!({"layers": [a.0], "edge": "out", "delta": 2.0, "merge": "st"})).unwrap();
    assert!((r["delta"].as_f64().unwrap() - 1.0).abs() < 1e-9);
    s.execute("edit.undo", json!({})).unwrap();
    assert!(err(s.execute("layer.timeStretch", json!({"layers": [a.0], "percent": 150.0}))).contains("locked clip"));
    assert_eq!(now(&s), start, "nothing changed");
    // Unlocked, the ripple runs on as before.
    lock(&mut s, l, false);
    trim(&mut s, "out", 2.0, None).unwrap();
    assert_eq!(span(&s, l), (t(11.0), t(13.0)));
}

/// A shorter transition moves its clip and the clips after it right: not onto a
/// locked clip.
#[test]
fn a_shorter_transition_stops_before_a_locked_clip() {
    let mut s = session();
    s.prefs.import.still_seconds = 2.0;
    let png = import(&mut s, "/m/still.png");
    let _a = add(&mut s, png, 0, 0.0);
    let b = add(&mut s, png, 0, 2.0);
    s.execute("clip.transition", json!({"ripple": true, "layer": b.0})).unwrap();
    assert_eq!(span(&s, b), (t(1.0), t(3.0)));
    let l = add(&mut s, png, 0, 3.0);
    lock(&mut s, l, true);
    assert!(err(s.execute("clip.transition", json!({"ripple": true, "layer": b.0, "length": 0.2}))).contains("locked clip"));
    assert_eq!((span(&s, b), span(&s, l)), ((t(1.0), t(3.0)), (t(3.0), t(5.0))));
    // Its kind changes (the length stays), and a longer one moves them left: fine.
    s.execute("clip.transition", json!({"ripple": true, "layer": b.0, "kind": "dip"})).unwrap();
    s.execute("clip.transition", json!({"ripple": true, "layer": b.0, "length": 2.0})).unwrap();
}

/// A move, delete, rate stretch, roll or split refuses while a linked part (the
/// clip's detached sound) is locked (the picture moved and its locked sound stayed: out of sync);
/// a split at the playhead with nothing selected skips that clip; Clip Volume still works.
#[test]
fn moving_or_deleting_a_clip_with_a_locked_linked_part_is_refused() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let png = import(&mut s, "/m/still.png");
    let a = add(&mut s, mp4, 0, 0.0);
    let _b = add(&mut s, mp4, 0, 10.0);
    let x = add(&mut s, png, 1, 0.0);
    let aa = detach(&mut s, a);
    lock(&mut s, aa, true);
    s.execute("layer.select", json!({"layers": [a.0]})).unwrap();
    let refused = |s: &mut Session, cmd: &str, p: Value| assert!(err(s.execute(cmd, p)).contains("linked clip is locked"), "{cmd}");
    refused(&mut s, "clip.move", json!({"layers": [a.0], "delta": 1.0}));
    refused(&mut s, "clip.delete", json!({"layers": [a.0]}));
    refused(&mut s, "clip.rippleDelete", json!({"layers": [a.0]}));
    refused(&mut s, "clip.stretch", json!({"layers": [a.0], "edge": "out", "delta": -1.0}));
    refused(&mut s, "clip.roll", json!({"layers": [a.0], "delta": -1.0}));
    refused(&mut s, "clip.split", json!({"layers": [a.0], "time": 5.0}));
    assert_eq!((span(&s, a), span(&s, aa)), ((t(0.0), t(10.0)), (t(0.0), t(10.0))), "in sync");
    // Nothing selected: the split cuts the other clips under the playhead only.
    s.execute("layer.select", json!({"layers": []})).unwrap();
    let made = s.execute("clip.split", json!({"time": 2.0})).unwrap();
    assert_eq!(made.as_array().map(Vec::len), Some(1));
    assert_eq!(span(&s, x), (t(0.0), t(2.0)));
    assert_eq!((span(&s, a), span(&s, aa)), ((t(0.0), t(10.0)), (t(0.0), t(10.0))));
    // Clip Volume and an unlinked (Alt) move are fine.
    s.execute("clip.gain", json!({"layers": [a.0], "db": -6.0})).unwrap();
    s.execute("clip.move", json!({"layers": [a.0], "lanes": 2, "unlinked": true})).unwrap();
    assert_eq!(video_lane(&s, a), Some(2));
}

/// Clip edges stay on the sequence's frame grid: a trim, roll or slide stopped at a
/// 23.976 fps source's end (between a 30 fps sequence's frames), and a transition on a 5-frame
/// clip took 2.5 frames.
#[test]
fn edges_stay_on_the_frame_grid() {
    let fr = FrameRate::FPS_30;
    let f = |n: i64| fr.tick_of(n);
    let on_grid = |x: Tick| fr.snap(x) == x;
    let mut s = session();
    s.prefs.import.still_seconds = 2.0;
    let v = import(&mut s, "/m/b_23976.mp4");
    let mp4 = import(&mut s, "/m/a.mp4");
    let png = import(&mut s, "/m/still.png");
    let a = add(&mut s, v, 0, 0.0);
    assert!(!on_grid(FrameRate::FPS_23_976.tick_of(241)), "the source ends between frames");
    // Trim: the out edge stops at the source's last whole frame.
    s.execute("clip.trim", json!({"layers": [a.0], "edge": "out", "delta": -2.0})).unwrap();
    s.execute("clip.trim", json!({"layers": [a.0], "edge": "out", "delta": 5.0})).unwrap();
    assert_eq!(span(&s, a).1, f(301));
    // Roll: the same.
    s.execute("clip.trim", json!({"layers": [a.0], "edge": "out", "delta": -2.0})).unwrap();
    let b = add(&mut s, mp4, 0, f(241).seconds());
    s.execute("clip.roll", json!({"layers": [a.0], "delta": 5.0})).unwrap();
    assert_eq!((span(&s, a).1, span(&s, b).0), (f(301), f(301)));
    s.execute("edit.undo", json!({})).unwrap();
    s.execute("edit.undo", json!({})).unwrap();
    // Slide: a clip after it moves only as far as its neighbour's source allows.
    let m = add(&mut s, png, 0, f(241).seconds());
    s.execute("clip.slide", json!({"layers": [m.0], "delta": 3.0})).unwrap();
    assert_eq!((span(&s, a).1, span(&s, m).0), (f(301), f(301)));
    // A transition on a 5-frame clip: two frames, not 2.5.
    s.prefs.import.still_seconds = 5.0 / 30.0;
    let p1 = add(&mut s, png, 1, f(600).seconds());
    let p2 = add(&mut s, png, 1, f(605).seconds());
    assert_eq!(span(&s, p1), (f(600), f(605)));
    s.execute("clip.transition", json!({"ripple": true, "layer": p2.0})).unwrap();
    assert_eq!(span(&s, p2).0, f(603));
    for l in &s.active_comp().unwrap().layers {
        assert!(on_grid(l.in_point) && on_grid(l.out_point), "{}: {:?}", l.name, (l.in_point, l.out_point));
    }
}

// ---- coverage (SEQ A1.8)

/// The keys of `path` on `id` and whether each is one the last bake wrote.
fn bake_keys(s: &Session, id: LayerId, path: &str) -> Vec<(Tick, bool)> {
    let l = layer(s, id);
    let baked = l.clip.as_ref().map(|c| c.baked.clone()).unwrap_or_default();
    l.props.prop(path).map(|p| p.keys.iter().map(|k| (k.time, baked.iter().any(|b| b.is(path, k)))).collect()).unwrap_or_default()
}

/// Undo and redo of a fade bring back the bake's bookkeeping with its keys, so the
/// next edit's bake replaces exactly them (no stray or doubled keys, no "keyed" badge).
#[test]
fn undo_and_redo_keep_the_bake_bookkeeping() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let a = add(&mut s, mp4, 0, 0.0);
    s.execute("clip.fade", json!({"layers": [a.0], "edge": "in", "length": 1.0})).unwrap();
    let faded = (bake_keys(&s, a, edit_sequence::OPACITY), bake_keys(&s, a, edit_sequence::LEVELS), layer(&s, a).clip.unwrap().baked);
    assert_eq!(faded.0, vec![(t(0.0), true), (t(1.0), true)]);
    assert!(faded.1.len() > 2 && faded.1.iter().all(|k| k.1));
    s.execute("edit.undo", json!({})).unwrap();
    assert!(bake_keys(&s, a, edit_sequence::OPACITY).is_empty() && layer(&s, a).clip.unwrap().baked.is_empty());
    s.execute("edit.redo", json!({})).unwrap();
    assert_eq!((bake_keys(&s, a, edit_sequence::OPACITY), bake_keys(&s, a, edit_sequence::LEVELS), layer(&s, a).clip.unwrap().baked), faded);
    // The next bake (the fade follows a trimmed in point) replaces exactly the redone keys.
    s.execute("clip.trim", json!({"layers": [a.0], "edge": "in", "delta": 2.0})).unwrap();
    assert_eq!(bake_keys(&s, a, edit_sequence::OPACITY), vec![(t(2.0), true), (t(3.0), true)]);
    assert_eq!(bake_keys(&s, a, edit_sequence::LEVELS).len(), faded.1.len());
    assert!(!edit_sequence::hand_keyed(&layer(&s, a)));
}

/// A reversed clip through trim, split, slip, rate stretch, paste and a transition:
/// its source covers the clip, each edit keeps the frames it should, and it stays reversed.
#[test]
fn reversed_clips_trim_split_slip_stretch_paste_and_transition() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let a = add(&mut s, mp4, 0, 0.0);
    s.execute("layer.timeReverse", json!({"layers": [a.0]})).unwrap();
    let near = |x: f64, y: f64| (x - y).abs() < 0.05;
    let at4 = shown(&s, a, 4.0);
    assert!(near(at4, 6.0), "{at4}");
    // Trim: the edge stops at the source's end; the frames under the clip stay.
    s.execute("clip.trim", json!({"layers": [a.0], "edge": "out", "delta": 3.0})).unwrap();
    assert_eq!(span(&s, a), (t(0.0), t(10.0)), "no source past the end");
    s.execute("clip.trim", json!({"layers": [a.0], "edge": "in", "delta": 2.0})).unwrap();
    assert_eq!(span(&s, a), (t(2.0), t(10.0)));
    assert!(near(shown(&s, a, 4.0), at4));
    // Slip: the source moves under it (its limit: `a_reversed_clip_slips_no_further_than_its_source`).
    let r = s.execute("clip.slip", json!({"layers": [a.0], "delta": 1.0})).unwrap();
    assert_eq!(r["delta"].as_f64(), Some(1.0));
    assert!(near(shown(&s, a, 4.0), at4 + 1.0) && layer(&s, a).stretch < 0.0);
    s.execute("edit.undo", json!({})).unwrap();
    // Split: the tail shows what the clip showed there.
    let before = shown(&s, a, 7.0);
    let tail = LayerId(s.execute("clip.split", json!({"layers": [a.0], "time": 6.0})).unwrap()[0].as_u64().unwrap());
    assert!(near(shown(&s, tail, 7.0), before));
    s.execute("edit.undo", json!({})).unwrap();
    // Rate stretch of the out edge: the in point keeps its frame, the clip stays reversed.
    let first = shown(&s, a, 2.0);
    s.execute("clip.stretch", json!({"layers": [a.0], "edge": "out", "delta": 8.0})).unwrap();
    assert!(near(shown(&s, a, 2.0), first) && layer(&s, a).stretch < 0.0);
    s.execute("edit.undo", json!({})).unwrap();
    // Paste: the copy is reversed too and shows the same frames.
    s.execute("layer.select", json!({"layers": [a.0]})).unwrap();
    s.execute("clip.copy", json!({})).unwrap();
    s.execute("time.set", json!({"time": 30.0})).unwrap();
    let copy = LayerId(s.execute("clip.paste", json!({})).unwrap()["layers"][0].as_u64().unwrap());
    assert!(layer(&s, copy).stretch < 0.0 && near(shown(&s, copy, 32.0), shown(&s, a, 4.0)));
    // A transition into the clip after it: the overlap comes from moving that clip.
    let b = add(&mut s, mp4, 0, 10.0);
    s.execute("clip.transition", json!({"ripple": true, "layer": b.0})).unwrap();
    assert_eq!((span(&s, a), span(&s, b).0), ((t(2.0), t(10.0)), t(9.0)));
    assert!(near(shown(&s, a, 9.5), 0.5) && layer(&s, a).stretch < 0.0);
}

/// Clip Volume moves a hand-made Audio Levels key and leaves the fade's keys to the
/// bake, which re-bakes them from the new level.
#[test]
fn clip_gain_moves_hand_keys_and_rebakes_a_fade() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let a = add(&mut s, mp4, 0, 0.0);
    s.execute("prop.addKey", json!({"layer": a.0, "path": edit_sequence::LEVELS, "time": 5.0, "value": [-3.0, -3.0]})).unwrap();
    s.execute("clip.fade", json!({"layers": [a.0], "edge": "in", "length": 1.0})).unwrap();
    s.execute("clip.gain", json!({"layers": [a.0], "delta": -6.0})).unwrap();
    let l = layer(&s, a);
    let keys = &l.props.prop(edit_sequence::LEVELS).unwrap().keys;
    let at = |x: f64| match keys.iter().find(|k| k.time == t(x)).map(|k| &k.value) {
        Some(effectcraft_keyframe::Value::Vec2(v)) => v[0],
        other => panic!("{other:?}"),
    };
    assert!((at(5.0) + 9.0).abs() < 1e-9, "the hand key moved by -6 dB");
    assert!((at(1.0) + 9.0).abs() < 1e-6, "the fade ends at the new level: {}", at(1.0));
    assert!(edit_sequence::hand_keyed(&l), "the hand key is still the user's");
    assert_eq!(bake_keys(&s, a, edit_sequence::LEVELS).iter().filter(|k| !k.1).count(), 1, "only the hand key is not the bake's");
}

/// Deleting the sound track (with its clips) of a joined clip with a fade keeps its
/// picture and its picture fade; nothing of the sound fade is left baked.
#[test]
fn deleting_the_sound_track_of_a_faded_joined_clip_keeps_its_picture() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let a = add(&mut s, mp4, 0, 0.0);
    s.execute("clip.fade", json!({"layers": [a.0], "edge": "out", "length": 1.0})).unwrap();
    s.execute("tracks.add", json!({"audio": true})).unwrap();
    s.execute("tracks.delete", json!({"audio": true, "index": 0, "clips": true})).unwrap();
    let l = layer(&s, a);
    let m = l.clip.clone().unwrap();
    assert_eq!((m.video, m.audio, l.switches.audio), (Some(0), None, false));
    assert!(m.fade_out.is_some_and(|f| f.video));
    assert_eq!(bake_keys(&s, a, edit_sequence::OPACITY), vec![(t(9.0), true), (t(10.0), true)]);
    assert!(!edit_sequence::hand_keyed(&l));
    info(&mut s);
}

/// Stills and solids (no source end) as the neighbours of a roll or a slide.
#[test]
fn stills_and_solids_roll_and_slide_as_neighbours() {
    let mut s = session();
    s.prefs.import.still_seconds = 2.0;
    let png = import(&mut s, "/m/still.png");
    let p1 = add(&mut s, png, 0, 0.0);
    let p2 = add(&mut s, png, 0, 2.0);
    s.execute("clip.roll", json!({"layers": [p1.0], "delta": 1.0})).unwrap();
    assert_eq!((span(&s, p1), span(&s, p2)), ((t(0.0), t(3.0)), (t(3.0), t(4.0))));
    s.execute("clip.roll", json!({"layers": [p1.0], "delta": -2.5})).unwrap();
    assert_eq!((span(&s, p1), span(&s, p2)), ((t(0.0), t(0.5)), (t(0.5), t(4.0))));
    let solid = LayerId(s.execute("clip.addLayer", json!({"kind": "solid", "time": 4.0, "lane": 0, "duration": 2.0})).unwrap()["layer"].as_u64().unwrap());
    let p3 = add(&mut s, png, 0, 6.0);
    s.execute("clip.slide", json!({"layers": [solid.0], "delta": 1.0})).unwrap();
    assert_eq!((span(&s, p2).1, span(&s, solid), span(&s, p3)), (t(5.0), (t(5.0), t(7.0)), (t(7.0), t(8.0))));
    s.execute("clip.roll", json!({"layers": [solid.0], "delta": -1.0})).unwrap();
    assert_eq!((span(&s, solid), span(&s, p3)), ((t(5.0), t(6.0)), (t(6.0), t(8.0))));
}

/// Two clips of a precomp make a transition; the outgoing one stops at its comp's
/// end (a trim or roll can't run past it).
#[test]
fn precomp_clips_make_a_transition_within_their_comp() {
    let mut s = session();
    let master = s.active_comp_id().unwrap();
    s.execute("comp.new", json!({"name": "Pre", "width": 64, "height": 36, "frameRate": 30, "duration": 4})).unwrap();
    let pre = s.active_comp_id().unwrap();
    s.execute("comp.open", json!({"comp": master.0})).unwrap();
    let c1 = add(&mut s, pre.0, 0, 0.0);
    let c2 = add(&mut s, pre.0, 0, 4.0);
    s.execute("clip.transition", json!({"ripple": true, "layer": c2.0})).unwrap();
    assert_eq!((span(&s, c1), span(&s, c2)), ((t(0.0), t(4.0)), (t(3.0), t(7.0))));
    assert!(layer(&s, c2).clip.unwrap().transition_in.is_some());
    assert_eq!(bake_keys(&s, c2, edit_sequence::OPACITY), vec![(t(0.0), true), (t(1.0), true)]);
    let r = s.execute("clip.trim", json!({"layers": [c1.0], "edge": "out", "delta": 1.0})).unwrap();
    assert_eq!(r["delta"].as_f64(), Some(0.0), "no comp past its end");
    s.execute("clip.transition", json!({"layer": c2.0, "remove": true})).unwrap();
    assert_eq!((span(&s, c1), span(&s, c2)), ((t(0.0), t(3.0)), (t(3.0), t(7.0))));
}

/// A Layer-view copy (no tracks yet) pasted in Edit view doesn't land on a locked
/// track (its tracks were picked after the locked-track check, so it landed and locked).
#[test]
fn layer_view_copies_dont_paste_onto_a_locked_track() {
    let mut s = session();
    let master = s.active_comp_id().unwrap();
    let mp4 = import(&mut s, "/m/a.mp4");
    s.execute("comp.new", json!({"name": "Plain", "width": 64, "height": 36, "frameRate": 30, "duration": 10})).unwrap();
    s.execute("sequence.convert", json!({"on": false})).unwrap(); // comp.new makes a sequence; this tests a plain comp
    let r = s.execute("layer.addItem", json!({"item": mp4})).unwrap();
    let id = r["layer"].as_u64().unwrap();
    s.execute("edit.copy", json!({"layers": [id]})).unwrap();
    assert!(s.state.clipboard.iter().all(|l| l.clip.is_none()));
    s.execute("comp.open", json!({"comp": master.0})).unwrap();
    s.execute("tracks.set", json!({"index": 0, "locked": true})).unwrap();
    let n = s.active_comp().unwrap().layers.len();
    assert!(err(s.execute("clip.paste", json!({"time": 0.0}))).contains("locked"));
    assert_eq!(s.active_comp().unwrap().layers.len(), n);
    // On an unlocked track it lands.
    s.execute("clip.paste", json!({"time": 0.0, "lane": 1})).unwrap();
}

/// Ripple All moves the comp markers after the edit by what the clips really moved:
/// a drag stopped by a locked clip moves them by its clamped amount, a refused trim not at all.
/// Notice (left as is): a marker on a locked clip later in the sequence moves away from it, since
/// the locked clip stays where a Ripple All leaves it.
#[test]
fn ripple_all_moves_markers_by_what_the_clips_moved() {
    let mut s = session();
    s.prefs.import.still_seconds = 2.0;
    let mp4 = import(&mut s, "/m/a.mp4");
    let png = import(&mut s, "/m/still.png");
    let a = add(&mut s, mp4, 0, 0.0);
    s.execute("clip.trim", json!({"layers": [a.0], "edge": "out", "delta": -4.0})).unwrap();
    let _c = add(&mut s, png, 0, 6.0);
    let l = add(&mut s, png, 0, 9.0);
    let v2 = add(&mut s, png, 1, 12.0);
    lock(&mut s, l, true);
    lock(&mut s, v2, true);
    s.execute("comp.addMarker", json!({"time": 7.0})).unwrap();
    s.execute("comp.addMarker", json!({"time": 12.0})).unwrap();
    s.execute("sequence.settings", json!({"ripple": "all"})).unwrap();
    let marks = |s: &Session| s.active_comp().unwrap().markers.iter().map(|m| m.time).collect::<Vec<_>>();
    assert!(s.execute("clip.trim", json!({"layers": [a.0], "edge": "out", "delta": 2.0})).is_err());
    assert_eq!(marks(&s), vec![t(7.0), t(12.0)]);
    s.execute("clip.trim", json!({"layers": [a.0], "edge": "out", "delta": 2.0, "merge": "m"})).unwrap();
    assert_eq!(marks(&s), vec![t(8.0), t(13.0)], "moved by the clamped second");
    assert_eq!(span(&s, v2).0, t(12.0), "the notice: the locked clip's marker drifted off it");
}

/// A reversed clip's source covers one frame later in comp time than
/// `source_span` says (Time-Reverse holds the in point on the source's last frame, one frame
/// before its end), so a slip (or an in-edge trim) can reach a frame past the source's end.
///
/// Fixed (`frame_span`); the out edge reaches the source's start too.
#[test]
fn a_reversed_clip_slips_no_further_than_its_source() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let a = add(&mut s, mp4, 0, 0.0);
    s.execute("layer.timeReverse", json!({"layers": [a.0]})).unwrap();
    s.execute("clip.trim", json!({"layers": [a.0], "edge": "in", "delta": 2.0})).unwrap();
    s.execute("clip.slip", json!({"layers": [a.0], "delta": 5.0})).unwrap();
    // The in point shows the source's last frame (it started 2 s into the reversed source).
    let shown_in = shown(&s, a, 2.0);
    assert!(shown_in < 10.0, "the in point shows source time {shown_in}, past the 10 s source");
    assert_eq!(span(&s, a).0, t(2.0));
    // The out edge, trimmed and dragged back, reaches the frame showing the source's start.
    s.execute("clip.trim", json!({"layers": [a.0], "edge": "out", "delta": -1.0})).unwrap();
    s.execute("clip.trim", json!({"layers": [a.0], "edge": "out", "delta": 5.0})).unwrap();
    let last = span(&s, a).1 - FrameRate::FPS_30.frame_duration();
    assert!(shown(&s, a, last.seconds()) < 1.0 / 30.0, "the last frame shows the source's first: {}", shown(&s, a, last.seconds()));
}

/// Close Gap and a ripple delete don't move a clip whose detached sound is
/// locked (the picture moved, its locked sound stayed: out of sync); the gap stays.
#[test]
fn closes_keep_a_group_with_a_locked_part_in_sync() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let x = add(&mut s, mp4, 0, 0.0);
    s.execute("clip.trim", json!({"layers": [x.0], "edge": "out", "delta": -5.0})).unwrap();
    let a = add(&mut s, mp4, 0, 7.0);
    let aa = detach(&mut s, a);
    lock(&mut s, aa, true);
    // And says so (it answered `closed`).
    assert!(s.execute("clip.closeGap", json!({"lane": 0, "time": 6.0})).unwrap_err().to_string().contains("no gap can close"));
    assert_eq!((span(&s, a), span(&s, aa)), ((t(7.0), t(17.0)), (t(7.0), t(17.0))));
    s.execute("clip.rippleDelete", json!({"layers": [x.0]})).unwrap();
    assert_eq!((span(&s, a), span(&s, aa)), ((t(7.0), t(17.0)), (t(7.0), t(17.0))));
    // Unlocked, it closes up as before.
    lock(&mut s, aa, false);
    s.execute("clip.closeGap", json!({"lane": 0, "time": 2.0})).unwrap();
    assert_eq!((span(&s, a), span(&s, aa)), ((t(0.0), t(10.0)), (t(0.0), t(10.0))));
}

/// A speed-changed clip trims back to the out point Speed / Duration gave it
/// (its source end, computed in floating point, fell a tick short of that frame and the grid
/// snap lost the frame).
#[test]
fn a_speed_changed_clip_trims_back_to_its_source_end() {
    let fr = FrameRate::FPS_30;
    for n in [138, 145, 153, 246, 299] {
        let mut s = session();
        let mp4 = import(&mut s, "/m/a.mp4");
        let a = add(&mut s, mp4, 0, 0.0);
        s.execute("layer.select", json!({"layers": [a.0]})).unwrap();
        s.execute("layer.timeStretch", json!({"layers": [a.0], "duration": fr.tick_of(n).seconds()})).unwrap();
        assert_eq!(span(&s, a).1, fr.tick_of(n));
        s.execute("clip.trim", json!({"layers": [a.0], "edge": "out", "delta": -0.5})).unwrap();
        s.execute("clip.trim", json!({"layers": [a.0], "edge": "out", "delta": 5.0})).unwrap();
        assert_eq!(span(&s, a).1, fr.tick_of(n), "{n} frames");
    }
}

/// The clips with sound (`audio`) or with pictures, by in point: (in, out, link).
fn parts(s: &Session, audio: bool) -> Vec<(Tick, Tick, Option<u64>)> {
    let c = s.active_comp().unwrap();
    let mut v: Vec<(Tick, Tick, Option<u64>)> = c
        .layers
        .iter()
        .filter(|l| l.clip.as_ref().is_some_and(|m| if audio { m.audio.is_some() } else { m.video.is_some() }))
        .map(|l| (l.in_point, l.out_point, l.clip.as_ref().and_then(|m| m.link)))
        .collect();
    v.sort_by_key(|p| p.0);
    v
}

/// A still inserted (ripple Track) through a clip with detached sound split only the
/// picture and pushed its tail away from the sound; now the sound splits too and both tails move
/// by the still's length, linked to each other.
#[test]
fn a_still_inserted_through_a_detached_clip_keeps_its_tail_in_sync() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let png = import(&mut s, "/m/still.png");
    let a = add(&mut s, mp4, 0, 0.0);
    let aa = detach(&mut s, a);
    s.execute("sequence.settings", json!({"ripple": "track"})).unwrap();
    let still = LayerId(s.execute("clip.add", json!({"item": png, "lane": 0, "time": 4.0, "mode": "insert"})).unwrap()["layer"].as_u64().unwrap());
    assert_eq!(span(&s, still), (t(4.0), t(9.0)));
    assert_eq!((span(&s, a), span(&s, aa)), ((t(0.0), t(4.0)), (t(0.0), t(4.0))), "the heads stay");
    let tails = starting_at(&s, 9.0);
    assert_eq!(tails.len(), 2, "picture and sound tails after the still: {:?}", parts(&s, true));
    assert!(tails.iter().all(|id| span(&s, *id) == (t(9.0), t(15.0))));
    let tl = links_of(&s, &tails);
    assert!(tl[0].is_some() && tl[0] == tl[1] && tl[0] != links_of(&s, &[a])[0], "{tl:?}");
}

/// The same through Paste Insert of a still.
#[test]
fn a_still_paste_inserted_through_a_detached_clip_keeps_its_tail_in_sync() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let png = import(&mut s, "/m/still.png");
    let a = add(&mut s, mp4, 0, 0.0);
    let p = add(&mut s, png, 0, 20.0);
    let aa = detach(&mut s, a);
    s.execute("sequence.settings", json!({"ripple": "track"})).unwrap();
    s.execute("layer.select", json!({"layers": [p.0]})).unwrap();
    s.execute("clip.copy", json!({})).unwrap();
    s.execute("time.set", json!({"time": 4.0})).unwrap();
    s.execute("clip.pasteInsert", json!({})).unwrap();
    assert_eq!((span(&s, a), span(&s, aa)), ((t(0.0), t(4.0)), (t(0.0), t(4.0))));
    let tails = starting_at(&s, 9.0);
    assert_eq!(tails.len(), 2, "{:?}", parts(&s, true));
    assert!(tails.iter().all(|id| span(&s, *id) == (t(9.0), t(15.0))));
    let tl = links_of(&s, &tails);
    assert!(tl[0].is_some() && tl[0] == tl[1]);
    assert_eq!(span(&s, p), (t(25.0), t(30.0)), "the clip after it on V1 moved too");
}

/// A joined clip splits on both its tracks as before: one tail after the still.
#[test]
fn a_still_inserted_through_a_joined_clip_moves_its_one_tail() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let png = import(&mut s, "/m/still.png");
    let a = add(&mut s, mp4, 0, 0.0);
    s.execute("sequence.settings", json!({"ripple": "track"})).unwrap();
    s.execute("clip.add", json!({"item": png, "lane": 0, "time": 4.0, "mode": "insert"})).unwrap();
    assert_eq!(span(&s, a), (t(0.0), t(4.0)));
    let tails = starting_at(&s, 9.0);
    assert_eq!(tails.len(), 1);
    let m = layer(&s, tails[0]).clip.unwrap();
    assert!(m.video.is_some() && m.audio.is_some(), "still joined");
    assert_eq!(span(&s, tails[0]), (t(9.0), t(15.0)));
}

/// A rippled trim pushes a clip whose detached sound sits right before another sound
/// clip on A1 (a track that doesn't ripple): the sound clip after it moves too instead of being
/// run onto.
#[test]
fn a_ripple_trim_pushes_what_is_after_a_moving_linked_part() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let png = import(&mut s, "/m/still.png");
    let wav = import(&mut s, "/m/b.wav");
    let x = add(&mut s, png, 0, 0.0);
    let y = add(&mut s, mp4, 0, 5.0);
    let ys = detach(&mut s, y);
    let z = add(&mut s, wav, 0, 15.0);
    assert_eq!((span(&s, x), span(&s, ys), span(&s, z).0), ((t(0.0), t(5.0)), (t(5.0), t(15.0)), t(15.0)));
    s.execute("sequence.settings", json!({"ripple": "track"})).unwrap();
    s.execute("clip.trim", json!({"layers": [x.0], "edge": "out", "delta": 1.0})).unwrap();
    assert_eq!((span(&s, y), span(&s, ys)), ((t(6.0), t(16.0)), (t(6.0), t(16.0))));
    assert_eq!(span(&s, z).0, t(16.0), "the next sound clip moved with the sound before it");
    let sound = parts(&s, true);
    assert!(sound.windows(2).all(|w| w[0].1 <= w[1].0), "no sound clips overlap: {sound:?}");
}

/// New ▸ Solid (or a shape) inserted in a lane (`clip.addLayer`, ripple
/// Track) through a clip with detached sound split only the picture, as Insert did, and pushed its
/// tail away from the sound.
#[test]
fn a_solid_inserted_through_a_detached_clip_keeps_its_tail_in_sync() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let a = add(&mut s, mp4, 0, 0.0);
    let aa = detach(&mut s, a);
    s.execute("sequence.settings", json!({"ripple": "track"})).unwrap();
    let solid = LayerId(s.execute("clip.addLayer", json!({"kind": "solid", "time": 4.0, "lane": 0, "duration": 5.0})).unwrap()["layer"].as_u64().unwrap());
    assert_eq!(span(&s, solid), (t(4.0), t(9.0)));
    assert_eq!((span(&s, a), span(&s, aa)), ((t(0.0), t(4.0)), (t(0.0), t(4.0))), "the heads stay");
    let tails = starting_at(&s, 9.0);
    assert_eq!(tails.len(), 2, "picture and sound tails after the solid: {:?}", parts(&s, true));
    assert!(tails.iter().all(|id| span(&s, *id) == (t(9.0), t(15.0))));
    let tl = links_of(&s, &tails);
    assert!(tl[0].is_some() && tl[0] == tl[1] && tl[0] != links_of(&s, &[a])[0], "{tl:?}");
}

/// A clip whose detached sound starts at or after the insert point (an
/// L-cut): the sound isn't split, it belongs to the tail. It stayed, linked to the head, while
/// the picture's tail moved on by the still's length: the tail played early sound. Now it moves
/// with the tail, linked to it; a sound ending at the insert point stays with the head.
#[test]
fn an_insert_before_a_detached_sound_moves_the_sound_with_the_tail() {
    for (sound_at, cmd) in [(2.0, "add"), (1.0, "add"), (2.0, "layer"), (2.0, "paste")] {
        let mut s = session();
        let mp4 = import(&mut s, "/m/a.mp4");
        let png = import(&mut s, "/m/still.png");
        let a = add(&mut s, mp4, 0, 0.0);
        let aa = detach(&mut s, a);
        s.execute("clip.move", json!({"layers": [aa.0], "delta": sound_at, "unlinked": true})).unwrap();
        assert_eq!(span(&s, aa), (t(sound_at), t(sound_at + 10.0)));
        s.execute("sequence.settings", json!({"ripple": "track"})).unwrap();
        if cmd == "add" {
            s.execute("clip.add", json!({"item": png, "lane": 0, "time": 1.0, "mode": "insert"})).unwrap();
        } else if cmd == "paste" {
            let p = add(&mut s, png, 0, 30.0);
            s.execute("layer.select", json!({"layers": [p.0]})).unwrap();
            s.execute("clip.copy", json!({})).unwrap();
            s.execute("time.set", json!({"time": 1.0})).unwrap();
            s.execute("clip.pasteInsert", json!({})).unwrap();
        } else {
            s.execute("clip.addLayer", json!({"kind": "solid", "time": 1.0, "lane": 0, "duration": 5.0})).unwrap();
        }
        assert_eq!(span(&s, a), (t(0.0), t(1.0)), "{sound_at} {cmd}");
        let tail: Vec<LayerId> = starting_at(&s, 6.0).into_iter().filter(|id| *id != aa).collect();
        assert_eq!(tail.len(), 1, "{sound_at} {cmd}: {:?}", parts(&s, false));
        assert_eq!(span(&s, tail[0]), (t(6.0), t(15.0)));
        assert_eq!(span(&s, aa), (t(sound_at + 5.0), t(sound_at + 15.0)), "{sound_at} {cmd}: the sound moved with the tail");
        assert_eq!(links_of(&s, &[aa])[0], links_of(&s, &tail)[0], "{sound_at} {cmd}: linked to the tail");
        assert_ne!(links_of(&s, &[a])[0], links_of(&s, &tail)[0]);
    }
}

/// Composition ▸ Sequence ▸ Auto Crossfade is a toggle with a check mark and one undo step.
#[test]
fn auto_crossfade_toggles_with_a_check_mark_and_one_undo_step() {
    let mut s = session();
    let on = |s: &Session| s.active_comp().unwrap().edit.as_ref().unwrap().auto_crossfade;
    let checked = |s: &Session| effectcraft_engine::menus::checked(s, "sequence.toggleAutoCrossfade", &json!(null));
    assert!(on(&s));
    assert_eq!(checked(&s), Some(true));
    let steps = s.history.undo.len();
    s.execute("sequence.toggleAutoCrossfade", json!({})).unwrap();
    assert!(!on(&s));
    assert_eq!(checked(&s), Some(false));
    assert_eq!(s.history.undo.len(), steps + 1, "one undo step");
    s.execute("sequence.toggleAutoCrossfade", json!({})).unwrap();
    assert!(on(&s));
    s.execute("edit.undo", json!({})).unwrap();
    assert!(!on(&s));
    // The Ripple Off / Track / All Tracks rows are radio items.
    let radio = |s: &Session, r: &str| effectcraft_engine::menus::checked(s, "sequence.settings", &json!({"ripple": r}));
    assert_eq!((radio(&s, "off"), radio(&s, "track"), radio(&s, "all")), (Some(true), Some(false), Some(false)));
    s.execute("sequence.settings", json!({"ripple": "all"})).unwrap();
    assert_eq!((radio(&s, "off"), radio(&s, "track"), radio(&s, "all")), (Some(false), Some(false), Some(true)));
    // Other `sequence.settings` rows (and a plain comp) have no check mark.
    assert_eq!(effectcraft_engine::menus::checked(&s, "sequence.settings", &json!({"autoCrossfade": true})), None);
    s.execute("comp.new", json!({"name": "Plain"})).unwrap();
    s.execute("sequence.convert", json!({"on": false})).unwrap(); // comp.new makes a sequence; this tests a plain comp
    assert_eq!(checked(&s), None);
}

/// The Convert to Composition menu row (`sequence.convert {"on": false}`) drops the
/// sequence's tracks in one undo step, and undo brings the sequence back.
#[test]
fn convert_to_composition_row_and_undo() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let a = add(&mut s, mp4, 0, 0.0);
    assert!(s.active_comp().unwrap().edit.is_some());
    s.execute("sequence.convert", json!({"on": false})).unwrap();
    assert!(s.active_comp().unwrap().edit.is_none());
    assert!(s.active_comp().unwrap().layer(a).is_some_and(|l| l.clip.is_none()), "clip metadata is dropped");
    s.execute("edit.undo", json!({})).unwrap();
    assert!(s.active_comp().unwrap().edit.is_some());
    assert!(s.active_comp().unwrap().layer(a).is_some_and(|l| l.clip.is_some()), "undo restores the clip metadata");
}

/// `sequence.info` reports a clip's speed, volume, footage rate, track overrides and
/// tracks, and `layers` limits it to those clips.
#[test]
fn info_reports_the_inspector_fields_and_filters_by_layer() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let ntsc = import(&mut s, "/m/b_23976.mp4");
    let png = import(&mut s, "/m/still.png");
    let a = add(&mut s, mp4, 0, 0.0);
    let b = add(&mut s, ntsc, 1, 0.0);
    let p = add(&mut s, png, 2, 0.0);
    let clip_of = |v: &Value, id: LayerId| v["clips"].as_array().unwrap().iter().find(|c| c["layer"] == id.0).cloned().unwrap();
    let v = info(&mut s);
    assert_eq!(clip_of(&v, a)["speed"].as_f64(), Some(100.0));
    assert_eq!(clip_of(&v, a)["fps"].as_f64(), Some(30.0));
    assert!((clip_of(&v, b)["fps"].as_f64().unwrap() - FrameRate::FPS_23_976.as_f64()).abs() < 1e-6);
    assert!(clip_of(&v, p)["fps"].is_null(), "a still has no frame rate");
    assert_eq!(clip_of(&v, a)["overridden"], json!({"video": false, "audio": false}));
    // Speed 50 %: the clip's length doubles.
    s.execute("clip.stretch", json!({"layers": [a.0], "edge": "out", "delta": 10.0})).unwrap();
    s.execute("clip.gain", json!({"layers": [a.0], "db": -6.0})).unwrap();
    let v = info(&mut s);
    assert!((clip_of(&v, a)["speed"].as_f64().unwrap() - 50.0).abs() < 1e-6);
    assert!((clip_of(&v, a)["gain"].as_f64().unwrap() + 6.0).abs() < 1e-6);
    // A muted audio track holds the clip's audio switch: the clip reports it and names the track.
    s.execute("tracks.set", json!({"audio": true, "index": 0, "off": true})).unwrap();
    let v = info(&mut s);
    let c = clip_of(&v, a);
    assert_eq!(c["overridden"], json!({"video": false, "audio": true}));
    assert_eq!(c["overrideWhy"]["audio"]["why"], "off");
    assert_eq!(c["overrideWhy"]["audio"]["track"], c["tracks"]["audio"]);
    assert!(c["overrideWhy"]["video"].is_null());
    // The clip on the other audio track is not held.
    assert_eq!(clip_of(&v, b)["overridden"]["audio"], false);
    // A switch change on the held clip does not take effect until the track is back (it is the clip's own value).
    s.execute("tracks.set", json!({"audio": true, "index": 0, "off": false})).unwrap();
    assert_eq!(clip_of(&info(&mut s), a)["overridden"]["audio"], false);
    // Soloing another audio track holds this one with the solo reason.
    s.execute("tracks.set", json!({"audio": true, "index": 1, "solo": true})).unwrap();
    assert_eq!(clip_of(&info(&mut s), a)["overrideWhy"]["audio"]["why"], "solo");
    // `layers` limits the clip list.
    let v = s.execute("sequence.info", json!({"layers": [b.0]})).unwrap();
    assert_eq!(v["clips"].as_array().unwrap().len(), 1);
    assert_eq!(v["clips"][0]["layer"], b.0);
}

/// `comp.settings {sequence}` changes the frame size and the ripple mode in one undo
/// step; a plain composition refuses it.
#[test]
fn comp_settings_applies_the_sequence_section_in_the_same_undo_step() {
    let mut s = session();
    let cid = s.active_comp_id().unwrap();
    let steps = s.history.undo.len();
    s.execute(
        "comp.settings",
        json!({"width": 128, "sequence": {"ripple": "all", "autoCrossfade": false, "defaultTransition": 0.5, "defaultCurve": "sharp"}, "section": "sequence"}),
    )
    .unwrap();
    assert_eq!(s.history.undo.len(), steps + 1, "one undo step");
    let c = s.project.comp(cid).unwrap();
    let e = c.edit.as_ref().unwrap();
    assert_eq!((c.width, e.ripple, e.auto_crossfade), (128, RippleMode::All, false));
    assert_eq!(e.default_transition, t(0.5));
    s.execute("edit.undo", json!({})).unwrap();
    let c = s.project.comp(cid).unwrap();
    assert_eq!((c.width, c.edit.as_ref().unwrap().ripple), (64, RippleMode::Off));
    // A bad value is refused before anything changes.
    let steps = s.history.undo.len();
    assert!(s.execute("comp.settings", json!({"width": 99, "sequence": {"ripple": "sideways"}})).is_err());
    assert_eq!((s.history.undo.len(), s.project.comp(cid).unwrap().width), (steps, 64));
    // A plain composition.
    s.execute("comp.new", json!({"name": "Plain"})).unwrap();
    s.execute("sequence.convert", json!({"on": false})).unwrap(); // comp.new makes a sequence; this tests a plain comp
    let err = s.execute("comp.settings", json!({"sequence": {"ripple": "all"}})).unwrap_err().to_string();
    assert!(err.contains("not one") || err.contains("sequence"), "{err}");
    assert!(s.active_comp().unwrap().edit.is_none());
}

/// Before this a frame-rate change in Composition Settings left every clip edge where
/// it was, off the new rate's frames. Now the sequence re-snaps in the same edit.
#[test]
fn a_frame_rate_change_snaps_clips_fades_and_transitions_to_the_new_frames() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    s.execute("comp.settings", json!({"frameRate": 24})).unwrap();
    let a = add(&mut s, mp4, 0, 1.25);
    let b = add(&mut s, mp4, 0, 11.25);
    s.execute("clip.detachAudio", json!({"layers": [a.0], "keepLink": true})).unwrap();
    // A fade on b, which starts where a ends.
    s.execute("clip.fade", json!({"layers": [b.0], "edge": "in", "length": 0.5})).unwrap();
    let fr24 = FrameRate::FPS_24;
    let on = |fr: FrameRate, tk: Tick| fr.snap_nearest(tk) == tk;
    assert!(
        s.active_comp().unwrap().layers.iter().any(|l| !on(FrameRate::FPS_30, l.in_point) || !on(FrameRate::FPS_30, l.out_point)),
        "setup: some edge is off the 30 fps grid"
    );
    let steps = s.history.undo.len();
    s.execute("comp.settings", json!({"frameRate": 30})).unwrap();
    assert_eq!(s.history.undo.len(), steps + 1, "one undo step");
    let c = s.active_comp().unwrap();
    assert_eq!(c.frame_rate, FrameRate::FPS_30);
    for l in &c.layers {
        assert!(on(FrameRate::FPS_30, l.in_point) && on(FrameRate::FPS_30, l.out_point), "{} {:?}-{:?}", l.name, l.in_point, l.out_point);
        if let Some(m) = &l.clip {
            for f in [m.fade_in, m.fade_out].into_iter().flatten() {
                assert!(on(FrameRate::FPS_30, f.len));
            }
        }
    }
    // The linked picture / sound pair keeps identical edges.
    let link = c.layer(a).unwrap().clip.as_ref().unwrap().link;
    assert!(link.is_some());
    let pair: Vec<(Tick, Tick)> = c.layers.iter().filter(|l| l.clip.as_ref().and_then(|m| m.link) == link).map(|l| (l.in_point, l.out_point)).collect();
    assert_eq!(pair.len(), 2);
    assert_eq!(pair[0], pair[1]);
    // Edges moved by less than a frame of the new rate, and the fade kept its length within one.
    let frame = FrameRate::FPS_30.frame_duration().0;
    assert!((c.layer(a).unwrap().in_point.0 - t(1.25).0).abs() <= frame);
    let fade = c.layer(b).unwrap().clip.as_ref().unwrap().fade_in.unwrap().len;
    assert!((fade.0 - t(0.5).0).abs() <= frame);
    // Undo puts the old rate and the old edges back.
    s.execute("edit.undo", json!({})).unwrap();
    let c = s.active_comp().unwrap();
    assert_eq!(c.frame_rate, fr24);
    assert_eq!(c.layer(a).unwrap().in_point, t(1.25));
}

/// Dragging a transition lengthens it step by step (`clip.transition {length, merge}`):
/// one undo step for the whole drag, and a length past what the clips allow stops at the limit.
#[test]
fn a_transition_length_drag_is_one_undo_step_and_stops_at_the_limit() {
    let fr = FrameRate::FPS_30;
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let a = add(&mut s, mp4, 0, 0.0);
    let b = add(&mut s, mp4, 0, 10.0);
    s.execute("clip.transition", json!({"ripple": true, "layer": b.0, "length": 1.0})).unwrap();
    let overlap = |s: &Session| span(s, a).1 - span(s, b).0;
    assert_eq!(overlap(&s), fr.tick_of(30));
    let steps = s.history.undo.len();
    s.history.merge_key = None;
    for frames in 31..=36 {
        s.execute("clip.transition", json!({"ripple": true, "layer": b.0, "length": fr.tick_of(frames).seconds(), "merge": "edit-transition-1"})).unwrap();
    }
    assert_eq!(overlap(&s), fr.tick_of(36), "six frames wider");
    assert_eq!(s.history.undo.len(), steps + 1, "one undo step for the drag");
    // Past half of either clip (5 s here) the overlap stops.
    s.execute("clip.transition", json!({"ripple": true, "layer": b.0, "length": 100.0, "merge": "edit-transition-1"})).unwrap();
    assert!(overlap(&s) <= t(5.0) && overlap(&s) > t(4.9), "stopped at half a clip: {:?}", overlap(&s));
    assert_eq!(s.history.undo.len(), steps + 1);
    s.history.merge_key = None;
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(overlap(&s), fr.tick_of(30), "undo puts the first length back");
}

/// Zoom to Selection is a Composition ▸ Sequence menu row and a frontend command (the
/// Timeline performs it); the Select / Razor tool switch is one too, and refuses another tool.
#[test]
fn zoom_to_selection_and_the_edit_tool_are_frontend_commands() {
    let mut s = session();
    assert!(
        effectcraft_engine::menus::entries().iter().any(|(path, e)| e.command == "timeline.zoomToSelection"
            && e.label == "Zoom to Selection"
            && path.iter().map(String::as_str).eq(["Clip", "Timeline"])),
        "the menu row"
    );
    s.drain_events();
    s.execute("timeline.zoomToSelection", json!({})).unwrap();
    s.execute("timeline.editTool", json!({"tool": "razor"})).unwrap();
    let ev = s.drain_events();
    for id in ["timeline.zoomToSelection", "timeline.editTool"] {
        assert!(ev.iter().any(|e| matches!(e, effectcraft_engine::Event::Frontend { command, .. } if command == id)), "{id} reaches the frontend");
    }
    s.execute("timeline.editTool", json!({"tool": "roll"})).unwrap();
    assert!(s.execute("timeline.editTool", json!({"tool": "pen"})).is_err());
    assert!(s.execute("timeline.editTool", json!({})).is_err());
    // Not in a plain comp: the tool is the Edit timeline's.
    s.execute("sequence.convert", json!({"on": false})).unwrap();
    assert!(s.execute("timeline.editTool", json!({"tool": "razor"})).is_err());
    s.execute("timeline.zoomToSelection", json!({})).unwrap();
}

/// Alternating AV / picture-only clips laid by overwrite (1.5 s each, one per
/// second): the picture-only ones sit over the earlier clips' leftover sound. `first_out`: where
/// the first clip's source ends.
fn overwrite_chain(first_out: f64, n: usize) -> Session {
    let mut s = session();
    let av = import(&mut s, "/m/a.mp4");
    let silent = import(&mut s, "/m/b_silent.mp4");
    for i in 0..n {
        let (item, out) = if i % 2 == 0 { (av, if i == 0 { first_out } else { 1.5 }) } else { (silent, 1.5) };
        s.execute("clip.add", json!({"item": item, "lane": 0, "time": i as f64, "in": 0.0, "out": out, "mode": "overwrite"})).unwrap();
    }
    s
}

/// The picture clips `(in, out)` in order.
fn pictures(s: &Session) -> Vec<(Tick, Tick)> {
    let mut v: Vec<_> =
        s.active_comp().unwrap().layers.iter().filter(|l| l.clip.as_ref().is_some_and(|m| m.video.is_some())).map(|l| (l.in_point, l.out_point)).collect();
    v.sort();
    v
}

/// The `n`th picture clip in time order.
fn picture_nth(s: &Session, n: usize) -> LayerId {
    let mut v: Vec<_> =
        s.active_comp().unwrap().layers.iter().filter(|l| l.clip.as_ref().is_some_and(|m| m.video.is_some())).map(|l| (l.in_point, l.id)).collect();
    v.sort();
    v[n].1
}

/// A dissolve on a picture-only clip moves it and everything after it together, or
/// is refused; when a later clip's sound can't follow by the full amount (a leftover piece of an
/// earlier clip's sound, ungrouped from it, ends close before that sound's start), the overlap is
/// shortened to what every group can follow. It never leaves black between the moved clip and the
/// next one.
#[test]
fn a_dissolve_never_opens_a_gap_after_the_clip_it_moves() {
    let mut s = overwrite_chain(1.75, 4);
    // The first clip's sound runs to 1.75 s, under the silent clip: its own group.
    let first = picture_nth(&s, 0);
    s.execute("clip.ungroup", json!({"layers": [first.0]})).unwrap();
    let silent = picture_nth(&s, 1);
    let before = pictures(&s);
    let r = s.execute("clip.transition", json!({"ripple": true, "layer": silent.0, "length": 0.5}));
    let after = pictures(&s);
    if r.is_err() {
        assert_eq!(after, before, "a refusal changes nothing");
    }
    assert!(after.windows(2).all(|w| w[1].0 <= w[0].1), "no black between pictures: {after:?}");
    // It still made a (shorter) overlap, and no later group was left behind.
    assert!(r.is_ok(), "{r:?}");
    let ov = span(&s, first).1 - span(&s, silent).0;
    assert!(ov > Tick::ZERO && ov < t(0.5), "the overlap is what the sound can follow: {ov:?}");
    // Applying the dissolves last-to-first gives the same result as it did before (every group follows).
    let mut s = overwrite_chain(1.5, 5);
    for n in [3, 2, 1] {
        let id = picture_nth(&s, n);
        s.execute("clip.transition", json!({"ripple": true, "layer": id.0, "length": 0.5})).unwrap();
    }
    let reverse = pictures(&s);
    assert!(reverse.windows(2).all(|w| w[1].0 <= w[0].1), "{reverse:?}");
    assert!(reverse.windows(2).all(|w| w[0].1 - w[1].0 == t(0.5) || w[0].1 == w[1].0), "{reverse:?}");
    // First-to-last (the normal case, every group follows) is gap-free too.
    let mut s = overwrite_chain(1.5, 5);
    for n in [1, 2, 3] {
        let id = picture_nth(&s, n);
        let _ = s.execute("clip.transition", json!({"ripple": true, "layer": id.0, "length": 0.5}));
        let p = pictures(&s);
        assert!(p.windows(2).all(|w| w[1].0 <= w[0].1), "{p:?}");
    }
}

/// Edit-view clip commands aimed at another sequence (`comp`) default their time to
/// that sequence's playhead, not the active one's.
#[test]
fn clip_commands_on_another_sequence_use_its_time() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let a = s.active_comp_id().unwrap();
    add(&mut s, mp4, 0, 0.0);
    s.execute("sequence.new", json!({"name": "Other", "width": 64, "height": 36, "frameRate": 30, "duration": 20})).unwrap();
    let b = s.active_comp_id().unwrap();
    assert_ne!(a, b);
    let first = add(&mut s, mp4, 0, 0.0);
    s.execute("time.set", json!({"time": 3.0})).unwrap();
    s.execute("comp.open", json!({"comp": a.0})).unwrap();
    s.execute("time.set", json!({"time": 1.0})).unwrap();
    let (a_layers, count_b) = (s.project.comp(a).unwrap().layers.len(), s.project.comp(b).unwrap().layers.len());

    // split: B's clip at 3 s; A untouched.
    s.execute("clip.split", json!({"comp": b.0})).unwrap();
    let cb = s.project.comp(b).unwrap();
    assert!(cb.layers.len() > count_b, "B's clip is split");
    assert_eq!(cb.layer(first).unwrap().out_point, t(3.0));
    assert_eq!(s.project.comp(a).unwrap().layers.len(), a_layers);

    // add: starts at B's 3 s.
    let r = s.execute("clip.add", json!({"comp": b.0, "item": mp4, "lane": 1})).unwrap();
    let added = LayerId(r["layer"].as_u64().unwrap());
    assert_eq!(s.project.comp(b).unwrap().layer(added).unwrap().in_point, t(3.0));

    // paste: lands at B's 3 s.
    s.execute("clip.copy", json!({"comp": b.0, "layers": [added.0]})).unwrap();
    s.execute("clip.paste", json!({"comp": b.0, "lane": 2})).unwrap();
    let cb = s.project.comp(b).unwrap();
    assert!(cb.layers.iter().filter(|l| l.in_point == t(3.0)).count() >= 3, "the paste starts at 3 s");
    assert_eq!(s.project.comp(a).unwrap().layers.len(), a_layers, "A is untouched");
}

/// The other seven commands, one fresh session each. Sequence A is active at
/// 1 s; B holds `x` (0-10 s) and `y` (15-25 s) on V1 and its own playhead at the case's time.
/// Every case is wrong at A's 1 s.
#[test]
fn more_clip_commands_on_another_sequence_use_its_time() {
    use effectcraft_project::{Comp, ItemId};
    struct Ctx {
        b: ItemId,
        x: LayerId,
        y: LayerId,
    }
    fn setup(b_time: f64) -> (Session, Ctx, ItemId, usize) {
        let mut s = session();
        let mp4 = import(&mut s, "/m/a.mp4");
        let a = s.active_comp_id().unwrap();
        add(&mut s, mp4, 0, 0.0);
        s.execute("sequence.new", json!({"name": "Other", "width": 64, "height": 36, "frameRate": 30, "duration": 60})).unwrap();
        let b = s.active_comp_id().unwrap();
        let (x, y) = (add(&mut s, mp4, 0, 0.0), add(&mut s, mp4, 0, 15.0));
        s.execute("time.set", json!({"time": b_time})).unwrap();
        s.execute("comp.open", json!({"comp": a.0})).unwrap();
        s.execute("time.set", json!({"time": 1.0})).unwrap();
        let n = s.project.comp(a).unwrap().layers.len();
        (s, Ctx { b, x, y }, a, n)
    }
    fn starts(c: &Comp, r: &Value, at: f64) -> bool {
        let id = |v: &Value| LayerId(v.as_u64().unwrap());
        let ids: Vec<LayerId> = r["layers"].as_array().map(|a| a.iter().map(id).collect()).unwrap_or_else(|| vec![id(&r["layer"])]);
        !ids.is_empty() && ids.iter().all(|l| c.layer(*l).is_some_and(|l| l.in_point == t(at)))
    }
    type Check = fn(&Session, &Ctx, &Value) -> bool;
    let cases: &[(&str, f64, fn(&Ctx) -> Value, Check)] = &[
        (
            "clip.trimToTime",
            5.0,
            |c| json!({"comp": c.b.0, "edge": "out", "layers": [c.x.0]}),
            |s, c, _| s.project.comp(c.b).unwrap().layer(c.x).unwrap().out_point == t(5.0),
        ),
        ("clip.closeGap", 12.0, |c| json!({"comp": c.b.0, "lane": 0}), |s, c, _| s.project.comp(c.b).unwrap().layer(c.y).unwrap().in_point == t(10.0)),
        (
            "clip.fillGap",
            12.0,
            |c| json!({"comp": c.b.0, "lane": 0, "with": "solid"}),
            |s, c, _| s.project.comp(c.b).unwrap().layers.iter().any(|l| l.id != c.x && l.id != c.y && (l.in_point, l.out_point) == (t(10.0), t(15.0))),
        ),
        ("clip.addTitle", 30.0, |c| json!({"comp": c.b.0, "text": "T"}), |s, c, r| starts(s.project.comp(c.b).unwrap(), r, 30.0)),
        ("clip.addLayer", 30.0, |c| json!({"comp": c.b.0, "kind": "solid", "lane": 1}), |s, c, r| starts(s.project.comp(c.b).unwrap(), r, 30.0)),
        // At A's 1 s (over x) the copy would go right after x, at 10 s.
        ("clip.duplicate", 30.0, |c| json!({"comp": c.b.0, "layers": [c.x.0]}), |s, c, r| starts(s.project.comp(c.b).unwrap(), r, 30.0)),
        // From B's 0 s x is kept; from A's 1 s only y.
        (
            "tracks.selectAll",
            0.0,
            |c| json!({"comp": c.b.0, "all": true, "from": "playhead"}),
            |s, c, _| s.state.selected_layers.contains(&c.x) && s.state.selected_layers.contains(&c.y),
        ),
    ];
    let mut wrong = vec![];
    for (cmd, b_time, params, check) in cases {
        let (mut s, c, a, a_layers) = setup(*b_time);
        match s.execute(cmd, params(&c)) {
            Ok(r) if check(&s, &c, &r) => {}
            other => wrong.push(format!("{cmd} (B at {b_time} s): {other:?}")),
        }
        assert_eq!((s.active_comp_id(), s.project.comp(a).unwrap().layers.len()), (Some(a), a_layers), "{cmd}: A is untouched");
    }
    assert!(wrong.is_empty(), "acted at A's time, not B's: {wrong:#?}");
}

/// U (`clip.toggleLink`) separates a joined clip's picture and sound so they move
/// independently, and pressed again joins them back; each press is one undo step.
#[test]
fn toggle_link_unlinks_and_relinks_picture_and_sound() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let a = add(&mut s, mp4, 0, 0.0);
    s.execute("layer.select", json!({"layers": [a.0]})).unwrap();
    let r = s.execute("clip.toggleLink", json!({})).unwrap();
    let audio = LayerId(r["audio"][0].as_u64().unwrap());
    assert!(layer(&s, a).clip.unwrap().link.is_none() && layer(&s, audio).clip.unwrap().link.is_none(), "no link left");
    assert!(!layer(&s, a).switches.audio && !layer(&s, audio).switches.video);
    // The picture moves alone; the sound stays.
    s.execute("clip.move", json!({"layers": [a.0], "delta": 2.0})).unwrap();
    assert_eq!(span(&s, a), (t(2.0), t(12.0)));
    assert_eq!(span(&s, audio), (t(0.0), t(10.0)));
    s.execute("clip.move", json!({"layers": [a.0], "delta": -2.0})).unwrap();
    // Pressed again (either part selected): one clip with picture and sound.
    s.execute("layer.select", json!({"layers": [audio.0]})).unwrap();
    s.execute("clip.toggleLink", json!({})).unwrap();
    assert!(s.active_comp().unwrap().layer(audio).is_none());
    let la = layer(&s, a);
    assert!(la.switches.audio && la.clip.as_ref().unwrap().audio == Some(0) && la.clip.as_ref().unwrap().video.is_some());
    s.execute("clip.move", json!({"layers": [a.0], "delta": 3.0})).unwrap();
    assert_eq!(s.active_comp().unwrap().layers.len(), 1, "they move together again");
    // One undo step each.
    s.execute("edit.undo", json!({})).unwrap(); // the move
    s.execute("edit.undo", json!({})).unwrap(); // the relink, a single step
    assert!(s.active_comp().unwrap().layer(audio).is_some(), "undo of the relink");
    for _ in 0..3 {
        s.execute("edit.undo", json!({})).unwrap(); // the two moves, then the unlink (one step)
    }
    assert!(s.active_comp().unwrap().layer(audio).is_none(), "undo of the unlink in one step");
    assert!(layer(&s, a).switches.audio);
}

/// A split at a clip's end or start says so, with the clip and the time.
#[test]
fn a_split_at_a_clips_end_says_so() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let a = add(&mut s, mp4, 0, 0.0);
    s.execute("layer.select", json!({"layers": []})).unwrap();
    let name = layer(&s, a).name;
    let e = s.execute("clip.split", json!({"time": 10.0})).unwrap_err().to_string();
    assert!(e.contains("at the end of") && e.contains(&name) && e.contains("0:00:10:00") && e.contains("nothing to split there"), "{e}");
    let e = s.execute("clip.split", json!({"layers": [a.0], "time": 0.0})).unwrap_err().to_string();
    assert!(e.contains("at the start of") && e.contains(&name), "{e}");
    let e = s.execute("clip.split", json!({"time": 30.0})).unwrap_err().to_string();
    assert!(e.contains("no unlocked clip at that time"), "Hollistic (L6): a time was given: {e}");
    s.execute("time.set", json!({"time": 30.0})).unwrap();
    let e = s.execute("clip.split", json!({})).unwrap_err().to_string();
    assert!(e.contains("no unlocked clip under the playhead"), "{e}");
}

/// U twice on a grouped clip joins its picture and sound back inside its
/// group (the join cleared the link, so the clip no longer moved with the rest of the group).
/// U now frees a grouped clip from its group, so the join leaves it alone: the
/// rule kept is that a join never takes a clip out of a group it is still in.
#[test]
fn toggle_link_twice_keeps_a_grouped_clip_in_its_group() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let a = add(&mut s, mp4, 0, 0.0);
    let b = add(&mut s, mp4, 0, 20.0);
    s.execute("clip.group", json!({"layers": [a.0, b.0]})).unwrap();
    s.execute("layer.select", json!({"layers": [a.0]})).unwrap();
    s.execute("clip.toggleLink", json!({})).unwrap();
    assert_eq!(s.active_comp().unwrap().layers.len(), 3, "a's sound is its own clip");
    s.execute("clip.toggleLink", json!({})).unwrap();
    assert_eq!(s.active_comp().unwrap().layers.len(), 2, "joined again");
    let (la, lb) = (layer(&s, a).clip.unwrap().link, layer(&s, b).clip.unwrap().link);
    assert!(la.is_none() && lb.is_none(), "freed, and b alone is no group: {la:?} {lb:?}");
    s.execute("clip.move", json!({"layers": [b.0], "delta": 2.0})).unwrap();
    assert_eq!(span(&s, a), (t(0.0), t(10.0)), "a no longer moves with b");
    // A detached pair that is in no group still joins with no link left (`clip.relink`).
    let c = add(&mut s, mp4, 1, 40.0);
    let ca = LayerId(s.execute("clip.detachAudio", json!({"layers": [c.0], "keepLink": true})).unwrap()["audio"][0].as_u64().unwrap());
    s.execute("clip.relink", json!({"layers": [c.0, ca.0]})).unwrap();
    assert!(layer(&s, c).clip.unwrap().link.is_none());
}

/// `clip.toggleLink` with params that aren't an object doesn't panic (it
/// indexed them as one); it runs on the selection.
#[test]
fn toggle_link_takes_any_params() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let a = add(&mut s, mp4, 0, 0.0);
    s.execute("layer.select", json!({"layers": [a.0]})).unwrap();
    let r = s.execute("clip.toggleLink", json!([]));
    assert!(r.is_ok(), "{r:?}");
    assert_eq!(s.active_comp().unwrap().layers.len(), 2);
}

/// U on a grouped clip frees its picture and sound from the group (each moves
/// alone); the clips left in the group stay together, and a lone one is no group.
#[test]
fn unlinking_a_grouped_clip_takes_it_out_of_its_group() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let a = add(&mut s, mp4, 0, 0.0);
    let b = add(&mut s, mp4, 1, 20.0);
    let c = add(&mut s, mp4, 2, 40.0);
    s.execute("clip.group", json!({"layers": [a.0, b.0, c.0]})).unwrap();
    s.execute("layer.select", json!({"layers": [a.0]})).unwrap();
    let r = s.execute("clip.toggleLink", json!({"layers": [a.0]})).unwrap();
    let audio = LayerId(r["audio"][0].as_u64().unwrap());
    let link = |s: &Session, id: LayerId| layer(s, id).clip.unwrap().link;
    assert_eq!((link(&s, a), link(&s, audio)), (None, None));
    assert!(link(&s, b).is_some() && link(&s, b) == link(&s, c), "the others stay a group");
    s.execute("clip.move", json!({"layers": [a.0], "delta": 1.0})).unwrap();
    assert_eq!((span(&s, a).0, span(&s, audio).0, span(&s, b).0, span(&s, c).0), (t(1.0), t(0.0), t(20.0), t(40.0)));
    // Undo of the move and of U puts a back in the group, joined.
    let group = link(&s, b);
    s.execute("edit.undo", json!({})).unwrap();
    s.execute("edit.undo", json!({})).unwrap();
    assert!(s.active_comp().unwrap().layer(audio).is_none(), "joined again");
    assert_eq!((link(&s, a), link(&s, c)), (group, group));
    s.execute("clip.toggleLink", json!({"layers": [a.0]})).unwrap();
    // With one clip left in the group there is no group any more.
    s.execute("clip.toggleLink", json!({"layers": [b.0]})).unwrap();
    assert_eq!(link(&s, c), None);
    // Detach Audio still keeps a grouped clip in its group.
    let d = add(&mut s, mp4, 3, 60.0);
    let e = add(&mut s, mp4, 4, 80.0);
    s.execute("clip.group", json!({"layers": [d.0, e.0]})).unwrap();
    let da = detach(&mut s, d);
    assert!(link(&s, d).is_some() && link(&s, d) == link(&s, da) && link(&s, d) == link(&s, e));
}

/// Hollistic: a still has no source length, so `clip.add`'s `out` sets how long its clip is, past
/// the still duration too (it was clamped to the 5 s still duration).
#[test]
fn clip_add_out_sets_a_stills_length() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let png = import(&mut s, "/m/still.png");
    add(&mut s, mp4, 0, 0.0);
    let long = LayerId(s.execute("clip.add", json!({"item": png, "lane": 1, "time": 2.0, "in": 0.0, "out": 14.0})).unwrap()["layer"].as_u64().unwrap());
    assert_eq!(span(&s, long), (t(2.0), t(16.0)));
    let short = LayerId(s.execute("clip.add", json!({"item": png, "lane": 2, "time": 2.0, "out": 3.0})).unwrap()["layer"].as_u64().unwrap());
    assert_eq!(span(&s, short), (t(2.0), t(5.0)));
    let default = LayerId(s.execute("clip.add", json!({"item": png, "lane": 3, "time": 2.0})).unwrap()["layer"].as_u64().unwrap());
    assert_eq!(span(&s, default), (t(2.0), t(7.0)));
}

/// Clips cut from footage of another frame rate and put end to end leave no black frame: each ends
/// where its `out` does, not where its footage's nearest frame does.
#[test]
fn clips_of_another_frame_rate_leave_no_gap() {
    let mut s = session();
    let a = import(&mut s, "/m/a_23976.mp4");
    let mut at = 0.0;
    let mut last: Option<LayerId> = None;
    for (i, len) in [1.37, 2.02, 0.83, 1.61, 2.9, 1.013, 0.477, 1.75].into_iter().enumerate() {
        let from = 0.31 * i as f64;
        let r = s.execute("clip.add", json!({"item": a, "lane": 0, "time": at, "in": from, "out": from + len, "mode": "overwrite"})).unwrap();
        let id = LayerId(r["layer"].as_u64().unwrap());
        let (start, end) = span(&s, id);
        at += len;
        assert_eq!(end, FrameRate::FPS_30.snap_nearest(t(at)), "clip {i}");
        if let Some(last) = last {
            assert_eq!(span(&s, last).1, start, "clip {i} starts where the one before it ends");
        }
        last = Some(id);
    }
    s.execute("clip.transition", json!({"layer": last.unwrap().0, "kind": "dissolve"})).unwrap();
}

/// An overwrite says which clips it took away and which it cut.
#[test]
fn an_overwrite_tells_what_it_removed() {
    let mut s = session();
    let title = s.execute("clip.addTitle", json!({"time": 1.0, "duration": 2.0, "lane": 0, "text": "Mine"})).unwrap()["layer"].as_u64().unwrap();
    let long = s.execute("clip.addTitle", json!({"time": 4.0, "duration": 4.0, "lane": 0, "text": "Long"})).unwrap()["layer"].as_u64().unwrap();
    let a = import(&mut s, "/m/a.mp4");
    let r = s.execute("clip.add", json!({"item": a, "lane": 0, "time": 0.0, "out": 5.0, "mode": "overwrite"})).unwrap();
    assert_eq!(r["removed"], json!([{"layer": title, "name": "Mine", "in": 1.0, "out": 3.0}]), "{r}");
    assert_eq!(r["trimmed"], json!([{"layer": long, "name": "Long", "in": 5.0, "out": 8.0}]), "{r}");
    let r = s.execute("clip.add", json!({"item": a, "lane": 0, "time": 20.0, "mode": "overwrite"})).unwrap();
    assert!(r["removed"].is_null() && r["trimmed"].is_null(), "{r}");
}

/// Many shapes in one command and one undo step, each with its own paint and name.
#[test]
fn many_paths_go_on_one_shape_layer_at_once() {
    let mut s = session();
    let square = |i: usize| {
        let (x, y) = ((i % 40) as f64, (i / 40) as f64);
        json!({"vertices": [[x, y], [x + 0.8, y], [x + 0.8, y + 0.8], [x, y + 0.8]]})
    };
    let mut paths: Vec<Value> = (0..740).map(square).collect();
    paths[3]["fill"] = json!("#ff0000");
    paths[3]["name"] = json!("Red one");
    let n = s.history.undo.len();
    let r = s.execute_checked("shape.newPath", json!({"paths": paths, "closed": true, "fill": "#ffffff", "stroke": false, "name": "Squares"})).unwrap();
    assert_eq!(s.history.undo.len(), n + 1);
    assert_eq!(r["paths"].as_array().unwrap().len(), 740);
    let l = layer(&s, LayerId(r["layer"].as_u64().unwrap()));
    assert_eq!(l.name, "Squares");
    let groups: Vec<_> = l.props.sub("contents").unwrap().groups().collect();
    assert_eq!(groups.len(), 740);
    let names: std::collections::HashSet<&str> = groups.iter().map(|g| g.name.as_str()).collect();
    assert_eq!(names.len(), 740);
    assert!(names.contains("Red one") && names.contains("Shape 740"));
    let e = s.execute_checked("shape.newPath", json!({"paths": [{"vertices": [[0, 0], [1, 1]]}, {}]})).unwrap_err().to_string();
    assert!(e.contains("paths[1]"), "{e}");
    assert!(s.execute_checked("shape.newPath", json!({"paths": []})).is_err());
}

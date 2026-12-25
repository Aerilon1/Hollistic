//! Layer view ↔ Edit view consistency: Layer-view reorders stick, Pre-compose of
//! clips keeps their links, switches and captions, Layer-view edits follow the clip rules, and
//! sequence undo steps say what changed.

use std::sync::Arc;

use effectcraft_keyframe::{Keyframe, Value as KV};
use effectcraft_project::edit_sequence::{self, BarKind};
use effectcraft_project::{Footage, FootageKind, ItemId, Layer, LayerId};
use effectcraft_render::{FootageSource, Image};
use effectcraft_time::{FrameRate, Tick};
use serde_json::{Value, json};

use effectcraft_engine::Session;

/// `*.mp4`: 10 s of picture and sound; `*.wav`: 30 s of sound.
struct Media;
impl effectcraft_engine::Importer for Media {
    fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
        let (kind, video, secs) = if path.ends_with(".wav") { (FootageKind::Audio, false, 30.0) } else { (FootageKind::Video, true, 10.0) };
        Ok(Footage {
            path: path.to_string(),
            kind,
            width: 64,
            height: 36,
            frame_rate: FrameRate::FPS_30,
            duration: Tick::from_seconds_f64(secs),
            has_video: video,
            has_audio: true,
            loop_count: 1,
            ..Default::default()
        })
    }
}

/// Speech everywhere (the captions' footage).
struct Audio;
impl FootageSource for Audio {
    fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<Image>> {
        None
    }
    fn audio(&self, item: ItemId, f: &Footage, t: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        self.audio_track(item, f, 0, t, frames, rate)
    }
    fn audio_track(&self, _: ItemId, _: &Footage, _: u32, _: Tick, frames: usize, _: u32) -> Option<Vec<f32>> {
        Some((0..frames).flat_map(|i| [0.14 * (i as f32 * 0.3).sin(); 2]).collect())
    }
}

fn t(s: f64) -> Tick {
    Tick::from_seconds_f64(s)
}

fn session() -> Session {
    session_sized(64, 36)
}

fn session_sized(w: u32, h: u32) -> Session {
    let mut s = Session { footage: Arc::new(Audio), importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Master", "width": w, "height": h, "frameRate": 30, "duration": 60})).unwrap();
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

fn video_lane(s: &Session, id: LayerId) -> Option<u16> {
    layer(s, id).clip.and_then(|c| c.video)
}

fn stack_index(s: &Session, id: LayerId) -> usize {
    s.active_comp().unwrap().layers.iter().position(|l| l.id == id).unwrap()
}

fn span(s: &Session, id: LayerId) -> (Tick, Tick) {
    let l = layer(s, id);
    (l.in_point, l.out_point)
}

/// The Layer view is gone; the layer commands these tests run (scripts and agents
/// still run them) act on the sequence as they did there.
fn layer_view(_s: &mut Session) {}

fn last_label(s: &Session) -> String {
    s.history.undo.last().map(|(l, _)| l.clone()).unwrap_or_default()
}

// ---------------------------------------------------------------- 1. reorders stick

#[test]
fn a_layer_view_reorder_puts_the_clip_on_a_track_above_and_the_next_edit_keeps_it() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let a = add(&mut s, mp4, 0, 0.0);
    let b = add(&mut s, mp4, 1, 2.0);
    assert!(stack_index(&s, b) < stack_index(&s, a), "V2 over V1");
    layer_view(&mut s);
    let before = s.project.clone();
    let steps = s.history.undo.len();
    s.execute("layer.arrange", json!({"layers": [a.0], "to": "front"})).unwrap();
    assert!(stack_index(&s, a) < stack_index(&s, b), "A is in front");
    assert!(video_lane(&s, a) > video_lane(&s, b), "A moved to a track over B: {:?} {:?}", video_lane(&s, a), video_lane(&s, b));
    assert_eq!(s.history.undo.len(), steps + 1, "one undo step");
    // One undo restores the stack, the lanes and the tracks.
    s.execute("edit.undo", json!({})).unwrap();
    assert!(Arc::ptr_eq(&s.project, &before) || s.project.same_content(&before));
    assert_eq!(video_lane(&s, a), Some(0));
    s.execute("edit.redo", json!({})).unwrap();
    // The next Edit-mode command (which rebuilds the stack from the lanes) keeps the order.
    s.execute("clip.nudge", json!({"layers": [b.0], "frames": 1})).unwrap();
    assert!(stack_index(&s, a) < stack_index(&s, b), "still in front after a nudge");
    assert!(video_lane(&s, a) > video_lane(&s, b));
}

#[test]
fn a_reorder_between_clips_that_dont_overlap_changes_no_lane() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let a = add(&mut s, mp4, 0, 0.0);
    let b = add(&mut s, mp4, 1, 20.0);
    layer_view(&mut s);
    let tracks = s.active_comp().unwrap().edit.as_ref().unwrap().video_tracks.len();
    s.execute("layer.arrange", json!({"layers": [a.0], "to": "front"})).unwrap();
    assert_eq!((video_lane(&s, a), video_lane(&s, b)), (Some(0), Some(1)));
    assert_eq!(s.active_comp().unwrap().edit.as_ref().unwrap().video_tracks.len(), tracks);
}

// ---------------------------------------------------------------- 2. Pre-compose

#[test]
fn precompose_takes_linked_audio_along_and_the_new_layer_is_a_clip() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let a = add(&mut s, mp4, 0, 2.0);
    let later = add(&mut s, mp4, 0, 20.0);
    let sound = LayerId(s.execute("clip.detachAudio", json!({"layers": [a.0], "keepLink": true})).unwrap()["audio"][0].as_u64().unwrap());
    let before = s.project.clone();
    let steps = s.history.undo.len();
    let r = s.execute("layer.precompose", json!({"layers": [a.0], "name": "Nest"})).unwrap();
    let (inner, pl) = (ItemId(r["comp"].as_u64().unwrap()), LayerId(r["layer"].as_u64().unwrap()));
    // Both parts went in, the inner comp spans them and is a sequence.
    let ic = s.project.comp(inner).unwrap().clone();
    let ids: Vec<LayerId> = ic.layers.iter().map(|l| l.id).collect();
    assert!(ids.contains(&a) && ids.contains(&sound), "{ids:?}");
    assert!(ic.edit.is_some());
    assert_eq!(ic.duration, t(10.0));
    // The new layer is a clip on the first clip's video and audio tracks, where the clips were.
    let l = layer(&s, pl);
    let m = l.clip.clone().expect("a clip");
    assert_eq!((m.video, m.audio), (Some(0), Some(0)));
    assert_eq!((l.in_point, l.out_point), (t(2.0), t(12.0)));
    let c = s.active_comp().unwrap();
    assert!(c.layer(sound).is_none() && c.layer(later).is_some());
    assert_eq!(c.duration, t(60.0), "the sequence's length is unchanged");
    // One undo step.
    assert_eq!(s.history.undo.len(), steps + 1);
    s.execute("edit.undo", json!({})).unwrap();
    assert!(s.project.same_content(&before));
}

#[test]
fn precompose_gives_a_hidden_tracks_clip_its_own_switch_back() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let a = add(&mut s, mp4, 0, 0.0);
    s.execute("tracks.set", json!({"index": 0, "off": true})).unwrap();
    assert!(!layer(&s, a).switches.video, "the hidden track holds it off");
    let r = s.execute("layer.precompose", json!({"layers": [a.0], "name": "Nest"})).unwrap();
    let ic = s.project.comp(ItemId(r["comp"].as_u64().unwrap())).unwrap().clone();
    let inner = ic.layer(a).unwrap();
    assert!(inner.switches.video, "visible inside");
    assert_eq!(inner.clip.as_ref().and_then(|c| c.own_video), None);
    assert!(!ic.edit.as_ref().unwrap().video_tracks[0].off, "the inner track isn't hidden");
}

// ---------------------------------------------------------------- 3. captions (W15)

const WORDS: &[(&str, f64, f64)] =
    &[("Welcome", 0.2, 0.6), ("to", 0.65, 0.75), ("the", 0.8, 0.9), ("show.", 0.95, 1.4), ("They", 5.1, 5.3), ("take", 5.35, 5.6), ("years.", 6.3, 6.8)];

fn caption_layers(s: &Session) -> Vec<Layer> {
    let mut v: Vec<Layer> = s.active_comp().unwrap().layers.iter().filter(|l| l.caption.is_some()).cloned().collect();
    v.sort_by_key(|l| l.in_point);
    v
}

/// Regression (inbox `precompose-drops-caption-layers`): Pre-compose of a captioned clip deleted
/// every caption layer (their words came only from footage layers of the comp itself).
#[test]
fn precompose_keeps_captions_of_a_clip() {
    let mut s = session_sized(1920, 1080);
    let item = import(&mut s, "/m/talk.mp4");
    let words: Vec<Value> = WORDS.iter().map(|(w, a, b)| json!({"text": w, "start": a, "end": b})).collect();
    s.execute("captions.setTranscript", json!({"item": item, "words": words, "covered": [[0, 10]]})).unwrap();
    let clip = add(&mut s, item, 0, 0.0);
    s.execute("captions.addTrack", json!({"mode": "long"})).unwrap();
    let caps = caption_layers(&s);
    assert!(caps.len() >= 2, "{}", caps.len());
    let texts = |s: &Session| caption_layers(s).iter().map(|l| (l.id, l.in_point, l.out_point, effectcraft_captions::sync::layer_text(l))).collect::<Vec<_>>();
    let was = texts(&s);
    let steps = s.history.undo.len();
    let r = s.execute("layer.precompose", json!({"layers": [clip.0], "name": "Base video", "mode": "move", "adjustDuration": true})).unwrap();
    let pl = LayerId(r["layer"].as_u64().unwrap());
    // The caption layers stay, with their words, timed as before.
    assert_eq!(texts(&s), was);
    assert!(s.active_comp().unwrap().captions.as_ref().unwrap().nested.contains(&pl));
    assert_eq!(s.history.undo.len(), steps + 1, "one undo step");
    // Moving the precomp layer moves the captions with it (they read the clip through it).
    s.execute("clip.move", json!({"layers": [pl.0], "delta": 2.0})).unwrap();
    let moved = caption_layers(&s);
    assert!((moved[0].in_point - was[0].1 - t(2.0)).0.abs() <= FrameRate::FPS_30.frame_duration().0, "{:?} vs {:?}", moved[0].in_point, was[0].1);
    s.execute("edit.undo", json!({})).unwrap();
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(texts(&s), was);
    assert!(s.active_comp().unwrap().layer(clip).is_some());
}

/// The same for "Leave all attributes": the layer stays, its source becomes the precomp.
#[test]
fn precompose_leaving_attributes_keeps_captions_of_a_clip() {
    let mut s = session_sized(1920, 1080);
    let item = import(&mut s, "/m/talk.mp4");
    let words: Vec<Value> = WORDS.iter().map(|(w, a, b)| json!({"text": w, "start": a, "end": b})).collect();
    s.execute("captions.setTranscript", json!({"item": item, "words": words, "covered": [[0, 10]]})).unwrap();
    let clip = add(&mut s, item, 0, 1.0);
    s.execute("captions.addTrack", json!({"mode": "long"})).unwrap();
    let texts = |s: &Session| caption_layers(s).iter().map(|l| (l.in_point, effectcraft_captions::sync::layer_text(l))).collect::<Vec<_>>();
    let was = texts(&s);
    assert!(!was.is_empty());
    s.execute("layer.precompose", json!({"layers": [clip.0], "name": "Talk", "mode": "leave"})).unwrap();
    assert_eq!(texts(&s), was);
    assert!(layer(&s, clip).clip.is_some(), "still a clip");
}

// ---------------------------------------------------------------- 4. Layer-view edits follow clip rules

#[test]
fn a_layer_view_solid_is_a_clip_on_a_free_track_and_footage_grows_the_sequence() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let wav = import(&mut s, "/m/music.wav");
    let a = add(&mut s, mp4, 0, 0.0);
    layer_view(&mut s);
    let solid = LayerId(s.execute("layer.newSolid", json!({"name": "Bg"})).unwrap()["layer"].as_u64().unwrap());
    let m = layer(&s, solid).clip.expect("the solid is a clip");
    assert_eq!(m.video, Some(1), "over A, on the first free track");
    assert_eq!(m.audio, None);
    assert!(stack_index(&s, solid) < stack_index(&s, a));
    let info = s.execute("sequence.info", json!({})).unwrap();
    let row = info["clips"].as_array().unwrap().iter().find(|c| c["layer"] == json!(solid.0)).cloned().unwrap();
    assert_eq!(row["video"]["lane"], json!(1));
    assert_eq!(row["video"]["virtual"], json!(false));
    // Sound added past the end: a clip on an audio track, and the sequence grows to fit it.
    let music = LayerId(s.execute("layer.addItem", json!({"item": wav, "time": 50.0})).unwrap()["layer"].as_u64().unwrap());
    let m = layer(&s, music).clip.expect("the sound is a clip");
    assert!(m.audio.is_some() && m.video.is_none());
    assert_eq!(s.active_comp().unwrap().duration, t(80.0));
    // A null stays untracked (FX lane).
    let null = LayerId(s.execute("layer.newNull", json!({})).unwrap()["layer"].as_u64().unwrap());
    assert!(layer(&s, null).clip.is_none());
}

/// Two clips back to back on V1: A [0, 10), B [10, 20); `ripple` sets the sequence's mode.
fn neighbours(ripple: &str) -> (Session, LayerId, LayerId) {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let a = add(&mut s, mp4, 0, 0.0);
    let b = add(&mut s, mp4, 0, 10.0);
    s.execute("sequence.settings", json!({"ripple": ripple})).unwrap();
    layer_view(&mut s);
    (s, a, b)
}

#[test]
fn a_layer_view_stretch_ripples_the_neighbour_or_stops_at_it() {
    let (mut s, a, b) = neighbours("off");
    s.execute("layer.timeStretch", json!({"layers": [a.0], "percent": 200.0})).unwrap();
    assert_eq!(span(&s, a).1, t(10.0), "stopped at B");
    assert_eq!(span(&s, b), (t(10.0), t(20.0)));
    let (mut s, a, b) = neighbours("track");
    s.execute("layer.timeStretch", json!({"layers": [a.0], "percent": 200.0})).unwrap();
    assert_eq!(span(&s, a), (t(0.0), t(20.0)));
    assert_eq!(span(&s, b), (t(20.0), t(30.0)), "B rippled");
}

#[test]
fn a_layer_view_out_trim_ripples_the_neighbour_or_stops_at_it() {
    let (mut s, a, b) = neighbours("off");
    s.execute("clip.move", json!({"layers": [b.0], "delta": 2.0})).unwrap();
    s.execute("layer.timing", json!({"layers": [a.0], "outDelta": 4.0})).unwrap();
    assert_eq!(span(&s, a).1, t(12.0), "stopped at B");
    assert_eq!(span(&s, b), (t(12.0), t(22.0)));
    let (mut s, a, b) = neighbours("track");
    s.execute("clip.move", json!({"layers": [b.0], "delta": 2.0})).unwrap();
    s.execute("layer.timing", json!({"layers": [a.0], "outDelta": 4.0})).unwrap();
    assert_eq!(span(&s, a).1, t(14.0));
    assert_eq!(span(&s, b), (t(16.0), t(26.0)), "B follows A's out point");
}

#[test]
fn alt_page_down_into_a_neighbour_ripples_it_or_stops() {
    let one = FrameRate::FPS_30.frame_duration();
    let (mut s, a, b) = neighbours("off");
    s.execute("layer.moveLater", json!({"layers": [a.0]})).unwrap();
    assert_eq!(span(&s, a), (t(0.0), t(10.0)), "stopped at B");
    assert_eq!(span(&s, b), (t(10.0), t(20.0)));
    let (mut s, a, b2) = neighbours("track");
    s.execute("layer.moveLater", json!({"layers": [a.0]})).unwrap();
    assert_eq!(span(&s, a), (one, t(10.0) + one));
    assert_eq!(span(&s, b2), (t(10.0) + one, t(20.0) + one), "B pushed by the overlap");
    // Earlier into A: B stops there (nothing ripples backwards, even with ripple on).
    let (mut s, a, b) = neighbours("track");
    s.execute("layer.moveEarlier", json!({"layers": [b.0]})).unwrap();
    assert_eq!(span(&s, b), (t(10.0), t(20.0)), "stopped at A");
    assert_eq!(span(&s, a), (t(0.0), t(10.0)));
    // A move with room is just a move.
    s.execute("layer.timing", json!({"layers": [b.0], "delta": 1.0})).unwrap();
    assert_eq!(span(&s, b), (t(11.0), t(21.0)));
}

/// A [0, 10), B [10, 20) and C at `c_at` on V1, in the Layer view with `ripple`; C is
/// locked when `lock_c`.
fn three(ripple: &str, c_at: f64, lock_c: bool) -> (Session, LayerId, LayerId, LayerId) {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let a = add(&mut s, mp4, 0, 0.0);
    let b = add(&mut s, mp4, 0, 10.0);
    let c = add(&mut s, mp4, 0, c_at);
    if lock_c {
        s.execute("layer.setSwitch", json!({"layers": [c.0], "switch": "lock", "value": true})).unwrap();
    }
    s.execute("sequence.settings", json!({"ripple": ripple})).unwrap();
    layer_view(&mut s);
    (s, a, b, c)
}

fn spans_of(s: &Session, ids: &[LayerId]) -> Vec<(Tick, Tick)> {
    ids.iter().map(|&i| span(s, i)).collect()
}

#[test]
fn a_layer_view_move_never_pushes_a_clip_onto_a_locked_clip() {
    // Ripple on: A onto B pushes B 2 s onto the locked C right after it: refused, nothing moves.
    let (mut s, a, b, c) = three("track", 20.0, true);
    let ids = [a, b, c];
    let before = spans_of(&s, &ids);
    let steps = s.history.undo.len();
    let e = s.execute("layer.timing", json!({"layers": [a.0], "delta": 2.0})).unwrap_err().to_string();
    assert!(e.contains("locked clip") && e.contains("in the way"), "{e}");
    assert_eq!(spans_of(&s, &ids), before, "the layers' in and out points are unchanged");
    assert_eq!(s.history.undo.len(), steps, "no undo step");
    // A drag step is refused the same way.
    assert!(s.execute("layer.timing", json!({"layers": [a.0], "delta": 2.0, "merge": "drag"})).is_err());
    assert_eq!(spans_of(&s, &ids), before);
    // Room before the locked clip: it still ripples.
    let (mut s, a, b, c) = three("track", 25.0, true);
    s.execute("layer.timing", json!({"layers": [a.0], "delta": 2.0})).unwrap();
    assert_eq!(spans_of(&s, &[a, b, c]), vec![(t(2.0), t(12.0)), (t(12.0), t(22.0)), (t(25.0), t(35.0))]);
}

#[test]
fn a_layer_view_move_never_leaves_a_locked_sound_behind() {
    let (mut s, a, b, _c) = three("track", 40.0, false);
    let bs = LayerId(s.execute("clip.detachAudio", json!({"layers": [b.0], "keepLink": true})).unwrap()["audio"][0].as_u64().unwrap());
    s.execute("layer.setSwitch", json!({"layers": [bs.0], "switch": "lock", "value": true})).unwrap();
    let ids = [a, b, bs];
    let before = spans_of(&s, &ids);
    let steps = s.history.undo.len();
    let e = s.execute("layer.timing", json!({"layers": [a.0], "delta": 2.0})).unwrap_err().to_string();
    assert!(e.contains("locked clip"), "{e}");
    assert_eq!(spans_of(&s, &ids), before, "nothing moved");
    assert_eq!(s.history.undo.len(), steps);
    // Unlocked, the picture and its sound are pushed together.
    s.execute("layer.setSwitch", json!({"layers": [bs.0], "switch": "lock", "value": false})).unwrap();
    s.execute("layer.timing", json!({"layers": [a.0], "delta": 2.0})).unwrap();
    assert_eq!(spans_of(&s, &ids), vec![(t(2.0), t(12.0)), (t(12.0), t(22.0)), (t(12.0), t(22.0))]);
}

#[test]
fn a_layer_view_move_without_locks_ripples_and_with_ripple_off_stops_at_the_neighbour() {
    let (mut s, a, b, c) = three("track", 20.0, false);
    s.execute("layer.timing", json!({"layers": [a.0], "delta": 2.0})).unwrap();
    assert_eq!(spans_of(&s, &[a, b, c]), vec![(t(2.0), t(12.0)), (t(12.0), t(22.0)), (t(22.0), t(32.0))], "everything ripples");
    // Ripple off with C locked: A still stops at B, no refusal.
    let (mut s, a, b, c) = three("off", 20.0, true);
    s.execute("layer.timing", json!({"layers": [a.0], "delta": 2.0})).unwrap();
    assert_eq!(spans_of(&s, &[a, b, c]), vec![(t(0.0), t(10.0)), (t(10.0), t(20.0)), (t(20.0), t(30.0))]);
}

/// Edit ▸ Duplicate of a sequence's clips in the Layer view is
/// `clip.duplicate` (a free spot on the clip's own track, not an overflow row at the same time);
/// `inPlace` keeps the layer copy.
#[test]
fn a_layer_view_duplicate_of_a_clip_goes_where_clip_duplicate_puts_it() {
    let (mut s, a, _b) = neighbours("off");
    s.execute("time.set", json!({"time": 25.0})).unwrap();
    let r = s.execute("edit.duplicate", json!({"layers": [a.0]})).unwrap();
    let copy = LayerId(r["layers"][0].as_u64().unwrap());
    assert_eq!(span(&s, copy), (t(25.0), t(35.0)), "at the playhead");
    assert_eq!(video_lane(&s, copy), Some(0), "on its own track, clear of the others");
    assert_eq!(span(&s, a), (t(0.0), t(10.0)));
    // The layer copy (Vapor Trail's stack) stays where the original is.
    let r = s.execute("edit.duplicate", json!({"layers": [a.0], "inPlace": true})).unwrap();
    let same = LayerId(r[0].as_u64().unwrap());
    assert_eq!(span(&s, same), (t(0.0), t(10.0)));
}

/// With ripple off a Layer-view drag passes the neighbour (the steps are not
/// stopped) and lands on an empty spot; dropped on the neighbour it slides to the nearer edge.
#[test]
fn a_layer_view_drag_passes_a_neighbour_and_the_drop_resolves_the_overlap() {
    let (mut s, a, b) = neighbours("off");
    let step = |s: &mut Session, id: LayerId, d: f64| s.execute("layer.timing", json!({"layers": [id.0], "delta": d, "merge": "drag-a"})).unwrap();
    step(&mut s, a, 5.0);
    assert_eq!(span(&s, a), (t(5.0), t(15.0)), "over B, not stopped at it");
    step(&mut s, a, 10.0);
    step(&mut s, a, 6.0);
    s.execute("layer.timing", json!({"layers": [a.0], "resolve": true, "merge": "drag-a"})).unwrap();
    assert_eq!((span(&s, a), span(&s, b)), ((t(21.0), t(31.0)), (t(10.0), t(20.0))), "landed past B");
    // Dropped overlapping B: A slides back to B's start (the nearer edge), B stays.
    let (mut s, a, b) = neighbours("off");
    step(&mut s, a, 4.0);
    let steps = s.history.undo.len();
    s.execute("layer.timing", json!({"layers": [a.0], "resolve": true, "merge": "drag-a"})).unwrap();
    assert_eq!((span(&s, a), span(&s, b)), ((t(0.0), t(10.0)), (t(10.0), t(20.0))));
    assert!(s.history.undo.len() <= steps, "the drop joins the drag's undo step (here it nets to no change at all)");
    // B dragged earlier onto A: before 0 there is no room, so it slides after A.
    let (mut s, a, b) = neighbours("off");
    step(&mut s, b, -4.0);
    s.execute("layer.timing", json!({"layers": [b.0], "resolve": true, "merge": "drag-a"})).unwrap();
    assert_eq!((span(&s, a), span(&s, b)), ((t(0.0), t(10.0)), (t(10.0), t(20.0))));
    // Nothing overlaps (or ripple is on): the drop does nothing, not even an undo step.
    let (mut s, a, _) = neighbours("track");
    let steps = s.history.undo.len();
    s.execute("layer.timing", json!({"layers": [a.0], "resolve": true, "merge": "drag-a"})).unwrap();
    assert_eq!(s.history.undo.len(), steps);
    // Ripple on: a drag step still pushes the neighbour.
    step(&mut s, a, 2.0);
    assert_eq!(span(&s, a), (t(2.0), t(12.0)));
}

/// A crossfade is no overlap to resolve: the drop of a drag of a clip with a
/// transition into the clip before it (also a drag that moved less than a frame) keeps it there.
#[test]
fn a_layer_view_drop_keeps_a_crossfade() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let a = add(&mut s, mp4, 0, 0.0);
    let b = add(&mut s, mp4, 0, 10.0);
    s.execute("clip.transition", json!({"ripple": true, "layer": b.0, "length": 1.0})).unwrap();
    s.execute("sequence.settings", json!({"ripple": "off"})).unwrap();
    layer_view(&mut s);
    assert_eq!(span(&s, b), (t(9.0), t(19.0)), "B crossfades with A");
    s.execute("layer.timing", json!({"layers": [b.0], "resolve": true, "merge": "drag-b"})).unwrap();
    assert_eq!((span(&s, a), span(&s, b)), ((t(0.0), t(10.0)), (t(9.0), t(19.0))), "a drag of no frames moved nothing");
    s.execute("layer.timing", json!({"layers": [b.0], "delta": -0.5, "merge": "drag-b"})).unwrap();
    s.execute("layer.timing", json!({"layers": [b.0], "resolve": true, "merge": "drag-b"})).unwrap();
    assert_eq!(span(&s, b), (t(8.5), t(18.5)), "a longer crossfade stays one");
    assert!(layer(&s, b).clip.unwrap().transition_in.is_some(), "B keeps its transition");
}

/// Dropped where neither edge of the clips it overlaps has room, a clip goes to
/// the nearest place that has (it stayed stacked on them).
#[test]
fn a_layer_view_drop_with_no_room_next_to_the_overlap_finds_the_nearest_room() {
    // A [0, 10), B [10, 15), C [15, 20), D [20, 30), E [30, 35) on V1, ripple off.
    let mut s = session();
    s.execute("sequence.settings", json!({"ripple": "off"})).unwrap();
    let mp4 = import(&mut s, "/m/a.mp4");
    let a = add(&mut s, mp4, 0, 0.0);
    let short = |s: &mut Session, at: f64| {
        let id = add(s, mp4, 0, at);
        s.execute("layer.timing", json!({"layers": [id.0], "outDelta": -5.0})).unwrap();
        id
    };
    let b = short(&mut s, 10.0);
    let c = short(&mut s, 15.0);
    let d = add(&mut s, mp4, 0, 20.0);
    let e = short(&mut s, 30.0);
    layer_view(&mut s);
    let ids = [a, b, c, d, e];
    let others = spans_of(&s, &ids[1..]);
    assert_eq!(others, vec![(t(10.0), t(15.0)), (t(15.0), t(20.0)), (t(20.0), t(30.0)), (t(30.0), t(35.0))]);
    // A dragged onto C and D, [17, 27): next to C and D there is no room; back at 0 there is.
    s.execute("layer.timing", json!({"layers": [a.0], "delta": 17.0, "merge": "drag-a"})).unwrap();
    assert_eq!(span(&s, a), (t(17.0), t(27.0)));
    s.execute("layer.timing", json!({"layers": [a.0], "resolve": true, "merge": "drag-a"})).unwrap();
    assert_eq!(span(&s, a), (t(0.0), t(10.0)), "the nearest room");
    assert_eq!(spans_of(&s, &ids[1..]), others, "nothing else moved");
    // [19, 29): after E (16 s on) is nearer than back at 0 (19 s).
    s.execute("layer.timing", json!({"layers": [a.0], "delta": 19.0, "merge": "drag-a2"})).unwrap();
    s.execute("layer.timing", json!({"layers": [a.0], "resolve": true, "merge": "drag-a2"})).unwrap();
    assert_eq!(span(&s, a), (t(35.0), t(45.0)));
}

/// Delete in a panel that edits inside a layer never removes the
/// selected clip (`edit.clear {keepLayers}`), and leaves no undo step.
#[test]
fn clear_with_keep_layers_removes_no_clip() {
    let (mut s, a, _b) = neighbours("off");
    s.execute("layer.select", json!({"layers": [a.0]})).unwrap();
    let steps = s.history.undo.len();
    s.execute("edit.clear", json!({"keepLayers": true})).unwrap();
    assert_eq!(s.active_comp().unwrap().layers.len(), 2);
    assert_eq!(s.history.undo.len(), steps);
    s.execute("edit.clear", json!({})).unwrap();
    assert_eq!(s.active_comp().unwrap().layers.len(), 1, "without it Clear still removes the clip");
}

/// Picking a clip with `clean` (Shift / Ctrl-click on the Edit timeline)
/// leaves no property selected.
#[test]
fn picking_a_clip_clean_drops_the_selected_properties() {
    let (mut s, a, b) = neighbours("off");
    s.execute("layer.select", json!({"layers": [a.0]})).unwrap();
    s.execute("prop.select", json!({"layer": a.0, "path": "transform/opacity"})).unwrap();
    assert!(!s.state.selected_props.is_empty());
    s.execute("layer.select", json!({"layers": [b.0], "add": true})).unwrap();
    assert!(!s.state.selected_props.is_empty(), "a plain add keeps them (the Layer view's meaning)");
    s.execute("layer.select", json!({"layers": [b.0], "toggle": true, "clean": true})).unwrap();
    assert!(s.state.selected_props.is_empty() && s.state.selected_keys.is_empty() && s.state.selected_vertices.is_empty());
}

#[test]
fn sequence_layers_keeps_a_clips_hand_opacity_keys() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    let a = add(&mut s, mp4, 0, 0.0);
    let b = add(&mut s, mp4, 1, 0.0);
    layer_view(&mut s);
    let cid = s.active_comp_id().unwrap();
    s.edit("Key", None, |p, _| {
        let l = p.comp_mut(cid).and_then(|c| c.layer_mut(b)).unwrap();
        let op = l.props.prop_mut(edit_sequence::OPACITY).unwrap();
        effectcraft_keyframe::set_key(&mut op.keys, Keyframe::new(t(5.0), KV::Scalar(50.0)));
        Ok(())
    })
    .unwrap();
    s.execute("layer.sequence", json!({"layers": [a.0, b.0], "overlap": true, "duration": 1.0, "transition": "crossDissolve"})).unwrap();
    let keys: Vec<(Tick, KV)> = layer(&s, b).props.prop(edit_sequence::OPACITY).unwrap().keys.iter().map(|k| (k.time, k.value.clone())).collect();
    assert!(keys.contains(&(t(5.0), KV::Scalar(50.0))), "the hand key stays: {keys:?}");
    assert!(keys.iter().any(|k| k.0 == t(0.0) && k.1 == KV::Scalar(0.0)), "the new fade-in ramp: {keys:?}");
}

#[test]
fn add_title_leaves_no_empty_track_behind() {
    let mut s = session();
    let mp4 = import(&mut s, "/m/a.mp4");
    add(&mut s, mp4, 0, 0.0);
    add(&mut s, mp4, 1, 0.0);
    let n = s.active_comp().unwrap().edit.as_ref().unwrap().video_tracks.len();
    let r = s.execute("clip.addTitle", json!({"time": 20.0, "text": "Hi"})).unwrap();
    let id = LayerId(r["layer"].as_u64().unwrap());
    assert_eq!(video_lane(&s, id), Some(0));
    assert_eq!(s.active_comp().unwrap().edit.as_ref().unwrap().video_tracks.len(), n);
    let lay = edit_sequence::layout(&s.project, s.active_comp().unwrap());
    assert_eq!(lay.bar(id, BarKind::Video).map(|b| b.virtual_lane), Some(false));
}

// ---------------------------------------------------------------- 6. undo labels

#[test]
fn track_and_sequence_settings_name_their_undo_steps() {
    let mut s = session();
    s.execute("tracks.set", json!({"index": 1, "audio": true, "name": "Dialog"})).unwrap();
    assert_eq!(last_label(&s), "Rename Track A2");
    s.execute("tracks.set", json!({"index": 0, "height": "large"})).unwrap();
    assert_eq!(last_label(&s), "Track V1 Height");
    s.execute("tracks.set", json!({"index": 0, "audio": true, "gain": -6.0})).unwrap();
    assert_eq!(last_label(&s), "Track A1 Volume");
    s.execute("tracks.set", json!({"index": 1, "off": true})).unwrap();
    assert_eq!(last_label(&s), "Hide Track V2");
    s.execute("tracks.set", json!({"index": 1, "off": false, "locked": true})).unwrap();
    assert_eq!(last_label(&s), "Track Settings");
    s.execute("sequence.settings", json!({"ripple": "all"})).unwrap();
    assert_eq!(last_label(&s), "Ripple: All Tracks");
    s.execute("sequence.toggleAutoCrossfade", json!({})).unwrap();
    assert_eq!(last_label(&s), "Auto Crossfade Off");
    // edit.history steps back over them by name.
    let names: Vec<String> = s.history.undo.iter().rev().take(2).map(|(l, _)| l.clone()).collect();
    assert_eq!(names, vec!["Auto Crossfade Off".to_string(), "Ripple: All Tracks".to_string()]);
}

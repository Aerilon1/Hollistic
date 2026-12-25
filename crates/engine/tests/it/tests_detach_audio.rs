//! Hollistic (Detach Audio makes independent clips): `clip.detachAudio` gives a picture clip and a
//! sound clip that move, trim and delete on their own (CapCut's Extract Audio, Filmora's Detach
//! Audio), says what it made, and `clip.delete` lists every clip a link took with it.

use std::sync::Arc;

use effectcraft_project::edit_sequence::{self, BarKind};
use effectcraft_project::{Footage, FootageKind, Layer, LayerId};
use effectcraft_time::{FrameRate, Tick};
use serde_json::{Value, json};

use effectcraft_engine::Session;

/// Every file: 10 s of picture and sound.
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

fn t(s: f64) -> Tick {
    Tick::from_seconds_f64(s)
}

fn session() -> Session {
    let mut s = Session { importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Master", "width": 64, "height": 36, "frameRate": 30, "duration": 60})).unwrap();
    s
}

fn add(s: &mut Session, path: &str, time: f64) -> LayerId {
    let item = s.execute("file.import", json!({"paths": [path]})).unwrap()["items"][0].as_u64().unwrap();
    LayerId(s.execute("clip.add", json!({"item": item, "lane": 0, "time": time})).unwrap()["layer"].as_u64().unwrap())
}

/// A sequence with one joined clip (picture and sound) at 0 s.
fn joined_clip() -> (Session, LayerId) {
    let mut s = session();
    let id = add(&mut s, "Bike footage.mp4", 0.0);
    (s, id)
}

fn layer(s: &Session, id: LayerId) -> Option<Layer> {
    s.active_comp().unwrap().layer(id).cloned()
}

fn span(s: &Session, id: LayerId) -> (Tick, Tick) {
    let l = layer(s, id).unwrap();
    (l.in_point, l.out_point)
}

fn link(s: &Session, id: LayerId) -> Option<u64> {
    layer(s, id).and_then(|l| l.clip).and_then(|c| c.link)
}

fn ids(v: &Value) -> Vec<u64> {
    let mut v: Vec<u64> = v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap()).collect();
    v.sort_unstable();
    v
}

fn sorted(mut v: Vec<u64>) -> Vec<u64> {
    v.sort_unstable();
    v
}

/// Detach Audio on `id`: (picture, sound, the result).
fn detach(s: &mut Session, id: LayerId) -> (LayerId, LayerId, Value) {
    let r = s.execute("clip.detachAudio", json!({"layers": [id.0]})).unwrap();
    let (v, a) = (ids(&r["video"]), ids(&r["audio"]));
    assert_eq!(v, vec![id.0], "the picture keeps the clip's id: {r}");
    assert_eq!(a.len(), 1, "one sound clip made: {r}");
    (LayerId(v[0]), LayerId(a[0]), r)
}

fn joined(s: &Session, id: LayerId) -> bool {
    let comp = s.active_comp().unwrap();
    let lay = edit_sequence::layout(&s.project, comp);
    lay.bar(id, BarKind::Video).is_some() && lay.bar(id, BarKind::Audio).is_some()
}

#[test]
fn detach_audio_makes_two_independent_clips_and_says_which() {
    let (mut s, id) = joined_clip();
    let (v, a, r) = detach(&mut s, id);
    assert_ne!(v, a);
    assert_eq!(r["pairs"], json!([{"video": v.0, "audio": a.0, "link": null}]), "{r}");
    assert_eq!(link(&s, v), None, "the picture is linked to nothing");
    assert_eq!(link(&s, a), None, "the sound is linked to nothing");
    let info = s.execute("sequence.info", json!({})).unwrap();
    let clip = |id: LayerId| info["clips"].as_array().unwrap().iter().find(|c| c["layer"] == json!(id.0)).cloned().unwrap();
    assert_eq!(clip(a)["name"], json!("Bike footage.mp4 (audio)"), "{info}");
    assert!(clip(a)["video"].is_null() && !clip(a)["audio"].is_null(), "sound only: {info}");
    assert!(!clip(v)["video"].is_null() && clip(v)["audio"].is_null(), "picture only: {info}");
    assert!(clip(v)["link"].is_null() && clip(a)["link"].is_null(), "not linked: {info}");
}

#[test]
fn deleting_the_detached_sound_leaves_the_picture() {
    let (mut s, id) = joined_clip();
    let (v, a, _) = detach(&mut s, id);
    let before = span(&s, v);
    let r = s.execute("clip.delete", json!({"layers": [a.0], "ripple": false})).unwrap();
    assert_eq!(r, json!({"deleted": 1, "layers": [a.0], "linked": []}));
    assert!(layer(&s, a).is_none(), "the sound went");
    assert_eq!(span(&s, v), before, "the picture stayed where it was");
    // And the other way round.
    s.execute("edit.undo", json!({})).unwrap();
    let r = s.execute("clip.delete", json!({"layers": [v.0]})).unwrap();
    assert_eq!(r, json!({"deleted": 1, "layers": [v.0], "linked": []}));
    assert!(layer(&s, a).is_some(), "the sound stayed");
}

#[test]
fn moving_or_trimming_the_detached_sound_leaves_the_picture() {
    let (mut s, id) = joined_clip();
    let (v, a, _) = detach(&mut s, id);
    let before = span(&s, v);
    s.execute("clip.move", json!({"layers": [a.0], "delta": 3.0})).unwrap();
    assert_eq!(span(&s, a).0, t(3.0), "the sound moved");
    assert_eq!(span(&s, v), before, "the picture didn't");
    s.execute("clip.trim", json!({"layers": [a.0], "edge": "out", "delta": -2.0})).unwrap();
    assert_eq!(span(&s, a).1, t(11.0), "the sound got shorter");
    assert_eq!(span(&s, v), before, "the picture didn't");
    s.execute("clip.move", json!({"layers": [v.0], "delta": 1.0})).unwrap();
    assert_eq!(span(&s, v).0, t(1.0), "the picture moved");
    assert_eq!(span(&s, a).0, t(3.0), "the sound didn't");
}

#[test]
fn undo_brings_the_joined_clip_back() {
    let (mut s, id) = joined_clip();
    let (_, a, _) = detach(&mut s, id);
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(s.active_comp().unwrap().layers.len(), 1, "one clip again");
    assert!(layer(&s, a).is_none());
    assert!(joined(&s, id), "picture and sound joined in one clip");
    // Deleting it takes picture and sound together, as before the detach.
    let r = s.execute("clip.delete", json!({"layers": [id.0]})).unwrap();
    assert_eq!(r, json!({"deleted": 1, "layers": [id.0], "linked": []}));
    assert!(s.active_comp().unwrap().layers.is_empty());
    // Redo after undoing the delete detaches again: the same two independent clips.
    s.execute("edit.undo", json!({})).unwrap();
    assert!(joined(&s, id));
    let (_, a2, _) = detach(&mut s, id);
    s.execute("edit.undo", json!({})).unwrap();
    s.execute("edit.redo", json!({})).unwrap();
    assert_eq!(s.active_comp().unwrap().layers.len(), 2);
    assert!(layer(&s, a2).is_some());
    assert_eq!((link(&s, id), link(&s, a2)), (None, None));
}

#[test]
fn keep_link_detaches_into_linked_parts_and_delete_names_both() {
    let (mut s, id) = joined_clip();
    let r = s.execute("clip.detachAudio", json!({"layers": [id.0], "keepLink": true})).unwrap();
    let a = LayerId(ids(&r["audio"])[0]);
    let k = link(&s, id).expect("linked");
    assert_eq!(link(&s, a), Some(k));
    assert_eq!(r["pairs"][0]["link"], json!(k), "{r}");
    // A move of one moves both; a delete of one deletes both and says so.
    s.execute("clip.move", json!({"layers": [a.0], "delta": 2.0})).unwrap();
    assert_eq!(span(&s, id).0, t(2.0), "the picture followed its linked sound");
    let r = s.execute("clip.delete", json!({"layers": [a.0]})).unwrap();
    assert_eq!(r["deleted"], json!(2), "{r}");
    assert_eq!(ids(&r["layers"]), sorted(vec![id.0, a.0]), "{r}");
    assert_eq!(r["linked"], json!([id.0]), "the picture went only through the link: {r}");
    // `unlinked: true` deletes only what was named.
    s.execute("edit.undo", json!({})).unwrap();
    let r = s.execute("clip.delete", json!({"layers": [a.0], "unlinked": true})).unwrap();
    assert_eq!(r, json!({"deleted": 1, "layers": [a.0], "linked": []}));
    assert!(layer(&s, id).is_some());
}

#[test]
fn a_grouped_clip_keeps_its_parts_in_the_group() {
    let (mut s, id) = joined_clip();
    let other = add(&mut s, "other.mp4", 20.0);
    s.execute("clip.group", json!({"layers": [id.0, other.0]})).unwrap();
    let (v, a, r) = detach(&mut s, id);
    let g = link(&s, other).expect("still grouped");
    assert_eq!((link(&s, v), link(&s, a)), (Some(g), Some(g)), "both parts in the group");
    assert_eq!(r["pairs"][0]["link"], json!(g), "{r}");
    // Deleting the sound takes the group, and the result names everything it took.
    let r = s.execute("clip.delete", json!({"layers": [a.0]})).unwrap();
    assert_eq!(r["deleted"], json!(3), "{r}");
    assert_eq!(ids(&r["linked"]), sorted(vec![v.0, other.0]), "{r}");
}

#[test]
fn toggle_link_separates_and_joins_back() {
    let (mut s, id) = joined_clip();
    let r = s.execute("clip.toggleLink", json!({"layers": [id.0]})).unwrap();
    assert_eq!(ids(&r["video"]), vec![id.0], "{r}");
    let a = LayerId(ids(&r["audio"])[0]);
    assert_eq!((link(&s, id), link(&s, a)), (None, None));
    // U again joins them back into one clip.
    s.execute("clip.toggleLink", json!({"layers": [id.0, a.0]})).unwrap();
    assert_eq!(s.active_comp().unwrap().layers.len(), 1);
    assert!(joined(&s, id));
}

/// Hold Last Frame detaches a joined clip's sound with `keepLink`: the held
/// picture and its sound stay linked, so they move and delete together.
#[test]
fn hold_last_frame_keeps_its_detached_sound_linked() {
    let (mut s, id) = joined_clip();
    add(&mut s, "next.mp4", 12.0);
    s.execute("clip.holdLastFrame", json!({"layers": [id.0]})).unwrap();
    let sound: Vec<LayerId> =
        s.active_comp().unwrap().layers.iter().filter(|l| l.clip.as_ref().is_some_and(|m| m.audio.is_some() && m.video.is_none())).map(|l| l.id).collect();
    assert_eq!(sound.len(), 1, "one sound clip");
    let k = link(&s, id).expect("the held picture is linked");
    assert_eq!(link(&s, sound[0]), Some(k), "to its sound");
    // Deleting the sound takes the held picture with it, and the result says so.
    let r = s.execute("clip.delete", json!({"layers": [sound[0].0]})).unwrap();
    assert_eq!(r["linked"], json!([id.0]), "{r}");
}

/// `clip.rippleDelete` reports like `clip.delete`: an independent sound goes
/// alone, a `keepLink` sound takes its picture and says so.
#[test]
fn ripple_delete_names_what_a_link_took() {
    let (mut s, id) = joined_clip();
    let (v, a, _) = detach(&mut s, id);
    let r = s.execute("clip.rippleDelete", json!({"layers": [a.0]})).unwrap();
    assert_eq!(r, json!({"deleted": 1, "layers": [a.0], "linked": []}));
    assert!(layer(&s, v).is_some(), "the picture stayed");
    let (mut s, id) = joined_clip();
    let r = s.execute("clip.detachAudio", json!({"layers": [id.0], "keepLink": true})).unwrap();
    let a = LayerId(ids(&r["audio"])[0]);
    let r = s.execute("clip.rippleDelete", json!({"layers": [a.0]})).unwrap();
    assert_eq!(r["deleted"], json!(2), "{r}");
    assert_eq!(r["linked"], json!([id.0]), "the picture went through the link: {r}");
    assert!(s.active_comp().unwrap().layers.is_empty());
}

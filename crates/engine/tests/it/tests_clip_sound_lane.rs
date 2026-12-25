//! Footage dropped on V1 over a music bed puts its sound on the first free audio
//! track instead of overwriting the music on A1.

use std::sync::Arc;

use effectcraft_project::{Footage, FootageKind};
use effectcraft_time::{FrameRate, Tick};
use serde_json::json;

use effectcraft_engine::Session;

struct Media;
impl effectcraft_engine::Importer for Media {
    fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
        let music = path.ends_with(".wav");
        Ok(Footage {
            path: path.to_string(),
            kind: if music { FootageKind::Audio } else { FootageKind::Video },
            width: 64,
            height: 36,
            frame_rate: FrameRate::new(30, 1),
            duration: Tick::from_seconds_f64(if music { 10.0 } else { 2.0 }),
            has_video: !music,
            has_audio: true,
            loop_count: 1,
            ..Default::default()
        })
    }
}

fn lanes(s: &Session, id: u64) -> (Option<u16>, Option<u16>) {
    let m = s.active_comp().unwrap().layer(effectcraft_project::LayerId(id)).unwrap().clip.clone().unwrap();
    (m.video, m.audio)
}

#[test]
fn a_clip_dropped_over_music_puts_its_sound_on_the_next_free_track() {
    let mut s = Session { importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "M", "width": 64, "height": 36, "frameRate": 30, "duration": 10})).unwrap();
    let items = s.execute("file.import", json!({"paths": ["/m/music.wav", "/m/shot.mp4"]})).unwrap()["items"].clone();
    let (music, shot) = (items[0].as_u64().unwrap(), items[1].as_u64().unwrap());
    let m = s.execute("clip.add", json!({"item": music, "lane": 0, "audioLane": 0, "time": 0})).unwrap()["layer"].as_u64().unwrap();
    assert_eq!(lanes(&s, m), (None, Some(0)));
    let a = s.execute("clip.add", json!({"item": shot, "lane": 0, "time": 1, "mode": "overwrite"})).unwrap()["layer"].as_u64().unwrap();
    assert_eq!(lanes(&s, a), (Some(0), Some(1)), "picture on V1, sound on A2");
    let b = s.execute("clip.add", json!({"item": shot, "lane": 0, "time": 5, "mode": "overwrite"})).unwrap()["layer"].as_u64().unwrap();
    assert_eq!(lanes(&s, b), (Some(0), Some(1)), "A2 is free there");
    let c = s.execute("clip.add", json!({"item": shot, "lane": 0, "time": 1.5, "mode": "overwrite", "audioLane": 0})).unwrap()["layer"].as_u64().unwrap();
    assert!(lanes(&s, c).1 > Some(0), "a named track that holds the music: the next free one");
    let music_len = |s: &Session| s.active_comp().unwrap().layer(effectcraft_project::LayerId(m)).map(|l| (l.in_point, l.out_point));
    let whole = music_len(&s);
    let r = s.execute("clip.add", json!({"item": shot, "lane": 0, "time": 1.5, "mode": "overwrite", "audioLane": 0, "replaceSound": true})).unwrap();
    assert_eq!((lanes(&s, r["layer"].as_u64().unwrap()).1, r["audioLane"].as_u64()), (Some(0), Some(0)), "asked for: it replaces the music");
    assert_ne!(music_len(&s), whole);
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(music_len(&s), whole);
    let d = s.execute("clip.add", json!({"item": shot, "lane": 0, "time": 12, "mode": "overwrite"})).unwrap()["layer"].as_u64().unwrap();
    assert_eq!(lanes(&s, d), (Some(0), Some(0)), "no music there: sound with its picture");
}

/// Only a clip with pictures moves its sound off the music: a sound-only
/// item added over the music without `audioLane` lands on that track as before (an overwrite
/// replaces the music there). A muted track is skipped like a locked one, and the move is one
/// undo step with the picture and sound still one clip.
#[test]
fn only_footage_with_pictures_moves_its_sound_and_muted_tracks_are_skipped() {
    let mut s = Session { importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "M", "width": 64, "height": 36, "frameRate": 30, "duration": 10})).unwrap();
    let items = s.execute("file.import", json!({"paths": ["/m/music.wav", "/m/sfx.wav", "/m/shot.mp4"]})).unwrap()["items"].clone();
    let (music, sfx, shot) = (items[0].as_u64().unwrap(), items[1].as_u64().unwrap(), items[2].as_u64().unwrap());
    s.execute("clip.add", json!({"item": music, "lane": 0, "audioLane": 0, "time": 0})).unwrap();
    let x = s.execute("clip.add", json!({"item": sfx, "lane": 0, "time": 2, "mode": "overwrite"})).unwrap()["layer"].as_u64().unwrap();
    assert_eq!(lanes(&s, x), (None, Some(0)), "a sound-only item keeps its track");
    s.execute("edit.undo", json!({})).unwrap();
    s.execute("tracks.set", json!({"audio": true, "index": 1, "off": true})).unwrap();
    let before = s.active_comp().unwrap().layers.len();
    let a = s.execute("clip.add", json!({"item": shot, "lane": 0, "time": 1, "mode": "overwrite"})).unwrap()["layer"].as_u64().unwrap();
    assert_eq!(lanes(&s, a), (Some(0), Some(2)), "A2 is muted: A3");
    assert_eq!(s.active_comp().unwrap().layers.len(), before + 1, "one clip: picture and sound linked");
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(s.active_comp().unwrap().layers.len(), before, "one undo step");
}

/// A script that names a track another clip's sound is on: neither that sound nor its picture goes.
#[test]
fn a_named_audio_track_never_takes_another_clips_sound() {
    let mut s = Session { importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "M", "width": 64, "height": 36, "frameRate": 30, "duration": 10})).unwrap();
    let items = s.execute("file.import", json!({"paths": ["/m/sfx.wav", "/m/shot.mp4"]})).unwrap()["items"].clone();
    let (sfx, shot) = (items[0].as_u64().unwrap(), items[1].as_u64().unwrap());
    let mut add = |p: serde_json::Value| s.execute("clip.add", p).unwrap()["layer"].as_u64().unwrap();
    let under = add(json!({"item": shot, "lane": 0, "time": 0, "mode": "overwrite"}));
    let x = add(json!({"item": sfx, "audioLane": 0, "time": 0, "mode": "overwrite"}));
    let over = add(json!({"item": shot, "lane": 1, "audioLane": 0, "time": 0, "mode": "overwrite"}));
    assert_eq!(lanes(&s, under), (Some(0), Some(0)), "the first clip keeps its picture and sound");
    assert_eq!(lanes(&s, x), (None, Some(1)));
    assert_eq!(lanes(&s, over), (Some(1), Some(2)));
    assert_eq!(s.active_comp().unwrap().layers.len(), 3);
}

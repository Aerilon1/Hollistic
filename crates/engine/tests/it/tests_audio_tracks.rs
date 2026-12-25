//! Audio ▸ Audio Track: a footage layer of a multi-track movie plays the track it picks.

use std::sync::Arc;

use effectcraft_project::audio_tracks::{PATH, layer_track};
use effectcraft_project::{Footage, FootageKind, ItemId, LayerId, ParamUi};
use effectcraft_render::{FootageSource, Image};
use effectcraft_time::{FrameRate, Tick};
use serde_json::json;

use effectcraft_engine::Session;

/// Every audio track is a constant level: 0.1 × (track + 1).
struct Levels;
impl FootageSource for Levels {
    fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<Image>> {
        None
    }
    fn audio(&self, item: ItemId, f: &Footage, t: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        self.audio_track(item, f, 0, t, frames, rate)
    }
    fn audio_track(&self, _: ItemId, _: &Footage, track: u32, _: Tick, frames: usize, _: u32) -> Option<Vec<f32>> {
        Some(vec![0.1 * (track + 1) as f32; frames * 2])
    }
}

/// `multi.mkv` has three audio tracks, `single.mkv` one.
struct Movies;
impl effectcraft_engine::Importer for Movies {
    fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
        let n = if path.ends_with("multi.mkv") { 3 } else { 1 };
        Ok(Footage {
            path: path.to_string(),
            kind: FootageKind::Video,
            width: 64,
            height: 48,
            frame_rate: FrameRate::new(10, 1),
            duration: Tick::from_seconds_f64(2.0),
            has_video: true,
            has_audio: true,
            loop_count: 1,
            audio_tracks: (1..=n).map(|k| format!("{k}: AAC Stereo")).collect(),
            ..Default::default()
        })
    }
}

fn level(s: &Session) -> f32 {
    let comp = s.active_comp_id().unwrap();
    let mix = effectcraft_render::audio::mix_comp(&s.project, s.footage.as_ref(), None, comp, Tick::from_seconds_f64(0.5), 16, 48_000);
    mix[0]
}

#[test]
fn a_layer_picks_which_audio_track_plays() {
    let mut s = Session { footage: Arc::new(Levels), importer: Some(Arc::new(Movies)), ..Default::default() };
    s.execute("comp.new", json!({"name": "Main", "width": 64, "height": 48, "duration": 2, "frameRate": 10})).unwrap();
    let item = s.execute("file.import", json!({"paths": ["/m/multi.mkv"]})).unwrap()["items"][0].as_u64().unwrap();
    let id = LayerId(s.execute("layer.addItem", json!({"item": item})).unwrap()["layer"].as_u64().unwrap());
    let layer = |s: &Session| s.active_comp().unwrap().layer(id).unwrap().clone();

    // The new layer has the popup, listing the file's tracks, on the first track.
    let l = layer(&s);
    let prop = l.props.prop(PATH).expect("Audio Track popup");
    assert!(matches!(&prop.ui, ParamUi::Popup { options } if options.len() == 3));
    assert_eq!(layer_track(&l), 0);
    assert!((level(&s) - 0.1).abs() < 1e-4, "{}", level(&s));

    // Picking track 3 plays it, as one undo step.
    s.execute("prop.set", json!({"layer": id.0, "path": PATH, "value": 2})).unwrap();
    assert_eq!(layer_track(&layer(&s)), 2);
    assert!((level(&s) - 0.3).abs() < 1e-4, "{}", level(&s));
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(layer_track(&layer(&s)), 0);
    s.execute("edit.redo", json!({})).unwrap();
    assert_eq!(layer_track(&layer(&s)), 2);

    // Replacing the footage with a single-track movie removes the popup: the first track plays.
    s.execute("file.replaceFootage", json!({"items": [item], "path": "/m/single.mkv"})).unwrap();
    assert!(layer(&s).props.prop(PATH).is_none());
    assert!((level(&s) - 0.1).abs() < 1e-4, "{}", level(&s));
}

/// `audio.setTrack` sets the popup on a clip and its detached sound in one undo
/// step, and refuses a track the file doesn't have or a file with one track.
#[test]
fn audio_set_track_sets_a_clip_and_its_detached_sound() {
    let mut s = Session { footage: Arc::new(Levels), importer: Some(Arc::new(Movies)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Master", "width": 64, "height": 48, "frameRate": 10, "duration": 10})).unwrap();
    let multi = s.execute("file.import", json!({"paths": ["/m/multi.mkv"]})).unwrap()["items"][0].as_u64().unwrap();
    let single = s.execute("file.import", json!({"paths": ["/m/single.mkv"]})).unwrap()["items"][0].as_u64().unwrap();
    let add = |s: &mut Session, item: u64| LayerId(s.execute("clip.add", json!({"item": item, "lane": 0, "time": 0})).unwrap()["layer"].as_u64().unwrap());
    let video = add(&mut s, multi);
    let sound = LayerId(s.execute("clip.detachAudio", json!({"layers": [video.0], "keepLink": true})).unwrap()["audio"][0].as_u64().unwrap());
    let track = |s: &Session, id: LayerId| layer_track(s.active_comp().unwrap().layer(id).unwrap());

    let steps = s.history.undo.len();
    let r = s.execute("audio.setTrack", json!({"layers": [video.0], "track": 2})).unwrap();
    assert_eq!(r["layers"].as_array().unwrap().len(), 2, "{r}");
    assert_eq!((track(&s, video), track(&s, sound)), (2, 2));
    assert_eq!(s.history.undo.len(), steps + 1, "one undo step");
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!((track(&s, video), track(&s, sound)), (0, 0));

    let e = s.execute("audio.setTrack", json!({"layers": [video.0], "track": 3})).unwrap_err().to_string();
    assert!(e.contains("doesn't exist"), "{e}");
    assert_eq!((track(&s, video), track(&s, sound)), (0, 0));
    let one = add(&mut s, single);
    let e = s.execute("audio.setTrack", json!({"layers": [one.0], "track": 0})).unwrap_err().to_string();
    assert!(e.contains("several audio tracks"), "{e}");
    // Layer ▸ Audio ▸ Audio Track… on a one-track layer (no form, so no
    // `track`) says what to select, not that `track` is missing.
    let e = s.execute("audio.setTrack", json!({"layers": [one.0]})).unwrap_err().to_string();
    assert!(e.contains("several audio tracks"), "{e}");
}

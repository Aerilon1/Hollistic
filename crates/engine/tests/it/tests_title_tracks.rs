//! the Title button's track next to a
//! caption track, Audio Spectrum's defaults (its sound and its size) and the Edit view's Solid.

use std::sync::Arc;

use effectcraft_keyframe::Value as KV;
use effectcraft_project::{Footage, FootageKind, ItemKind, LayerId, LayerSource};
use effectcraft_time::{FrameRate, Tick};
use serde_json::{Value, json};

use effectcraft_engine::Session;

/// `*.wav` is sound only, `*.png` a still, anything else a clip with picture and sound; 20 s each.
struct Media;
impl effectcraft_engine::Importer for Media {
    fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
        let (kind, video, audio) = if path.ends_with(".wav") {
            (FootageKind::Audio, false, true)
        } else if path.ends_with(".png") {
            (FootageKind::Still, true, false)
        } else {
            (FootageKind::Video, true, true)
        };
        Ok(Footage {
            path: path.to_string(),
            kind,
            width: if video { 1920 } else { 0 },
            height: if video { 1080 } else { 0 },
            frame_rate: FrameRate::FPS_30,
            duration: Tick::from_seconds_f64(20.0),
            has_video: video,
            has_audio: audio,
            loop_count: 1,
            ..Default::default()
        })
    }
}

fn session() -> Session {
    let mut s = Session { importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Song", "width": 1920, "height": 1080, "frameRate": 30, "duration": 60})).unwrap();
    s
}

fn import(s: &mut Session, path: &str) -> u64 {
    s.execute("file.import", json!({"paths": [path]})).unwrap()["items"][0].as_u64().unwrap()
}

fn add(s: &mut Session, item: u64, time: f64) -> u64 {
    s.execute("clip.add", json!({"item": item, "time": time})).unwrap()["layer"].as_u64().unwrap()
}

/// With the song captioned (sound only, so V1 / V2 hold nothing), the Title button
/// puts the title on the lowest free video track, not on a new track above the caption track.
#[test]
fn a_title_over_a_caption_goes_on_the_lowest_free_video_track() {
    let mut s = session();
    let song = import(&mut s, "/m/song.wav");
    let words =
        json!([{"text": "Neon", "start": 4.2, "end": 4.6}, {"text": "lights", "start": 4.7, "end": 5.1}, {"text": "tonight.", "start": 5.2, "end": 6.0}]);
    s.execute("captions.setTranscript", json!({"item": song, "words": words, "covered": [[0, 20]]})).unwrap();
    add(&mut s, song, 0.0);
    s.execute("captions.addTrack", json!({})).unwrap();
    let caption_lane = |s: &Session| {
        let c = s.active_comp().unwrap();
        c.edit.as_ref().unwrap().video_tracks.iter().position(|t| t.captions.is_some()).unwrap()
    };
    let cap = caption_lane(&s);
    let tracks = s.active_comp().unwrap().edit.as_ref().unwrap().video_tracks.len();
    let r = s.execute("clip.addTitle", json!({"time": 4.25, "duration": 2.0, "text": "Neon lights tonight"})).unwrap();
    let lane = r["lane"].as_u64().unwrap() as usize;
    let c = s.active_comp().unwrap();
    let edit = c.edit.as_ref().unwrap();
    assert!(edit.video_tracks.get(lane).is_some_and(|t| t.captions.is_none()), "not on the caption track: {lane}");
    assert_eq!(caption_lane(&s), cap, "the caption track stays where it was");
    if cap > 0 {
        assert_eq!(lane, 0, "V1 is free there");
        assert_eq!(edit.video_tracks.len(), tracks, "no new track");
    }
    // A clip with a picture under the playhead still gets the title above it.
    let clip = import(&mut s, "/m/clip.mp4");
    let l = add(&mut s, clip, 10.0);
    let under = s.active_comp().unwrap().layer(LayerId(l)).unwrap().clip.as_ref().unwrap().video.unwrap();
    let r = s.execute("clip.addTitle", json!({"time": 11.0, "duration": 2.0})).unwrap();
    let lane = r["lane"].as_u64().unwrap() as u16;
    assert!(lane > under, "above the clip: {lane} vs {under}");
    let c = s.active_comp().unwrap();
    assert!(c.edit.as_ref().unwrap().video_tracks.get(lane as usize).is_some_and(|t| t.captions.is_none()));
}

/// With the caption track the only video track, the Title button still
/// makes a title on a track of its own (a new one), never on the caption track.
#[test]
fn a_title_with_only_a_caption_track_gets_a_track_of_its_own() {
    let mut s = session();
    let song = import(&mut s, "/m/song.wav");
    let words = json!([{"text": "Neon", "start": 4.2, "end": 4.6}, {"text": "lights", "start": 4.7, "end": 5.1}]);
    s.execute("captions.setTranscript", json!({"item": song, "words": words, "covered": [[0, 20]]})).unwrap();
    add(&mut s, song, 0.0);
    s.execute("captions.addTrack", json!({})).unwrap();
    let plain = |s: &Session| s.active_comp().unwrap().edit.as_ref().unwrap().video_tracks.iter().position(|t| t.captions.is_none());
    while let Some(i) = plain(&s) {
        s.execute("tracks.delete", json!({"index": i})).unwrap();
    }
    let tracks = |s: &Session| s.active_comp().unwrap().edit.as_ref().unwrap().video_tracks.iter().map(|t| t.captions.is_some()).collect::<Vec<_>>();
    assert_eq!(tracks(&s), vec![true], "the caption track alone");
    let r = s.execute("clip.addTitle", json!({"time": 4.25, "duration": 2.0, "text": "Neon lights"})).unwrap();
    let lane = r["lane"].as_u64().unwrap() as usize;
    let t = tracks(&s);
    assert_eq!(t.len(), 2, "a new track: {t:?}");
    assert_eq!(t.get(lane), Some(&false), "the title's track is not the caption track: {lane} {t:?}");
}

fn fx_of(s: &Session, layer: u64, uid: u64) -> effectcraft_project::PropGroup {
    s.active_comp().unwrap().layer(LayerId(layer)).unwrap().props.find_group(uid).unwrap().clone()
}

fn apply(s: &mut Session, effect: &str, layer: u64) -> effectcraft_project::PropGroup {
    let r = s.execute("effect.apply", json!({"effect": effect, "layers": [layer]})).unwrap();
    fx_of(s, layer, r["effects"][0].as_u64().unwrap())
}

fn audio_layer(g: &effectcraft_project::PropGroup) -> Option<u64> {
    match g.prop("audioLayer").unwrap().value {
        KV::Layer(l) => l,
        _ => None,
    }
}

/// Audio Spectrum / Audio Waveform on a background solid read the sequence's music
/// (the sound-only clip; the longest when there are several) instead of starting at None.
#[test]
fn a_visualiser_on_a_solid_reads_the_music() {
    let mut s = session();
    let song = import(&mut s, "/m/song.wav");
    let talk = import(&mut s, "/m/talk.mp4");
    let still = import(&mut s, "/m/card.png");
    let song_l = add(&mut s, song, 0.0);
    add(&mut s, talk, 0.0);
    add(&mut s, still, 0.0);
    let solid = s.execute("clip.addLayer", json!({"kind": "solid", "time": 0.0, "duration": 10.0})).unwrap()["layer"].as_u64().unwrap();
    for id in ["ec.generate.audiospectrum", "ec.generate.audiowaveform"] {
        assert_eq!(audio_layer(&apply(&mut s, id, solid)), Some(song_l), "{id}");
    }
    // Two sound-only clips: the longer one (a short sting doesn't win over the song).
    let mut s = session();
    let sting = import(&mut s, "/m/sting.wav");
    let song = import(&mut s, "/m/song.wav");
    let sting_l = add(&mut s, sting, 0.0);
    s.execute("clip.trim", json!({"layers": [sting_l], "edge": "out", "delta": -18.0})).unwrap();
    let song_l = add(&mut s, song, 3.0);
    assert!(s.active_comp().unwrap().layer(LayerId(sting_l)).is_some(), "both sound-only clips are there");
    let solid = s.execute("clip.addLayer", json!({"kind": "solid", "time": 0.0, "duration": 10.0})).unwrap()["layer"].as_u64().unwrap();
    assert_eq!(audio_layer(&apply(&mut s, "ec.generate.audiospectrum", solid)), Some(song_l));
    // A muted song is no choice (the sting then is the music), whether its
    // Audio switch or its audio track is off; a muted only sound gives None.
    s.execute("layer.setSwitch", json!({"layers": [song_l], "switch": "audio", "value": false})).unwrap();
    assert_eq!(audio_layer(&apply(&mut s, "ec.generate.audiospectrum", solid)), Some(sting_l), "the song's switch off");
    s.execute("layer.setSwitch", json!({"layers": [song_l], "switch": "audio", "value": true})).unwrap();
    let song_track = s.active_comp().unwrap().layer(LayerId(song_l)).unwrap().clip.as_ref().unwrap().audio.unwrap();
    s.execute("tracks.set", json!({"audio": true, "index": song_track, "off": true})).unwrap();
    assert_ne!(audio_layer(&apply(&mut s, "ec.generate.audiospectrum", solid)), Some(song_l), "the song's track muted");
    let mut s = session();
    let song = import(&mut s, "/m/song.wav");
    let song_l = add(&mut s, song, 0.0);
    s.execute("layer.setSwitch", json!({"layers": [song_l], "switch": "audio", "value": false})).unwrap();
    let solid = s.execute("clip.addLayer", json!({"kind": "solid", "time": 0.0, "duration": 10.0})).unwrap()["layer"].as_u64().unwrap();
    assert_eq!(audio_layer(&apply(&mut s, "ec.generate.audiospectrum", solid)), None, "a muted only sound");
    // No sound anywhere: None, as before.
    let mut s = session();
    let solid = s.execute("clip.addLayer", json!({"kind": "solid", "time": 0.0, "duration": 10.0})).unwrap()["layer"].as_u64().unwrap();
    assert_eq!(audio_layer(&apply(&mut s, "ec.generate.audiospectrum", solid)), None);
}

/// Audio Spectrum starts as bars ~300 px high (at 1080p) along a line in the lower
/// third, not a 50 px line across the centre where the titles sit.
#[test]
fn audio_spectrum_starts_in_the_lower_third_and_tall_enough() {
    let mut s = session();
    let solid = s.execute("clip.addLayer", json!({"kind": "solid", "time": 0.0, "duration": 10.0})).unwrap()["layer"].as_u64().unwrap();
    let g = apply(&mut s, "ec.generate.audiospectrum", solid);
    assert_eq!(g.prop("maximumHeight").unwrap().value, KV::Scalar(300.0));
    let (a, b) = (g.prop("startPoint").unwrap().value.as_vec2(), g.prop("endPoint").unwrap().value.as_vec2());
    assert!(a[1] > 720.0 && a[1] == b[1], "in the lower third: {a:?} {b:?}");
    assert!(a[0] < b[0], "left to right: {a:?} {b:?}");
    // The line clears the default caption band (16:9: 10 % margin, two
    // lines of 4.5 % at 1.15 leading, so from about y 860 to 972); at 90 % (972) bars ran through it.
    let band_top = 1080.0 * (1.0 - 0.10) - 2.0 * 0.045 * 1.15 * 1080.0;
    assert!(a[1] < band_top, "above the captions: {a:?} vs {band_top}");
}

fn solid_color(s: &Session, layer: u64) -> [f32; 3] {
    let l = s.active_comp().unwrap().layer(LayerId(layer)).unwrap();
    let LayerSource::Solid { item } = l.source else { panic!("a solid") };
    match &s.project.item(item).unwrap().kind {
        ItemKind::Solid(sd) => [sd.color[0], sd.color[1], sd.color[2]],
        _ => panic!("a solid item"),
    }
}

fn span(s: &Session, layer: u64) -> (f64, f64) {
    let l = s.active_comp().unwrap().layer(LayerId(layer)).unwrap();
    (l.in_point.seconds(), l.out_point.seconds())
}

/// The Edit view's New ▸ Solid is black, and `whole` (an empty track's menu) makes it
/// span the sequence's clips instead of a 5 s clip at the click.
#[test]
fn the_edit_view_solid_is_black_and_spans_the_sequence_on_an_empty_track() {
    let mut s = session();
    let song = import(&mut s, "/m/song.wav");
    add(&mut s, song, 2.0);
    let b = s.execute("clip.addLayer", json!({"kind": "solid", "time": 24.0, "lane": 0, "whole": true})).unwrap()["layer"].as_u64().unwrap();
    assert_eq!(span(&s, b), (2.0, 22.0), "the song's span");
    let p: Value = json!({"kind": "solid", "time": 24.0, "lane": 1});
    let a = s.execute("clip.addLayer", p).unwrap()["layer"].as_u64().unwrap();
    assert_eq!(solid_color(&s, a), [0.0, 0.0, 0.0], "black by default");
    assert_eq!(span(&s, a), (24.0, 29.0), "a plain Solid keeps the click and the still length");
    let red = s.execute("clip.addLayer", json!({"kind": "solid", "time": 40.0, "lane": 2, "color": "#ff0000"})).unwrap()["layer"].as_u64().unwrap();
    assert_eq!(solid_color(&s, red), [1.0, 0.0, 0.0], "an explicit colour wins");
}

/// With Ripple on, an empty track's whole-length Solid goes under the
/// clips; inserted at the first clip's start, it pushed every clip on (Ripple All) by its length.
/// One undo step removes it; an empty sequence keeps the click and the still length.
#[test]
fn a_whole_length_solid_moves_no_clip_with_ripple_on() {
    for mode in ["track", "all"] {
        let mut s = session();
        let song = import(&mut s, "/m/song.wav");
        let clip = import(&mut s, "/m/clip.mp4");
        let a = add(&mut s, song, 2.0);
        let b = add(&mut s, clip, 2.0);
        s.execute("sequence.settings", json!({"ripple": mode})).unwrap();
        let before = (span(&s, a), span(&s, b));
        let lanes = s.active_comp().unwrap().edit.as_ref().unwrap().video_tracks.len() as u64;
        let bg = s.execute("clip.addLayer", json!({"kind": "solid", "time": 30.0, "lane": lanes, "whole": true})).unwrap()["layer"].as_u64().unwrap();
        assert_eq!(span(&s, bg), (2.0, 22.0), "{mode}: the clips' span");
        assert_eq!((span(&s, a), span(&s, b)), before, "{mode}: no clip moved");
        s.execute("edit.undo", json!({})).unwrap();
        assert!(s.active_comp().unwrap().layer(LayerId(bg)).is_none(), "{mode}: one undo step");
        assert_eq!((span(&s, a), span(&s, b)), before);
    }
    let mut s = session();
    let bg = s.execute("clip.addLayer", json!({"kind": "solid", "time": 3.0, "lane": 0, "whole": true})).unwrap()["layer"].as_u64().unwrap();
    assert_eq!(span(&s, bg), (3.0, 8.0), "no clips: at the click, the still length");
}

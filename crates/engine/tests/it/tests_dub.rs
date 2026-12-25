//! Dub to English (`captions.dubToEnglish`) with a stand-in voice (a beep per line) and a
//! scripted translating recogniser: the English dub clip lands on its own track at the lines'
//! times, the original voice is muted or turned down, one undo step, a re-run replaces the dub,
//! and a missing voice or translating model stops it before anything is made.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use effectcraft_captions::speech::{RWord, Recognised, Recognizer, Request};
use effectcraft_engine::Session;
use effectcraft_engine::commands::captions::dub::{NEEDS_VOICE, TAG, TRACK_NAME, install_synth};
use effectcraft_keyframe::Value as KV;
use effectcraft_project::{Footage, FootageKind, ItemId, Layer, LayerSource};
use effectcraft_render::{FootageSource, Image};
use effectcraft_time::{FrameRate, Tick};
use serde_json::json;

use crate::tests_captions::with_recogniser;

/// Speech everywhere.
struct Talk;
impl FootageSource for Talk {
    fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<Image>> {
        None
    }
    fn audio_track(&self, _: ItemId, _: &Footage, _: u32, _: Tick, frames: usize, _: u32) -> Option<Vec<f32>> {
        Some((0..frames).flat_map(|i| [0.2 * (i as f32 * 0.3).sin(); 2]).collect())
    }
}

/// A video with sound; a `.wav` is audio as long as the file says.
struct Media;
impl effectcraft_engine::Importer for Media {
    fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
        if path.ends_with(".wav") {
            let len = std::fs::metadata(path).map_err(|e| e.to_string())?.len();
            let secs = len.saturating_sub(44) as f64 / 2.0 / 24_000.0;
            return Ok(Footage {
                path: path.to_string(),
                kind: FootageKind::Audio,
                duration: Tick::from_seconds_f64(secs),
                frame_rate: FrameRate::FPS_30,
                has_audio: true,
                loop_count: 1,
                ..Default::default()
            });
        }
        Ok(Footage {
            path: path.to_string(),
            kind: FootageKind::Video,
            width: 64,
            height: 36,
            frame_rate: FrameRate::FPS_30,
            duration: Tick::from_seconds_f64(8.0),
            has_video: true,
            has_audio: true,
            loop_count: 1,
            ..Default::default()
        })
    }
}

/// A translating recogniser: an English sentence every two seconds from 0.5 s.
struct English {
    calls: AtomicUsize,
    have_large: bool,
    asked: Mutex<Vec<Request>>,
}

impl English {
    fn new(have_large: bool) -> Arc<English> {
        Arc::new(English { calls: AtomicUsize::new(0), have_large, asked: Mutex::new(vec![]) })
    }
}

impl Recognizer for English {
    fn check(&self) -> Result<(), String> {
        Ok(())
    }
    fn recognise(&self, req: &Request, _: &dyn Fn(f64, &str) -> bool) -> Result<Recognised, String> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.asked.lock().unwrap().push(req.clone());
        let secs = std::fs::metadata(&req.wav).map(|m| m.len().saturating_sub(44) as f64 / 32_000.0).unwrap_or(0.0);
        let mut words = vec![];
        let mut t = 0.5;
        while t + 1.0 < secs {
            for (k, w) in ["Hello", "there", "friends."].iter().enumerate() {
                words.push(RWord { text: (*w).into(), start: t + k as f64 * 0.3, end: t + k as f64 * 0.3 + 0.25, conf: 0.9 });
            }
            t += 2.0;
        }
        Ok(Recognised { words, language: "zh".into(), engine: format!("whisper {} fast", req.model), ..Default::default() })
    }
    fn align(&self, _: &std::path::Path, _: &[String], _: &str) -> Result<Vec<Option<(f64, f64, f32)>>, String> {
        Ok(vec![])
    }
    fn models(&self) -> Vec<(String, bool, u32)> {
        vec![("large-v3-turbo".into(), true, 1618), ("large-v3".into(), self.have_large, 3087)]
    }
}

/// The stand-in voice is process-wide: the tests here take turns.
fn with_voice<T>(beep: bool, f: impl FnOnce() -> T) -> T {
    static TURN: Mutex<()> = Mutex::new(());
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    install_synth(beep.then(|| Arc::new(effectcraft_dub::Beep) as Arc<dyn effectcraft_dub::Synth>));
    let r = f();
    install_synth(None);
    r
}

fn with_beep<T>(f: impl FnOnce() -> T) -> T {
    with_voice(true, f)
}

/// A sequence with one Chinese clip at 1 s; the dub's files go to a fresh folder.
fn rig(name: &str) -> (Session, u64, u64) {
    let mut s = Session { footage: Arc::new(Talk), importer: Some(Arc::new(Media)), ..Default::default() };
    let dir = std::env::temp_dir().join(format!("ec-dub-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    s.models_dir = Some(dir.join("models"));
    s.execute("project.setup", json!({"name": "Master", "width": 1920, "height": 1080, "frameRate": 30, "duration": 30})).unwrap();
    // A saved project (set after the setup, which starts a new one).
    s.path = Some(dir.join("Interview.ecproj").to_string_lossy().to_string());
    s.edit("rate", None, |p, _| {
        p.settings.audio_sample_rate = 16_000;
        Ok(())
    })
    .unwrap();
    let item = s.execute("file.import", json!({"paths": ["/m/interview-zh.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    let layer = s.execute("clip.add", json!({"item": item, "lane": 0, "time": 1})).unwrap()["layer"].as_u64().unwrap();
    (s, item, layer)
}

fn dub_layers(s: &Session) -> Vec<Layer> {
    s.active_comp().unwrap().layers.iter().filter(|l| l.comment.starts_with(TAG)).cloned().collect()
}

fn levels(s: &Session, layer: u64) -> [f64; 2] {
    let l = s.active_comp().unwrap().layers.iter().find(|l| l.id.0 == layer).unwrap();
    match l.props.prop("audio/levels").unwrap().value {
        KV::Vec2(v) => v,
        ref v => panic!("{v:?}"),
    }
}

/// Where the first sound in a WAV is (seconds).
fn first_sound(path: &str) -> f64 {
    let b = std::fs::read(path).unwrap();
    let i = b[44..].chunks(2).position(|c| i16::from_le_bytes([c[0], c[1]]).abs() > 1000).unwrap();
    i as f64 / 24_000.0
}

#[test]
fn a_dub_lands_on_its_own_track_at_the_lines_times_in_one_undo_step() {
    let (mut s, _, clip) = rig("place");
    let before = s.project.clone();
    let n = s.history.undo.len();
    let rec = English::new(true);
    let r = with_beep(|| with_recogniser(Some(rec.clone()), || s.execute("captions.dubToEnglish", json!({"keepBackground": false, "wait": true})))).unwrap();
    // Recognised with the translate task on large-v3.
    let asked = rec.asked.lock().unwrap().clone();
    assert!(!asked.is_empty() && asked.iter().all(|q| q.translate && q.model == "large-v3"), "{asked:?}");
    let dubs = dub_layers(&s);
    assert_eq!(dubs.len(), 1);
    let d = &dubs[0];
    assert_eq!(d.name, TRACK_NAME);
    assert!(matches!(d.source, LayerSource::Footage { .. }));
    let lane = d.clip.as_ref().and_then(|c| c.audio).unwrap();
    let comp = s.active_comp().unwrap();
    assert_eq!(comp.edit.as_ref().unwrap().audio_tracks[lane as usize].name, TRACK_NAME);
    // The first English line starts at 1.5 s (the clip at 1 s, the words from 0.5 s): the clip
    // starts on the frame before and its sound at 1.5 s.
    let start = r["start"].as_f64().unwrap();
    assert!((start - 1.5).abs() <= 1.0 / 30.0 + 1e-9, "{r}");
    assert_eq!(d.in_point, Tick::from_seconds_f64(start));
    let path = r["path"].as_str().unwrap();
    assert!(path.contains("Interview Dub"), "beside the project: {path}");
    assert!((start + first_sound(path) - 1.5).abs() < 0.02, "{}", start + first_sound(path));
    assert!(r["lines"].as_u64().unwrap() >= 1, "{r}");
    assert_eq!(r["original"], "muted");
    assert_eq!(levels(&s, clip), [0.0, 0.0], "muted by a silent effect, its levels as they were");
    assert!(muted(&s, clip));
    // One undo step takes it all back.
    assert_eq!(s.history.undo.len(), n + 1, "{:?}", s.history.undo.iter().map(|u| &u.0).collect::<Vec<_>>());
    assert_eq!(s.history.undo.last().unwrap().0, "Dub to English");
    assert!(s.undo());
    assert!(dub_layers(&s).is_empty());
    assert_eq!(levels(&s, clip), [0.0, 0.0]);
    assert!(!muted(&s, clip));
    assert_eq!(s.project.comp(s.active_comp_id().unwrap()).unwrap().layers, before.comp(s.active_comp_id().unwrap()).unwrap().layers);
}

#[test]
fn an_english_caption_track_is_used_as_it_is_and_a_rerun_replaces_the_dub() {
    let (mut s, _, clip) = rig("rerun");
    // Translate to English first: the dub reads that track, not the recogniser.
    s.execute("captions.addTrack", json!({"mode": "long"})).unwrap();
    let rec = English::new(true);
    with_recogniser(Some(rec.clone()), || s.execute("captions.translate", json!({"wait": true}))).unwrap();
    let calls = rec.calls.load(Ordering::SeqCst);
    let r1 = with_beep(|| with_recogniser(Some(rec.clone()), || s.execute("captions.dubToEnglish", json!({"keepBackground": true, "wait": true})))).unwrap();
    assert_eq!(rec.calls.load(Ordering::SeqCst), calls, "no second recognition");
    // No AI engine here: the original sound is turned down under the dub.
    assert_eq!(r1["original"], "lowered", "{r1}");
    assert_eq!(levels(&s, clip), [-15.0, -15.0]);
    // Again, muting this time: still one dub, the levels from the original (not -15 - 96).
    let r2 = with_beep(|| s.execute("captions.dubToEnglish", json!({"keepBackground": false, "voice": "michael", "speed": 1.1, "wait": true}))).unwrap();
    assert_eq!(r2["replaced"], 1);
    assert_eq!(dub_layers(&s).len(), 1);
    assert_eq!(levels(&s, clip), [0.0, 0.0]);
    assert!(muted(&s, clip));
    let tracks: Vec<String> = s.active_comp().unwrap().edit.as_ref().unwrap().audio_tracks.iter().map(|t| t.name.clone()).collect();
    assert_eq!(tracks.iter().filter(|t| *t == TRACK_NAME).count(), 1, "{tracks:?}");
    assert_eq!(r1["lane"], r2["lane"], "the same track");
    // Undo brings the first dub back.
    assert!(s.undo());
    assert_eq!(dub_layers(&s).len(), 1);
    assert_eq!(levels(&s, clip), [-15.0, -15.0]);
    assert!(!muted(&s, clip));
    // The record survives a save and load.
    let back = effectcraft_project::Project::from_json(&s.project.to_json()).unwrap();
    assert!(back.comps().any(|(_, c)| c.layers.iter().any(|l| l.comment.starts_with(TAG))));
}

#[test]
fn a_missing_voice_or_whisper_model_stops_it_before_anything_is_made() {
    let (mut s, _, clip) = rig("missing");
    let before = s.project.clone();
    let n = s.history.undo.len();
    // No stand-in voice, an empty models folder: the voice model is missing.
    let e =
        with_voice(false, || with_recogniser(Some(English::new(true)), || s.execute("captions.dubToEnglish", json!({"wait": true})))).unwrap_err().to_string();
    assert!(e.contains(NEEDS_VOICE) && e.contains("kokoro-v1_0.pth"), "{e}");
    let info = with_voice(false, || s.execute("captions.dubInfo", json!({}))).unwrap();
    assert_eq!(info["ready"], false);
    assert!(info["download"]["bytes"].as_u64().unwrap() > 300_000_000, "{info}");
    // The voice is there but large-v3 isn't: it says so and nothing ran.
    let rec = English::new(false);
    let e = with_beep(|| with_recogniser(Some(rec.clone()), || s.execute("captions.dubToEnglish", json!({"wait": true})))).unwrap_err().to_string();
    assert!(e.contains(effectcraft_engine::commands::captions::translate::NOT_DOWNLOADED) && e.contains("download first"), "{e}");
    assert_eq!(rec.calls.load(Ordering::SeqCst), 0);
    // Bad settings are refused.
    for p in [json!({"voice": "nobody"}), json!({"speed": 3.0}), json!({"source": "elsewhere"})] {
        assert!(with_beep(|| s.execute("captions.dubToEnglish", p.clone())).is_err(), "{p}");
    }
    assert_eq!(s.history.undo.len(), n);
    assert_eq!(s.project, before);
    assert_eq!(levels(&s, clip), [0.0, 0.0]);
    assert!(s.jobs().is_empty());
}

#[test]
fn a_cancelled_dub_changes_nothing() {
    let (mut s, _, _) = rig("cancel");
    let before = s.project.clone();
    // Not waited for: cancelled straight away, then the job is collected.
    let r = with_beep(|| {
        with_recogniser(Some(English::new(true)), || {
            let r = s.execute("captions.dubToEnglish", json!({"wait": false})).unwrap();
            let job = r["job"].as_str().unwrap().to_string();
            s.cancel_job(&job);
            s.wait_jobs();
            r
        })
    });
    assert_eq!(r["started"], true);
    assert_eq!(s.project, before);
    assert!(dub_layers(&s).is_empty());
}

fn level_prop(s: &Session, layer: u64) -> effectcraft_project::Property {
    s.active_comp().unwrap().layers.iter().find(|l| l.id.0 == layer).unwrap().props.prop("audio/levels").unwrap().clone()
}

/// Whether the dub mutes `layer`: its Audio switch stays on (the
/// clip still feeds its captions) and a Stereo Mixer at 0 % ends its effects.
fn muted(s: &Session, layer: u64) -> bool {
    let l = s.active_comp().unwrap().layers.iter().find(|l| l.id.0 == layer).unwrap();
    assert!(l.switches.audio, "the Audio switch stays on");
    let silent = |g: &effectcraft_project::PropGroup| {
        g.match_id == "ec.audio.stereomixer" && ["leftLevel", "rightLevel"].iter().all(|k| g.prop(k).is_some_and(|p| p.value == KV::Scalar(0.0)))
    };
    l.props.group("effects").is_some_and(|fx| fx.groups().last().is_some_and(silent))
}

#[test]
fn a_locked_dub_track_or_clip_stops_a_rerun_before_it_starts() {
    let (mut s, _, _) = rig("locked");
    let rec = English::new(true);
    with_beep(|| with_recogniser(Some(rec.clone()), || s.execute("captions.dubToEnglish", json!({"keepBackground": false, "wait": true})))).unwrap();
    let cid = s.active_comp_id().unwrap();
    let first = dub_layers(&s);
    for lock_track in [false, true] {
        s.edit("lock", None, |p, _| {
            let c = p.comp_mut(cid).unwrap();
            for t in c.edit.as_mut().unwrap().audio_tracks.iter_mut().filter(|t| t.name == TRACK_NAME) {
                t.locked = lock_track;
            }
            for l in c.layers.iter_mut().filter(|l| l.comment.starts_with(TAG)) {
                l.switches.locked = !lock_track;
            }
            Ok(())
        })
        .unwrap();
        let before = s.project.clone();
        let calls = rec.calls.load(Ordering::SeqCst);
        let e = with_beep(|| with_recogniser(Some(rec.clone()), || s.execute("captions.dubToEnglish", json!({"keepBackground": false, "wait": true}))))
            .unwrap_err()
            .to_string();
        assert!(e.contains("unlock the English dub track"), "{e}");
        assert_eq!(rec.calls.load(Ordering::SeqCst), calls, "nothing recognised");
        assert_eq!(s.project, before, "the first dub stays");
        assert_eq!(dub_layers(&s).len(), first.len());
    }
}

#[test]
fn muting_the_original_keeps_its_level_keys() {
    let (mut s, _, clip) = rig("keys");
    let cid = s.active_comp_id().unwrap();
    s.execute("prop.addKey", json!({"layer": clip, "path": "audio/levels", "time": 1.0, "value": [-6.0, -6.0]})).unwrap();
    s.execute("prop.addKey", json!({"layer": clip, "path": "audio/levels", "time": 3.0, "value": [0.0, 0.0]})).unwrap();
    let keyed = level_prop(&s, clip);
    assert_eq!(keyed.keys.len(), 2);
    let rec = English::new(true);
    let dub = |s: &mut Session| {
        with_beep(|| {
            with_recogniser(Some(rec.clone()), || s.execute("captions.dubToEnglish", json!({"layers": [clip], "keepBackground": false, "wait": true})))
        })
        .unwrap()
    };
    let r = dub(&mut s);
    assert_eq!(r["original"], "muted");
    assert_eq!(level_prop(&s, clip), keyed, "the keys and values stay");
    assert!(muted(&s, clip), "a silent effect mutes it");
    let d = dub_layers(&s)[0].id.0;
    s.execute("edit.clear", json!({"layers": [d]})).unwrap();
    assert_eq!(level_prop(&s, clip), keyed);
    s.execute("effect.remove", json!({"layer": clip, "effect": "Muted under the English dub"})).unwrap();
    assert!(!muted(&s, clip));
    dub(&mut s);
    s.edit("an older dub", None, |p, _| {
        let c = p.comp_mut(cid).unwrap();
        let l = c.layer_mut(effectcraft_project::LayerId(clip)).unwrap();
        l.props.sub_mut("effects").unwrap().children.retain(|n| n.as_group().is_none_or(|g| g.match_id != "ec.audio.stereomixer"));
        let was = serde_json::to_value(l.props.prop("audio/levels").unwrap()).unwrap();
        l.switches.audio = true;
        let pr = l.props.prop_mut("audio/levels").unwrap();
        pr.value = KV::Vec2([-96.0, -96.0]);
        pr.keys.clear();
        let old = json!({"levels": [{"layer": clip, "was": was}], "isolated": [], "voice": "af_heart", "speed": 1.0, "keepBackground": false});
        c.layers.iter_mut().find(|l| l.comment.starts_with(TAG)).unwrap().comment = format!("{TAG}{old}");
        Ok(())
    })
    .unwrap();
    assert_eq!(dub(&mut s)["replaced"], 1);
    assert_eq!(level_prop(&s, clip), keyed, "the older dub's levels are put back");
    assert!(muted(&s, clip));
    let mixers = |s: &Session| {
        let c = s.active_comp().unwrap();
        let fx = c.layers.iter().find(|l| l.id.0 == clip).unwrap().props.group("effects").unwrap();
        fx.groups().filter(|g| g.match_id == "ec.audio.stereomixer").count()
    };
    assert_eq!(mixers(&s), 1);
    dub(&mut s);
    assert_eq!(mixers(&s), 1);
}

#[test]
fn muting_the_original_keeps_its_captions() {
    let (mut s, _, clip) = rig("captions");
    let rec = English::new(true);
    s.execute("captions.addTrack", json!({"mode": "long"})).unwrap();
    with_recogniser(Some(rec.clone()), || s.execute("captions.translate", json!({"wait": true}))).unwrap();
    let caps = |s: &Session| s.active_comp().unwrap().layers.iter().filter(|l| l.caption.is_some()).map(|l| l.id).collect::<Vec<_>>();
    let before = caps(&s);
    assert!(!before.is_empty());
    let r = with_beep(|| s.execute("captions.dubToEnglish", json!({"layers": [clip], "keepBackground": false, "wait": true}))).unwrap();
    assert_eq!(r["original"], "muted");
    assert!(muted(&s, clip));
    assert_eq!(caps(&s), before, "the captions stay");
}

#[test]
fn a_clip_on_the_english_dub_track_is_left_alone() {
    let (mut s, _, clip) = rig("overwrite");
    let cid = s.active_comp_id().unwrap();
    let dir = std::env::temp_dir().join(format!("ec-dub-overwrite-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let music = dir.join("music.wav");
    std::fs::write(&music, effectcraft_dub::wav_bytes(&vec![0.1f32; 24_000 * 5], 24_000).unwrap()).unwrap();
    let item = s.execute("file.import", json!({"paths": [music.to_string_lossy()]})).unwrap()["items"][0].as_u64().unwrap();
    let mine = s.execute("clip.add", json!({"item": item, "time": 2, "audioLane": 1, "mode": "overwrite"})).unwrap()["layer"].as_u64().unwrap();
    s.edit("name", None, |p, _| {
        let e = p.comp_mut(cid).unwrap().edit.as_mut().unwrap();
        e.ensure(true, 1);
        e.audio_tracks[1].name = TRACK_NAME.into();
        Ok(())
    })
    .unwrap();
    let theirs =
        |s: &Session| s.active_comp().unwrap().layers.iter().find(|l| l.id.0 == mine).map(|l| (l.in_point, l.out_point, l.clip.as_ref().and_then(|c| c.audio)));
    let was = theirs(&s);
    assert_eq!(was.and_then(|w| w.2), Some(1), "{was:?}");
    let rec = English::new(true);
    for run in 0..2 {
        let r = with_beep(|| {
            with_recogniser(Some(rec.clone()), || s.execute("captions.dubToEnglish", json!({"layers": [clip], "keepBackground": false, "wait": true})))
        })
        .unwrap();
        assert_eq!(r["replaced"], run, "{r}");
        assert_eq!(theirs(&s), was, "the user's clip stays (run {run})");
        let lane = r["lane"].as_u64().unwrap() as usize;
        assert_ne!(lane, 1, "{r}");
        let tracks: Vec<String> = s.active_comp().unwrap().edit.as_ref().unwrap().audio_tracks.iter().map(|t| t.name.clone()).collect();
        assert_eq!(tracks[lane], format!("{TRACK_NAME} 2"), "{tracks:?}");
        assert_eq!(tracks.iter().filter(|t| t.starts_with(TRACK_NAME)).count(), 2, "one new track, reused by the re-run: {tracks:?}");
        assert_eq!(dub_layers(&s).len(), 1);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// The selected-clip source: another clip elsewhere isn't dubbed; a clip without sound can't be.
#[test]
fn only_the_chosen_clip_is_dubbed() {
    let (mut s, item, clip) = rig("source");
    let other = s.execute("clip.add", json!({"item": item, "lane": 1, "time": 12})).unwrap()["layer"].as_u64().unwrap();
    let r = with_beep(|| {
        with_recogniser(Some(English::new(true)), || s.execute("captions.dubToEnglish", json!({"layers": [clip], "keepBackground": false, "wait": true})))
    })
    .unwrap();
    assert!(r["start"].as_f64().unwrap() < 9.0 && r["seconds"].as_f64().unwrap() < 8.0, "{r}");
    assert_eq!(levels(&s, clip), [0.0, 0.0]);
    assert!(muted(&s, clip));
    assert!(!muted(&s, other), "the other clip keeps its sound");
    let solid = s.execute("layer.newSolid", json!({"color": "#ff0000", "width": 64, "height": 36})).unwrap()["layer"].as_u64();
    if let Some(solid) = solid {
        let e = with_beep(|| s.execute("captions.dubToEnglish", json!({"layers": [solid], "wait": true}))).unwrap_err().to_string();
        assert!(e.contains("select a clip with speech"), "{e}");
    }
}

/// The Voice-over clips.
fn read_layers(s: &Session) -> Vec<Layer> {
    use effectcraft_engine::commands::captions::read_aloud::TAG;
    s.active_comp().unwrap().layers.iter().filter(|l| l.comment.starts_with(TAG)).cloned().collect()
}

/// A voice-over from typed words: no clip with sound, no recognition and no translation needed.
#[test]
fn typed_captions_are_read_aloud_on_a_voice_over_track() {
    let (mut s, _, clip) = rig("read");
    s.execute("edit.clear", json!({"layers": [clip]})).unwrap();
    s.execute("captions.addTrack", json!({"mode": "long"})).unwrap();
    // Back to back: the second starts where the first was asked to end.
    s.execute("captions.add", json!({"time": 2.0, "duration": 2.0, "text": "The city is quiet."})).unwrap();
    s.execute("captions.add", json!({"time": 4.0, "duration": 2.0, "text": "Nobody comes out."})).unwrap();
    let e = s.execute("captions.add", json!({"time": 5.0, "text": "No room"})).unwrap_err().to_string();
    assert!(e.contains("already a caption"), "{e}");
    let n = s.history.undo.len();
    let r = with_beep(|| s.execute("captions.readAloud", json!({"wait": true, "voice": "michael"}))).unwrap();
    assert_eq!(r["lines"], 2, "{r}");
    assert_eq!(r["spoken"][1]["text"], "Nobody comes out.");
    assert!((r["spoken"][1]["at"].as_f64().unwrap() - 4.0).abs() < 0.2, "{r}");
    let made = read_layers(&s);
    assert_eq!(made.len(), 1);
    assert_eq!(made[0].name, "Voice-over");
    let lane = made[0].clip.as_ref().and_then(|c| c.audio).unwrap();
    assert_eq!(s.active_comp().unwrap().edit.as_ref().unwrap().audio_tracks[lane as usize].name, "Voice-over");
    assert_eq!(s.history.undo.len(), n + 1, "one undo step");
    // A name said another way: what is written stays.
    let r = with_beep(|| s.execute("captions.readAloud", json!({"wait": true, "say": "Nobody = No buddy at all"}))).unwrap();
    assert_eq!(r["spoken"][1]["text"], "Nobody comes out.");
    let e = s.execute("captions.readAloud", json!({"wait": true, "say": "Nobody"})).unwrap_err().to_string();
    assert!(e.contains("how it sounds"), "{e}");
    // Again: it replaces the first one.
    let r = with_beep(|| s.execute("captions.readAloud", json!({"wait": true}))).unwrap();
    assert_eq!((r["replaced"].as_u64(), read_layers(&s).len()), (Some(1), 1));
}

#[test]
fn a_title_is_read_aloud_and_nothing_to_read_says_so() {
    let (mut s, _, _) = rig("read-title");
    let e = with_beep(|| s.execute("captions.readAloud", json!({"wait": true}))).unwrap_err().to_string();
    assert!(e.contains("nothing to read"), "{e}");
    let t = s.execute("clip.addTitle", json!({"time": 3.0, "text": "Hello there"})).unwrap()["layer"].as_u64().unwrap();
    let r = with_beep(|| s.execute("captions.readAloud", json!({"layers": [t], "wait": true}))).unwrap();
    assert_eq!(r["spoken"][0]["text"], "Hello there", "{r}");
    assert!((r["spoken"][0]["at"].as_f64().unwrap() - 3.0).abs() < 0.05, "{r}");
    // Another title's voice-over goes beside it, not over it.
    let u = s.execute("clip.addTitle", json!({"time": 8.0, "text": "And goodbye"})).unwrap()["layer"].as_u64().unwrap();
    with_beep(|| s.execute("captions.readAloud", json!({"layers": [u], "wait": true}))).unwrap();
    assert_eq!(read_layers(&s).len(), 2);
}

/// A line too long for one page becomes several captions, all inside the time asked for: the next
/// line can start where it ends.
#[test]
fn a_long_caption_leaves_room_for_the_next_line() {
    let (mut s, _, clip) = rig("long-line");
    s.execute("edit.clear", json!({"layers": [clip]})).unwrap();
    s.execute("captions.addTrack", json!({"mode": "long"})).unwrap();
    let long = "The harbour keeps one light more than any of the others: to call in the boats, and hold on, and never to be put out again.";
    s.execute("captions.add", json!({"time": 1.0, "duration": 5.0, "text": long})).unwrap();
    s.execute("captions.add", json!({"time": 6.0, "duration": 2.0, "text": "So when the evening comes, look."})).unwrap();
}

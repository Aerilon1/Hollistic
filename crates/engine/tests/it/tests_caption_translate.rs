//! Translate to English: `captions.translate` recognises the source track's clips
//! with the translate task (a scripted recogniser here), stores the English words as the comp's
//! translations and makes a second track above the original, in one undo step.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use effectcraft_captions::speech::{RWord, Recognised, Recognizer, Request};
use effectcraft_keyframe::Value as KV;
use effectcraft_project::captions::{SourceKey, Task};
use effectcraft_project::{Footage, FootageKind, ItemId, ItemKind, Layer};
use effectcraft_render::{FootageSource, Image};
use effectcraft_time::{FrameRate, Tick};
use serde_json::{Value, json};

use crate::tests_captions::with_recogniser;
use effectcraft_engine::Session;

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

struct Media;
impl effectcraft_engine::Importer for Media {
    fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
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

/// The scripted translator: one English word a second (`<prefix><n>`) at the German words' times (so a
/// write-back into the footage transcript would find them), the requests it was
/// handed, and the models it says it has.
struct Translator {
    prefix: Mutex<String>,
    /// Where in its second each English word starts (the German words: 0.2).
    at: Mutex<f64>,
    asked: Mutex<Vec<Request>>,
    calls: AtomicUsize,
    have_large: bool,
}

impl Translator {
    fn new(have_large: bool) -> Arc<Translator> {
        Arc::new(Translator { prefix: Mutex::new("hello".into()), at: Mutex::new(0.2), asked: Mutex::new(vec![]), calls: AtomicUsize::new(0), have_large })
    }
}

impl Recognizer for Translator {
    fn check(&self) -> Result<(), String> {
        Ok(())
    }
    fn recognise(&self, req: &Request, _: &dyn Fn(f64, &str) -> bool) -> Result<Recognised, String> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.asked.lock().unwrap().push(req.clone());
        let secs = std::fs::metadata(&req.wav).map(|m| m.len().saturating_sub(44) as f64 / 32_000.0).unwrap_or(0.0);
        let prefix = self.prefix.lock().unwrap().clone();
        let at = *self.at.lock().unwrap();
        let words =
            (0..secs.floor() as usize).map(|i| RWord { text: format!("{prefix}{i}"), start: i as f64 + at, end: i as f64 + at + 0.4, conf: 0.9 }).collect();
        Ok(Recognised { words, language: req.language.clone().unwrap_or_default(), engine: format!("whisper {} fast", req.model), ..Default::default() })
    }
    fn align(&self, _: &std::path::Path, _: &[String], _: &str) -> Result<Vec<Option<(f64, f64, f32)>>, String> {
        Ok(vec![])
    }
    fn models(&self) -> Vec<(String, bool, u32)> {
        vec![("large-v3-turbo".into(), true, 1618), ("large-v3".into(), self.have_large, 3087)]
    }
}

/// A sequence with one German clip, transcribed, and its caption track.
fn rig(language: &str) -> (Session, u64, u64) {
    let mut s = Session { footage: Arc::new(Talk), importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Master", "width": 1920, "height": 1080, "frameRate": 30, "duration": 30})).unwrap();
    s.edit("rate", None, |p, _| {
        p.settings.audio_sample_rate = 16_000;
        Ok(())
    })
    .unwrap();
    let item = s.execute("file.import", json!({"paths": ["/m/interview-de.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    let words: Vec<Value> = ["Guten", "Tag", "und", "willkommen.", "Heute", "reden", "wir."]
        .iter()
        .enumerate()
        .map(|(i, w)| json!({"text": w, "start": 0.2 + i as f64, "end": 0.7 + i as f64}))
        .collect();
    s.execute("captions.setTranscript", json!({"item": item, "words": words, "covered": [[0, 8]], "language": language})).unwrap();
    s.execute("clip.add", json!({"item": item, "lane": 0, "time": 0})).unwrap();
    let track = s.execute("captions.addTrack", json!({"mode": "long"})).unwrap()["track"].as_u64().unwrap();
    (s, item, track)
}

fn texts_of(s: &Session, track: u64) -> Vec<String> {
    let mut v: Vec<&Layer> = s.active_comp().unwrap().layers.iter().filter(|l| l.caption.as_ref().is_some_and(|m| m.track == track)).collect();
    v.sort_by_key(|l| l.in_point);
    v.iter().map(|l| effectcraft_captions::sync::layer_text(l).split_whitespace().collect::<Vec<_>>().join(" ")).collect()
}

fn y_of(s: &Session, track: u64) -> f64 {
    let comp = s.active_comp().unwrap();
    let l = comp.layers.iter().find(|l| l.caption.as_ref().is_some_and(|m| m.track == track)).unwrap();
    match l.props.prop("transform/position").unwrap().value {
        KV::Vec3(v) => v[1],
        _ => f64::NAN,
    }
}

#[test]
fn translating_makes_an_english_track_above_the_original_in_one_undo_step() {
    let (mut s, item, src) = rig("de");
    let before = texts_of(&s, src);
    assert_eq!(before.first().map(String::as_str), Some("Guten Tag und willkommen."), "{before:?}");
    let rec = Translator::new(true);
    let n = s.history.undo.len();
    let r = with_recogniser(Some(rec.clone()), || s.execute("captions.translate", json!({"track": src, "wait": true}))).unwrap();
    let id = r["track"].as_u64().unwrap();
    assert_ne!(id, src);
    assert!(r["note"].as_str().unwrap().contains("Whisper's attention"), "{r}");
    // The translate task on large-v3, never aligned, in the language spoken.
    let asked = rec.asked.lock().unwrap().clone();
    assert!(!asked.is_empty() && asked.iter().all(|q| q.translate && !q.align && q.model == "large-v3" && q.language.as_deref() == Some("de")), "{asked:?}");
    let comp = s.active_comp().unwrap();
    let caps = comp.captions.as_ref().unwrap();
    let t = caps.track(id).unwrap();
    assert_eq!(t.task, Task::Translate);
    assert_eq!(t.mode, caps.track(src).unwrap().mode);
    assert_eq!(t.sources, vec![SourceKey::Footage { item: ItemId(item), track: 0 }]);
    // The English words are the comp's; the footage keeps its German transcript.
    assert!(caps.translation(SourceKey::Footage { item: ItemId(item), track: 0 }).is_some_and(|tr| tr.words.iter().all(|w| w.text.starts_with("hello"))));
    let Some(ItemKind::Footage(f)) = s.project.item(ItemId(item)).map(|i| &i.kind) else { panic!() };
    assert_eq!(f.transcripts.get(&0).unwrap().words[0].text, "Guten");
    assert_eq!(texts_of(&s, src), before);
    let english = texts_of(&s, id);
    assert!(!english.is_empty() && english.iter().all(|c| c.split(' ').all(|w| w.starts_with("hello"))), "{english:?}");
    // Stacked above the original (smaller y), without overlapping its block.
    let (y_src, y_en) = (y_of(&s, src), y_of(&s, id));
    assert!(y_en < y_src - 40.0, "{y_en} vs {y_src}");
    // The info says what each track shows and why the translation can't be translated again.
    let info = s.execute("captions.info", json!({})).unwrap();
    let row = |id: u64| info["tracks"].as_array().unwrap().iter().find(|t| t["id"] == id).cloned().unwrap();
    assert_eq!((row(src)["task"].as_str(), row(src)["language"].as_str()), (Some("transcribe"), Some("de")));
    assert_eq!((row(id)["task"].as_str(), row(id)["language"].as_str()), (Some("translate"), Some("en")));
    assert!(row(src)["translateBlocked"].is_null() && row(id)["translateBlocked"].is_string());
    // One undo step takes the track and the translation away.
    assert_eq!(s.history.undo.len(), n + 1);
    assert!(s.undo());
    let caps = s.active_comp().unwrap().captions.as_ref().unwrap();
    assert!(caps.track(id).is_none() && caps.translations.is_empty());
    assert!(texts_of(&s, id).is_empty());
    assert_eq!(texts_of(&s, src), before);
}

#[test]
fn translating_again_replaces_the_translation_not_the_original() {
    let (mut s, item, src) = rig("de");
    let rec = Translator::new(true);
    let first = with_recogniser(Some(rec.clone()), || s.execute("captions.translate", json!({"track": src, "wait": true}))).unwrap()["track"].as_u64().unwrap();
    *rec.prefix.lock().unwrap() = "again".into();
    let second =
        with_recogniser(Some(rec.clone()), || s.execute("captions.translate", json!({"track": src, "wait": true}))).unwrap()["track"].as_u64().unwrap();
    assert_eq!(first, second, "the same track gets the new words");
    let caps = s.active_comp().unwrap().captions.as_ref().unwrap();
    assert_eq!(caps.tracks.len(), 2);
    assert_eq!(caps.translations.len(), 1);
    assert!(texts_of(&s, first).iter().all(|c| c.starts_with("again")), "{:?}", texts_of(&s, first));
    let Some(ItemKind::Footage(f)) = s.project.item(ItemId(item)).map(|i| &i.kind) else { panic!() };
    assert_eq!(f.transcripts.get(&0).unwrap().words[0].text, "Guten");
    assert_eq!(texts_of(&s, src).first().map(String::as_str), Some("Guten Tag und willkommen."));
}

#[test]
fn translation_is_refused_without_large_v3_for_english_and_for_translations() {
    let (mut s, _, src) = rig("de");
    // large-v3 missing: the error names the download; nothing ran, nothing changed.
    let rec = Translator::new(false);
    let n = s.history.undo.len();
    let e = with_recogniser(Some(rec.clone()), || s.execute("captions.translate", json!({"track": src, "wait": true}))).unwrap_err().to_string();
    assert!(e.contains(effectcraft_engine::commands::captions::translate::NOT_DOWNLOADED) && e.contains("3.1 GB") && e.contains("download first"), "{e}");
    assert_eq!(rec.calls.load(Ordering::SeqCst), 0);
    assert_eq!(s.history.undo.len(), n);
    // Turbo can't translate.
    let e = with_recogniser(Some(Translator::new(true)), || s.execute("captions.translate", json!({"track": src, "model": "large-v3-turbo", "wait": true})))
        .unwrap_err()
        .to_string();
    assert!(e.contains("large-v3"), "{e}");
    // A translation isn't translated again; English captions aren't either.
    let id = with_recogniser(Some(Translator::new(true)), || s.execute("captions.translate", json!({"track": src, "wait": true}))).unwrap()["track"]
        .as_u64()
        .unwrap();
    let e = with_recogniser(Some(Translator::new(true)), || s.execute("captions.translate", json!({"track": id, "wait": true}))).unwrap_err().to_string();
    assert!(e.contains("already a translation"), "{e}");
    let (mut en, _, src) = rig("en");
    let e = with_recogniser(Some(Translator::new(true)), || en.execute("captions.translate", json!({"track": src, "wait": true}))).unwrap_err().to_string();
    assert!(e.contains("already in English"), "{e}");
}

#[test]
fn an_edited_translated_caption_keeps_its_text_and_leaves_the_transcript_alone() {
    let (mut s, item, src) = rig("de");
    let id = with_recogniser(Some(Translator::new(true)), || s.execute("captions.translate", json!({"track": src, "wait": true}))).unwrap()["track"]
        .as_u64()
        .unwrap();
    // The first caption in time (the one `texts_of` lists first).
    let layer = s
        .active_comp()
        .unwrap()
        .layers
        .iter()
        .filter(|l| l.caption.as_ref().is_some_and(|m| m.track == id))
        .min_by_key(|l| l.in_point)
        .map(|l| l.id.0)
        .unwrap();
    let r = s.execute("captions.editText", json!({"layer": layer, "text": "Good day"})).unwrap();
    assert_eq!(r["detached"], true, "{r}");
    assert_eq!(texts_of(&s, id).first().map(String::as_str), Some("Good day"));
    let Some(ItemKind::Footage(f)) = s.project.item(ItemId(item)).map(|i| &i.kind) else { panic!() };
    assert_eq!(f.transcripts.get(&0).unwrap().words[0].text, "Guten");
    assert_eq!(texts_of(&s, src).first().map(String::as_str), Some("Guten Tag und willkommen."));
}

/// A project saved with a translation reads back with it; one from before has none.
#[test]
fn translations_survive_a_save_and_load() {
    let (mut s, item, src) = rig("de");
    let id = with_recogniser(Some(Translator::new(true)), || s.execute("captions.translate", json!({"track": src, "wait": true}))).unwrap()["track"]
        .as_u64()
        .unwrap();
    let back = effectcraft_project::Project::from_json(&s.project.to_json()).unwrap();
    let caps = back.comps().find_map(|(_, c)| c.captions.clone()).unwrap();
    assert_eq!(caps.track(id).unwrap().task, Task::Translate);
    assert_eq!(caps.track(src).unwrap().task, Task::Transcribe);
    assert_eq!(
        caps.translation(SourceKey::Footage { item: ItemId(item), track: 0 }),
        s.active_comp().unwrap().captions.as_ref().unwrap().translation(SourceKey::Footage { item: ItemId(item), track: 0 })
    );
}

/// A theme on words of a translating track snaps to the English words'
/// starts, not the footage transcript's (which start elsewhere, or not at all, in the span).
#[test]
fn a_theme_on_translated_words_snaps_to_the_english_words() {
    let (mut s, item, src) = rig("de");
    let rec = Translator::new(true);
    *rec.at.lock().unwrap() = 0.5;
    let id = with_recogniser(Some(rec), || s.execute("captions.translate", json!({"track": src, "wait": true}))).unwrap()["track"].as_u64().unwrap();
    // "hello1" starts at 1.5 s; the German "Tag" at 1.2 s.
    let r = s.execute("captions.applyTheme", json!({"track": id, "theme": "track", "target": {"words": {"item": item, "from": 1.45, "to": 1.55}}})).unwrap();
    assert_eq!(r["marks"], 1, "{r}");
    let caps = s.active_comp().unwrap().captions.as_ref().unwrap();
    let m = caps.track(id).unwrap().marks.last().cloned().unwrap();
    assert_eq!((m.from, m.to), (Tick::from_seconds_f64(1.5), Tick::from_seconds_f64(1.5)));
    assert!(caps.track(src).unwrap().marks.is_empty(), "the source track has no mark");
}

/// Auto Captions never puts the speech on a translating track: named, it's
/// refused (Recognise again there would transcribe into it); picked by length, the source is.
#[test]
fn auto_captions_leaves_a_translating_track_alone() {
    let (mut s, item, src) = rig("de");
    let rec = Translator::new(true);
    let id = with_recogniser(Some(rec.clone()), || s.execute("captions.translate", json!({"track": src, "wait": true}))).unwrap()["track"].as_u64().unwrap();
    let sources = |s: &Session| s.active_comp().unwrap().captions.as_ref().unwrap().track(id).unwrap().sources.clone();
    let before = sources(&s);
    let e = with_recogniser(Some(rec.clone()), || s.execute("captions.generate", json!({"scope": "all", "track": id, "again": true, "wait": true})))
        .unwrap_err()
        .to_string();
    assert!(e.contains("Translate to English on its source track"), "{e}");
    // The source track is Short now; a Long run would have found the (Long) translation first.
    s.execute("captions.resegment", json!({"track": src, "mode": "short"})).unwrap();
    let r = with_recogniser(Some(rec), || s.execute("captions.generate", json!({"scope": "all", "mode": "long", "wait": true}))).unwrap();
    assert_ne!(r["track"].as_u64(), Some(id), "{r}");
    assert_eq!(sources(&s), before);
    let caps = s.active_comp().unwrap().captions.as_ref().unwrap();
    assert!(caps.translation(SourceKey::Footage { item: ItemId(item), track: 0 }).is_some_and(|t| t.words.iter().all(|w| w.text.starts_with("hello"))));
}

/// Auto Captions with a second model into a new track leaves the first track's words alone
/// (the transcript belongs to the clip: the run used to rewrite it, and every track showed it).
#[test]
fn a_second_model_into_a_new_track_leaves_the_first_track_alone() {
    let (mut s, item, first) = rig("en");
    let before = texts_of(&s, first);
    assert!(before.join(" ").contains("Guten"), "{before:?}");
    let rec = Translator::new(true);
    *rec.prefix.lock().unwrap() = "other".into();
    let r = with_recogniser(Some(rec.clone()), || {
        s.execute("captions.generate", json!({"scope": "all", "model": "large-v3", "language": "en", "newTrack": true, "again": true, "wait": true}))
    })
    .unwrap();
    let second = r["track"].as_u64().unwrap();
    assert_ne!(second, first);
    assert_eq!(texts_of(&s, first), before, "the first track kept its words");
    assert!(texts_of(&s, second).join(" ").contains("other0"), "{:?}", texts_of(&s, second));
    assert!(!texts_of(&s, second).join(" ").contains("Guten"));
    // The clip's own transcript is still the first one; the new words live on the new track.
    let f = match &s.project.item(ItemId(item)).unwrap().kind {
        ItemKind::Footage(f) => f.transcripts[&0].words.iter().map(|w| w.text.clone()).collect::<Vec<_>>(),
        _ => vec![],
    };
    assert_eq!(f.first().map(String::as_str), Some("Guten"));
    // Saved and loaded, the new track still shows its own words.
    let back = effectcraft_project::Project::from_json(&s.project.to_json()).unwrap();
    let caps = back.comps().find_map(|(_, c)| c.captions.clone()).unwrap();
    assert!(caps.track(second).unwrap().own_words(SourceKey::Footage { item: ItemId(item), track: 0 }).is_some());
    assert!(caps.track(first).unwrap().own.is_empty());
}

/// Translating again after a clip was added refills the same track (it reads
/// the new clip too) instead of stacking a second translation over the first.
#[test]
fn translating_again_with_a_new_clip_keeps_one_translation_track() {
    let (mut s, item, src) = rig("de");
    let rec = Translator::new(true);
    let first = with_recogniser(Some(rec.clone()), || s.execute("captions.translate", json!({"track": src, "wait": true}))).unwrap()["track"].as_u64().unwrap();
    let other = s.execute("file.import", json!({"paths": ["/m/second-de.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    s.execute("clip.add", json!({"item": other, "lane": 0, "time": 8})).unwrap();
    let second = with_recogniser(Some(rec), || s.execute("captions.translate", json!({"track": src, "wait": true}))).unwrap()["track"].as_u64().unwrap();
    assert_eq!(first, second);
    let caps = s.active_comp().unwrap().captions.as_ref().unwrap();
    assert_eq!(caps.tracks.len(), 2, "{:?}", caps.tracks.iter().map(|t| &t.name).collect::<Vec<_>>());
    let key = |i: u64| SourceKey::Footage { item: ItemId(i), track: 0 };
    assert_eq!(caps.track(first).unwrap().sources, vec![key(item), key(other)]);
    assert!(caps.translation(key(other)).is_some());
}

/// Replace Footage drops the translation with the transcripts (other speech
/// now plays there): the translating track shows nothing until it's run again; undo brings it back.
#[test]
fn replacing_the_footage_drops_its_translation() {
    let (mut s, item, src) = rig("de");
    let id = with_recogniser(Some(Translator::new(true)), || s.execute("captions.translate", json!({"track": src, "wait": true}))).unwrap()["track"]
        .as_u64()
        .unwrap();
    assert!(!texts_of(&s, id).is_empty());
    s.execute("file.replaceFootage", json!({"items": [item], "path": "/m/other.mp4"})).unwrap();
    let caps = s.active_comp().unwrap().captions.as_ref().unwrap();
    assert!(caps.translations.is_empty() && caps.track(id).is_some());
    assert!(texts_of(&s, id).is_empty(), "{:?}", texts_of(&s, id));
    assert!(s.undo());
    assert!(!s.active_comp().unwrap().captions.as_ref().unwrap().translations.is_empty());
    assert!(!texts_of(&s, id).is_empty());
}

/// A file replaced on disk by a longer one (the file-watch reload, not an edit)
/// drops the footage's transcripts; the caption layers of the old file's words go with them,
/// without another edit having to resync the comp.
#[test]
fn a_background_reload_at_another_length_stops_showing_the_old_words() {
    use effectcraft_engine::footage_reload::apply_stamps;
    /// The file's length, set from outside.
    struct Growing(Arc<Mutex<f64>>);
    impl effectcraft_engine::Importer for Growing {
        fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
            let secs = self.0.lock().map(|g| *g).unwrap_or(8.0);
            Ok(Footage {
                path: path.to_string(),
                kind: FootageKind::Video,
                width: 64,
                height: 36,
                frame_rate: FrameRate::FPS_30,
                duration: Tick::from_seconds_f64(secs),
                has_video: true,
                has_audio: true,
                loop_count: 1,
                ..Default::default()
            })
        }
    }
    let (mut s, item, src) = rig("de");
    let len = Arc::new(Mutex::new(8.0));
    s.importer = Some(Arc::new(Growing(len.clone())));
    assert_eq!(texts_of(&s, src).first().map(String::as_str), Some("Guten Tag und willkommen."));
    // The first look only remembers the file's stamp; the file then grows to 12 s.
    apply_stamps(&mut s, vec![("/m/interview-de.mp4".to_string(), Some((1, 1)))]).unwrap();
    *len.lock().unwrap() = 12.0;
    let r = apply_stamps(&mut s, vec![("/m/interview-de.mp4".to_string(), Some((2, 2)))]).unwrap();
    assert_eq!(r["reloaded"], 1, "{r}");
    let Some(ItemKind::Footage(f)) = s.project.item(ItemId(item)).map(|i| &i.kind) else { panic!() };
    assert!(f.transcripts.is_empty(), "the old file's words went");
    assert!(texts_of(&s, src).is_empty(), "no caption layer still shows the old file's words: {:?}", texts_of(&s, src));
}

/// A file-watch reload that took the old words away leaves the project modified
/// (closing it unsaved must not bring them back); one that only changed the file's size leaves a
/// saved project saved.
#[test]
fn a_background_reload_that_drops_the_words_modifies_the_project() {
    use effectcraft_engine::footage_reload::apply_stamps;
    /// The file's length and width, set from outside.
    struct File(Arc<Mutex<(f64, u32)>>);
    impl effectcraft_engine::Importer for File {
        fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
            let (secs, width) = self.0.lock().map(|g| *g).unwrap_or((8.0, 64));
            Ok(Footage {
                path: path.to_string(),
                kind: FootageKind::Video,
                width,
                height: 36,
                frame_rate: FrameRate::FPS_30,
                duration: Tick::from_seconds_f64(secs),
                has_video: true,
                has_audio: true,
                loop_count: 1,
                ..Default::default()
            })
        }
    }
    let (mut s, _, _) = rig("de");
    let file = Arc::new(Mutex::new((8.0, 64)));
    s.importer = Some(Arc::new(File(file.clone())));
    let path = "/m/interview-de.mp4".to_string();
    apply_stamps(&mut s, vec![(path.clone(), Some((1, 1)))]).unwrap();
    s.mark_saved();
    assert!(!s.is_dirty());
    // Another size at the same length: the words stay, the project stays saved.
    *file.lock().unwrap() = (8.0, 128);
    let r = apply_stamps(&mut s, vec![(path.clone(), Some((2, 2)))]).unwrap();
    assert_eq!(r["reloaded"], 1, "{r}");
    assert!(!s.is_dirty(), "only the file's size changed");
    // Another length: the words went, so the project differs from its file.
    *file.lock().unwrap() = (12.0, 128);
    let r = apply_stamps(&mut s, vec![(path, Some((3, 3)))]).unwrap();
    assert_eq!(r["reloaded"], 1, "{r}");
    assert!(s.is_dirty(), "the reload dropped the transcripts");
}

//! Caption speakers: Find Speakers (turns, the embedder seam, joint clustering,
//! cancel, undo), renaming and reassigning, and what the captions do with speakers (page breaks,
//! name prefixes, dashes, the speaker rule).

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use effectcraft_captions::speech::{Recognised, Recognizer, Request};
use effectcraft_project::captions::{CaptionTrack, SourceKey};
use effectcraft_project::{Footage, FootageKind, ItemId, ItemKind};
use effectcraft_render::{FootageSource, Image};
use effectcraft_time::{FrameRate, Tick};
use serde_json::{Value, json};

use crate::tests_captions::with_recogniser;
use effectcraft_engine::Session;

/// Footage that sounds like tones: each file has a schedule of (from s, to s, Hz), a voice per
/// frequency (200 Hz is Ana, 400 Hz Bo, 800 Hz Cy).
struct Tones(HashMap<String, Vec<(f64, f64, f64)>>);

impl FootageSource for Tones {
    fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<Image>> {
        None
    }
    fn audio_track(&self, _: ItemId, f: &Footage, _: u32, t: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        let schedule = self.0.get(&f.path)?;
        let mut out = Vec::with_capacity(frames * 2);
        for i in 0..frames {
            let at = t.seconds() + i as f64 / f64::from(rate);
            let hz = schedule.iter().find(|s| at >= s.0 && at < s.1).map_or(0.0, |s| s.2);
            let v = if hz > 0.0 { (0.5 * (2.0 * std::f64::consts::PI * hz * at).sin()) as f32 } else { 0.0 };
            out.extend([v, v]);
        }
        Some(out)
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
            duration: Tick::from_seconds_f64(40.0),
            has_video: true,
            has_audio: true,
            loop_count: 1,
            ..Default::default()
        })
    }
}

/// The stand-in embedder: it reads the WAV it is given and says which tone each span holds, as a
/// one-hot embedding (200 Hz, 400 Hz, 800 Hz …). It records what it was asked.
#[derive(Default)]
struct Ears {
    /// (samples in the WAV, the spans asked), one per call.
    calls: Mutex<Vec<(usize, Vec<[f64; 2]>)>>,
    entered: AtomicBool,
    /// Wait for a cancel inside the call (the cancel test).
    hold: bool,
}

impl Recognizer for Ears {
    fn check(&self) -> Result<(), String> {
        Ok(())
    }
    fn recognise(&self, _: &Request, _: &dyn Fn(f64, &str) -> bool) -> Result<Recognised, String> {
        Err("not used".into())
    }
    fn align(&self, _: &std::path::Path, _: &[String], _: &str) -> Result<Vec<Option<(f64, f64, f32)>>, String> {
        Ok(vec![])
    }
    fn speaker_embed(&self, wav: &std::path::Path, spans: &[[f64; 2]], progress: &dyn Fn(f64, &str) -> bool) -> Result<Vec<Vec<f32>>, String> {
        let bytes = std::fs::read(wav).map_err(|e| e.to_string())?;
        let pcm: Vec<i16> = bytes.get(44..).unwrap_or_default().as_chunks::<2>().0.iter().map(|c| i16::from_le_bytes(*c)).collect();
        self.calls.lock().unwrap().push((pcm.len(), spans.to_vec()));
        self.entered.store(true, Ordering::SeqCst);
        let t0 = std::time::Instant::now();
        while self.hold && t0.elapsed().as_secs() < 60 {
            if !progress(0.1, "waiting") {
                return Err("cancelled".into());
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        if !progress(0.5, "Telling voices apart") {
            return Err("cancelled".into());
        }
        let rate = 16_000.0;
        Ok(spans
            .iter()
            .map(|[a, b]| {
                let (i, j) = ((a * rate) as usize, ((b * rate) as usize).min(pcm.len()));
                // Zero crossings among the sounding samples only (the pauses are silent).
                let voiced: Vec<i16> = pcm.get(i..j).unwrap_or_default().iter().copied().filter(|v| *v != 0).collect();
                let crossings = voiced.windows(2).filter(|w| (w[0] < 0) != (w[1] < 0)).count();
                let hz = crossings as f64 / 2.0 / (voiced.len().max(1) as f64 / rate);
                let mut e = vec![0.0f32; 8];
                if let Some(slot) = e.get_mut(((hz / 200.0).log2().round().max(0.0)) as usize) {
                    *slot = 1.0;
                }
                e
            })
            .collect())
    }
}

/// One speech turn: its voice (Hz), when it starts and how many words it has (0.5 s each; the last
/// ends a sentence).
type Turn = (f64, f64, usize);

fn words_of(turns: &[Turn]) -> Vec<Value> {
    let mut out = vec![];
    for (k, (_, start, n)) in turns.iter().enumerate() {
        for i in 0..*n {
            let a = start + i as f64 * 0.5;
            let text = if i + 1 == *n { format!("t{k}w{i}.") } else { format!("t{k}w{i}") };
            out.push(json!({"text": text, "start": a, "end": a + 0.45}));
        }
    }
    out
}

fn schedule(turns: &[Turn]) -> Vec<(f64, f64, f64)> {
    turns.iter().map(|(hz, start, n)| (*start, start + *n as f64 * 0.5, *hz)).collect()
}

/// A comp with one clip per file, placed at `at`, each transcribed; a caption track over them.
fn rig(files: &[(&str, f64, &[Turn])]) -> (Session, Vec<u64>) {
    let sched: HashMap<String, Vec<(f64, f64, f64)>> = files.iter().map(|(p, _, t)| (p.to_string(), schedule(t))).collect();
    let mut s = Session { footage: Arc::new(Tones(sched)), importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Master", "width": 1920, "height": 1080, "frameRate": 30, "duration": 120})).unwrap();
    s.edit("rate", None, |p, _| {
        p.settings.audio_sample_rate = 16_000;
        Ok(())
    })
    .unwrap();
    let mut items = vec![];
    for (path, at, turns) in files {
        let item = s.execute("file.import", json!({"paths": [path]})).unwrap()["items"][0].as_u64().unwrap();
        s.execute("captions.setTranscript", json!({"item": item, "words": words_of(turns), "covered": [[0, 40]]})).unwrap();
        s.execute("clip.add", json!({"item": item, "lane": 0, "time": at})).unwrap();
        items.push(item);
    }
    s.execute("captions.addTrack", json!({"mode": "long"})).unwrap();
    (s, items)
}

fn track(s: &Session) -> CaptionTrack {
    s.active_comp().unwrap().captions.as_ref().unwrap().tracks[0].clone()
}

/// The speaker of each word of a footage item's transcript, on the active comp's first caption
/// track (the ids are the track's).
fn speakers_of(s: &Session, item: u64) -> Vec<Option<u32>> {
    let t = track(s);
    let key = SourceKey::Footage { item: ItemId(item), track: 0 };
    match s.project.item(ItemId(item)).map(|i| &i.kind) {
        Some(ItemKind::Footage(f)) => f.transcripts[&0].words.iter().map(|w| t.speaker_at(key, w.start, w.end)).collect(),
        _ => panic!("not footage"),
    }
}

fn caption_texts(s: &Session) -> Vec<String> {
    let mut v: Vec<(Tick, String)> = s
        .active_comp()
        .unwrap()
        .layers
        .iter()
        .filter(|l| l.caption.is_some())
        .map(|l| (l.in_point, effectcraft_captions::sync::layer_text(l).split_whitespace().collect::<Vec<_>>().join(" ")))
        .collect();
    v.sort();
    v.into_iter().map(|x| x.1).collect()
}

const ANA: f64 = 200.0;
const BO: f64 = 400.0;

/// Ana, Bo, Ana: 3.5 s turns, a second apart.
const DIALOGUE: &[Turn] = &[(ANA, 0.5, 7), (BO, 4.5, 7), (ANA, 8.5, 7)];

#[test]
fn find_speakers_labels_the_words_and_names_the_speakers_as_one_undo_step() {
    let (mut s, items) = rig(&[("/m/a.mp4", 0.0, DIALOGUE)]);
    let ears = Arc::new(Ears::default());
    let before = (speakers_of(&s, items[0]), track(&s));
    let r = with_recogniser(Some(ears.clone()), || s.execute("captions.findSpeakers", json!({"wait": true})).unwrap());
    assert_eq!((r["speakers"].as_u64(), r["turns"].as_u64()), (Some(2), Some(3)), "{r}");
    let ids: Vec<u32> = speakers_of(&s, items[0]).into_iter().map(|x| x.unwrap()).collect();
    assert_eq!(ids, [vec![1; 7], vec![2; 7], vec![1; 7]].concat());
    let t = track(&s);
    assert_eq!(t.speakers.iter().map(|x| (x.id, x.name.as_str())).collect::<Vec<_>>(), vec![(1, "Speaker 1"), (2, "Speaker 2")]);
    // The embedder was handed one WAV holding the turns, with their spans counted from its start.
    let calls = ears.calls.lock().unwrap().clone();
    assert_eq!(calls.len(), 1);
    let (samples, spans) = &calls[0];
    assert_eq!(spans.len(), 3);
    assert!(spans[0][0].abs() < 0.05, "the first turn starts the WAV: {spans:?}");
    assert!((spans[1][0] - 4.0).abs() < 0.05 && (spans[2][0] - 8.0).abs() < 0.05, "{spans:?}");
    assert!(*samples as f64 / 16_000.0 >= spans[2][1] - 0.01, "{samples} samples");
    // One undo step.
    assert!(s.undo());
    assert_eq!((speakers_of(&s, items[0]), track(&s)), before);
    // The captions break at the changes: one per turn.
    s.redo();
    assert_eq!(caption_texts(&s).len(), 3);
}

#[test]
fn a_voice_in_two_clips_is_one_speaker_and_two_voices_are_two() {
    // File a: Ana then Bo. File b, later in the comp: Bo then Ana, and a new voice, Cy.
    let a: &[Turn] = &[(ANA, 0.5, 7), (BO, 4.5, 7)];
    let b: &[Turn] = &[(BO, 0.5, 7), (ANA, 4.5, 7), (800.0, 8.5, 7)];
    let (mut s, items) = rig(&[("/m/a.mp4", 0.0, a), ("/m/b.mp4", 20.0, b)]);
    let ears = Arc::new(Ears::default());
    let r = with_recogniser(Some(ears.clone()), || s.execute("captions.findSpeakers", json!({"wait": true})).unwrap());
    assert_eq!(r["speakers"].as_u64(), Some(3), "{r}");
    // Numbered by first appearance in the comp: Ana 1, Bo 2, Cy 3 — in both clips.
    let per_turn = |item: u64| -> Vec<u32> { speakers_of(&s, item).chunks(7).map(|c| c[0].unwrap()).collect() };
    assert_eq!(per_turn(items[0]), [1, 2]);
    assert_eq!(per_turn(items[1]), [2, 1, 3]);
    assert_eq!(ears.calls.lock().unwrap().len(), 2, "one WAV per clip");
    // `max` caps the speakers: two means Cy joins the nearest (all one-hot, so the first).
    let capped = with_recogniser(Some(ears), || s.execute("captions.findSpeakers", json!({"wait": true, "max": 2})).unwrap());
    assert_eq!(capped["speakers"].as_u64(), Some(2), "{capped}");
    assert_eq!(track(&s).speakers.len(), 2);
}

#[test]
fn cancelling_find_speakers_changes_nothing() {
    let (mut s, items) = rig(&[("/m/a.mp4", 0.0, DIALOGUE)]);
    let before = (speakers_of(&s, items[0]), track(&s));
    let revision = s.revision;
    let ears = Arc::new(Ears { hold: true, ..Default::default() });
    with_recogniser(Some(ears.clone()), || {
        let r = s.execute("captions.findSpeakers", json!({})).unwrap();
        let job = r["job"].as_str().unwrap().to_string();
        let t0 = std::time::Instant::now();
        while !ears.entered.load(Ordering::SeqCst) {
            assert!(t0.elapsed().as_secs() < 60, "the embedder never ran");
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        assert!(s.cancel_job(&job));
        s.wait_jobs();
    });
    assert_eq!((speakers_of(&s, items[0]), track(&s)), before, "transcripts and track untouched");
    assert_eq!(s.revision, revision, "no edit was made");
}

#[test]
fn find_speakers_says_what_is_missing() {
    let (mut s, _) = rig(&[("/m/a.mp4", 0.0, DIALOGUE)]);
    // No recogniser installed.
    let e = with_recogniser(None, || s.execute("captions.findSpeakers", json!({"wait": true}))).unwrap_err();
    assert!(e.to_string().contains("isn't available"), "{e}");
    // A comp with no transcript on the track.
    let (mut s, _) = rig(&[("/m/a.mp4", 0.0, &[])]);
    let e = with_recogniser(Some(Arc::new(Ears::default())), || s.execute("captions.findSpeakers", json!({"wait": true}))).unwrap_err();
    assert!(e.to_string().contains("no transcribed speech"), "{e}");
}

// ---------------------------------------------------------------- editing

/// A transcript with two speakers' sentences back to back (0.2 s apart): "Hello there friend."
/// (speaker 1) and "Hi how are you." (speaker 2).
fn two_speakers() -> (Session, u64) {
    let (mut s, items) = rig(&[("/m/a.mp4", 0.0, &[])]);
    let item = items[0];
    let w = |t: &str, a: f64, sp: u32| json!({"text": t, "start": a, "end": a + 0.35, "speaker": sp});
    let words = vec![w("Hello", 0.5, 1), w("there", 0.9, 1), w("friend.", 1.3, 1), w("Hi", 1.9, 2), w("how", 2.3, 2), w("are", 2.7, 2), w("you.", 3.1, 2)];
    s.execute("captions.setTranscript", json!({"item": item, "words": words, "covered": [[0, 40]]})).unwrap();
    s.execute("captions.setSpeaker", json!({"words": {"item": item, "from": 0.0, "to": 1.3}, "speaker": 1})).unwrap();
    s.execute("captions.setSpeaker", json!({"words": {"item": item, "from": 1.9, "to": 3.1}, "speaker": 2})).unwrap();
    (s, item)
}

fn blocks(s: &mut Session) -> Vec<Value> {
    s.execute("captions.info", json!({})).unwrap()["tracks"][0]["blocks"].as_array().unwrap().clone()
}

#[test]
fn a_page_breaks_at_every_change_of_speaker() {
    let (mut s, item) = two_speakers();
    assert_eq!(caption_texts(&s), ["Hello there friend.", "Hi how are you."]);
    // The speaker of every word is in captions.info.
    let b = blocks(&mut s);
    assert_eq!(b[0]["words"][0]["speaker"], json!(1));
    assert_eq!(b[1]["words"][0]["speaker"], json!(2));
    // Off: the two sentences share a caption (a 0.6 s pause is under the hard pause).
    s.execute("captions.setSpeakerOptions", json!({"breakOnChange": false})).unwrap();
    assert_eq!(caption_texts(&s), ["Hello there friend. Hi how are you."]);
    s.execute("captions.setSpeakerOptions", json!({"breakOnChange": true})).unwrap();
    assert_eq!(caption_texts(&s).len(), 2);
    // Alternating speakers: a page per change.
    let alt = ["a", "b", "c", "d", "e", "f"];
    let words: Vec<Value> = alt
        .iter()
        .enumerate()
        .map(|(i, t)| json!({"text": *t, "start": 5.0 + i as f64 * 0.4, "end": 5.0 + i as f64 * 0.4 + 0.3, "speaker": (i % 2) + 1}))
        .collect();
    s.execute("captions.setTranscript", json!({"item": item, "words": words, "covered": [[4, 40]], "merge": true})).unwrap();
    let texts = caption_texts(&s);
    assert_eq!(texts.len(), 2 + 6, "{texts:?}");
}

#[test]
fn the_speaker_rule_paints_that_speakers_words_with_its_theme() {
    let (mut s, _) = two_speakers();
    let b = blocks(&mut s);
    assert_eq!((b[0]["theme"].as_str(), b[1]["theme"].as_str()), (Some("track"), Some("track")));
    let r = s.execute("captions.setRule", json!({"kind": "speaker", "speaker": 2, "theme": "quote-gradient"})).unwrap();
    assert_eq!((r["kind"].as_str(), r["speaker"].as_u64()), (Some("speaker"), Some(2)));
    let b = blocks(&mut s);
    assert_eq!((b[0]["theme"].as_str(), b[1]["theme"].as_str()), (Some("track"), Some("quote-gradient")));
    assert_eq!(b[1]["themeFrom"], json!("rule"));
    // The rule is listed with the speaker it is for; a speaker the track doesn't have is refused.
    let info = s.execute("captions.info", json!({})).unwrap();
    assert_eq!(info["tracks"][0]["autoRules"][0]["kind"], json!({"speaker": 2}));
    assert!(s.execute("captions.setRule", json!({"kind": "speaker", "speaker": 7, "theme": "quote-gradient"})).is_err());
    assert!(s.execute("captions.setRule", json!({"kind": "speaker", "theme": "quote-gradient"})).is_err());
    // Off again.
    s.execute("captions.setRule", json!({"kind": "speaker", "speaker": 2, "theme": null})).unwrap();
    assert_eq!(blocks(&mut s)[1]["theme"], json!("track"));
}

#[test]
fn renaming_a_speaker_changes_the_name_prefix() {
    let (mut s, _) = two_speakers();
    // Off by default.
    assert_eq!(caption_texts(&s), ["Hello there friend.", "Hi how are you."]);
    s.execute("captions.setSpeakerOptions", json!({"label": "prefix"})).unwrap();
    assert_eq!(caption_texts(&s), ["Speaker 1: Hello there friend.", "Speaker 2: Hi how are you."]);
    let r = s.execute("captions.renameSpeaker", json!({"speaker": 1, "name": "  Ana   Ruiz "})).unwrap();
    assert_eq!(r["name"], json!("Ana Ruiz"));
    assert_eq!(caption_texts(&s), ["Ana Ruiz: Hello there friend.", "Speaker 2: Hi how are you."]);
    // An empty name is the default again; an unknown speaker is refused.
    s.execute("captions.renameSpeaker", json!({"speaker": 1, "name": ""})).unwrap();
    assert_eq!(caption_texts(&s)[0], "Speaker 1: Hello there friend.");
    assert!(s.execute("captions.renameSpeaker", json!({"speaker": 9, "name": "x"})).is_err());
    // One undo step.
    s.execute("captions.renameSpeaker", json!({"speaker": 2, "name": "Bo"})).unwrap();
    assert!(s.undo());
    assert_eq!(caption_texts(&s)[1], "Speaker 2: Hi how are you.");
    // The label is the name once per turn: a speaker's second caption has none.
    s.execute("captions.setRules", json!({"wordsMax": 2})).unwrap();
    let texts = caption_texts(&s);
    assert_eq!(texts.iter().filter(|t| t.starts_with("Speaker 1:")).count(), 1, "{texts:?}");
    assert_eq!(texts.iter().filter(|t| t.starts_with("Speaker 2:")).count(), 1, "{texts:?}");
}

#[test]
fn dashes_start_each_speakers_line_when_two_share_a_caption() {
    let (mut s, _) = two_speakers();
    s.execute("captions.setSpeakerOptions", json!({"breakOnChange": false, "dashes": true})).unwrap();
    assert_eq!(caption_texts(&s), ["- Hello there friend. - Hi how are you."]);
    let lines = s.active_comp().unwrap().layers.iter().find(|l| l.caption.is_some()).map(effectcraft_captions::sync::layer_text).unwrap();
    assert_eq!(lines.lines().count(), 2, "a line each: {lines:?}");
    // With the break on, no caption holds two speakers: no dashes.
    s.execute("captions.setSpeakerOptions", json!({"breakOnChange": true})).unwrap();
    assert_eq!(caption_texts(&s), ["Hello there friend.", "Hi how are you."]);
    // Names and dashes together.
    s.execute("captions.setSpeakerOptions", json!({"breakOnChange": false, "label": "prefix"})).unwrap();
    assert_eq!(caption_texts(&s), ["- Speaker 1: Hello there friend. - Speaker 2: Hi how are you."]);
}

#[test]
fn reassigning_a_paragraph_moves_its_words() {
    let (mut s, item) = two_speakers();
    let r = s.execute("captions.setSpeaker", json!({"words": {"item": item, "from": 1.9, "to": 3.1}, "speaker": 1})).unwrap();
    assert_eq!(r["words"], json!(4));
    assert_eq!(speakers_of(&s, item), vec![Some(1); 7]);
    // Same speaker on both sides: no break, one caption.
    assert_eq!(caption_texts(&s), ["Hello there friend. Hi how are you."]);
    // A new id is added to the track; null clears; a caption (layer) names its words.
    let layer = s.active_comp().unwrap().layers.iter().find(|l| l.caption.is_some()).unwrap().id.0;
    let r = s.execute("captions.setSpeaker", json!({"layers": [layer], "speaker": "new"})).unwrap();
    assert_eq!((r["speaker"].as_u64(), r["words"].as_u64()), (Some(3), Some(7)));
    assert_eq!(track(&s).speakers.iter().map(|x| x.id).collect::<Vec<_>>(), [1, 2, 3]);
    assert_eq!(track(&s).speaker_name(3), "Speaker 3");
    s.execute("captions.setSpeaker", json!({"words": {"source": {"footage": {"item": item, "track": 0}}, "from": 0.0, "to": 9.0}, "speaker": null})).unwrap();
    assert_eq!(speakers_of(&s, item), vec![None; 7]);
    // Words without a speaker never break a page.
    assert_eq!(caption_texts(&s), ["Hello there friend. Hi how are you."]);
    // Bad calls.
    assert!(s.execute("captions.setSpeaker", json!({"speaker": 1})).is_err());
    assert!(s.execute("captions.setSpeaker", json!({"words": {"item": item, "from": 50.0, "to": 60.0}, "speaker": 1})).is_err());
    assert!(s.execute("captions.setSpeaker", json!({"words": {"item": item, "from": 0.0, "to": 3.0}, "speaker": 0})).is_err());
    // The undo steps: three edits above.
    for _ in 0..3 {
        assert!(s.undo());
    }
    assert_eq!(speakers_of(&s, item)[..3], [Some(1); 3]);
    let _ = SourceKey::Mix;
}

// ---- the name and the dashes are words of their own: the words and the text stay one to one

/// What the animators and the Transcript tab rely on: a caption's words are the whitespace-separated
/// words of its text, one each (a name or a dash is a word that shares the time of the word it comes before).
fn words_match_text(s: &mut Session) {
    for (i, b) in blocks(s).iter().enumerate() {
        let text_words = b["text"].as_str().unwrap().split_whitespace().count();
        let words = b["words"].as_array().unwrap();
        assert_eq!(words.len(), text_words, "caption {i}: {:?} vs {:?}", words.iter().map(|w| w["text"].as_str().unwrap_or("")).collect::<Vec<_>>(), b["text"]);
    }
}

#[test]
fn a_name_or_a_dash_is_a_word_of_the_caption_so_words_and_text_line_up() {
    let (mut s, item) = two_speakers();
    s.execute("captions.setSpeakerOptions", json!({"label": "prefix"})).unwrap();
    words_match_text(&mut s);
    // A name of several words ("Ana Ruiz:" is two) and the dashes of two speakers in one caption.
    s.execute("captions.renameSpeaker", json!({"speaker": 1, "name": "Ana Ruiz"})).unwrap();
    s.execute("captions.setSpeakerOptions", json!({"breakOnChange": false, "dashes": true})).unwrap();
    words_match_text(&mut s);
    let b = blocks(&mut s);
    let texts: Vec<&str> = b[0]["words"].as_array().unwrap().iter().map(|w| w["text"].as_str().unwrap()).collect();
    assert_eq!(texts, ["-", "Ana", "Ruiz:", "Hello", "there", "friend.", "-", "Speaker", "2:", "Hi", "how", "are", "you."]);
    // The animators number words by their start: no two start together, in order, and the word
    // starts where it did (to a few picoseconds).
    let w = b[0]["words"].as_array().unwrap();
    let starts: Vec<f64> = w.iter().map(|x| x["start"].as_f64().unwrap()).collect();
    assert!(starts.windows(2).all(|p| p[0] < p[1]), "{starts:?}");
    assert!((starts[3] - 0.5).abs() < 1e-9, "{}", starts[3]);
    let _ = item;
}

/// Editing a captioned line that carries a name must not write the name into the transcript.
/// The name is left out of the typed words and the rest written back (the caption
/// stays attached; it used to keep the typed text as its own).
#[test]
fn editing_a_caption_with_a_name_never_writes_the_name_into_the_transcript() {
    let (mut s, item) = two_speakers();
    s.execute("captions.setSpeakerOptions", json!({"label": "prefix"})).unwrap();
    let transcript = |s: &mut Session| -> Vec<String> {
        s.execute("captions.transcript", json!({"item": item})).unwrap()["words"]
            .as_array()
            .unwrap()
            .iter()
            .map(|w| w["text"].as_str().unwrap().to_string())
            .collect()
    };
    let before = transcript(&mut s);
    let layer = s.active_comp().unwrap().layers.iter().filter(|l| l.caption.is_some()).min_by_key(|l| l.in_point).unwrap().id.0;
    s.execute("captions.editText", json!({"layer": layer, "text": "Speaker 1: Hello there my friend."})).unwrap();
    let mut want = before.clone();
    want.insert(2, "my".into());
    assert_eq!(transcript(&mut s), want, "the typed word, never the name");
    assert!(caption_texts(&s)[0].starts_with("Speaker 1: Hello there my friend"), "{:?}", caption_texts(&s));
}

#[test]
fn single_word_captions_show_no_names() {
    let (mut s, _) = two_speakers();
    s.execute("captions.setSpeakerOptions", json!({"label": "prefix"})).unwrap();
    s.execute("captions.resegment", json!({"mode": "single"})).unwrap();
    let texts = caption_texts(&s);
    assert!(!texts.is_empty() && texts.iter().all(|t| !t.contains("Speaker")), "{texts:?}");
}

// ---- the speaker ids are each caption track's own

/// Two comps over one clip: Find Speakers with a different `max` in each, and each comp's track
/// keeps its own speakers (they lived on the clip's words, so the second run renumbered the first).
#[test]
fn two_comps_over_one_clip_keep_their_own_speakers() {
    let three: &[Turn] = &[(ANA, 0.5, 7), (BO, 4.5, 7), (800.0, 8.5, 7)];
    let (mut s, items) = rig(&[("/m/a.mp4", 0.0, three)]);
    let first = s.active_comp_id().unwrap();
    let ears = Arc::new(Ears::default());
    let r = with_recogniser(Some(ears.clone()), || s.execute("captions.findSpeakers", json!({"wait": true})).unwrap());
    assert_eq!(r["speakers"].as_u64(), Some(3), "{r}");
    let per_turn = |s: &Session| -> Vec<Option<u32>> { speakers_of(s, items[0]).chunks(7).map(|c| c[0]).collect() };
    let mine = per_turn(&s);
    assert_eq!(mine, [Some(1), Some(2), Some(3)]);
    let blocks_before = blocks(&mut s);
    // A second comp over the same clip: two speakers at most.
    s.execute("comp.new", json!({"name": "Other", "width": 1920, "height": 1080, "duration": 60, "frameRate": 30})).unwrap();
    let second = s.active_comp_id().unwrap();
    assert_ne!(first, second);
    s.execute("layer.addItem", json!({"item": items[0]})).unwrap();
    s.execute("captions.addTrack", json!({"mode": "long"})).unwrap();
    // A new track has no speakers of its own yet.
    assert_eq!(per_turn(&s), [None, None, None]);
    let r = with_recogniser(Some(ears), || s.execute("captions.findSpeakers", json!({"wait": true, "max": 2})).unwrap());
    assert_eq!(r["speakers"].as_u64(), Some(2), "{r}");
    let theirs = per_turn(&s);
    assert!(theirs.iter().all(|x| matches!(x, Some(1 | 2))), "{theirs:?}");
    assert_eq!(track(&s).speakers.len(), 2);
    // The first comp reads back its three speakers, its captions unchanged.
    s.execute("comp.open", json!({"comp": first.0})).unwrap();
    assert_eq!(s.active_comp_id(), Some(first));
    assert_eq!(per_turn(&s), mine);
    assert_eq!(track(&s).speakers.len(), 3);
    assert_eq!(blocks(&mut s), blocks_before);
    // The clip's words carry no ids.
    let Some(ItemKind::Footage(f)) = s.project.item(ItemId(items[0])).map(|i| &i.kind) else { panic!("not footage") };
    assert!(f.transcripts[&0].words.iter().all(|w| w.speaker.is_none()));
    // captions.transcript tells a caption track's speakers when asked for one.
    let tid = track(&s).id;
    let tr = s.execute("captions.transcript", json!({"item": items[0], "captionTrack": tid})).unwrap();
    assert_eq!(tr["words"][7]["speaker"], json!(2));
    assert_eq!(s.execute("captions.transcript", json!({"item": items[0]})).unwrap()["words"][7]["speaker"], Value::Null);
}

/// A project saved in earlier versions (the ids on the transcript's words): it loads with its speakers,
/// names and captions intact, the ids moved onto the track that names them.
#[test]
fn an_old_project_with_word_speakers_loads_with_its_names() {
    let (mut s, item) = two_speakers();
    s.execute("captions.setSpeakerOptions", json!({"label": "prefix"})).unwrap();
    s.execute("captions.renameSpeaker", json!({"speaker": 1, "name": "Ana"})).unwrap();
    let texts = caption_texts(&s);
    assert_eq!(texts, ["Ana: Hello there friend.", "Speaker 2: Hi how are you."]);
    let want = speakers_of(&s, item);
    // The file as an earlier version wrote it: ids on the words, none on the track.
    let mut old = (*s.project).clone();
    let cid = s.active_comp_id().unwrap();
    let t = track(&s);
    let key = SourceKey::Footage { item: ItemId(item), track: 0 };
    if let Some(ItemKind::Footage(f)) = old.item_mut(ItemId(item)).map(|i| &mut i.kind) {
        let tr = Arc::make_mut(f.transcripts.get_mut(&0).unwrap());
        tr.words.iter_mut().for_each(|w| w.speaker = t.speaker_at(key, w.start, w.end));
    }
    old.comp_mut(cid).unwrap().captions.as_mut().unwrap().tracks[0].speaker_ids.clear();
    let json = old.to_json();
    assert!(!json.contains("speakerIds") && json.contains("\"speaker\""), "an old file");
    s.project = Arc::new(effectcraft_project::Project::from_json(&json).unwrap());
    assert_eq!(speakers_of(&s, item), want);
    assert_eq!(track(&s).speaker_name(1), "Ana");
    let Some(ItemKind::Footage(f)) = s.project.item(ItemId(item)).map(|i| &i.kind) else { panic!("not footage") };
    assert!(f.transcripts[&0].words.iter().all(|w| w.speaker.is_none()), "moved off the words");
    // Saved again, the ids stay with the track.
    let again = effectcraft_project::Project::from_json(&s.project.to_json()).unwrap();
    s.project = Arc::new(again);
    assert_eq!(speakers_of(&s, item), want);
    s.execute("captions.resegment", json!({"mode": "long"})).unwrap();
    assert_eq!(caption_texts(&s), texts);
}

/// A stretch recognised again: the words that come back keep the track's speakers (over half of
/// a new word on an old word's time), as `Transcript::merge` kept them on the words before.
#[test]
fn words_recognised_again_keep_their_speakers() {
    let (mut s, item) = two_speakers();
    let w = |t: &str, a: f64| json!({"text": t, "start": a, "end": a + 0.35});
    // "there" comes back a little later, "friend." as "friends."; Bo's sentence is untouched.
    let again = vec![w("Hello", 0.5), w("there", 0.95), w("friends.", 1.32)];
    s.execute("captions.setTranscript", json!({"item": item, "words": again, "covered": [[0.4, 1.75]], "merge": true})).unwrap();
    assert_eq!(speakers_of(&s, item), [vec![Some(1); 3], vec![Some(2); 4]].concat());
    assert_eq!(caption_texts(&s), ["Hello there friends.", "Hi how are you."]);
}

/// A translating track's words are the translation's, not the footage
/// transcript's: Find Speakers and Set Speaker refuse it ("on its source track"), change nothing,
/// and the source track still works.
#[test]
fn find_speakers_and_set_speaker_refuse_a_translating_track() {
    let (mut s, items) = rig(&[("/m/a.mp4", 0.0, DIALOGUE)]);
    let cid = s.active_comp_id().unwrap();
    let src = track(&s);
    let sources = vec![SourceKey::Footage { item: ItemId(items[0]), track: 0 }];
    let tr = effectcraft_captions::translate::translation_track(&src, src.id + 1, sources);
    let tid = tr.id;
    s.edit("translation", None, |p, _| {
        if let Some(c) = p.comp_mut(cid).and_then(|c| c.captions.as_mut()) {
            c.tracks.push(tr);
        }
        Ok(())
    })
    .unwrap();
    let translating = |s: &Session| s.active_comp().unwrap().captions.as_ref().unwrap().track(tid).cloned().unwrap();
    let before = (translating(&s), speakers_of(&s, items[0]), track(&s), s.revision);
    let ears = Arc::new(Ears::default());
    let e = with_recogniser(Some(ears.clone()), || s.execute("captions.findSpeakers", json!({"track": tid, "wait": true}))).unwrap_err();
    assert!(e.to_string().contains("this track is a translation") && e.to_string().contains("source track"), "{e}");
    assert!(ears.calls.lock().unwrap().is_empty(), "nothing was embedded");
    let word = json!({"item": items[0], "from": 0.0, "to": 1.0});
    let e = s.execute("captions.setSpeaker", json!({"track": tid, "speaker": "new", "words": word})).unwrap_err();
    assert!(e.to_string().contains("this track is a translation"), "{e}");
    assert_eq!((translating(&s), speakers_of(&s, items[0]), track(&s), s.revision), before, "tracks, transcript and history untouched");
    // The source track still starts the job: without the ML worker the error is the worker one.
    let e = with_recogniser(None, || s.execute("captions.findSpeakers", json!({"track": src.id, "wait": true}))).unwrap_err();
    assert!(e.to_string().contains("isn't available"), "{e}");
    // ... and Set Speaker still labels its words.
    s.execute("captions.setSpeaker", json!({"track": src.id, "speaker": "new", "words": word})).unwrap();
    assert_eq!(translating(&s).speaker_ids.len(), 0);
    assert!(track(&s).speaker_ids.len() == 1);
}

/// Set Speaker on captions (`layers`): a caption ending in a joined number ("five
/// dollars." shown as "$5.") gives every word of it the speaker, the joined item's last word too
/// (the caption's last token's first word was the end of the span), over several captions at once.
#[test]
fn set_speaker_on_captions_reaches_the_last_word_of_a_joined_number() {
    let (mut s, items) = rig(&[("/m/a.mp4", 0.0, &[])]);
    let item = items[0];
    let w = |t: &str, a: f64| json!({"text": t, "start": a, "end": a + 0.35});
    let words = vec![
        w("We", 0.5),
        w("paid", 0.9),
        w("five", 1.3),
        w("dollars.", 1.7),
        w("We", 6.0),
        w("met", 6.4),
        w("at", 6.8),
        w("three", 7.2),
        w("thirty", 7.6),
        w("pm.", 8.0),
    ];
    s.execute("captions.setTranscript", json!({"item": item, "words": words, "covered": [[0, 40]]})).unwrap();
    s.execute("captions.setFormat", json!({"numbers": "digits"})).unwrap();
    assert_eq!(caption_texts(&s), ["We paid $5.", "We met at 3:30 PM."]);
    let layers: Vec<u64> = s.active_comp().unwrap().layers.iter().filter(|l| l.caption.is_some()).map(|l| l.id.0).collect();
    let r = s.execute("captions.setSpeaker", json!({"layers": layers, "speaker": "new"})).unwrap();
    assert_eq!(r["words"], json!(10), "{r}");
    assert_eq!(speakers_of(&s, item), vec![Some(1); 10]);
}

/// File ▸ Import ▸ Hollistic Project shifts the imported project's ids:
/// a caption track's speaker ids follow its footage item (they named the old id, so the imported
/// comp lost its speakers).
#[test]
fn an_imported_project_keeps_its_tracks_speakers() {
    let (mut s, item) = two_speakers();
    let want = speakers_of(&s, item);
    assert_eq!(want, [vec![Some(1); 3], vec![Some(2); 4]].concat());
    let path = std::env::temp_dir().join(format!("ec-2200-import-{}.ecproj", std::process::id()));
    std::fs::write(&path, s.project.to_json()).unwrap();
    let r = s.execute("file.importProject", json!({"path": path.to_string_lossy()}));
    let _ = std::fs::remove_file(&path);
    let r = r.unwrap();
    let comp = r["primaryComp"].as_u64().unwrap();
    let copy = r["items"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(Value::as_u64)
        .find(|i| matches!(s.project.item(ItemId(*i)).map(|x| &x.kind), Some(ItemKind::Footage(_))))
        .unwrap();
    assert_ne!(copy, item);
    s.execute("comp.open", json!({"comp": comp})).unwrap();
    assert_eq!(speakers_of(&s, copy), want);
}

/// The same for the rest of a track's item references: an emphasis mark's source, a
/// translation's source and the nested caption comps (layer ids) of the imported comp.
#[test]
fn an_imported_project_keeps_its_emphasis_translations_and_nested_comps() {
    use effectcraft_project::captions::Transcript;
    let (mut s, item) = two_speakers();
    s.execute("captions.emphasis", json!({"words": {"item": item, "from": 0.5, "to": 0.5}})).unwrap();
    let cid = s.active_comp_id().unwrap();
    let layer = s.active_comp().unwrap().layers[0].id;
    s.edit("Translate and nest", None, |p, _| {
        let caps = p.comp_mut(cid).and_then(|c| c.captions.as_mut()).unwrap();
        caps.translations.push((SourceKey::Footage { item: ItemId(item), track: 0 }, Arc::new(Transcript { language: "en".into(), ..Default::default() })));
        caps.nested.push(layer);
        Ok(())
    })
    .unwrap();
    let path = std::env::temp_dir().join(format!("ec-3270-import-{}.ecproj", std::process::id()));
    std::fs::write(&path, s.project.to_json()).unwrap();
    let r = s.execute("file.importProject", json!({"path": path.to_string_lossy()}));
    let _ = std::fs::remove_file(&path);
    let r = r.unwrap();
    let comp = ItemId(r["primaryComp"].as_u64().unwrap());
    let copy = r["items"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(Value::as_u64)
        .find(|i| matches!(s.project.item(ItemId(*i)).map(|x| &x.kind), Some(ItemKind::Footage(_))))
        .unwrap();
    assert_ne!(copy, item);
    let imported = s.project.comp(comp).unwrap();
    let caps = imported.captions.as_ref().unwrap();
    let there = SourceKey::Footage { item: ItemId(copy), track: 0 };
    assert!(caps.tracks[0].emphasis.len() == 1 && caps.tracks[0].emphasis[0].source == there, "{:?}", caps.tracks[0].emphasis);
    assert!(caps.translations.len() == 1 && caps.translations[0].0 == there);
    assert!(caps.translation(there).is_some());
    assert_eq!(caps.nested.len(), 1);
    assert!(imported.layer(caps.nested[0]).is_some_and(|l| l.id != layer), "the nested layer id follows the imported comp's layers");
    // The first comp keeps its own.
    let own = s.project.comp(cid).unwrap().captions.as_ref().unwrap();
    assert_eq!(own.nested, vec![layer]);
}

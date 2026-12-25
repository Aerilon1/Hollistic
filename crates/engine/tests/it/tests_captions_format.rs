//! Caption formatting (numbers, swearing, punctuation, sentence case), automatic
//! emphasis, ASS export and caption file import: the stored words never change, and old projects
//! render as before.

use std::sync::Arc;

use effectcraft_project::{Footage, FootageKind, ItemId, Layer};
use effectcraft_render::{FootageSource, Image};
use effectcraft_time::{FrameRate, Tick};
use serde_json::{Value, json};

use effectcraft_engine::Session;

struct Silent;
impl FootageSource for Silent {
    fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<Image>> {
        None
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

/// Words spaced 0.3 s apart in sentences starting every 5 s (a 2 s pause is a hard break, so each
/// sentence is its own caption): `sentences` are split on spaces.
fn timed(sentences: &[&str], by_len: bool) -> Vec<(String, f64, f64)> {
    let mut out = vec![];
    for (k, s) in sentences.iter().enumerate() {
        // `by_len`: a word lasts as long as speech takes (longer words longer), back to back.
        let mut cursor = k as f64 * 5.0 + 0.2;
        for (i, w) in s.split_whitespace().enumerate() {
            let (a, b) = if by_len {
                let a = cursor;
                cursor += 0.05 * w.chars().count() as f64 + 0.1;
                let b = cursor;
                cursor += 0.05;
                (a, b)
            } else {
                let a = k as f64 * 5.0 + 0.2 + i as f64 * 0.3;
                (a, a + 0.25)
            };
            out.push((w.to_string(), a, b));
        }
    }
    out
}

pub(crate) struct Fx {
    pub s: Session,
    pub item: u64,
}

pub(crate) fn session(sentences: &[&str]) -> Fx {
    session_with(sentences, false)
}

pub(crate) fn session_with(sentences: &[&str], by_len: bool) -> Fx {
    let mut s = Session { footage: Arc::new(Silent), importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Master", "width": 1920, "height": 1080, "frameRate": 30, "duration": 60})).unwrap();
    let item = s.execute("file.import", json!({"paths": ["/m/talk.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    let words: Vec<Value> = timed(sentences, by_len).iter().map(|(w, a, b)| json!({"text": w, "start": a, "end": b})).collect();
    s.execute("captions.setTranscript", json!({"item": item, "words": words, "covered": [[0, 40]]})).unwrap();
    s.execute("clip.add", json!({"item": item, "lane": 0, "time": 0})).unwrap();
    s.execute("captions.addTrack", json!({"mode": "long"})).unwrap();
    Fx { s, item }
}

pub(crate) fn captions(s: &Session) -> Vec<Layer> {
    let mut v: Vec<Layer> = s.active_comp().unwrap().layers.iter().filter(|l| l.caption.is_some()).cloned().collect();
    v.sort_by_key(|l| l.in_point);
    v
}

pub(crate) fn texts(s: &Session) -> Vec<String> {
    captions(s).iter().map(|l| effectcraft_captions::sync::layer_text(l).split_whitespace().collect::<Vec<_>>().join(" ")).collect()
}

/// The transcript's words as stored.
fn stored(f: &mut Fx) -> Vec<String> {
    let r = f.s.execute("captions.transcript", json!({"item": f.item})).unwrap();
    r["words"].as_array().unwrap().iter().map(|w| w["text"].as_str().unwrap().to_string()).collect()
}

fn track(s: &Session) -> effectcraft_project::captions::CaptionTrack {
    s.active_comp().unwrap().captions.as_ref().unwrap().tracks[0].clone()
}

const SENTENCES: &[&str] =
    &["Twenty five percent said yes.", "What the fuck, this is bullshit!", "It costs five dollars at three thirty pm.", "I have five apples and twelve pears."];

#[test]
fn digits_show_spoken_numbers_and_switching_back_restores_them() {
    let mut f = session(SENTENCES);
    let before = texts(&f.s);
    assert_eq!(before[0], "Twenty five percent said yes.", "{before:?}");
    let words = stored(&mut f);
    f.s.execute("captions.setFormat", json!({"numbers": "digits"})).unwrap();
    let t = texts(&f.s);
    assert_eq!(t[0], "25% said yes.", "{t:?}");
    assert_eq!(t[2], "It costs $5 at 3:30 PM.", "{t:?}");
    assert_eq!(t[3], "I have five apples and 12 pears.", "{t:?}");
    assert_eq!(stored(&mut f), words, "the stored words never change");
    f.s.execute("captions.setFormat", json!({"numbers": "asSpoken"})).unwrap();
    assert_eq!(texts(&f.s), before, "switching back restores the words");
    assert_eq!(stored(&mut f), words);
    // One undo step per change.
    f.s.execute("captions.setFormat", json!({"numbers": "digits"})).unwrap();
    f.s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(texts(&f.s), before);
}

#[test]
fn a_joined_number_keeps_the_times_of_its_words() {
    let mut f = session(SENTENCES);
    f.s.execute("captions.setFormat", json!({"numbers": "digits"})).unwrap();
    // Its caption runs from the first word of "twenty five percent" to the end of the sentence.
    let c = &captions(&f.s)[0];
    assert!((c.in_point.seconds() - 0.2).abs() < 0.05, "{:?}", c.in_point);
    assert!(c.out_point.seconds() > 1.4, "{:?}", c.out_point);
}

/// Editing a caption that shows a joined number writes the typed words back over
/// the number's words (the caption keeps following the transcript, it doesn't detach).
#[test]
fn editing_a_joined_number_writes_it_back() {
    let mut f = session(SENTENCES);
    let words = stored(&mut f);
    f.s.execute("captions.setFormat", json!({"numbers": "digits"})).unwrap();
    let c = captions(&f.s);
    let r = f.s.execute("captions.editText", json!({"layer": c[0].id.0, "text": "30% said yes."})).unwrap();
    assert_eq!(r["detached"], false, "{r}");
    let now = stored(&mut f);
    assert_eq!(now[..3], ["30%", "said", "yes."], "{now:?}");
    assert_eq!(now.len(), words.len() - 2, "twenty five percent became one word: {now:?}");
    assert_eq!(texts(&f.s)[0], "30% said yes.");
    let c = captions(&f.s);
    assert!(c[0].caption.as_ref().is_some_and(|m| !m.overrides.contains(&effectcraft_project::captions::Field::Text)), "still follows the transcript");
    // A joined token ("three thirty" shown as "4:30"), after another edited one.
    let r = f.s.execute("captions.editText", json!({"layer": c[2].id.0, "text": "It costs $6 at 4:30 PM."})).unwrap();
    assert_eq!(r["detached"], false, "{r}");
    let now = stored(&mut f);
    let i = now.iter().position(|w| w == "It").unwrap();
    // "3:30" and "PM." are two tokens: the untouched "pm." stays as stored.
    assert_eq!(now[i..i + 6], ["It", "costs", "$6", "at", "4:30", "pm."], "{now:?}");
    assert_eq!(texts(&f.s)[2], "It costs $6 at 4:30 PM.");
    // Each edit is one undo step.
    f.s.execute("edit.undo", json!({})).unwrap();
    f.s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(stored(&mut f), words);
}

#[test]
fn mask_and_bleep_hide_swearing_and_bleep_marks_it() {
    let mut f = session(SENTENCES);
    let words = stored(&mut f);
    f.s.execute("captions.setFormat", json!({"profanity": "mask"})).unwrap();
    let t = texts(&f.s);
    assert_eq!(t[1], "What the f***, this is b*******!", "{t:?}");
    assert!(captions(&f.s).iter().all(|l| l.markers.is_empty()), "Mask adds no marker");
    f.s.execute("captions.setFormat", json!({"profanity": "bleep"})).unwrap();
    let c = captions(&f.s);
    assert_eq!(texts(&f.s)[1], "What the f***, this is b*******!");
    let bleeps: Vec<_> = c[1].markers.iter().filter(|m| m.comment == "bleep").collect();
    assert_eq!(bleeps.len(), 2, "one marker per masked word");
    // At the words: "fuck," is the third word of the second sentence (5.0 + 0.2 + 0.6 s).
    let at = (c[1].start_time + bleeps[0].time).seconds();
    assert!((at - 5.8).abs() < 0.1, "{at}");
    assert_eq!(c.iter().map(|l| l.markers.len()).sum::<usize>(), 2);
    // Show takes ours away.
    f.s.execute("captions.setFormat", json!({"profanity": "show"})).unwrap();
    assert!(captions(&f.s).iter().all(|l| l.markers.is_empty()));
    assert_eq!(texts(&f.s)[1], "What the fuck, this is bullshit!");
    assert_eq!(stored(&mut f), words);
}

#[test]
fn punctuation_off_and_end_of_sentence() {
    let mut f = session(SENTENCES);
    f.s.execute("captions.setFormat", json!({"punctuation": "endOfSentence"})).unwrap();
    assert_eq!(texts(&f.s)[1], "What the fuck this is bullshit!");
    f.s.execute("captions.setFormat", json!({"punctuation": "off"})).unwrap();
    assert_eq!(texts(&f.s)[1], "What the fuck this is bullshit");
    f.s.execute("captions.setFormat", json!({"punctuation": "on"})).unwrap();
    assert_eq!(texts(&f.s)[1], "What the fuck, this is bullshit!");
    let info = f.s.execute("captions.info", json!({})).unwrap();
    assert_eq!(info["tracks"][0]["format"], json!({"numbers": "asSpoken", "profanity": "show", "punctuation": "on"}));
    assert!(f.s.execute("captions.setFormat", json!({})).is_err());
    assert!(f.s.execute("captions.setFormat", json!({"numbers": "roman"})).is_err());
}

#[test]
fn a_saved_track_keeps_its_format_and_an_old_one_has_the_default() {
    let mut f = session(SENTENCES);
    f.s.execute("captions.setFormat", json!({"numbers": "digits", "profanity": "bleep", "punctuation": "endOfSentence"})).unwrap();
    let t = track(&f.s);
    let v = serde_json::to_value(&t).unwrap();
    assert_eq!(v["format"], json!({"numbers": "digits", "profanity": "bleep", "punctuation": "endOfSentence"}));
    let back: effectcraft_project::captions::CaptionTrack = serde_json::from_value(v).unwrap();
    assert_eq!(back.format, t.format);
    // An old file has no `format`: the default, and nothing is written for it.
    let mut old = serde_json::to_value(track(&session(SENTENCES).s)).unwrap();
    assert!(old.get("format").is_none() && old.get("emphasis").is_none(), "{old}");
    old.as_object_mut().unwrap().remove("format");
    let loaded: effectcraft_project::captions::CaptionTrack = serde_json::from_value(old).unwrap();
    assert!(loaded.format.is_default() && loaded.emphasis.is_empty());
}

#[test]
fn sentence_case_capitalises_the_display_only() {
    let mut f = session(&["hello there. this is lower case? yes", "and so on"]);
    let words = stored(&mut f);
    f.s.execute("captions.editTheme", json!({"target": "track", "patch": {"text": {"case": "sentence"}}})).unwrap();
    let t = texts(&f.s);
    assert_eq!(t, ["Hello there.", "This is lower case?", "Yes", "And so on"], "{t:?}");
    assert_eq!(stored(&mut f), words, "the stored words keep their case");
    // Old projects (As spoken) are untouched.
    f.s.execute("captions.editTheme", json!({"target": "track", "patch": {"text": {"case": "asSpoken"}}})).unwrap();
    assert_eq!(texts(&f.s), ["hello there.", "this is lower case?", "yes", "and so on"]);
}

/// Replace still finds "HELLO" on an upper-case theme and writes the replacement in the source's case.
#[test]
fn replace_finds_shown_text_and_writes_the_sources_case() {
    for case in ["upper", "sentence"] {
        let mut f = session(&["Hello there friend."]);
        f.s.execute("captions.editTheme", json!({"target": "track", "patch": {"text": {"case": case}}})).unwrap();
        let shown = texts(&f.s)[0].clone();
        if case == "upper" {
            assert_eq!(shown, "HELLO THERE FRIEND.");
        }
        let r = f.s.execute("captions.replace", json!({"find": "hello", "replace": "hi"})).unwrap();
        assert_eq!(r["replaced"], 1, "{case}: {r}");
        assert_eq!(stored(&mut f)[0], "Hi", "{case}");
        // The case is still the display's.
        if case == "upper" {
            assert_eq!(texts(&f.s)[0], "HI THERE FRIEND.");
        }
    }
}

// ---------------------------------------------------------------- ASS and VTT

fn temp(name: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("ec-1820-{}-{name}", std::process::id()));
    let _ = std::fs::remove_file(&d);
    d
}

/// "h:mm:ss.cc" as centiseconds.
fn cs(s: &str) -> i64 {
    let (h, rest) = s.split_once(':').unwrap();
    let (m, rest) = rest.split_once(':').unwrap();
    let (sec, c) = rest.split_once('.').unwrap();
    ((h.parse::<i64>().unwrap() * 60 + m.parse::<i64>().unwrap()) * 60 + sec.parse::<i64>().unwrap()) * 100 + c.parse::<i64>().unwrap()
}

#[test]
fn ass_export_has_the_look_the_times_and_karaoke_durations() {
    let mut f = session(&["Hello there my friend.", "Second caption here."]);
    f.s.execute("captions.setStyle", json!({"highlight": "colour"})).unwrap();
    let path = temp("a.ass");
    let r = f.s.execute("captions.export", json!({"path": path.to_str().unwrap()})).unwrap();
    assert_eq!((r["format"].as_str(), r["captions"].as_u64()), (Some("ass"), Some(2)), "{r}");
    let file = std::fs::read_to_string(&path).unwrap();
    let _ = std::fs::remove_file(&path);
    assert!(file.starts_with("[Script Info]"), "{file}");
    assert!(file.contains("PlayResX: 1920") && file.contains("PlayResY: 1080"), "{file}");
    // The style: font, the sung (active) colour first and the fill second, outline black, &HAABBGGRR.
    let style = file.lines().find(|l| l.starts_with("Style: ")).unwrap();
    let cols: Vec<&str> = style.trim_start_matches("Style: ").split(',').collect();
    assert_eq!(cols[1], "Inter", "{style}");
    assert_eq!((cols[3], cols[4], cols[5]), ("&H003DD9FF", "&H00FFFFFF", "&H00000000"), "{style}");
    assert_eq!(cols[18], "2", "bottom centre: {style}");
    // Two Dialogue lines with the captions' times and \k durations that add up to them.
    let lines: Vec<&str> = file.lines().filter(|l| l.starts_with("Dialogue: ")).collect();
    assert_eq!(lines.len(), 2, "{file}");
    for (line, (a, b)) in lines.iter().zip([(0.2, 1.4), (5.2, 6.1)]) {
        let parts: Vec<&str> = line.splitn(10, ',').collect();
        let (start, end) = (cs(parts[1]), cs(parts[2]));
        assert!((start as f64 / 100.0 - a).abs() < 0.1 && end > start && (end as f64 / 100.0) > b - 0.2, "{line}");
        let total: i64 = parts[9].split("{\\k").skip(1).map(|p| p.split('}').next().unwrap().parse::<i64>().unwrap()).sum();
        assert_eq!(total, end - start, "{line}");
        assert!(parts[9].contains("{\\k"), "{line}");
    }
    assert!(lines[0].contains("}Hello") && lines[0].contains("}friend."), "{}", lines[0]);
}

#[test]
fn a_caption_file_with_inline_word_times_round_trips() {
    let mut f = session(&["Hello there my friend.", "Second caption here today."]);
    let path = temp("a.vtt");
    f.s.execute("captions.export", json!({"path": path.to_str().unwrap(), "wordTimes": true})).unwrap();
    let first = std::fs::read_to_string(&path).unwrap();
    assert!(first.contains("Hello <00:00:00.500>there"), "{first}");
    // Imported into a project with no captions: the same file comes out.
    let mut g = Session::default();
    g.execute("project.setup", json!({"name": "Master", "width": 1920, "height": 1080, "frameRate": 30, "duration": 60})).unwrap();
    let r = g.execute("captions.import", json!({"path": path.to_str().unwrap()})).unwrap();
    assert_eq!(r["cues"], 2);
    let out = temp("b.vtt");
    g.execute("captions.export", json!({"path": out.to_str().unwrap(), "wordTimes": true})).unwrap();
    let second = std::fs::read_to_string(&out).unwrap();
    let _ = (std::fs::remove_file(&path), std::fs::remove_file(&out));
    let (a, b) = (effectcraft_captions::export::parse(&first), effectcraft_captions::export::parse(&second));
    assert_eq!(a.len(), b.len(), "{first}\n{second}");
    for (x, y) in a.iter().zip(&b) {
        assert_eq!(x.text, y.text);
        assert!((x.start.seconds() - y.start.seconds()).abs() <= 0.0011 && (x.end.seconds() - y.end.seconds()).abs() <= 0.0011, "{x:?} {y:?}");
        assert_eq!(x.times.len(), y.times.len());
        assert!(!x.times.is_empty());
        assert!(x.times.iter().zip(&y.times).all(|(p, q)| (p.seconds() - q.seconds()).abs() <= 0.0011), "{x:?} {y:?}");
    }
    // Without timestamps the words are spread evenly, as before.
    let plain = effectcraft_captions::export::parse("WEBVTT\n\n00:00:01.000 --> 00:00:03.000\nHello there\n");
    assert_eq!(plain.len(), 1);
    assert!(plain[0].times.is_empty());
}

// ---------------------------------------------------------------- import and align

/// A tone on every footage item (the aligner reads the WAV it is given).
struct Tone;
impl FootageSource for Tone {
    fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<Image>> {
        None
    }
    fn audio_track(&self, _: ItemId, _: &Footage, _: u32, t: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        Some((0..frames).flat_map(|i| [0.1 * ((t.seconds() + i as f64 / rate as f64) as f32 * 600.0).sin(); 2]).collect())
    }
}

struct Short;
impl effectcraft_engine::Importer for Short {
    fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
        Ok(Footage {
            path: path.to_string(),
            kind: FootageKind::Video,
            width: 64,
            height: 36,
            frame_rate: FrameRate::FPS_30,
            duration: Tick::from_seconds_f64(6.0),
            has_video: true,
            has_audio: true,
            loop_count: 1,
            ..Default::default()
        })
    }
}

/// An aligner that places word `i` at 0.5 + 0.4 i seconds into the audio it is given, 0.3 s long
/// (never the even spread), and fails on a cue whose text has "unalignable".
struct Scripted;
impl effectcraft_captions::speech::Recognizer for Scripted {
    fn check(&self) -> Result<(), String> {
        Ok(())
    }
    fn recognise(&self, _: &effectcraft_captions::speech::Request, _: &dyn Fn(f64, &str) -> bool) -> Result<effectcraft_captions::speech::Recognised, String> {
        Err("not used".into())
    }
    fn align(&self, wav: &std::path::Path, words: &[String], _: &str) -> Result<Vec<Option<(f64, f64, f32)>>, String> {
        let secs = (std::fs::metadata(wav).map_err(|e| e.to_string())?.len().saturating_sub(44)) as f64 / 2.0 / 16_000.0;
        assert!(secs > 2.9 && secs < 3.1, "the audio under a 3 s cue: {secs}");
        if words.iter().any(|w| w == "unalignable") {
            return Err("no match".into());
        }
        Ok(words.iter().enumerate().map(|(i, _)| Some((0.5 + 0.4 * i as f64, 0.8 + 0.4 * i as f64, 0.9))).collect())
    }
}

fn two_clips() -> (Session, [u64; 2], [effectcraft_project::LayerId; 2]) {
    let mut s = Session { footage: Arc::new(Tone), importer: Some(Arc::new(Short)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Master", "width": 1920, "height": 1080, "frameRate": 30, "duration": 30})).unwrap();
    let a = s.execute("file.import", json!({"paths": ["/m/a.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    let b = s.execute("file.import", json!({"paths": ["/m/b.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    let ca = s.execute("clip.add", json!({"item": a, "lane": 0, "time": 0})).unwrap()["layer"].as_u64().unwrap();
    let cb = s.execute("clip.add", json!({"item": b, "lane": 0, "time": 6})).unwrap()["layer"].as_u64().unwrap();
    (s, [a, b], [effectcraft_project::LayerId(ca), effectcraft_project::LayerId(cb)])
}

fn starts(s: &mut Session, item: u64) -> Vec<f64> {
    let r = s.execute("captions.transcript", json!({"item": item})).unwrap();
    r["words"].as_array().unwrap().iter().map(|w| w["start"].as_f64().unwrap()).collect()
}

const SRT: &str = "1\n00:00:00,500 --> 00:00:03,500\nHello from clip one\n\n2\n00:00:04,500 --> 00:00:07,500\nStraddles both clips\n\n3\n00:00:08,000 --> 00:00:11,000\nGreetings from clip two\n";

#[test]
fn an_aligned_import_lands_on_the_footage_transcripts_and_follows_cuts() {
    let (mut s, [a, b], [clip_a, _]) = two_clips();
    let path = temp("align.srt");
    std::fs::write(&path, SRT).unwrap();
    let r = crate::tests_captions::with_recogniser(Some(Arc::new(Scripted)), || {
        s.execute("captions.import", json!({"path": path.to_str().unwrap(), "align": true, "wait": true})).unwrap()
    });
    let _ = std::fs::remove_file(&path);
    assert_eq!((r["cues"].as_u64(), r["aligned"].as_u64()), (Some(3), Some(2)), "{r}");
    assert!(r["failed"].as_array().unwrap().is_empty(), "{r}");
    // Clip one's words are at the aligner's times from the cue's start in the footage (0.5 + 0.5 + 0.4 i);
    // clip two's cue starts 2 s into its footage (8.0 - 6.0).
    let near = |got: Vec<f64>, want: [f64; 4]| got.len() == 4 && got.iter().zip(want).all(|(x, y)| (x - y).abs() < 0.01);
    let (sa, sb) = (starts(&mut s, a), starts(&mut s, b));
    assert!(near(sa.clone(), [1.0, 1.4, 1.8, 2.2]), "{sa:?}");
    assert!(near(sb.clone(), [2.5, 2.9, 3.3, 3.7]), "{sb:?}");
    // The straddling cue stays on the comp mix, spread evenly.
    assert_eq!(texts(&s), ["Hello from clip one", "Straddles both clips", "Greetings from clip two"]);
    let c = captions(&s);
    assert!((c[0].in_point.seconds() - 1.0).abs() < 0.05, "aligned, not at the cue's start: {:?}", c[0].in_point);
    assert!((c[2].in_point.seconds() - 8.5).abs() < 0.05, "{:?}", c[2].in_point);
    // A ripple delete of the first clip: its captions go with it and the second clip's move up.
    s.execute("sequence.settings", json!({"ripple": "all"})).unwrap();
    s.execute("clip.delete", json!({"layers": [clip_a.0]})).unwrap();
    assert_eq!(texts(&s), ["Greetings from clip two", "Straddles both clips"]);
    let c = captions(&s);
    let moved = c.iter().find(|l| effectcraft_captions::sync::layer_text(l).contains("Greetings")).unwrap();
    assert!((moved.in_point.seconds() - 2.5).abs() < 0.05, "moved up by the deleted clip: {:?}", moved.in_point);
}

/// Aligning runs in the background (it took the ML worker seconds per cue on
/// the window's thread before): the command returns a job at once and the import lands when it
/// finishes, as one undo step with a toast.
#[test]
fn an_aligned_import_runs_as_a_background_job() {
    let (mut s, [a, _], _) = two_clips();
    let path = temp("job.srt");
    std::fs::write(&path, SRT).unwrap();
    let (r, before, done) = crate::tests_captions::with_recogniser(Some(Arc::new(Scripted)), || {
        let undo = s.history.undo.len();
        let r = s.execute("captions.import", json!({"path": path.to_str().unwrap(), "align": true})).unwrap();
        let before = (s.history.undo.len() - undo, starts(&mut s, a).len());
        s.wait_jobs();
        (r, before, s.history.undo.len() - undo)
    });
    let _ = std::fs::remove_file(&path);
    assert_eq!(r["started"], true, "a job: {r}");
    assert_eq!(before, (0, 0), "nothing changes before the job finishes");
    assert_eq!(done, 1, "one undo step");
    assert_eq!(starts(&mut s, a).len(), 4, "the aligned words landed");
    assert_eq!(texts(&s), ["Hello from clip one", "Straddles both clips", "Greetings from clip two"]);
}

#[test]
fn a_cue_that_fails_to_align_keeps_the_even_spread_and_is_listed() {
    let (mut s, [a, _], _) = two_clips();
    let path = temp("fail.srt");
    std::fs::write(&path, "1\n00:00:00,500 --> 00:00:03,500\nHello from clip one\n\n2\n00:00:02,000 --> 00:00:05,000\nan unalignable cue\n").unwrap();
    let r = crate::tests_captions::with_recogniser(Some(Arc::new(Scripted)), || {
        s.execute("captions.import", json!({"path": path.to_str().unwrap(), "align": true, "wait": true})).unwrap()
    });
    let _ = std::fs::remove_file(&path);
    assert_eq!(r["aligned"], 1, "{r}");
    let failed = r["failed"].as_array().unwrap();
    assert_eq!(failed.len(), 1, "{r}");
    assert_eq!((failed[0]["cue"].as_u64(), failed[0]["error"].as_str()), (Some(2), Some("no match")));
    assert_eq!(starts(&mut s, a).len(), 4, "only the aligned cue is in the footage");
    assert!(texts(&s).iter().any(|t| t == "an unalignable cue"), "{:?}", texts(&s));
    // Without `align` nothing touches the footage (the old import).
    let (mut s, [a, _], _) = two_clips();
    std::fs::write(&path, SRT).unwrap();
    let r = s.execute("captions.import", json!({"path": path.to_str().unwrap()})).unwrap();
    let _ = std::fs::remove_file(&path);
    assert_eq!(r["aligned"], 0);
    assert!(starts(&mut s, a).is_empty());
}

// ---------------------------------------------------------------- emphasis

fn animator_names(l: &Layer) -> Vec<String> {
    l.props.group("text/animators").map(|g| g.children.iter().map(|c| c.name().to_string()).collect()).unwrap_or_default()
}

fn word_flags(s: &mut Session) -> Vec<(String, bool)> {
    let info = s.execute("captions.info", json!({})).unwrap();
    info["tracks"][0]["blocks"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|b| b["words"].as_array().unwrap().iter().map(|w| (w["text"].as_str().unwrap().to_string(), w["emphasis"].as_bool().unwrap())))
        .collect()
}

const EMPHASIS_SENTENCES: &[&str] = &["She flew to Paris yesterday morning.", "Then we sold 500 units last quarter."];

#[test]
fn automatic_emphasis_picks_words_and_the_theme_draws_them() {
    let mut f = session_with(EMPHASIS_SENTENCES, true);
    assert!(word_flags(&mut f.s).iter().all(|w| !w.1), "off by default: no word is emphasised");
    assert!(captions(&f.s).iter().all(|l| !animator_names(l).iter().any(|n| n == "Caption Emphasis")));
    f.s.execute("captions.emphasis", json!({"auto": true})).unwrap();
    let on: Vec<String> = word_flags(&mut f.s).into_iter().filter(|w| w.1).map(|w| w.0).collect();
    assert_eq!(on, ["Paris", "500"]);
    // The default theme's look is plain, so nothing is drawn; a colour and scale draw them.
    assert!(captions(&f.s).iter().all(|l| !animator_names(l).iter().any(|n| n == "Caption Emphasis")));
    f.s.execute("captions.editTheme", json!({"target": "track", "patch": {"emphasis": {"colour": [1.0, 0.8, 0.0, 1.0], "scale": 120.0}}})).unwrap();
    let c = captions(&f.s);
    assert!(c.iter().all(|l| animator_names(l).iter().any(|n| n == "Caption Emphasis")), "{:?}", animator_names(&c[0]));
    // Off again: gone.
    f.s.execute("captions.emphasis", json!({"auto": false})).unwrap();
    assert!(captions(&f.s).iter().all(|l| !animator_names(l).iter().any(|n| n == "Caption Emphasis")));
}

#[test]
fn a_hand_mark_beats_the_pick_and_survives_resegmenting_and_saving() {
    let start_of = |f: &mut Fx, word: &str| -> f64 {
        let r = f.s.execute("captions.transcript", json!({"item": f.item})).unwrap();
        r["words"].as_array().unwrap().iter().find(|w| w["text"] == word).unwrap()["start"].as_f64().unwrap()
    };
    let mut f = session_with(EMPHASIS_SENTENCES, true);
    f.s.execute("captions.emphasis", json!({"auto": true})).unwrap();
    let (paris, flew) = (start_of(&mut f, "Paris"), start_of(&mut f, "flew"));
    f.s.execute("captions.emphasis", json!({"words": {"item": f.item, "from": paris, "to": paris}, "on": false})).unwrap();
    let on: Vec<String> = word_flags(&mut f.s).into_iter().filter(|w| w.1).map(|w| w.0).collect();
    assert_eq!(on, ["500"], "the pick was turned off by hand");
    // A word not picked is turned on by hand ("flew": 0.5 s).
    f.s.execute("captions.emphasis", json!({"words": {"item": f.item, "from": flew, "to": flew}})).unwrap();
    let on: Vec<String> = word_flags(&mut f.s).into_iter().filter(|w| w.1).map(|w| w.0).collect();
    assert_eq!(on, ["flew", "500"]);
    // Long -> Short pages the words again; the marks are on the words, not the pages.
    f.s.execute("captions.resegment", json!({"mode": "short"})).unwrap();
    let on: Vec<String> = word_flags(&mut f.s).into_iter().filter(|w| w.1).map(|w| w.0).collect();
    assert_eq!(on, ["FLEW", "500"]);
    // One undo step per command.
    let n = f.s.history.undo.len();
    f.s.execute("captions.emphasis", json!({"words": {"item": f.item, "from": flew, "to": flew}, "on": false})).unwrap();
    assert_eq!(f.s.history.undo.len(), n + 1);
    f.s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(word_flags(&mut f.s).iter().filter(|w| w.1).count(), 2);
    // Saved and loaded: the marks and the rule stay; an old track has none.
    let t = track(&f.s);
    let back: effectcraft_project::captions::CaptionTrack = serde_json::from_value(serde_json::to_value(&t).unwrap()).unwrap();
    assert_eq!(back.emphasis, t.emphasis);
    assert!(back.rule(effectcraft_project::caption_theme::RuleKind::Emphasis).is_some());
    assert!(f.s.execute("captions.emphasis", json!({})).is_err());
}

#[test]
fn emphasis_boxes_and_the_page_glow_are_written_and_drawn() {
    use effectcraft_project::caption_box as cb;
    let mut f = session_with(&["She flew to Paris yesterday morning."], true);
    f.s.execute("captions.emphasis", json!({"auto": true})).unwrap();
    let plain = f.s.render(f.s.active_comp_id().unwrap(), Tick::from_seconds_f64(1.5), Default::default());
    f.s.execute(
        "captions.editTheme",
        json!({"target": "track", "patch": {"emphasis": {"background": {"kind": "lines", "colour": [1.0, 0.0, 0.0, 1.0], "opacity": 100.0}}}}),
    )
    .unwrap();
    let l = &captions(&f.s)[0];
    let g = cb::get(l).expect("a caption box for the emphasis box");
    // "Paris" is word 3 of "She flew to Paris yesterday morning.": bit 3.
    let mask = match g.get("emphasisMask").map(|p| &p.value) {
        Some(effectcraft_keyframe::Value::Scalar(v)) => *v,
        v => panic!("{v:?}"),
    };
    assert_eq!(mask, 8.0);
    let boxed = f.s.render(f.s.active_comp_id().unwrap(), Tick::from_seconds_f64(1.5), Default::default());
    let red = |img: &effectcraft_render::Image| img.data.iter().filter(|p| p[0] > p[1] * 2.0 && p[0] > 0.5).count();

    assert!(red(&boxed) > red(&plain) + 500, "a red box behind Paris: {} vs {}", red(&boxed), red(&plain));
    // Off: the box is gone.
    f.s.execute("captions.emphasis", json!({"auto": false})).unwrap();
    assert!(cb::get(&captions(&f.s)[0]).is_none());
    // The page glow is an Outer Glow style named for it, sized from the font; off takes it off.
    f.s.execute(
        "captions.editTheme",
        json!({"target": "track", "patch": {"glow": {"on": true, "colour": [0.0, 1.0, 0.0, 1.0], "size": 0.3, "opacity": 90.0}}}),
    )
    .unwrap();
    let glow = |l: &Layer| l.layer_styles().and_then(|g| g.sub("outerGlow")).map(|g| g.name.clone());
    assert_eq!(glow(&captions(&f.s)[0]).as_deref(), Some("Caption Glow"));
    f.s.execute("captions.editTheme", json!({"target": "track", "patch": {"glow": {"on": false}}})).unwrap();
    assert_eq!(glow(&captions(&f.s)[0]), None);
}

/// With Digits a time shows as "3:30 PM" (two words of the text): the word
/// after it is still the one the emphasis box (and the active word) points at.
#[test]
fn the_word_after_a_shown_time_keeps_its_index() {
    use effectcraft_project::caption_box as cb;
    let mut f = session(&["We meet at three thirty pm sharp."]);
    f.s.execute("captions.setFormat", json!({"numbers": "digits"})).unwrap();
    let r = f.s.execute("captions.transcript", json!({"item": f.item})).unwrap();
    let sharp = r["words"].as_array().unwrap().iter().find(|w| w["text"] == "sharp.").unwrap()["start"].as_f64().unwrap();
    f.s.execute("captions.emphasis", json!({"words": {"item": f.item, "from": sharp, "to": sharp}})).unwrap();
    f.s.execute("captions.editTheme", json!({"target": "track", "patch": {"emphasis": {"background": {"kind": "lines", "colour": [1.0, 0.0, 0.0, 1.0]}}}}))
        .unwrap();
    let l = &captions(&f.s)[0];
    let text = effectcraft_captions::sync::layer_text(l);
    let words: Vec<&str> = text.split_whitespace().collect();
    assert_eq!(words, ["We", "meet", "at", "3:30", "PM", "sharp."]);
    let mask = match cb::get(l).and_then(|g| g.get("emphasisMask")).map(|p| &p.value) {
        Some(effectcraft_keyframe::Value::Scalar(v)) => *v,
        v => panic!("{v:?}"),
    };
    assert_eq!(mask, 32.0, "bit 5: \"sharp.\" is word 5 of the text");
    // One token per word of the text, so the active word's index lines up as well.
    let info = f.s.execute("captions.info", json!({})).unwrap();
    let tokens: Vec<&str> = info["tracks"][0]["blocks"][0]["words"].as_array().unwrap().iter().map(|w| w["text"].as_str().unwrap()).collect();
    assert_eq!(tokens, words);
}

#[test]
fn neon_has_its_halo_as_the_page_glow() {
    let neon = effectcraft_engine::looks::find_caption_theme(None, "neon").unwrap().caption_theme().unwrap();
    assert!(neon.glow.on && !neon.shadow.on, "{:?}", neon.glow);
    assert_eq!(neon.glow.colour, [0.1, 0.85, 1.0, 1.0]);
}

// ---------------------------------------------------------------- joined last words

/// Digits shows "five dollars." as "$5.": the caption's last display item is two
/// transcript words (media 0.8 s and 1.1 s here). The marks a command writes for a whole caption
/// (emphasis, theme, quote, merge) must reach the item's last word, not stop at its first.
fn joined_last() -> Fx {
    let mut f = session(&["He left.", "I paid five dollars."]);
    f.s.execute("captions.setFormat", json!({"numbers": "digits"})).unwrap();
    f
}

/// The transcript words (media seconds) of "I paid five dollars." after `joined_last`'s sentences.
const DOLLARS: f64 = 5.2 + 3.0 * 0.3;

#[test]
fn caption_emphasis_reaches_the_last_word_of_a_joined_item() {
    let mut f = joined_last();
    let c = captions(&f.s);
    assert_eq!(texts(&f.s), ["He left.", "I paid $5."]);
    f.s.execute("captions.emphasis", json!({"layers": [c[1].id.0], "on": true})).unwrap();
    let m = track(&f.s).emphasis;
    assert_eq!(m.len(), 1, "{m:?}");
    assert!((m[0].from.seconds() - 5.2).abs() < 0.001 && (m[0].to.seconds() - DOLLARS).abs() < 0.001, "{m:?}");
}

#[test]
fn applying_a_theme_to_a_caption_reaches_the_last_word_of_a_joined_item() {
    let mut f = joined_last();
    let c = captions(&f.s);
    f.s.execute("captions.applyTheme", json!({"theme": "track", "target": {"layers": [c[1].id.0]}})).unwrap();
    let m = track(&f.s).marks;
    assert_eq!(m.len(), 1, "{m:?}");
    assert!((m[0].from.seconds() - 5.2).abs() < 0.001 && (m[0].to.seconds() - DOLLARS).abs() < 0.001, "{m:?}");
}

#[test]
fn a_quote_mark_and_its_unmark_reach_the_last_word_of_a_joined_item() {
    let mut f = joined_last();
    let c = captions(&f.s);
    f.s.execute("captions.markQuote", json!({"layers": [c[1].id.0]})).unwrap();
    let m = track(&f.s).marks;
    assert_eq!(m.len(), 1, "{m:?}");
    assert!((m[0].to.seconds() - DOLLARS).abs() < 0.001, "{m:?}");
    // Not a quote again: the mark the quote left is replaced whole (a stale tail would stay a quote).
    let c = captions(&f.s);
    f.s.execute("captions.markQuote", json!({"layers": [c[1].id.0], "on": false})).unwrap();
    let m = track(&f.s).marks;
    assert_eq!(m.len(), 1, "{m:?}");
    assert!((m[0].to.seconds() - DOLLARS).abs() < 0.001 && m[0].theme == effectcraft_project::caption_theme::ThemeRef::Track, "{m:?}");
}

#[test]
fn merging_across_a_theme_change_keeps_the_earlier_theme_over_a_joined_last_word() {
    // One sentence per 0.4 s so both captions can join: "He left." then a quote "I paid five dollars."
    let mut f = session(&["x"]);
    let words: Vec<Value> = [("He", 0.2), ("left.", 0.6), ("I", 1.0), ("paid", 1.4), ("five", 1.8), ("dollars.", 2.2)]
        .iter()
        .map(|(w, a)| json!({"text": w, "start": a, "end": a + 0.3}))
        .collect();
    f.s.execute("captions.setTranscript", json!({"item": f.item, "words": words, "covered": [[0, 40]]})).unwrap();
    f.s.execute("captions.setFormat", json!({"numbers": "digits"})).unwrap();
    let c = captions(&f.s);
    assert_eq!(texts(&f.s), ["He left.", "I paid $5."], "{:?}", texts(&f.s));
    f.s.execute("captions.markQuote", json!({"layers": [c[1].id.0]})).unwrap();
    let c = captions(&f.s);
    let r = f.s.execute("captions.merge", json!({"layers": [c[0].id.0, c[1].id.0]})).unwrap();
    assert_eq!(r["held"], true, "{r}");
    let m = track(&f.s).marks.last().cloned().unwrap();
    assert!((m.from.seconds() - 0.2).abs() < 0.001 && (m.to.seconds() - 2.2).abs() < 0.001, "the earlier theme runs to the last word of $5.: {m:?}");
}

/// The Style tab's edit of a caption (`captions.editTheme {layers}`) whose
/// theme the caption shares: the copy's mark reaches "dollars." too. It ended at "five", so the
/// joined number's words had two themes and "$5." fell apart into "5 dollars.".
#[test]
fn editing_the_theme_of_a_caption_reaches_the_last_word_of_a_joined_item() {
    let mut f = joined_last();
    let c = captions(&f.s);
    let r = f.s.execute("captions.editTheme", json!({"target": {"layers": [c[1].id.0]}, "patch": {"stroke": {"width": 0.01}}})).unwrap();
    assert_eq!((r["forked"].as_bool(), r["marks"].as_u64()), (Some(true), Some(1)), "{r}");
    let m = track(&f.s).marks;
    assert_eq!(m.len(), 1, "{m:?}");
    assert!((m[0].from.seconds() - 5.2).abs() < 0.001 && (m[0].to.seconds() - DOLLARS).abs() < 0.001, "{m:?}");
    assert_eq!(texts(&f.s), ["He left.", "I paid $5."]);
}

/// The same for a Transcript selection "paid $5." (the words the selection
/// bar sends end at the joined number's last word now).
#[test]
fn editing_the_theme_of_words_reaches_the_last_word_of_a_joined_item() {
    let mut f = joined_last();
    let paid = 5.2 + 0.3;
    let r =
        f.s.execute("captions.editTheme", json!({"target": {"words": {"item": f.item, "from": paid, "to": DOLLARS}}, "patch": {"stroke": {"width": 0.01}}}))
            .unwrap();
    assert_eq!((r["forked"].as_bool(), r["marks"].as_u64()), (Some(true), Some(1)), "{r}");
    let m = track(&f.s).marks;
    assert_eq!(m.len(), 1, "{m:?}");
    assert!((m[0].from.seconds() - paid).abs() < 0.001 && (m[0].to.seconds() - DOLLARS).abs() < 0.001, "{m:?}");
    // (A change of theme inside a caption starts a run: "I" stands apart; the number stays joined.)
    assert_eq!(texts(&f.s).last().map(String::as_str), Some("paid $5."), "{:?}", texts(&f.s));
}

/// `captions.info` reuses a block whose inputs didn't change: a joined
/// item's last word moving (its start only) is a change of the block's `mediaLast`, so the block is
/// built again (the cached one ended a selection's span at the old start, short of the word).
#[test]
fn a_moved_last_word_of_a_joined_item_updates_media_last() {
    let mut f = joined_last();
    let last = |f: &mut Fx| {
        let info = f.s.execute("captions.info", json!({})).unwrap();
        info["tracks"][0]["blocks"][1]["words"].as_array().and_then(|w| w.last()).map(|w| w["mediaLast"].as_f64().unwrap_or(f64::NAN)).unwrap()
    };
    assert!((last(&mut f) - DOLLARS).abs() < 0.001);
    let later = DOLLARS + 0.1;
    let words: Vec<Value> = timed(&["He left.", "I paid five dollars."], false)
        .iter()
        .map(|(w, a, b)| json!({"text": w, "start": if w == "dollars." { later } else { *a }, "end": b}))
        .collect();
    f.s.execute("captions.setTranscript", json!({"item": f.item, "words": words, "covered": [[0, 40]]})).unwrap();
    assert_eq!(texts(&f.s), ["He left.", "I paid $5."]);
    assert!((last(&mut f) - later).abs() < 0.001, "{}", last(&mut f));
}

//! A known script timed to the speech (`captions.script`, a `.txt` import) and one
//! caption added by hand (`captions.add`).

use std::sync::{Arc, Mutex};

use effectcraft_engine::Session;
use effectcraft_engine::audio_cache::{SeparateReq, Separator, set_separator};
use effectcraft_keyframe::Value as KV;
use effectcraft_project::{Footage, FootageKind, ItemId, Layer};
use effectcraft_render::{FootageSource, Image};
use effectcraft_time::{FrameRate, Tick};
use serde_json::json;

/// A tone on every footage item.
struct Tone;
impl FootageSource for Tone {
    fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<Image>> {
        None
    }
    fn audio_track(&self, _: ItemId, _: &Footage, _: u32, t: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        Some((0..frames).flat_map(|i| [0.1 * ((t.seconds() + i as f64 / rate as f64) as f32 * 600.0).sin(); 2]).collect())
    }
}

struct Ten;
impl effectcraft_engine::Importer for Ten {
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

/// An aligner that places word `i` at 1.0 + 0.5 i s into the audio it is given (0.3 s long),
/// except the words of "a lost line", and records each request (audio seconds, words).
#[derive(Default)]
struct Aligner(Mutex<Vec<(f64, Vec<String>)>>);
impl effectcraft_captions::speech::Recognizer for Aligner {
    fn check(&self) -> Result<(), String> {
        Ok(())
    }
    fn recognise(&self, _: &effectcraft_captions::speech::Request, _: &dyn Fn(f64, &str) -> bool) -> Result<effectcraft_captions::speech::Recognised, String> {
        Err("not used".into())
    }
    fn align(&self, wav: &std::path::Path, words: &[String], _: &str) -> Result<Vec<Option<(f64, f64, f32)>>, String> {
        let secs = (std::fs::metadata(wav).map_err(|e| e.to_string())?.len().saturating_sub(44)) as f64 / 2.0 / 16_000.0;
        self.0.lock().unwrap().push((secs, words.to_vec()));
        Ok(words
            .iter()
            .enumerate()
            .map(|(i, w)| (!["a", "lost", "line"].contains(&w.as_str())).then_some((1.0 + 0.5 * i as f64, 1.3 + 0.5 * i as f64, 0.9)))
            .collect())
    }
}

/// A separator that halves the audio and records the model and mode asked for.
#[derive(Default)]
struct Voice(Mutex<Vec<(String, String, u32)>>);
impl Separator for Voice {
    fn separate(&self, req: &SeparateReq, _: &dyn Fn() -> bool) -> Result<Vec<f32>, String> {
        self.0.lock().unwrap().push((req.model.to_string(), req.mode.to_string(), req.rate));
        Ok(req.audio.iter().map(|v| v * 0.5).collect())
    }
}

/// A sequence with one 10 s clip at 2 s.
fn one_clip() -> (Session, u64, u64) {
    let mut s = Session { footage: Arc::new(Tone), importer: Some(Arc::new(Ten)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Master", "width": 1920, "height": 1080, "frameRate": 30, "duration": 30})).unwrap();
    let item = s.execute("file.import", json!({"paths": ["/m/talk.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    let clip = s.execute("clip.add", json!({"item": item, "lane": 0, "time": 2})).unwrap()["layer"].as_u64().unwrap();
    (s, item, clip)
}

fn captions(s: &Session) -> Vec<Layer> {
    let mut v: Vec<Layer> = s.active_comp().unwrap().layers.iter().filter(|l| l.caption.is_some()).cloned().collect();
    v.sort_by_key(|l| l.in_point);
    v
}

fn texts(s: &Session) -> Vec<String> {
    captions(s).iter().map(|l| effectcraft_captions::sync::layer_text(l).split_whitespace().collect::<Vec<_>>().join(" ")).collect()
}

fn starts(s: &Session) -> Vec<f64> {
    captions(s).iter().map(|l| l.in_point.seconds()).collect()
}

const SCRIPT: &str = "Hello there friend\n\n  a lost line \nthe last words\n";

fn near(got: &[f64], want: &[f64]) -> bool {
    got.len() == want.len() && got.iter().zip(want).all(|(x, y)| (x - y).abs() < 0.05)
}

#[test]
fn a_pasted_script_is_timed_to_the_clips_speech_in_one_request() {
    let (mut s, item, _) = one_clip();
    let al = Arc::new(Aligner::default());
    let r = crate::tests_captions::with_recogniser(Some(al.clone()), || s.execute("captions.script", json!({"text": SCRIPT, "wait": true})).unwrap());
    // One request: every word of the script over the clip's whole 10 s.
    let calls = al.0.lock().unwrap().clone();
    assert_eq!(calls.len(), 1, "{calls:?}");
    assert!((calls[0].0 - 10.0).abs() < 0.01, "{calls:?}");
    assert_eq!(calls[0].1.join(" "), "Hello there friend a lost line the last words");
    assert_eq!((r["lines"].as_u64(), r["placed"].as_u64()), (Some(3), Some(2)), "{r}");
    let unplaced = r["unplaced"].as_array().unwrap();
    assert_eq!((unplaced.len(), unplaced[0]["line"].as_u64(), unplaced[0]["text"].as_str()), (1, Some(2), Some("a lost line")), "{r}");
    assert!(r["toast"].as_str().unwrap().contains("1 not found"), "{r}");
    // One caption per line at the aligner's times (the clip starts at 2 s); the line it missed
    // sits between its neighbours (2.3 → 4.0 media s), in order.
    assert_eq!(texts(&s), ["Hello there friend", "a lost line", "the last words"]);
    let at = starts(&s);
    assert!(near(&at, &[3.0, 4.3, 6.0]), "{at:?}");
    // The words are the clip's transcript (they follow cuts); the missed line's are uncertain.
    let tr = s.execute("captions.transcript", json!({"item": item})).unwrap();
    let conf: Vec<(String, f64)> =
        tr["words"].as_array().unwrap().iter().map(|w| (w["text"].as_str().unwrap().to_string(), w["conf"].as_f64().unwrap())).collect();
    assert_eq!(conf.len(), 9, "{conf:?}");
    assert!(conf.iter().filter(|(t, _)| ["a", "lost", "line"].contains(&t.as_str())).all(|(_, c)| *c < 0.5), "{conf:?}");
    assert!(conf.iter().filter(|(t, _)| t == "Hello").all(|(_, c)| *c > 0.5), "{conf:?}");
}

#[test]
fn isolate_the_voice_runs_the_separation_before_aligning() {
    let _t = crate::tests_audio_cache::pa_turn();
    let sep = Arc::new(Voice::default());
    set_separator(Some(sep.clone()));
    let (mut s, _, clip) = one_clip();
    let r = crate::tests_captions::with_recogniser(Some(Arc::new(Aligner::default())), || {
        s.execute("captions.script", json!({"text": SCRIPT, "clip": clip, "isolate": true, "wait": true}))
    });
    let plain = crate::tests_captions::with_recogniser(Some(Arc::new(Aligner::default())), || {
        let (mut s2, _, _) = one_clip();
        s2.execute("captions.script", json!({"text": SCRIPT, "wait": true})).unwrap()
    });
    set_separator(None);
    let r = r.unwrap();
    assert_eq!(r["lines"], 3, "{r}");
    assert_eq!(sep.0.lock().unwrap().clone(), [("htdemucs".to_string(), "best".to_string(), 16_000)], "once, Voice Isolation Best's separation");
    assert_eq!(plain["lines"], 3, "off by default: {plain}");
}

#[test]
fn a_txt_import_is_a_script_and_untimed_lines_spread_over_the_clip() {
    let (mut s, _, _) = one_clip();
    let path = std::env::temp_dir().join(format!("ec-2242-{}-script.txt", std::process::id()));
    std::fs::write(&path, SCRIPT).unwrap();
    let r = s.execute("captions.import", json!({"path": path.to_str().unwrap(), "align": false}));
    let _ = std::fs::remove_file(&path);
    let r = r.unwrap();
    assert_eq!(r["lines"], 3, "{r}");
    assert_eq!(texts(&s), ["Hello there friend", "a lost line", "the last words"]);
    // Over the clip's 2-12 s by characters (18, 11, 14 of 43).
    let at = starts(&s);
    assert!(near(&at, &[2.0, 2.0 + 10.0 * 18.0 / 43.0, 2.0 + 10.0 * 29.0 / 43.0]), "{at:?}");
    // Aligning needs the aligner; with none the command says so (nothing changes).
    let (mut s, _, _) = one_clip();
    let e = crate::tests_captions::with_recogniser(None, || s.execute("captions.script", json!({"text": SCRIPT}))).unwrap_err().to_string();
    assert!(e.contains("aligner"), "{e}");
    assert!(captions(&s).is_empty());
    // A script without words is refused.
    let e = s.execute("captions.script", json!({"text": "\n---\n", "align": false})).unwrap_err().to_string();
    assert!(e.contains("no lines"), "{e}");
}

/// The style a caption layer draws with: font, size and fill.
fn look(l: &Layer) -> (String, f64, [f32; 4]) {
    match &l.props.prop("text/sourceText").unwrap().value {
        KV::Text(d) => (d.font.clone(), d.size, d.fill),
        v => panic!("not text: {v:?}"),
    }
}

#[test]
fn a_caption_added_by_hand_lands_at_the_time_in_the_tracks_style() {
    let (mut s, _, _) = one_clip();
    crate::tests_captions::with_recogniser(Some(Arc::new(Aligner::default())), || s.execute("captions.script", json!({"text": SCRIPT, "wait": true})).unwrap());
    s.execute("captions.setStyle", json!({"size": 0.07, "fill": "#ffcc00"})).unwrap();
    let before = look(&captions(&s)[0]);
    let undo = s.history.undo.len();
    let r = s.execute("captions.add", json!({"time": 20.0, "text": "  Added   by hand "})).unwrap();
    assert_eq!(s.history.undo.len(), undo + 1, "one undo step");
    let layer = r["layer"].as_u64().unwrap_or_else(|| panic!("a caption layer: {r}"));
    let l = captions(&s).into_iter().find(|l| l.id.0 == layer).unwrap();
    assert!((l.in_point.seconds() - 20.0).abs() < 0.05, "{:?}", l.in_point);
    assert_eq!(effectcraft_captions::sync::layer_text(&l).split_whitespace().collect::<Vec<_>>().join(" "), "Added by hand");
    assert_eq!(look(&l), before, "the track's style");
    assert_eq!(texts(&s), ["Hello there friend", "a lost line", "the last words", "Added by hand"]);
    // A second one just before the next caption ends there and stays its own caption.
    let r = s.execute("captions.add", json!({"time": 19.2, "text": "Just before"})).unwrap();
    let end = r["end"].as_f64().unwrap();
    assert!((end - 20.0).abs() < 0.01, "ends at the next caption: {r}");
    assert_eq!(texts(&s), ["Hello there friend", "a lost line", "the last words", "Just before", "Added by hand"]);
    // Undo removes it again; bad input is an error.
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(texts(&s).len(), 4);
    assert!(s.execute("captions.add", json!({"time": 3.0, "text": "  "})).is_err());
    assert!(s.execute("captions.add", json!({"time": -1.0, "text": "x"})).is_err());
    assert!(s.execute("captions.add", json!({"time": 3.0, "text": "x", "duration": 0})).is_err());
}

/// The script's words replace the clip's transcript under the span: a clip
/// that has one already is refused unless `replace` says so (nothing changes), then replaced in
/// one undo step that brings the old words back.
#[test]
fn replacing_a_clips_transcript_needs_replace_and_undoes_in_one_step() {
    let (mut s, item, _) = one_clip();
    let al = Arc::new(Aligner::default());
    crate::tests_captions::with_recogniser(Some(al.clone()), || s.execute("captions.script", json!({"text": SCRIPT, "wait": true})).unwrap());
    let words = |s: &mut Session| -> Vec<String> {
        s.execute("captions.transcript", json!({"item": item})).unwrap()["words"]
            .as_array()
            .unwrap()
            .iter()
            .map(|w| w["text"].as_str().unwrap().to_string())
            .collect()
    };
    let before = (words(&mut s), texts(&s), s.history.undo.len());
    let again = "Brand new words\nand more of them";
    let e = crate::tests_captions::with_recogniser(Some(al.clone()), || s.execute("captions.script", json!({"text": again, "wait": true})))
        .unwrap_err()
        .to_string();
    assert!(e.contains(effectcraft_captions::script::REPLACES) && e.contains("9 words"), "{e}");
    assert_eq!((words(&mut s), texts(&s), s.history.undo.len()), before, "refused: nothing changed");
    let r = crate::tests_captions::with_recogniser(Some(al), || s.execute("captions.script", json!({"text": again, "replace": true, "wait": true}))).unwrap();
    assert_eq!(r["replaced"], 9, "{r}");
    assert_eq!(words(&mut s).join(" "), "Brand new words and more of them");
    assert_eq!(texts(&s), ["Brand new words", "and more of them"]);
    assert_eq!(s.history.undo.len(), before.2 + 1, "one undo step");
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!((words(&mut s), texts(&s)), (before.0, before.1), "undo brings the old transcript back");
}

/// A ramp on every footage item: the sample at `t` seconds is `t / 1000` (the fake aligner reads
/// where its audio starts from it).
struct Ramp;
impl FootageSource for Ramp {
    fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<Image>> {
        None
    }
    fn audio_track(&self, _: ItemId, _: &Footage, _: u32, t: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        Some((0..frames).flat_map(|i| [((t.seconds() + i as f64 / rate as f64) / 1000.0) as f32; 2]).collect())
    }
}

struct Long;
impl effectcraft_engine::Importer for Long {
    fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
        Ok(Footage { duration: Tick::from_seconds_f64(900.0), ..Ten.probe(path)? })
    }
}

/// Line `k` of [`interview`] is spoken from 3 k + 0.3 s, a word every 0.5 s (0.4 s long).
fn interview() -> String {
    (0..300).map(|k| format!("line number {k} of the interview\n")).collect()
}

/// Answers like the real aligner over [`Ramp`] audio of [`interview`]: nothing for a request past
/// the worker's trellis cap (400 M cells), each word where it was spoken when that is inside the
/// audio it is given, and words spoken past its end squeezed into it. Records (seconds, letters).
#[derive(Default)]
struct Capped(Mutex<Vec<(f64, usize)>>);
impl effectcraft_captions::speech::Recognizer for Capped {
    fn check(&self) -> Result<(), String> {
        Ok(())
    }
    fn recognise(&self, _: &effectcraft_captions::speech::Request, _: &dyn Fn(f64, &str) -> bool) -> Result<effectcraft_captions::speech::Recognised, String> {
        Err("not used".into())
    }
    fn align(&self, wav: &std::path::Path, words: &[String], _: &str) -> Result<Vec<Option<(f64, f64, f32)>>, String> {
        let bytes = std::fs::read(wav).map_err(|e| e.to_string())?;
        let secs = (bytes.len().saturating_sub(44)) as f64 / 2.0 / 16_000.0;
        let letters: usize = words.iter().map(|w| effectcraft_captions::script::letters(w)).sum();
        self.0.lock().unwrap().push((secs, letters));
        if secs * 50.0 * (2.0 * letters as f64 + 1.0) > 4e8 {
            return Ok(vec![None; words.len()]);
        }
        if bytes.len() < 44 + 2 * 101 {
            return Ok(vec![None; words.len()]);
        }
        // Where the audio starts: the ramp's value 100 samples in.
        let at = 44 + 2 * 100;
        let v = i16::from_le_bytes([bytes[at], bytes[at + 1]]) as f64 / 32767.0;
        let from = v * 1000.0 - 100.0 / 16_000.0;
        let mut squeezed = 0.0;
        Ok(words
            .iter()
            .enumerate()
            .map(|(i, _)| {
                let k: f64 = words[i - i % 6 + 2].parse().unwrap();
                let a = 3.0 * k + 0.3 + 0.5 * (i % 6) as f64;
                if a >= from && a + 0.4 <= from + secs {
                    Some((a - from, a + 0.4 - from, 0.9))
                } else {
                    squeezed += 0.01;
                    Some(((secs - 0.3 + squeezed).max(0.0), (secs - 0.29 + squeezed).min(secs), 0.2))
                }
            })
            .collect())
    }
}

/// A 15-minute clip with its whole script (one pass would be past the
/// aligner's cap: it used to fail) is aligned in windows that each fit, and every line lands
/// where it was spoken.
#[test]
fn a_long_span_with_a_long_script_is_aligned_in_windows() {
    let mut s = Session { footage: Arc::new(Ramp), importer: Some(Arc::new(Long)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Master", "width": 1920, "height": 1080, "frameRate": 30, "duration": 1000})).unwrap();
    let item = s.execute("file.import", json!({"paths": ["/m/interview.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    s.execute("clip.add", json!({"item": item, "lane": 0, "time": 0})).unwrap();
    let text = interview();
    let letters = effectcraft_captions::script::letters(&text);
    assert!(900.0 * 50.0 * (2.0 * letters as f64 + 1.0) > 4e8, "one pass would be past the cap");
    let al = Arc::new(Capped::default());
    let r = crate::tests_captions::with_recogniser(Some(al.clone()), || s.execute("captions.script", json!({"text": text, "wait": true}))).unwrap();
    let calls = al.0.lock().unwrap().clone();
    assert!(calls.len() > 1, "{calls:?}");
    assert!(calls.iter().all(|(secs, n)| secs * 50.0 * (2.0 * *n as f64 + 1.0) <= 4e8), "{calls:?}");
    assert_eq!((r["lines"].as_u64(), r["placed"].as_u64()), (Some(300), Some(300)), "{r}");
    let (t, at) = (texts(&s), starts(&s));
    let odd: Vec<(usize, &String, f64)> = t
        .iter()
        .zip(&at)
        .enumerate()
        .filter(|(k, (x, a))| **x != format!("line number {k} of the interview") || (**a - (3.0 * *k as f64 + 0.3)).abs() > 0.1)
        .map(|(k, (x, a))| (k, x, *a))
        .take(4)
        .collect();
    assert!(t.len() == 300 && odd.is_empty(), "{} captions; off: {odd:?}", t.len());
}

/// Add Caption Here never cuts into a caption already there: inside one it
/// is refused (it used to delete the mix caption's words under it, or lay a second caption over a
/// clip's), and it ends where the next caption starts, also with a `duration` that runs past it.
#[test]
fn a_caption_is_not_added_over_another() {
    for align in [true, false] {
        let (mut s, _, _) = one_clip();
        crate::tests_captions::with_recogniser(Some(Arc::new(Aligner::default())), || {
            s.execute("captions.script", json!({"text": SCRIPT, "align": align, "wait": true})).unwrap()
        });
        let (t, at) = (texts(&s), starts(&s));
        let inside = at[0] + 0.2;
        let e = s.execute("captions.add", json!({"time": inside, "text": "Over the first"})).unwrap_err().to_string();
        assert!(e.contains("already a caption"), "{e}");
        assert_eq!((texts(&s), starts(&s)), (t.clone(), at.clone()), "align {align}: nothing changed");
        // Where the Transcript's "Add caption after this" adds it: the last caption's end.
        let info = s.execute("captions.info", json!({})).unwrap();
        let blocks = info["tracks"][0]["blocks"].as_array().unwrap_or_else(|| panic!("{info}"));
        let last_end = blocks.last().and_then(|b| b["end"].as_f64()).unwrap_or_else(|| panic!("{info}"));
        let r = s.execute("captions.add", json!({"time": last_end, "text": "After the last"})).unwrap();
        assert!((r["start"].as_f64().unwrap() - last_end).abs() < 1e-6, "align {align}: {r}");
        // A duration that runs past the next caption ends where it starts.
        s.execute("captions.add", json!({"time": 25.0, "text": "Later on"})).unwrap();
        let r = s.execute("captions.add", json!({"time": 20.0, "text": "Long one", "duration": 30.0})).unwrap();
        assert!((r["end"].as_f64().unwrap() - 25.0).abs() < 1e-6, "align {align}: {r}");
        let mut want = t.clone();
        want.extend(["After the last", "Long one", "Later on"].map(String::from));
        assert_eq!(texts(&s), want, "align {align}");
        // No room right before the next caption (where "Long one" ends, just before it).
        let lo = captions(&s).iter().find(|l| effectcraft_captions::sync::layer_text(l).contains("Long")).unwrap().out_point.seconds();
        assert!(lo < 25.0 && lo > 24.8, "{lo}");
        let e = s.execute("captions.add", json!({"time": lo, "text": "Squeezed"})).unwrap_err().to_string();
        assert!(e.contains("no room"), "{e}");
    }
}

/// Timing a script again on a clip whose track got a caption by hand (Add
/// Caption Here gives the track the mix too) reuses that track: one track, the new lines and the
/// added caption, each its own caption (it used to make a second track showing the same words).
#[test]
fn a_script_timed_again_after_a_caption_added_by_hand_keeps_one_track() {
    let (mut s, _, _) = one_clip();
    let al = Arc::new(Aligner::default());
    crate::tests_captions::with_recogniser(Some(al.clone()), || s.execute("captions.script", json!({"text": SCRIPT, "wait": true})).unwrap());
    s.execute("captions.add", json!({"time": 20.0, "text": "Added by hand"})).unwrap();
    crate::tests_captions::with_recogniser(Some(al), || {
        s.execute("captions.script", json!({"text": "New words here\nand more", "replace": true, "wait": true})).unwrap()
    });
    let info = s.execute("captions.info", json!({})).unwrap();
    assert_eq!(info["tracks"].as_array().map(Vec::len), Some(1), "{info}");
    assert_eq!(texts(&s), ["New words here", "and more", "Added by hand"]);
    assert!((starts(&s)[2] - 20.0).abs() < 0.05, "{:?}", starts(&s));
}

/// A caption import replaces the previous import's mix words but keeps the
/// captions typed by hand past its own span: an unaligned import used to set the mix to the new
/// file's words (the typed caption vanished), an aligned one dropped the imported mix with it.
#[test]
fn a_caption_import_keeps_the_captions_added_by_hand() {
    let (mut s, _, _) = one_clip();
    s.execute("captions.script", json!({"text": SCRIPT, "align": false})).unwrap();
    s.execute("captions.add", json!({"time": 20.0, "text": "Added by hand"})).unwrap();
    assert_eq!(texts(&s), ["Hello there friend", "a lost line", "the last words", "Added by hand"]);
    // An unaligned import of another file: the new lines, the typed caption stays at 20 s.
    let path = std::env::temp_dir().join(format!("ec-2605-{}-again.txt", std::process::id()));
    std::fs::write(&path, "New words here\nand more\n").unwrap();
    let r = s.execute("captions.import", json!({"path": path.to_str().unwrap(), "align": false}));
    let _ = std::fs::remove_file(&path);
    r.unwrap();
    assert_eq!(texts(&s), ["New words here", "and more", "Added by hand"]);
    assert!((starts(&s)[2] - 20.0).abs() < 0.05, "{:?}", starts(&s));
    // An aligned script (onto the clip's transcript, nothing on the mix): the typed caption stays.
    crate::tests_captions::with_recogniser(Some(Arc::new(Aligner::default())), || s.execute("captions.script", json!({"text": SCRIPT, "wait": true})).unwrap());
    let all: Vec<String> = texts(&s);
    assert!(all.iter().any(|t| t == "Added by hand"), "{all:?}");
    assert!(!all.iter().any(|t| t == "New words here"), "the old import's words go: {all:?}");
    // The mix holds only the typed words now.
    let mix = s.active_comp().unwrap().captions.as_ref().unwrap().mix.clone().unwrap();
    assert_eq!(mix.words.iter().map(|w| w.text.as_str()).collect::<Vec<_>>(), ["Added", "by", "hand"]);
}

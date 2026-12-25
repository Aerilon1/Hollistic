//! A retyped caption follows the track: a long or short retype stays attached
//! (wrapped to the track's lines, in the theme's case, with the speaker's name, a real cps); a
//! caption that stays detached (an imported one) gets the same rules on its own text; Split and
//! Merge work on it.

use std::sync::Arc;

use effectcraft_project::captions::Field;
use effectcraft_project::{Footage, FootageKind, ItemId, ItemKind, Layer};
use effectcraft_time::{FrameRate, Tick};
use serde_json::{Value, json};

use effectcraft_engine::Session;

struct Media;
impl effectcraft_engine::Importer for Media {
    fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
        Ok(Footage {
            path: path.to_string(),
            kind: FootageKind::Video,
            width: 64,
            height: 36,
            frame_rate: FrameRate::FPS_30,
            duration: Tick::from_seconds_f64(12.0),
            has_video: true,
            has_audio: true,
            loop_count: 1,
            ..Default::default()
        })
    }
}

const WORDS: &[(&str, f64, f64)] = &[
    ("Welcome", 0.2, 0.6),
    ("to", 0.65, 0.75),
    ("the", 0.8, 0.9),
    ("show.", 0.95, 1.4),
    ("Today", 1.8, 2.1),
    ("we", 2.15, 2.25),
    ("talk", 2.3, 2.6),
    ("about", 2.65, 2.9),
    ("rivers.", 2.95, 3.4),
];

/// A sequence with one captioned clip (`WORDS`, Long); the clip's item.
fn talk() -> (Session, u64) {
    let mut s = Session { importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Master", "width": 1920, "height": 1080, "frameRate": 30, "duration": 30})).unwrap();
    let item = s.execute("file.import", json!({"paths": ["/m/retype.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    let words: Vec<Value> = WORDS.iter().map(|(w, a, b)| json!({"text": w, "start": a, "end": b})).collect();
    s.execute("captions.setTranscript", json!({"item": item, "words": words, "covered": [[0, 12]]})).unwrap();
    s.execute("clip.add", json!({"item": item, "lane": 0, "time": 0})).unwrap();
    s.execute("captions.addTrack", json!({"mode": "long"})).unwrap();
    (s, item)
}

/// Caption layers by time.
fn captions(s: &Session) -> Vec<Layer> {
    let mut v: Vec<Layer> = s.active_comp().unwrap().layers.iter().filter(|l| l.caption.is_some()).cloned().collect();
    v.sort_by_key(|l| l.in_point);
    v
}

fn text(l: &Layer) -> String {
    effectcraft_captions::sync::layer_text(l)
}

fn flat(t: &str) -> String {
    t.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn detached(l: &Layer) -> bool {
    l.caption.as_ref().is_some_and(|m| m.overrides.contains(&Field::Text))
}

fn transcript(s: &Session, item: u64) -> Vec<String> {
    match s.project.item(ItemId(item)).map(|i| &i.kind) {
        Some(ItemKind::Footage(f)) => f.transcripts[&0].words.iter().map(|w| w.text.clone()).collect(),
        _ => vec![],
    }
}

fn blocks(s: &mut Session) -> Vec<Value> {
    s.execute("captions.info", json!({})).unwrap()["tracks"][0]["blocks"].as_array().unwrap().clone()
}

fn upper(s: &mut Session) {
    s.execute("captions.editTheme", json!({"target": "track", "patch": {"text": {"case": "upper"}}})).unwrap();
}

/// Twelve words, 61 characters: two lines of at most 32.
const LONG: &str = "Good evening all and welcome to our small show on big rivers.";

/// A one-word caption retyped as a long sentence detached and showed it on one wide
/// line, "0 cps", in no theme case. It stays attached now: the typed words replace the caption's
/// transcript word, wrapped to the track's lines, in the theme's case, with a real cps.
#[test]
fn a_one_word_caption_retyped_long_stays_attached_and_wraps() {
    let (mut s, item) = talk();
    s.execute("captions.setRules", json!({"maxChars": 32})).unwrap();
    let first = captions(&s)[0].id.0;
    s.execute("captions.split", json!({"layer": first, "at": 1})).unwrap();
    assert_eq!(flat(&text(&captions(&s)[0])), "Welcome");
    let r = s.execute("captions.editText", json!({"layer": first, "text": LONG})).unwrap();
    assert_eq!(r["detached"], json!(false), "{r}");
    let c = captions(&s);
    assert!(!detached(&c[0]));
    assert_eq!(flat(&text(&c[0])), LONG);
    let shown = text(&c[0]);
    assert!(shown.lines().count() == 2 && shown.lines().all(|l| l.chars().count() <= 32), "{shown:?}");
    // The transcript holds the typed words, not "Welcome".
    let tr = transcript(&s, item);
    assert!(tr.contains(&"evening".to_string()) && !tr.contains(&"Welcome".to_string()), "{tr:?}");
    // A real cps.
    let b = blocks(&mut s);
    assert!(b[0]["cps"].as_f64().unwrap_or(0.0) > 1.0, "{}", b[0]);
    // The theme's case reaches it.
    upper(&mut s);
    assert_eq!(flat(&text(&captions(&s)[0])), LONG.to_uppercase());
}

/// Retyping a caption much shorter keeps it attached too (one word over its time).
#[test]
fn a_caption_retyped_much_shorter_stays_attached() {
    let (mut s, item) = talk();
    let second = captions(&s)[1].id.0;
    let r = s.execute("captions.editText", json!({"layer": second, "text": "Rivers."})).unwrap();
    assert_eq!(r["detached"], json!(false), "{r}");
    assert_eq!(flat(&text(&captions(&s)[1])), "Rivers.");
    assert_eq!(transcript(&s, item), ["Welcome", "to", "the", "show.", "Rivers."]);
}

/// A caption with the speaker's name: retyped long, it stays attached, the name stays before it
/// (and never goes into the transcript), whether or not the typed text kept it.
#[test]
fn a_retyped_caption_keeps_the_speakers_name() {
    for keep_name in [true, false] {
        let (mut s, item) = talk();
        s.execute("captions.setSpeaker", json!({"words": {"item": item, "from": 0.0, "to": 3.0}, "speaker": 1})).unwrap();
        s.execute("captions.setSpeakerOptions", json!({"label": "prefix"})).unwrap();
        s.execute("captions.renameSpeaker", json!({"speaker": 1, "name": "Ana"})).unwrap();
        let c = captions(&s);
        assert!(flat(&text(&c[0])).starts_with("Ana: Welcome"), "{:?}", text(&c[0]));
        let typed = if keep_name { format!("Ana: {LONG}") } else { LONG.to_string() };
        let r = s.execute("captions.editText", json!({"layer": c[0].id.0, "text": typed})).unwrap();
        assert_eq!(r["detached"], json!(false), "{r}");
        assert_eq!(flat(&text(&captions(&s)[0])), format!("Ana: {LONG}"));
        let tr = transcript(&s, item);
        assert!(!tr.iter().any(|w| w.starts_with("Ana")), "{tr:?}");
        assert!(tr.contains(&"evening".to_string()), "{tr:?}");
    }
}

/// Words typed after the first take their own case in the transcript (a capital only after a
/// sentence end), not the first word's.
#[test]
fn retyped_words_keep_a_sentence_case_in_the_transcript() {
    let (mut s, item) = talk();
    upper(&mut s);
    let second = captions(&s)[1].id.0;
    s.execute("captions.editText", json!({"layer": second, "text": "TODAY WE TALK ABOUT BIG RIVERS. AND LAKES."})).unwrap();
    let tr = transcript(&s, item);
    assert_eq!(tr.get(4..).map(<[String]>::to_vec).unwrap_or_default(), ["Today", "we", "talk", "about", "big", "rivers.", "And", "lakes."]);
}

/// An SRT with `cues` (text, start s, end s), imported into the active comp (its words on the
/// comp's mix: a caption there has no clip transcript to write into).
fn import(s: &mut Session, name: &str, cues: &[(&str, f64, f64)]) {
    let dir = std::env::temp_dir().join(format!("ec-retype-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("in.srt");
    let srt: String = cues
        .iter()
        .enumerate()
        .map(|(i, (t, a, b))| {
            let ts = |x: f64| format!("00:00:{:02},{:03}", x.trunc() as u32, ((x.fract() * 1000.0).round()) as u32);
            format!("{}\n{} --> {}\n{t}\n\n", i + 1, ts(*a), ts(*b))
        })
        .collect();
    std::fs::write(&path, srt).unwrap();
    s.execute("captions.import", json!({"path": path.to_string_lossy()})).unwrap();
    let _ = std::fs::remove_dir_all(dir);
}

fn classic() -> Session {
    let mut s = Session { importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("comp.new", json!({"name": "Main", "width": 1920, "height": 1080, "frameRate": 30, "duration": 20})).unwrap();
    s
}

/// An imported caption edited stays detached, and still takes the theme's case and the track's
/// line breaking (its own text is kept: back to As spoken shows it as typed); its cps counts the
/// text it shows.
#[test]
fn a_detached_imported_caption_follows_the_theme_case_and_lines() {
    let mut s = classic();
    import(&mut s, "case", &[("one two", 1.0, 3.0), ("three four", 4.0, 6.0)]);
    let l = captions(&s)[0].id.0;
    let typed = "hello there my dear old friend from over the hills";
    let r = s.execute("captions.editText", json!({"layer": l, "text": typed})).unwrap();
    assert_eq!(r["detached"], json!(true), "{r}");
    assert_eq!(flat(&text(&captions(&s)[0])), typed);
    upper(&mut s);
    assert_eq!(flat(&text(&captions(&s)[0])), typed.to_uppercase());
    s.execute("captions.setRules", json!({"maxChars": 24})).unwrap();
    let shown = text(&captions(&s)[0]);
    assert!(shown.lines().count() >= 2 && shown.lines().all(|x| x.chars().count() <= 24), "{shown:?}");
    s.execute("captions.editTheme", json!({"target": "track", "patch": {"text": {"case": "asSpoken"}}})).unwrap();
    assert_eq!(flat(&text(&captions(&s)[0])), typed, "its own text, as typed");
    let b = blocks(&mut s);
    let cps = b[0]["cps"].as_f64().unwrap_or(0.0);
    let shown: usize = b[0]["text"].as_str().unwrap_or("").lines().map(|x| x.chars().count()).sum();
    let secs = b[0]["end"].as_f64().unwrap_or(0.0) - b[0]["start"].as_f64().unwrap_or(0.0);
    assert!(shown > 40 && (cps - shown as f64 / secs).abs() < 0.1, "{cps}: {}", b[0]);
}

/// Split on a detached caption splits its own text: "a b c d" at word 2 → "a b" / "c d", both
/// still its own text. A detached caption over a single word can't be split, and captions.info
/// says so (the panel offers Split only when it works).
#[test]
fn splitting_a_detached_caption_splits_its_own_text() {
    let mut s = classic();
    import(&mut s, "split", &[("one two three four", 1.0, 3.0), ("solo", 4.0, 5.0)]);
    let c = captions(&s);
    s.execute("captions.editText", json!({"layer": c[0].id.0, "text": "a b c d"})).unwrap();
    s.execute("captions.editText", json!({"layer": c[1].id.0, "text": "x y z"})).unwrap();
    assert!(captions(&s).iter().all(detached));
    let b = blocks(&mut s);
    assert_eq!(b[0]["canSplit"], json!(true), "{}", b[0]);
    assert_eq!(b[1]["canSplit"], json!(false), "{}", b[1]);
    s.execute("captions.split", json!({"layer": c[0].id.0, "at": 2})).unwrap();
    let c = captions(&s);
    let t: Vec<String> = c.iter().map(|l| flat(&text(l))).collect();
    assert_eq!(t, ["a b", "c d", "x y z"]);
    assert!(c.iter().all(detached));
    assert!(s.execute("captions.split", json!({"layer": c[2].id.0, "at": 1})).is_err());
    // One undo step.
    assert!(s.undo());
    assert_eq!(captions(&s).iter().map(|l| flat(&text(l))).collect::<Vec<_>>(), ["a b c d", "x y z"]);
}

/// Merging with a detached caption keeps both texts: joined, and still detached.
#[test]
fn merging_with_a_detached_caption_keeps_both_texts() {
    let mut s = classic();
    import(&mut s, "merge", &[("one two", 1.0, 2.0), ("three four", 2.2, 3.0)]);
    let c = captions(&s);
    s.execute("captions.editText", json!({"layer": c[1].id.0, "text": "x y z"})).unwrap();
    s.execute("captions.merge", json!({"layers": [c[0].id.0, c[1].id.0]})).unwrap();
    let c = captions(&s);
    assert_eq!(c.iter().map(|l| flat(&text(l))).collect::<Vec<_>>(), ["one two x y z"]);
    assert!(detached(&c[0]));
}

// ----------------------------------------------------------------

fn own_text_of(l: &Layer) -> Option<String> {
    l.caption.as_ref().and_then(|m| m.own_text.clone())
}

/// Detach caption `layer` with `text` (as a caption with no transcript to write into does).
fn detach(s: &mut Session, layer: u64, text: &str) {
    let cid = s.active_comp_id().unwrap();
    s.edit("Detach", None, |p, _| Ok(effectcraft_captions::sync::detach(p, cid, effectcraft_project::LayerId(layer), text))).unwrap();
}

/// A retype in another script keeps its words (Cyrillic: the case of each typed word, a capital
/// after a sentence end), emoji go through untouched, and a script without spaces is one word.
#[test]
fn review_a_retype_in_another_script_or_with_emoji_follows_the_track() {
    let (mut s, item) = talk();
    upper(&mut s);
    let second = captions(&s)[1].id.0;
    let typed = "сегодня мы говорим о реках. и озёрах.";
    let r = s.execute("captions.editText", json!({"layer": second, "text": typed})).unwrap();
    assert_eq!(r["detached"], json!(false), "{r}");
    assert_eq!(transcript(&s, item).get(4..).map(<[String]>::to_vec).unwrap_or_default(), ["Сегодня", "мы", "говорим", "о", "реках.", "И", "озёрах."]);
    assert_eq!(flat(&text(&captions(&s)[1])), typed.to_uppercase());
    let first = captions(&s)[0].id.0;
    let emoji = "👍🏽 great 👨‍👩‍👧 job, everyone! 🎉";
    let r = s.execute("captions.editText", json!({"layer": first, "text": emoji})).unwrap();
    assert_eq!(r["detached"], json!(false), "{r}");
    assert_eq!(flat(&text(&captions(&s)[0])), emoji.to_uppercase());
    let r = s.execute("captions.editText", json!({"layer": first, "text": "今日は川について話します"})).unwrap();
    assert_eq!(r["detached"], json!(false), "{r}");
    assert_eq!(flat(&text(&captions(&s)[0])), "今日は川について話します");
    // A detached caption of emoji (over the seven Cyrillic words) splits on its words.
    let second = captions(&s)[1].id.0;
    detach(&mut s, second, "👍🏽 👨‍👩‍👧 🎉 ok");
    s.execute("captions.split", json!({"layer": second, "at": 2})).unwrap();
    let t: Vec<String> = captions(&s).iter().skip(1).map(|l| flat(&text(l))).collect();
    assert_eq!(t, ["👍🏽 👨‍👩‍👧", "🎉 OK"]);
}

/// A retype to nothing detaches the caption with no text (as in earlier versions); one undo brings the
/// words back, attached.
#[test]
fn review_a_retype_to_nothing_detaches_and_undo_restores() {
    let (mut s, item) = talk();
    let second = captions(&s)[1].id.0;
    let r = s.execute("captions.editText", json!({"layer": second, "text": "   "})).unwrap();
    assert_eq!(r["detached"], json!(true), "{r}");
    assert_eq!(flat(&text(&captions(&s)[1])), "");
    assert_eq!(transcript(&s, item).len(), WORDS.len(), "the transcript keeps its words");
    assert!(s.undo());
    let c = captions(&s);
    assert!(!detached(&c[1]) && own_text_of(&c[1]).is_none());
    assert_eq!(flat(&text(&c[1])), "Today we talk about rivers.");
}

/// The Transcript menu's "Split in the middle" sent `at` = the shown words / 2, the speaker's name
/// counted: on "Ana: alpha beta" (detached) that is the name's own word and the split failed,
/// though `canSplit` said yes. `captions.info` now says where the middle is (`splitAt`): the
/// middle of the caption's own words, attached or not.
#[test]
fn review_split_in_the_middle_of_a_named_caption() {
    let (mut s, item) = talk();
    s.execute("captions.setSpeaker", json!({"words": {"item": item, "from": 0.0, "to": 3.0}, "speaker": 1})).unwrap();
    s.execute("captions.setSpeakerOptions", json!({"label": "prefix"})).unwrap();
    s.execute("captions.renameSpeaker", json!({"speaker": 1, "name": "Ana"})).unwrap();
    // Attached: "Ana: Welcome to the show." splits between "to" and "the".
    let first = captions(&s)[0].id.0;
    let b = blocks(&mut s);
    assert_eq!(b[0]["splitAt"], json!(3), "{}", b[0]);
    s.execute("captions.split", json!({"layer": first, "at": 3})).unwrap();
    assert_eq!(flat(&text(&captions(&s)[0])), "Ana: Welcome to");
    assert!(s.undo());
    // Detached with two words of its own: the menu's middle splits it.
    detach(&mut s, first, "alpha beta");
    let b = blocks(&mut s);
    let shown = b[0]["text"].as_str().unwrap_or("").to_string();
    assert_eq!(flat(&shown), "Ana: alpha beta");
    assert_eq!(b[0]["canSplit"], json!(true), "{}", b[0]);
    let at = b[0]["splitAt"].as_u64().unwrap_or(shown.split_whitespace().count() as u64 / 2);
    s.execute("captions.split", json!({"layer": first, "at": at})).unwrap();
    let t: Vec<String> = captions(&s).iter().take(2).map(|l| flat(&text(l))).collect();
    assert_eq!(t, ["Ana: alpha", "beta"]);
    // "Ana: Welcome" (one word of its own) can't be split.
    assert!(s.undo());
    s.execute("captions.reattach", json!({"layers": [first]})).unwrap();
    s.execute("captions.split", json!({"layer": first, "at": 2})).unwrap();
    let b = blocks(&mut s);
    assert_eq!(flat(b[0]["text"].as_str().unwrap_or("")), "Ana: Welcome");
    assert_eq!((b[0]["canSplit"].clone(), b[0]["splitAt"].clone()), (json!(false), Value::Null), "{}", b[0]);
}

/// Merging an attached caption with a detached one keeps both texts in either order, and one
/// undo brings both captions back as they were.
#[test]
fn review_merging_attached_and_detached_either_way_is_one_undo_step() {
    for detached_first in [false, true] {
        let (mut s, _) = talk();
        let c = captions(&s);
        let (a, b) = (c[0].id.0, c[1].id.0);
        let before: Vec<String> = c.iter().map(|l| flat(&text(l))).collect();
        detach(&mut s, if detached_first { a } else { b }, "typed words here");
        let shown: Vec<String> = captions(&s).iter().map(|l| flat(&text(l))).collect();
        let undo = s.history.undo.len();
        s.execute("captions.merge", json!({"layers": [a, b]})).unwrap();
        assert_eq!(s.history.undo.len(), undo + 1, "one undo step");
        let c = captions(&s);
        assert_eq!(c.len(), 1);
        assert_eq!(flat(&text(&c[0])), format!("{} {}", shown[0], shown[1]));
        assert!(detached(&c[0]));
        assert!(s.undo());
        let c = captions(&s);
        assert_eq!(c.iter().map(|l| flat(&text(l))).collect::<Vec<_>>(), shown);
        assert_eq!(c.iter().map(detached).collect::<Vec<_>>(), [detached_first, !detached_first]);
        assert!(s.undo());
        assert_eq!(captions(&s).iter().map(|l| flat(&text(l))).collect::<Vec<_>>(), before);
    }
}

/// `own_text` is saved only on a detached caption (a project without one saves as before), loads
/// from a file without it, and undo / redo of a retype restore it.
#[test]
fn review_own_text_is_saved_only_when_detached_and_follows_undo() {
    let mut s = classic();
    import(&mut s, "own", &[("one two", 1.0, 3.0), ("three four", 4.0, 6.0)]);
    let json = serde_json::to_string(&s.project).unwrap();
    assert!(!json.contains("ownText"), "no own text before an edit");
    let l = captions(&s)[0].id.0;
    s.execute("captions.editText", json!({"layer": l, "text": "x y z"})).unwrap();
    s.execute("captions.editText", json!({"layer": l, "text": "p q"})).unwrap();
    assert_eq!(own_text_of(&captions(&s)[0]).as_deref(), Some("p q"));
    let json = serde_json::to_string(&s.project).unwrap();
    assert!(json.contains("\"ownText\":\"p q\""));
    // An older file (no ownText) loads; the detached caption reads its text from the layer.
    let old = json.replace(",\"ownText\":\"p q\"", "");
    assert!(!old.contains("ownText"));
    let p: effectcraft_project::Project = serde_json::from_str(&old).unwrap();
    let cid = s.active_comp_id().unwrap();
    let back = p.comp(cid).and_then(|c| c.layer(effectcraft_project::LayerId(l))).and_then(|x| x.caption.clone()).unwrap();
    assert!(back.own_text.is_none() && back.overrides.contains(&Field::Text));
    assert!(s.undo());
    assert_eq!(own_text_of(&captions(&s)[0]).as_deref(), Some("x y z"));
    assert_eq!(flat(&text(&captions(&s)[0])), "x y z");
    assert!(s.redo());
    assert_eq!(own_text_of(&captions(&s)[0]).as_deref(), Some("p q"));
    assert_eq!(flat(&text(&captions(&s)[0])), "p q");
}

/// An edit that no longer fits one page spreads over the captions after it; the split that
/// follows it (Ctrl+Enter after the edit: `at` counts the typed words) cuts there, in the caption
/// that now holds the word (`tokens_on`).
#[test]
fn review_a_split_after_an_edit_that_spread_over_pages_cuts_at_the_typed_word() {
    let (mut s, _) = talk();
    s.execute("captions.setRules", json!({"maxChars": 20})).unwrap();
    let first = captions(&s)[0].id.0;
    let typed = "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen";
    s.execute("captions.editText", json!({"layer": first, "text": typed})).unwrap();
    let n = captions(&s)[0].id.0;
    assert_eq!(n, first);
    assert!(flat(&text(&captions(&s)[0])).split(' ').count() < 12, "the edit spread over pages");
    s.execute("captions.split", json!({"layer": first, "at": 12})).unwrap();
    let t: Vec<String> = captions(&s).iter().map(|l| flat(&text(l))).collect();
    let k = t.iter().position(|x| x.starts_with("thirteen")).unwrap_or_else(|| panic!("{t:?}"));
    assert!(k > 0 && t[k - 1].ends_with("twelve"), "{t:?}");
}

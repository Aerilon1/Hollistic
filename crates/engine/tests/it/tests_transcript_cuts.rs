//! text-based editing from the Transcript (`edit.cutWords`: Cut from video, Keep
//! only this), Find highlights (`captions.findHighlights`) and a highlight sent to a new sequence
//! (`edit.rangeToSequence`). Hollistic: the Transcript panel's words (`transcript.words`), and all
//! of it without a caption track (the clips' own transcripts).

use std::sync::Arc;

use effectcraft_project::{Footage, FootageKind, ItemId, Layer};
use effectcraft_time::{FrameRate, Tick};
use serde_json::{Value, json};

use effectcraft_engine::Session;

struct Media;
impl effectcraft_engine::Importer for Media {
    fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
        let (kind, video, secs) = if path.ends_with(".wav") { (FootageKind::Audio, false, 120.0) } else { (FootageKind::Video, true, 12.0) };
        Ok(Footage {
            path: path.to_string(),
            kind,
            width: 64,
            height: 36,
            frame_rate: FrameRate::FPS_30,
            duration: Tick::from_seconds_f64(secs),
            has_video: video,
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
    ("Thanks", 4.0, 4.4),
    ("for", 4.45, 4.6),
    ("watching.", 4.65, 5.2),
];

/// A sequence with `talk.mp4` (transcribed: `WORDS`) at 0 s and a Long caption track; its item.
fn talk() -> (Session, u64) {
    let (mut s, item) = talk_without_captions();
    s.execute("captions.addTrack", json!({"mode": "long"})).unwrap();
    (s, item)
}

/// Hollistic: [`talk`] without captions: only the clip's transcript.
fn talk_without_captions() -> (Session, u64) {
    let mut s = Session { importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Master", "width": 1920, "height": 1080, "frameRate": 30, "duration": 30})).unwrap();
    let item = s.execute("file.import", json!({"paths": ["/m/text-cut.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    let words: Vec<Value> = WORDS.iter().map(|(w, a, b)| json!({"text": w, "start": a, "end": b})).collect();
    s.execute("captions.setTranscript", json!({"item": item, "words": words, "covered": [[0, 12]]})).unwrap();
    s.execute("clip.add", json!({"item": item, "lane": 0, "time": 0})).unwrap();
    (s, item)
}

/// Hollistic: whether the active sequence has no caption track.
fn no_captions(s: &Session) -> bool {
    s.active_comp().unwrap().captions.as_ref().is_none_or(|c| c.tracks.is_empty())
}

/// Hollistic: every paragraph's text of `transcript.words`, joined.
fn listed_text(s: &mut Session) -> String {
    let r = s.execute("transcript.words", json!({"text": true})).unwrap();
    r["paragraphs"].as_array().unwrap().iter().map(|p| p["text"].as_str().unwrap().to_string()).collect::<Vec<_>>().join(" ")
}

/// The words target of `WORDS[a..=b]` (media starts, as the Transcript's selection sends it).
fn target(item: u64, a: usize, b: usize) -> Value {
    json!({"source": {"footage": {"item": item, "track": 0}}, "from": WORDS[a].1, "to": WORDS[b].1})
}

/// The comp's clips from `item`, by in point.
fn pieces(s: &Session, item: u64) -> Vec<Layer> {
    let mut v: Vec<Layer> = s.active_comp().unwrap().layers.iter().filter(|l| l.source.item() == Some(ItemId(item))).cloned().collect();
    v.sort_by_key(|l| (l.in_point, l.id));
    v
}

/// The media seconds a clip plays.
fn media(l: &Layer) -> (f64, f64) {
    (l.layer_time(l.in_point).seconds(), l.layer_time(l.out_point).seconds())
}

/// The captions' words as the Transcript shows them: (text, comp start).
fn caption_words(s: &mut Session) -> Vec<(String, f64)> {
    let info = s.execute("captions.info", json!({})).unwrap();
    info["tracks"][0]["blocks"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|b| b["layer"].is_u64())
        .flat_map(|b| b["words"].as_array().cloned().unwrap_or_default())
        .map(|w| (w["text"].as_str().unwrap().to_string(), w["start"].as_f64().unwrap()))
        .collect()
}

fn near(a: f64, b: f64) -> bool {
    (a - b).abs() < 0.04
}

#[test]
fn keep_only_leaves_exactly_the_selected_words_media_and_the_captions_follow() {
    let (mut s, item) = talk();
    let undo = s.history.undo.len();
    let r = s.execute("edit.cutWords", json!({"words": target(item, 4, 8), "keep": true})).unwrap();
    assert_eq!(r["words"], 5, "{r}");
    assert_eq!(s.history.undo.len(), undo + 1, "one undo step");
    let p = pieces(&s, item);
    assert!(!p.is_empty());
    for l in &p {
        let (a, b) = media(l);
        // All of `Today … rivers.` (1.8-3.4 s) and a breath either side, none of `show.` (ends
        // 1.4 s) or `Thanks` (starts 4.0 s).
        assert!(a > 1.4 && a <= 1.8 && (3.4..4.0).contains(&b), "only `Today … rivers.` is left: {a} {b}");
        assert!(near(l.in_point.seconds(), 0.0), "closed up to the start: {}", l.in_point.seconds());
    }
    let words = caption_words(&mut s);
    let texts: Vec<&str> = words.iter().map(|w| w.0.as_str()).collect();
    assert_eq!(texts, ["Today", "we", "talk", "about", "rivers."], "the captions are the kept words");
    let a = media(&p[0]).0;
    assert!(near(words[0].1, 1.8 - a) && near(words[4].1, 2.95 - a), "on their words: {words:?}");
    s.execute("edit.undo", json!({})).unwrap();
    assert!(pieces(&s, item).iter().all(|l| near(media(l).0, 0.0) && near(media(l).1, 12.0)), "undo puts the clip back");
}

#[test]
fn cut_removes_the_selected_words_and_the_rest_closes_up() {
    let (mut s, item) = talk();
    let r = s.execute("edit.cutWords", json!({"words": [target(item, 1, 2)]})).unwrap();
    assert_eq!((r["words"].as_u64(), r["cuts"].as_u64()), (Some(2), Some(1)), "{r}");
    let words = caption_words(&mut s);
    let texts: Vec<&str> = words.iter().map(|w| w.0.as_str()).collect();
    assert_eq!(texts.first().copied(), Some("Welcome"));
    assert!(!texts.contains(&"to") && texts.get(1) == Some(&"show."), "`to the` cut: {texts:?}");
    // [0.65, 0.9] and half the pauses either side, [0.625, 0.925], to whole frames inside it:
    // [19, 27] frames, 0.267 s.
    let show = words.iter().find(|w| w.0 == "show.").unwrap().1;
    assert!(near(show, 0.95 - 0.2667), "the next word moved up by the cut: {show}");
    // The pieces either side play the media up to and after the words.
    let p = pieces(&s, item);
    assert!(p.iter().any(|l| near(media(l).1, 0.6333)) && p.iter().any(|l| near(media(l).0, 0.9)), "{:?}", p.iter().map(media).collect::<Vec<_>>());
}

#[test]
fn the_same_take_used_twice_cuts_only_the_use_the_selection_is_in() {
    let (mut s, item) = talk();
    s.execute("clip.add", json!({"item": item, "lane": 0, "time": 15})).unwrap();
    let r = s.execute("edit.cutWords", json!({"words": target(item, 9, 11), "at": [19.0, 20.2]})).unwrap();
    assert_eq!(r["words"], 3, "the one use: {r}");
    let p = pieces(&s, item);
    let first: Vec<&Layer> = p.iter().filter(|l| l.in_point.seconds() < 12.5).collect();
    assert!(first.iter().all(|l| near(media(l).0, 0.0) && near(media(l).1, 12.0)), "the first use is untouched");
    assert!(p.iter().any(|l| l.in_point.seconds() > 14.0 && media(l).1 > 3.4 && media(l).1 <= 4.0), "the second lost `Thanks for watching.`");
}

#[test]
fn bad_words_are_refused_and_change_nothing() {
    let (mut s, item) = talk();
    let undo = s.history.undo.len();
    for p in [
        json!({}),
        json!({"words": []}),
        json!({"words": {"source": {"footage": {"item": item, "track": 0}}, "from": 9.0, "to": 1.0}}),
        json!({"words": {"source": {"footage": {"item": item, "track": 0}}, "from": 7.0, "to": 8.0}}),
        json!({"words": target(item, 0, 1), "at": [3.0]}),
        json!({"words": target(item, 0, 1), "join": "sideways"}),
    ] {
        assert!(s.execute("edit.cutWords", p.clone()).is_err(), "{p}");
    }
    assert_eq!(s.history.undo.len(), undo);
}

/// A long talk for Find highlights: dull sentences around one strong stretch (numbers, names,
/// faster, louder); the strong stretch's seconds.
fn long_talk() -> (Session, u64, (f64, f64)) {
    let (mut s, item, strong) = long_talk_without_captions();
    s.execute("captions.addTrack", json!({"mode": "long"})).unwrap();
    (s, item, strong)
}

/// Hollistic: [`long_talk`] without captions.
fn long_talk_without_captions() -> (Session, u64, (f64, f64)) {
    let mut s = Session { importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Master", "width": 1920, "height": 1080, "frameRate": 30, "duration": 200})).unwrap();
    let item = s.execute("file.import", json!({"paths": ["/m/highlights.wav"]})).unwrap()["items"][0].as_u64().unwrap();
    let mut words = vec![];
    let mut t = 0.0;
    let mut say = |words: &mut Vec<Value>, text: &str, n: usize, len: f64, gap: f64| {
        for _ in 0..n {
            for w in text.split_whitespace() {
                words.push(json!({"text": w, "start": t, "end": t + len}));
                t += len + gap;
            }
            t += 0.6;
        }
    };
    let dull = "and so we went over there and it was fine i guess.";
    say(&mut words, dull, 4, 0.4, 0.35);
    let a = words.len();
    say(&mut words, "In 1969 Neil Armstrong walked on the Moon while 400000 engineers in Houston held their breath.", 4, 0.28, 0.06);
    let b = words.len() - 1;
    say(&mut words, dull, 5, 0.4, 0.35);
    let strong = (words[a]["start"].as_f64().unwrap(), words[b]["end"].as_f64().unwrap());
    s.execute("captions.setTranscript", json!({"item": item, "words": words, "covered": [[0, 120]]})).unwrap();
    s.execute("clip.add", json!({"item": item, "lane": 0, "time": 0})).unwrap();
    (s, item, strong)
}

#[test]
fn find_highlights_ranks_the_strong_stretch_first_and_sends_it_to_a_new_sequence() {
    let (mut s, item, strong) = long_talk();
    let master = s.active_comp_id().unwrap();
    let r = s.execute("captions.findHighlights", json!({"count": 3})).unwrap();
    let h = r["highlights"].as_array().unwrap();
    assert!(!h.is_empty(), "{r}");
    let (a, b) = (h[0]["start"].as_f64().unwrap(), h[0]["end"].as_f64().unwrap());
    assert!(a >= strong.0 - 0.01 && b <= strong.1 + 0.01 && b - a >= 15.0, "the strong stretch first: {a} {b} vs {strong:?}");
    assert!(h[0]["text"].as_str().unwrap().starts_with("In 1969"), "{}", h[0]["text"]);
    // Send it to a new sequence: a copy cut to the range, opened; the source untouched; one step.
    let undo = s.history.undo.len();
    let r = s.execute("edit.rangeToSequence", json!({"start": a, "end": b})).unwrap();
    let copy = ItemId(r["sequence"].as_u64().unwrap());
    assert_eq!(s.active_comp_id(), Some(copy));
    assert_eq!(s.history.undo.len(), undo + 1, "one undo step");
    let c = s.project.comp(copy).unwrap();
    let len = c.frame_rate.snap(Tick::from_seconds_f64(b)) - c.frame_rate.snap(Tick::from_seconds_f64(a));
    assert_eq!(c.duration, len);
    let clips: Vec<&Layer> = c.layers.iter().filter(|l| l.source.item() == Some(ItemId(item))).collect();
    assert!(!clips.is_empty());
    for l in &clips {
        let (ma, mb) = media(l);
        assert!(near(ma, a) && near(mb, b) && near(l.in_point.seconds(), 0.0), "just that range: {ma} {mb} at {}", l.in_point.seconds());
    }
    let orig = s.project.comp(master).unwrap();
    assert!(orig.layers.iter().filter(|l| l.source.item() == Some(ItemId(item))).all(|l| near(media(l).0, 0.0)), "the source sequence is untouched");
    s.execute("edit.undo", json!({})).unwrap();
    assert!(s.project.comp(copy).is_none(), "undo takes the copy back");
}

#[test]
fn a_range_sequence_cuts_locked_tracks_too_and_keeps_them_locked() {
    let (mut s, item) = talk();
    let wav = s.execute("file.import", json!({"paths": ["/m/text-cut-music.wav"]})).unwrap()["items"][0].as_u64().unwrap();
    s.execute("clip.add", json!({"item": wav, "lane": 1, "time": 0})).unwrap();
    s.execute("tracks.set", json!({"audio": true, "index": 1, "locked": true})).unwrap();
    let r = s.execute("edit.rangeToSequence", json!({"start": 1.8, "end": 3.4})).unwrap();
    let c = s.project.comp(ItemId(r["sequence"].as_u64().unwrap())).unwrap();
    let music: Vec<&Layer> = c.layers.iter().filter(|l| l.source.item() == Some(ItemId(wav))).collect();
    assert_eq!(music.len(), 1);
    assert!(near(media(music[0]).0, 1.8) && near(media(music[0]).1, 3.4), "{:?}", media(music[0]));
    assert!(c.edit.as_ref().unwrap().audio_tracks[1].locked && music[0].switches.locked, "locked again");
    assert!(c.layers.iter().filter(|l| l.source.item() == Some(ItemId(item))).all(|l| near(media(l).0, 1.8)));
    assert!(s.execute("edit.rangeToSequence", json!({"start": 5.0, "end": 5.0})).is_err());
}

/// Words that touch (no pause between them, as fast speech is often transcribed)
/// leave no sliver of a cut word: whole frames would keep the first frame of `to` (its midpoint
/// cut), and the cut-word rule kept such a word on the captions.
#[test]
fn cutting_words_that_touch_their_neighbours_leaves_no_sliver_on_the_captions() {
    let mut s = Session { importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Master", "width": 1920, "height": 1080, "frameRate": 30, "duration": 30})).unwrap();
    let item = s.execute("file.import", json!({"paths": ["/m/text-cut-touch.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    // Off the frame grid (30 fps: 0.65 s is frame 19.5), no pauses.
    let touch: &[(&str, f64, f64)] = &[("Welcome", 0.2, 0.65), ("to", 0.65, 0.81), ("the", 0.81, 0.95), ("show.", 0.95, 1.4), ("Bye.", 1.6, 2.0)];
    let words: Vec<Value> = touch.iter().map(|(w, a, b)| json!({"text": w, "start": a, "end": b})).collect();
    s.execute("captions.setTranscript", json!({"item": item, "words": words, "covered": [[0, 12]]})).unwrap();
    s.execute("clip.add", json!({"item": item, "lane": 0, "time": 0})).unwrap();
    s.execute("captions.addTrack", json!({"mode": "long"})).unwrap();
    s.execute("edit.cutWords", json!({"words": {"source": {"footage": {"item": item, "track": 0}}, "from": 0.65, "to": 0.81}})).unwrap();
    let texts: Vec<String> = caption_words(&mut s).into_iter().map(|w| w.0).collect();
    assert_eq!(texts, ["Welcome", "show.", "Bye."], "`to the` are gone from the captions");
    // No piece plays a frame of `to the` (0.65-0.95 s of the media)'s middle.
    for l in pieces(&s, item) {
        let (a, b) = media(&l);
        assert!(b <= 0.7 || a >= 0.9, "a piece plays part of the cut words: {a} {b}");
    }
}

/// A picture linked to the words' sound on a locked track: cutting only the sound
/// would slide it out of sync with the picture, so the cut is refused and nothing changes.
#[test]
fn words_whose_linked_picture_is_locked_are_not_cut_out_of_sync() {
    let (mut s, item) = talk();
    let clip = pieces(&s, item)[0].id.0;
    s.execute("clip.detachAudio", json!({"layers": [clip], "keepLink": true})).unwrap();
    assert_eq!(pieces(&s, item).len(), 2, "picture and sound, linked");
    s.execute("tracks.set", json!({"audio": false, "index": 0, "locked": true})).unwrap();
    let undo = s.history.undo.len();
    let before: Vec<(f64, f64, f64)> = pieces(&s, item).iter().map(|l| (l.in_point.seconds(), media(l).0, media(l).1)).collect();
    let r = s.execute("edit.cutWords", json!({"words": target(item, 1, 2)}));
    let after: Vec<(f64, f64, f64)> = pieces(&s, item).iter().map(|l| (l.in_point.seconds(), media(l).0, media(l).1)).collect();
    assert!(r.is_err(), "refused: {r:?} {after:?}");
    assert_eq!((s.history.undo.len(), after), (undo, before), "nothing changed");
}

/// Only the clip that was locked itself comes out locked, not a lookalike (the same take).
#[test]
fn a_range_sequence_locks_only_the_clips_that_were_locked() {
    let (mut s, item) = talk();
    s.execute("clip.add", json!({"item": item, "lane": 1, "time": 0})).unwrap();
    let ids: Vec<u64> = s.active_comp().unwrap().layers.iter().filter(|l| l.source.item() == Some(ItemId(item))).map(|l| l.id.0).collect();
    assert_eq!(ids.len(), 2, "{ids:?}");
    let first = *ids.iter().min().unwrap();
    s.execute("layer.setSwitch", json!({"layers": [first], "switch": "lock", "value": true})).unwrap();
    let r = s.execute("edit.rangeToSequence", json!({"start": 1.8, "end": 3.4})).unwrap();
    let c = s.project.comp(ItemId(r["sequence"].as_u64().unwrap())).unwrap();
    let uses: Vec<&Layer> = c.layers.iter().filter(|l| l.source.item() == Some(ItemId(item))).collect();
    assert_eq!(uses.len(), 2);
    assert_eq!(uses.iter().filter(|l| l.switches.locked).count(), 1, "one use was locked, one not");
    assert!(uses.iter().all(|l| !l.comment.contains('\u{1}')), "the temporary mark is gone");
}

/// A user's comment that starts with a control character (the first fix's mark)
/// stays as it was, and its clip stays unlocked.
#[test]
fn a_range_sequence_keeps_a_comment_that_starts_with_a_control_character() {
    let (mut s, item) = talk();
    s.execute("clip.add", json!({"item": item, "lane": 1, "time": 0})).unwrap();
    let mut ids: Vec<u64> = s.active_comp().unwrap().layers.iter().filter(|l| l.source.item() == Some(ItemId(item))).map(|l| l.id.0).collect();
    ids.sort_unstable();
    assert_eq!(ids.len(), 2, "{ids:?}");
    s.execute("layer.setSwitch", json!({"layers": [ids[0]], "switch": "lock", "value": true})).unwrap();
    s.execute("layer.setComment", json!({"layers": [ids[1]], "comment": "\u{1}mine"})).unwrap();
    let r = s.execute("edit.rangeToSequence", json!({"start": 1.8, "end": 3.4})).unwrap();
    let c = s.project.comp(ItemId(r["sequence"].as_u64().unwrap())).unwrap();
    let uses: Vec<(&str, bool)> = c.layers.iter().filter(|l| l.source.item() == Some(ItemId(item))).map(|l| (l.comment.as_str(), l.switches.locked)).collect();
    assert_eq!(uses.len(), 2, "{uses:?}");
    assert!(uses.contains(&("", true)) && uses.contains(&("\u{1}mine", false)), "{uses:?}");
}

/// With a low undo-levels limit (the sub-steps can't be folded into one), undo still
/// goes back to the project before the command, never to a half-made copy.
#[test]
fn a_range_sequence_is_one_undo_step_at_a_low_undo_limit() {
    let (mut s, item) = talk();
    s.execute("clip.add", json!({"item": item, "lane": 1, "time": 0})).unwrap();
    let first = s.active_comp().unwrap().layers.iter().filter(|l| l.source.item() == Some(ItemId(item))).map(|l| l.id.0).min().unwrap();
    s.execute("layer.setSwitch", json!({"layers": [first], "switch": "lock", "value": true})).unwrap();
    s.prefs.general.undo_levels = 2;
    let before = s.project.clone();
    let r = s.execute("edit.rangeToSequence", json!({"start": 1.8, "end": 3.4})).unwrap();
    let copy = ItemId(r["sequence"].as_u64().unwrap());
    let half_made = |p: &effectcraft_project::Project| p.comps().any(|(_, c)| c.layers.iter().any(|l| l.comment.starts_with('\u{1}')));
    assert!(s.history.undo.iter().all(|(_, p)| !half_made(p)), "no undo state has a marked clip");
    s.execute("edit.undo", json!({})).unwrap();
    assert!(Arc::ptr_eq(&s.project, &before), "one undo is the project before the command");
    assert!(s.project.comp(copy).is_none());
}

/// Hollistic: the Transcript panel's words are the clips' own transcripts, in paragraphs, with no
/// caption track; a clip with sound and no transcript is listed to be transcribed.
#[test]
fn the_clips_words_are_listed_without_captions() {
    let (mut s, item) = talk_without_captions();
    assert!(no_captions(&s));
    let r = s.execute("transcript.words", json!({})).unwrap();
    assert_eq!((r["words"].as_u64(), r["clips"].as_u64()), (Some(WORDS.len() as u64), Some(1)), "{r}");
    assert_eq!(r["untranscribed"], json!([]));
    let p = &r["paragraphs"][0];
    assert_eq!(p["source"], json!({"footage": {"item": item, "track": 0}}));
    assert_eq!((p["words"][0]["text"].as_str(), p["words"][0]["media"].as_f64()), (Some("Welcome"), Some(0.2)));
    assert_eq!(listed_text(&mut s), "Welcome to the show. Today we talk about rivers. Thanks for watching.");
    // Another clip, not transcribed: listed, and its words are none yet.
    let other = s.execute("file.import", json!({"paths": ["/m/text-cut-other.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    let clip = s.execute("clip.add", json!({"item": other, "lane": 0, "time": 15})).unwrap()["layer"].as_u64().unwrap();
    let r = s.execute("transcript.words", json!({})).unwrap();
    assert_eq!((r["clips"].as_u64(), r["untranscribed"].clone()), (Some(2), json!([clip])), "{r}");
    assert!(no_captions(&s), "listing makes no captions");
}

/// Hollistic: Cut from video without a caption track cuts the media under the words named as
/// `transcript.words` lists them; the list follows; no captions are made. A caption track that
/// isn't there is refused.
#[test]
fn words_are_cut_without_captions() {
    let (mut s, item) = talk_without_captions();
    let r = s.execute("transcript.words", json!({})).unwrap();
    let p = &r["paragraphs"][0];
    let undo = s.history.undo.len();
    let cut = s.execute("edit.cutWords", json!({"words": {"source": p["source"], "from": p["words"][1]["media"], "to": p["words"][2]["media"]}})).unwrap();
    assert_eq!(cut["words"], 2, "{cut}");
    assert_eq!(s.history.undo.len(), undo + 1, "one undo step");
    assert_eq!(listed_text(&mut s), "Welcome show. Today we talk about rivers. Thanks for watching.");
    assert!(no_captions(&s));
    // Keep only "Today … rivers.": the rest of the clip goes.
    s.execute("edit.undo", json!({})).unwrap();
    s.execute("edit.cutWords", json!({"words": target(item, 4, 8), "keep": true})).unwrap();
    assert_eq!(listed_text(&mut s), "Today we talk about rivers.");
    assert!(s.execute("edit.cutWords", json!({"track": 7, "words": target(item, 0, 0)})).is_err(), "no caption track 7");
}

/// Hollistic: Find highlights reads the clips' own transcripts when there are no captions.
#[test]
fn find_highlights_works_without_captions() {
    let (mut s, _, strong) = long_talk_without_captions();
    assert!(no_captions(&s));
    let r = s.execute("captions.findHighlights", json!({"count": 3})).unwrap();
    let h = &r["highlights"][0];
    let (a, b) = (h["start"].as_f64().unwrap(), h["end"].as_f64().unwrap());
    assert!(a >= strong.0 - 0.01 && b <= strong.1 + 0.01, "the strong stretch first: {a} {b} vs {strong:?}");
    assert!(r["track"].is_null(), "{r}");
}

/// Find highlights without `track` reads the speakers of the sequence's
/// caption track (Find Speakers): two people trading every word are not "one speaker's run", so the
/// top stretch scores lower than with no speakers; with `track` named it is the same as before.
#[test]
fn find_highlights_without_a_track_uses_the_caption_tracks_speakers() {
    use effectcraft_project::captions::SourceKey;
    let (mut s, item, _) = long_talk();
    let before = s.execute("captions.findHighlights", json!({"count": 1})).unwrap()["highlights"][0]["score"].as_f64().unwrap();
    let cid = s.active_comp_id().unwrap();
    // Media times of the words, from the clip's transcript: alternate the speaker word by word.
    let spans: Vec<(Tick, Tick)> = match &s.project.item(ItemId(item)).unwrap().kind {
        effectcraft_project::ItemKind::Footage(f) => f.transcripts.get(&0).expect("the clip's transcript").words.iter().map(|w| (w.start, w.end)).collect(),
        _ => panic!("footage"),
    };
    Arc::make_mut(&mut s.project).comp_mut(cid).unwrap().captions.as_mut().unwrap().tracks[0].edit_speaker_ids(
        SourceKey::Footage { item: ItemId(item), track: 0 },
        |m| {
            for (i, (a, b)) in spans.iter().enumerate() {
                m.insert(*a, (*b, 1 + (i % 2) as u32));
            }
        },
    );
    let after = s.execute("captions.findHighlights", json!({"count": 1})).unwrap()["highlights"][0]["score"].as_f64().unwrap();
    assert!(after < before - 0.05, "the speakers count without `track`: {before} -> {after}");
    let tid = s.active_comp().unwrap().captions.as_ref().unwrap().tracks[0].id;
    let named = s.execute("captions.findHighlights", json!({"count": 1, "track": tid})).unwrap();
    assert_eq!(named["highlights"][0]["score"].as_f64().unwrap(), after, "{named}");
}

/// with several caption tracks, Find highlights without `track`
/// takes the speakers of the one that has them for the clips the sequence plays: the first track
/// here only keeps ids of a clip since removed (Find Speakers leaves another run's sources alone).
#[test]
fn find_highlights_without_a_track_takes_the_speakers_of_the_clips_it_plays() {
    use effectcraft_project::captions::SourceKey;
    let (mut s, item, _) = long_talk();
    s.execute("captions.addTrack", json!({"mode": "long"})).unwrap();
    let before = s.execute("captions.findHighlights", json!({"count": 1})).unwrap()["highlights"][0]["score"].as_f64().unwrap();
    let cid = s.active_comp_id().unwrap();
    let spans: Vec<(Tick, Tick)> = match &s.project.item(ItemId(item)).unwrap().kind {
        effectcraft_project::ItemKind::Footage(f) => f.transcripts.get(&0).expect("the clip's transcript").words.iter().map(|w| (w.start, w.end)).collect(),
        _ => panic!("footage"),
    };
    let caps = Arc::make_mut(&mut s.project).comp_mut(cid).unwrap().captions.as_mut().unwrap();
    assert_eq!(caps.tracks.len(), 2);
    // Track 1: a removed clip's speakers. Track 2: this clip's, alternating word by word.
    caps.tracks[0].edit_speaker_ids(SourceKey::Footage { item: ItemId(item + 1000), track: 0 }, |m| {
        m.insert(Tick::ZERO, (Tick::from_seconds_f64(1.0), 1));
    });
    caps.tracks[1].edit_speaker_ids(SourceKey::Footage { item: ItemId(item), track: 0 }, |m| {
        for (i, (a, b)) in spans.iter().enumerate() {
            m.insert(*a, (*b, 1 + (i % 2) as u32));
        }
    });
    let after = s.execute("captions.findHighlights", json!({"count": 1})).unwrap()["highlights"][0]["score"].as_f64().unwrap();
    assert!(after < before - 0.05, "the played clip's speakers count: {before} -> {after}");
    let tid = s.active_comp().unwrap().captions.as_ref().unwrap().tracks[1].id;
    let named = s.execute("captions.findHighlights", json!({"count": 1, "track": tid})).unwrap();
    assert_eq!(named["highlights"][0]["score"].as_f64().unwrap(), after, "{named}");
}

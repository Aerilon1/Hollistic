//! Quote captions — quoted speech found in the transcript is shown whole in its own look
//! (tall condensed letters, one gradient), each word fading in and rising into place as spoken.

use std::sync::Arc;

use effectcraft_keyframe::Value as KV;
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
            duration: Tick::from_seconds_f64(12.0),
            has_video: true,
            has_audio: true,
            loop_count: 1,
            ..Default::default()
        })
    }
}

/// A story with a quote in it.
const WORDS: &[(&str, f64, f64)] = &[
    ("My", 0.2, 0.35),
    ("dad", 0.4, 0.6),
    ("told", 0.65, 0.85),
    ("me,", 0.9, 1.1),
    ("Never", 1.4, 1.7),
    ("trust", 1.75, 2.0),
    ("a", 2.05, 2.1),
    ("man", 2.15, 2.4),
    ("with", 2.45, 2.6),
    ("two", 2.65, 2.9),
    ("phones.", 2.95, 3.5),
    ("So", 4.0, 4.2),
    ("I", 4.25, 4.3),
    ("don't.", 4.35, 4.8),
];

const QUOTE: &str = "NEVER TRUST A MAN WITH TWO PHONES.";

fn session(w: u32, h: u32) -> Session {
    let mut s = Session { footage: Arc::new(Silent), importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Story", "width": w, "height": h, "frameRate": 30, "duration": 10})).unwrap();
    let item = s.execute("file.import", json!({"paths": ["/m/story.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    let words: Vec<Value> = WORDS.iter().map(|(w, a, b)| json!({"text": w, "start": a, "end": b})).collect();
    s.execute("captions.setTranscript", json!({"item": item, "words": words, "covered": [[0, 12]]})).unwrap();
    s.execute("clip.add", json!({"item": item, "lane": 0, "time": 0})).unwrap();
    s.execute("captions.addTrack", json!({"mode": "short"})).unwrap();
    // A new track finds no quotes until the rule is set.
    s.execute("captions.setRule", json!({"kind": "quotedSpeech", "theme": "quote-gradient"})).unwrap();
    s
}

fn captions(s: &Session) -> Vec<Layer> {
    let mut v: Vec<Layer> = s.active_comp().unwrap().layers.iter().filter(|l| l.caption.is_some()).cloned().collect();
    v.sort_by_key(|l| l.in_point);
    v
}

fn text(l: &Layer) -> String {
    effectcraft_captions::sync::layer_text(l).split_whitespace().collect::<Vec<_>>().join(" ")
}

fn quote_layer(s: &Session) -> Option<Layer> {
    captions(s).into_iter().find(|l| text(l) == QUOTE)
}

fn reveal_keys(l: &Layer) -> Vec<(f64, f64)> {
    let an = l.props.group("text/animators").unwrap();
    let g = an.groups().find(|g| g.name == "Caption Quote Reveal").unwrap();
    let sel = g.sub("selectors").unwrap().groups().next().unwrap();
    sel.get("start")
        .unwrap()
        .keys
        .iter()
        .map(|k| {
            let KV::Scalar(v) = k.value else { panic!("scalar") };
            (k.time.seconds(), v)
        })
        .collect()
}

fn gradient_name(l: &Layer) -> Option<String> {
    l.layer_styles().and_then(|g| g.sub("gradientOverlay")).map(|g| g.name.clone())
}

#[test]
fn a_quote_is_found_and_shown_whole_in_its_own_look() {
    let s = session(540, 960);
    let all: Vec<String> = captions(&s).iter().map(text).collect();
    assert!(all.contains(&QUOTE.to_string()), "{all:?}");
    // The words around it stay ordinary short captions.
    assert!(all.iter().any(|t| t.starts_with("MY DAD")), "{all:?}");
    let q = quote_layer(&s).unwrap();
    let KV::Text(doc) = &q.props.prop("text/sourceText").unwrap().value else { panic!("text") };
    assert_eq!(doc.font, "Bahnschrift");
    assert!(doc.variations.iter().any(|(t, v)| t == "wdth" && *v < 100.0), "condensed: {:?}", doc.variations);
    assert!(!doc.apply_stroke);
    assert_eq!(gradient_name(&q).as_deref(), Some("Quote Gradient"));
    // Each word steps the reveal on from its own start; the last one ends fully revealed.
    let keys = reveal_keys(&q);
    let layer0 = q.in_point.seconds();
    assert_eq!(keys.first().map(|k| k.1), Some(0.0));
    assert_eq!(keys.last().map(|k| k.1), Some(7.0));
    for (i, (_, a, _)) in WORDS[4..11].iter().enumerate() {
        // The word's own key (the one before it, of the same value, is the last word landing).
        let at = keys.iter().rev().find(|k| k.1 == i as f64).unwrap().0 + layer0;
        assert!((at - a).abs() < 0.04, "word {i} reveals at {at}, spoken at {a}");
    }
    // Not faded or popped in as a block.
    assert!(q.props.prop("transform/scale").unwrap().keys.is_empty());
    // The caption before it is gone when the quote starts.
    let before = captions(&s).into_iter().find(|l| text(l).starts_with("MY DAD")).unwrap();
    assert!(before.out_point <= q.in_point, "{:?} > {:?}", before.out_point, q.in_point);
    // No spoken-word highlight inside a quote.
    let an = q.props.group("text/animators").unwrap();
    assert!(an.groups().all(|g| g.name != "Caption Active Word"));
}

/// Pixels drawn (bright enough to see) and their colours.
fn drawn(img: &Image) -> Vec<(usize, [f32; 4])> {
    img.data.iter().enumerate().filter(|(_, p)| p[3] > 0.5 && (p[0] + p[1] + p[2]) > 1.2).map(|(i, p)| (i, *p)).collect()
}

#[test]
fn quote_words_appear_as_spoken_under_one_still_gradient() {
    let s = session(540, 960);
    let cid = s.active_comp_id().unwrap();
    let t = Tick::from_seconds_f64;
    // "Never" has risen into place; the rest isn't spoken yet.
    let early = s.render(cid, t(1.72), Default::default());
    let full = s.render(cid, t(3.4), Default::default());
    let (e, f) = (drawn(&early), drawn(&full));
    assert!(!e.is_empty(), "the first word shows");
    assert!(e.len() * 4 < f.len(), "only the first word shows: {} of {} pixels", e.len(), f.len());
    // Words still to come leave nothing on screen, not even a shadow.
    let w = early.width as usize;
    let right = |img: &Image, th: f32| img.data.iter().enumerate().filter(|(_, p)| p[3] > th).map(|(i, _)| i % w).max().unwrap_or(0);
    assert!(right(&early, 0.002) <= right(&early, 0.5) + 12, "ghost at x {} past {}", right(&early, 0.002), right(&early, 0.5));
    // Where "Never" is drawn, it has the colours it has once the whole quote is up: the
    // gradient's frame is the whole quote's from the start. (Colours, not coverage: edges are
    // antialiased a little differently while other glyphs are see-through.)
    let fm: std::collections::HashMap<usize, [f32; 4]> = f.iter().copied().collect();
    let colour = |p: &[f32; 4]| [p[0] / p[3], p[1] / p[3], p[2] / p[3]];
    let mut same = 0;
    for (i, c) in &e {
        // Solid inside pixels (an edge mixes in the shadow under it).
        if let Some(d) = fm.get(i).filter(|d| d[3] > 0.97 && c[3] > 0.97) {
            let (c, d) = (colour(c), colour(d));
            assert!((0..3).all(|k| (c[k] - d[k]).abs() < 0.02), "pixel {i}: {c:?} then {d:?}");
            same += 1;
        }
    }
    assert!(same * 3 > e.len(), "{same} of {}", e.len());
    // One gradient across the quote: its left end is whiter (more blue) than its right.
    let left = colour(&f.iter().min_by_key(|(i, _)| i % w).unwrap().1);
    let right = colour(&f.iter().max_by_key(|(i, _)| i % w).unwrap().1);
    // Its ends land on the quote's edges: the start colour at the left, the end colour at the right.
    assert!((left[2] - 0.878).abs() < 0.08 && (right[2] - 0.259).abs() < 0.08, "{left:?} → {right:?}");
}

#[test]
fn quotes_marked_by_hand_and_switched_off() {
    let mut s = session(540, 960);
    // Not a quote: the caption goes back to the track's look.
    let q = quote_layer(&s).unwrap();
    s.execute("captions.markQuote", json!({"layers": [q.id.0], "on": false})).unwrap();
    assert!(quote_layer(&s).is_none());
    let plain: Vec<Layer> = captions(&s).into_iter().filter(|l| text(l).starts_with("NEVER")).collect();
    assert!(plain.iter().all(|l| gradient_name(l).is_none()), "our gradient comes off");
    // Undo brings the quote back.
    s.execute("edit.undo", json!({})).unwrap();
    assert!(quote_layer(&s).is_some());
    // A caption shown as a quote by hand.
    let last = captions(&s).into_iter().find(|l| text(l).starts_with("SO")).unwrap();
    s.execute("captions.markQuote", json!({"layers": [last.id.0]})).unwrap();
    let r = s.execute("captions.info", json!({})).unwrap();
    let blocks = r["tracks"][0]["blocks"].as_array().unwrap();
    assert!(blocks.iter().any(|b| b["quote"] == true && b["text"] == "SO I DON'T."), "{blocks:?}");
    // Quotes off: no quote look, the words are ordinary captions.
    s.execute("captions.setQuote", json!({"auto": false})).unwrap();
    assert!(quote_layer(&s).is_none());
    assert!(captions(&s).iter().any(|l| text(l) == "SO I DON'T." && gradient_name(l).is_some()), "the hand mark still holds");
}

#[test]
fn the_quote_look_is_the_tracks() {
    let mut s = session(540, 960);
    s.execute("captions.setQuote", json!({"gradient": ["#ff0000", "#0000ff"], "angle": 90, "sizePx": 80, "revealFrames": 4})).unwrap();
    let q = quote_layer(&s).unwrap();
    let g = q.layer_styles().and_then(|g| g.sub("gradientOverlay")).unwrap();
    let KV::Gradient(gr) = &g.get("colors").unwrap().value else { panic!("gradient") };
    assert_eq!(gr.colors.first().unwrap().1, [1.0, 0.0, 0.0, 1.0]);
    assert_eq!(gr.colors.last().unwrap().1, [0.0, 0.0, 1.0, 1.0]);
    assert_eq!(g.get("angle").unwrap().value, KV::Scalar(90.0));
    let KV::Text(doc) = &q.props.prop("text/sourceText").unwrap().value else { panic!("text") };
    assert!((doc.size - 80.0).abs() < 0.5, "{}", doc.size);
    // Changing the gradient on one quote layer changes the track's.
    let mut l = q.clone();
    if let Some(KV::Gradient(gr)) =
        l.props.sub_mut(effectcraft_project::styles::GROUP).and_then(|g| g.sub_mut("gradientOverlay")).and_then(|g| g.get_mut("colors")).map(|p| &mut p.value)
    {
        gr.colors[0].1 = [0.0, 1.0, 0.0, 1.0];
    }
    let cid = s.active_comp_id().unwrap();
    s.edit("Edit Gradient", None, |p, _| {
        if let Some(c) = p.comp_mut(cid)
            && let Some(slot) = c.layers.iter_mut().find(|x| x.id == l.id)
        {
            *slot = l.clone();
        }
        Ok(())
    })
    .unwrap();
    let t = &s.active_comp().unwrap().captions.as_ref().unwrap().tracks[0];
    assert_eq!(t.quote_style().gradient[0], [0.0, 1.0, 0.0, 1.0]);
    // A gradient the user put on an ordinary caption stays when the sync runs.
    let other = captions(&s).into_iter().find(|l| text(l).starts_with("MY DAD")).unwrap();
    s.execute("layer.select", json!({"layers": [other.id.0]})).unwrap();
    s.execute("layer.style.gradientOverlay", json!({})).unwrap();
    s.execute("captions.setStyle", json!({"size": 0.05})).unwrap();
    let other = s.active_comp().unwrap().layer(other.id).unwrap().clone();
    assert_eq!(gradient_name(&other).as_deref(), Some("Gradient Overlay"));
}

#[test]
fn tracks_saved_before_quote_captions_keep_their_captions() {
    let t: effectcraft_project::captions::CaptionTrack = serde_json::from_str(r#"{"id": 1, "name": "C", "mode": "short"}"#).unwrap();
    assert!(!t.quote_style().auto, "old tracks don't start finding quotes");
    // Nor do new ones.
    let new = effectcraft_project::captions::CaptionTrack::new(2, effectcraft_project::captions::Mode::Short, 1080, 1920);
    assert!(!new.quote_style().auto);
}

/// Quote captions review — a story whose quote is in quotation marks.
const MARKED: &[(&str, f64, f64)] = &[
    ("He", 0.2, 0.35),
    ("said,", 0.4, 0.7),
    ("\"We", 1.0, 1.2),
    ("will", 1.25, 1.45),
    ("never", 1.5, 1.8),
    ("give", 1.85, 2.05),
    ("up.\"", 2.1, 2.6),
    ("Then", 3.2, 3.4),
    ("he", 3.45, 3.55),
    ("left.", 3.6, 4.0),
];

fn session_with(words: &[(&str, f64, f64)], mode: &str) -> Session {
    let mut s = Session { footage: Arc::new(Silent), importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Story", "width": 540, "height": 960, "frameRate": 30, "duration": 10})).unwrap();
    let item = s.execute("file.import", json!({"paths": ["/m/story.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    let words: Vec<Value> = words.iter().map(|(w, a, b)| json!({"text": w, "start": a, "end": b})).collect();
    s.execute("captions.setTranscript", json!({"item": item, "words": words, "covered": [[0, 12]]})).unwrap();
    s.execute("clip.add", json!({"item": item, "lane": 0, "time": 0})).unwrap();
    s.execute("captions.addTrack", json!({"mode": mode})).unwrap();
    s.execute("captions.setRule", json!({"kind": "quotedSpeech", "theme": "quote-gradient"})).unwrap();
    s
}

/// The transcript's words, as stored.
fn transcript(s: &Session) -> Vec<String> {
    s.project
        .items
        .values()
        .find_map(|it| match &it.kind {
            effectcraft_project::ItemKind::Footage(f) => f.transcripts.values().next().map(|t| t.words.iter().map(|w| w.text.clone()).collect()),
            _ => None,
        })
        .unwrap_or_default()
}

fn quotes(s: &mut Session) -> Vec<String> {
    let r = s.execute("captions.info", json!({})).unwrap();
    r["tracks"][0]["blocks"]
        .as_array()
        .cloned()
        .unwrap_or_default()
        .iter()
        .filter(|b| b["quote"] == true)
        .map(|b| b["text"].as_str().unwrap_or("").split_whitespace().collect::<Vec<_>>().join(" "))
        .collect()
}

#[test]
fn editing_a_quotes_first_or_last_word_keeps_it_a_quote() {
    let mut s = session_with(MARKED, "long");
    assert_eq!(quotes(&mut s), ["WE WILL NEVER GIVE UP."]);
    let q = captions(&s).into_iter().find(|l| text(l) == "WE WILL NEVER GIVE UP.").unwrap();
    s.execute("captions.editText", json!({"layer": q.id.0, "text": "THEY WILL NEVER GIVE IN."})).unwrap();
    // The quotation marks stay in the transcript (the quote is still found), in its case.
    assert_eq!(transcript(&s)[2..7], ["\"They", "will", "never", "give", "in.\""]);
    assert_eq!(quotes(&mut s), ["THEY WILL NEVER GIVE IN."]);
    // A few words more: the quote's marks still open and close it.
    let q = captions(&s).into_iter().find(|l| text(l) == "THEY WILL NEVER GIVE IN.").unwrap();
    s.execute("captions.editText", json!({"layer": q.id.0, "text": "THEY WILL NEVER EVER GIVE IN."})).unwrap();
    assert_eq!(quotes(&mut s), ["THEY WILL NEVER EVER GIVE IN."]);
}

#[test]
fn a_word_corrected_in_a_caps_quote_keeps_the_transcripts_case() {
    // Long captions are in their own case; the quote is in caps.
    let mut s = session_with(WORDS, "long");
    let q = quote_layer(&s).unwrap();
    s.execute("captions.editText", json!({"layer": q.id.0, "text": "NEVER TRUST A GUY WITH TWO PHONES."})).unwrap();
    assert_eq!(transcript(&s)[7], "guy");
    assert!(quote_layer(&s).is_none());
    assert!(captions(&s).iter().any(|l| text(l) == "NEVER TRUST A GUY WITH TWO PHONES."));
}

/// The Auto Captions dialog's Quotes box sets up a new track; running it again doesn't undo
/// "Quotes off" made in the Captions panel.
#[test]
fn auto_captions_again_keeps_a_tracks_quote_setting() {
    let mut s = session(540, 960);
    s.execute("captions.setQuote", json!({"auto": false})).unwrap();
    s.execute("captions.generate", json!({"mode": "short", "scope": "all", "quotes": true})).unwrap();
    let caps = s.active_comp().unwrap().captions.clone().unwrap();
    assert_eq!(caps.tracks.len(), 1);
    assert!(!caps.tracks[0].quote_style().auto);
    // Another length updates that track, which keeps its setting; a new track
    // takes the box's.
    s.execute("captions.generate", json!({"mode": "long", "scope": "all", "quotes": true})).unwrap();
    let caps = s.active_comp().unwrap().captions.clone().unwrap();
    assert_eq!(caps.tracks.len(), 1);
    assert_eq!(caps.tracks[0].mode, effectcraft_project::captions::Mode::Long);
    assert!(!caps.tracks[0].quote_style().auto);
    s.execute("captions.generate", json!({"mode": "long", "scope": "all", "quotes": false, "newTrack": true})).unwrap();
    let caps = s.active_comp().unwrap().captions.clone().unwrap();
    assert_eq!(caps.tracks.len(), 2);
    assert!(!caps.tracks[1].quote_style().auto);
    s.execute("captions.generate", json!({"mode": "short", "scope": "all", "quotes": true, "newTrack": true})).unwrap();
    let caps = s.active_comp().unwrap().captions.clone().unwrap();
    assert!(caps.tracks.get(2).is_some_and(|t| t.quote_style().auto));
}

// ---------------------------------------------------------------- themes

fn track0(s: &Session) -> effectcraft_project::captions::CaptionTrack {
    s.active_comp().unwrap().captions.as_ref().unwrap().tracks[0].clone()
}

/// A project saved before themes (the track's look as `style` / `animation` / `quote` /
/// `quotes`) opened through `file.open` (the normal route, `from_json_repaired`) has themes.
#[test]
fn a_v1_project_opened_through_file_open_is_migrated() {
    use effectcraft_project::caption_theme::{QUOTE_GRADIENT, RuleKind, TRACK, ThemeMark, ThemeRef};
    use effectcraft_project::captions::{QuoteMark, SourceKey};
    let s = session(540, 960);
    let t = track0(&s);
    let src = s.active_comp().unwrap().layers.iter().find_map(|l| match &l.source {
        effectcraft_project::LayerSource::Footage { item } => Some(SourceKey::Footage { item: *item, track: 0 }),
        _ => None,
    });
    let mark = QuoteMark { source: src.unwrap(), from: Tick::from_seconds_f64(4.0), to: Tick::from_seconds_f64(4.35), on: true };
    let old = json!({
        "id": t.id, "name": t.name, "mode": t.mode, "rules": t.rules, "placement": t.placement,
        "style": t.style(), "animation": t.animation(), "quote": t.quote_style(), "quotes": [mark],
    });
    let mut v: Value = serde_json::from_str(&s.project.to_file_json().unwrap()).unwrap();
    fn put(v: &mut Value, track: &Value) {
        match v {
            Value::Object(m) => {
                if let Some(Value::Array(tracks)) = m.get_mut("captions").and_then(|c| c.get_mut("tracks"))
                    && let Some(first) = tracks.first_mut()
                {
                    *first = track.clone();
                }
                m.values_mut().for_each(|x| put(x, track));
            }
            Value::Array(a) => a.iter_mut().for_each(|x| put(x, track)),
            _ => {}
        }
    }
    put(&mut v, &old);
    let text = v.to_string();
    assert!(text.contains("\"quotes\"") && !text.contains("\"themes\""), "an old file");
    let dir = std::env::temp_dir().join(format!("ec-0870-v1-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("v1.ecproj");
    std::fs::write(&path, text).unwrap();
    let mut s2 = Session { footage: Arc::new(Silent), importer: Some(Arc::new(Media)), ..Default::default() };
    s2.execute("file.open", json!({"path": path.to_string_lossy()})).unwrap();
    let m = track0(&s2);
    assert_eq!(m.style(), t.style());
    assert_eq!(m.animation(), t.animation());
    assert_eq!(m.quote_style(), t.quote_style());
    assert_eq!(m.themes.keys().map(String::as_str).collect::<Vec<_>>(), [QUOTE_GRADIENT, TRACK]);
    assert!(m.auto_rules.iter().any(|r| r.kind == RuleKind::QuotedSpeech && r.theme.as_deref() == Some(QUOTE_GRADIENT)));
    assert_eq!(
        m.marks,
        vec![ThemeMark { source: mark.source, from: mark.from, to: mark.to, theme: ThemeRef::Id(QUOTE_GRADIENT.into()), scope: Default::default() }]
    );
    // The hand mark and the found quote both show in the quote look once the captions re-sync.
    s2.execute("captions.resegment", json!({"mode": "short", "keepStyle": true})).unwrap();
    assert_eq!(quotes(&mut s2), [QUOTE, "SO I DON'T."]);
    // Saved again: the new form only.
    let saved = s2.project.to_file_json().unwrap();
    assert!(saved.contains("\"themes\"") && !saved.contains("\"quotes\""));
    let _ = std::fs::remove_dir_all(dir);
}

/// a font changed on a quote caption with scope All goes into the quote theme;
/// the track's own look stays.
#[test]
fn changing_the_font_on_a_quote_caption_changes_the_quote_theme() {
    use effectcraft_project::caption_theme::{QUOTE_GRADIENT, TRACK};
    let mut s = session(540, 960);
    let q = quote_layer(&s).unwrap();
    let cid = s.active_comp_id().unwrap();
    s.edit("Font", None, |p, _| {
        let l = effectcraft_engine::test_support::layer_mut(p, cid, q.id)?;
        if let Some(pr) = l.props.prop_mut("text/sourceText")
            && let KV::Text(d) = &mut pr.value
        {
            d.font = "Arial".into();
            d.style = "Bold".into();
        }
        Ok(())
    })
    .unwrap();
    let t = track0(&s);
    assert_eq!((t.themes[QUOTE_GRADIENT].text.font.as_str(), t.themes[QUOTE_GRADIENT].text.font_style.as_str()), ("Arial", "Bold"));
    assert_eq!(t.themes[TRACK].text.font, "Inter");
    let ql = quote_layer(&s).unwrap();
    let KV::Text(doc) = &ql.props.prop("text/sourceText").unwrap().value else { panic!("text") };
    assert_eq!(doc.font, "Arial");
    // The other captions keep the track's font.
    let other = captions(&s).into_iter().find(|l| text(l).starts_with("MY DAD")).unwrap();
    let KV::Text(doc) = &other.props.prop("text/sourceText").unwrap().value else { panic!("text") };
    assert_eq!(doc.font, "Inter");
}

/// C4: the commands from before themes write the themes; `captions.info` reports both.
#[test]
fn the_style_commands_write_the_themes() {
    use effectcraft_project::caption_theme::{QUOTE_GRADIENT, TRACK, ThemeRef};
    let mut s = session(540, 960);
    s.execute("captions.setStyle", json!({"font": "Arial"})).unwrap();
    s.execute("captions.setAnimation", json!({"outFrames": 7})).unwrap();
    s.execute("captions.setQuote", json!({"lines": 2})).unwrap();
    let last = captions(&s).into_iter().find(|l| text(l).starts_with("SO")).unwrap();
    s.execute("captions.markQuote", json!({"layers": [last.id.0]})).unwrap();
    let t = track0(&s);
    assert_eq!(t.themes[TRACK].text.font, "Arial");
    assert_eq!(t.themes[QUOTE_GRADIENT].text.font, "Bahnschrift");
    assert_eq!((t.themes[TRACK].animation.page.out_frames, t.themes[QUOTE_GRADIENT].animation.page.out_frames), (7, 7));
    assert_eq!(t.themes[QUOTE_GRADIENT].layout.lines, Some(2));
    assert_eq!(t.marks.last().map(|m| &m.theme), Some(&ThemeRef::Id(QUOTE_GRADIENT.into())));
    let r = s.execute("captions.info", json!({})).unwrap();
    let tr = &r["tracks"][0];
    assert_eq!(tr["style"]["font"], "Arial");
    assert_eq!(tr["quote"]["lines"], 2);
    assert_eq!(tr["quoteMarks"], 1);
    assert_eq!(tr["theme"], TRACK);
    assert!(tr["themes"][QUOTE_GRADIENT].is_object() && tr["themes"][TRACK].is_object());
    assert_eq!(tr["marks"].as_array().map(Vec::len), Some(1));
    assert_eq!(tr["autoRules"][0]["kind"], "quotedSpeech");
}

// ---------------------------------------------------------------- rules

/// A new track shows a quoted sentence in the track's own look; the rule brings the quote
/// look back, and `theme: null` removes it again (one undo step each).
#[test]
fn set_rule_null_removes_quote_detection() {
    let mut s = Session { footage: Arc::new(Silent), importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Story", "width": 540, "height": 960, "frameRate": 30, "duration": 10})).unwrap();
    let item = s.execute("file.import", json!({"paths": ["/m/story.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    let words: Vec<Value> = WORDS.iter().map(|(w, a, b)| json!({"text": w, "start": a, "end": b})).collect();
    s.execute("captions.setTranscript", json!({"item": item, "words": words, "covered": [[0, 12]]})).unwrap();
    s.execute("clip.add", json!({"item": item, "lane": 0, "time": 0})).unwrap();
    s.execute("captions.addTrack", json!({"mode": "short"})).unwrap();
    assert!(track0(&s).auto_rules.is_empty());
    assert!(quotes(&mut s).is_empty(), "no quote look on a new track");
    assert!(captions(&s).iter().all(|l| gradient_name(l).is_none()));
    s.execute("captions.setRule", json!({"kind": "quotedSpeech", "theme": "quote-gradient"})).unwrap();
    assert_eq!(quotes(&mut s), [QUOTE]);
    s.execute("captions.setRule", json!({"kind": "quotedSpeech", "theme": null})).unwrap();
    assert!(quotes(&mut s).is_empty());
    assert!(track0(&s).auto_rules.is_empty());
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(quotes(&mut s), [QUOTE]);
    // Unknown kinds and themes are refused.
    assert!(s.execute("captions.setRule", json!({"kind": "speaker", "theme": "track"})).is_err());
    assert!(s.execute("captions.setRule", json!({"kind": "quotedSpeech", "theme": "nope"})).is_err());
    // `captions.setQuote {auto}` is the same rule.
    s.execute("captions.setQuote", json!({"auto": false})).unwrap();
    assert!(track0(&s).auto_rules.is_empty());
}

/// a file from before themes with `quote.auto = false` and a hand-marked quote
/// shows that span in the quote look (the rule stays off).
#[test]
fn old_quote_auto_false_with_a_mark_renders_the_quote() {
    use effectcraft_project::captions::{CaptionTrack, QuoteMark, SourceKey};
    let mut s = session(540, 960);
    s.execute("captions.setRule", json!({"kind": "quotedSpeech", "theme": null})).unwrap();
    let t = track0(&s);
    let src = s.active_comp().unwrap().layers.iter().find_map(|l| match &l.source {
        effectcraft_project::LayerSource::Footage { item } => Some(SourceKey::Footage { item: *item, track: 0 }),
        _ => None,
    });
    let mark = QuoteMark { source: src.unwrap(), from: Tick::from_seconds_f64(4.0), to: Tick::from_seconds_f64(4.35), on: true };
    let old = json!({
        "id": t.id, "name": t.name, "mode": t.mode, "rules": t.rules, "placement": t.placement,
        "style": t.style(), "animation": t.animation(), "quote": t.quote_style(), "quotes": [mark],
    });
    assert_eq!(old["quote"]["auto"], false);
    let migrated: CaptionTrack = serde_json::from_value(old).unwrap();
    assert!(migrated.auto_rules.is_empty());
    let cid = s.active_comp_id().unwrap();
    s.edit("Old track", None, |p, st| {
        st.captions_quiet = true;
        if let Some(c) = p.comp_mut(cid).and_then(|c| c.captions.as_mut()) {
            c.tracks[0] = migrated.clone();
        }
        Ok(())
    })
    .unwrap();
    assert_eq!(quotes(&mut s), ["SO I DON'T."]);
    let marked = captions(&s).into_iter().find(|l| text(l) == "SO I DON'T.").unwrap();
    assert_eq!(gradient_name(&marked).as_deref(), Some("Quote Gradient"));
    // The found quote isn't one (the rule is off).
    assert!(quote_layer(&s).is_none());
}

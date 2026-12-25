//! Caption themes on words, captions and rules: the most specific wins and follows
//! its words (ripples, re-segmenting, undo), runs split at every theme edge, paint edits keep the
//! pages, merges across an edge extend the earlier caption's theme, and the Character panel writes
//! into the theme a caption uses.

use std::sync::Arc;

use effectcraft_keyframe::Value as KV;
use effectcraft_project::caption_theme::{CaptionTheme, Fill, Scope, TRACK, ThemeRef};
use effectcraft_project::captions::{Animation, CaptionTrack, QuoteStyle, Style};
use effectcraft_project::{Footage, FootageKind, ItemId, Layer, LayerId};
use effectcraft_render::{FootageSource, Image};
use effectcraft_time::{FrameRate, Tick};
use serde_json::{Value, json};

use effectcraft_engine::Session;
use effectcraft_engine::config::{ConfigStore, MemoryConfig};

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

/// Two sentences, a pause, then a third (Long: three captions).
const TALK: &[(&str, f64, f64)] = &[
    ("Welcome", 0.2, 0.6),
    ("to", 0.65, 0.75),
    ("the", 0.8, 0.9),
    ("show.", 0.95, 1.4),
    ("Today", 1.8, 2.1),
    ("we", 2.15, 2.25),
    ("talk", 2.3, 2.6),
    ("about", 2.65, 2.9),
    ("rivers", 2.95, 3.4),
    ("and", 3.45, 3.6),
    ("valleys.", 3.65, 3.95),
    ("They", 5.1, 5.3),
    ("take", 5.35, 5.6),
    ("millions", 5.65, 6.1),
    ("of", 6.15, 6.25),
    ("years.", 6.3, 6.8),
];

/// A quote in quotation marks (found by the quoted-speech rule).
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

struct Fx {
    s: Session,
    item: u64,
    /// The clip (sequence) or footage layer (classic comp).
    clip: LayerId,
}

/// `words` captioned in `mode`, in a sequence (a clip at 0) or a classic comp (a footage layer).
fn story(words: &[(&str, f64, f64)], mode: &str, sequence: bool) -> Fx {
    story_in(words, mode, sequence, None)
}

/// [`story`] with a settings store (the caption theme library's user themes live there).
fn story_in(words: &[(&str, f64, f64)], mode: &str, sequence: bool, config: Option<Arc<dyn ConfigStore>>) -> Fx {
    let mut s = Session { footage: Arc::new(Silent), importer: Some(Arc::new(Media)), config, ..Default::default() };
    if sequence {
        s.execute("project.setup", json!({"name": "Story", "width": 1920, "height": 1080, "frameRate": 30, "duration": 20})).unwrap();
    } else {
        s.execute("comp.new", json!({"name": "Main", "width": 1920, "height": 1080, "duration": 20, "frameRate": 30})).unwrap();
    }
    let item = s.execute("file.import", json!({"paths": ["/m/story.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    let w: Vec<Value> = words.iter().map(|(w, a, b)| json!({"text": w, "start": a, "end": b})).collect();
    s.execute("captions.setTranscript", json!({"item": item, "words": w, "covered": [[0, 12]]})).unwrap();
    let clip = if sequence {
        s.execute("clip.add", json!({"item": item, "lane": 0, "time": 0})).unwrap()["layer"].as_u64().unwrap()
    } else {
        s.execute("layer.addItem", json!({"item": item})).unwrap();
        s.active_comp().unwrap().layers.iter().find(|l| l.caption.is_none()).map(|l| l.id.0).unwrap()
    };
    s.execute("captions.addTrack", json!({"mode": mode})).unwrap();
    Fx { s, item, clip: LayerId(clip) }
}

fn with_quotes(words: &[(&str, f64, f64)]) -> Fx {
    let mut f = story(words, "long", true);
    f.s.execute("captions.setRule", json!({"kind": "quotedSpeech", "theme": "quote-gradient"})).unwrap();
    f
}

fn track0(s: &Session) -> CaptionTrack {
    s.active_comp().unwrap().captions.as_ref().unwrap().tracks[0].clone()
}

/// A theme `id` on the first track: a copy of the track's own, changed by `f` (as the library
/// will add them).
fn add_theme(s: &mut Session, id: &str, f: impl FnOnce(&mut CaptionTheme)) {
    let cid = s.active_comp_id().unwrap();
    s.edit("Add Theme", None, |p, st| {
        st.captions_quiet = true;
        let t = &mut p.comp_mut(cid).unwrap().captions.as_mut().unwrap().tracks[0];
        let mut th = t.track_theme().clone();
        th.name = id.into();
        f(&mut th);
        t.themes.insert(id.into(), th);
        Ok(())
    })
    .unwrap();
}

fn red(t: &mut CaptionTheme) {
    t.fill = Fill::Solid([1.0, 0.0, 0.0, 1.0]);
}

/// Theme the words of `f`'s clip spoken from `from` to `to` (media s) with `theme`.
fn theme_words(f: &mut Fx, theme: &str, from: f64, to: f64) -> Value {
    f.s.execute("captions.applyTheme", json!({"theme": theme, "target": {"words": {"item": f.item, "from": from, "to": to}}})).unwrap()
}

fn blocks(s: &mut Session) -> Vec<Value> {
    s.execute("captions.info", json!({})).unwrap()["tracks"][0]["blocks"].as_array().cloned().unwrap_or_default()
}

fn norm(b: &Value) -> String {
    b["text"].as_str().unwrap_or("").split_whitespace().collect::<Vec<_>>().join(" ")
}

fn block(bs: &[Value], text: &str) -> Value {
    bs.iter().find(|b| norm(b) == text).cloned().unwrap_or_else(|| panic!("no caption `{text}` in {:?}", bs.iter().map(norm).collect::<Vec<_>>()))
}

/// The caption showing the word spoken at `at` (comp s).
fn block_at(bs: &[Value], at: f64) -> Value {
    bs.iter()
        .find(|b| b["words"].as_array().is_some_and(|w| w.iter().any(|w| (w["start"].as_f64().unwrap_or(-1.0) - at).abs() < 0.01)))
        .cloned()
        .unwrap_or_else(|| panic!("no caption with a word at {at}: {:?}", bs.iter().map(norm).collect::<Vec<_>>()))
}

fn from(b: &Value) -> (&str, &str) {
    (b["theme"].as_str().unwrap_or(""), b["themeFrom"].as_str().unwrap_or(""))
}

fn caption_layers(s: &Session) -> Vec<Layer> {
    let mut v: Vec<Layer> = s.active_comp().unwrap().layers.iter().filter(|l| l.caption.is_some()).cloned().collect();
    v.sort_by_key(|l| l.in_point);
    v
}

fn layer_with(s: &Session, text: &str) -> Layer {
    caption_layers(s)
        .into_iter()
        .find(|l| effectcraft_captions::sync::layer_text(l).split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase() == text.to_lowercase())
        .unwrap_or_else(|| panic!("no caption layer `{text}`"))
}

// ---------------------------------------------------------------- resolution (C2)

#[test]
fn word_mark_beats_caption_mark_beats_rule() {
    let mut f = with_quotes(MARKED);
    add_theme(&mut f.s, "cap", red);
    add_theme(&mut f.s, "word", |t| t.fill = Fill::Solid([0.0, 0.0, 1.0, 1.0]));
    let bs = blocks(&mut f.s);
    assert_eq!(from(&block(&bs, "WE WILL NEVER GIVE UP.")), ("quote-gradient", "rule"));
    assert_eq!(from(&block(&bs, "He said,")), (TRACK, "track"));
    // A caption mark over the rule.
    let quote = block(&bs, "WE WILL NEVER GIVE UP.")["layer"].as_u64().unwrap();
    f.s.execute("captions.applyTheme", json!({"theme": "cap", "target": {"layers": [quote]}})).unwrap();
    let bs = blocks(&mut f.s);
    assert_eq!(from(&block(&bs, "\"We will never give up.\"")), ("cap", "caption"));
    assert_eq!(track0(&f.s).marks.last().map(|m| m.scope), Some(Scope::Caption));
    // A word mark over the caption mark: its own caption, the rest of the caption around it.
    theme_words(&mut f, "word", 1.5, 1.5);
    let bs = blocks(&mut f.s);
    assert_eq!(from(&block(&bs, "never")), ("word", "words"));
    assert_eq!(from(&block(&bs, "\"We will")), ("cap", "caption"));
    assert_eq!(from(&block(&bs, "give up.\"")), ("cap", "caption"));
    assert_eq!(from(&block(&bs, "Then he left.")), (TRACK, "track"));
    // Another caption mark later doesn't beat the word mark.
    let we = block(&bs, "\"We will")["layer"].as_u64().unwrap();
    let up = block(&bs, "give up.\"")["layer"].as_u64().unwrap();
    f.s.execute("captions.applyTheme", json!({"theme": "track", "target": {"layers": [we, up]}})).unwrap();
    let bs = blocks(&mut f.s);
    assert_eq!(from(&block(&bs, "never")), ("word", "words"));
    assert_eq!(from(&block_at(&bs, 1.0)), (TRACK, "caption"));
}

#[test]
fn track_ref_undoes_a_rule() {
    let mut f = with_quotes(MARKED);
    assert_eq!(from(&block(&blocks(&mut f.s), "WE WILL NEVER GIVE UP.")), ("quote-gradient", "rule"));
    theme_words(&mut f, "track", 1.0, 2.1);
    let bs = blocks(&mut f.s);
    assert!(bs.iter().all(|b| b["quote"] == false), "{:?}", bs.iter().map(norm).collect::<Vec<_>>());
    assert_eq!(from(&block_at(&bs, 1.5)), (TRACK, "words"));
    assert_eq!(track0(&f.s).marks.last().map(|m| (&m.theme, m.scope)), Some((&ThemeRef::Track, Scope::Words)));
}

#[test]
fn marks_follow_their_words_through_a_ripple() {
    let mut f = story(TALK, "long", true);
    add_theme(&mut f.s, "red", red);
    theme_words(&mut f, "red", 2.3, 2.65);
    let bs = blocks(&mut f.s);
    let span = block(&bs, "talk about");
    assert_eq!(from(&span), ("red", "words"));
    assert!((span["start"].as_f64().unwrap() - 2.3).abs() < 0.1, "{span}");
    f.s.execute("clip.move", json!({"layers": [f.clip.0], "delta": 2.0})).unwrap();
    let bs = blocks(&mut f.s);
    let span = block(&bs, "talk about");
    assert_eq!(from(&span), ("red", "words"));
    assert!((span["start"].as_f64().unwrap() - 4.3).abs() < 0.1, "{span}");
    assert_eq!(from(&block(&bs, "Today we")), (TRACK, "track"));
    // The mark is in media time: it didn't move.
    let m = track0(&f.s).marks[0].clone();
    assert!((m.from.seconds() - 2.3).abs() < 0.001 && (m.to.seconds() - 2.65).abs() < 0.001);
}

// ---------------------------------------------------------------- runs per theme (C2)

/// A 3-word span themed inside a Long caption is its own caption, paged by its theme's layout (one
/// line); the words around it are paged again around it.
#[test]
fn a_themed_span_inside_a_long_caption_is_its_own_caption() {
    let mut f = story(TALK, "long", true);
    assert!(blocks(&mut f.s).iter().any(|b| norm(b) == "Today we talk about rivers and valleys."));
    add_theme(&mut f.s, "one", |t| t.layout.lines = Some(1));
    theme_words(&mut f, "one", 2.3, 2.95);
    let bs = blocks(&mut f.s);
    let span = block(&bs, "talk about rivers");
    assert_eq!(from(&span), ("one", "words"));
    assert!(!span["text"].as_str().unwrap().contains('\n'), "one line: {span}");
    assert_eq!(from(&block(&bs, "Today we")), (TRACK, "track"));
    assert_eq!(from(&block(&bs, "and valleys.")), (TRACK, "track"));
    // Neighbours end where the span starts (the trim at every theme edge).
    let (a, b) = (block(&bs, "Today we"), block(&bs, "talk about rivers"));
    assert!(a["end"].as_f64().unwrap() <= b["start"].as_f64().unwrap() + 1e-6, "{a} / {b}");
}

// ---------------------------------------------------------------- layout hash (C-13)

/// Fill, animation and the active word don't re-page: every run is a page-cache hit.
#[test]
fn colour_edit_keeps_pages() {
    let mut f = story(TALK, "long", true);
    let (h0, m0) = effectcraft_captions::sync::page_cache_thread_stats();
    f.s.execute("captions.setStyle", json!({"fill": "#ff0000"})).unwrap();
    f.s.execute("captions.setAnimation", json!({"outFrames": 7})).unwrap();
    f.s.execute("captions.setStyle", json!({"highlight": "colour", "active": "#00ff00"})).unwrap();
    let (h1, m1) = effectcraft_captions::sync::page_cache_thread_stats();
    assert_eq!(m1, m0, "no run was paged again");
    assert!(h1 > h0, "the runs were looked up");
    // The captions did take the colour.
    let l = layer_with(&f.s, "Welcome to the show.");
    let KV::Text(doc) = &l.props.prop("text/sourceText").unwrap().value else { panic!("text") };
    assert_eq!(doc.fill, [1.0, 0.0, 0.0, 1.0]);
}

#[test]
fn font_size_edit_repages() {
    let mut f = story(TALK, "long", true);
    let (_, m0) = effectcraft_captions::sync::page_cache_thread_stats();
    f.s.execute("captions.setStyle", json!({"size": 0.0731})).unwrap();
    let (_, m1) = effectcraft_captions::sync::page_cache_thread_stats();
    assert!(m1 > m0, "a new size pages the runs again");
}

// ---------------------------------------------------------------- captions.applyTheme

#[test]
fn apply_theme_to_the_track_and_bad_parameters() {
    let mut f = story(TALK, "long", true);
    add_theme(&mut f.s, "red", red);
    f.s.execute("captions.applyTheme", json!({"theme": "red", "target": "track"})).unwrap();
    assert_eq!(track0(&f.s).theme, "red");
    let bs = blocks(&mut f.s);
    assert!(bs.iter().all(|b| from(b) == ("red", "track")), "{bs:?}");
    let l = layer_with(&f.s, "Welcome to the show.");
    let KV::Text(doc) = &l.props.prop("text/sourceText").unwrap().value else { panic!("text") };
    assert_eq!(doc.fill, [1.0, 0.0, 0.0, 1.0]);
    // One undo step.
    f.s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(track0(&f.s).theme, TRACK);
    // Refused: an unknown theme, "track" as a track's theme when it has no such key, no target,
    // a span without words.
    assert!(f.s.execute("captions.applyTheme", json!({"theme": "nope", "target": "track"})).is_err());
    assert!(f.s.execute("captions.applyTheme", json!({"theme": "red"})).is_err());
    assert!(f.s.execute("captions.applyTheme", json!({"theme": "red", "target": {"words": {"item": f.item, "from": 4.1, "to": 4.9}}})).is_err());
    assert!(f.s.execute("captions.applyTheme", json!({"theme": "red", "target": {"words": {"item": f.item, "from": 3.0, "to": 2.0}}})).is_err());
    assert_eq!(track0(&f.s).marks, vec![]);
}

/// a span's theme survives undo, redo and a mode change (Long → Short).
#[test]
fn span_theme_survives_undo_redo_and_a_mode_change() {
    let mut f = story(TALK, "long", true);
    add_theme(&mut f.s, "red", red);
    theme_words(&mut f, "red", 2.3, 2.95);
    let span_words = [2.3, 2.65, 2.95];
    let check = |s: &mut Session, on: bool| {
        let bs = blocks(s);
        for at in span_words {
            let want = if on { ("red", "words") } else { (TRACK, "track") };
            assert_eq!(from(&block_at(&bs, at)), want, "word at {at}");
        }
        for at in [0.2, 1.8, 3.45, 5.1] {
            assert_eq!(from(&block_at(&bs, at)).0, TRACK, "word at {at}");
        }
    };
    check(&mut f.s, true);
    f.s.execute("edit.undo", json!({})).unwrap();
    check(&mut f.s, false);
    f.s.execute("edit.redo", json!({})).unwrap();
    check(&mut f.s, true);
    f.s.execute("captions.resegment", json!({"mode": "short"})).unwrap();
    assert_eq!(track0(&f.s).mode, effectcraft_project::captions::Mode::Short);
    check(&mut f.s, true);
}

/// a theme applied in a sequence and in a classic comp gives the same caption.
#[test]
fn a_theme_in_a_sequence_and_a_classic_comp_gives_the_same_caption() {
    let doc = |sequence: bool| {
        let mut f = story(TALK, "long", sequence);
        add_theme(&mut f.s, "red", |t| {
            red(t);
            t.text.font = "Arial".into();
            t.text.size = 0.07;
        });
        theme_words(&mut f, "red", 2.3, 2.95);
        let l = layer_with(&f.s, "talk about rivers");
        let p = l.props.prop("text/sourceText").unwrap();
        (serde_json::to_value(&p.value).unwrap(), serde_json::to_value(&p.keys).unwrap(), l.name.clone())
    };
    let (a, b) = (doc(true), doc(false));
    assert_eq!(a, b);
    assert!(a.0.to_string().contains("Arial"));
}

// ---------------------------------------------------------------- merge and split (C-16)

/// CAP-X1: merging a caption with a quote next to it extends the earlier caption's theme over
/// the merged words (one undo step with the merge).
#[test]
fn merge_across_an_edge_extends_the_earlier_theme() {
    let mut f = with_quotes(MARKED);
    let bs = blocks(&mut f.s);
    let (a, b) = (block(&bs, "He said,")["layer"].as_u64().unwrap(), block(&bs, "WE WILL NEVER GIVE UP.")["layer"].as_u64().unwrap());
    let r = f.s.execute("captions.merge", json!({"layers": [a, b]})).unwrap();
    assert_eq!(r["held"], true, "{r}");
    let bs = blocks(&mut f.s);
    let merged = block_at(&bs, 0.2);
    assert_eq!(norm(&merged), "He said, \"We will never give up.\"");
    assert_eq!(from(&merged), (TRACK, "words"));
    assert!(bs.iter().all(|b| b["quote"] == false));
    let m = track0(&f.s).marks.last().cloned().unwrap();
    assert_eq!((m.theme, m.scope), (ThemeRef::Track, Scope::Words));
    assert!((m.from.seconds() - 0.2).abs() < 0.001 && (m.to.seconds() - 2.1).abs() < 0.001);
    // Undo takes the merge and the mark away together.
    f.s.execute("edit.undo", json!({})).unwrap();
    assert!(track0(&f.s).marks.is_empty());
    assert_eq!(from(&block(&blocks(&mut f.s), "WE WILL NEVER GIVE UP.")), ("quote-gradient", "rule"));
    // The other way: the quote's theme goes over the caption after it.
    let bs = blocks(&mut f.s);
    let (q, c) = (block(&bs, "WE WILL NEVER GIVE UP.")["layer"].as_u64().unwrap(), block(&bs, "Then he left.")["layer"].as_u64().unwrap());
    f.s.execute("captions.merge", json!({"layers": [c, q]})).unwrap();
    let bs = blocks(&mut f.s);
    assert_eq!(from(&block_at(&bs, 3.6)), ("quote-gradient", "words"));
    assert_eq!(block_at(&bs, 3.6)["quote"], true);
}

/// A split inside a themed span keeps the theme on both halves (marks are media-time spans).
#[test]
fn split_keeps_the_span_theme() {
    let mut f = story(TALK, "long", true);
    add_theme(&mut f.s, "red", red);
    theme_words(&mut f, "red", 1.8, 3.65);
    let bs = blocks(&mut f.s);
    let whole = block(&bs, "Today we talk about rivers and valleys.");
    assert_eq!(from(&whole), ("red", "words"));
    f.s.execute("captions.split", json!({"layer": whole["layer"], "at": 3})).unwrap();
    let bs = blocks(&mut f.s);
    assert_eq!(from(&block(&bs, "Today we talk")), ("red", "words"));
    assert_eq!(from(&block(&bs, "about rivers and valleys.")), ("red", "words"));
}

// ---------------------------------------------------------------- write-back (C-13)

/// A font edited on a caption in a word-marked span (scope All) goes into that span's theme, not
/// the track's; a library theme is then marked as modified.
#[test]
fn editing_the_font_in_a_marked_span_changes_that_spans_theme() {
    let mut f = story(TALK, "long", true);
    add_theme(&mut f.s, "red", |t| {
        red(t);
        t.library_id = Some("red".into());
    });
    theme_words(&mut f, "red", 1.8, 3.65);
    let l = layer_with(&f.s, "Today we talk about rivers and valleys.");
    let cid = f.s.active_comp_id().unwrap();
    f.s.edit("Font", None, |p, _| {
        let l = effectcraft_engine::test_support::layer_mut(p, cid, l.id)?;
        if let Some(pr) = l.props.prop_mut("text/sourceText")
            && let KV::Text(d) = &mut pr.value
        {
            d.font = "Arial".into();
            d.style = "Bold".into();
        }
        Ok(())
    })
    .unwrap();
    let t = track0(&f.s);
    assert_eq!((t.themes["red"].text.font.as_str(), t.themes["red"].text.font_style.as_str()), ("Arial", "Bold"));
    assert!(t.themes["red"].modified);
    assert_ne!(t.themes[TRACK].text.font, "Arial");
    let other = layer_with(&f.s, "Welcome to the show.");
    let KV::Text(doc) = &other.props.prop("text/sourceText").unwrap().value else { panic!("text") };
    assert_ne!(doc.font, "Arial");
}

// ---------------------------------------------------------------- the theme library

/// The twelve built-in caption themes, in library order (their ids are stable: files, favourites
/// and tracks name them).
const BUILT_IN: &[&str] = &[
    "classic",
    "lower-third",
    "punch",
    "karaoke-sweep",
    "neon",
    "quote-gradient",
    "typewriter",
    "minimal",
    "comic",
    "cinematic",
    "one-word-pop",
    "documentary",
    "subtitle-box",
    "highlighter",
    "bold-box",
];

fn library() -> Vec<effectcraft_engine::looks::Look> {
    effectcraft_engine::looks::caption_theme_looks(None)
}

fn store() -> Arc<MemoryConfig> {
    Arc::new(MemoryConfig::default())
}

/// [`story`] sharing the settings store `st` (a second one is another comp / project / machine
/// reading the same library).
fn with_store(words: &[(&str, f64, f64)], mode: &str, sequence: bool, st: &Arc<MemoryConfig>) -> Fx {
    let cfg: Arc<dyn ConfigStore> = st.clone();
    story_in(words, mode, sequence, Some(cfg))
}

fn lib_theme(st: &Arc<MemoryConfig>, id: &str) -> Option<CaptionTheme> {
    let cfg: &dyn ConfigStore = st.as_ref();
    effectcraft_engine::looks::find_caption_theme(Some(cfg), id).map(|l| l.caption_theme().unwrap())
}

/// A temp file name of its own (removed by the test).
fn temp_file(name: &str) -> String {
    std::env::temp_dir().join(format!("ec-themes-{}-{name}", std::process::id())).to_string_lossy().to_string()
}

fn apply_track(f: &mut Fx, theme: &str) -> Value {
    f.s.execute("captions.applyTheme", json!({"theme": theme, "target": "track"})).unwrap()
}

fn names_of(r: &Value) -> Vec<String> {
    r["imported"].as_array().unwrap().iter().map(|x| x["name"].as_str().unwrap().to_string()).collect()
}

#[test]
fn builtin_theme_ids_are_stable() {
    let lib = library();
    assert_eq!(lib.iter().map(|l| l.id.as_str()).collect::<Vec<_>>(), BUILT_IN);
    for l in &lib {
        assert!(l.source.read_only(), "{}", l.id);
        let t = l.caption_theme().unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(t.name, l.name);
        assert_eq!((t.library_id.clone(), t.modified), (None, false), "the library copy is made by the track");
    }
    let mut names: Vec<_> = lib.iter().map(|l| l.name.to_lowercase()).collect();
    names.sort();
    names.dedup();
    assert_eq!(names.len(), BUILT_IN.len(), "display names are distinct");
}

#[test]
fn builtin_themes_agree_with_the_models_views() {
    for l in library() {
        let t = l.caption_theme().unwrap();
        // The old one-preset view says what In / Out say.
        let mut a = t.animation.clone();
        let (i, o) = (a.page_in, a.page_out);
        a.set_in_out(Some(i), Some(o));
        assert_eq!(a, t.animation, "{}", l.id);
    }
    // Quote Gradient is the look a migrated quote track has.
    let q = library().into_iter().find(|l| l.id == "quote-gradient").unwrap().caption_theme().unwrap();
    let mut want = CaptionTheme::from_quote(&QuoteStyle::default(), &Style::default(), Animation::default());
    want.name = q.name.clone();
    assert_eq!(q, want);
}

/// Every built-in theme applies to a Long, Short and Single word track, in a classic comp and a
/// sequence; the captions are made; the fonts resolve (Inter, the other bundled families) or are
/// Windows-installed ones that fall back to Inter.
#[test]
fn every_builtin_theme_builds_without_warnings() {
    let lib = library();
    for l in &lib {
        for (mode, sequence) in [("long", true), ("short", true), ("single", true), ("long", false), ("short", false), ("single", false)] {
            let mut f = story(TALK, mode, sequence);
            let r = f.s.execute("captions.applyTheme", json!({"theme": l.id, "target": "track"})).unwrap_or_else(|e| panic!("{} in {mode}: {e}", l.id));
            // Every track already holds its quote look as "quote-gradient" (the migrated quote
            // style, no library id): that one is assigned, not copied.
            let own = l.id == effectcraft_project::caption_theme::QUOTE_GRADIENT;
            assert_eq!(r["copied"], !own, "{}", l.id);
            let t = track0(&f.s);
            assert_eq!(t.theme, l.id);
            let th = &t.themes[&l.id];
            assert_eq!((th.library_id.as_deref(), th.modified), (if own { None } else { Some(l.id.as_str()) }, false), "{}", l.id);
            let layers = caption_layers(&f.s);
            assert!(!layers.is_empty(), "{} in {mode}: no captions", l.id);
            let bs = blocks(&mut f.s);
            assert!(bs.iter().all(|b| b["theme"] == l.id.as_str()), "{} in {mode}: {bs:?}", l.id);
            // Every caption layer carries its text document in the theme's family.
            if !th.reveals() {
                for lay in &layers {
                    let KV::Text(doc) = &lay.props.prop("text/sourceText").unwrap().value else { panic!("text") };
                    assert_eq!(doc.font, th.text.font, "{} in {mode}", l.id);
                }
            }
        }
    }
    let used: Vec<String> = lib.iter().map(|l| l.caption_theme().unwrap().text.font).collect();
    let missing: Vec<String> =
        effectcraft_captions::place::missing_fonts().into_iter().map(|(f, _)| f).filter(|f| used.contains(f) && f != "Bahnschrift").collect();
    assert!(missing.is_empty(), "built-in themes name fonts that are neither bundled nor Bahnschrift: {missing:?}");
}

#[test]
fn themes_query_lists_the_library_and_the_tracks_themes() {
    let st = store();
    let cfg: Arc<dyn ConfigStore> = st.clone();
    // No composition: the library alone.
    let mut s = Session { config: Some(cfg), ..Default::default() };
    let r = s.execute("captions.themes", json!({})).unwrap();
    assert_eq!(r["library"].as_array().unwrap().len(), BUILT_IN.len());
    assert!(r["track"].is_null());
    assert!(r["library"].as_array().unwrap().iter().all(|x| x["source"] == "builtIn" && x["readOnly"] == true));
    // The same rows as looks.list.
    let l = s.execute("looks.list", json!({"kind": "captionTheme", "presetsDir": temp_file("no-presets")})).unwrap();
    let ids = |v: &Value| v.as_array().unwrap().iter().map(|x| x["id"].clone()).collect::<Vec<_>>();
    assert_eq!(ids(&l["looks"]), ids(&r["library"]));

    let mut f = with_store(TALK, "long", true, &st);
    apply_track(&mut f, "punch");
    let r = f.s.execute("captions.themes", json!({})).unwrap();
    assert_eq!(r["track"]["theme"], "punch");
    let rows = r["track"]["themes"].as_array().unwrap();
    let row = rows.iter().find(|x| x["key"] == "punch").unwrap();
    assert_eq!(
        (row["libraryId"].as_str(), row["modified"].as_bool(), row["current"].as_bool(), row["inLibrary"].as_bool()),
        (Some("punch"), Some(false), Some(true), Some(true))
    );
    // The theme the track had stays, not current.
    let own = rows.iter().find(|x| x["key"] == TRACK).unwrap();
    assert_eq!((own["current"].as_bool(), own["libraryId"].is_null()), (Some(false), true));
}

/// Save, list, apply on another comp (the same theme), delete: built-ins are refused, user themes go.
#[test]
fn save_list_apply_elsewhere_and_delete() {
    let st = store();
    let mut a = with_store(TALK, "long", true, &st);
    apply_track(&mut a, "neon");
    a.s.execute("captions.setTheme", json!({"fill": {"solid": [1.0, 0.0, 0.0, 1.0]}})).unwrap();
    assert!(track0(&a.s).themes["neon"].modified);
    let saved = a.s.execute("captions.saveTheme", json!({"name": "My Neon", "tags": ["mine"]})).unwrap();
    let id = saved["id"].as_str().unwrap().to_string();
    assert_eq!((id.as_str(), saved["name"].as_str(), saved["theme"].as_str()), ("user/1", Some("My Neon"), Some("neon")));
    let mine = track0(&a.s).themes["neon"].clone();
    assert_eq!((mine.library_id.as_deref(), mine.modified, mine.name.as_str()), (Some("user/1"), false, "My Neon"));
    // Listed next to the built-ins.
    let r = a.s.execute("captions.themes", json!({})).unwrap();
    let rows = r["library"].as_array().unwrap();
    assert_eq!(rows.len(), BUILT_IN.len() + 1);
    let row = rows.iter().find(|x| x["id"] == id.as_str()).unwrap();
    assert_eq!((row["name"].as_str(), row["source"].as_str(), row["readOnly"].as_bool()), (Some("My Neon"), Some("user"), Some(false)));
    // Another comp (another session on the same settings): the same theme, by value.
    let mut b = with_store(TALK, "long", false, &st);
    let r = apply_track(&mut b, &id);
    assert_eq!((r["theme"].as_str(), r["copied"].as_bool()), (Some("user/1"), Some(true)));
    assert_eq!(serde_json::to_value(&track0(&b.s).themes["user/1"]).unwrap(), serde_json::to_value(&mine).unwrap());
    // The name is taken: a second save gets a number.
    let again = a.s.execute("captions.saveTheme", json!({"name": "my neon"})).unwrap();
    assert_eq!(again["name"], "my neon 2");
    // Deleting: built-ins are refused, user themes go (tracks keep their copies).
    assert!(a.s.execute("captions.deleteTheme", json!({"id": "punch"})).is_err());
    assert_eq!(a.s.execute("captions.themes", json!({})).unwrap()["library"].as_array().unwrap().len(), BUILT_IN.len() + 2);
    a.s.execute("captions.deleteTheme", json!({"id": id})).unwrap();
    assert!(lib_theme(&st, &id).is_none());
    assert!(a.s.execute("captions.deleteTheme", json!({"id": id})).is_err());
    assert!(track0(&b.s).themes.contains_key("user/1"));
    // A theme that isn't in the library (any more) can't be applied by id.
    let mut c = with_store(TALK, "long", true, &st);
    assert!(c.s.execute("captions.applyTheme", json!({"theme": id, "target": "track"})).is_err());
    // A bad name or a missing track theme are refused.
    assert!(a.s.execute("captions.saveTheme", json!({"name": "  "})).is_err());
    assert!(a.s.execute("captions.saveTheme", json!({"name": "X", "theme": "nope"})).is_err());
}

#[test]
fn import_and_export_round_trip() {
    let st = store();
    let mut f = with_store(TALK, "long", true, &st);
    let path = temp_file("themes.json");
    // Nothing of the user's own yet.
    assert!(f.s.execute("captions.exportThemes", json!({"path": path})).is_err());
    assert!(f.s.execute("captions.exportThemes", json!({"path": path, "ids": ["nope"]})).is_err());
    let r = f.s.execute("captions.exportThemes", json!({"path": path, "ids": ["punch", "neon"]})).unwrap();
    assert_eq!(r["count"], 2);
    let r = f.s.execute("captions.importThemes", json!({"path": path})).unwrap();
    assert_eq!(names_of(&r), vec!["Punch 2", "Neon 2"]);
    assert_eq!(r["skipped"].as_array().unwrap().len(), 0);
    // The imported themes are the exported ones (new ids, the new names).
    for (new, old) in r["imported"].as_array().unwrap().iter().zip(["punch", "neon"]) {
        let mut got = lib_theme(&st, new["id"].as_str().unwrap()).unwrap();
        let want = lib_theme(&st, old).unwrap();
        got.name = want.name.clone();
        assert_eq!(got, want, "{old}");
    }
    // Exporting the user's themes now needs no ids; importing that file again numbers them.
    let r = f.s.execute("captions.exportThemes", json!({"path": path})).unwrap();
    assert_eq!(r["count"], 2);
    let r = f.s.execute("captions.importThemes", json!({"path": path})).unwrap();
    assert_eq!(names_of(&r), vec!["Punch 2 2", "Neon 2 2"]);
    // Entries that aren't themes are reported; a file with none fails; a file that isn't JSON fails.
    std::fs::write(&path, r#"{"themes": [{"name": "Bad"}, {"name": "Tiny", "theme": {"text": {"size": 0.04}}}, {"theme": {"text": {"size": 9}}}]}"#).unwrap();
    let r = f.s.execute("captions.importThemes", json!({"path": path})).unwrap();
    assert_eq!(names_of(&r), vec!["Tiny"]);
    assert_eq!(r["skipped"].as_array().unwrap().iter().map(|x| x["index"].as_u64().unwrap()).collect::<Vec<_>>(), vec![0, 2]);
    std::fs::write(&path, r#"{"themes": [{"name": "Bad"}]}"#).unwrap();
    assert!(f.s.execute("captions.importThemes", json!({"path": path})).is_err());
    std::fs::write(&path, "not json").unwrap();
    assert!(f.s.execute("captions.importThemes", json!({"path": path})).is_err());
    assert!(f.s.execute("captions.importThemes", json!({"path": temp_file("missing.json")})).is_err());
    let _ = std::fs::remove_file(&path);
}

/// A library theme is copied into the track in the same undo step as the assignment.
#[test]
fn apply_library_theme_is_one_undo_step() {
    let mut f = story(TALK, "long", true);
    let before = track0(&f.s);
    let r = apply_track(&mut f, "punch");
    assert_eq!((r["theme"].as_str(), r["copied"].as_bool()), (Some("punch"), Some(true)));
    let t = track0(&f.s);
    assert_eq!(t.theme, "punch");
    assert_eq!(t.themes["punch"].library_id.as_deref(), Some("punch"));
    assert!(!t.themes["punch"].modified);
    assert_eq!(t.themes["punch"].name, "Punch");
    f.s.execute("edit.undo", json!({})).unwrap();
    let t = track0(&f.s);
    assert_eq!((t.theme.as_str(), t.themes == before.themes), (TRACK, true), "undo removes the copy and the assignment");
    f.s.execute("edit.redo", json!({})).unwrap();
    assert_eq!(track0(&f.s).theme, "punch");

    // Applying it again keeps the copy's edits (updateTheme re-copies).
    f.s.execute("captions.setTheme", json!({"fill": {"solid": [1.0, 0.0, 0.0, 1.0]}})).unwrap();
    let r = apply_track(&mut f, "punch");
    assert_eq!(r["copied"], false);
    assert_eq!(track0(&f.s).themes["punch"].fill, Fill::Solid([1.0, 0.0, 0.0, 1.0]));

    // Spans and captions take library themes too: the copy and the mark are one step.
    let r = theme_words(&mut f, "neon", 2.3, 2.95);
    assert_eq!(r["copied"], true);
    assert_eq!(track0(&f.s).marks.len(), 1);
    f.s.execute("edit.undo", json!({})).unwrap();
    let t = track0(&f.s);
    assert!(!t.themes.contains_key("neon") && t.marks.is_empty());
}

#[test]
fn a_key_holding_another_library_theme_gets_a_suffix() {
    let mut f = story(TALK, "long", true);
    // The track has a "punch" that is the user's theme (a built-in's copy, saved as their own).
    add_theme(&mut f.s, "punch", |t| t.library_id = Some("user/9".into()));
    let r = apply_track(&mut f, "punch");
    assert_eq!((r["theme"].as_str(), r["copied"].as_bool()), (Some("punch-2"), Some(true)));
    let t = track0(&f.s);
    assert_eq!((t.theme.as_str(), t.themes["punch-2"].library_id.as_deref()), ("punch-2", Some("punch")));
    assert_eq!(t.themes["punch"].library_id.as_deref(), Some("user/9"), "the other theme is untouched");
    // Again: the copy it made is reused.
    let r = apply_track(&mut f, "punch");
    assert_eq!((r["theme"].as_str(), r["copied"].as_bool()), (Some("punch-2"), Some(false)));
    // A key with no library behind it is the track's own, as before.
    let mut g = story(TALK, "long", true);
    add_theme(&mut g.s, "red", red);
    assert_eq!(apply_track(&mut g, "red")["copied"], false);
    // The migrated quote look is the track's "quote-gradient": no copy.
    let mut h = story(TALK, "long", true);
    h.s.execute("captions.setRule", json!({"kind": "quotedSpeech", "theme": "quote-gradient"})).unwrap();
    assert_eq!(apply_track(&mut h, "quote-gradient")["copied"], false);
    // Unknown everywhere.
    assert!(f.s.execute("captions.applyTheme", json!({"theme": "no-such-theme", "target": "track"})).is_err());
}

/// `captions.setTheme` patches a theme of the track; slider steps with a merge key are one undo step.
#[test]
fn set_theme_with_a_merge_key_over_three_slider_steps_is_one_undo_step() {
    let mut f = story(TALK, "long", true);
    apply_track(&mut f, "punch");
    let applied = track0(&f.s).themes["punch"].clone();
    for w in [0.01, 0.012, 0.014] {
        let r = f.s.execute("captions.setTheme", json!({"stroke": {"width": w}, "merge": "theme-stroke"})).unwrap();
        assert_eq!((r["changed"].as_bool(), r["modified"].as_bool()), (Some(true), Some(true)));
    }
    let th = track0(&f.s).themes["punch"].clone();
    assert_eq!((th.stroke.width, th.modified, th.library_id.as_deref()), (0.014, true, Some("punch")));
    assert_eq!(th.stroke.colour, applied.stroke.colour, "an object patch keeps the other fields");
    f.s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(track0(&f.s).themes["punch"], applied);
    f.s.execute("edit.redo", json!({})).unwrap();
    assert_eq!(track0(&f.s).themes["punch"].stroke.width, 0.014);

    // Nested patches, a fill is replaced whole, another theme by key.
    f.s.execute("captions.setTheme", json!({"active": {"colour": [0.0, 1.0, 0.0, 1.0]}, "text": {"size": 0.05}})).unwrap();
    let th = track0(&f.s).themes["punch"].clone();
    assert_eq!((th.active.colour, th.active.kind, th.text.size, th.text.font.as_str()), ([0.0, 1.0, 0.0, 1.0], applied.active.kind, 0.05, "Inter"));
    f.s.execute("captions.setTheme", json!({"fill": {"gradient": {"stops": [[0.0, [1.0, 0.0, 0.0, 1.0]], [1.0, [0.0, 0.0, 1.0, 1.0]]]}}})).unwrap();
    assert!(matches!(track0(&f.s).themes["punch"].fill, Fill::Gradient { .. }));
    f.s.execute("captions.setTheme", json!({"fill": {"solid": [0.0, 1.0, 0.0, 1.0]}})).unwrap();
    assert_eq!(track0(&f.s).themes["punch"].fill, Fill::Solid([0.0, 1.0, 0.0, 1.0]));
    f.s.execute("captions.setTheme", json!({"theme": TRACK, "text": {"size": 0.07}})).unwrap();
    let t = track0(&f.s);
    assert_eq!((t.themes[TRACK].text.size, t.themes["punch"].text.size), (0.07, 0.05));
    assert!(!t.themes[TRACK].modified, "a theme with no library behind it is never modified");
    // The animation: Page In sets the old view too.
    f.s.execute("captions.setTheme", json!({"theme": "punch", "animation": {"pageIn": {"kind": "slideUp", "frames": 9}}})).unwrap();
    let a = track0(&f.s).themes["punch"].animation.clone();
    assert_eq!((a.page_in.kind, a.page_in.frames, a.page.in_frames), (effectcraft_project::caption_theme::PageKind::SlideUp, 9, 9));
    // An unchanged patch is no edit.
    let rev = f.s.revision;
    let r = f.s.execute("captions.setTheme", json!({"text": {"size": 0.05}})).unwrap();
    assert_eq!((r["changed"].as_bool(), f.s.revision), (Some(false), rev));
    // The paint of the theme reaches the captions.
    let l = layer_with(&f.s, "Welcome to the show.");
    let KV::Text(doc) = &l.props.prop("text/sourceText").unwrap().value else { panic!("text") };
    assert_eq!(doc.fill, [0.0, 1.0, 0.0, 1.0]);
    // Refused, and nothing changes: no fields, an unknown theme, sizes that can't be drawn, a library link.
    let snap = track0(&f.s).themes.clone();
    assert!(f.s.execute("captions.setTheme", json!({})).is_err());
    assert!(f.s.execute("captions.setTheme", json!({"theme": "nope", "text": {"size": 0.05}})).is_err());
    assert!(f.s.execute("captions.setTheme", json!({"text": {"size": 9.0}})).is_err());
    assert!(f.s.execute("captions.setTheme", json!({"text": {"font": ""}})).is_err());
    assert!(f.s.execute("captions.setTheme", json!({"fill": {"gradient": {"stops": []}}})).is_err());
    assert!(f.s.execute("captions.setTheme", json!({"text": 5})).is_err());
    assert!(f.s.execute_checked("captions.setTheme", json!({"libraryId": "x"})).is_err());
    assert_eq!(track0(&f.s).themes, snap);
}

/// The old commands write the same copy and mark it modified too (they edit the track's theme).
#[test]
fn the_old_style_commands_mark_a_library_theme_modified() {
    let mut f = story(TALK, "long", true);
    apply_track(&mut f, "classic");
    assert!(!track0(&f.s).themes["classic"].modified);
    f.s.execute("captions.setStyle", json!({"fill": [0.0, 0.0, 1.0, 1.0]})).unwrap();
    let t = track0(&f.s);
    assert_eq!((t.themes["classic"].modified, t.themes["classic"].fill.clone()), (true, Fill::Solid([0.0, 0.0, 1.0, 1.0])));
}

#[test]
fn update_theme_in_both_directions() {
    let st = store();
    let mut f = with_store(TALK, "long", true, &st);
    let neon = lib_theme(&st, "neon").unwrap();
    apply_track(&mut f, "neon");
    f.s.execute("captions.setTheme", json!({"fill": {"solid": [1.0, 0.0, 0.0, 1.0]}})).unwrap();
    assert!(track0(&f.s).themes["neon"].modified);

    // From the library: the edits go, the copy is the library's again; one undo step.
    let r = f.s.execute("captions.updateTheme", json!({"from": "library"})).unwrap();
    assert_eq!((r["libraryId"].as_str(), r["updated"].as_bool()), (Some("neon"), Some(true)));
    let t = track0(&f.s).themes["neon"].clone();
    assert_eq!((t.fill.clone(), t.modified, t.library_id.as_deref()), (neon.fill.clone(), false, Some("neon")));
    f.s.execute("edit.undo", json!({})).unwrap();
    assert!(track0(&f.s).themes["neon"].modified);

    // To the library: a built-in is read-only, so the copy becomes a new user theme.
    let r = f.s.execute("captions.updateTheme", json!({"from": "track", "name": "Red Neon"})).unwrap();
    let id = r["libraryId"].as_str().unwrap().to_string();
    assert_eq!((id.as_str(), r["created"].as_bool(), r["name"].as_str()), ("user/1", Some(true), Some("Red Neon")));
    let t = track0(&f.s).themes["neon"].clone();
    assert_eq!((t.library_id.as_deref(), t.modified), (Some("user/1"), false));
    assert_eq!(lib_theme(&st, &id).unwrap().fill, Fill::Solid([1.0, 0.0, 0.0, 1.0]));
    assert_eq!(lib_theme(&st, "neon").unwrap(), neon, "the built-in is unchanged");

    // To the library again: the user theme is overwritten, not duplicated.
    f.s.execute("captions.setTheme", json!({"fill": {"solid": [0.0, 1.0, 0.0, 1.0]}})).unwrap();
    assert!(track0(&f.s).themes["neon"].modified);
    let r = f.s.execute("captions.updateTheme", json!({"from": "track"})).unwrap();
    assert_eq!((r["libraryId"].as_str(), r["created"].as_bool()), (Some("user/1"), Some(false)));
    assert_eq!(lib_theme(&st, &id).unwrap().fill, Fill::Solid([0.0, 1.0, 0.0, 1.0]));
    assert_eq!(f.s.execute("captions.themes", json!({})).unwrap()["library"].as_array().unwrap().len(), BUILT_IN.len() + 1);

    // From the library after the track's copy was edited: the user theme's version comes back.
    f.s.execute("captions.setTheme", json!({"fill": {"solid": [0.0, 0.0, 1.0, 1.0]}})).unwrap();
    f.s.execute("captions.updateTheme", json!({"from": "library"})).unwrap();
    assert_eq!(track0(&f.s).themes["neon"].fill, Fill::Solid([0.0, 1.0, 0.0, 1.0]));

    // A project opened where the user theme doesn't exist: the embedded copy still renders.
    let other = store();
    let mut g = with_store(TALK, "long", true, &other);
    g.s.project = f.s.project.clone();
    let l = layer_with(&g.s, "Welcome to the show.");
    let KV::Text(doc) = &l.props.prop("text/sourceText").unwrap().value else { panic!("text") };
    assert_eq!(doc.fill, [0.0, 1.0, 0.0, 1.0]);
    let r = g.s.execute("captions.themes", json!({})).unwrap();
    let row = r["track"]["themes"].as_array().unwrap().iter().find(|x| x["key"] == "neon").unwrap().clone();
    assert_eq!((row["libraryId"].as_str(), row["inLibrary"].as_bool()), (Some("user/1"), Some(false)));
    let e = g.s.execute("captions.updateTheme", json!({"from": "library"})).unwrap_err().to_string();
    assert!(e.contains("no longer has"), "{e}");
    assert_eq!(track0(&g.s).themes["neon"].fill, Fill::Solid([0.0, 1.0, 0.0, 1.0]), "a failed update leaves the copy");
    // It can be saved there again, as a new user theme.
    let r = g.s.execute("captions.updateTheme", json!({"from": "track"})).unwrap();
    assert_eq!((r["created"].as_bool(), r["libraryId"].as_str()), (Some(true), Some("user/1")));

    // Bad parameters: no direction, an unknown one, a theme that didn't come from the library.
    assert!(f.s.execute("captions.updateTheme", json!({})).is_err());
    assert!(f.s.execute("captions.updateTheme", json!({"from": "sideways"})).is_err());
    assert!(f.s.execute("captions.updateTheme", json!({"from": "library", "theme": TRACK})).is_err());
    assert!(f.s.execute("captions.updateTheme", json!({"from": "library", "theme": "nope"})).is_err());
}

// ---------------------------------------------------------------- caption boxes

fn caption_box(l: &Layer) -> Option<&effectcraft_project::PropGroup> {
    effectcraft_project::caption_box::get(l)
}

fn enum_at(g: &effectcraft_project::PropGroup, m: &str) -> u32 {
    match g.get(m).map(|p| &p.value) {
        Some(KV::Enum(e)) => *e,
        v => panic!("{m}: {v:?}"),
    }
}

fn scalar_at(g: &effectcraft_project::PropGroup, m: &str) -> f64 {
    match g.get(m).map(|p| &p.value) {
        Some(KV::Scalar(v)) => *v,
        v => panic!("{m}: {v:?}"),
    }
}

/// Subtitle Box gives every caption a line box, Highlighter a pill keyed to each spoken word, and
/// a theme without either (Classic) takes ours off; the group is no Layer Styles menu style.
#[test]
fn box_themes_write_the_caption_box_and_others_take_it_off() {
    use effectcraft_project::caption_box as cb;
    assert!(!effectcraft_project::styles::STYLES.iter().any(|s| s.0 == cb::GROUP), "not a menu / dialog style");
    for sequence in [true, false] {
        let mut f = story(TALK, "short", sequence);
        f.s.execute("captions.applyTheme", json!({"theme": "subtitle-box", "target": "track"})).unwrap();
        let layers = caption_layers(&f.s);
        assert!(!layers.is_empty());
        for l in &layers {
            let g = caption_box(l).unwrap_or_else(|| panic!("no caption box on `{}`", l.name));
            assert_eq!((enum_at(g, "kind"), enum_at(g, "activeKind")), (cb::KIND_LINES, cb::ACTIVE_NONE), "{}", l.name);
            assert_eq!(scalar_at(g, "opacity"), 60.0);
            assert!((scalar_at(g, "padding") - 0.22).abs() < 1e-9);
        }
        // `layer.style.list` doesn't offer it as a style.
        let r = f.s.execute("layer.style.list", json!({"layer": layers[0].id.0})).unwrap();
        assert!(r["styles"].as_array().unwrap().iter().all(|x| x["style"] != cb::GROUP), "{r}");
        assert!(r["available"].as_array().unwrap().iter().all(|x| x["style"] != cb::GROUP), "{r}");
        // A style the user added stays through a paint edit of the theme's box.
        let l0 = layers[0].id;
        f.s.execute("layer.style.stroke", json!({"layers": [l0.0]})).unwrap();
        f.s.execute("captions.setTheme", json!({"background": {"colour": [1.0, 0.0, 0.0, 1.0]}})).unwrap();
        let l = f.s.active_comp().unwrap().layer(l0).cloned().expect("a paint edit keeps the pages");
        assert!(l.layer_styles().and_then(|g| g.sub("stroke")).is_some(), "the user's stroke stays");
        assert_eq!(caption_box(&l).unwrap().get("color").unwrap().value, KV::Color([1.0, 0.0, 0.0, 1.0]));
        // Highlighter: no box, a pill on the spoken word, held at each word's start.
        f.s.execute("captions.applyTheme", json!({"theme": "highlighter", "target": "track"})).unwrap();
        for l in caption_layers(&f.s) {
            let g = caption_box(&l).unwrap_or_else(|| panic!("no caption box on `{}`", l.name));
            assert_eq!((enum_at(g, "kind"), enum_at(g, "activeKind")), (cb::KIND_NONE, cb::ACTIVE_BOX), "{}", l.name);
            assert_eq!(g.get("activeColor").unwrap().value, KV::Color([0.49f32, 0.3, 1.0, 1.0].map(f64::from)));
            let keys = &g.get("activeWord").unwrap().keys;
            let words = effectcraft_captions::sync::layer_text(&l).split_whitespace().count();
            assert_eq!(keys.len(), words, "{}: one key a word (TALK's words start apart)", l.name);
            assert_eq!(keys[0].time, Tick::ZERO, "word 0 from the layer's start, as the active-word selectors");
            for (i, k) in keys.iter().enumerate() {
                assert_eq!(k.value, KV::Scalar(i as f64));
                assert_eq!(k.in_interp, effectcraft_keyframe::Interp::Hold);
            }
            assert!(keys.windows(2).all(|w| w[0].time < w[1].time));
        }
        // Classic: none.
        f.s.execute("captions.applyTheme", json!({"theme": "classic", "target": "track"})).unwrap();
        assert!(caption_layers(&f.s).iter().all(|l| caption_box(l).is_none()), "Classic has no box");
    }
}

/// On a single-word track the pill covers the one word a caption shows (no keys); a theme's
/// background is validated and `setTheme {background}` reaches the layers.
#[test]
fn single_word_pills_and_set_theme_background() {
    use effectcraft_project::caption_box as cb;
    let mut f = story(TALK, "single", true);
    f.s.execute("captions.applyTheme", json!({"theme": "highlighter", "target": "track"})).unwrap();
    let layers = caption_layers(&f.s);
    assert!(!layers.is_empty());
    for l in &layers {
        let p = caption_box(l).unwrap().get("activeWord").unwrap().clone();
        assert!(p.keys.is_empty());
        assert_eq!(p.value, KV::Scalar(cb::ALL_WORDS));
    }
    assert!(f.s.execute("captions.setTheme", json!({"background": {"kind": "block", "padding": 5.0}})).is_err());
    assert!(f.s.execute("captions.setTheme", json!({"background": {"kind": "sideways"}})).is_err());
    let r = f.s.execute("captions.setTheme", json!({"background": {"kind": "block"}})).unwrap();
    assert_eq!(r["modified"], true);
    for l in caption_layers(&f.s) {
        let g = caption_box(&l).unwrap();
        assert_eq!((enum_at(g, "kind"), enum_at(g, "activeKind")), (cb::KIND_BLOCK, cb::ACTIVE_BOX));
    }
}

/// A second sync of box-themed captions changes nothing (the group's uids and keys are rebuilt
/// the same).
#[test]
fn rendering_captions_again_changes_nothing_with_box_themes() {
    let check = |s: &Session, what: &str| {
        let cid = s.active_comp_id().unwrap();
        let mut p = (*s.project).clone();
        let mut before = (*s.project).clone();
        before.items.remove(&cid);
        let changed = effectcraft_captions::sync::sync_comp(&before, &mut p, cid, effectcraft_captions::sync::SyncOpts { quiet: true, this_scope: false });
        assert!(!changed, "{what}: a second render changed the captions");
        assert!(p.same_content(&s.project), "{what}");
    };
    for theme in ["subtitle-box", "highlighter", "bold-box"] {
        for (mode, sequence) in [("long", true), ("short", true), ("single", true), ("short", false)] {
            let mut f = story(TALK, mode, sequence);
            f.s.execute("captions.applyTheme", json!({"theme": theme, "target": "track"})).unwrap();
            assert!(caption_layers(&f.s).iter().all(|l| caption_box(l).is_some()), "{theme} in {mode}");
            check(&f.s, &format!("{theme} in {mode}"));
            // Underline instead of the pill, and a box round the block too.
            f.s.execute("captions.setTheme", json!({"active": {"kind": "underline"}, "background": {"kind": "block"}})).unwrap();
            check(&f.s, &format!("{theme} in {mode}, underline"));
        }
    }
}

/// A box round the lines takes its padding on each side when a line is checked for fit (so a
/// padded box theme pages earlier); a word pill doesn't.
#[test]
fn line_box_padding_is_part_of_the_fit() {
    use effectcraft_project::caption_theme::BoxKind;
    let pl = effectcraft_project::captions::Placement::for_comp(1920, 1080);
    let mut t = CaptionTheme::default();
    let fits = |t: &CaptionTheme, text: &str| effectcraft_captions::place::theme_fits(t, &pl, 1920, 1080, text);
    let words: Vec<&str> = "the quick brown fox jumps over the lazy dog again and again until the line is far too long for any caption".split(' ').collect();
    let n = (1..=words.len()).take_while(|k| fits(&t, &words[..*k].join(" "))).last().unwrap();
    assert!(n < words.len(), "the test text must overflow");
    let line = words[..n].join(" ");
    t.background.kind = BoxKind::Word;
    t.background.padding = 2.0;
    assert!(fits(&t, &line), "a word pill doesn't change what fits");
    t.background.kind = BoxKind::Lines;
    assert!(!fits(&t, &line), "a line box's padding does");
}

// ---------------------------------------------------------------- W1 render review

/// The left and right edges (layer space) of word `w` of a caption at comp time `t`, and its
/// glyphs' fill colours.
fn word_extent(s: &Session, l: &Layer, t: f64, w: usize) -> (f64, f64, Vec<[f32; 4]>) {
    let cid = s.active_comp_id().unwrap();
    let comp = s.project.comp(cid).unwrap();
    let ctx = effectcraft_render::EvalCtx::new(&s.project, cid, comp, Tick::from_seconds_f64(t));
    let g = effectcraft_render::text::text_geom(&ctx, l).expect("a text layer");
    let sp = effectcraft_captions::anim::char_spans(&g.doc.text).get(w).cloned().expect("the word");
    let (mut x0, mut x1, mut fills) = (f64::INFINITY, f64::NEG_INFINITY, vec![]);
    for x in g.glyphs.iter().filter(|x| x.char_index >= sp.at && x.char_index < sp.at + sp.len()) {
        let Some(b) = effectcraft_path::bounds(std::slice::from_ref(&x.local)) else { continue };
        for (px, py) in [(b.x0, b.y0), (b.x1, b.y0), (b.x0, b.y1), (b.x1, b.y1)] {
            let p = x.m.apply(effectcraft_geom::vec3(px, py, 0.0));
            x0 = x0.min(p.x);
            x1 = x1.max(p.x);
        }
        fills.push(x.fill);
    }
    (x0, x1, fills)
}

/// W1 render review (2026-10-17): Punch's supersized spoken word keeps the spaces beside it (its
/// neighbours on the line move aside; it covered the space after it: "1900S.HE", "FROMTHE") and
/// is yellow (the theme's "yellow active word, supersize": it stayed white).
#[test]
fn punch_supersized_word_keeps_its_spaces_and_is_yellow() {
    let st = store();
    let mut f = with_store(&[("Regression", 0.2, 0.6), ("suites", 0.65, 0.75), ("are", 0.8, 0.9), ("fun.", 0.95, 1.4)], "short", false, &st);
    apply_track(&mut f, "punch");
    let l = caption_layers(&f.s).into_iter().next().expect("a caption");
    let theme = lib_theme(&st, "punch").unwrap();
    assert!(theme.active.tint);
    // Two lines ("REGRESSION" / "SUITES ARE FUN."). Spoken: "SUITES" at 0.7 s (supersized),
    // "FUN." at 1.0 s (both words before it on its line at rest).
    let (_, r0, fills) = word_extent(&f.s, &l, 0.7, 1);
    let (l1, ..) = word_extent(&f.s, &l, 0.7, 2);
    let (_, r0_rest, rest_fills) = word_extent(&f.s, &l, 1.0, 1);
    let (l1_rest, ..) = word_extent(&f.s, &l, 1.0, 2);
    let (gap, rest_gap) = (l1 - r0, l1_rest - r0_rest);
    assert!(rest_gap > 0.0, "a space between the words at rest ({rest_gap})");
    assert!(gap > rest_gap * 0.9, "the supersized word kept the space after it: {gap:.1} px, at rest {rest_gap:.1} px");
    let yellow = theme.active.colour;
    assert!(fills.iter().all(|c| (c[0] - yellow[0]).abs() < 0.01 && (c[2] - yellow[2]).abs() < 0.01), "spoken word yellow: {fills:?}");
    assert!(rest_fills.iter().all(|c| c[2] > 0.99), "a word not spoken stays white: {rest_fills:?}");
}

/// The room a supersized word makes is the Supersize look's, not Punch's: the old
/// Supersize highlight on the Classic theme (a `captions.setStyle`, as in a v1 project) keeps the
/// spaces on both sides of the spoken word too.
#[test]
fn a_supersized_word_keeps_its_spaces_in_any_theme() {
    let st = store();
    let mut f = with_store(&[("Regression", 0.2, 0.6), ("suites", 0.65, 0.75), ("are", 0.8, 0.9), ("fun.", 0.95, 1.4)], "long", false, &st);
    apply_track(&mut f, "classic");
    f.s.execute("captions.setStyle", json!({"highlight": "supersize"})).unwrap();
    let l = caption_layers(&f.s).into_iter().next().expect("a caption");
    // Spoken: "suites" (index 1) at 0.7 s, between two words on the line. At rest: "fun." is spoken
    // at 1.0 s, and moves the three words before it together.
    let (_, r0, _) = word_extent(&f.s, &l, 0.7, 0);
    let (l1, r1, _) = word_extent(&f.s, &l, 0.7, 1);
    let (l2, ..) = word_extent(&f.s, &l, 0.7, 2);
    let (_, r0_rest, _) = word_extent(&f.s, &l, 1.0, 0);
    let (l1_rest, r1_rest, _) = word_extent(&f.s, &l, 1.0, 1);
    let (l2_rest, ..) = word_extent(&f.s, &l, 1.0, 2);
    let (before, after) = (l1 - r0, l2 - r1);
    let (before_rest, after_rest) = (l1_rest - r0_rest, l2_rest - r1_rest);
    assert!(before_rest > 0.0 && after_rest > 0.0, "spaces at rest: {before_rest} {after_rest}");
    assert!(r1 - l1 > r1_rest - l1_rest, "the spoken word is bigger");
    assert!(before > before_rest * 0.9, "the space before the spoken word: {before:.1} px, at rest {before_rest:.1}");
    assert!(after > after_rest * 0.9, "the space after the spoken word: {after:.1} px, at rest {after_rest:.1}");
}

/// Every built-in theme renders a frame in every length, in a composition and in a
/// sequence, while a word is spoken and at rest (no panic, and the captions draw something).
#[test]
fn every_builtin_theme_renders_in_every_length_and_view() {
    let words = [("Regression", 0.2, 0.6), ("suites", 0.65, 0.75), ("are", 0.8, 0.9), ("fun.", 0.95, 1.4), ("Really", 1.5, 1.8), ("quite", 1.85, 2.0)];
    for sequence in [false, true] {
        for mode in ["long", "short", "single"] {
            for id in BUILT_IN {
                let st = store();
                let mut f = with_store(&words, mode, sequence, &st);
                apply_track(&mut f, id);
                let cid = f.s.active_comp_id().unwrap();
                for t in [0.7, 1.0, 1.9, 2.4] {
                    let img = effectcraft_render::render_frame(&f.s.project, cid, Tick::from_seconds_f64(t), 0.5);
                    assert!(img.width > 0 && img.data.iter().all(|p| p.iter().all(|c| c.is_finite())), "{id} {mode} sequence={sequence} t={t}");
                }
            }
        }
    }
}

// ---------------------------------------------------------------- theme model gaps

/// A caption layer's block in comp space, horizontally: (left, right) (its rest position, anchor
/// and laid-out bounds; Single word: the first key's text).
fn block_x(l: &Layer) -> (f64, f64) {
    let v = |path: &str| match l.props.prop(path).map(|p| p.value.clone()) {
        Some(KV::Vec3(a)) => [a[0], a[1]],
        Some(KV::Vec2(a)) => a,
        _ => [f64::NAN; 2],
    };
    let (pos, anchor) = (v("transform/position"), v("transform/anchor"));
    let doc = l.props.prop("text/sourceText").map(|p| p.keys.first().map_or(&p.value, |k| &k.value)).and_then(|x| match x {
        KV::Text(d) => Some(d.as_ref().clone()),
        _ => None,
    });
    let b = doc.map_or([f64::NAN; 4], |d| effectcraft_text::layout_doc(&d).bounds);
    (pos[0] - anchor[0] + b[0], pos[0] - anchor[0] + b[2])
}

/// Lower Third keeps its block on the left safe margin (it was left-aligned text in
/// a centred block); `hAnchor: right` puts it on the right margin; `captions.info` reports it;
/// files without `hAnchor` read as centred (the earlier parity fixtures render unchanged).
#[test]
fn lower_third_keeps_to_the_left_margin_and_right_mirrors_it() {
    use effectcraft_project::captions::{HAnchor, Placement};
    for mode in ["long", "single"] {
        let mut f = story(TALK, mode, true);
        let key = apply_track(&mut f, "lower-third")["theme"].as_str().unwrap().to_string();
        let pl = track0(&f.s).track_theme().layout.placement.expect("Lower Third places its words");
        assert_eq!(pl.h_anchor, HAnchor::Left);
        let [ml, _, mr, _] = effectcraft_captions::place::usable(&pl, 1920, 1080);
        for l in caption_layers(&f.s) {
            let (left, right) = block_x(&l);
            // (Single word: each word's own side bearing, against the widest word's block)
            assert!((left - ml).abs() < 3.0, "{mode}: the block starts at the left margin {ml}: {left}..{right}");
        }
        let info = f.s.execute("captions.info", json!({})).unwrap();
        assert_eq!(info["tracks"][0]["themes"][&key]["layout"]["placement"]["hAnchor"], "left", "{mode}");
        f.s.execute("captions.setTheme", json!({"layout": {"placement": {"hAnchor": "right"}}})).unwrap();
        for l in caption_layers(&f.s) {
            let (left, right) = block_x(&l);
            assert!(right <= mr + 3.0 && (mode == "single" || (right - mr).abs() < 1.0), "{mode}: the block ends at the right margin {mr}: {left}..{right}");
        }
    }
    // Old files: no `hAnchor`, centred; a centred placement writes none.
    let old: Placement = serde_json::from_value(json!({"anchor": "bottom", "marginX": 0.1})).unwrap();
    assert_eq!(old.h_anchor, HAnchor::Centre);
    assert!(serde_json::to_value(old).unwrap().get("hAnchor").is_none());
    // `captions.setPlacement` takes it too.
    let mut f = story(TALK, "long", true);
    f.s.execute("captions.setPlacement", json!({"hAnchor": "left"})).unwrap();
    assert_eq!(track0(&f.s).placement.h_anchor, HAnchor::Left);
    assert!(f.s.execute("captions.setPlacement", json!({"hAnchor": "up"})).is_err());
}

/// Cinematic sets its lower-case letters in small capitals instead of upper case.
#[test]
fn cinematic_uses_small_caps() {
    let t = library().into_iter().find(|l| l.id == "cinematic").unwrap().caption_theme().unwrap();
    assert!(t.text.small_caps);
    assert_eq!(t.text.case, effectcraft_project::caption_theme::Case::AsSpoken);
    let mut f = story(TALK, "long", true);
    apply_track(&mut f, "cinematic");
    let l = caption_layers(&f.s).into_iter().next().unwrap();
    let KV::Text(doc) = &l.props.prop("text/sourceText").unwrap().value else { panic!("text") };
    assert!(doc.small_caps && !doc.all_caps, "the layer's text is set in small caps");
}

/// The old Style view names every active-word kind (Glow, Bounce, Shake, Box,
/// Underline read as "none" before), "none" clears them, and the help lists them all.
#[test]
fn every_active_kind_is_named_in_the_style_view() {
    use effectcraft_project::caption_theme::ActiveKind;
    let mut f = story(TALK, "short", true);
    for k in ActiveKind::ALL {
        f.s.execute("captions.setAnimation", json!({"active": {"kind": k.id()}})).unwrap();
        let info = f.s.execute("captions.info", json!({})).unwrap();
        assert_eq!(info["tracks"][0]["style"]["highlight"], k.id(), "{k:?}");
    }
    f.s.execute("captions.setAnimation", json!({"active": {"kind": "box"}})).unwrap();
    f.s.execute("captions.setStyle", json!({"highlight": "none"})).unwrap();
    assert_eq!(track0(&f.s).track_theme().active.kind, ActiveKind::None, "none clears the box");
    f.s.execute("captions.setStyle", json!({"highlight": "underline"})).unwrap();
    assert_eq!(track0(&f.s).track_theme().active.kind, ActiveKind::Underline);
    assert!(f.s.execute("captions.setStyle", json!({"highlight": "sparkle"})).is_err());
    // A Length change keeps a newer look, as it did while the view read it as "none".
    f.s.execute("captions.setAnimation", json!({"active": {"kind": "glow"}})).unwrap();
    f.s.execute("captions.resegment", json!({"mode": "long"})).unwrap();
    assert_eq!(track0(&f.s).track_theme().active.kind, ActiveKind::Glow);
    for id in ["captions.setAnimation", "captions.setStyle", "captions.generate"] {
        let help = effectcraft_engine::commands::find(id).unwrap().params;
        for k in ActiveKind::ALL {
            assert!(help.contains(&format!("|{}", k.id())) || help.contains(&format!("{}|", k.id())), "{id}'s help names {}: {help}", k.id());
        }
    }
}

/// The quoted-speech rule may use a library theme: it is copied into the track (one
/// undo step) and quoted words take it.
#[test]
fn the_quote_rule_can_use_a_library_theme() {
    let mut f = story(MARKED, "long", true);
    assert!(!track0(&f.s).themes.contains_key("neon"));
    let steps = f.s.history.undo.len();
    let r = f.s.execute("captions.setRule", json!({"kind": "quotedSpeech", "theme": "neon"})).unwrap();
    assert_eq!(r["theme"], "neon");
    assert_eq!(f.s.history.undo.len(), steps + 1);
    let t = track0(&f.s);
    assert_eq!(t.themes.get("neon").and_then(|x| x.library_id.as_deref()), Some("neon"), "a copy of the library's");
    let bs = blocks(&mut f.s);
    assert_eq!(from(&block_at(&bs, 1.0)), ("neon", "rule"), "the quote");
    assert_eq!(from(&block_at(&bs, 3.2)).1, "track");
    // An id neither has is refused.
    assert!(f.s.execute("captions.setRule", json!({"kind": "quotedSpeech", "theme": "no-such-theme"})).is_err());
    f.s.execute("edit.undo", json!({})).unwrap();
    assert!(!track0(&f.s).themes.contains_key("neon"));
}

/// A selection over two speakers is themed in one `captions.applyTheme` (a word
/// span per source) and one undo step; one undo restores both.
#[test]
fn a_theme_over_two_speakers_is_one_step() {
    let mut f = story(TALK, "long", true);
    let second = f.s.execute("file.import", json!({"paths": ["/m/second.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    let w: Vec<Value> =
        [("Hello", 0.2, 0.5), ("there", 0.55, 0.9), ("friends.", 0.95, 1.4)].iter().map(|(w, a, b)| json!({"text": w, "start": a, "end": b})).collect();
    f.s.execute("captions.setTranscript", json!({"item": second, "words": w, "covered": [[0, 12]]})).unwrap();
    f.s.execute("clip.add", json!({"item": second, "lane": 1, "time": 9})).unwrap();
    add_theme(&mut f.s, "red", red);
    let bs = blocks(&mut f.s);
    let last = bs.last().unwrap().clone();
    let first = bs.first().unwrap().clone();
    assert_ne!(first["source"], last["source"], "two sources: {bs:?}");
    let span = |b: &Value| {
        let ws = b["words"].as_array().unwrap();
        json!({"source": b["source"], "from": ws[0]["media"][0], "to": ws[ws.len() - 1]["media"][0]})
    };
    let steps = f.s.history.undo.len();
    let r = f.s.execute("captions.applyTheme", json!({"theme": "red", "target": {"words": [span(&first), span(&last)]}})).unwrap();
    assert_eq!(r["marks"], 2, "{r}");
    assert_eq!(f.s.history.undo.len(), steps + 1, "one undo step");
    let bs = blocks(&mut f.s);
    assert_eq!(from(bs.first().unwrap()), ("red", "words"));
    assert_eq!(from(bs.last().unwrap()), ("red", "words"));
    f.s.execute("edit.undo", json!({})).unwrap();
    let bs = blocks(&mut f.s);
    assert!(bs.iter().all(|b| from(b).1 == "track"), "one undo restores both");
    assert!(f.s.execute("captions.applyTheme", json!({"theme": "red", "target": {"words": []}})).is_err());
}

// ---------------------------------------------------------------- the hover preview's clone

/// A theme applied to a clone of the project re-syncs the caption layers
/// on it: they end up exactly as `captions.applyTheme` leaves them (the fill changes), and the
/// session's own project is untouched.
#[test]
fn a_theme_applied_to_a_clone_resyncs_its_caption_layers() {
    let mut f = story(TALK, "long", true);
    let cid = f.s.active_comp_id().unwrap();
    let look = effectcraft_engine::looks::find_caption_theme(None, "neon").expect("the built-in neon theme");
    let fill_of = |p: &effectcraft_project::Project| {
        let l = p.comp(cid).unwrap().layers.iter().filter(|l| l.caption.is_some()).min_by_key(|l| l.in_point).cloned().unwrap();
        let KV::Text(doc) = &l.props.prop("text/sourceText").unwrap().value else { panic!("text") };
        (doc.fill, serde_json::to_value(&l).unwrap())
    };
    let before = f.s.project.clone();
    let (fill0, json0) = fill_of(&before);
    let mut clone = (*before).clone();
    effectcraft_engine::looks::apply_theme_to_clone(&mut clone, cid, track0(&f.s).id, &look).unwrap();
    let (fill1, json1) = fill_of(&clone);
    assert_ne!(fill0, fill1, "the clone's caption took the theme's fill");
    assert_eq!(fill_of(&f.s.project).1, json0, "the session's project is untouched");
    assert!(Arc::ptr_eq(&before, &f.s.project), "no edit happened");
    // The same caption layer the command makes.
    apply_track(&mut f, "neon");
    let mut d = vec![];
    diff_paths(&fill_of(&f.s.project).1, &json1, String::new(), &mut d);
    assert!(d.is_empty(), "{d:#?}");
}

fn diff_paths(a: &Value, b: &Value, path: String, out: &mut Vec<String>) {
    match (a, b) {
        (Value::Object(x), Value::Object(y)) => {
            for k in x.keys().chain(y.keys()) {
                diff_paths(x.get(k).unwrap_or(&Value::Null), y.get(k).unwrap_or(&Value::Null), format!("{path}/{k}"), out);
            }
        }
        (Value::Array(x), Value::Array(y)) if x.len() == y.len() => {
            for (i, (p, q)) in x.iter().zip(y).enumerate() {
                diff_paths(p, q, format!("{path}[{i}]"), out);
            }
        }
        _ if a != b => out.push(format!("{path}: {a} vs {b}")),
        _ => {}
    }
}

// ---------------------------------------------------------------- captions.editTheme

const YELLOW: [f32; 4] = [1.0, 0.9, 0.0, 1.0];

fn edit_words(f: &mut Fx, from: f64, to: f64, patch: Value) -> Value {
    f.s.execute("captions.editTheme", json!({"target": {"words": {"item": f.item, "from": from, "to": to}}, "patch": patch})).unwrap()
}

/// A fill on three words forks one copy of their theme, marks only them and leaves
/// the rest of the track as it was; the same patch again edits that copy (no second fork); undo
/// takes the copy and the mark together.
#[test]
fn a_fill_on_three_words_forks_one_theme() {
    let mut f = story(TALK, "long", true);
    let before = track0(&f.s);
    // "talk about rivers"
    let r = edit_words(&mut f, 2.3, 2.95, json!({"fill": {"solid": YELLOW}}));
    assert_eq!((r["forked"].as_bool(), r["marks"].as_u64(), r["changed"].as_bool()), (Some(true), Some(1), Some(true)), "{r}");
    let key = r["theme"].as_str().unwrap().to_string();
    assert_eq!(key, "track-1");
    let t = track0(&f.s);
    assert_eq!(t.themes.len(), before.themes.len() + 1);
    assert_eq!(t.themes[&key].fill, Fill::Solid(YELLOW));
    assert_eq!(t.themes[&key].name, "Track (edited)");
    assert_eq!(t.themes[TRACK], before.themes[TRACK], "the track's own theme is untouched");
    assert_eq!(t.marks.len(), 1);
    let bs = blocks(&mut f.s);
    assert_eq!(from(&block_at(&bs, 2.3)), (key.as_str(), "words"));
    assert_eq!(from(&block_at(&bs, 0.2)), (TRACK, "track"), "a caption outside the selection keeps the track's theme");
    assert_eq!(from(&block_at(&bs, 1.8)).0, TRACK, "the words before it in its caption too");
    // The same words again: the copy is theirs alone now, so it is edited in place.
    let r = edit_words(&mut f, 2.3, 2.95, json!({"stroke": {"width": 0.01}}));
    assert_eq!((r["forked"].as_bool(), r["theme"].as_str()), (Some(false), Some(key.as_str())), "{r}");
    let t = track0(&f.s);
    assert_eq!((t.themes.len(), t.marks.len()), (before.themes.len() + 1, 1));
    assert_eq!(t.themes[&key].stroke.width, 0.01);
    // A patch that changes nothing makes no undo step.
    let n = f.s.history.undo.len();
    let r = edit_words(&mut f, 2.3, 2.95, json!({"stroke": {"width": 0.01}}));
    assert_eq!(r["changed"], false);
    assert_eq!(f.s.history.undo.len(), n);
    f.s.execute("edit.undo", json!({})).unwrap();
    f.s.execute("edit.undo", json!({})).unwrap();
    let t = track0(&f.s);
    assert_eq!((t.themes == before.themes, t.marks.is_empty()), (true, true), "undo takes the copy and its mark together");
}

/// `track` edits the track's theme; a library theme becomes `modified`.
#[test]
fn a_track_patch_on_a_library_theme_sets_modified() {
    let mut f = story(TALK, "long", true);
    apply_track(&mut f, "punch");
    assert!(!track0(&f.s).themes["punch"].modified);
    let r = f.s.execute("captions.editTheme", json!({"target": "track", "patch": {"text": {"size": 0.071}}})).unwrap();
    assert_eq!((r["theme"].as_str(), r["forked"].as_bool(), r["changed"].as_bool()), (Some("punch"), Some(false), Some(true)));
    let t = track0(&f.s);
    assert!(t.themes["punch"].modified);
    assert_eq!(t.themes["punch"].text.size, 0.071);
    assert!(t.marks.is_empty());
}

/// Unknown keys are refused at any depth, as is the library link; an empty patch too.
#[test]
fn edit_theme_refuses_unknown_keys() {
    let mut f = story(TALK, "long", true);
    let mut edit = |patch: Value| f.s.execute("captions.editTheme", json!({"target": "track", "patch": patch}));
    let e = edit(json!({"colour": [1, 0, 0, 1]})).unwrap_err().to_string();
    assert!(e.contains("colour"), "{e}");
    let e = edit(json!({"text": {"fontSize": 3}})).unwrap_err().to_string();
    assert!(e.contains("text.fontSize"), "{e}");
    let e = edit(json!({"animation": {"pageIn": {"kinds": "fade"}}})).unwrap_err().to_string();
    assert!(e.contains("animation.pageIn.kinds"), "{e}");
    assert!(edit(json!({"libraryId": "punch"})).is_err());
    assert!(edit(json!({})).is_err());
    // Every optional part a file can leave out is a known key.
    for ok in [
        json!({"text": {"smallCaps": true}}),
        json!({"background": {"kind": "lines", "padding": 0.3}}),
        json!({"active": {"kind": "box", "motion": "shake"}}),
        json!({"animation": {"past": {"kind": "dim", "amount": 40}, "idle": {"kind": "float"}, "transition": {"kind": "crossfade", "frames": 4}}}),
        json!({"animation": {"wordIn": {"kind": "pop", "frames": 3}}}),
        json!({"fill": {"gradient": {"stops": [[0.0, [1, 0, 0, 1]], [1.0, [0, 0, 1, 1]]], "angle": 90}}}),
        json!({"future": {"opacity": 0.5}}),
    ] {
        edit(ok.clone()).unwrap_or_else(|e| panic!("{ok}: {e}"));
    }
    assert!(f.s.execute("captions.editTheme", json!({"target": "track"})).is_err(), "no patch");
}

/// Two selected captions get one copy of the theme they share (caption marks); a
/// slider drag (`merge`) is one undo step, the fork included.
#[test]
fn selected_captions_fork_once_and_a_drag_is_one_step() {
    let mut f = story(TALK, "long", true);
    let a = layer_with(&f.s, "Welcome to the show.").id.0;
    let b = layer_with(&f.s, "Today we talk about rivers and valleys.").id.0;
    let before = track0(&f.s);
    let n = f.s.history.undo.len();
    for size in [0.05, 0.055, 0.06] {
        f.s.execute("captions.editTheme", json!({"target": {"layers": [a, b]}, "patch": {"text": {"size": size}}, "merge": "captions.theme.text.size"}))
            .unwrap();
    }
    f.s.history.merge_key = None;
    assert_eq!(f.s.history.undo.len(), n + 1, "the drag is one undo step");
    let t = track0(&f.s);
    assert_eq!(t.themes.len(), before.themes.len() + 1, "one copy for both");
    assert!(!t.marks.is_empty() && t.marks.iter().all(|m| m.scope == Scope::Caption && m.theme == ThemeRef::Id("track-1".into())), "{:?}", t.marks);
    assert_eq!(t.themes["track-1"].text.size, 0.06);
    let bs = blocks(&mut f.s);
    assert_eq!(from(&block_at(&bs, 5.1)), (TRACK, "track"), "the third caption is untouched");
    f.s.execute("edit.undo", json!({})).unwrap();
    let t = track0(&f.s);
    assert_eq!((t.themes == before.themes, t.marks.is_empty()), (true, true));
}

/// A theme applied from the library goes first in the looks' recent list (the
/// gallery's most used themes).
#[test]
fn applying_a_library_theme_makes_it_recent() {
    let st = store();
    let mut f = with_store(TALK, "long", true, &st);
    apply_track(&mut f, "neon");
    apply_track(&mut f, "punch");
    let cfg: &dyn ConfigStore = st.as_ref();
    assert_eq!(effectcraft_engine::looks::read_store(Some(cfg)).recent[..2], ["punch".to_string(), "neon".to_string()]);
}

// ---------------------------------------------------------------- captions.setRules

/// `maxChars: 20` re-segments into shorter lines in one undo step; a drag with
/// `merge` is one step; out-of-range values clamp; nothing given is refused.
#[test]
fn set_rules_resegments_clamps_and_merges() {
    let mut f = story(TALK, "long", true);
    let longest = |s: &mut Session| {
        blocks(s).iter().flat_map(|b| b["text"].as_str().unwrap_or("").lines().map(|l| l.chars().count()).collect::<Vec<_>>()).max().unwrap_or(0)
    };
    assert!(longest(&mut f.s) > 20, "a Long line is longer to begin with");
    let n = f.s.history.undo.len();
    let r = f.s.execute("captions.setRules", json!({"maxChars": 20})).unwrap();
    assert_eq!(r["rules"]["maxChars"], 20);
    assert!(longest(&mut f.s) <= 20, "lines of at most 20 characters");
    assert_eq!(f.s.history.undo.len(), n + 1);
    f.s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(track0(&f.s).rules.max_chars, 42);
    // A drag: one step.
    let n = f.s.history.undo.len();
    for v in [2.0, 3.0, 4.0] {
        f.s.execute("captions.setRules", json!({"linger": v / 10.0, "merge": "captions.settings.linger"})).unwrap();
    }
    f.s.history.merge_key = None;
    assert_eq!(f.s.history.undo.len(), n + 1);
    assert_eq!(track0(&f.s).rules.linger, 0.4);
    // Clamped, and kept in order.
    f.s.execute("captions.setRules", json!({"lines": 9, "maxChars": 1, "wordsMax": 0, "cpsWarn": -3})).unwrap();
    let r = track0(&f.s).rules;
    assert_eq!((r.lines, r.max_chars, r.words_max, r.cps_warn), (4, 8, 1, 0.0));
    assert!(r.words_min <= r.words_max && r.words_target <= r.words_max);
    f.s.execute("captions.setRules", json!({"pageMin": 15})).unwrap();
    let r = track0(&f.s).rules;
    assert_eq!((r.page_min, r.page_max), (10.0, 10.0), "page min clamps to 10 and pushes the max");
    assert!(f.s.execute("captions.setRules", json!({})).is_err());
    assert!(f.s.execute("captions.setRules", json!({"lines": "two"})).is_err());
}

/// Two typed captions 1.5 s apart: the first stays up to the second, and with a shorter "Stay up
/// through pauses under" it ends soon after its own words.
#[test]
fn a_caption_leaves_at_a_pause_longer_than_the_join_gap() {
    let mut s = Session::new();
    s.execute("comp.new", json!({"name": "C", "width": 1280, "height": 720, "frameRate": 24, "duration": 12})).unwrap();
    s.execute("captions.addTrack", json!({"mode": "long"})).unwrap();
    s.execute("captions.add", json!({"time": 1.0, "duration": 2.0, "text": "The city is quiet."})).unwrap();
    s.execute("captions.add", json!({"time": 4.5, "duration": 2.0, "text": "The squad is not."})).unwrap();
    let first_end = |s: &mut Session| blocks(s)[0]["end"].as_f64().unwrap();
    assert!(first_end(&mut s) > 4.3, "{}", first_end(&mut s));
    s.execute("captions.setRules", json!({"joinGap": 0.5, "linger": 0.2})).unwrap();
    assert!(first_end(&mut s) < 3.6, "{}", first_end(&mut s));
    // An end set by hand stays where it was put when the rules change.
    s.execute("captions.setRules", json!({"joinGap": 2.0})).unwrap();
    let (layer, end) = (blocks(&mut s)[0]["layer"].clone(), first_end(&mut s));
    s.execute("clip.trim", json!({"layers": [layer], "edge": "out", "delta": 3.5 - end})).unwrap();
    let set = first_end(&mut s);
    assert!((set - 3.5).abs() < 0.05, "{set}");
    s.execute("captions.setRules", json!({"joinGap": 0.5})).unwrap();
    assert!((first_end(&mut s) - set).abs() < 1e-6, "{} was {set}", first_end(&mut s));
}

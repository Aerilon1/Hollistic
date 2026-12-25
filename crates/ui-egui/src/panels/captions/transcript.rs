//! The Captions panel's Transcript tab: the track's words as paragraphs, one per
//! caption, with the time and reading speed in a gutter. Words the recogniser doubted are orange,
//! fillers are struck through, the word being played has the accent background and the view follows
//! playback (unless you scrolled in the last 3 s). Click a word to jump there, double-click to edit
//! the caption (Enter keeps, Ctrl+Enter splits at the caret, Backspace at the start merges with the
//! one before), drag (or Shift-click) to select words and use the bar over them: Theme, Split here,
//! Merge, Delete, Quote, Copy. Find, Replace and Replace all and "Next uncertain word" sit above the
//! text. Hollistic: the tab is labelled Captions and edits captions only; cutting the video by its
//! words (the Cut from video / Keep only this, Find highlights, Remove fillers and
//! Remove pauses) moved to the Transcript panel (`panels/transcript_panel.rs`), which needs no
//! captions. Its Open Transcript button (`captions.transcript.openTranscript`) shows that panel.
//!
//! The list is virtualised: captions have different heights, kept in a table of heights ([`Table`])
//! per (revision, width, what is shown), and only the captions in the scroll area's viewport are
//! drawn. the table estimates a caption's height from its characters until the
//! caption has been laid out (in view); a laid-out height is kept by its text and width
//! ([`Measured`]), so the first frame of a long transcript lays out only what it shows. The filler
//! scan runs on a worker thread for a long transcript ([`FillerJob`]), and a drag past the list's
//! top or bottom scrolls it. Every command is a `captions.*` / `edit.*` command; this
//! file keeps only what the view needs (the selection, the editor, the find box).
//!
//! Stable names: [`reveal`] scrolls the tab to a caption layer (the caption lane uses it).

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use effectcraft_engine::project::{ItemId, Project};
use egui::text::{CCursor, CCursorRange, LayoutJob};
use egui::{Align2, Color32, FontId, Galley, Pos2, Rect, RichText, Sense, Stroke, TextFormat, pos2, vec2};
use serde_json::{Value, json};

use crate::EffectcraftApp;
use crate::i18n::{tr, tr_args};
use crate::panels::captions_panel::{clock, pending_edit, run, word_at};

/// The time / reading speed column.
const GUTTER: f32 = 58.0;
const PAD_X: f32 = 6.0;
const PAD_Y: f32 = 3.0;
/// Between two captions.
const GAP: f32 = 2.0;
const FONT: f32 = 12.5;
/// The least a caption takes: the gutter's two lines.
const MIN_H: f32 = 32.0;
/// A caption being edited: the editor and its checkbox.
const EDIT_H: f32 = 88.0;
const LOW: Color32 = Color32::from_rgb(240, 160, 60);
const FAST: Color32 = Color32::from_rgb(230, 80, 80);

/// One word of a caption, as `captions.info` gives it (comp seconds, media seconds).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Word {
    pub text: String,
    pub start: f64,
    pub end: f64,
    pub conf: f32,
    pub media: [f64; 2],
    /// The media start of its last transcript word (`media[0]` unless the word
    /// joins several: "five dollars." shown as "$5."); `None` from an older `captions.info`.
    pub media_last: Option<f64>,
    /// Emphasised (the automatic picks and the track's marks).
    pub emphasis: bool,
    /// Who says it (a speaker id of the track).
    pub speaker: Option<u32>,
}

/// One caption of the track.
#[derive(Clone, Debug, Default)]
pub struct Block {
    /// Its place in the track's block list (the `captions.panel.block.<i>` id).
    pub index: usize,
    /// The caption layer; none for a deleted caption (a tombstone).
    pub layer: Option<u64>,
    pub hidden: bool,
    pub text: String,
    pub start: f64,
    pub end: f64,
    pub cps: f64,
    pub fast: bool,
    pub quote: bool,
    /// It has settings of its own.
    pub own: bool,
    /// The words' source, as `captions.applyTheme` reads it.
    pub source: Value,
    pub words: Vec<Word>,
    /// The character range of each run of non-blank characters of `text` (its words, as shown).
    pub spans: Vec<(usize, usize)>,
    /// Who says its first word.
    pub speaker: Option<u32>,
    /// The track has speakers: the gutter holds a third line, the speaker's name.
    pub labelled: bool,
    /// Where `captions.split` splits it in the middle (`splitAt`; the
    /// middle of its own words, after the speaker's name), or `None` when it can't be split.
    pub split_at: Option<usize>,
    /// Its text was typed by hand: it no longer follows the transcript.
    pub typed: bool,
}

/// The character ranges of the runs of non-blank characters of `text`.
pub fn runs(text: &str) -> Vec<(usize, usize)> {
    let mut out = vec![];
    let mut start: Option<usize> = None;
    let mut n = 0;
    for (i, c) in text.chars().enumerate() {
        n = i + 1;
        if c.is_whitespace() {
            if let Some(s) = start.take() {
                out.push((s, i));
            }
        } else if start.is_none() {
            start = Some(i);
        }
    }
    if let Some(s) = start {
        out.push((s, n));
    }
    out
}

/// The blocks of one track of `captions.info`.
pub fn parse(track: &Value) -> Vec<Block> {
    let labelled = track["speakers"].as_array().is_some_and(|s| !s.is_empty());
    let num = |v: &Value, k: &str| v.get(k).and_then(Value::as_f64).unwrap_or(0.0);
    track["blocks"]
        .as_array()
        .map(|a| {
            a.iter()
                .enumerate()
                .map(|(index, b)| {
                    let text = b["text"].as_str().unwrap_or("").to_string();
                    let words: Vec<Word> = b["words"]
                        .as_array()
                        .map(|ws| {
                            ws.iter()
                                .map(|w| Word {
                                    text: w["text"].as_str().unwrap_or("").to_string(),
                                    start: num(w, "start"),
                                    end: num(w, "end"),
                                    conf: w.get("conf").and_then(Value::as_f64).unwrap_or(1.0) as f32,
                                    emphasis: w.get("emphasis").and_then(Value::as_bool).unwrap_or(false),
                                    speaker: w.get("speaker").and_then(Value::as_u64).and_then(|s| u32::try_from(s).ok()),
                                    media: [w["media"].get(0).and_then(Value::as_f64).unwrap_or(0.0), w["media"].get(1).and_then(Value::as_f64).unwrap_or(0.0)],
                                    media_last: w.get("mediaLast").and_then(Value::as_f64),
                                })
                                .collect()
                        })
                        .unwrap_or_default();
                    Block {
                        index,
                        layer: b["layer"].as_u64(),
                        hidden: b["hidden"].as_bool().unwrap_or(false),
                        spans: runs(&text),
                        text,
                        start: num(b, "start"),
                        end: num(b, "end"),
                        cps: num(b, "cps"),
                        fast: b["fast"].as_bool().unwrap_or(false),
                        quote: b["quote"].as_bool().unwrap_or(false),
                        own: b["overrides"].as_array().is_some_and(|o| !o.is_empty()),
                        typed: b["overrides"].as_array().is_some_and(|o| o.iter().any(|f| f.as_str() == Some("Text"))),
                        source: b["source"].clone(),
                        speaker: words.first().and_then(|w: &Word| w.speaker),
                        labelled,
                        // An older `captions.info` without it: the middle of two words or more.
                        split_at: match b.get("splitAt") {
                            Some(v) => v.as_u64().and_then(|x| usize::try_from(x).ok()),
                            None => (words.len() > 1).then_some(words.len() / 2),
                        },
                        words,
                    }
                })
                .collect()
        })
        .unwrap_or_default()
}

/// A selection of words: (block, word) from `a` to `b`, either way round.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sel {
    pub a: (usize, usize),
    pub b: (usize, usize),
}

impl Sel {
    /// (first, last), in reading order.
    pub fn ordered(&self) -> ((usize, usize), (usize, usize)) {
        if self.a <= self.b { (self.a, self.b) } else { (self.b, self.a) }
    }

    pub fn contains(&self, block: usize, word: usize) -> bool {
        let (f, l) = self.ordered();
        (block, word) >= f && (block, word) <= l
    }
}

/// A match of the find box: characters `a..b` of block `block`'s text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hit {
    pub block: usize,
    pub a: usize,
    pub b: usize,
}

/// A caption being edited.
#[derive(Clone, Debug, Default)]
pub struct Edit {
    pub layer: u64,
    pub block: usize,
    pub text: String,
    /// The word the caret starts at.
    pub word: usize,
    /// Just opened: focus the editor and put the caret in place.
    pub fresh: bool,
    /// "Always spell it this way".
    pub spell: bool,
}

/// What `edit.fillerPreview` found: comp-time ranges of fillers, by start.
#[derive(Clone, Debug, Default)]
pub struct Fillers {
    pub key: (u64, u64),
    pub ranges: Vec<(f64, f64)>,
    /// Counts the refreshes (part of the table's key).
    pub generation: u64,
}

/// The heights of the captions as they are laid out (the virtualised list's index).
#[derive(Clone, Debug, Default, PartialEq)]
struct TableKey {
    parsed: (u64, u64, u64),
    width: u32,
    hidden: bool,
    edit: Option<u64>,
    fillers: u64,
    /// [`Measured::generation`]: a caption laid out at another height than its
    /// estimate.
    measured: u64,
}

/// The heights of captions as laid out, by their text ([`text_key`]), at
/// one text width.
#[derive(Debug, Default)]
struct Measured {
    width: u32,
    heights: HashMap<u64, f32>,
    /// Counts the changes (part of the table's key).
    generation: u64,
}

/// The filler scan of a long transcript, on a worker thread (`Session`
/// isn't `Send`; the scan reads only the project): the latest request wins, and what it finds
/// shows on the next frame.
#[derive(Default)]
struct FillerJob {
    /// The request waiting: its (comp, revision) and the project.
    want: Option<((u64, u64), Arc<Project>)>,
    /// The (comp, revision) last asked for.
    asked: Option<(u64, u64)>,
    /// What the scan found, not shown yet.
    done: Option<((u64, u64), Vec<(f64, f64)>)>,
    /// The last answer handed out, handed out again when the same (comp,
    /// revision) is asked for again (the tab dropped it: "Show fillers" off and on).
    last: Option<((u64, u64), Vec<(f64, f64)>)>,
    running: bool,
    /// tests: the next scan on the worker panics.
    #[cfg(test)]
    panic_next: bool,
}

/// Held by the filler scan's thread: a thread that ends by a panic clears
/// `running` and the waiting request, so the next request starts a new thread (a normal end
/// clears them itself, under the lock, before a new thread can start).
struct WorkerEnd<'a>(&'a Mutex<FillerJob>);

impl Drop for WorkerEnd<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            let mut j = lock(self.0);
            j.running = false;
            j.want = None;
        }
    }
}

/// Transcripts with more words than this are scanned for fillers on a
/// worker thread; shorter ones right away (a scan that takes a fraction of a frame).
const SCAN_HERE: usize = 4_000;

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

#[derive(Clone, Debug, Default)]
struct Table {
    key: TableKey,
    /// The blocks shown (`Block::index`), in order.
    order: Vec<usize>,
    tops: Vec<f32>,
    heights: Vec<f32>,
    total: f32,
}

type Parsed = ((u64, u64, u64), Arc<Vec<Block>>);

/// The tab's state, kept in the panel's.
#[derive(Clone, Default)]
pub struct State {
    pub find: String,
    pub replace: String,
    pub match_case: bool,
    pub whole_word: bool,
    pub show_hidden: bool,
    /// "Show fillers" is on unless this is set.
    pub hide_fillers: bool,
    pub editing: Option<Edit>,
    pub sel: Option<Sel>,
    /// The match the find box is at.
    pub find_at: usize,
    parsed: Option<Parsed>,
    matches: Option<((u64, u64, u64), String, bool, bool, bool, Arc<Vec<Hit>>)>,
    table: Option<Arc<Table>>,
    fillers: Option<Fillers>,
    /// The (offset, height) the scroll area had last frame.
    view: (f32, f32),
    /// When the user last scrolled (egui time).
    user_scroll: f64,
    /// Next uncertain word: stop playing when the playhead passes this (comp seconds).
    until: Option<f64>,
    /// The uncertain word last visited.
    visiting: Option<(usize, usize)>,
    /// Scroll to this block (`Block::index`).
    reveal: Option<usize>,
    /// Scroll to this caption layer ([`reveal`]).
    pub reveal_layer: Option<u64>,
    /// The [`reveal`] asks for the caption's editor too.
    pub edit_revealed: bool,
    /// The caption the right-click menu is for.
    ctx_block: Option<usize>,
    /// Heights as laid out, and the filler scan's worker.
    measured: Arc<Mutex<Measured>>,
    filler_job: Arc<Mutex<FillerJob>>,
    /// A drag past the list's edge: how far to scroll on the next frame.
    autoscroll: f32,
    /// The caption (`Block::index`, [`text_key`]) that stayed put last
    /// frame: when the table changes, the scroll moves by how far its top moved, so it stays on
    /// screen where it was.
    anchor: Option<(usize, u64)>,
    /// The captions drawn last frame, by their (comp, track) and their
    /// text ([`text_key`]: what their laid-out height is kept by). not by
    /// the revision: an edit elsewhere or a job's result in a scrolling frame (the gate's flake)
    /// must not lose the anchor.
    drawn: Option<((u64, u64), Vec<u64>)>,
    /// The speaker being renamed in the gutter menu, and the name as typed.
    rename: Option<(usize, u32, String)>,
}

fn reveal_id() -> egui::Id {
    egui::Id::unique("captions-transcript-reveal")
}

/// Ask the Transcript tab to show caption layer `layer` (the Captions panel opens its Transcript
/// tab and scrolls to it on its next frame).
pub fn reveal(ctx: &egui::Context, layer: u64) {
    ctx.data_mut(|d| d.insert_temp(reveal_id(), layer));
}

fn reveal_edit_id() -> egui::Id {
    egui::Id::unique("captions-transcript-reveal-edit")
}

/// [`reveal`], and start editing the caption (a double-click on a caption clip in
/// the Edit view).
pub fn reveal_edit(ctx: &egui::Context, layer: u64) {
    reveal(ctx, layer);
    ctx.data_mut(|d| d.insert_temp(reveal_edit_id(), true));
}

/// Whether the pending [`reveal`] asked for the editor ([`reveal_edit`]), taken.
pub(crate) fn take_reveal_edit(ctx: &egui::Context) -> bool {
    ctx.data_mut(|d| d.remove_temp::<bool>(reveal_edit_id())).unwrap_or(false)
}

/// The pending [`reveal`] request, taken.
pub(crate) fn take_reveal(ctx: &egui::Context) -> Option<u64> {
    ctx.data_mut(|d| {
        let r = d.get_temp::<u64>(reveal_id());
        d.remove::<u64>(reveal_id());
        r
    })
}

#[derive(Clone, Copy)]
struct Colours {
    text: Color32,
    dim: Color32,
    faint: Color32,
    accent: Color32,
    hover: Color32,
    selected: Color32,
}

impl Colours {
    fn of(app: &EffectcraftApp) -> Colours {
        let t = app.tokens;
        Colours { text: t.text, dim: t.text_dim, faint: t.text_faint, accent: t.accent, hover: t.hover, selected: t.row_selected }
    }
}

/// Whether filler `ranges` (sorted by start) strike through `w`: they cover over half of it.
fn struck(ranges: &[(f64, f64)], w: &Word) -> bool {
    let len = (w.end - w.start).max(1e-3);
    let from = ranges.partition_point(|r| r.1 <= w.start);
    ranges.iter().skip(from).take_while(|r| r.0 < w.end).any(|r| (r.1.min(w.end) - r.0.max(w.start)) / len > 0.5)
}

/// The text of a block as a layout job: orange for doubted words, struck through for fillers.
fn job(b: &Block, width: f32, c: &Colours, ranges: &[(f64, f64)]) -> LayoutJob {
    let mut job = LayoutJob::default();
    let chars: Vec<char> = b.text.chars().collect();
    let aligned = b.spans.len() == b.words.len();
    let base = if b.hidden { c.faint } else { c.text };
    let plain = TextFormat { color: base, font_id: FontId::proportional(FONT), ..Default::default() };
    let mut at = 0;
    for (k, &(s, e)) in b.spans.iter().enumerate() {
        if s > at {
            let sep: String = chars.get(at..s).map(|x| x.iter().collect()).unwrap_or_default();
            job.append(&sep, 0.0, plain.clone());
        }
        let word: String = chars.get(s..e).map(|x| x.iter().collect()).unwrap_or_default();
        let w = if aligned { b.words.get(k) } else { None };
        let colour = if b.hidden {
            c.faint
        } else if w.is_some_and(|w| w.conf < 0.5) {
            LOW
        } else {
            c.text
        };
        let strike = if w.is_some_and(|w| struck(ranges, w)) { Stroke::new(1.0, colour) } else { Stroke::NONE };
        job.append(&word, 0.0, TextFormat { color: colour, strikethrough: strike, ..plain.clone() });
        at = e;
    }
    job.wrap.max_width = width.max(20.0);
    job
}

/// The key of a caption's laid-out height: its text.
fn text_key(b: &Block) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    b.text.hash(&mut h);
    b.labelled.hash(&mut h); // The gutter's third line
    h.finish()
}

/// The height of a caption's row from its laid-out text.
fn row_height(galley_h: f32) -> f32 {
    (galley_h + 2.0 * PAD_Y).max(MIN_H)
}

/// The least a caption takes in a track with speakers: the gutter's three lines.
const MIN_H_SPEAKERS: f32 = 44.0;

/// [`row_height`] of caption `b`: its gutter may hold a third line.
fn row_height_for(b: &Block, galley_h: f32) -> f32 {
    let h = row_height(galley_h);
    if b.labelled { h.max(MIN_H_SPEAKERS) } else { h }
}

/// A caption's height before it is laid out: its lines wrapped at `text_w` by the
/// average width of a character (`char_w`), `line_h` each.
fn estimate(b: &Block, text_w: f32, line_h: f32, char_w: f32) -> f32 {
    let per_line = (text_w.max(20.0) / char_w.max(1.0)).floor().max(1.0);
    let lines: f32 = b.text.split('\n').map(|l| (l.chars().count() as f32 / per_line).ceil().max(1.0)).sum();
    row_height(lines * line_h)
}

/// The table of heights. a caption laid out before (`measured`, by its text) has
/// that height, the rest an estimate; the font's line height and average character width come
/// from two short layouts.
fn build_table(painter: &egui::Painter, blocks: &[Block], key: TableKey, text_w: f32, c: &Colours, measured: &HashMap<u64, f32>) -> Table {
    let mut t = Table { key: key.clone(), ..Default::default() };
    let font = FontId::proportional(FONT);
    let line_h = painter.layout_no_wrap("Mg".into(), font.clone(), c.text).size().y;
    const SAMPLE: &str = "the quick brown fox jumps over the lazy dog, 1234";
    let char_w = painter.layout_no_wrap(SAMPLE.into(), font, c.text).size().x / SAMPLE.chars().count() as f32;
    let mut y = 0.0;
    for b in blocks.iter().filter(|b| key.hidden || !b.hidden) {
        let mut h = measured.get(&text_key(b)).copied().unwrap_or_else(|| estimate(b, text_w, line_h, char_w));
        if b.labelled {
            h = h.max(MIN_H_SPEAKERS);
        }
        if key.edit.is_some() && key.edit == b.layer {
            h = h.max(EDIT_H);
        }
        t.order.push(b.index);
        t.tops.push(y);
        t.heights.push(h);
        y += h + GAP;
    }
    t.total = (y - GAP).max(0.0);
    t
}

/// The top of caption `bi` (`Block::index`) in `t`, if it is shown.
fn anchor_top(t: &Table, bi: usize) -> Option<f32> {
    t.order.binary_search(&bi).ok().and_then(|oi| t.tops.get(oi).copied())
}

/// What was drawn of one caption this frame.
struct Vis {
    block: usize,
    rect: Rect,
    origin: Pos2,
    galley: Arc<Galley>,
}

/// The (caption, word) under `pos`: the caption whose row holds it (the nearest one when between
/// rows), the word at the nearest character.
fn hit(vis: &[Vis], blocks: &[Block], pos: Pos2) -> Option<(usize, usize)> {
    let v = vis
        .iter()
        .find(|v| pos.y >= v.rect.top() && pos.y < v.rect.bottom() + GAP)
        .or_else(|| vis.iter().min_by(|a, b| (a.rect.center().y - pos.y).abs().total_cmp(&(b.rect.center().y - pos.y).abs())))?;
    let b = blocks.get(v.block)?;
    if b.spans.is_empty() {
        return None;
    }
    let idx = v.galley.cursor_from_pos(pos - v.origin).index.0;
    Some((v.block, b.spans.iter().rposition(|&(s, _)| s <= idx).unwrap_or(0)))
}

/// The rectangle of word `k` in a laid-out caption (at `origin`).
fn word_rect(galley: &Galley, span: (usize, usize), origin: Pos2) -> Rect {
    let a = galley.pos_from_cursor(CCursor::new(span.0));
    let b = galley.pos_from_cursor(CCursor::new(span.1));
    let right = if (b.min.y - a.min.y).abs() < 1.0 { b.max.x } else { galley.rect.right() };
    Rect::from_min_max(pos2(a.min.x, a.min.y), pos2(right.max(a.max.x + 1.0), a.max.y)).translate(origin.to_vec2())
}

/// Words of `new` that differ from `old` (or are new in it): what "Always spell it this way" keeps.
pub fn corrected_words(old: &str, new: &str) -> Vec<String> {
    let strip = |w: &str| w.trim_matches(|c: char| !c.is_alphanumeric() && c != '\'').to_string();
    let o: Vec<&str> = old.split_whitespace().collect();
    let n: Vec<&str> = new.split_whitespace().collect();
    let words: Vec<String> = if o.len() == n.len() {
        n.iter().zip(&o).filter(|(a, b)| a != b).map(|(a, _)| strip(a)).collect()
    } else {
        n.iter().filter(|w| !o.contains(w)).map(|w| strip(w)).collect()
    };
    let mut out: Vec<String> = vec![];
    for w in words.into_iter().filter(|w| !w.is_empty()) {
        if !out.contains(&w) {
            out.push(w);
        }
    }
    out
}

/// Draw the tab: the find row, the buttons, the captions. `track` is the track's `captions.info`.
pub fn show(app: &mut EffectcraftApp, ui: &mut egui::Ui, ctx: &egui::Context, st: &mut State, track: &Value, cid: u64, revision: u64) {
    let c = Colours::of(app);
    let tid = track["id"].as_u64().unwrap_or(0);
    let now = app.session.time().seconds();
    let ui_now = ctx.input(|i| i.time);
    let mut actions: Vec<(String, Value)> = vec![];
    let base = json!({"comp": cid, "track": tid});
    // ---- the words
    let pkey = (cid, tid, revision);
    if st.parsed.as_ref().map(|p| p.0) != Some(pkey) {
        st.parsed = Some((pkey, Arc::new(parse(track))));
        st.matches = None;
    }
    let blocks: Arc<Vec<Block>> = st.parsed.as_ref().map(|p| p.1.clone()).unwrap_or_default();
    // A selection of captions the track no longer has.
    if st.sel.is_some_and(|s| s.ordered().1.0 >= blocks.len()) {
        st.sel = None;
    }
    if let Some(layer) = st.reveal_layer.take() {
        st.reveal = blocks.iter().position(|b| b.layer == Some(layer));
        // A double-click on the caption's clip in the Edit view starts its edit.
        if std::mem::take(&mut st.edit_revealed)
            && let Some(b) = st.reveal.and_then(|i| blocks.get(i))
        {
            let text = b.text.split_whitespace().collect::<Vec<_>>().join(" ");
            st.editing = Some(Edit { layer, block: b.index, text, word: 0, fresh: true, spell: false });
            st.sel = None;
        }
    }
    // ---- fillers (a transcript scan, once per revision)
    // `fillers_for` (what `edit.fillerPreview {scope: "all"}` finds), on a
    // worker thread for a long transcript: until it answers, the last scan's fillers show.
    if st.hide_fillers {
        st.fillers = None;
    } else if st.fillers.as_ref().map(|f| f.key) != Some((cid, revision)) {
        let generation = st.fillers.as_ref().map_or(0, |f| f.generation) + 1;
        let words: usize = blocks.iter().map(|b| b.words.len()).sum();
        let found = if words <= SCAN_HERE {
            Some(((cid, revision), sorted(effectcraft_engine::commands::cuts::fillers_for(&app.session.project, ItemId(cid)))))
        } else {
            scan_fillers(&st.filler_job, (cid, revision), &app.session.project, ctx)
        };
        if let Some((key, ranges)) = found.filter(|f| f.0.0 == cid) {
            st.fillers = Some(Fillers { key, ranges, generation });
        }
    }
    let ranges: Vec<(f64, f64)> = st.fillers.as_ref().map(|f| f.ranges.clone()).unwrap_or_default();
    // ---- find
    let mkey = (pkey, st.find.clone(), st.match_case, st.whole_word, st.show_hidden);
    if st.find.is_empty() {
        st.matches = None;
    } else if st.matches.as_ref().map(|m| (m.0, m.1.clone(), m.2, m.3, m.4)) != Some((mkey.0, mkey.1.clone(), mkey.2, mkey.3, mkey.4)) {
        let mut hits = vec![];
        for b in blocks.iter().filter(|b| st.show_hidden || !b.hidden) {
            let text: String = b.text.chars().map(|ch| if ch == '\n' { ' ' } else { ch }).collect();
            for (a, e) in effectcraft_engine::captions::find::find_all(&text, &st.find, st.match_case, st.whole_word) {
                hits.push(Hit { block: b.index, a, b: e });
            }
        }
        st.matches = Some((mkey.0, mkey.1, mkey.2, mkey.3, mkey.4, Arc::new(hits)));
    }
    let hits: Arc<Vec<Hit>> = st.matches.as_ref().map(|m| m.5.clone()).unwrap_or_default();
    st.find_at = st.find_at.min(hits.len().saturating_sub(1));
    // ---- Next uncertain word: stop playing after the word
    if let Some(u) = st.until
        && now >= u
    {
        if app.playback.playing {
            run(app, ctx, "playback.toggle", json!({}));
        }
        st.until = None;
    }
    // ---- find row
    let mut step: i32 = 0;
    ui.horizontal_wrapped(|ui| {
        let r = ui.add(egui::TextEdit::singleline(&mut st.find).desired_width(110.0).hint_text(tr("Find")));
        app.auto.add("captions.transcript.find", r.rect, "Find");
        if r.changed() {
            st.find_at = 0;
        }
        if r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
            step = if ui.input(|i| i.modifiers.shift) { -1 } else { 1 };
            r.request_focus();
        }
        let r = ui.add(egui::TextEdit::singleline(&mut st.replace).desired_width(110.0).hint_text(tr("Replace with")));
        app.auto.add("captions.transcript.replace", r.rect, "Replace with");
        let b = ui.small_button(tr("Prev"));
        app.auto.add("captions.transcript.prev", b.rect, "Previous match");
        if b.clicked() {
            step = -1;
        }
        let b = ui.small_button(tr("Next"));
        app.auto.add("captions.transcript.next", b.rect, "Next match");
        if b.clicked() {
            step = 1;
        }
        if !st.find.is_empty() {
            let label = if hits.is_empty() { tr("No matches").to_string() } else { tr_args("{} of {}", &[&(st.find_at + 1), &hits.len()]) };
            ui.label(RichText::new(label).size(11.0).color(c.dim));
        }
        let cur = hits.get(st.find_at).and_then(|h| blocks.get(h.block)).and_then(|b| b.layer);
        let b = ui.add_enabled(cur.is_some(), egui::Button::new(tr("Replace")).small());
        app.auto.add("captions.transcript.replaceOne", b.rect, "Replace");
        if b.clicked() {
            actions.push(("captions.replace".into(), replace_params(&base, st, false, cur)));
        }
        let b = ui.add_enabled(!hits.is_empty(), egui::Button::new(tr("Replace all")).small());
        app.auto.add("captions.transcript.replaceAll", b.rect, "Replace all");
        if b.clicked() {
            actions.push(("captions.replace".into(), replace_params(&base, st, true, None)));
        }
        ui.add(egui::Checkbox::new(&mut st.match_case, tr("Match case")));
        ui.add(egui::Checkbox::new(&mut st.whole_word, tr("Whole word")));
    });
    if step != 0 && !hits.is_empty() {
        let n = hits.len() as i64;
        st.find_at = ((st.find_at as i64 + i64::from(step)).rem_euclid(n)) as usize;
        if let Some(h) = hits.get(st.find_at)
            && let Some(b) = blocks.get(h.block)
        {
            let k = b.spans.iter().rposition(|&(s, _)| s <= h.a).unwrap_or(0);
            st.sel = Some(Sel { a: (b.index, k), b: (b.index, k) });
            st.reveal = Some(b.index);
            if let Some(l) = b.layer {
                actions.push(("layer.select".into(), json!({"layers": [l]})));
            }
            actions.push(("time.set".into(), json!({"time": b.words.get(k).map_or(b.start, |w| w.start) + 1e-3})));
        }
    }
    // ---- buttons row
    let mut next_uncertain = false;
    ui.horizontal_wrapped(|ui| {
        let b = ui.button(tr("Next uncertain word"));
        app.auto.add("captions.transcript.nextUncertain", b.rect, "Next uncertain word");
        next_uncertain = b.clicked();
        ui.checkbox(&mut st.show_hidden, tr("Show hidden"));
        let mut show = !st.hide_fillers;
        let r = ui.checkbox(&mut show, tr("Show fillers"));
        app.auto.add("captions.transcript.fillers", r.rect, "Show fillers");
        st.hide_fillers = !show;
        // Hollistic: cutting the video by its words is the Transcript panel's (no captions needed).
        let b = ui.button(tr("Open Transcript")).on_hover_text(tr("Cut the video by its words in the Transcript panel"));
        app.auto.add("captions.transcript.openTranscript", b.rect, "Open Transcript");
        if b.clicked() {
            actions.push(("window.panel".into(), json!({"panel": "transcript"})));
        }
        super::settings::speakers_strip(app, ui, cid, track, &mut actions);
    });
    if next_uncertain {
        let mut unc: Vec<(usize, usize, f64, f64)> = blocks
            .iter()
            .filter(|b| !b.hidden)
            .flat_map(|b| b.words.iter().enumerate().filter(|(_, w)| w.conf < 0.5).map(move |(k, w)| (b.index, k, w.start, w.end)))
            .collect();
        unc.sort_by(|a, b| a.2.total_cmp(&b.2));
        let pick = unc
            .iter()
            .find(|u| u.2 > now + 0.05 && Some((u.0, u.1)) != st.visiting)
            .or_else(|| unc.iter().find(|u| Some((u.0, u.1)) != st.visiting))
            .or(unc.first())
            .copied();
        if let Some((bi, k, start, end)) = pick {
            st.visiting = Some((bi, k));
            st.sel = Some(Sel { a: (bi, k), b: (bi, k) });
            st.reveal = Some(bi);
            if let Some(l) = blocks.get(bi).and_then(|b| b.layer) {
                actions.push(("layer.select".into(), json!({"layers": [l]})));
            }
            actions.push(("time.set".into(), json!({"time": (start - 0.3).max(0.0)})));
            if !app.playback.playing {
                actions.push(("playback.toggle".into(), json!({})));
            }
            st.until = Some(end + 0.3);
        }
    }
    // ---- the captions
    let panel = ui.available_rect_before_wrap();
    let text_w = (panel.width() - GUTTER - 2.0 * PAD_X - 14.0).max(40.0);
    let edit_layer = st.editing.as_ref().map(|e| e.layer);
    // laid-out heights are kept at one width.
    let width = text_w.round() as u32;
    let measured_gen = {
        let mut m = lock(&st.measured);
        if m.width != width {
            m.width = width;
            m.heights.clear();
            m.generation += 1;
        }
        m.generation
    };
    let key = TableKey {
        parsed: pkey,
        width,
        hidden: st.show_hidden,
        edit: edit_layer,
        fillers: st.fillers.as_ref().map_or(0, |f| f.generation),
        measured: measured_gen,
    };
    // How far the anchor caption's top moved in the new table.
    let mut anchor_moved = 0.0f32;
    if st.table.as_ref().map(|t| &t.key) != Some(&key) {
        let m = lock(&st.measured);
        let new = build_table(ui.painter(), &blocks, key, text_w, &c, &m.heights);
        // (the same comp and track; at another revision, only if that caption still has its text)
        let same = |o: &&Arc<Table>| (o.key.parsed.0, o.key.parsed.1) == (new.key.parsed.0, new.key.parsed.1) && o.key.hidden == new.key.hidden;
        if let (Some(old), Some((bi, tk))) = (st.table.as_ref().filter(same), st.anchor)
            && blocks.get(bi).is_some_and(|b| text_key(b) == tk)
        {
            anchor_moved = anchor_top(&new, bi).zip(anchor_top(old, bi)).map_or(0.0, |(a, b)| a - b);
        }
        st.table = Some(Arc::new(new));
    }
    let Some(table) = st.table.clone() else { return };
    // The playing caption, for following and the accent word.
    let playing_oi = table.order.iter().position(|bi| blocks.get(*bi).is_some_and(|b| b.start <= now && now < b.end));
    let mut want: Option<f32> = None;
    if let Some(bi) = st.reveal.take() {
        if let Some(oi) = table.order.iter().position(|x| *x == bi)
            && let Some(top) = table.tops.get(oi)
        {
            want = Some((top - 40.0).max(0.0));
        }
    } else if app.playback.playing
        && ui_now - st.user_scroll > 3.0
        && let Some(oi) = playing_oi
        && let (Some(&top), Some(&h)) = (table.tops.get(oi), table.heights.get(oi))
        && (top < st.view.0 + 8.0 || top + h > st.view.0 + st.view.1 - 8.0)
    {
        want = Some((top - st.view.1 * 0.3).max(0.0));
    }
    // A drag held past the list's edge goes on scrolling.
    if want.is_none() && st.autoscroll != 0.0 {
        want = Some((st.view.0 + st.autoscroll).clamp(0.0, (table.total - st.view.1).max(0.0)));
        st.user_scroll = ui_now;
    }
    // Rows above the anchor changed height: keep it where it was.
    if want.is_none() && anchor_moved.abs() > 0.5 {
        want = Some((st.view.0 + anchor_moved).clamp(0.0, (table.total - st.view.1).max(0.0)));
    }
    let mut autoscroll = 0.0f32;
    let mut anchor: Option<usize> = None;
    let last_drawn = st.drawn.take();
    let mut drawn: Vec<u64> = vec![];
    let mut laid_out: Vec<(u64, f32)> = vec![];
    let selected_layers: Vec<u64> = app.session.state.selected_layers.iter().map(|l| l.0).collect();
    let sel = st.sel;
    let mut edit = st.editing.take();
    let mut new_sel: Option<Option<Sel>> = None;
    let mut new_edit: Option<Edit> = None;
    let mut sel_rect: Option<Rect> = None;
    let mut ctx_block = st.ctx_block;
    let mut area = egui::ScrollArea::vertical().id_salt("captions-transcript").auto_shrink([false, false]);
    if let Some(y) = want {
        area = area.vertical_scroll_offset(y);
    }
    let tracks_info = track;
    let speakers = speakers_of(track);
    let mut rename = st.rename.take();
    let out = area.show_viewport(ui, |ui, viewport| {
        ui.set_height(table.total.max(1.0));
        let width = ui.available_width();
        let origin = ui.max_rect().min;
        let resp =
            ui.interact(Rect::from_min_size(origin, vec2(width, table.total.max(1.0))), ui.scope_id().with("captions-transcript-hit"), Sense::click_and_drag());
        let first = table.tops.partition_point(|&y| y < viewport.min.y).saturating_sub(1);
        let mut vis: Vec<Vis> = vec![];
        // How far the rows drawn so far are taller than the table says (estimates
        // laid out this frame): the rows after them move down by it, so what shows is right at
        // once; the table takes the laid-out heights on the next frame.
        // Except above the first row that was drawn last frame (laid out,
        // so the table has its height): those grow upwards from it, so it and the rows under it
        // stay put (scrolling up into captions that were only estimated doesn't push the view).
        let height_of = |b: &Block| {
            let real = row_height_for(b, ui.painter().layout_job(job(b, text_w, &c, &ranges)).size().y);
            if edit_layer.is_some() && edit_layer == b.layer { real.max(EDIT_H) } else { real }
        };
        let was_drawn = |b: &Block| last_drawn.as_ref().is_some_and(|(k, keys)| *k == (table.key.parsed.0, table.key.parsed.1) && keys.contains(&text_key(b)));
        let mut grow = 0.0f32;
        for oi in first..table.order.len() {
            let (Some(&top), Some(&h), Some(b)) = (table.tops.get(oi), table.heights.get(oi), table.order.get(oi).and_then(|bi| blocks.get(*bi))) else {
                break;
            };
            if top + grow > viewport.max.y {
                break;
            }
            if was_drawn(b) || edit.as_ref().is_some_and(|e| e.block == b.index) {
                anchor = Some(b.index);
                break;
            }
            grow += height_of(b) - h;
        }
        // None in view was (a jump, the first frame): they grow downwards from the first.
        let mut shift = if anchor.is_some() { -grow } else { 0.0 };
        if anchor.is_none() {
            anchor = table.order.get(first).copied();
        }
        for oi in first..table.order.len() {
            let (Some(&top), Some(&h), Some(&bi)) = (table.tops.get(oi), table.heights.get(oi), table.order.get(oi)) else { break };
            let top = top + shift;
            if top > viewport.max.y {
                break;
            }
            let Some(b) = blocks.get(bi) else { continue };
            drawn.push(text_key(b));
            let galley = ui.painter().layout_job(job(b, text_w, &c, &ranges));
            let editing_here = edit.as_ref().is_some_and(|e| e.block == bi);
            // Its height as laid out, where the table only had an estimate.
            let real = row_height_for(b, galley.size().y);
            let shown = if edit_layer.is_some() && edit_layer == b.layer { real.max(EDIT_H) } else { real };
            if !editing_here && (shown - h).abs() > 0.5 {
                laid_out.push((text_key(b), real));
            }
            let h = if editing_here { h } else { shown };
            shift += h - table.heights.get(oi).copied().unwrap_or(h);
            let rect = Rect::from_min_size(pos2(origin.x, origin.y + top), vec2(width, h));
            let selected = b.layer.is_some_and(|l| selected_layers.contains(&l));
            let current = b.start <= now && now < b.end;
            let fill = if selected {
                c.selected
            } else if current {
                c.hover
            } else {
                Color32::TRANSPARENT
            };
            let painter = ui.painter();
            painter.rect_filled(rect, 3.0, fill);
            // The gutter: the time, then the reading speed (a quote is tagged instead).
            let dot = if b.own { " ●" } else { "" };
            painter.text(pos2(rect.left() + PAD_X, rect.top() + PAD_Y), Align2::LEFT_TOP, clock(b.start), FontId::monospace(11.0), c.dim);
            let (tag, colour) =
                if b.quote { (format!("❝ {}{dot}", tr("quote")), c.accent) } else { (format!("{:.0} cps{dot}", b.cps), if b.fast { FAST } else { c.faint }) };
            painter.text(pos2(rect.left() + PAD_X, rect.top() + PAD_Y + 14.0), Align2::LEFT_TOP, tag, FontId::proportional(10.0), colour);
            // Click for its menu (rename, move
            // this caption to another speaker).
            if b.labelled {
                let full = b.speaker.map_or_else(|| "-".to_string(), |s| speaker_name(&speakers, s));
                let lr = Rect::from_min_size(pos2(rect.left() + PAD_X, rect.top() + PAD_Y + 27.0), vec2(GUTTER - 4.0, 13.0));
                let resp = ui
                    .interact(lr, egui::Id::unique(("captions-transcript-speaker", bi)), Sense::click())
                    .on_hover_text(tr("Who is talking: click to rename, or move this caption to another speaker"));
                painter.text(lr.left_top(), Align2::LEFT_TOP, short_name(&full), FontId::proportional(10.0), if resp.hovered() { c.text } else { c.accent });
                app.auto.add(&format!("captions.transcript.speaker.{bi}"), lr, &full);
                // A click into its own Rename box must not close it.
                let open = egui::Popup::menu(&resp)
                    .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
                    .style(crate::widgets::menu_style)
                    .show(|ui| speaker_menu(app, ui, &mut rename, b, &speakers, cid, tid, &mut actions));
                // (the rename box starts afresh each time the menu opens)
                if open.is_none() && rename.as_ref().is_some_and(|r| r.0 == bi) {
                    rename = None;
                }
            }
            let text_origin = pos2(rect.left() + GUTTER + PAD_X, rect.top() + PAD_Y);
            // (where its text is laid out: agents and tests read it)
            app.auto.add(&format!("captions.transcript.text.{bi}"), Rect::from_min_size(text_origin, galley.size()), &b.text);
            if !editing_here {
                // Backgrounds under the text: the playing word, found matches, the selection.
                if current && let Some(k) = b.words.iter().rposition(|w| w.start <= now).filter(|_| b.spans.len() == b.words.len()) {
                    let r = word_rect(&galley, b.spans.get(k).copied().unwrap_or((0, 0)), text_origin);
                    painter.rect_filled(r.expand(1.0), 2.0, c.accent.gamma_multiply(0.55));
                    // (agents and tests find the playing word by this)
                    app.auto.add("captions.transcript.playing", r, b.words.get(k).map_or("", |w| w.text.as_str()));
                }
                for (n, h) in hits.iter().enumerate().filter(|(_, h)| h.block == bi) {
                    let a = galley.pos_from_cursor(CCursor::new(h.a));
                    let e = galley.pos_from_cursor(CCursor::new(h.b));
                    let r = Rect::from_min_max(pos2(a.min.x, a.min.y), pos2(e.max.x.max(a.max.x + 1.0), a.max.y)).translate(text_origin.to_vec2());
                    painter.rect_filled(
                        r.expand(1.0),
                        2.0,
                        if n == st.find_at { Color32::from_rgb(220, 170, 40).gamma_multiply(0.7) } else { Color32::from_rgb(220, 170, 40).gamma_multiply(0.3) },
                    );
                }
                if let Some(s) = sel {
                    for (_, &span) in b.spans.iter().enumerate().filter(|(k, _)| s.contains(bi, *k)) {
                        let r = word_rect(&galley, span, text_origin);
                        painter.rect_filled(r.expand(1.0), 2.0, c.accent.gamma_multiply(0.45));
                        if sel_rect.is_none() {
                            sel_rect = Some(r);
                        }
                    }
                }
                painter.galley(text_origin, galley.clone(), c.text);
                // Where each word is (agents click words by these).
                for (k, &span) in b.spans.iter().enumerate() {
                    let label = b
                        .words
                        .get(k)
                        .filter(|_| b.spans.len() == b.words.len())
                        .map_or(String::new(), |w| if struck(&ranges, w) { format!("{} [filler]", w.text) } else { w.text.clone() });
                    app.auto.add(&format!("captions.transcript.word.{bi}.{k}"), word_rect(&galley, span, text_origin), &label);
                }
            } else if let Some(e) = edit.as_mut() {
                let ed_rect = Rect::from_min_max(text_origin, pos2(rect.right() - PAD_X, rect.bottom() - 26.0));
                let te_id = egui::Id::unique(("captions-transcript-edit", e.layer));
                if e.fresh {
                    let at = runs(&e.text).get(e.word).map_or(0, |s| s.0);
                    let mut state = egui::TextEdit::load_state(ctx, te_id).unwrap_or_default();
                    state.cursor.set_char_range(Some(CCursorRange::one(CCursor::new(at))));
                    state.store(ctx, te_id);
                }
                // The checkbox first: pressing it takes the focus from the editor, which mustn't end the edit.
                let cb = ui
                    .scope_builder(
                        egui::UiBuilder::new()
                            .max_rect(Rect::from_min_max(pos2(ed_rect.left(), ed_rect.bottom() + 2.0), pos2(rect.right() - PAD_X, rect.bottom()))),
                        |ui| {
                            let r = ui.checkbox(&mut e.spell, tr("Always spell it this way"));
                            app.auto.add("captions.transcript.spell", r.rect, "Always spell it this way");
                            r
                        },
                    )
                    .inner;
                let over_cb = cb.hovered() || cb.is_pointer_button_down_on() || cb.has_focus();
                let text_before = e.text.clone();
                let out = ui.scope_builder(egui::UiBuilder::new().max_rect(ed_rect), |ui| {
                    egui::TextEdit::multiline(&mut e.text).id(te_id).desired_rows(2).desired_width(ed_rect.width()).show(ui)
                });
                let out = out.inner;
                app.auto.add("captions.transcript.edit", ed_rect, "Edit caption");
                if e.fresh || (out.response.lost_focus() && over_cb) {
                    out.response.request_focus();
                    e.fresh = false;
                }
                let caret = out.cursor_range.map(|r| r.primary.index.0).unwrap_or(e.text.chars().count());
                let enter = ui.input(|i| i.key_pressed(egui::Key::Enter));
                let ctrl = ui.input(|i| i.modifiers.command);
                // Backspace at the very start (nothing deleted this frame) merges with the caption before.
                let back = ui.input(|i| i.key_pressed(egui::Key::Backspace)) && caret == 0 && e.text == text_before; // Egui reports `changed` for a Backspace at 0
                let old = b.text.split_whitespace().collect::<Vec<_>>().join(" ");
                let mut done = true;
                if enter && ctrl {
                    // The correction typed so far is kept; the split index counts the edited words.
                    if let Some(t) = pending_edit(&e.text, &old) {
                        actions.push(("captions.editText".into(), json!({"comp": cid, "layer": e.layer, "text": t})));
                    }
                    actions.push(("captions.split".into(), json!({"comp": cid, "layer": e.layer, "at": word_at(&e.text, caret)})));
                } else if enter || (out.response.lost_focus() && !over_cb) {
                    let clean = e.text.split_whitespace().collect::<Vec<_>>().join(" ");
                    if clean != old {
                        actions.push(("captions.editText".into(), json!({"comp": cid, "layer": e.layer, "text": clean.clone()})));
                        if e.spell {
                            let mut vocab: Vec<String> =
                                app.session.project.comp(ItemId(cid)).and_then(|c| c.captions.as_ref()).map(|c| c.vocabulary.clone()).unwrap_or_default();
                            let before = vocab.len();
                            for w in corrected_words(&old, &clean) {
                                if !vocab.contains(&w) {
                                    vocab.push(w);
                                }
                            }
                            if vocab.len() != before {
                                actions.push(("captions.vocabulary".into(), json!({"comp": cid, "words": vocab})));
                            }
                        }
                    }
                } else if back {
                    let prev = blocks.iter().take(bi).rev().find_map(|p| p.layer);
                    if let Some(p) = prev {
                        if let Some(t) = pending_edit(&e.text, &old) {
                            actions.push(("captions.editText".into(), json!({"comp": cid, "layer": e.layer, "text": t})));
                        }
                        actions.push(("captions.merge".into(), json!({"comp": cid, "layers": [p, e.layer]})));
                    }
                } else if ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                    // Cancelled.
                } else {
                    done = false;
                }
                if !done {
                    new_edit = Some(e.clone());
                }
            }
            app.auto.add(&format!("captions.panel.block.{}", b.index), rect, &b.text);
            vis.push(Vis { block: bi, rect, origin: text_origin, galley });
        }
        // ---- pointer
        let pointer = ui.input(|i| i.pointer.interact_pos());
        let shift = ui.input(|i| i.modifiers.shift);
        if resp.drag_started()
            && let Some(p) = ui.input(|i| i.pointer.press_origin()).and_then(|p| hit(&vis, &blocks, p))
        {
            new_sel = Some(Some(Sel { a: p, b: p }));
        }
        if resp.dragged()
            && let Some(p) = pointer.and_then(|p| hit(&vis, &blocks, p))
        {
            let a = new_sel.flatten().or(sel).map_or(p, |s| s.a);
            new_sel = Some(Some(Sel { a, b: p }));
        }
        // Past the visible list's top or bottom: scroll that way, faster
        // the further out.
        if resp.dragged()
            && let Some(p) = pointer
        {
            let shown = ui.clip_rect();
            let out = if p.y > shown.bottom() {
                p.y - shown.bottom()
            } else if p.y < shown.top() {
                p.y - shown.top()
            } else {
                0.0
            };
            if out != 0.0 {
                autoscroll = out.signum() * (out.abs() * 0.5).clamp(4.0, 40.0);
            }
        }
        if resp.clicked()
            && let Some((bi, k)) = pointer.and_then(|p| hit(&vis, &blocks, p))
            && let Some(b) = blocks.get(bi)
        {
            if shift && let Some(s) = sel {
                new_sel = Some(Some(Sel { a: s.a, b: (bi, k) }));
            } else {
                new_sel = Some(None);
                if let Some(l) = b.layer {
                    actions.push(("layer.select".into(), json!({"layers": [l]})));
                }
                actions.push(("time.set".into(), json!({"time": b.words.get(k).map_or(b.start, |w| w.start) + 1e-3})));
            }
        }
        if resp.double_clicked()
            && let Some((bi, k)) = pointer.and_then(|p| hit(&vis, &blocks, p))
            && let Some(b) = blocks.get(bi)
            && let Some(layer) = b.layer
            && edit.is_none()
        {
            new_edit = Some(Edit { layer, block: bi, text: b.text.split_whitespace().collect::<Vec<_>>().join(" "), word: k, fresh: true, spell: false });
            new_sel = Some(None);
        }
        if resp.secondary_clicked() {
            ctx_block = pointer.and_then(|p| hit(&vis, &blocks, p)).map(|h| h.0);
        }
        resp.context_menu(|ui| {
            let Some(b) = ctx_block.and_then(|i| blocks.get(i)) else {
                ui.close();
                return;
            };
            let Some(layer) = b.layer else {
                ui.label(RichText::new(tr("Deleted caption")).color(c.dim));
                return;
            };
            // A corrected caption says why the transcript no longer changes it.
            if b.typed {
                ui.label(RichText::new(tr("Typed text: it no longer follows the transcript")).color(c.dim));
            }
            if ui.button(tr("Edit text")).clicked() {
                new_edit =
                    Some(Edit { layer, block: b.index, text: b.text.split_whitespace().collect::<Vec<_>>().join(" "), word: 0, fresh: true, spell: false });
                ui.close();
            }
            if let Some(next) = blocks.iter().skip(b.index + 1).find_map(|n| n.layer)
                && ui.button(tr("Merge with next")).clicked()
            {
                actions.push(("captions.merge".into(), json!({"comp": cid, "layers": [layer, next]})));
                ui.close();
            }
            // Only when the command can split it (where it says).
            if let Some(at) = b.split_at
                && ui.button(tr("Split in the middle")).clicked()
            {
                actions.push(("captions.split".into(), json!({"comp": cid, "layer": layer, "at": at})));
                ui.close();
            }
            if ui.button(if b.quote { tr("Not a quote") } else { tr("Show as quote") }).clicked() {
                let layers = if selected_layers.contains(&layer) { selected_layers.clone() } else { vec![layer] };
                actions.push(("captions.markQuote".into(), json!({"comp": cid, "layers": layers, "on": !b.quote})));
                ui.close();
            }
            // A caption typed by hand, where this one ends.
            super::lane::add_caption_menu(ui, cid, tid, b.end, tr("Add caption after this"), &mut actions);
            ui.separator();
            if ui.button(tr("Reset style")).clicked() {
                actions.push(("captions.resetStyle".into(), json!({"comp": cid, "layers": [layer]})));
                ui.close();
            }
            if ui.button(tr("Resync timing")).clicked() {
                actions.push(("captions.resyncTiming".into(), json!({"comp": cid, "layers": [layer]})));
                ui.close();
            }
            if ui.button(tr("Follow the transcript again")).clicked() {
                actions.push(("captions.reattach".into(), json!({"comp": cid, "layers": [layer]})));
                ui.close();
            }
            ui.separator();
            if ui.button(tr("Delete")).clicked() {
                actions.push(("edit.clear".into(), json!({"layers": [layer]})));
                ui.close();
            }
        });
    });
    // The user scrolled (wheel over the list): follow playback again after 3 s.
    if ctx.input(|i| i.smooth_scroll_delta.y != 0.0) && ctx.input(|i| i.pointer.hover_pos()).is_some_and(|p| out.inner_rect.contains(p)) {
        st.user_scroll = ui_now;
    }
    st.view = (out.state.clamped_offset().y, out.inner_rect.height());
    st.anchor = anchor.and_then(|bi| blocks.get(bi).map(|b| (bi, text_key(b))));
    st.drawn = Some(((table.key.parsed.0, table.key.parsed.1), drawn));
    // Where the list is (a drag past it scrolls it), the drag's scroll for the next
    // frame, and the heights laid out this frame for the next table.
    app.auto.add("captions.transcript.list", out.inner_rect, "Captions");
    st.autoscroll = autoscroll;
    if autoscroll != 0.0 {
        ctx.request_repaint();
    }
    if !laid_out.is_empty() {
        let mut m = lock(&st.measured);
        if m.width == width {
            m.heights.extend(laid_out);
            m.generation += 1;
            ctx.request_repaint();
        }
    }
    st.ctx_block = ctx_block;
    st.rename = rename;
    st.editing = new_edit;
    if let Some(s) = new_sel {
        st.sel = s;
    }
    // ---- the bar over the selection
    if let Some(s) = st.sel {
        selection_bar(
            app,
            ctx,
            st,
            &blocks,
            tracks_info,
            s,
            cid,
            tid,
            sel_rect.map_or(panel.left_top(), |r| pos2(r.left().max(panel.left()), (r.top() - 34.0).max(panel.top()))),
            &mut actions,
        );
    }
    for (id, p) in actions {
        run(app, ctx, &id, p);
    }
}

/// The track's speakers (a `captions.info` track): (id, name).
fn speakers_of(track: &Value) -> Vec<(u32, String)> {
    track["speakers"]
        .as_array()
        .map(|a| {
            a.iter()
                .filter_map(|s| {
                    let id = u32::try_from(s["id"].as_u64()?).ok()?;
                    Some((id, s["name"].as_str().map_or_else(|| format!("Speaker {id}"), str::to_string)))
                })
                .collect()
        })
        .unwrap_or_default()
}

/// Speaker `id`'s name.
fn speaker_name(speakers: &[(u32, String)], id: u32) -> String {
    speakers.iter().find(|s| s.0 == id).map_or_else(|| format!("Speaker {id}"), |s| s.1.clone())
}

/// A name as the gutter shows it (it is 54 points wide).
fn short_name(name: &str) -> String {
    if name.chars().count() > 9 { format!("{}…", name.chars().take(8).collect::<String>()) } else { name.to_string() }
}

/// Rename the speaker, or move the caption
/// (all its words) to another one, a new one, or none.
#[allow(clippy::too_many_arguments)]
fn speaker_menu(
    app: &mut EffectcraftApp,
    ui: &mut egui::Ui,
    rename: &mut Option<(usize, u32, String)>,
    b: &Block,
    speakers: &[(u32, String)],
    cid: u64,
    tid: u64,
    actions: &mut Vec<(String, Value)>,
) {
    ui.set_min_width(170.0);
    if let Some(cur) = b.speaker {
        let name = speaker_name(speakers, cur);
        let fresh = rename.as_ref().map(|r| (r.0, r.1)) != Some((b.index, cur));
        if fresh {
            *rename = Some((b.index, cur, name.clone()));
        }
        if let Some((_, _, text)) = rename.as_mut() {
            ui.label(RichText::new(tr("Rename")).size(11.0));
            let r = ui.add(egui::TextEdit::singleline(text).desired_width(150.0));
            // The box has the keyboard when the menu opens: type the new name and press Enter.
            if fresh {
                r.request_focus();
            }
            app.auto.add("captions.transcript.speaker.rename", r.rect, "Rename speaker");
            if r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                if text.trim() != name {
                    actions.push(("captions.renameSpeaker".into(), json!({"comp": cid, "track": tid, "speaker": cur, "name": text.clone()})));
                }
                ui.close();
            }
        }
        ui.separator();
    }
    // The caption's layer names all its words (its last word's media start
    // misses the rest of a joined item: "five dollars." shown as "$5."); the media span only for a
    // caption without a layer.
    let target = match (b.layer, b.words.first(), b.words.last()) {
        (Some(l), _, _) => json!({"layers": [l]}),
        (None, Some(a), Some(z)) => json!({"words": {"source": b.source, "from": a.media[0], "to": z.media_last.unwrap_or(z.media[0])}}),
        _ => return,
    };
    ui.label(RichText::new(tr("Move this caption to")).size(11.0));
    let set = |actions: &mut Vec<(String, Value)>, speaker: Value| {
        let mut p = json!({"comp": cid, "track": tid, "speaker": speaker});
        if let (Some(p), Some(t)) = (p.as_object_mut(), target.as_object()) {
            p.extend(t.clone());
        }
        actions.push(("captions.setSpeaker".into(), p));
    };
    for (id, name) in speakers {
        let r = ui.selectable_label(b.speaker == Some(*id), name);
        app.auto.add(&format!("captions.transcript.speaker.{}.{id}", b.index), r.rect, name);
        if r.clicked() && b.speaker != Some(*id) {
            set(actions, json!(id));
            ui.close();
        }
    }
    let r = ui.button(tr("New speaker"));
    app.auto.add(&format!("captions.transcript.speaker.{}.new", b.index), r.rect, "New speaker");
    if r.clicked() {
        set(actions, json!("new"));
        ui.close();
    }
    if b.speaker.is_some() {
        let r = ui.button(tr("No speaker"));
        app.auto.add(&format!("captions.transcript.speaker.{}.none", b.index), r.rect, "No speaker");
        if r.clicked() {
            set(actions, Value::Null);
            ui.close();
        }
    }
}

/// The parameters of `captions.replace` for the find and replace boxes.
fn replace_params(base: &Value, st: &State, all: bool, layer: Option<u64>) -> Value {
    let mut p = base.clone();
    if let Some(o) = p.as_object_mut() {
        o.insert("find".into(), json!(st.find));
        o.insert("replace".into(), json!(st.replace));
        o.insert("matchCase".into(), json!(st.match_case));
        o.insert("wholeWord".into(), json!(st.whole_word));
        o.insert("all".into(), json!(all));
        if let Some(l) = layer {
            o.insert("layer".into(), json!(l));
        }
    }
    p
}

/// Ranges by start.
fn sorted(mut ranges: Vec<(f64, f64)>) -> Vec<(f64, f64)> {
    ranges.sort_by(|a, b| a.0.total_cmp(&b.0));
    ranges
}

/// Ask `job` for the fillers of (comp, revision) `key` (a worker thread
/// starts when none runs; a request it hasn't begun is replaced), and take what a scan found
/// since the last call, if anything.
fn scan_fillers(job: &Arc<Mutex<FillerJob>>, key: (u64, u64), project: &Arc<Project>, ctx: &egui::Context) -> Option<((u64, u64), Vec<(f64, f64)>)> {
    let mut j = lock(job);
    let done = j.done.take();
    if done.is_some() {
        j.last.clone_from(&done);
    }
    if j.asked == Some(key) {
        return done.or_else(|| j.last.clone().filter(|l| l.0 == key));
    }
    j.asked = Some(key);
    j.want = Some((key, project.clone()));
    if j.running {
        return done;
    }
    j.running = true;
    let (worker, ctx) = (job.clone(), ctx.clone());
    let spawned = std::thread::Builder::new().name("captions-fillers".into()).spawn(move || filler_worker(&worker, &ctx));
    if spawned.is_err() {
        // No thread: scan here.
        j.running = false;
        j.want = None;
        let found = Some((key, sorted(effectcraft_engine::commands::cuts::fillers_for(project, ItemId(key.0)))));
        j.last.clone_from(&found);
        return found;
    }
    done
}

/// The filler scan's thread: scans the waiting request until there is
/// none, each result for the next frame.
fn filler_worker(job: &Mutex<FillerJob>, ctx: &egui::Context) {
    let _end = WorkerEnd(job);
    loop {
        let (key, project) = {
            let mut j = lock(job);
            match j.want.take() {
                Some(w) => w,
                None => {
                    j.running = false;
                    return;
                }
            }
        };
        #[cfg(test)]
        if std::mem::take(&mut lock(job).panic_next) {
            panic!("an injected filler scan failure");
        }
        let ranges = sorted(effectcraft_engine::commands::cuts::fillers_for(&project, ItemId(key.0)));
        lock(job).done = Some((key, ranges));
        ctx.request_repaint();
    }
}

/// The (start, end, text) list of a `captions.findHighlights` answer.
pub fn highlights_of(r: &Value) -> Vec<(f64, f64, String)> {
    r["highlights"]
        .as_array()
        .map(|a| a.iter().filter_map(|h| Some((h["start"].as_f64()?, h["end"].as_f64()?, h["text"].as_str().unwrap_or("").to_string()))).collect())
        .unwrap_or_default()
}

/// The floating bar over the selected words.
#[allow(clippy::too_many_arguments)]
fn selection_bar(
    app: &mut EffectcraftApp,
    ctx: &egui::Context,
    st: &mut State,
    blocks: &[Block],
    track: &Value,
    sel: Sel,
    cid: u64,
    tid: u64,
    at: Pos2,
    actions: &mut Vec<(String, Value)>,
) {
    let (f, l) = sel.ordered();
    let touched: Vec<&Block> = blocks.iter().filter(|b| b.index >= f.0 && b.index <= l.0).collect();
    let (Some(first), Some(last)) = (blocks.get(f.0), blocks.get(l.0)) else { return };
    if first.words.get(f.1).is_none() || last.words.get(l.1).is_none() {
        return;
    }
    // A span of words per run of captions from one source (a selection
    // over two speakers themes both in one `captions.applyTheme`). shared with the
    // Style tab's target.
    let words_of = super::words_target(track, sel);
    let has_words = words_of.is_some();
    let words: Value = words_of.map(|w| w.0).unwrap_or(Value::Null);
    let layers: Vec<u64> = touched.iter().filter_map(|b| b.layer).collect();
    let rule = track["autoRules"].as_array().is_some_and(|r| r.iter().any(|x| x["kind"] == "quotedSpeech" && x["theme"].is_string()));
    let all_quote = touched.iter().all(|b| b.quote);
    // Every selected word is emphasised already.
    let all_emphasised = {
        let mut picked = touched.iter().flat_map(|b| b.words.iter().enumerate().filter(|(k, _)| sel.contains(b.index, *k)).map(|(_, w)| w.emphasis)).peekable();
        picked.peek().is_some() && picked.all(|e| e)
    };
    let themes: Vec<(String, String)> = track["themes"]
        .as_object()
        .map(|o| o.iter().map(|(k, v)| (k.clone(), v["name"].as_str().filter(|n| !n.is_empty()).unwrap_or(k).to_string())).collect())
        .unwrap_or_default();
    let speakers = speakers_of(track);
    let mut close = false;
    egui::Area::new(egui::Id::unique("captions-transcript-bar")).order(egui::Order::Foreground).fixed_pos(at).show(ctx, |ui| {
        egui::Frame::popup(ui.style()).show(ui, |ui| {
            ui.horizontal(|ui| {
                let r = ui.add_enabled_ui(has_words, |ui| {
                    ui.menu_button(tr("Theme ▸"), |ui| {
                        for (key, name) in &themes {
                            let r = ui.button(name);
                            app.auto.add(&format!("captions.transcript.bar.theme.{key}"), r.rect, name);
                            if r.clicked() {
                                actions
                                    .push(("captions.applyTheme".into(), json!({"comp": cid, "track": tid, "theme": key, "target": {"words": words.clone()}})));
                                ui.close();
                            }
                        }
                    })
                });
                app.auto.add("captions.transcript.bar.theme", r.response.rect, "Theme");
                // The selected words get another speaker.
                if !speakers.is_empty() {
                    let r = ui.add_enabled_ui(has_words, |ui| {
                        ui.menu_button(tr("Speaker ▸"), |ui| {
                            for (id, name) in &speakers {
                                let r = ui.button(name);
                                app.auto.add(&format!("captions.transcript.bar.speaker.{id}"), r.rect, name);
                                if r.clicked() {
                                    actions.push(("captions.setSpeaker".into(), json!({"comp": cid, "track": tid, "speaker": id, "words": words.clone()})));
                                    ui.close();
                                }
                            }
                            ui.separator();
                            let r = ui.button(tr("New speaker"));
                            app.auto.add("captions.transcript.bar.speaker.new", r.rect, "New speaker");
                            if r.clicked() {
                                actions.push(("captions.setSpeaker".into(), json!({"comp": cid, "track": tid, "speaker": "new", "words": words.clone()})));
                                ui.close();
                            }
                        })
                    });
                    app.auto.add("captions.transcript.bar.speaker", r.response.rect, "Speaker");
                }
                let b = ui.add_enabled(f.1 > 0 && first.layer.is_some(), egui::Button::new(tr("Split here")));
                app.auto.add("captions.transcript.bar.split", b.rect, "Split here");
                if b.clicked()
                    && let Some(layer) = first.layer
                {
                    actions.push(("captions.split".into(), json!({"comp": cid, "layer": layer, "at": f.1})));
                    close = true;
                }
                let b = ui.add_enabled(layers.len() > 1, egui::Button::new(tr("Merge")));
                app.auto.add("captions.transcript.bar.merge", b.rect, "Merge");
                if b.clicked() {
                    actions.push(("captions.merge".into(), json!({"comp": cid, "layers": layers})));
                    close = true;
                }
                let b = ui.add_enabled(!layers.is_empty(), egui::Button::new(tr("Delete")));
                app.auto.add("captions.transcript.bar.delete", b.rect, "Delete");
                if b.clicked() {
                    actions.push(("edit.clear".into(), json!({"layers": layers})));
                    close = true;
                }
                if rule {
                    let b = ui.add_enabled(!layers.is_empty(), egui::Button::new(if all_quote { tr("Not a quote") } else { tr("Quote") }));
                    app.auto.add("captions.transcript.bar.quote", b.rect, "Quote");
                    if b.clicked() {
                        actions.push(("captions.markQuote".into(), json!({"comp": cid, "layers": layers, "on": !all_quote})));
                    }
                }
                // Emphasis: the selected words stand out (or no longer do).
                let b = ui.add_enabled(has_words, egui::Button::new(if all_emphasised { tr("Remove emphasis") } else { tr("Emphasis") }));
                app.auto.add("captions.transcript.bar.emphasis", b.rect, "Emphasis");
                if b.clicked() {
                    actions.push(("captions.emphasis".into(), json!({"comp": cid, "track": tid, "words": words.clone(), "on": !all_emphasised})));
                }
                let b = ui.button(tr("Copy"));
                app.auto.add("captions.transcript.bar.copy", b.rect, "Copy");
                if b.clicked() {
                    let words: Vec<&str> = touched
                        .iter()
                        .flat_map(|b| b.words.iter().enumerate().map(move |(k, w)| (b.index, k, w)))
                        .filter(|(bi, k, _)| sel.contains(*bi, *k))
                        .map(|(_, _, w)| w.text.as_str())
                        .collect();
                    ctx.copy_text(words.join(" "));
                }
            });
        });
    });
    if close {
        st.sel = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn info() -> Value {
        json!({"id": 3, "blocks": [
            {"layer": 10, "hidden": false, "text": "Welcome to\nthe show.", "start": 0.2, "end": 1.8, "cps": 11.0, "fast": false, "quote": false, "overrides": [],
             "source": {"footage": {"item": 4, "track": 0}},
             "words": [
                {"text": "Welcome", "start": 0.2, "end": 0.6, "conf": 0.9, "media": [0.2, 0.6]},
                {"text": "to", "start": 0.65, "end": 0.75, "conf": 0.3, "media": [0.65, 0.75]},
                {"text": "the", "start": 0.8, "end": 0.9, "conf": 0.9, "media": [0.8, 0.9]},
                {"text": "show.", "start": 0.95, "end": 1.4, "conf": 0.9, "media": [0.95, 1.4]}]},
            {"layer": null, "hidden": true, "text": "gone", "start": 3.0, "end": 4.0, "words": []}]})
    }

    #[test]
    fn runs_are_the_words_with_their_character_ranges() {
        assert_eq!(runs("Welcome to\nthe show."), vec![(0, 7), (8, 10), (11, 14), (15, 20)]);
        assert_eq!(runs("  a  "), vec![(2, 3)]);
        assert!(runs("").is_empty());
        assert_eq!(runs("ünï ö"), vec![(0, 3), (4, 5)], "characters, not bytes");
    }

    /// Only a caption whose text was overridden is "typed".
    #[test]
    fn a_caption_with_typed_text_is_flagged() {
        let track = json!({"blocks": [
            {"text": "a", "overrides": ["Text"]},
            {"text": "b", "overrides": ["Style"]},
            {"text": "c", "overrides": []},
        ]});
        let typed: Vec<bool> = parse(&track).iter().map(|b| b.typed).collect();
        assert_eq!(typed, [true, false, false]);
    }

    #[test]
    fn a_track_parses_into_blocks_with_media_times() {
        let blocks = parse(&info());
        assert_eq!(blocks.len(), 2);
        let b = &blocks[0];
        assert_eq!((b.index, b.layer, b.hidden), (0, Some(10), false));
        assert_eq!(b.words.len(), b.spans.len(), "a word for every run");
        assert_eq!(b.words[1].media, [0.65, 0.75]);
        assert!(b.words[1].conf < 0.5 && b.words[0].conf > 0.5);
        assert_eq!(b.source["footage"]["item"], 4);
        assert_eq!((blocks[1].layer, blocks[1].hidden), (None, true));
    }

    /// Split is offered from what `captions.split` can split (at the
    /// `splitAt` it reports, null: not offered); an older `captions.info` without it: the middle.
    #[test]
    fn a_block_says_whether_it_can_be_split() {
        let mut v = info();
        assert_eq!(parse(&v)[0].split_at, Some(2), "four words, no `splitAt`");
        v["blocks"][0]["splitAt"] = serde_json::json!(3);
        assert_eq!(parse(&v)[0].split_at, Some(3));
        v["blocks"][0]["splitAt"] = Value::Null;
        assert_eq!(parse(&v)[0].split_at, None);
    }

    #[test]
    fn a_selection_runs_either_way_round() {
        let s = Sel { a: (2, 3), b: (1, 4) };
        assert_eq!(s.ordered(), ((1, 4), (2, 3)));
        assert!(s.contains(1, 4) && s.contains(2, 0) && s.contains(2, 3));
        assert!(!s.contains(1, 3) && !s.contains(2, 4) && !s.contains(0, 9) && !s.contains(3, 0));
    }

    #[test]
    fn fillers_strike_the_words_they_cover() {
        let ranges = [(1.0, 1.3), (2.0, 2.2)];
        let w = |a: f64, b: f64| Word { text: "um".into(), start: a, end: b, conf: 1.0, media: [a, b], media_last: None, emphasis: false, speaker: None };
        assert!(struck(&ranges, &w(1.0, 1.3)));
        assert!(struck(&ranges, &w(0.98, 1.3)), "mostly inside");
        assert!(!struck(&ranges, &w(1.25, 1.9)), "a sliver of a longer word");
        assert!(!struck(&ranges, &w(1.4, 1.9)));
        assert!(struck(&ranges, &w(2.0, 2.2)));
        assert!(!struck(&[], &w(2.0, 2.2)));
    }

    #[test]
    fn always_spell_it_this_way_keeps_the_changed_words() {
        assert_eq!(corrected_words("Welcome to the show.", "Welcome to the Chow."), vec!["Chow"]);
        assert_eq!(corrected_words("hello wurld", "hello world and more"), vec!["world", "and", "more"], "another count: the new words");
        assert_eq!(corrected_words("a b", "a b"), Vec::<String>::new());
        assert_eq!(corrected_words("x y", "(x) \"z\""), vec!["x", "z"]);
    }

    #[test]
    fn a_job_colours_doubted_words_and_strikes_fillers() {
        let b = parse(&info()).remove(0);
        let c = Colours {
            text: Color32::WHITE,
            dim: Color32::GRAY,
            faint: Color32::DARK_GRAY,
            accent: Color32::BLUE,
            hover: Color32::BLACK,
            selected: Color32::BLACK,
        };
        let j = job(&b, 300.0, &c, &[(0.65, 0.75)]);
        // The section holding the word: `LayoutJob::append` merges neighbours with one format
        // ("Welcome" and the space after it), so a section can be longer than the word.
        let colour_of = |text: &str| {
            let at = j.text.find(text)?;
            j.sections
                .iter()
                .find(|s| s.byte_range.start.0 <= at && at + text.len() <= s.byte_range.end.0)
                .map(|s| (s.format.color, s.format.strikethrough != Stroke::NONE))
        };
        assert_eq!(colour_of("to"), Some((LOW, true)), "doubted and struck");
        assert_eq!(colour_of("Welcome"), Some((Color32::WHITE, false)));
        assert!(j.text.contains('\n'), "the caption's own line break stays");
    }

    /// A caption's height before it is laid out: its lines wrapped by the
    /// average character width, each paragraph a line at least, never under the gutter's two lines.
    #[test]
    fn an_estimate_counts_the_wrapped_lines() {
        let b = |text: &str| Block { text: text.to_string(), ..Default::default() };
        assert_eq!(estimate(&b(&"a".repeat(100)), 100.0, 15.0, 10.0), row_height(150.0), "ten characters a line: ten lines");
        assert_eq!(estimate(&b(&format!("{}\n{}", "a".repeat(15), "b".repeat(5))), 100.0, 15.0, 10.0), row_height(45.0), "2 + 1 lines");
        assert_eq!(estimate(&b("hi"), 300.0, 15.0, 7.0), MIN_H);
    }

    /// "Show fillers" turned off and on again at the same revision: the tab
    /// asks again for the (comp, revision) already answered, and gets that answer again (it got
    /// nothing, so a long transcript showed no fillers until the next edit).
    #[test]
    fn the_filler_scan_answers_again_after_the_fillers_were_hidden() {
        let job = Arc::new(Mutex::new(FillerJob::default()));
        let ctx = egui::Context::default();
        let project = Arc::new(Project::default());
        let mut got = scan_fillers(&job, (1, 1), &project, &ctx);
        for _ in 0..500 {
            if got.is_some() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
            got = scan_fillers(&job, (1, 1), &project, &ctx);
        }
        assert_eq!(got.map(|d| d.0), Some((1, 1)), "the first answer");
        for _ in 0..500 {
            if !lock(&job).running {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert_eq!(scan_fillers(&job, (1, 1), &project, &ctx).map(|d| d.0), Some((1, 1)), "asked again: the same answer");
        assert!(!lock(&job).running, "nothing scanned again");
    }

    /// The filler scan's thread answers the latest request; asking again
    /// for what was asked starts nothing new.
    #[test]
    fn the_filler_scan_answers_the_latest_request() {
        let job = Arc::new(Mutex::new(FillerJob::default()));
        let ctx = egui::Context::default();
        let project = Arc::new(Project::default());
        let _ = scan_fillers(&job, (1, 1), &project, &ctx);
        let mut got = scan_fillers(&job, (1, 2), &project, &ctx).map(|d| d.0);
        for _ in 0..500 {
            if got == Some((1, 2)) && !lock(&job).running {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
            if let Some(d) = scan_fillers(&job, (1, 2), &project, &ctx) {
                assert!(d.1.is_empty(), "an empty project has no fillers");
                got = Some(d.0);
            }
        }
        assert_eq!(got, Some((1, 2)), "the latest request answered");
        let j = lock(&job);
        assert!(!j.running && j.want.is_none() && j.done.is_none(), "nothing left to do");
    }

    /// A scan that panics on the worker thread: the job doesn't stay
    /// "running", so the next request starts a new thread and gets its fillers.
    #[test]
    fn the_filler_scan_recovers_after_a_panic() {
        let job = Arc::new(Mutex::new(FillerJob { panic_next: true, ..Default::default() }));
        let ctx = egui::Context::default();
        let project = Arc::new(Project::default());
        assert!(scan_fillers(&job, (1, 1), &project, &ctx).is_none());
        for _ in 0..500 {
            if !lock(&job).running {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(!lock(&job).running && lock(&job).want.is_none(), "the panicked thread cleared the job");
        let mut got = scan_fillers(&job, (1, 2), &project, &ctx);
        for _ in 0..500 {
            if got.is_some() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
            got = scan_fillers(&job, (1, 2), &project, &ctx);
        }
        assert_eq!(got.map(|d| d.0), Some((1, 2)), "a new thread answered the next request");
    }

    /// 1000 (item 7) — the 2-hour transcript: building the height table for ~20 000
    /// single-word captions, then a frame of the list.
    /// Budget: the table 50 ms at one width. Run by hand with the app closed:
    /// `cargo test -p effectcraft-ui-egui --profile gate --lib transcript_height_table_two_hours -- --ignored --nocapture`.
    #[test]
    #[ignore = "timing"]
    fn transcript_height_table_two_hours() {
        let blocks: Vec<Block> = (0..20_000)
            .map(|i| {
                let text = format!("word{i}");
                Block {
                    index: i,
                    layer: Some(i as u64 + 1),
                    spans: runs(&text),
                    words: vec![Word {
                        text: text.clone(),
                        start: i as f64 * 0.36,
                        end: i as f64 * 0.36 + 0.3,
                        conf: 1.0,
                        media: [0.0, 0.0],
                        media_last: None,
                        emphasis: false,
                        speaker: None,
                    }],
                    text,
                    start: i as f64 * 0.36,
                    end: i as f64 * 0.36 + 0.3,
                    ..Default::default()
                }
            })
            .collect();
        let c = Colours {
            text: Color32::WHITE,
            dim: Color32::GRAY,
            faint: Color32::DARK_GRAY,
            accent: Color32::BLUE,
            hover: Color32::BLACK,
            selected: Color32::BLACK,
        };
        let ctx = egui::Context::default();
        let mut ms = 0.0;
        let _ = ctx.run_ui(egui::RawInput::default(), |ui| {
            let t0 = std::time::Instant::now();
            let t = build_table(ui.painter(), &blocks, TableKey::default(), 300.0, &c, &HashMap::new());
            ms = t0.elapsed().as_secs_f64() * 1000.0;
            assert_eq!(t.order.len(), 20_000);
        });
        println!("height table for 20 000 captions: {ms:.1} ms (budget 50 ms)");
    }
}

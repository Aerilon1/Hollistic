//! Hollistic: Window ▸ Transcript — edit the video by its words, with or without captions.
//!
//! The words are every clip's own transcript ([`transcript_cuts::doc`]: the words Auto Captions,
//! Remove Filler Words and Dub to English read too), in paragraphs with their time and clip in a
//! gutter. Clips with sound and no transcript get a Transcribe button (`captions.generate` with
//! `caption: false`: it makes no captions). A transcript made here serves Auto Captions and the
//! rest, and one they made shows here: nothing is transcribed twice.
//!
//! Click a word to jump there; drag (or Shift-click) to select words and use the bar over them
//! (Cut from video, Keep only this, Play, Copy), or press Delete to cut them from the video
//! (`edit.cutWords`, one undo step; captions follow their words). Doubted words are orange,
//! fillers are struck through, the word being played has the accent background, and the view
//! follows playback unless you scrolled in the last 3 s. Find, Highlights (`captions.findHighlights`
//! with Preview and New sequence), Remove fillers and Remove pauses sit above the text.
//!
//! The list is virtualised as the Captions panel's is (`captions/transcript.rs`): a table of
//! paragraph heights (laid-out heights by text and width, else an estimate) and only the rows in
//! view drawn. Every change runs a command.
//!
//! Automation ids: `transcript.status`, `transcript.transcribe`, `transcript.cancel`,
//! `transcript.find`, `transcript.prev`, `transcript.next`, `transcript.findHighlights`,
//! `transcript.removeFillers`, `transcript.removePauses`, `transcript.highlights.close`,
//! `transcript.highlight.<i>` (`.preview`, `.send`), `transcript.list`, `transcript.para.<i>`,
//! `transcript.word.<i>.<k>`, `transcript.playing`, `transcript.bar.cut`, `transcript.bar.keepOnly`,
//! `transcript.bar.play`, `transcript.bar.copy`.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use effectcraft_engine::commands::transcript_cuts::{self, Doc, Para};
use effectcraft_engine::project::{ItemId, LayerId};
use egui::text::{CCursor, LayoutJob};
use egui::{Align2, Color32, FontId, Galley, Pos2, Rect, RichText, Sense, Stroke, TextFormat, pos2, vec2};
use serde_json::{Value, json};

use super::captions::transcript::Sel;
use super::captions_panel::{clock, run};
use crate::EffectcraftApp;
use crate::dock::PanelKind;

/// The time / clip column.
const GUTTER: f32 = 58.0;
const PAD_X: f32 = 6.0;
const PAD_Y: f32 = 3.0;
/// Between two paragraphs.
const GAP: f32 = 4.0;
const FONT: f32 = 12.5;
/// The least a paragraph takes: the gutter's two lines.
const MIN_H: f32 = 32.0;
const LOW: Color32 = Color32::from_rgb(240, 160, 60);
/// A word with less confidence than this is shown as doubted.
const DOUBTED: f32 = 0.5;

/// One paragraph as shown: its text (the words joined by spaces) and each word's character range.
#[derive(Clone, Debug, Default)]
struct Row {
    text: String,
    spans: Vec<(usize, usize)>,
    /// The clip's name, for the gutter.
    clip: String,
    /// The key of its laid-out height.
    hash: u64,
}

fn rows_of(doc: &Doc, names: &HashMap<LayerId, String>) -> Vec<Row> {
    use std::hash::{Hash, Hasher};
    doc.paras
        .iter()
        .map(|p| {
            let mut text = String::new();
            let mut spans = Vec::with_capacity(p.words.len());
            let mut at = 0usize;
            for (k, w) in p.words.iter().enumerate() {
                if k > 0 {
                    text.push(' ');
                    at += 1;
                }
                let n = w.text.chars().count();
                spans.push((at, at + n));
                text.push_str(&w.text);
                at += n;
            }
            let mut h = std::collections::hash_map::DefaultHasher::new();
            text.hash(&mut h);
            Row { hash: h.finish(), clip: names.get(&p.clip).cloned().unwrap_or_default(), text, spans }
        })
        .collect()
}

/// A key of the words' comp times (what Find highlights' times are of): a cut that moves them drops
/// the list.
fn times_key(doc: &Doc) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    for w in doc.paras.iter().flat_map(|p| p.words.iter()) {
        (w.start.to_bits(), w.end.to_bits(), w.media.to_bits()).hash(&mut h);
    }
    h.finish()
}

/// A match of the find box: characters `a..b` of paragraph `para`'s text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Hit {
    para: usize,
    a: usize,
    b: usize,
}

#[derive(Debug, Default)]
struct Measured {
    width: u32,
    heights: HashMap<u64, f32>,
    generation: u64,
}

#[derive(Clone, Debug, Default, PartialEq)]
struct TableKey {
    doc: (u64, u64),
    width: u32,
    measured: u64,
}

#[derive(Clone, Debug, Default)]
struct Table {
    key: TableKey,
    tops: Vec<f32>,
    heights: Vec<f32>,
    total: f32,
}

/// The panel's state, kept in egui's data between frames (cloning it shares the words).
#[derive(Clone, Default)]
struct State {
    /// The words of (comp, revision).
    key: (u64, u64),
    doc: Arc<Doc>,
    rows: Arc<Vec<Row>>,
    times: u64,
    sel: Option<Sel>,
    find: String,
    find_at: usize,
    hits: Option<((u64, u64), String, Arc<Vec<Hit>>)>,
    /// Find highlights' list for (comp, word times): (start, end, text), best first.
    highlights: Option<((u64, u64), Vec<(f64, f64, String)>)>,
    /// Play or Preview: stop playing when the playhead passes this (comp seconds).
    until: Option<f64>,
    /// The (offset, height) the scroll area had last frame.
    view: (f32, f32),
    /// When the user last scrolled (egui time).
    user_scroll: f64,
    /// Scroll to this paragraph.
    reveal: Option<usize>,
    /// A drag past the list's edge: how far to scroll on the next frame.
    autoscroll: f32,
    measured: Arc<Mutex<Measured>>,
    table: Option<Arc<Table>>,
}

fn state_id() -> egui::Id {
    egui::Id::unique("transcript-panel")
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

#[derive(Clone, Copy)]
struct Colours {
    text: Color32,
    dim: Color32,
    faint: Color32,
    accent: Color32,
    hover: Color32,
}

/// The text of a paragraph as a layout job: orange for doubted words, fillers struck through.
fn job(p: &Para, width: f32, c: &Colours) -> LayoutJob {
    let mut job = LayoutJob::default();
    let plain = TextFormat { color: c.text, font_id: FontId::proportional(FONT), ..Default::default() };
    for (k, w) in p.words.iter().enumerate() {
        if k > 0 {
            job.append(" ", 0.0, plain.clone());
        }
        let colour = if w.filler {
            c.dim
        } else if w.conf < DOUBTED {
            LOW
        } else {
            c.text
        };
        let strike = if w.filler { Stroke::new(1.0, colour) } else { Stroke::NONE };
        job.append(&w.text, 0.0, TextFormat { color: colour, strikethrough: strike, ..plain.clone() });
    }
    job.wrap.max_width = width.max(20.0);
    job
}

fn row_height(galley_h: f32) -> f32 {
    (galley_h + 2.0 * PAD_Y).max(MIN_H)
}

/// A paragraph's height before it is laid out: its characters wrapped at `text_w` by the average
/// width of a character.
fn estimate(row: &Row, text_w: f32, line_h: f32, char_w: f32) -> f32 {
    let per_line = (text_w.max(20.0) / char_w.max(1.0)).floor().max(1.0);
    let lines = (row.text.chars().count() as f32 / per_line).ceil().max(1.0);
    row_height(lines * line_h)
}

fn build_table(painter: &egui::Painter, rows: &[Row], key: TableKey, text_w: f32, c: &Colours, measured: &HashMap<u64, f32>) -> Table {
    let mut t = Table { key, ..Default::default() };
    let font = FontId::proportional(FONT);
    let line_h = painter.layout_no_wrap("Mg".into(), font.clone(), c.text).size().y;
    const SAMPLE: &str = "the quick brown fox jumps over the lazy dog, 1234";
    let char_w = painter.layout_no_wrap(SAMPLE.into(), font, c.text).size().x / SAMPLE.chars().count() as f32;
    let mut y = 0.0;
    for r in rows {
        let h = measured.get(&r.hash).copied().unwrap_or_else(|| estimate(r, text_w, line_h, char_w));
        t.tops.push(y);
        t.heights.push(h);
        y += h + GAP;
    }
    t.total = (y - GAP).max(0.0);
    t
}

/// What was drawn of one paragraph this frame.
struct Vis {
    para: usize,
    rect: Rect,
    origin: Pos2,
    galley: Arc<Galley>,
}

/// The (paragraph, word) under `pos`: the paragraph whose row holds it (the nearest one between
/// rows), the word at the nearest character.
fn hit(vis: &[Vis], rows: &[Row], pos: Pos2) -> Option<(usize, usize)> {
    let v = vis
        .iter()
        .find(|v| pos.y >= v.rect.top() && pos.y < v.rect.bottom() + GAP)
        .or_else(|| vis.iter().min_by(|a, b| (a.rect.center().y - pos.y).abs().total_cmp(&(b.rect.center().y - pos.y).abs())))?;
    let r = rows.get(v.para)?;
    if r.spans.is_empty() {
        return None;
    }
    let idx = v.galley.cursor_from_pos(pos - v.origin).index.0;
    Some((v.para, r.spans.iter().rposition(|&(s, _)| s <= idx).unwrap_or(0)))
}

/// The rectangle of a word (characters `span`) in a laid-out paragraph at `origin`.
fn word_rect(galley: &Galley, span: (usize, usize), origin: Pos2) -> Rect {
    let a = galley.pos_from_cursor(CCursor::new(span.0));
    let b = galley.pos_from_cursor(CCursor::new(span.1));
    let right = if (b.min.y - a.min.y).abs() < 1.0 { b.max.x } else { galley.rect.right() };
    Rect::from_min_max(pos2(a.min.x, a.min.y), pos2(right.max(a.max.x + 1.0), a.max.y)).translate(origin.to_vec2())
}

/// Hollistic: the rectangles of characters `a..b` of a laid-out paragraph at `origin`, one per line
/// (a match that wraps was one box from its first line to nowhere).
fn span_rects(galley: &Galley, (a, b): (usize, usize), origin: Pos2) -> Vec<Rect> {
    let (a, e) = (galley.pos_from_cursor(CCursor::new(a)), galley.pos_from_cursor(CCursor::new(b)));
    let by = origin.to_vec2();
    if (e.min.y - a.min.y).abs() < 1.0 {
        return vec![Rect::from_min_max(a.min, pos2(e.max.x.max(a.max.x + 1.0), a.max.y)).translate(by)];
    }
    let (left, right) = (galley.rect.left(), galley.rect.right());
    let mut out = vec![Rect::from_min_max(a.min, pos2(right.max(a.max.x + 1.0), a.max.y)).translate(by)];
    // Whole lines between the first and the last.
    if e.min.y - a.max.y > 1.0 {
        out.push(Rect::from_min_max(pos2(left, a.max.y), pos2(right, e.min.y)).translate(by));
    }
    if e.max.x > left {
        out.push(Rect::from_min_max(pos2(left, e.min.y), e.max).translate(by));
    }
    out
}

/// The selected words, in reading order: (paragraph, word).
fn selected(doc: &Doc, sel: Sel) -> Vec<(usize, usize)> {
    let (f, l) = sel.ordered();
    let mut out = vec![];
    for pi in f.0..=l.0 {
        let Some(p) = doc.paras.get(pi) else { break };
        let from = if pi == f.0 { f.1 } else { 0 };
        let to = if pi == l.0 { l.1 } else { p.words.len().saturating_sub(1) };
        for k in from..=to.min(p.words.len().saturating_sub(1)) {
            if p.words.get(k).is_some() {
                out.push((pi, k));
            }
        }
    }
    out
}

/// `edit.cutWords`' `words` and `at` for a selection: a span per run of words of one clip (a clip
/// plays its media forwards, so each run's media times rise), and the comp time they play at.
pub(crate) fn cut_target(doc: &Doc, sel: Sel) -> Option<(Value, [f64; 2])> {
    let picked = selected(doc, sel);
    let word = |&(pi, k): &(usize, usize)| doc.paras.get(pi).and_then(|p| p.words.get(k).map(|w| (p, w)));
    let (first, last) = (word(picked.first()?)?, word(picked.last()?)?);
    let mut spans: Vec<Value> = vec![];
    let mut run: Option<(&Para, f64, f64)> = None;
    for at in &picked {
        let Some((p, w)) = word(at) else { continue };
        match run.as_mut() {
            Some((rp, _, to)) if rp.source == p.source && rp.clip == p.clip && w.media >= *to => *to = w.media,
            _ => {
                if let Some((rp, from, to)) = run.take() {
                    spans.push(json!({"source": rp.source, "from": from, "to": to}));
                }
                run = Some((p, w.media, w.media));
            }
        }
    }
    if let Some((rp, from, to)) = run {
        spans.push(json!({"source": rp.source, "from": from, "to": to}));
    }
    Some((Value::Array(spans), [first.1.start, last.1.end]))
}

/// The clips playing the selected words, or with no selection every clip with sound: what Remove
/// fillers and Remove pauses work on.
fn clips_for(app: &EffectcraftApp, cid: u64, doc: &Doc, sel: Option<Sel>) -> Vec<u64> {
    let mut out: Vec<u64> = vec![];
    match sel {
        Some(s) => {
            for (pi, _) in selected(doc, s) {
                if let Some(p) = doc.paras.get(pi)
                    && p.clip.0 != 0
                    && !out.contains(&p.clip.0)
                {
                    out.push(p.clip.0);
                }
            }
        }
        None => {
            if let Some(comp) = app.session.project.comp(ItemId(cid)) {
                for l in comp.layers.iter().filter(|l| super::captions::layer_has_speech(&app.session.project, l)) {
                    out.push(l.id.0);
                }
            }
        }
    }
    out
}

/// The running speech recognition: its bar, time and a Cancel button.
fn progress_row(app: &mut EffectcraftApp, ui: &mut egui::Ui, ctx: &egui::Context) -> bool {
    let Some(j) = app.session.jobs().into_iter().find(|j| j.kind == "captions" && j.running) else { return false };
    let t = app.tokens;
    ui.horizontal(|ui| {
        ui.vertical(|ui| {
            let text = if j.message.is_empty() { "Recognising speech…".to_string() } else { j.message.clone() };
            ui.add(egui::ProgressBar::new(j.fraction.unwrap_or(0.0) as f32).text(text).desired_width((ui.available_width() - 90.0).max(60.0)));
            if let Some(started) = j.started {
                ui.label(RichText::new(super::captions_panel::time_line(started, j.fraction)).size(11.0).color(t.text_dim));
            }
        });
        let b = ui.button("Cancel");
        app.auto.add("transcript.cancel", b.rect, "Cancel");
        if b.clicked() {
            run(app, ctx, "jobs.cancel", json!({"job": j.id}));
        }
    });
    ctx.request_repaint_after(std::time::Duration::from_millis(200));
    true
}

pub fn show(app: &mut EffectcraftApp, ui: &mut egui::Ui, rect: Rect) {
    let t = app.tokens;
    let ctx = ui.ctx().clone();
    let mut child = ui.new_child(egui::UiBuilder::new().max_rect(rect.shrink(8.0)).layout(egui::Layout::top_down(egui::Align::Min)));
    let ui = &mut child;
    let Some(cid) = app.session.active_comp_id() else {
        let r = ui.label(RichText::new("Open a timeline to edit it by its words.").color(t.text_dim));
        app.auto.add("transcript.status", r.rect, "Open a timeline to edit it by its words.");
        return;
    };
    let mut st: State = ctx.data(|d| d.get_temp(state_id())).unwrap_or_default();
    let key = (cid.0, app.session.revision);
    if st.key != key {
        let doc = transcript_cuts::doc(&app.session.project, cid).unwrap_or_default();
        let names: HashMap<LayerId, String> =
            app.session.project.comp(cid).map(|c| c.layers.iter().map(|l| (l.id, l.name.clone())).collect()).unwrap_or_default();
        st.rows = Arc::new(rows_of(&doc, &names));
        st.times = times_key(&doc);
        st.doc = Arc::new(doc);
        // Another sequence: the selection was of the last one's words (by
        // index), and Delete would cut whatever words of this one sat there.
        if st.key.0 != cid.0 {
            st.sel = None;
            st.find_at = 0;
        }
        // A selection of words the sequence no longer has.
        if st.sel.is_some_and(|s| {
            let (_, l) = s.ordered();
            st.doc.paras.get(l.0).is_none_or(|p| p.words.get(l.1).is_none())
        }) {
            st.sel = None;
        }
        st.key = key;
    }
    let doc = st.doc.clone();
    let rows = st.rows.clone();
    let mut actions: Vec<(String, Value)> = vec![];
    show_body(app, ui, &ctx, &mut st, &doc, &rows, cid.0, &mut actions);
    ctx.data_mut(|d| d.insert_temp(state_id(), st));
    for (id, p) in actions {
        run(app, &ctx, &id, p);
    }
}

#[allow(clippy::too_many_arguments)]
fn show_body(
    app: &mut EffectcraftApp,
    ui: &mut egui::Ui,
    ctx: &egui::Context,
    st: &mut State,
    doc: &Doc,
    rows: &[Row],
    cid: u64,
    actions: &mut Vec<(String, Value)>,
) {
    let t = app.tokens;
    let c = Colours { text: t.text, dim: t.text_dim, faint: t.text_faint, accent: t.accent, hover: t.hover };
    let now = app.session.time().seconds();
    let ui_now = ctx.input(|i| i.time);
    // ---- Play / Preview: stop after the stretch
    if let Some(u) = st.until
        && now >= u
    {
        if app.playback.playing {
            actions.push(("playback.toggle".into(), json!({})));
        }
        st.until = None;
    }
    // ---- what is transcribed
    let busy = progress_row(app, ui, ctx);
    let words = doc.words();
    if doc.clips == 0 && words == 0 {
        let text = "Put clips with speech on the timeline to edit the video by its words.";
        let r = ui.label(RichText::new(text).color(t.text_dim));
        app.auto.add("transcript.status", r.rect, text);
        return;
    }
    if !doc.untranscribed.is_empty() {
        let n = doc.untranscribed.len();
        let text = if words == 0 {
            "Transcribe your clips to edit the video by its words: select words and cut them, and the video is cut with them.".to_string()
        } else if n == 1 {
            "1 clip has no transcript yet.".to_string()
        } else {
            format!("{n} clips have no transcript yet.")
        };
        ui.horizontal_wrapped(|ui| {
            let r = ui.label(RichText::new(&text).color(if words == 0 { t.text } else { LOW }));
            app.auto.add("transcript.status", r.rect, &text);
            let b = ui
                .add_enabled(!busy, egui::Button::new(RichText::new("Transcribe").strong()).fill(t.accent))
                .on_hover_text("Recognise the speech on this computer. No captions are made; Auto Captions uses the same transcript without listening again.");
            app.auto.add("transcript.transcribe", b.rect, "Transcribe");
            if b.clicked() {
                actions.push((
                    "captions.generate".into(),
                    json!({"comp": cid, "caption": false, "layers": doc.untranscribed.iter().map(|l| l.0).collect::<Vec<_>>()}),
                ));
            }
        });
        ui.add_space(4.0);
    }
    if words == 0 {
        if doc.untranscribed.is_empty() {
            let text = "No speech was found in these clips.";
            let r = ui.label(RichText::new(text).color(t.text_dim));
            app.auto.add("transcript.status", r.rect, text);
        }
        return;
    }
    // ---- find
    let hkey = (st.key, st.find.clone());
    if st.find.is_empty() {
        st.hits = None;
    } else if st.hits.as_ref().map(|h| (h.0, h.1.clone())) != Some(hkey.clone()) {
        let mut hits = vec![];
        for (pi, r) in rows.iter().enumerate() {
            for (a, b) in effectcraft_engine::captions::find::find_all(&r.text, &st.find, false, false) {
                hits.push(Hit { para: pi, a, b });
            }
        }
        st.hits = Some((hkey.0, hkey.1, Arc::new(hits)));
    }
    let hits: Arc<Vec<Hit>> = st.hits.as_ref().map(|h| h.2.clone()).unwrap_or_default();
    st.find_at = st.find_at.min(hits.len().saturating_sub(1));
    let mut step: i32 = 0;
    let mut find_highlights = false;
    let (mut fillers_dialog, mut pauses_dialog) = (false, false);
    ui.horizontal_wrapped(|ui| {
        let r = ui.add(egui::TextEdit::singleline(&mut st.find).desired_width(120.0).hint_text("Find"));
        app.auto.add("transcript.find", r.rect, "Find");
        if r.changed() {
            st.find_at = 0;
        }
        if r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
            step = if ui.input(|i| i.modifiers.shift) { -1 } else { 1 };
            r.request_focus();
        }
        let b = ui.small_button("Prev");
        app.auto.add("transcript.prev", b.rect, "Previous match");
        if b.clicked() {
            step = -1;
        }
        let b = ui.small_button("Next");
        app.auto.add("transcript.next", b.rect, "Next match");
        if b.clicked() {
            step = 1;
        }
        if !st.find.is_empty() {
            let label = if hits.is_empty() { "No matches".to_string() } else { format!("{} of {}", st.find_at + 1, hits.len()) };
            ui.label(RichText::new(label).size(11.0).color(c.dim));
        }
        let b = ui.small_button("Highlights").on_hover_text("Suggest the strongest 15-60 s stretches of whole sentences");
        app.auto.add("transcript.findHighlights", b.rect, "Find highlights");
        find_highlights = b.clicked();
    });
    ui.horizontal_wrapped(|ui| {
        let b = ui.button("Remove fillers").on_hover_text("Cut the ums and uhs out of the selected words' clips (or all clips)");
        app.auto.add("transcript.removeFillers", b.rect, "Remove fillers");
        fillers_dialog = b.clicked();
        let b = ui.button("Remove pauses").on_hover_text("Cut the silences out of the selected words' clips (or all clips)");
        app.auto.add("transcript.removePauses", b.rect, "Remove pauses");
        pauses_dialog = b.clicked();
    });
    if step != 0 && !hits.is_empty() {
        let n = hits.len() as i64;
        st.find_at = ((st.find_at as i64 + i64::from(step)).rem_euclid(n)) as usize;
        if let Some(h) = hits.get(st.find_at)
            && let (Some(r), Some(p)) = (rows.get(h.para), doc.paras.get(h.para))
        {
            let k = r.spans.iter().rposition(|&(s, _)| s <= h.a).unwrap_or(0);
            st.sel = Some(Sel { a: (h.para, k), b: (h.para, k) });
            st.reveal = Some(h.para);
            actions.push(("time.set".into(), json!({"time": p.words.get(k).map_or(p.start(), |w| w.start) + 1e-3})));
        }
    }
    if find_highlights && let Some(r) = run(app, ctx, "captions.findHighlights", json!({"comp": cid})) {
        st.highlights = Some(((cid, st.times), super::captions::transcript::highlights_of(&r)));
    }
    highlights_list(app, ui, st, cid, &c, actions);
    if fillers_dialog || pauses_dialog {
        let clips = clips_for(app, cid, doc, st.sel);
        if !clips.is_empty() {
            actions.push(("layer.select".into(), json!({"layers": clips})));
        }
        actions.push((if fillers_dialog { "edit.removeFillersDialog" } else { "edit.removeSilenceDialog" }.into(), json!({})));
    }
    // ---- the paragraphs
    let panel = ui.available_rect_before_wrap();
    let text_w = (panel.width() - GUTTER - 2.0 * PAD_X - 14.0).max(40.0);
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
    let tkey = TableKey { doc: st.key, width, measured: measured_gen };
    if st.table.as_ref().map(|t| &t.key) != Some(&tkey) {
        let m = lock(&st.measured);
        st.table = Some(Arc::new(build_table(ui.painter(), rows, tkey, text_w, &c, &m.heights)));
    }
    let Some(table) = st.table.clone() else { return };
    let playing = doc.paras.partition_point(|p| p.start() <= now).checked_sub(1).filter(|&i| doc.paras.get(i).is_some_and(|p| now < p.end()));
    let mut want: Option<f32> = None;
    if let Some(pi) = st.reveal.take() {
        if let Some(top) = table.tops.get(pi) {
            want = Some((top - 40.0).max(0.0));
        }
    } else if app.playback.playing
        && ui_now - st.user_scroll > 3.0
        && let Some(pi) = playing
        && let (Some(&top), Some(&h)) = (table.tops.get(pi), table.heights.get(pi))
        && (top < st.view.0 + 8.0 || top + h > st.view.0 + st.view.1 - 8.0)
    {
        want = Some((top - st.view.1 * 0.3).max(0.0));
    }
    if want.is_none() && st.autoscroll != 0.0 {
        want = Some((st.view.0 + st.autoscroll).clamp(0.0, (table.total - st.view.1).max(0.0)));
        st.user_scroll = ui_now;
    }
    let mut autoscroll = 0.0f32;
    let mut laid_out: Vec<(u64, f32)> = vec![];
    let sel = st.sel;
    let mut new_sel: Option<Option<Sel>> = None;
    let mut sel_rect: Option<Rect> = None;
    let mut list_focus = false;
    let mut area = egui::ScrollArea::vertical().id_salt("transcript-panel-list").auto_shrink([false, false]);
    if let Some(y) = want {
        area = area.vertical_scroll_offset(y);
    }
    let out = area.show_viewport(ui, |ui, viewport| {
        ui.set_height(table.total.max(1.0));
        let width = ui.available_width();
        let origin = ui.max_rect().min;
        let resp =
            ui.interact(Rect::from_min_size(origin, vec2(width, table.total.max(1.0))), ui.scope_id().with("transcript-panel-hit"), Sense::click_and_drag());
        let first = table.tops.partition_point(|&y| y < viewport.min.y).saturating_sub(1);
        let mut vis: Vec<Vis> = vec![];
        // Rows laid out taller (or shorter) than the table's estimate push the rows after them,
        // so what shows is right at once; the table takes the heights on the next frame.
        let mut shift = 0.0f32;
        for pi in first..rows.len() {
            let (Some(&top), Some(&h), Some(r), Some(p)) = (table.tops.get(pi), table.heights.get(pi), rows.get(pi), doc.paras.get(pi)) else { break };
            let top = top + shift;
            if top > viewport.max.y {
                break;
            }
            let galley = ui.painter().layout_job(job(p, text_w, &c));
            let real = row_height(galley.size().y);
            if (real - h).abs() > 0.5 {
                laid_out.push((r.hash, real));
            }
            shift += real - h;
            let rect = Rect::from_min_size(pos2(origin.x, origin.y + top), vec2(width, real));
            let current = playing == Some(pi);
            let painter = ui.painter();
            if current {
                painter.rect_filled(rect, 3.0, c.hover);
            }
            // The gutter: the time, then the clip.
            // Hollistic: cut at the text's edge (a time past the hour, a wide name).
            let gutter = Rect::from_min_max(rect.min, pos2(rect.left() + GUTTER + PAD_X - 2.0, rect.max.y));
            let gutter = painter.with_clip_rect(gutter.intersect(painter.clip_rect()));
            gutter.text(pos2(rect.left() + PAD_X, rect.top() + PAD_Y), Align2::LEFT_TOP, clock(p.start()), FontId::monospace(11.0), c.dim);
            let name: String = if r.clip.chars().count() > 9 { format!("{}…", r.clip.chars().take(8).collect::<String>()) } else { r.clip.clone() };
            gutter.text(pos2(rect.left() + PAD_X, rect.top() + PAD_Y + 14.0), Align2::LEFT_TOP, name, FontId::proportional(10.0), c.faint);
            let text_origin = pos2(rect.left() + GUTTER + PAD_X, rect.top() + PAD_Y);
            app.auto.add(&format!("transcript.para.{pi}"), Rect::from_min_size(text_origin, galley.size()), &r.text);
            // Backgrounds under the text: the playing word, the find matches, the selection.
            if current && let Some(k) = p.words.iter().rposition(|w| w.start <= now) {
                let wr = word_rect(&galley, r.spans.get(k).copied().unwrap_or((0, 0)), text_origin);
                painter.rect_filled(wr.expand(1.0), 2.0, c.accent.gamma_multiply(0.55));
                app.auto.add("transcript.playing", wr, p.words.get(k).map_or("", |w| w.text.as_str()));
            }
            for (n, h) in hits.iter().enumerate().filter(|(_, h)| h.para == pi) {
                let strength = if n == st.find_at { 0.7 } else { 0.3 };
                for hr in span_rects(&galley, (h.a, h.b), text_origin) {
                    painter.rect_filled(hr.expand(1.0), 2.0, Color32::from_rgb(220, 170, 40).gamma_multiply(strength));
                }
            }
            if let Some(s) = sel {
                for (_, &span) in r.spans.iter().enumerate().filter(|(k, _)| s.contains(pi, *k)) {
                    let sr = word_rect(&galley, span, text_origin);
                    painter.rect_filled(sr.expand(1.0), 2.0, c.accent.gamma_multiply(0.45));
                    if sel_rect.is_none() {
                        sel_rect = Some(sr);
                    }
                }
            }
            painter.galley(text_origin, galley.clone(), c.text);
            // Where each word is (agents click words by these).
            for (k, &span) in r.spans.iter().enumerate() {
                let label = p.words.get(k).map_or(String::new(), |w| if w.filler { format!("{} [filler]", w.text) } else { w.text.clone() });
                app.auto.add(&format!("transcript.word.{pi}.{k}"), word_rect(&galley, span, text_origin), &label);
            }
            vis.push(Vis { para: pi, rect, origin: text_origin, galley });
        }
        // ---- pointer
        let pointer = ui.input(|i| i.pointer.interact_pos());
        let shift_held = ui.input(|i| i.modifiers.shift);
        if resp.drag_started()
            && let Some(p) = ui.input(|i| i.pointer.press_origin()).and_then(|p| hit(&vis, rows, p))
        {
            new_sel = Some(Some(Sel { a: p, b: p }));
        }
        if resp.dragged()
            && let Some(p) = pointer.and_then(|p| hit(&vis, rows, p))
        {
            let a = new_sel.flatten().or(sel).map_or(p, |s| s.a);
            new_sel = Some(Some(Sel { a, b: p }));
        }
        // A drag past the visible list's top or bottom scrolls that way, faster the further out.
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
            && let Some((pi, k)) = pointer.and_then(|p| hit(&vis, rows, p))
            && let Some(p) = doc.paras.get(pi)
        {
            if shift_held && let Some(s) = sel {
                new_sel = Some(Some(Sel { a: s.a, b: (pi, k) }));
            } else {
                new_sel = Some(None);
                actions.push(("time.set".into(), json!({"time": p.words.get(k).map_or(p.start(), |w| w.start) + 1e-3})));
            }
        }
        list_focus = resp.clicked() || resp.drag_started();
    });
    if list_focus {
        // The keyboard goes to the list (Delete cuts the selection), not to the find box.
        ctx.memory_mut(|m| {
            if let Some(f) = m.focused() {
                m.surrender_focus(f);
            }
        });
        app.ui.focused = PanelKind::Transcript;
    }
    if ctx.input(|i| i.smooth_scroll_delta.y != 0.0) && ctx.input(|i| i.pointer.hover_pos()).is_some_and(|p| out.inner_rect.contains(p)) {
        st.user_scroll = ui_now;
    }
    st.view = (out.state.clamped_offset().y, out.inner_rect.height());
    app.auto.add("transcript.list", out.inner_rect, "Transcript");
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
    if let Some(s) = new_sel {
        st.sel = s;
    }
    // ---- the keyboard: Delete cuts the selected words, Escape lets go of them
    if let Some(s) = st.sel
        && app.ui.focused == PanelKind::Transcript
        && app.dialog.is_none()
        && !ctx.egui_wants_keyboard_input()
    {
        if ctx.input(|i| i.key_pressed(egui::Key::Delete) || i.key_pressed(egui::Key::Backspace)) {
            if let Some((words, at)) = cut_target(doc, s) {
                actions.push(("edit.cutWords".into(), json!({"comp": cid, "words": words, "at": at, "keep": false})));
            }
            st.sel = None;
        } else if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
            st.sel = None;
        }
    }
    // ---- the bar over the selection
    if let Some(s) = st.sel {
        let at = sel_rect.map_or(panel.left_top(), |r| pos2(r.left().max(panel.left()), (r.top() - 34.0).max(panel.top())));
        selection_bar(app, ctx, st, doc, s, cid, at, actions);
    }
}

/// Find highlights' list: each stretch with Preview (plays it and stops at its end) and New
/// sequence (`edit.rangeToSequence`: a copy of the sequence cut to it).
fn highlights_list(app: &mut EffectcraftApp, ui: &mut egui::Ui, st: &mut State, cid: u64, c: &Colours, actions: &mut Vec<(String, Value)>) {
    let Some(((hc, hk), list)) = st.highlights.clone() else { return };
    // The words moved (a cut) or another sequence is open: the times are stale.
    if (hc, hk) != (cid, st.times) {
        st.highlights = None;
        return;
    }
    let mut close = false;
    let mut preview: Option<(f64, f64)> = None;
    egui::Frame::group(ui.style()).show(ui, |ui| {
        ui.horizontal(|ui| {
            ui.label(RichText::new("Highlights").strong());
            let b = ui.small_button("×").on_hover_text("Close");
            app.auto.add("transcript.highlights.close", b.rect, "Close highlights");
            close = b.clicked();
        });
        if list.is_empty() {
            ui.label(RichText::new("No highlights: no run of whole sentences lasts 15-60 s").size(11.0).color(c.dim));
        }
        // Hollistic: a long list scrolls in its own room (it pushed the transcript off the panel).
        egui::ScrollArea::vertical().id_salt("transcript-highlights").max_height(160.0).auto_shrink([false, true]).show(ui, |ui| {
            for (i, (a, b, text)) in list.iter().enumerate() {
                ui.horizontal(|ui| {
                    let r = ui.small_button("Preview").on_hover_text("Play this stretch");
                    app.auto.add(&format!("transcript.highlight.{i}.preview"), r.rect, "Preview highlight");
                    if r.clicked() {
                        preview = Some((*a, *b));
                    }
                    let r = ui.small_button("New sequence").on_hover_text("A copy of this sequence cut to this stretch");
                    app.auto.add(&format!("transcript.highlight.{i}.send"), r.rect, "Send highlight to a new sequence");
                    if r.clicked() {
                        actions.push(("edit.rangeToSequence".into(), json!({"comp": cid, "start": a, "end": b})));
                    }
                    let mut short: String = text.chars().take(90).collect();
                    if text.chars().count() > 90 {
                        short.push('…');
                    }
                    let line = RichText::new(format!("{}–{} · {:.0} s  {short}", clock(*a), clock(*b), b - a)).size(11.0);
                    let r = ui.add(egui::Label::new(line).truncate()).on_hover_text(text.as_str());
                    app.auto.add(&format!("transcript.highlight.{i}"), r.rect, text);
                });
            }
        });
    });
    if close {
        st.highlights = None;
    }
    if let Some((a, b)) = preview {
        play(app, st, a, b, actions);
    }
}

/// Play from `a`, stopping at `b`.
fn play(app: &EffectcraftApp, st: &mut State, a: f64, b: f64, actions: &mut Vec<(String, Value)>) {
    actions.push(("time.set".into(), json!({"time": a})));
    if !app.playback.playing {
        actions.push(("playback.toggle".into(), json!({})));
    }
    st.until = Some(b);
}

/// The floating bar over the selected words.
#[allow(clippy::too_many_arguments)]
fn selection_bar(app: &mut EffectcraftApp, ctx: &egui::Context, st: &mut State, doc: &Doc, sel: Sel, cid: u64, at: Pos2, actions: &mut Vec<(String, Value)>) {
    let Some((words, span)) = cut_target(doc, sel) else { return };
    let mut close = false;
    let mut play_span = false;
    egui::Area::new(egui::Id::unique("transcript-panel-bar")).order(egui::Order::Foreground).fixed_pos(at).show(ctx, |ui| {
        egui::Frame::popup(ui.style()).show(ui, |ui| {
            ui.horizontal(|ui| {
                for (keep, label, tip, id) in [
                    (false, "Cut from video", "Cut these words out of the video (Delete): the rest closes up", "cut"),
                    (true, "Keep only this", "Keep only these words of their clip: the rest of the clip is cut", "keepOnly"),
                ] {
                    let b = ui.button(label).on_hover_text(tip);
                    app.auto.add(&format!("transcript.bar.{id}"), b.rect, label);
                    if b.clicked() {
                        actions.push(("edit.cutWords".into(), json!({"comp": cid, "words": words.clone(), "at": span, "keep": keep})));
                        close = true;
                    }
                }
                let b = ui.button("Play").on_hover_text("Play these words");
                app.auto.add("transcript.bar.play", b.rect, "Play");
                play_span = b.clicked();
                let b = ui.button("Copy").on_hover_text("Copy these words as text");
                app.auto.add("transcript.bar.copy", b.rect, "Copy");
                if b.clicked() {
                    let text: Vec<&str> =
                        selected(doc, sel).iter().filter_map(|&(pi, k)| doc.paras.get(pi).and_then(|p| p.words.get(k)).map(|w| w.text.as_str())).collect();
                    ctx.copy_text(text.join(" "));
                }
            });
        });
    });
    if play_span {
        play(app, st, span[0], span[1], actions);
    }
    if close {
        st.sel = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use effectcraft_engine::commands::transcript_cuts::Word;
    use effectcraft_engine::project::captions::SourceKey;

    fn para(item: u64, clip: u64, words: &[(&str, f64, f64)]) -> Para {
        Para {
            source: SourceKey::Footage { item: ItemId(item), track: 0 },
            clip: LayerId(clip),
            words: words.iter().map(|&(t, a, m)| Word { text: t.into(), start: a, end: a + 0.3, media: m, conf: 1.0, filler: false }).collect(),
        }
    }

    #[test]
    fn a_row_has_a_span_for_every_word() {
        let doc = Doc { paras: vec![para(1, 5, &[("Welcome", 0.0, 0.0), ("tö", 0.4, 0.4), ("the", 0.8, 0.8)])], ..Default::default() };
        let r = rows_of(&doc, &HashMap::from([(LayerId(5), "Interview".to_string())])).remove(0);
        assert_eq!(r.text, "Welcome tö the");
        assert_eq!(r.spans, [(0, 7), (8, 10), (11, 14)], "characters, not bytes");
        assert_eq!(r.clip, "Interview");
    }

    /// The cut names the words per run of one clip (media rising), and where they play.
    #[test]
    fn a_selection_over_two_clips_cuts_a_span_in_each() {
        // Clip 5 plays media 10.. at comp 0; clip 6 plays the same file's media 2.. after it.
        let doc = Doc {
            paras: vec![para(1, 5, &[("a", 0.0, 10.0), ("b", 0.4, 10.4)]), para(1, 6, &[("c", 1.0, 2.0), ("d", 1.4, 2.4), ("e", 1.8, 2.8)])],
            ..Default::default()
        };
        let (words, at) = cut_target(&doc, Sel { a: (1, 1), b: (0, 1) }).unwrap();
        assert_eq!(
            words,
            json!([{"source": {"footage": {"item": 1, "track": 0}}, "from": 10.4, "to": 10.4}, {"source": {"footage": {"item": 1, "track": 0}}, "from": 2.0, "to": 2.4}])
        );
        assert_eq!(at, [0.4, 1.4 + 0.3]);
        assert!(cut_target(&Doc::default(), Sel { a: (0, 0), b: (0, 0) }).is_none());
    }

    #[test]
    fn a_selection_reads_in_order_across_paragraphs() {
        let doc = Doc { paras: vec![para(1, 5, &[("a", 0.0, 0.0), ("b", 0.4, 0.4)]), para(1, 5, &[("c", 2.0, 2.0), ("d", 2.4, 2.4)])], ..Default::default() };
        assert_eq!(selected(&doc, Sel { a: (1, 0), b: (0, 1) }), [(0, 1), (1, 0)]);
        assert_eq!(selected(&doc, Sel { a: (0, 0), b: (9, 9) }).len(), 4, "a selection past the end stops at it");
    }
}

//! The Auto Captions popover: look, length, language and what to caption, with
//! the model, word timing, names and terms and the rest under Advanced. It remembers your last
//! choices (`Prefs::captions`), runs `captions.generate` (never a form) and closes on Escape or a
//! click outside it. [`open`] asks for it; [`frame`] (the Captions panel's per-frame hook) draws it.
//!
//! The top row is the theme strip (the six most used caption themes, as the Style
//! tab's gallery draws them, and More…: `captions.generate {theme}`); the active word's look
//! chips moved under Advanced.
//!
//! "I have the script": paste the words (one caption per line, or open a `.txt`) and
//! `captions.script` times them to the clip's speech, optionally isolating the voice from a music
//! bed first (off by default). [`open_script`] opens the popover with it unfolded.

use effectcraft_engine::captions::speech::{self, MODELS};
use effectcraft_engine::prefs_captions::CaptionPrefs;
use effectcraft_ml_protocol::languages::{WHISPER_LANGUAGES, language_name};
use egui::{Align2, Key, Modifiers, Rect, RichText, vec2};
use serde_json::{Value, json};

use super::{Of, Target};
use crate::EffectcraftApp;
use crate::i18n::{tr, tr_args};

/// Width of the popover.
const WIDTH: f32 = 400.0;

/// The look chips: (parameter, label).
/// Every active-word kind (`captions.generate {highlight}` takes them all).
pub(crate) const LOOKS: [(&str, &str); 9] = [
    ("none", "Plain"),
    ("colour", "Colour"),
    ("karaoke", "Karaoke"),
    ("supersize", "Supersize"),
    ("glow", "Glow"),
    ("bounce", "Bounce"),
    ("shake", "Shake"),
    ("box", "Box"),
    ("underline", "Underline"),
];
/// The lengths: (parameter, label).
pub(crate) const LENGTHS: [(&str, &str); 3] = [("long", "Long"), ("short", "Short"), ("single", "Single word")];
/// Recognise again: (parameter, label).
pub(crate) const AGAIN: [(&str, &str); 3] = [("auto", "Auto"), ("true", "Always"), ("false", "Never")];
/// The languages listed before you search.
const COMMON: [&str; 8] = ["en", "es", "fr", "de", "ja", "zh", "pt", "ru"];

/// A request to open the popover, picked up by the next [`frame`].
#[derive(Clone, Default)]
struct Pending {
    anchor: Option<Rect>,
    target: Target,
}

/// The open popover.
#[derive(Clone)]
struct State {
    anchor: Option<Rect>,
    comp: u64,
    /// The layers asked for (empty: none given) and how to call them.
    layers: Vec<u64>,
    of: Of,
    /// "Whole sequence" rather than the given layers.
    all: bool,
    sequence: bool,
    /// Index into [`LENGTHS`].
    length: usize,
    language: String,
    search: String,
    /// `None`: the track's own.
    highlight: Option<String>,
    /// The theme the captioned track gets (a library id; `None`: the track's own).
    theme: Option<String>,
    model: String,
    /// [`QUALITIES`] id (empty: automatic).
    quality: String,
    align: bool,
    verbatim: bool,
    quotes: bool,
    new_track: bool,
    /// Index into [`AGAIN`].
    again: usize,
    advanced: bool,
    vocab_text: String,
    vocab_orig: Vec<String>,
    /// Why speech recognition can't start, asked once when the popover opened.
    problem: Option<String>,
    models: Vec<(String, bool, u32)>,
    /// The track Translate to English works on, or why it can't.
    translate: Result<u64, &'static str>,
    error: Option<String>,
    /// Frames since it opened (a click that opened it is not a click outside).
    age: u32,
    /// The "I have the script" section.
    script: Script,
}

/// The "I have the script" section: unfolded, the pasted words, Isolate the voice.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Script {
    open: bool,
    text: String,
    isolate: bool,
    /// The clip already has a transcript under the span: the command's
    /// refusal, shown with a Replace button (`replace: true`).
    confirm: Option<String>,
    /// The user pressed that button.
    replace: bool,
}

/// The biggest `.txt` the section opens (a script, not a book).
const SCRIPT_MAX_BYTES: u64 = 1 << 20;

fn pending_id() -> egui::Id {
    egui::Id::unique("captions-popover-pending")
}

fn state_id() -> egui::Id {
    egui::Id::unique("captions-popover")
}

/// The theme strip's More… popup.
fn more_themes_id() -> egui::Id {
    egui::Id::unique("captions-popover-themes")
}

/// Asks the next popover to open with "I have the script" unfolded.
fn script_request_id() -> egui::Id {
    egui::Id::unique("captions-popover-script")
}

/// [`open`] with "I have the script" unfolded.
pub(crate) fn open_script(ctx: &egui::Context, anchor: Option<Rect>, target: Target) {
    ctx.data_mut(|d| d.insert_temp(script_request_id(), true));
    open(ctx, anchor, target);
}

/// `captions.script` for the section: the pasted text, Isolate the voice, and the
/// clip when the popover was given one with sound (else the command picks the selected / only one).
fn script_params(st: &State, clip: Option<u64>) -> Value {
    let mut p = json!({"comp": st.comp, "text": st.script.text, "isolate": st.script.isolate, "wait": false});
    if st.script.replace {
        p["replace"] = json!(true); // The user confirmed it
    }
    if let Some(c) = clip.filter(|_| !st.all) {
        p["clip"] = json!(c);
    }
    p
}

/// Time the pasted script to the speech (a background job).
fn run_script(app: &mut EffectcraftApp, ctx: &egui::Context, st: &State) -> Result<(), String> {
    let clip = script_clip(&app.session.project, st);
    crate::menus::invoke(app, ctx, "captions.script", script_params(st, clip)).map(|_| ())
}

/// The clip the script is timed to: the popover's speaking layer when they are one
/// clip (a sequence clip and its linked sound are one: same footage, track and span, as
/// `captions.script` counts them); several clips send none, so the command refuses instead of
/// timing the whole script to the first one.
fn script_clip(project: &effectcraft_engine::project::Project, st: &State) -> Option<u64> {
    use effectcraft_engine::project::{LayerSource, audio_tracks::layer_track};
    let comp = project.comp(effectcraft_engine::project::ItemId(st.comp))?;
    let mut speaking: Vec<_> = st
        .layers
        .iter()
        .filter_map(|id| comp.layer(effectcraft_engine::project::LayerId(*id)))
        .filter(|l| super::layer_has_speech(project, l))
        .filter_map(|l| match &l.source {
            LayerSource::Footage { item } => Some(((l.in_point, l.out_point, item.0, layer_track(l)), l.id.0)),
            _ => None,
        })
        .collect();
    let first = speaking.first()?.1;
    speaking.sort_by_key(|(k, _)| *k);
    speaking.dedup_by_key(|(k, _)| *k);
    (speaking.len() == 1).then_some(first)
}

/// `captions.script` refused: replacing the clip's transcript is confirmed first
/// (the section shows Replace and time the script), anything else is the popover's error.
fn script_failed(st: &mut State, e: String) {
    if !st.script.replace && e.contains(effectcraft_engine::captions::script::REPLACES) {
        st.script.confirm = Some(e);
    } else {
        st.script.replace = false;
        st.error = Some(e);
    }
}

/// A `.txt` script's text, refused when it is too big or not text.
fn read_script(path: &str) -> Result<String, String> {
    let len = std::fs::metadata(path).map_err(|e| format!("{path}: {e}"))?.len();
    if len > SCRIPT_MAX_BYTES {
        return Err(tr_args("{} is too big for a script ({} MB)", &[&path, &format!("{:.1}", len as f64 / 1e6)]));
    }
    std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))
}

/// Ask for the popover: under `anchor` (the button that was pressed), else centred. It opens at
/// the next frame, with the choices last made.
pub(crate) fn open(ctx: &egui::Context, anchor: Option<Rect>, target: Target) {
    ctx.data_mut(|d| d.insert_temp(pending_id(), Pending { anchor, target }));
    ctx.request_repaint();
}

/// The words of a names-and-terms field: one per line or separated by commas, trimmed, each once.
pub(crate) fn parse_words(text: &str) -> Vec<String> {
    let mut out: Vec<String> = vec![];
    for w in text.split(['\n', ',']).map(str::trim).filter(|w| !w.is_empty()) {
        if !out.iter().any(|x| x == w) {
            out.push(w.to_string());
        }
    }
    out
}

/// A language's name for the list: "Detect" for `auto`.
fn language_label(code: &str) -> String {
    if code == "auto" { tr("Detect").to_string() } else { language_name(code).map(str::to_string).unwrap_or_else(|| code.to_string()) }
}

/// "Exact word timing" starts ticked only when the aligner is already on disk (or
/// the host can't say): a default never starts a 1.2 GB download.
fn default_align(pref: bool, aligner_downloaded: Option<bool>) -> bool {
    pref && aligner_downloaded != Some(false)
}

/// The checkbox's label, saying whether the aligner is downloaded.
fn align_label(aligner_downloaded: Option<bool>) -> &'static str {
    match aligner_downloaded {
        Some(true) => "Exact word timing (the aligner is downloaded)",
        _ => "Exact word timing (needs a 1.3 GB download)",
    }
}

fn build(app: &EffectcraftApp, p: Pending) -> Option<State> {
    let comp_id = p.target.comp.or_else(|| app.session.active_comp_id().map(|c| c.0))?;
    let comp = app.session.project.comp(effectcraft_engine::project::ItemId(comp_id))?;
    let prefs = &app.session.prefs.captions;
    let vocab_orig = comp.captions.as_ref().map(|c| c.vocabulary.clone()).unwrap_or_default();
    let rec = speech::recognizer();
    let problem = match &rec {
        Some(r) => r.check().err(),
        None => Some("Hollistic's AI tools aren't running here".to_string()),
    };
    let known_language = prefs.language == "auto" || language_name(&prefs.language).is_some();
    let highlight = LOOKS.iter().find(|(id, _)| *id == prefs.highlight).map(|(id, _)| id.to_string());
    Some(State {
        anchor: p.anchor,
        comp: comp_id,
        all: p.target.all || p.target.layers.is_empty(),
        layers: p.target.layers,
        of: p.target.of,
        sequence: comp.edit.is_some(),
        length: super::default_length(Some(comp)),
        language: if known_language { prefs.language.clone() } else { "auto".into() },
        search: String::new(),
        highlight,
        theme: None,
        model: if MODELS.iter().any(|(m, _)| *m == prefs.model) { prefs.model.clone() } else { String::new() },
        quality: if QUALITIES.iter().any(|(q, _)| *q == prefs.quality) { prefs.quality.clone() } else { String::new() },
        align: default_align(prefs.align, rec.as_ref().and_then(|r| r.aligner_downloaded())),
        verbatim: prefs.verbatim,
        quotes: prefs.quotes,
        new_track: false,
        again: 0,
        advanced: prefs.advanced_open,
        vocab_text: vocab_orig.join("\n"),
        vocab_orig,
        problem,
        models: rec.map(|r| r.models()).unwrap_or_default(),
        translate: super::translate_source(&app.session.project, comp_id),
        error: None,
        age: 0,
        script: Script::default(),
    })
}

/// The parameters of `captions.generate` for the choices made.
fn generate_params(st: &State) -> Value {
    let mut p = json!({
        "comp": st.comp,
        "mode": LENGTHS[st.length.min(LENGTHS.len() - 1)].0,
        "language": st.language,
        "align": st.align,
        "verbatim": st.verbatim,
        "again": AGAIN[st.again.min(AGAIN.len() - 1)].0,
        "newTrack": st.new_track,
        "quotes": st.quotes,
        "wait": false,
    });
    if st.all || st.layers.is_empty() {
        p["scope"] = json!("all");
    } else {
        p["layers"] = json!(st.layers);
    }
    if !st.model.is_empty() {
        p["model"] = json!(st.model);
    }
    if !st.quality.is_empty() {
        p["quality"] = json!(st.quality);
    }
    if let Some(h) = &st.highlight {
        p["highlight"] = json!(h);
    }
    if let Some(th) = &st.theme {
        p["theme"] = json!(th);
    }
    p
}

/// What is remembered for next time.
fn remembered(st: &State) -> CaptionPrefs {
    CaptionPrefs {
        language: st.language.clone(),
        model: st.model.clone(),
        align: st.align,
        verbatim: st.verbatim,
        quotes: st.quotes,
        highlight: st.highlight.clone().unwrap_or_default(),
        advanced_open: st.advanced,
        quality: st.quality.clone(),
    }
}

/// Generate: the names and terms first when they changed (they are part of what is recognised),
/// then the choices are remembered and `captions.generate` starts in the background.
fn generate(app: &mut EffectcraftApp, ctx: &egui::Context, st: &State) -> Result<(), String> {
    let words = parse_words(&st.vocab_text);
    if words != st.vocab_orig {
        app.session.execute("captions.vocabulary", json!({"comp": st.comp, "words": words})).map_err(|e| e.to_string())?;
    }
    if let Ok(value) = serde_json::to_value(remembered(st)) {
        // A setting that can't be saved must not stop the captions.
        let _ = app.session.execute("prefs.set", json!({"key": "captions", "value": value}));
    }
    crate::menus::invoke(app, ctx, "captions.generate", generate_params(st)).map(|_| ())
}

/// The target row's name for the layers given.
fn given_label(of: Of) -> &'static str {
    match of {
        Of::Clip => "This clip",
        Of::Selection => "Selected clips",
        Of::Track => "This track",
    }
}

/// The recognition qualities: (`captions.generate` `quality`, label); the empty
/// id is automatic (Accurate on the GPU, Fast on the CPU).
pub(crate) const QUALITIES: [(&str, &str); 3] = [("", "Automatic"), ("fast", "Fast"), ("accurate", "Accurate")];

/// The quality chips (automation ids `<prefix>.<id>`, `auto` for automatic);
/// true when `q` changed.
pub(crate) fn quality_chips(app: &mut EffectcraftApp, ui: &mut egui::Ui, prefix: &str, q: &mut String) -> bool {
    let mut changed = false;
    for (id, label) in QUALITIES {
        let r = ui.selectable_label(q.as_str() == id, tr(label)).on_hover_text(tr(QUALITY_HOVER));
        app.auto.add(&format!("{prefix}.{}", if id.is_empty() { "auto" } else { id }), r.rect, label);
        if r.clicked() && q.as_str() != id {
            *q = id.to_string();
            changed = true;
        }
    }
    changed
}

/// The quality chips' tooltip.
const QUALITY_HOVER: &str =
    "Accurate weighs several readings at once (beam search): fewer wrong words, slower. Automatic: Accurate on the GPU, Fast on the CPU.";

/// A selectable chip registered for automation; true when clicked.
fn chip(app: &mut EffectcraftApp, ui: &mut egui::Ui, id: &str, label: &str, on: bool) -> bool {
    let r = ui.selectable_label(on, tr(label));
    app.auto.add(&format!("captions.popover.{id}"), r.rect, label);
    r.clicked()
}

fn check(app: &mut EffectcraftApp, ui: &mut egui::Ui, id: &str, label: &str, value: &mut bool) {
    let r = ui.checkbox(value, tr(label));
    app.auto.add(&format!("captions.popover.{id}"), r.rect, label);
}

fn row(dim: egui::Color32, ui: &mut egui::Ui, label: &str, add: impl FnOnce(&mut egui::Ui)) {
    ui.horizontal_wrapped(|ui| {
        ui.add_sized(vec2(64.0, 20.0), egui::Label::new(RichText::new(tr(label)).size(11.5).color(dim)));
        add(ui);
    });
}

/// The popover's theme strip (the six most used caption themes) and More…: a click
/// picks the theme the captioned track gets (a second click on it: the track's own).
fn theme_strip(app: &mut EffectcraftApp, ui: &mut egui::Ui, st: &mut State) {
    let (rect, _) = ui.allocate_exact_size(vec2(WIDTH - 74.0, 64.0), egui::Sense::hover());
    let opts = crate::panels::looks::StripOpts { current: st.theme.as_deref(), most_used: 6, prefix: "captions.popover.theme" };
    let mut picked: Option<String> = None;
    crate::panels::looks::strip_with(app, ui, rect, crate::panels::looks::CAPTION_THEME, None, &opts, &mut |row| picked = Some(row.id.clone()));
    let r = ui.selectable_label(false, tr("More…"));
    app.auto.add("captions.popover.theme.more", r.rect, "More…");
    if r.clicked() {
        crate::panels::looks::open_more(ui.ctx(), more_themes_id(), true);
    }
    if let Some(row) = crate::panels::looks::more_popup(app, ui, more_themes_id(), r.rect, crate::panels::looks::CAPTION_THEME, st.theme.as_deref()) {
        picked = Some(row.id);
    }
    if let Some(id) = picked {
        st.theme = if st.theme.as_deref() == Some(id.as_str()) { None } else { Some(id) };
    }
}

/// What the Generate button did this frame.
#[derive(PartialEq)]
enum Act {
    None,
    Generate,
    MorePanel,
    /// Translate to English on this caption track.
    Translate(u64),
    /// Time the pasted script to the speech.
    Script,
}

fn body(app: &mut EffectcraftApp, ui: &mut egui::Ui, st: &mut State) -> Act {
    let t = app.tokens;
    let mut act = Act::None;
    ui.set_width(WIDTH);
    ui.label(RichText::new(tr("Auto Captions")).strong().size(14.0));
    // Said before the choices, not after them.
    if crate::panels::addons::unavailable(ui.ctx(), whisper_component(&st.model)) {
        let line =
            "Auto Captions can't run on this PC (the reason is at the bottom). You can still type captions or import a caption file in the Captions panel.";
        let r = ui.add(egui::Label::new(RichText::new(tr(line)).color(t.warning).size(11.5)).wrap());
        app.auto.add("captions.popover.unavailable", r.rect, line);
    }
    ui.add_space(4.0);
    // ---- the theme: the six most used caption themes (the Style tab's gallery
    // strip) and More…; a second click on the chosen one goes back to the track's own.
    row(t.text_dim, ui, "Theme", |ui| {
        // (One under the other: a wrapped row settles a frame late, and the popover moved.)
        ui.vertical(|ui| theme_strip(app, ui, st));
    });
    // ---- length
    row(t.text_dim, ui, "Length", |ui| {
        for (i, (id, label)) in LENGTHS.iter().enumerate() {
            if chip(app, ui, &format!("length.{id}"), label, st.length == i) {
                st.length = i;
            }
        }
    });
    // ---- language
    row(t.text_dim, ui, "Language", |ui| {
        if chip(app, ui, "language.auto", "Detect", st.language == "auto") {
            st.language = "auto".into();
        }
        if st.language != "auto" {
            let name = language_label(&st.language);
            chip(app, ui, &format!("language.{}", st.language), &name, true);
        }
        let r = ui.add(egui::TextEdit::singleline(&mut st.search).desired_width(120.0).hint_text(tr("Find a language…")));
        app.auto.add("captions.popover.language.search", r.rect, "Find a language");
    });
    let q = st.search.trim().to_lowercase();
    let shown: Vec<(&str, &str)> = if q.is_empty() {
        WHISPER_LANGUAGES.iter().filter(|(c, _)| COMMON.contains(c) && *c != st.language).copied().collect()
    } else {
        WHISPER_LANGUAGES.iter().filter(|(c, n)| (n.to_lowercase().contains(&q) || *c == q) && *c != st.language).take(16).copied().collect()
    };
    if !shown.is_empty() || !q.is_empty() {
        ui.horizontal_wrapped(|ui| {
            ui.add_space(70.0);
            for (code, name) in &shown {
                if chip(app, ui, &format!("language.{code}"), name, false) {
                    st.language = (*code).to_string();
                    st.search.clear();
                }
            }
            if shown.is_empty() {
                ui.label(RichText::new(tr("No language matches")).color(t.text_faint).size(11.0));
            }
        });
    }
    // ---- what
    row(t.text_dim, ui, "Caption", |ui| {
        if !st.layers.is_empty() && chip(app, ui, "what.given", given_label(st.of), !st.all) {
            st.all = false;
        }
        let whole = if st.layers.is_empty() {
            "Every clip with sound"
        } else if st.sequence {
            "Whole sequence"
        } else {
            "Whole composition"
        };
        if chip(app, ui, "what.all", whole, st.all) {
            st.all = true;
        }
    });
    // ---- I have the script
    ui.add_space(2.0);
    script_section(app, ui, st, &mut act);
    // ---- advanced
    ui.add_space(2.0);
    let arrow = if st.advanced { "▾" } else { "▸" };
    let adv = ui.add(egui::Button::new(RichText::new(format!("{arrow} {}", tr("Advanced"))).size(11.5).color(t.text_dim)).frame(false));
    app.auto.add("captions.popover.advanced", adv.rect, "Advanced");
    if adv.clicked() {
        st.advanced = !st.advanced;
    }
    if st.advanced {
        advanced(app, ui, st, &mut act);
    }
    ui.add_space(6.0);
    // ---- generate
    // A precomp's sound can't be captioned from here: say why.
    let project = &app.session.project;
    let precomp =
        project.comp(effectcraft_engine::project::ItemId(st.comp)).and_then(|c| super::precomp_reason(project, c, if st.all { &[] } else { &st.layers }));
    // The download this model needs (and the AI libraries first), offered right here.
    let addon_ready = crate::panels::addons::feature(app, ui, whisper_component(&st.model), "captions.popover");
    if let Some(problem) = st.problem.as_ref().filter(|_| addon_ready) {
        let m = ui.label(RichText::new(tr_args("Speech recognition can't start: {}", &[problem])).color(t.warning).size(11.5));
        app.auto.add("captions.popover.problem", m.rect, "Speech recognition can't start");
    } else if let Some(reason) = precomp {
        let m = ui.label(RichText::new(tr(reason)).color(t.warning).size(11.5));
        app.auto.add("captions.popover.precomp", m.rect, reason);
    } else if addon_ready {
        ui.horizontal(|ui| {
            let go = ui.add(egui::Button::new(RichText::new(tr("Generate")).strong()).fill(t.accent).min_size(vec2(110.0, 28.0)));
            app.auto.add("captions.popover.generate", go.rect, "Generate");
            if go.clicked() {
                act = Act::Generate;
            }
            ui.label(RichText::new(tr("Escape closes")).size(10.5).color(t.text_faint));
        });
    }
    if let Some(e) = st.error.clone() {
        ui.label(RichText::new(&e).color(t.danger).size(11.5));
        crate::panels::addons::for_message(app, ui, &e, "captions.popover.error");
    }
    act
}

/// The AI add-on a Whisper model choice needs (`""`: the default model; `""` back for a
/// model no add-on has).
fn whisper_component(model: &str) -> &'static str {
    match model {
        "" | "large-v3-turbo" => "captions",
        "small" => "captions-small",
        _ => "",
    }
}

/// Why speech recognition can't start and which models are there, asked again (an add-on
/// arrived while the popover was open).
fn recheck(st: &mut State) {
    let rec = speech::recognizer();
    st.problem = match &rec {
        Some(r) => r.check().err(),
        None => Some("Hollistic's AI tools aren't running here".to_string()),
    };
    st.models = rec.map(|r| r.models()).unwrap_or_default();
}

/// "I have the script": the words, one caption per line (pasted or from a `.txt`),
/// Isolate the voice first (off by default) and Time to the speech.
fn script_section(app: &mut EffectcraftApp, ui: &mut egui::Ui, st: &mut State, act: &mut Act) {
    let t = app.tokens;
    let arrow = if st.script.open { "▾" } else { "▸" };
    let r = ui.add(egui::Button::new(RichText::new(format!("{arrow} {}", tr("I have the script"))).size(11.5).color(t.text_dim)).frame(false));
    app.auto.add("captions.popover.script", r.rect, "I have the script");
    if r.clicked() {
        st.script.open = !st.script.open;
    }
    if !st.script.open {
        return;
    }
    let r = ui.add(
        egui::TextEdit::multiline(&mut st.script.text)
            .desired_rows(5)
            .desired_width(WIDTH - 10.0)
            .hint_text(tr("Paste the words that are spoken: one caption per line")),
    );
    app.auto.add("captions.popover.script.text", r.rect, "Script");
    ui.horizontal_wrapped(|ui| {
        let b = ui.button(tr("Open .txt…"));
        app.auto.add("captions.popover.script.open", b.rect, "Open .txt…");
        if b.clicked()
            && let Some(path) = app.hooks.pick_files.as_ref().and_then(|f| f(&["txt"]).into_iter().next())
        {
            match read_script(&path) {
                Ok(text) => st.script.text = text,
                Err(e) => st.error = Some(e),
            }
        }
        check(app, ui, "script.isolate", "Isolate the voice first (speech over music; slower)", &mut st.script.isolate);
    });
    let lines = effectcraft_engine::captions::script::lines(&st.script.text).len();
    ui.horizontal(|ui| {
        let go = ui.add_enabled(lines > 0 && st.problem.is_none(), egui::Button::new(RichText::new(tr("Time to the speech")).strong()));
        app.auto.add("captions.popover.script.go", go.rect, "Time to the speech");
        if go.clicked() {
            *act = Act::Script;
        }
        let note = if lines == 0 { tr("No lines yet").to_string() } else { tr_args("{} captions", &[&lines]) };
        ui.label(RichText::new(note).size(10.5).color(t.text_faint));
    });
    // The clip has a transcript there already: replace it only when asked.
    if st.script.confirm.is_some() {
        ui.label(
            RichText::new(tr(
                "The clip already has a transcript there: the script's words replace it (and every caption track reading it). Undo brings it back.",
            ))
            .color(t.warning)
            .size(11.0),
        );
        let b = ui.button(tr("Replace and time the script"));
        app.auto.add("captions.popover.script.replace", b.rect, "Replace and time the script");
        if b.clicked() && lines > 0 {
            st.script.replace = true;
            *act = Act::Script;
        }
    }
}

fn advanced(app: &mut EffectcraftApp, ui: &mut egui::Ui, st: &mut State, act: &mut Act) {
    let t = app.tokens;
    ui.separator();
    // ---- the active word's look (moved here from the top: the theme strip took
    // its place)
    row(t.text_dim, ui, "Look", |ui| {
        for (id, label) in LOOKS {
            let on = st.highlight.as_deref() == Some(id);
            if chip(app, ui, &format!("look.{id}"), label, on) {
                // A second click on the chosen look goes back to the track's own.
                st.highlight = if on { None } else { Some(id.to_string()) };
            }
        }
        if chip(app, ui, "look.more", "More…", false) {
            *act = Act::MorePanel;
        }
    });
    // The model, with its download size.
    row(t.text_dim, ui, "Model", |ui| {
        ui.vertical(|ui| {
            for (m, mb) in MODELS {
                let have = st.models.iter().any(|(n, d, _)| n == m && *d);
                let note = if have { tr("downloaded").to_string() } else { tr_args("a {} GB download", &[&format!("{:.1}", f64::from(*mb) / 1000.0)]) };
                let best = if *m == speech::DEFAULT_MODEL { tr("most accurate for its speed, ").to_string() } else { String::new() };
                let on = st.model == *m || (st.model.is_empty() && *m == speech::DEFAULT_MODEL);
                let r = ui.selectable_label(on, format!("{m} ({best}{note})"));
                app.auto.add(&format!("captions.popover.model.{m}"), r.rect, m);
                if r.clicked() {
                    st.model = if *m == speech::DEFAULT_MODEL { String::new() } else { (*m).to_string() };
                }
            }
        });
    });
    // Fast (greedy) or Accurate (beam search).
    row(t.text_dim, ui, "Recognition", |ui| {
        quality_chips(app, ui, "captions.popover.quality", &mut st.quality);
    });
    ui.horizontal_wrapped(|ui| {
        ui.add_space(70.0);
        // The add-on's state when there is a download manager (the worker's word otherwise).
        let have = crate::panels::addons::installed(ui.ctx(), "word-timing").or_else(|| speech::recognizer().and_then(|r| r.aligner_downloaded()));
        check(app, ui, "align", align_label(have), &mut st.align);
    });
    if st.align {
        ui.horizontal(|ui| {
            ui.add_space(70.0);
            crate::panels::addons::feature(app, ui, "word-timing", "captions.popover");
        });
    }
    ui.horizontal_wrapped(|ui| {
        ui.add_space(70.0);
        check(app, ui, "verbatim", "Keep fillers (um, uh) and repeats", &mut st.verbatim);
    });
    ui.horizontal_wrapped(|ui| {
        ui.add_space(70.0);
        check(app, ui, "quotes", "Quoted speech: show it whole, in its own look (new caption tracks)", &mut st.quotes);
    });
    ui.horizontal_wrapped(|ui| {
        ui.add_space(70.0);
        check(app, ui, "newTrack", "New caption track", &mut st.new_track);
    });
    row(t.text_dim, ui, "Again", |ui| {
        for (i, (id, label)) in AGAIN.iter().enumerate() {
            if chip(app, ui, &format!("again.{id}"), label, st.again == i) {
                st.again = i;
            }
        }
        ui.label(RichText::new(tr("Recognise the speech again")).size(10.5).color(t.text_faint));
    });
    row(t.text_dim, ui, "Names", |ui| {
        let r = ui.add(
            egui::TextEdit::multiline(&mut st.vocab_text)
                .desired_rows(3)
                .desired_width(WIDTH - 90.0)
                .hint_text(tr("Names and terms, one per line or separated by commas")),
        );
        app.auto.add("captions.popover.vocabulary", r.rect, "Names and terms");
    });
    // A second track with the English words of the captioned speech, disabled with
    // the reason when there's nothing to translate.
    ui.horizontal_wrapped(|ui| {
        ui.add_space(70.0);
        let b = ui.add_enabled(st.translate.is_ok(), egui::Button::new(tr("Translate to English…"))).on_hover_text(tr(super::TRANSLATE_HINT));
        app.auto.add("captions.popover.translate", b.rect, "Translate to English…");
        crate::panels::dub_ui::button(ui, app, "captions.popover.dub"); // Dub to English
        crate::panels::addons::mini(app, ui, "translate", "captions.popover");
        match st.translate {
            Ok(track) if b.clicked() => *act = Act::Translate(track),
            Ok(_) => {}
            Err(why) => {
                ui.label(RichText::new(tr(why)).size(10.5).color(t.text_faint));
            }
        }
    });
}

/// Every frame (from the Captions panel's hook): opens a requested popover, draws the open one
/// and closes it on Escape, a click outside it, or when the composition it was opened for is gone.
pub fn frame(app: &mut EffectcraftApp, ctx: &egui::Context) {
    if let Some(p) = ctx.data_mut(|d| d.remove_temp::<Pending>(pending_id())) {
        match build(app, p) {
            Some(mut st) => {
                // Opened for the script: its section unfolded.
                st.script.open = ctx.data_mut(|d| d.remove_temp::<bool>(script_request_id())).unwrap_or(false);
                // Whisper and the aligner start loading while the choices
                // are made (in the background, behind every other AI job).
                if st.problem.is_none() {
                    let _ = app.session.execute("captions.prewarm", json!({"model": st.model}));
                }
                ctx.data_mut(|d| {
                    d.insert_temp(state_id(), st);
                })
            }
            None => app.ui.status = "open a composition or sequence to caption it".into(),
        }
    }
    let Some(mut st) = ctx.data(|d| d.get_temp::<State>(state_id())) else { return };
    // An add-on installed or removed while it is open: ask again (no reopening needed).
    let generation = crate::panels::addons::generation(ctx);
    let seen = ctx.data_mut(|d| d.get_temp::<u64>(state_id().with("generation")));
    ctx.data_mut(|d| d.insert_temp(state_id().with("generation"), generation));
    if seen.is_some_and(|g| g != generation) {
        recheck(&mut st);
    }
    // Its themes' More… popup goes with it.
    let close = |ctx: &egui::Context| {
        ctx.data_mut(|d| d.remove::<State>(state_id()));
        crate::panels::looks::open_more(ctx, more_themes_id(), false);
    };
    if app.session.project.comp(effectcraft_engine::project::ItemId(st.comp)).is_none() {
        close(ctx);
        return;
    }
    let mut area = egui::Area::new(egui::Id::unique("captions-popover-area")).order(egui::Order::Foreground).constrain(true);
    area = match st.anchor {
        Some(a) => area.fixed_pos(a.left_bottom() + vec2(0.0, 4.0)),
        None => area.pivot(Align2::CENTER_CENTER).fixed_pos(ctx.content_rect().center()),
    };
    // A click in the themes' More… popup (its own area, open when the frame began)
    // isn't outside.
    let more_open = ctx.data(|d| d.get_temp::<bool>(more_themes_id().with("open"))).unwrap_or(false);
    let mut act = Act::None;
    let shown = area.show(ctx, |ui| {
        let f = egui::Frame::popup(ui.style()).show(ui, |ui| {
            act = body(app, ui, &mut st);
        });
        app.auto.add("captions.popover", f.response.rect, "Auto Captions");
    });
    let rect = shown.response.rect;
    let escape = ctx.input_mut(|i| i.consume_key(Modifiers::NONE, Key::Escape));
    let outside = st.age > 0
        && !more_open
        && ctx.input(|i| i.pointer.any_pressed())
        && ctx.input(|i| i.pointer.interact_pos()).is_some_and(|p| !rect.contains(p) && !st.anchor.is_some_and(|a| a.contains(p)));
    st.age = st.age.saturating_add(1);
    if escape || outside {
        close(ctx);
        return;
    }
    match act {
        Act::None => {}
        Act::MorePanel => {
            close(ctx);
            app.show_panel(crate::dock::PanelKind::Captions);
            return;
        }
        Act::Translate(track) => {
            close(ctx);
            super::translate(app, ctx, st.comp, track);
            return;
        }
        Act::Script => match run_script(app, ctx, &st) {
            Ok(()) => {
                close(ctx);
                return;
            }
            Err(e) => script_failed(&mut st, e),
        },
        Act::Generate => match generate(app, ctx, &st) {
            Ok(()) => {
                close(ctx);
                return;
            }
            Err(e) => st.error = Some(e),
        },
    }
    ctx.data_mut(|d| d.insert_temp(state_id(), st));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_timing_is_not_ticked_by_default_when_it_would_download() {
        assert!(default_align(true, Some(true)) && default_align(true, None));
        assert!(!default_align(true, Some(false)) && !default_align(false, Some(true)));
        assert!(align_label(Some(true)).contains("is downloaded") && align_label(Some(false)).contains("1.3 GB download"));
    }

    #[test]
    fn names_and_terms_split_on_lines_and_commas() {
        assert_eq!(parse_words("Kaito, Mirei\n  Ankh-Morpork \n\nKaito,"), ["Kaito", "Mirei", "Ankh-Morpork"]);
        assert!(parse_words(" \n, ").is_empty());
    }

    /// The popover opens with the last language, model, look and Advanced state (item 8).
    #[test]
    fn it_opens_with_the_last_choices() {
        let mut s = effectcraft_engine::Session::default();
        s.execute("project.setup", json!({"name": "Master", "width": 1920, "height": 1080, "frameRate": 30, "duration": 30})).unwrap();
        s.prefs.captions = CaptionPrefs {
            language: "ja".into(),
            model: "small".into(),
            highlight: "karaoke".into(),
            advanced_open: true,
            verbatim: true,
            ..Default::default()
        };
        let mut app = EffectcraftApp::new(s);
        // Other tests register a recognizer for the whole process while this one runs: Exact word
        // timing follows the one there before or after the popover was built.
        let align = || default_align(true, speech::recognizer().and_then(|r| r.aligner_downloaded()));
        let before = align();
        let st = build(&app, Pending::default()).expect("a popover");
        let after = align();
        assert_eq!((st.language.as_str(), st.model.as_str(), st.highlight.as_deref()), ("ja", "small", Some("karaoke")));
        // Quoted speech is off unless chosen.
        assert!(st.advanced && st.verbatim && !st.quotes);
        assert!(st.align == before || st.align == after, "Exact word timing follows the aligner");
        assert!(st.all, "nothing given: every clip with sound");
        assert_eq!(st.length, 0, "the Length follows the comp, not the preferences");
        // Values this version doesn't know fall back to the defaults.
        app.session.prefs.captions = CaptionPrefs { language: "xx".into(), model: "huge".into(), highlight: "sparkle".into(), ..Default::default() };
        let st = build(&app, Pending::default()).expect("a popover");
        assert_eq!((st.language.as_str(), st.model.as_str(), st.highlight.as_deref()), ("auto", "", None));
    }

    /// The given layers are what the popover captions; with none it is every clip with sound.
    #[test]
    fn it_captions_the_layers_it_was_given() {
        let mut s = effectcraft_engine::Session::default();
        s.execute("project.setup", json!({"name": "Master", "width": 1920, "height": 1080, "frameRate": 30, "duration": 30})).unwrap();
        let app = EffectcraftApp::new(s);
        let target = Target { layers: vec![5, 6], of: Of::Track, ..Default::default() };
        let st = build(&app, Pending { anchor: None, target }).expect("a popover");
        assert!(!st.all && st.layers == [5, 6] && st.of == Of::Track && st.sequence);
        assert_eq!(generate_params(&st)["layers"], json!([5, 6]));
    }

    #[test]
    fn the_chosen_look_and_language_reach_generate() {
        let st = State {
            anchor: None,
            comp: 3,
            layers: vec![7, 8],
            of: Of::Selection,
            all: false,
            sequence: true,
            length: 1,
            language: "ja".into(),
            search: String::new(),
            highlight: Some("karaoke".into()),
            theme: Some("neon".into()),
            model: "small".into(),
            quality: "fast".into(),
            align: false,
            verbatim: true,
            quotes: false,
            new_track: true,
            again: 1,
            advanced: true,
            vocab_text: String::new(),
            vocab_orig: vec![],
            problem: None,
            models: vec![],
            translate: Err(super::super::NOTHING_TO_TRANSLATE),
            error: None,
            age: 0,
            script: Script::default(),
        };
        let p = generate_params(&st);
        assert_eq!(p["mode"], "short");
        assert_eq!(p["language"], "ja");
        assert_eq!(p["model"], "small");
        assert_eq!(p["highlight"], "karaoke");
        assert_eq!(p["theme"], "neon", "the theme chosen in the strip");
        assert_eq!(p["again"], "true");
        assert_eq!(
            (p["align"].clone(), p["verbatim"].clone(), p["newTrack"].clone(), p["quotes"].clone()),
            (json!(false), json!(true), json!(true), json!(false))
        );
        assert_eq!(p["layers"], json!([7, 8]));
        assert!(p.get("scope").is_none());
        assert_eq!(p["wait"], false);
        let whole = generate_params(&State { all: true, model: String::new(), highlight: None, ..st });
        assert_eq!(whole["scope"], "all");
        assert!(whole.get("layers").is_none() && whole.get("model").is_none() && whole.get("highlight").is_none());
    }

    /// The quality chosen reaches `captions.generate` and is remembered;
    /// automatic sends none; an unknown remembered value opens as automatic.
    #[test]
    fn the_recognition_quality_reaches_generate_and_is_remembered() {
        let mut s = effectcraft_engine::Session::default();
        s.execute("project.setup", json!({"name": "Master", "width": 1920, "height": 1080, "frameRate": 30, "duration": 30})).unwrap();
        s.prefs.captions = CaptionPrefs { quality: "accurate".into(), ..Default::default() };
        let mut app = EffectcraftApp::new(s);
        let st = build(&app, Pending::default()).expect("a popover");
        assert_eq!(st.quality, "accurate");
        assert_eq!(generate_params(&st)["quality"], "accurate");
        assert_eq!(remembered(&st).quality, "accurate");
        let auto = State { quality: String::new(), ..st };
        assert!(generate_params(&auto).get("quality").is_none());
        app.session.prefs.captions = CaptionPrefs { quality: "slow".into(), ..Default::default() };
        assert_eq!(build(&app, Pending::default()).expect("a popover").quality, "");
    }

    /// The script section sends the pasted text, Isolate the voice (off unless
    /// ticked) and the clip it was opened for; "Whole composition" leaves the clip to the command.
    #[test]
    fn the_script_section_reaches_captions_script() {
        let mut s = effectcraft_engine::Session::default();
        s.execute("project.setup", json!({"name": "Master", "width": 1920, "height": 1080, "frameRate": 30, "duration": 30})).unwrap();
        let app = EffectcraftApp::new(s);
        let target = Target { layers: vec![5], of: Of::Clip, ..Default::default() };
        let mut st = build(&app, Pending { anchor: None, target }).expect("a popover");
        assert_eq!(st.script, Script::default(), "folded, empty, no isolation");
        st.script.text = "One line\nTwo line".into();
        let p = script_params(&st, Some(5));
        assert_eq!(
            (p["text"].as_str(), p["isolate"].as_bool(), p["clip"].as_u64(), p["wait"].as_bool()),
            (Some("One line\nTwo line"), Some(false), Some(5), Some(false))
        );
        st.script.isolate = true;
        st.all = true;
        let p = script_params(&st, Some(5));
        assert_eq!((p["isolate"].as_bool(), p.get("clip")), (Some(true), None));
        // A clip with a transcript there: confirmed first, then sent with `replace`.
        assert_eq!(p.get("replace"), None);
        script_failed(&mut st, format!("captions.script: {} (9 words there)", effectcraft_engine::captions::script::REPLACES));
        assert!(st.script.confirm.is_some() && st.error.is_none(), "asks, no error");
        st.script.replace = true; // Replace and time the script
        assert_eq!(script_params(&st, Some(5))["replace"], true);
        script_failed(&mut st, "the aligner failed".into());
        assert!(st.error.is_some() && !st.script.replace, "any other refusal is an error");
    }

    /// "I have the script" opened for several clips sends no `clip` (the command
    /// then refuses: it used to time the whole script to the first clip); a clip and its linked
    /// sound (same footage, track and span) are one clip.
    #[test]
    fn the_script_names_a_clip_only_when_the_target_is_one_clip() {
        use effectcraft_engine::color::Label;
        use effectcraft_engine::project::{Comp, Footage, ItemKind, LayerSource, Project, build};
        use effectcraft_engine::time::{FrameRate, Tick};
        let mut p = Project::default();
        let talk = || ItemKind::Footage(Footage { has_video: true, has_audio: true, duration: Tick::from_seconds_f64(20.0), ..Default::default() });
        let a = p.add_item("a.mov", Label::None, None, talk());
        let b = p.add_item("b.mov", Label::None, None, talk());
        let mut comp = Comp::new(64, 36, FrameRate::new(30, 1), Tick::from_seconds_f64(30.0));
        let la = build::layer(&mut p, &comp, "a.mov", LayerSource::Footage { item: a }, (0, 0), None);
        let mut linked = la.clone();
        linked.id = effectcraft_engine::project::LayerId(la.id.0 + 100);
        let lb = build::layer(&mut p, &comp, "b.mov", LayerSource::Footage { item: b }, (0, 0), None);
        let ids = (la.id.0, linked.id.0, lb.id.0);
        comp.layers = vec![la, linked, lb].into();
        let cid = p.add_item("Comp", Label::None, None, ItemKind::Comp(comp.into()));
        let mut s = effectcraft_engine::Session::default();
        s.execute("project.setup", json!({"name": "Master", "width": 1920, "height": 1080, "frameRate": 30, "duration": 30})).unwrap();
        let base = build(&EffectcraftApp::new(s), Pending::default()).expect("a popover");
        let st = |layers: Vec<u64>| State { comp: cid.0, layers, ..base.clone() };
        assert_eq!(script_clip(&p, &st(vec![ids.0, ids.1])), Some(ids.0), "a clip and its linked sound are one");
        assert_eq!(script_clip(&p, &st(vec![ids.2])), Some(ids.2));
        assert_eq!(script_clip(&p, &st(vec![ids.0, ids.2])), None, "two clips: none, the command refuses");
        assert_eq!(script_clip(&p, &st(vec![])), None);
        let several = st(vec![ids.0, ids.2]);
        assert!(script_params(&several, script_clip(&p, &several)).get("clip").is_none());
    }
}

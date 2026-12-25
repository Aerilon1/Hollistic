//! The Captions panel's Style tab: a banner saying what the edits apply to
//! ([`StyleTarget`]: the selected words, the selected captions, or the whole track), the theme
//! gallery (the Look browser's strip of caption themes with their thumbnails, and More…), the
//! quoted-speech rule, Save as Theme… / Update from Library / Reset, and the theme editor in
//! collapsible sections (Text, Fill, Stroke, Shadow & Glow, Background, Active word, Past / future
//! words, Animation, Layout & Position). Every edit is a command: `captions.editTheme` (or, while
//! the quote look is being edited, `captions.setTheme` on the rule's theme), drags with a merge key
//! `captions.theme.<field>`; placement is `captions.setPlacement`. Automation ids:
//! `captions.style.<section>.<field>` (`captions.style.<section>` the section's header), the banner
//! `captions.style.target`, the gallery's tiles `looks.tile.<theme id>`.

use egui::RichText;
use serde_json::{Map, Value, json};

use super::{StyleTarget, font_picker};
use crate::EffectcraftApp;
use crate::i18n::{tr, tr_args};
use crate::panels::captions_panel::run;
use crate::panels::looks::{self, CAPTION_THEME, StripOpts};

/// The sections, in order: (id, title).
pub(crate) const SECTIONS: [(&str, &str); 10] = [
    ("text", "Text"),
    ("fill", "Fill"),
    ("stroke", "Stroke"),
    ("shadow", "Shadow & Glow"),
    ("background", "Background"),
    ("active", "Active word"),
    ("words", "Past / future words"),
    ("emphasis", "Emphasis"),
    ("animation", "Animation"),
    ("layout", "Layout & Position"),
];

pub(crate) const CASES: [(&str, &str); 4] = [("asSpoken", "As spoken"), ("upper", "Upper case"), ("lower", "Lower case"), ("sentence", "Sentence case")];
pub(crate) const ALIGNS: [(&str, &str); 3] = [("left", "Left"), ("centre", "Centre"), ("right", "Right")];
pub(crate) const FILLS: [(&str, &str); 2] = [("solid", "Solid"), ("gradient", "Gradient")];
pub(crate) const SPANS: [(&str, &str); 3] = [("page", "Whole caption"), ("line", "Each line"), ("word", "Each word")];
pub(crate) const BOXES: [(&str, &str); 4] = [("none", "None"), ("lines", "Per line"), ("block", "Box"), ("word", "Word pill")];
pub(crate) const ACTIVE: [(&str, &str); 9] = [
    ("none", "None"),
    ("colour", "Colour"),
    ("karaoke", "Karaoke fill"),
    ("supersize", "Supersize"),
    ("glow", "Glow"),
    ("bounce", "Bounce"),
    ("shake", "Shake"),
    ("box", "Box"),
    ("underline", "Underline"),
];
pub(crate) const MOTIONS: [(&str, &str); 3] = [("none", "No motion"), ("bounce", "Bounce"), ("shake", "Shake")];
pub(crate) const PAST: [(&str, &str); 5] = [("keep", "Keep"), ("dim", "Dim"), ("shrink", "Shrink"), ("fade", "Fade out"), ("colour", "Colour")];
pub(crate) const FUTURE: [(&str, &str); 2] = [("hidden", "Hidden"), ("dimmed", "Dimmed")];
pub(crate) const PAGES: [(&str, &str); 16] = [
    ("cut", "Cut"),
    ("fade", "Fade"),
    ("pop", "Pop"),
    ("scaleIn", "Scale in"),
    ("slideUp", "Slide up"),
    ("slideDown", "Slide down"),
    ("slideLeft", "Slide left"),
    ("slideRight", "Slide right"),
    ("blurIn", "Blur in"),
    ("dropIn", "Drop in"),
    ("bounce", "Bounce"),
    ("wipe", "Wipe"),
    ("trackingIn", "Tracking in"),
    ("typewriter", "Typewriter"),
    ("build", "Build"),
    ("wordsOut", "Words out"),
];
pub(crate) const EASES: [(&str, &str); 5] = [("linear", "Linear"), ("out", "Ease out"), ("inOut", "Ease in and out"), ("back", "Back"), ("in", "Ease in")];
pub(crate) const WORDS_IN: [(&str, &str); 10] = [
    ("none", "None"),
    ("fade", "Fade"),
    ("pop", "Pop"),
    ("rise", "Rise"),
    ("drop", "Drop"),
    ("slide", "Slide"),
    ("blur", "Blur"),
    ("scaleBounce", "Scale bounce"),
    ("colourFlip", "Colour flip"),
    ("typewriter", "Typewriter"),
];
pub(crate) const CHARS: [(&str, &str); 4] = [("none", "None"), ("typewriter", "Typewriter"), ("scrambleIn", "Scramble in"), ("drop", "Drop")];
pub(crate) const IDLE: [(&str, &str); 4] = [("off", "Off"), ("float", "Float"), ("wiggle", "Wiggle"), ("pulse", "Pulse")];
pub(crate) const TRANSITIONS: [(&str, &str); 7] = [
    ("cut", "Cut"),
    ("crossfade", "Crossfade"),
    ("pushUp", "Push up"),
    ("slide", "Slide"),
    ("scaleThrough", "Scale through"),
    ("blurThrough", "Blur through"),
    ("flow", "Flow"),
];
pub(crate) const ANCHORS: [(&str, &str); 4] = [("bottom", "Bottom"), ("lowerThird", "Lower third"), ("centre", "Centre"), ("top", "Top")];
pub(crate) const ZONES: [(&str, &str); 4] = [("none", "None"), ("tiktok", "TikTok"), ("reels", "Reels"), ("shorts", "Shorts")];
/// The font styles offered when the font's own aren't known.
const STYLES: [&str; 5] = ["Regular", "Medium", "SemiBold", "Bold", "Black"];

/// Every list of labels the tab translates through a variable (the translation test reads them).
#[cfg(test)]
#[allow(dead_code)]
pub(crate) const LABEL_LISTS: [&[(&str, &str)]; 23] = [
    &SECTIONS,
    &CASES,
    &ALIGNS,
    &FILLS,
    &SPANS,
    &BOXES,
    &ACTIVE,
    &MOTIONS,
    &PAST,
    &FUTURE,
    &PAGES,
    &EASES,
    &WORDS_IN,
    &CHARS,
    &IDLE,
    &TRANSITIONS,
    &ANCHORS,
    &ZONES,
    &super::settings::LENGTHS,
    &super::settings::FORMATS,
    &super::settings::NUMBERS,
    &super::settings::PROFANITY,
    &super::settings::PUNCTUATION,
];

/// What the editor's edits go to.
#[derive(Clone, Debug, PartialEq)]
enum Subject {
    /// The Style tab's target (`captions.editTheme`).
    Target(StyleTarget),
    /// The quoted-speech rule's theme, by key (`captions.setTheme`).
    Quote(String),
}

/// The tab's own state between frames.
#[derive(Clone, Debug, Default)]
struct State {
    /// The editor edits the quote look.
    quote: bool,
    /// Save as Theme…'s name field is open.
    saving: bool,
    name: String,
}

fn state_id() -> egui::Id {
    egui::Id::unique("captions-style")
}

fn more_id() -> egui::Id {
    egui::Id::unique("captions-style-more")
}

/// The value at `path` of `v`.
fn get<'a>(v: &'a Value, path: &[&str]) -> &'a Value {
    path.iter().fold(v, |v, k| &v[*k])
}

/// `{a: {b: v}}` for `path` `[a, b]`.
fn at(path: &[&str], v: Value) -> Value {
    path.iter().rev().fold(v, |v, k| {
        let mut m = Map::new();
        m.insert((*k).to_string(), v);
        Value::Object(m)
    })
}

fn rgba(v: &Value, d: [f32; 4]) -> [f32; 4] {
    match v.as_array() {
        Some(a) => {
            let c = |i: usize| a.get(i).and_then(Value::as_f64).map_or(d[i.min(3)], |x| x as f32);
            [c(0), c(1), c(2), c(3)]
        }
        None => d,
    }
}

/// The theme editor: reads `th` (a theme's JSON) and collects patches.
struct Ed<'a> {
    app: &'a mut EffectcraftApp,
    th: Value,
    /// The comp's height (sizes are fractions of it).
    h: f64,
    /// (patch, merge key).
    out: Vec<(Value, Option<String>)>,
    /// A drag ended this frame.
    stop: bool,
}

impl Ed<'_> {
    fn key(path: &[&str]) -> String {
        format!("captions.theme.{}", path.join("."))
    }

    fn label(&self, ui: &mut egui::Ui, text: &str) {
        let dim = self.app.tokens.text_dim;
        ui.label(RichText::new(text).size(11.0).color(dim));
    }

    /// A number at `path`, shown times `scale` (with `suffix`), dragged in `range` (shown units).
    #[allow(clippy::too_many_arguments)]
    fn num(&mut self, ui: &mut egui::Ui, id: &str, path: &[&str], default: f64, scale: f64, range: std::ops::RangeInclusive<f64>, speed: f64, suffix: &str) {
        let stored = get(&self.th, path).as_f64().unwrap_or(default);
        let mut v = stored * scale;
        let r = ui.add(crate::widgets::drag_value(egui::DragValue::new(&mut v).range(range).speed(speed).suffix(suffix).max_decimals(2)));
        self.app.auto.add(id, r.rect, id);
        if r.changed() {
            let x = v / scale;
            let x = if path.last().is_some_and(|k| matches!(*k, "frames")) { x.round() } else { x };
            self.out.push((at(path, json!(x)), Some(Self::key(path))));
        }
        // (a typed value ends its step too: the next one is a step of its own.)
        if r.drag_stopped() || r.lost_focus() {
            self.stop = true;
        }
    }

    fn colour(&mut self, ui: &mut egui::Ui, id: &str, path: &[&str], default: [f32; 4]) {
        let mut c = rgba(get(&self.th, path), default);
        let mut rgb = [c[0], c[1], c[2]];
        let r = crate::widgets::srgb_color_button(ui, &mut rgb);
        self.app.auto.add(id, r.rect, id);
        if r.changed() {
            c[..3].copy_from_slice(&rgb);
            self.out.push((at(path, json!(c)), Some(Self::key(path))));
        }
    }

    fn check(&mut self, ui: &mut egui::Ui, id: &str, label: &str, path: &[&str], default: bool) {
        let mut on = get(&self.th, path).as_bool().unwrap_or(default);
        let r = ui.checkbox(&mut on, label);
        self.app.auto.add(id, r.rect, label);
        if r.changed() {
            self.out.push((at(path, json!(on)), None));
        }
    }

    /// A list of `options` (id, label) for the string at `path`; the popup's rows are `<id>.<option>`.
    fn choice(&mut self, ui: &mut egui::Ui, id: &str, path: &[&str], default: &str, options: &[(&str, &str)]) {
        let cur = get(&self.th, path).as_str().unwrap_or(default).to_string();
        if let Some(x) = pick(self.app, ui, id, &cur, options) {
            self.out.push((at(path, json!(x)), None));
        }
    }
}

/// A list of `options` (id, label) showing `cur`; the option clicked. Automation: `id` (the
/// button) and `<id>.<option>`.
fn pick(app: &mut EffectcraftApp, ui: &mut egui::Ui, id: &str, cur: &str, options: &[(&str, &str)]) -> Option<String> {
    let shown = options.iter().find(|(k, _)| *k == cur).map_or(cur, |(_, l)| super::label(l));
    let mut out = None;
    let combo = craft_ui::ComboBox::from_id_salt(id).width(110.0).selected_text(shown).show_ui(ui, |ui| {
        for (k, l) in options {
            let r = ui.selectable_label(*k == cur, super::label(l));
            app.auto.add(&format!("{id}.{k}"), r.rect, l);
            if r.clicked() && *k != cur {
                out = Some((*k).to_string());
            }
        }
    });
    app.auto.add(id, combo.response.rect, id);
    out
}

/// The Style tab of `track` (a `captions.info` track) in comp `cid`, editing what `target` names.
pub fn show(app: &mut EffectcraftApp, ui: &mut egui::Ui, ctx: &egui::Context, cid: u64, track: &Value, target: StyleTarget) {
    let t = app.tokens;
    let tid = track["id"].as_u64().unwrap_or(0);
    let mut st: State = ctx.data(|d| d.get_temp(state_id())).unwrap_or_default();
    let rule = track["autoRules"].as_array().and_then(|r| r.iter().find(|x| x["kind"] == "quotedSpeech")).and_then(|x| x["theme"].as_str()).map(str::to_string);
    if rule.is_none() {
        st.quote = false;
    }
    let subject = match (&rule, st.quote) {
        (Some(k), true) => Subject::Quote(k.clone()),
        _ => Subject::Target(target.clone()),
    };
    let key = match &subject {
        Subject::Quote(k) => k.clone(),
        Subject::Target(tg) => super::target_theme(track, tg),
    };
    let theme = track["themes"].get(&key).cloned().unwrap_or(Value::Null);
    let lib_id = theme["libraryId"].as_str().map(str::to_string);
    let mut actions: Vec<(String, Value)> = vec![];
    let base = json!({"comp": cid, "track": tid});
    let with = |extra: Value| -> Value {
        let mut p = base.clone();
        if let (Some(o), Some(e)) = (p.as_object_mut(), extra.as_object()) {
            o.extend(e.clone());
        }
        p
    };
    // ---- the banner
    let banner = match &subject {
        Subject::Quote(_) => tr("Editing: the quote look").to_string(),
        Subject::Target(tg) => tg.banner(),
    };
    let mut name = theme["name"].as_str().filter(|n| !n.is_empty()).unwrap_or(&key).to_string();
    if theme["modified"].as_bool().unwrap_or(false) {
        name = format!("{name} ({})", tr("Modified"));
    }
    let r = ui
        .horizontal(|ui| {
            let r = ui.label(RichText::new(format!("{banner} · {name}")).color(t.text).size(11.5));
            // A stray caption selection narrows the edit silently: one click back to the whole track.
            if matches!(&subject, Subject::Target(StyleTarget::Captions(_))) {
                let b = ui.small_button(tr("Whole track")).on_hover_text(tr("Deselect the captions so the edits apply to the whole track"));
                app.auto.add("captions.style.wholeTrack", b.rect, "Whole track");
                if b.clicked() {
                    actions.push(("edit.deselectAll".into(), json!({})));
                }
            }
            r
        })
        .inner;
    app.auto.add("captions.style.target", r.rect, &banner);
    // (Everything below the banner scrolls: the panel is often docked short.)
    let h = app.session.project.comp(effectcraft_engine::project::ItemId(cid)).map_or(1080.0, |c| f64::from(c.height.max(1)));
    let mut placement: Vec<Value> = vec![];
    let mut auto_set: Option<bool> = None;
    let (mut out, mut stop) = (vec![], false);
    egui::ScrollArea::vertical().id_salt("captions-style-scroll").auto_shrink([false, true]).show(ui, |ui| {
        // ---- the gallery (Hollistic: drawn colour samples); a click applies the theme to the target
        if let Subject::Target(tg) = &subject {
            let (rect, _) = ui.allocate_exact_size(egui::vec2(ui.available_width().max(160.0), 92.0), egui::Sense::hover());
            let mut picked: Option<String> = None;
            let opts = StripOpts { current: lib_id.as_deref(), ..StripOpts::default() };
            looks::strip_with(app, ui, rect, CAPTION_THEME, None, &opts, &mut |row| picked = Some(row.id.clone()));
            let b = ui.small_button(tr("More…"));
            app.auto.add("captions.style.more", b.rect, "More…");
            if b.clicked() {
                looks::open_more(ctx, more_id(), true);
            }
            if let Some(row) = looks::more_popup(app, ui, more_id(), b.rect, CAPTION_THEME, lib_id.as_deref()) {
                picked = Some(row.id);
            }
            if let Some(id) = picked {
                actions.push(("captions.applyTheme".into(), with(json!({"theme": id, "target": tg.param()}))));
            }
        }
        // ---- the quoted-speech rule
        rule_row(app, ui, track, &rule, &mut st, &with, &mut actions);
        // And one rule per speaker.
        speaker_rows(app, ui, track, &with, &mut actions);
        // ---- library actions
        library_row(app, ui, &subject, &key, track["theme"].as_str().unwrap_or("track"), &theme, lib_id.as_deref(), &mut st, &with, &mut actions);
        ui.separator();
        // ---- the editor
        let mut ed = Ed { app: &mut *app, th: theme.clone(), h, out: vec![], stop: false };
        text_section(&mut ed, ui);
        fill_section(&mut ed, ui);
        stroke_section(&mut ed, ui);
        shadow_section(&mut ed, ui);
        background_section(&mut ed, ui);
        active_section(&mut ed, ui);
        words_section(&mut ed, ui);
        emphasis_section(&mut ed, ui, track["emphasisAuto"].as_bool().unwrap_or(false), &mut auto_set);
        animation_section(&mut ed, ui, track);
        layout_section(&mut ed, ui, track, &subject, &mut placement);
        (out, stop) = (ed.out, ed.stop);
    });
    for (patch, merge) in out {
        let (cmd, mut p) = match &subject {
            Subject::Target(tg) => ("captions.editTheme", with(json!({"target": tg.param(), "patch": patch}))),
            Subject::Quote(k) => {
                let mut p = with(json!({"theme": k}));
                if let (Some(o), Some(e)) = (p.as_object_mut(), patch.as_object()) {
                    o.extend(e.clone());
                }
                ("captions.setTheme", p)
            }
        };
        if let Some(m) = merge {
            p["merge"] = json!(m);
        }
        actions.push((cmd.into(), p));
    }
    if let Some(on) = auto_set {
        actions.push(("captions.emphasis".into(), with(json!({"auto": on}))));
    }
    for p in placement {
        actions.push(("captions.setPlacement".into(), with(p)));
    }
    ctx.data_mut(|d| d.insert_temp(state_id(), st));
    for (cmd, p) in actions {
        run(app, ctx, &cmd, p);
    }
    if stop {
        app.session.history.merge_key = None;
    }
}

/// The quoted-speech rule: on / off, and the theme quotes get (the track's themes, then the
/// library's: `captions.setRule` copies a library theme in); "Edit its look" points the editor
/// at that theme.
fn rule_row(
    app: &mut EffectcraftApp,
    ui: &mut egui::Ui,
    track: &Value,
    rule: &Option<String>,
    st: &mut State,
    with: &dyn Fn(Value) -> Value,
    actions: &mut Vec<(String, Value)>,
) {
    ui.horizontal_wrapped(|ui| {
        let mut on = rule.is_some();
        let r = ui.checkbox(&mut on, tr("Quoted speech")).on_hover_text(tr(
            "Find quoted speech (quotation marks, \"quote … unquote\", \"she said, …\") and show it whole in its own look. Right-click a caption to mark or unmark a quote by hand.",
        ));
        app.auto.add("captions.style.rule", r.rect, "Quoted speech");
        if r.changed() {
            let theme = if on { json!("quote-gradient") } else { Value::Null };
            actions.push(("captions.setRule".into(), with(json!({"kind": "quotedSpeech", "theme": theme}))));
        }
        let Some(cur) = rule else { return };
        let shown = track["themes"][cur.as_str()]["name"].as_str().filter(|n| !n.is_empty()).unwrap_or(cur).to_string();
        let combo = craft_ui::ComboBox::from_id_salt("captions-style-rule-theme").width(140.0).selected_text(shown).show_ui(ui, |ui| {
            let mut rows: Vec<(String, String)> =
                track["themes"].as_object().map(|o| o.iter().map(|(k, v)| (k.clone(), v["name"].as_str().filter(|n| !n.is_empty()).unwrap_or(k).to_string())).collect()).unwrap_or_default();
            let lib = app.session.execute("captions.themes", json!({})).unwrap_or(Value::Null);
            let held: Vec<String> = track["themes"].as_object().map(|o| o.values().filter_map(|v| v["libraryId"].as_str().map(str::to_string)).collect()).unwrap_or_default();
            // The library's themes the track has no copy of yet (yours after the built-in ones).
            let own = rows.len();
            let mut user_at: Option<usize> = None;
            for x in lib["library"].as_array().map_or(&[][..], Vec::as_slice) {
                let id = x["id"].as_str().unwrap_or("");
                if !id.is_empty() && !held.iter().any(|h| h == id) && !rows.iter().any(|(k, _)| k == id) {
                    if x["source"] == "user" && user_at.is_none() {
                        user_at = Some(rows.len());
                    }
                    rows.push((id.to_string(), x["name"].as_str().unwrap_or(id).to_string()));
                }
            }
            for (i, (k, name)) in rows.into_iter().enumerate() {
                if i == own && i > 0 {
                    ui.separator();
                }
                if user_at == Some(i) {
                    ui.label(RichText::new(tr("Your themes")).size(11.0).color(app.tokens.text_dim));
                }
                let r = ui.selectable_label(k == *cur, &name);
                app.auto.add(&format!("captions.style.rule.theme.{k}"), r.rect, &name);
                if r.clicked() && k != *cur {
                    actions.push(("captions.setRule".into(), with(json!({"kind": "quotedSpeech", "theme": k}))));
                }
            }
        });
        app.auto.add("captions.style.rule.theme", combo.response.rect, "Quote theme");
        let r = ui.selectable_label(st.quote, tr("Edit its look")).on_hover_text(tr("Edit the look quoted speech gets instead of the selection's"));
        app.auto.add("captions.style.rule.edit", r.rect, "Edit its look");
        if r.clicked() {
            st.quote = !st.quote;
        }
    });
}

/// One row per speaker of the track: their words get a theme of their own
/// (`captions.setRule {kind: "speaker"}`), or none.
fn speaker_rows(app: &mut EffectcraftApp, ui: &mut egui::Ui, track: &Value, with: &dyn Fn(Value) -> Value, actions: &mut Vec<(String, Value)>) {
    let Some(speakers) = track["speakers"].as_array().filter(|s| !s.is_empty()) else { return };
    let themes: Vec<(String, String)> = track["themes"]
        .as_object()
        .map(|o| o.iter().map(|(k, v)| (k.clone(), v["name"].as_str().filter(|n| !n.is_empty()).unwrap_or(k).to_string())).collect())
        .unwrap_or_default();
    let own = track["theme"].as_str().unwrap_or("track");
    // What switching a speaker's rule on picks: the quote look when the track has it, else any other theme.
    let first = themes
        .iter()
        .map(|t| t.0.as_str())
        .find(|k| *k == "quote-gradient")
        .or_else(|| themes.iter().map(|t| t.0.as_str()).find(|k| *k != own))
        .unwrap_or(own)
        .to_string();
    for sp in speakers {
        let Some(id) = sp["id"].as_u64() else { continue };
        let name = sp["name"].as_str().map_or_else(|| format!("Speaker {id}"), str::to_string);
        let cur = track["autoRules"]
            .as_array()
            .and_then(|r| r.iter().find(|x| x["kind"]["speaker"].as_u64() == Some(id)))
            .and_then(|x| x["theme"].as_str())
            .map(str::to_string);
        ui.horizontal_wrapped(|ui| {
            let mut on = cur.is_some();
            let r = ui.checkbox(&mut on, name.clone()).on_hover_text(tr("Give this speaker's words a look of their own"));
            app.auto.add(&format!("captions.style.speaker.{id}"), r.rect, &name);
            if r.changed() {
                let theme = if on { json!(first) } else { Value::Null };
                actions.push(("captions.setRule".into(), with(json!({"kind": "speaker", "speaker": id, "theme": theme}))));
            }
            let Some(cur) = cur else { return };
            let shown = themes.iter().find(|t| t.0 == cur).map_or(cur.clone(), |t| t.1.clone());
            let combo = craft_ui::ComboBox::from_id_salt(("captions-style-speaker-theme", id)).width(140.0).selected_text(shown).show_ui(ui, |ui| {
                for (k, n) in &themes {
                    let r = ui.selectable_label(*k == cur, n);
                    app.auto.add(&format!("captions.style.speaker.{id}.theme.{k}"), r.rect, n);
                    if r.clicked() && *k != cur {
                        actions.push(("captions.setRule".into(), with(json!({"kind": "speaker", "speaker": id, "theme": k}))));
                    }
                }
            });
            app.auto.add(&format!("captions.style.speaker.{id}.theme"), combo.response.rect, "Speaker theme");
        });
    }
}

/// Save as Theme…, Update from Library (a library theme edited since it was applied) and Reset (a
/// selection: back to the track's theme; the track: its theme's library version, else Classic);
/// for a selection with a theme of its own, Make this the track style. `own`: the track's theme.
#[allow(clippy::too_many_arguments)]
fn library_row(
    app: &mut EffectcraftApp,
    ui: &mut egui::Ui,
    subject: &Subject,
    key: &str,
    own: &str,
    theme: &Value,
    lib_id: Option<&str>,
    st: &mut State,
    with: &dyn Fn(Value) -> Value,
    actions: &mut Vec<(String, Value)>,
) {
    let modified = theme["modified"].as_bool().unwrap_or(false);
    ui.horizontal_wrapped(|ui| {
        let r = ui.button(tr("Save as Theme…")).on_hover_text(tr("Keep the edits as one of your themes"));
        app.auto.add("captions.style.save", r.rect, "Save as Theme…");
        if r.clicked() {
            st.saving = !st.saving;
            st.name = theme["name"].as_str().unwrap_or("").to_string();
        }
        if modified && lib_id.is_some() {
            let r = ui.button(tr("Update from library")).on_hover_text(tr("Discard the edits and copy the library theme again"));
            app.auto.add("captions.style.update", r.rect, "Update from Library");
            if r.clicked() {
                actions.push(("captions.updateTheme".into(), with(json!({"theme": key, "from": "library"}))));
            }
            // (the write-back: a user theme is overwritten, a built-in's edits become a new one.)
            let r = ui.button(tr("Save to library")).on_hover_text(tr("Keep the edits as one of your themes"));
            app.auto.add("captions.style.saveBack", r.rect, "Save to library");
            if r.clicked() {
                actions.push(("captions.updateTheme".into(), with(json!({"theme": key, "from": "track"}))));
                looks::invalidate(ui.ctx());
            }
        }
        let r = ui.button(tr("Reset")).on_hover_text(tr("The selection: back to the track's theme. The track: its theme as the library has it, else Classic"));
        app.auto.add("captions.style.reset", r.rect, "Reset");
        if r.clicked() {
            match subject {
                Subject::Target(StyleTarget::Track) | Subject::Quote(_) => match lib_id {
                    Some(_) => actions.push(("captions.updateTheme".into(), with(json!({"theme": key, "from": "library"})))),
                    None if matches!(subject, Subject::Quote(_)) => {}
                    None => actions.push(("captions.applyTheme".into(), with(json!({"theme": "classic", "target": "track"})))),
                },
                Subject::Target(tg) => actions.push(("captions.applyTheme".into(), with(json!({"theme": "track", "target": tg.param()})))),
            }
        }
        // "Make this the track style" (item 2): a selection's own theme
        // becomes the track's.
        if matches!(subject, Subject::Target(StyleTarget::Captions(_) | StyleTarget::Words(..))) && key != own {
            let r = ui.button(tr("Make this the track style")).on_hover_text(tr("Give the whole track the theme of the selection"));
            app.auto.add("captions.style.makeTrack", r.rect, "Make this the track style");
            if r.clicked() {
                actions.push(("captions.applyTheme".into(), with(json!({"theme": key, "target": "track"}))));
            }
        }
    });
    if st.saving {
        ui.horizontal(|ui| {
            let r = ui.add(egui::TextEdit::singleline(&mut st.name).desired_width(160.0).hint_text(tr("Theme name")));
            app.auto.add("captions.style.save.name", r.rect, "Theme name");
            let enter = r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
            let ok = ui.button(tr("Save"));
            app.auto.add("captions.style.save.ok", ok.rect, "Save");
            if (ok.clicked() || enter) && !st.name.trim().is_empty() {
                actions.push(("captions.saveTheme".into(), with(json!({"theme": key, "name": st.name.trim()}))));
                looks::invalidate(ui.ctx());
                st.saving = false;
            }
        });
    }
}

// ---------------------------------------------------------------- the sections

/// A section's header and, while it is open, its rows (egui keeps whether it is open; all start
/// closed, so the headers fit a panel docked short).
fn open_section(ed: &mut Ed, ui: &mut egui::Ui, id: &str, body: impl FnOnce(&mut Ed, &mut egui::Ui)) {
    let title = SECTIONS.iter().find(|(k, _)| *k == id).map_or(id, |(_, t)| t);
    let r = egui::CollapsingHeader::new(RichText::new(tr(title)).strong()).id_salt(("captions-style", id)).default_open(false).show(ui, |ui| body(ed, ui));
    ed.app.auto.add(&format!("captions.style.{id}"), r.header_response.rect, title);
}

/// A labelled row.
fn row(ed: &mut Ed, ui: &mut egui::Ui, label: &str, add: impl FnOnce(&mut Ed, &mut egui::Ui)) {
    ui.horizontal_wrapped(|ui| {
        ed.label(ui, label);
        add(ed, ui);
    });
}

fn text_section(ed: &mut Ed, ui: &mut egui::Ui) {
    open_section(ed, ui, "text", |ed, ui| {
        let font = ed.th["text"]["font"].as_str().unwrap_or("Inter").to_string();
        row(ed, ui, tr("Font"), |ed, ui| {
            if let Some(f) = font_picker::show(ed.app, ui, &font) {
                ed.out.push((at(&["text", "font"], json!(f)), None));
            }
        });
        let styles = font_picker::styles_of(ui.ctx(), &font);
        row(ed, ui, tr("Style"), |ed, ui| {
            let cur = ed.th["text"]["fontStyle"].as_str().unwrap_or("Bold").to_string();
            let names: Vec<String> = if styles.is_empty() { STYLES.iter().map(|s| s.to_string()).collect() } else { styles };
            let mut out = None;
            let combo = craft_ui::ComboBox::from_id_salt("captions.style.text.style").width(110.0).selected_text(&cur).show_ui(ui, |ui| {
                for s in &names {
                    let r = ui.selectable_label(*s == cur, s);
                    ed.app.auto.add(&format!("captions.style.text.style.{s}"), r.rect, s);
                    if r.clicked() && *s != cur {
                        out = Some(s.clone());
                    }
                }
            });
            ed.app.auto.add("captions.style.text.style", combo.response.rect, "Style");
            if let Some(s) = out {
                ed.out.push((at(&["text", "fontStyle"], json!(s)), None));
            }
        });
        row(ed, ui, tr("Size"), |ed, ui| {
            let h = ed.h;
            ed.num(ui, "captions.style.text.size", &["text", "size"], 0.045, h, 6.0..=600.0, 0.5, " px");
            ed.choice(ui, "captions.style.text.case", &["text", "case"], "asSpoken", &CASES);
        });
        row(ed, ui, tr("Tracking"), |ed, ui| {
            ed.num(ui, "captions.style.text.tracking", &["text", "tracking"], 0.0, 1.0, -200.0..=800.0, 1.0, "");
            ed.label(ui, tr("Leading"));
            ed.num(ui, "captions.style.text.leading", &["text", "leading"], 1.2, 100.0, 50.0..=300.0, 1.0, " %");
        });
        row(ed, ui, tr("Align"), |ed, ui| {
            ed.choice(ui, "captions.style.text.align", &["text", "align"], "centre", &ALIGNS);
            ed.check(ui, "captions.style.text.smallCaps", tr("Small caps"), &["text", "smallCaps"], false);
        });
    });
}

fn fill_section(ed: &mut Ed, ui: &mut egui::Ui) {
    open_section(ed, ui, "fill", |ed, ui| {
        let grad = ed.th["fill"].get("gradient").cloned();
        let solid = rgba(&ed.th["fill"]["solid"], [1.0; 4]);
        row(ed, ui, tr("Fill"), |ed, ui| {
            let cur = if grad.is_some() { "gradient" } else { "solid" };
            if let Some(k) = pick(ed.app, ui, "captions.style.fill.kind", cur, &FILLS) {
                let fill = if k == "gradient" {
                    let end = [solid[0] * 0.55, solid[1] * 0.55, solid[2] * 0.55, solid[3]];
                    json!({"gradient": {"stops": [[0.0, solid], [1.0, end]], "angle": 90.0, "span": "page"}})
                } else {
                    let first = grad.as_ref().map_or(solid, |g| rgba(&g["stops"][0][1], solid));
                    json!({"solid": first})
                };
                ed.out.push((json!({"fill": fill}), None));
            }
            if grad.is_none() {
                ed.colour(ui, "captions.style.fill.colour", &["fill", "solid"], [1.0; 4]);
            }
        });
        let Some(g) = grad else { return };
        // A gradient: its stops' colours, the angle and what it spans (`fill` is replaced whole).
        let stops = g["stops"].as_array().cloned().unwrap_or_default();
        let mut changed: Option<Value> = None;
        row(ed, ui, tr("Stops"), |ed, ui| {
            for (i, s) in stops.iter().enumerate() {
                let mut c = rgba(&s[1], [1.0; 4]);
                let mut rgb = [c[0], c[1], c[2]];
                let r = crate::widgets::srgb_color_button(ui, &mut rgb);
                ed.app.auto.add(&format!("captions.style.fill.stop.{i}"), r.rect, "Gradient stop");
                if r.changed() {
                    c[..3].copy_from_slice(&rgb);
                    let mut g2 = g.clone();
                    g2["stops"][i][1] = json!(c);
                    changed = Some(g2);
                }
            }
        });
        let mut merge = Some("captions.theme.fill".to_string());
        row(ed, ui, tr("Angle"), |ed, ui| {
            let mut a = g["angle"].as_f64().unwrap_or(0.0);
            let r = ui.add(crate::widgets::drag_value(egui::DragValue::new(&mut a).range(0.0..=359.0).speed(1.0).suffix("°")));
            ed.app.auto.add("captions.style.fill.angle", r.rect, "Gradient angle");
            if r.changed() {
                let mut g2 = changed.take().unwrap_or_else(|| g.clone());
                g2["angle"] = json!(a.round());
                changed = Some(g2);
            }
            ed.stop |= r.drag_stopped() || r.lost_focus(); // Or a typed value
            let cur = g["span"].as_str().unwrap_or("page");
            if let Some(k) = pick(ed.app, ui, "captions.style.fill.span", cur, &SPANS) {
                let mut g2 = changed.take().unwrap_or_else(|| g.clone());
                g2["span"] = json!(k);
                changed = Some(g2);
                merge = None;
            }
        });
        if let Some(g2) = changed {
            ed.out.push((json!({"fill": {"gradient": g2}}), merge));
        }
    });
}

fn stroke_section(ed: &mut Ed, ui: &mut egui::Ui) {
    open_section(ed, ui, "stroke", |ed, ui| {
        row(ed, ui, tr("Stroke"), |ed, ui| {
            ed.colour(ui, "captions.style.stroke.colour", &["stroke", "colour"], [0.0, 0.0, 0.0, 1.0]);
            let h = ed.h;
            ed.num(ui, "captions.style.stroke.width", &["stroke", "width"], 0.0, h, 0.0..=60.0, 0.1, " px");
            ed.check(ui, "captions.style.stroke.over", tr("Over the fill"), &["stroke", "over"], false);
        });
    });
}

fn shadow_section(ed: &mut Ed, ui: &mut egui::Ui) {
    open_section(ed, ui, "shadow", |ed, ui| {
        row(ed, ui, tr("Shadow"), |ed, ui| {
            ed.check(ui, "captions.style.shadow.on", tr("On"), &["shadow", "on"], true);
            ed.colour(ui, "captions.style.shadow.colour", &["shadow", "colour"], [0.0, 0.0, 0.0, 1.0]);
            ed.num(ui, "captions.style.shadow.opacity", &["shadow", "opacity"], 55.0, 1.0, 0.0..=100.0, 0.5, " %");
        });
        row(ed, ui, tr("Angle"), |ed, ui| {
            ed.num(ui, "captions.style.shadow.angle", &["shadow", "angle"], 120.0, 1.0, 0.0..=360.0, 1.0, "°");
            ed.label(ui, tr("Distance"));
            ed.num(ui, "captions.style.shadow.distance", &["shadow", "distance"], 0.05, 100.0, 0.0..=500.0, 0.5, " %");
            ed.label(ui, tr("Softness"));
            ed.num(ui, "captions.style.shadow.softness", &["shadow", "softness"], 0.12, 100.0, 0.0..=500.0, 0.5, " %");
        });
        row(ed, ui, tr("Glow"), |ed, ui| {
            ed.check(ui, "captions.style.shadow.glow", tr("On"), &["glow", "on"], false);
            ed.colour(ui, "captions.style.shadow.glowColour", &["glow", "colour"], [1.0; 4]);
            ed.num(ui, "captions.style.shadow.glowSize", &["glow", "size"], 0.3, 100.0, 0.0..=300.0, 0.5, " %");
            ed.num(ui, "captions.style.shadow.glowOpacity", &["glow", "opacity"], 75.0, 1.0, 0.0..=100.0, 0.5, " %");
        });
    });
}

fn background_section(ed: &mut Ed, ui: &mut egui::Ui) {
    open_section(ed, ui, "background", |ed, ui| {
        row(ed, ui, tr("Box"), |ed, ui| {
            ed.choice(ui, "captions.style.background.kind", &["background", "kind"], "none", &BOXES);
            ed.colour(ui, "captions.style.background.colour", &["background", "colour"], [0.0, 0.0, 0.0, 1.0]);
            ed.num(ui, "captions.style.background.opacity", &["background", "opacity"], 60.0, 1.0, 0.0..=100.0, 0.5, " %");
        });
        row(ed, ui, tr("Padding"), |ed, ui| {
            ed.num(ui, "captions.style.background.padding", &["background", "padding"], 0.2, 100.0, 0.0..=200.0, 0.5, " %");
            ed.label(ui, tr("Radius"));
            ed.num(ui, "captions.style.background.radius", &["background", "radius"], 0.15, 100.0, 0.0..=200.0, 0.5, " %");
        });
    });
}

fn active_section(ed: &mut Ed, ui: &mut egui::Ui) {
    open_section(ed, ui, "active", |ed, ui| {
        row(ed, ui, tr("Look"), |ed, ui| {
            ed.choice(ui, "captions.style.active.kind", &["active", "kind"], "none", &ACTIVE);
            ed.colour(ui, "captions.style.active.colour", &["active", "colour"], [1.0, 0.85, 0.2, 1.0]);
        });
        row(ed, ui, tr("Motion"), |ed, ui| {
            let cur = ed.th["active"]["motion"].as_str().unwrap_or("none").to_string();
            if let Some(m) = pick(ed.app, ui, "captions.style.active.motion", &cur, &MOTIONS) {
                let v = if m == "none" { Value::Null } else { json!(m) };
                ed.out.push((json!({"active": {"motion": v}}), None));
            }
        });
        if ed.th["active"]["kind"] == "supersize" {
            row(ed, ui, tr("Scale"), |ed, ui| {
                ed.num(ui, "captions.style.active.scale", &["active", "scale"], 115.0, 1.0, 60.0..=300.0, 0.5, " %");
                ed.check(ui, "captions.style.active.tint", tr("In the colour"), &["active", "tint"], false);
            });
        }
    });
}

/// Emphasis: the look of emphasised words (colour, size, a box behind them) and
/// the Automatic switch (`captions.emphasis {auto}`: the rule that picks about one word in six).
fn emphasis_section(ed: &mut Ed, ui: &mut egui::Ui, auto: bool, auto_out: &mut Option<bool>) {
    open_section(ed, ui, "emphasis", |ed, ui| {
        row(ed, ui, tr("Automatic"), |ed, ui| {
            let mut on = auto;
            let r = ui
                .checkbox(&mut on, tr("Pick the words that stand out"))
                .on_hover_text(tr("Numbers, names, long words and words said louder or slower, about one word in six at most"));
            ed.app.auto.add("captions.style.emphasis.auto", r.rect, "Automatic emphasis");
            if r.changed() {
                *auto_out = Some(on);
            }
        });
        row(ed, ui, tr("Look"), |ed, ui| {
            ed.colour(ui, "captions.style.emphasis.colour", &["emphasis", "colour"], [1.0, 0.85, 0.2, 1.0]);
            ed.label(ui, tr("Size"));
            ed.num(ui, "captions.style.emphasis.scale", &["emphasis", "scale"], 100.0, 1.0, 50.0..=300.0, 0.5, " %");
        });
        // A box behind each emphasised word: `emphasis.background` (null: none).
        let boxed = ed.th["emphasis"]["background"]["kind"].as_str().is_some_and(|k| k != "none");
        row(ed, ui, tr("Box"), |ed, ui| {
            let mut on = boxed;
            let r = ui.checkbox(&mut on, tr("Behind each word"));
            ed.app.auto.add("captions.style.emphasis.box", r.rect, "Emphasis box");
            if r.changed() {
                let bg = if on { json!({"kind": "lines"}) } else { Value::Null };
                ed.out.push((json!({"emphasis": {"background": bg}}), None));
            }
            if boxed {
                ed.colour(ui, "captions.style.emphasis.boxColour", &["emphasis", "background", "colour"], [0.0, 0.0, 0.0, 1.0]);
                ed.num(ui, "captions.style.emphasis.boxOpacity", &["emphasis", "background", "opacity"], 60.0, 1.0, 0.0..=100.0, 0.5, " %");
            }
        });
        if boxed {
            row(ed, ui, tr("Padding"), |ed, ui| {
                ed.num(ui, "captions.style.emphasis.boxPadding", &["emphasis", "background", "padding"], 0.2, 100.0, 0.0..=200.0, 0.5, " %");
                ed.label(ui, tr("Radius"));
                ed.num(ui, "captions.style.emphasis.boxRadius", &["emphasis", "background", "radius"], 0.15, 100.0, 0.0..=200.0, 0.5, " %");
            });
        }
    });
}

fn words_section(ed: &mut Ed, ui: &mut egui::Ui) {
    open_section(ed, ui, "words", |ed, ui| {
        let past = ed.th["animation"]["past"]["kind"].as_str().unwrap_or("keep").to_string();
        row(ed, ui, tr("Spoken"), |ed, ui| {
            ed.choice(ui, "captions.style.words.past", &["animation", "past", "kind"], "keep", &PAST);
            match past.as_str() {
                "dim" | "shrink" => ed.num(ui, "captions.style.words.amount", &["animation", "past", "amount"], 50.0, 1.0, 0.0..=100.0, 0.5, " %"),
                "colour" => ed.colour(ui, "captions.style.words.colour", &["animation", "past", "colour"], [0.6, 0.6, 0.6, 1.0]),
                _ => {}
            }
            if past != "keep" {
                ed.num(ui, "captions.style.words.frames", &["animation", "past", "frames"], 0.0, 1.0, 0.0..=60.0, 0.2, " f");
            }
        });
        row(ed, ui, tr("Not spoken yet"), |ed, ui| {
            ed.choice(ui, "captions.style.words.future", &["animation", "wordIn", "future"], "hidden", &FUTURE);
            ed.num(ui, "captions.style.words.futureOpacity", &["future", "opacity"], 1.0, 100.0, 0.0..=100.0, 0.5, " %");
        });
    });
}

/// One animation row: a kind from `kinds`, its frames and ease.
fn motion_row(ed: &mut Ed, ui: &mut egui::Ui, label: &str, field: &str, kinds: &[(&str, &str)], default: (&str, f64, &str)) {
    row(ed, ui, label, |ed, ui| {
        let id = |x: &str| format!("captions.style.animation.{field}{x}");
        ed.choice(ui, &id(""), &["animation", field, "kind"], default.0, kinds);
        ed.num(ui, &id(".frames"), &["animation", field, "frames"], default.1, 1.0, 0.0..=60.0, 0.2, " f");
        ed.choice(ui, &id(".ease"), &["animation", field, "ease"], default.2, &EASES);
    });
}

fn animation_section(ed: &mut Ed, ui: &mut egui::Ui, track: &Value) {
    open_section(ed, ui, "animation", |ed, ui| {
        // (Words out is a way a page goes: Page out lists it.)
        motion_row(ed, ui, tr("Page in"), "pageIn", &PAGES[..PAGES.len() - 1], ("fade", 3.0, "linear"));
        motion_row(ed, ui, tr("Word in"), "wordIn", &WORDS_IN, ("none", 4.0, "out"));
        if ed.th["animation"]["wordIn"].is_object() {
            row(ed, ui, tr("Amount"), |ed, ui| {
                ed.num(ui, "captions.style.animation.wordIn.amount", &["animation", "wordIn", "amount"], 0.0, 1.0, 0.0..=100.0, 0.01, "");
            });
        }
        motion_row(ed, ui, tr("Page out"), "pageOut", &PAGES, ("fade", 3.0, "linear"));
        row(ed, ui, tr("Idle"), |ed, ui| {
            ed.choice(ui, "captions.style.animation.idle", &["animation", "idle", "kind"], "off", &IDLE);
            ed.num(ui, "captions.style.animation.idle.amount", &["animation", "idle", "amount"], 5.0, 1.0, 0.0..=100.0, 0.1, "");
            ed.num(ui, "captions.style.animation.idle.speed", &["animation", "idle", "speed"], 1.0, 1.0, 0.0..=10.0, 0.05, " /s");
        });
        motion_row(ed, ui, tr("Transition"), "transition", &TRANSITIONS, ("cut", 6.0, "out"));
        row(ed, ui, tr("Characters"), |ed, ui| {
            ed.choice(ui, "captions.style.animation.character", &["animation", "character", "kind"], "none", &CHARS);
            ed.num(ui, "captions.style.animation.character.frames", &["animation", "character", "frames"], 2.0, 1.0, 1.0..=30.0, 0.1, " f");
        });
        if ed.th["animation"]["reveal"].is_object() {
            row(ed, ui, tr("Words rise"), |ed, ui| {
                ed.num(ui, "captions.style.animation.reveal.rise", &["animation", "reveal", "rise"], 0.35, 100.0, 0.0..=300.0, 1.0, " %");
                ed.num(ui, "captions.style.animation.reveal.frames", &["animation", "reveal", "frames"], 8.0, 1.0, 1.0..=60.0, 0.2, " f");
            });
        }
        // The pages that run into the next one (`captions.info`'s links).
        let linked = track["blocks"].as_array().map_or(0, |b| b.iter().filter(|x| x.get("transOut").is_some()).count());
        let dim = ed.app.tokens.text_dim;
        let r = ui.label(RichText::new(tr_args("{} captions transition to the next", &[&linked.to_string()])).size(11.0).color(dim));
        ed.app.auto.add("captions.style.animation.links", r.rect, "Transitions");
        let busy = matches!(ed.th["animation"]["transition"]["kind"].as_str(), Some("crossfade" | "pushUp"));
        if track["mode"] == "single" && busy {
            let warn = ed.app.tokens.warning;
            let r = ui.label(RichText::new(tr("Crossfade or Push between single words looks busy")).size(11.0).color(warn));
            ed.app.auto.add("captions.style.animation.busy", r.rect, "Busy");
        }
    });
}

/// The Position choice an anchor stands for: a preset's key, "lowerThird" for the
/// custom 0.65 the preset sets, else "Custom (NN %)" (blank only when there is no anchor at all).
pub(crate) fn anchor_key(anchor: &Value) -> String {
    match anchor {
        Value::String(s) => s.clone(),
        Value::Object(o) => match o.get("custom").and_then(Value::as_f64) {
            Some(v) if (v - 0.65).abs() < 0.005 => "lowerThird".into(),
            // (clamped as placement clamps it: where the caption sits)
            Some(v) => format!("{} ({:.0} %)", tr("Custom"), v.clamp(0.0, 1.0) * 100.0),
            None => String::new(),
        },
        _ => String::new(),
    }
}

/// Layout & Position: the track's placement (`captions.setPlacement`).
fn layout_section(ed: &mut Ed, ui: &mut egui::Ui, track: &Value, subject: &Subject, out: &mut Vec<Value>) {
    open_section(ed, ui, "layout", |ed, ui| {
        let pl = &track["placement"];
        if !matches!(subject, Subject::Target(StyleTarget::Track)) {
            let dim = ed.app.tokens.text_dim;
            ui.label(RichText::new(tr("Layout and position apply to the whole track")).size(11.0).color(dim));
        }
        row(ed, ui, tr("Position"), |ed, ui| {
            let cur = anchor_key(&pl["anchor"]);
            if let Some(k) = pick(ed.app, ui, "captions.style.layout.anchor", &cur, &ANCHORS) {
                let v = if k == "lowerThird" { json!(0.65) } else { json!(k) };
                out.push(json!({"anchor": v}));
            }
            let cur = pl["hAnchor"].as_str().unwrap_or("centre").to_string();
            if let Some(k) = pick(ed.app, ui, "captions.style.layout.hAnchor", &cur, &ALIGNS) {
                out.push(json!({"hAnchor": k}));
            }
        });
        let mut drag = |ed: &mut Ed, ui: &mut egui::Ui, key: &str, default: f64, range: std::ops::RangeInclusive<f64>| {
            let mut v = (pl[key].as_f64().unwrap_or(default) * 100.0 * 10.0).round() / 10.0;
            let r = ui.add(crate::widgets::drag_value(egui::DragValue::new(&mut v).range(range).speed(0.2).suffix(" %")));
            ed.app.auto.add(&format!("captions.style.layout.{key}"), r.rect, key);
            if r.changed() {
                let mut p = json!({"merge": format!("captions.placement.{key}")});
                p[key] = json!(v / 100.0);
                out.push(p);
            }
            ed.stop |= r.drag_stopped() || r.lost_focus(); // Or a typed value
        };
        ui.horizontal_wrapped(|ui| {
            ed.label(ui, tr("Margins"));
            drag(ed, ui, "marginX", 0.1, 0.0..=45.0);
            drag(ed, ui, "marginY", 0.1, 0.0..=45.0);
            ed.label(ui, tr("Max width"));
            drag(ed, ui, "maxWidth", 0.8, 10.0..=100.0);
        });
        row(ed, ui, tr("Safe zone"), |ed, ui| {
            let cur = pl["safeZone"].as_str().unwrap_or("none").to_string();
            if let Some(k) = pick(ed.app, ui, "captions.style.layout.safeZone", &cur, &ZONES) {
                out.push(json!({"safeZone": k}));
            }
        });
    });
}

#[cfg(test)]
mod anchor_tests {
    /// What the Position box shows for `key` (an [`ANCHORS`] key or a custom label).
    fn anchor_shown(key: &str) -> String {
        ANCHORS.iter().find(|(k, _)| *k == key).map_or(key, |(_, l)| l).to_string()
    }

    use serde_json::json;

    use super::*;

    #[test]
    fn position_is_never_blank() {
        for name in ["bottom", "centre", "top"] {
            assert!(!anchor_shown(&anchor_key(&json!(name))).is_empty());
        }
        assert_eq!(anchor_shown(&anchor_key(&json!({"custom": 0.65}))), "Lower third");
        for v in [0.1, 0.5, 0.9] {
            let shown = anchor_shown(&anchor_key(&json!({"custom": v})));
            assert!(shown.contains(&format!("{:.0} %", v * 100.0)), "{shown}");
        }
        // An anchor outside 0-1 (a hand-edited project) reads where the
        // caption sits: placement clamps it to the frame.
        assert!(anchor_key(&json!({"custom": 1.3})).ends_with("(100 %)"), "{}", anchor_key(&json!({"custom": 1.3})));
        assert!(anchor_key(&json!({"custom": -0.2})).ends_with("(0 %)"), "{}", anchor_key(&json!({"custom": -0.2})));
    }
}

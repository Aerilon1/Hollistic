//! The "Auto" model choice: one dropdown for every model popup
//! with an Auto entry. Closed it says what Auto picked ("Auto (Compact)"); open it lists Auto
//! first (whatever index Auto is stored at), then each model with whether it is installed
//! (✓), downloads in AI Add-ons (choosing it opens it) or has to be installed by hand
//! (choosing it says where the file goes). A right-click on an Auto choice offers "Use this model
//! always": the model Auto picked becomes the explicit choice. Non-AI Autos (Scale, Edge Mode,
//! Hold fill) pass their own resolved label.
//!
//! Effect Controls: a popup listed in [`BINDINGS`] draws as this widget ([`effect_row`], one
//! call in `effect_controls::prop_row`). New effects store Auto at index 0; an
//! existing popup appends it after its models (saved projects keep their indices).
//!
//! [`DISABLED_WHEN`] draws a popup disabled, with why, while the instance's model makes it moot.

use effectcraft_engine::effects::ai_auto::{self, AutoKind, Resolved, Why};
use effectcraft_engine::project::{GroupKind, Layer, PropGroup, Property};
use egui::Rect;
use serde_json::{Value, json};

use crate::i18n::{tr, tr_args};
use crate::{EffectcraftApp, widgets};

/// One model of the list.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Opt {
    pub label: String,
    pub state: OptState,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OptState {
    Installed,
    /// Not installed; downloads in AI Add-ons.
    Download,
    /// Not installed and there is no download: the file goes at `path`.
    Manual {
        path: String,
    },
    /// Not known (no AI runtime).
    Unknown,
}

/// What the user chose.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Picked {
    Auto,
    /// Option `i`.
    Model(usize),
    /// Right-click ▸ Use this model always on Auto: option `i` (what Auto picked), explicitly.
    UseAlways(usize),
}

/// The closed dropdown's text for Auto: "Auto (Depth Anything V2 Small)" ("Auto" when nothing was resolved).
pub fn closed_text(resolved_label: &str) -> String {
    if resolved_label.is_empty() { tr("Auto").to_string() } else { tr_args("Auto ({})", &[&resolved_label]) }
}

/// What a model without a download source says.
pub fn manual_text(path: &str) -> String {
    tr_args("Install the model file at {}", &[&path])
}

/// The Models tab's text for a model without a download source (`paths`: where its files go).
pub fn manual_hint(paths: &[String]) -> String {
    match paths {
        [one] => tr_args("No download source: install the model file at {}", &[one]),
        many => tr_args("No download source: install the model files at {}", &[&many.join(", ")]),
    }
}

/// Where the files of a model installed by hand go: Hollistic's own frame weights folder
/// (`<models>/frame-weights`), else the configured frame weights folder.
pub fn manual_paths(rt: Option<&effectcraft_aibridge::runtime::Runtime>, files: &[&str]) -> Vec<String> {
    let folder = rt.and_then(|rt| rt.models_dir.as_ref().map(|m| m.join("frame-weights")).or_else(|| rt.frame_weights_dir.clone()));
    files
        .iter()
        .map(|f| match &folder {
            Some(d) => f.split('/').fold(d.clone(), |p, c| p.join(c)).display().to_string(),
            None => format!("{}\\{}", tr("<frame weights folder>"), f.replace('/', "\\")),
        })
        .collect()
}

/// The ML worker host's runtime, once installed.
fn host_runtime() -> Option<effectcraft_aibridge::runtime::Runtime> {
    #[cfg(not(target_arch = "wasm32"))]
    return effectcraft_aibridge::worker::MlHost::global().map(|h| h.runtime().clone());
    #[cfg(target_arch = "wasm32")]
    None
}

/// The menu's rows: Auto first, a separator, then each option with its state.
pub fn menu_rows(auto_text: &str, options: &[Opt]) -> Vec<String> {
    let mut rows = vec![auto_text.to_string(), "-".to_string()];
    rows.extend(options.iter().map(|o| match &o.state {
        OptState::Installed => format!("{}  ✓", o.label),
        OptState::Download => tr_args("{}  (get it in AI Add-ons)", &[&o.label]),
        OptState::Manual { .. } => tr_args("{}  (install by hand)", &[&o.label]),
        OptState::Unknown => o.label.clone(),
    }));
    rows
}

/// The closed dropdown's text for a chosen model: its name, and "(not installed)" when its
/// files are missing (it stays chosen: a render then fails naming the model and the download).
pub fn chosen_text(o: &Opt) -> String {
    match o.state {
        OptState::Download | OptState::Manual { .. } => format!("{} (not installed)", o.label),
        OptState::Installed | OptState::Unknown => o.label.clone(),
    }
}

/// What choosing menu row `row` (of [`menu_rows`]) does.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RowAction {
    Pick(Picked),
    /// A model to download: AI Add-ons.
    OpenModels,
    /// A model to install by hand: where its file goes.
    Say(String),
    Nothing,
}

pub fn row_action(row: usize, options: &[Opt]) -> RowAction {
    match row {
        0 => RowAction::Pick(Picked::Auto),
        r => match r.checked_sub(2).and_then(|i| options.get(i).map(|o| (i, o))) {
            None => RowAction::Nothing,
            Some((_, Opt { state: OptState::Download, .. })) => RowAction::OpenModels,
            Some((_, Opt { state: OptState::Manual { path }, .. })) => RowAction::Say(manual_text(path)),
            Some((i, _)) => RowAction::Pick(Picked::Model(i)),
        },
    }
}

/// Why Auto picked what it did, when it isn't simply the default (the dropdown's tooltip).
pub fn why_text(r: &Resolved, label: &str) -> Option<String> {
    match &r.why {
        Why::Default => None,
        Why::DefaultNotInstalled { default } => Some(tr_args("The default ({}) isn't installed: Auto uses {}", &[default, &label])),
        // An upscaler: Classic (no AI) runs meanwhile.
        Why::NothingInstalled if effectcraft_engine::effects::ai_upscale::is_classic_id(&r.id) => {
            Some(tr("No AI upscaler is installed: Auto uses Classic (no AI); get one in Help ▸ AI Add-ons").to_string())
        }
        Why::NothingInstalled => Some(tr("No model of this kind is installed: get one in Help ▸ AI Add-ons").to_string()),
        Why::TooLarge { default } => Some(tr_args("The default ({}) needs more memory than this machine's AI budget: Auto uses {}", &[default, &label])),
    }
}

/// The dropdown at `r` (automation id `auto_id`). `current`: the chosen option, `None` for Auto;
/// `resolved`: the option Auto picked (for Use this model always). Returns a new choice.
#[allow(clippy::too_many_arguments)]
pub fn show(
    app: &mut EffectcraftApp,
    ui: &mut egui::Ui,
    r: Rect,
    auto_id: &str,
    resolved_label: &str,
    tip: Option<&str>,
    options: &[Opt],
    current: Option<usize>,
    resolved: Option<usize>,
) -> Option<Picked> {
    show_with(app, ui, r, auto_id, closed_text(resolved_label), tip, options, current, resolved)
}

/// [`show`] with Auto's closed text given ("Auto: Hard (animation)").
#[allow(clippy::too_many_arguments)]
pub fn show_with(
    app: &mut EffectcraftApp,
    ui: &mut egui::Ui,
    r: Rect,
    auto_id: &str,
    auto_text: String,
    tip: Option<&str>,
    options: &[Opt],
    current: Option<usize>,
    resolved: Option<usize>,
) -> Option<Picked> {
    let t = app.tokens;
    let text = match current {
        None => auto_text.clone(),
        Some(i) => options.get(i).map(chosen_text).unwrap_or_default(),
    };
    let id = egui::Id::unique(("auto-choice", auto_id));
    let resp = widgets::dropdown_tip(ui, r, &text, tip.filter(|_| current.is_none()), &t, id);
    if resp.clicked() {
        widgets::open_popup(ui, id);
    }
    app.auto.add(auto_id, r, &text);
    let mut out = None;
    // Right-click on Auto: keep the model it picked whatever the defaults say later.
    if current.is_none()
        && let Some(i) = resolved
    {
        widgets::context_menu(&resp, |ui| {
            if ui.button(tr("Use this model always")).clicked() {
                out = Some(Picked::UseAlways(i));
                ui.close();
            }
        });
    }
    if widgets::popup_is_open(ui, id) {
        let rows = menu_rows(&auto_text, options);
        let cur = Some(current.map_or(0, |i| i + 2));
        if let Some(row) = widgets::popup_menu(ui, id, r.left_bottom(), &rows, cur) {
            match row_action(row, options) {
                RowAction::Pick(p) => out = Some(p),
                RowAction::OpenModels => {
                    // AI Add-ons (it links the expert model list too).
                    crate::panels::addons::open(app, crate::panels::addons::Mode::Manager);
                }
                RowAction::Say(s) => app.ui.status = s,
                RowAction::Nothing => {}
            }
        }
    }
    out.filter(|p| match p {
        Picked::Auto => current.is_some(),
        Picked::Model(i) => current != Some(*i),
        Picked::UseAlways(_) => true,
    })
}

// ---------------------------------------------------------------- the models of a kind

/// What model `id` of `kind` is called.
pub fn label_of(kind: AutoKind, id: &str) -> String {
    match kind {
        AutoKind::Upscale => crate::panels::ai_process::UPSCALERS.iter().find(|(m, _)| *m == id).map_or(id, |(_, l)| l).to_string(),
        AutoKind::Interp => effectcraft_aibridge::model_label(id),
    }
}

/// The name without what follows it in parentheses ("Depth Anything 3 Large"), for "Auto (…)".
pub fn short_label(kind: AutoKind, id: &str) -> String {
    let l = label_of(kind, id);
    l.split(" (").next().unwrap_or(&l).to_string()
}

/// The options for models `ids` of `kind`: `installed` (`None`: not known).
pub fn options_with(kind: AutoKind, ids: &[&str], installed: Option<&[String]>, _rt: Option<&effectcraft_aibridge::runtime::Runtime>) -> Vec<Opt> {
    ids.iter()
        .map(|id| {
            // AI Upscale's Classic (no AI) needs no model: always available.
            if kind == AutoKind::Upscale && *id == effectcraft_engine::effects::ai_upscale::CLASSIC.0 {
                return Opt { label: effectcraft_engine::effects::ai_upscale::CLASSIC.1.to_string(), state: OptState::Installed };
            }
            let state = match installed {
                None => OptState::Unknown,
                Some(have) if have.iter().any(|h| h == id) => OptState::Installed,
                Some(_) => OptState::Download,
            };
            Opt { label: label_of(kind, id), state }
        })
        .collect()
}

/// [`options_with`] from the Auto snapshot (`effectcraft_aibridge::defaults`: what Auto resolves
/// with) and the ML worker host's runtime.
pub fn options(kind: AutoKind, ids: &[&str]) -> Vec<Opt> {
    let known = effectcraft_aibridge::defaults::resolved(kind).is_some();
    let installed = effectcraft_aibridge::defaults::installed(kind);
    options_with(kind, ids, known.then_some(installed.as_slice()), host_runtime().as_ref())
}

/// What Auto means for `kind` now, among `ids`: (its short name, its option, why — the tooltip).
pub fn resolved_among(kind: AutoKind, ids: &[&str]) -> (String, Option<usize>, Option<String>) {
    match ai_auto::resolve(kind) {
        Some(r) => {
            let label = short_label(kind, &r.id);
            let why = why_text(&r, &label);
            (label, ids.iter().position(|i| *i == r.id), why)
        }
        None => (String::new(), None, None),
    }
}

// ---------------------------------------------------------------- Effect Controls

/// An effect popup drawn as the Auto choice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Binding {
    /// The effect's spec id and the popup's parameter id.
    pub effect: &'static str,
    pub param: &'static str,
    pub kind: AutoKind,
    /// The popup index that stores Auto: 0 for a new effect, the list length for an existing
    /// popup that appends Auto after its models.
    pub auto_index: usize,
    /// The models, in the popup's order without Auto.
    pub ids: &'static [&'static str],
}

impl Binding {
    /// The popup index of option `i` (`ids[i]`).
    pub fn index_of(&self, i: usize) -> usize {
        if i < self.auto_index { i } else { i + 1 }
    }

    /// The option of popup index `v` (`None`: Auto, or an index past the list).
    pub fn option_of(&self, v: usize) -> Option<usize> {
        let i = match v.cmp(&self.auto_index) {
            std::cmp::Ordering::Equal => return None,
            std::cmp::Ordering::Less => v,
            std::cmp::Ordering::Greater => v - 1,
        };
        (i < self.ids.len()).then_some(i)
    }

    /// The popup index a choice stores.
    pub fn stored(&self, p: Picked) -> usize {
        match p {
            Picked::Auto => self.auto_index,
            Picked::Model(i) | Picked::UseAlways(i) => self.index_of(i),
        }
    }
}

/// The popups drawn as the Auto choice (a later step adds AI Upscale's `model`).
pub const BINDINGS: &[Binding] = &[
    // A new effect: Auto first; its models are the worker's upscalers.
    // The offered ones (the retired upscalers left the popup).
    // And Classic (no AI) at its fixed index (the effect's popup order).
    Binding { effect: "ec.ai.upscale", param: "model", kind: AutoKind::Upscale, auto_index: 0, ids: effectcraft_engine::effects::ai_upscale::POPUP_IDS },
    // Flow Retime's Neural Model: a new effect, Auto first (the AI Engine's model).
    Binding {
        effect: effectcraft_engine::effects::flow_retime::ID,
        param: "neuralModel",
        kind: AutoKind::Interp,
        auto_index: 0,
        ids: effectcraft_ml_protocol::INTERP_MODELS,
    },
];

// ---------------------------------------------------------------- per-shot Auto

/// A popup whose Auto is resolved per instance (from what its last render saw),
/// not per machine: Remove Background's Edge Mode ("Auto: Hard (animation)", the scores as the tip).
#[derive(Clone, Copy)]
pub struct ShotBinding {
    pub effect: &'static str,
    pub param: &'static str,
    /// The popup index that stores Auto.
    pub auto_index: usize,
    /// The other options, in the popup's order without Auto.
    pub options: &'static [&'static str],
    /// Instance `uid`'s Auto now: (its option, the closed text, the tip); `None`: not rendered yet.
    pub resolved: fn(u64) -> Option<(usize, String, String)>,
}

/// Edge Mode's options after Auto (`autocutout::edges::EDGE_MODES[1..]`).
pub const EDGE_OPTIONS: &[&str] = &["Hard", "Soft", "Plain"];

/// The popups drawn as a per-shot Auto choice.
pub const SHOT_BINDINGS: &[ShotBinding] = &[
    ShotBinding { effect: effectcraft_engine::effects::autocutout::ID, param: "edgeMode", auto_index: 0, options: EDGE_OPTIONS, resolved: cutout_edges },
    // Animation Assist: Auto is on for animation.
    ShotBinding { effect: effectcraft_engine::effects::autocutout::ID, param: "animeAssist", auto_index: 0, options: ASSIST_OPTIONS, resolved: cutout_assist },
];

/// Animation Assist's options after Auto (`autocutout::animation::ANIMATION_ASSIST[1..]`).
pub const ASSIST_OPTIONS: &[&str] = &["On", "Off"];

/// What a Remove Background instance's last decode resolved Animation Assist to.
fn cutout_assist(uid: u64) -> Option<(usize, String, String)> {
    let a = effectcraft_engine::effects::autocutout::animation::last_assist(uid).filter(|a| a.auto)?;
    Some((if a.on { 0 } else { 1 }, a.auto_text(), a.tip()))
}

/// What a Remove Background instance's last render resolved Edge Mode to.
fn cutout_edges(uid: u64) -> Option<(usize, String, String)> {
    use effectcraft_engine::effects::autocutout::edges::{Mode, last_resolved};
    let r = last_resolved(uid as u32).filter(|r| r.auto)?;
    let i = match r.mode {
        Mode::Hard => 0,
        Mode::Soft => 1,
        Mode::Plain => 2,
    };
    Some((i, r.auto_text(), r.tip()))
}

/// `table`'s row for parameter `param` of effect `effect`.
pub fn shot_binding_in<'a>(table: &'a [ShotBinding], effect: &str, param: &str) -> Option<&'a ShotBinding> {
    table.iter().find(|b| b.effect == effect && b.param == param)
}

/// A [`SHOT_BINDINGS`] popup row (as [`effect_row`] draws a [`BINDINGS`] one).
#[allow(clippy::too_many_arguments)]
fn shot_row(
    app: &mut EffectcraftApp,
    ui: &mut egui::Ui,
    layer: &Layer,
    prop: &Property,
    b: &ShotBinding,
    uid: u64,
    current: u32,
    at: egui::Pos2,
    right: f32,
    actions: &mut Vec<(String, Value)>,
) {
    let dr = Rect::from_min_size(at, egui::vec2((right - at.x - 56.0).clamp(80.0, 240.0), 18.0));
    let opts: Vec<Opt> = b.options.iter().map(|l| Opt { label: (*l).to_string(), state: OptState::Unknown }).collect();
    let (text, tip) = match (b.resolved)(uid) {
        Some((_, text, tip)) => (text, Some(tip)),
        None => (tr("Auto").to_string(), None),
    };
    let auto_id = format!("effectControls.prop.{}.value", prop.uid);
    let cur = current as usize;
    let option = if cur == b.auto_index { None } else { Some(if cur < b.auto_index { cur } else { cur - 1 }).filter(|i| *i < opts.len()) };
    if let Some(p) = show_with(app, ui, dr, &auto_id, text, tip.as_deref(), &opts, option, None) {
        let stored = match p {
            Picked::Auto => b.auto_index,
            Picked::Model(i) | Picked::UseAlways(i) => {
                if i < b.auto_index {
                    i
                } else {
                    i + 1
                }
            }
        };
        actions
            .push(("prop.set".into(), json!({"layer": layer.id.0, "prop": prop.uid, "value": stored, "merge": format!("ec-{}", prop.uid), "selected": true})));
    }
}

// ---------------------------------------------------------------- disabled popups

/// A popup drawn disabled, with why, while the instance's model makes it moot (no edit to
/// upstream's `effect_controls.rs`: [`effect_row`] checks these before [`BINDINGS`]).
#[derive(Clone, Copy)]
pub struct EnumRule {
    /// The effect's spec id and the popup's parameter id.
    pub effect: &'static str,
    pub param: &'static str,
    /// The effect's model popup ([`BINDINGS`]' row of the same effect tells Auto and the ids).
    pub model_param: &'static str,
    /// Why the popup is disabled for the model that runs (`None`: enabled; Auto is resolved).
    pub when: fn(&str) -> Option<&'static str>,
}

/// The popups disabled by their instance's model (the depth effects' Detail rows went with them:
/// none now).
pub const DISABLED_WHEN: &[EnumRule] = &[];

/// The model `b`'s popup index `v` runs: its option, or what Auto resolves to now (the first
/// model without a resolver).
fn model_of(b: &Binding, v: usize) -> String {
    match b.option_of(v) {
        Some(i) => b.ids.get(i).map_or_else(String::new, |s| s.to_string()),
        None => match ai_auto::resolve(b.kind) {
            Some(r) => r.id,
            None => b.ids.first().map_or_else(String::new, |s| s.to_string()),
        },
    }
}

/// Why `table`'s rule disables popup `param` of `effect` for the instance `group` at layer time
/// `t` (`None`: it is enabled, or no rule names it). a keyframed model popup is
/// judged by its value at `t`.
pub fn disabled_in(table: &[EnumRule], effect: &str, param: &str, group: &PropGroup, t: effectcraft_engine::time::Tick) -> Option<&'static str> {
    let rule = table.iter().find(|r| r.effect == effect && r.param == param)?;
    let b = binding_in(BINDINGS, effect, rule.model_param)?;
    let v = group.get(rule.model_param).map_or(b.auto_index, |p| p.value_at(t).as_enum() as usize);
    (rule.when)(&model_of(b, v))
}

/// A popup row drawn disabled: its current choice, greyed, `why` as its tooltip.
fn disabled_row(app: &mut EffectcraftApp, ui: &mut egui::Ui, prop: &Property, current: u32, at: egui::Pos2, right: f32, why: &str) {
    let t = app.tokens;
    let text = match &prop.ui {
        effectcraft_engine::project::ParamUi::Popup { options } => options.get(current as usize).map(|o| tr(o).to_string()).unwrap_or_default(),
        _ => String::new(),
    };
    let dr = Rect::from_min_size(at, egui::vec2((right - at.x - 56.0).clamp(80.0, 240.0), 18.0));
    let p = ui.painter();
    p.rect_filled(dr, 3.0, t.field_bg.gamma_multiply(0.5));
    p.rect_stroke(dr, 3.0, egui::Stroke::new(1.0, t.field_border.gamma_multiply(0.6)), egui::StrokeKind::Inside);
    p.text(egui::pos2(dr.min.x + 7.0, dr.center().y), egui::Align2::LEFT_CENTER, &text, crate::theme::Tokens::ui(11.5), t.text_faint);
    let why = tr(why).to_string();
    let _ = ui.interact(dr, egui::Id::unique(("auto-choice-off", prop.uid)), egui::Sense::hover()).on_hover_text(why.clone());
    app.auto.add(&format!("effectControls.prop.{}.value", prop.uid), dr, &tr_args("{} (disabled: {})", &[&text, &why]));
}

/// `table`'s row for parameter `param` of effect `effect`.
pub fn binding_in<'a>(table: &'a [Binding], effect: &str, param: &str) -> Option<&'a Binding> {
    table.iter().find(|b| b.effect == effect && b.param == param)
}

/// Effect Controls' popup row `prop` (current index `current`) as the Auto choice from `at` (its
/// top left; the row ends at `right`) when it is in [`BINDINGS`]; `false`: not one of them (the
/// row draws as usual). A choice is one
/// `prop.set` for every selected layer's instance, merged with the row's other edits (one undo
/// step), as upstream's popups are.
#[allow(clippy::too_many_arguments)]
pub fn effect_row(
    app: &mut EffectcraftApp,
    ui: &mut egui::Ui,
    layer: &Layer,
    group: &PropGroup,
    prop: &Property,
    current: u32,
    at: egui::Pos2,
    right: f32,
    actions: &mut Vec<(String, Value)>,
) -> bool {
    let GroupKind::Effect { effect } = &group.kind else { return false };
    // A popup its instance's model disables.
    if let Some(why) = disabled_in(DISABLED_WHEN, effect, &prop.match_id, group, layer.layer_time(app.session.time())) {
        disabled_row(app, ui, prop, current, at, right, why);
        return true;
    }
    // A per-shot Auto (Remove Background's Edge Mode).
    if let Some(b) = shot_binding_in(SHOT_BINDINGS, effect, &prop.match_id) {
        shot_row(app, ui, layer, prop, b, group.uid, current, at, right, actions);
        return true;
    }
    let Some(b) = binding_in(BINDINGS, effect, &prop.match_id) else { return false };
    let dr = Rect::from_min_size(at, egui::vec2((right - at.x - 56.0).clamp(80.0, 240.0), 18.0));
    // The hidden models aren't listed (an instance set to one still shows it).
    let chosen = b.option_of(current as usize);
    let shown = listed_options(b, chosen);
    let ids: Vec<&str> = shown.iter().filter_map(|&i| b.ids.get(i).copied()).collect();
    let opts = options(b.kind, &ids);
    let (label, resolved, why) = resolved_among(b.kind, &ids);
    let auto_id = format!("effectControls.prop.{}.value", prop.uid);
    let current = chosen.and_then(|c| shown.iter().position(|&i| i == c));
    if let Some(p) = show(app, ui, dr, &auto_id, &label, why.as_deref(), &opts, current, resolved) {
        let p = match p {
            Picked::Auto => Picked::Auto,
            Picked::Model(i) => Picked::Model(shown.get(i).copied().unwrap_or(i)),
            Picked::UseAlways(i) => Picked::UseAlways(shown.get(i).copied().unwrap_or(i)),
        };
        actions.push((
            "prop.set".into(),
            json!({"layer": layer.id.0, "prop": prop.uid, "value": b.stored(p), "merge": format!("ec-{}", prop.uid), "selected": true}),
        ));
    }
    true
}

/// The options of `b` its dropdown lists: every one but the hidden models
/// (`ai_process::listed`), and `chosen` (the instance's own) whatever it is.
pub fn listed_options(b: &Binding, chosen: Option<usize>) -> Vec<usize> {
    (0..b.ids.len()).filter(|&i| Some(i) == chosen || b.ids.get(i).is_some_and(|m| crate::panels::ai_process::listed(m))).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn opt(label: &str, state: OptState) -> Opt {
        Opt { label: label.into(), state }
    }

    #[test]
    fn closed_text_names_what_auto_picked() {
        crate::i18n::set_current("en");
        assert_eq!(closed_text("Depth Anything 3 Mono Large"), "Auto (Depth Anything 3 Mono Large)");
        assert_eq!(closed_text(""), "Auto");
        assert_eq!(short_label(AutoKind::Upscale, "compact"), "Compact");
        assert_eq!(short_label(AutoKind::Interp, "rife4.25"), "RIFE 4.25");
    }

    /// Auto is the first row whatever index it is stored at; a Download row opens the Models
    /// tab, a Manual one says where the file goes, the others pick.
    #[test]
    fn auto_is_listed_first_and_rows_act_by_state() {
        crate::i18n::set_current("en");
        let opts = vec![
            opt("Depth Anything V2 Small", OptState::Installed),
            opt("Depth Anything 3 Small", OptState::Download),
            opt("Depth Anything 3 Mono Large", OptState::Manual { path: "D:\\fw\\depth\\v3-mono-large\\model.onnx".into() }),
            opt("Other", OptState::Unknown),
        ];
        let rows = menu_rows("Auto (Depth Anything V2 Small)", &opts);
        assert_eq!(rows[0], "Auto (Depth Anything V2 Small)");
        assert_eq!(rows[1], "-");
        assert_eq!(rows[2], "Depth Anything V2 Small  ✓");
        assert!(rows[3].contains("AI Add-ons"), "{}", rows[3]);
        assert!(rows[4].contains("by hand"), "{}", rows[4]);
        assert_eq!(rows[5], "Other");
        assert_eq!(row_action(0, &opts), RowAction::Pick(Picked::Auto));
        assert_eq!(row_action(1, &opts), RowAction::Nothing);
        assert_eq!(row_action(2, &opts), RowAction::Pick(Picked::Model(0)));
        assert_eq!(row_action(3, &opts), RowAction::OpenModels);
        assert_eq!(row_action(4, &opts), RowAction::Say("Install the model file at D:\\fw\\depth\\v3-mono-large\\model.onnx".into()));
        assert_eq!(row_action(5, &opts), RowAction::Pick(Picked::Model(3)));
        assert_eq!(row_action(9, &opts), RowAction::Nothing);
    }

    /// The Manual text and the Models tab's hint name where the files go.
    #[test]
    fn manual_text_names_the_path() {
        crate::i18n::set_current("en");
        let rt = effectcraft_aibridge::runtime::Runtime { models_dir: Some(std::path::PathBuf::from("M")), ..Default::default() };
        let p = manual_paths(Some(&rt), &["depth/v3-mono-large/model.onnx"]);
        let want = std::path::PathBuf::from("M").join("frame-weights").join("depth").join("v3-mono-large").join("model.onnx").display().to_string();
        assert_eq!(p, std::slice::from_ref(&want));
        assert_eq!(manual_text(&p[0]), format!("Install the model file at {want}"));
        assert_eq!(manual_hint(&p), format!("No download source: install the model file at {want}"));
        assert!(manual_hint(&["a".into(), "b".into()]).ends_with("files at a, b"));
        // Without a runtime: the folder by name.
        let p = manual_paths(None, &["depth/video-large/x.onnx"]);
        assert_eq!(p, ["<frame weights folder>\\depth\\video-large\\x.onnx"]);
        // The options: installed ✓, others Download, unknown without a runtime.
        let have = vec!["compact".to_string()];
        let o = options_with(AutoKind::Upscale, &["compact", "span"], Some(&have), Some(&rt));
        assert_eq!(o[0].state, OptState::Installed);
        assert_eq!(o[1].state, OptState::Download);
        assert!(options_with(AutoKind::Upscale, &["compact"], None, None).iter().all(|o| o.state == OptState::Unknown));
    }

    /// Auto stores its own index (0 for a new effect, the list length for an appended Auto); a
    /// model, or Use this model always, stores the model's index around it.
    #[test]
    fn choices_store_their_popup_index() {
        const IDS: &[&str] = &["a", "b", "c"];
        let new = Binding { effect: "ec.ai.x", param: "model", kind: AutoKind::Upscale, auto_index: 0, ids: IDS };
        let appended = Binding { auto_index: IDS.len(), ..new };
        assert_eq!(new.stored(Picked::Auto), 0);
        assert_eq!(new.stored(Picked::Model(0)), 1);
        assert_eq!(new.stored(Picked::UseAlways(2)), 3);
        assert_eq!(appended.stored(Picked::Auto), 3);
        assert_eq!(appended.stored(Picked::Model(0)), 0);
        assert_eq!(appended.stored(Picked::UseAlways(2)), 2);
        for b in [new, appended] {
            assert_eq!(b.option_of(b.auto_index), None, "Auto");
            for i in 0..IDS.len() {
                assert_eq!(b.option_of(b.index_of(i)), Some(i), "{b:?} {i}");
            }
            assert_eq!(b.option_of(9), None, "past the list");
        }
    }

    /// AI Upscale's dropdown lists Compact, the Best and Fast live-action and Animation HD
    /// models and Classic; VHS, the Animation SD pair and RealViformer only when an instance has one.
    #[test]
    fn ai_upscale_lists_the_kept_models() {
        let b = binding_in(BINDINGS, effectcraft_engine::effects::ai_upscale::ID, "model").expect("AI Upscale's row");
        let ids = |v: Vec<usize>| v.into_iter().map(|i| b.ids[i]).collect::<Vec<_>>();
        assert_eq!(ids(listed_options(b, None)), ["compact", "public_realplksr", "bhi_realplksr", "animesharp4", "liveaction_span", "classic"]);
        let vhs = b.ids.iter().position(|m| *m == "vhs2hd");
        assert!(ids(listed_options(b, vhs)).contains(&"vhs2hd"), "an instance's own choice stays");
        assert_eq!(listed_options(b, vhs).len(), 7);
    }

    #[test]
    fn binding_in_finds_a_row() {
        const TABLE: &[Binding] = &[
            Binding { effect: "ec.ai.x", param: "model", kind: AutoKind::Interp, auto_index: 12, ids: &["rife4.25"] },
            Binding { effect: "ec.ai.upscale", param: "model", kind: AutoKind::Upscale, auto_index: 0, ids: &["compact"] },
        ];
        assert_eq!(binding_in(TABLE, "ec.ai.upscale", "model").map(|b| b.kind), Some(AutoKind::Upscale));
        assert_eq!(binding_in(TABLE, "ec.ai.x", "model").map(|b| b.auto_index), Some(12));
        assert!(binding_in(TABLE, "ec.ai.x", "normalise").is_none());
        assert!(binding_in(BINDINGS, "ec.ai.depth", "model").is_none(), "Hollistic has no depth effects");
        // AI Upscale's model popup: Auto at index 0, then the effect's models.
        let b = binding_in(BINDINGS, effectcraft_engine::effects::ai_upscale::ID, "model").expect("AI Upscale's row");
        assert_eq!((b.kind, b.auto_index), (AutoKind::Upscale, 0));
        let effect: Vec<&str> = effectcraft_engine::effects::ai_upscale::MODELS.iter().map(|m| m.0).collect();
        // The models, then Classic (no AI) at its fixed index.
        let classic = effectcraft_engine::effects::ai_upscale::CLASSIC_INDEX as usize;
        assert_eq!(&b.ids[..classic - 1], &effect[..classic - 1], "the popup's models in its order");
        assert_eq!(b.option_of(classic).map(|i| b.ids[i]), Some("classic"));
        assert_eq!(options_with(AutoKind::Upscale, &["classic"], Some(&[][..]), None), [opt("Classic (no AI)", OptState::Installed)], "no model to install");
        assert_eq!(b.option_of(1), Some(0), "popup index 1 is Compact");
        // Flow Retime's Neural Model: Auto at index 0, then the interpolation
        // models in the effect's order (GMFSS Fortuna, the effect's last, is gone: a saved
        // index 3 reads as Auto).
        let f = binding_in(BINDINGS, effectcraft_engine::effects::flow_retime::ID, "neuralModel").expect("Flow Retime's row");
        assert_eq!((f.kind, f.auto_index, f.ids.len()), (AutoKind::Interp, 0, 2));
        let effect: Vec<&str> = effectcraft_engine::effects::flow_retime::NEURAL_MODELS.iter().map(|m| m.0).collect();
        assert_eq!(f.ids, &effect[..2], "the popup's models in its order");
        assert_eq!((f.option_of(2), f.option_of(3)), (Some(1), None), "popup index 2 is RIFE 4.25, 3 (GMFSS Fortuna) Auto");
        assert_eq!((f.option_of(0), f.option_of(1), f.stored(Picked::Auto)), (None, Some(0), 0), "popup index 1 is RIFE 4.22");
        // Remove Background's Edge Mode: a per-shot Auto first, then its modes, on a
        // real param of the effect.
        let e = shot_binding_in(SHOT_BINDINGS, effectcraft_engine::effects::autocutout::ID, "edgeMode").expect("Edge Mode's row");
        assert_eq!(e.auto_index, 0);
        assert_eq!(e.options, &effectcraft_engine::effects::autocutout::edges::EDGE_MODES[1..]);
        // And Animation Assist's.
        let a = shot_binding_in(SHOT_BINDINGS, effectcraft_engine::effects::autocutout::ID, "animeAssist").expect("Animation Assist's row");
        assert_eq!((a.auto_index, a.options), (0, &effectcraft_engine::effects::autocutout::animation::ANIMATION_ASSIST[1..]));
        for b in SHOT_BINDINGS {
            let spec = effectcraft_engine::effects::find(b.effect).expect("a real effect");
            let p = spec.params.iter().find(|p| p.id == b.param).expect("a real param");
            let effectcraft_engine::project::ParamUi::Popup { options } = &p.ui else { panic!("{} is a popup", b.param) };
            assert_eq!(options.len(), b.options.len() + 1, "Auto and the options");
            assert_eq!(options[b.auto_index], "Auto");
        }
        assert!(binding_in(BINDINGS, effectcraft_engine::effects::autocutout::ID, "edgeMode").is_none(), "not a model choice");
    }

    /// The popups store their model as an index: their lists only grow at the end (an inserted
    /// model would change every saved instance; Limbo's three rows were deleted,
    /// and saved projects are remapped by label). Today's 13 upscalers (the effect's popup lists the 8 offered ones:
    /// four left it, and saved projects are remapped by label).
    #[test]
    fn model_lists_are_append_only() {
        const UPSCALE: [&str; 13] = [
            "compact",
            "span",
            "cugan",
            "rtmosr",
            "animesr",
            "public_realplksr",
            "bhi_realplksr",
            "animesharp4",
            "anisd_realplksr",
            "vhs2hd",
            "liveaction_span",
            "anisd_span",
            "realviformer",
        ];
        assert_eq!(&effectcraft_ml_protocol::UPSCALE_MODELS[..UPSCALE.len()], UPSCALE);
        let dialog: Vec<&str> = crate::panels::ai_process::UPSCALERS.iter().map(|m| m.0).collect();
        assert_eq!(&dialog[..UPSCALE.len()], UPSCALE);
        // AI Upscale's popup (after Auto); the offered ones, in order.
        let effect: Vec<&str> = effectcraft_engine::effects::ai_upscale::MODELS.iter().map(|m| m.0).collect();
        let offered: Vec<&str> = UPSCALE.iter().copied().filter(|m| !effectcraft_ml_protocol::retired_model(m)).collect();
        assert_eq!(effect, offered);
    }

    /// A chosen model whose files are missing says so on the closed dropdown (it
    /// stays chosen); an installed or unknown one shows its name only.
    #[test]
    fn a_chosen_model_that_isnt_installed_says_so() {
        assert_eq!(chosen_text(&opt("Depth Anything V2 Small", OptState::Download)), "Depth Anything V2 Small (not installed)");
        assert_eq!(chosen_text(&opt("Depth Anything 3 Mono Large", OptState::Manual { path: "x".into() })), "Depth Anything 3 Mono Large (not installed)");
        assert_eq!(chosen_text(&opt("Depth Anything V2 Small", OptState::Installed)), "Depth Anything V2 Small");
        assert_eq!(chosen_text(&opt("Depth Anything V2 Small", OptState::Unknown)), "Depth Anything V2 Small");
        // The options say which: Compact's files gone, an installed model kept.
        let have = vec!["span".to_string()];
        let o = options_with(AutoKind::Upscale, &["compact", "span"], Some(&have), None);

        assert_eq!(chosen_text(&o[0]), format!("{} (not installed)", o[0].label));
        assert_eq!(chosen_text(&o[1]), o[1].label);
    }
}

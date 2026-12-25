//! Auto Captions starts from where you are. Every entry point (the Edit toolbar's
//! Captions button, the clip menu, an audio track's header, the Layer view's layer menu, Layer ▸
//! Auto Captions…, Edit ▸ Captions ▸ Auto Captions..., a recent project on Home, the Captions
//! panel and Alt+C) opens the one small popover in [`popover`]: its look, length, language and what
//! to caption, with the less used choices under Advanced.
//!
//! The panel itself is three tabs ([`Tab`]): the Transcript (the words, in
//! [`transcript`]), Style and Settings.
//!
//! The Style tab ([`style`]: the theme gallery and the theme editor, with the font
//! picker of [`font_picker`]) edits what [`StyleTarget`] names; the Settings tab is [`settings`].
//!
//! This file holds what the entry points share: what the popover is asked to caption
//! ([`Target`]), which layers have speech to caption, and the routing of `captions.generate`
//! without choices and of `captions.openPopover`.

use effectcraft_engine::project::{Comp, ItemId, ItemKind, Layer, LayerSource, Project};
use serde_json::{Value, json};

use crate::EffectcraftApp;

pub mod popover;
// The Edit view's caption lane.
pub mod lane;
// Captions in the viewer.
pub mod viewer;
// The Captions panel's Transcript tab.
pub mod transcript;
// The Style and Settings tabs, and the font picker.
pub mod font_picker;
pub mod settings;
pub mod style;

/// The Captions panel's tabs. The Transcript is what it opens on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Tab {
    #[default]
    Transcript,
    Style,
    Settings,
}

impl Tab {
    pub const ALL: [Tab; 3] = [Tab::Transcript, Tab::Style, Tab::Settings];

    /// The id of its button (`captions.panel.tab.<id>`).
    pub fn id(self) -> &'static str {
        match self {
            Tab::Transcript => "transcript",
            Tab::Style => "style",
            Tab::Settings => "settings",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            // Hollistic: the captions' text; "Transcript" is the panel that edits the video by its words.
            Tab::Transcript => "Captions",
            Tab::Style => "Style",
            Tab::Settings => "Settings",
        }
    }
}

/// What the Style tab's edits apply to: the words selected in the
/// Transcript, else the selected captions of the track (timeline, viewer or panel), else the whole
/// track. (`Target` is the popover's: what Auto Captions captions.)
#[derive(Clone, Debug, PartialEq)]
pub enum StyleTarget {
    Track,
    Captions(Vec<u64>),
    /// `captions.applyTheme`'s `words` (one span or a list) and how many words.
    Words(Value, usize),
}

impl StyleTarget {
    /// The `target` of `captions.editTheme` / `captions.applyTheme`.
    pub fn param(&self) -> Value {
        match self {
            StyleTarget::Track => json!("track"),
            StyleTarget::Captions(ids) => json!({"layers": ids}),
            StyleTarget::Words(w, _) => json!({"words": w}),
        }
    }

    /// The Style tab's banner.
    pub fn banner(&self) -> String {
        match self {
            StyleTarget::Track => crate::i18n::tr("Applying to: whole track").to_string(),
            StyleTarget::Captions(ids) if ids.len() == 1 => crate::i18n::tr("Applying to: 1 caption").to_string(),
            StyleTarget::Captions(ids) => crate::i18n::tr_args("Applying to: {} captions", &[&ids.len().to_string()]),
            StyleTarget::Words(_, 1) => crate::i18n::tr("Applying to: 1 word").to_string(),
            StyleTarget::Words(_, n) => crate::i18n::tr_args("Applying to: {} words", &[&n.to_string()]),
        }
    }
}

/// `captions.applyTheme`'s `words` for the Transcript selection `sel` of `track`
/// (a `captions.info` track): a span per run of captions from one source (1015 item 6 —
/// a selection over two speakers is a list), and how many words are selected.
pub(crate) fn words_target(track: &Value, sel: transcript::Sel) -> Option<(Value, usize)> {
    let blocks = track["blocks"].as_array()?;
    let (f, l) = sel.ordered();
    let media = |b: &Value, k: usize| b["words"].get(k).and_then(|w| w["media"].get(0)).and_then(Value::as_f64);
    // A span ends at its last word's last transcript word (a joined "$5." is two).
    let media_end = |b: &Value, k: usize| b["words"].get(k).and_then(|w| w["mediaLast"].as_f64()).or_else(|| media(b, k));
    let mut spans: Vec<(Value, f64, f64)> = vec![];
    let mut count = 0;
    for bi in f.0..=l.0 {
        let Some(b) = blocks.get(bi) else { continue };
        let n = b["words"].as_array().map_or(0, Vec::len);
        let a = if bi == f.0 { f.1 } else { 0 };
        let z = if bi == l.0 { l.1 } else { n.saturating_sub(1) };
        let (Some(from), Some(to)) = (media(b, a), media_end(b, z)) else { continue };
        count += (z + 1).saturating_sub(a);
        match spans.last_mut() {
            Some(s) if s.0 == b["source"] => s.2 = to,
            _ => spans.push((b["source"].clone(), from, to)),
        }
    }
    let words = match spans.as_slice() {
        [] => return None,
        [(source, from, to)] => json!({"source": source, "from": from, "to": to}),
        _ => Value::Array(spans.iter().map(|(source, from, to)| json!({"source": source, "from": from, "to": to})).collect()),
    };
    Some((words, count))
}

/// The Style tab's target for track `track` (a `captions.info` track) of
/// the active composition, with the Transcript selection `sel`.
pub(crate) fn style_target(app: &EffectcraftApp, track: &Value, sel: Option<transcript::Sel>) -> StyleTarget {
    if let Some((w, n)) = sel.and_then(|s| words_target(track, s)) {
        return StyleTarget::Words(w, n);
    }
    let tid = track["id"].as_u64();
    let Some(comp) = app.session.active_comp() else { return StyleTarget::Track };
    let ids: Vec<u64> = app
        .session
        .state
        .selected_layers
        .iter()
        .filter(|id| comp.layer(**id).and_then(|l| l.caption.as_ref()).is_some_and(|m| Some(m.track) == tid))
        .map(|id| id.0)
        .collect();
    if ids.is_empty() { StyleTarget::Track } else { StyleTarget::Captions(ids) }
}

/// The key of the theme `target`'s words have in `track` (the first selected
/// caption's, for a selection with several), else the track's own.
pub(crate) fn target_theme(track: &Value, target: &StyleTarget) -> String {
    let own = track["theme"].as_str().unwrap_or("track").to_string();
    let blocks = track["blocks"].as_array().map_or(&[][..], Vec::as_slice);
    let found = match target {
        StyleTarget::Track => None,
        StyleTarget::Captions(ids) => blocks.iter().find(|b| b["layer"].as_u64().is_some_and(|l| ids.contains(&l))),
        StyleTarget::Words(w, _) => {
            let first = if w.is_array() { &w[0] } else { w };
            let at = first["from"].as_f64().unwrap_or(f64::NAN);
            let has = |b: &Value| {
                b["words"].as_array().is_some_and(|ws| ws.iter().any(|x| x["media"].get(0).and_then(Value::as_f64).is_some_and(|m| (m - at).abs() < 1e-6)))
            };
            blocks.iter().find(|b| b["source"] == first["source"] && has(b))
        }
    };
    found.and_then(|b| b["theme"].as_str()).map(str::to_string).unwrap_or(own)
}

/// Names shown as they are in every language (services, file formats).
pub(crate) const NAMES: [&str; 6] = ["TikTok", "Reels", "Shorts", "SRT", "VTT", "ASS"]; // ASS

/// `l` in the interface language (one of [`NAMES`] as it is).
pub(crate) fn label(l: &str) -> &str {
    if NAMES.contains(&l) { l } else { crate::i18n::tr(l) }
}

/// How the popover names the layers it was given.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Of {
    /// "Selected clips".
    #[default]
    Selection,
    /// "This clip".
    Clip,
    /// "This track".
    Track,
}

impl Of {
    fn parse(s: &str) -> Option<Of> {
        match s {
            "clip" => Some(Of::Clip),
            "selection" => Some(Of::Selection),
            "track" => Some(Of::Track),
            _ => None,
        }
    }
}

/// What the popover is opened for: a composition (`None`: the active one), the layers to caption
/// (empty: none given) or all of them.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Target {
    pub comp: Option<u64>,
    pub layers: Vec<u64>,
    pub of: Of,
    /// Every clip with sound.
    pub all: bool,
}

/// Whether `l` is a clip Auto Captions can listen to (as `captions.generate` picks them): footage
/// with sound that is present, not itself a caption.
pub(crate) fn layer_has_speech(project: &Project, l: &Layer) -> bool {
    l.caption.is_none()
        && l.switches.audio
        && matches!(&l.source, LayerSource::Footage { item } if matches!(project.item(*item).map(|i| &i.kind), Some(ItemKind::Footage(f)) if f.has_audio && !f.missing))
}

/// Whether `l` is a precomp / nested-sequence clip with sound, which Auto
/// Captions can't listen to (open it and caption inside).
pub(crate) fn precomp_has_sound(project: &Project, l: &Layer) -> bool {
    PRECOMP_SOUND_CHECKS.with(|c| c.set(c.get() + 1));
    effectcraft_engine::commands::captions::precomp_has_sound(project, l)
}

thread_local! {
    /// [`precomp_has_sound`]'s calls on this thread (it recurses through precomps).
    static PRECOMP_SOUND_CHECKS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// How many times this thread asked whether a precomp has sound (for tests: the
/// Layer view's rows ask only when their menu opens).
pub fn precomp_sound_checks() -> usize {
    PRECOMP_SOUND_CHECKS.with(std::cell::Cell::get)
}

/// Why Auto Captions can't caption `layers` of `comp` (empty: every clip):
/// none is a clip it listens to but one is a precomp with sound.
pub(crate) fn precomp_reason(project: &Project, comp: &Comp, layers: &[u64]) -> Option<&'static str> {
    let picked: Vec<&Layer> = comp.layers.iter().filter(|l| layers.is_empty() || layers.contains(&l.id.0)).collect();
    let speech = picked.iter().any(|l| layer_has_speech(project, l));
    (!speech && picked.iter().any(|l| precomp_has_sound(project, l))).then_some(effectcraft_engine::commands::captions::PRECOMP_SOUND)
}

/// `ids` and the layers linked to them (detached sound, groups), each once.
pub(crate) fn with_linked(comp: &Comp, ids: &[u64]) -> Vec<u64> {
    let links: Vec<u64> = ids.iter().filter_map(|id| comp.layers.iter().find(|l| l.id.0 == *id)).filter_map(|l| l.clip.as_ref()?.link).collect();
    let mut out: Vec<u64> = ids.to_vec();
    for l in &comp.layers {
        if !out.contains(&l.id.0) && l.clip.as_ref().and_then(|c| c.link).is_some_and(|k| links.contains(&k)) {
            out.push(l.id.0);
        }
    }
    out
}

/// The selected clips of the active composition that are not captions, with their linked sound;
/// empty without a selection.
pub(crate) fn selected_clips(app: &EffectcraftApp) -> Vec<u64> {
    let Some(comp) = app.session.active_comp() else { return vec![] };
    let sel: Vec<u64> = app.session.state.selected_layers.iter().filter(|id| comp.layer(**id).is_some_and(|l| l.caption.is_none())).map(|l| l.0).collect();
    with_linked(comp, &sel)
}

/// The Length (0 Long, 1 Short, 2 Single word) the popover starts at: the composition's caption
/// track's (Auto Captions resegments that track to the Length chosen: a default that differs
/// would reset it), without a track the composition's shape (vertical: Short).
pub(crate) fn default_length(comp: Option<&Comp>) -> usize {
    use effectcraft_project::captions::{Mode, SourceKey};
    let vertical = comp.is_some_and(|c| c.height > c.width);
    comp.and_then(|c| c.captions.as_ref()).and_then(|c| c.tracks.iter().find(|t| t.sources != [SourceKey::Mix])).map_or(usize::from(vertical), |t| {
        match t.mode {
            Mode::Long => 0,
            Mode::Short => 1,
            Mode::SingleWord => 2,
        }
    })
}

/// The popover's target for the parameters of `captions.generate` / `captions.openPopover`:
/// `comp`, `layers`, `scope` (`selected | all`) and `of`; with neither layers nor `scope: "all"`
/// the selected clips, else every clip with sound.
pub(crate) fn target_from(app: &EffectcraftApp, p: &Value) -> Target {
    let layers: Vec<u64> = p.get("layers").and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_u64).collect()).unwrap_or_default();
    let mut t = Target {
        comp: p.get("comp").and_then(Value::as_u64),
        layers,
        of: p.get("of").and_then(Value::as_str).and_then(Of::parse).unwrap_or_default(),
        all: p.get("scope").and_then(Value::as_str) == Some("all"),
    };
    if t.layers.is_empty() && !t.all {
        t.layers = selected_clips(app);
        t.of = Of::Selection;
        t.all = t.layers.is_empty();
    }
    t
}

/// Whether `params` name only what to caption (`comp`, `layers`, `scope`, `of`): a choice of
/// anything else (a mode, a model, `wait`, `caption: false` for Remove Filler Words'
/// transcription, ...) means the caller has made its choices and the command should run.
fn names_only_the_target(params: &Value) -> bool {
    params.as_object().is_none_or(|o| o.keys().all(|k| matches!(k.as_str(), "comp" | "layers" | "scope" | "of")))
}

/// `captions.generate` without choices (the menu rows, Alt+C, the Captions panel): opens the
/// popover instead of running. With any choice (a mode, a model, `wait`, `caption: false`, ...)
/// the command runs (agents, the panel's own buttons, Remove Filler Words).
pub(crate) fn route(app: &mut EffectcraftApp, ctx: &egui::Context, params: &Value) -> bool {
    if !names_only_the_target(params) || app.session.active_comp_id().is_none() {
        return false;
    }
    let target = target_from(app, params);
    popover::open(ctx, None, target);
    true
}

/// The frontend half of `captions.openPopover {comp?, layers?, scope?, of?}`.
pub(crate) fn open_from_params(app: &mut EffectcraftApp, ctx: &egui::Context, p: &Value) -> Result<Value, String> {
    if app.session.active_comp_id().is_none() && p.get("comp").and_then(Value::as_u64).and_then(|c| app.session.project.comp(ItemId(c))).is_none() {
        return Err("open a composition or sequence to caption it".into());
    }
    let target = target_from(app, p);
    popover::open(ctx, None, target);
    Ok(json!({"popover": "captions"}))
}

/// Home ▸ right-click a recent project ▸ Open and Add Captions: opens it (`file.openRecent`),
/// then the popover for the whole of its active composition. `Ok(false)`: the project did not
/// open yet (asking to save the open one first), so Home stays.
pub(crate) fn open_recent(app: &mut EffectcraftApp, ctx: &egui::Context, params: Value) -> Result<bool, String> {
    let r = crate::menus::invoke(app, ctx, "file.openRecent", params)?;
    if r.get("dialog").is_some() {
        return Ok(false);
    }
    if app.session.active_comp_id().is_some() {
        crate::menus::invoke(app, ctx, "captions.openPopover", json!({"scope": "all"}))?;
    }
    Ok(true)
}

/// Why there's nothing to translate in comp `cid` yet.
pub(crate) const NOTHING_TO_TRANSLATE: &str = "Caption the clips first";
/// What Translate to English does (its hover text).
pub(crate) const TRANSLATE_HINT: &str =
    "A second caption track above this one with the English words (needs the Translate to English add-on, a 3.1 GB download)";

/// The caption track Translate to English translates from the popover of comp
/// `cid` (its first track that isn't a translation), or why it can't run.
pub(crate) fn translate_source(project: &Project, cid: u64) -> Result<u64, &'static str> {
    use effectcraft_engine::project::captions::Task;
    let comp = project.comp(ItemId(cid)).ok_or(NOTHING_TO_TRANSLATE)?;
    let t = comp.captions.as_ref().and_then(|c| c.tracks.iter().find(|t| t.task == Task::Transcribe)).ok_or(NOTHING_TO_TRANSLATE)?;
    match effectcraft_engine::captions::translate::cannot_translate(project, comp, t) {
        Some(why) => Err(why),
        None => Ok(t.id),
    }
}

/// Translate to English on caption track `track` of comp `cid`, in the background.
/// When the model isn't downloaded the error says so and AI Add-ons opens on it (it is never
/// downloaded on its own).
pub(crate) fn translate(app: &mut EffectcraftApp, ctx: &egui::Context, cid: u64, track: u64) {
    if let Err(e) = crate::menus::invoke(app, ctx, "captions.translate", json!({"comp": cid, "track": track, "wait": false})) {
        if e.contains(effectcraft_engine::commands::captions::translate::NOT_DOWNLOADED) {
            crate::panels::addons::open(app, crate::panels::addons::Mode::Manager);
        }
        app.ui.status = e;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use effectcraft_engine::Session;

    fn comp_of(s: &Session) -> Comp {
        s.active_comp().cloned().expect("a composition")
    }

    /// The Length starts at the comp's caption track's; without a track, by the comp's shape
    /// (moved here from the form it used to be shown in).
    #[test]
    fn the_length_starts_at_the_tracks() {
        let mut s = Session::default();
        s.execute("project.setup", json!({"kind": "comp", "name": "Comp", "width": 64, "height": 36, "frameRate": 30, "duration": 10})).unwrap();
        assert_eq!(default_length(Some(&comp_of(&s))), 0, "a wide comp without captions: Long");
        s.execute("captions.addTrack", json!({"mode": "short"})).unwrap();
        assert_eq!(default_length(Some(&comp_of(&s))), 1, "the comp's Short track");
        assert_eq!(default_length(None), 0);
        let mut v = Session::default();
        v.execute("project.setup", json!({"kind": "comp", "name": "Tall", "width": 36, "height": 64, "frameRate": 30, "duration": 10})).unwrap();
        assert_eq!(default_length(Some(&comp_of(&v))), 1, "a vertical comp: Short");
    }

    #[test]
    fn layers_linked_to_a_clip_come_with_it() {
        let mut s = Session::default();
        s.execute("project.setup", json!({"kind": "comp", "name": "Comp", "width": 64, "height": 36, "frameRate": 30, "duration": 10})).unwrap();
        s.execute("layer.newSolid", json!({"color": "#ff0000", "width": 64, "height": 36})).unwrap();
        s.execute("layer.newSolid", json!({"color": "#00ff00", "width": 64, "height": 36})).unwrap();
        let mut c = comp_of(&s);
        let ids: Vec<u64> = c.layers.iter().map(|l| l.id.0).collect();
        assert_eq!(ids.len(), 2);
        assert_eq!(with_linked(&c, &ids[..1]), ids[..1], "unlinked: only itself");
        for l in &mut c.layers {
            l.clip = Some(effectcraft_engine::project::edit_sequence::ClipMeta { link: Some(7), ..Default::default() });
        }
        let mut got = with_linked(&c, &ids[..1]);
        got.sort_unstable();
        let mut want = ids.clone();
        want.sort_unstable();
        assert_eq!(got, want, "the linked clip joins");
    }

    /// The reasons Translate to English shows are the captions crate's
    /// `cannot_translate` strings, drawn through `tr(why)`: they are named here so the i18n
    /// guard (`every_row_is_used_by_a_converted_panel`) finds their rows' English in this panel.
    #[test]
    fn translate_shows_the_captions_crates_reasons() {
        use effectcraft_engine::project::captions::{Task, Transcript};
        const REASONS: [&str; 2] = ["the captions are already in English", "this track is already a translation"];
        let mut s = Session::default();
        s.execute("project.setup", json!({"kind": "comp", "name": "Comp", "width": 64, "height": 36, "frameRate": 30, "duration": 10})).unwrap();
        let cid = s.active_comp_id().expect("a composition");
        assert_eq!(translate_source(&s.project, cid.0), Err(NOTHING_TO_TRANSLATE), "no caption track yet");
        s.execute("captions.addTrack", json!({"mode": "short"})).unwrap();
        assert!(translate_source(&s.project, cid.0).is_ok(), "a track in an unknown language can be translated");
        s.edit("english mix", None, |p, _| {
            let caps = p.comp_mut(cid).and_then(|c| c.captions.as_mut()).expect("captions");
            caps.mix = Some(std::sync::Arc::new(Transcript { language: "en".into(), ..Default::default() }));
            Ok(())
        })
        .unwrap();
        assert_eq!(translate_source(&s.project, cid.0), Err(REASONS[0]));
        let comp = comp_of(&s);
        let mut t = comp.captions.as_ref().expect("captions").tracks[0].clone();
        t.task = Task::Translate;
        assert_eq!(effectcraft_engine::captions::translate::cannot_translate(&s.project, &comp, &t), Some(REASONS[1]));
    }

    #[test]
    fn the_panel_opens_on_the_transcript() {
        assert_eq!(Tab::default(), Tab::Transcript);
        assert_eq!(Tab::ALL.map(Tab::id), ["transcript", "style", "settings"]);
    }

    /// Remove Filler Words transcribes with `captions.generate {comp, caption: false, ...}`: that is
    /// a choice, so it runs; only a bare call (or one naming just the target) opens the popover.
    #[test]
    fn only_a_call_without_choices_opens_the_popover() {
        let mut s = Session::default();
        s.execute("project.setup", json!({"kind": "comp", "name": "Comp", "width": 64, "height": 36, "frameRate": 30, "duration": 10})).unwrap();
        let mut app = EffectcraftApp::new(s);
        let ctx = egui::Context::default();
        assert!(route(&mut app, &ctx, &json!({})));
        assert!(route(&mut app, &ctx, &Value::Null));
        assert!(route(&mut app, &ctx, &json!({"comp": 3, "scope": "all"})));
        assert!(route(&mut app, &ctx, &json!({"layers": [4], "of": "clip"})));
        assert!(!route(&mut app, &ctx, &json!({"comp": 3, "caption": false, "scope": "all"})), "Remove Filler Words' transcription");
        assert!(!route(&mut app, &ctx, &json!({"language": "ja"})));
        assert!(!route(&mut app, &ctx, &json!({"mode": "short"})));
        assert!(!route(&mut app, &ctx, &json!({"wait": false})));
    }

    #[test]
    fn a_solid_has_no_speech() {
        let mut s = Session::default();
        s.execute("project.setup", json!({"kind": "comp", "name": "Comp", "width": 64, "height": 36, "frameRate": 30, "duration": 10})).unwrap();
        s.execute("layer.newSolid", json!({"color": "#ff0000", "width": 64, "height": 36})).unwrap();
        let c = comp_of(&s);
        assert!(!layer_has_speech(&s.project, &c.layers[0]));
    }
}

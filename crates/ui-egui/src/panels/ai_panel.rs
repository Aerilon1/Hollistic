//! Hollistic: the AI Engine panel is gone; what is worth keeping of it is the folded
//! **Details for experts** section of Help ▸ AI Add-ons (`addons.rs`, Manager mode), drawn by
//! [`expert`]:
//! - **AI helper**: whether the AI helper uses the graphics card or the CPU, and why (the system
//!   check's wording, `effectcraft_aibridge::setup::system::card_unused`); the frame engine behind
//!   Smooth Motion ▸ AI (Restart, Open Log); the AI runtime section (`ai_runtime.rs`: Check
//!   runtime, the logs, the folders, the AI jobs GPU).
//! - **Memory**: the memory plan and Free GPU Memory (`ai_models.rs`), and the job queue with
//!   Cancel each (`ai_queue.rs`).
//! - **Models**: every model file with its state, size and download (`ai_models.rs`).
//! - **Defaults**: the settings saved as `ai.json`: the default upscaler (what Auto means in AI
//!   Upscale) and frame interpolation (model, fp16, ensemble, scene-cut guard, AI while scrubbing,
//!   unload after idle), with one Apply.
//! - **Disk caches**: what every disk cache holds, the total and the floors (`ai_storage.rs`).
//!
//! The module also keeps the AI watchers every frame runs ([`watch`], [`watch_jobs`]) and the
//! start-up install of the interpolator ([`install_from_config`]).
//!
//! Automation: the ids are the old panel's (`aiFrames.*`, `aiModels.*`, `aiMemory.*`,
//! `aiRuntime.*`) plus `aiExpert.helper`. While the section is folded it is laid out unseen
//! ([`expert_folded`]) and its ids sit on the `addons.expert` button, the label ending "(hidden:
//! …)": a click on such an id unfolds the section, and the same click again reaches the control.

use std::sync::atomic::{AtomicU64, Ordering};

use effectcraft_aibridge::{self as ai, AiSettings, State};
use effectcraft_engine::effects::ai_auto::AutoKind;
use egui::{Rect, RichText, UiBuilder};
use serde_json::Value;

use crate::EffectcraftApp;
use crate::theme::Tokens;

// The "AI runtime" section (the shared ML worker's state, the runtime check and the logs).
// Process code is native only.
#[cfg(not(target_arch = "wasm32"))]
#[path = "ai_runtime.rs"]
mod runtime_ui;

// The job queue.
#[path = "ai_queue.rs"]
mod queue_ui;

// The model table and the memory meter (also native only).
#[cfg(not(target_arch = "wasm32"))]
#[path = "ai_models.rs"]
mod models_ui;

// The disk caches.
#[path = "ai_storage.rs"]
mod storage_ui;

/// Load `ai.json` and install the interpolator (desktop start-up).
pub fn install_from_config(config: Option<&std::sync::Arc<dyn effectcraft_engine::config::ConfigStore>>) {
    ai::install(ai::parse_settings(config.and_then(|c| c.read("ai.json")).as_deref()));
}

/// Every frame: poll the model table's jobs (check, downloads, unload) even
/// when the panel isn't shown.
pub fn watch_jobs(ctx: &egui::Context) {
    super::cutout_tool::repaint(ctx);
    #[cfg(not(target_arch = "wasm32"))]
    models_ui::Models::background(ctx);
    #[cfg(target_arch = "wasm32")]
    let _ = ctx;
}

static SEEN: AtomicU64 = AtomicU64::new(0);

/// Test hook: [`watch`]'s watchers start as in a fresh process (nothing seen,
/// nothing to re-key). They are process-wide (the app has one session); in a test binary the next
/// test's app inherited what the last one hadn't re-keyed for yet: a mask a leftover Remove Background
/// decode stored as its turn ended was re-keyed by the next app up to 250 ms later (the cutout
/// watcher's throttle), inside the depth tests' "no render loop" windows.
#[doc(hidden)]
pub fn forget_seen() {
    for s in [&SEEN, &SEEN_PROCESSOR] {
        s.store(0, Ordering::SeqCst);
    }
    super::custom_fx_ui::forget_seen_cutout();
}

/// Every frame: when the interpolator's fingerprint moves (settings applied, the host failed),
/// cached viewer frames are keyed anew (a revision bump re-reads content keys) and a failure is
/// reported once.
pub fn watch(app: &mut EffectcraftApp) {
    watch_processor(app);
    super::custom_fx_ui::watch_cutout(app); // Remove Background's masks
    super::cutout_tool::watch(app); // Remove Background propagates after an edit
    super::audio_cache_ui::watch(app); // The processed-audio build job
    let f = effectcraft_engine::render::ai::fingerprint();
    let old = SEEN.swap(f, Ordering::SeqCst);
    if old == f || old == 0 {
        return;
    }
    if let State::Error(why) = ai::status().state {
        app.session.events.push(effectcraft_engine::Event::Toast {
            message: stopped_toast("AI frame blending stopped", &why, "AI frames hold the nearest frame and renders stop until it restarts"),
            error: true,
        });
    }
    app.session.bump();
}

/// Hollistic (12e): the toast of an AI backend that stopped: `what`, what happens meanwhile and,
/// when the reason is the AI helper or its set-up (no AI add-on), what to do in plain words; the
/// reason itself goes to the log. Another reason is shown as it is.
fn stopped_toast(what: &str, why: &str, meanwhile: &str) -> String {
    match effectcraft_engine::jobs::plain_ai_failure(None, why) {
        Some(plain) => {
            log::warn!("{what}: {why}");
            format!("{what}. {meanwhile}. {plain}")
        }
        None => format!("{what}: {why}. {meanwhile} (AI ▸ AI Add-ons… ▸ Details for experts)."),
    }
}

static SEEN_PROCESSOR: AtomicU64 = AtomicU64::new(0);

/// The same for the footage processor (Interpret Footage ▸ AI Processing):
/// its fingerprint moves when a frame fell back for a reason that may pass (a timeout, the worker
/// gone) or it stopped; viewer frames are keyed by content read once per revision, so without a
/// bump the fallback frames stayed in the viewer and the RAM preview until the next edit.
fn watch_processor(app: &mut EffectcraftApp) {
    let f = effectcraft_engine::render::ai::processor_fingerprint();
    let old = SEEN_PROCESSOR.swap(f, Ordering::SeqCst);
    if old == f || old == 0 {
        return;
    }
    #[cfg(not(target_arch = "wasm32"))]
    if let State::Error(why) = ai::process::status().state {
        app.session.events.push(effectcraft_engine::Event::Toast {
            message: stopped_toast("AI processing stopped", &why, "Media plays unprocessed until it restarts"),
            error: true,
        });
    }
    app.session.bump();
}

fn draft_id() -> egui::Id {
    egui::Id::unique("ai-panel-draft")
}

fn save(app: &EffectcraftApp, s: &AiSettings) -> Result<(), String> {
    let js = serde_json::to_string_pretty(s).map_err(|e| e.to_string())?;
    match app.session.config.as_ref() {
        Some(c) => c.write("ai.json", &js).map_err(|e| e.to_string()),
        None => Ok(()),
    }
}

/// A group's heading (D: the first one of a tab sits right under the tabs).
fn heading(ui: &mut egui::Ui, text: &str) {
    if ui.min_rect().height() > 1.0 {
        ui.add_space(12.0);
    }
    ui.label(RichText::new(text).strong().size(13.0));
    ui.add_space(2.0);
}

/// What the sections draw with, read once a frame.
struct Cx {
    st: ai::Status,
    installed: AiSettings,
    draft: AiSettings,
    #[cfg(not(target_arch = "wasm32"))]
    models: models_ui::Models,
    /// What the buttons asked for, run after the section is drawn, as their menu entries run.
    actions: Vec<(String, Value)>,
    /// The ML worker's line, polled once a frame (`None`: no worker runs).
    queue: Option<effectcraft_engine::render::ai::QueueView>,
}

impl Cx {
    fn begin(ui: &egui::Ui) -> Cx {
        let installed = ai::settings().unwrap_or_default();
        let draft: AiSettings = ui.data_mut(|d| d.get_temp(draft_id())).unwrap_or_else(|| installed.clone());
        Cx {
            st: ai::status(),
            installed,
            draft,
            // The worker's jobs (model check, downloads, unload) and the meter, polled once a frame.
            #[cfg(not(target_arch = "wasm32"))]
            models: models_ui::Models::begin(ui),
            actions: vec![],
            queue: effectcraft_engine::render::ai::worker_info().and_then(|w| w.queue_view()),
        }
    }

    /// Keep the draft and run what the buttons asked for.
    fn finish(mut self, app: &mut EffectcraftApp, ui: &egui::Ui) {
        ui.data_mut(|d| d.insert_temp(draft_id(), self.draft.clone()));
        let ctx = ui.ctx().clone();
        for (cmd, p) in std::mem::take(&mut self.actions) {
            if let Err(e) = crate::menus::invoke(app, &ctx, &cmd, p) {
                app.ui.status = e;
            }
        }
    }
}

/// The scope the section's widgets keep their state under (the same unfolded or laid out unseen).
fn scope() -> UiBuilder {
    UiBuilder::new().id_salt("ai-expert")
}

/// The Details for experts section, unfolded (in AI Add-ons' list).
pub fn expert(app: &mut EffectcraftApp, ui: &mut egui::Ui) {
    let mut cx = Cx::begin(ui);
    let every = if matches!(cx.st.state, State::Starting) { 250 } else { 1000 };
    ui.ctx().request_repaint_after(std::time::Duration::from_millis(every));
    ui.scope_builder(scope(), |ui| sections(app, ui, &mut cx));
    cx.finish(app, ui);
}

/// The section folded: laid out unseen (not painted, not clickable), its automation ids moved onto
/// `button` (the `addons.expert` toggle), so a click on one unfolds it.
pub fn expert_folded(app: &mut EffectcraftApp, ui: &mut egui::Ui, button: Rect) {
    let mut cx = Cx::begin(ui);
    let mark = app.auto.elements.len();
    let area = Rect::from_min_size(ui.max_rect().min, egui::vec2(ui.max_rect().width(), 4000.0));
    let mut hidden = ui.new_child(UiBuilder::new().max_rect(area).invisible());
    hidden.set_clip_rect(Rect::NOTHING);
    hidden.scope_builder(scope(), |ui| sections(app, ui, &mut cx));
    let laid: Vec<_> = app.auto.elements.drain(mark..).collect();
    for e in laid {
        if !app.auto.elements.iter().any(|x| x.id == e.id) {
            app.auto.add(&e.id, button, &format!("{} (hidden: click to show Details for experts)", e.label));
        }
    }
    // A hidden control can't be clicked: nothing to run, the draft is kept.
    cx.actions.clear();
    cx.finish(app, ui);
}

fn sections(app: &mut EffectcraftApp, ui: &mut egui::Ui, cx: &mut Cx) {
    heading(ui, "AI helper");
    helper_line(app, ui);
    engine_card(app, ui, cx);
    #[cfg(not(target_arch = "wasm32"))]
    {
        ui.add_space(4.0);
        runtime_ui::section(app, ui);
    }
    heading(ui, "Memory");
    #[cfg(not(target_arch = "wasm32"))]
    cx.models.memory(app, ui);
    let idle = match cx.installed.idle_secs {
        0 => "never".to_string(),
        s => format!("after {s} s idle"),
    };
    ui.label(small(&app.tokens, &format!("The frame model unloads {idle} (set in Defaults below).")));
    queue_ui::section(app, ui, cx.queue.as_ref(), &mut cx.actions);
    heading(ui, "Models");
    #[cfg(not(target_arch = "wasm32"))]
    cx.models.table(app, ui);
    #[cfg(target_arch = "wasm32")]
    ui.label(small(&app.tokens, "The AI models are managed by the desktop app."));
    defaults(app, ui, cx);
    heading(ui, "Disk caches");
    storage_ui::show(app, ui, cx);
}

/// What the AI helper runs on, in plain words: the graphics card, or the CPU and why (the system
/// check's wording). `host`: the helper's status and why it starts on the CPU (`None`: no helper
/// in this session); `adapter`: the window's graphics card (its name tells an NVIDIA card).
#[cfg(not(target_arch = "wasm32"))]
pub fn helper_text(host: Option<(&effectcraft_aibridge::worker::WorkerStatus, Option<&str>)>, adapter: Option<&str>) -> String {
    let Some((st, cpu_reason)) = host else { return "The AI helper isn't set up in this session.".into() };
    let card = adapter.filter(|a| a.to_ascii_uppercase().contains("NVIDIA"));
    match &st.hello {
        Some(h) if h.device != "cpu" => format!("The AI helper uses the graphics card ({}).", h.device.strip_prefix("cuda:").unwrap_or(&h.device)),
        Some(h) => {
            let why = match (card, cpu_reason) {
                (Some(c), _) => effectcraft_aibridge::setup::system::card_unused(c, h),
                (None, Some(r)) => format!("the AI runs on the CPU (slow): {r}"),
                (None, None) => "the AI runs on the CPU (slow): this PC has no NVIDIA graphics card".to_string(),
            };
            format!("The AI helper is running, but {why}.")
        }
        None => match cpu_reason {
            Some(r) => format!("The AI helper starts with the first AI task, on the CPU (slow): {r}."),
            None => "The AI helper starts with the first AI task.".into(),
        },
    }
}

fn helper_line(app: &mut EffectcraftApp, ui: &mut egui::Ui) {
    #[cfg(not(target_arch = "wasm32"))]
    let text = {
        let host = effectcraft_aibridge::worker::MlHost::global();
        let st = host.as_ref().map(|h| (h.status(), h.cpu_reason()));
        helper_text(st.as_ref().map(|(s, r)| (s, r.as_deref())), app.session.window_adapter.as_deref())
    };
    #[cfg(target_arch = "wasm32")]
    let text = "The AI helper runs in the desktop app.".to_string();
    let r = ui.add(egui::Label::new(RichText::new(&text).color(app.tokens.text)).wrap());
    app.auto.add("aiExpert.helper", r.rect, &text);
    ui.add_space(4.0);
}

fn small(t: &Tokens, s: &str) -> RichText {
    RichText::new(s).size(11.5).color(t.text_dim)
}

/// A control's one-line hint, under it (`indent`: past a checkbox's box).
fn hint(ui: &mut egui::Ui, t: &Tokens, text: &str, indent: bool) {
    let left = if indent { ui.spacing().icon_width + ui.spacing().icon_spacing } else { 0.0 };
    egui::Frame::NONE.inner_margin(egui::Margin { left: left as i8, top: -2, ..Default::default() }).show(ui, |ui| {
        ui.label(small(t, text));
    });
    ui.add_space(5.0);
}

/// The Defaults: the default upscaler, then the frame interpolation settings
/// with one Apply.
fn defaults(app: &mut EffectcraftApp, ui: &mut egui::Ui, cx: &mut Cx) {
    heading(ui, "Defaults");
    auto_defaults(app, ui, cx);
    retime_settings(app, ui, cx);
}

/// A model's line in a Defaults combo: ✓ installed, not installed, or installed by hand.
fn default_entry(label: &str, state: Option<&crate::panels::auto_choice::OptState>) -> String {
    use crate::panels::auto_choice::OptState;
    match state {
        Some(OptState::Installed) => format!("{label}  ✓"),
        Some(OptState::Download) => format!("{label}  (not installed)"),
        Some(OptState::Manual { .. }) => format!("{label}  (install by hand)"),
        Some(OptState::Unknown) | None => label.to_string(),
    }
}

/// Default upscaler (what an Auto model choice means).
fn auto_defaults(app: &mut EffectcraftApp, ui: &mut egui::Ui, cx: &mut Cx) {
    use crate::panels::auto_choice;
    let t = app.tokens;
    heading(ui, "Upscale");
    let draft = &mut cx.draft;
    // Upscaler.
    // The listed upscalers (`ai_process::listed`), and the saved default whatever it is.
    let ids: Vec<&str> =
        crate::panels::ai_process::UPSCALERS.iter().map(|m| m.0).filter(|m| crate::panels::ai_process::listed(m) || *m == draft.default_upscaler).collect();
    let opts = auto_choice::options(AutoKind::Upscale, &ids);
    ui.horizontal(|ui| {
        ui.label("Default upscaler");
        let r = craft_ui::ComboBox::from_id_salt("ai-default-upscaler")
            .selected_text(auto_choice::label_of(AutoKind::Upscale, &draft.default_upscaler))
            .width(ui.available_width().min(240.0))
            .show_ui(ui, |ui| {
                for (k, id) in ids.iter().enumerate() {
                    let text = default_entry(&auto_choice::label_of(AutoKind::Upscale, id), opts.get(k).map(|o| &o.state));
                    ui.selectable_value(&mut draft.default_upscaler, id.to_string(), text);
                }
            });
        app.auto.add("aiFrames.defaults.upscaler", r.response.rect, &auto_choice::label_of(AutoKind::Upscale, &draft.default_upscaler));
    });
    hint(ui, &t, "What Auto means in AI Upscale", false);
}

/// The frame engine's state, Restart and Open Log.
fn engine_card(app: &mut EffectcraftApp, ui: &mut egui::Ui, cx: &mut Cx) {
    let t = app.tokens;
    egui::Frame::new().fill(t.row_alt).corner_radius(t.radius).inner_margin(8.0).show(ui, |ui| {
        ui.set_width(ui.available_width());
        let st = &cx.st;
        let (label, color) = match &st.state {
            State::Off => ("Off: AI frames hold the nearest frame; renders using them stop".to_string(), t.text_dim),
            State::Idle => ("Idle: starts with the first AI frame".to_string(), t.text_dim),
            State::Starting => ("Starting the frame engine…".to_string(), t.text),
            State::Ready => (format!("Frame engine ready · {}", st.device), t.text),
            State::Error(e) => (format!("Stopped: {e}"), t.danger),
        };
        let r = ui.label(RichText::new(&label).color(color));
        app.auto.add("aiFrames.status", r.rect, &label);
        // The export that ran and ONNX Runtime.
        if !st.runtime.is_empty() || !st.model.is_empty() {
            let model = if st.model.is_empty() { String::new() } else { format!("{} on {} · ", st.model, st.provider) };
            ui.label(small(&t, &format!("{model}{}", st.runtime)));
        }
        ui.label(small(&t, &format!("{} made · {} held at cuts · {} failed · last {:.0} ms", st.frames, st.cuts, st.fallbacks, st.last_ms)))
            .on_hover_text("Frames interpolated, pairs held at a scene cut, frames that failed (they hold the nearest frame; a render stops)");
        if !st.last_error.is_empty() {
            ui.label(RichText::new(format!("Last error: {}", st.last_error)).size(11.5).color(t.danger));
        }
        ui.add_space(2.0);
        ui.horizontal(|ui| {
            let r = ui.button("Restart").on_hover_text("Start over (after an error); the model loads again with the next AI frame");
            app.auto.add("aiFrames.restart", r.rect, "Restart");
            if r.clicked() {
                ai::install(cx.installed.clone());
            }
            let r = ui.button("Open Log");
            app.auto.add("aiFrames.openLog", r.rect, "Open Log");
            if r.clicked() && st.log.is_file() {
                crate::open_path::open_path(&st.log);
            }
        });
    });
}

/// The `ai.json` settings with the panel's one Apply.
fn retime_settings(app: &mut EffectcraftApp, ui: &mut egui::Ui, cx: &mut Cx) {
    let t = app.tokens;
    heading(ui, "Frame interpolation (Smooth Motion ▸ AI)");
    let draft = &mut cx.draft;
    let r = ui.checkbox(&mut draft.enabled, "Use the AI model");
    app.auto.add("aiFrames.enabled", r.rect, "Use AI");
    hint(ui, &t, "Off: AI frames hold the nearest frame; renders using them stop", true);
    // Which interpolation models have an export installed.
    #[cfg(not(target_arch = "wasm32"))]
    let have = cx.models.interp_installed();
    #[cfg(target_arch = "wasm32")]
    let have: Vec<String> = vec![];
    ui.horizontal(|ui| {
        ui.label("Model");
        // Models by name (RIFE 4.25).
        let r = craft_ui::ComboBox::from_id_salt("ai-model").selected_text(ai::model_label(&draft.model)).show_ui(ui, |ui| {
            for m in ai::MODELS {
                let name = ai::model_label(m);
                let txt = if have.iter().any(|h| h == m) { format!("{name}  ✓") } else { format!("{name}  (not installed)") };
                ui.selectable_value(&mut draft.model, m.to_string(), txt);
            }
        });
        app.auto.add("aiFrames.model", r.response.rect, "Model");
    });
    hint(ui, &t, "✓ installed · others download in Models above", false);
    crate::panels::addons::feature(app, ui, crate::panels::addons::interpolation_component(&draft.model), "aiFrames");
    let r = ui.checkbox(&mut draft.half, "Half precision (fp16)").on_hover_text("UHD always runs fp32 at half scale");
    app.auto.add("aiFrames.half", r.rect, "Half precision");
    hint(ui, &t, "Faster, same look", true);
    let r = ui.checkbox(&mut draft.ensemble, "Ensemble");
    app.auto.add("aiFrames.ensemble", r.rect, "Ensemble");
    hint(ui, &t, "Both directions, averaged: slower, steadier", true);
    // Ensemble needs an ensemble export of the model; without one the frame engine runs
    // the plain export (`vision::interp::choose`), so say so instead of changing nothing.
    #[cfg(not(target_arch = "wasm32"))]
    if draft.ensemble && !cx.models.interp_ensemble_installed().contains(&draft.model) {
        let text = format!("Not installed for {}: runs without (Models above)", draft.model);
        let left = ui.spacing().icon_width + ui.spacing().icon_spacing;
        let r = egui::Frame::NONE
            .inner_margin(egui::Margin { left: left as i8, top: -2, ..Default::default() })
            .show(ui, |ui| ui.label(RichText::new(&text).size(11.5).color(t.warning)))
            .inner;
        ui.add_space(5.0);
        app.auto.add("aiFrames.ensembleMissing", r.rect, &text);
    }
    ui.horizontal(|ui| {
        ui.label("Scene-cut guard");
        let r = ui
            .add(egui::Slider::new(&mut draft.cut_threshold, 0.0..=1.0).step_by(0.01))
            .on_hover_text("Pairs more different than this hold the nearest frame instead of morphing across a cut");
        app.auto.add("aiFrames.cutThreshold", r.rect, "Scene-cut guard");
    });
    hint(ui, &t, "Holds instead of morphing across a cut · 0 = off", false);
    let r = ui.checkbox(&mut draft.scrub, "AI while scrubbing");
    app.auto.add("aiFrames.scrub", r.rect, "AI while scrubbing");
    hint(ui, &t, "Off: scrubbing uses Frame Mix; previews use AI", true);
    ui.horizontal(|ui| {
        ui.label("Unload after idle");
        let r = ui.add(egui::DragValue::new(&mut draft.idle_secs).range(0..=86_400).suffix(" s"));
        app.auto.add("aiFrames.idleSecs", r.rect, "Unload after idle");
    });
    hint(ui, &t, "Frees video memory when unused · 0 = never", false);
    let changed = cx.draft != cx.installed;
    ui.add_space(2.0);
    ui.horizontal(|ui| {
        let r =
            ui.add_enabled(changed, egui::Button::new("Apply")).on_hover_text("Saves these settings and restarts the frame engine (AI frames are made again)");
        app.auto.add("aiFrames.apply", r.rect, "Apply");
        if r.clicked() {
            if let Err(e) = save(app, &cx.draft) {
                app.session.toast(format!("Could not save ai.json: {e}"));
            }
            ai::install(cx.draft.clone());
            // Auto resolves with the new defaults.
            ai::defaults::refresh();
        }
        let r = ui.add_enabled(changed, egui::Button::new("Revert"));
        app.auto.add("aiFrames.revert", r.rect, "Revert");
        if r.clicked() {
            cx.draft = cx.installed.clone();
        }
        if changed {
            let r = ui.label(RichText::new("● Unsaved changes").size(11.5).color(t.warning));
            app.auto.add("aiFrames.unsaved", r.rect, "Unsaved changes");
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A processor whose fingerprint the test moves.
    struct Moving(AtomicU64);

    impl effectcraft_engine::render::ai::FrameProcessor for Moving {
        fn fingerprint(&self) -> u64 {
            self.0.load(Ordering::SeqCst)
        }
        fn process(
            &self,
            _: u64,
            _: &[effectcraft_engine::project::FrameProcess],
            _: &effectcraft_engine::raster::Image,
        ) -> Option<effectcraft_engine::raster::Image> {
            None
        }
    }

    /// The helper's line says the graphics card, or the CPU and why: the card the window
    /// uses when it is an NVIDIA one (the system check's wording), else the helper's own reason.
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn the_helper_line_says_card_or_cpu_and_why() {
        use effectcraft_aibridge::worker::WorkerStatus;
        assert_eq!(helper_text(None, None), "The AI helper isn't set up in this session.");
        let idle = WorkerStatus::default();
        assert_eq!(helper_text(Some((&idle, None)), None), "The AI helper starts with the first AI task.");
        assert!(
            helper_text(Some((&idle, Some("the graphics card's AI files are missing"))), None)
                .ends_with("on the CPU (slow): the graphics card's AI files are missing.")
        );
        let hello = |device: &str| effectcraft_ml_protocol::HelloReply { device: device.into(), cuda_build: true, ..Default::default() };
        let gpu = WorkerStatus { hello: Some(hello("cuda:NVIDIA GeForce GTX 1660")), ..WorkerStatus::default() };
        assert_eq!(helper_text(Some((&gpu, None)), None), "The AI helper uses the graphics card (NVIDIA GeForce GTX 1660).");
        let cpu = WorkerStatus { hello: Some(hello("cpu")), ..WorkerStatus::default() };
        let t = helper_text(Some((&cpu, None)), Some("NVIDIA GeForce GTX 1660"));
        assert!(t.starts_with("The AI helper is running, but the AI runs on the CPU (slow), not on the NVIDIA GeForce GTX 1660:"), "{t}");
        assert_eq!(
            helper_text(Some((&cpu, None)), Some("AMD Radeon")),
            "The AI helper is running, but the AI runs on the CPU (slow): this PC has no NVIDIA graphics card."
        );
    }

    /// A move of the footage processor's fingerprint (a fallback) bumps the
    /// revision, so the viewer keys its frames anew (else the fallback frames stay cached).
    #[test]
    fn a_processor_fallback_rekeys_the_viewer() {
        let mut app = EffectcraftApp::new(effectcraft_engine::Session::default());
        let p = std::sync::Arc::new(Moving(AtomicU64::new(5)));
        effectcraft_engine::render::ai::set_processor(Some(p.clone()));
        watch_processor(&mut app);
        let r0 = app.session.revision;
        watch_processor(&mut app);
        assert_eq!(app.session.revision, r0, "no move: no bump");
        // (Other tests' app frames watch too: a move one of them saw first is moved again.)
        for k in 6..20 {
            p.0.store(k, Ordering::SeqCst);
            watch_processor(&mut app);
            if app.session.revision > r0 {
                break;
            }
        }
        assert!(app.session.revision > r0);
        effectcraft_engine::render::ai::set_processor(None);
    }
}

//! File ▸ Clip Properties ▸ AI Processing…: the dialog for a footage item's AI
//! processing chain (`footage.setAiProcessing`): restoration steps in order. Footage upscale is the
//! layer effect, not a step here. With Preview on, every change applies at once (one undo step,
//! merged) so the viewer shows it; Cancel takes it back. Without Preview, OK applies the chain once.
//!
//! Restoration methods: the weight-free filters (CAS, line darkening and
//! thinning) always run; the restoration models need an installed export (the ML worker runs
//! them) and are marked "not installed" otherwise (they can't be added; a chain that has one
//! falls back to the frame as it is). Steps a project already has (set by an agent or a later
//! version) stay in the list with their order, and can be moved or removed.
//!
//! Automation ids: `dialog.aiProcess.upscale`, `dialog.aiProcess.factor`,
//! `dialog.aiProcess.preview`, `dialog.aiProcess.restore.<n>.up` / `.down` / `.remove`,
//! `dialog.aiProcess.addRestore`,
//! `dialog.aiProcess.ok`, `dialog.aiProcess.cancel`.

use egui::{Color32, vec2};
use serde_json::{Value, json};

use effectcraft_engine::project::{FrameProcess, ItemKind};

use crate::i18n::tr;
use crate::theme::Tokens;
use crate::{Dialog, EffectcraftApp};

/// Restoration methods the dialog lists: (method, label, model). the
/// weight-free filters (`effectcraft_effects::ai_filters::FILTERS`, always available) and the
/// ML worker's restoration models (`ai_filters::MODELS` = `RESTORE_MODELS`, available when
/// their export is installed).
pub const RESTORE_METHODS: &[(&str, &str, bool)] = &[
    ("cas", "Sharpen (CAS)", false),
    ("linedarken", "Darken lines", false),
    ("linethin", "Thin lines", false),
    ("scunet", "Denoise (SCUNet)", true),
    ("dpir", "Deblock (DRUNet)", true),
    ("nafnet", "Deblur (NAFNet)", true),
    ("real-plksr", "JPEG artefacts (RealPLKSR)", true),
    ("anime1080fixer", "Animation clean-up (Anime1080Fixer)", true),
    ("gater3", "Animation artefacts (GateR v3)", true),
    ("deepdeband", "Deband (deepDeband)", true),
    ("deh264_real", "H.264 artefacts (RealPLKSR)", true),
    ("deh264_span", "H.264 artefacts (SPAN)", true),
    ("hurrdeblur", "Deblur (HurrDeblur)", true),
    ("dehalo", "Dehalo", true),
    ("restormer_defocus", "Deblur, out of focus · Best (Restormer)", true),
];

/// Whether model or method `m` is offered in the menus (not a retired model: those
/// stay in [`RESTORE_METHODS`] and [`UPSCALERS`] only to name an old project's step).
pub fn offered(m: &str) -> bool {
    !effectcraft_ml_protocol::retired_model(m)
}

/// Models and filters that still work but are no longer listed for a new
/// choice: VHS 2×, both Animation SD upscalers and RealViformer (too heavy for 6 GB cards), and the
/// animation line filters (Darken / Thin lines). A step or an effect already set to one keeps it.
pub const HIDDEN: &[&str] = &["vhs2hd", "anisd_realplksr", "anisd_span", "realviformer", "linedarken", "linethin"];

/// Whether model or method `m` is listed for a new choice: [`offered`] and not [`HIDDEN`].
pub fn listed(m: &str) -> bool {
    offered(m) && !HIDDEN.contains(&m)
}

/// Whether restoration `method` runs here: a weight-free filter, or a model
/// in `installed`.
pub fn restore_available(method: &str, installed: &[String]) -> bool {
    RESTORE_METHODS.iter().any(|(m, _, model)| *m == method && (!model || installed.iter().any(|i| i == method)))
}

/// Upscaler labels by model.
/// The Best / Fast picks appended; SPAN, CUGAN, RTMoSR and AnimeSR are retired
/// ([`offered`]).
pub const UPSCALERS: &[(&str, &str)] = &[
    ("compact", "Compact (fast, animation)"),
    ("span", "SPAN"),
    ("cugan", "CUGAN"),
    ("rtmosr", "RTMoSR"),
    ("animesr", "AnimeSR (temporal)"),
    ("public_realplksr", "Live action 2× · Best (RealPLKSR)"),
    ("bhi_realplksr", "Live action 4× · Best (RealPLKSR 4×)"),
    ("animesharp4", "Animation HD 2× · Best (AnimeSharpV4)"),
    ("anisd_realplksr", "Animation SD 2× · Best (AniSD RealPLKSR)"),
    ("vhs2hd", "VHS 2× (VHS2HD)"),
    ("liveaction_span", "Live action 2× · Fast (LiveAction SPAN)"),
    ("anisd_span", "Animation SD 2× · Fast (AniSD SPAN)"),
    // temporal: here frame by frame (the first-frame step); AI Upscale carries its
    // state from frame to frame.
    ("realviformer", "Live action 4× · Temporal (RealViformer)"),
    // Classic (no AI): no model, runs without the ML worker.
    effectcraft_engine::effects::ai_upscale::CLASSIC,
];

/// Upscaler `m` can run: Classic (no AI) always, a model when its export is in
/// `installed`.
pub fn upscaler_ready(m: &str, installed: &[String]) -> bool {
    effectcraft_engine::effects::ai_upscale::is_classic_id(m) || installed.iter().any(|i| i == m)
}

/// The dialog's state.
#[derive(Clone, Debug, Default)]
pub struct Draft {
    pub items: Vec<u64>,
    /// What the items had when the dialog opened.
    pub original: Vec<FrameProcess>,
    /// Each item's chain when the dialog opened (Cancel puts them back).
    pub originals: Vec<(u64, Vec<FrameProcess>)>,
    /// The restoration steps, in order.
    pub restores: Vec<FrameProcess>,
    pub preview: bool,
    /// Merge key of this opening's preview edits (`Some` once one was applied).
    pub applied: Option<String>,
    /// Restoration models with an installed export.
    pub restore_installed: Vec<String>,
    /// Shown above the settings: the footage and its size.
    pub title: String,
    pub size: (u32, u32),
}

impl Draft {
    /// The chain the dialog describes: restoration steps.
    pub fn chain(&self) -> Vec<FrameProcess> {
        self.restores.clone()
    }
}

static OPENINGS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// The menu row (and `footage.setAiProcessing` without a chain) opens the dialog on the
/// selected footage. Returns whether it opened.
pub fn route(app: &mut EffectcraftApp, id: &str, params: &Value) -> Result<bool, String> {
    if id != "footage.setAiProcessing" || params.get("chain").is_some() {
        return Ok(false);
    }
    open(app, params)?;
    Ok(true)
}

pub fn open(app: &mut EffectcraftApp, params: &Value) -> Result<(), String> {
    let items = effectcraft_engine::commands::ai_process::target_items(&app.session, params);
    let first = items.first().copied().ok_or("select footage (or a layer of it) first")?;
    let it = app.session.project.item(first).ok_or("the footage is gone")?;
    let ItemKind::Footage(f) = &it.kind else { return Err("not footage".into()) };
    let original = f.ai.clone();
    let mut restores = vec![];
    for s in &original {
        match s {
            FrameProcess::Upscale { .. } => {}
            r => restores.push(r.clone()),
        }
    }
    let title = if items.len() == 1 { it.name.clone() } else { format!("{} and {} more", it.name, items.len() - 1) };
    #[cfg(not(target_arch = "wasm32"))]
    let hosted = effectcraft_aibridge::worker::MlHost::global().map(|h| h.runtime().clone());
    #[cfg(target_arch = "wasm32")] // (no AI process runs in a browser)
    let hosted = None;
    let runtime = hosted.unwrap_or_else(|| {
        let config = app.session.config.as_ref().and_then(|c| c.dir());
        effectcraft_aibridge::runtime::Runtime::locate(config.as_deref())
    });
    let restore_installed = effectcraft_aibridge::runtime::restore_models_installed(&runtime);
    let originals = items
        .iter()
        .filter_map(|i| match app.session.project.item(*i).map(|x| &x.kind) {
            Some(ItemKind::Footage(f)) => Some((i.0, f.ai.clone())),
            _ => None,
        })
        .collect();
    app.dialog_state.ai_process = Draft {
        items: items.iter().map(|i| i.0).collect(),
        originals,
        original,
        restores,
        preview: false,
        applied: None,
        restore_installed,
        title,
        size: (f.width, f.height),
    };
    app.dialog = Some(Dialog::AiProcessing);
    Ok(())
}

/// Run the command with the dialog's chain (`merge`: fold into this opening's step).
fn apply(app: &mut EffectcraftApp, merge: Option<&str>) -> Result<(), String> {
    let d = &app.dialog_state.ai_process;
    let mut p = json!({"items": d.items, "chain": serde_json::to_value(d.chain()).unwrap_or_default()});
    if let Some(m) = merge {
        p["merge"] = json!(m);
    }
    app.session.execute("footage.setAiProcessing", p).map(|_| ()).map_err(|e| e.to_string())
}

/// A change in the dialog: applied at once with Preview on.
pub fn changed(app: &mut EffectcraftApp) {
    if !app.dialog_state.ai_process.preview {
        return;
    }
    let key =
        app.dialog_state.ai_process.applied.clone().unwrap_or_else(|| format!("ai-process-{}", OPENINGS.fetch_add(1, std::sync::atomic::Ordering::Relaxed)));
    match apply(app, Some(&key)) {
        Ok(()) => app.dialog_state.ai_process.applied = Some(key),
        Err(e) => app.ui.status = e,
    }
}

/// OK: the chain applied (one undo step with what Preview applied).
pub fn ok(app: &mut EffectcraftApp) {
    let d = &app.dialog_state.ai_process;
    let orig_live: Vec<&FrameProcess> = d.original.iter().filter(|s| !matches!(s, FrameProcess::Upscale { .. })).collect();
    let cur = d.chain();
    let unchanged = d.applied.is_none() && cur.len() == orig_live.len() && cur.iter().zip(orig_live).all(|(a, b)| a == b);
    if !unchanged {
        let key = d.applied.clone();
        if let Err(e) = apply(app, key.as_deref()) {
            app.ui.status = e;
        }
    }
    app.dialog = None;
}

/// Cancel: what Preview applied is undone. only Preview's own step: it is
/// undone when it is the last one (a preview that changed nothing made no step, and an edit made
/// since must stay); items still showing the preview then get their chains back (one step).
pub fn cancel(app: &mut EffectcraftApp) {
    if let Some(key) = app.dialog_state.ai_process.applied.take() {
        if app.session.history.merge_key.as_deref() == Some(key.as_str())
            && let Err(e) = app.session.execute("edit.undo", json!({}))
        {
            app.ui.status = e.to_string();
        }
        let back = format!("{key}-cancel");
        for (item, chain) in app.dialog_state.ai_process.originals.clone() {
            let now = match app.session.project.item(effectcraft_engine::project::ItemId(item)).map(|x| &x.kind) {
                Some(ItemKind::Footage(f)) => &f.ai,
                _ => continue,
            };
            if *now != chain {
                let p = json!({"items": [item], "chain": serde_json::to_value(&chain).unwrap_or_default(), "merge": back});
                if let Err(e) = app.session.execute("footage.setAiProcessing", p) {
                    app.ui.status = e.to_string();
                }
            }
        }
    }
    app.dialog = None;
}

pub fn show(app: &mut EffectcraftApp, ctx: &egui::Context, t: &Tokens) {
    let mut d = app.dialog_state.ai_process.clone();
    let (mut ok_, mut cancel_, mut change) = (false, false, false);
    let mut regs: Vec<(String, egui::Rect, String)> = vec![];
    super::dialogs::modal(ctx, "AI Processing", vec2(520.0, 500.0 + 30.0 * d.restores.len() as f32), t, |ui| {
        let (w, h) = d.size;
        ui.label(egui::RichText::new(format!("{} — {w}×{h}", d.title)).color(t.tab_text_active));
        ui.add_space(8.0);
        // Restoration, in order.
        ui.label(egui::RichText::new(tr("Restoration (in order)")).strong());
        let mut action: Option<(usize, i32)> = None;
        if d.restores.is_empty() {
            ui.label(egui::RichText::new(tr("None")).color(t.text_dim));
        }
        for (i, s) in d.restores.iter().enumerate() {
            ui.horizontal(|ui| {
                let method = match s {
                    FrameProcess::Restore { method, .. } => method.clone(),
                    other => other.label(),
                };
                let known = RESTORE_METHODS.iter().any(|(m, ..)| *m == method);
                let available = restore_available(&method, &d.restore_installed);
                let name = RESTORE_METHODS.iter().find(|(m, ..)| *m == method).map_or(method.clone(), |(_, l, _)| l.to_string());
                let note = match (known, available) {
                    (_, true) => "",
                    (true, false) => " (not installed: the chain falls back)",
                    (false, _) => " (unknown: skipped)",
                };
                ui.label(format!("{}. {name}{note}", i + 1));
                for (id, text, delta) in [("up", "↑", -1), ("down", "↓", 1), ("remove", "Remove", 0)] {
                    let r = ui.small_button(text);
                    regs.push((format!("dialog.aiProcess.restore.{i}.{id}"), r.rect, text.into()));
                    if r.clicked() {
                        action = Some((i, delta));
                    }
                }
            });
        }
        if let Some((i, delta)) = action {
            match delta {
                0 => {
                    d.restores.remove(i);
                }
                _ => {
                    let j = i as i64 + delta as i64;
                    if j >= 0 && (j as usize) < d.restores.len() {
                        d.restores.swap(i, j as usize);
                    }
                }
            }
            change = true;
        }
        let r = craft_ui::ComboBox::from_id_salt("ai-process-add")
            .selected_text(tr("Add restoration…"))
            .width(240.0)
            .show_ui(ui, |ui| {
                for (m, l, _) in RESTORE_METHODS.iter().filter(|r| listed(r.0)) {
                    let available = restore_available(m, &d.restore_installed);
                    let text = if available { l.to_string() } else { format!("{l} (not installed)") };
                    if ui.add_enabled(available, egui::Button::selectable(false, text)).clicked() {
                        d.restores.push(FrameProcess::Restore { method: m.to_string(), params: Default::default() });
                        change = true;
                    }
                }
            })
            .response;
        regs.push(("dialog.aiProcess.addRestore".into(), r.rect, "Add restoration".into()));
        ui.add_space(12.0);
        ui.label(egui::RichText::new(format!("{w}×{h} pixels.")).color(t.text_dim));
        ui.add_space(8.0);
        let r = ui.checkbox(&mut d.preview, tr("Preview"));
        regs.push(("dialog.aiProcess.preview".into(), r.rect, "Preview".into()));
        if r.changed() && d.preview {
            change = true;
        }
        ui.add_space(14.0);
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let b = ui.add(egui::Button::new(egui::RichText::new(tr("   OK   ")).color(Color32::WHITE)).fill(t.accent));
            regs.push(("dialog.aiProcess.ok".into(), b.rect, "OK".into()));
            if b.clicked() {
                ok_ = true;
            }
            let c = ui.button(tr("Cancel"));
            regs.push(("dialog.aiProcess.cancel".into(), c.rect, "Cancel".into()));
            if c.clicked() {
                cancel_ = true;
            }
        });
    });
    for (id, r, l) in regs {
        app.auto.add(&id, r, &l);
    }
    app.dialog_state.ai_process = d;
    if change {
        changed(app);
    }
    if ok_ || (!ctx.egui_wants_keyboard_input() && ctx.input(|i| i.key_pressed(egui::Key::Enter))) {
        ok(app);
    } else if cancel_ || ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
        cancel(app);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use effectcraft_engine::project::{Footage, FootageKind, ItemId, LayerSource, build};

    fn app() -> (EffectcraftApp, egui::Context, ItemId) {
        let ctx = egui::Context::default();
        let mut app = EffectcraftApp::new(effectcraft_engine::Session::default());
        crate::theme::install(&ctx, &app.tokens, crate::i18n::language(&app));
        app.session.execute("comp.new", json!({"name": "Main", "width": 64, "height": 36, "frameRate": 24, "duration": 2})).unwrap();
        let cid = app.session.active_comp_id().unwrap();
        let item = app
            .session
            .edit("clip", None, |p, _| {
                let f = Footage {
                    path: "clip.mov".into(),
                    kind: FootageKind::Video,
                    width: 64,
                    height: 36,
                    has_video: true,
                    duration: effectcraft_engine::time::Tick::from_seconds_f64(2.0),
                    ..Default::default()
                };
                let item = p.add_item("clip", effectcraft_engine::color::Label::Aqua, None, ItemKind::Footage(f));
                let comp = p.comp(cid).unwrap().clone();
                let l = build::layer(p, &comp, "clip", LayerSource::Footage { item }, (64, 36), None);
                p.comp_mut(cid).unwrap().layers.insert(0, l);
                Ok(item)
            })
            .unwrap();
        app.session.execute("project.select", json!({"items": [item.0]})).unwrap();
        (app, ctx, item)
    }

    fn frame(app: &mut EffectcraftApp, ctx: &egui::Context) {
        ctx.run_ui(Default::default(), |ui| {
            app.auto.begin_frame();
            crate::panels::dialogs::show(app, ui.ctx());
        })
        .textures_delta
        .clear();
    }

    fn chain(app: &EffectcraftApp, item: ItemId) -> Vec<FrameProcess> {
        match &app.session.project.item(item).unwrap().kind {
            ItemKind::Footage(f) => f.ai.clone(),
            _ => vec![],
        }
    }

    /// The menu row opens the dialog on the selected footage with its widgets; OK applies the
    /// chain in one undo step; agents with a chain run the command directly.
    #[test]
    fn the_menu_opens_the_dialog_and_ok_applies_the_chain() {
        let (mut app, ctx, item) = app();
        let r = crate::menus::invoke(&mut app, &ctx, "footage.setAiProcessing", json!({})).unwrap();
        assert_eq!(r, json!({"dialog": "aiProcessing"}));
        assert_eq!(app.dialog, Some(Dialog::AiProcessing));
        assert_eq!(app.dialog_state.ai_process.items, [item.0]);
        frame(&mut app, &ctx);
        for id in ["dialog.aiProcess.preview", "dialog.aiProcess.addRestore", "dialog.aiProcess.ok", "dialog.aiProcess.cancel"] {
            assert!(app.auto.find(id).is_some(), "{id}");
        }
        let steps = app.session.history.undo.len();
        app.dialog_state.ai_process.restores.push(FrameProcess::Restore { method: "cas".into(), params: Default::default() });
        ok(&mut app);
        assert!(app.dialog.is_none());
        assert!(matches!(chain(&app, item).as_slice(), [FrameProcess::Restore { method, .. }] if method == "cas"));
        assert_eq!(app.session.history.undo.len(), steps + 1);
        // Opening again shows the chain; OK without changes adds no step.
        open(&mut app, &json!({})).unwrap();
        assert_eq!(app.dialog_state.ai_process.restores.len(), 1);
        ok(&mut app);
        assert_eq!(app.session.history.undo.len(), steps + 1);
        // With a chain, the command runs without the dialog.
        crate::menus::invoke(&mut app, &ctx, "footage.setAiProcessing", json!({"item": item.0, "chain": []})).unwrap();
        assert!(app.dialog.is_none() && chain(&app, item).is_empty());
    }

    /// Preview applies every change at once in one merged step; Cancel takes it back.
    #[test]
    fn preview_applies_at_once_and_cancel_takes_it_back() {
        let (mut app, ctx, item) = app();
        open(&mut app, &json!({})).unwrap();
        let steps = app.session.history.undo.len();
        app.dialog_state.ai_process.preview = true;
        for method in ["denoise", "deband"] {
            app.dialog_state.ai_process.restores = vec![FrameProcess::Restore { method: method.into(), params: Default::default() }];
            changed(&mut app);
        }
        assert!(matches!(chain(&app, item).as_slice(), [FrameProcess::Restore { method, .. }] if method == "deband"));
        assert_eq!(app.session.history.undo.len(), steps + 1);
        cancel(&mut app);
        assert!(chain(&app, item).is_empty() && app.dialog.is_none());
        assert_eq!(app.session.history.undo.len(), steps);
        // Previewed then OK: still one step.
        open(&mut app, &json!({})).unwrap();
        app.dialog_state.ai_process.preview = true;
        app.dialog_state.ai_process.restores = vec![FrameProcess::Restore { method: "denoise".into(), params: Default::default() }];
        changed(&mut app);
        app.dialog_state.ai_process.restores = vec![FrameProcess::Restore { method: "cas".into(), params: Default::default() }];
        ok(&mut app);
        assert_eq!(chain(&app, item).len(), 1);
        assert_eq!(app.session.history.undo.len(), steps + 1);
        let _ = ctx;
    }

    /// Restoration steps keep their order and can be moved; none is available yet.
    #[test]
    fn restoration_steps_keep_their_order() {
        let (mut app, ctx, item) = app();
        let c =
            json!([{"kind": "restore", "method": "denoise"}, {"kind": "restore", "method": "deband"}, {"kind": "upscale", "model": "compact", "factor": 2}]);
        app.session.execute("footage.setAiProcessing", json!({"item": item.0, "chain": c})).unwrap();
        open(&mut app, &json!({})).unwrap();
        assert_eq!(app.dialog_state.ai_process.restores.len(), 2);
        frame(&mut app, &ctx);
        for id in ["dialog.aiProcess.restore.0.down", "dialog.aiProcess.restore.1.up", "dialog.aiProcess.restore.1.remove"] {
            assert!(app.auto.find(id).is_some(), "{id}");
        }
        app.dialog_state.ai_process.restores.swap(0, 1);
        ok(&mut app);
        assert!(
            matches!(chain(&app, item).as_slice(), [FrameProcess::Restore { method: a, .. }, FrameProcess::Restore { method: b, .. }] if a == "deband" && b == "denoise")
        );
    }

    /// The upscalers listed for a new choice are §2's (Auto aside: Compact, Live action Best
    /// 2× and 4×, Animation HD, Live action Fast, Classic); the line filters aren't listed, CAS is.
    #[test]
    fn the_hidden_models_are_not_listed() {
        let shown: Vec<&str> = UPSCALERS.iter().map(|u| u.0).filter(|m| listed(m)).collect();
        assert_eq!(shown, ["compact", "public_realplksr", "bhi_realplksr", "animesharp4", "liveaction_span", "classic"]);
        assert!(listed("cas") && !listed("linedarken") && !listed("linethin"));
        assert!(HIDDEN.iter().all(|m| offered(m)), "hidden, not retired: they still run");
    }

    /// The dialog lists every restoration method (the weight-free filters
    /// and the ML worker's models, in the effects' order); filters are always available, models
    /// only with an installed export; adding one puts it before the upscaler.
    #[test]
    fn the_dialog_lists_the_restoration_methods() {
        let ids: Vec<&str> = RESTORE_METHODS.iter().map(|(m, ..)| *m).collect();
        let filters = effectcraft_engine::effects::ai_filters::FILTERS.iter().map(|(m, _)| *m);
        let models = effectcraft_engine::effects::ai_filters::MODELS.iter().map(|(m, _)| *m);
        // The menu's (offered) ones are the effect's; the retired ones stay listed
        // only to name an old step.
        let shown: Vec<&str> = ids.iter().copied().filter(|m| offered(m)).collect();
        // HurrDeblur is last in the effect (append-only popup) but in RESTORE_MODELS order here.
        let mut shown_sorted = shown.clone();
        shown_sorted.sort_unstable();
        let mut want: Vec<&str> = filters.chain(models).collect();
        want.sort_unstable();
        assert_eq!(shown_sorted, want);
        assert_eq!(&ids[3..], effectcraft_ml_protocol::RESTORE_MODELS);
        assert!(RESTORE_METHODS.iter().all(|(m, _, model)| *model == effectcraft_ml_protocol::RESTORE_MODELS.contains(m)));
        let none: Vec<String> = vec![];
        assert!(restore_available("cas", &none) && restore_available("linethin", &none));
        assert!(!restore_available("scunet", &none));
        assert!(restore_available("scunet", &["scunet".to_string()]));
        assert!(!restore_available("denoise", &none));
        // The dialog shows the steps and the Add menu.
        let (mut app, ctx, item) = app();
        open(&mut app, &json!({})).unwrap();
        app.dialog_state.ai_process.restores.push(FrameProcess::Restore { method: "cas".into(), params: Default::default() });
        frame(&mut app, &ctx);
        assert!(app.auto.find("dialog.aiProcess.restore.0.remove").is_some());
        ok(&mut app);
        assert!(matches!(chain(&app, item).as_slice(), [FrameProcess::Restore { method, .. }] if method == "cas"));
    }

    /// Cancel undoes only Preview's own edits: not an edit made before the
    /// dialog when Preview changed nothing, nor one made while it was open (the items get their
    /// own chains back instead).
    #[test]
    fn cancel_undoes_only_the_previews_own_edits() {
        let (mut app, _ctx, item) = app();
        let comp = || json!({"name": "Other", "width": 8, "height": 8, "duration": 1});
        app.session.execute("comp.new", comp()).unwrap();
        let comps = |app: &EffectcraftApp| app.session.project.items.values().filter(|i| matches!(i.kind, ItemKind::Comp(_))).count();
        let n = comps(&app);
        app.session.execute("project.select", json!({"items": [item.0]})).unwrap();
        // Preview on with the chain as it is: no step, and Cancel undoes nothing.
        open(&mut app, &json!({})).unwrap();
        app.dialog_state.ai_process.preview = true;
        changed(&mut app);
        cancel(&mut app);
        assert_eq!(comps(&app), n, "the edit before the dialog stays");
        // An edit while the dialog is open (an agent): it stays, and the clip's chain comes back.
        let two = [FrameProcess::Restore { method: "cas".into(), params: Default::default() }];
        app.session.execute("footage.setAiProcessing", json!({"item": item.0, "chain": two})).unwrap();
        open(&mut app, &json!({})).unwrap();
        app.dialog_state.ai_process.preview = true;
        app.dialog_state.ai_process.restores = vec![FrameProcess::Restore { method: "denoise".into(), params: Default::default() }];
        changed(&mut app);
        app.session.execute("comp.new", comp()).unwrap();
        cancel(&mut app);
        assert_eq!(comps(&app), n + 1, "the edit made meanwhile stays");
        assert_eq!(chain(&app, item), two);
    }

    #[test]
    fn without_footage_the_dialog_does_not_open() {
        let ctx = egui::Context::default();
        let mut app = EffectcraftApp::new(effectcraft_engine::Session::default());
        assert!(crate::menus::invoke(&mut app, &ctx, "footage.setAiProcessing", json!({})).is_err());
        assert!(app.dialog.is_none());
    }

    #[test]
    fn legacy_upscale_step_on_footage_makes_no_undo_step_on_ok() {
        let (mut app, _ctx, item) = app();
        if let Some(ItemKind::Footage(f)) = std::sync::Arc::make_mut(&mut app.session.project).item_mut(item).map(|i| &mut i.kind) {
            f.ai = vec![FrameProcess::Upscale { model: "compact".into(), factor: 2 }];
        }
        let steps = app.session.history.undo.len();
        open(&mut app, &json!({})).unwrap();
        ok(&mut app);
        assert!(app.dialog.is_none());
        assert_eq!(app.session.history.undo.len(), steps, "OK without edits must not push an undo step");
    }
}

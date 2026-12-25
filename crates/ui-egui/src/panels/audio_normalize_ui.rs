//! Layer ▸ Audio ▸ Normalize Audio...: the dialog for `audio.normalize` (each
//! selected clip measured on its own and its Audio Levels shifted to a loudness or peak target;
//! one undo step when the measurement finishes). Without parameters the menu row opens it, with
//! parameters the command runs as it is. Every drawn string goes through `tr()` (this file is in
//! `i18n::ui::tests::CONVERTED`).
//!
//! Automation ids: `dialog.normalize.mode` (`.loudness`, `.peak`), `dialog.normalize.target`
//! (`.0` … for the presets), `dialog.normalize.ceiling`, `dialog.normalize.truePeak`, `dialog.normalize.together`,
//! `dialog.normalize.ok`, `dialog.normalize.cancel`.

use egui::{Color32, vec2};
use serde_json::{Value, json};

use crate::i18n::{tr, tr_args};
use crate::theme::Tokens;
use crate::{Dialog, EffectcraftApp};

/// Loudness targets offered as buttons (LUFS): streaming, a quieter streaming level, EBU R128 and
/// ATSC A/85 broadcast.
pub const LOUDNESS_TARGETS: [f64; 4] = [-14.0, -16.0, -23.0, -24.0];
/// Peak targets offered as buttons (dB).
pub const PEAK_TARGETS: [f64; 2] = [-1.0, -3.0];

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Mode {
    #[default]
    Loudness,
    Peak,
}

impl Mode {
    /// The target a mode starts at.
    pub fn default_target(self) -> f64 {
        match self {
            Mode::Loudness => -16.0,
            Mode::Peak => -1.0,
        }
    }
    fn id(self) -> &'static str {
        match self {
            Mode::Loudness => "loudness",
            Mode::Peak => "peak",
        }
    }
}

/// The dialog's state.
#[derive(Clone, Debug)]
pub struct Draft {
    pub mode: Mode,
    pub target: f64,
    /// The true-peak ceiling of loudness mode (dBTP).
    pub ceiling: f64,
    /// Peak mode: the true peak instead of the sample peak.
    pub true_peak: bool,
    pub comp: u64,
    /// The clips (layer ids) the selection held when the dialog opened.
    pub layers: Vec<u64>,
    /// Measure the clips as one programme and give them one gain.
    pub together: bool,
}

impl Default for Draft {
    fn default() -> Draft {
        Draft { mode: Mode::Loudness, target: Mode::Loudness.default_target(), ceiling: -1.0, true_peak: true, comp: 0, layers: vec![], together: false }
    }
}

impl Draft {
    /// The command's parameters.
    pub fn params(&self) -> Value {
        json!({
            "comp": self.comp,
            "layers": self.layers,
            "mode": self.mode.id(),
            "target": self.target,
            "ceiling": self.ceiling,
            "truePeak": self.true_peak,
            "together": self.together,
        })
    }
}

/// The layer plays sound: footage with an audio stream (or a precomp) and its audio switch on.
fn has_sound(project: &effectcraft_engine::project::Project, l: &effectcraft_engine::project::Layer) -> bool {
    use effectcraft_engine::project::ItemKind;
    l.switches.audio
        && l.source
            .item()
            .and_then(|i| project.item(i))
            .is_some_and(|it| matches!(&it.kind, ItemKind::Footage(f) if f.has_audio) || matches!(it.kind, ItemKind::Comp(_)))
}

/// Whether `layers` (more than one) all play the same footage item: the cut pieces
/// of one take, which want one gain.
fn together_by_default(session: &effectcraft_engine::Session, layers: &[u64]) -> bool {
    let Some(comp) = session.active_comp() else { return false };
    let mut items = layers.iter().map(|id| comp.layer(effectcraft_engine::project::LayerId(*id)).and_then(|l| l.source.item()));
    let first = items.next().flatten();
    layers.len() > 1 && first.is_some() && items.all(|i| i == first)
}

/// A preset button's label: the number and what it is for (as the Export dialog's).
fn preset_label(mode: Mode, v: f64) -> String {
    let what = match (mode, v as i32) {
        (Mode::Loudness, -14) => " (Streaming / TikTok / YouTube)",
        (Mode::Loudness, -16) => " (Podcast)",
        (Mode::Loudness, -23) => " (Broadcast, EBU R128)",
        (Mode::Loudness, -24) => " (US broadcast, ATSC A/85)",
        _ => "",
    };
    let unit = if mode == Mode::Loudness { " LUFS" } else { " dB" };
    format!("{v:.0}{unit}{}", tr(what))
}

/// The menu row (and `audio.normalize` without parameters) opens the dialog on the selection.
pub fn route(app: &mut EffectcraftApp, id: &str, params: &Value) -> Result<bool, String> {
    // The audio commands' one route line: `audio.duck` opens its dialog too.
    if super::audio_duck_ui::route(app, id, params)? {
        return Ok(true);
    }
    if id != "audio.normalize" || params.as_object().is_some_and(|o| !o.is_empty()) {
        return Ok(false);
    }
    open(app)?;
    Ok(true)
}

/// The name `menus::invoke` reports for the dialog [`route`] opened.
pub fn opened(app: &EffectcraftApp) -> &'static str {
    if app.dialog == Some(Dialog::DuckAudio) { "duckAudio" } else { "normalizeAudio" }
}

pub fn open(app: &mut EffectcraftApp) -> Result<(), String> {
    let cid = app.session.active_comp_id().ok_or("open a composition first")?;
    // Only clips with sound count (a selection of 54 clips may hold 13 with audio).
    let layers: Vec<u64> = app
        .session
        .active_comp()
        .map(|c| app.session.state.selected_layers.iter().filter(|id| c.layer(**id).is_some_and(|l| has_sound(&app.session.project, l))).map(|l| l.0).collect())
        .unwrap_or_default();
    if layers.is_empty() {
        return Err("select the clips to normalize first".into());
    }
    // The pieces of one take (every clip from one footage item) are measured together.
    let together = together_by_default(&app.session, &layers);
    app.dialog_state.audio_normalize = Draft { comp: cid.0, layers, together, ..Draft::default() };
    app.dialog = Some(Dialog::NormalizeAudio);
    Ok(())
}

/// OK: `audio.normalize` with the dialog's settings; it measures in the background and edits the
/// levels as one undo step when it finishes (the Progress panel and a toast say how it went).
pub fn ok(app: &mut EffectcraftApp) {
    let p = app.dialog_state.audio_normalize.params();
    app.ui.status = match app.session.execute("audio.normalize", p) {
        Ok(_) => tr("Normalizing audio...").to_string(),
        Err(e) => e.to_string(),
    };
    app.dialog = None;
}

pub fn show(app: &mut EffectcraftApp, ctx: &egui::Context, t: &Tokens) {
    let mut d = app.dialog_state.audio_normalize.clone();
    let (mut ok_, mut cancel_) = (false, false);
    let mut regs: Vec<(String, egui::Rect, String)> = vec![];
    super::dialogs::modal(ctx, "Normalize Audio", vec2(480.0, 360.0), t, |ui| {
        ui.label(egui::RichText::new(tr_args("Selected clips: {}", &[&d.layers.len()])).color(t.tab_text_active));
        ui.add_space(8.0);
        let r = ui
            .horizontal(|ui| {
                for (m, text) in [(Mode::Loudness, tr("Loudness (LUFS)")), (Mode::Peak, tr("Peak"))] {
                    let r = ui.radio(d.mode == m, text);
                    regs.push((format!("dialog.normalize.mode.{}", m.id()), r.rect, text.to_string()));
                    if r.clicked() && d.mode != m {
                        d.mode = m;
                        d.target = m.default_target();
                    }
                }
            })
            .response;
        regs.push(("dialog.normalize.mode".into(), r.rect, "Mode".into()));
        ui.add_space(8.0);
        ui.label(egui::RichText::new(tr("Target")).strong());
        let (presets, unit): (&[f64], &str) = match d.mode {
            Mode::Loudness => (&LOUDNESS_TARGETS, " LUFS"),
            Mode::Peak => (&PEAK_TARGETS, " dB"),
        };
        ui.horizontal_wrapped(|ui| {
            for (i, v) in presets.iter().enumerate() {
                let text = preset_label(d.mode, *v);
                let r = ui.selectable_label((d.target - v).abs() < 1e-9, text.clone());
                regs.push((format!("dialog.normalize.target.{i}"), r.rect, text));
                if r.clicked() {
                    d.target = *v;
                }
            }
            let r = ui.add(egui::DragValue::new(&mut d.target).range(-70.0..=0.0).speed(0.1).max_decimals(1).suffix(unit));
            regs.push(("dialog.normalize.target".into(), r.rect, "Target".into()));
        });
        ui.add_space(6.0);
        match d.mode {
            Mode::Loudness => {
                let dbtp = " dBTP";
                ui.horizontal(|ui| {
                    ui.label(tr("True-peak ceiling"));
                    let r = ui.add(egui::DragValue::new(&mut d.ceiling).range(-30.0..=0.0).speed(0.1).max_decimals(1).suffix(dbtp));
                    regs.push(("dialog.normalize.ceiling".into(), r.rect, "True-peak ceiling".into()));
                });
                ui.label(egui::RichText::new(tr("A loud, spiky clip stops below its target rather than pass the ceiling.")).small().color(t.text_dim));
            }
            Mode::Peak => {
                let r = ui.checkbox(&mut d.true_peak, tr("Measure the true peak (otherwise the sample peak)"));
                regs.push(("dialog.normalize.truePeak".into(), r.rect, "True peak".into()));
            }
        }
        if d.layers.len() > 1 {
            ui.add_space(6.0);
            let r = ui.checkbox(&mut d.together, tr("Measure the selected clips together"));
            regs.push(("dialog.normalize.together".into(), r.rect, "Together".into()));
        }
        ui.add_space(8.0);
        // The note says what the Together box does.
        let note = if d.together && d.layers.len() > 1 {
            tr(
                "The selected clips are measured together, as they play, and all their Audio Levels change by the same difference. Track volume and export settings are not part of the measurement. One undo step.",
            )
        } else {
            tr(
                "Each clip is measured on its own, as it plays, and its Audio Levels change by the difference. Track volume and export settings are not part of the measurement. One undo step.",
            )
        };
        let r = ui.label(egui::RichText::new(note).small().color(t.text_dim));
        regs.push(("dialog.normalize.note".into(), r.rect, note.to_string()));
        ui.add_space(14.0);
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let b = ui.add(egui::Button::new(egui::RichText::new(tr("   OK   ")).color(Color32::WHITE)).fill(t.accent));
            regs.push(("dialog.normalize.ok".into(), b.rect, "OK".into()));
            if b.clicked() {
                ok_ = true;
            }
            let c = ui.button(tr("Cancel"));
            regs.push(("dialog.normalize.cancel".into(), c.rect, "Cancel".into()));
            if c.clicked() {
                cancel_ = true;
            }
        });
    });
    for (id, r, l) in regs {
        app.auto.add(&id, r, &l);
    }
    app.dialog_state.audio_normalize = d;
    if ok_ || (!ctx.egui_wants_keyboard_input() && ctx.input(|i| i.key_pressed(egui::Key::Enter))) {
        ok(app);
    } else if cancel_ || ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
        app.dialog = None;
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use effectcraft_engine::project::{Footage, FootageKind, ItemId, ItemKind};
    use effectcraft_render::{FootageSource, Image};

    /// A 997 Hz sine, the same in both channels.
    struct Hum(f32);
    impl FootageSource for Hum {
        fn frame(&self, _: ItemId, _: &Footage, _: effectcraft_engine::time::Tick) -> Option<Arc<Image>> {
            None
        }
        fn audio(&self, _: ItemId, _: &Footage, start: effectcraft_engine::time::Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
            let t0 = start.seconds();
            Some(
                (0..frames)
                    .flat_map(|i| {
                        let v = self.0 * (std::f64::consts::TAU * 997.0 * (t0 + i as f64 / f64::from(rate))).sin() as f32;
                        [v, v]
                    })
                    .collect(),
            )
        }
    }

    /// An app whose comp holds two clips of a −10 dBFS tone, the first one selected.
    fn app() -> (EffectcraftApp, egui::Context, Vec<u64>) {
        let ctx = egui::Context::default();
        let mut session = effectcraft_engine::Session { footage: Arc::new(Hum(0.316)), ..Default::default() };
        session.execute("comp.new", json!({"name": "Main", "width": 64, "height": 48, "frameRate": 10, "duration": 4})).unwrap();
        let f = Footage {
            path: "hum.wav".into(),
            kind: FootageKind::Audio,
            frame_rate: effectcraft_engine::time::FrameRate::new(10, 1),
            duration: effectcraft_engine::time::Tick::from_seconds_f64(8.0),
            has_audio: true,
            loop_count: 1,
            ..Default::default()
        };
        let item = Arc::make_mut(&mut session.project).add_item("Hum", effectcraft_engine::color::Label::SeaFoam, None, ItemKind::Footage(f));
        for _ in 0..2 {
            session.execute("layer.addItem", json!({"item": item.0})).unwrap();
        }
        let ids: Vec<u64> = session.active_comp().unwrap().layers.iter().map(|l| l.id.0).collect();
        session.execute("layer.select", json!({"layers": [ids[0]]})).unwrap();
        let mut app = EffectcraftApp::new(session);
        crate::theme::install(&ctx, &app.tokens, crate::i18n::language(&app));
        app.session.drain_events();
        (app, ctx, ids)
    }

    fn frame(app: &mut EffectcraftApp, ctx: &egui::Context) {
        ctx.run_ui(Default::default(), |ui| {
            app.auto.begin_frame();
            crate::panels::dialogs::show(app, ui.ctx());
        })
        .textures_delta
        .clear();
    }

    fn level(app: &EffectcraftApp, id: u64) -> f64 {
        let l = app.session.active_comp().and_then(|c| c.layer(effectcraft_engine::project::LayerId(id))).unwrap();
        match l.props.prop("audio/levels").map(|p| p.value.clone()) {
            Some(effectcraft_engine::keyframe::Value::Vec2(v)) => v[0],
            other => panic!("{other:?}"),
        }
    }

    /// The menu row opens the dialog with its widgets; Peak -1 and OK change the selected clip's
    /// levels in one undo step (and not the other clip's); Cancel changes nothing; with parameters
    /// the command runs without the dialog.
    #[test]
    fn the_menu_opens_the_dialog_and_ok_normalizes_in_one_step() {
        let (mut app, ctx, ids) = app();
        let r = crate::menus::invoke(&mut app, &ctx, "audio.normalize", json!({})).unwrap();
        assert_eq!(r, json!({"dialog": "normalizeAudio"}));
        assert_eq!(app.dialog, Some(Dialog::NormalizeAudio));
        frame(&mut app, &ctx);
        for id in [
            "dialog.normalize.mode",
            "dialog.normalize.mode.loudness",
            "dialog.normalize.mode.peak",
            "dialog.normalize.target",
            "dialog.normalize.target.0",
            "dialog.normalize.ceiling",
            "dialog.normalize.ok",
            "dialog.normalize.cancel",
        ] {
            assert!(app.auto.find(id).is_some(), "{id}");
        }
        // Cancel: nothing changes.
        app.dialog = None;
        assert_eq!(level(&app, ids[0]), 0.0);
        // Peak -1: the tone peaks at -10 dBFS, so the levels rise by 9 dB.
        open(&mut app).unwrap();
        assert_eq!(app.dialog_state.audio_normalize.layers, vec![ids[0]]);
        app.dialog_state.audio_normalize.mode = Mode::Peak;
        app.dialog_state.audio_normalize.target = PEAK_TARGETS[0];
        // Two frames: `find` also sees the frame before (the loudness one, with its ceiling).
        frame(&mut app, &ctx);
        frame(&mut app, &ctx);
        assert!(app.auto.find("dialog.normalize.truePeak").is_some() && app.auto.find("dialog.normalize.ceiling").is_none());
        let steps = app.session.history.undo.len();
        ok(&mut app);
        assert!(app.dialog.is_none());
        app.session.execute("jobs.wait", json!({})).unwrap();
        assert_eq!(app.session.history.undo.len(), steps + 1);
        assert!((level(&app, ids[0]) - 9.0).abs() < 0.2, "{}", level(&app, ids[0]));
        assert_eq!(level(&app, ids[1]), 0.0, "the unselected clip stays");
        app.session.execute("edit.undo", json!({})).unwrap();
        assert_eq!(level(&app, ids[0]), 0.0);
        // With parameters, no dialog.
        crate::menus::invoke(&mut app, &ctx, "audio.normalize", json!({"layers": [ids[1]], "mode": "loudness", "target": -23.0, "wait": true})).unwrap();
        assert!(app.dialog.is_none());
        assert!((level(&app, ids[1]) + 13.0).abs() < 0.3, "{}", level(&app, ids[1]));
    }

    /// The dialog counts only the selected clips that have sound, and names its presets.
    #[test]
    fn it_counts_clips_with_sound_and_names_the_presets() {
        let (mut app, _ctx, ids) = app();
        // A clip without sound (a solid) joins the selection.
        app.session.execute("layer.newSolid", json!({"name": "S", "color": [1, 0, 0]})).ok();
        let solid = app.session.active_comp().unwrap().layers.iter().map(|l| l.id.0).find(|i| !ids.contains(i));
        let mut sel = vec![ids[0], ids[1]];
        sel.extend(solid);
        app.session.execute("layer.select", json!({"layers": sel})).unwrap();
        open(&mut app).unwrap();
        assert_eq!(app.dialog_state.audio_normalize.layers, vec![ids[0], ids[1]], "the solid is not counted");
        assert_eq!(preset_label(Mode::Loudness, -14.0), "-14 LUFS (Streaming / TikTok / YouTube)");
        assert_eq!(preset_label(Mode::Loudness, -16.0), "-16 LUFS (Podcast)");
        assert_eq!(preset_label(Mode::Peak, -1.0), "-1 dB");
    }

    /// Pieces of one footage item start measured together (the checkbox is on and
    /// the command gets `together`); a selection from two items, or one clip, does not.
    #[test]
    fn the_pieces_of_one_take_start_measured_together() {
        let (mut app, ctx, ids) = app();
        app.session.execute("layer.select", json!({"layers": [ids[0], ids[1]]})).unwrap();
        open(&mut app).unwrap();
        assert!(app.dialog_state.audio_normalize.together);
        assert_eq!(app.dialog_state.audio_normalize.params()["together"], json!(true));
        frame(&mut app, &ctx);
        assert!(app.auto.find("dialog.normalize.together").is_some());
        // A second footage item among them: per clip.
        let f = Footage { path: "other.wav".into(), kind: FootageKind::Audio, has_audio: true, loop_count: 1, ..Default::default() };
        let other = Arc::make_mut(&mut app.session.project).add_item("Other", effectcraft_engine::color::Label::SeaFoam, None, ItemKind::Footage(f));
        app.session.execute("layer.addItem", json!({"item": other.0})).unwrap();
        let mixed: Vec<u64> = app.session.active_comp().unwrap().layers.iter().map(|l| l.id.0).collect();
        app.session.execute("layer.select", json!({"layers": mixed})).unwrap();
        open(&mut app).unwrap();
        assert!(!app.dialog_state.audio_normalize.together);
        // One clip: nothing to measure together.
        app.session.execute("layer.select", json!({"layers": [ids[0]]})).unwrap();
        open(&mut app).unwrap();
        assert!(!app.dialog_state.audio_normalize.together);
    }

    /// The dialog's note says what the checkbox does: measured together, or
    /// each clip on its own.
    #[test]
    fn the_note_follows_the_together_box() {
        let (mut app, ctx, ids) = app();
        app.session.execute("layer.select", json!({"layers": [ids[0], ids[1]]})).unwrap();
        open(&mut app).unwrap();
        let note = |app: &mut EffectcraftApp| {
            // Two frames: `find` also sees the frame before.
            frame(app, &ctx);
            frame(app, &ctx);
            app.auto.find("dialog.normalize.note").map(|e| e.label.clone()).unwrap_or_default()
        };
        assert!(note(&mut app).contains("measured together"), "{}", note(&mut app));
        app.dialog_state.audio_normalize.together = false;
        assert!(note(&mut app).starts_with("Each clip is measured on its own"), "{}", note(&mut app));
    }

    #[test]
    fn switching_the_mode_resets_the_target_and_params_carry_the_draft() {
        let mut d = Draft::default();
        assert_eq!((d.mode, d.target), (Mode::Loudness, -16.0));
        d.layers = vec![3, 4];
        d.comp = 9;
        let p = d.params();
        assert_eq!(p["mode"], json!("loudness"));
        assert_eq!(p["layers"], json!([3, 4]));
        assert_eq!(Mode::Peak.default_target(), -1.0);
        assert_eq!(Mode::Peak.id(), "peak");
    }

    #[test]
    fn without_a_selection_or_a_comp_the_dialog_does_not_open() {
        let (mut app, ctx, _) = app();
        app.session.state.selected_layers.clear();
        assert!(crate::menus::invoke(&mut app, &ctx, "audio.normalize", json!({})).is_err());
        assert!(app.dialog.is_none());
        let ctx = egui::Context::default();
        let mut empty = EffectcraftApp::new(effectcraft_engine::Session::default());
        assert!(crate::menus::invoke(&mut empty, &ctx, "audio.normalize", json!({})).is_err());
    }
}

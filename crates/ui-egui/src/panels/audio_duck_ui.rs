//! Composition ▸ Sequence ▸ Duck Music Under Dialogue...: the dialog for
//! `audio.duck` (Auto Duck on the music track's bus, listening to the dialogue track's bus; one undo
//! step). Without parameters the menu row opens it (routed through the
//! `audio_normalize_ui::route`), with parameters the command runs as it is. Every drawn string goes
//! through `tr()` (this file is in `i18n::ui::tests::CONVERTED`).
//!
//! Automation ids: `dialog.duck.music`, `dialog.duck.dialogue` (`.<n>` for each track's button),
//! `dialog.duck.amount`, `dialog.duck.ok`, `dialog.duck.cancel`.

use egui::{Color32, vec2};
use serde_json::{Value, json};

use crate::i18n::tr;
use crate::theme::Tokens;
use crate::{Dialog, EffectcraftApp};

/// The dialog's state.
#[derive(Clone, Debug)]
pub struct Draft {
    pub comp: u64,
    /// The sequence's audio track names, A1 first.
    pub tracks: Vec<String>,
    /// The track to duck (0-based).
    pub music: u16,
    /// The track it listens to.
    pub dialogue: u16,
    /// dB (−48 … 0).
    pub amount: f64,
}

impl Default for Draft {
    fn default() -> Draft {
        Draft { comp: 0, tracks: vec![], music: 1, dialogue: 0, amount: -12.0 }
    }
}

impl Draft {
    /// The command's parameters.
    pub fn params(&self) -> Value {
        json!({"comp": self.comp, "track": self.music, "key": self.dialogue, "amount": self.amount})
    }
    /// OK needs two different tracks.
    pub fn valid(&self) -> bool {
        self.music != self.dialogue && usize::from(self.music.max(self.dialogue)) < self.tracks.len()
    }
}

/// The menu row (`audio.duck` without parameters) opens the dialog.
pub fn route(app: &mut EffectcraftApp, id: &str, params: &Value) -> Result<bool, String> {
    if id != "audio.duck" || params.as_object().is_some_and(|o| !o.is_empty()) {
        return Ok(false);
    }
    open(app)?;
    Ok(true)
}

/// Open the dialog on the active sequence: the selected clip's track is the dialogue, the track of the
/// longest clip the music (`duck_default_lanes`; without either: dialogue A1, music A2).
pub fn open(app: &mut EffectcraftApp) -> Result<(), String> {
    let comp = app.session.active_comp().ok_or("open a sequence first")?;
    let tracks: Vec<String> = comp.edit.as_ref().ok_or("Duck Music Under Dialogue works in a sequence")?.audio_tracks.iter().map(|t| t.name.clone()).collect();
    if tracks.len() < 2 {
        return Err("the sequence needs two audio tracks (music and dialogue)".into());
    }
    let cid = app.session.active_comp_id().ok_or("open a sequence first")?;
    let selected = app.session.active_comp_id().and_then(|c| effectcraft_engine::commands::audio_bus::selected_audio_lane(&app.session, c));
    // The selected clip is the dialogue, the longest clip's track the music.
    let longest = |except| effectcraft_engine::commands::audio_bus::longest_audio_lane(&app.session, cid, except);
    let (music, dialogue) = effectcraft_engine::commands::audio_bus::duck_default_lanes(tracks.len(), selected, longest);
    app.dialog_state.audio_duck = Draft { comp: cid.0, tracks, music, dialogue, amount: -12.0 };
    app.dialog = Some(Dialog::DuckAudio);
    Ok(())
}

/// OK: `audio.duck` with the dialog's settings.
pub fn ok(app: &mut EffectcraftApp) {
    let p = app.dialog_state.audio_duck.params();
    app.ui.status = match app.session.execute("audio.duck", p) {
        Ok(_) => tr("Auto Duck added").to_string(),
        Err(e) => e.to_string(),
    };
    app.dialog = None;
}

/// One row of track buttons (`dialog.duck.<what>.<n>`), the chosen one selected.
fn track_row(ui: &mut egui::Ui, d: &Draft, what: &str, cur: &mut u16, regs: &mut Vec<(String, egui::Rect, String)>) {
    let r = ui
        .horizontal_wrapped(|ui| {
            for (n, name) in d.tracks.iter().enumerate() {
                let n16 = u16::try_from(n).unwrap_or(u16::MAX);
                let r = ui.selectable_label(*cur == n16, name);
                regs.push((format!("dialog.duck.{what}.{n}"), r.rect, name.clone()));
                if r.clicked() {
                    *cur = n16;
                }
            }
        })
        .response;
    regs.push((format!("dialog.duck.{what}"), r.rect, what.to_string()));
}

pub fn show(app: &mut EffectcraftApp, ctx: &egui::Context, t: &Tokens) {
    let mut d = app.dialog_state.audio_duck.clone();
    let (mut ok_, mut cancel_) = (false, false);
    let mut regs: Vec<(String, egui::Rect, String)> = vec![];
    super::dialogs::modal(ctx, "Duck Music Under Dialogue", vec2(460.0, 300.0), t, |ui| {
        ui.label(egui::RichText::new(tr("Duck this track (music)")).strong());
        let mut music = d.music;
        track_row(ui, &d, "music", &mut music, &mut regs);
        ui.add_space(8.0);
        ui.label(egui::RichText::new(tr("While this track plays (dialogue)")).strong());
        let mut dialogue = d.dialogue;
        track_row(ui, &d, "dialogue", &mut dialogue, &mut regs);
        (d.music, d.dialogue) = (music, dialogue);
        ui.add_space(8.0);
        ui.horizontal(|ui| {
            ui.label(tr("Amount"));
            let r = ui.add(egui::DragValue::new(&mut d.amount).range(-48.0..=0.0).speed(0.2).max_decimals(1).suffix(" dB"));
            regs.push(("dialog.duck.amount".into(), r.rect, "Amount".into()));
        });
        ui.add_space(8.0);
        let note = if d.valid() {
            tr(
                "Adds Auto Duck to the music track's bus, listening to the dialogue track before its fader. Muting the dialogue stops the ducking. One undo step.",
            )
        } else {
            tr("Pick two different tracks.")
        };
        ui.label(egui::RichText::new(note).small().color(t.text_dim));
        ui.add_space(14.0);
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let b = ui.add_enabled(d.valid(), egui::Button::new(egui::RichText::new(tr("   OK   ")).color(Color32::WHITE)).fill(t.accent));
            regs.push(("dialog.duck.ok".into(), b.rect, "OK".into()));
            if b.clicked() {
                ok_ = true;
            }
            let c = ui.button(tr("Cancel"));
            regs.push(("dialog.duck.cancel".into(), c.rect, "Cancel".into()));
            if c.clicked() {
                cancel_ = true;
            }
        });
    });
    for (id, r, l) in regs {
        app.auto.add(&id, r, &l);
    }
    let valid = d.valid();
    app.dialog_state.audio_duck = d;
    if valid && (ok_ || (!ctx.egui_wants_keyboard_input() && ctx.input(|i| i.key_pressed(egui::Key::Enter)))) {
        ok(app);
    } else if cancel_ || ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
        app.dialog = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_draft_needs_two_different_tracks() {
        let mut d = Draft { tracks: vec!["A1".into(), "A2".into()], ..Draft::default() };
        assert!(d.valid());
        assert_eq!(d.params(), json!({"comp": 0, "track": 1, "key": 0, "amount": -12.0}));
        d.dialogue = 1;
        assert!(!d.valid());
        d.dialogue = 2;
        assert!(!d.valid(), "no third track");
    }
}

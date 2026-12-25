//! The sequence's own settings in the UI.
//!
//! - The **Sequence** tab of Composition Settings (ripple, auto crossfade, default transition
//!   length and curve, Trim Sequence to Content, and a warning when the duration cuts clips off).
//!   It edits [`SeqDraft`], which rides in `CompDraft.sequence`; OK sends it as the `sequence`
//!   object of the same `comp.settings` call, so the frame size and the ripple mode change in
//!   one undo step.
//! - The **Track Settings** form (track header menu): name, height and, for audio tracks, gain,
//!   sent as one `tracks.set`.

use effectcraft_engine::project::Comp;
use effectcraft_engine::project::edit_sequence::{self, FadeCurve, RippleMode, Track, TrackHeight};
use effectcraft_engine::time::{FrameRate, Tick, format_timecode_ae};
use egui::vec2;
use serde_json::{Value, json};

use super::comp_settings::CompDraft;
use crate::automation::Registry;
use crate::i18n::{tr, tr_args};
use crate::theme::Tokens;
use crate::{EffectcraftApp, widgets};

/// The Sequence tab's working copy.
#[derive(Clone, Debug, PartialEq)]
pub struct SeqDraft {
    pub ripple: RippleMode,
    pub auto_crossfade: bool,
    /// Length of new transitions, seconds.
    pub transition: f64,
    pub curve: FadeCurve,
    /// The end of the last clip, seconds (`None`: no clips yet).
    pub content_end: Option<f64>,
}

impl SeqDraft {
    /// The draft of a sequence (`None` for a plain composition).
    pub fn of(c: &Comp) -> Option<SeqDraft> {
        let e = c.edit.as_ref()?;
        Some(SeqDraft {
            ripple: e.ripple,
            auto_crossfade: e.auto_crossfade,
            transition: e.default_transition.seconds(),
            curve: e.default_fade_curve,
            content_end: edit_sequence::content_end(c).map(Tick::seconds),
        })
    }

    /// The `sequence` object of `comp.settings`.
    pub fn params(&self) -> Value {
        json!({
            "ripple": match self.ripple {
                RippleMode::Off => "off",
                RippleMode::Track => "track",
                RippleMode::All => "all",
            },
            "autoCrossfade": self.auto_crossfade,
            "defaultTransition": self.transition,
            "defaultCurve": self.curve.id(),
        })
    }
}

/// The clips that end after a duration of `duration` s at `rate` won't render: the end of the
/// last clip when it is more than half a frame past the duration.
pub fn cut_off(d: &SeqDraft, duration: f64, rate: FrameRate) -> Option<f64> {
    let end = d.content_end?;
    (end > duration + rate.frame_duration().seconds() * 0.5).then_some(end)
}

/// The Sequence tab.
pub fn section(ui: &mut egui::Ui, d: &mut CompDraft, auto: &mut Registry) {
    let rate = FrameRate::from_f64(d.fps);
    let Some(s) = d.sequence.as_mut() else { return };
    egui::Grid::new("comp-sequence").num_columns(2).spacing([12.0, 9.0]).show(ui, |ui| {
        ui.label(tr("Ripple:"));
        ui.horizontal(|ui| {
            for (mode, label, key) in [(RippleMode::Off, "Off", "off"), (RippleMode::Track, "Track", "track"), (RippleMode::All, "All Tracks", "all")] {
                let r = ui.selectable_value(&mut s.ripple, mode, tr(label));
                auto.add(&format!("dialog.comp.sequence.ripple.{key}"), r.rect, label);
            }
        });
        ui.end_row();
        ui.label("");
        let r = ui.checkbox(&mut s.auto_crossfade, tr("Auto Crossfade"));
        auto.add("dialog.comp.sequence.autoCrossfade", r.rect, "Auto Crossfade");
        ui.end_row();
        ui.label(tr("Default Transition:"));
        ui.horizontal(|ui| {
            let r = ui.add(widgets::drag_value(egui::DragValue::new(&mut s.transition).range(0.04..=30.0).speed(0.02).max_decimals(2).suffix(" s")));
            auto.add("dialog.comp.sequence.transition", r.rect, "Default Transition");
            let r = craft_ui::ComboBox::from_id_salt("comp-seq-curve").selected_text(tr(s.curve.label())).show_ui(ui, |ui| {
                for c in FadeCurve::ALL {
                    ui.selectable_value(&mut s.curve, c, tr(c.label()));
                }
            });
            auto.add("dialog.comp.sequence.curve", r.response.rect, "Default Curve");
        });
        ui.end_row();
    });
    ui.add_space(10.0);
    // Trim Sequence to Content sets the draft's duration, so OK applies it with everything else
    // (a command run now would be overwritten by the dialog's older duration).
    let end = s.content_end;
    ui.horizontal(|ui| {
        let r = ui.add_enabled(end.is_some(), egui::Button::new(tr("Trim Sequence to Content")));
        auto.add("dialog.comp.sequence.trim", r.rect, "Trim Sequence to Content");
        if r.clicked()
            && let Some(e) = end
        {
            d.duration = rate.snap_nearest(Tick::from_seconds_f64(e)).max(rate.frame_duration()).seconds();
            d.dur_tc = None;
        }
    });
    if let Some(s) = d.sequence.as_ref()
        && let Some(end) = cut_off(s, d.duration, rate)
    {
        let at = format_timecode_ae(rate.frame_at(Tick::from_seconds_f64(d.duration)), rate, false);
        ui.add_space(6.0);
        let r = ui.label(
            egui::RichText::new(tr_args(
                "Clips after {} won't render (the last clip ends at {})",
                &[&at, &format_timecode_ae(rate.frame_at(Tick::from_seconds_f64(end)), rate, false)],
            ))
            .color(ui.visuals().warn_fg_color),
        );
        auto.add("dialog.comp.sequence.warning", r.rect, "Duration warning");
    }
}

// ---------------------------------------------------------------- Track Settings

/// The Track Settings form, held in the egui memory while it is open.
#[derive(Clone, Debug, PartialEq)]
pub struct TrackDraft {
    pub audio: bool,
    pub lane: u16,
    pub name: String,
    pub height: TrackHeight,
    pub gain: f64,
    /// What the track held when the form opened, to send only what changed.
    pub orig: (String, TrackHeight, f64),
}

impl TrackDraft {
    pub fn of(audio: bool, lane: u16, t: &Track) -> TrackDraft {
        TrackDraft { audio, lane, name: t.name.clone(), height: t.height, gain: t.gain_db, orig: (t.name.clone(), t.height, t.gain_db) }
    }

    /// The `tracks.set` call for OK, `None` when nothing changed (or the name is empty).
    pub fn params(&self) -> Option<Value> {
        let name = self.name.trim();
        if name.is_empty() {
            return None;
        }
        let mut p = json!({"audio": self.audio, "index": self.lane});
        let m = p.as_object_mut()?;
        let mut changed = false;
        if name != self.orig.0 {
            m.insert("name".into(), json!(name));
            changed = true;
        }
        if self.height != self.orig.1 {
            m.insert(
                "height".into(),
                json!(match self.height {
                    TrackHeight::Small => "small",
                    TrackHeight::Normal => "normal",
                    TrackHeight::Large => "large",
                }),
            );
            changed = true;
        }
        if self.audio && (self.gain - self.orig.2).abs() > 1e-9 {
            m.insert("gain".into(), json!(self.gain));
            changed = true;
        }
        changed.then_some(p)
    }
}

fn track_id() -> egui::Id {
    egui::Id::unique("edit-track-settings")
}

/// Open Track Settings for the track on `lane`.
pub fn open_track(ctx: &egui::Context, audio: bool, lane: u16, t: &Track) {
    ctx.data_mut(|d| d.insert_temp(track_id(), TrackDraft::of(audio, lane, t)));
}

/// Whether the Track Settings form is open.
pub fn track_open(ctx: &egui::Context) -> bool {
    ctx.data(|d| d.get_temp::<TrackDraft>(track_id())).is_some()
}

/// The Track Settings form (drawn while open).
pub fn track_dialog(app: &mut EffectcraftApp, ctx: &egui::Context) {
    let Some(mut d) = ctx.data(|d| d.get_temp::<TrackDraft>(track_id())) else { return };
    // The track went away under the form (deleted, or another project opened).
    let exists = app.session.active_comp().and_then(|c| c.edit.as_ref()).is_some_and(|e| e.tracks(d.audio).len() > d.lane as usize);
    if !exists {
        ctx.data_mut(|m| m.remove::<TrackDraft>(track_id()));
        return;
    }
    let t: Tokens = app.tokens;
    let mut done: Option<bool> = None;
    super::dialogs::modal(ctx, "Track Settings", vec2(380.0, 230.0), &t, |ui| {
        egui::Grid::new("edit-track-settings-grid").num_columns(2).spacing([12.0, 8.0]).show(ui, |ui| {
            ui.label(tr("Name"));
            let r = ui.add(egui::TextEdit::singleline(&mut d.name).desired_width(220.0));
            widgets::focus_on_open(ui.ctx(), &r, &d.name);
            app.auto.add("edit.trackSettings.name", r.rect, "Name");
            ui.end_row();
            ui.label(tr("Height"));
            ui.horizontal(|ui| {
                for (h, label, key) in
                    [(TrackHeight::Small, "Small", "small"), (TrackHeight::Normal, "Normal", "normal"), (TrackHeight::Large, "Large", "large")]
                {
                    let r = ui.selectable_value(&mut d.height, h, tr(label));
                    app.auto.add(&format!("edit.trackSettings.height.{key}"), r.rect, label);
                }
            });
            ui.end_row();
            if d.audio {
                ui.label(tr("Volume"));
                let r = ui.add(widgets::drag_value(
                    egui::DragValue::new(&mut d.gain).range(edit_sequence::SILENT_DB..=12.0).speed(0.2).fixed_decimals(1).suffix(tr(" dB")),
                ));
                app.auto.add("edit.trackSettings.gain", r.rect, "Volume");
                ui.end_row();
            }
        });
        ui.add_space(10.0);
        ui.horizontal(|ui| {
            let ok =
                ui.add_enabled(!d.name.trim().is_empty(), egui::Button::new(egui::RichText::new(tr("OK")).strong()).fill(t.accent).min_size(vec2(90.0, 28.0)));
            app.auto.add("edit.trackSettings.ok", ok.rect, "OK");
            if ok.clicked() || (!d.name.trim().is_empty() && ui.input(|i| i.key_pressed(egui::Key::Enter))) {
                done = Some(true);
            }
            let cancel = ui.add(egui::Button::new(tr("Cancel")).min_size(vec2(90.0, 28.0)));
            app.auto.add("edit.trackSettings.cancel", cancel.rect, "Cancel");
            if cancel.clicked() || ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                done = Some(false);
            }
        });
    });
    match done {
        None => {
            ctx.data_mut(|m| m.insert_temp(track_id(), d));
        }
        Some(ok) => {
            ctx.data_mut(|m| m.remove::<TrackDraft>(track_id()));
            if ok && let Some(p) = d.params() {
                // The Enter that confirms the form is not also a shortcut.
                crate::menus::enter_used(ctx);
                if let Err(e) = crate::menus::invoke(app, ctx, "tracks.set", p) {
                    app.ui.status = e;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn draft(end: Option<f64>) -> SeqDraft {
        SeqDraft { ripple: RippleMode::Off, auto_crossfade: true, transition: 1.0, curve: FadeCurve::Smooth, content_end: end }
    }

    #[test]
    fn the_warning_shows_only_when_clips_run_past_the_duration() {
        let fr = FrameRate::FPS_30;
        assert_eq!(cut_off(&draft(Some(12.0)), 10.0, fr), Some(12.0));
        assert_eq!(cut_off(&draft(Some(12.0)), 12.0, fr), None);
        // Within half a frame of the end is not cut off.
        assert_eq!(cut_off(&draft(Some(12.01)), 12.0, fr), None);
        assert_eq!(cut_off(&draft(None), 1.0, fr), None);
    }

    #[test]
    fn the_sequence_params_carry_every_field() {
        let mut d = draft(None);
        d.ripple = RippleMode::All;
        d.curve = FadeCurve::Sharp;
        d.transition = 0.5;
        d.auto_crossfade = false;
        assert_eq!(d.params(), json!({"ripple": "all", "autoCrossfade": false, "defaultTransition": 0.5, "defaultCurve": "sharp"}));
    }

    #[test]
    fn track_settings_send_only_what_changed() {
        let mut t = Track::new("A1");
        t.gain_db = -3.0;
        let mut d = TrackDraft::of(true, 0, &t);
        assert_eq!(d.params(), None);
        d.name = "  Music ".into();
        d.gain = -6.0;
        assert_eq!(d.params(), Some(json!({"audio": true, "index": 0, "name": "Music", "gain": -6.0})));
        d.name = " ".into();
        assert_eq!(d.params(), None, "an empty name is refused");
        // A video track has no gain.
        let mut v = TrackDraft::of(false, 1, &Track::new("V2"));
        v.gain = 5.0;
        v.height = TrackHeight::Large;
        assert_eq!(v.params(), Some(json!({"audio": false, "index": 1, "height": "large"})));
    }
}

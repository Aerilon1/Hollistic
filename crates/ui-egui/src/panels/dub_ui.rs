//! Dub to English...: the dialog for `captions.dubToEnglish` (voice, speed, keep the background
//! sound, Start; the progress and Cancel while the dub is made; Get English Voice when the voice
//! model isn't there). The menu row, the Captions panel's and popover's button and the Edit
//! timeline's clip menu open it (the command without settings); with settings the command runs
//! as it is (agents). Read Text Aloud... (`captions.readAloud`) is the same dialog, without the
//! background sound: the selected text clips or the captions, a voice, a speed, and how to say
//! names (`dialog.dub.say`).
//!
//! Automation ids: `dialog.dub.source.clip`, `dialog.dub.source.sequence`, `dialog.dub.voice`,
//! `dialog.dub.speed`, `dialog.dub.background`, `dialog.dub.addons.<add-on>.download` (the
//! English voice add-on, `panels::addons`), `dialog.dub.start`, `dialog.dub.cancel`,
//! `dialog.dub.close`; the buttons that open it:
//! `captions.settings.dub`, `captions.popover.dub`.

use egui::{Color32, vec2};
use serde_json::{Value, json};

use crate::theme::Tokens;
use crate::{Dialog, EffectcraftApp};

const CMD: &str = "captions.dubToEnglish";
const READ: &str = "captions.readAloud";

/// The dialog's state.
#[derive(Clone, Debug)]
pub struct Draft {
    /// Read Text Aloud (else Dub to English).
    pub read: bool,
    pub comp: u64,
    /// The clips chosen when it opened (empty: none).
    pub layers: Vec<u64>,
    /// Dub the chosen clips (else the whole sequence).
    pub clip: bool,
    /// The caption track Read Text Aloud reads (`None`: the usual one).
    pub track: Option<u64>,
    pub voice: String,
    pub speed: f64,
    /// Names the voice gets wrong, one `Name = how it sounds` per line (Read Text Aloud).
    pub say: String,
    pub keep_background: bool,
    /// What the last Start or Get English Voice said went wrong.
    pub error: Option<String>,
}

impl Default for Draft {
    fn default() -> Draft {
        Draft {
            read: false,
            comp: 0,
            layers: vec![],
            clip: false,
            track: None,
            voice: "heart".into(),
            speed: 1.0,
            say: String::new(),
            keep_background: true,
            error: None,
        }
    }
}

impl Draft {
    /// The command's settings.
    pub fn params(&self) -> Value {
        if self.read {
            let mut p = json!({"comp": self.comp, "voice": self.voice, "speed": self.speed, "wait": false});
            match (self.clip && !self.layers.is_empty(), self.track) {
                (true, _) => p["layers"] = json!(self.layers),
                (false, Some(t)) => p["track"] = json!(t),
                _ => {}
            }
            if !self.say.trim().is_empty() {
                p["say"] = json!(self.say);
            }
            return p;
        }
        let mut p = json!({"comp": self.comp, "voice": self.voice, "speed": self.speed, "keepBackground": self.keep_background, "wait": false});
        if self.clip && !self.layers.is_empty() {
            p["layers"] = json!(self.layers);
            p["source"] = json!("clip");
        } else {
            p["source"] = json!("sequence");
        }
        p
    }
}

/// The command without settings (only what it works on) opens the dialog.
pub fn route(app: &mut EffectcraftApp, id: &str, params: &Value) -> Result<bool, String> {
    if id == READ && !params.as_object().is_some_and(|o| o.keys().any(|k| !matches!(k.as_str(), "comp" | "layers" | "track"))) {
        let layers: Option<Vec<u64>> = params.get("layers").and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_u64).collect());
        open_read(app, layers, params.get("track").and_then(Value::as_u64))?;
        return Ok(true);
    }
    if id != CMD || params.as_object().is_some_and(|o| o.keys().any(|k| !matches!(k.as_str(), "comp" | "layers" | "source"))) {
        return Ok(false);
    }
    let layers: Option<Vec<u64>> = params.get("layers").and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_u64).collect());
    let sequence = params.get("source").and_then(Value::as_str) == Some("sequence");
    open(app, layers, sequence)?;
    Ok(true)
}

/// Open the dialog on the active sequence: the chosen (else selected) clips, or the sequence.
pub fn open(app: &mut EffectcraftApp, layers: Option<Vec<u64>>, sequence: bool) -> Result<(), String> {
    let cid = app.session.active_comp_id().ok_or("open a sequence first")?;
    if app.session.active_comp().is_none_or(|c| c.edit.is_none()) {
        return Err("Dub to English works in a sequence (the Edit view)".into());
    }
    let layers = layers.unwrap_or_else(|| app.session.state.selected_layers.iter().map(|l| l.0).collect());
    let keep = app.dialog_state.dub.clone();
    app.dialog_state.dub = Draft { read: false, comp: cid.0, clip: !sequence && !layers.is_empty(), layers, error: None, ..keep };
    app.dialog = Some(Dialog::Dub);
    Ok(())
}

/// The text clips with words among `ids`.
fn text_layers(app: &EffectcraftApp, ids: &[u64]) -> Vec<u64> {
    let Some(c) = app.session.active_comp() else { return vec![] };
    c.layers
        .iter()
        .filter(|l| ids.contains(&l.id.0) && l.caption.is_none() && matches!(l.source, effectcraft_project::LayerSource::Text))
        .map(|l| l.id.0)
        .collect()
}

/// Open Read Text Aloud on the chosen (else selected) text clips, or on the captions (`track`).
pub fn open_read(app: &mut EffectcraftApp, layers: Option<Vec<u64>>, track: Option<u64>) -> Result<(), String> {
    let cid = app.session.active_comp_id().ok_or("open a sequence first")?;
    if app.session.active_comp().is_none_or(|c| c.edit.is_none()) {
        return Err("Read Text Aloud works in a sequence (the Edit view)".into());
    }
    let layers = layers.unwrap_or_else(|| app.session.state.selected_layers.iter().map(|l| l.0).collect());
    let layers = text_layers(app, &layers);
    let captions = app.session.active_comp().and_then(|c| c.captions.as_ref()).is_some_and(|c| !c.tracks.is_empty());
    if layers.is_empty() && !captions {
        return Err("There is nothing to read yet: add captions, or select a title or text clip".into());
    }
    let keep = app.dialog_state.dub.clone();
    app.dialog_state.dub = Draft { read: true, comp: cid.0, clip: track.is_none() && !layers.is_empty(), layers, track, error: None, ..keep };
    app.dialog = Some(Dialog::Dub);
    Ok(())
}

/// Read Text Aloud's button beside Dub to English, for caption track `track`.
pub fn read_button(ui: &mut egui::Ui, app: &mut EffectcraftApp, id: &str, track: Option<u64>) {
    let b = ui.button("Read Aloud…").on_hover_text("Speak these captions with an English voice, on a new audio track");
    app.auto.add(id, b.rect, "Read Aloud…");
    if b.clicked()
        && let Err(e) = open_read(app, Some(vec![]), track)
    {
        app.ui.status = e;
    }
}

/// The button next to Translate to English (Captions panel, popover): opens the dialog for the
/// whole sequence. `id`: its automation id.
pub fn button(ui: &mut egui::Ui, app: &mut EffectcraftApp, id: &str) {
    let b = ui.button("Dub to English…").on_hover_text("Replace the speech with an English voice (uses the English captions when there are some)");
    app.auto.add(id, b.rect, "Dub to English…");
    if b.clicked()
        && let Err(e) = open(app, None, true)
    {
        app.ui.status = e;
    }
}

/// The Edit timeline clip menu's row (a clip with sound; context menus there register no automation ids).
pub fn clip_menu_row(ui: &mut egui::Ui, has_sound: bool, sel: &[u64], actions: &mut Vec<(String, Value)>) {
    if !has_sound {
        return;
    }
    let b = ui.button("Dub to English…");
    if b.clicked() {
        actions.push((CMD.into(), json!({"layers": sel, "source": "clip"})));
        ui.close();
    }
}

/// The Edit timeline clip menu's row on a title or text clip.
pub fn text_menu_row(ui: &mut egui::Ui, sel: &[u64], actions: &mut Vec<(String, Value)>) {
    if ui.button("Read Text Aloud…").clicked() {
        actions.push((READ.into(), json!({"layers": sel})));
        ui.close();
    }
}

/// What the dialog says about the original voice.
pub fn background_note(keep: bool, separator: bool) -> &'static str {
    match (keep, separator) {
        (true, true) => "The original voice is taken out; music and other sounds stay.",
        (true, false) => "The AI engine isn't running, so the original sound is only turned down under the English voice.",
        (false, _) => "The original sound is muted.",
    }
}

pub fn show(app: &mut EffectcraftApp, ctx: &egui::Context, t: &Tokens) {
    let mut d = app.dialog_state.dub.clone();
    let info = app.session.execute("captions.dubInfo", json!({"comp": d.comp, "voice": d.voice})).unwrap_or(Value::Null);
    let running = info["running"] == true;
    let ready = info["ready"] == true;
    let voices: Vec<(String, String)> = info["voices"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|v| (v["id"].as_str().unwrap_or("").to_string(), v["name"].as_str().unwrap_or("").to_string()))
        .collect();
    let (mut start, mut close, mut cancel) = (false, false, false);
    let mut regs: Vec<(String, egui::Rect, String)> = vec![];
    let captions = app.session.active_comp().and_then(|c| c.captions.as_ref()).is_some_and(|c| !c.tracks.is_empty());
    let (title, intro, height) = if d.read {
        ("Read Text Aloud", "Speaks your words with an English voice, each line at its own time. The voice goes on a new audio track.", 374.0)
    } else {
        (
            "Dub to English",
            "Replaces the speech with an English voice. It uses the English captions if there are some; otherwise it listens to the speech first.",
            420.0,
        )
    };
    super::dialogs::modal(ctx, title, vec2(480.0, height), t, |ui| {
        ui.label(egui::RichText::new(intro).color(t.text_dim));
        ui.add_space(10.0);
        ui.add_enabled_ui(!running, |ui| {
            ui.horizontal(|ui| {
                ui.label(if d.read { "Read" } else { "Dub" });
                let c = ui.add_enabled(!d.layers.is_empty(), egui::RadioButton::new(d.clip, if d.read { "the selected text" } else { "the selected clip" }));
                regs.push(("dialog.dub.source.clip".into(), c.rect, "Selected clip".into()));
                if c.clicked() {
                    d.clip = true;
                }
                let s = ui.add_enabled(!d.read || captions, egui::RadioButton::new(!d.clip, if d.read { "the captions" } else { "the whole sequence" }));
                regs.push(("dialog.dub.source.sequence".into(), s.rect, "Whole sequence".into()));
                if s.clicked() {
                    d.clip = false;
                }
            });
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                ui.label("Voice");
                let name = voices.iter().find(|v| v.0 == d.voice).map_or(d.voice.clone(), |v| v.1.clone());
                let r = craft_ui::ComboBox::from_id_salt("dialog.dub.voice").selected_text(name).width(220.0).show_ui(ui, |ui| {
                    for (id, name) in &voices {
                        ui.selectable_value(&mut d.voice, id.clone(), name);
                    }
                });
                regs.push(("dialog.dub.voice".into(), r.response.rect, "Voice".into()));
            });
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                ui.label("Speed");
                let r = ui.add(egui::Slider::new(&mut d.speed, 0.8..=1.25).step_by(0.05).custom_formatter(|v, _| format!("{v:.2}×")));
                regs.push(("dialog.dub.speed".into(), r.rect, "Speed".into()));
            });
            if d.read {
                ui.add_space(6.0);
                ui.label("Names it says wrong (one per line)");
                let r = ui.add(egui::TextEdit::multiline(&mut d.say).desired_rows(2).desired_width(f32::INFINITY).hint_text("Cai Lun = Tsai Loon"));
                regs.push(("dialog.dub.say".into(), r.rect, "Names it says wrong".into()));
                return;
            }
            ui.add_space(6.0);
            let r = ui.checkbox(&mut d.keep_background, "Keep the background sound (music, room)");
            regs.push(("dialog.dub.background".into(), r.rect, "Keep background sound".into()));
            ui.label(egui::RichText::new(background_note(d.keep_background, info["separator"] == true)).small().color(t.text_dim));
        });
        ui.add_space(10.0);
        if let Some(name) = info["translation"].as_str().filter(|_| !d.read) {
            ui.label(egui::RichText::new(format!("The English lines come from “{name}”.")).small().color(t.text_dim));
        }
        // (With the add-ons, their control says so.)
        if !ready && !running && crate::panels::addons::manager().is_none() {
            ui.label(egui::RichText::new("The English voice isn't installed yet.").color(t.text));
        }
        // The English voice add-on (with the translation model and the AI libraries it
        // needs), offered here; the dialog's Start works once it is in.
        if !running {
            crate::panels::addons::feature(app, ui, "dub-voice", "dialog.dub");
        }
        if running {
            let f = info["progress"].as_f64().unwrap_or(0.0) as f32;
            let msg = info["message"].as_str().filter(|m| !m.is_empty()).unwrap_or("Working…");
            ui.add(egui::ProgressBar::new(f).text(format!("{msg}  {:.0} %", f * 100.0)));
        }
        if let Some(e) = &d.error {
            ui.label(egui::RichText::new(e).color(t.danger));
            crate::panels::addons::for_message(app, ui, e, "dialog.dub.error"); // The add-on it names
        }
        ui.add_space(14.0);
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if running {
                let c = ui.button("Cancel");
                regs.push(("dialog.dub.cancel".into(), c.rect, "Cancel".into()));
                cancel = c.clicked();
            } else {
                let b = ui.add_enabled(ready, egui::Button::new(egui::RichText::new("   Start   ").color(Color32::WHITE)).fill(t.accent));
                regs.push(("dialog.dub.start".into(), b.rect, "Start".into()));
                start = b.clicked();
            }
            let c = ui.button("Close");
            regs.push(("dialog.dub.close".into(), c.rect, "Close".into()));
            close = c.clicked();
        });
    });
    for (id, r, l) in regs {
        app.auto.add(&id, r, &l);
    }
    if start {
        d.error = app.session.execute(if d.read { READ } else { CMD }, d.params()).err().map(|e| e.to_string());
    }
    if cancel && let Some(job) = info["job"].as_str() {
        app.session.cancel_job(job);
    }
    app.dialog_state.dub = d;
    // Closing leaves a running dub running (Window ▸ Progress shows it).
    if close || ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
        app.dialog = None;
    }
    if running {
        ctx.request_repaint_after(std::time::Duration::from_millis(200));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_draft_says_what_to_dub() {
        let mut d = Draft { comp: 3, layers: vec![7], clip: true, ..Draft::default() };
        let p = d.params();
        assert_eq!((p["source"].as_str(), p["layers"].clone()), (Some("clip"), json!([7])));
        assert_eq!((p["voice"].as_str(), p["keepBackground"].as_bool(), p["wait"].as_bool()), (Some("heart"), Some(true), Some(false)));
        d.clip = false;
        assert!(d.params().get("layers").is_none());
        assert_eq!(d.params()["source"], "sequence");
        let r = Draft { read: true, clip: true, layers: vec![7], track: Some(2), ..Draft::default() };
        assert_eq!((r.params()["layers"].clone(), r.params().get("track").is_none()), (json!([7]), true));
        let r = Draft { clip: false, ..r };
        assert_eq!((r.params()["track"].as_u64(), r.params().get("layers").is_none()), (Some(2), true));
        assert!(r.params().get("say").is_none(), "an empty box says nothing");
        let r = Draft { say: "Cai Lun = Tsai Loon".into(), ..r };
        assert_eq!(r.params()["say"], "Cai Lun = Tsai Loon");
        assert!(background_note(true, false).contains("turned down"));
        assert!(background_note(false, true).contains("muted"));
    }
}

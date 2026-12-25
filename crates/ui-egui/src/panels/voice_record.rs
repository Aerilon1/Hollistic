//! Hollistic: Record Voice-Over… (the Edit timeline's toolbar and right-click ▸ New, Composition ▸
//! Sequence, Layer ▸ Audio, Alt+Shift+V): a small floating dialog over `audio.record.*`.
//!
//! Pick the microphone (the system's default first, the last one used remembered), optionally a
//! 3-2-1 count-in, and Record: the level meter, the time and a clip warning show while it
//! records; the timeline can play along from the playhead (its own sound muted by default, so the
//! speakers don't feed back into the microphone). Stop imports the take and puts it at the
//! playhead on a free audio track; then "Clean Up Voice…" opens that dialog on it, or "Record
//! another" starts again. A take the device or a full disk stopped is kept and placed.
//!
//! Automation ids: `dialog.recordVoice.<id>` (`device`, `device.<n>`, `refresh`, `countIn`,
//! `playAlong`, `mute`, `record`, `pause`, `stop`, `discard`, `meter`, `time`, `status`,
//! `cleanUp`, `again`, `close`).

use std::sync::atomic::{AtomicBool, Ordering};

use egui::{Color32, vec2};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::EffectcraftApp;

/// The timeline's sound is muted while a take records (read by the playback's `audio_plays`).
static MUTED: AtomicBool = AtomicBool::new(false);

/// Whether a take is muting the timeline's sound now.
pub fn mutes_timeline() -> bool {
    MUTED.load(Ordering::Relaxed)
}

/// The choices remembered between sessions.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Choices {
    /// The last microphone used ("": the system's default).
    pub device: String,
    pub count_in: bool,
    pub play_along: bool,
    pub mute: bool,
}

impl Default for Choices {
    fn default() -> Self {
        Choices { device: String::new(), count_in: true, play_along: true, mute: true }
    }
}

#[derive(Clone, Debug, PartialEq)]
enum Stage {
    Setup,
    Running,
    Done(Value),
}

#[derive(Clone, Debug)]
struct Dlg {
    comp: u64,
    /// Where the take goes (`None`: the playhead when Record is pressed).
    at: Option<f64>,
    choices: Choices,
    devices: Value,
    stage: Stage,
    status: Value,
    error: Option<String>,
    /// Playback was started for this take.
    played: bool,
    folder: String,
    note: Option<String>,
}

fn state_id() -> egui::Id {
    egui::Id::unique("hollistic-record-voice")
}

fn choices_id() -> egui::Id {
    egui::Id::unique("hollistic-record-voice-choices")
}

pub(crate) fn clock(secs: f64) -> String {
    let tenths = (secs.max(0.0) * 10.0).floor() as u64;
    let (s, d) = (tenths / 10, tenths % 10);
    if s >= 3600 { format!("{}:{:02}:{:02}.{d}", s / 3600, s / 60 % 60, s % 60) } else { format!("{}:{:02}.{d}", s / 60, s % 60) }
}

fn refresh_devices(app: &mut EffectcraftApp, d: &mut Dlg) {
    d.devices = app.session.execute("audio.record.devices", json!({})).unwrap_or_else(|e| json!({"available": false, "devices": [], "error": e.to_string()}));
    // The remembered microphone, when it is still there; else the default.
    let names: Vec<&str> = d.devices["devices"].as_array().into_iter().flatten().filter_map(|x| x["name"].as_str()).collect();
    if !d.choices.device.is_empty() && !names.contains(&d.choices.device.as_str()) {
        d.choices.device.clear();
    }
}

fn folder_text(app: &EffectcraftApp, d: &mut Dlg) {
    match effectcraft_engine::commands::voice_record::take_folder(&app.session) {
        Ok((f, note)) => {
            d.folder = f.to_string_lossy().to_string();
            d.note = note;
        }
        Err(e) => {
            d.folder.clear();
            d.note = Some(e);
        }
    }
}

/// Open the dialog (`params.time`: where the take goes; default the playhead at Record).
pub fn open(app: &mut EffectcraftApp, ctx: &egui::Context, params: &Value) -> Result<(), String> {
    let cid = app.session.active_comp_id().ok_or("open a sequence first")?;
    if let Some(d) = ctx.data(|m| m.get_temp::<Dlg>(state_id())) {
        // Already open: bring it back as it is (a take may be running).
        ctx.data_mut(|m| m.insert_temp(state_id(), d));
        return Ok(());
    }
    let choices = ctx.data_mut(|m| m.get_persisted::<Choices>(choices_id())).unwrap_or_default();
    let at = params.get("time").and_then(Value::as_f64).filter(|t| t.is_finite() && *t >= 0.0);
    let running = effectcraft_engine::commands::voice_record::recording(&app.session);
    let mut d = Dlg {
        comp: cid.0,
        at,
        choices,
        devices: Value::Null,
        stage: if running { Stage::Running } else { Stage::Setup },
        status: Value::Null,
        error: None,
        played: false,
        folder: String::new(),
        note: None,
    };
    refresh_devices(app, &mut d);
    folder_text(app, &mut d);
    ctx.data_mut(|m| m.insert_temp(state_id(), d));
    Ok(())
}

/// Whether the dialog is open (the app asks before closing the project while it records).
pub fn is_open(ctx: &egui::Context) -> bool {
    ctx.data(|m| m.get_temp::<Dlg>(state_id())).is_some()
}

fn start(app: &mut EffectcraftApp, ctx: &egui::Context, d: &mut Dlg) {
    let at = d.at.unwrap_or_else(|| app.session.time().seconds());
    let p = json!({
        "comp": d.comp,
        "time": at,
        "device": d.choices.device,
        "countIn": if d.choices.count_in { 3.0 } else { 0.0 },
    });
    ctx.data_mut(|m| m.insert_persisted(choices_id(), d.choices.clone()));
    match app.session.execute("audio.record.start", p) {
        Ok(v) => {
            d.stage = Stage::Running;
            d.error = None;
            d.played = false;
            d.at = Some(at);
            d.note = v["note"].as_str().map(str::to_string);
            if app.playback.playing {
                let _ = crate::menus::invoke(app, ctx, "playback.toggle", json!({}));
            }
            MUTED.store(d.choices.play_along && d.choices.mute, Ordering::Relaxed);
        }
        Err(e) => d.error = Some(e.to_string().trim_start_matches("audio.record.start: ").to_string()),
    }
}

/// Stop the take (keep and place it).
fn stop(app: &mut EffectcraftApp, ctx: &egui::Context, d: &mut Dlg) {
    if app.playback.playing && d.played {
        let _ = crate::menus::invoke(app, ctx, "playback.toggle", json!({}));
    }
    MUTED.store(false, Ordering::Relaxed);
    let why = d.status["error"].as_str().map(str::to_string);
    match app.session.execute("audio.record.stop", json!({})) {
        Ok(mut v) => {
            if v["stoppedBecause"].is_null()
                && let Some(w) = why
            {
                v["stoppedBecause"] = json!(w);
            }
            if let Some(t) = v["toast"].as_str() {
                app.session.toast(t.to_string());
            }
            d.stage = Stage::Done(v);
        }
        Err(e) => {
            d.stage = Stage::Setup;
            d.error = Some(e.to_string());
        }
    }
}

fn discard(app: &mut EffectcraftApp, ctx: &egui::Context, d: &mut Dlg) {
    if app.playback.playing && d.played {
        let _ = crate::menus::invoke(app, ctx, "playback.toggle", json!({}));
    }
    MUTED.store(false, Ordering::Relaxed);
    let _ = app.session.execute("audio.record.cancel", json!({}));
    d.stage = Stage::Setup;
}

/// Hollistic: the meter's level in words: "−18 dB", or "silent" below the meter's −60 dB
/// floor (it read "−386 dB").
pub fn level_text(db: Option<f64>) -> String {
    match db.filter(|d| d.is_finite() && *d >= -60.0) {
        Some(d) => format!("{:.0} dB", d.min(0.0).round() + 0.0),
        None => "silent".to_string(),
    }
}

/// The level meter: −60 … 0 dB, green, yellow above −12 dB, red above −3 dB.
pub(crate) fn meter(ui: &mut egui::Ui, t: &crate::theme::Tokens, level: f64, clipped: bool) -> egui::Response {
    let w = ui.available_width().max(200.0);
    let (r, resp) = ui.allocate_exact_size(vec2(w, 16.0), egui::Sense::hover());
    let p = ui.painter();
    p.rect_filled(r, 3.0, t.field_bg);
    let db = if level > 0.0 { 20.0 * level.log10() } else { -120.0 };
    let f = ((db + 60.0) / 60.0).clamp(0.0, 1.0) as f32;
    let col = if db > -3.0 {
        Color32::from_rgb(220, 70, 60)
    } else if db > -12.0 {
        Color32::from_rgb(220, 190, 60)
    } else {
        Color32::from_rgb(80, 190, 100)
    };
    if f > 0.0 {
        p.rect_filled(egui::Rect::from_min_size(r.min, vec2(r.width() * f, r.height())), 3.0, col);
    }
    // Ticks at −12 and −3 dB: a good voice peaks between them.
    for d in [-12.0f32, -3.0] {
        let x = r.min.x + r.width() * (d + 60.0) / 60.0;
        p.line_segment([egui::pos2(x, r.min.y), egui::pos2(x, r.max.y)], egui::Stroke::new(1.0, t.text_dim));
    }
    if clipped {
        p.rect_stroke(r, 3.0, egui::Stroke::new(2.0, Color32::from_rgb(230, 60, 50)), egui::StrokeKind::Inside);
    }
    resp
}

/// Every frame: draw the dialog while it is open and follow the take.
pub fn frame(app: &mut EffectcraftApp, ctx: &egui::Context) {
    let Some(mut d) = ctx.data(|m| m.get_temp::<Dlg>(state_id())) else { return };
    // The take while it runs.
    if d.stage == Stage::Running {
        d.status = app.session.execute("audio.record.status", json!({})).unwrap_or(Value::Null);
        ctx.request_repaint_after(std::time::Duration::from_millis(40));
        let state = d.status["state"].as_str().unwrap_or("idle").to_string();
        let comp_gone = app.session.project.comp(effectcraft_engine::project::ItemId(d.comp)).is_none();
        if state == "idle" {
            // Stopped elsewhere (an agent): show what it did.
            MUTED.store(false, Ordering::Relaxed);
            d.stage = match d.status["last"].clone() {
                v if v.is_object() => Stage::Done(v),
                _ => Stage::Setup,
            };
        } else if state == "stopped" || comp_gone {
            // The device went, the disk filled, or the sequence was closed: keep what was recorded.
            stop(app, ctx, &mut d);
        } else if state == "recording" && !d.played && d.choices.play_along {
            d.played = true;
            if let Some(at) = d.at {
                let _ = crate::menus::invoke(app, ctx, "time.set", json!({"time": at}));
            }
            if !app.playback.playing {
                let _ = crate::menus::invoke(app, ctx, "playback.toggle", json!({}));
            }
        }
    }
    let t = app.tokens;
    let mut regs: Vec<(String, egui::Rect, String)> = vec![];
    let mut reg = |id: &str, r: &egui::Response, label: &str| regs.push((format!("dialog.recordVoice.{id}"), r.rect, label.to_string()));
    let (mut do_start, mut do_stop, mut do_pause, mut do_discard, mut do_refresh, mut do_close, mut do_clean, mut do_again) =
        (false, false, false, false, false, false, false, false);
    let mut open = true;
    // Enter and Esc act here only while no text field (elsewhere) has the keyboard.
    let free_keys = ctx.memory(|m| m.focused().is_none());
    let enter = free_keys && ctx.input(|i| i.key_pressed(egui::Key::Enter));
    let escape = free_keys && ctx.input(|i| i.key_pressed(egui::Key::Escape));
    egui::Window::new("Record Voice-Over")
        .id(egui::Id::unique("hollistic-record-voice-window"))
        .open(&mut open)
        .collapsible(false)
        .resizable(false)
        .default_width(380.0)
        .pivot(egui::Align2::RIGHT_TOP)
        .default_pos(ctx.content_rect().right_top() + vec2(-24.0, 64.0))
        .show(ctx, |ui| {
            ui.set_width(380.0);
            match d.stage.clone() {
                // ------------------------------------------------ before
                Stage::Setup => {
                    let devs: Vec<(String, bool)> = d.devices["devices"]
                        .as_array()
                        .into_iter()
                        .flatten()
                        .filter_map(|x| Some((x["name"].as_str()?.to_string(), x["default"] == true)))
                        .collect();
                    if devs.is_empty() {
                        let why = d.devices["error"].as_str().unwrap_or("No microphone found. Plug one in (or switch it on), then press Refresh.").to_string();
                        let r = ui.label(egui::RichText::new(&why).color(Color32::from_rgb(230, 120, 90)));
                        reg("status", &r, &why);
                    }
                    ui.horizontal(|ui| {
                        ui.label("Microphone:");
                        let shown = if d.choices.device.is_empty() {
                            devs.iter().find(|x| x.1).map(|x| format!("{} (default)", x.0)).unwrap_or_else(|| "Default microphone".into())
                        } else {
                            d.choices.device.clone()
                        };
                        let r = craft_ui::ComboBox::from_id_salt("hollistic-record-voice-device")
                            .width(220.0)
                            .selected_text(shown)
                            .show_ui(ui, |ui| {
                                let r = ui.selectable_label(d.choices.device.is_empty(), "Default microphone");
                                reg("device.default", &r, "Default microphone");
                                if r.clicked() {
                                    d.choices.device.clear();
                                }
                                for (i, (name, def)) in devs.iter().enumerate() {
                                    let label = if *def { format!("{name} (default)") } else { name.clone() };
                                    let r = ui.selectable_label(d.choices.device == *name, &label);
                                    reg(&format!("device.{i}"), &r, &label);
                                    if r.clicked() {
                                        d.choices.device = name.clone();
                                    }
                                }
                            })
                            .response;
                        reg("device", &r, "Microphone");
                        let r = ui.button("Refresh").on_hover_text("Look for microphones again (after plugging one in)");
                        reg("refresh", &r, "Refresh");
                        do_refresh = r.clicked();
                    });
                    ui.add_space(4.0);
                    let r = ui.checkbox(&mut d.choices.count_in, "Count down 3-2-1 before recording");
                    reg("countIn", &r, "Count down 3-2-1 before recording");
                    let r = ui.checkbox(&mut d.choices.play_along, "Play the video while I record (from the playhead)");
                    reg("playAlong", &r, "Play the video while I record");
                    let r = ui.add_enabled(d.choices.play_along, egui::Checkbox::new(&mut d.choices.mute, "Mute timeline sound while recording"));
                    reg("mute", &r, "Mute timeline sound while recording");
                    if d.choices.play_along {
                        ui.indent("mute-hint", |ui| {
                            ui.label(
                                egui::RichText::new("Stops your speakers' sound getting into the microphone. Not needed with headphones.")
                                    .small()
                                    .color(t.text_dim),
                            );
                        });
                    }
                    ui.add_space(4.0);
                    let at = d.at.unwrap_or_else(|| app.session.time().seconds());
                    ui.label(
                        egui::RichText::new(format!("The recording goes on the timeline at {} (the playhead), on a free audio track.", clock(at)))
                            .small()
                            .color(t.text_dim),
                    );
                    if !d.folder.is_empty() && d.note.is_none() {
                        ui.label(egui::RichText::new(format!("Saved in: {}", d.folder)).small().color(t.text_dim)).on_hover_text(&d.folder);
                    }
                    if let Some(n) = &d.note {
                        ui.label(egui::RichText::new(n).small().color(t.text_dim));
                    }
                    if let Some(e) = &d.error {
                        let r = ui.label(egui::RichText::new(e).color(Color32::from_rgb(230, 120, 90)));
                        reg("status", &r, e);
                    }
                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        let b = ui.add_enabled(
                            !devs.is_empty(),
                            egui::Button::new(egui::RichText::new("● Record").strong().color(Color32::WHITE))
                                .fill(Color32::from_rgb(200, 50, 50))
                                .min_size(vec2(110.0, 28.0)),
                        );
                        reg("record", &b, "Record");
                        do_start = b.clicked() || (enter && !devs.is_empty());
                        let c = ui.add(egui::Button::new("Close").min_size(vec2(80.0, 28.0)));
                        reg("close", &c, "Close");
                        do_close = c.clicked() || escape;
                    });
                }
                // ------------------------------------------------ recording
                Stage::Running => {
                    let st = &d.status;
                    let state = st["state"].as_str().unwrap_or("");
                    let count = st["countIn"].as_f64().unwrap_or(0.0);
                    let head = match state {
                        "countIn" => format!("Get ready… {}", count.ceil().max(1.0) as u64),
                        "paused" => "Paused".to_string(),
                        _ => "● Recording".to_string(),
                    };
                    ui.horizontal(|ui| {
                        let col = if state == "recording" { Color32::from_rgb(220, 60, 50) } else { t.text };
                        ui.label(egui::RichText::new(head).size(18.0).strong().color(col));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let time = clock(st["seconds"].as_f64().unwrap_or(0.0));
                            let r = ui.label(egui::RichText::new(&time).size(18.0).monospace());
                            reg("time", &r, &time);
                        });
                    });
                    let level = st["level"].as_f64().unwrap_or(0.0);
                    let clipped = st["clipped"] == true;
                    let r = meter(ui, &t, level, clipped);
                    reg("meter", &r, &level_text(st["levelDb"].as_f64()));
                    if clipped {
                        ui.label(
                            egui::RichText::new("Too loud: some of it is distorted. Move back from the microphone or turn its level down, then record again.")
                                .small()
                                .color(Color32::from_rgb(230, 90, 70)),
                        );
                    } else {
                        ui.label(egui::RichText::new("Speak normally: the bar should reach the yellow part, not the red.").small().color(t.text_dim));
                    }
                    if let Some(dev) = st["device"].as_str() {
                        ui.label(egui::RichText::new(format!("{dev}, {} Hz", st["rate"].as_u64().unwrap_or(0))).small().color(t.text_dim));
                    }
                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        let b = ui.add(egui::Button::new(egui::RichText::new("■ Stop").strong()).fill(t.accent).min_size(vec2(96.0, 28.0)));
                        reg("stop", &b, "Stop");
                        do_stop = b.clicked() || enter || escape;
                        let label = if state == "paused" { "Resume" } else { "Pause" };
                        let p = ui.add_enabled(state != "countIn", egui::Button::new(label).min_size(vec2(80.0, 28.0)));
                        reg("pause", &p, label);
                        do_pause = p.clicked();
                        let c = ui.add(egui::Button::new("Discard").min_size(vec2(80.0, 28.0))).on_hover_text("Stop and throw this take away");
                        reg("discard", &c, "Discard");
                        do_discard = c.clicked();
                    });
                    ui.label(egui::RichText::new("Enter or Esc stops and keeps the take.").small().color(t.text_dim));
                }
                // ------------------------------------------------ after
                Stage::Done(v) => {
                    let toast = v["toast"].as_str().unwrap_or("Done").to_string();
                    let r = ui.label(egui::RichText::new(&toast).strong());
                    reg("status", &r, &toast);
                    if let Some(why) = v["stoppedBecause"].as_str() {
                        ui.label(egui::RichText::new(why).color(Color32::from_rgb(230, 120, 90)));
                    }
                    if v["clipped"] == true {
                        ui.label(egui::RichText::new("Parts of this take were too loud and are distorted.").small().color(Color32::from_rgb(230, 90, 70)));
                    }
                    if let Some(p) = v["path"].as_str().filter(|_| v["empty"] != true) {
                        ui.label(egui::RichText::new(format!("File: {p}")).small().color(t.text_dim)).on_hover_text(p);
                    }
                    if v["note"].is_string() {
                        ui.label(egui::RichText::new("Save the project to keep new recordings in a Voice-overs folder next to it.").small().color(t.text_dim));
                    }
                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        let placed = v["layer"].is_u64();
                        if placed {
                            let b = ui
                                .add(egui::Button::new(egui::RichText::new("Clean Up Voice…").strong()).fill(t.accent).min_size(vec2(130.0, 28.0)))
                                .on_hover_text("Loudness, background noise, silences and EQ for this recording");
                            reg("cleanUp", &b, "Clean Up Voice…");
                            do_clean = b.clicked() || enter;
                        }
                        let b = ui.add(egui::Button::new("Record another").min_size(vec2(110.0, 28.0)));
                        reg("again", &b, "Record another");
                        do_again = b.clicked() || (enter && !placed);
                        let c = ui.add(egui::Button::new("Close").min_size(vec2(70.0, 28.0)));
                        reg("close", &c, "Close");
                        do_close = c.clicked() || escape;
                    });
                }
            }
        });
    for (id, r, l) in regs {
        app.auto.add(&id, r, &l);
    }
    if do_refresh {
        refresh_devices(app, &mut d);
    }
    if do_start {
        folder_text(app, &mut d);
        start(app, ctx, &mut d);
    }
    if do_pause {
        let resume = d.status["state"] == "paused";
        let paused = app.session.execute("audio.record.pause", json!({"on": !resume})).is_ok();
        // The video played along waits with the take, and goes on where the take does (stopping
        // the playback put the playhead back where it began).
        if paused && d.choices.play_along && d.played {
            if resume && let Some(at) = d.at {
                let _ = crate::menus::invoke(app, ctx, "time.set", json!({"time": at + d.status["seconds"].as_f64().unwrap_or(0.0)}));
            }
            if app.playback.playing != resume {
                let _ = crate::menus::invoke(app, ctx, "playback.toggle", json!({}));
            }
        }
    }
    if do_stop {
        stop(app, ctx, &mut d);
    }
    if do_discard {
        discard(app, ctx, &mut d);
    }
    if do_again {
        d.stage = Stage::Setup;
        d.at = None;
        d.error = None;
        folder_text(app, &mut d);
    }
    if do_clean {
        if let Stage::Done(v) = &d.stage
            && let Some(l) = v["layer"].as_u64()
        {
            let _ = app.session.execute("layer.select", json!({"layers": [l]}));
        }
        ctx.data_mut(|m| m.remove::<Dlg>(state_id()));
        let _ = crate::menus::invoke(app, ctx, "audio.cleanUpVoiceDialog", json!({}));
        return;
    }
    ctx.data_mut(|m| m.insert_persisted(choices_id(), d.choices.clone()));
    // Closing the window while it records stops and keeps the take.
    if !open && d.stage == Stage::Running {
        stop(app, ctx, &mut d);
    }
    if do_close || !open {
        MUTED.store(false, Ordering::Relaxed);
        ctx.data_mut(|m| m.remove::<Dlg>(state_id()));
        return;
    }
    ctx.data_mut(|m| m.insert_temp(state_id(), d));
}

#[cfg(test)]
mod hollistic_level_tests {
    #[test]
    fn the_level_reads_silent_below_the_meter() {
        assert_eq!(super::level_text(Some(-18.4)), "-18 dB");
        assert_eq!(super::level_text(Some(-60.0)), "-60 dB");
        assert_eq!(super::level_text(Some(-386.0)), "silent");
        assert_eq!(super::level_text(Some(f64::NEG_INFINITY)), "silent");
        assert_eq!(super::level_text(None), "silent");
        assert_eq!(super::level_text(Some(0.4)), "0 dB");
    }
}

//! Hollistic: the recorder (File ▸ Record ▸ Screen… / Webcam…, the Edit timeline's toolbar
//! "Rec Screen" and right-click ▸ New): a small floating dialog over `record.*`, like Record
//! Voice-Over's.
//!
//! Pick what to record (a screen, one window or a webcam), the microphone, the computer's sound,
//! the size and frame rate, optionally a 3-2-1 count-down, and Record. While it records the
//! dialog shows the time, the microphone level, a small preview and how many frames were skipped
//! (when the computer can't keep up); a small always-on-top "Stop" window stays over other apps
//! for screen and window recordings. With "Leave Hollistic out of the recording" Hollistic's own
//! windows (this dialog and the Stop window too) don't appear in a screen recording. Stop imports
//! the MP4 and puts it at the playhead on free tracks.
//!
//! Automation ids: `dialog.recordScreen.<id>` (`mode.screen`, `mode.window`, `mode.webcam`,
//! `source`, `source.<n>`, `refresh`, `mic`, `device`, `device.<n>`, `systemAudio`, `cursor`,
//! `hideApp`, `size`, `size.<n>`, `fps`, `fps.<n>`, `countIn`, `record`, `close`, `stop`, `discard`,
//! `time`, `meter`, `preview`, `status`, `again`), and `recordControl.stop` in the Stop window.

use egui::{Color32, vec2};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::EffectcraftApp;
use crate::panels::voice_record::{clock, level_text, meter};

/// The choices remembered between sessions.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Choices {
    /// `screen`, `window` or `webcam`.
    pub mode: String,
    pub screen: String,
    pub window: String,
    pub camera: String,
    pub mic: bool,
    /// The microphone ("": the system's default).
    pub device: String,
    pub system_audio: bool,
    pub cursor: bool,
    pub hide_app: bool,
    pub count_in: bool,
    pub fps: u32,
    /// The tallest picture (0: the source's own size).
    pub max_height: u32,
}

impl Default for Choices {
    fn default() -> Self {
        Choices {
            mode: "screen".into(),
            screen: String::new(),
            window: String::new(),
            camera: String::new(),
            mic: true,
            device: String::new(),
            system_audio: false,
            cursor: true,
            hide_app: true,
            count_in: true,
            fps: 30,
            max_height: 1080,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
enum Stage {
    Setup,
    Running,
    Done(Value),
}

#[derive(Clone)]
struct Dlg {
    comp: u64,
    at: Option<f64>,
    choices: Choices,
    sources: Value,
    mics: Value,
    stage: Stage,
    status: Value,
    error: Option<String>,
    folder: String,
    note: Option<String>,
    /// When the app's windows were last hidden from the capture (seconds of `ctx` time).
    hidden_at: f64,
    hiding: bool,
    preview: Option<(u64, egui::TextureHandle)>,
}

const SIZES: &[(u32, &str)] = &[(720, "720p (smaller files)"), (1080, "1080p (Full HD)"), (0, "The source's own size")];
const RATES: &[u32] = &[30, 60];

fn state_id() -> egui::Id {
    egui::Id::unique("hollistic-record-screen")
}

fn choices_id() -> egui::Id {
    egui::Id::unique("hollistic-record-screen-choices")
}

fn refresh(app: &mut EffectcraftApp, d: &mut Dlg) {
    d.sources = app.session.execute("record.sources", json!({})).unwrap_or_else(|e| json!({"available": false, "error": e.to_string()}));
    d.mics = app.session.execute("audio.record.devices", json!({})).unwrap_or_else(|e| json!({"available": false, "devices": [], "error": e.to_string()}));
    let ids = |k: &str| -> Vec<String> { d.sources[k].as_array().into_iter().flatten().filter_map(|x| x["id"].as_str().map(str::to_string)).collect() };
    let (screens, windows, cams) = (ids("screens"), ids("windows"), ids("cameras"));
    if !screens.contains(&d.choices.screen) {
        d.choices.screen = screens.first().cloned().unwrap_or_default();
    }
    if !windows.contains(&d.choices.window) {
        d.choices.window = windows.first().cloned().unwrap_or_default();
    }
    if !cams.contains(&d.choices.camera) {
        d.choices.camera = cams.first().cloned().unwrap_or_default();
    }
    let names: Vec<&str> = d.mics["devices"].as_array().into_iter().flatten().filter_map(|x| x["name"].as_str()).collect();
    if !d.choices.device.is_empty() && !names.contains(&d.choices.device.as_str()) {
        d.choices.device.clear();
    }
}

fn folder_text(app: &EffectcraftApp, d: &mut Dlg) {
    match effectcraft_engine::commands::screen_record::recording_folder(&app.session) {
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

/// Open the recorder set to `mode` (`screen` or `webcam`; `params.time`: where the clip goes).
pub fn open(app: &mut EffectcraftApp, ctx: &egui::Context, params: &Value, mode: &str) -> Result<(), String> {
    let cid = app.session.active_comp_id().ok_or("open a sequence first")?;
    if let Some(mut d) = ctx.data(|m| m.get_temp::<Dlg>(state_id())) {
        // Already open: bring it back (a recording may be running), switching mode if idle.
        if d.stage == Stage::Setup && (mode == "webcam") != (d.choices.mode == "webcam") {
            d.choices.mode = mode.to_string();
        }
        ctx.data_mut(|m| m.insert_temp(state_id(), d));
        return Ok(());
    }
    let mut choices = ctx.data_mut(|m| m.get_persisted::<Choices>(choices_id())).unwrap_or_default();
    if mode == "webcam" {
        choices.mode = "webcam".into();
    } else if choices.mode == "webcam" {
        choices.mode = "screen".into();
    }
    let at = params.get("time").and_then(Value::as_f64).filter(|t| t.is_finite() && *t >= 0.0);
    let running = effectcraft_engine::commands::screen_record::recording(&app.session);
    let mut d = Dlg {
        comp: cid.0,
        at,
        choices,
        sources: Value::Null,
        mics: Value::Null,
        stage: if running { Stage::Running } else { Stage::Setup },
        status: Value::Null,
        error: None,
        folder: String::new(),
        note: None,
        hidden_at: -10.0,
        hiding: false,
        preview: None,
    };
    refresh(app, &mut d);
    folder_text(app, &mut d);
    ctx.data_mut(|m| m.insert_temp(state_id(), d));
    Ok(())
}

/// Whether the recorder is open.
pub fn is_open(ctx: &egui::Context) -> bool {
    ctx.data(|m| m.get_temp::<Dlg>(state_id())).is_some()
}

fn has_mics(d: &Dlg) -> bool {
    d.mics["devices"].as_array().is_some_and(|a| !a.is_empty())
}

fn start(app: &mut EffectcraftApp, ctx: &egui::Context, d: &mut Dlg) {
    let at = d.at.unwrap_or_else(|| app.session.time().seconds());
    let c = &d.choices;
    let source = match c.mode.as_str() {
        "window" => c.window.clone(),
        "webcam" => c.camera.clone(),
        _ => c.screen.clone(),
    };
    let p = json!({
        "comp": d.comp,
        "time": at,
        "kind": c.mode,
        "source": source,
        "mic": c.mic && has_mics(d),
        "device": c.device,
        "systemAudio": c.system_audio && c.mode != "webcam" && d.sources["systemAudio"] == true,
        "cursor": c.cursor,
        "fps": c.fps,
        "maxHeight": c.max_height,
        "countIn": if c.count_in { 3.0 } else { 0.0 },
    });
    ctx.data_mut(|m| m.insert_persisted(choices_id(), d.choices.clone()));
    if d.choices.mode == "screen" && d.choices.hide_app {
        let _ = app.session.execute("record.hideApp", json!({"hide": true}));
        d.hiding = true;
        d.hidden_at = ctx.input(|i| i.time);
    }
    match app.session.execute("record.start", p) {
        Ok(v) => {
            d.stage = Stage::Running;
            d.error = None;
            d.at = Some(at);
            d.note = v["note"].as_str().map(str::to_string);
            d.preview = None;
            if app.playback.playing {
                let _ = crate::menus::invoke(app, ctx, "playback.toggle", json!({}));
            }
        }
        Err(e) => {
            show_app(app, d);
            d.error = Some(e.to_string().trim_start_matches("record.start: ").to_string());
        }
    }
}

/// Hollistic's windows are in screen recordings again.
fn show_app(app: &mut EffectcraftApp, d: &mut Dlg) {
    if d.hiding {
        let _ = app.session.execute("record.hideApp", json!({"hide": false}));
        d.hiding = false;
    }
}

fn stop(app: &mut EffectcraftApp, d: &mut Dlg) {
    let why = d.status["error"].as_str().map(str::to_string);
    let r = app.session.execute("record.stop", json!({}));
    show_app(app, d);
    match r {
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

fn discard(app: &mut EffectcraftApp, d: &mut Dlg) {
    let _ = app.session.execute("record.cancel", json!({}));
    show_app(app, d);
    d.stage = Stage::Setup;
}

/// The list for the current mode: (id, label, note).
fn source_list(d: &Dlg) -> Vec<(String, String, Option<String>)> {
    let key = match d.choices.mode.as_str() {
        "window" => "windows",
        "webcam" => "cameras",
        _ => "screens",
    };
    d.sources[key]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|x| {
            let id = x["id"].as_str()?.to_string();
            let name = x["name"].as_str().unwrap_or("").to_string();
            let (w, h) = (x["width"].as_u64().unwrap_or(0), x["height"].as_u64().unwrap_or(0));
            let label = if w > 0 && h > 0 && key == "screens" { format!("{name}, {w}×{h}") } else { name };
            Some((id, label, x["note"].as_str().map(str::to_string)))
        })
        .collect()
}

/// Why nothing can be recorded in this mode, if so.
fn empty_reason(d: &Dlg) -> Option<String> {
    let none = source_list(d).is_empty();
    match d.choices.mode.as_str() {
        "webcam" if none => Some(
            d.sources["cameraError"]
                .as_str()
                .map(str::to_string)
                .unwrap_or_else(|| "No camera found. Plug one in (or switch it on), then press Refresh.".into()),
        ),
        "window" if none => Some(
            d.sources["screenError"]
                .as_str()
                .map(str::to_string)
                .unwrap_or_else(|| "No window to record. Open the app you want to record, then press Refresh.".into()),
        ),
        _ if none => Some(d.sources["screenError"].as_str().or(d.sources["error"].as_str()).unwrap_or("No screen to record.").to_string()),
        _ => None,
    }
}

fn update_preview(app: &EffectcraftApp, ctx: &egui::Context, d: &mut Dlg) {
    let Some(p) = effectcraft_engine::commands::screen_record::preview(&app.session) else { return };
    if d.preview.as_ref().is_some_and(|(s, _)| *s == p.serial) {
        return;
    }
    let (w, h) = (p.width as usize, p.height as usize);
    if p.rgba.len() != w * h * 4 {
        return;
    }
    let img = egui::ColorImage::from_rgba_unmultiplied([w, h], &p.rgba);
    let tex = match d.preview.take() {
        Some((_, mut t)) => {
            t.set(img, egui::TextureOptions::LINEAR);
            t
        }
        None => ctx.load_texture("hollistic-record-preview", img, egui::TextureOptions::LINEAR),
    };
    d.preview = Some((p.serial, tex));
}

/// The small always-on-top window with the time and Stop (screen and window recordings).
/// `true` when its Stop was pressed.
fn control_window(app: &mut EffectcraftApp, ctx: &egui::Context, d: &Dlg) -> bool {
    let st = &d.status;
    let text = match st["state"].as_str().unwrap_or("") {
        "countIn" => format!("Starting in {}…", st["countIn"].as_f64().unwrap_or(0.0).ceil().max(1.0) as u64),
        "waiting" => "Waiting for a picture…".to_string(),
        _ => format!("● {}", clock(st["seconds"].as_f64().unwrap_or(0.0))),
    };
    let builder = egui::ViewportBuilder::default()
        .with_title("Hollistic is recording")
        .with_inner_size([250.0, 48.0])
        .with_resizable(false)
        .with_always_on_top()
        .with_minimize_button(false)
        .with_maximize_button(false);
    let mut stop = false;
    let mut rect = None;
    let accent = app.tokens.accent;
    ctx.show_viewport_immediate(egui::ViewportId::from_hash_of("hollistic-record-control"), builder, |vctx, _| {
        egui::CentralPanel::default().show(vctx, |ui| {
            ui.horizontal_centered(|ui| {
                ui.label(egui::RichText::new(&text).size(16.0).strong().color(Color32::from_rgb(220, 60, 50)));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let b = ui.add(egui::Button::new(egui::RichText::new("■ Stop").strong()).fill(accent).min_size(vec2(72.0, 26.0)));
                    rect = Some(b.rect);
                    stop = b.clicked();
                });
            });
        });
        if vctx.input(|i| i.viewport().close_requested()) {
            stop = true;
        }
    });
    if let Some(r) = rect {
        app.auto.add("recordControl.stop", r, "Stop recording");
    }
    stop
}

/// Every frame: draw the recorder while it is open and follow the recording.
pub fn frame(app: &mut EffectcraftApp, ctx: &egui::Context) {
    let Some(mut d) = ctx.data(|m| m.get_temp::<Dlg>(state_id())) else { return };
    let mut control_stop = false;
    if d.stage == Stage::Running {
        d.status = app.session.execute("record.status", json!({})).unwrap_or(Value::Null);
        ctx.request_repaint_after(std::time::Duration::from_millis(50));
        let state = d.status["state"].as_str().unwrap_or("idle").to_string();
        let comp_gone = app.session.project.comp(effectcraft_engine::project::ItemId(d.comp)).is_none();
        if state == "idle" {
            // Stopped elsewhere (an agent): show what it did.
            show_app(app, &mut d);
            d.stage = match d.status["last"].clone() {
                v if v.is_object() => Stage::Done(v),
                _ => Stage::Setup,
            };
        } else if state == "stopped" || comp_gone {
            // The window closed, the camera went, the disk filled, or the timeline closed: keep it.
            stop(app, &mut d);
        } else {
            update_preview(app, ctx, &mut d);
            // Windows opened since (the Stop window) are left out too.
            let now = ctx.input(|i| i.time);
            if d.hiding && now - d.hidden_at > 1.0 {
                let _ = app.session.execute("record.hideApp", json!({"hide": true}));
                d.hidden_at = now;
            }
            if d.status["kind"] != "webcam" {
                control_stop = control_window(app, ctx, &d);
            }
        }
    }
    let t = app.tokens;
    let mut regs: Vec<(String, egui::Rect, String)> = vec![];
    let mut reg = |id: &str, r: &egui::Response, label: &str| regs.push((format!("dialog.recordScreen.{id}"), r.rect, label.to_string()));
    let (mut do_start, mut do_stop, mut do_discard, mut do_refresh, mut do_close, mut do_again) = (false, false, false, false, false, false);
    let mut open = true;
    let free_keys = ctx.memory(|m| m.focused().is_none());
    let enter = free_keys && ctx.input(|i| i.key_pressed(egui::Key::Enter));
    let escape = free_keys && ctx.input(|i| i.key_pressed(egui::Key::Escape));
    let warn = Color32::from_rgb(230, 120, 90);
    let title = if d.choices.mode == "webcam" { "Record Webcam" } else { "Record Screen" };
    egui::Window::new(title)
        .id(egui::Id::unique("hollistic-record-screen-window"))
        .open(&mut open)
        .collapsible(false)
        .resizable(false)
        .default_width(400.0)
        .pivot(egui::Align2::RIGHT_TOP)
        .default_pos(ctx.content_rect().right_top() + vec2(-24.0, 64.0))
        .show(ctx, |ui| {
            ui.set_width(400.0);
            // Each stage's widgets get ids of their own: a button that takes the place of the one
            // just clicked (Discard → Close) would otherwise ignore its first click.
            let stage_key = match d.stage {
                Stage::Setup => "setup",
                Stage::Running => "running",
                Stage::Done(_) => "done",
            };
            ui.push_id(stage_key, |ui| match d.stage.clone() {
                // ------------------------------------------------ before
                Stage::Setup => {
                    ui.horizontal(|ui| {
                        for (mode, label) in [("screen", "Whole screen"), ("window", "One window"), ("webcam", "Webcam")] {
                            let r = ui.selectable_label(d.choices.mode == mode, label);
                            reg(&format!("mode.{mode}"), &r, label);
                            if r.clicked() {
                                d.choices.mode = mode.to_string();
                            }
                        }
                    });
                    ui.add_space(4.0);
                    let list = source_list(&d);
                    if let Some(why) = empty_reason(&d) {
                        let r = ui.label(egui::RichText::new(&why).color(warn));
                        reg("status", &r, &why);
                    }
                    ui.horizontal(|ui| {
                        let (what, cur) = match d.choices.mode.as_str() {
                            "window" => ("Window:", d.choices.window.clone()),
                            "webcam" => ("Camera:", d.choices.camera.clone()),
                            _ => ("Screen:", d.choices.screen.clone()),
                        };
                        ui.label(what);
                        let shown = list.iter().find(|x| x.0 == cur).map(|x| x.1.clone()).unwrap_or_else(|| "(none)".into());
                        let mut picked = None;
                        let r = craft_ui::ComboBox::from_id_salt("hollistic-record-screen-source")
                            .width(250.0)
                            .selected_text(shown)
                            .show_ui(ui, |ui| {
                                for (i, (id, label, note)) in list.iter().enumerate() {
                                    let text = match note {
                                        Some(n) => format!("{label} ({n})"),
                                        None => label.clone(),
                                    };
                                    let r = ui.selectable_label(*id == cur, &text);
                                    reg(&format!("source.{i}"), &r, &text);
                                    if r.clicked() {
                                        picked = Some(id.clone());
                                    }
                                }
                            })
                            .response;
                        reg("source", &r, what.trim_end_matches(':'));
                        if let Some(id) = picked {
                            match d.choices.mode.as_str() {
                                "window" => d.choices.window = id,
                                "webcam" => d.choices.camera = id,
                                _ => d.choices.screen = id,
                            }
                        }
                        let r = ui.button("Refresh").on_hover_text("Look again for screens, windows, cameras and microphones");
                        reg("refresh", &r, "Refresh");
                        do_refresh = r.clicked();
                    });
                    ui.add_space(4.0);
                    let mics = has_mics(&d);
                    ui.horizontal(|ui| {
                        let r = ui.add_enabled(mics, egui::Checkbox::new(&mut d.choices.mic, "Microphone:"));
                        reg("mic", &r, "Record my microphone");
                        let devs: Vec<(String, bool)> = d.mics["devices"]
                            .as_array()
                            .into_iter()
                            .flatten()
                            .filter_map(|x| Some((x["name"].as_str()?.to_string(), x["default"] == true)))
                            .collect();
                        let shown = if d.choices.device.is_empty() {
                            devs.iter().find(|x| x.1).map(|x| format!("{} (default)", x.0)).unwrap_or_else(|| "Default microphone".into())
                        } else {
                            d.choices.device.clone()
                        };
                        ui.add_enabled_ui(mics && d.choices.mic, |ui| {
                            let r = craft_ui::ComboBox::from_id_salt("hollistic-record-screen-mic")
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
                        });
                    });
                    if !mics {
                        let why = d.mics["error"].as_str().unwrap_or("No microphone found: the recording will have no voice.").to_string();
                        ui.label(egui::RichText::new(why).small().color(t.text_dim));
                    }
                    if d.choices.mode != "webcam" {
                        let sys = d.sources["systemAudio"] == true;
                        let r = ui.add_enabled(sys, egui::Checkbox::new(&mut d.choices.system_audio, "Record the computer's sound (what your speakers play)"));
                        reg("systemAudio", &r, "Record the computer's sound");
                        let r = ui.checkbox(&mut d.choices.cursor, "Show the mouse pointer");
                        reg("cursor", &r, "Show the mouse pointer");
                    }
                    if d.choices.mode == "screen" {
                        let r = ui.checkbox(&mut d.choices.hide_app, "Leave Hollistic out of the recording");
                        reg("hideApp", &r, "Leave Hollistic out of the recording");
                    }
                    ui.horizontal(|ui| {
                        ui.label("Size:");
                        let shown = SIZES.iter().find(|s| s.0 == d.choices.max_height).map_or("1080p (Full HD)", |s| s.1);
                        let r = craft_ui::ComboBox::from_id_salt("hollistic-record-screen-size")
                            .width(170.0)
                            .selected_text(shown)
                            .show_ui(ui, |ui| {
                                for (i, (h, label)) in SIZES.iter().enumerate() {
                                    let r = ui.selectable_label(d.choices.max_height == *h, *label);
                                    reg(&format!("size.{i}"), &r, label);
                                    if r.clicked() {
                                        d.choices.max_height = *h;
                                    }
                                }
                            })
                            .response
                            .on_hover_text("The largest picture: a bigger source is made smaller, keeping its shape");
                        reg("size", &r, "Size");
                        ui.label("Frame rate:");
                        let r = craft_ui::ComboBox::from_id_salt("hollistic-record-screen-fps")
                            .width(70.0)
                            .selected_text(format!("{} fps", d.choices.fps))
                            .show_ui(ui, |ui| {
                                for (i, f) in RATES.iter().enumerate() {
                                    let label = format!("{f} fps");
                                    let r = ui.selectable_label(d.choices.fps == *f, &label);
                                    reg(&format!("fps.{i}"), &r, &label);
                                    if r.clicked() {
                                        d.choices.fps = *f;
                                    }
                                }
                            })
                            .response;
                        reg("fps", &r, "Frame rate");
                    });
                    let r = ui.checkbox(&mut d.choices.count_in, "Count down 3-2-1 before recording");
                    reg("countIn", &r, "Count down 3-2-1 before recording");
                    ui.add_space(4.0);
                    let at = d.at.unwrap_or_else(|| app.session.time().seconds());
                    ui.label(
                        egui::RichText::new(format!("The recording goes on the timeline at {} (the playhead), on free tracks.", clock(at)))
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
                        let r = ui.label(egui::RichText::new(e).color(warn));
                        reg("status", &r, e);
                    }
                    ui.add_space(6.0);
                    let can = empty_reason(&d).is_none();
                    ui.horizontal(|ui| {
                        let b = ui.add_enabled(
                            can,
                            egui::Button::new(egui::RichText::new("● Record").strong().color(Color32::WHITE))
                                .fill(Color32::from_rgb(200, 50, 50))
                                .min_size(vec2(110.0, 28.0)),
                        );
                        reg("record", &b, "Record");
                        do_start = b.clicked() || (enter && can);
                        let c = ui.add(egui::Button::new("Close").min_size(vec2(80.0, 28.0)));
                        reg("close", &c, "Close");
                        do_close = c.clicked() || escape;
                    });
                }
                // ------------------------------------------------ recording
                Stage::Running => {
                    let st = &d.status;
                    let state = st["state"].as_str().unwrap_or("");
                    let head = match state {
                        "countIn" => format!("Starting in {}…", st["countIn"].as_f64().unwrap_or(0.0).ceil().max(1.0) as u64),
                        "waiting" => "Waiting for a picture…".to_string(),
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
                    if state == "waiting" && st["kind"] == "window" {
                        ui.label(egui::RichText::new("A minimized window sends no picture: restore it.").small().color(t.text_dim));
                    }
                    if let Some((_, tex)) = &d.preview {
                        let [w, h] = tex.size().map(|v| v.max(1) as f32);
                        let s = (380.0 / w).min(200.0 / h);
                        let r = ui.add(egui::Image::new((tex.id(), vec2(w * s, h * s))));
                        reg("preview", &r, "Preview");
                    }
                    if st["mic"].is_string() {
                        let level = st["level"].as_f64().unwrap_or(0.0);
                        let r = meter(ui, &t, level, level >= 0.99);
                        reg("meter", &r, &level_text(st["levelDb"].as_f64()));
                    }
                    let mut info = format!(
                        "{}×{}, {} fps, {}",
                        st["width"].as_u64().unwrap_or(0),
                        st["height"].as_u64().unwrap_or(0),
                        st["fps"].as_u64().unwrap_or(0),
                        if st["encoder"] == "NVENC" { "NVIDIA encoder" } else { "software encoder" }
                    );
                    if let Some(m) = st["mic"].as_str() {
                        info.push_str(&format!(", {m}"));
                    }
                    if st["systemAudio"] == true {
                        info.push_str(", computer sound");
                    }
                    ui.label(egui::RichText::new(info).small().color(t.text_dim));
                    let dropped = st["dropped"].as_u64().unwrap_or(0);
                    if dropped > 0 {
                        ui.label(
                            egui::RichText::new(format!("{dropped} frames skipped: the computer can't keep up. A smaller size or 30 fps helps."))
                                .small()
                                .color(warn),
                        );
                    }
                    for n in st["notes"].as_array().into_iter().flatten().filter_map(Value::as_str) {
                        ui.label(egui::RichText::new(n).small().color(warn));
                    }
                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        let b = ui.add(egui::Button::new(egui::RichText::new("■ Stop").strong()).fill(t.accent).min_size(vec2(96.0, 28.0)));
                        reg("stop", &b, "Stop");
                        do_stop = b.clicked() || enter || escape;
                        let c = ui.add(egui::Button::new("Discard").min_size(vec2(80.0, 28.0))).on_hover_text("Stop and throw this recording away");
                        reg("discard", &c, "Discard");
                        do_discard = c.clicked();
                    });
                    ui.label(egui::RichText::new("Enter or Esc stops and keeps the recording.").small().color(t.text_dim));
                }
                // ------------------------------------------------ after
                Stage::Done(v) => {
                    let toast = v["toast"].as_str().unwrap_or("Done").to_string();
                    let r = ui.label(egui::RichText::new(&toast).strong());
                    reg("status", &r, &toast);
                    if let Some(why) = v["stoppedBecause"].as_str() {
                        ui.label(egui::RichText::new(why).color(warn));
                    }
                    if let Some(n) = v["dropped"].as_u64().filter(|n| *n > 0) {
                        ui.label(egui::RichText::new(format!("{n} frames were skipped because the computer couldn't keep up.")).small().color(t.text_dim));
                    }
                    if let Some(p) = v["path"].as_str() {
                        ui.label(egui::RichText::new(format!("File: {p}")).small().color(t.text_dim)).on_hover_text(p);
                    }
                    if v["note"].is_string() {
                        ui.label(egui::RichText::new("Save the project to keep new recordings in a Recordings folder next to it.").small().color(t.text_dim));
                    }
                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        let b = ui.add(egui::Button::new(egui::RichText::new("Record another").strong()).fill(t.accent).min_size(vec2(120.0, 28.0)));
                        reg("again", &b, "Record another");
                        do_again = b.clicked() || enter;
                        let c = ui.add(egui::Button::new("Close").min_size(vec2(70.0, 28.0)));
                        reg("close", &c, "Close");
                        do_close = c.clicked() || escape;
                    });
                }
            });
        });
    for (id, r, l) in regs {
        app.auto.add(&id, r, &l);
    }
    if do_refresh {
        refresh(app, &mut d);
    }
    if do_start {
        folder_text(app, &mut d);
        start(app, ctx, &mut d);
    }
    if (do_stop || control_stop) && d.stage == Stage::Running {
        stop(app, &mut d);
    }
    if do_discard {
        discard(app, &mut d);
    }
    if do_again {
        d.stage = Stage::Setup;
        d.at = None;
        d.error = None;
        refresh(app, &mut d);
        folder_text(app, &mut d);
    }
    ctx.data_mut(|m| m.insert_persisted(choices_id(), d.choices.clone()));
    // Closing the window while it records stops and keeps the recording.
    if !open && d.stage == Stage::Running {
        stop(app, &mut d);
    }
    if do_close || !open {
        show_app(app, &mut d);
        ctx.data_mut(|m| m.remove::<Dlg>(state_id()));
        return;
    }
    ctx.data_mut(|m| m.insert_temp(state_id(), d));
}

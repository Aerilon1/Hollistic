//! Animation dialogs: Keyframe Velocity, Keyframe Interpolation and Time Stretch. Each one is
//! pre-filled from the engine (`keys.info`, the layer) and commits through one engine command.

use crate::i18n::tr;
use effectcraft_engine::time::{FrameRate, format_timecode_frames, parse_timecode};
use egui::{Color32, vec2};
use serde_json::{Value, json};

use crate::theme::Tokens;
use crate::{Dialog, EffectcraftApp};

#[derive(Clone, Debug, Default)]
pub struct VelocityDraft {
    pub dims: usize,
    pub units: String,
    pub name: String,
    pub in_speed: Vec<f64>,
    pub in_inf: Vec<f64>,
    pub out_speed: Vec<f64>,
    pub out_inf: Vec<f64>,
    /// Which sides exist (first key has no incoming side, last none outgoing).
    pub has_in: bool,
    pub has_out: bool,
    pub continuous: bool,
}

#[derive(Clone, Debug, Default)]
pub struct InterpDraft {
    /// Index into TEMPORAL / SPATIAL / ROVING (0 = Current Settings).
    pub temporal: usize,
    pub spatial: usize,
    pub roving: usize,
    pub has_spatial: bool,
    pub count: usize,
}

#[derive(Clone, Debug, Default)]
pub struct StretchDraft {
    pub percent: f64,
    pub duration: f64,
    /// 0 = Layer In-point, 1 = Current Frame, 2 = Layer Out-point.
    pub hold: usize,
    pub orig_duration: f64,
    pub orig_percent: f64,
    // The layer, its points (comp seconds) and the comp's rate, for the duration
    // field's timecode, End at Playhead and the Time Remap-only path.
    pub layer: u64,
    pub in_point: f64,
    pub out_point: f64,
    pub rate: FrameRate,
    pub has_remap: bool,
    /// Retime through the Time Remap curve only (other keyframes keep their timing).
    pub remap_only: bool,
    /// The duration field while it is being typed in.
    pub duration_text: Option<String>,
    /// Preserve audio pitch, and the selection's setting when the dialog opened.
    pub preserve_pitch: bool,
    pub preserve_initial: bool,
    /// Hollistic: Smooth Motion (an index of `clip_actions::SMOOTH`) for a picture clip in the Edit
    /// view (`None` elsewhere), the clip's own when the dialog opened, and whether it was picked
    /// (only a pick is sent; slowing a clip never turns it on by itself).
    pub smooth: Option<usize>,
    pub smooth_initial: usize,
    pub smooth_touched: bool,
}

pub const TEMPORAL: [(&str, &str); 6] = [
    ("Current Settings", ""),
    ("Linear", "linear"),
    ("Bezier", "bezier"),
    ("Continuous Bezier", "continuousBezier"),
    ("Auto Bezier", "autoBezier"),
    ("Hold", "hold"),
];
pub const SPATIAL: [(&str, &str); 5] =
    [("Current Settings", ""), ("Linear", "linear"), ("Bezier", "bezier"), ("Continuous Bezier", "continuousBezier"), ("Auto Bezier", "autoBezier")];
pub const ROVING: [&str; 3] = ["Current Settings", "Lock To Time", "Rove Across Time"];

fn num(v: &Value) -> f64 {
    v.as_f64().unwrap_or(0.0)
}

/// Animation ▸ Keyframe Velocity… (⇧⌘K) with keys selected.
pub fn open_velocity(app: &mut EffectcraftApp) -> Result<(), String> {
    let info = app.session.execute("keys.info", json!({})).map_err(|e| e.to_string())?;
    let first = info.as_array().and_then(|a| a.first()).ok_or("select keyframes first")?;
    let dims = first["dims"].as_u64().unwrap_or(1).max(1) as usize;
    let side = |k: &str| -> (Vec<f64>, Vec<f64>, bool) {
        let a = first[k].as_array().cloned().unwrap_or_default();
        let has = a.iter().any(|e| !e.is_null());
        let sp = (0..dims).map(|d| a.get(d).map(|e| num(&e["speed"])).unwrap_or(0.0)).collect();
        let inf = (0..dims).map(|d| a.get(d).map(|e| num(&e["influence"])).filter(|v| *v > 0.0).unwrap_or(33.33)).collect();
        (sp, inf, has)
    };
    let (in_speed, in_inf, has_in) = side("inEase");
    let (out_speed, out_inf, has_out) = side("outEase");
    app.dialog_state.velocity = VelocityDraft {
        dims,
        units: first["units"].as_str().unwrap_or("units/sec").into(),
        name: first["name"].as_str().unwrap_or("").into(),
        in_speed,
        in_inf,
        out_speed,
        out_inf,
        has_in,
        has_out,
        continuous: first["continuous"].as_bool().unwrap_or(false),
    };
    app.dialog = Some(Dialog::KeyVelocity);
    Ok(())
}

/// Animation ▸ Keyframe Interpolation… (⌥⌘K).
pub fn open_interpolation(app: &mut EffectcraftApp) -> Result<(), String> {
    let info = app.session.execute("keys.info", json!({})).map_err(|e| e.to_string())?;
    let a = info.as_array().cloned().unwrap_or_default();
    if a.is_empty() {
        return Err("select keyframes first".into());
    }
    app.dialog_state.interp = InterpDraft { has_spatial: a.iter().any(|k| !k["spatial"].is_null()), count: a.len(), ..Default::default() };
    app.dialog = Some(Dialog::KeyInterpolation);
    Ok(())
}

/// Layer ▸ Time ▸ Time Stretch…
pub fn open_time_stretch(app: &mut EffectcraftApp) -> Result<(), String> {
    let lid = *app.session.state.selected_layers.first().ok_or("select a layer first")?;
    let comp = app.session.active_comp().ok_or("no composition")?;
    let l = comp.layer(lid).ok_or("no layer")?;
    let dur = (l.out_point - l.in_point).seconds();
    // Hollistic: Smooth Motion for a picture clip in the Edit view.
    let smooth_now = effectcraft_engine::commands::clip_actions::SMOOTH.iter().position(|s| s.2 == l.switches.frame_blend).unwrap_or(0);
    let picture = l.clip.as_ref().is_some_and(|m| m.video.is_some());
    let smooth = (super::edit_timeline::edit_view(app) && picture).then_some(smooth_now);
    app.dialog_state.stretch = StretchDraft {
        percent: l.stretch,
        duration: dur,
        hold: 0,
        orig_duration: dur,
        orig_percent: l.stretch,
        layer: lid.0,
        in_point: l.in_point.seconds(),
        out_point: l.out_point.seconds(),
        rate: comp.frame_rate,
        has_remap: l.props.get("timeRemap").is_some(),
        preserve_pitch: effectcraft_engine::project::audio_pitch::preserve_pitch(l),
        preserve_initial: effectcraft_engine::project::audio_pitch::preserve_pitch(l),
        smooth,
        smooth_initial: smooth_now,
        ..Default::default()
    };
    app.dialog = Some(Dialog::TimeStretch);
    Ok(())
}

fn buttons(ui: &mut egui::Ui, app: &mut EffectcraftApp, t: &Tokens, prefix: &str) -> (bool, bool) {
    let (mut ok, mut cancel) = (false, false);
    ui.add_space(14.0);
    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
        let r = ui.add(egui::Button::new(egui::RichText::new(tr("   OK   ")).color(Color32::WHITE)).fill(t.accent));
        app.auto.add(&format!("{prefix}.ok"), r.rect, "OK");
        ok = r.clicked();
        let r = ui.button(tr("Cancel"));
        app.auto.add(&format!("{prefix}.cancel"), r.rect, "Cancel");
        cancel = r.clicked();
    });
    (ok, cancel)
}

/// Drag speed, clamp range and suffix of a [`drag`] field.
struct DragSpec<'a> {
    speed: f64,
    range: std::ops::RangeInclusive<f64>,
    suffix: &'a str,
}

fn drag(ui: &mut egui::Ui, app: &mut EffectcraftApp, id: &str, v: &mut f64, spec: DragSpec, enabled: bool) {
    let r =
        ui.add_enabled(enabled, crate::widgets::drag_value(egui::DragValue::new(v).speed(spec.speed).range(spec.range).max_decimals(2).suffix(spec.suffix)));
    app.auto.add(id, r.rect, id);
}

/// Outgoing speeds after the Continuous checkbox. Copies the incoming speeds only when this
/// key has an incoming side.
fn continuous_out_speed(continuous: bool, has_in: bool, in_speed: &[f64], out_speed: &[f64]) -> Vec<f64> {
    // A first key has no incoming side, so Continuous must not replace its out speed.
    if continuous && has_in { in_speed.to_vec() } else { out_speed.to_vec() }
}

pub fn velocity(app: &mut EffectcraftApp, ctx: &egui::Context, t: &Tokens) {
    let mut d = app.dialog_state.velocity.clone();
    let (mut ok, mut cancel) = (false, false);
    let title = if d.name.is_empty() { "Keyframe Velocity".to_string() } else { format!("Keyframe Velocity: {}", d.name) };
    let h = 250.0 + 2.0 * 26.0 * d.dims as f32;
    super::dialogs::modal(ctx, &title, vec2(440.0, h), t, |ui| {
        for (label, out) in [("Incoming Velocity", false), ("Outgoing Velocity", true)] {
            ui.label(egui::RichText::new(label).font(Tokens::medium(12.5)));
            let enabled = if out { d.has_out } else { d.has_in };
            egui::Grid::new(("vel", out)).num_columns(3).spacing([12.0, 6.0]).show(ui, |ui| {
                for dim in 0..d.dims {
                    let tag = if d.dims > 1 { format!("Dimension {}", ["X", "Y", "Z", "W"][dim.min(3)]) } else { String::new() };
                    ui.label(egui::RichText::new(tag).color(t.text_dim));
                    let side = if out { "out" } else { "in" };
                    ui.horizontal(|ui| {
                        ui.label(tr("Speed:"));
                        let v = if out { &mut d.out_speed[dim] } else { &mut d.in_speed[dim] };
                        drag(ui, app, &format!("dialog.velocity.{side}Speed.{dim}"), v, DragSpec { speed: 1.0, range: -1e7..=1e7, suffix: "" }, enabled);
                        ui.label(egui::RichText::new(&d.units).color(t.text_dim));
                    });
                    ui.horizontal(|ui| {
                        ui.label(tr("Influence:"));
                        let v = if out { &mut d.out_inf[dim] } else { &mut d.in_inf[dim] };
                        drag(ui, app, &format!("dialog.velocity.{side}Influence.{dim}"), v, DragSpec { speed: 0.2, range: 0.1..=100.0, suffix: " %" }, enabled);
                    });
                    ui.end_row();
                }
            });
            ui.add_space(8.0);
        }
        let r = crate::widgets::labelled_checkbox(ui, &mut d.continuous, tr("Continuous (Lock Outgoing to Incoming)"));
        app.auto.add("dialog.velocity.continuous", r.rect, "Continuous");
        // A first key has no incoming side, so Continuous must not zero its out speed.
        let out_speed = continuous_out_speed(d.continuous, d.has_in, &d.in_speed, &d.out_speed);
        d.out_speed = out_speed;
        (ok, cancel) = buttons(ui, app, t, "dialog.velocity");
    });
    app.dialog_state.velocity = d.clone();
    if ok || super::dialogs::ui_enter(ctx) {
        let mut params = json!({"continuous": d.continuous});
        if d.has_in {
            params["inSpeed"] = json!(d.in_speed);
            params["inInfluence"] = json!(d.in_inf);
        }
        if d.has_out {
            params["outSpeed"] = json!(d.out_speed);
            params["outInfluence"] = json!(d.out_inf);
        }
        if let Err(e) = app.session.execute("keys.velocity", params) {
            app.ui.status = e.to_string();
        }
        cancel = true;
    }
    if cancel {
        app.dialog = None;
    }
}

fn combo(ui: &mut egui::Ui, app: &mut EffectcraftApp, id: &str, sel: &mut usize, opts: &[&str], enabled: bool) {
    ui.add_enabled_ui(enabled, |ui| {
        // The options are the English source strings; the automation id and label stay English.
        let r = craft_ui::ComboBox::from_id_salt(id).width(200.0).selected_text(tr(opts[*sel])).show_ui(ui, |ui| {
            for (i, o) in opts.iter().enumerate() {
                ui.selectable_value(sel, i, tr(o));
            }
        });
        app.auto.add(id, r.response.rect, id);
    });
}

pub fn interpolation(app: &mut EffectcraftApp, ctx: &egui::Context, t: &Tokens) {
    let mut d = app.dialog_state.interp.clone();
    let (mut ok, mut cancel) = (false, false);
    super::dialogs::modal(ctx, "Keyframe Interpolation", vec2(440.0, 250.0), t, |ui| {
        egui::Grid::new("interp-grid").num_columns(2).spacing([14.0, 10.0]).show(ui, |ui| {
            ui.label(tr("Temporal Interpolation:"));
            combo(ui, app, "dialog.interpolation.temporal", &mut d.temporal, &TEMPORAL.map(|x| x.0), true);
            ui.end_row();
            ui.label(tr("Spatial Interpolation:"));
            combo(ui, app, "dialog.interpolation.spatial", &mut d.spatial, &SPATIAL.map(|x| x.0), d.has_spatial);
            ui.end_row();
            ui.label(tr("Roving:"));
            combo(ui, app, "dialog.interpolation.roving", &mut d.roving, &ROVING, d.has_spatial);
            ui.end_row();
        });
        ui.add_space(6.0);
        ui.label(egui::RichText::new(format!("{} keyframe{} selected", d.count, if d.count == 1 { "" } else { "s" })).color(t.text_dim));
        (ok, cancel) = buttons(ui, app, t, "dialog.interpolation");
    });
    app.dialog_state.interp = d.clone();
    if ok || super::dialogs::ui_enter(ctx) {
        let mut params = json!({});
        if d.temporal > 0 {
            params["interpolation"] = json!(TEMPORAL[d.temporal].1);
        }
        if d.spatial > 0 && d.has_spatial {
            params["spatial"] = json!(SPATIAL[d.spatial].1);
        }
        if d.roving > 0 && d.has_spatial {
            params["roving"] = json!(d.roving == 2);
        }
        if params.as_object().is_some_and(|m| !m.is_empty())
            && let Err(e) = app.session.execute("keys.interpolation", params)
        {
            app.ui.status = e.to_string();
        }
        cancel = true;
    }
    if cancel {
        app.dialog = None;
    }
}

/// A Stretch Factor (%) as playback speed (%): 200 % stretch is 50 % speed.
pub fn speed_of_stretch(stretch: f64) -> f64 {
    if stretch.abs() < 1e-9 { 0.0 } else { 10_000.0 / stretch }
}

/// The Stretch Factor (%) for a playback speed (%); `None` for a speed too small to be a speed
/// (it would be a stretch beyond the field's range).
pub fn stretch_of_speed(speed: f64) -> Option<f64> {
    (speed.abs() >= 1.0).then(|| 10_000.0 / speed)
}

pub fn time_stretch(app: &mut EffectcraftApp, ctx: &egui::Context, t: &Tokens) {
    let mut d = app.dialog_state.stretch.clone();
    let (mut ok, mut cancel) = (false, false);
    // Hollistic: the simple timeline speaks of speed and duration, not After Effects'
    // Stretch Factor and Layer In-point.
    let simple = super::edit_timeline::edit_view(app);
    let title = if simple { "Clip Speed" } else { "Time Stretch" };
    super::dialogs::modal(ctx, title, vec2(420.0, 380.0), t, |ui| {
        ui.label(egui::RichText::new(tr(if simple { "Speed" } else { "Stretch" })).font(Tokens::medium(12.5)));
        egui::Grid::new("stretch-grid").num_columns(2).spacing([14.0, 8.0]).show(ui, |ui| {
            ui.label(tr(if simple { "Duration now:" } else { "Original Duration:" }));
            ui.label(format!("{:.2} s", d.orig_duration));
            ui.end_row();
            if !simple {
                ui.label(tr("Stretch Factor:"));
                let before = d.percent;
                drag(
                    ui,
                    app,
                    "dialog.timeStretch.percent",
                    &mut d.percent,
                    DragSpec { speed: 0.5, range: -effectcraft_project::limits::MAX_STRETCH..=effectcraft_project::limits::MAX_STRETCH, suffix: " %" },
                    true,
                );
                if (before - d.percent).abs() > 1e-9 && d.orig_percent.abs() > 1e-9 {
                    d.duration = d.orig_duration * d.percent.abs() / d.orig_percent.abs();
                }
                ui.end_row();
            }
            // The same setting as a playback speed: typing 50 is half speed.
            ui.label(tr("Speed:"));
            let mut speed = speed_of_stretch(d.percent);
            let before = speed;
            drag(ui, app, "dialog.timeStretch.speed", &mut speed, DragSpec { speed: 0.5, range: -10000.0..=10000.0, suffix: " %" }, true);
            if (before - speed).abs() > 1e-9
                && let Some(p) = stretch_of_speed(speed)
            {
                // Within what Time Stretch accepts (±1 % to ±9900 %).
                d.percent = effectcraft_project::limits::stretch(p);
                if d.orig_percent.abs() > 1e-9 {
                    d.duration = d.orig_duration * d.percent.abs() / d.orig_percent.abs();
                }
            }
            ui.end_row();
            ui.label(tr(if simple { "Duration:" } else { "New Duration:" }));
            // A timecode, frames or seconds field, and End at Playhead.
            ui.horizontal(|ui| {
                duration_field(ui, app, &mut d, t);
                let playhead = app.session.time().seconds();
                let frame = d.rate.frame_duration().seconds();
                let end = playhead - d.in_point;
                let r = ui.add_enabled(end >= frame && end <= 100000.0, egui::Button::new(tr("End at Playhead"))).on_hover_text(tr(if simple {
                    "Change the speed so the clip ends at the playhead (its start stays)"
                } else {
                    "Stretch so the layer's out point lands on the playhead (the in point stays)"
                }));
                app.auto.add("dialog.timeStretch.endAtPlayhead", r.rect, "End at Playhead");
                if r.clicked() {
                    d.hold = 0;
                    set_duration(&mut d, end);
                }
            });
            ui.end_row();
        });
        // Hollistic: Smooth Motion (frame blending in plain words): the clip's own, or the pick.
        if let Some(shown) = d.smooth {
            ui.horizontal(|ui| {
                ui.label(tr("Smooth Motion:"));
                let choices = effectcraft_engine::commands::clip_actions::SMOOTH;
                let name = choices.get(shown).map_or("Off", |c| c.0);
                let r = craft_ui::ComboBox::from_id_salt("dialog.timeStretch.smooth").selected_text(tr(name)).show_ui(ui, |ui| {
                    for (i, c) in choices.iter().enumerate() {
                        let row = ui.selectable_label(i == shown, tr(c.0));
                        app.auto.add(&format!("dialog.timeStretch.smooth.{}", c.1), row.rect, c.0);
                        if row.clicked() {
                            d.smooth = Some(i);
                            d.smooth_touched = true;
                        }
                    }
                });
                app.auto.add("dialog.timeStretch.smooth", r.response.rect, "Smooth Motion");
                r.response.on_hover_text(tr(
                    "Fills in frames so slow motion plays smoothly: Blend mixes frames, Optical Flow follows the motion, AI makes new frames",
                ));
            });
        }
        // Keep the sound's pitch (layer.timeStretch {preservePitch}).
        let r = ui.checkbox(&mut d.preserve_pitch, tr("Preserve audio pitch"));
        app.auto.add("dialog.timeStretch.preservePitch", r.rect, "Preserve audio pitch");
        ui.add_space(10.0);
        ui.label(egui::RichText::new(tr(if simple { "Keep in place" } else { "Hold In Place" })).font(Tokens::medium(12.5)));
        let holds = if simple {
            ["Keep the start in place", "Keep the frame at the playhead in place", "Keep the end in place"]
        } else {
            ["Layer In-point", "Current Frame", "Layer Out-point"]
        };
        for (i, l) in holds.into_iter().enumerate() {
            let r = ui.radio_value(&mut d.hold, i, tr(l));
            app.auto.add(&format!("dialog.timeStretch.hold.{i}"), r.rect, l);
        }
        if d.has_remap {
            // The layer has Time Remap: retime through its curve, so other keyframes keep their timing.
            ui.add_space(6.0);
            ui.add_enabled_ui(d.hold != 1, |ui| {
                let r = ui.checkbox(&mut d.remap_only, tr("Only the Time Remap curve"));
                app.auto.add("dialog.timeStretch.remapOnly", r.rect, "Only the Time Remap curve");
                r.on_hover_text(tr("Retime through the Time Remap curve; other keyframes keep their timing (hold at the In-point or Out-point)"));
            });
        }
        (ok, cancel) = buttons(ui, app, t, "dialog.timeStretch");
    });
    app.dialog_state.stretch = d.clone();
    if ok || super::dialogs::ui_enter(ctx) {
        let (cmd, params) = stretch_command(&d);
        // In the Edit view the clip wording (History: "Clip Speed / Duration").
        let cmd = super::edit_timeline::clip_command(app, cmd);
        if let Err(e) = app.session.execute(cmd, params) {
            app.ui.status = e.to_string();
        }
        cancel = true;
    }
    if cancel {
        app.dialog = None;
    }
}

// Time Stretch's duration field, End at Playhead and the Time Remap-only path.

/// A typed duration in seconds: timecode (`00:00:02:12`, `0;00;02;12`), frames (`60f`) or seconds
/// (`2.5`, `2.5s`). `None` for anything else, or a duration that isn't above zero.
pub fn parse_duration(text: &str, rate: FrameRate) -> Option<f64> {
    let t = text.trim();
    if t.is_empty() || rate.as_f64() <= 0.0 {
        return None;
    }
    let secs = if let Some(n) = t.strip_suffix(['f', 'F']) {
        n.trim().parse::<f64>().ok()? / rate.as_f64()
    } else if let Some(n) = t.strip_suffix(['s', 'S']) {
        n.trim().parse::<f64>().ok()?
    } else if t.contains([':', ';']) {
        let drop_frame = t.contains(';') && rate.supports_drop_frame();
        rate.tick_of(parse_timecode(t, rate, drop_frame, 0).ok()?).seconds()
    } else if let Ok(v) = t.parse::<f64>() {
        v
    } else {
        rate.tick_of(parse_timecode(t, rate, false, 0).ok()?).seconds()
    };
    (secs.is_finite() && secs > 0.0).then_some(secs)
}

/// Make `secs` the new duration and the stretch factor that goes with it.
fn set_duration(d: &mut StretchDraft, secs: f64) {
    d.duration = secs;
    d.duration_text = None;
    if d.orig_duration > 1e-9 {
        let wanted = d.orig_percent.signum() * d.orig_percent.abs() * secs / d.orig_duration;
        // Within what Time Stretch accepts (±1 % to ±9900 %); the
        // duration follows.
        d.percent = effectcraft_project::limits::stretch(wanted);
        if d.percent.to_bits() != wanted.to_bits() && d.orig_percent.abs() > 1e-9 {
            d.duration = d.orig_duration * d.percent.abs() / d.orig_percent.abs();
        }
    }
}

/// The New Duration field: shows the timecode, takes timecode, frames (`60f`) or seconds, and
/// commits when it loses focus (Enter, or a click elsewhere).
fn duration_field(ui: &mut egui::Ui, app: &mut EffectcraftApp, d: &mut StretchDraft, t: &Tokens) {
    let shown = format_timecode_frames((d.duration * d.rate.as_f64()).round() as i64, d.rate, false);
    let mut text = d.duration_text.clone().unwrap_or(shown);
    let r = ui.add(egui::TextEdit::singleline(&mut text).desired_width(96.0).font(Tokens::mono(12.0)));
    app.auto.add("dialog.timeStretch.duration", r.rect, "New Duration");
    crate::a11y::name(&r, tr("New Duration"));
    let r = r.on_hover_text(tr("Timecode (0:00:02:12), frames (60f) or seconds (2.5)"));
    if r.changed() {
        d.duration_text = Some(text.clone());
    }
    if r.lost_focus() && d.duration_text.is_some() {
        if let Some(secs) = parse_duration(&text, d.rate) {
            set_duration(d, secs);
        }
        d.duration_text = None;
    }
    ui.label(egui::RichText::new(format!("{:.2} s", d.duration)).color(t.text_dim));
}

/// The command OK runs: Time Stretch, or (Only the Time Remap curve, holding the In-point or
/// Out-point, the same direction) `layer.retimeToTime`, which moves the layer's other edge to the
/// new duration through its Time Remap keys and leaves every other keyframe's time alone.
pub fn stretch_command(d: &StretchDraft) -> (&'static str, Value) {
    if d.remap_only && d.has_remap && d.hold != 1 && d.percent * d.orig_percent > 0.0 {
        let (edge, time) = if d.hold == 0 { ("end", d.in_point + d.duration) } else { ("start", d.out_point - d.duration) };
        return ("layer.retimeToTime", json!({"layers": [d.layer], "edge": edge, "time": time}));
    }
    let hold = ["in", "current", "out"][d.hold.min(2)];
    // Hollistic: `stretch`, the Stretch Factor by its own name: in the Edit view this runs
    // `clip.speedDuration`, whose `percent` is a playback speed.
    let mut p = json!({"stretch": d.percent, "hold": hold});
    // Only a changed checkbox (a mixed selection keeps each layer's own setting).
    if d.preserve_pitch != d.preserve_initial {
        p["preservePitch"] = json!(d.preserve_pitch);
    }
    // Hollistic: a picked Smooth Motion (untouched, the clip keeps its own).
    if let Some(i) = d.smooth.filter(|_| d.smooth_touched)
        && let Some(c) = effectcraft_engine::commands::clip_actions::SMOOTH.get(i)
    {
        p["smooth"] = json!(c.1);
    }
    ("layer.timeStretch", p)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_duration_is_timecode_frames_or_seconds() {
        let r = FrameRate::FPS_24;
        assert_eq!(parse_duration("00:00:02:12", r), Some(2.5));
        assert_eq!(parse_duration("0:00:02:12", r), Some(2.5));
        assert_eq!(parse_duration("60f", r), Some(2.5));
        assert_eq!(parse_duration(" 60 F ", r), Some(2.5));
        assert_eq!(parse_duration("2.5", r), Some(2.5));
        assert_eq!(parse_duration("2.5s", r), Some(2.5));
        assert_eq!(parse_duration("1:00", r), Some(1.0));
        assert_eq!(parse_duration("", r), None);
        assert_eq!(parse_duration("abc", r), None);
        assert_eq!(parse_duration("0", r), None);
        assert_eq!(parse_duration("-3", r), None);
        assert_eq!(parse_duration("00:00:00:00", r), None);
    }

    fn draft(hold: usize) -> StretchDraft {
        StretchDraft {
            percent: 200.0,
            duration: 4.0,
            hold,
            orig_duration: 2.0,
            orig_percent: 100.0,
            layer: 5,
            in_point: 1.0,
            out_point: 3.0,
            has_remap: true,
            ..Default::default()
        }
    }

    #[test]
    fn end_at_playhead_sets_the_duration_and_the_factor() {
        let mut d = draft(0);
        set_duration(&mut d, 1.0);
        assert_eq!((d.duration, d.percent), (1.0, 50.0));
        // A reversed layer keeps its direction.
        let mut d = StretchDraft { orig_percent: -100.0, ..draft(0) };
        set_duration(&mut d, 4.0);
        assert_eq!(d.percent, -200.0);
    }

    #[test]
    fn only_the_time_remap_curve_retimes_through_time_remap() {
        // Off, or no Time Remap, or holding the current frame: the plain Time Stretch.
        assert_eq!(stretch_command(&draft(0)).0, "layer.timeStretch");
        assert_eq!(stretch_command(&StretchDraft { remap_only: true, has_remap: false, ..draft(0) }).0, "layer.timeStretch");
        assert_eq!(stretch_command(&StretchDraft { remap_only: true, ..draft(1) }).0, "layer.timeStretch");
        let (cmd, p) = stretch_command(&StretchDraft { remap_only: true, ..draft(0) });
        assert_eq!((cmd, p), ("layer.retimeToTime", json!({"layers": [5], "edge": "end", "time": 5.0})));
        let (cmd, p) = stretch_command(&StretchDraft { remap_only: true, ..draft(2) });
        assert_eq!((cmd, p), ("layer.retimeToTime", json!({"layers": [5], "edge": "start", "time": -1.0})));
        // The plain path still carries the Stretch Factor (by its own name, not `percent`, which
        // `clip.speedDuration` reads as a speed) and the hold.
        let (cmd, p) = stretch_command(&draft(2));
        assert_eq!((cmd, p), ("layer.timeStretch", json!({"stretch": 200.0, "hold": "out"})));
    }

    /// Hollistic: Smooth Motion in Clip Speed is only ever a pick: slowing a clip sends none, so
    /// the clip keeps its own frame blending.
    #[test]
    fn clip_speed_sends_smooth_motion_only_when_picked() {
        let d = StretchDraft { smooth: Some(0), ..draft(0) };
        assert!(stretch_command(&d).1.get("smooth").is_none(), "200 % stretch, nothing picked: none sent");
        let picked = StretchDraft { smooth: Some(0), smooth_touched: true, ..d.clone() };
        assert_eq!(stretch_command(&picked).1["smooth"], "off");
        let flow = StretchDraft { smooth: Some(2), smooth_touched: true, ..d };
        assert_eq!(stretch_command(&flow).1["smooth"], "flow");
        // Outside the Edit view there is no Smooth Motion row.
        assert!(stretch_command(&StretchDraft { smooth_touched: true, ..draft(0) }).1.get("smooth").is_none());
    }

    /// Continuous copied the incoming speed onto the outgoing speed every frame, zeroing a first key's out speed.
    #[test]
    fn continuous_on_a_first_key_keeps_its_out_speed() {
        let incoming = [0.0];
        let outgoing = [25.0];
        assert_eq!(continuous_out_speed(true, false, &incoming, &outgoing), vec![25.0]);
        assert_eq!(continuous_out_speed(true, true, &incoming, &outgoing), vec![0.0]);
    }
}

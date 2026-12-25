//! Edit ▸ Clean Up ▸ Remove Silence… — a floating dialog with a live preview.
//!
//! Opening it measures the clips' audio in the background (`edit.analyzeSilence`). Every
//! setting change asks `edit.silencePreview` for the ranges (instant once measured) and the Edit
//! timeline shades them red ([`draw_preview`]) until the dialog closes. Apply runs
//! `edit.removeSilence` with the same parameters: one undo step.

use egui::{Color32, Rect, Sense, Stroke, pos2, vec2};
use serde_json::{Value, json};

use crate::EffectcraftApp;

/// The open dialog.
#[derive(Clone, Debug)]
struct Silence {
    comp: u64,
    /// The clips it works on (the selection when opened; empty = every clip with sound).
    layers: Vec<u64>,
    threshold: f64,
    min_silence: f64,
    pad_before_ms: f64,
    pad_after_ms: f64,
    min_keep: f64,
    join: usize,
    apply: usize,
    /// 0: the audio level; 1: the gaps between transcribed words.
    based: usize,
    /// Parameters of the last preview (re-query when they change).
    asked: Option<Value>,
    preview: Option<Value>,
    hist: Vec<u32>,
}

const JOINS: [(&str, &str); 3] = [("jump", "Jump cut"), ("punchIn", "Punch-in (every second piece 108 %)"), ("dissolve", "Short dissolve")];
const BASED: [(&str, &str); 2] = [("level", "Audio level"), ("transcript", "Gaps between words (transcribed clips)")];
const APPLIES: [(&str, &str); 3] = [("delete", "Cut and close the gaps"), ("disable", "Disable (keep the gaps)"), ("markers", "Markers only")];
/// (name, threshold dB, minimum silence s, join).
const PRESETS: [(&str, f64, f64, usize); 3] = [("Light", -45.0, 1.0, 0), ("Normal", -40.0, 0.5, 0), ("Tight", -35.0, 0.3, 1)];

fn state_id() -> egui::Id {
    egui::Id::unique("cleanup-silence")
}

/// Open the dialog on the active comp's selected clips (all clips with sound when none is).
pub fn open(app: &mut EffectcraftApp, ctx: &egui::Context) -> Result<(), String> {
    let cid = app.session.active_comp_id().ok_or("no sequence or composition is open")?;
    let layers: Vec<u64> = app.session.state.selected_layers.iter().map(|l| l.0).collect();
    let mut p = json!({"comp": cid.0});
    if !layers.is_empty() {
        p["layers"] = json!(layers);
    } else {
        p["scope"] = json!("all");
    }
    app.session.execute("edit.analyzeSilence", p).map_err(|e| e.to_string())?;
    let st = Silence {
        comp: cid.0,
        layers,
        threshold: -40.0,
        min_silence: 0.5,
        pad_before_ms: 100.0,
        pad_after_ms: 150.0,
        min_keep: 0.3,
        join: 0,
        apply: 0,
        based: 0,
        asked: None,
        preview: None,
        hist: vec![],
    };
    ctx.data_mut(|d| d.insert_temp(state_id(), st));
    Ok(())
}

fn params(st: &Silence) -> Value {
    let mut p = json!({
        "comp": st.comp,
        "threshold": st.threshold,
        "minSilence": st.min_silence,
        "padBefore": st.pad_before_ms / 1000.0,
        "padAfter": st.pad_after_ms / 1000.0,
        "minKeep": st.min_keep,
        "join": JOINS[st.join.min(2)].0,
        "apply": APPLIES[st.apply.min(2)].0,
        "basedOn": BASED[st.based.min(1)].0,
    });
    if st.layers.is_empty() {
        p["scope"] = json!("all");
    } else {
        p["layers"] = json!(st.layers);
    }
    p
}

fn clock(secs: f64) -> String {
    let s = secs.max(0.0).round() as u64;
    format!("{}:{:02}", s / 60, s % 60)
}

/// The red ranges the Edit timeline shades for comp `comp` while the dialog is open.
fn preview_ranges(ctx: &egui::Context, comp: u64) -> Vec<(f64, f64)> {
    let Some(st) = ctx.data(|d| d.get_temp::<Silence>(state_id())) else { return vec![] };
    if st.comp != comp {
        return vec![];
    }
    st.preview
        .as_ref()
        .and_then(|p| p["ranges"].as_array())
        .map(|a| a.iter().filter_map(|r| Some((r.get(0)?.as_f64()?, r.get(1)?.as_f64()?))).collect())
        .unwrap_or_default()
}

/// Shade the doomed spans across the lanes (`x` maps comp seconds to screen x).
pub fn draw_preview(p: &egui::Painter, ctx: &egui::Context, comp: u64, lanes: Rect, x: impl Fn(f64) -> f32) {
    // Remove Filler Words previews the same way.
    let mut ranges = preview_ranges(ctx, comp);
    ranges.extend(super::fillers::preview_ranges(ctx, comp));
    ranges.extend(super::voice_cleanup::preview_ranges(ctx, comp)); // Hollistic
    for (a, b) in ranges {
        let r = Rect::from_min_max(pos2(x(a).max(lanes.min.x), lanes.min.y), pos2(x(b).min(lanes.max.x), lanes.max.y));
        if r.width() > 0.0 {
            p.rect_filled(r, 0.0, Color32::from_rgba_unmultiplied(230, 60, 60, 70));
            p.line_segment([r.left_top(), r.left_bottom()], Stroke::new(1.0, Color32::from_rgb(230, 70, 70)));
            p.line_segment([r.right_top(), r.right_bottom()], Stroke::new(1.0, Color32::from_rgb(230, 70, 70)));
        }
    }
}

/// Every frame: draw the dialog while it is open.
pub fn frame(app: &mut EffectcraftApp, ctx: &egui::Context) {
    let Some(mut st) = ctx.data(|d| d.get_temp::<Silence>(state_id())) else { return };
    if app.session.project.comp(effectcraft_engine::project::ItemId(st.comp)).is_none() {
        ctx.data_mut(|d| d.remove::<Silence>(state_id()));
        return;
    }
    // Ask for the ranges when a setting changed, and while the audio is still being measured.
    let p = params(&st);
    let measuring = st.preview.as_ref().is_some_and(|v| v["analysed"] == false);
    if st.asked.as_ref() != Some(&p) || measuring || st.preview.is_none() {
        match app.session.execute("edit.silencePreview", p.clone()) {
            Ok(v) => {
                if v["analysed"] == true && (st.hist.is_empty() || measuring || st.preview.is_none()) {
                    st.hist = app
                        .session
                        .execute("edit.silenceLevels", p.clone())
                        .ok()
                        .and_then(|h| h["bins"].as_array().map(|a| a.iter().filter_map(|x| x.as_u64().map(|n| n as u32)).collect()))
                        .unwrap_or_default();
                }
                st.preview = Some(v);
            }
            Err(e) => app.ui.status = e.to_string(),
        }
        st.asked = Some(p.clone());
        if measuring {
            ctx.request_repaint_after(std::time::Duration::from_millis(150));
        }
    }
    let t = app.tokens;
    let mut open = true;
    let mut apply = false;
    let mut cancel = false;
    egui::Window::new("Remove Silence")
        .id(egui::Id::unique("cleanup-silence-window"))
        .open(&mut open)
        .collapsible(false)
        .resizable(false)
        .default_width(380.0)
        .anchor(egui::Align2::RIGHT_TOP, vec2(-24.0, 64.0))
        .show(ctx, |ui| {
            let who = if st.layers.is_empty() { "every unlocked clip with sound".to_string() } else { format!("{} selected clip(s)", st.layers.len()) };
            ui.label(egui::RichText::new(format!("Cuts the quiet stretches of {who}. Lock a track (a music bed) to keep it in place.")).color(t.text_dim));
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                ui.label("Preset");
                for (name, th, ms, join) in PRESETS {
                    let on = (st.threshold - th).abs() < 0.01 && (st.min_silence - ms).abs() < 0.001 && st.join == join;
                    let r = ui.selectable_label(on, name);
                    app.auto.add(&format!("cleanup.silence.preset.{name}"), r.rect, name);
                    if r.clicked() {
                        st.threshold = th;
                        st.min_silence = ms;
                        st.join = join;
                    }
                }
            });
            ui.add_space(4.0);
            // The level controls mean nothing while the gaps between words decide.
            if st.based == 0 {
                // Level histogram with the threshold line; click to set the threshold.
                let (r, resp) = ui.allocate_exact_size(vec2(ui.available_width().max(200.0), 56.0), Sense::click_and_drag());
                app.auto.add("cleanup.silence.levels", r, "Levels");
                let painter = ui.painter_at(r);
                painter.rect_filled(r, 3.0, t.field_bg);
                let max = st.hist.iter().copied().max().unwrap_or(0).max(1) as f32;
                let n = st.hist.len().max(1) as f32;
                let db_x = |db: f64| r.min.x + (((db + 90.0) / 90.0) as f32).clamp(0.0, 1.0) * r.width();
                for (i, c) in st.hist.iter().enumerate() {
                    let x0 = r.min.x + i as f32 / n * r.width();
                    let x1 = r.min.x + (i + 1) as f32 / n * r.width();
                    let h = (*c as f32 / max).sqrt() * (r.height() - 4.0);
                    let below = -90.0 + (i as f64 + 0.5) / n as f64 * 90.0 < st.threshold;
                    let col = if below { Color32::from_rgb(200, 80, 80) } else { t.accent };
                    painter.rect_filled(Rect::from_min_max(pos2(x0, r.max.y - 2.0 - h), pos2(x1 - 0.5, r.max.y - 2.0)), 0.0, col);
                }
                let tx = db_x(st.threshold);
                painter.line_segment([pos2(tx, r.min.y), pos2(tx, r.max.y)], Stroke::new(1.5, Color32::WHITE));
                if (resp.clicked() || resp.dragged())
                    && let Some(pt) = resp.interact_pointer_pos()
                {
                    st.threshold = (((pt.x - r.min.x) / r.width()) as f64 * 90.0 - 90.0).clamp(-60.0, -10.0).round();
                }
            }
            ui.add_space(4.0);
            egui::Grid::new("cleanup-silence-grid").num_columns(2).spacing([10.0, 6.0]).show(ui, |ui| {
                let mut row = |ui: &mut egui::Ui, id: &str, label: &str, w: egui::Slider| {
                    ui.label(label);
                    let r = ui.add(w);
                    app.auto.add(&format!("cleanup.silence.{id}"), r.rect, label);
                    ui.end_row();
                };
                if st.based == 0 {
                    row(ui, "threshold", "Threshold", egui::Slider::new(&mut st.threshold, -60.0..=-10.0).suffix(" dB").step_by(1.0));
                }
                row(ui, "minSilence", "Minimum silence", egui::Slider::new(&mut st.min_silence, 0.1..=3.0).suffix(" s").step_by(0.05));
                row(ui, "padBefore", "Keep before speech", egui::Slider::new(&mut st.pad_before_ms, 0.0..=500.0).suffix(" ms").step_by(10.0));
                row(ui, "padAfter", "Keep after speech", egui::Slider::new(&mut st.pad_after_ms, 0.0..=500.0).suffix(" ms").step_by(10.0));
                row(ui, "minKeep", "Minimum kept piece", egui::Slider::new(&mut st.min_keep, 0.0..=2.0).suffix(" s").step_by(0.05));
                ui.label("Based on");
                let r = craft_ui::ComboBox::from_id_salt("cleanup-silence-based").selected_text(BASED[st.based.min(1)].1).show_ui(ui, |ui| {
                    for (i, (_, l)) in BASED.iter().enumerate() {
                        ui.selectable_value(&mut st.based, i, *l);
                    }
                });
                app.auto.add("cleanup.silence.basedOn", r.response.rect, "Based on");
                ui.end_row();
                ui.label("Join");
                let r = craft_ui::ComboBox::from_id_salt("cleanup-silence-join").selected_text(JOINS[st.join.min(2)].1).show_ui(ui, |ui| {
                    for (i, (_, l)) in JOINS.iter().enumerate() {
                        ui.selectable_value(&mut st.join, i, *l);
                    }
                });
                app.auto.add("cleanup.silence.join", r.response.rect, "Join");
                ui.end_row();
                ui.label("Apply as");
                let r = craft_ui::ComboBox::from_id_salt("cleanup-silence-apply").selected_text(APPLIES[st.apply.min(2)].1).show_ui(ui, |ui| {
                    for (i, (_, l)) in APPLIES.iter().enumerate() {
                        ui.selectable_value(&mut st.apply, i, *l);
                    }
                });
                app.auto.add("cleanup.silence.apply", r.response.rect, "Apply as");
                ui.end_row();
            });
            ui.add_space(6.0);
            let status = match &st.preview {
                Some(v) if v["analysed"] == false => {
                    let job = app.session.jobs().into_iter().find(|j| j.kind == "silence" && j.running);
                    match job.and_then(|j| j.fraction) {
                        Some(f) => format!("Measuring the audio… {:.0} %", f * 100.0),
                        None => "Measuring the audio…".to_string(),
                    }
                }
                Some(v) => {
                    let cuts = v["cuts"].as_u64().unwrap_or(0);
                    if cuts == 0 {
                        "Nothing is quiet enough at this threshold.".to_string()
                    } else {
                        format!(
                            "Removes {} of {} in {cuts} cut{}",
                            clock(v["removed"].as_f64().unwrap_or(0.0)),
                            clock(v["length"].as_f64().unwrap_or(0.0)),
                            if cuts == 1 { "" } else { "s" }
                        )
                    }
                }
                None => String::new(),
            };
            let r = ui.label(egui::RichText::new(&status).color(t.text));
            app.auto.add("cleanup.silence.status", r.rect, &status);
            ui.add_space(8.0);
            ui.horizontal(|ui| {
                let ready = st.preview.as_ref().is_some_and(|v| v["analysed"] == true && v["cuts"].as_u64().unwrap_or(0) > 0);
                let b = ui.add_enabled(ready, egui::Button::new(egui::RichText::new("Apply").strong()).fill(t.accent).min_size(vec2(96.0, 26.0)));
                app.auto.add("cleanup.silence.ok", b.rect, "Apply");
                if b.clicked() {
                    apply = true;
                }
                let c = ui.add(egui::Button::new("Cancel").min_size(vec2(80.0, 26.0)));
                app.auto.add("cleanup.silence.cancel", c.rect, "Cancel");
                if c.clicked() {
                    cancel = true;
                }
            });
        });
    if apply {
        match crate::menus::invoke(app, ctx, "edit.removeSilence", params(&st)) {
            // Audio not measured any more (the cache let it go): measured first in the background.
            Ok(v) if v["started"] == true => app.ui.status = "Measuring the audio, then removing silence…".into(),
            Ok(v) => app.ui.status = format!("Removed {} in {} cut(s)", clock(v["removed"].as_f64().unwrap_or(0.0)), v["cuts"].as_u64().unwrap_or(0)),
            Err(e) => app.ui.status = e,
        }
        ctx.data_mut(|d| d.remove::<Silence>(state_id()));
        return;
    }
    if !open || cancel || ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
        ctx.data_mut(|d| d.remove::<Silence>(state_id()));
        return;
    }
    ctx.data_mut(|d| d.insert_temp(state_id(), st));
}

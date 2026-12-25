//! Loudness in the interface.
//!
//! - [`section`]: the Audio panel's loudness readout (M, S, I in LUFS, LRA in LU, true peak in dBTP,
//!   elapsed time), a short-term bar coloured against the target, Reset, Analyze Composition, the
//!   target picker and the last analysis of the comp (with a "stale" badge once the project changed).
//! - [`edit_meter`]: the small master meter at the bottom of the Edit view's track-header column.
//!
//! The numbers come from the preview meter: `AudioPlayback::loudness` (what the device has played,
//! minus its latency), which `EffectcraftApp::frame` publishes with
//! `effectcraft_engine::commands::audio::set_preview_meter` each frame; the same snapshot is what
//! the `audio.meter` command returns. Buttons run the `audio.*` commands. Every drawn string goes
//! through `tr()` (this file is in `i18n::ui::tests::CONVERTED`).

use effectcraft_engine::commands::audio::{last_analysis, preview_meter};
use effectcraft_engine::effects::loudness::Snapshot;
use egui::{Align2, Color32, Painter, Rect, Sense, Stroke, pos2, vec2};
use serde_json::{Value, json};

use crate::audio::METER_FLOOR;
use crate::i18n::{tr, tr_args};
use crate::theme::Tokens;
use crate::{EffectcraftApp, widgets};

/// The loudness targets of the picker (LUFS): streaming (the default), a quieter streaming level,
/// EBU R128 broadcast and ATSC A/85 broadcast.
pub const TARGETS: [f64; 4] = [-14.0, -16.0, -23.0, -24.0];
/// The target defaults to −14 LUFS and is kept in egui memory, not in the settings.
pub const DEFAULT_TARGET: f64 = -14.0;
/// A true peak at or above this is shown red (dBTP).
pub const TRUE_PEAK_LIMIT: f64 = -1.0;
/// Height the full section needs; a shorter region gets one line of readouts.
const FULL_HEIGHT: f32 = 92.0;
/// Height of the Edit view's master meter band.
pub const EDIT_BAND_H: f32 = 44.0;
/// The short-term bar spans this many LU below and above the target (the EBU "+9" scale).
const BAR_BELOW: f64 = 18.0;
const BAR_ABOVE: f64 = 9.0;

fn green() -> Color32 {
    Color32::from_rgb(0x3c, 0xc8, 0x5a)
}
fn yellow() -> Color32 {
    Color32::from_rgb(0xe6, 0xc8, 0x3c)
}
fn red() -> Color32 {
    Color32::from_rgb(0xe6, 0x46, 0x3c)
}

/// The colour of a short-term loudness against the target: green within ±1 LU, yellow within ±3 LU,
/// red beyond.
pub fn target_color(short_term: f64, target: f64) -> Color32 {
    let off = (short_term - target).abs();
    if off <= 1.0 {
        green()
    } else if off <= 3.0 {
        yellow()
    } else {
        red()
    }
}

/// A value for display: one decimal, or an em dash for "not measured".
pub fn value_text(v: Option<f64>) -> String {
    v.map_or_else(|| "—".to_string(), |x| format!("{x:.1}"))
}

/// `m:ss` (or `h:mm:ss`).
pub fn clock_text(seconds: f64) -> String {
    let s = seconds.max(0.0) as u64;
    if s >= 3600 { format!("{}:{:02}:{:02}", s / 3600, s / 60 % 60, s % 60) } else { format!("{}:{:02}", s / 60, s % 60) }
}

fn target_id() -> egui::Id {
    egui::Id::unique("loudness-target")
}

/// The target picked in the Audio panel (LUFS).
pub fn target(ctx: &egui::Context) -> f64 {
    ctx.data(|d| d.get_temp::<f64>(target_id())).unwrap_or(DEFAULT_TARGET)
}

/// The colour of a bar segment starting at `db` (the Audio panel's: red above −3, yellow above −12).
fn segment_color(db: f32) -> Color32 {
    if db > -3.0 {
        red()
    } else if db > -12.0 {
        yellow()
    } else {
        green()
    }
}

/// Run a command; a failure goes to the status bar.
fn run(app: &mut EffectcraftApp, id: &str, params: Value) {
    if let Err(e) = app.session.execute(id, params) {
        app.ui.status = e.to_string();
    }
}

/// One readout: a dim key, then the value (and its unit when there is room).
#[allow(clippy::too_many_arguments)]
fn readout(app: &mut EffectcraftApp, p: &Painter, cell: Rect, id: &str, key: &str, value: Option<f64>, unit: &str, color: Color32) {
    let t = app.tokens;
    let key_w = 18.0;
    let text = value_text(value);
    let shown = if cell.width() >= 104.0 && value.is_some() { format!("{text} {unit}") } else { text.clone() };
    widgets::text_fit(p, pos2(cell.min.x, cell.center().y), Align2::LEFT_CENTER, key, Tokens::ui(10.0), key_w, t.text_dim);
    widgets::text_fit(p, pos2(cell.min.x + key_w, cell.center().y), Align2::LEFT_CENTER, &shown, Tokens::ui(12.0), (cell.width() - key_w).max(0.0), color);
    let label = if value.is_some() { format!("{text} {unit}") } else { text };
    app.auto.add(id, cell, &label);
}

/// What an export of the active comp will be normalised to: the target of the
/// first queued (not yet rendered) Render Queue item of the comp with Output Module ▸ Loudness on.
pub fn export_target(app: &EffectcraftApp) -> Option<f64> {
    use effectcraft_engine::project::render_queue::RenderStatus;
    let cid = app.session.active_comp_id()?;
    app.session.project.render_queue.iter().filter(|it| it.comp == cid && matches!(it.status, RenderStatus::Queued)).find_map(|it| it.output.loudness.target())
}

/// "export: normalised to −14 LUFS" at the right of the integrated readout's
/// `cell`, when [`export_target`] has one and the cell has room next to the value.
fn export_hint(app: &mut EffectcraftApp, p: &Painter, cell: Rect) {
    let Some(target) = export_target(app) else { return };
    let text = tr_args("export: normalised to {} LUFS", &[&format!("{target:.0}")]);
    let room = Rect::from_min_max(pos2(cell.min.x + 110.0, cell.min.y), pos2(cell.max.x - 4.0, cell.max.y));
    if room.width() < 60.0 {
        return;
    }
    widgets::text_fit(p, pos2(room.max.x, room.center().y), Align2::RIGHT_CENTER, &text, Tokens::ui(10.0), room.width(), app.tokens.text_faint);
    app.auto.add("audio.loudness.exportHint", room, &text);
}

/// The Audio panel's loudness section in `r`. A region shorter than [`FULL_HEIGHT`] gets one line
/// (M, S, I, true peak); one too small for that draws nothing.
pub fn section(app: &mut EffectcraftApp, ui: &mut egui::Ui, r: Rect) {
    if r.width() < 120.0 || r.height() < 18.0 {
        return;
    }
    let t = app.tokens;
    let ctx = ui.ctx().clone();
    let p = ui.painter().with_clip_rect(r);
    let snap: Option<Snapshot> = preview_meter();
    let target = target(&ctx);
    let short_color = snap.and_then(|s| s.short_term).map_or(t.hot_text, |s| target_color(s, target));
    let peak_color = if snap.and_then(|s| s.true_peak).is_some_and(|tp| tp >= TRUE_PEAK_LIMIT) { red() } else { t.hot_text };
    let value = |f: fn(&Snapshot) -> Option<f64>| snap.as_ref().and_then(f);

    if r.height() < FULL_HEIGHT {
        // The last analysis stays readable at any height: under the readouts when
        // there is a second line, else in the right 40% of the single line.
        let running = app.session.jobs().into_iter().find(|j| j.kind == "loudness");
        let text = analysis_text(app, running.as_ref().map(|j| j.fraction.unwrap_or(0.0)));
        let two_lines = r.height() >= 36.0;
        let row_w = if two_lines || r.width() < 360.0 { r.width() } else { r.width() * 0.6 };
        let cell_w = row_w / 4.0;
        let cell = |i: f32| Rect::from_min_size(pos2(r.min.x + i * cell_w, r.min.y), vec2(cell_w, 18.0));
        readout(app, &p, cell(0.0), "audio.loudness.momentary", "M", value(|s| s.momentary), "LUFS", t.hot_text);
        readout(app, &p, cell(1.0), "audio.loudness.shortTerm", "S", value(|s| s.short_term), "LUFS", short_color);
        readout(app, &p, cell(2.0), "audio.loudness.integrated", "I", value(|s| s.integrated), "LUFS", t.hot_text);
        export_hint(app, &p, cell(2.0));
        readout(app, &p, cell(3.0), "audio.loudness.truePeak", "TP", value(|s| s.true_peak), "dBTP", peak_color);
        let line = if two_lines {
            Some(Rect::from_min_size(pos2(r.min.x, r.min.y + 20.0), vec2(r.width(), 14.0)))
        } else if row_w < r.width() {
            Some(Rect::from_min_max(pos2(r.min.x + row_w + 6.0, r.min.y), pos2(r.max.x, r.min.y + 18.0)))
        } else {
            None
        };
        if let Some(line) = line {
            widgets::text_fit(
                &p,
                line.left_center(),
                Align2::LEFT_CENTER,
                &text.0,
                Tokens::ui(11.0),
                line.width(),
                if text.1 { t.warning } else { t.text_dim },
            );
            app.auto.add("audio.loudness.last", line, &text.0);
        }
        return;
    }

    // Readouts: two rows of three.
    let cell_w = r.width() / 3.0;
    let cell = |col: f32, row: f32| Rect::from_min_size(pos2(r.min.x + col * cell_w, r.min.y + row * 20.0), vec2(cell_w, 20.0));
    readout(app, &p, cell(0.0, 0.0), "audio.loudness.momentary", "M", value(|s| s.momentary), "LUFS", t.hot_text);
    readout(app, &p, cell(1.0, 0.0), "audio.loudness.shortTerm", "S", value(|s| s.short_term), "LUFS", short_color);
    readout(app, &p, cell(2.0, 0.0), "audio.loudness.integrated", "I", value(|s| s.integrated), "LUFS", t.hot_text);
    export_hint(app, &p, cell(2.0, 0.0));
    readout(app, &p, cell(0.0, 1.0), "audio.loudness.lra", "LRA", value(|s| s.lra), "LU", t.hot_text);
    readout(app, &p, cell(1.0, 1.0), "audio.loudness.truePeak", "TP", value(|s| s.true_peak), "dBTP", peak_color);
    let elapsed = snap.map_or_else(|| "—".to_string(), |s| clock_text(s.seconds));
    let time_cell = cell(2.0, 1.0);
    widgets::text_fit(&p, pos2(time_cell.min.x, time_cell.center().y), Align2::LEFT_CENTER, &elapsed, Tokens::ui(12.0), time_cell.width(), t.text_dim);
    app.auto.add("audio.loudness.elapsed", time_cell, &elapsed);

    // The short-term bar, on the EBU +9 style scale around the target.
    let bar = Rect::from_min_size(pos2(r.min.x, r.min.y + 46.0), vec2(r.width(), 10.0));
    p.rect_filled(bar, 2.0, t.field_bg);
    let span = BAR_BELOW + BAR_ABOVE;
    if let Some(s) = snap.and_then(|s| s.short_term) {
        let f = (((s - target) + BAR_BELOW) / span).clamp(0.0, 1.0) as f32;
        p.rect_filled(Rect::from_min_max(bar.min, pos2(bar.min.x + bar.width() * f, bar.max.y)), 2.0, target_color(s, target));
    }
    let zero = bar.min.x + bar.width() * (BAR_BELOW / span) as f32;
    p.line_segment([pos2(zero, bar.min.y - 2.0), pos2(zero, bar.max.y + 2.0)], Stroke::new(1.5, t.text));
    app.auto.add("audio.loudness.bar", bar, &tr_args("Short-term loudness against {} LUFS", &[&format!("{target:.0}")]));

    // Buttons: Reset, Analyze Composition (Cancel while it runs) and the target picker.
    let row_y = r.min.y + 62.0;
    let mut x = r.min.x;
    let mut place = |w: f32| -> Option<Rect> {
        let rect = Rect::from_min_size(pos2(x, row_y), vec2(w, 22.0));
        x += w + 6.0;
        (rect.max.x <= r.max.x).then_some(rect)
    };
    let running = app.session.jobs().into_iter().find(|j| j.kind == "loudness");
    if let Some(rect) = place(58.0) {
        let resp = widgets::text_button(ui, rect, tr("Reset"), false, &t, egui::Id::unique("loudness-reset"));
        app.auto.add("audio.loudness.reset", rect, "Reset");
        if resp.on_hover_text(tr("Clear the integrated loudness, range and peaks and measure again")).clicked() {
            run(app, "audio.resetLoudness", json!({}));
        }
    }
    if let Some(rect) = place(if running.is_some() { 150.0 } else { 160.0 }) {
        let (text, english) = if running.is_some() { (tr("Cancel Analysis"), "Cancel Analysis") } else { (tr("Analyze Timeline"), "Analyze Timeline") };
        let resp = widgets::text_button(ui, rect, text, running.is_none(), &t, egui::Id::unique("loudness-analyze"));
        app.auto.add("audio.loudness.analyze", rect, english);
        if resp.on_hover_text(tr("Measure the whole work area of the composition in the background")).clicked() {
            match &running {
                Some(job) => run(app, "jobs.cancel", json!({"job": job.id})),
                None => run(app, "audio.analyzeLoudness", json!({})),
            }
        }
    }
    if let Some(rect) = place(92.0) {
        let pid = egui::Id::unique("loudness-target-pop");
        let text = format!("{target:.0} LUFS");
        if widgets::dropdown(ui, rect, &text, &t, pid.with("btn")).on_hover_text(tr("The loudness the short-term bar is measured against")).clicked() {
            let open = widgets::popup_is_open(ui, pid);
            ui.data_mut(|d| d.insert_temp(pid.with("open"), !open));
        }
        app.auto.add("audio.loudness.target", rect, &text);
        if widgets::popup_is_open(ui, pid) {
            let current = TARGETS.iter().position(|v| (*v - target).abs() < 1e-9);
            let chosen = widgets::popup_list(ui, pid, rect.left_bottom() + vec2(0.0, 2.0), rect, TARGETS.len(), 0, |ui| {
                ui.set_min_width(rect.width());
                let mut chosen = None;
                for (i, v) in TARGETS.iter().enumerate() {
                    let label = format!("{v:.0} LUFS");
                    let resp = ui.selectable_label(current == Some(i), label.as_str());
                    app.auto.add(&format!("audio.loudness.target.{i}"), resp.rect, &label);
                    if resp.clicked() {
                        chosen = Some(i);
                    }
                }
                chosen
            });
            if let Some(i) = chosen {
                ctx.data_mut(|d| d.insert_temp(target_id(), TARGETS[i]));
            }
        }
    }

    // The last analysis of this composition.
    {
        // Between FULL_HEIGHT and FULL_HEIGHT + 14 the line sits at the bottom edge.
        let y = (r.max.y - 14.0).max(r.min.y + 84.0).min(r.min.y + 90.0);
        let line = Rect::from_min_size(pos2(r.min.x, y), vec2(r.width(), 14.0));
        let text = analysis_text(app, running.as_ref().map(|j| j.fraction.unwrap_or(0.0)));
        widgets::text_fit(&p, line.left_center(), Align2::LEFT_CENTER, &text.0, Tokens::ui(11.0), line.width(), if text.1 { t.warning } else { t.text_dim });
        app.auto.add("audio.loudness.last", line, &text.0);
    }
}

/// The "last analysis" line and whether it is stale.
fn analysis_text(app: &EffectcraftApp, running: Option<f64>) -> (String, bool) {
    if let Some(fraction) = running {
        return (tr_args("Analyzing... {}%", &[&format!("{:.0}", fraction * 100.0)]), false);
    }
    let Some(cid) = app.session.active_comp_id() else { return (tr("No analysis yet").to_string(), false) };
    let Some(last) = last_analysis(&app.session, cid) else { return (tr("No analysis yet").to_string(), false) };
    let get = |k: &str| last.result.get(k).and_then(Value::as_f64);
    let mut text =
        tr_args("Analysis: I {} LUFS, LRA {} LU, TP {} dBTP", &[&value_text(get("integrated")), &value_text(get("lra")), &value_text(get("truePeak"))]);
    if last.stale {
        text.push_str("  (");
        text.push_str(tr("stale"));
        text.push(')');
    }
    (text, last.stale)
}

/// The Edit view's master meter, in `band` at the bottom of the track-header column: left / right
/// peak bars (the Audio panel's 1.5 dB segments), the short-term loudness and a true-peak lamp.
/// Returns whether it was clicked (the caller opens the Audio panel).
pub fn edit_meter(app: &mut EffectcraftApp, ui: &mut egui::Ui, band: Rect) -> bool {
    let t = app.tokens;
    let p = ui.painter().with_clip_rect(band);
    p.rect_filled(band, 0.0, t.panel_bg);
    p.line_segment([band.left_top(), band.right_top()], Stroke::new(1.0, t.separator));
    let m = app.meter;
    let bar_x = band.min.x + 20.0;
    let bar_w = 84.0;
    for c in 0..2 {
        let y = band.min.y + 8.0 + c as f32 * 13.0;
        let bar = Rect::from_min_size(pos2(bar_x, y), vec2(bar_w, 9.0));
        p.rect_filled(bar, 1.0, t.field_bg);
        let x_of = |db: f32| bar.min.x + bar_w * (1.0 - db.clamp(METER_FLOOR, 0.0) / METER_FLOOR);
        let level = m.level_db[c].min(0.0);
        let mut db = METER_FLOOR;
        while db < level {
            let hi = (db + 1.5).min(level);
            p.rect_filled(Rect::from_min_max(pos2(x_of(db), bar.min.y + 1.0), pos2(x_of(hi), bar.max.y - 1.0)), 0.0, segment_color(db));
            db += 1.5;
        }
        if m.peak_db[c] > METER_FLOOR {
            let px = x_of(m.peak_db[c]);
            p.line_segment([pos2(px, bar.min.y), pos2(px, bar.max.y)], Stroke::new(2.0, segment_color(m.peak_db[c])));
        }
        p.text(pos2(band.min.x + 10.0, bar.center().y), Align2::CENTER_CENTER, if c == 0 { "L" } else { "R" }, Tokens::ui(9.0), t.text_dim);
    }
    let snap = if app.audio.is_some() { preview_meter() } else { None };
    let tx = bar_x + bar_w + 8.0;
    let room = (band.max.x - tx - 4.0).max(0.0);
    let target = target(ui.ctx());
    let s_color = snap.and_then(|s| s.short_term).map_or(t.text_dim, |s| target_color(s, target));
    let s_text = format!("S {}", value_text(snap.and_then(|s| s.short_term)));
    widgets::text_fit(&p, pos2(tx, band.min.y + 13.0), Align2::LEFT_CENTER, &s_text, Tokens::ui(11.0), room, s_color);
    let tp = snap.and_then(|s| s.true_peak);
    let hot = tp.is_some_and(|v| v >= TRUE_PEAK_LIMIT);
    p.circle_filled(pos2(tx + 4.0, band.min.y + 30.0), 3.5, if hot { red() } else { t.field_border });
    widgets::text_fit(
        &p,
        pos2(tx + 12.0, band.min.y + 30.0),
        Align2::LEFT_CENTER,
        &value_text(tp),
        Tokens::ui(10.0),
        (room - 12.0).max(0.0),
        if hot { red() } else { t.text_dim },
    );
    let resp = ui.interact(band, egui::Id::unique("edit-master-meter"), Sense::click());
    app.auto.add("edit.masterMeter", band, &format!("Master meter {s_text}"));
    resp.on_hover_text(tr("Master level and short-term loudness. Click for the Audio panel.")).clicked()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_target_colour_follows_the_distance() {
        assert_eq!(target_color(-14.5, -14.0), green());
        assert_eq!(target_color(-13.0, -14.0), green());
        assert_eq!(target_color(-16.5, -14.0), yellow());
        assert_eq!(target_color(-11.2, -14.0), yellow());
        assert_eq!(target_color(-20.0, -14.0), red());
        assert_eq!(target_color(-9.0, -14.0), red());
    }

    #[test]
    fn values_and_times_are_formatted() {
        assert_eq!(value_text(Some(-23.04)), "-23.0");
        assert_eq!(value_text(None), "—");
        assert_eq!(clock_text(0.0), "0:00");
        assert_eq!(clock_text(75.9), "1:15");
        assert_eq!(clock_text(3725.0), "1:02:05");
    }

    #[test]
    fn the_default_target_is_one_of_the_choices() {
        assert!(TARGETS.contains(&DEFAULT_TARGET));
    }
}

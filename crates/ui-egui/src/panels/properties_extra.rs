//! The Properties panel's sections after Layer Transform, as the Timeline twirls show
//! them: **Material Options** (a 3D layer), **Light Options** (a light) and **Audio** (the Audio Levels
//! of a layer with sound and no picture, which also has no Layer Transform). Each row is a name and a
//! value editor (a number, a check box, a choice, a colour); an edit is a `prop.set` like the
//! Timeline's, so both panels agree. each row has the stopwatch (key navigator once animated) and a
//! sound layer's waveform sits under its Audio Levels.

use effectcraft_engine::keyframe::{TextDoc, Value};
use effectcraft_engine::project::edit_sequence::{source_has_audio, source_has_video};
use effectcraft_engine::project::{Layer, ParamUi, Project, Property};
use effectcraft_engine::render::EvalCtx;
use egui::{Align2, Rect, Sense, Stroke, pos2, vec2};
use serde_json::json;

use crate::i18n::tr;
use crate::theme::Tokens;
use crate::{EffectcraftApp, widgets};

type Actions = Vec<(String, serde_json::Value)>;

const ROW_H: f32 = 22.0;

/// A layer with sound and no picture (music, a voice track): the Properties panel shows its Audio
/// Levels instead of a Layer Transform that does nothing for it.
pub fn is_audio_only(project: &Project, layer: &Layer) -> bool {
    source_has_audio(project, layer) && !source_has_video(project, layer)
}

/// The match ids of the property groups the panel shows after (or instead of) Layer Transform for
/// `layer`: its Material Options (3D layers), Light Options (lights) and Audio (sound-only layers).
pub fn shown_groups(project: &Project, layer: &Layer) -> Vec<&'static str> {
    let mut out = vec![];
    if is_audio_only(project, layer) && layer.props.sub("audio").is_some() {
        out.push("audio");
    }
    if (layer.is_3d() || layer.source.is_model()) && !layer.is_light() && !layer.is_camera() && layer.props.sub("materialOptions").is_some() {
        out.push("materialOptions");
    }
    if layer.is_light() && layer.props.sub("lightOptions").is_some() {
        out.push("lightOptions");
    }
    out
}

/// The Audio Track popup of a footage layer that has a picture (audio-only layers show
/// their whole Audio group): `Some` when its file has two or more audio tracks.
pub fn video_layer_track_prop<'a>(project: &Project, layer: &'a Layer) -> Option<&'a Property> {
    if is_audio_only(project, layer) {
        return None;
    }
    layer.props.prop(effectcraft_engine::project::audio_tracks::PATH).filter(|_| effectcraft_engine::project::audio_tracks::layer_options(layer).len() >= 2)
}

/// The sections for `layer`, drawn from `y`; returns the y below them.
#[allow(clippy::too_many_arguments)]
pub(super) fn sections(
    app: &mut EffectcraftApp,
    ui: &mut egui::Ui,
    p: &egui::Painter,
    layer: &Layer,
    ectx: &EvalCtx,
    x0: f32,
    w: f32,
    mut y: f32,
    actions: &mut Actions,
) -> f32 {
    for id in shown_groups(ectx.project, layer) {
        let Some(g) = layer.props.sub(id) else { continue };
        let t = app.tokens;
        p.line_segment([pos2(x0 - 4.0, y - 4.0), pos2(x0 + w + 4.0, y - 4.0)], egui::Stroke::new(1.0, t.separator));
        let title = tr(&g.name).to_string();
        p.text(pos2(x0, y + ROW_H / 2.0 + 4.0), Align2::LEFT_CENTER, &title, Tokens::semibold(12.0), t.text);
        app.auto.add(&format!("properties.{id}"), Rect::from_min_size(pos2(x0, y + 4.0), vec2(w, ROW_H)), &g.name);
        // Material Options show their own rows (the PBR mapping and presets are gone).
        y += ROW_H + 6.0;
        for pr in g.props() {
            if matches!(pr.ui, ParamUi::Hidden | ParamUi::Layer) {
                continue;
            }
            row(app, ui, p, layer, pr, ectx, Rect::from_min_size(pos2(x0, y), vec2(w, ROW_H)), actions);
            y += ROW_H;
            y = super::properties::expression_row(app, ui, p, layer, pr, x0, w, y, actions);
        }
        if id == "audio" {
            y = waveform_strip(app, ui, p, layer, ectx, x0, w, y);
        }
        y += 10.0;
    }
    // A movie layer shows just its Audio Track choice (the rest of Audio is in the Layer view).
    if let Some(pr) = video_layer_track_prop(ectx.project, layer) {
        let t = app.tokens;
        p.line_segment([pos2(x0 - 4.0, y - 4.0), pos2(x0 + w + 4.0, y - 4.0)], egui::Stroke::new(1.0, t.separator));
        // (the Audio group's own name, as the sections above title theirs: review)
        let title = layer.props.sub("audio").map(|g| tr(&g.name).to_string()).unwrap_or_default();
        p.text(pos2(x0, y + ROW_H / 2.0 + 4.0), Align2::LEFT_CENTER, title, Tokens::semibold(12.0), t.text);
        app.auto.add("properties.audioTrack", Rect::from_min_size(pos2(x0, y + 4.0), vec2(w, ROW_H)), "Audio Track");
        y += ROW_H + 6.0;
        row(app, ui, p, layer, pr, ectx, Rect::from_min_size(pos2(x0, y), vec2(w, ROW_H)), actions);
        y += ROW_H + 10.0;
    }
    y
}

/// One row: the name, then the editor for the property's kind.
#[allow(clippy::too_many_arguments)]
fn row(app: &mut EffectcraftApp, ui: &mut egui::Ui, p: &egui::Painter, layer: &Layer, pr: &Property, ectx: &EvalCtx, r: Rect, actions: &mut Actions) {
    let t = app.tokens;
    let vt = t.for_value(pr.has_expression());
    let (cy, uid, lid) = (r.center().y, pr.uid, layer.id.0);
    let base = format!("properties.prop.{uid}");
    stopwatch(app, ui, p, layer, pr, ectx, r, actions);
    p.text(pos2(r.min.x + 42.0, cy), Align2::LEFT_CENTER, tr(&pr.name), Tokens::ui(12.0), t.text);
    let vx = r.min.x + (r.width() * 0.5).max(130.0);
    // Hollistic: right-click the name for the property's menu.
    let label = Rect::from_min_max(pos2(r.min.x + 42.0, r.min.y), pos2(vx - 20.0, r.max.y));
    let lresp = ui.interact(label, egui::Id::unique(("props-x-label", uid)), Sense::click());
    app.auto.add(&format!("{base}.label"), label, &pr.name);
    crate::widgets::context_menu(&lresp, |ui| super::prop_menu::menu(ui, &mut app.auto, &base, layer, pr, actions));
    let merge = format!("props-{uid}");
    let scrub = ui.ctx().dragged_id().is_some() && ui.input(|i| i.pointer.is_decidedly_dragging());
    let set = |actions: &mut Actions, v: serde_json::Value, step: bool| {
        let merge = if step { serde_json::Value::Null } else { json!(merge) };
        actions.push(("prop.set".into(), json!({"layer": lid, "prop": uid, "value": v, "merge": merge, "selected": true, "offset": scrub && !step})))
    };
    let value = ectx.value(layer, pr);
    match (&value, &pr.ui) {
        (Value::Scalar(v), ui_kind) => {
            let (range, suffix, speed) = match ui_kind {
                ParamUi::Slider { min, max, .. } => ((*min, *max), "", widgets::slider_scrub_speed(ui_kind)),
                ParamUi::Percent => ((-1e6, 1e6), "%", 0.5),
                ParamUi::Angle => ((-1e9, 1e9), "°", 0.5),
                _ => ((-1e9, 1e9), "", 0.5),
            };
            let (vr, nv, _) = widgets::hot_number_at(
                ui,
                pos2(vx, cy - 9.0),
                egui::Id::unique(("props-x", uid)),
                *v,
                &widgets::HotSpec { speed, range, decimals: if (v - v.round()).abs() < 1e-6 { 0 } else { 1 }, suffix },
                &vt,
            );
            app.auto.add(&format!("{base}.value"), vr, &pr.name);
            if let Some(nv) = nv {
                set(actions, json!(nv), false);
            }
        }
        (Value::Vec2(_) | Value::Vec3(_), _) => {
            let c = value.components();
            let mut x = vx;
            for (d, comp) in c.iter().enumerate() {
                let (vr, nv, _) = widgets::hot_number_at(
                    ui,
                    pos2(x, cy - 9.0),
                    egui::Id::unique(("props-x", uid, d)),
                    *comp,
                    &widgets::HotSpec {
                        speed: 0.5,
                        range: (-1e9, 1e9),
                        decimals: if (comp - comp.round()).abs() < 1e-6 { 0 } else { 1 },
                        suffix: vec_suffix(pr),
                    },
                    &vt,
                );
                app.auto.add(&format!("{base}.value.{d}"), vr, &pr.name);
                if let Some(nv) = nv {
                    let mut nc = c.clone();
                    if let Some(slot) = nc.get_mut(d) {
                        *slot = nv;
                    }
                    set(actions, json!(nc), false);
                }
                x = vr.max.x + 10.0;
            }
        }
        (Value::Bool(b), _) => {
            let cr = Rect::from_min_size(pos2(vx, cy - 8.0), vec2(16.0, 16.0));
            if crate::a11y::named(widgets::checkbox(ui, cr, *b, &t, egui::Id::unique(("props-cb", uid))), &pr.name).changed() {
                set(actions, json!(!b), true);
            }
            app.auto.add(&format!("{base}.value"), cr, &pr.name);
        }
        (Value::Enum(i), _) => {
            if let Some(options) = layer.popup_options(pr) {
                let dr = Rect::from_min_size(pos2(vx, cy - 9.0), vec2((r.max.x - vx).clamp(60.0, 150.0), 18.0));
                let label = options.get(*i as usize).map(|o| tr(o).to_string()).unwrap_or_default();
                let pop = egui::Id::unique(("props-pop", uid));
                if widgets::dropdown(ui, dr, &label, &t, egui::Id::unique(("props-dd", uid))).clicked() {
                    widgets::open_popup(ui, pop);
                }
                app.auto.add(&format!("{base}.value"), dr, &pr.name);
                let shown: Vec<String> = options.iter().map(|o| tr(o).to_string()).collect();
                if let Some(ni) = widgets::popup_menu(ui, pop, dr.left_bottom(), &shown, Some(*i as usize)) {
                    set(actions, json!(ni), true);
                }
            }
        }
        (Value::Color(c), _) => {
            let sr = Rect::from_min_size(pos2(vx, cy - 7.0), vec2(26.0, 14.0));
            let resp = widgets::swatch(ui, sr, [c[0] as f32, c[1] as f32, c[2] as f32, 1.0], egui::Id::unique(("props-sw", uid, "col")), &t);
            app.auto.add(&format!("{base}.value"), sr, &pr.name);
            let pop = egui::Id::unique(("props-cpop", uid));
            if resp.clicked() {
                widgets::open_popup(ui, pop);
            }
            let mut rgb = [c[0] as f32, c[1] as f32, c[2] as f32];
            if widgets::color_popup(ui, pop, sr.left_bottom(), &mut rgb) {
                // A drag in the picker picks a colour, it isn't a scrub: the
                // other selected layers get this colour, not theirs plus the change.
                let v = json!([rgb[0], rgb[1], rgb[2], 1.0]);
                actions.push(("prop.set".into(), json!({"layer": lid, "prop": uid, "value": v, "merge": merge, "selected": true})));
            }
        }
        _ => {}
    }
}

/// The row's stopwatch (starts animating the property); once animated, the previous
/// key / key at the CTI / next key cells, as the Layer Transform rows have. Fork copy: upstream's
/// `transform_row` stays private.
#[allow(clippy::too_many_arguments)]
fn stopwatch(app: &mut EffectcraftApp, ui: &mut egui::Ui, p: &egui::Painter, layer: &Layer, pr: &Property, ectx: &EvalCtx, r: Rect, actions: &mut Actions) {
    let t = app.tokens;
    let (cy, uid, lid) = (r.center().y, pr.uid, layer.id.0);
    let base = format!("properties.prop.{uid}");
    // No stopwatch on a property that can't be animated (Audio Track, Preserve
    // Pitch), as in the Timeline: a click only gave "this property can't be animated".
    if pr.static_only {
        return;
    }
    if !pr.is_animated() {
        let swr = Rect::from_center_size(pos2(r.min.x + 16.0, cy), vec2(14.0, 14.0));
        let resp = ui.interact(swr, egui::Id::unique(("props-sw", uid)), Sense::click());
        crate::icons::paint(p, swr, crate::icons::Icon::Stopwatch, if resp.hovered() { t.text } else { t.text_dim });
        app.auto.add(&format!("{base}.stopwatch"), swr, &pr.name);
        if resp.clicked() {
            actions.push(("prop.toggleAnimation".into(), json!({"layer": lid, "prop": uid, "selected": true})));
        }
        return;
    }
    let half = ectx.comp.frame_duration().0 / 2;
    let on_key = pr.keys.iter().any(|k| (layer.comp_time(k.time).0 - ectx.time.0).abs() <= half);
    for (what, cx) in [("prev", r.min.x + 4.0), ("key", r.min.x + 16.0), ("next", r.min.x + 28.0)] {
        let cr = Rect::from_center_size(pos2(cx, cy), vec2(12.0, 16.0));
        let resp = ui.interact(cr, egui::Id::unique(("props-nav", uid, what)), Sense::click());
        let col = if resp.hovered() { t.text } else { t.text_dim };
        let c = cr.center();
        match what {
            "prev" => {
                p.add(egui::Shape::convex_polygon(vec![pos2(c.x + 3.0, c.y - 4.0), pos2(c.x - 3.0, c.y), pos2(c.x + 3.0, c.y + 4.0)], col, Stroke::NONE));
            }
            "next" => {
                p.add(egui::Shape::convex_polygon(vec![pos2(c.x - 3.0, c.y - 4.0), pos2(c.x + 3.0, c.y), pos2(c.x - 3.0, c.y + 4.0)], col, Stroke::NONE));
            }
            _ => {
                let d = 4.5;
                let pts = vec![pos2(c.x, c.y - d), pos2(c.x + d, c.y), pos2(c.x, c.y + d), pos2(c.x - d, c.y)];
                if on_key {
                    p.add(egui::Shape::convex_polygon(pts, t.keyframe, Stroke::NONE));
                } else {
                    p.add(egui::Shape::closed_line(pts, Stroke::new(1.0, col)));
                }
            }
        }
        app.auto.add(&format!("{base}.{what}Key"), cr, &pr.name);
        if resp.clicked() {
            match what {
                "prev" => actions.push(("time.go".into(), json!({"to": "prevKey", "prop": uid}))),
                "next" => actions.push(("time.go".into(), json!({"to": "nextKey", "prop": uid}))),
                _ => actions.push(("prop.toggleKey".into(), json!({"layer": lid, "prop": uid, "selected": true}))),
            }
        }
    }
}

/// A sound layer's waveform (its Audio Levels applied) under the Audio Levels row:
/// the layer's in-to-out span across the panel's width. Returns the y below it.
#[allow(clippy::too_many_arguments)]
fn waveform_strip(app: &mut EffectcraftApp, ui: &mut egui::Ui, p: &egui::Painter, layer: &Layer, ectx: &EvalCtx, x0: f32, w: f32, y: f32) -> f32 {
    const STRIP_H: f32 = 40.0;
    let Some(item) = super::waveform::audio_item(ectx.project, layer) else { return y };
    let r = Rect::from_min_size(pos2(x0, y + 2.0), vec2(w, STRIP_H));
    let t = app.tokens;
    p.rect_filled(r, 2.0, t.field_bg);
    let span = (layer.out_point.seconds() - layer.in_point.seconds()).max(1e-6);
    let tm = super::timeline_core::TMap { x0: r.min.x, start: layer.in_point.seconds(), pps: f64::from(r.width()) / span };
    let track = effectcraft_engine::project::audio_tracks::layer_track(layer);
    match super::waveform::summary(app, ui.ctx(), item, track) {
        Some(sum) => super::waveform::draw(&p.with_clip_rect(r), r, &tm, layer, &sum, egui::Color32::from_rgb(0x5f, 0xc8, 0x8a)),
        // The summary's thread repaints when it is done (a repaint every frame here
        // redrew the whole app while it read the file), and the Timeline's words (no tr(): this
        // panel isn't CONVERTED; translations are tabled).
        None => {
            p.text(r.center(), Align2::CENTER_CENTER, "Building waveform…", Tokens::ui(11.0), t.text_faint);
        }
    }
    app.auto.add("properties.waveform", r, "Waveform");
    y + STRIP_H + 6.0
}

/// The unit after a two- or three-part value: Audio Levels are decibels.
fn vec_suffix(pr: &Property) -> &'static str {
    if pr.name == "Audio Levels" { " dB" } else { "" }
}

// ---------------------------------------------------------------- the Text section

/// "Presets" at the right of the Text section's header row (at `y`):
/// the Text Animation section's Presets list, one click from the font rows (its own button sits
/// below the fold of a short Properties panel). A pick is `layer.applyTextPreset`.
#[allow(clippy::too_many_arguments)]
pub(super) fn text_presets_link(app: &mut EffectcraftApp, ui: &mut egui::Ui, p: &egui::Painter, layer: &Layer, x0: f32, w: f32, y: f32, actions: &mut Actions) {
    let t = app.tokens;
    let label = "Presets ▾";
    let g = p.layout_no_wrap(label.to_string(), Tokens::ui(12.0), t.accent);
    let r = Rect::from_min_size(pos2(x0 + w - g.size().x, y), vec2(g.size().x, ROW_H));
    let resp = ui.interact(r, egui::Id::unique("props-text-presets-top"), egui::Sense::click()).on_hover_text("Text Animation Presets");
    p.text(r.right_center(), Align2::RIGHT_CENTER, label, Tokens::ui(12.0), if resp.hovered() { t.accent_hover } else { t.accent });
    app.auto.add("properties.text.presets", r, "Text Animation Presets");
    let pop = egui::Id::unique("props-text-presets-top-pop");
    if resp.clicked() {
        widgets::open_popup(ui, pop);
    }
    if !widgets::popup_is_open(ui, pop) {
        return;
    }
    let presets = effectcraft_engine::text_presets();
    let names: Vec<String> = presets.iter().map(|(_, n)| n.clone()).collect();
    if let Some((id, _)) = widgets::popup_menu(ui, pop, r.left_bottom(), &names, None).and_then(|i| presets.get(i)) {
        actions.push(("layer.applyTextPreset".into(), json!({"layer": layer.id.0, "preset": id})));
    }
}

/// The stroke width Stroke's check box sets with it when it turns the
/// stroke on at 0 px (which draws nothing).
pub const STROKE_ON_WIDTH: f64 = 4.0;

/// The `layer.setText` parameters of the Fill / Stroke check box `key`
/// (`applyFill` / `applyStroke`) turned to `on`: a stroke turned on at width `stroke_width` 0 also
/// gets [`STROKE_ON_WIDTH`].
pub fn apply_toggle(key: &str, on: bool, stroke_width: f64) -> serde_json::Value {
    if key == "applyStroke" && on && stroke_width.is_finite() && stroke_width <= 0.0 {
        json!({key: true, "strokeWidth": STROKE_ON_WIDTH})
    } else {
        json!({key: on})
    }
}

/// The Font style drop-down's text: the text's style, or "Mixed" when
/// its character runs use more than one style (the drop-down showed the base style only).
/// The runs the text has (`TextDoc::runs`: a stale run past the end of a
/// shortened text read as Mixed), and the style alone (Bold in two fonts is Bold).
pub fn style_label(doc: &TextDoc) -> String {
    let mut seen: Vec<String> = vec![];
    for r in doc.runs().into_iter().filter(|r| r.len > 0) {
        if !seen.contains(&r.style.style) {
            seen.push(r.style.style);
        }
    }
    match seen.as_mut_slice() {
        [] => doc.style.clone(),
        [one] => std::mem::take(one),
        _ => "Mixed".into(),
    }
}

/// The text field's one draft: what is typed, for which comp and layer,
/// and what the field showed when typing began. [`flush_text_draft`] commits it once the field has
/// lost focus, whatever took it away (a click elsewhere, another layer selected, the panel closed).
#[derive(Clone, Debug)]
struct TextDraft {
    comp: u64,
    layer: u64,
    credits: bool,
    text: String,
    shown: String,
    edit: egui::Id,
}

fn draft_key() -> egui::Id {
    egui::Id::unique("props-text-box-draft")
}

/// A Text section's multi-line text field (a credits clip shows its credits
/// text: "Role: Name" lines). Typing goes to a draft; leaving the field commits it as one edit
/// (`layer.setText`, or `clip.setCredits` for credits, which rebuilds the clip) through
/// [`flush_text_draft`], to the layer it was typed for. Returns the y below.
pub(super) fn text_box(app: &mut EffectcraftApp, ui: &mut egui::Ui, layer: &Layer, doc: &TextDoc, x0: f32, w: f32, y: f32) -> f32 {
    let Some(cid) = app.session.active_comp_id() else { return y };
    let credits = app.session.active_comp().and_then(|c| effectcraft_engine::credits_text(c, layer.id));
    let shown = credits.clone().unwrap_or_else(|| doc.text.clone());
    let r = Rect::from_min_size(pos2(x0, y), vec2(w, 66.0));
    // One field (and focus) per layer: selecting another layer never carries the typing over.
    let edit = egui::Id::unique(("props-text-box", cid.0, layer.id.0));
    let draft: Option<TextDraft> = ui.data(|d| d.get_temp(draft_key())).filter(|d: &TextDraft| d.comp == cid.0 && d.layer == layer.id.0);
    let mut buf = draft.as_ref().map_or_else(|| shown.clone(), |d| d.text.clone());
    let mut child = ui.new_child(egui::UiBuilder::new().max_rect(r));
    let hint = tr(if credits.is_some() { "Role: Name" } else { "Text" });
    let resp = child.add(egui::TextEdit::multiline(&mut buf).id(edit).desired_width(w).desired_rows(3).hint_text(hint));
    if resp.has_focus() {
        let d =
            TextDraft { comp: cid.0, layer: layer.id.0, credits: credits.is_some(), shown: draft.map_or_else(|| shown.clone(), |d| d.shown), text: buf, edit };
        ui.data_mut(|m| m.insert_temp(draft_key(), d));
    }
    app.auto.add("properties.text.text", r, "Text");
    y + 72.0
}

/// Every frame, before the panels: a text field draft whose field no
/// longer has focus is committed as one edit to the comp and layer it was typed for (nothing when
/// the text didn't change).
pub fn flush_text_draft(app: &mut EffectcraftApp, ctx: &egui::Context) {
    let Some(d) = ctx.data(|m| m.get_temp::<TextDraft>(draft_key())) else { return };
    if ctx.memory(|m| m.has_focus(d.edit)) {
        return;
    }
    ctx.data_mut(|m| m.remove::<TextDraft>(draft_key()));
    if d.text == d.shown {
        return;
    }
    let (cmd, params) = if d.credits {
        ("clip.setCredits", json!({"comp": d.comp, "layers": [d.layer], "text": d.text}))
    } else {
        ("layer.setText", json!({"comp": d.comp, "layer": d.layer, "text": d.text}))
    };
    if let Err(e) = crate::menus::invoke(app, ctx, cmd, params) {
        app.ui.status = e;
    }
}

#[cfg(test)]
mod tests_text_section {
    use super::*;

    #[test]
    fn audio_levels_show_decibels() {
        let levels = Property::new(1, "levels", "Audio Levels", Value::Vec2([0.0, 0.0]));
        assert_eq!(vec_suffix(&levels), " dB");
        assert_eq!(vec_suffix(&Property::new(2, "x", "Anchor", Value::Vec2([0.0, 0.0]))), "");
    }
}

//! The Edit timeline's breadcrumb (where a nested sequence sits), the gap menu's
//! Fill rows and the opacity line on video clips.

use super::*;

// ---------------------------------------------------------------- breadcrumb

/// Height of the breadcrumb row.
pub(super) const CRUMB_H: f32 = 22.0;

/// The comps the open sequence sits in, outermost first, as clickable crumbs in `row` (each opens
/// its comp; ids `edit.breadcrumb.<i>`). Nothing for a top-level sequence: returns the height used.
pub(super) fn breadcrumb(
    app: &mut EffectcraftApp,
    ui: &mut egui::Ui,
    p: &egui::Painter,
    t: &Tokens,
    cid: effectcraft_engine::project::ItemId,
    row: Rect,
    actions: &mut Vec<(String, Value)>,
) -> f32 {
    let chain = super::super::precomp::chain(&app.session.project, cid, &app.session.state.open_comps);
    if chain.len() < 2 {
        return 0.0;
    }
    let row = Rect::from_min_max(row.min, pos2(row.max.x, row.min.y + CRUMB_H));
    p.rect_filled(row, 0.0, t.panel_bg);
    let mut x = row.min.x + 8.0;
    for (i, id) in chain.iter().enumerate() {
        let name = app.session.project.item(*id).map(|it| it.name.clone()).unwrap_or_default();
        let last = i + 1 == chain.len();
        let g = p.layout_no_wrap(name.clone(), Tokens::ui(11.5), if last { t.text } else { t.accent });
        let r = Rect::from_min_size(pos2(x, row.center().y - g.size().y / 2.0), g.size());
        let resp = ui.interact(r, egui::Id::unique(("edit-breadcrumb", i)), Sense::click());
        p.galley(r.min, g, t.text);
        app.auto.add(&format!("edit.breadcrumb.{i}"), r, &name);
        if resp.clicked() && !last {
            actions.push(("comp.open".into(), json!({"comp": id.0})));
        }
        x = r.max.x + 6.0;
        if !last {
            p.text(pos2(x, row.center().y), Align2::LEFT_CENTER, "▸", Tokens::ui(11.0), t.text_faint);
            x += 14.0;
        }
    }
    CRUMB_H
}

// ---------------------------------------------------------------- Fill Gap

/// The gap menu's Fill rows on video track `lane` at `tt` s: a black solid, or (with a clip before
/// the gap) its last frame.
pub(super) fn fill_gap_rows(ui: &mut egui::Ui, app: &EffectcraftApp, comp: &Comp, lane: u16, tt: f64, actions: &mut Vec<(String, Value)>) {
    let lay = edit_sequence::layout(&app.session.project, comp);
    let on: Vec<&Layer> = lay.bars.iter().filter(|b| b.kind == BarKind::Video && b.lane == lane).filter_map(|b| comp.layer(b.layer)).collect();
    let before = on.iter().any(|l| l.out_point.seconds() <= tt + 1e-9);
    // A gap with no clip after it runs to the sequence end (an empty track: from 0); at the end there is nothing to fill.
    let start = on.iter().map(|l| l.out_point.seconds()).filter(|e| *e <= tt + 1e-9).fold(0.0, f64::max);
    let end = on.iter().map(|l| l.in_point.seconds()).filter(|i| *i > tt - 1e-9).fold(comp.duration.seconds(), f64::min);
    let room = tt < comp.duration.seconds() - 1e-9 && end > start + 1e-9;
    let solid =
        ui.add_enabled(room, egui::Button::new("Fill with Black Color Clip")).on_disabled_hover_text("No gap to fill here: this is the end of the sequence");
    if solid.clicked() {
        actions.push(("clip.fillGap".into(), json!({"lane": lane, "time": tt, "with": "solid"})));
        ui.close();
    }
    if before && ui.add_enabled(room, egui::Button::new("Fill with Freeze Frame")).clicked() {
        actions.push(("clip.fillGap".into(), json!({"lane": lane, "time": tt, "with": "freeze"})));
        ui.close();
    }
}

// ---------------------------------------------------------------- opacity line

fn lines_id() -> egui::Id {
    egui::Id::unique("edit-opacity-lines")
}

/// Opacity Lines is on (the toolbar toggle; kept with the editor's view state, not the project).
pub(super) fn opacity_lines(ctx: &egui::Context) -> bool {
    ctx.data_mut(|d| d.get_persisted::<bool>(lines_id())).unwrap_or(false)
}

pub(super) fn toggle_opacity_lines(ctx: &egui::Context) {
    let on = opacity_lines(ctx);
    ctx.data_mut(|d| d.insert_persisted(lines_id(), !on));
}

/// The y of opacity `v` (0-100) in a clip bar `r`.
fn line_y(r: Rect, v: f64) -> f32 {
    r.max.y - 3.0 - (r.height() - 6.0).max(1.0) * (v.clamp(0.0, 100.0) as f32 / 100.0)
}

/// The opacity at `y` in a clip bar `r`.
fn line_value(r: Rect, y: f32) -> f64 {
    (((r.max.y - 3.0 - y) / (r.height() - 6.0).max(1.0)) as f64 * 100.0).clamp(0.0, 100.0)
}

/// The x span of clip bar `r` the opacity line drags in: clear of the in / out edges, the fade
/// handles (where the timeline's hit test puts them), the clip's own transition overlap and the
/// overlap of a later clip on the same track that starts over it.
fn drag_span(comp: &Comp, hits: &[(Rect, Bar)], l: &Layer, b: &Bar, r: Rect, tm: &TMap) -> (f32, f32) {
    let m = l.clip.clone().unwrap_or_default();
    let fade = |f: Option<edit_sequence::Fade>| f.map(|f| f.len.seconds()).unwrap_or(0.0) as f32 * tm.pps as f32;
    let mut x0 = r.min.x + EDGE_PX;
    match transition_span(comp, l, false) {
        Some((_, ov)) => x0 = x0.max(tm.x(l.in_point.seconds() + ov.seconds()) + EDGE_PX),
        None if m.transition_in.is_none() => x0 = x0.max(r.min.x + fade(m.fade_in) + FADE_BAND),
        None => {}
    }
    let mut x1 = (r.max.x - EDGE_PX).min(r.max.x - fade(m.fade_out) - FADE_BAND);
    for (_, o) in hits.iter().filter(|(_, o)| o.kind == b.kind && o.lane == b.lane && o.layer != b.layer) {
        if let Some(n) = comp.layer(o.layer).filter(|n| n.in_point > l.in_point && n.in_point < l.out_point) {
            x1 = x1.min(tm.x(n.in_point.seconds()) - EDGE_PX);
        }
    }
    (x0, x1)
}

/// Video clips' Opacity as a line (when Opacity Lines is on): at the static value it drags
/// (`prop.set`, one undo step per drag, Shift: 0.1 % steps); keyed Opacity (fades and transitions
/// included) draws its envelope and doesn't drag. Registered after the lanes so it wins its band.
pub(super) fn opacity_line(app: &mut EffectcraftApp, ui: &mut egui::Ui, p: &egui::Painter, comp: &Comp, hits: &[(Rect, Bar)], tm: &TMap, lanes_rect: Rect) {
    if !opacity_lines(ui.ctx()) {
        return;
    }
    let p = p.with_clip_rect(lanes_rect);
    let colour = Color32::from_rgb(0xff, 0xd0, 0x4d);
    let razor = current_tool(ui.ctx()) == Tool::Razor;
    for (r, b) in hits.iter().filter(|(r, b)| b.kind == BarKind::Video && r.height() >= 12.0 && r.intersects(lanes_rect)) {
        let Some(l) = comp.layer(b.layer) else { continue };
        let Some(op) = l.props.prop(edit_sequence::OPACITY) else { continue };
        if !op.keys.is_empty() {
            let (x0, x1) = (r.min.x.max(lanes_rect.min.x), r.max.x.min(lanes_rect.max.x));
            let pts: Vec<Pos2> = (0..=((x1 - x0) / 3.0).ceil() as i32)
                .map(|k| {
                    let x = (x0 + k as f32 * 3.0).min(x1);
                    let v = match op.value_at(l.layer_time(Tick::from_seconds_f64(tm.t(x)))) {
                        effectcraft_engine::project::Value::Scalar(v) => v,
                        _ => 100.0,
                    };
                    pos2(x, line_y(*r, v))
                })
                .collect();
            p.add(egui::Shape::line(pts, Stroke::new(1.5, colour.gamma_multiply(0.8))));
            continue;
        }
        let v = match &op.value {
            effectcraft_engine::project::Value::Scalar(v) => *v,
            _ => continue,
        };
        let y = line_y(*r, v);
        // The clip's own handles win (its edges, fade handles, transition
        // overlaps): the line drags only between them, as the level line's priority is.
        let (x0, x1) = drag_span(comp, hits, l, b, *r, tm);
        // Hollistic: a locked clip's line and one under the Razor (which cuts there) only show.
        if l.switches.locked || razor {
            p.line_segment([pos2(r.min.x, y), pos2(r.max.x, y)], Stroke::new(1.5, colour));
            continue;
        }
        let band = Rect::from_min_max(pos2(x0, y - 4.0), pos2(x1.max(x0), y + 4.0)).intersect(lanes_rect);
        let resp = ui.interact(band, egui::Id::unique(("edit-opacity", l.id.0)), Sense::drag()).on_hover_cursor(egui::CursorIcon::ResizeVertical);
        app.auto.add(&format!("edit.opacity.{}", l.id.0), band, &format!("{v:.1}"));
        p.line_segment([pos2(r.min.x, y), pos2(r.max.x, y)], Stroke::new(if resp.hovered() || resp.dragged() { 2.5 } else { 1.5 }, colour));
        if resp.dragged()
            && let Some(pos) = ui.ctx().input(|i| i.pointer.interact_pos())
        {
            let raw = line_value(*r, pos.y);
            let nv = if ui.ctx().input(|i| i.modifiers.shift) { (raw * 10.0).round() / 10.0 } else { raw.round() };
            if (nv - v).abs() > 1e-9 {
                let key = format!("edit.opacity.{}", l.id.0);
                if let Err(e) = app.session.execute("prop.set", json!({"layer": l.id.0, "path": edit_sequence::OPACITY, "value": nv, "merge": key})) {
                    app.ui.status = e.to_string();
                }
            }
            resp.clone().on_hover_text_at_pointer(format!("{nv:.1} %"));
        } else if resp.hovered() {
            resp.clone().on_hover_text_at_pointer(format!("{v:.1} %"));
        }
        if resp.drag_stopped() {
            app.session.history.merge_key = None;
        }
    }
}

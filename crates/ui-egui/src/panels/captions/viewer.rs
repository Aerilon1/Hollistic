//! Captions in the Composition viewer.
//!
//! - **Drag** a caption with the Selection tool: the whole track moves (`captions.setPlacement`:
//!   its anchor at the height dropped on, and for a track kept to a side its side margin), one undo
//!   step per drag; **Alt-drag** moves only that caption (its Position, which the sync keeps as that
//!   caption's own). While dragging, the area captions may use (margins and safe zone) shows as
//!   guides with a hint chip.
//! - **Double-click** a caption: its text in an inline field over it. Enter writes it
//!   (`captions.editText`, back into the transcript), Ctrl+Enter splits the caption at the caret
//!   (`captions.split`), Esc leaves it as it was.
//! - The selected caption's track shows a **width handle** on either side of its line box (the
//!   track's `maxWidth`, through `fx_handles::draw_with`) and its **safe zone** (`SafeZone`) as a
//!   faint frame.
//!
//! A caption is found the way a click picks it (`edit_viewer::caption_at`: its glyph box, nothing
//! in front of it, Video on, not locked). Upstream's text editing keeps every other text layer, and
//! while it edits (`text_edit`) nothing here acts. `viewer.rs` calls in through two
//! caption hooks ([`hook`] before upstream's text editing, [`press`] in its press order,
//! after the path vertices); gesture state lives in egui's memory.

use effectcraft_engine::captions::place;
use effectcraft_engine::effects::handles::Handle;
use effectcraft_engine::geom::Mat3;
use effectcraft_engine::keyframe::Value as KV;
use effectcraft_engine::project::captions::{HAnchor, Placement, SafeZone};
use effectcraft_engine::project::{Comp, Layer, LayerId};
use effectcraft_engine::render::EvalCtx;
use egui::{Color32, Pos2, Rect, Stroke, StrokeKind, pos2, vec2};
use serde_json::{Value, json};

use crate::EffectcraftApp;
use crate::i18n::tr;
use crate::panels::captions_panel::{pending_edit, word_at};
use crate::panels::edit_viewer::caption_at;
use crate::panels::fx_handles::{self, HandleEdit, Target};
use crate::panels::viewer::{ViewerMap, layer_quad};
use crate::state::Tool;
use crate::theme::Tokens;

/// A caption being dragged.
#[derive(Clone, Debug)]
struct Drag {
    layer: LayerId,
    track: u64,
    /// Alt: only this caption.
    one: bool,
    /// Where the press was (comp pixels).
    start: [f64; 2],
    /// The caption's box when it started: [x0, y0, x1, y1] (comp pixels).
    bbox: [f64; 4],
    /// Its Position then.
    pos: [f64; 3],
    merge: String,
    /// The last parameters sent (a frame without a change sends nothing).
    sent: Option<Value>,
}

/// The inline text field of a double-clicked caption.
#[derive(Clone, Debug)]
struct Edit {
    layer: LayerId,
    text: String,
    old: String,
    caret: usize,
    /// It has had the keyboard (it asks for it until then: the double-click's own press would
    /// take it away again in the frame it opened).
    focused: bool,
    /// Frames it has asked for the keyboard without getting it.
    waited: u8,
}

fn drag_id() -> egui::Id {
    egui::Id::unique("captions-viewer-drag")
}

fn edit_id() -> egui::Id {
    egui::Id::unique("captions-viewer-edit")
}

fn field_id() -> egui::Id {
    egui::Id::unique("viewer.caption.edit")
}

/// The axis-aligned box of `l` in comp pixels.
fn bbox(ectx: &EvalCtx, l: &Layer) -> Option<[f64; 4]> {
    let (_, q, _) = layer_quad(ectx, l)?;
    let xs = q.map(|p| p[0]);
    let ys = q.map(|p| p[1]);
    let min = |v: [f64; 4]| v.into_iter().fold(f64::INFINITY, f64::min);
    let max = |v: [f64; 4]| v.into_iter().fold(f64::NEG_INFINITY, f64::max);
    Some([min(xs), min(ys), max(xs), max(ys)])
}

/// Track `track`'s placement as its captions use it (a track theme that places its words itself
/// wins, as in the sync).
fn placement(comp: &Comp, track: u64) -> Option<Placement> {
    let t = comp.captions.as_ref()?.track(track)?;
    Some(t.track_theme().layout.placement.unwrap_or(t.placement))
}

fn screen_rect(map: &ViewerMap, r: [f64; 4]) -> Rect {
    Rect::from_min_max(map.to_screen([r[0], r[1]]), map.to_screen([r[2], r[3]]))
}

/// The safe zone of `pl` in comp pixels (`None`: no zone).
pub fn safe_zone_rect(pl: &Placement, w: u32, h: u32) -> Option<[f64; 4]> {
    if pl.safe_zone == SafeZone::None {
        return None;
    }
    let [zt, zb, zl, zr] = pl.safe_zone.margins();
    let (w, h) = (f64::from(w.max(1)), f64::from(h.max(1)));
    let (sx, sy) = (w / 1080.0, h / 1920.0);
    Some([zl * sx, zt * sy, w - zr * sx, h - zb * sy])
}

/// The line box of `pl` across the comp: (its centre x, its width), in comp pixels.
pub fn line_box(pl: &Placement, w: u32, h: u32) -> (f64, f64) {
    let [l, _, r, _] = place::usable(pl, w, h);
    let mw = place::max_width(pl, w, h);
    let cx = match pl.h_anchor {
        HAnchor::Centre => (l + r) / 2.0,
        HAnchor::Left => l + mw / 2.0,
        HAnchor::Right => r - mw / 2.0,
    };
    (cx, mw)
}

/// `captions.setPlacement`'s parameters for a whole-track drag by `d` (comp pixels) of a caption
/// whose box was `bbox`: the anchor at the box's new centre height; a track kept to a side also
/// takes the box's new side as its margin (a centred one stays centred).
pub fn placement_params(comp: &Comp, track: u64, bbox: [f64; 4], d: [f64; 2]) -> Option<Value> {
    let pl = placement(comp, track)?;
    let (w, h) = (f64::from(comp.width.max(1)), f64::from(comp.height.max(1)));
    let anchor = (((bbox[1] + bbox[3]) / 2.0 + d[1]) / h).clamp(0.0, 1.0);
    let mut p = json!({"track": track, "anchor": anchor});
    match pl.h_anchor {
        HAnchor::Centre => {}
        HAnchor::Left => p["marginX"] = json!(((bbox[0] + d[0]) / w).clamp(0.0, 0.45)),
        HAnchor::Right => p["marginX"] = json!(((w - bbox[2] - d[0]) / w).clamp(0.0, 0.45)),
    }
    Some(p)
}

/// Whether a press at `cpt` belongs to a caption: the caption picked there, unless a selected
/// layer that is not a caption is under the point too (a selected layer is dragged where others
/// cover it, as upstream's pick does).
fn caption_under(app: &EffectcraftApp, ectx: &EvalCtx, cpt: [f64; 2]) -> Option<LayerId> {
    let id = caption_at(app, ectx, cpt)?;
    let sel = &app.session.state.selected_layers;
    let other = crate::panels::viewer::layers_at(ectx, cpt).any(|l| l.caption.is_none() && sel.contains(&l.id));
    (!other).then_some(id)
}

/// The press of a viewer drag with the Selection tool, in upstream's press order after the path
/// vertices and before its own layer gestures: a press on a caption starts a caption drag (and
/// selects the caption). True: the drag is ours, upstream starts none.
pub fn press(app: &mut EffectcraftApp, ui: &egui::Ui, ectx: &EvalCtx, map: &ViewerMap, press: Pos2, mods: egui::Modifiers) -> bool {
    if app.session.state.text_edit.is_some() {
        return false;
    }
    let start = map.to_comp(press);
    let Some(id) = caption_under(app, ectx, start) else { return false };
    let Some(l) = ectx.comp.layer(id) else { return false };
    let (Some(track), Some(bb), Some(tr_)) = (l.caption.as_ref().map(|m| m.track), bbox(ectx, l), l.transform()) else { return false };
    if !app.session.state.selected_layers.contains(&id) {
        let _ = app.session.execute("layer.select", json!({"layers": [id.0], "add": mods.shift}));
    }
    let n = ui.data(|d| d.get_temp::<u64>(drag_id().with("n"))).unwrap_or(0) + 1;
    ui.data_mut(|d| d.insert_temp(drag_id().with("n"), n));
    let pos = ectx.v3(l, tr_, "position", [0.0; 3]);
    // The box where the caption rests: a page animation (Push Up, Slide) moves
    // its Position by keys, so the box mid-animation made a track drag jump by that push. The sync
    // keeps the rest as the static value (a caption moved by hand has no such keys).
    let own = l.caption.as_ref().is_some_and(|m| m.overrides.contains(&effectcraft_engine::project::captions::Field::Position));
    let rest = match l.props.prop("transform/position").map(|p| &p.value).filter(|_| !own) {
        Some(KV::Vec3(v)) => [v[0], v[1]],
        Some(KV::Vec2(v)) => *v,
        _ => [pos[0], pos[1]],
    };
    let (dx, dy) = (rest[0] - pos[0], rest[1] - pos[1]);
    let drag = Drag {
        layer: id,
        track,
        one: mods.alt,
        start,
        bbox: [bb[0] + dx, bb[1] + dy, bb[2] + dx, bb[3] + dy],
        pos,
        merge: format!("captions-viewer-drag-{n}"),
        sent: None,
    };
    ui.data_mut(|d| d.insert_temp(drag_id(), drag));
    true
}

/// Once a frame, before upstream's text editing: the caption drag, the inline text field, the
/// width handle and the safe zone. True when this frame's pointer is ours (a caption drag, or a
/// double-click on a caption): upstream's text editing and gestures leave it.
pub fn hook(app: &mut EffectcraftApp, ui: &mut egui::Ui, painter: &egui::Painter, map: &ViewerMap, ectx: &EvalCtx, resp: &egui::Response) -> bool {
    if app.session.state.text_edit.is_some() {
        ui.data_mut(|d| d.remove::<Drag>(drag_id()));
        return false;
    }
    let ctx = ui.ctx().clone();
    let mut owns = false;
    // ---- the drag
    if let Some(mut g) = ui.data(|d| d.get_temp::<Drag>(drag_id())) {
        owns = true;
        // (the release frame takes its last step too)
        if let Some(pos) = resp.interact_pointer_pos().or_else(|| ui.input(|i| i.pointer.latest_pos())) {
            let c = map.to_comp(pos);
            let d = [c[0] - g.start[0], c[1] - g.start[1]];
            drag_step(app, &ctx, ectx, &mut g, d);
        }
        if ui.input(|i| i.pointer.primary_down()) {
            guides(app, painter, map, ectx.comp, g.track, g.one);
            ui.data_mut(|dd| dd.insert_temp(drag_id(), g));
        } else {
            ui.data_mut(|dd| dd.remove::<Drag>(drag_id()));
            app.session.history.merge_key = None;
        }
    }
    // ---- double-click: the inline field
    if !owns
        && resp.double_clicked()
        && app.ui.tool == Tool::Selection
        && let Some(pos) = resp.interact_pointer_pos()
        && let Some(id) = caption_under(app, ectx, map.to_comp(pos))
        && let Some(l) = ectx.comp.layer(id)
    {
        let text = one_line(&effectcraft_engine::captions::sync::layer_text(l));
        ui.data_mut(|d| d.insert_temp(edit_id(), Edit { layer: id, old: text.clone(), caret: text.chars().count(), text, focused: false, waited: 0 }));
        owns = true;
    }
    edit_field(app, &ctx, map, ectx);
    // ---- the selected caption's width handle and safe zone
    selected_handles(app, ui, painter, map, ectx);
    owns
}

/// `text` on one line.
fn one_line(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// One frame of a caption drag moved by `d` (comp pixels from the press).
fn drag_step(app: &mut EffectcraftApp, ctx: &egui::Context, ectx: &EvalCtx, g: &mut Drag, d: [f64; 2]) {
    let cid = ectx.comp_id.0;
    let (id, params) = if g.one {
        let v = json!([g.pos[0] + d[0], g.pos[1] + d[1], g.pos[2]]);
        ("prop.set", json!({"comp": cid, "layer": g.layer.0, "path": "transform/position", "value": v, "merge": g.merge}))
    } else {
        let Some(mut p) = placement_params(ectx.comp, g.track, g.bbox, d) else { return };
        p["comp"] = json!(cid);
        p["merge"] = json!(g.merge);
        ("captions.setPlacement", p)
    };
    if g.sent.as_ref() == Some(&params) || d == [0.0, 0.0] {
        return;
    }
    g.sent = Some(params.clone());
    // Alt: the move stays on this caption (the sync's "This caption" scope, for this step only).
    let scope = app.session.state.captions_this;
    if g.one && !scope {
        let _ = crate::menus::invoke(app, ctx, "captions.setScope", json!({"scope": "this"}));
    }
    if let Err(e) = crate::menus::invoke(app, ctx, id, params) {
        app.ui.status = e;
    }
    if g.one && !scope {
        let _ = crate::menus::invoke(app, ctx, "captions.setScope", json!({"scope": "all"}));
    }
}

/// While dragging: the area the track's captions may use (margins, safe zone) and the hint chip.
fn guides(app: &mut EffectcraftApp, painter: &egui::Painter, map: &ViewerMap, comp: &Comp, track: u64, one: bool) {
    let Some(pl) = placement(comp, track) else { return };
    let [l, t, r, b] = place::usable(&pl, comp.width, comp.height);
    let area = screen_rect(map, [l, t, r, b]);
    let stroke = Stroke::new(1.0, app.tokens.accent.gamma_multiply(0.8));
    let pts = [area.left_top(), area.right_top(), area.right_bottom(), area.left_bottom(), area.left_top()];
    painter.add(egui::Shape::dashed_line(&pts, stroke, 6.0, 4.0));
    app.auto.add("viewer.caption.guides", area, "Caption area");
    safe_zone(app, painter, map, comp, &pl);
    let hint = if one { tr("Only this caption moves") } else { tr("Alt: only this caption") };
    let galley = painter.layout_no_wrap(hint.to_string(), Tokens::ui(11.5), Color32::WHITE);
    let chip = Rect::from_min_size(map.area.min + vec2(10.0, 10.0), galley.size() + vec2(20.0, 8.0));
    painter.rect_filled(chip, chip.height() / 2.0, Color32::from_black_alpha(180));
    painter.galley(chip.min + vec2(10.0, 4.0), galley, Color32::WHITE);
    app.auto.add("viewer.caption.hint", chip, hint);
}

/// The placement's safe zone as a faint frame (`viewer.caption.safeZone`); nothing without one.
fn safe_zone(app: &mut EffectcraftApp, painter: &egui::Painter, map: &ViewerMap, comp: &Comp, pl: &Placement) {
    let Some(z) = safe_zone_rect(pl, comp.width, comp.height) else { return };
    let r = screen_rect(map, z);
    painter.rect_stroke(r, 0.0, Stroke::new(1.0, Color32::from_white_alpha(70)), StrokeKind::Middle);
    app.auto.add("viewer.caption.safeZone", r, pl.safe_zone.id());
}

/// The first selected caption of the comp that is on screen now (its Video on, not locked).
fn selected_caption<'a>(app: &EffectcraftApp, ectx: &EvalCtx<'a>) -> Option<&'a Layer> {
    let sel = &app.session.state.selected_layers;
    crate::panels::viewer::selectable_layers(ectx.comp, ectx.time).find(|l| l.caption.is_some() && sel.contains(&l.id))
}

/// The selected caption's safe zone and its track's width handle
/// (`viewer.captionHandle.<track>.width.{left, right}`): a drag sets the track's `maxWidth`, one
/// undo step a drag.
fn selected_handles(app: &mut EffectcraftApp, ui: &mut egui::Ui, painter: &egui::Painter, map: &ViewerMap, ectx: &EvalCtx) {
    if ui.data(|d| d.get_temp::<Drag>(drag_id())).is_some() {
        return;
    }
    let Some(l) = selected_caption(app, ectx) else { return };
    let (Some(track), Some(bb)) = (l.caption.as_ref().map(|m| m.track), bbox(ectx, l)) else { return };
    let Some(pl) = placement(ectx.comp, track) else { return };
    safe_zone(app, painter, map, ectx.comp, &pl);
    let (w, h) = (ectx.comp.width, ectx.comp.height);
    let (cx, mw) = line_box(&pl, w, h);
    let cy = (bb[1] + bb[3]) / 2.0;
    let current = |id: &str| match id {
        "maxWidth" => Some(KV::Scalar(mw)),
        "origin" => Some(KV::Vec2([cx, cy])),
        _ => None,
    };
    let names = |_: &str| Some(tr("Line width").to_string());
    let prefix = format!("viewer.captionHandle.{track}");
    let target = Target { layer: l.id.0, group: 0, title: tr("Captions").to_string(), names: &names, readout: None, hidden: &[], ids: Some(&prefix) };
    let handles = [Handle::Width { param: "maxWidth", origin: Some("origin") }];
    let mut edits: Vec<HandleEdit> = vec![];
    fx_handles::draw_with(app, ui, painter, map, &Mat3::IDENTITY, egui::Id::unique(("viewer-caption-width", track)), &target, &handles, &current, &mut |e| {
        edits.push(e)
    });
    let ctx = ui.ctx().clone();
    for e in edits {
        let Some(sym) = e.values.iter().find(|(k, _)| k == "maxWidth").map(|(_, v)| v.as_f64()) else { continue };
        if let Err(err) = crate::menus::invoke(app, &ctx, "captions.setPlacement", width_params(ectx.comp_id.0, track, &pl, mw, sym, w, &e.merge)) {
            app.ui.status = err;
        }
    }
}

/// `captions.setPlacement`'s parameters for a width handle dragged to `sym` (the line box's width
/// were it centred on its centre, comp pixels; `mw`: its width now). A track kept to a side keeps
/// that edge where it is, so the grip follows the pointer: the new width is half way.
pub fn width_params(comp: u64, track: u64, pl: &Placement, mw: f64, sym: f64, w: u32, merge: &str) -> Value {
    let px = if pl.h_anchor == HAnchor::Centre { sym } else { (sym + mw) / 2.0 };
    json!({"comp": comp, "track": track, "maxWidth": (px / f64::from(w.max(1))).clamp(0.1, 1.0), "merge": merge})
}

/// The inline field of a double-clicked caption, over its glyph box (`viewer.caption.edit`).
fn edit_field(app: &mut EffectcraftApp, ctx: &egui::Context, map: &ViewerMap, ectx: &EvalCtx) {
    let Some(mut e) = ctx.data(|d| d.get_temp::<Edit>(edit_id())) else { return };
    let Some(r) = ectx.comp.layer(e.layer).and_then(|l| bbox(ectx, l)).map(|b| screen_rect(map, b)) else {
        ctx.data_mut(|d| d.remove::<Edit>(edit_id()));
        return;
    };
    let width = r.width().max(160.0);
    let at = pos2(r.center().x - width / 2.0, r.center().y - 14.0);
    let out = egui::Area::new(field_id().with("area")).fixed_pos(at).order(egui::Order::Foreground).show(ctx, |ui| {
        egui::Frame::popup(ui.style())
            .inner_margin(4.0)
            .show(ui, |ui| egui::TextEdit::singleline(&mut e.text).id(field_id()).font(Tokens::ui(14.0)).desired_width(width).show(ui))
            .inner
    });
    let out = out.inner;
    app.auto.add("viewer.caption.edit", out.response.rect, &e.text);
    let pointer_busy = ctx.input(|i| i.pointer.any_pressed() || i.pointer.any_released());
    if !e.focused {
        if out.response.has_focus() {
            e.focused = true;
        } else if !pointer_busy {
            out.response.request_focus();
            crate::widgets::select_all(ctx, field_id(), &e.text);
            e.waited = e.waited.saturating_add(1);
        }
    }
    if let Some(c) = out.cursor_range {
        e.caret = c.primary.index.0;
    }
    let (enter, command, esc) = ctx.input(|i| (i.key_pressed(egui::Key::Enter), i.modifiers.command, i.key_pressed(egui::Key::Escape)));
    let cid = ectx.comp_id.0;
    let done = if esc {
        true
    } else if enter && command {
        // Keep the correction typed so far; the split index counts the edited words.
        if let Some(t) = pending_edit(&e.text, &e.old) {
            run(app, ctx, "captions.editText", json!({"comp": cid, "layer": e.layer.0, "text": t}));
        }
        run(app, ctx, "captions.split", json!({"comp": cid, "layer": e.layer.0, "at": word_at(&e.text, e.caret.min(e.text.chars().count()))}));
        true
    } else if (e.focused && (enter || !out.response.has_focus())) || e.waited > 10 {
        let clean = one_line(&e.text);
        if clean != e.old && !clean.is_empty() {
            run(app, ctx, "captions.editText", json!({"comp": cid, "layer": e.layer.0, "text": clean}));
        }
        true
    } else {
        false
    };
    ctx.data_mut(|d| {
        if done {
            d.remove::<Edit>(edit_id());
        } else {
            d.insert_temp(edit_id(), e);
        }
    });
}

fn run(app: &mut EffectcraftApp, ctx: &egui::Context, id: &str, p: Value) {
    if let Err(e) = crate::menus::invoke(app, ctx, id, p) {
        app.ui.status = e;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_safe_zone_is_none_without_a_preset_and_scales_with_the_comp() {
        let mut pl = Placement::for_comp(1080, 1920);
        pl.safe_zone = SafeZone::None;
        assert_eq!(safe_zone_rect(&pl, 1080, 1920), None);
        pl.safe_zone = SafeZone::TikTok;
        assert_eq!(safe_zone_rect(&pl, 1080, 1920), Some([60.0, 200.0, 1080.0 - 164.0, 1920.0 - 370.0]));
        let half = safe_zone_rect(&pl, 540, 960).unwrap_or_default();
        assert_eq!(half, [30.0, 100.0, 540.0 - 82.0, 960.0 - 185.0]);
    }

    #[test]
    fn a_side_anchored_width_drag_keeps_its_edge_under_the_pointer() {
        let mut pl = Placement::for_comp(1920, 1080);
        let centred = width_params(1, 2, &pl, 800.0, 600.0, 1920, "m");
        assert!((centred["maxWidth"].as_f64().unwrap_or_default() - 600.0 / 1920.0).abs() < 1e-9);
        pl.h_anchor = HAnchor::Left;
        // The right grip of an 800 px box kept left, moved 100 px left: the symmetric width says
        // 600 (both edges in by 100), the box keeps its left edge: 700.
        let left = width_params(1, 2, &pl, 800.0, 600.0, 1920, "m");
        assert!((left["maxWidth"].as_f64().unwrap_or_default() - 700.0 / 1920.0).abs() < 1e-9);
        assert_eq!(left["merge"], "m");
        assert!(width_params(1, 2, &pl, 800.0, 0.0, 1920, "m")["maxWidth"].as_f64().is_some_and(|v| v >= 0.1), "clamped");
    }

    #[test]
    fn the_line_box_follows_the_side_it_keeps_to() {
        let mut pl = Placement::for_comp(1920, 1080);
        let (cx, mw) = line_box(&pl, 1920, 1080);
        assert_eq!(cx, 960.0);
        assert!((mw - 1536.0).abs() < 1e-9, "{mw}: 80 % of the width, inside the 10 % margins");
        pl.h_anchor = HAnchor::Left;
        pl.max_width = 0.5;
        let (cx, mw) = line_box(&pl, 1920, 1080);
        assert_eq!((cx, mw), (192.0 + 480.0, 960.0));
    }
}

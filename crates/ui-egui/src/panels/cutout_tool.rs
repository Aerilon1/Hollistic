//! The Remove Background tool in
//! the Composition viewer and the Layer panel. CONVERTED (no Adobe counterpart's UI is copied;
//! the gestures follow upstream's Object Matte tool, `object_matte_tool.rs`).
//!
//! It works on a selected footage or composition layer (the one under the pointer when several
//! are selected): a click picks the subject (`cutout.pick`, which applies Remove Background on the
//! first one) or, once the layer has prompts, adds a point to the current object
//! (`cutout.point`); Alt-click adds a negative point (removes a part); a drag draws a box; Shift
//! starts a new object. Comp-viewer points go to layer pixels through the layer's transform
//! (`fx2c`), Layer-panel points are layer pixels already, so both land on the same source pixel.
//! The mask is decoded right after (the command's `mask`): the status line says "Computing
//! embedding…" on a frame's first click, or why there is no mask.
//!
//! The overlay (the options bar's View: Off, Outline, Red Overlay, Alpha; viewer-only, not a
//! render parameter) shows each object's mask in its colour on the frame shown
//! ([`overlay_rgba`], a texture cached by the masks it was made of).
//!
//! As in `fx_handles.rs`: the viewer calls in from one-line
//! arms beside upstream's Object Matte arms; the logic lives here; every widget registers an
//! automation id (`viewer.cutout.*`, `layerPanel.cutout.*`, `header.cutout.*`).

use std::sync::Arc;

use effectcraft_engine::effects::autocutout::{self as ac, Mask};
use effectcraft_engine::geom::vec2 as gv2;
use effectcraft_engine::project::{Layer, LayerId, LayerSource};
use effectcraft_engine::render::EvalCtx;
use egui::{Align2, Color32, Pos2, Rect, Sense, Stroke, StrokeKind, pos2, vec2};
use serde_json::{Value, json};

use super::stale_memo::{ArcKey, all_are};
use super::viewer::{ViewerMap, fx2c, layers_at};
use crate::EffectcraftApp;
use crate::theme::Tokens;

/// Drags shorter than this (screen points) are clicks.
pub const MIN_BOX: f32 = super::object_matte_tool::MIN_BOX;

/// What the overlay shows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum View {
    Off,
    /// Each object's edge in its colour.
    #[default]
    Outline,
    /// Each object's area tinted in its colour.
    Red,
    /// The union as grey (white = inside), opaque.
    Alpha,
}

impl View {
    pub const ALL: [View; 4] = [View::Off, View::Outline, View::Red, View::Alpha];

    pub fn label(self) -> &'static str {
        match self {
            View::Off => "Off",
            View::Outline => "Outline",
            View::Red => "Red Overlay",
            View::Alpha => "Alpha",
        }
    }

    fn key(self) -> &'static str {
        match self {
            View::Off => "off",
            View::Outline => "outline",
            View::Red => "redOverlay",
            View::Alpha => "alpha",
        }
    }
}

fn view_id() -> egui::Id {
    egui::Id::unique("cutout-view")
}

/// The overlay view (kept with the window's memory).
pub fn view(ctx: &egui::Context) -> View {
    ctx.data_mut(|d| d.get_persisted::<u8>(view_id())).and_then(|i| View::ALL.get(i as usize).copied()).unwrap_or_default()
}

pub fn set_view(ctx: &egui::Context, v: View) {
    let i = View::ALL.iter().position(|x| *x == v).unwrap_or(1) as u8;
    ctx.data_mut(|d| d.insert_persisted(view_id(), i));
}

/// The overlay of `masks` (each with its object's colour; all at the first one's size, others
/// skipped) as straight RGBA bytes, `None` with [`View::Off`] or nothing to show.
pub fn overlay_rgba(masks: &[([u8; 3], &Mask)], view: View) -> Option<(usize, usize, Vec<u8>)> {
    let (w, h) = masks.first().map(|(_, m)| (m.w, m.h))?;
    if view == View::Off || w == 0 || h == 0 {
        return None;
    }
    let n = w.checked_mul(h)?;
    let masks: Vec<&([u8; 3], &Mask)> = masks.iter().filter(|(_, m)| m.w == w && m.h == h && m.matte.len() == n).collect();
    let mut out = vec![0u8; n * 4];
    let inside = |m: &Mask, x: usize, y: usize| m.matte.get(y * w + x).is_some_and(|v| *v >= 128);
    for (c, m) in masks {
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                let v = m.matte.get(i).copied().unwrap_or(0);
                let px = match view {
                    View::Outline => {
                        // An inside pixel with an outside 4-neighbour (the frame's border isn't an edge).
                        let edge = inside(m, x, y)
                            && ((x > 0 && !inside(m, x - 1, y))
                                || (x + 1 < w && !inside(m, x + 1, y))
                                || (y > 0 && !inside(m, x, y - 1))
                                || (y + 1 < h && !inside(m, x, y + 1)));
                        edge.then_some([c[0], c[1], c[2], 255])
                    }
                    View::Red => (v > 0).then(|| [c[0], c[1], c[2], (u16::from(v) * 120 / 255) as u8]),
                    View::Alpha => {
                        let g = out.get(i * 4).copied().unwrap_or(0).max(v);
                        Some([g, g, g, 255])
                    }
                    View::Off => None,
                };
                if let (Some(px), Some(o)) = (px, out.get_mut(i * 4..i * 4 + 4)) {
                    // Red Overlay: the strongest object wins where they overlap.
                    if view != View::Red || px[3] >= o[3] {
                        o.copy_from_slice(&px);
                    }
                }
            }
        }
    }
    if view == View::Alpha {
        // Outside every object: black, opaque.
        for o in out.as_chunks_mut::<4>().0 {
            o[3] = 255;
        }
    }
    Some((w, h, out))
}

/// Whether Remove Background works on `layer` (it needs source frames: footage or a composition).
fn eligible(layer: &Layer) -> bool {
    matches!(layer.source, LayerSource::Footage { .. } | LayerSource::Comp { .. })
        && layer.has_video()
        && !layer.switches.adjustment
        && layer.effects().is_some()
}

/// The layer a viewer prompt at comp point `cpt` goes to: a selected eligible one under it, else
/// the first selected eligible one.
pub fn target<'a>(app: &EffectcraftApp, ectx: &EvalCtx<'a>, cpt: [f64; 2]) -> Option<&'a Layer> {
    let selected = &app.session.state.selected_layers;
    let ok = |l: &Layer| selected.contains(&l.id) && eligible(l);
    layers_at(ectx, cpt).find(|l| ok(l)).or_else(|| ectx.comp.layers.iter().find(|l| ok(l)))
}

/// The layer's Remove Background state a gesture needs: whether it has the effect, and the current
/// object (the last one: Shift-click starts a new one, the clicks after it refine it).
fn current(layer: &Layer) -> (bool, Option<u32>) {
    let Some(g) = layer.effects().and_then(|f| f.groups().find(|g| g.match_id == ac::ID)) else { return (false, None) };
    let d = match g.get(ac::DATA).map(|p| &p.value) {
        Some(effectcraft_engine::keyframe::Value::Str(s)) => ac::CutoutData::from_json(s),
        _ => ac::CutoutData::default(),
    };
    (true, d.objects.last().map(|o| o.id))
}

/// The command a gesture on `layer` sends: a click at layer point `point` or a box (layer
/// pixels), with Alt (negative) and Shift (a new object). `None`: nothing to do (an Alt-click
/// before anything was picked).
pub fn request(
    layer: LayerId,
    has_effect: bool,
    object: Option<u32>,
    point: [f64; 2],
    boxed: Option<[f64; 4]>,
    alt: bool,
    shift: bool,
) -> Option<(&'static str, Value)> {
    let mut q = json!({"layer": layer.0});
    if shift {
        q["object"] = json!("new");
    } else if let Some(o) = object {
        q["object"] = json!(o);
    }
    if let Some(b) = boxed {
        q["box"] = json!(b);
        return Some(("cutout.pick", q));
    }
    if !has_effect || (object.is_none() && !alt) || shift {
        if alt {
            return None;
        }
        q["point"] = json!(point);
        return Some(("cutout.pick", q));
    }
    q["x"] = json!(point[0]);
    q["y"] = json!(point[1]);
    q["positive"] = json!(!alt);
    Some(("cutout.point", q))
}

/// Send a gesture's command and say what the decode did.
fn send(app: &mut EffectcraftApp, layer: &Layer, point: [f64; 2], boxed: Option<[f64; 4]>, mods: egui::Modifiers) {
    let (has, object) = current(layer);
    let Some((cmd, q)) = request(layer.id, has, object, point, boxed, mods.alt, mods.shift) else {
        app.ui.status = "Remove Background: click the subject first (Alt-click removes a part of it). To replace the background, click the background and set Output to Keep Everything Except the Pick".into();
        return;
    };
    app.ui.status = match app.session.execute(cmd, q) {
        Ok(r) => status_of(&r["mask"]),
        Err(e) => e.to_string(),
    };
}

/// The status line for a command's `mask` reply.
pub fn status_of(mask: &Value) -> String {
    match mask["state"].as_str() {
        Some("unavailable" | "failed") => format!("Remove Background: {}", mask["error"].as_str().unwrap_or("no mask")),
        _ if mask["embedding"] == "computing" => "Computing embedding…".into(),
        _ => String::new(),
    }
}

/// The box `a`–`b` (screen) as layer pixels through `to_layer` (the bounds of its corners: the
/// layer may be turned), when it is a drag and not a click.
fn layer_box(a: Pos2, b: Option<Pos2>, to_layer: &dyn Fn(Pos2) -> [f64; 2]) -> Option<[f64; 4]> {
    let b = b.filter(|b| (b.x - a.x).abs() >= MIN_BOX && (b.y - a.y).abs() >= MIN_BOX)?;
    let r = Rect::from_two_pos(a, b);
    let c = [r.left_top(), r.right_top(), r.right_bottom(), r.left_bottom()].map(to_layer);
    let (x0, x1) = c.iter().map(|p| p[0]).fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| (lo.min(v), hi.max(v)));
    let (y0, y1) = c.iter().map(|p| p[1]).fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| (lo.min(v), hi.max(v)));
    Some([x0, y0, x1, y1])
}

fn crosshair(painter: &egui::Painter, hp: Pos2, accent: Color32, alt: bool) {
    let (gap, arm) = (4.0, 11.0);
    for (dx, dy) in [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)] {
        let d = egui::vec2(dx, dy);
        for (w, c) in [(3.0, Color32::from_black_alpha(160)), (1.5, Color32::WHITE)] {
            painter.line_segment([hp + d * gap, hp + d * arm], Stroke::new(w, c));
        }
    }
    let sign = if alt { "−" } else { "+" };
    painter.text(hp + vec2(10.0, 10.0), Align2::LEFT_TOP, sign, Tokens::semibold(12.0), accent);
}

// ---------------------------------------------------------------- the viewer

/// The layer's effect-space rectangle on screen.
fn outline(ectx: &EvalCtx, map: &ViewerMap, layer: &Layer) -> [Pos2; 4] {
    let [w, h] = ectx.effect_bounds(layer).0;
    let m = fx2c(ectx, layer);
    [[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]].map(|p| {
        let c = m.apply(gv2(p[0], p[1]));
        map.to_screen([c.x, c.y])
    })
}

/// Hover at `hp`: the target layer's outline and a crosshair (+ / − for Alt), or "Select a
/// footage layer".
pub fn hover(app: &mut EffectcraftApp, painter: &egui::Painter, map: &ViewerMap, ectx: &EvalCtx, hp: Pos2, alt: bool) {
    let accent = app.tokens.accent;
    match target(app, ectx, map.to_comp(hp)) {
        Some(layer) => {
            let q = outline(ectx, map, layer);
            let mut pts = q.to_vec();
            pts.push(q[0]);
            painter.add(egui::Shape::line(pts, Stroke::new(1.5, accent)));
            app.auto.add("viewer.cutout.target", Rect::from_points(&q), &layer.name);
        }
        None => {
            let r = painter.text(hp + vec2(14.0, -14.0), Align2::LEFT_BOTTOM, "Select a clip", Tokens::ui(12.0), Color32::WHITE);
            app.auto.add("viewer.cutout.hint", r, "Select a clip");
        }
    }
    // A paint mode shows the brush (its radius through the layer's transform).
    let o = opts();
    if o.mode.paints()
        && let Some(layer) = target(app, ectx, map.to_comp(hp))
    {
        let m = fx2c(ectx, layer);
        let (c0, c1) = (m.apply(gv2(0.0, 0.0)), m.apply(gv2(f64::from(o.radius), 0.0)));
        let r = map.to_screen([c0.x, c0.y]).distance(map.to_screen([c1.x, c1.y]));
        *BRUSH_SCREEN.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(r);
        draw_paint(painter, &[hp], r, mode_colour(o.mode, accent));
        app.auto.add("viewer.cutout.brush", Rect::from_center_size(hp, vec2(2.0 * r, 2.0 * r)), o.mode.label());
        return;
    }
    crosshair(painter, hp, accent, alt);
    app.auto.add("viewer.cutout.crosshair", Rect::from_center_size(hp, vec2(22.0, 22.0)), "Remove Background point");
}

/// The box being dragged (screen `a`–`b`).
pub fn draw_box(app: &mut EffectcraftApp, painter: &egui::Painter, a: Pos2, b: Pos2) {
    // A brush or Force mode paints: the drag is a stroke.
    let o = opts();
    if o.mode.paints() {
        // A drag that ended without its apply (cancelled) left its path: start over at `a`.
        if path().first() != Some(&a) {
            take_path();
            push_path(a);
        }
        push_path(b);
        let r = BRUSH_SCREEN.lock().unwrap_or_else(std::sync::PoisonError::into_inner).unwrap_or(o.radius);
        draw_paint(painter, &path(), r, mode_colour(o.mode, app.tokens.accent));
        app.auto.add("viewer.cutout.stroke", Rect::from_center_size(b, vec2(2.0 * r, 2.0 * r)), o.mode.label());
        return;
    }
    let r = Rect::from_two_pos(a, b);
    let accent = app.tokens.accent;
    painter.rect_stroke(r, 0.0, Stroke::new(2.5, Color32::from_black_alpha(140)), StrokeKind::Middle);
    painter.rect_stroke(r, 0.0, Stroke::new(1.5, accent), StrokeKind::Middle);
    app.auto.add("viewer.cutout.box", r, "Remove Background box");
}

/// A click at `a` (screen) or a box dragged from `a` to `b` in the viewer.
pub fn apply(app: &mut EffectcraftApp, ectx: &EvalCtx, map: &ViewerMap, a: Pos2, b: Option<Pos2>, mods: egui::Modifiers) {
    let Some(layer) = target(app, ectx, map.to_comp(a)) else {
        app.ui.status = "Remove Background: select a clip".into();
        return;
    };
    let Some(inv) = fx2c(ectx, layer).inverse() else { return };
    let to_layer = |p: Pos2| {
        let c = map.to_comp(p);
        let l = inv.apply(gv2(c[0], c[1]));
        [l.x, l.y]
    };
    // A painted stroke (or a click with a brush: one dab).
    if opts().mode.paints() {
        let mut pts = take_path();
        if pts.is_empty() {
            pts.push(a);
        }
        if let Some(b) = b {
            pts.push(b);
        }
        let layer = layer.clone();
        send_paint(app, &layer, pts.into_iter().map(to_layer).collect());
        return;
    }
    let boxed = layer_box(a, b, &to_layer);
    send(app, layer, to_layer(a), boxed, mods);
}

/// The overlay of every selected layer with Remove Background, on the frame shown.
pub fn draw_overlay(app: &mut EffectcraftApp, ctx: &egui::Context, painter: &egui::Painter, map: &ViewerMap, ectx: &EvalCtx) {
    if view(ctx) == View::Off {
        return;
    }
    for lid in app.session.state.selected_layers.clone() {
        let Some(layer) = ectx.comp.layer(lid) else { continue };
        let q = outline(ectx, map, layer);
        overlay_quad(app, ctx, painter, layer, q, "viewer");
    }
}

// ---------------------------------------------------------------- the Layer panel

/// The Layer panel's Remove Background: clicks and boxes in layer pixels, the overlay. Returns whether
/// it handled the panel's input (the tool is Remove Background).
#[allow(clippy::too_many_arguments)]
pub fn layer_panel(
    app: &mut EffectcraftApp,
    ui: &mut egui::Ui,
    painter: &egui::Painter,
    area: Rect,
    layer: &Layer,
    lsize: [f64; 2],
    to_screen: &dyn Fn([f64; 2]) -> Pos2,
    to_layer: &dyn Fn(Pos2) -> [f64; 2],
) -> bool {
    if app.ui.tool != crate::state::Tool::AutoCutout {
        return false;
    }
    let ctx = ui.ctx().clone();
    let q = [[0.0, 0.0], [lsize[0], 0.0], [lsize[0], lsize[1]], [0.0, lsize[1]]].map(to_screen);
    overlay_quad(app, &ctx, painter, layer, q, "layerPanel");
    if !eligible(layer) {
        app.auto.add("layerPanel.cutout.hint", area, "Remove Background works on video clips and compositions");
        return true;
    }
    let resp = ui.interact(area, egui::Id::unique("layer-panel-cutout"), Sense::click_and_drag());
    let mods = ui.input(|i| i.modifiers);
    // A brush or Force mode paints strokes.
    let o = opts();
    if o.mode.paints() {
        let r = to_screen([0.0, 0.0]).distance(to_screen([f64::from(o.radius), 0.0]));
        let colour = mode_colour(o.mode, app.tokens.accent);
        if let Some(hp) = resp.hover_pos() {
            draw_paint(painter, &[hp], r, colour);
            app.auto.add("layerPanel.cutout.brush", Rect::from_center_size(hp, vec2(2.0 * r, 2.0 * r)), o.mode.label());
        }
        if resp.drag_started_by(egui::PointerButton::Primary)
            && let Some(p) = ui.input(|i| i.pointer.press_origin())
        {
            take_path();
            push_path(p);
        }
        if resp.dragged()
            && let Some(p) = resp.interact_pointer_pos()
        {
            push_path(p);
            draw_paint(painter, &path(), r, colour);
        }
        if resp.drag_stopped() {
            let pts: Vec<[f64; 2]> = take_path().into_iter().map(to_layer).collect();
            send_paint(app, layer, pts);
        } else if resp.clicked()
            && let Some(p) = resp.interact_pointer_pos()
        {
            send_paint(app, layer, vec![to_layer(p)]);
        }
        return true;
    }
    let did = egui::Id::unique("layer-panel-cutout-drag");
    if let Some(hp) = resp.hover_pos() {
        ctx.set_cursor_icon(egui::CursorIcon::None);
        crosshair(painter, hp, app.tokens.accent, mods.alt);
        app.auto.add("layerPanel.cutout.crosshair", Rect::from_center_size(hp, vec2(22.0, 22.0)), "Remove Background point");
    }
    if resp.drag_started_by(egui::PointerButton::Primary)
        && let Some(p) = ui.input(|i| i.pointer.press_origin())
    {
        ctx.data_mut(|d| d.insert_temp(did, p));
    }
    let start: Option<Pos2> = ctx.data(|d| d.get_temp(did));
    if let (Some(a), Some(b)) = (start, resp.interact_pointer_pos()) {
        if resp.dragged() {
            draw_box_at(app, painter, a, b, "layerPanel.cutout.box");
        }
        if resp.drag_stopped() {
            ctx.data_mut(|d| d.remove::<Pos2>(did));
            send(app, layer, to_layer(a), layer_box(a, Some(b), to_layer), mods);
            return true;
        }
    }
    if resp.clicked()
        && let Some(p) = resp.interact_pointer_pos()
    {
        send(app, layer, to_layer(p), None, mods);
    }
    true
}

fn draw_box_at(app: &mut EffectcraftApp, painter: &egui::Painter, a: Pos2, b: Pos2, id: &str) {
    let r = Rect::from_two_pos(a, b);
    painter.rect_stroke(r, 0.0, Stroke::new(2.5, Color32::from_black_alpha(140)), StrokeKind::Middle);
    painter.rect_stroke(r, 0.0, Stroke::new(1.5, app.tokens.accent), StrokeKind::Middle);
    app.auto.add(id, r, "Remove Background box");
}

// ---------------------------------------------------------------- overlay drawing

#[derive(Clone)]
struct Tex {
    key: u64,
    /// The masks `tex` was drawn from (each `ArcKey` keeps its address reserved, so
    /// a later mask can't be given it and be mistaken for the old one.
    masks: Vec<ArcKey<Mask>>,
    tex: egui::TextureHandle,
}

/// The overlay texture of `masks` in view `v` (`slot` and `layer` name the memo and the texture),
/// remade only when the masks (compared by identity) or the view change.
pub fn overlay_texture(ctx: &egui::Context, slot: &str, layer: u64, v: View, masks: &[([u8; 3], Arc<Mask>)]) -> Option<egui::TextureHandle> {
    let key = masks.iter().fold(v as u64 + 1, |k, (c, _)| k.wrapping_mul(0x100_0000_01b3) ^ (u64::from(c[0]) << 16 | u64::from(c[1]) << 8 | u64::from(c[2])));
    let held: Vec<Arc<Mask>> = masks.iter().map(|(_, m)| m.clone()).collect();
    let id = egui::Id::unique(("cutout-overlay", slot, layer));
    if let Some(t) = ctx.data(|d| d.get_temp::<Tex>(id))
        && t.key == key
        && all_are(&t.masks, &held)
    {
        return Some(t.tex);
    }
    let refs: Vec<([u8; 3], &Mask)> = masks.iter().map(|(c, m)| (*c, m.as_ref())).collect();
    let (w, h, rgba) = overlay_rgba(&refs, v)?;
    let img = egui::ColorImage::from_rgba_unmultiplied([w, h], &rgba);
    let tex = ctx.load_texture(format!("cutout-overlay-{slot}-{layer}"), img, egui::TextureOptions::LINEAR);
    ctx.data_mut(|d| d.insert_temp(id, Tex { key, masks: held.iter().map(ArcKey::of).collect(), tex: tex.clone() }));
    Some(tex)
}

/// The overlay of `layer`'s masks drawn over the screen quad `q` (its layer rectangle's
/// corners, clockwise from the top left).
fn overlay_quad(app: &mut EffectcraftApp, ctx: &egui::Context, painter: &egui::Painter, layer: &Layer, q: [Pos2; 4], prefix: &str) {
    let v = view(ctx);
    if v == View::Off {
        return;
    }
    let Some(cid) = app.session.active_comp_id() else { return };
    let masks = effectcraft_engine::commands::cutout::shown_masks(&app.session, cid, layer.id, app.session.time());
    if masks.is_empty() {
        return;
    }
    // Onion Skin: the previous frame's edge (cyan) under the current overlay.
    if opts().onion
        && let Some(comp) = app.session.project.comp(cid)
    {
        let prev = app.session.time() - comp.frame_duration();
        let before: Vec<([u8; 3], Arc<Mask>)> =
            effectcraft_engine::commands::cutout::shown_masks(&app.session, cid, layer.id, prev).into_iter().map(|(_, m)| (ONION, m)).collect();
        if !before.is_empty()
            && let Some(tex) = overlay_texture(ctx, &format!("{prefix}-onion"), layer.id.0, View::Outline, &before)
        {
            quad_mesh(painter, &tex, q);
            app.auto.add(&format!("{prefix}.cutout.onion"), Rect::from_points(&q), &layer.name);
        }
    }
    let Some(tex) = overlay_texture(ctx, prefix, layer.id.0, v, &masks) else { return };
    let mut mesh = egui::Mesh::with_texture(tex.id());
    let uv = [pos2(0.0, 0.0), pos2(1.0, 0.0), pos2(1.0, 1.0), pos2(0.0, 1.0)];
    for (p, t) in q.iter().zip(uv) {
        mesh.vertices.push(egui::epaint::Vertex { pos: *p, uv: t, color: Color32::WHITE });
    }
    mesh.indices.extend([0, 1, 2, 0, 2, 3]);
    painter.add(egui::Shape::mesh(mesh));
    app.auto.add(&format!("{prefix}.cutout.overlay.{}", v.key()), Rect::from_points(&q), &layer.name);
}

/// The Onion Skin edge's colour.
const ONION: [u8; 3] = [60, 220, 255];

/// `tex` drawn over the screen quad `q`.
fn quad_mesh(painter: &egui::Painter, tex: &egui::TextureHandle, q: [Pos2; 4]) {
    let mut mesh = egui::Mesh::with_texture(tex.id());
    let uv = [pos2(0.0, 0.0), pos2(1.0, 0.0), pos2(1.0, 1.0), pos2(0.0, 1.0)];
    for (p, t) in q.iter().zip(uv) {
        mesh.vertices.push(egui::epaint::Vertex { pos: *p, uv: t, color: Color32::WHITE });
    }
    mesh.indices.extend([0, 1, 2, 0, 2, 3]);
    painter.add(egui::Shape::mesh(mesh));
}

// ---------------------------------------------------------------- the options bar

/// The options bar's View menu (with Onion Skin). Returns the next x.
///
/// The View choices and the duration choices are dropdowns (they were rows
/// of buttons): with the Refine Edge mode the bar ran under the header's right-side buttons at
/// 1600 px, and in a Force mode it already did before.
pub fn options(app: &mut EffectcraftApp, ui: &mut egui::Ui, p: &egui::Painter, mut x: f32, cy: f32) -> f32 {
    let ctx = ui.ctx().clone();
    let mut o = opts();
    // Cut Out ▾ in the selection modes; a correction mode's duration takes its room.
    if !matches!(o.mode, Mode::ForceIn | Mode::ForceOut | Mode::Refine) {
        auto_pick(app, ui, p, &mut x, cy);
    }
    let cur = view(&ctx);
    let ids: Vec<String> = View::ALL.iter().map(|v| format!("header.cutout.view.{}", v.key())).collect();
    let mut rows: Vec<(&str, &str, bool)> = View::ALL.iter().zip(&ids).map(|(v, id)| (id.as_str(), v.label(), *v == cur)).collect();
    rows.push(("", "-", false));
    rows.push(("header.cutout.onion", "Onion Skin", o.onion));
    // The face is short (the bar shares the header with the right-side buttons).
    let face = format!("View: {}", if cur == View::Red { "Red" } else { cur.label() });
    if let Some(i) =
        bar_menu(app, ui, p, &mut x, cy, "header.cutout.view", &face, "The overlay of the masks, and Onion Skin (the previous frame's edge)", &rows)
    {
        match View::ALL.get(i) {
            Some(v) => set_view(&ctx, *v),
            None => {
                o.onion = !o.onion;
                set_opts(o);
            }
        }
    }
    let x = fix_options(app, ui, p, x + 8.0, cy); // Hollistic
    let x = edge_options(app, ui, p, x, cy); // Hollistic
    correction_options(app, ui, p, x + 8.0, cy)
}

/// Hollistic: the tool was picked (`tool.autoCutout`); `{brush: true}` (the clip menu's Remove
/// Background ▸ Person / subject) starts it on + Brush with the outline showing, so the result
/// can be fixed right away.
pub fn opened(ctx: &egui::Context, params: &Value) {
    if params.get("brush").and_then(Value::as_bool) != Some(true) {
        return;
    }
    set_opts(Opts { mode: Mode::BrushIn, ..opts() });
    if view(ctx) == View::Off {
        set_view(ctx, View::Outline);
    }
}

/// Hollistic: the first selected footage or composition layer of the active comp with Remove
/// Background, and the instance.
fn selected_instance(app: &EffectcraftApp) -> Option<(LayerId, effectcraft_engine::project::PropGroup)> {
    let comp = app.session.active_comp_id().and_then(|c| app.session.project.comp(c))?;
    comp.layers.iter().filter(|l| app.session.state.selected_layers.contains(&l.id)).find_map(|l| cutout_group(l).map(|g| (l.id, g.clone())))
}

/// Hollistic: the options bar's Fix Frame (the frame's fixes become an anchor and the cutout is
/// tracked again from it: `cutout.fixFrame`) and the way it tracks (▾). The next x.
fn fix_options(app: &mut EffectcraftApp, ui: &mut egui::Ui, p: &egui::Painter, mut x: f32, cy: f32) -> f32 {
    let t = app.tokens;
    let mut o = opts();
    let label = "Fix Frame";
    let w = p.layout_no_wrap(label.to_string(), Tokens::ui(11.5), t.text).size().x + 14.0;
    let r = Rect::from_min_size(pos2(x, cy - 10.0), vec2(w, 20.0));
    let resp = ui.interact(r, egui::Id::unique("cutout-fix-frame"), Sense::click());
    p.rect_stroke(r, 3.0, Stroke::new(1.0, if resp.hovered() { t.accent } else { t.field_border }), StrokeKind::Inside);
    p.text(r.center(), Align2::CENTER_CENTER, label, Tokens::ui(11.5), t.text);
    let tip = format!("Fix this frame, then {}: paint the fixes with the brushes or Force In / Out first", o.fix.label().to_lowercase());
    let resp = resp.on_hover_text(tip);
    app.auto.add("header.cutout.fix", r, label);
    x = r.max.x + 2.0;
    if resp.clicked() {
        fix_frame(app, o.fix);
    }
    let ids: Vec<String> = Fix::ALL.iter().map(|f| format!("header.cutout.fixDirection.{}", f.key())).collect();
    let rows: Vec<(&str, &str, bool)> = Fix::ALL.iter().zip(&ids).map(|(f, id)| (id.as_str(), f.label(), o.fix == *f)).collect();
    if let Some(i) = bar_menu(app, ui, p, &mut x, cy, "header.cutout.fixDirection", "", "Which way Fix Frame tracks again", &rows)
        && let Some(f) = Fix::ALL.get(i)
    {
        o.fix = *f;
        set_opts(o);
    }
    x
}

/// Hollistic: Fix Frame on the selected layer's Remove Background, tracking `way`.
pub fn fix_frame(app: &mut EffectcraftApp, way: Fix) {
    let Some((lid, g)) = selected_instance(app) else {
        app.ui.status = "Remove Background: select a clip with Remove Background".into();
        return;
    };
    app.ui.status = match app.session.execute("cutout.fixFrame", json!({"layer": lid.0, "effect": g.uid, "direction": way.key()})) {
        Ok(_) => format!("Remove Background: fixed this frame; {}…", way.label().to_lowercase()),
        Err(e) => e.to_string(),
    };
}

/// Hollistic: the Edge settings the options bar's Edge ▾ shows: (parameter id, label, slider
/// range, tooltip).
pub const EDGE_SLIDERS: [(&str, &str, [f64; 2], &str); 4] = [
    ("smooth", "Smooth", [0.0, 100.0], "Rounds off a jagged or flickering outline"),
    ("feather", "Feather", [0.0, 50.0], "Softens the edge (pixels)"),
    ("shift", "Shift", [-100.0, 100.0], "Moves the edge out (more) or in (less)"),
    ("choke", "Choke", [-20.0, 20.0], "Shrinks the cutout (pixels; below 0 grows it)"),
];

/// Hollistic: Edge Mode's Soft (the matting model on the whole outline: Refine hair) and Auto.
const EDGE_SOFT: u32 = 2;
const EDGE_AUTO: u32 = 0;

/// Hollistic: the options bar's Edge ▾: Smooth, Feather, Shift and Choke sliders and Refine
/// hair (Edge Mode Soft) of the selected layer's Remove Background, each change one undo step
/// (a drag merges); when one is let go the finished matte is frozen again for playback. The next x.
fn edge_options(app: &mut EffectcraftApp, ui: &mut egui::Ui, p: &egui::Painter, mut x: f32, cy: f32) -> f32 {
    let t = app.tokens;
    let face = "Edge";
    let w = p.layout_no_wrap(face.to_string(), Tokens::ui(11.5), t.text).size().x + 7.0 + 18.0 + 2.0;
    let r = Rect::from_min_size(pos2(x, cy - 10.0), vec2(w, 20.0));
    let pop = egui::Id::unique("cutout-edge-menu");
    let resp = crate::widgets::dropdown_tip(
        ui,
        r,
        face,
        Some("Smooth, soften, move or shrink the cutout's edge, and refine hair"),
        &t,
        egui::Id::unique("cutout-edge"),
    );
    app.auto.add("header.cutout.edge", r, face);
    x = r.max.x + 4.0;
    if resp.clicked() {
        if crate::widgets::popup_is_open(ui, pop) {
            ui.data_mut(|d| d.insert_temp(pop.with("open"), false));
        } else {
            crate::widgets::open_popup(ui, pop);
        }
    }
    if !crate::widgets::popup_is_open(ui, pop) {
        return x;
    }
    let Some((lid, g)) = selected_instance(app) else {
        app.ui.status = "Remove Background: select a clip with Remove Background".into();
        ui.data_mut(|d| d.insert_temp(pop.with("open"), false));
        return x;
    };
    let value = |id: &str| g.get(id).map(|pr| pr.value.as_f64()).filter(|v| v.is_finite()).unwrap_or(0.0);
    let soft = g.get("edgeMode").is_some_and(|pr| pr.value.as_enum() == EDGE_SOFT);
    let mut sets: Vec<(u64, Value)> = vec![];
    let mut released = false;
    let mut placed: Vec<(String, Rect, String)> = vec![];
    crate::widgets::popup_list(ui, pop, r.left_bottom(), r, EDGE_SLIDERS.len() + 1, 0, |ui| -> Option<()> {
        ui.set_min_width(240.0);
        for (id, label, [lo, hi], tip) in EDGE_SLIDERS {
            let Some(pr) = g.get(id) else { continue };
            let mut v = value(id);
            let row = ui
                .add(egui::Slider::new(&mut v, lo..=hi).text(crate::i18n::tr(label)).clamping(egui::SliderClamping::Never))
                .on_hover_text(crate::i18n::tr(tip));
            placed.push((format!("header.cutout.edge.{id}"), row.rect, label.to_string()));
            if row.changed() && v.is_finite() {
                sets.push((pr.uid, json!(v)));
            }
            released |= row.drag_stopped() || (row.changed() && !row.dragged());
        }
        let mut hair = soft;
        let row = ui
            .checkbox(&mut hair, crate::i18n::tr("Refine hair"))
            .on_hover_text(crate::i18n::tr("Soft, detailed edges all round the cutout (hair, fur); slower"));
        placed.push(("header.cutout.edge.hair".into(), row.rect, "Refine hair".into()));
        if row.changed()
            && let Some(pr) = g.get("edgeMode")
        {
            sets.push((pr.uid, json!(if hair { EDGE_SOFT } else { EDGE_AUTO })));
            released = true;
        }
        None
    });
    for (id, rect, label) in placed {
        app.auto.add(&id, rect, &label);
    }
    for (prop, v) in sets {
        if let Err(e) = app.session.execute("prop.set", json!({"layer": lid.0, "prop": prop, "value": v, "merge": format!("cutout-edge-{prop}")})) {
            app.ui.status = e.to_string();
        }
    }
    if released {
        // The playback copy follows the new edge (once every frame has its mask; else after the run).
        let _ = app.session.execute("cutout.freeze", json!({"layer": lid.0, "effect": g.uid, "auto": true}));
    }
    x
}

/// The options bar's Cut Out ▾ (Click and the brushes; the bar has no room beside a correction
/// mode's duration at 1600 px): the Cut Out menu's rows on the first selected footage or
/// composition layer of the active comp; the AI ones run as a background task (Window ▸ Progress).
fn auto_pick(app: &mut EffectcraftApp, ui: &mut egui::Ui, p: &egui::Painter, x: &mut f32, cy: f32) {
    use effectcraft_engine::commands::clip_actions as ca;
    // (`clip.removeBackground`'s kind, automation id, label); a separator between the groups.
    let mut items: Vec<(&str, String, &str)> = vec![];
    // (Not the row that opens this tool.)
    for (i, group) in ca::CUT_OUT.iter().filter(|g| g.iter().all(|r| r.kind != "hand")).enumerate() {
        if i > 0 {
            items.push(("", String::new(), "-"));
        }
        items.extend(group.iter().map(|r| (r.kind, format!("header.cutout.cutOut.{}", r.kind), r.label)));
    }
    let rows: Vec<(&str, &str, bool)> = items.iter().map(|(_, id, l)| (id.as_str(), *l, false)).collect();
    let tip = "Find it for you: in real-life video or animation, the main subject or each one; or key out a colour";
    let Some(i) = bar_menu(app, ui, p, x, cy, "header.cutout.cutOut", "Cut Out", tip, &rows) else { return };
    let Some((kind, _, _)) = items.get(i) else { return };
    let layer = app.session.active_comp_id().and_then(|cid| {
        let comp = app.session.project.comp(cid)?;
        comp.layers.iter().find(|l| app.session.state.selected_layers.contains(&l.id) && eligible(l)).map(|l| l.id)
    });
    let Some(lid) = layer else {
        app.ui.status = "Cut Out: select a clip".into();
        return;
    };
    app.ui.status = match app.session.execute("clip.removeBackground", json!({"layers": [lid.0], "kind": kind})) {
        Ok(r) if r.get("job").is_some() => "Cut Out: looking for them…".into(),
        Ok(_) => String::new(),
        Err(e) => e.to_string(),
    };
}

/// A dropdown of the options bar at `x` showing `face`, whose menu has
/// `rows` (automation id, label, checked; label "-" a separator). Registers `id` for the face and
/// each row's id while the menu is open; returns the picked row.
#[allow(clippy::too_many_arguments)]
fn bar_menu(
    app: &mut EffectcraftApp,
    ui: &mut egui::Ui,
    p: &egui::Painter,
    x: &mut f32,
    cy: f32,
    id: &str,
    face: &str,
    tip: &str,
    rows: &[(&str, &str, bool)],
) -> Option<usize> {
    let t = app.tokens;
    let w = p.layout_no_wrap(face.to_string(), Tokens::ui(11.5), t.text).size().x + 7.0 + 18.0 + 2.0;
    let r = Rect::from_min_size(pos2(*x, cy - 10.0), vec2(w, 20.0));
    let pop = egui::Id::unique(("cutout-bar-menu", id.to_string()));
    let resp = crate::widgets::dropdown_tip(ui, r, face, Some(tip), &t, egui::Id::unique(("cutout-bar", id.to_string())));
    app.auto.add(id, r, face);
    *x = r.max.x + 4.0;
    if resp.clicked() {
        if crate::widgets::popup_is_open(ui, pop) {
            ui.data_mut(|d| d.insert_temp(pop.with("open"), false));
        } else {
            crate::widgets::open_popup(ui, pop);
        }
    }
    if !crate::widgets::popup_is_open(ui, pop) {
        return None;
    }
    let seps = rows.iter().filter(|r| r.1 == "-").count();
    let mut placed: Vec<(usize, Rect)> = vec![];
    let picked = crate::widgets::popup_list(ui, pop, r.left_bottom(), r, rows.len() - seps, seps, |ui| {
        ui.set_min_width(160.0);
        let mut chosen = None;
        for (i, (_, label, on)) in rows.iter().enumerate() {
            if *label == "-" {
                ui.separator();
                continue;
            }
            let row = ui.selectable_label(*on, crate::widgets::check_label(*on, label));
            placed.push((i, row.rect));
            if row.clicked() {
                chosen = Some(i);
            }
        }
        chosen
    });
    for (i, rr) in placed {
        if let Some((rid, label, _)) = rows.get(i) {
            app.auto.add(rid, rr, label);
        }
    }
    picked
}

// ---------------------------------------------------------------- propagation

/// How long after the last edit of an instance's data its propagation starts.
pub const PROPAGATE_DELAY: std::time::Duration = std::time::Duration::from_millis(500);

/// Per instance: the hash of its data and model, when it last changed, whether its run started.
static SEEN: std::sync::Mutex<Vec<(u64, u64, std::time::Instant, bool)>> = std::sync::Mutex::new(Vec::new());
/// An instance waits for its run ([`repaint`] wakes the UI for it).
static PENDING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The hash of what an instance's masks depend on (its data and its Quality).
fn instance_hash(g: &effectcraft_engine::project::PropGroup) -> Option<u64> {
    let data = match g.get(ac::DATA).map(|p| &p.value) {
        Some(effectcraft_engine::keyframe::Value::Str(s)) if !s.trim().is_empty() => s,
        _ => return None,
    };
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let q = g.get("quality").map(|p| format!("{:?}", p.value)).unwrap_or_default();
    for b in data.bytes().chain(q.bytes()) {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    Some(h)
}

/// Every frame (`ai_panel::watch`): a Remove Background of the active comp whose data
/// changed starts propagating [`PROPAGATE_DELAY`] after the last change (a running one restarts:
/// only the passes still missing run). Nothing without a model.
pub fn watch(app: &mut EffectcraftApp) {
    if effectcraft_engine::render::cutout_model::model().is_none() {
        return;
    }
    let Some(comp) = app.session.active_comp_id().and_then(|c| app.session.project.comp(c)) else { return };
    let now = std::time::Instant::now();
    let mut due = vec![];
    let mut pending = false;
    let mut present = vec![];
    {
        let mut seen = SEEN.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        for layer in &comp.layers {
            let Some(fx) = layer.effects() else { continue };
            for g in fx.groups().filter(|g| g.match_id == ac::ID) {
                present.push(g.uid);
                if !g.enabled {
                    continue;
                }
                // Hollistic: `cutout.fixFrame` started this data's run (one way first, then the rest).
                let fixed = matches!(g.get(ac::DATA).map(|p| &p.value), Some(effectcraft_engine::keyframe::Value::Str(d)) if effectcraft_engine::cutout_job::is_fixed(g.uid, d));
                let Some(h) = instance_hash(g) else {
                    // No picks left (the pick was undone): its run stops.
                    if let Some(i) = seen.iter().position(|e| e.0 == g.uid) {
                        seen.swap_remove(i);
                        effectcraft_engine::cutout_job::stop(g.uid);
                    }
                    continue;
                };
                match seen.iter_mut().find(|e| e.0 == g.uid) {
                    Some(e) if e.1 == h => {
                        // Its run was started since the change was seen: a second one would stop it.
                        e.3 |= fixed;
                        if !e.3 && now.duration_since(e.2) >= PROPAGATE_DELAY {
                            e.3 = true;
                            due.push((layer.id, g.uid));
                        } else if !e.3 {
                            pending = true;
                        }
                    }
                    Some(e) => {
                        (e.1, e.2, e.3) = (h, now, fixed);
                        pending |= !fixed;
                    }
                    None => {
                        seen.push((g.uid, h, now, fixed));
                        pending |= !fixed;
                    }
                }
            }
        }
        // An instance that is gone (its pick undone, its layer removed) is
        // forgotten, unless another comp still holds it. its run was stopped
        // by the history step that removed it (`cutout_job::stop_unpicked`): SEEN is process-wide,
        // so a stop here also hit another app's runs (an instance not in this app's project).
        let project = &app.session.project;
        seen.retain(|e| {
            present.contains(&e.0) || project.comps().any(|(_, c)| c.layers.iter().any(|l| l.effects().is_some_and(|fx| fx.groups().any(|g| g.uid == e.0))))
        });
        if seen.len() > 4096 {
            seen.clear();
        }
    }
    PENDING.store(pending, std::sync::atomic::Ordering::Relaxed);
    for (lid, uid) in due {
        if let Err(e) = app.session.execute("cutout.propagate", json!({"layer": lid.0, "effect": uid})) {
            log::warn!("Remove Background: {e}");
        }
    }
    watch_edges(app);
}

/// Per instance: the hash of its data and edge settings when its refine job last
/// started (once per change: a failing one isn't retried until something changes).
static REFINED: std::sync::Mutex<Vec<(u64, u64)>> = std::sync::Mutex::new(Vec::new());

/// A Remove Background of the active comp whose viewer frame drew the Hard edge in place
/// of a soft one ("Refining edges…") starts `cutout.refineEdges` (a background job), once per
/// change of its data or edge settings, never while its propagation or refine job runs.
fn watch_edges(app: &mut EffectcraftApp) {
    use effectcraft_engine::effects::autocutout::{Status, last_status};
    let Some(comp) = app.session.active_comp_id().and_then(|c| app.session.project.comp(c)) else { return };
    let mut due = vec![];
    {
        let mut done = REFINED.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        for layer in &comp.layers {
            let Some(fx) = layer.effects() else { continue };
            for g in fx.groups().filter(|g| g.enabled && g.match_id == ac::ID) {
                if last_status(g.uid as u32) != Some(Status::RefiningEdges)
                    || effectcraft_engine::cutout_job::progress(g.uid).is_some()
                    || effectcraft_engine::cutout_job::refine_progress(g.uid).is_some()
                {
                    continue;
                }
                let Some(h) = edges_hash(g) else { continue };
                if done.iter().any(|(u, k)| *u == g.uid && *k == h) {
                    continue;
                }
                done.retain(|(u, _)| *u != g.uid);
                done.push((g.uid, h));
                due.push((layer.id, g.uid));
            }
        }
        if done.len() > 4096 {
            done.clear();
        }
    }
    for (lid, uid) in due {
        if let Err(e) = app.session.execute("cutout.refineEdges", json!({"layer": lid.0, "effect": uid})) {
            log::warn!("Remove Background: {e}");
        }
    }
}

/// [`instance_hash`] with the edge settings.
fn edges_hash(g: &effectcraft_engine::project::PropGroup) -> Option<u64> {
    let mut h = instance_hash(g)?;
    for id in ["edgeMode", "edgeWidth"] {
        for b in g.get(id).map(|p| format!("{:?}", p.value)).unwrap_or_default().bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    Some(h)
}

/// Wake the UI for a propagation [`watch`] is waiting to start (or a mask whose
/// re-key `custom_fx_ui::watch_cutout` put off).
pub fn repaint(ctx: &egui::Context) {
    if PENDING.load(std::sync::atomic::Ordering::Relaxed) || super::custom_fx_ui::CUTOUT_LATE.load(std::sync::atomic::Ordering::Relaxed) {
        ctx.request_repaint_after(PROPAGATE_DELAY / 4);
    }
}

/// The effect header's progress line while instance `uid`'s edges are refined
/// ("Refining edges… 12 / 48 frames"; translations tabled).
pub fn refine_line(uid: u64) -> Option<String> {
    let (done, total) = effectcraft_engine::cutout_job::refine_progress(uid)?;
    Some(format!("Refining edges… {done} / {total} frames"))
}

/// The effect header's progress line while instance `uid` propagates
/// ("Tracking… 120 / 480 frames"; translations tabled).
pub fn progress_line(uid: u64) -> Option<String> {
    let (ready, total) = effectcraft_engine::cutout_job::progress(uid)?;
    if effectcraft_engine::cutout_job::waiting(uid) {
        // Not "Tracking… 0 / 0 frames" while an export makes its masks.
        return Some("Waiting for the export's Remove Background pass…".into());
    }
    Some(match effectcraft_engine::cutout_job::left(uid) {
        Some(left) if ready < total => format!("Tracking… {ready} / {total} frames, {left}"),
        _ => format!("Tracking… {ready} / {total} frames"),
    })
}

// ---------------------------------------------------------------- corrections

/// What a press with the tool does (the options bar's buttons; translations tabled).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Mode {
    /// Clicks (+ / − with Alt) and boxes: the gestures.
    Click,
    /// A + brush stroke prompt on the frame (it becomes an anchor). Hollistic: the tool starts
    /// with it (paint over the subject; the first stroke applies Remove Background).
    #[default]
    BrushIn,
    /// A − brush stroke prompt.
    BrushOut,
    /// Paint a Force In override.
    ForceIn,
    /// Paint a Force Out override.
    ForceOut,
    /// Paint a Refine Edge area (soft matting there, whatever Edge Mode says).
    Refine,
}

impl Mode {
    // Hollistic: the brushes first (the default gesture), then Click / box.
    pub const ALL: [Mode; 6] = [Mode::BrushIn, Mode::BrushOut, Mode::Click, Mode::ForceIn, Mode::ForceOut, Mode::Refine];

    pub fn label(self) -> &'static str {
        match self {
            Mode::Click => "Click",
            Mode::BrushIn => "+ Brush",
            Mode::BrushOut => "− Brush",
            Mode::ForceIn => "Force In",
            Mode::ForceOut => "Force Out",
            Mode::Refine => "Refine Edge",
        }
    }

    pub fn key(self) -> &'static str {
        match self {
            Mode::Click => "click",
            Mode::BrushIn => "brushIn",
            Mode::BrushOut => "brushOut",
            Mode::ForceIn => "forceIn",
            Mode::ForceOut => "forceOut",
            Mode::Refine => "refine",
        }
    }

    /// Whether the mode paints (a drag is a stroke, not a box).
    pub fn paints(self) -> bool {
        self != Mode::Click
    }
}

/// How long a Force In / Force Out override lasts (the options bar's choice).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Lasts {
    #[default]
    Frame,
    /// [`LASTS_FRAMES`] frames.
    Frames,
    UntilNextAnchor,
}

/// The frame count of [`Lasts::Frames`].
pub const LASTS_FRAMES: u32 = 10;

impl Lasts {
    pub const ALL: [Lasts; 3] = [Lasts::Frame, Lasts::Frames, Lasts::UntilNextAnchor];

    pub fn label(self) -> &'static str {
        match self {
            Lasts::Frame => "This Frame",
            Lasts::Frames => "10 Frames",
            Lasts::UntilNextAnchor => "Until Next Anchor",
        }
    }

    pub fn key(self) -> &'static str {
        match self {
            Lasts::Frame => "frame",
            Lasts::Frames => "frames",
            Lasts::UntilNextAnchor => "untilNextAnchor",
        }
    }

    /// The command's `duration`.
    pub fn json(self) -> Value {
        match self {
            Lasts::Frame => json!("frame"),
            Lasts::Frames => json!({"frames": LASTS_FRAMES}),
            Lasts::UntilNextAnchor => json!("untilNextAnchor"),
        }
    }
}

/// The tool's options (the window's memory, not the project).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Opts {
    pub mode: Mode,
    /// The brush radius (source pixels).
    pub radius: f32,
    pub lasts: Lasts,
    pub follow: bool,
    /// Onion Skin: the previous frame's edge over the current outline.
    pub onion: bool,
    /// Hollistic: which way Fix Frame tracks again.
    pub fix: Fix,
}

/// Hollistic: which way Fix Frame tracks again from the fixed frame (`cutout.fixFrame`'s
/// `direction`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Fix {
    #[default]
    Forward,
    Backward,
    Both,
}

impl Fix {
    pub const ALL: [Fix; 3] = [Fix::Forward, Fix::Backward, Fix::Both];

    pub fn label(self) -> &'static str {
        match self {
            Fix::Forward => "Re-track forward",
            Fix::Backward => "Re-track backward",
            Fix::Both => "Re-track both ways",
        }
    }

    pub fn key(self) -> &'static str {
        match self {
            Fix::Forward => "forward",
            Fix::Backward => "backward",
            Fix::Both => "both",
        }
    }
}

impl Default for Opts {
    fn default() -> Opts {
        Opts { mode: Mode::BrushIn, radius: BRUSH_DEFAULT, lasts: Lasts::Frame, follow: false, onion: false, fix: Fix::Forward }
    }
}

pub const BRUSH_DEFAULT: f32 = 12.0;
pub const BRUSH_MIN: f32 = 1.0;
pub const BRUSH_MAX: f32 = 500.0;

static OPTS: std::sync::Mutex<Option<Opts>> = std::sync::Mutex::new(None);

/// The tool's options (process-wide, like the tool itself).
pub fn opts() -> Opts {
    OPTS.lock().unwrap_or_else(std::sync::PoisonError::into_inner).unwrap_or_default()
}

pub fn set_opts(o: Opts) {
    *OPTS.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(o);
}

/// The radius after `[` (`grow` false) or `]`: a fifth smaller / a quarter larger.
pub fn resized(r: f32, grow: bool) -> f32 {
    (if grow { r * 1.25 } else { r * 0.8 }).clamp(BRUSH_MIN, BRUSH_MAX)
}

/// Every frame before the shortcuts: while the Remove Background tool paints (a brush or
/// Force mode) and the viewer or the Layer panel has the focus, a plain `[` / `]` resizes the
/// brush (upstream's Move In / Out Point to Current Time don't also run).
pub fn keys(app: &mut EffectcraftApp, ctx: &egui::Context) {
    use crate::dock::PanelKind;
    let o = opts();
    if app.ui.tool != crate::state::Tool::AutoCutout
        || !o.mode.paints()
        || app.dialog.is_some()
        || ctx.egui_wants_keyboard_input()
        || !matches!(app.ui.focused, PanelKind::Composition | PanelKind::Viewer(_) | PanelKind::Layer)
    {
        return;
    }
    for (key, grow) in [(egui::Key::OpenBracket, false), (egui::Key::CloseBracket, true)] {
        let hit = ctx.input_mut(|i| {
            let n = i.events.len();
            i.events.retain(|e| !matches!(e, egui::Event::Key { key: k, pressed: true, modifiers, .. } if *k == key && modifiers.is_none()));
            i.events.len() != n
        });
        if hit {
            set_opts(Opts { radius: resized(opts().radius, grow), ..opts() });
        }
    }
}

/// The command a painted stroke sends on `layer` (layer = source pixels): a + / − stroke prompt
/// or a Force In / Force Out override of the current `object`. `None` in Click mode.
pub fn paint_request(layer: LayerId, object: Option<u32>, o: &Opts, points: &[[f64; 2]]) -> Option<(&'static str, Value)> {
    if points.is_empty() {
        return None;
    }
    let mut q = json!({"layer": layer.0});
    let obj = object.map(|o| json!(o));
    match o.mode {
        Mode::Click => None,
        Mode::BrushIn | Mode::BrushOut => {
            q["positive"] = json!(o.mode == Mode::BrushIn);
            q["radius"] = json!(o.radius);
            q["points"] = json!(points);
            if let Some(v) = obj {
                q["object"] = v;
            }
            Some(("cutout.stroke", q))
        }
        Mode::ForceIn | Mode::ForceOut | Mode::Refine => {
            let mut add = json!({
                // A Refine Edge stroke is an override of kind refine.
                "kind": match o.mode { Mode::ForceIn => "in", Mode::Refine => "refine", _ => "out" },
                "radius": o.radius,
                "points": points,
                "duration": o.lasts.json(),
                "follow": o.follow,
            });
            if let Some(v) = obj {
                add["object"] = v;
            }
            q["add"] = add;
            Some(("cutout.override", q))
        }
    }
}

/// Send a painted stroke (layer pixels) on `layer`.
fn send_paint(app: &mut EffectcraftApp, layer: &Layer, points: Vec<[f64; 2]>) {
    let (has, object) = current(layer);
    // Hollistic: a + stroke on a clip without it applies Remove Background (`cutout.stroke`).
    if !has && opts().mode != Mode::BrushIn {
        app.ui.status = "Remove Background: paint over the subject with + Brush first".into();
        return;
    }
    let Some((cmd, q)) = paint_request(layer.id, object, &opts(), &points) else { return };
    app.ui.status = match app.session.execute(cmd, q) {
        Ok(r) if cmd == "cutout.stroke" => status_of(&r["mask"]),
        Ok(_) => String::new(),
        Err(e) => e.to_string(),
    };
}

/// The screen path of the stroke being painted (the drag so far), and the brush's radius on
/// screen in the viewer (the hover's).
static PATH: std::sync::Mutex<Vec<Pos2>> = std::sync::Mutex::new(Vec::new());
static BRUSH_SCREEN: std::sync::Mutex<Option<f32>> = std::sync::Mutex::new(None);

fn path() -> Vec<Pos2> {
    PATH.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone()
}

fn push_path(p: Pos2) {
    let mut v = PATH.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if v.last().is_none_or(|q| q.distance(p) >= 1.5) {
        v.push(p);
    }
}

fn take_path() -> Vec<Pos2> {
    std::mem::take(&mut *PATH.lock().unwrap_or_else(std::sync::PoisonError::into_inner))
}

/// The colour a mode paints in.
fn mode_colour(m: Mode, accent: Color32) -> Color32 {
    match m {
        Mode::BrushIn | Mode::ForceIn => Color32::from_rgb(80, 220, 100),
        Mode::BrushOut | Mode::ForceOut => Color32::from_rgb(240, 80, 80),
        Mode::Refine => Color32::from_rgb(90, 170, 255),
        Mode::Click => accent,
    }
}

/// The painted path and the brush disc (`r` screen points) at its end.
fn draw_paint(painter: &egui::Painter, pts: &[Pos2], r: f32, c: Color32) {
    if pts.len() > 1 {
        painter.add(egui::Shape::line(pts.to_vec(), Stroke::new((2.0 * r).max(1.0), c.gamma_multiply(0.45))));
    }
    if let Some(p) = pts.last() {
        painter.circle_stroke(*p, r.max(1.0), Stroke::new(1.5, c));
    }
}

/// The span bar's height (the Layer panel's and the Effect Controls row).
pub const SPAN_BAR: f32 = 18.0;

/// Whether `layer` runs Remove Background (the Layer panel then shows the span bar).
pub fn has_cutout(layer: &Layer) -> bool {
    layer.effects().is_some_and(|f| f.groups().any(|g| g.match_id == ac::ID))
}

#[derive(Clone)]
struct SpanMemo {
    key: u64,
    at: std::time::Instant,
    state: Option<Arc<effectcraft_engine::cutout_job::SpanState>>,
    /// The first comp time showing each source frame of `state.frames`.
    times: Arc<std::collections::BTreeMap<i64, effectcraft_engine::time::Tick>>,
}

/// The span state of instance `g` on `layer` (recomputed when its data, the masks or the layer's
/// timing change, at most four times a second).
fn span_of(app: &EffectcraftApp, ctx: &egui::Context, layer: &Layer, g: &effectcraft_engine::project::PropGroup) -> Option<SpanMemo> {
    let cid = app.session.active_comp_id()?;
    let mut key = instance_hash(g).unwrap_or(0) ^ effectcraft_engine::render::cutout_store::epoch().wrapping_mul(0x9e37_79b9);
    for v in [layer.in_point.0, layer.out_point.0, layer.start_time.0] {
        key = key.wrapping_mul(0x100_0000_01b3) ^ v as u64;
    }
    let id = egui::Id::unique(("cutout-span", g.uid));
    let old: Option<SpanMemo> = ctx.data(|d| d.get_temp(id));
    if let Some(m) = &old
        && (m.key == key || m.at.elapsed() < std::time::Duration::from_millis(250))
    {
        if m.key != key {
            ctx.request_repaint_after(std::time::Duration::from_millis(250));
        }
        return Some(m.clone());
    }
    let s = &app.session;
    let state =
        effectcraft_engine::cutout_job::span_state(&s.project, s.footage.as_ref(), s.expr.as_deref(), cid, layer.id, g.uid, s.time_of(cid)).ok().map(Arc::new);
    let mut times = std::collections::BTreeMap::new();
    for (t, f) in effectcraft_engine::cutout_job::shown_frames(&s.project, s.footage.as_ref(), s.expr.as_deref(), cid, layer.id) {
        if let Some(f) = f {
            times.entry(f).or_insert(t);
        }
    }
    let m = SpanMemo { key, at: std::time::Instant::now(), state, times: Arc::new(times) };
    ctx.data_mut(|d| d.insert_temp(id, m.clone()));
    Some(m)
}

fn cutout_group(layer: &Layer) -> Option<&effectcraft_engine::project::PropGroup> {
    layer.effects().and_then(|f| f.groups().find(|g| g.match_id == ac::ID))
}

/// The span bar (item 6) of instance `uid` (`None`: the layer's first) in `r`, under
/// the Layer panel (`prefix` "cutout.span") or in Effect Controls' header row: the layer's source frames, the span (its ends drag →
/// `cutout.setSpan`, one undo step), finished frames (green), pending ones (grey), anchors
/// (diamonds) and problem frames (red ticks: a click goes there), the current frame; Previous /
/// Next Problem buttons on the right.
pub fn span_bar(app: &mut EffectcraftApp, ui: &mut egui::Ui, p: &egui::Painter, r: Rect, layer: &Layer, uid: Option<u64>, prefix: &str) {
    let t = app.tokens;
    let Some(g) = (match uid {
        Some(u) => layer.effects().and_then(|f| f.groups().find(|g| g.uid == u && g.match_id == ac::ID)),
        None => cutout_group(layer),
    }) else {
        return;
    };
    let uid = g.uid;
    let ctx = ui.ctx().clone();
    let Some(memo) = span_of(app, &ctx, layer, g) else { return };
    let Some(st) = memo.state.clone() else { return };
    p.rect_filled(r, 0.0, t.panel_bg);
    // The buttons.
    let bw = 22.0;
    let next_r = Rect::from_min_size(pos2(r.max.x - 6.0 - bw, r.min.y + 1.0), vec2(bw, r.height() - 2.0));
    let prev_r = next_r.translate(vec2(-bw - 4.0, 0.0));
    let (prev_id, next_id) = if prefix == "cutout.span" {
        ("cutout.span.prevProblem".to_string(), "cutout.span.nextProblem".to_string())
    } else {
        (format!("effectControls.cutout.{uid}.prevProblem"), format!("effectControls.cutout.{uid}.nextProblem"))
    };
    for (rect, label, id, cmd) in [(prev_r, "◀", &prev_id, "cutout.previousProblem"), (next_r, "▶", &next_id, "cutout.nextProblem")] {
        if crate::widgets::text_button(ui, rect, label, false, &t, egui::Id::unique((id.as_str(), uid))).clicked() {
            app.ui.status = match app.session.execute(cmd, json!({"layer": layer.id.0, "effect": uid})) {
                Ok(_) => String::new(),
                Err(e) => e.to_string(),
            };
        }
        app.auto.add(id, rect, if cmd == "cutout.nextProblem" { "Next Problem Frame" } else { "Previous Problem Frame" });
    }
    let [lo, hi] = st.frames;
    let n = (hi - lo + 1).max(1) as f64;
    let track = Rect::from_min_max(pos2(r.min.x + 10.0, r.min.y + 3.0), pos2(prev_r.min.x - 8.0, r.max.y - 3.0));
    if track.width() < 20.0 {
        return;
    }
    let x_of = |f: f64| track.min.x + ((f - lo as f64) / n) as f32 * track.width();
    let f_of = |x: f32| (lo as f64 + ((x - track.min.x) / track.width()).clamp(0.0, 0.9999) as f64 * n).floor() as i64;
    p.rect_filled(track, 2.0, t.pasteboard);
    let [s0, s1] = st.span.map_or([lo, hi], |s| [s[0].max(lo), s[1].min(hi)]);
    if s0 <= s1 {
        p.rect_filled(Rect::from_min_max(pos2(x_of(s0 as f64), track.min.y), pos2(x_of(s1 as f64 + 1.0), track.max.y)), 2.0, Color32::from_rgb(90, 90, 96));
    }
    // Finished frames (runs of them) along the bottom.
    let mut k = 0;
    while k < st.ready.len() {
        if !st.ready[k] {
            k += 1;
            continue;
        }
        let a = k;
        while k < st.ready.len() && st.ready[k] {
            k += 1;
        }
        let cr = Rect::from_min_max(pos2(x_of((lo + a as i64) as f64), track.max.y - 4.0), pos2(x_of((lo + k as i64) as f64), track.max.y));
        p.rect_filled(cr, 0.0, Color32::from_rgb(70, 200, 90));
    }
    for f in &st.problems {
        let x = x_of(*f as f64 + 0.5);
        p.line_segment([pos2(x, track.min.y), pos2(x, track.max.y)], Stroke::new(2.0, Color32::from_rgb(235, 60, 60)));
    }
    for f in &st.anchors {
        let c = pos2(x_of(*f as f64 + 0.5), track.center().y);
        let d = 4.5;
        p.add(egui::Shape::convex_polygon(
            vec![c + vec2(0.0, -d), c + vec2(d, 0.0), c + vec2(0.0, d), c + vec2(-d, 0.0)],
            Color32::from_rgb(240, 200, 40),
            Stroke::new(1.0, Color32::from_black_alpha(160)),
        ));
    }
    // The current frame.
    let cur = memo.times.iter().filter(|(_, tt)| **tt <= app.session.time()).max_by_key(|(_, tt)| **tt).map(|(f, _)| *f);
    if let Some(cf) = cur {
        let cx = x_of(cf as f64 + 0.5);
        p.line_segment([pos2(cx, r.min.y), pos2(cx, r.max.y)], Stroke::new(1.0, t.timecode));
    }
    p.rect_stroke(track, 2.0, Stroke::new(1.0, Color32::from_black_alpha(140)), StrokeKind::Outside);
    app.auto.add(&format!("{prefix}.bar"), track, "Remove Background span");
    let (ha, hb) = (x_of(s0 as f64), x_of(s1 as f64 + 1.0));
    app.auto.add(&format!("{prefix}.start"), Rect::from_center_size(pos2(ha, track.center().y), vec2(8.0, track.height())), "Span start");
    app.auto.add(&format!("{prefix}.end"), Rect::from_center_size(pos2(hb, track.center().y), vec2(8.0, track.height())), "Span end");
    for f in &st.problems {
        app.auto.add(
            &format!("{prefix}.problem.{f}"),
            Rect::from_center_size(pos2(x_of(*f as f64 + 0.5), track.center().y), vec2(6.0, track.height())),
            "Problem frame",
        );
    }
    let resp = ui.interact(track, egui::Id::unique(("cutout-span-bar", prefix, uid)), Sense::click_and_drag());
    let hid = egui::Id::unique(("cutout-span-handle", prefix, uid));
    if resp.drag_started()
        && let Some(pos) = ui.input(|i| i.pointer.press_origin())
    {
        let h = if (pos.x - ha).abs() < 6.0 {
            1
        } else if (pos.x - hb).abs() < 6.0 {
            2
        } else {
            0
        };
        ctx.data_mut(|m| m.insert_temp(hid, h));
    }
    let handle: i32 = ctx.data(|m| m.get_temp(hid)).unwrap_or(0);
    if let Some(pos) = resp.interact_pointer_pos() {
        let f = f_of(pos.x);
        if handle == 0 && (resp.clicked() || resp.dragged()) {
            // A click near a problem tick goes to it; elsewhere to the frame under the pointer.
            let near = st.problems.iter().copied().filter(|q| (x_of(*q as f64 + 0.5) - pos.x).abs() < 4.0).min_by_key(|q| q.abs_diff(f));
            if let Some(tt) = memo.times.get(&near.unwrap_or(f)) {
                let _ = app.session.execute("time.set", json!({"time": tt.seconds()}));
            }
        }
        if handle != 0 && resp.dragged() {
            p.line_segment([pos2(pos.x, track.min.y), pos2(pos.x, track.max.y)], Stroke::new(2.0, Color32::from_rgb(240, 200, 40)));
        }
        if handle != 0 && resp.drag_stopped() {
            let (from, to) = if handle == 1 { (f.min(s1), s1) } else { (s0, f.max(s0)) };
            if let Err(e) = app.session.execute("cutout.setSpan", json!({"layer": layer.id.0, "effect": uid, "from": from, "to": to})) {
                app.ui.status = e.to_string();
            }
        }
    }
    if resp.drag_stopped() {
        ctx.data_mut(|m| m.remove::<i32>(hid));
    }
}

/// The options bar's correction controls (after View): the paint mode, the brush
/// radius (`[` / `]`), the override's duration and Follow subject, and Onion Skin. The next x.
pub fn correction_options(app: &mut EffectcraftApp, ui: &mut egui::Ui, p: &egui::Painter, mut x: f32, cy: f32) -> f32 {
    let t = app.tokens;
    let mut o = opts();
    let button = |app: &mut EffectcraftApp, ui: &mut egui::Ui, x: &mut f32, label: &str, id: &str, on: bool| -> bool {
        let w = p.layout_no_wrap(label.to_string(), Tokens::ui(11.5), t.text).size().x + 14.0;
        let r = Rect::from_min_size(pos2(*x, cy - 10.0), vec2(w, 20.0));
        let resp = ui.interact(r, egui::Id::unique(("cutout-opt", id.to_string())), Sense::click());
        if on {
            p.rect_filled(r, 3.0, t.accent.gamma_multiply(0.35));
        }
        p.rect_stroke(r, 3.0, Stroke::new(1.0, if resp.hovered() || on { t.accent } else { t.field_border }), StrokeKind::Inside);
        p.text(r.center(), Align2::CENTER_CENTER, label, Tokens::ui(11.5), t.text);
        app.auto.add(id, r, label);
        *x = r.max.x + 4.0;
        resp.clicked()
    };
    for m in Mode::ALL {
        if button(app, ui, &mut x, m.label(), &format!("header.cutout.mode.{}", m.key()), o.mode == m) {
            o.mode = m;
        }
    }
    if o.mode.paints() {
        let label = format!("{:.0} px", o.radius);
        let lr = p.text(pos2(x + 4.0, cy), Align2::LEFT_CENTER, &label, Tokens::ui(11.5), t.text_dim);
        app.auto.add("header.cutout.radius", lr, &label);
        x = lr.max.x + 8.0;
    }
    if matches!(o.mode, Mode::ForceIn | Mode::ForceOut | Mode::Refine) {
        // One dropdown for how long a stroke lasts and Follow subject.
        let ids: Vec<String> = Lasts::ALL.iter().map(|l| format!("header.cutout.lasts.{}", l.key())).collect();
        let mut rows: Vec<(&str, &str, bool)> = Lasts::ALL.iter().zip(&ids).map(|(l, id)| (id.as_str(), l.label(), o.lasts == *l)).collect();
        rows.push(("", "-", false));
        rows.push(("header.cutout.follow", "Follow subject", o.follow));
        let short = if o.lasts == Lasts::UntilNextAnchor { "To Anchor" } else { o.lasts.label() };
        let face = if o.follow { format!("{short} · Follow") } else { short.to_string() };
        if let Some(i) =
            bar_menu(app, ui, p, &mut x, cy, "header.cutout.lasts", &face, "How long a stroke lasts, and whether it follows the subject's motion", &rows)
        {
            match Lasts::ALL.get(i) {
                Some(l) => o.lasts = *l,
                None => o.follow = !o.follow,
            }
        }
    }
    set_opts(o);
    x + 8.0
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

    use super::*;

    fn disc(w: usize, h: usize, cx: f32, cy: f32, r: f32) -> Mask {
        let matte = (0..w * h).map(|i| if ((i % w) as f32 + 0.5 - cx).hypot((i / w) as f32 + 0.5 - cy) < r { 255 } else { 0 }).collect();
        Mask { w, h, matte, ..Default::default() }
    }

    #[test]
    fn the_outline_is_drawn_only_on_mask_edges() {
        let m = disc(32, 32, 16.0, 16.0, 8.0);
        let (w, h, px) = overlay_rgba(&[([255, 0, 0], &m)], View::Outline).unwrap();
        let mut drawn = 0;
        for y in 0..h {
            for x in 0..w {
                if px[(y * w + x) * 4 + 3] == 0 {
                    continue;
                }
                drawn += 1;
                let at = |x: i64, y: i64| m.matte.get(y as usize * w + x as usize).copied().unwrap_or(0) >= 128;
                let (xi, yi) = (x as i64, y as i64);
                assert!(at(xi, yi), "({x}, {y}) is outside the mask");
                assert!(!(at(xi - 1, yi) && at(xi + 1, yi) && at(xi, yi - 1) && at(xi, yi + 1)), "({x}, {y}) is inside, not on the edge");
                assert_eq!(&px[(y * w + x) * 4..(y * w + x) * 4 + 3], &[255, 0, 0]);
            }
        }
        // A ring: about the circumference, far fewer than the area.
        assert!((30..90).contains(&drawn), "{drawn} edge pixels");
        // A mask filling the frame has no edge (the frame's border isn't one).
        let full = Mask { w: 4, h: 4, matte: vec![255; 16], ..Default::default() };
        assert!(overlay_rgba(&[([0, 255, 0], &full)], View::Outline).unwrap().2.chunks(4).all(|p| p[3] == 0));
    }

    #[test]
    fn red_overlay_and_alpha_views() {
        let m = disc(8, 8, 4.0, 4.0, 2.0);
        let (_, _, red) = overlay_rgba(&[([200, 10, 10], &m)], View::Red).unwrap();
        let centre = (4 * 8 + 4) * 4;
        assert_eq!(&red[centre..centre + 4], &[200, 10, 10, 120]);
        assert_eq!(red[3], 0, "outside: clear");
        let (_, _, a) = overlay_rgba(&[([200, 10, 10], &m)], View::Alpha).unwrap();
        assert_eq!(&a[centre..centre + 4], &[255, 255, 255, 255]);
        assert_eq!(&a[0..4], &[0, 0, 0, 255]);
        assert!(overlay_rgba(&[([1, 2, 3], &m)], View::Off).is_none());
        assert!(overlay_rgba(&[], View::Outline).is_none());
    }

    #[test]
    fn gestures_become_the_right_commands() {
        let l = LayerId(7);
        // First click: a pick (applies the effect).
        let (c, q) = request(l, false, None, [3.0, 4.0], None, false, false).unwrap();
        assert_eq!((c, q["point"].clone()), ("cutout.pick", json!([3.0, 4.0])));
        // Alt before anything is picked: nothing.
        assert!(request(l, false, None, [3.0, 4.0], None, true, false).is_none());
        // Then clicks add points to the current object; Alt subtracts.
        let (c, q) = request(l, true, Some(2), [5.0, 6.0], None, true, false).unwrap();
        assert_eq!((c, q["positive"].clone(), q["object"].clone()), ("cutout.point", json!(false), json!(2)));
        // Shift: a new object; a box replaces the frame's prompts with it.
        let (c, q) = request(l, true, Some(2), [5.0, 6.0], None, false, true).unwrap();
        assert_eq!((c, q["object"].clone()), ("cutout.pick", json!("new")));
        let (c, q) = request(l, true, Some(2), [5.0, 6.0], Some([1.0, 2.0, 3.0, 4.0]), false, false).unwrap();
        assert_eq!((c, q["box"].clone(), q.get("point").is_none()), ("cutout.pick", json!([1.0, 2.0, 3.0, 4.0]), true));
    }

    /// Painted strokes become stroke prompts or overrides; `[` / `]` resize.
    #[test]
    fn painted_strokes_become_the_right_commands() {
        let l = LayerId(7);
        let pts = [[1.0, 2.0], [3.0, 4.0]];
        assert!(paint_request(l, Some(1), &Opts { mode: Mode::Click, ..Opts::default() }, &pts).is_none(), "Click mode paints nothing");
        // Hollistic: + Brush is the default gesture.
        assert_eq!(Opts::default().mode, Mode::BrushIn);
        assert_eq!(Mode::ALL[0], Mode::BrushIn);
        let (c, q) = paint_request(l, None, &Opts::default(), &pts).unwrap();
        assert_eq!((c, q["positive"].clone(), q.get("object").is_none()), ("cutout.stroke", json!(true), true));
        let o = Opts { mode: Mode::BrushOut, radius: 6.0, ..Opts::default() };
        let (c, q) = paint_request(l, Some(2), &o, &pts).unwrap();
        assert_eq!((c, q["positive"].clone(), q["radius"].clone(), q["object"].clone()), ("cutout.stroke", json!(false), json!(6.0), json!(2)));
        let o = Opts { mode: Mode::ForceIn, lasts: Lasts::Frames, follow: true, ..o };
        let (c, q) = paint_request(l, Some(2), &o, &pts).unwrap();
        assert_eq!(c, "cutout.override");
        assert_eq!(
            (q["add"]["kind"].clone(), q["add"]["duration"].clone(), q["add"]["follow"].clone()),
            (json!("in"), json!({"frames": LASTS_FRAMES}), json!(true))
        );
        assert!(paint_request(l, Some(2), &o, &[]).is_none());
        // The Refine Edge brush paints an override of kind refine.
        let r = Opts { mode: Mode::Refine, ..o };
        let (c, q) = paint_request(l, Some(2), &r, &pts).unwrap();
        assert_eq!((c, q["add"]["kind"].clone()), ("cutout.override", json!("refine")));
        assert!(resized(10.0, true) > 10.0 && resized(10.0, false) < 10.0);
        assert_eq!((resized(BRUSH_MAX, true), resized(BRUSH_MIN, false)), (BRUSH_MAX, BRUSH_MIN));
    }

    #[test]
    fn the_status_line_says_what_the_decode_did() {
        assert_eq!(status_of(&json!({"state": "queued", "embedding": "computing"})), "Computing embedding…");
        assert_eq!(status_of(&json!({"state": "ready", "embedding": "cached"})), "");
        assert!(status_of(&json!({"state": "unavailable", "error": "no model"})).contains("no model"));
    }
}

//! Hollistic: the viewer side of Clip ▸ Follow an Object... (`track.followObject`).
//!
//! The command hands the frontend the selected clip and the clips under it at the playhead. With
//! several, a bar at the top of the viewer asks which one the object is in; then the viewer asks
//! for a box around the object: drag one (or click the object for a box around the click). The box
//! runs `track.follow`, which follows the object from the playhead as a background job. While it
//! runs, a chip shows its progress with Stop. Esc or Cancel ends the pick without a change.
//!
//! Automation ids: `viewer.follow.area` (the box drag), `viewer.follow.source.<i>` (the clip
//! choice, topmost first), `viewer.follow.cancel`, `viewer.follow.progress`, `viewer.follow.stop`.

use egui::{Align2, Color32, Rect, Sense, Stroke, pos2, vec2};
use serde_json::{Value, json};

use crate::EffectcraftApp;
use crate::panels::viewer::ViewerMap;
use crate::theme::Tokens;

/// The box a click (no drag) makes around the object, in timeline pixels.
const CLICK_BOX: f64 = 80.0;

/// A pick waiting for its box.
#[derive(Clone, Debug, Default)]
pub struct Pick {
    pub comp: u64,
    /// The clip that will follow.
    pub layer: u64,
    /// The clips under it at the playhead (id, name), topmost first.
    pub sources: Vec<(u64, String)>,
    /// The clip the object is in, once known.
    pub source: Option<u64>,
    /// Where the box drag began (timeline pixels).
    from: Option<[f64; 2]>,
}

fn pick_id() -> egui::Id {
    egui::Id::unique("viewer-follow-pick")
}

/// The pick in progress, if any.
pub fn current(ctx: &egui::Context) -> Option<Pick> {
    ctx.data(|d| d.get_temp::<Pick>(pick_id()))
}

fn set(ctx: &egui::Context, p: Option<Pick>) {
    ctx.data_mut(|d| match p {
        Some(p) => {
            d.insert_temp(pick_id(), p);
        }
        None => d.remove::<Pick>(pick_id()),
    });
}

/// `track.followObject`'s frontend: start the pick from the command's `{comp, layer, sources}`.
pub fn start(app: &mut EffectcraftApp, ctx: &egui::Context, p: &Value) -> Result<(), String> {
    let comp = p.get("comp").and_then(Value::as_u64).ok_or("no timeline")?;
    let layer = p.get("layer").and_then(Value::as_u64).ok_or("select a text, sticker, image or shape clip")?;
    let sources: Vec<(u64, String)> = p
        .get("sources")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|s| Some((s.get("layer")?.as_u64()?, s.get("name").and_then(Value::as_str).unwrap_or("Clip").to_string())))
        .take(32)
        .collect();
    if sources.is_empty() {
        return Err("There is no clip with a picture under it at the playhead".into());
    }
    let source = (sources.len() == 1).then(|| sources[0].0);
    set(ctx, Some(Pick { comp, layer, sources, source, from: None }));
    app.ui.status = if source.is_some() { "Drag a box around the object to follow (Esc cancels)".into() } else { "Choose the clip the object is in".into() };
    Ok(())
}

fn chip(app: &mut EffectcraftApp, ui: &mut egui::Ui, painter: &egui::Painter, r: Rect, text: &str, id: &str) -> bool {
    let t = app.tokens;
    app.auto.add(id, r, text);
    painter.rect_filled(r, r.height() / 2.0, Color32::from_black_alpha(200));
    crate::widgets::text_button(ui, r, text, false, &t, egui::Id::unique(id)).clicked()
}

/// Drawn on top of the viewer's own gestures (`viewer.rs` `phase_tail`).
pub fn viewer_hook(app: &mut EffectcraftApp, ui: &mut egui::Ui, painter: &egui::Painter, map: &ViewerMap) {
    let ctx = ui.ctx().clone();
    let t = app.tokens;
    progress_chip(app, ui, painter, map);
    let Some(mut pick) = current(&ctx) else { return };
    let active = app.session.active_comp_id().map(|c| c.0);
    if active != Some(pick.comp) || app.session.active_comp().and_then(|c| c.layer(effectcraft_engine::project::LayerId(pick.layer))).is_none() {
        set(&ctx, None);
        return;
    }
    if ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Escape)) {
        set(&ctx, None);
        app.ui.status = String::new();
        return;
    }
    let area = map.area;
    let bar = Rect::from_min_size(area.min + vec2(10.0, 10.0), vec2((area.width() - 20.0).max(40.0), 26.0));
    painter.rect_filled(bar, 6.0, Color32::from_black_alpha(170));
    let mut x = bar.min.x + 10.0;
    let ask = if pick.source.is_some() { "Drag a box around the object to follow" } else { "The object is in which clip?" };
    let g = painter.layout_no_wrap(ask.to_string(), Tokens::ui(12.0), t.text);
    let gw = g.size().x;
    painter.galley(pos2(x, bar.center().y - g.size().y / 2.0), g, t.text);
    x += gw + 12.0;
    if pick.source.is_none() {
        for (i, (id, name)) in pick.sources.clone().iter().enumerate() {
            let w = painter.layout_no_wrap(name.clone(), Tokens::ui(11.5), t.text).size().x + 20.0;
            let r = Rect::from_min_size(pos2(x, bar.min.y + 3.0), vec2(w, 20.0));
            if chip(app, ui, painter, r, name, &format!("viewer.follow.source.{i}")) {
                pick.source = Some(*id);
                app.ui.status = "Drag a box around the object to follow (Esc cancels)".into();
            }
            x += w + 6.0;
        }
    }
    let cancel = Rect::from_min_size(pos2(bar.max.x - 74.0, bar.min.y + 3.0), vec2(66.0, 20.0));
    if chip(app, ui, painter, cancel, "Cancel", "viewer.follow.cancel") {
        set(&ctx, None);
        app.ui.status = String::new();
        return;
    }
    if let Some(source) = pick.source {
        // The box: drag it, or click the object.
        let drag_area = Rect::from_min_max(pos2(area.min.x, bar.max.y + 4.0), area.max);
        let resp = ui.interact(drag_area, egui::Id::unique("viewer-follow-area"), Sense::click_and_drag());
        app.auto.add("viewer.follow.area", drag_area, "Drag a box around the object to follow");
        if resp.hovered() {
            ctx.set_cursor_icon(egui::CursorIcon::Crosshair);
        }
        if resp.drag_started()
            && let Some(o) = ctx.input(|i| i.pointer.press_origin())
        {
            pick.from = Some(map.to_comp(o));
        }
        let now = ctx.input(|i| i.pointer.interact_pos()).map(|p| map.to_comp(p));
        if let (Some(a), Some(b)) = (pick.from, now)
            && resp.dragged()
        {
            let r = Rect::from_two_pos(map.to_screen(a), map.to_screen(b));
            painter.rect_stroke(r, 0.0, Stroke::new(1.5, t.accent), egui::StrokeKind::Outside);
            painter.rect_filled(r, 0.0, t.accent.gamma_multiply(0.12));
        }
        let mut done: Option<[f64; 4]> = None;
        if resp.drag_stopped()
            && let (Some(a), Some(b)) = (pick.from, now)
        {
            done = Some([a[0].min(b[0]), a[1].min(b[1]), a[0].max(b[0]), a[1].max(b[1])]);
        } else if resp.clicked()
            && let Some(c) = resp.interact_pointer_pos().map(|p| map.to_comp(p))
        {
            let h = CLICK_BOX / 2.0;
            done = Some([c[0] - h, c[1] - h, c[0] + h, c[1] + h]);
        }
        if let Some(b) = done {
            set(&ctx, None);
            app.ui.status = String::new();
            let q = json!({"layer": pick.layer, "source": source, "box": b});
            if let Err(e) = crate::menus::invoke(app, &ctx, "track.follow", q) {
                app.ui.status = e;
            }
            return;
        }
    }
    set(&ctx, Some(pick));
}

/// While a follow's analysis runs: "Following the object… 40 %" with Stop.
fn progress_chip(app: &mut EffectcraftApp, ui: &mut egui::Ui, painter: &egui::Painter, map: &ViewerMap) {
    if app.session.following().is_none() || !app.session.is_tracking() {
        return;
    }
    let t = app.tokens;
    let pct = app.session.track_progress().filter(|p| p.total > 0).map(|p| (p.done * 100 / p.total).min(100)).unwrap_or(0);
    let text = format!("Following the object... {pct} %");
    let r = Rect::from_min_size(pos2(map.area.min.x + 10.0, map.area.max.y - 36.0), vec2(260.0, 26.0));
    painter.rect_filled(r, 13.0, Color32::from_black_alpha(190));
    painter.text(pos2(r.min.x + 12.0, r.center().y), Align2::LEFT_CENTER, &text, Tokens::ui(12.0), t.text);
    app.auto.add("viewer.follow.progress", r, &text);
    let stop = Rect::from_min_size(pos2(r.max.x - 62.0, r.min.y + 3.0), vec2(56.0, 20.0));
    if chip(app, ui, painter, stop, "Stop", "viewer.follow.stop") {
        let ctx = ui.ctx().clone();
        if let Err(e) = crate::menus::invoke(app, &ctx, "track.stop", json!({})) {
            app.ui.status = e;
        }
    }
    ui.ctx().request_repaint_after(std::time::Duration::from_millis(100));
}

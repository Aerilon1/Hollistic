//! Logging in the Footage panel: the markers logged on the open footage (ticks and
//! range bars on its ruler, the "+ Marker" and "Selects" buttons), their rows in the Markers panel
//! (click: go to the marker; double-click: edit; right-click: Set In/Out to Marker, Make Subclip
//! from Marker, Delete) and the Edit Footage Marker form. Everything runs `footage.*` commands
//! (`engine/src/cmd/footage_marks.rs`); the panels call in at one place each.

use effectcraft_engine::project::{ItemId, ItemKind};
use effectcraft_engine::time::Tick;
use egui::{Align2, Rect, Sense, Stroke, pos2, vec2};
use serde_json::{Value, json};

use super::panel_kit as kit;
use crate::EffectcraftApp;
use crate::i18n::tr;
use crate::theme::Tokens;

/// One logged marker as the panels show it.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct SrcRow {
    pub index: usize,
    pub time: Tick,
    pub duration: Tick,
    pub comment: String,
    pub timecode: String,
}

/// The logged markers of the footage `item` whose note contains `filter` (any case), by time.
pub(crate) fn rows(app: &EffectcraftApp, item: ItemId, filter: &str) -> Vec<SrcRow> {
    let Some(ItemKind::Footage(f)) = app.session.project.item(item).map(|i| &i.kind) else { return vec![] };
    let needle = filter.trim().to_lowercase();
    f.user_markers
        .0
        .iter()
        .enumerate()
        .filter(|(_, m)| needle.is_empty() || m.comment.to_lowercase().contains(&needle))
        .map(|(index, m)| SrcRow { index, time: m.time, duration: m.duration, comment: m.comment.clone(), timecode: f.timecode(f.frame_rate.frame_at(m.time)) })
        .collect()
}

/// The footage whose log the Markers panel lists: the one open in the Footage panel.
pub(crate) fn source_item(app: &EffectcraftApp) -> Option<ItemId> {
    let item = app.session.state.footage_panel.as_ref()?.item;
    match app.session.project.item(item).map(|i| &i.kind) {
        Some(ItemKind::Footage(f)) if f.duration > Tick::ZERO => Some(item),
        _ => None,
    }
}

/// Ticks (and range bars) of the logged markers on the Footage panel's ruler; a click on one goes
/// to its time.
pub fn ruler_marks(app: &mut EffectcraftApp, ui: &mut egui::Ui, ruler: Rect, item: ItemId, dur: Tick) {
    let t = app.tokens;
    let p = ui.painter().with_clip_rect(ruler.expand(2.0));
    let secs = dur.seconds().max(1e-9);
    let x_of = |tt: Tick| ruler.min.x + (tt.seconds() / secs).clamp(0.0, 1.0) as f32 * ruler.width();
    for r in rows(app, item, "") {
        let x = x_of(r.time);
        if r.duration > Tick::ZERO {
            let end = x_of(r.time + r.duration).max(x + 1.0);
            p.rect_filled(Rect::from_min_max(pos2(x, ruler.min.y + 10.0), pos2(end, ruler.max.y - 6.0)), 0.0, t.accent.gamma_multiply(0.45));
        }
        p.line_segment([pos2(x, ruler.min.y), pos2(x, ruler.max.y)], Stroke::new(1.5, t.accent));
        p.add(egui::Shape::convex_polygon(vec![pos2(x, ruler.min.y), pos2(x + 6.0, ruler.min.y + 3.0), pos2(x, ruler.min.y + 6.0)], t.accent, Stroke::NONE));
        let hit = Rect::from_center_size(pos2(x, ruler.center().y), vec2(8.0, ruler.height()));
        let resp = ui.interact(hit, egui::Id::unique(("footage-mk", r.index)), Sense::click());
        let name = if r.comment.is_empty() { "marker".to_string() } else { r.comment.clone() };
        app.auto.add(&format!("footage.marker.{}", r.index), hit, &name);
        if resp.clicked() {
            kit::exec(app, "footage.setTime", json!({"time": r.time.seconds()}));
        }
    }
}

/// The "+ Marker" and "Selects" buttons after the transport controls (only when they fit).
pub fn buttons(app: &mut EffectcraftApp, ui: &mut egui::Ui, bar: Rect, x: f32) {
    let y = bar.min.y + 5.0;
    if x + 64.0 < bar.max.x - 4.0 && kit::button(app, ui, Rect::from_min_size(pos2(x, y), vec2(64.0, 20.0)), "footage.addMarker", "+ Marker", false) {
        kit::exec(app, "footage.addMarker", json!({}));
    }
    if x + 64.0 + 58.0 < bar.max.x - 4.0
        && kit::button(app, ui, Rect::from_min_size(pos2(x + 68.0, y), vec2(54.0, 20.0)), "footage.makeSubclipsFromMarkers", "Selects", false)
    {
        kit::exec(app, "footage.makeSubclipsFromMarkers", json!({}));
    }
}

/// The Markers panel's section for the open footage's log: a heading and one row per marker,
/// drawn from `*y` downward in `body`; returns how many rows it drew.
pub(crate) fn section(app: &mut EffectcraftApp, ui: &mut egui::Ui, body: Rect, y: &mut f32, filter: &str, cols: [Option<f32>; 4]) -> usize {
    let Some(item) = source_item(app) else { return 0 };
    let list = rows(app, item, filter);
    let t = app.tokens;
    let p = ui.painter().with_clip_rect(body);
    let name = app.session.project.item(item).map(|i| i.name.clone()).unwrap_or_default();
    p.text(pos2(body.min.x + 8.0, *y + 9.0), Align2::LEFT_CENTER, format!("{}: {name}", tr("Media")), Tokens::semibold(11.0), t.text_dim);
    *y += 20.0;
    let fps = app.session.project.item(item).and_then(|i| i.frame_rate());
    let (mut go, mut act): (Option<Tick>, Option<(usize, &'static str)>) = (None, None);
    for row in &list {
        let r = Rect::from_min_size(pos2(body.min.x, *y), vec2(body.width(), 22.0));
        *y += 22.0;
        if !r.intersects(body) {
            continue;
        }
        let resp = ui.interact(r, egui::Id::unique(("mks", row.index)), Sense::click());
        if resp.hovered() {
            p.rect_filled(r, 0.0, t.hover);
        }
        p.rect_filled(Rect::from_center_size(pos2(r.min.x + 12.0, r.center().y), vec2(8.0, 8.0)), 2.0, t.accent);
        let cy = r.center().y;
        p.text(pos2(r.min.x + cols[0].unwrap_or(22.0), cy), Align2::LEFT_CENTER, &row.timecode, Tokens::mono(11.5), t.timecode);
        if let (Some(x), true) = (cols[1], row.duration > Tick::ZERO) {
            let d = fps.map_or(String::new(), |fr| {
                effectcraft_engine::commands::footage_panel::timecode(app.session.project.item(item), fr, fr.frame_at(row.duration))
            });
            p.text(pos2(r.min.x + x, cy), Align2::LEFT_CENTER, d, Tokens::mono(11.5), t.text_dim);
        }
        if let Some(x) = cols[2] {
            p.text(pos2(r.min.x + x, cy), Align2::LEFT_CENTER, &name, Tokens::ui(12.0), t.text_dim);
        }
        let cx = cols[3].unwrap_or(112.0);
        p.text(pos2(r.min.x + cx, cy), Align2::LEFT_CENTER, row.comment.lines().next().unwrap_or_default(), Tokens::ui(12.0), t.text);
        let id = format!("markers.row.footage.{}", row.index);
        app.auto.add(&id, r.intersect(body), if row.comment.is_empty() { "marker" } else { &row.comment });
        app.auto.add(
            &format!("{id}.comment"),
            Rect::from_min_max(pos2(r.min.x + cx, r.min.y), r.max).intersect(body),
            row.comment.lines().next().unwrap_or_default(),
        );
        if resp.clicked() {
            go = Some(row.time);
        }
        if resp.double_clicked() {
            act = Some((row.index, "edit"));
        }
        let ranged = row.duration > Tick::ZERO;
        crate::widgets::context_menu(&resp, |ui| {
            if ui.button(tr("Set In/Out to Marker")).clicked() {
                act = Some((row.index, "both"));
                ui.close();
            }
            if ui.button(tr("Set Out to Marker")).clicked() {
                act = Some((row.index, "out"));
                ui.close();
            }
            if ui.add_enabled(ranged, egui::Button::new(tr("Make Subclip from Marker"))).clicked() {
                act = Some((row.index, "subclip"));
                ui.close();
            }
            if ui.button(tr("Edit Marker...")).clicked() {
                act = Some((row.index, "edit"));
                ui.close();
            }
            if ui.button(tr("Delete Marker")).clicked() {
                act = Some((row.index, "delete"));
                ui.close();
            }
        });
    }
    if let Some(time) = go {
        kit::exec(app, "footage.setTime", json!({"time": time.seconds()}));
    }
    if let Some((index, what)) = act {
        let ctx = ui.ctx().clone();
        let p = json!({"item": item.0, "index": index});
        let with = |extra: Value| {
            let mut v = p.clone();
            v["which"] = extra;
            v
        };
        let (cmd, params) = match what {
            "both" => ("footage.markerToInOut", p),
            "out" => ("footage.markerToInOut", with(json!("out"))),
            "subclip" => ("footage.makeSubclipFromMarker", p),
            "delete" => ("footage.removeMarker", p),
            _ => ("footage.setMarker", p),
        };
        if let Err(e) = crate::menus::invoke(app, &ctx, cmd, params) {
            app.ui.status = e;
        }
    }
    list.len()
}

/// The Edit Footage Marker form (`footage.setMarker` without fields): the note and the duration in
/// seconds (0: a point marker). `None` when the marker isn't there (the command says why).
pub(crate) fn edit_form(s: &effectcraft_engine::Session, p: &Value) -> Option<(String, Vec<super::forms::Field>)> {
    let item = match p.get("item") {
        Some(Value::Number(n)) => ItemId(n.as_u64()?),
        _ => s.state.footage_panel.as_ref().map(|v| v.item)?,
    };
    let Some(ItemKind::Footage(f)) = s.project.item(item).map(|i| &i.kind) else { return None };
    let m = f.user_markers.0.get(usize::try_from(p.get("index")?.as_u64()?).ok()?)?;
    Some((
        "Edit Footage Marker".into(),
        vec![super::forms::Field::text("comment", "Note", &m.comment), super::forms::Field::num("duration", "Duration (s)", m.duration.seconds())],
    ))
}

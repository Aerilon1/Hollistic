//! The Markers panel. Every marker of the composition: its own and its layers',
//! sorted by comp time, with a colour swatch, the time, the duration, the owner and the comment.
//! A click jumps the playhead to the marker (and selects the row), a double-click opens the Marker
//! dialog, Delete removes the selected row's marker, and the filter box narrows the list to the
//! comments that contain its text. Rows are keyed on owner and index, not time, so two markers at
//! one time are two rows.

use effectcraft_engine::project::Comp;
use effectcraft_engine::time::Tick;
use egui::{Align2, Rect, Sense, pos2, vec2};
use serde_json::json;

use super::markers_ui::{self, MarkerRef};
use crate::i18n::tr;
use crate::theme::Tokens;
use crate::{EffectcraftApp, widgets};

const ROW_H: f32 = 22.0;
const FILTER_H: f32 = 24.0;
const HEAD_H: f32 = 18.0;

/// One row: a marker of the comp (`layer: None`) or of a layer, with its comp time.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Row {
    pub layer: Option<u64>,
    pub index: usize,
    pub time: Tick,
    pub duration: Tick,
    pub label: effectcraft_engine::color::Label,
    pub comment: String,
    pub owner: String,
}

impl Row {
    fn marker(&self) -> MarkerRef {
        MarkerRef { layer: self.layer, index: self.index }
    }
}

/// The rows of `comp` whose comment contains `filter` (any case), by comp time; markers at one
/// time keep the comp's first, then the layers' in stack order.
pub(crate) fn rows(comp: &Comp, filter: &str) -> Vec<Row> {
    let needle = filter.trim().to_lowercase();
    let mut v: Vec<Row> = comp
        .markers
        .iter()
        .enumerate()
        .map(|(i, m)| Row {
            layer: None,
            index: i,
            time: m.time,
            duration: m.duration,
            label: m.label,
            comment: m.comment.clone(),
            owner: tr("Timeline").to_string(),
        })
        .collect();
    for l in &comp.layers {
        v.extend(l.markers.iter().enumerate().map(|(i, m)| Row {
            layer: Some(l.id.0),
            index: i,
            time: l.comp_time(m.time),
            duration: m.duration,
            label: m.label,
            comment: m.comment.clone(),
            owner: l.name.clone(),
        }));
    }
    v.retain(|r| needle.is_empty() || r.comment.to_lowercase().contains(&needle));
    v.sort_by_key(|r| r.time);
    v
}

/// The columns' x (from the row's left) in a wide panel: Time, Duration, Owner, Comment.
const COLUMNS: [f32; 4] = [22.0, 112.0, 190.0, 300.0];

/// The columns a panel `w` wide shows (`None`: left out). The
/// Comment column, what a log is read for, stays on screen: a panel narrower than 420 px (the
/// Editing workspace's 300 px group) leaves out Owner, one narrower than 300 px Duration too.
pub(crate) fn columns(w: f32) -> [Option<f32>; 4] {
    if w >= 420.0 {
        COLUMNS.map(Some)
    } else if w >= 300.0 {
        [Some(COLUMNS[0]), Some(COLUMNS[1]), None, Some(COLUMNS[2])]
    } else {
        [Some(COLUMNS[0]), None, None, Some(COLUMNS[1])]
    }
}

/// A row's tooltip in a narrow panel: its duration and owner.
fn hidden_columns(app: &EffectcraftApp, c: &Comp, row: &Row) -> String {
    let mut v = vec![];
    if row.duration > Tick(0) {
        v.push(format!("{}: {}", tr("Duration"), crate::panels::timecode(&app.session, c, row.duration)));
    }
    v.push(format!("{}: {}", tr("Owner"), row.owner));
    if !row.comment.is_empty() {
        v.push(row.comment.clone());
    }
    v.join("\n")
}

fn selected_id() -> egui::Id {
    egui::Id::unique("markers-selected")
}

fn filter_id() -> egui::Id {
    egui::Id::unique("markers-filter")
}

/// The selected row's marker and the time it had when it was picked: the selection is dropped when
/// that index holds another marker by now (an edit re-sorts the list).
type Picked = (Option<u64>, usize, Tick);

pub fn show(app: &mut EffectcraftApp, ui: &mut egui::Ui, rect: Rect) {
    let t = app.tokens;
    let p = ui.painter().with_clip_rect(rect);
    let Some(c) = app.session.active_comp_arc() else { return footage_only(app, ui, rect) };
    // Filter box.
    let mut filter: String = ui.data(|d| d.get_temp(filter_id())).unwrap_or_default();
    let fr = Rect::from_min_size(pos2(rect.min.x + 8.0, rect.min.y + 4.0), vec2((rect.width() - 16.0).max(40.0), FILTER_H));
    widgets::search_field(ui, fr, &mut filter, tr("Filter comments"), &t);
    app.auto.add("markers.filter", fr, "Filter comments");
    ui.data_mut(|d| d.insert_temp(filter_id(), filter.clone()));
    // Column heads.
    let head = Rect::from_min_size(pos2(rect.min.x, fr.max.y + 2.0), vec2(rect.width(), HEAD_H));
    let cols = columns(rect.width());
    for (x, text) in cols.iter().zip([tr("Time"), tr("Duration"), tr("Owner"), tr("Comment")]) {
        if let Some(x) = x {
            p.text(pos2(head.min.x + x, head.center().y), Align2::LEFT_CENTER, text, Tokens::ui(10.5), t.text_faint);
        }
    }
    let body = Rect::from_min_max(pos2(rect.min.x, head.max.y), rect.max);
    let list = rows(&c, &filter);
    let total: usize = c.markers.len() + c.layers.iter().map(|l| l.markers.len()).sum::<usize>();
    let scroll = widgets::PanelScroll::begin(ui, egui::Id::unique("markers-scroll"), body);
    // upstream's gutter: the rows stop before the scroll bar.
    let body = scroll.content;
    let mut y = body.min.y + 4.0 - scroll.offset;
    // The log of the footage open in the Footage panel comes first.
    let src_rows = super::footage_log::section(app, ui, body, &mut y, &filter, cols);
    if list.is_empty() && src_rows == 0 {
        let msg = if total == 0 { tr("No timeline markers") } else { tr("No markers match the filter") };
        p.with_clip_rect(body).text(body.center(), Align2::CENTER_CENTER, msg, Tokens::ui(12.0), t.text_faint);
    }
    let mut picked: Option<Picked> = ui.data(|d| d.get_temp(selected_id()));
    // A selection the list no longer has (the marker moved or was deleted) is dropped.
    if let Some((layer, index, time)) = picked
        && !rows(&c, "").iter().any(|r| (r.layer, r.index, r.time) == (layer, index, time))
    {
        picked = None;
    }
    let bp = p.with_clip_rect(body);
    let (mut jump, mut open) = (None, None);
    for row in &list {
        let r = Rect::from_min_size(pos2(body.min.x, y), vec2(body.width(), ROW_H));
        y += ROW_H;
        if !r.intersects(body) {
            continue;
        }
        let mine = Some((row.layer, row.index, row.time)) == picked;
        let mut resp = ui.interact(r, egui::Id::unique(("mk", row.layer, row.index)), Sense::click());
        // The columns a narrow panel leaves out are in the row's tooltip.
        if cols[1].is_none() || cols[2].is_none() {
            resp = resp.on_hover_text(hidden_columns(app, &c, row));
        }
        if mine {
            bp.rect_filled(r, 0.0, t.row_selected);
        } else if resp.hovered() {
            bp.rect_filled(r, 0.0, t.hover);
        }
        let col = markers_ui::marker_color(&t, row.label);
        bp.rect_filled(Rect::from_center_size(pos2(r.min.x + 12.0, r.center().y), vec2(8.0, 8.0)), 2.0, col);
        let cy = r.center().y;
        let comment_x = cols[3].unwrap_or(COLUMNS[3]);
        bp.text(
            pos2(r.min.x + cols[0].unwrap_or(COLUMNS[0]), cy),
            Align2::LEFT_CENTER,
            crate::panels::timecode(&app.session, &c, row.time),
            Tokens::mono(11.5),
            t.timecode,
        );
        if let Some(x) = cols[1]
            && row.duration > Tick(0)
        {
            bp.text(pos2(r.min.x + x, cy), Align2::LEFT_CENTER, crate::panels::timecode(&app.session, &c, row.duration), Tokens::mono(11.5), t.text_dim);
        }
        if let Some(x) = cols[2] {
            let owner_clip = bp.with_clip_rect(Rect::from_min_max(pos2(r.min.x + x, r.min.y), pos2(r.min.x + comment_x - 6.0, r.max.y)));
            owner_clip.text(pos2(r.min.x + x, cy), Align2::LEFT_CENTER, &row.owner, Tokens::ui(12.0), t.text_dim);
        }
        bp.text(pos2(r.min.x + comment_x, cy), Align2::LEFT_CENTER, row.comment.lines().next().unwrap_or_default(), Tokens::ui(12.0), t.text);
        let id = match row.layer {
            Some(l) => format!("markers.row.layer.{l}.{}", row.index),
            None => format!("markers.row.comp.{}", row.index),
        };
        app.auto.add(&id, r.intersect(body), if row.comment.is_empty() { "marker" } else { &row.comment });
        // The Comment cell, `markers.row.<…>.comment`.
        let cell = Rect::from_min_max(pos2(r.min.x + comment_x, r.min.y), r.max).intersect(body);
        app.auto.add(&format!("{id}.comment"), cell, row.comment.lines().next().unwrap_or_default());
        if resp.clicked() {
            picked = Some((row.layer, row.index, row.time));
            jump = Some(row.time);
        }
        if resp.double_clicked() {
            open = Some(row.marker());
        }
    }
    let content = y + 8.0 - (body.min.y - scroll.offset);
    scroll.end(ui, &mut app.auto, "markers.scroll", content, &t);
    if let Some(time) = jump {
        markers_ui::jump_to(app, time.seconds());
    }
    if let Some(m) = open
        && let Err(e) = markers_ui::open_dialog(app, m)
    {
        app.ui.status = e;
    }
    // Delete (or Backspace) removes the selected row's marker while the panel has focus and no
    // text is being edited (the global Delete leaves this panel alone).
    if app.ui.focused == crate::dock::PanelKind::Markers
        && app.dialog.is_none()
        && let Some((layer, index, _)) = picked
        && ui.input(|i| i.key_pressed(egui::Key::Delete) || i.key_pressed(egui::Key::Backspace))
        && !ui.ctx().egui_wants_keyboard_input()
    {
        let params = match layer {
            Some(l) => json!({"layer": l, "index": index}),
            None => json!({"index": index}),
        };
        if let Err(e) = app.session.execute("markers.delete", params) {
            app.ui.status = e.to_string();
        }
        picked = None;
    }
    ui.data_mut(|d| match picked {
        Some(v) => {
            d.insert_temp(selected_id(), v);
        }
        None => d.remove::<Picked>(selected_id()),
    });
}

/// No composition open: the Markers panel still lists the log of the footage open in
/// the Footage panel (logging needs no throw-away comp).
fn footage_only(app: &mut EffectcraftApp, ui: &mut egui::Ui, rect: Rect) {
    if super::footage_log::source_item(app).is_none() {
        return;
    }
    let t = app.tokens;
    let mut filter: String = ui.data(|d| d.get_temp(filter_id())).unwrap_or_default();
    let fr = Rect::from_min_size(pos2(rect.min.x + 8.0, rect.min.y + 4.0), vec2((rect.width() - 16.0).max(40.0), FILTER_H));
    widgets::search_field(ui, fr, &mut filter, tr("Filter comments"), &t);
    app.auto.add("markers.filter", fr, "Filter comments");
    ui.data_mut(|d| d.insert_temp(filter_id(), filter.clone()));
    let body = Rect::from_min_max(pos2(rect.min.x, fr.max.y + 2.0), rect.max);
    let scroll = widgets::PanelScroll::begin(ui, egui::Id::unique("markers-scroll"), body);
    let body = scroll.content;
    let mut y = body.min.y + 4.0 - scroll.offset;
    super::footage_log::section(app, ui, body, &mut y, &filter, columns(rect.width()));
    let content = y + 8.0 - (body.min.y - scroll.offset);
    scroll.end(ui, &mut app.auto, "markers.scroll", content, &t);
}

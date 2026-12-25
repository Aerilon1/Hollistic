//! custom (EffectCraft 2586): tab strips that wrap onto more rows ([`DockStyle::wrap_tabs`]).
//!
//! Tabs keep their natural width and fill rows left to right; a tab that does not fit starts a new
//! row, and the strip is that many [`DockStyle::tab_height`] rows tall, the body below it. Every
//! row but the last stretches its tabs to the row's end; the last row keeps natural widths and its
//! leftover is the drag bar, at least [`DockStyle::drag_bar_width`] wide (a tab that would leave
//! less moves to a row of its own). The first row ends at the host's group header; the rows below
//! it run the strip's whole width. A tab is cut with "…" only when it is wider than a whole row.
//! When the group's rect has no room for every row (it keeps [`DockStyle::min_pane`] for its body,
//! or is minimized), the last row that fits falls back to the single-row fit: tabs shrink, then the
//! rest go to the overflow menu.
//!
//! The layout is a pure function of the strip's size and the tabs' widths: no state is carried
//! between frames, so a live resize changes the rows only where the width crosses a breakpoint.
//!
//! [`DockStyle::wrap_tabs`]: crate::docking::DockStyle::wrap_tabs
//! [`DockStyle::tab_height`]: crate::docking::DockStyle::tab_height
//! [`DockStyle::drag_bar_width`]: crate::docking::DockStyle::drag_bar_width
//! [`DockStyle::min_pane`]: crate::docking::DockStyle::min_pane

use std::{fmt::Debug, hash::Hash};

use egui::{Rect, Sense, StrokeKind, Ui, pos2};

use super::{BORDER_BAND, GroupKind, TabGroup, fit_with_extra};
use crate::docking::{Action, DropTarget, render::Renderer, surface::TAB_PADDING};

/// Slack in comparing a row's used width with its room, so float noise does not flip a tab
/// between rows from one frame to the next.
const SLACK: f32 = 0.01;

/// More rows than this are never laid out (each panel tab, the extra tabs and the overflow menu
/// could each take one).
const MAX_ROWS: usize = crate::docking::MAX_PANELS + 2;

#[cfg(test)]
mod tests;

/// What a wrapped strip holds at a place.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(in crate::docking) enum Item {
    /// The panel tab at this index of the group's panels.
    Tab(usize),
    /// The host's extra tabs ([`crate::docking::DockContent::group_extra_tabs`]).
    Extra,
    /// The "…" button listing the panels that did not fit.
    Overflow,
}

/// A wrapped strip, in points from its left edge (before any right-to-left mirroring).
#[derive(Clone, Debug, Default, PartialEq)]
pub(in crate::docking) struct Rows {
    /// `(item, row, x, width)` in logical order.
    pub(in crate::docking) placed: Vec<(Item, usize, f32, f32)>,
    /// Panel tabs only the overflow menu lists, in logical order.
    pub(in crate::docking) overflow: Vec<usize>,
    /// The drag bar: its row, its left edge and its width (it ends at that row's end).
    pub(in crate::docking) bar: (usize, f32, f32),
    /// Rows the strip takes, at least one.
    pub(in crate::docking) rows: usize,
}

fn extent(value: f32) -> f32 {
    if value.is_finite() { value.clamp(0.0, 1_000_000.0) } else { 0.0 }
}

/// Lay out a group's tabs on rows of a strip `width` wide whose first row ends `header` before
/// the strip's end. `widths` are the panel tabs' natural widths, `extra` the host's extra tabs'
/// (zero: none), `max_rows` the rows the group has room for, `grab` the least drag bar on the last
/// row and `minimum` the narrowest a tab shrinks to in the fallback row.
#[allow(clippy::too_many_arguments)]
pub(in crate::docking) fn wrap(widths: &[f32], active: usize, extra: f32, width: f32, header: f32, max_rows: usize, grab: f32, minimum: f32) -> Rows {
    let width = extent(width);
    let header = extent(header).min(width);
    let grab = extent(grab);
    let max_rows = max_rows.clamp(1, MAX_ROWS);
    let room = |row: usize| if row == 0 { width - header } else { width };
    let extra = extent(extra);
    let items: Vec<(Item, f32)> =
        widths.iter().enumerate().map(|(i, w)| (Item::Tab(i), extent(*w))).chain((extra > 0.0).then_some((Item::Extra, extra))).collect();
    // Fill rows left to right; a tab that does not fit starts the next row.
    let mut rows: Vec<Vec<(Item, f32)>> = vec![Vec::new()];
    for (item, w) in items {
        let used = rows.last().map_or(0.0, |row| row.iter().map(|(_, w)| w).sum::<f32>());
        if rows.last().is_some_and(|row| !row.is_empty()) && used + w > room(rows.len() - 1) + SLACK {
            rows.push(Vec::new());
        }
        let row = rows.len() - 1;
        if let Some(last) = rows.last_mut() {
            last.push((item, w.min(room(row))));
        }
    }
    // The last row keeps room for the drag bar: its last tab moves to a row of its own, and a tab
    // alone on the last row gives up the room.
    let leftover = |rows: &[Vec<(Item, f32)>]| {
        let row = rows.len().saturating_sub(1);
        room(row) - rows.last().map_or(0.0, |r| r.iter().map(|(_, w)| w).sum::<f32>())
    };
    if leftover(&rows) + SLACK < grab
        && rows.last().is_some_and(|row| row.len() >= 2)
        && let Some(moved) = rows.last_mut().and_then(Vec::pop)
    {
        let row = rows.len();
        rows.push(vec![(moved.0, moved.1.min(room(row)))]);
    }
    let short = grab - leftover(&rows);
    if short > 0.0
        && let Some(last) = rows.last_mut().and_then(|row| row.last_mut())
    {
        last.1 = (last.1 - short).max(0.0);
    }
    if rows.len() > max_rows {
        return fallback(&rows, max_rows, widths, active, extra, room, grab, minimum);
    }
    let count = rows.len();
    let mut out = Rows { rows: count, ..Rows::default() };
    for (row, items) in rows.iter().enumerate() {
        let used: f32 = items.iter().map(|(_, w)| w).sum();
        let tabs = items.iter().filter(|(item, _)| matches!(item, Item::Tab(_))).count();
        // Every row but the last reaches the row's end.
        let stretch = if row + 1 < count && tabs > 0 { ((room(row) - used) / tabs as f32).max(0.0) } else { 0.0 };
        let mut x = 0.0;
        for (item, w) in items {
            let w = if matches!(item, Item::Tab(_)) { w + stretch } else { *w };
            out.placed.push((*item, row, x, w));
            x += w;
        }
        if row + 1 == count {
            out.bar = (row, x.min(room(row)), (room(row) - x).max(0.0));
        }
    }
    out
}

/// [`wrap`] when `rows` are more than the group has room for: the rows before the last that fits
/// as they are, and in that last row the single-row fit of the rest.
#[allow(clippy::too_many_arguments)]
fn fallback(
    rows: &[Vec<(Item, f32)>],
    max_rows: usize,
    widths: &[f32],
    active: usize,
    extra: f32,
    room: impl Fn(usize) -> f32,
    grab: f32,
    minimum: f32,
) -> Rows {
    let last = max_rows - 1;
    let mut out = Rows { rows: max_rows, ..Rows::default() };
    for (row, items) in rows.iter().enumerate().take(last) {
        let used: f32 = items.iter().map(|(_, w)| w).sum();
        let tabs = items.iter().filter(|(item, _)| matches!(item, Item::Tab(_))).count().max(1);
        let stretch = ((room(row) - used) / tabs as f32).max(0.0);
        let mut x = 0.0;
        for (item, w) in items {
            let w = w + stretch;
            out.placed.push((*item, row, x, w));
            x += w;
        }
    }
    let rest: Vec<usize> = rows.iter().skip(last).flatten().filter_map(|(item, _)| if let Item::Tab(i) = item { Some(*i) } else { None }).collect();
    let rest_widths: Vec<f32> = rest.iter().map(|i| widths.get(*i).copied().map_or(0.0, extent)).collect();
    let local_active = rest.iter().position(|i| *i == active).unwrap_or(0);
    let available = (room(last) - grab).max(0.0);
    let (fit, extra_width) = fit_with_extra(&rest_widths, local_active, available, extra, minimum);
    let mut x = 0.0;
    for (local, w) in &fit.shown {
        if let Some(index) = rest.get(*local) {
            out.placed.push((Item::Tab(*index), last, x, *w));
            x += w;
        }
    }
    out.overflow = fit.overflow.iter().filter_map(|local| rest.get(*local).copied()).collect();
    if !out.overflow.is_empty() && fit.overflow_width > 0.0 {
        out.placed.push((Item::Overflow, last, x, fit.overflow_width));
        x += fit.overflow_width;
    }
    if extra_width > 0.0 {
        out.placed.push((Item::Extra, last, x, extra_width));
        x += extra_width;
    }
    out.bar = (last, x.min(room(last)), (room(last) - x).max(0.0));
    out
}

impl<P: Clone + Eq + Hash + Debug + Send + Sync + 'static> Renderer<'_, P> {
    /// [`Renderer::group`]'s strip and body when [`crate::docking::DockStyle::wrap_tabs`] is on,
    /// for a group that has a strip. Draws what `group` draws (tabs, the overflow menu, the
    /// header, the extra tabs, the drag bar and border band, the wheel area, the drop target,
    /// the body and the border), with the tabs on [`wrap`]'s rows.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn wrapped_group(&mut self, ui: &mut Ui, panels: &[P], active: usize, minimized: bool, rect: Rect, kind: GroupKind, movable: bool) {
        let Some(selected) = panels.get(active) else { return };
        let policy = self.permissions(selected);
        let splits = matches!(kind, GroupKind::Frame | GroupKind::Floating { .. }) && policy.accepts_splits;
        let rtl = self.style.right_to_left;
        let floating = matches!(kind, GroupKind::Floating { .. });
        let th = self.style.tab_height;
        let requested = self.content.group_header_width(panels, selected, floating, rect.width());
        let header_width = if requested.is_finite() { requested.clamp(0.0, rect.width()) } else { 0.0 };
        let widths: Vec<f32> = panels
            .iter()
            .map(|p| {
                self.content
                    .label(ui, p, &self.label_of(p), &self.style.font, self.style.text)
                    .into_galley(ui, Some(egui::TextWrapMode::Extend), f32::INFINITY, self.style.font.clone())
                    .size()
                    .x
                    + TAB_PADDING
            })
            .collect();
        let wanted = self.content.group_extra_tabs_width(panels, selected, floating);
        let wanted = if wanted.is_finite() { wanted.max(0.0) } else { 0.0 };
        // Rows that leave the body its least height; a minimized group keeps only its rect.
        let keep = if minimized { 0.0 } else { self.style.min_pane };
        let fits = ((rect.height() - keep) / th).floor();
        let max_rows = if fits.is_finite() && fits >= 1.0 { fits.min(MAX_ROWS as f32) as usize } else { 1 };
        let rows = wrap(&widths, active, wanted, rect.width(), header_width, max_rows, self.style.drag_bar_width, self.style.min_tab_width);
        let strip = Rect::from_min_max(rect.min, pos2(rect.right(), (rect.top() + th * rows.rows as f32).min(rect.bottom())));
        ui.painter().rect_filled(strip, 0.0, self.style.tab_background);
        let mirror = |r: Rect| {
            if rtl {
                Rect::from_x_y_ranges((strip.left() + strip.right() - r.right())..=(strip.left() + strip.right() - r.left()), r.y_range())
            } else {
                r
            }
        };
        let at = |row: usize, x: f32, w: f32| {
            let top = (strip.top() + th * row as f32).min(strip.bottom());
            mirror(Rect::from_min_max(pos2(strip.left() + x, top), pos2(strip.left() + x + w, (top + th).min(strip.bottom()))))
        };
        let first_row = Rect::from_min_max(strip.min, pos2(strip.right(), (strip.top() + th).min(strip.bottom())));
        if header_width > 0.0 {
            let header = mirror(Rect::from_min_max(pos2(strip.right() - header_width, first_row.top()), first_row.max));
            self.host_area(ui, "header", header, selected, |content, ui| content.group_header(ui, panels, selected, floating));
        }
        let owner = TabGroup { panels, selected, minimized, kind, rect };
        let mut shown = Vec::new();
        let mut extra = Rect::NOTHING;
        for (item, row, x, w) in &rows.placed {
            let place = at(*row, *x, *w);
            match item {
                Item::Tab(index) => {
                    let Some(panel) = panels.get(*index) else { continue };
                    self.tab(ui, panel, place, *index == active, rect, Some(&owner));
                    shown.push((panel.clone(), place));
                }
                Item::Extra => {
                    extra = place;
                    self.host_area(ui, "extra-tabs", place, selected, |content, ui| content.group_extra_tabs(ui, panels, selected, floating));
                }
                Item::Overflow => {
                    let response = ui.interact(place, self.id.with(("overflow", selected)), Sense::click());
                    self.register_interaction(ui.ctx(), response.id);
                    response.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, ui.is_enabled(), &self.style.panels_label));
                    ui.painter().with_clip_rect(place).text(
                        place.center(),
                        egui::Align2::CENTER_CENTER,
                        "…",
                        self.style.font.clone(),
                        self.style.text,
                    );
                    egui::Popup::menu(&response).show(|ui| {
                        egui::ScrollArea::vertical().max_height(360.0).show(ui, |ui| {
                            for index in &rows.overflow {
                                if let Some(panel) = panels.get(*index)
                                    && self.menu_label(ui, panel).clicked()
                                {
                                    self.output.actions.push(Action::Activate { panel: panel.clone() });
                                    self.output.focused = Some(panel.clone());
                                    ui.close();
                                }
                            }
                        });
                    });
                }
            }
        }
        let (bar_row, bar_x, bar_w) = rows.bar;
        let named = self.group_handle(ui, "drag-bar", at(bar_row, bar_x, bar_w), &owner, movable, true);
        // Registered last, so the band wins over the tabs below it.
        let border = mirror(Rect::from_min_max(strip.min, pos2(strip.right() - header_width, (strip.top() + BORDER_BAND).min(strip.bottom()))));
        self.group_handle(ui, "drag-border", border, &owner, movable, !named);
        if self.style.wheel_selects_tabs {
            let tabs_area = mirror(Rect::from_min_max(strip.min, pos2(strip.right() - header_width, strip.bottom())));
            self.wheel_tabs(ui, tabs_area, extra, panels, active);
        }
        let tabs =
            panels.iter().map(|panel| (panel.clone(), shown.iter().find(|(p, _)| p == panel).map_or(Rect::NOTHING, |(_, rect)| *rect))).collect();
        self.targets.push(DropTarget {
            anchor: selected.clone(),
            rect,
            tab_strip: Some(strip),
            tabs,
            allow_splits: splits,
            accepts_tabs: policy.accepts_tabs,
            right_to_left: rtl,
        });
        if !minimized {
            self.contents(ui, selected, Rect::from_min_max(pos2(rect.left(), strip.bottom()), rect.max));
        }
        ui.painter().rect_stroke(rect, 0.0, self.style.border, StrokeKind::Inside);
    }
}

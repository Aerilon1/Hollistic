//! Window ▸ Curves: how the selected clip's animation changes over time, on its own
//! panel (the layer timeline's graph area is not needed).
//!
//! Two tabs, remembered for the session ([`CurvesState`]):
//! - **Graph**: the value graph or the speed graph (and a time-remapped clip's speed curve) of the
//!   selected properties and keys, or every animated property of the selected clips when none is
//!   selected. It is the layer timeline's graph (`graph.rs`, `graph_menu.rs`, `graph_tools.rs`)
//!   drawn by the [`GraphHost::Curves`] host, with its own time view, a ruler with the playhead
//!   above it, and the same keys, Bezier handles, menus, transform box and button bar. The
//!   wheel zooms time, Shift+wheel (or a sideways scroll) moves along it and Ctrl+wheel zooms the
//!   values; with no zoom the graph fits the clips shown.
//! - **Ease**: the bezier ease editor with its presets (`curve_editor.rs`, the former Curve
//!   Editor panel) for the selected pair of keys.
//!
//! Entry points: Window ▸ Curves, Shift+F3 in the Edit view, the Inspector's ease thumbnail (Ease
//! tab), Edit Speed Curve (`timeline.editSpeedCurve`, Graph tab on the speed curve), Ease Preset…
//! (Ease tab). The panel is `PanelKind::CurveEditor`, so saved layouts with the Curve Editor open
//! it.
//!
//! Automation: `curves.tab.graph`, `curves.tab.ease`, `curves.ruler`, `curves.graph[.…]` (the
//! graph's ids, as `timeline.graph.…` in the layer timeline) and the Ease tab's `curveEditor.…`.

use effectcraft_engine::project::{Comp, LayerId};
use effectcraft_engine::render::EvalCtx;
use egui::{Align2, Rect, Sense, Stroke, pos2, vec2};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::graph::{self, GraphHost, GraphView};
use super::timeline_core::{MAX_PPS, TMap, fit_pps};
use crate::EffectcraftApp;
use crate::dock::PanelKind;
use crate::i18n::tr;
use crate::state::CurvesView;
use crate::theme::Tokens;

/// The Curves panel's tabs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum CurvesTab {
    /// The value / speed graph.
    #[default]
    Graph,
    /// The bezier ease editor and its presets.
    Ease,
}

/// What the Curves panel remembers.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct CurvesState {
    pub tab: CurvesTab,
    /// The Graph tab's time view (`start`, `pps`: `None` fits the clips shown) and graph options
    /// (`graph_*`).
    pub view: CurvesView,
}

/// Height of the tab row.
const HEADER_H: f32 = 28.0;
/// Height of the time ruler over the graph.
const RULER_H: f32 = 20.0;
/// Room left and right of the clips when the graph fits them (points).
const FIT_MARGIN: f32 = 14.0;

/// Edit Speed Curve in the Edit view: the Graph tab on the speed curve the engine selected,
/// framed on its next frame.
pub(crate) fn open_speed_curve(app: &mut EffectcraftApp, ctx: &egui::Context) {
    let c = &mut app.ui.curves;
    c.tab = CurvesTab::Graph;
    c.view.graph_mode = "speed".into();
    c.view.graph_show_selected = true;
    graph::request_fit(ctx, GraphHost::Curves);
    app.show_panel(PanelKind::CurveEditor);
}

/// Show the panel on `tab` (Shift+F3, the ease thumbnail, Ease Preset…).
pub(crate) fn open_on(app: &mut EffectcraftApp, tab: CurvesTab) {
    app.ui.curves.tab = tab;
    app.show_panel(PanelKind::CurveEditor);
}

pub fn show(app: &mut EffectcraftApp, ui: &mut egui::Ui, rect: Rect) {
    let t = app.tokens;
    ui.painter().rect_filled(rect, 0.0, t.panel_bg);
    let header = Rect::from_min_size(rect.min, vec2(rect.width(), HEADER_H));
    let body = Rect::from_min_max(pos2(rect.min.x, header.max.y), rect.max);
    tabs(app, ui, header);
    match app.ui.curves.tab {
        CurvesTab::Graph => graph_tab(app, ui, body),
        CurvesTab::Ease => super::curve_editor::show(app, ui, body),
    }
}

/// The tab row: Graph and Ease on the left, what the graph shows on the right.
fn tabs(app: &mut EffectcraftApp, ui: &mut egui::Ui, header: Rect) {
    let t = app.tokens;
    let p = ui.painter_at(header);
    p.line_segment([header.left_bottom(), header.right_bottom()], Stroke::new(1.0, t.separator));
    let mut x = header.min.x + 8.0;
    for (tab, id, label, tip) in [
        (CurvesTab::Graph, "graph", "Graph", "How the values (or their speed) change over time"),
        (CurvesTab::Ease, "ease", "Ease", "The selected keys' ease as a bezier curve, with presets"),
    ] {
        let text = tr(label);
        let w = p.layout_no_wrap(text.to_string(), Tokens::ui(12.0), t.text).size().x + 20.0;
        let r = Rect::from_min_size(pos2(x, header.min.y + 3.0), vec2(w, HEADER_H - 6.0));
        let on = app.ui.curves.tab == tab;
        let resp = ui.put(r, egui::Button::new(text).selected(on)).on_hover_text(tr(tip));
        app.auto.add(&format!("curves.tab.{id}"), r, label);
        if resp.clicked() {
            app.ui.curves.tab = tab;
        }
        x = r.max.x + 4.0;
    }
    // What is shown, when there is room.
    let note = shown_note(app);
    if !note.is_empty() {
        let galley = p.layout_no_wrap(note, Tokens::ui(11.0), t.text_dim);
        if x + 12.0 + galley.size().x <= header.max.x - 8.0 {
            p.galley(pos2(header.max.x - 8.0 - galley.size().x, header.center().y - galley.size().y / 2.0), galley, t.text_dim);
        }
    }
}

/// The clip (or clips) the graph shows, for the tab row.
fn shown_note(app: &EffectcraftApp) -> String {
    let Some(comp) = app.session.active_comp() else { return String::new() };
    let layers = shown_layers(app, comp);
    match layers.as_slice() {
        [] => String::new(),
        [one] => comp.layer(*one).map(|l| l.name.clone()).unwrap_or_default(),
        many => crate::i18n::tr_args("{} clips", &[&many.len()]),
    }
}

/// The layers whose curves the Graph tab shows, in order.
fn shown_layers(app: &EffectcraftApp, comp: &Comp) -> Vec<LayerId> {
    let mut out: Vec<LayerId> = vec![];
    for (l, _) in graph::shown_props(app, comp, GraphHost::Curves) {
        if !out.contains(&l) {
            out.push(l);
        }
    }
    out
}

/// The comp time span the Graph tab fits: the clips it shows (else the selected clips, else the
/// whole comp).
fn fit_span(app: &EffectcraftApp, comp: &Comp) -> (f64, f64) {
    let mut layers = shown_layers(app, comp);
    if layers.is_empty() {
        layers = app.session.state.selected_layers.clone();
    }
    let dur = comp.duration.seconds().max(0.01);
    let (mut a, mut b) = (f64::INFINITY, f64::NEG_INFINITY);
    for l in layers.iter().filter_map(|id| comp.layer(*id)) {
        a = a.min(l.in_point.seconds());
        b = b.max(l.out_point.seconds());
    }
    if !a.is_finite() || !b.is_finite() || b - a < 1e-6 {
        return (0.0, dur);
    }
    (a.clamp(0.0, dur), b.clamp(0.0, dur).max(a.clamp(0.0, dur) + 0.1))
}

/// The Graph tab's time mapping over `plot_x` (left edge, width): its own zoom, or the clips shown.
fn time_map(app: &EffectcraftApp, comp: &Comp, (x0, w): (f32, f32)) -> TMap {
    let v = &app.ui.curves.view;
    if let Some(pps) = v.pps.filter(|p| p.is_finite() && *p > 0.0) {
        return TMap { x0, start: v.start, pps };
    }
    let (a, b) = fit_span(app, comp);
    let pps = (w - 2.0 * FIT_MARGIN).max(10.0) as f64 / (b - a).max(0.01);
    TMap { x0, start: a - FIT_MARGIN as f64 / pps, pps }
}

/// The wheel over the graph: zoom time about the pointer; Shift (or a sideways scroll) moves along
/// it. Ctrl+wheel is the graph's own (it zooms the values).
fn wheel(app: &mut EffectcraftApp, ui: &egui::Ui, comp: &Comp, area: Rect, tm: TMap) {
    let Some(pos) = ui.input(|i| i.pointer.hover_pos()).filter(|p| area.contains(*p)) else { return };
    let (d, mods) = ui.input(|i| (i.smooth_scroll_delta, i.modifiers));
    if mods.ctrl || mods.command || (d.x == 0.0 && d.y == 0.0) {
        return;
    }
    let pan = if mods.shift { d.x + d.y } else { d.x };
    let v = &mut app.ui.curves.view;
    if pan != 0.0 {
        v.pps = Some(tm.pps);
        v.start = tm.start - pan as f64 / tm.pps;
    } else if d.y != 0.0 {
        let min = fit_pps(area.width(), comp).min(tm.pps);
        let pps = (tm.pps * (d.y as f64 / 200.0).exp()).clamp(min, MAX_PPS.max(min));
        let at = tm.t(pos.x);
        v.pps = Some(pps);
        v.start = at - (pos.x - tm.x0) as f64 / pps;
    }
}

/// A seconds label for a ruler step: `2s`, `1.5s`, `0.25s`.
fn secs_label(v: f64, step: f64) -> String {
    let dec = if step >= 1.0 { 0 } else { ((-step.log10()).ceil() as usize).min(3) };
    format!("{v:.dec$}s")
}

/// A ruler step in seconds near `raw` (1, 2 or 5 × a power of ten).
fn ruler_step(raw: f64) -> f64 {
    let raw = raw.abs().max(1e-4);
    let mag = 10f64.powf(raw.log10().floor());
    let n = raw / mag;
    mag * if n < 1.5 {
        1.0
    } else if n < 3.5 {
        2.0
    } else if n < 7.5 {
        5.0
    } else {
        10.0
    }
}

/// The ruler: seconds ticks and the playhead; a click or drag moves the playhead.
fn ruler(app: &mut EffectcraftApp, ui: &mut egui::Ui, comp: &Comp, r: Rect, tm: TMap, actions: &mut Vec<(String, Value)>) {
    let t = app.tokens;
    let p = ui.painter_at(r);
    p.rect_filled(r, 0.0, t.panel_bg);
    p.line_segment([r.left_bottom(), r.right_bottom()], Stroke::new(1.0, t.separator));
    let step = ruler_step(80.0 / tm.pps);
    let (from, to) = (tm.t(r.min.x), tm.t(r.max.x));
    let mut s = (from / step).floor() * step;
    let mut n = 0;
    while s <= to && n < 400 {
        let x = tm.x(s);
        if s >= -1e-9 {
            p.line_segment([pos2(x, r.max.y - 6.0), pos2(x, r.max.y)], Stroke::new(1.0, t.text_faint));
            p.text(pos2(x + 3.0, r.center().y - 1.0), Align2::LEFT_CENTER, secs_label(s.max(0.0), step), Tokens::ui(10.0), t.text_faint);
        }
        s += step;
        n += 1;
    }
    let now = app.session.time().seconds();
    let resp = ui.interact(r, egui::Id::unique("curves-ruler"), Sense::click_and_drag());
    resp.widget_info(|| egui::WidgetInfo::slider(true, now, tr("Current time")));
    app.auto.add("curves.ruler", r, "Current time");
    if (resp.clicked() || resp.dragged())
        && let Some(pt) = resp.interact_pointer_pos()
    {
        let to = tm.t(pt.x).clamp(0.0, comp.duration.seconds().max(0.0));
        actions.push(("time.set".into(), json!({"time": to})));
    }
    let x = tm.x(now);
    if (r.min.x..=r.max.x).contains(&x) {
        p.add(egui::Shape::convex_polygon(vec![pos2(x - 5.0, r.min.y + 4.0), pos2(x + 5.0, r.min.y + 4.0), pos2(x, r.max.y)], t.accent, Stroke::NONE));
    }
}

/// The Graph tab: the ruler over the graph of the active comp's selection.
fn graph_tab(app: &mut EffectcraftApp, ui: &mut egui::Ui, body: Rect) {
    let t = app.tokens;
    let Some(cid) = app.session.active_comp_id() else {
        ui.painter().text(body.center(), Align2::CENTER_CENTER, tr("Open a sequence to see its curves"), Tokens::ui(12.0), t.text_faint);
        return;
    };
    let Some(comp) = app.session.project.comp_arc(cid) else { return };
    let ruler_r = Rect::from_min_size(body.min, vec2(body.width(), RULER_H));
    let area = Rect::from_min_max(pos2(body.min.x, ruler_r.max.y), body.max);
    if area.width() < 40.0 || area.height() < 60.0 {
        return;
    }
    let tm = time_map(app, &comp, (area.min.x, area.width()));
    let mut actions: Vec<(String, Value)> = vec![];
    ruler(app, ui, &comp, ruler_r, tm, &mut actions);
    let snap_project = app.session.project.clone();
    let snap_expr = app.session.expr.clone();
    let snap_footage = app.session.footage.clone();
    let ectx = EvalCtx {
        project: &snap_project,
        comp_id: cid,
        comp: &comp,
        time: app.session.time(),
        expr: snap_expr.as_deref(),
        footage: Some(snap_footage.as_ref()),
        property_overrides: &[],
        media_overrides: &[],
        reads: None,
    };
    let p = ui.painter_at(area);
    graph::show(app, ui, &p, GraphView { comp: &comp, ectx: &ectx, tm, host: GraphHost::Curves }, area, &mut actions);
    // The playhead over the plot (the graph's footer is 28 points).
    let x = tm.x(app.session.time().seconds());
    if (area.min.x..=area.max.x).contains(&x) {
        p.line_segment([pos2(x, area.min.y), pos2(x, area.max.y - 28.0)], Stroke::new(1.0, t.accent.gamma_multiply(0.8)));
    }
    wheel(app, ui, &comp, Rect::from_min_max(area.min, pos2(area.max.x, area.max.y - 28.0)), tm);
    let ctx = ui.ctx().clone();
    for (id, params) in actions {
        if id == "__endMerge" {
            app.session.history.merge_key = None;
            continue;
        }
        if let Err(e) = crate::menus::invoke(app, &ctx, &id, params) {
            app.ui.status = e;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ruler_steps_and_labels() {
        assert_eq!(ruler_step(0.8), 1.0);
        assert_eq!(ruler_step(0.3), 0.2);
        assert_eq!(ruler_step(4.0), 5.0);
        assert_eq!(secs_label(2.0, 1.0), "2s");
        assert_eq!(secs_label(1.5, 0.5), "1.5s");
        assert_eq!(secs_label(0.25, 0.05), "0.25s");
    }

    /// A saved UI state from before the panel had a state loads; the tab and options survive a save.
    #[test]
    fn the_state_survives_a_save() {
        let old: CurvesState = serde_json::from_value(json!({})).unwrap();
        assert_eq!(old.tab, CurvesTab::Graph);
        assert!(old.view.graph_show_selected && old.view.pps.is_none());
        let mut s = CurvesState { tab: CurvesTab::Ease, ..Default::default() };
        s.view.graph_mode = "speed".into();
        let back: CurvesState = serde_json::from_value(serde_json::to_value(&s).unwrap()).unwrap();
        assert_eq!((back.tab, back.view.graph_mode.as_str()), (CurvesTab::Ease, "speed"));
    }
}

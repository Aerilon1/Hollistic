//! The Graph Editor's right-click menus, double-click editing, display options and
//! the Time Remap speed graph's labels. The graph itself is `graph.rs` (upstream); it calls in
//! here at a few marked places so this file merges cleanly.
//!
//! - A key's right-click menu is the Timeline key menu's list (a copy: sharing one function
//!   would edit the Timeline, the hottest upstream file) plus Continuous Bezier and Ease Preset.
//! - The empty graph's menu holds the graph type, fits, Snap, Show Reference Graph, and the
//!   options this fork draws itself: Show Markers, Show Layer In/Out and Show Tooltips.
//! - `timeline.editSpeedCurve` lands here: it opens the Graph Editor's speed graph on the Time
//!   Remap property the engine selected.
//!
//! Every edit is an engine command; the menus only queue them.

use effectcraft_engine::keyframe::Value;
use effectcraft_engine::project::{Comp, ItemKind, Layer, LayerId, Property};
use effectcraft_engine::render::EvalCtx;
use egui::{Align2, Color32, Painter, Rect, Sense, Stroke, StrokeKind, pos2, vec2};
use serde::{Deserialize, Serialize};
use serde_json::{Value as Json, json};

use super::graph::GraphHost;
use super::timeline_core::TMap;
use crate::i18n::{tr, tr_args};
use crate::theme::Tokens;
use crate::{EffectcraftApp, widgets};

type Actions = Vec<(String, Json)>;

/// What the Graph Editor draws beyond upstream's options. They live with the Timeline's state.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GraphExtras {
    /// Show Markers: the composition's markers along the top of the graph.
    pub markers: bool,
    /// Show Layer In/Out: a line at the in and out point of every layer shown.
    pub layer_in_out: bool,
    /// Show Tooltips: the value (or speed) of the curve under the pointer.
    pub tooltips: bool,
    /// Show Post-Expression Graph: what a keyed property's expression
    /// makes of its keys, dashed, with the keys' own curve.
    pub post_expression: bool,
}

impl Default for GraphExtras {
    fn default() -> Self {
        GraphExtras { markers: false, layer_in_out: false, tooltips: true, post_expression: false }
    }
}

/// Whether `pr` is the Time Remap property of `l`.
pub(crate) fn is_remap(l: &Layer, pr: &Property) -> bool {
    l.props.get("timeRemap").is_some_and(|r| r.uid == pr.uid)
}

/// The frame rate of what a layer shows (footage or a precomp).
pub(crate) fn source_fps(app: &EffectcraftApp, l: &Layer) -> Option<f64> {
    match &app.session.project.item(l.source.item()?)?.kind {
        ItemKind::Footage(f) => Some(f.frame_rate.as_f64()),
        ItemKind::Comp(c) => Some(c.frame_rate.as_f64()),
        _ => None,
    }
}

// ---------------------------------------------------------------- key menu and double-click

/// The key a menu or double-click acts on.
pub(crate) struct KeyTarget<'a> {
    /// `{layer, prop, time}`, as `keys.select` takes a key.
    pub key: &'a Json,
    pub selected: bool,
    /// The key's layer is locked: its keys can't be selected or edited.
    pub locked: bool,
    pub value: &'a Value,
    pub roving: bool,
    pub spatial: bool,
    /// muted: key is muted (`keys.setMuted`).
    pub muted: bool,
    /// Every property the graph shows, as `{layer, prop}` (Select All Keyframes).
    pub visible: &'a [Json],
}

/// Whether Edit Value… can show this value (numbers and positions).
fn numeric(v: &Value) -> bool {
    matches!(v, Value::Scalar(_) | Value::Vec2(_) | Value::Vec3(_))
}

/// The key menu's rows: (automation id, label, command, params). "-" is a separator.
fn key_rows(k: &KeyTarget) -> Vec<(&'static str, &'static str, &'static str, Json)> {
    let none = json!({});
    let interp = |name: &str| json!({"interpolation": name});
    vec![
        ("editValue", "Edit Value…", "keys.set", k.key.clone()),
        ("-", "", "", none.clone()),
        ("copy", "Copy", "keys.copy", none.clone()),
        ("paste", "Paste", "keys.paste", none.clone()),
        ("-", "", "", none.clone()),
        ("selectEqual", "Select Equal Keyframes", "keys.selectEqual", none.clone()),
        ("selectPrevious", "Select Previous Keyframes", "keys.selectPrevious", none.clone()),
        ("selectFollowing", "Select Following Keyframes", "keys.selectFollowing", none.clone()),
        ("-", "", "", none.clone()),
        ("interpolation", "Keyframe Interpolation…", "keys.interpolation", none.clone()),
        ("velocity", "Keyframe Velocity…", "keys.velocity", none.clone()),
        ("toggleHold", "Toggle Hold Keyframe", "keys.toggleHold", none.clone()),
        ("mute", if k.muted { "Unmute Keyframes" } else { "Mute Keyframes" }, "keys.setMuted", json!({"muted": !k.muted})),
        ("rove", "Rove Across Time", "keys.interpolation", json!({"roving": !k.roving})),
        ("-", "", "", none.clone()),
        ("easyEase", "Easy Ease", "keys.easyEase", none.clone()),
        ("easyEaseIn", "Easy Ease In", "keys.easyEaseIn", none.clone()),
        ("easyEaseOut", "Easy Ease Out", "keys.easyEaseOut", none.clone()),
        ("easePreset", "Ease Preset…", "keys.easePreset", none.clone()),
        ("timeReverse", "Time-Reverse Keyframes", "keys.timeReverse", none.clone()),
        ("-", "", "", none.clone()),
        ("linear", "Linear", "keys.interpolation", interp("linear")),
        ("bezier", "Bezier", "keys.interpolation", interp("bezier")),
        ("continuousBezier", "Continuous Bezier", "keys.interpolation", interp("continuousBezier")),
        ("autoBezier", "Auto Bezier", "keys.interpolation", interp("autoBezier")),
        ("-", "", "", none.clone()),
        ("selectAll", "Select All Keyframes", "keys.selectAll", json!({"visible": k.visible})),
        ("delete", "Delete", "keys.delete", none),
    ]
}

/// Right-click on a key. An entry on a key outside the selection selects that key first (as the
/// Timeline's menu does), then runs on the selection. A locked layer's keys can't be selected,
/// so its menu is greyed out.
pub(crate) fn key_menu(app: &mut EffectcraftApp, resp: &egui::Response, k: &KeyTarget, actions: &mut Actions) {
    let rows = key_rows(k);
    let can_edit_value = numeric(k.value);
    widgets::context_menu(resp, |ui| {
        for (id, label, cmd, params) in rows {
            if id == "-" {
                ui.separator();
                continue;
            }
            if (id == "rove" && !k.spatial) || (id == "editValue" && !can_edit_value) {
                continue;
            }
            let r = ui.add_enabled(!k.locked, egui::Button::new(tr(label)));
            app.auto.add(&format!("graph.menu.key.{id}"), r.rect, label);
            if r.clicked() {
                if !k.selected && id != "selectAll" {
                    actions.push(("keys.select".into(), json!({"keys": [k.key]})));
                }
                actions.push((cmd.into(), params));
                ui.close();
            }
        }
        // Hollistic: the keyframe lane's curve presets (`keys.curve`).
        ui.separator();
        super::key_ui::curve_menus(ui, k.locked, k.selected, k.key, actions);
    });
}

/// Double-click a key: the value graph opens Edit Value, the speed graph opens Keyframe Velocity
/// (on that key). Nothing on a locked layer.
pub(crate) fn key_double_click(k: &KeyTarget, speed: bool, actions: &mut Actions) {
    if k.locked {
        return;
    }
    if speed {
        actions.push(("keys.select".into(), json!({"keys": [k.key]})));
        actions.push(("keys.velocity".into(), json!({})));
    } else if numeric(k.value) {
        actions.push(("keys.set".into(), k.key.clone()));
    }
}

/// A toolbar interpolation button (Hold, Linear, Auto Bezier, the Easy Ease family): with no key
/// of the curves shown selected it applies to every key shown, so the whole curve changes in one
/// undo step (selecting is not an undo step, and the keys stay selected as feedback).
pub(crate) fn whole_curve(any_selected: bool, visible: &[Json], cmd: &str, params: Json, actions: &mut Actions) {
    if !any_selected && !visible.is_empty() {
        actions.push(("keys.selectAll".into(), json!({"visible": visible})));
    }
    actions.push((cmd.into(), params));
}

// ---------------------------------------------------------------- empty graph menu

/// What the empty graph's menu needs to know about the graph.
pub(crate) struct EmptyMenu {
    /// A key of the shown curves is selected (Fit Selection needs one).
    pub any_selected: bool,
    /// The layer whose Time Remap curve is shown (Reset Time).
    pub remap_layer: Option<LayerId>,
    /// Whose options the toggles flip.
    pub host: GraphHost,
}

/// Something the menu asks the graph to do with its own state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Pick {
    FitAll,
    FitSelection,
}

/// Right-click on the empty graph. Toggles flip their state here; the fits are handed back.
pub(crate) fn empty_menu(app: &mut EffectcraftApp, resp: &egui::Response, m: &EmptyMenu, actions: &mut Actions) -> Option<Pick> {
    let mut pick = None;
    widgets::context_menu(resp, |ui| {
        let row = |ui: &mut egui::Ui, app: &mut EffectcraftApp, id: &str, label: &str, on: bool, enabled: bool| -> bool {
            let r = ui.add_enabled(enabled, egui::Button::new(tr(label)).selected(on));
            app.auto.add(&format!("graph.menu.{id}"), r.rect, label);
            let hit = r.clicked();
            if hit {
                ui.close();
            }
            hit
        };
        let host = m.host;
        let mode = host.tl_ref(app).graph_mode.clone();
        for (id, label, value) in
            [("type.auto", "Auto-Select Graph Type", "auto"), ("type.value", "Edit Value Graph", "value"), ("type.speed", "Edit Speed Graph", "speed")]
        {
            if row(ui, app, id, label, mode == value, true) {
                host.tl(app).graph_mode = value.into();
            }
        }
        ui.separator();
        if row(ui, app, "fit", "Fit All Graphs to View", false, true) {
            pick = Some(Pick::FitAll);
        }
        if row(ui, app, "fitSelection", "Fit Selection to View", false, m.any_selected) {
            pick = Some(Pick::FitSelection);
        }
        ui.separator();
        let tl = host.tl_ref(app);
        let (auto_zoom, show_sel, tbox, snap, reference, x) =
            (tl.graph_auto_zoom, tl.graph_show_selected, tl.graph_transform_box, tl.graph_snap, tl.graph_reference, tl.graph_extras);
        if row(ui, app, "autoZoom", "Auto-zoom Graph Height", auto_zoom, true) {
            host.tl(app).graph_auto_zoom = !auto_zoom;
        }
        if row(ui, app, "showSelected", "Show Selected Properties", show_sel, true) {
            host.tl(app).graph_show_selected = !show_sel;
        }
        if row(ui, app, "transformBox", "Show Transform Box", tbox, true) {
            host.tl(app).graph_transform_box = !tbox;
        }
        ui.separator();
        if row(ui, app, "snap", "Snap", snap, true) {
            host.tl(app).graph_snap = !snap;
        }
        if row(ui, app, "reference", "Show Reference Graph", reference, true) {
            host.tl(app).graph_reference = !reference;
        }
        if row(ui, app, "postExpression", "Show Post-Expression Graph", x.post_expression, true) {
            host.tl(app).graph_extras.post_expression = !x.post_expression;
        }
        if row(ui, app, "markers", "Show Markers", x.markers, true) {
            host.tl(app).graph_extras.markers = !x.markers;
        }
        if row(ui, app, "layerInOut", "Show Layer In/Out", x.layer_in_out, true) {
            host.tl(app).graph_extras.layer_in_out = !x.layer_in_out;
        }
        if row(ui, app, "tooltips", "Show Tooltips", x.tooltips, true) {
            host.tl(app).graph_extras.tooltips = !x.tooltips;
        }
        if let Some(layer) = m.remap_layer {
            ui.separator();
            if row(ui, app, "resetTime", "Reset Time", false, true) {
                actions.push(("layer.resetTime".into(), json!({"layers": [layer.0]})));
            }
        }
    });
    pick
}

// ---------------------------------------------------------------- drawing

/// Show Layer In/Out: a faint line at the in and out point of every layer the graph shows.
pub(crate) fn layer_in_out(app: &EffectcraftApp, p: &Painter, plot: Rect, layers: &[&Layer], (tm, host): (TMap, GraphHost)) {
    if !host.tl_ref(app).graph_extras.layer_in_out {
        return;
    }
    let t = app.tokens;
    for l in layers {
        for (secs, label) in [(l.in_point.seconds(), tr("In")), (l.out_point.seconds(), tr("Out"))] {
            let x = tm.x(secs);
            if x < plot.min.x - 1.0 || x > plot.max.x + 1.0 {
                continue;
            }
            p.line_segment([pos2(x, plot.min.y), pos2(x, plot.max.y)], Stroke::new(1.0, t.text_faint.gamma_multiply(0.8)));
            p.text(pos2(x + 3.0, plot.max.y - 3.0), Align2::LEFT_BOTTOM, label, Tokens::ui(10.0), t.text_faint);
        }
    }
}

/// The comp times (seconds) in `[from, to]` among `times`: the drawing ticks the
/// graph shows.
pub(crate) fn visible_ticks(times: &[effectcraft_engine::time::Tick], from: f64, to: f64) -> Vec<f64> {
    times.iter().map(|t| t.seconds()).filter(|s| *s >= from && *s <= to).collect()
}

/// Drawing ticks on the Time Remap speed graph: for each layer with a Time Remap
/// and a Flow Retime whose drawings are found, a short tick along the bottom at the comp time where
/// each kept drawing first shows. Registers `timeline.graph.drawingTicks` ("N drawings";
/// `curves.graph.drawingTicks` in Curves) and returns how many ticks are in view.
pub(crate) fn drawing_ticks(
    app: &mut EffectcraftApp,
    p: &Painter,
    plot: Rect,
    ectx: &EvalCtx,
    layers: &[&Layer],
    speed_pct: bool,
    (tm, host): (TMap, GraphHost),
) -> usize {
    if !speed_pct {
        return 0;
    }
    let t = app.tokens;
    let (from, to) = (tm.t(plot.min.x), tm.t(plot.max.x));
    let mut shown = 0;
    for l in layers.iter().filter(|l| l.props.get("timeRemap").is_some()) {
        let Some(g) = l.effects().and_then(|fx| fx.groups().find(|g| g.enabled && g.match_id == effectcraft_engine::effects::flow_retime::ID)) else {
            continue;
        };
        let times = effectcraft_engine::render::flow_drawings::drawing_times(ectx.project, ectx.comp_id, l, g);
        for s in visible_ticks(&times, from, to) {
            let x = tm.x(s);
            p.line_segment([pos2(x, plot.max.y - 9.0), pos2(x, plot.max.y)], Stroke::new(1.0, t.accent));
            shown += 1;
        }
    }
    if shown > 0 {
        let strip = Rect::from_min_max(pos2(plot.min.x, plot.max.y - 9.0), plot.max);
        app.auto.add(&format!("{}.drawingTicks", host.auto()), strip, &tr_args("{} drawings", &[&shown]));
    }
    shown
}

/// Show Markers: the composition's markers along the top of the graph. A click on one jumps the
/// playhead to it, as on the Timeline's ruler.
pub(crate) fn markers(app: &mut EffectcraftApp, ui: &egui::Ui, comp: &Comp, (tm, host): (TMap, GraphHost), plot: Rect) {
    if !host.tl_ref(app).graph_extras.markers || comp.markers.is_empty() {
        return;
    }
    let strip = Rect::from_min_size(plot.min, vec2(plot.width(), 14.0));
    ui.painter().with_clip_rect(plot).rect_filled(strip, 0.0, Color32::from_black_alpha(70));
    let resp = ui.interact(strip, host.id("graph-marker-strip"), Sense::click());
    app.auto.add(&format!("{}.markers", host.auto()), strip, "Markers");
    super::markers_ui::ruler_markers(app, ui, comp, |t| tm.x(t.seconds()), strip, &resp);
}

/// One curve for the hover tooltip.
pub(crate) struct TipCurve<'a> {
    pub name: &'a str,
    /// (comp seconds, graph value), by time.
    pub pts: &'a [(f64, f64)],
    /// The speed graph of a Time Remap property: values are percent of normal speed.
    pub remap_pct: bool,
    /// What a Time Remap layer's source plays at, in frames per second.
    pub source_fps: Option<f64>,
}

/// The curve's value at `t`, by interpolating between its two nearest points; `None` outside it.
pub(crate) fn value_at(pts: &[(f64, f64)], t: f64) -> Option<f64> {
    let (first, last) = (pts.first()?, pts.last()?);
    if t < first.0 || t > last.0 {
        return None;
    }
    let i = pts.partition_point(|p| p.0 < t);
    let (a, b) = (pts.get(i.saturating_sub(1))?, pts.get(i)?);
    if (b.0 - a.0).abs() < 1e-12 {
        return Some(b.1);
    }
    Some(a.1 + (b.1 - a.1) * (t - a.0) / (b.0 - a.0))
}

/// A number with at most `decimals` decimals and no trailing zeros (`23.976`, `10`).
fn trimmed(v: f64, decimals: usize) -> String {
    let s = format!("{v:.decimals$}");
    if s.contains('.') { s.trim_end_matches('0').trim_end_matches('.').to_string() } else { s }
}

/// The Time Remap speed graph's tooltip: `at 40 %: 9.6 source fps of 23.976`.
pub(crate) fn remap_tip(pct: f64, source_fps: Option<f64>) -> String {
    match source_fps {
        Some(fps) => tr_args("at {} %: {} source fps of {}", &[&trimmed(pct, 0), &trimmed(pct / 100.0 * fps, 1), &trimmed(fps, 3)]),
        None => tr_args("at {} %", &[&trimmed(pct, 0)]),
    }
}

/// Show Tooltips: the curve under the pointer (within a few pixels of it) says what it is.
pub(crate) fn hover_tip(
    app: &EffectcraftApp,
    ui: &egui::Ui,
    p: &Painter,
    plot: Rect,
    (tm, host): (TMap, GraphHost),
    ymap: &dyn Fn(f64) -> f32,
    curves: &[TipCurve],
) {
    if !host.tl_ref(app).graph_extras.tooltips {
        return;
    }
    let Some(pos) = ui.input(|i| i.pointer.hover_pos()).filter(|q| plot.contains(*q)) else { return };
    if ui.input(|i| i.pointer.any_down()) || egui::Popup::is_any_open(ui.ctx()) {
        return;
    }
    let ct = tm.t(pos.x);
    let mut best: Option<(f32, &TipCurve, f64)> = None;
    for c in curves {
        let Some(v) = value_at(c.pts, ct) else { continue };
        let d = (ymap(v) - pos.y).abs();
        if d <= 10.0 && best.as_ref().is_none_or(|b| d < b.0) {
            best = Some((d, c, v));
        }
    }
    let Some((_, c, v)) = best else { return };
    let text = if c.remap_pct { remap_tip(v, c.source_fps) } else { tr_args("{}: {} at {} s", &[&c.name, &trimmed(v, 3), &trimmed(ct, 3)]) };
    let t = app.tokens;
    let at = pos2(pos.x, ymap(v));
    p.circle_filled(at, 3.0, t.accent);
    let galley = p.layout_no_wrap(text, Tokens::ui(11.0), t.text);
    let size = galley.size() + vec2(10.0, 6.0);
    let mut origin = at + vec2(12.0, -size.y - 8.0);
    origin.x = origin.x.min(plot.max.x - size.x - 2.0).max(plot.min.x + 2.0);
    origin.y = origin.y.max(plot.min.y + 2.0);
    let r = Rect::from_min_size(origin, size);
    p.rect_filled(r, 3.0, t.panel_bg);
    p.rect_stroke(r, 3.0, Stroke::new(1.0, t.separator), StrokeKind::Inside);
    p.galley(r.min + vec2(5.0, 3.0), galley, t.text);
}

// ---------------------------------------------------------------- Edit Speed Curve

/// `timeline.editSpeedCurve`: the engine selected the layer's Time Remap property (turning Time
/// Remap on when it was off); the Curves panel's Graph tab shows its speed graph.
pub(crate) fn edit_speed_curve(app: &mut EffectcraftApp, ctx: &egui::Context, p: &Json) -> Result<Json, String> {
    let layer = p.get("layer").and_then(Json::as_u64).ok_or("no layer")?;
    super::curves::open_speed_curve(app, ctx);
    Ok(json!({"layer": layer, "prop": p.get("prop"), "panel": "curveEditor"}))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key() -> Json {
        json!({"layer": 3, "prop": 7, "time": 1.5})
    }

    fn target<'a>(key: &'a Json, value: &'a Value, locked: bool, visible: &'a [Json]) -> KeyTarget<'a> {
        KeyTarget { key, selected: false, locked, value, roving: false, spatial: false, muted: false, visible }
    }

    #[test]
    fn the_key_menu_has_the_timeline_list_and_the_two_extras() {
        let (k, v) = (key(), Value::Scalar(1.0));
        let ids: Vec<&str> = key_rows(&target(&k, &v, false, &[])).into_iter().map(|r| r.0).filter(|id| *id != "-").collect();
        for want in [
            "editValue",
            "copy",
            "paste",
            "selectEqual",
            "selectPrevious",
            "selectFollowing",
            "interpolation",
            "velocity",
            "toggleHold",
            "rove",
            "easyEase",
            "easyEaseIn",
            "easyEaseOut",
            "timeReverse",
            "linear",
            "bezier",
            "autoBezier",
            "selectAll",
            "delete",
            "continuousBezier",
            "easePreset",
        ] {
            assert!(ids.contains(&want), "the key menu lacks {want}: {ids:?}");
        }
        let rows = key_rows(&target(&k, &v, false, &[]));
        let cont = rows.iter().find(|r| r.0 == "continuousBezier").unwrap();
        assert_eq!((cont.2, cont.3.clone()), ("keys.interpolation", json!({"interpolation": "continuousBezier"})));
    }

    #[test]
    fn select_all_keyframes_covers_the_properties_shown() {
        let (k, v) = (key(), Value::Scalar(1.0));
        let visible = [json!({"layer": 3, "prop": 7}), json!({"layer": 3, "prop": 9})];
        let rows = key_rows(&target(&k, &v, false, &visible));
        let all = rows.iter().find(|r| r.0 == "selectAll").unwrap();
        assert_eq!(all.3, json!({"visible": visible}));
    }

    #[test]
    fn double_click_edits_the_value_or_the_velocity() {
        let k = key();
        let mut a: Actions = vec![];
        key_double_click(&target(&k, &Value::Scalar(4.0), false, &[]), false, &mut a);
        assert_eq!(a, vec![("keys.set".to_string(), k.clone())]);
        let mut a: Actions = vec![];
        key_double_click(&target(&k, &Value::Scalar(4.0), false, &[]), true, &mut a);
        assert_eq!(a, vec![("keys.select".to_string(), json!({"keys": [k.clone()]})), ("keys.velocity".to_string(), json!({}))]);
        // A value with no number form (a colour, say) has nothing to edit in the value graph; a locked layer nothing at all.
        let mut a: Actions = vec![];
        key_double_click(&target(&k, &Value::Color([1.0; 4]), false, &[]), false, &mut a);
        key_double_click(&target(&k, &Value::Scalar(4.0), true, &[]), false, &mut a);
        key_double_click(&target(&k, &Value::Scalar(4.0), true, &[]), true, &mut a);
        assert!(a.is_empty());
    }

    #[test]
    fn a_button_with_nothing_selected_selects_every_key_shown_first() {
        let visible = [json!({"layer": 3, "prop": 7})];
        let mut a: Actions = vec![];
        whole_curve(false, &visible, "keys.interpolation", json!({"interpolation": "linear"}), &mut a);
        assert_eq!(a.iter().map(|x| x.0.as_str()).collect::<Vec<_>>(), ["keys.selectAll", "keys.interpolation"]);
        assert_eq!(a[0].1, json!({"visible": visible}));
        let mut a: Actions = vec![];
        whole_curve(true, &visible, "keys.interpolation", json!({"interpolation": "linear"}), &mut a);
        assert_eq!(a.len(), 1, "a selection is used as it is");
        let mut a: Actions = vec![];
        whole_curve(false, &[], "keys.easyEase", json!({}), &mut a);
        assert_eq!(a.len(), 1, "no curve shown: nothing to select");
    }

    #[test]
    fn the_tooltip_reads_a_curve_between_its_points() {
        let pts = [(0.0, 0.0), (1.0, 10.0), (2.0, 10.0)];
        assert_eq!(value_at(&pts, 0.5), Some(5.0));
        assert_eq!(value_at(&pts, 1.0), Some(10.0));
        assert_eq!(value_at(&pts, 1.5), Some(10.0));
        assert_eq!(value_at(&pts, -0.1), None);
        assert_eq!(value_at(&pts, 2.1), None);
        assert_eq!(value_at(&[], 0.0), None);
    }

    /// The drawing ticks are the drawings' times inside the graph's span (ends included).
    #[test]
    fn drawing_ticks_are_the_drawings_in_view() {
        let times: Vec<effectcraft_engine::time::Tick> =
            [0.0, 0.1, 0.2, 0.3, 0.4].iter().map(|s| effectcraft_engine::time::Tick::from_seconds_f64(*s)).collect();
        assert_eq!(visible_ticks(&times, 0.05, 0.35).len(), 3);
        assert_eq!(visible_ticks(&times, 0.0, 0.4).len(), 5);
        assert!(visible_ticks(&times, 0.5, 1.0).is_empty());
        assert!(visible_ticks(&[], 0.0, 1.0).is_empty());
    }

    #[test]
    fn the_remap_tooltip_says_the_source_frames_per_second() {
        assert_eq!(remap_tip(40.0, Some(23.976)), "at 40 %: 9.6 source fps of 23.976");
        assert_eq!(remap_tip(-100.0, Some(24.0)), "at -100 %: -24 source fps of 24");
        assert_eq!(remap_tip(50.0, None), "at 50 %");
    }

    #[test]
    fn the_extras_default_to_tooltips_only_and_survive_a_save() {
        let x = GraphExtras::default();
        assert_eq!((x.markers, x.layer_in_out, x.tooltips), (false, false, true));
        let old: GraphExtras = serde_json::from_value(json!({})).unwrap();
        assert_eq!(old, x, "a saved workspace from before 0210 loads");
        let back: GraphExtras = serde_json::from_value(serde_json::to_value(GraphExtras { markers: true, ..x }).unwrap()).unwrap();
        assert!(back.markers && back.tooltips);
    }

    /// Double-clicking a value-graph key opens Edit Value with the key's value in it.
    #[test]
    fn edit_value_opens_with_the_keys_value() {
        let mut s = effectcraft_engine::Session::default();
        s.execute("comp.new", json!({"name": "G", "width": 64, "height": 36, "frameRate": 30, "duration": 4})).unwrap();
        let layer = s.execute("layer.newSolid", json!({"name": "Box", "color": "#e04020", "width": 20, "height": 20})).unwrap()["layer"].as_u64().unwrap();
        for (t, v) in [(0.0, 10.0), (1.0, 77.5)] {
            s.execute("prop.addKey", json!({"layer": layer, "path": "transform/rotation", "time": t, "value": v})).unwrap();
        }
        let uid = s.active_comp().unwrap().layer(LayerId(layer)).unwrap().props.prop("transform/rotation").unwrap().uid;
        let mut app = EffectcraftApp::new(s);
        let ctx = egui::Context::default();
        let k = json!({"layer": layer, "prop": uid, "time": 1.0});
        let mut a: Actions = vec![];
        key_double_click(&target(&k, &Value::Scalar(77.5), false, &[]), false, &mut a);
        let (cmd, params) = a.remove(0);
        crate::menus::invoke(&mut app, &ctx, &cmd, params).unwrap();
        assert_eq!(app.dialog, Some(crate::Dialog::Form));
        let form = &app.dialog_state.form;
        assert_eq!(form.command, "keys.set");
        assert!(matches!(form.fields.first().map(|f| &f.kind), Some(crate::panels::forms::FieldKind::Number { value, .. }) if (*value - 77.5).abs() < 1e-9));
    }
}

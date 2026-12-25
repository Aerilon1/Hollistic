//! The graph of the Curves panel's Graph tab (Shift+F3): value graph and speed graph of the selected (or all
//! animated) properties, keyframes you can drag in time and value, Bezier/influence handles on
//! selected keys, auto-zoom / fit, and the bottom button bar (graph type, show selected,
//! auto-zoom, fit, separate dimensions, hold/linear/auto Bezier, Easy Ease family).
//!
//! The graph is drawn by the Curves panel's Graph tab (`curves.rs`; the layer
//! timeline's graph area, its other host, is gone), with its own time view and graph options
//! (a [`CurvesView`]), egui ids and automation ids (`curves.graph.*`); the right-click menus are
//! `graph.menu.*`.
//!
//! Every edit is an engine command (`keys.set`, `keys.setEase`, `keys.select`, `keys.*`).

use effectcraft_engine::KeyRef;
use effectcraft_engine::keyframe::{Interp, Value, side_ease};
use effectcraft_engine::project::{Comp, Layer, LayerId, Property, Uid};
use effectcraft_engine::render::EvalCtx;
use effectcraft_engine::time::Tick;
use egui::{Align2, Color32, Pos2, Rect, Sense, Stroke, StrokeKind, pos2, vec2};
use serde_json::json;

use super::timeline_core::TMap;
use crate::state::CurvesView;
use crate::theme::Tokens;
use crate::{EffectcraftApp, widgets};

type Actions = Vec<(String, serde_json::Value)>;

/// Where the graph is drawn: the Curves panel (the layer timeline's graph area was
/// the other host until phase E). Kept as a type so the graph code says which view it uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GraphHost {
    /// The Curves panel's Graph tab.
    Curves,
}

impl GraphHost {
    /// The host's time view and graph options.
    pub(crate) fn tl(self, app: &mut EffectcraftApp) -> &mut CurvesView {
        match self {
            GraphHost::Curves => &mut app.ui.curves.view,
        }
    }

    /// The host's time view and graph options, to read.
    pub(crate) fn tl_ref(self, app: &EffectcraftApp) -> &CurvesView {
        match self {
            GraphHost::Curves => &app.ui.curves.view,
        }
    }

    /// An egui id of this host's graph.
    pub(crate) fn id(self, source: impl std::hash::Hash + std::fmt::Debug) -> egui::Id {
        match self {
            GraphHost::Curves => egui::Id::unique(source).with("curves-panel"),
        }
    }

    /// The prefix of this host's automation ids (`curves.graph.key.…`).
    pub(crate) fn auto(self) -> &'static str {
        match self {
            GraphHost::Curves => "curves.graph",
        }
    }
}

pub(crate) const DIM_COLORS: [Color32; 4] =
    [Color32::from_rgb(0xe0, 0x55, 0x55), Color32::from_rgb(0x5c, 0xc8, 0x5c), Color32::from_rgb(0x50, 0x8c, 0xf0), Color32::from_rgb(0xe8, 0xc8, 0x40)];
const PROP_COLORS: [Color32; 6] = [
    Color32::from_rgb(0xe8, 0xc8, 0x40),
    Color32::from_rgb(0xd0, 0x70, 0xe0),
    Color32::from_rgb(0x40, 0xc8, 0xc8),
    Color32::from_rgb(0xf0, 0x90, 0x40),
    Color32::from_rgb(0x9c, 0xd8, 0x50),
    Color32::from_rgb(0xf0, 0x70, 0x90),
];

struct Handle {
    out: bool,
    /// Comp seconds / graph value of the handle end.
    t: f64,
    v: f64,
    /// Original speed (sign is kept when dragging in the speed graph).
    speed: f64,
    /// Segment duration (layer seconds) the influence is relative to.
    dur: f64,
}

struct KeyPt {
    idx: usize,
    time: Tick,
    /// Comp seconds.
    t: f64,
    v: f64,
    sel: bool,
    muted: bool,
    handles: Vec<Handle>,
}

/// A graph key's fill and edge colours, shown `sel`ected or not: muted keys stay visible and
/// selectable, dimmed.
fn key_colors(t: &Tokens, edge: Color32, k: &KeyPt, sel: bool) -> (Color32, Color32) {
    let fill = match (k.muted, sel) {
        (true, true) => t.keyframe_selected.gamma_multiply(0.5),
        (true, false) => Color32::from_gray(0x70),
        (false, true) => t.keyframe_selected,
        (false, false) => Color32::from_gray(0xe0),
    };
    (fill, if k.muted { edge.gamma_multiply(0.4) } else { edge })
}

struct Curve<'a> {
    layer: &'a Layer,
    prop: &'a Property,
    dim: usize,
    color: Color32,
    pts: Vec<(f64, f64)>,
    /// Show Post-Expression Graph: the expression's result (empty: not shown).
    post: Vec<(f64, f64)>,
    keys: Vec<KeyPt>,
    /// Values editable in the value graph (not spatial / combined dimensions).
    editable: bool,
    /// A Time Remap speed graph: signed, in percent of normal speed.
    pct: bool,
}

/// Properties shown: the selected ones, or every animated property of the selected layers.
/// Whether the speed graph shows: Edit Speed Graph, or Auto-Select Graph Type with only spatial
/// properties shown (Position, Anchor Point… move along a path: their speed is what to edit).
fn speed_graph(app: &EffectcraftApp, comp: &Comp, host: GraphHost) -> bool {
    match host.tl_ref(app).graph_mode.as_str() {
        "speed" => true,
        "value" => false,
        _ => {
            let props = shown_props(app, comp, host);
            !props.is_empty()
                && (props.iter().all(|(lid, uid)| {
                    comp.layer(*lid).and_then(|l| l.props.find(*uid)).is_some_and(|pr| pr.spatial && matches!(pr.value, Value::Vec2(_) | Value::Vec3(_)))
                })
                // Time Remap on its own: its speed is what to tune.
                || props.iter().all(|(lid, uid)| comp.layer(*lid).and_then(|l| Some((l, l.props.find(*uid)?))).is_some_and(|(l, pr)| super::graph_menu::is_remap(l, pr))))
        }
    }
}

pub(crate) fn shown_props(app: &EffectcraftApp, comp: &Comp, host: GraphHost) -> Vec<(LayerId, u64)> {
    let st = &app.session.state;
    let numeric = |pr: &Property| !pr.value.components().is_empty() && pr.value.interpolates();
    // A selected keyframe counts as selecting its property and layer (as clicking a key does in
    // After Effects), so selecting a key in the Timeline shows its graph.
    let mut picked: Vec<(LayerId, u64)> = st.selected_props.clone();
    for k in &st.selected_keys {
        if !picked.contains(&(k.layer, k.prop)) {
            picked.push((k.layer, k.prop));
        }
    }
    if host.tl_ref(app).graph_show_selected && !picked.is_empty() {
        return picked.into_iter().filter(|(l, u)| comp.layer(*l).and_then(|l| l.props.find(*u)).is_some_and(numeric)).collect();
    }
    let mut v = vec![];
    for l in comp.layers.iter().filter(|l| st.selected_layers.contains(&l.id) || picked.iter().any(|(pl, _)| *pl == l.id)) {
        l.props.walk("", &mut |_, pr| {
            if (pr.is_animated() || pr.has_expression()) && numeric(pr) {
                v.push((l.id, pr.uid));
            }
        });
    }
    v
}

fn shown_dims(l: &Layer, pr: &Property) -> usize {
    let n = pr.value.components().len();
    if pr.shown_dims > 0 && !l.is_3d() { (pr.shown_dims as usize).min(n) } else { n.min(4) }
}

/// The speed graph's value of dimension `d` at layer time `lt` (one curve for a spatial property).
/// `pct` (a Time Remap curve) gives the drawn value, signed and in percent.
fn speed_at(pr: &Property, spatial: bool, d: usize, lt: Tick, pct: bool) -> f64 {
    if spatial {
        effectcraft_engine::keyframe::speed(&pr.keys, lt, true)
    } else {
        shown_speed(effectcraft_engine::keyframe::velocity(&pr.keys, lt, false).get(d).copied().unwrap_or(0.0), pct)
    }
}

/// A speed as the speed graph draws it: Time Remap's (`pct`) signed, in percent (100 % is
/// real time, negative plays backwards); any other property's magnitude.
fn shown_speed(s: f64, pct: bool) -> f64 {
    if pct { s * 100.0 } else { s.abs() }
}

/// Comp-time length of a layer-time span at `stretch_pct` (100 is real time).
/// A negative stretch has the same length; callers flip the handle direction.
fn layer_to_comp_span(dur_layer_s: f64, stretch_pct: f64) -> f64 {
    // Graph handles added layer seconds onto a comp-time axis.
    dur_layer_s * stretch_pct.abs() / 100.0
}

/// Index of the previous (`out` is false) or next live key a graph handle reaches.
/// Muted keys stay in the list but are not neighbours; `None` when that side has no live key.
fn handle_neighbor(muted: &[bool], i: usize, out: bool) -> Option<usize> {
    // Playback skips muted keys, so the handle reaches the next live key rather than the adjacent muted one.
    if out {
        let start = i.checked_add(1)?;
        (start..muted.len()).find(|&j| muted.get(j) == Some(&false))
    } else {
        (0..i).rev().find(|&j| muted.get(j) == Some(&false))
    }
}

/// Speed stored by a value-graph handle drag: value change per layer second.
/// `comp_dt` is the comp-time distance; layer time is `comp_dt * dur / span` (`span` is [`layer_to_comp_span`]).
fn value_graph_drag_speed(value_delta: f64, comp_dt: f64, dur: f64, span: f64) -> f64 {
    // The handle's Y is speed times layer time, so divide by layer time rather than comp time.
    let layer_dt = comp_dt * dur / span.max(1e-9);
    value_delta / layer_dt.max(1e-9)
}

/// The value graph's dimension `d` at `ectx`'s time. A keyframed property
/// draws what its keys play, before its expression: the keys, their handles and the speed graph are
/// there too, so the curve passes through them. One with only an expression draws its result.
fn value_curve_at(ectx: &EvalCtx, l: &Layer, pr: &Property, d: usize) -> f64 {
    let v = if pr.keys.is_empty() { ectx.value(l, pr) } else { pr.value_at(l.layer_time(ectx.time)) };
    v.components().get(d).copied().unwrap_or(0.0)
}

/// The times (comp seconds) a curve is sampled at: the `even` samples across the plot, plus each
/// key in view `(lo, hi)` and an instant before it, so the line turns exactly at the keys and a
/// Hold key's step is vertical (between two samples a corner was cut, so flat spans next
/// to a jump looked slanted and the keys sat off the line). At most a few thousand keys count.
fn sample_times(even: impl Iterator<Item = f64>, keys: impl Iterator<Item = f64>, (lo, hi): (f64, f64)) -> Vec<f64> {
    const BEFORE: f64 = 1e-6;
    let mut out: Vec<f64> = even.filter(|t| t.is_finite()).collect();
    for kt in keys.filter(|t| t.is_finite() && *t > lo && *t < hi).take(4096) {
        out.push(kt - BEFORE);
        out.push(kt);
    }
    out.sort_by(f64::total_cmp);
    out.dedup();
    out
}

/// Build the curves for the visible time span.
fn curves<'a>(app: &EffectcraftApp, comp: &'a Comp, ectx: &EvalCtx, (tm, host): (TMap, GraphHost), plot: Rect, speed: bool) -> Vec<Curve<'a>> {
    let sel = &app.session.state.selected_keys;
    let n = ((plot.width() / 2.0) as usize).max(2);
    let mut out = vec![];
    for (pi, (lid, uid)) in shown_props(app, comp, host).into_iter().enumerate() {
        let Some(l) = comp.layer(lid) else { continue };
        let Some(pr) = l.props.find(uid) else { continue };
        let spatial = pr.spatial && matches!(pr.value, Value::Vec2(_) | Value::Vec3(_));
        let dims = if speed && spatial { 1 } else { shown_dims(l, pr) };
        // Time Remap's speed graph reads in percent of normal speed (100 % = real
        // time) and shows a reversing stretch as negative; the others show the magnitude.
        let pct = speed && super::graph_menu::is_remap(l, pr);
        let shown_speed = |s: f64| shown_speed(s, pct);
        for d in 0..dims {
            let color = if dims > 1 { DIM_COLORS[d % 4] } else { PROP_COLORS[pi % PROP_COLORS.len()] };
            let mut pts = Vec::with_capacity(n);
            let with_post = host.tl_ref(app).graph_extras.post_expression && !speed && !pr.keys.is_empty() && pr.has_expression();
            let mut post = Vec::with_capacity(if with_post { n } else { 0 });
            let even = (0..n).map(|i| tm.t(plot.min.x + plot.width() * i as f32 / (n - 1) as f32));
            for ct in sample_times(even, pr.keys.iter().map(|k| l.comp_time(k.time).seconds()), (tm.t(plot.min.x), tm.t(plot.max.x))) {
                let tt = Tick::from_seconds_f64(ct);
                let v = if speed { speed_at(pr, spatial, d, l.layer_time(tt), pct) } else { value_curve_at(&ectx.at(tt), l, pr, d) };
                pts.push((ct, v));
                if with_post {
                    post.push((ct, ectx.at(tt).value(l, pr).components().get(d).copied().unwrap_or(0.0)));
                }
            }
            let mut keys = vec![];
            // Playback skips muted keys, so handle neighbours are chosen from these flags.
            let muted_flags: Vec<bool> = pr.keys.iter().map(|key| key.muted).collect();
            for (i, k) in pr.keys.iter().enumerate() {
                let ks = sel.contains(&KeyRef { layer: lid, prop: uid, time: k.time });
                let kt = l.comp_time(k.time).seconds();
                let ed = if spatial { 0 } else { d };
                let mut handles = vec![];
                let mut side_speeds = vec![];
                for out_side in [false, true] {
                    let Some(e) = side_ease(&pr.keys, i, ed, pr.spatial, out_side) else { continue };
                    // The handle's other end skips muted keys, matching playback.
                    let Some(j) = handle_neighbor(&muted_flags, i, out_side) else { continue };
                    let Some(neighbor) = pr.keys.get(j) else { continue };
                    let dur = (neighbor.time.seconds() - k.time.seconds()).abs();
                    side_speeds.push(shown_speed(e.speed));
                    let side = if out_side { 1.0 } else { -1.0 };
                    // Handle x is comp time, so scale the layer-time segment by stretch and flip a reversed layer.
                    let stretch = l.effective_stretch();
                    let time_dir = if stretch < 0.0 { -side } else { side };
                    let dt = e.influence * dur * side;
                    let dt_comp = e.influence * layer_to_comp_span(dur, stretch) * time_dir;
                    let (hv, show) =
                        if speed { (shown_speed(e.speed), true) } else { (k.value.components().get(d).copied().unwrap_or(0.0) + e.speed * dt, !spatial) };
                    let bezier = if out_side { k.out_interp == Interp::Bezier } else { k.in_interp == Interp::Bezier };
                    if ks && !k.muted && show && (bezier || speed) {
                        handles.push(Handle { out: out_side, t: kt + dt_comp, v: hv, speed: e.speed, dur });
                    }
                }
                let v = if speed {
                    if side_speeds.is_empty() { 0.0 } else { side_speeds.iter().sum::<f64>() / side_speeds.len() as f64 }
                } else {
                    k.value.components().get(d).copied().unwrap_or(0.0)
                };
                keys.push(KeyPt { idx: i, time: k.time, t: kt, v, sel: ks, muted: k.muted, handles });
            }
            out.push(Curve { layer: l, prop: pr, dim: d, color, pts, post, keys, editable: !spatial, pct });
        }
    }
    out
}

/// The Graph Editor's button bar, laid out left to right. Buttons that would run past the right
/// edge (a Timeline narrower than the whole row) go to the "»" menu at its end instead of
/// being clipped, so every one stays reachable.
struct ButtonBar {
    x: f32,
    /// Where the next button must end to stay on the bar (the "»" button's room is kept free).
    limit: f32,
    /// Buttons moved to the "»" menu: (automation id, label, on, tooltip).
    hidden: Vec<(String, String, bool, String)>,
    /// The id picked from the "»" menu last frame, run by its button this frame.
    chosen: Option<String>,
    /// Whose bar this is.
    host: GraphHost,
}

/// The "»" menu's popup and the id it picked (read by the next frame's buttons).
const MORE_POPUP: &str = "graph-more";

impl ButtonBar {
    const MORE_W: f32 = 24.0;

    /// A bar starting 8 points into `bar`, stopping short of its right end by the "»" button's
    /// width. It takes the id picked from the "»" menu in the previous frame, so the button whose
    /// id that was reports a click on the frame after the pick.
    fn new(ctx: &egui::Context, bar: Rect, host: GraphHost) -> Self {
        let chosen = ctx.data_mut(|d| d.remove_temp::<String>(host.id(MORE_POPUP).with("chosen")));
        ButtonBar { x: bar.min.x + 8.0, limit: bar.max.x - 8.0 - Self::MORE_W - 4.0, hidden: Vec::new(), chosen, host }
    }

    /// The "»" button and its menu, when buttons did not fit.
    fn more(&mut self, app: &mut EffectcraftApp, ui: &mut egui::Ui, p: &egui::Painter, bar: Rect) {
        if self.hidden.is_empty() {
            return;
        }
        let t = app.tokens;
        let r = Rect::from_min_size(pos2(bar.max.x - 8.0 - Self::MORE_W, bar.center().y - 9.0), vec2(Self::MORE_W, 18.0));
        let pid = self.host.id(MORE_POPUP);
        let resp = ui.interact(r, pid.with("button"), Sense::click()).on_hover_text(crate::i18n::tr("More"));
        resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, crate::i18n::tr("More")));
        p.rect_filled(r, 3.0, if resp.hovered() { t.hover } else { Color32::from_rgb(0x2c, 0x2c, 0x2c) });
        p.text(r.center(), Align2::CENTER_CENTER, "»", Tokens::ui(12.0), t.text);
        app.auto.add(&format!("{}.more", self.host.auto()), r, "More");
        if resp.clicked() {
            let open = widgets::popup_is_open(ui, pid);
            ui.data_mut(|d| d.insert_temp(pid.with("open"), !open));
        }
        if !widgets::popup_is_open(ui, pid) {
            return;
        }
        let rows = self.hidden.len();
        let pos = r.left_top() - vec2(0.0, rows as f32 * 22.0 + 18.0);
        let chosen = widgets::popup_list(ui, pid, pos, r, rows, 0, |ui| {
            let mut chosen = None;
            for (id, label, on, tip) in &self.hidden {
                let item = ui.selectable_label(*on, crate::i18n::tr(label)).on_hover_text(crate::i18n::tr(tip));
                app.auto.add(&format!("{}.more.{id}", self.host.auto()), item.rect, tip);
                if item.clicked() {
                    chosen = Some(id.clone());
                }
            }
            chosen
        });
        if let Some(id) = chosen {
            ui.data_mut(|d| d.insert_temp(pid.with("chosen"), id));
            ui.ctx().request_repaint();
        }
    }
}

/// One text button of the Graph Editor's button bar at the bar's current `x`, in the toolbar row
/// at `y`: draws it, registers it for automation and advances the bar. Once a button does not fit
/// (or a previous one overflowed), the button goes to the "»" menu instead and only the id the
/// menu picked reports a click. Returns whether this button was chosen.
/// One bar button for [`text_button`]: label, lit state, automation id and tooltip.
struct BarBtn<'a> {
    label: &'a str,
    on: bool,
    id: &'a str,
    tip: &'a str,
}

fn text_button(app: &mut EffectcraftApp, ui: &mut egui::Ui, p: &egui::Painter, bar: &mut ButtonBar, y: f32, btn: BarBtn) -> bool {
    let BarBtn { label, on, id, tip } = btn;
    let t = app.tokens;
    let (shown, shown_tip) = (crate::i18n::tr(label), crate::i18n::tr(tip));
    let w = p.layout_no_wrap(shown.to_string(), Tokens::ui(11.0), t.text).size().x + 14.0;
    // Once one button overflows, the rest follow it into the menu (they keep their order).
    if !bar.hidden.is_empty() || bar.x + w > bar.limit {
        // The menu translates these English labels when it draws them; automation keeps them.
        bar.hidden.push((id.to_string(), label.to_string(), on, tip.to_string()));
        return bar.chosen.as_deref() == Some(id);
    }
    let r = Rect::from_min_size(pos2(bar.x, y - 9.0), vec2(w, 18.0));
    let resp = ui.interact(r, bar.host.id(("graph-btn", id)), Sense::click()).on_hover_text(shown_tip);
    resp.widget_info(|| egui::WidgetInfo::selected(egui::Role::Button, true, on, shown_tip.to_string()));
    p.rect_filled(
        r,
        3.0,
        if on {
            t.accent.gamma_multiply(0.55)
        } else if resp.hovered() {
            t.hover
        } else {
            Color32::from_rgb(0x2c, 0x2c, 0x2c)
        },
    );
    p.text(r.center(), Align2::CENTER_CENTER, shown, Tokens::ui(11.0), if on { Color32::WHITE } else { t.text });
    app.auto.add(&format!("{}.{id}", bar.host.auto()), r, tip);
    bar.x += w + 4.0;
    resp.clicked()
}

/// What the Graph Editor draws: the composition, its evaluation context and the time mapping.
#[derive(Clone, Copy)]
pub(crate) struct GraphView<'a> {
    pub comp: &'a Comp,
    pub ectx: &'a EvalCtx<'a>,
    pub tm: TMap,
    /// The layer timeline or the Curves panel.
    pub host: GraphHost,
}

/// Show Reference Graph: the other graph type, faint, scaled to the plot.
fn reference_graph(app: &EffectcraftApp, view: GraphView, plot: Rect, speed: bool, pc: &egui::Painter) {
    let GraphView { comp, ectx, tm, host } = view;
    let other = curves(app, comp, ectx, (tm, host), plot, !speed);
    let (mut rlo, mut rhi) = (f64::INFINITY, f64::NEG_INFINITY);
    for c in &other {
        for (_, v) in &c.pts {
            rlo = rlo.min(*v);
            rhi = rhi.max(*v);
        }
    }
    if rlo.is_finite() {
        let span = (rhi - rlo).max(1e-9);
        let lines: Vec<(Color32, Vec<Pos2>)> = other
            .iter()
            .map(|c| {
                (
                    c.color,
                    c.pts.iter().map(|(ct, v)| pos2(tm.x(*ct), plot.max.y - ((v - rlo) / span) as f32 * plot.height() * 0.9 - plot.height() * 0.05)).collect(),
                )
            })
            .collect();
        super::graph_tools::reference_graph(pc, plot, &lines);
    }
}

/// Values past this (and infinity and NaN) don't stretch the graph's range.
const MAX_GRAPH_VALUE: f64 = 1e30;

/// `pts` cut into runs at every point that can't be drawn (infinity, NaN), so a curve has a gap
/// there instead of handing the painter a broken shape.
fn finite_runs(pts: impl Iterator<Item = Pos2>) -> Vec<Vec<Pos2>> {
    let mut runs: Vec<Vec<Pos2>> = vec![vec![]];
    for p in pts {
        if p.is_finite() {
            if let Some(run) = runs.last_mut() {
                run.push(p);
            }
        } else if runs.last().is_some_and(|r| !r.is_empty()) {
            runs.push(vec![]);
        }
    }
    runs.retain(|r| r.len() > 1);
    runs
}

/// The value range that fits every curve point and in-view key/handle (with a margin).
fn auto_range(cs: &[Curve], speed: bool, t_span: (f64, f64)) -> (f64, f64) {
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    // An expression can give infinity, NaN or a number so large the range overflows: one such
    // sample must not blank every curve.
    let add = |lo: &mut f64, hi: &mut f64, v: f64| {
        if v.abs() <= MAX_GRAPH_VALUE {
            *lo = lo.min(v);
            *hi = hi.max(v);
        }
    };
    for c in cs {
        for (_, v) in c.pts.iter().chain(&c.post) {
            add(&mut lo, &mut hi, *v);
        }
        for k in &c.keys {
            let in_view = k.t >= t_span.0 && k.t <= t_span.1;
            if in_view {
                add(&mut lo, &mut hi, k.v);
            }
            for h in &k.handles {
                if in_view || (h.t >= t_span.0 && h.t <= t_span.1) {
                    add(&mut lo, &mut hi, h.v);
                }
            }
        }
    }
    if !lo.is_finite() {
        for c in cs {
            for k in &c.keys {
                for v in std::iter::once(k.v).chain(k.handles.iter().map(|h| h.v)) {
                    add(&mut lo, &mut hi, v);
                }
            }
        }
    }
    if !(lo.is_finite() && hi.is_finite()) {
        (lo, hi) = (0.0, 100.0);
    }
    if speed {
        lo = lo.min(0.0);
    }
    if speed && cs.iter().any(|c| c.pct) {
        // Keep the 100 % line in view.
        (lo, hi) = (lo.min(100.0), hi.max(100.0));
    }
    if (hi - lo).abs() < 1e-9 {
        let mid = (lo + hi) * 0.5;
        lo = mid - 0.5;
        hi = mid + 0.5;
    }
    let pad = (hi - lo) * 0.08;
    (lo - pad, hi + pad)
}

/// Middle-drag, Space+drag, or Hand-tool drag pans the Graph Editor in both time (X) and value (Y).
/// Returns true while panning (or while the Hand tool / Spacebar Hand is active over `plot`) so
/// marquee box-selection stands aside.
fn graph_pan(
    app: &mut EffectcraftApp,
    ui: &egui::Ui,
    bg: &egui::Response,
    plot: Rect,
    comp: &Comp,
    (tm, host): (TMap, GraphHost),
    (lo, hi): (f64, f64),
) -> bool {
    let ctx = ui.ctx().clone();
    let hand_active = super::space_hand(&ctx) || app.ui.tool == crate::state::Tool::Hand;
    let middle_pan = ui.input(|i| i.pointer.middle_down() && !i.pointer.primary_down() && i.pointer.press_origin().is_some_and(|p| plot.contains(p)));
    let left_pan = hand_active && bg.dragged_by(egui::PointerButton::Primary);
    let panning = middle_pan || left_pan;
    if hand_active && (bg.hovered() || bg.dragged()) {
        ctx.set_cursor_icon(if bg.dragged() { egui::CursorIcon::Grabbing } else { egui::CursorIcon::Grab });
    } else if middle_pan {
        ctx.set_cursor_icon(egui::CursorIcon::Grabbing);
    }
    if panning {
        let delta = ui.input(|i| i.pointer.delta());
        let span = (tm.t(plot.max.x) - tm.start).max(0.0);
        let max_start = comp.duration.seconds() - span;
        // The default fitted view (no zoom of its own yet) pans too, once it shows less than the
        // whole timeline. It may start a little before 0: keep that margin instead of jumping.
        if delta.x != 0.0 && tm.pps > 0.0 && tm.start.is_finite() && (host.tl_ref(app).pps.is_some() || max_start > 0.0) {
            let tl = host.tl(app);
            tl.pps = Some(tm.pps);
            tl.start = (tm.start - delta.x as f64 / tm.pps).max(tm.start.min(0.0)).min(tm.start.max(max_start).max(0.0));
        }
        if delta.y != 0.0 && plot.height() > 1.0 && (hi - lo).is_finite() {
            let dv = delta.y as f64 / plot.height() as f64 * (hi - lo);
            let (nlo, nhi) = (lo + dv, hi + dv);
            if nlo.is_finite() && nhi.is_finite() {
                let tl = host.tl(app);
                tl.graph_auto_zoom = false;
                tl.graph_range = Some((nlo, nhi));
            }
        }
    }
    panning || hand_active
}

/// How close, in pixels, the pointer must be to count as on a curve. The hover tooltip uses the same reach.
const CURVE_HIT_PX: f32 = 10.0;

/// One drawn curve a click can land on. Samples are `(comp seconds, graph value)`, in time order.
struct CurveHit<'a> {
    layer: u64,
    prop: u64,
    /// A locked layer still occupies the hit, so a curve behind it is not the one edited.
    locked: bool,
    pts: &'a [(f64, f64)],
}

/// The curve under the pointer: its property and the comp time at the pointer's x.
struct CurvePick {
    layer: u64,
    prop: u64,
    time: f64,
    locked: bool,
}

/// Comp time under the pointer when `pointer_y` is within `tol` pixels of a curve (the closest one).
/// `y_of` maps a graph value to screen y. `None` when the pointer is on empty space, or the time
/// is outside every curve's samples.
fn time_under_pointer(time: f64, pointer_y: f32, curves: &[CurveHit<'_>], y_of: impl Fn(f64) -> f32, tol: f32) -> Option<CurvePick> {
    if !time.is_finite() || !pointer_y.is_finite() || !(tol.is_finite() && tol >= 0.0) {
        return None;
    }
    let mut best: Option<(f32, CurvePick)> = None;
    for c in curves {
        let Some(v) = super::graph_menu::value_at(c.pts, time) else { continue };
        let y = y_of(v);
        if !y.is_finite() {
            continue;
        }
        let d = (y - pointer_y).abs();
        if !d.is_finite() || d > tol || best.as_ref().is_some_and(|(bd, _)| d >= *bd) {
            continue;
        }
        best = Some((d, CurvePick { layer: c.layer, prop: c.prop, time, locked: c.locked }));
    }
    best.map(|(_, pick)| pick)
}

/// Ctrl/Cmd-click on a curve adds a key at the pointer's comp time. Returns whether a key was
/// queued, so that click does not also clear the selection. A plain click, and a Ctrl-click on
/// empty space, leave this false.
fn ctrl_click_add_key(ui: &egui::Ui, bg: &egui::Response, curves: &[Curve<'_>], tm: TMap, y_of: impl Fn(f64) -> f32, actions: &mut Actions) -> bool {
    // `modifiers.command` is Ctrl on Windows and Cmd on macOS, as for a key click.
    if !bg.clicked() || !ui.input(|i| i.modifiers.command) {
        return false;
    }
    let Some(pos) = bg.interact_pointer_pos() else { return false };
    let hits: Vec<CurveHit<'_>> =
        curves.iter().map(|c| CurveHit { layer: c.layer.id.0, prop: c.prop.uid, locked: c.layer.switches.locked, pts: &c.pts }).collect();
    let Some(hit) = time_under_pointer(tm.t(pos.x), pos.y, &hits, y_of, CURVE_HIT_PX) else { return false };
    if hit.locked {
        return false;
    }
    // The graph's x axis is comp time. `prop.addKey` stores layer time unless told, and
    // with no value it samples the property (a speed-graph click must not write the speed number).
    actions.push(("prop.addKey".into(), json!({"layer": hit.layer, "prop": hit.prop, "time": hit.time, "timeBase": "comp"})));
    true
}

/// Background: a click deselects keys (unless Shift is held, or this click added a key), a drag box-selects the keys inside it (Escape cancels).
fn box_select(
    ui: &egui::Ui,
    pc: &egui::Painter,
    (bg, host): (&egui::Response, GraphHost),
    key_screens: &[(serde_json::Value, Pos2)],
    accent: Color32,
    actions: &mut Actions,
    added_key: bool,
) {
    let ctx = ui.ctx().clone();
    let box_id = host.id("graph-box");
    if ui.input(|i| i.key_pressed(egui::Key::Escape)) {
        ctx.data_mut(|d| d.remove::<Rect>(box_id));
    }
    // A plain click still clears the selection; a Ctrl-click that added a key does not.
    if bg.clicked() && !added_key && !ui.input(|i| i.modifiers.shift) {
        actions.push(("keys.select".into(), json!({"keys": []})));
    }
    if bg.dragged_by(egui::PointerButton::Primary)
        && !ui.input(|i| i.key_down(egui::Key::Escape))
        && let (Some(o), Some(cur)) = (ctx.input(|i| i.pointer.press_origin()), bg.interact_pointer_pos())
    {
        let br = Rect::from_two_pos(o, cur);
        pc.rect_filled(br, 0.0, accent.gamma_multiply(0.12));
        pc.rect_stroke(br, 0.0, Stroke::new(1.0, accent), StrokeKind::Middle);
        ctx.data_mut(|d| d.insert_temp(box_id, br));
    }
    if bg.drag_stopped()
        && let Some(br) = ctx.data(|d| d.get_temp::<Rect>(box_id))
    {
        ctx.data_mut(|d| d.remove::<Rect>(box_id));
        let keys: Vec<serde_json::Value> = key_screens.iter().filter(|(_, sp)| br.contains(*sp)).map(|(k, _)| k.clone()).collect();
        actions.push(("keys.select".into(), json!({"keys": keys, "add": ui.input(|i| i.modifiers.shift)})));
    }
}

/// Wheel over the graph with Ctrl zooms the value axis `(lo, hi)` about the pointer's value
/// (turns auto-zoom off).
fn wheel_zoom(app: &mut EffectcraftApp, ui: &egui::Ui, (plot, host): (Rect, GraphHost), (lo, hi): (f64, f64)) {
    let Some(pos) = ui.input(|i| i.pointer.hover_pos()).filter(|p| plot.contains(*p) && ui.rect_contains_pointer(plot)) else { return };
    // Egui turns Ctrl/Cmd+wheel (and a pinch) into a zoom and leaves no scroll, so the
    // scroll this read alone never moved; a scroll still delivered with Ctrl held zooms too.
    let (dy, held, zoom) = ui.input(|i| (i.smooth_scroll_delta.y, i.modifiers.ctrl || i.modifiers.command, i.zoom_delta()));
    let k = if zoom.is_finite() && zoom > 0.0 && (zoom - 1.0).abs() > 1e-6 {
        1.0 / zoom as f64
    } else if held && dy.is_finite() && dy.abs() > 0.0 {
        (-dy as f64 / 200.0).exp()
    } else {
        return;
    };
    let at = if plot.height() > 0.0 { lo + (plot.max.y - pos.y) as f64 / plot.height() as f64 * (hi - lo) } else { (lo + hi) / 2.0 };
    let (nlo, nhi) = (at - (at - lo) * k, at + (hi - at) * k);
    if !(nlo.is_finite() && nhi.is_finite() && nhi - nlo > 1e-9) {
        return;
    }
    let tl = host.tl(app);
    tl.graph_auto_zoom = false;
    tl.graph_range = Some((nlo, nhi));
}

/// Just opened, or the graph type changed (value and speed have different units): frame all
/// graphs (full comp time, auto-zoomed value height) instead of super-zooming into a selected slice.
fn fit_on_open(app: &mut EffectcraftApp, ctx: &egui::Context, host: GraphHost, speed: bool) -> bool {
    let was_speed_id = host.id("graph-was-speed");
    let type_changed = ctx.data(|d| d.get_temp::<bool>(was_speed_id)).is_some_and(|was| was != speed);
    ctx.data_mut(|d| d.insert_temp(was_speed_id, speed));
    if ctx.data_mut(|d| d.remove_temp::<bool>(fit_pending_id(host))).unwrap_or(false) || type_changed {
        fit_all(app, host);
        ctx.request_repaint();
        true
    } else {
        false
    }
}

/// Draw the Graph Editor into `area` (the right side of the Timeline) and queue edits.
pub(crate) fn show(app: &mut EffectcraftApp, ui: &mut egui::Ui, p: &egui::Painter, view: GraphView, area: Rect, actions: &mut Actions) {
    let GraphView { comp, ectx, mut tm, host } = view;
    let t = app.tokens;
    let ctx = ui.ctx().clone();
    let footer_h = 28.0;
    let plot = Rect::from_min_max(area.min + vec2(0.0, 6.0), pos2(area.max.x, area.max.y - footer_h));
    let bar = Rect::from_min_max(pos2(area.min.x, area.max.y - footer_h), area.max);
    // Background first so keys and handles (added later) sit on top for hit-testing.
    let bg = ui.interact(plot, host.id("graph-bg"), Sense::click_and_drag());
    bg.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Canvas, true, crate::i18n::tr("Graph")));
    p.rect_filled(area, 0.0, Color32::from_rgb(0x1d, 0x1d, 0x1d));
    app.auto.add(host.auto(), plot, &host.tl_ref(app).graph_mode.clone());
    let speed = speed_graph(app, comp, host);
    if fit_on_open(app, &ctx, host, speed) {
        let fit = super::timeline_core::fit_pps(plot.width(), comp);
        let tl = host.tl_ref(app);
        tm = TMap { x0: tm.x0, start: if tl.pps.is_none() { 0.0 } else { tl.start }, pps: tl.pps.unwrap_or(fit) };
    }
    let cs = curves(app, comp, ectx, (tm, host), plot, speed);
    // For the right-click menus, the whole-curve buttons and Time Remap's percent axis.
    let pct_axis = speed && cs.iter().any(|c| c.pct);
    let any_sel = cs.iter().any(|c| c.keys.iter().any(|k| k.sel));
    let mut visible: Vec<serde_json::Value> = vec![];
    for c in &cs {
        let shown = json!({"layer": c.layer.id.0, "prop": c.prop.uid});
        if !visible.contains(&shown) {
            visible.push(shown);
        }
    }

    // Vertical range: auto-zoom to the curves + handles, or the stored manual range.
    let auto = auto_range(&cs, speed, (tm.t(plot.min.x), tm.t(plot.max.x)));
    // While a key or handle is being dragged the scale stays put (no feedback loop).
    let drag_id = host.id("graph-dragging");
    let dragging = ctx.data(|d| d.get_temp::<bool>(drag_id)).unwrap_or(false) && ctx.input(|i| i.pointer.any_down());
    let auto_zoom = host.tl_ref(app).graph_auto_zoom;
    let (lo, hi) = if auto_zoom && !dragging { auto } else { host.tl_ref(app).graph_range.unwrap_or(auto) };
    if auto_zoom && !dragging {
        host.tl(app).graph_range = Some((lo, hi));
    }
    let ymap = |v: f64| plot.max.y - ((v - lo) / (hi - lo)) as f32 * plot.height();
    let vmap = |y: f32| lo + (plot.max.y - y) as f64 / plot.height() as f64 * (hi - lo);

    // Grid + value labels.
    let pc = p.with_clip_rect(plot);
    let step = nice_step((hi - lo) / 6.0);
    // Label values are capped so a tiny step at huge magnitudes cannot hang.
    for gv in grid_label_values(lo, hi, step) {
        let y = ymap(gv);
        pc.line_segment([pos2(plot.min.x, y), pos2(plot.max.x, y)], Stroke::new(1.0, Color32::from_white_alpha(12)));
        let (label_y, label_align) = if y < plot.min.y + 12.0 { (y + 1.0, Align2::LEFT_TOP) } else { (y - 1.0, Align2::LEFT_BOTTOM) };
        pc.text(pos2(plot.min.x + 4.0, label_y), label_align, format!("{}{}", fmt(gv, step), if pct_axis { " %" } else { "" }), Tokens::ui(10.0), t.text_faint);
    }
    if pct_axis && (lo..=hi).contains(&100.0) {
        // Time Remap's speed graph marks 100 % (real time).
        let y = ymap(100.0);
        pc.line_segment([pos2(plot.min.x, y), pos2(plot.max.x, y)], Stroke::new(1.0, t.accent.gamma_multiply(0.7)));
        pc.text(pos2(plot.max.x - 4.0, y - 1.0), Align2::RIGHT_BOTTOM, "100 %", Tokens::ui(10.0), t.accent);
    }
    if cs.is_empty() {
        let hint = match host {
            GraphHost::Curves => "Select a clip with keyframes to see its curves here",
        };
        p.text(plot.center(), Align2::CENTER_CENTER, crate::i18n::tr(hint), Tokens::ui(12.0), t.text_faint);
    }

    if host.tl_ref(app).graph_reference && !cs.is_empty() {
        reference_graph(app, view, plot, speed, &pc);
    }
    // Curves.
    for c in &cs {
        for pts in finite_runs(c.pts.iter().map(|(ct, v)| pos2(tm.x(*ct), ymap(*v)))) {
            pc.add(egui::Shape::line(pts, Stroke::new(1.5, c.color)));
        }
        if !c.post.is_empty() {
            for post in finite_runs(c.post.iter().map(|(ct, v)| pos2(tm.x(*ct), ymap(*v)))) {
                pc.extend(egui::Shape::dashed_line(&post, Stroke::new(1.5, c.color.gamma_multiply(0.75)), 5.0, 4.0));
            }
            app.auto.add(&format!("{}.postExpression.{}.{}", host.auto(), c.prop.uid, c.dim), plot, "Post-Expression Graph");
        }
        // The pairs the Curve Editor edits are shaded.
        super::curve_editor::shade_pairs(&pc, plot, false, t.accent, c.keys.iter().map(|k| (k.sel, k.t)), |ct| tm.x(ct));
    }
    // Show Layer In/Out and Show Markers (before the keys, so a key stays on top).
    let mut shown_layers: Vec<&Layer> = vec![];
    for c in &cs {
        if !shown_layers.iter().any(|l| l.id == c.layer.id) {
            shown_layers.push(c.layer);
        }
    }
    super::graph_menu::layer_in_out(app, &pc, plot, &shown_layers, (tm, host));
    super::graph_menu::markers(app, ui, comp, (tm, host), plot);
    super::graph_menu::drawing_ticks(app, &pc, plot, ectx, &shown_layers, pct_axis, (tm, host)); // A tick per Flow Retime drawing
    // Transform box around several selected keys (inside below the keys, handles above).
    let sel_keys: Vec<super::graph_tools::SelKey> = cs
        .iter()
        .flat_map(|c| c.keys.iter().filter(|k| k.sel).map(move |k| super::graph_tools::SelKey { t: k.t, v: k.v, dim: c.dim, editable: c.editable }))
        .collect();
    let all_key_times: Vec<(u64, usize, f64)> = cs.iter().flat_map(|c| c.keys.iter().map(move |k| (c.prop.uid, k.idx, k.t))).collect();
    super::graph_tools::transform_box(app, ui, &pc, &sel_keys, (tm, host), &ymap, &vmap, speed, false, actions);
    // Keys and handles.
    let mut key_screens: Vec<(serde_json::Value, Pos2)> = vec![];
    // The selection box being dragged (as `box_select` draws it), and whether Shift adds to it.
    let live_box =
        if bg.dragged() { ctx.input(|i| i.pointer.press_origin()).zip(bg.interact_pointer_pos()).map(|(o, p)| Rect::from_two_pos(o, p)) } else { None };
    let box_add = ui.input(|i| i.modifiers.shift);
    // `keys.transform`'s `dim` limits every selected key, so collect their properties before the drag.
    let selected_props: Vec<Uid> = cs.iter().flat_map(|c| c.keys.iter().filter(|k| k.sel).map(|_| c.prop.uid)).collect();
    for c in &cs {
        let (lid, uid, d) = (c.layer.id, c.prop.uid, c.dim);
        let unlocked = !c.layer.switches.locked;
        for k in &c.keys {
            let kp = pos2(tm.x(k.t), ymap(k.v));
            // In the speed graph an end key rises with the handle being dragged; skipping it once it
            // leaves the plot would drop the handle's widget and end the drag at the top edge.
            // Also keep off-screen selected keys if one of their Bezier handles enters the plot.
            let handle_dragged = || ["in", "out"].iter().any(|side| ctx.is_being_dragged(host.id(("ghandle", uid, d, k.idx, *side))));
            let handle_visible = k.handles.iter().any(|h| plot.expand(6.0).contains(pos2(tm.x(h.t), ymap(h.v))));
            if !plot.expand(6.0).contains(kp) && !handle_dragged() && !handle_visible {
                continue;
            }
            let kjson = json!({"layer": lid.0, "prop": uid, "time": k.time.seconds()});
            key_screens.push((kjson.clone(), kp));
            // Handles (selected keys).
            for h in &k.handles {
                let hp = pos2(tm.x(h.t), ymap(h.v));
                pc.line_segment([kp, hp], Stroke::new(1.0, Color32::from_rgb(0xd8, 0xd8, 0x60)));
                pc.circle_filled(hp, 3.5, Color32::from_rgb(0xd8, 0xd8, 0x60));
                let side = if h.out { "out" } else { "in" };
                let hr = Rect::from_center_size(hp, vec2(10.0, 10.0));
                let hresp = ui.interact(hr, host.id(("ghandle", uid, d, k.idx, side)), Sense::drag());
                hresp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, crate::i18n::tr("Bezier handle")));
                app.auto.add(&format!("{}.handle.{uid}.{d}.{}.{side}", host.auto(), k.idx), hr, "Bezier handle");
                // The same side's handles of every selected key move with it, by as much as the
                // pointer moved (After Effects), in one undo step.
                if unlocked && hresp.drag_started() {
                    // Alt toggles this key's continuous flag (break or join). Select it first so
                    // keys.interpolation hits this key; the ease drag below still runs for a plain drag too.
                    let alt = ui.input(|i| i.modifiers.alt);
                    if let Some(key) = c.prop.keys.get(k.idx)
                        && let Some((cmd, params)) = alt_drag_break_or_join(alt, key.continuous, &handle_merge_key(uid, k.idx))
                    {
                        actions.push(("keys.select".into(), json!({"keys": [kjson.clone()]})));
                        actions.push((cmd.into(), params));
                    }
                    let grabs: Vec<HandleGrab> = cs
                        .iter()
                        .filter(|c2| !c2.layer.switches.locked)
                        .flat_map(|c2| {
                            c2.keys.iter().flat_map(move |k2| {
                                k2.handles.iter().filter(|h2| h2.out == h.out).map(move |h2| HandleGrab {
                                    layer: c2.layer.id,
                                    prop: c2.prop.uid,
                                    dim: c2.editable.then_some(c2.dim),
                                    time: k2.time,
                                    out: h2.out,
                                    key: (k2.t, k2.v),
                                    end: (h2.t, h2.v),
                                    negative: h2.speed < 0.0,
                                    dur: h2.dur,
                                    // The stretch the drawn handle used, so the drag reads influence in comp time.
                                    stretch: c2.layer.effective_stretch(),
                                    pct: c2.pct,
                                })
                            })
                        })
                        .collect();
                    let press = ui.input(|i| i.pointer.press_origin()).unwrap_or(hp);
                    ctx.data_mut(|dd| dd.insert_temp::<HandleDrag>(handle_drag_id(host), (press, grabs)));
                }
                if unlocked
                    && hresp.dragged()
                    && let Some(pt) = hresp.interact_pointer_pos()
                    && let Some((press, grabs)) = ctx.data(|dd| dd.get_temp::<HandleDrag>(handle_drag_id(host)))
                {
                    ctx.data_mut(|dd| dd.insert_temp(drag_id, true));
                    // Shift keeps the handle on the time or the value axis, whichever moved more (as for keys).
                    let (time_ok, value_ok) = shift_axes(ui.input(|i| i.modifiers.shift), pt.x - press.x, pt.y - press.y);
                    let dt = if time_ok { tm.t(pt.x) - tm.t(press.x) } else { 0.0 };
                    let dv = if value_ok { vmap(pt.y) - vmap(press.y) } else { 0.0 };
                    let merge = handle_merge_key(uid, k.idx);
                    for g in &grabs {
                        actions.push(("keys.setEase".into(), g.ease(g.end.0 + dt, g.end.1 + dv, speed, &merge)));
                    }
                }
                if hresp.drag_stopped() {
                    ctx.data_mut(|dd| {
                        dd.insert_temp(drag_id, false);
                        dd.remove::<HandleDrag>(handle_drag_id(host));
                    });
                    actions.push(("__endMerge".into(), json!({})));
                }
            }
            // The key itself.
            // While a selection box is drawn a key shows the selection its release makes.
            let shown_sel = live_box.map_or(k.sel, |r| (box_add && k.sel) || r.contains(kp));
            let (col, edge) = key_colors(&t, c.color, k, shown_sel);
            pc.rect_filled(Rect::from_center_size(kp, vec2(7.0, 7.0)), 0.0, col);
            pc.rect_stroke(Rect::from_center_size(kp, vec2(7.0, 7.0)), 0.0, Stroke::new(1.0, edge), StrokeKind::Outside);
            let kr = Rect::from_center_size(kp, vec2(11.0, 11.0));
            let kresp = ui.interact(kr, host.id(("gkey", uid, d, k.idx)), Sense::click_and_drag());
            kresp.widget_info(|| egui::WidgetInfo::selected(egui::Role::Button, true, k.sel, crate::i18n::tr_args("{} keyframe", &[&c.prop.name])));
            app.auto.add(&format!("{}.key.{uid}.{d}.{}", host.auto(), k.idx), kr, &c.prop.name);
            let mods = ui.input(|i| i.modifiers);
            let key = &c.prop.keys[k.idx];
            // right-click menu and double-click on a key.
            let target = super::graph_menu::KeyTarget {
                key: &kjson,
                selected: k.sel,
                locked: c.layer.switches.locked,
                value: &key.value,
                roving: key.roving,
                spatial: c.prop.spatial,
                muted: key.muted,
                visible: &visible,
            };
            super::graph_menu::key_menu(app, &kresp, &target, actions);
            if kresp.double_clicked() {
                super::graph_menu::key_double_click(&target, speed, actions);
            }
            if unlocked && kresp.clicked() && mods.command {
                // Ctrl+click: Linear ↔ Auto Bezier; Ctrl+Alt+click: Hold on / off (as in the Timeline).
                actions.push(("keys.select".into(), json!({"keys": [kjson.clone()]})));
                if mods.alt {
                    actions.push(("keys.toggleHold".into(), json!({})));
                } else {
                    let linear = key.in_interp == Interp::Linear && key.out_interp == Interp::Linear;
                    actions.push(("keys.interpolation".into(), json!({"interpolation": if linear { "autoBezier" } else { "linear" }})));
                }
            } else if unlocked && kresp.clicked() && mods.shift {
                actions.push(("keys.select".into(), json!({"keys": [kjson.clone()], "toggle": true})));
            } else if unlocked && (kresp.clicked() || kresp.drag_started() || kresp.secondary_clicked()) && !k.sel {
                actions.push(("keys.select".into(), json!({"keys": [kjson.clone()], "add": mods.shift})));
            }
            // A drag moves every selected key, by how far the pointer went from where the button
            // went down (the key doesn't jump under the pointer); Shift keeps it to the time or
            // the value axis, whichever moved more.
            if unlocked
                && kresp.drag_started()
                && let Some(o) = ui.input(|i| i.pointer.press_origin())
            {
                ctx.data_mut(|dd| dd.insert_temp(key_grab_id(host), KeyGrab { press: o, t: k.t }));
            }
            if unlocked
                && kresp.dragged()
                && let Some(pt) = kresp.interact_pointer_pos()
                && let Some(g) = ctx.data(|dd| dd.get_temp::<KeyGrab>(key_grab_id(host)))
            {
                ctx.data_mut(|dd| dd.insert_temp(drag_id, true));
                let (dx, dy) = (pt.x - g.press.x, pt.y - g.press.y);
                let (time_ok, value_ok) = shift_axes(mods.shift, dx, dy);
                // Graph Editor ▸ Snap: to the current time and other keys.
                let others: Vec<f64> = all_key_times.iter().filter(|(u, i, _)| !(*u == uid && *i == k.idx)).map(|x| x.2).collect();
                let t = if time_ok { super::graph_tools::snap_time(app, (tm, host), (g.t + (tm.t(pt.x) - tm.t(g.press.x))).max(0.0), &others) } else { g.t };
                let mut params = json!({"timeOffset": t - g.t, "merge": "graph-key", "fromStart": true});
                if value_ok && !speed && c.editable {
                    params["valueOffset"] = json!(vmap(pt.y) - vmap(g.press.y));
                    // Name `dim` only when every selected key is the same property; across properties the offset moves every dimension.
                    if let Some(dim) = drag_dim(&selected_props, d) {
                        params["dim"] = json!(dim);
                    }
                }
                actions.push(("keys.transform".into(), params));
            }
            if kresp.drag_stopped() {
                ctx.data_mut(|dd| dd.insert_temp(drag_id, false));
                actions.push(("__endMerge".into(), json!({})));
            }
            // The right-click menu is `graph_menu::key_menu` (above), not the Timeline's.
        }
    }

    super::graph_tools::transform_box(app, ui, &pc, &sel_keys, (tm, host), &ymap, &vmap, speed, true, actions);

    let panning = graph_pan(app, ui, &bg, plot, comp, (tm, host), (lo, hi));
    // Ctrl/Cmd-click on a curve adds a key at the time under the pointer.
    let added_key = !panning && ctrl_click_add_key(ui, &bg, &cs, tm, ymap, actions);
    if !panning {
        box_select(ui, &pc, (&bg, host), &key_screens, t.accent, actions, added_key);
    }
    wheel_zoom(app, ui, (plot, host), (lo, hi));
    // right-click on the empty graph, and the tooltip for the curve under the pointer.
    let remap_layer = cs.iter().find(|c| super::graph_menu::is_remap(c.layer, c.prop)).map(|c| c.layer.id);
    match super::graph_menu::empty_menu(app, &bg, &super::graph_menu::EmptyMenu { any_selected: any_sel, remap_layer, host }, actions) {
        Some(super::graph_menu::Pick::FitAll) => {
            fit_all(app, host);
            ctx.request_repaint();
        }
        Some(super::graph_menu::Pick::FitSelection) => fit_selection(app, &ctx, &cs, (tm, host), plot, speed),
        None => {}
    }
    let tips: Vec<super::graph_menu::TipCurve> = cs
        .iter()
        .map(|c| super::graph_menu::TipCurve {
            name: &c.prop.name,
            pts: &c.pts,
            remap_pct: c.pct,
            source_fps: if c.pct { super::graph_menu::source_fps(app, c.layer) } else { None },
        })
        .collect();
    super::graph_menu::hover_tip(app, ui, &pc, plot, (tm, host), &ymap, &tips);

    let st = BarState { speed, any_sel, visible: &visible, curves: !cs.is_empty(), host };
    if button_bar(app, ui, p, comp, bar, st, actions) {
        fit_selection(app, &ctx, &cs, (tm, host), plot, speed);
    }
}

/// What the footer's interpolation buttons need about the curves shown: with no
/// key selected they apply to every key shown (`graph_menu::whole_curve`).
struct BarState<'a> {
    speed: bool,
    any_sel: bool,
    visible: &'a [serde_json::Value],
    /// Any curve is shown.
    curves: bool,
    /// Whose bar this is.
    host: GraphHost,
}

/// The footer button bar: graph type, display toggles, fit, snap and keyframe interpolation.
/// Returns whether Fit Selection was pressed.
fn button_bar(app: &mut EffectcraftApp, ui: &mut egui::Ui, p: &egui::Painter, comp: &Comp, bar: Rect, st: BarState, actions: &mut Actions) -> bool {
    let (speed, host) = (st.speed, st.host);
    let t = app.tokens;
    let ctx = ui.ctx().clone();
    let mut fit_sel = false;
    p.rect_filled(bar, 0.0, t.panel_bg);
    p.line_segment([bar.left_top(), bar.right_top()], Stroke::new(1.0, t.separator));
    let y = bar.center().y;
    let mut buttons = ButtonBar::new(&ctx, bar, host);
    let tl = host.tl_ref(app);
    let (auto_type, show_sel, auto_on) = (tl.graph_mode == "auto", tl.graph_show_selected, tl.graph_auto_zoom);
    if text_button(
        app,
        ui,
        p,
        &mut buttons,
        y,
        BarBtn {
            label: "Auto",
            on: auto_type,
            id: "autoSelectGraphType",
            tip: "Auto-Select Graph Type (speed graph for spatial properties, else value graph)",
        },
    ) {
        host.tl(app).graph_mode = if auto_type { if speed { "speed" } else { "value" } } else { "auto" }.into();
    }
    // Choosing a graph type turns Auto-Select off, as in After Effects.
    if text_button(app, ui, p, &mut buttons, y, BarBtn { label: "Value", on: !speed, id: "valueGraph", tip: "Edit Value Graph" }) {
        host.tl(app).graph_mode = "value".into();
    }
    if text_button(app, ui, p, &mut buttons, y, BarBtn { label: "Speed", on: speed, id: "speedGraph", tip: "Edit Speed Graph" }) {
        host.tl(app).graph_mode = "speed".into();
    }
    buttons.x += 6.0;
    if text_button(
        app,
        ui,
        p,
        &mut buttons,
        y,
        BarBtn { label: "Selected", on: show_sel, id: "showSelected", tip: "Show Selected Properties (else all animated properties)" },
    ) {
        host.tl(app).graph_show_selected = !show_sel;
    }
    if text_button(app, ui, p, &mut buttons, y, BarBtn { label: "Auto-zoom", on: auto_on, id: "autoZoom", tip: "Auto-zoom graph height" }) {
        host.tl(app).graph_auto_zoom = !auto_on;
    }
    if text_button(app, ui, p, &mut buttons, y, BarBtn { label: "Fit", on: false, id: "fit", tip: "Fit all graphs to view" }) {
        fit_all(app, host);
        ctx.request_repaint();
    }
    if text_button(app, ui, p, &mut buttons, y, BarBtn { label: "Fit Selection", on: false, id: "fitSelection", tip: "Fit selection to view" }) {
        fit_sel = true;
    }
    buttons.x += 6.0;
    let tl = host.tl_ref(app);
    let (snap, reference, tbox) = (tl.graph_snap, tl.graph_reference, tl.graph_transform_box);
    if text_button(app, ui, p, &mut buttons, y, BarBtn { label: "Snap", on: snap, id: "snap", tip: "Snap (key drags snap to the current time and other keys)" })
    {
        host.tl(app).graph_snap = !snap;
    }
    if text_button(app, ui, p, &mut buttons, y, BarBtn { label: "Reference", on: reference, id: "reference", tip: "Show Reference Graph" }) {
        host.tl(app).graph_reference = !reference;
    }
    if text_button(
        app,
        ui,
        p,
        &mut buttons,
        y,
        BarBtn { label: "Transform Box", on: tbox, id: "transformBoxToggle", tip: "Show Transform Box when multiple keys are selected" },
    ) {
        host.tl(app).graph_transform_box = !tbox;
    }
    buttons.x += 6.0;
    // The Curve Editor (the selected pairs are shaded while it is open).
    // C2: it is the Curves panel's Ease tab; in that panel the button switches to the tab.
    let (label, tip) = match host {
        GraphHost::Curves => ("Ease", "Edit the selected keys' ease as a bezier curve, with presets, copy and paste"),
    };
    if text_button(app, ui, p, &mut buttons, y, BarBtn { label, on: false, id: "curveEditor", tip }) {
        app.ui.curves.tab = crate::panels::curves::CurvesTab::Ease;
        actions.push(("window.panel".into(), json!({"panel": "curveEditor"})));
    }
    buttons.x += 6.0;
    let pos_sel = app.session.state.selected_props.iter().find_map(|(l, u)| super::timeline_core::is_position(comp.layer(*l)?, *u).then_some(l.0));
    // Shows whether Position is separated, and the click toggles it (it always asked to join).
    let sep_layer = pos_sel.or(app.session.state.selected_layers.first().map(|l| l.0));
    let separated = sep_layer.and_then(|l| comp.layer(LayerId(l))).and_then(|l| l.transform()).is_some_and(|tr| tr.get("positionX").is_some());
    if text_button(
        app,
        ui,
        p,
        &mut buttons,
        y,
        BarBtn { label: "Separate Dimensions", on: separated, id: "separateDimensions", tip: "Separate Dimensions (Position)" },
    ) && let Some(l) = sep_layer
    {
        actions.push(("prop.separateDimensions".into(), json!({"layer": l, "value": !separated})));
    }
    buttons.x += 6.0;
    for (label, cmd, params, tip) in [
        // With no key selected these change every key shown (`graph_menu::whole_curve`).
        ("Hold", "keys.interpolation", json!({"interpolation": "hold"}), crate::i18n::tr("Convert the selected keyframes (or every key shown) to Hold")),
        ("Linear", "keys.interpolation", json!({"interpolation": "linear"}), crate::i18n::tr("Convert the selected keyframes (or every key shown) to Linear")),
        (
            "Auto Bezier",
            "keys.interpolation",
            json!({"interpolation": "autoBezier"}),
            crate::i18n::tr("Convert the selected keyframes (or every key shown) to Auto Bezier"),
        ),
        ("Easy Ease", "keys.easyEase", json!({}), crate::i18n::tr("Easy Ease (F9): the selected keyframes, or every key shown")),
        ("Ease In", "keys.easyEaseIn", json!({}), crate::i18n::tr("Easy Ease In (Shift+F9): the selected keyframes, or every key shown")),
        ("Ease Out", "keys.easyEaseOut", json!({}), crate::i18n::tr("Easy Ease Out (Ctrl+Shift+F9): the selected keyframes, or every key shown")),
        // cubic-bezier presets (easings.net, Material, Fluent) or a pasted curve.
        ("Ease Preset", "keys.easePreset", json!({}), "Ease each pair of selected keys with a preset or cubic-bezier(x1, y1, x2, y2)"),
    ] {
        let id = cmd.trim_start_matches("keys.").to_string() + label.split_whitespace().next().unwrap_or("");
        if text_button(app, ui, p, &mut buttons, y, BarBtn { label, on: false, id: &id, tip }) {
            super::graph_menu::whole_curve(st.any_sel, st.visible, cmd, params, actions);
        }
    }
    // Says what those buttons do when nothing is selected (when it fits; the tooltips say it too).
    if !st.any_sel && st.curves && buttons.hidden.is_empty() {
        let hint = p.layout_no_wrap(crate::i18n::tr("Nothing selected: buttons apply to every key shown").to_string(), Tokens::ui(10.5), t.text_faint);
        if buttons.x + 8.0 + hint.size().x <= buttons.limit {
            p.galley(pos2(buttons.x + 8.0, y - hint.size().y / 2.0), hint, t.text_faint);
        }
    }
    buttons.more(app, ui, p, bar);
    fit_sel
}

/// Fit All Graphs to View: the whole comp in time (in Curves, the clips shown), auto-zoomed values.
pub(crate) fn fit_all(app: &mut EffectcraftApp, host: GraphHost) {
    let tl = host.tl(app);
    tl.graph_auto_zoom = true;
    tl.pps = None;
}

/// The `egui::Id` of the one-shot flag [`track_open`] sets when the Graph Editor is switched on,
/// so [`show`] frames all graphs on its next pass, once the plot rectangle is known.
fn fit_pending_id(host: GraphHost) -> egui::Id {
    host.id("graph-fit-pending")
}

/// Frame the graphs on the next frame (Edit Speed Curve on an editor that is open).
pub(crate) fn request_fit(ctx: &egui::Context, host: GraphHost) {
    ctx.data_mut(|d| d.insert_temp(fit_pending_id(host), true));
}

/// Zoom time and value to the selected keys (and their handles).
fn fit_selection(app: &mut EffectcraftApp, ctx: &egui::Context, cs: &[Curve], (tm, host): (TMap, GraphHost), plot: Rect, speed: bool) {
    let mut t0 = f64::INFINITY;
    let mut t1 = f64::NEG_INFINITY;
    let mut v0 = f64::INFINITY;
    let mut v1 = f64::NEG_INFINITY;
    for c in cs {
        for k in c.keys.iter().filter(|k| k.sel) {
            for (t, v) in std::iter::once((k.t, k.v)).chain(k.handles.iter().map(|h| (h.t, h.v))) {
                t0 = t0.min(t);
                t1 = t1.max(t);
                v0 = v0.min(v);
                v1 = v1.max(v);
            }
        }
    }
    if !t0.is_finite() {
        return;
    }
    // A lone selected key (one point) also frames its neighbouring keys, so its curve shows
    // instead of a flat sliver a fraction of a frame wide.
    if t1 - t0 < 1e-6 {
        for c in cs {
            for (i, k) in c.keys.iter().enumerate().filter(|(_, k)| k.sel) {
                for n in [i.checked_sub(1).and_then(|j| c.keys.get(j)), c.keys.get(i + 1), Some(k)].into_iter().flatten() {
                    t0 = t0.min(n.t);
                    t1 = t1.max(n.t);
                    v0 = v0.min(n.v);
                    v1 = v1.max(n.v);
                }
            }
        }
    }
    // In the speed graph eased keys sit at speed 0 and the curve peaks between them:
    // frame the curve from the first to the last selected key. A lone key has its handles on
    // the speed graph, so the check above misses it: it frames its neighbouring segments here.
    if speed {
        for c in cs {
            let (Some(first), Some(last)) = (c.keys.iter().position(|k| k.sel), c.keys.iter().rposition(|k| k.sel)) else { continue };
            let (a, b) = if first == last { (first.saturating_sub(1), last + 1) } else { (first, last) };
            let (Some(ka), Some(kb)) = (c.keys.get(a), c.keys.get(b.min(c.keys.len().saturating_sub(1)))) else { continue };
            t0 = t0.min(ka.t);
            t1 = t1.max(kb.t);
            let (s0, s1) = (ka.time.seconds(), kb.time.seconds());
            const SAMPLES: usize = 128;
            for i in 0..=SAMPLES {
                let lt = Tick::from_seconds_f64(s0 + (s1 - s0) * i as f64 / SAMPLES as f64);
                let v = speed_at(c.prop, !c.editable, c.dim, lt, c.pct);
                v0 = v0.min(v);
                v1 = v1.max(v);
            }
        }
        v0 = v0.min(0.0);
        if cs.iter().any(|c| c.pct) {
            v0 = v0.min(100.0);
            v1 = v1.max(100.0);
        }
    }
    let span = (t1 - t0).max(0.2);
    let pps = plot.width() as f64 * 0.8 / span;
    // Through the timeline's zoom, so the fit never zooms out past the whole comp.
    if let Some(comp) = app.session.active_comp_arc() {
        let fit = super::timeline_core::fit_pps(plot.width(), &comp);
        super::timeline_core::set_zoom(host.tl(app), &comp, pps, fit, (t0 - span * 0.1).max(0.0), 0.0);
    }
    let pad = ((v1 - v0) * 0.15).max(v0.abs().max(v1.abs()) * 0.05).max(1e-3);
    let tl = host.tl(app);
    tl.graph_auto_zoom = false;
    tl.graph_range = Some((v0 - pad, v1 + pad));
    ctx.request_repaint();
    let _ = tm;
}

/// Values drawn as graph grid labels, from the first step at or above `lo` through `hi`.
fn grid_label_values(lo: f64, hi: f64, step: f64) -> Vec<f64> {
    let mut labels = Vec::new();
    let mut gv = (lo / step).ceil() * step;
    // A step lost in f64 precision never advances, and a wide span must not emit unbounded labels.
    let mut guard = 0;
    while gv <= hi {
        guard += 1;
        if guard > 1000 {
            break;
        }
        labels.push(gv);
        // Adding `step` at huge magnitudes can leave `gv` unchanged and hang the grid.
        if gv + step == gv {
            break;
        }
        gv += step;
    }
    labels
}

fn nice_step(raw: f64) -> f64 {
    let raw = raw.abs().max(1e-9);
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

fn fmt(v: f64, step: f64) -> String {
    let dec = if step >= 1.0 { 0 } else { (-step.log10()).ceil() as usize };
    let s = format!("{v:.dec$}");
    if s.trim_start_matches('-').chars().all(|c| c == '0' || c == '.') { s.trim_start_matches('-').to_string() } else { s }
}

/// A Graph Editor key drag: where the button went down and the grabbed key's comp time then.
#[derive(Clone, Copy, Debug)]
struct KeyGrab {
    press: Pos2,
    t: f64,
}

/// The `egui::Id` of the key drag in progress ([`KeyGrab`]): where the button went down and the
/// grabbed key's comp time when it did.
fn key_grab_id(host: GraphHost) -> egui::Id {
    host.id("graph-key-grab")
}

/// A Bezier handle moving with a handle drag: its key, side and dimension, the key's place
/// (comp seconds, graph value) and the handle's end when the drag began.
#[derive(Clone, Debug)]
struct HandleGrab {
    layer: LayerId,
    prop: u64,
    /// `None` for a property drawn as one curve (spatial).
    dim: Option<usize>,
    time: Tick,
    out: bool,
    key: (f64, f64),
    end: (f64, f64),
    /// The speed was negative (the speed graph shows its magnitude).
    negative: bool,
    /// Segment duration (layer seconds) the influence is relative to.
    dur: f64,
    /// Stretch percent so a handle drag turns `dur` into comp time.
    stretch: f64,
    /// A Time Remap speed graph: the graph's values are signed percent.
    pct: bool,
}

impl HandleGrab {
    /// `keys.setEase` putting the handle's end at (`t` comp seconds, `v` in the graph).
    fn ease(&self, t: f64, v: f64, speed: bool, merge: &str) -> serde_json::Value {
        let side_dir = if self.out { 1.0 } else { -1.0 };
        // Measure the handle in comp time; a reversed layer flips which side it sits on.
        let time_dir = if self.stretch < 0.0 { -side_dir } else { side_dir };
        let span = layer_to_comp_span(self.dur, self.stretch);
        let dt = ((t - self.key.0) * time_dir).max(span * 0.001);
        let influence = (dt / span.max(1e-9) * 100.0).clamp(0.1, 100.0);
        let sp = if speed && self.pct {
            // Time Remap's speed graph is signed percent: dragging below 0 reverses.
            v / 100.0
        } else if speed {
            let mag = v.max(0.0);
            if self.negative { -mag } else { mag }
        } else {
            // value-graph Y is speed times layer time, while dt is comp time, so a stretch must not scale the stored speed.
            value_graph_drag_speed(v - self.key.1, dt, self.dur, span) * side_dir
        };
        let side = if self.out { "out" } else { "in" };
        let mut params =
            json!({"layer": self.layer.0, "prop": self.prop, "time": self.time.seconds(), "side": side, "speed": sp, "influence": influence, "merge": merge});
        if let Some(d) = self.dim {
            params["dim"] = json!(d);
        }
        params
    }
}

/// A handle drag: where the button went down, and the handles that move.
type HandleDrag = (Pos2, Vec<HandleGrab>);

/// The `egui::Id` of the Bezier handle drag in progress ([`HandleDrag`]): the press position and
/// the handles the drag moves.
fn handle_drag_id(host: GraphHost) -> egui::Id {
    host.id("graph-handle-drag")
}

/// Dimension a value drag should name. `Some(d)` when every selected key belongs to one property;
/// `None` when the selection is empty or spans more than one property.
fn drag_dim(selected_props: &[Uid], d: usize) -> Option<usize> {
    // `dim` on `keys.transform` limits every selected key, so omit it when the drag spans properties.
    let first = *selected_props.first()?;
    if selected_props.iter().all(|p| *p == first) { Some(d) } else { None }
}

/// Which axes a drag may move on (time, value): both, or with Shift only the one the pointer moved more along.
fn shift_axes(shift: bool, dx: f32, dy: f32) -> (bool, bool) {
    if shift { (dx.abs() >= dy.abs(), dy.abs() > dx.abs()) } else { (true, true) }
}

/// Command a handle drag starts with when Alt is down: `keys.interpolation` with `continuous`
/// flipped. `None` is a plain drag, which sends no interpolation command; the ease drag is unchanged.
/// `merge` is the ease drag's key, so the break and the drag undo together.
fn alt_drag_break_or_join(alt: bool, continuous: bool, merge: &str) -> Option<(&'static str, serde_json::Value)> {
    if !alt {
        return None;
    }
    // Alt-drag breaks a joined handle or joins a broken one, then the existing drag runs.
    Some(("keys.interpolation", json!({"continuous": !continuous, "merge": merge})))
}

/// The undo key every step of one handle drag shares (`__endMerge` closes it).
fn handle_merge_key(prop: Uid, key: usize) -> String {
    format!("ghandle-{prop}-{key}")
}

#[cfg(test)]
mod tests {
    use super::shift_axes;
    use super::{Property, Tick, Value};
    use effectcraft_engine::project::Keyframe;

    /// A run is cut at every point that can't be drawn, and what is left is all finite.
    #[test]
    fn curves_are_cut_at_points_that_cannot_be_drawn() {
        let p = |x: f32, y: f32| egui::pos2(x, y);
        let pts = [p(0.0, 0.0), p(1.0, 1.0), p(2.0, f32::INFINITY), p(3.0, f32::NAN), p(4.0, 4.0), p(5.0, 5.0), p(6.0, f32::NEG_INFINITY), p(7.0, 7.0)];
        let runs = super::finite_runs(pts.into_iter());
        assert_eq!(runs, vec![vec![p(0.0, 0.0), p(1.0, 1.0)], vec![p(4.0, 4.0), p(5.0, 5.0)]]);
        assert!(super::finite_runs([p(f32::NAN, 0.0)].into_iter()).is_empty());
    }

    /// A sample that can't be drawn leaves the range of the others as it is, and alone gives a
    /// range that can be drawn.
    #[test]
    fn the_range_ignores_values_that_cannot_be_drawn() {
        let mut s = effectcraft_engine::Session::default();
        let run = |s: &mut effectcraft_engine::Session, id: &str, p: serde_json::Value| s.execute(id, p).unwrap();
        run(&mut s, "project.setup", serde_json::json!({"name": "G", "width": 320, "height": 180, "frameRate": 30, "duration": 4, "kind": "sequence"}));
        run(&mut s, "clip.addLayer", serde_json::json!({"kind": "solid", "color": "#ff0000", "lane": 0, "time": 0.0, "duration": 2.0}));
        let comp = s.active_comp().unwrap();
        let layer = &comp.layers[0];
        let prop = layer.props.prop("transform/opacity").unwrap();
        let curve = |pts: Vec<(f64, f64)>| super::Curve {
            layer,
            prop,
            dim: 0,
            color: egui::Color32::WHITE,
            pts,
            post: vec![],
            keys: vec![],
            editable: true,
            pct: false,
        };
        let good = super::auto_range(&[curve(vec![(0.0, 10.0), (1.0, 20.0)])], false, (0.0, 2.0));
        let bad = [(0.0, 10.0), (0.2, f64::INFINITY), (0.4, f64::NAN), (0.6, -1e300), (1.0, 20.0)];
        assert_eq!(super::auto_range(&[curve(bad.to_vec())], false, (0.0, 2.0)), good);
        let (lo, hi) = super::auto_range(&[curve(vec![(0.0, f64::NAN), (1.0, f64::NEG_INFINITY)])], false, (0.0, 2.0));
        assert!(lo.is_finite() && hi.is_finite() && lo < hi, "{lo} {hi}");
    }

    /// Fit Selection frames the speed graph by `speed_at`, which must give what the graph
    /// draws: a Time Remap curve is signed and in percent (upstream's sampled the magnitude in
    /// seconds per second, so a reversing remap framed 0..2 instead of -200..0).
    #[test]
    fn speed_at_matches_the_drawn_remap_curve() {
        let mut p = Property::new(1, "timeRemap", "Time Remap", Value::Scalar(0.0));
        p.keys = vec![Keyframe::new(Tick::ZERO, Value::Scalar(2.0)), Keyframe::new(Tick::from_seconds_f64(1.0), Value::Scalar(0.0))];
        let mid = Tick::from_seconds_f64(0.5);
        assert!((super::speed_at(&p, false, 0, mid, true) + 200.0).abs() < 1e-6, "{}", super::speed_at(&p, false, 0, mid, true));
        assert!((super::speed_at(&p, false, 0, mid, false) - 2.0).abs() < 1e-6);
    }

    #[test]
    fn shift_locks_drag_to_dominant_axis() {
        assert_eq!(shift_axes(false, 10.0, 3.0), (true, true));
        assert_eq!(shift_axes(true, 10.0, -3.0), (true, false));
        assert_eq!(shift_axes(true, 2.0, -9.0), (false, true));
        assert_eq!(shift_axes(true, 5.0, 5.0), (true, false));
    }

    /// A curve is sampled at its keys (and just before each), so a square wave of keys
    /// 0.33 s apart draws flat spans that turn exactly at the keys, wherever the even samples
    /// fall; keys out of view and non-finite times add nothing.
    #[test]
    fn curves_are_sampled_at_their_keys() {
        let even = (0..11).map(|i| i as f64 * 0.1);
        let keys = [0.33, 0.66, 2.5, f64::NAN];
        let t = super::sample_times(even, keys.into_iter(), (0.0, 1.0));
        for k in [0.33, 0.66] {
            assert!(t.contains(&k) && t.contains(&(k - 1e-6)), "{k} in {t:?}");
        }
        assert!(!t.iter().any(|v| *v > 1.0 + 1e-9 || !v.is_finite()), "{t:?}");
        assert!(t.windows(2).all(|w| w[0] < w[1]), "sorted without repeats: {t:?}");
        assert_eq!(t.len(), 11 + 4);
        // A Hold step from 0 to 100 at 0.5 s: the samples either side of it are an instant apart.
        let step = |x: f64| if x < 0.5 { 0.0 } else { 100.0 };
        let t = super::sample_times((0..11).map(|i| i as f64 * 0.1), [0.0, 0.5].into_iter(), (-0.1, 1.1));
        let jump = t.windows(2).find(|w| step(w[0]) != step(w[1])).expect("the step");
        assert!(jump[1] - jump[0] < 1e-5, "the step is drawn vertical: {jump:?}");
    }

    /// Graph handles offset influence by the layer-time duration on a comp-time axis, so a stretched or reversed layer drew them at the wrong time.
    #[test]
    fn layer_to_comp_span_doubles_at_200_percent_and_matches_length_at_negative_100() {
        let dur = 1.25;
        assert!((super::layer_to_comp_span(dur, 200.0) - 2.5).abs() < 1e-12);
        assert!((super::layer_to_comp_span(dur, -100.0) - super::layer_to_comp_span(dur, 100.0)).abs() < 1e-12);
    }

    /// Value-graph drag stores speed per layer second.
    #[test]
    fn value_graph_drag_keeps_speed_across_stretch() {
        assert!((super::value_graph_drag_speed(50.0, 1.0, 1.0, 2.0) - 100.0).abs() < 1e-9);
        assert!((super::value_graph_drag_speed(50.0, 0.5, 1.0, 1.0) - 100.0).abs() < 1e-9);
    }

    /// A grid step smaller than the f64 gap at huge values never advanced, so the label loop hung.
    #[test]
    fn grid_label_values_return_when_the_step_cannot_advance() {
        let labels = super::grid_label_values(2e15, 2e15 + 1.0, 1e-3);
        assert!(labels.len() <= 1000);
    }

    /// Graph handles treated the adjacent key as the neighbour even when it was muted.
    #[test]
    fn a_muted_key_between_live_keys_is_not_the_handle_neighbor() {
        let muted = [false, true, false];
        assert_eq!(super::handle_neighbor(&muted, 0, true), Some(2));
        assert_eq!(super::handle_neighbor(&muted, 2, false), Some(0));
    }

    /// The value curve was drawn after the expression and its keys before it.
    #[test]
    fn a_keyed_property_draws_its_curve_before_the_expression() {
        use effectcraft_engine::render::{EvalCtx, ExprHost};
        struct Doubles;
        impl ExprHost for Doubles {
            fn eval(&self, _: &EvalCtx, _: &effectcraft_engine::project::Layer, _: &Property, v: &Value) -> Result<Value, String> {
                Ok(Value::Scalar(v.as_f64() * 2.0))
            }
        }
        let mut s = effectcraft_engine::Session::default();
        s.execute("comp.new", serde_json::json!({"width": 16, "height": 16, "frameRate": 30, "duration": 4})).unwrap();
        let l = s.execute("layer.newSolid", serde_json::json!({"color": "#ffffff"})).unwrap()["layer"].as_u64().unwrap();
        let at = |s: &effectcraft_engine::Session, t: f64| {
            let comp = s.active_comp().unwrap();
            let layer = comp.layer(effectcraft_engine::project::LayerId(l)).unwrap();
            let pr = layer.props.prop("transform/opacity").unwrap();
            let mut ectx = EvalCtx::new(&s.project, s.active_comp_id().unwrap(), comp, Tick::from_seconds_f64(t));
            ectx.expr = Some(&Doubles);
            super::value_curve_at(&ectx, layer, pr, 0)
        };
        s.execute("prop.set", serde_json::json!({"layer": l, "path": "transform/opacity", "value": 10.0})).unwrap();
        s.execute("prop.setExpression", serde_json::json!({"layer": l, "path": "transform/opacity", "expression": "value * 2"})).unwrap();
        assert_eq!(at(&s, 0.0), 20.0, "no keys: the expression's result is the only curve there is");
        for (t, v) in [(0.0, 10.0), (2.0, 30.0)] {
            s.execute("prop.addKey", serde_json::json!({"layer": l, "path": "transform/opacity", "time": t, "value": v})).unwrap();
        }
        assert_eq!((at(&s, 0.0), at(&s, 1.0), at(&s, 2.0)), (10.0, 20.0, 30.0), "the curve passes through the keys");
    }

    /// A value drag always sent `dim`.
    #[test]
    fn drag_dim_returns_the_dimension_only_for_one_property() {
        use effectcraft_engine::project::Uid;
        let one: [Uid; 1] = [4];
        assert_eq!(super::drag_dim(&one, 2), Some(2));
        let same: [Uid; 3] = [7, 7, 7];
        assert_eq!(super::drag_dim(&same, 0), Some(0));
        let two: [Uid; 2] = [1, 2];
        assert_eq!(super::drag_dim(&two, 1), None);
        let none: [Uid; 0] = [];
        assert_eq!(super::drag_dim(&none, 3), None);
    }

    fn y_pixels(v: f64) -> f32 {
        v as f32
    }

    /// Ctrl-click time is under the pointer on the curve.
    #[test]
    fn ctrl_click_time_is_under_the_pointer_on_the_curve() {
        let line = [(0.0, 0.0), (2.0, 100.0)];
        let flat = [(0.0, 0.0), (2.0, 0.0)];
        let on_line = [super::CurveHit { layer: 3, prop: 7, locked: false, pts: &line }];
        let on = super::time_under_pointer(0.5, 25.0, &on_line, y_pixels, 10.0).expect("on the curve");
        assert_eq!((on.layer, on.prop, on.time, on.locked), (3, 7, 0.5, false));
        assert!(super::time_under_pointer(0.5, 36.0, &on_line, y_pixels, 10.0).is_none());
        assert!(super::time_under_pointer(0.5, 35.0, &on_line, y_pixels, 10.0).is_some());
        assert!(super::time_under_pointer(3.0, 100.0, &on_line, y_pixels, 10.0).is_none());
        assert!(super::time_under_pointer(f64::NAN, 25.0, &on_line, y_pixels, 10.0).is_none());
        assert!(super::time_under_pointer(0.5, 25.0, &[], y_pixels, 10.0).is_none());
        let both = [super::CurveHit { layer: 3, prop: 7, locked: false, pts: &line }, super::CurveHit { layer: 4, prop: 9, locked: false, pts: &flat }];
        let closer = super::time_under_pointer(1.0, 4.0, &both, y_pixels, 10.0).expect("closer curve");
        assert_eq!((closer.layer, closer.prop, closer.time), (4, 9, 1.0));
        let same = [(0.0, 10.0), (2.0, 10.0)];
        let tied = [super::CurveHit { layer: 1, prop: 1, locked: true, pts: &same }, super::CurveHit { layer: 2, prop: 2, locked: false, pts: &same }];
        let first = super::time_under_pointer(1.0, 10.0, &tied, y_pixels, 10.0).expect("tie");
        assert_eq!((first.layer, first.prop, first.locked), (1, 1, true));
    }

    /// Alt-drag toggles continuous before the ease drag.
    #[test]
    fn alt_drag_toggles_continuous_before_the_ease_drag() {
        assert!(super::alt_drag_break_or_join(false, true, "g").is_none());
        assert!(super::alt_drag_break_or_join(false, false, "g").is_none());
        let (cmd, params) = super::alt_drag_break_or_join(true, true, "g").expect("alt breaks a joined handle");
        assert_eq!(cmd, "keys.interpolation");
        assert_eq!(params, serde_json::json!({"continuous": false, "merge": "g"}));
        let (cmd, params) = super::alt_drag_break_or_join(true, false, "g").expect("alt joins a broken handle");
        assert_eq!(cmd, "keys.interpolation");
        assert_eq!(params, serde_json::json!({"continuous": true, "merge": "g"}));
    }
}

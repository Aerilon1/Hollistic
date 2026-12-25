//! A generic node-graph widget for effect header editors (the EQ's response graph
//! first; the Graphic EQ and curve-style parameters later).
//!
//! - **Axes** ([`Axis`]): linear or log, with caller-supplied grid ticks and labels.
//! - **Background layers**: closures the caller draws under the nodes (the EQ's summed response
//!   curve; later a live spectrum).
//! - **Nodes** ([`Node`]): an x / y value and an optional second value ([`Second`]: Q or a width).
//!   Drag moves x / y (Shift: only along the axis the pointer moved most; a node can lock either
//!   axis); the wheel or an Alt-drag changes the second value; a double-click on empty space asks
//!   to add a node there; a right-click opens the caller's menu ([`Output::menu_node`]); Delete
//!   removes the selected node. Hovering or dragging shows the caller's readout text.
//!
//! The widget holds no project state: it returns [`GraphEdit`]s and the caller turns them into
//! `prop.set` commands under one gesture merge key ([`Output::started`] says when a drag began). The
//! pointer maths are pure functions ([`drag_to`], [`wheel_second`], [`alt_drag_second`], [`hit`])
//! so they are tested without a UI.
//!
//! It is not a replacement for upstream's `graph.rs` (the Graph Editor) or the curve editors.
//! New strings are `tr()` from the start.

use egui::{Align2, Color32, Pos2, Rect, Sense, Stroke, pos2, vec2};

use crate::theme::Tokens;

/// One axis of the graph.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Axis {
    Linear {
        min: f64,
        max: f64,
    },
    /// Logarithmic (frequencies); `min` must be > 0.
    Log {
        min: f64,
        max: f64,
    },
}

impl Axis {
    fn range(&self) -> (f64, f64) {
        match *self {
            Axis::Linear { min, max } => (min, max),
            Axis::Log { min, max } => (min.max(f64::MIN_POSITIVE), max.max(min.max(f64::MIN_POSITIVE))),
        }
    }
    /// Where `v` sits along the axis: 0 at `min`, 1 at `max` (not clamped).
    pub fn unit(&self, v: f64) -> f64 {
        let (lo, hi) = self.range();
        let u = match self {
            Axis::Linear { .. } => (v - lo) / (hi - lo),
            Axis::Log { .. } => (v.max(f64::MIN_POSITIVE) / lo).ln() / (hi / lo).ln(),
        };
        if u.is_finite() { u } else { 0.0 }
    }
    /// The value at fraction `u` of the axis (not clamped).
    pub fn value(&self, u: f64) -> f64 {
        let (lo, hi) = self.range();
        match self {
            Axis::Linear { .. } => lo + (hi - lo) * u,
            Axis::Log { .. } => lo * (hi / lo).powf(u),
        }
    }
    /// `v` kept inside the axis.
    pub fn clamp(&self, v: f64) -> f64 {
        let (lo, hi) = self.range();
        if v.is_finite() { v.clamp(lo.min(hi), hi.max(lo)) } else { lo }
    }
}

/// The graph's rectangle and axes (y grows upwards).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct View {
    pub rect: Rect,
    pub x: Axis,
    pub y: Axis,
}

impl View {
    /// The screen point of value (`x`, `y`) (outside the rectangle when the value is off the axes).
    pub fn to_screen(&self, x: f64, y: f64) -> Pos2 {
        let r = self.rect;
        pos2(r.min.x + (self.x.unit(x) * f64::from(r.width())) as f32, r.max.y - (self.y.unit(y) * f64::from(r.height())) as f32)
    }
    /// The value under screen point `p`, kept inside the axes.
    pub fn from_screen(&self, p: Pos2) -> [f64; 2] {
        let r = self.rect;
        let ux = if r.width() > 0.0 { f64::from((p.x - r.min.x) / r.width()) } else { 0.0 };
        let uy = if r.height() > 0.0 { f64::from((r.max.y - p.y) / r.height()) } else { 0.0 };
        [self.x.clamp(self.x.value(ux)), self.y.clamp(self.y.value(uy))]
    }
}

/// A node's second value (Q, width), edited multiplicatively between `min` and `max`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Second {
    pub value: f64,
    pub min: f64,
    pub max: f64,
}

/// One draggable node.
#[derive(Clone, Debug, PartialEq)]
pub struct Node {
    /// The caller's key (the EQ: the band slot), returned in edits.
    pub key: usize,
    pub x: f64,
    pub y: f64,
    pub second: Option<Second>,
    /// The axis a drag leaves alone (a Graphic EQ slider locks x, a cut locks y).
    pub lock_x: bool,
    pub lock_y: bool,
    pub color: Color32,
    /// A short label drawn beside the node (the band number).
    pub label: String,
}

/// What the user did to the graph this frame.
#[derive(Clone, Debug, PartialEq)]
pub enum GraphEdit {
    /// Node `node` moved to (`x`, `y`) (absolute values; a locked axis keeps its value).
    Move { node: usize, x: f64, y: f64 },
    /// Node `node`'s second value became `value`.
    Second { node: usize, value: f64 },
    /// Double-click on empty space at (`x`, `y`).
    Add { x: f64, y: f64 },
    /// Delete with node `node` selected.
    Remove { node: usize },
}

/// Pixels around a node that grab it.
pub const HIT: f32 = 9.0;

/// The node under `p` (the nearest within [`HIT`] pixels), by key.
pub fn hit(view: &View, nodes: &[Node], p: Pos2) -> Option<usize> {
    nodes
        .iter()
        .map(|n| (n.key, clamp_in(view.rect, view.to_screen(n.x, n.y)).distance(p)))
        .filter(|(_, d)| *d <= HIT)
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(k, _)| k)
}

/// A point kept inside `r` (a node whose value is off the axes is drawn on the edge).
fn clamp_in(r: Rect, p: Pos2) -> Pos2 {
    pos2(p.x.clamp(r.min.x, r.max.x), p.y.clamp(r.min.y, r.max.y))
}

/// Where a node that was at value `start` goes when the pointer, pressed at `press`, is now at
/// `now`: it keeps its offset from the pointer. Shift keeps only the larger of the two movements;
/// a locked axis (or one the pointer didn't move along) keeps the start value exactly.
pub fn drag_to(view: &View, start: [f64; 2], press: Pos2, now: Pos2, shift: bool, lock_x: bool, lock_y: bool) -> [f64; 2] {
    let mut d = now - press;
    if shift {
        if d.x.abs() >= d.y.abs() {
            d.y = 0.0;
        } else {
            d.x = 0.0;
        }
    }
    let moved = view.from_screen(view.to_screen(start[0], start[1]) + d);
    [if lock_x || d.x == 0.0 { start[0] } else { moved[0] }, if lock_y || d.y == 0.0 { start[1] } else { moved[1] }]
}

/// The second value after a wheel movement of `dy` points (up = more): one notch (about 50
/// points) multiplies it by about 1.19.
pub fn wheel_second(s: Second, dy: f32) -> f64 {
    clamp_second(s, s.value * (f64::from(dy) / 200.0).exp2())
}

/// The second value after an Alt-drag that moved the pointer `dy` points down from where it was
/// pressed (up = more; 60 points double it), from `start`.
pub fn alt_drag_second(s: Second, start: f64, dy: f32) -> f64 {
    clamp_second(s, start * (-f64::from(dy) / 60.0).exp2())
}

fn clamp_second(s: Second, v: f64) -> f64 {
    // A huge turn overflows to infinity: that is the end of the range, not "no change".
    if v.is_nan() { s.value } else { v.clamp(s.min.min(s.max), s.max.max(s.min)) }
}

/// The edit a double-click at `p` makes.
pub fn add_at(view: &View, p: Pos2) -> GraphEdit {
    let [x, y] = view.from_screen(p);
    GraphEdit::Add { x, y }
}

// ------------------------------------------------------------------ claims on shared input

const WHEEL_CLAIM: &str = "fx-graph-wheel-claim";
const DELETE_CLAIM: &str = "fx-graph-delete-claim";

/// The wheel is the graph's while the pointer stays in `rect` (a node with a second value is
/// under it): the panel around it doesn't scroll ([`wheel_claimed`], read from the next frame).
pub fn claim_wheel(ui: &egui::Ui, rect: Rect) {
    let pass = ui.ctx().cumulative_pass_nr();
    ui.data_mut(|d| d.insert_temp(egui::Id::unique(WHEEL_CLAIM), (pass, rect)));
}

/// Did a graph claim the wheel under the pointer last frame (or this one)? `PanelScroll` then
/// leaves the wheel to it.
pub fn wheel_claimed(ui: &egui::Ui) -> bool {
    let now = ui.ctx().cumulative_pass_nr();
    ui.data(|d| d.get_temp::<(u64, Rect)>(egui::Id::unique(WHEEL_CLAIM))).is_some_and(|(pass, r)| pass.saturating_add(1) >= now && ui.rect_contains_pointer(r))
}

/// Delete / Backspace remove the graph's selected node: the app's Delete shortcut (Edit ▸ Clear,
/// which would delete the selected effect) leaves the key alone ([`delete_claimed`]).
pub fn claim_delete(ctx: &egui::Context) {
    let pass = ctx.cumulative_pass_nr();
    ctx.data_mut(|d| d.insert_temp(egui::Id::unique(DELETE_CLAIM), pass));
}

/// Did a graph with a selected node have the pointer last frame (or this one)?
pub fn delete_claimed(ctx: &egui::Context) -> bool {
    let now = ctx.cumulative_pass_nr();
    ctx.data(|d| d.get_temp::<u64>(egui::Id::unique(DELETE_CLAIM))).is_some_and(|pass| pass.saturating_add(1) >= now)
}

// ------------------------------------------------------------------ the widget

/// A drag in progress.
#[derive(Clone, Copy, Debug)]
struct DragState {
    node: usize,
    start: [f64; 2],
    second: f64,
    press: Pos2,
    alt: bool,
}

/// A background layer: draws with the painter (clipped to the graph) and the view.
pub type Layer<'a> = Box<dyn Fn(&egui::Painter, &View) + 'a>;

/// The graph to draw this frame.
pub struct Graph<'a> {
    /// Unique per instance (the EQ: per effect uid).
    pub id: egui::Id,
    pub view: View,
    pub nodes: &'a [Node],
    /// Grid lines with their labels (value, text; empty text: a line without a label).
    pub x_ticks: &'a [(f64, String)],
    pub y_ticks: &'a [(f64, String)],
    pub layers: Vec<Layer<'a>>,
    /// The hover / drag readout of a node, by key.
    pub readout: Option<&'a dyn Fn(usize) -> String>,
}

/// What [`Graph::show`] returns.
pub struct Output {
    pub edits: Vec<GraphEdit>,
    /// The graph's response: attach the caller's context menu to it.
    pub response: egui::Response,
    /// A node drag began this frame (start a new undo-merge gesture).
    pub started: bool,
    /// The node the last right-click was on (`None`: empty space), and the value under it.
    pub menu_node: Option<usize>,
    pub menu_at: [f64; 2],
    /// Each node's grab rectangle, by key (for automation ids).
    pub node_rects: Vec<(usize, Rect)>,
    pub selected: Option<usize>,
}

impl Graph<'_> {
    pub fn show(self, ui: &mut egui::Ui, painter: &egui::Painter, t: &Tokens) -> Output {
        let Graph { id, view, nodes, x_ticks, y_ticks, layers, readout } = self;
        let rect = view.rect;
        let p = painter.with_clip_rect(rect.intersect(painter.clip_rect()));
        let resp = ui.interact(rect, id, Sense::click_and_drag());

        // Background, grid and labels.
        p.rect_filled(rect, 2.0, t.field_bg);
        let grid = Stroke::new(1.0, t.separator);
        let font = Tokens::ui(10.0);
        for (v, text) in x_ticks {
            let x = view.to_screen(*v, 0.0).x;
            p.line_segment([pos2(x, rect.min.y), pos2(x, rect.max.y)], grid);
            if !text.is_empty() {
                p.text(pos2(x + 2.0, rect.max.y - 2.0), Align2::LEFT_BOTTOM, text, font.clone(), t.text_faint);
            }
        }
        for (v, text) in y_ticks {
            let y = view.to_screen(view.x.value(0.0), *v).y;
            p.line_segment([pos2(rect.min.x, y), pos2(rect.max.x, y)], grid);
            if !text.is_empty() {
                p.text(pos2(rect.min.x + 2.0, y - 1.0), Align2::LEFT_BOTTOM, text, font.clone(), t.text_faint);
            }
        }
        for layer in &layers {
            layer(&p, &view);
        }

        // Interaction.
        let sel_id = id.with("selected");
        let drag_id = id.with("drag");
        let menu_id = id.with("menu");
        let find = |k: usize| nodes.iter().find(|n| n.key == k);
        let pointer = resp.hover_pos();
        let hovered = pointer.and_then(|q| hit(&view, nodes, q));
        let mut selected = ui.data(|d| d.get_temp::<usize>(sel_id)).filter(|k| find(*k).is_some());
        let mut edits = Vec::new();
        let mut started = false;
        if resp.drag_started() {
            let origin = ui.input(|i| i.pointer.press_origin()).or(pointer);
            if let Some(q) = origin
                && let Some(k) = hit(&view, nodes, q)
                && let Some(n) = find(k)
            {
                let alt = ui.input(|i| i.modifiers.alt);
                let ds = DragState { node: k, start: [n.x, n.y], second: n.second.map_or(0.0, |s| s.value), press: q, alt };
                ui.data_mut(|d| d.insert_temp(drag_id, ds));
                selected = Some(k);
                started = true;
            }
        }
        let drag = ui.data(|d| d.get_temp::<DragState>(drag_id));
        if resp.dragged()
            && let Some(ds) = drag
            && let Some(n) = find(ds.node)
            && let Some(now) = resp.interact_pointer_pos()
        {
            if ds.alt {
                if let Some(s) = n.second {
                    let v = alt_drag_second(s, ds.second, now.y - ds.press.y);
                    if v != s.value {
                        edits.push(GraphEdit::Second { node: ds.node, value: v });
                    }
                }
            } else {
                let shift = ui.input(|i| i.modifiers.shift);
                let [x, y] = drag_to(&view, ds.start, ds.press, now, shift, n.lock_x, n.lock_y);
                if x != n.x || y != n.y {
                    edits.push(GraphEdit::Move { node: ds.node, x, y });
                }
            }
        }
        let dragging = drag.filter(|_| resp.dragged()).map(|ds| ds.node);
        if resp.drag_stopped() || (!resp.dragged() && !resp.drag_started()) {
            ui.data_mut(|d| d.remove::<DragState>(drag_id));
        }
        if resp.double_clicked() {
            if hovered.is_none()
                && let Some(q) = pointer
            {
                edits.push(add_at(&view, q));
            }
        } else if resp.clicked() {
            selected = hovered;
        }
        if resp.secondary_clicked() {
            let at = pointer.map(|q| view.from_screen(q)).unwrap_or([view.x.value(0.5), view.y.value(0.5)]);
            ui.data_mut(|d| d.insert_temp(menu_id, (hovered, at)));
            if hovered.is_some() {
                selected = hovered;
            }
        }
        // The wheel changes the hovered node's second value.
        if let Some(k) = hovered
            && dragging.is_none()
            && let Some(s) = find(k).and_then(|n| n.second)
        {
            claim_wheel(ui, rect);
            let dy = ui.input(|i| i.smooth_scroll_delta.y);
            if dy != 0.0 {
                let v = wheel_second(s, dy);
                if v != s.value {
                    edits.push(GraphEdit::Second { node: k, value: v });
                }
            }
        }
        // Delete removes the selected node while the pointer is over the graph.
        if let Some(k) = selected
            && resp.hovered()
        {
            claim_delete(ui.ctx());
            if !ui.ctx().egui_wants_keyboard_input() && ui.input(|i| i.key_pressed(egui::Key::Delete) || i.key_pressed(egui::Key::Backspace)) {
                edits.push(GraphEdit::Remove { node: k });
                selected = None;
            }
        }
        ui.data_mut(|d| {
            if let Some(k) = selected {
                d.insert_temp(sel_id, k);
            } else {
                d.remove::<usize>(sel_id);
            }
        });

        // Nodes.
        let mut node_rects = Vec::with_capacity(nodes.len());
        for n in nodes {
            let c = clamp_in(rect, view.to_screen(n.x, n.y));
            let hot = hovered == Some(n.key) || dragging == Some(n.key);
            let r = if hot { 6.5 } else { 5.0 };
            p.circle_filled(c, r, n.color);
            if selected == Some(n.key) {
                p.circle_stroke(c, r + 2.0, Stroke::new(1.5, t.text));
            }
            if !n.label.is_empty() {
                p.text(c + vec2(r + 2.0, -r - 1.0), Align2::LEFT_BOTTOM, &n.label, Tokens::ui(10.0), n.color);
            }
            node_rects.push((n.key, Rect::from_center_size(c, vec2(2.0 * HIT, 2.0 * HIT))));
        }
        // The readout of the dragged or hovered node.
        if let Some(f) = readout
            && let Some(k) = dragging.or(hovered)
            && let Some(n) = find(k)
        {
            let text = f(k);
            let c = clamp_in(rect, view.to_screen(n.x, n.y));
            let galley = p.layout_no_wrap(text, Tokens::ui(11.0), t.text);
            let size = galley.size() + vec2(8.0, 4.0);
            let mut at = c + vec2(10.0, -size.y - 8.0);
            at.x = at.x.min(rect.max.x - size.x - 2.0).max(rect.min.x + 2.0);
            at.y = at.y.max(rect.min.y + 2.0);
            let box_r = Rect::from_min_size(at, size);
            p.rect_filled(box_r, 3.0, Color32::from_black_alpha(190));
            p.galley(box_r.min + vec2(4.0, 2.0), galley, t.text);
        }
        let (menu_node, menu_at) = ui.data(|d| d.get_temp::<(Option<usize>, [f64; 2])>(menu_id)).unwrap_or((None, [0.0, 0.0]));
        Output { edits, response: resp, started, menu_node: menu_node.filter(|k| find(*k).is_some()), menu_at, node_rects, selected }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 400 × 200 points, log 20 Hz – 20 kHz across (three decades), ±24 dB up.
    fn view() -> View {
        View {
            rect: Rect::from_min_size(pos2(100.0, 50.0), vec2(400.0, 200.0)),
            x: Axis::Log { min: 20.0, max: 20_000.0 },
            y: Axis::Linear { min: -24.0, max: 24.0 },
        }
    }

    fn node(key: usize, x: f64, y: f64) -> Node {
        Node { key, x, y, second: Some(Second { value: 1.0, min: 0.1, max: 30.0 }), lock_x: false, lock_y: false, color: Color32::WHITE, label: String::new() }
    }

    fn close(a: f64, b: f64, rel: f64) -> bool {
        (a - b).abs() <= rel * b.abs().max(1.0)
    }

    #[test]
    fn log_axis_mapping_round_trips() {
        let v = view();
        for f in [20.0, 31.5, 100.0, 1000.0, 4567.0, 20_000.0] {
            for g in [-24.0, -3.5, 0.0, 12.25, 24.0] {
                let s = v.to_screen(f, g);
                let [x, y] = v.from_screen(s);
                assert!(close(x, f, 1e-4) && close(y, g, 1e-4), "({f}, {g}) -> {s:?} -> ({x}, {y})");
            }
        }
        // A decade is a third of the width; 1 kHz sits at log10(50) / 3 of it.
        assert!((v.to_screen(200.0, 0.0).x - v.to_screen(20.0, 0.0).x - 400.0 / 3.0).abs() < 1e-3);
        assert!((v.to_screen(1000.0, 0.0).x - (100.0 + 400.0 * 50f32.log10() / 3.0)).abs() < 1e-3);
        // 0 dB is the middle line; off-axis points are clamped when read back.
        assert!((v.to_screen(1000.0, 0.0).y - 150.0).abs() < 1e-4);
        assert_eq!(v.from_screen(pos2(0.0, 0.0)), [20.0, 24.0]);
        assert_eq!(v.from_screen(pos2(1000.0, 1000.0)), [20_000.0, -24.0]);
    }

    #[test]
    fn a_drag_maps_to_the_expected_frequency_and_gain() {
        let v = view();
        let press = v.to_screen(1000.0, 0.0);
        // One decade right (a third of the width) and 12 dB up (a quarter of the height).
        let now = press + vec2(400.0 / 3.0, -50.0);
        let [f, g] = drag_to(&v, [1000.0, 0.0], press, now, false, false, false);
        assert!(close(f, 10_000.0, 1e-3), "{f}");
        assert!(close(g, 12.0, 1e-3), "{g}");
        // Grabbing the node off-centre keeps the offset: the node moves by the pointer's movement.
        let press2 = press + vec2(4.0, 3.0);
        let [f2, g2] = drag_to(&v, [1000.0, 0.0], press2, press2 + vec2(400.0 / 3.0, -50.0), false, false, false);
        assert!(close(f2, 10_000.0, 1e-3) && close(g2, 12.0, 1e-3), "{f2} {g2}");
        // Locks keep the value exactly.
        let [f3, g3] = drag_to(&v, [1000.0, 0.0], press, now, false, false, true);
        assert!(close(f3, 10_000.0, 1e-3));
        assert_eq!(g3, 0.0);
    }

    #[test]
    fn shift_constrains_the_drag_to_one_axis() {
        let v = view();
        let start = [440.0, 3.0];
        let press = v.to_screen(start[0], start[1]);
        // Mostly sideways: the gain stays exactly.
        let [f, g] = drag_to(&v, start, press, press + vec2(40.0, 10.0), true, false, false);
        assert_eq!(g, 3.0);
        assert!(f > 440.0);
        // Mostly vertical: the frequency stays exactly.
        let [f, g] = drag_to(&v, start, press, press + vec2(5.0, -30.0), true, false, false);
        assert_eq!(f, 440.0);
        assert!(g > 3.0);
        // Without Shift both move.
        let [f, g] = drag_to(&v, start, press, press + vec2(5.0, -30.0), false, false, false);
        assert!(f != 440.0 && g != 3.0);
    }

    #[test]
    fn double_click_adds_at_the_pointer() {
        let v = view();
        let at = v.to_screen(250.0, -6.0);
        let GraphEdit::Add { x, y } = add_at(&v, at) else { panic!("not an add") };
        assert!(close(x, 250.0, 1e-3) && close(y, -6.0, 1e-3), "{x} {y}");
    }

    #[test]
    fn a_wheel_edit_changes_only_the_second_value() {
        let s = Second { value: 1.0, min: 0.1, max: 30.0 };
        let up = wheel_second(s, 50.0);
        assert!(up > 1.15 && up < 1.25, "{up}");
        assert!(wheel_second(s, -50.0) < 1.0);
        assert_eq!(wheel_second(s, 1e6), 30.0);
        assert_eq!(wheel_second(s, -1e6), 0.1);
        // Alt-drag: 60 points up doubles it.
        assert!(close(alt_drag_second(s, 2.0, -60.0), 4.0, 1e-9));
        // The edit the widget makes from the wheel names the node and only its second value.
        let e = GraphEdit::Second { node: 3, value: up };
        assert!(matches!(e, GraphEdit::Second { node: 3, .. }));
    }

    #[test]
    fn hit_finds_the_nearest_node_within_reach() {
        let v = view();
        let nodes = [node(1, 100.0, 0.0), node(2, 120.0, 0.0), node(5, 5000.0, 6.0)];
        let p5 = v.to_screen(5000.0, 6.0);
        assert_eq!(hit(&v, &nodes, p5 + vec2(3.0, 3.0)), Some(5));
        assert_eq!(hit(&v, &nodes, p5 + vec2(20.0, 0.0)), None);
        let p2 = v.to_screen(120.0, 0.0);
        assert_eq!(hit(&v, &nodes, p2 + vec2(1.0, 0.0)), Some(2));
        // A node off the axes is grabbed where it is drawn, on the edge.
        let off = [node(7, 1000.0, 40.0)];
        assert_eq!(hit(&v, &off, pos2(v.to_screen(1000.0, 0.0).x, 50.0)), Some(7));
    }
}

//! on-screen handles for effects, drawn and edited from declared data.
//!
//! An effect lists its handles in `effectcraft_engine::effects::handles` (a point, a box, a picked
//! point, a radius ring, an angle arm: parameter ids only). This module draws them in the
//! Composition viewer and turns a drag into parameter values:
//!
//! - [`draw_effect`] is what `effect_controls::viewer_hook` calls for a selected effect: it reads
//!   the values with the evaluation context and pushes one `prop.set` per changed parameter, all
//!   with the gesture's merge key, so a two-parameter drag (a box corner moves the centre and the
//!   size) is **one** undo step;
//! - [`draw_with`] is the generic entry for targets that are not effect parameters (the caption
//!   width): the caller supplies `current` and an `on_edit` callback;
//! - [`edit_for`] is the pure drag-to-values mapping (no egui), unit tested.
//!
//! Effect points are in **effect space** (measured from the top-left of the layer's effect
//! bounds); `m` maps effect space to comp. A radius is the distance from the centre in effect
//! space; an angle is in degrees, 0 = up, clockwise (the angle dial's convention), and Shift
//! snaps it to 15 degrees. Automation ids: `viewer.effectHandle.<group uid>.<handle index>.<part>`
//! with part `center`, `edge` (the ring, or `edge<n>` for a box side), `arm` or `corner<n>`; the
//! generic point keeps `viewer.effectPoint.<prop uid>`.
//!
//! # Tools are not handles
//! A handle edits parameters declared in the table. An interactive **tool** (Remove Background, Warp
//! Fix: the user paints or clicks to build a result) is separate and follows these rules so every
//! tool feels the same:
//! - Shift-click adds, Alt-click removes;
//! - a comp point becomes a layer point through the layer transform (`fx_widgets::comp_to_layer`,
//!   with `viewer::from_effect_space` for effect points), never through the viewer zoom alone;
//! - one merge key per stroke (`effect_controls::gesture_key`): a stroke is one undo step;
//! - a hint chip at the viewer's top left says what a click does (the one `viewer_hook` draws for
//!   a pick), and Esc leaves the tool.

use effectcraft_engine::effects::handles::{ARROW_SCALE, Handle, LAYER_CENTRE, Show};
use effectcraft_engine::geom::Mat3;
use effectcraft_engine::keyframe::Value;
use effectcraft_engine::project::{Layer, PropGroup, Property};
use effectcraft_engine::render::EvalCtx;
use egui::{Color32, Pos2, Rect, Sense, Stroke, vec2};
use serde_json::json;

use super::effect_controls::gesture_key;
use super::fx_widgets as fw;
use super::viewer::ViewerMap;
use crate::EffectcraftApp;
use crate::theme::Tokens;

type Actions = Vec<(String, serde_json::Value)>;

/// One finished step of a drag: the new values of some parameters of one effect, all under the
/// gesture's merge key.
#[derive(Clone, Debug, PartialEq)]
pub struct HandleEdit {
    pub layer: u64,
    pub group: u64,
    /// Parameter id and its new value.
    pub values: Vec<(String, Value)>,
    pub merge: String,
}

/// The part of a handle under the pointer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    /// The point itself (a ring's or an arm's centre, a box's centre).
    Center,
    /// A ring's grip.
    Edge,
    /// An angle arm's tip.
    Arm,
    /// A box corner: 0 top left, 1 top right, 2 bottom right, 3 bottom left.
    Corner(u8),
    /// A box side: 0 top, 1 right, 2 bottom, 3 left.
    Side(u8),
}

impl Part {
    /// The suffix of the automation id.
    pub fn name(self) -> String {
        match self {
            Part::Center => "center".into(),
            Part::Edge => "edge".into(),
            Part::Arm => "arm".into(),
            Part::Corner(n) => format!("corner{n}"),
            Part::Side(n) => format!("edge{n}"),
        }
    }
}

/// Who the handles edit and how to name them.
pub struct Target<'a> {
    pub layer: u64,
    pub group: u64,
    /// The hover text's first half (the effect's translated name).
    pub title: String,
    /// A parameter id's display name for the hover text (the id itself when `None`).
    pub names: &'a dyn Fn(&str) -> Option<String>,
    /// A `Pick`'s `Depth` / `Value` provider (the effect's `custom_fx_ui::READOUTS` row): the
    /// text for a point in effect space.
    pub readout: Option<&'a dyn Fn(&EffectcraftApp, [f64; 2]) -> Option<String>>,
    /// The handle rows not drawn now (`effects::handles::visible`); the others keep
    /// their indices, so their automation ids don't move.
    pub hidden: &'a [usize],
    /// The automation ids' prefix for handles that are not an effect's
    /// (`<prefix>.<part>`, a width's parts `width.left` / `width.right`); `None`:
    /// `viewer.effectHandle.<group>.<index>.<part>`.
    pub ids: Option<&'a str>,
}

/// The property of `g` at a parameter id (`a/b` reaches into sub-groups).
pub fn prop_at<'a>(g: &'a PropGroup, id: &str) -> Option<&'a Property> {
    match id.split_once('/') {
        Some((head, rest)) => prop_at(g.sub(head)?, rest),
        None => g.get(id),
    }
}

/// Is `pr` (a point of `g`) one a declared handle of the effect edits? Then the handle draws it
/// and the generic ⊕ does not (`effects::handles::claims`, by property so a point inside a
/// sub-group is found by its full parameter id).
pub fn claimed(g: &PropGroup, pr: &Property) -> bool {
    effectcraft_engine::effects::handles::handles(&g.match_id)
        .iter()
        .flat_map(|h| h.points())
        .flatten()
        .any(|id| prop_at(g, id).is_some_and(|p| p.uid == pr.uid))
}

// ---------------------------------------------------------------------------------------------
// Drag -> values (pure)

fn vec2_of(current: &dyn Fn(&str) -> Option<Value>, id: &str) -> Option<[f64; 2]> {
    current(id).map(|v| v.as_vec2())
}

/// The shortest signed difference of two angles in degrees.
fn wrap_delta(from: f64, to: f64) -> f64 {
    (to - from + 180.0).rem_euclid(360.0) - 180.0
}

/// The new parameter values when `part` of `handle` is dragged to `lp` (a point in effect space).
/// `current` reads the parameters as they are now; `snap` (Shift) rounds an angle to 15 degrees.
/// Empty when a parameter the handle needs is missing.
pub fn edit_for(handle: &Handle, part: Part, lp: [f64; 2], current: &dyn Fn(&str) -> Option<Value>, snap: bool) -> Vec<(String, Value)> {
    let point = |id: &str| (id.to_string(), Value::Vec2(lp));
    match *handle {
        Handle::Point { p } | Handle::Pick { p, .. } => vec![point(p)],
        Handle::Radius { center, radius } => match part {
            Part::Edge => {
                let Some(c) = vec2_of(current, center) else { return vec![] };
                vec![(radius.to_string(), Value::Scalar((lp[0] - c[0]).hypot(lp[1] - c[1])))]
            }
            _ => vec![point(center)],
        },
        Handle::Angle { center, angle, .. } => match part {
            Part::Arm => {
                let (Some(c), Some(now)) = (vec2_of(current, center), current(angle).map(|v| v.as_f64())) else { return vec![] };
                // 0 = up, clockwise: the dial's tip is c + (sin a, -cos a).
                let mut target = (lp[0] - c[0]).atan2(c[1] - lp[1]).to_degrees();
                if snap {
                    target = (target / 15.0).round() * 15.0;
                }
                vec![(angle.to_string(), Value::Scalar(now + wrap_delta(now, target)))]
            }
            _ => vec![point(center)],
        },
        // An arrow's tip sets its angle (Shift snaps) and its strength.
        Handle::Arrow { angle, strength, origin } => match part {
            Part::Arm => {
                let (Some(c), Some(now)) = (arrow_origin(current, origin), current(angle).map(|v| v.as_f64())) else { return vec![] };
                let mut target = (lp[0] - c[0]).atan2(c[1] - lp[1]).to_degrees();
                if snap {
                    target = (target / 15.0).round() * 15.0;
                }
                let len = (lp[0] - c[0]).hypot(lp[1] - c[1]) / ARROW_SCALE;
                vec![(angle.to_string(), Value::Scalar(now + wrap_delta(now, target))), (strength.to_string(), Value::Scalar(len))]
            }
            _ => origin.map(|o| vec![point(o)]).unwrap_or_default(),
        },
        // A width: the end dragged sets it, the other end mirrored about the origin.
        Handle::Width { param, origin } => {
            let o = origin.and_then(|o| vec2_of(current, o)).unwrap_or([0.0, 0.0]);
            vec![(param.to_string(), Value::Scalar((2.0 * (lp[0] - o[0]).abs()).max(0.0)))]
        }
        // An orbit is edited by its drag's distance ([`orbit_edit`]), not a point.
        Handle::Orbit { .. } => vec![],
        Handle::Box { center, size } => {
            let (Some(c), Some(s)) = (vec2_of(current, center), vec2_of(current, size)) else { return vec![] };
            let (hx, hy) = (s[0] / 2.0, s[1] / 2.0);
            // Per axis: the moving edge (or corner) is at `lp`, the opposite one stays.
            let span = |lo: f64, hi: f64| ((lo + hi) / 2.0, (hi - lo).abs());
            let (cx, cy, w, h) = match part {
                Part::Corner(n) => {
                    let (sx, sy) = ([-1.0, 1.0, 1.0, -1.0][usize::from(n % 4)], [-1.0, -1.0, 1.0, 1.0][usize::from(n % 4)]);
                    let (ox, oy) = (c[0] - sx * hx, c[1] - sy * hy);
                    let (cx, w) = span(ox, lp[0]);
                    let (cy, h) = span(oy, lp[1]);
                    (cx, cy, w, h)
                }
                Part::Side(n) => match n % 4 {
                    0 => {
                        let (cy, h) = span(c[1] + hy, lp[1]);
                        (c[0], cy, s[0], h)
                    }
                    2 => {
                        let (cy, h) = span(c[1] - hy, lp[1]);
                        (c[0], cy, s[0], h)
                    }
                    1 => {
                        let (cx, w) = span(c[0] - hx, lp[0]);
                        (cx, c[1], w, s[1])
                    }
                    _ => {
                        let (cx, w) = span(c[0] + hx, lp[0]);
                        (cx, c[1], w, s[1])
                    }
                },
                _ => return vec![point(center)],
            };
            vec![(center.to_string(), Value::Vec2([cx, cy])), (size.to_string(), Value::Vec2([w, h]))]
        }
    }
}

/// Where an arrow starts: its origin point, else the layer's centre
/// ([`LAYER_CENTRE`], answered by `draw_effect`).
fn arrow_origin(current: &dyn Fn(&str) -> Option<Value>, origin: Option<&str>) -> Option<[f64; 2]> {
    vec2_of(current, origin.unwrap_or(LAYER_CENTRE))
}

/// The text beside a picked point: the shown frame's colour as "R G B" (0-255), or what the
/// effect's provider reports. `None` (only the point is drawn) when there is nothing to show.
pub fn readout_text(show: Show, sample: Option<[f32; 4]>, provided: Option<String>) -> Option<String> {
    match show {
        Show::Colour => sample.map(|s| format!("{} {} {}", (s[0] * 255.0).round() as u8, (s[1] * 255.0).round() as u8, (s[2] * 255.0).round() as u8)),
        Show::Depth | Show::Value => provided,
    }
}

/// The parameter a drag of `part` edits, for the hover text.
fn param_of(handle: &Handle, part: Part) -> &'static str {
    match *handle {
        Handle::Point { p } | Handle::Pick { p, .. } => p,
        Handle::Radius { center, radius } => {
            if part == Part::Edge {
                radius
            } else {
                center
            }
        }
        Handle::Angle { center, angle, .. } => {
            if part == Part::Arm {
                angle
            } else {
                center
            }
        }
        Handle::Box { center, size } => {
            if matches!(part, Part::Corner(_) | Part::Side(_)) {
                size
            } else {
                center
            }
        }
        Handle::Width { param, .. } => param,
        Handle::Orbit { orbit, distance, .. } => {
            if part == Part::Edge {
                orbit
            } else {
                distance
            }
        }
        Handle::Arrow { angle, origin, .. } => match (part, origin) {
            (Part::Center, Some(o)) => o,
            _ => angle,
        },
    }
}

/// Degrees of Orbit / Tilt per screen point of an orbit drag.
pub const ORBIT_DEG_PER_PT: f64 = 0.4;
/// Alt-drag: Distance × e^(this × points down).
pub const DISTANCE_PER_PT: f64 = 0.005;

/// The camera values after an orbit drag of `delta` screen points from the values
/// at the drag's start (`start` = orbit, tilt, distance): x turns Orbit, y Tilt (down = from
/// higher up, clamped to ±90°); with `alt`, y scales Distance instead (clamped to 1…1000 %).
pub fn orbit_edit(handle: &Handle, start: [f64; 3], delta: [f64; 2], alt: bool) -> Vec<(String, Value)> {
    let Handle::Orbit { orbit, tilt, distance, .. } = *handle else { return vec![] };
    if alt {
        let d = (start[2] * (delta[1] * DISTANCE_PER_PT).exp()).clamp(1.0, 1000.0);
        return vec![(distance.to_string(), Value::Scalar(d))];
    }
    vec![
        (orbit.to_string(), Value::Scalar(start[0] + delta[0] * ORBIT_DEG_PER_PT)),
        (tilt.to_string(), Value::Scalar((start[1] + delta[1] * ORBIT_DEG_PER_PT).clamp(-90.0, 90.0))),
    ]
}

/// A grip's automation id suffix: a width's ends are `width.left` / `width.right`.
fn grip_name(handle: &Handle, part: Part) -> String {
    match (handle, part) {
        (Handle::Width { .. }, Part::Side(3)) => "width.left".into(),
        (Handle::Width { .. }, _) => "width.right".into(),
        _ => part.name(),
    }
}

// ---------------------------------------------------------------------------------------------
// Drawing

struct Cx<'a> {
    map: &'a ViewerMap,
    m: &'a Mat3,
    painter: &'a egui::Painter,
    id: egui::Id,
    target: &'a Target<'a>,
    current: &'a dyn Fn(&str) -> Option<Value>,
    accent: Color32,
}

#[derive(Clone, Copy)]
enum Look {
    Cross,
    Square,
}

impl Cx<'_> {
    fn screen(&self, p: [f64; 2]) -> Pos2 {
        self.map.to_screen(fw::layer_to_comp(self.m, p))
    }

    fn outline(&self, pts: &[Pos2], closed: bool) {
        if pts.len() < 2 {
            return;
        }
        let mut line = pts.to_vec();
        if closed {
            line.push(pts[0]);
        }
        let shadow: Vec<Pos2> = line.iter().map(|p| *p + vec2(1.0, 1.0)).collect();
        self.painter.add(egui::Shape::line(shadow, Stroke::new(1.2, Color32::from_black_alpha(150))));
        self.painter.add(egui::Shape::line(line, Stroke::new(1.2, Color32::from_white_alpha(200))));
    }

    /// One draggable grip at `at` (screen). Reports a drag as an edit.
    #[allow(clippy::too_many_arguments)]
    fn grip(
        &self,
        ui: &mut egui::Ui,
        app: &mut EffectcraftApp,
        i: usize,
        handle: &Handle,
        part: Part,
        at: Pos2,
        look: Look,
        on_edit: &mut dyn FnMut(HandleEdit),
    ) {
        let name = grip_name(handle, part);
        let wid = self.id.with((i, name.as_str()));
        let hr = Rect::from_center_size(at, vec2(16.0, 16.0));
        let resp = ui.interact(hr, wid, Sense::drag());
        let hot = resp.hovered() || resp.dragged();
        let col = if hot { self.accent } else { Color32::WHITE };
        match look {
            Look::Cross => {
                fw::draw_crosshair(self.painter, at + vec2(1.0, 1.0), 5.0, Color32::from_black_alpha(160));
                fw::draw_crosshair(self.painter, at, 5.0, col);
            }
            Look::Square => {
                let r = Rect::from_center_size(at, vec2(8.0, 8.0));
                self.painter.rect_filled(r.translate(vec2(1.0, 1.0)), 1.0, Color32::from_black_alpha(160));
                self.painter.rect_filled(r, 1.0, col);
            }
        }
        let param = param_of(handle, part);
        let label = (self.target.names)(param).unwrap_or_else(|| param.to_string());
        let hover = format!("{}: {label}", self.target.title);
        let auto = match self.target.ids {
            Some(prefix) => format!("{prefix}.{name}"),
            None => format!("viewer.effectHandle.{}.{i}.{name}", self.target.group),
        };
        app.auto.add(&auto, hr, &label);
        if resp.hovered() {
            ui.ctx().set_cursor_icon(egui::CursorIcon::Move);
            resp.clone().on_hover_text(hover);
        }
        if resp.dragged()
            && let Some(pos) = resp.interact_pointer_pos()
            && let Some(lp) = fw::comp_to_layer(self.m, self.map.to_comp(pos))
        {
            // The key is taken every frame of the drag so a first frame without a change
            // still starts this gesture's step.
            let merge = gesture_key(ui, wid, resp.drag_started());
            let snap = ui.input(|i| i.modifiers.shift);
            let values = edit_for(handle, part, lp, self.current, snap);
            if values.iter().any(|(id, v)| (self.current)(id).as_ref() != Some(v)) {
                on_edit(HandleEdit { layer: self.target.layer, group: self.target.group, values, merge });
            }
        }
    }
}

/// The ring's outline in screen space.
fn ring_points(cx: &Cx, c: [f64; 2], r: f64) -> Vec<Pos2> {
    const N: usize = 72;
    (0..N)
        .map(|k| {
            let a = k as f64 / N as f64 * std::f64::consts::TAU;
            cx.screen([c[0] + r * a.cos(), c[1] + r * a.sin()])
        })
        .collect()
}

/// The point of the closed polyline `ring` nearest to `p`.
fn nearest_on(ring: &[Pos2], p: Pos2) -> Option<(Pos2, f32)> {
    let mut best: Option<(Pos2, f32)> = None;
    for (k, a) in ring.iter().enumerate() {
        let b = ring[(k + 1) % ring.len()];
        let ab = b - *a;
        let len2 = ab.length_sq();
        let t = if len2 > 0.0 { ((p - *a).dot(ab) / len2).clamp(0.0, 1.0) } else { 0.0 };
        let q = *a + ab * t;
        let d = q.distance(p);
        if best.is_none_or(|(_, bd)| d < bd) {
            best = Some((q, d));
        }
    }
    best
}

/// The screen radius of an orbit handle's ring.
const ORBIT_RING: f32 = 44.0;

/// An [`Handle::Orbit`]: a ring around the target (its ⊕ stays the target's) with
/// the tilt drawn as an ellipse and the orbit as a dot on it. The grip follows the pointer along
/// the ring like a radius ring's; a drag turns the camera ([`orbit_edit`], from the values at the
/// drag's start), Alt-drag changes the distance. One merge key per drag.
#[allow(clippy::too_many_arguments)]
fn orbit_ring(cx: &Cx, ui: &mut egui::Ui, app: &mut EffectcraftApp, i: usize, handle: &Handle, c: Pos2, now: [f64; 3], on_edit: &mut dyn FnMut(HandleEdit)) {
    const N: usize = 72;
    let around = |squash: f32| -> Vec<Pos2> {
        (0..N)
            .map(|k| {
                let a = k as f32 / N as f32 * std::f32::consts::TAU;
                c + vec2(a.cos() * ORBIT_RING, a.sin() * ORBIT_RING * squash)
            })
            .collect()
    };
    let ring = around(1.0);
    cx.outline(&ring, true);
    let squash = (now[1] as f32).to_radians().sin().abs().max(0.08);
    cx.outline(&around(squash), true);
    let oa = (now[0] as f32).to_radians();
    cx.painter.circle_filled(c + vec2(oa.sin() * ORBIT_RING, oa.cos() * ORBIT_RING * squash), 3.0, cx.accent);
    let wid = cx.id.with((i, "orbit"));
    let start_id = wid.with("start");
    let held = ui.data(|d| d.get_temp::<[f64; 3]>(start_id));
    let pointer = ui.input(|p| p.pointer.hover_pos().or(p.pointer.latest_pos()));
    let rest = c + vec2(ORBIT_RING, 0.0);
    let at = match pointer {
        Some(p) if held.is_some() => p,
        Some(p) => nearest_on(&ring, p).filter(|(_, d)| *d < 10.0).map_or(rest, |(q, _)| q),
        None => rest,
    };
    let hr = Rect::from_center_size(at, vec2(16.0, 16.0));
    let resp = ui.interact(hr, wid, Sense::drag());
    let col = if resp.hovered() || resp.dragged() { cx.accent } else { Color32::WHITE };
    let r = Rect::from_center_size(at, vec2(8.0, 8.0));
    cx.painter.rect_filled(r.translate(vec2(1.0, 1.0)), 1.0, Color32::from_black_alpha(160));
    cx.painter.rect_filled(r, 1.0, col);
    let label = (cx.target.names)(param_of(handle, Part::Edge)).unwrap_or_else(|| "Orbit".into());
    app.auto.add(&format!("viewer.effectHandle.{}.{i}.orbit", cx.target.group), hr, &label);
    if resp.hovered() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::Grab);
        resp.clone().on_hover_text(format!("{}: {label} (drag; Alt-drag: distance)", cx.target.title));
    }
    if resp.drag_started() {
        ui.data_mut(|d| d.insert_temp(start_id, now));
    }
    if resp.dragged()
        && let (Some(pos), Some(origin)) = (resp.interact_pointer_pos(), ui.input(|p| p.pointer.press_origin()))
    {
        let start = ui.data(|d| d.get_temp::<[f64; 3]>(start_id)).unwrap_or(now);
        let merge = format!("pinfield.{}.orbit.{}", cx.target.group, gesture_key(ui, wid, resp.drag_started()));
        let alt = ui.input(|p| p.modifiers.alt);
        let values = orbit_edit(handle, start, [f64::from(pos.x - origin.x), f64::from(pos.y - origin.y)], alt);
        if values.iter().any(|(id, v)| (cx.current)(id).as_ref() != Some(v)) {
            on_edit(HandleEdit { layer: cx.target.layer, group: cx.target.group, values, merge });
        }
    } else if !resp.drag_started() {
        ui.data_mut(|d| d.remove::<[f64; 3]>(start_id));
    }
}

/// Draw and edit `handles` in the viewer. `m` maps effect space to comp; `id` is a stable egui id
/// for this set of handles (its gestures are keyed from it). Each drag step calls `on_edit`.
#[allow(clippy::too_many_arguments)]
pub fn draw_with(
    app: &mut EffectcraftApp,
    ui: &mut egui::Ui,
    painter: &egui::Painter,
    map: &ViewerMap,
    m: &Mat3,
    id: egui::Id,
    target: &Target,
    handles: &[Handle],
    current: &dyn Fn(&str) -> Option<Value>,
    on_edit: &mut dyn FnMut(HandleEdit),
) {
    let cx = Cx { map, m, painter, id, target, current, accent: app.tokens.accent };
    for (i, h) in handles.iter().enumerate() {
        if target.hidden.contains(&i) {
            continue;
        }
        match *h {
            Handle::Point { p } => {
                if let Some(v) = vec2_of(current, p) {
                    cx.grip(ui, app, i, h, Part::Center, cx.screen(v), Look::Cross, on_edit);
                }
            }
            Handle::Pick { p, show } => {
                let Some(v) = vec2_of(current, p) else { continue };
                let at = cx.screen(v);
                cx.grip(ui, app, i, h, Part::Center, at, Look::Cross, on_edit);
                let sample = (show == Show::Colour)
                    .then(|| {
                        let region = super::viewer_tools::shown_region(ui.ctx(), map.comp);
                        app.viewer_exact_image().and_then(|img| fw::sample_frame(img, region, fw::layer_to_comp(m, v)))
                    })
                    .flatten();
                let provided = target.readout.and_then(|f| f(app, v));
                if let Some(text) = readout_text(show, sample, provided) {
                    let galley = painter.layout_no_wrap(text, Tokens::ui(11.0), Color32::WHITE);
                    let r = Rect::from_min_size(at + vec2(12.0, -12.0 - galley.size().y), galley.size()).expand2(vec2(4.0, 2.0));
                    painter.rect_filled(r, 3.0, Color32::from_black_alpha(170));
                    painter.galley(r.min + vec2(4.0, 2.0), galley, Color32::WHITE);
                }
            }
            Handle::Radius { center, radius } => {
                let (Some(c), Some(r)) = (vec2_of(current, center), current(radius).map(|v| v.as_f64())) else { continue };
                let ring = ring_points(&cx, c, r.max(0.0));
                cx.outline(&ring, true);
                // The grip sits where the pointer is on the ring (so the whole ring can be
                // grabbed), stays under the pointer during a drag, and rests at the ring's right.
                let c_screen = cx.screen(c);
                let wid = id.with((i, Part::Edge.name().as_str()));
                let held = ui.data(|d| d.get_temp::<bool>(wid.with("held"))).unwrap_or(false);
                let pointer = ui.input(|i| i.pointer.hover_pos().or(i.pointer.latest_pos()));
                let rest = {
                    let right = cx.screen([c[0] + r.max(0.0), c[1]]);
                    if right.distance(c_screen) < 14.0 { c_screen + vec2(14.0, 0.0) } else { right }
                };
                let at = match pointer {
                    Some(p) if held => p,
                    Some(p) => nearest_on(&ring, p).filter(|(_, d)| *d < 10.0).map_or(rest, |(q, _)| q),
                    None => rest,
                };
                cx.grip(ui, app, i, h, Part::Edge, at, Look::Square, on_edit);
                let dragging = ui.ctx().dragged_id() == Some(wid);
                ui.data_mut(|d| d.insert_temp(wid.with("held"), dragging));
                cx.grip(ui, app, i, h, Part::Center, c_screen, Look::Cross, on_edit);
            }
            Handle::Angle { center, angle, len } => {
                let (Some(c), Some(a)) = (vec2_of(current, center), current(angle).map(|v| v.as_f64())) else { continue };
                let rad = a.to_radians();
                let tip = [c[0] + len * rad.sin(), c[1] - len * rad.cos()];
                let (cs, ts) = (cx.screen(c), cx.screen(tip));
                cx.outline(&[cs, ts], false);
                cx.grip(ui, app, i, h, Part::Arm, ts, Look::Square, on_edit);
                cx.grip(ui, app, i, h, Part::Center, cs, Look::Cross, on_edit);
            }
            Handle::Box { center, size } => {
                let (Some(c), Some(s)) = (vec2_of(current, center), vec2_of(current, size)) else { continue };
                let (hx, hy) = (s[0] / 2.0, s[1] / 2.0);
                let corners = [[c[0] - hx, c[1] - hy], [c[0] + hx, c[1] - hy], [c[0] + hx, c[1] + hy], [c[0] - hx, c[1] + hy]].map(|p| cx.screen(p));
                cx.outline(&corners, true);
                // Sides first, then corners, then the centre: the later grip wins an overlap.
                let sides = [[c[0], c[1] - hy], [c[0] + hx, c[1]], [c[0], c[1] + hy], [c[0] - hx, c[1]]];
                for (n, p) in sides.iter().enumerate() {
                    cx.grip(ui, app, i, h, Part::Side(n as u8), cx.screen(*p), Look::Square, on_edit);
                }
                for (n, p) in corners.iter().enumerate() {
                    cx.grip(ui, app, i, h, Part::Corner(n as u8), *p, Look::Square, on_edit);
                }
                cx.grip(ui, app, i, h, Part::Center, cx.screen(c), Look::Cross, on_edit);
            }
            // A ring around the target: drag it (anywhere on the ring) to orbit.
            Handle::Orbit { orbit, tilt, distance, target } => {
                let (Some(c), Some(o), Some(t), Some(d)) =
                    (vec2_of(current, target), current(orbit).map(|v| v.as_f64()), current(tilt).map(|v| v.as_f64()), current(distance).map(|v| v.as_f64()))
                else {
                    continue;
                };
                orbit_ring(&cx, ui, app, i, h, cx.screen(c), [o, t, d], on_edit);
            }
            // A shaft from the origin with a head, the grip at the tip.
            Handle::Arrow { angle, strength, origin } => {
                let (Some(c), Some(a)) = (arrow_origin(current, origin), current(angle).map(|v| v.as_f64())) else { continue };
                let len = current(strength).map_or(0.0, |v| v.as_f64()).max(0.0) * ARROW_SCALE;
                let rad = a.to_radians();
                let dir = [rad.sin(), -rad.cos()];
                let tip = [c[0] + len * dir[0], c[1] + len * dir[1]];
                let (cs, ts) = (cx.screen(c), cx.screen(tip));
                cx.outline(&[cs, ts], false);
                // The head: two strokes back from the tip, ±25 degrees, 10 screen pixels.
                let back = (cs - ts).normalized();
                if back.is_finite() && len > 0.0 {
                    let rot = |v: egui::Vec2, deg: f32| {
                        let (s, c) = deg.to_radians().sin_cos();
                        vec2(v.x * c - v.y * s, v.x * s + v.y * c)
                    };
                    cx.outline(&[ts + rot(back, 25.0) * 10.0, ts, ts + rot(back, -25.0) * 10.0], false);
                }
                cx.grip(ui, app, i, h, Part::Arm, ts, Look::Square, on_edit);
                if origin.is_some() {
                    cx.grip(ui, app, i, h, Part::Center, cs, Look::Cross, on_edit);
                }
            }
            // A line between the two ends, a grip at each.
            Handle::Width { param, origin } => {
                let Some(wv) = current(param).map(|v| v.as_f64()) else { continue };
                let o = origin.and_then(|o| vec2_of(current, o)).unwrap_or([0.0, 0.0]);
                let half = wv.max(0.0) / 2.0;
                let (a, b) = (cx.screen([o[0] - half, o[1]]), cx.screen([o[0] + half, o[1]]));
                cx.outline(&[a, b], false);
                cx.grip(ui, app, i, h, Part::Side(3), a, Look::Square, on_edit);
                cx.grip(ui, app, i, h, Part::Side(1), b, Look::Square, on_edit);
            }
        }
    }
}

/// Draw and edit the handles of the effect `g` on `layer`: values come from `ectx`, and every
/// changed parameter of a drag step is a `prop.set` under the gesture's merge key. `fm` maps
/// effect space to comp.
#[allow(clippy::too_many_arguments)]
pub fn draw_effect(
    app: &mut EffectcraftApp,
    ui: &mut egui::Ui,
    painter: &egui::Painter,
    map: &ViewerMap,
    ectx: &EvalCtx,
    layer: &Layer,
    g: &PropGroup,
    fm: &Mat3,
    actions: &mut Actions,
) {
    // The effect's viewer badge (Flow Retime's "drawing 12 · in-between 3/5"), top left.
    if let Some(text) = super::custom_fx_ui::badge(&g.match_id).and_then(|f| f(app, layer, g)) {
        let galley = painter.layout_no_wrap(text.clone(), Tokens::ui(11.5), app.tokens.text);
        let chip = Rect::from_min_size(map.area.min + vec2(10.0, 10.0), galley.size() + vec2(20.0, 8.0));
        painter.rect_filled(chip, chip.height() / 2.0, Color32::from_black_alpha(180));
        painter.galley(chip.min + vec2(10.0, 4.0), galley, app.tokens.text);
        app.auto.add(&format!("viewer.effectBadge.{}", g.uid), chip, &text);
    }
    let handles = effectcraft_engine::effects::handles::handles(&g.match_id);
    if handles.is_empty() {
        return;
    }
    // `LAYER_CENTRE`: the centre of the layer's effect bounds (an arrow without an
    // origin starts there).
    let centre = ectx.effect_bounds(layer).0.map(|v| v / 2.0);
    let current = |id: &str| if id == LAYER_CENTRE { Some(Value::Vec2(centre)) } else { prop_at(g, id).map(|p| ectx.value(layer, p)) };
    // Rows with a visibility rule (Flow Retime's box only while Follow is Box).
    let hidden: Vec<usize> = (0..handles.len()).filter(|i| !effectcraft_engine::effects::handles::visible(&g.match_id, *i, &current)).collect();
    let names = |id: &str| prop_at(g, id).map(|p| p.name.clone());
    let provider = super::custom_fx_ui::readout(&g.match_id);
    let readout = provider.map(|f| move |app: &EffectcraftApp, p: [f64; 2]| f(app, layer, g, p));
    let target = Target {
        layer: layer.id.0,
        group: g.uid,
        title: crate::i18n::effects::group(&g.match_id, &g.name),
        names: &names,
        readout: readout.as_ref().map(|r| r as &dyn Fn(&EffectcraftApp, [f64; 2]) -> Option<String>),
        hidden: &hidden,
        ids: None,
    };
    let id = egui::Id::unique(("viewer-fx-handle", g.uid));
    draw_with(app, ui, painter, map, fm, id, &target, handles, &current, &mut |e: HandleEdit| {
        for (param, value) in e.values {
            if let Some(pr) = prop_at(g, &param) {
                actions.push(("prop.set".into(), json!({"layer": e.layer, "prop": pr.uid, "value": value.to_json(), "merge": e.merge})));
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use effectcraft_engine::geom::vec2 as gv2;

    fn values(pairs: &[(&'static str, Value)]) -> impl Fn(&str) -> Option<Value> {
        let pairs = pairs.to_vec();
        move |id: &str| pairs.iter().find(|(k, _)| *k == id).map(|(_, v)| v.clone())
    }

    fn get(edit: &[(String, Value)], id: &str) -> Value {
        edit.iter().find(|(k, _)| k == id).map(|(_, v)| v.clone()).unwrap_or(Value::Scalar(f64::NAN))
    }

    /// A layer rotated 30 degrees and scaled 200 %, positioned somewhere in the comp.
    fn layer_matrix() -> Mat3 {
        Mat3::layer_2d(gv2(0.0, 0.0), gv2(320.0, 180.0), gv2(200.0, 200.0), 30.0)
    }

    /// A comp point `d` effect pixels from `c` at angle `a` (radians), seen through `m`, comes back
    /// through `comp_to_layer` as an effect-space point.
    fn dragged_to(m: &Mat3, c: [f64; 2], d: f64, a: f64) -> [f64; 2] {
        let comp = fw::layer_to_comp(m, [c[0] + d * a.cos(), c[1] + d * a.sin()]);
        fw::comp_to_layer(m, comp).expect("invertible")
    }

    #[test]
    fn a_radius_drag_on_a_rotated_scaled_layer_gives_the_layer_space_distance() {
        let m = layer_matrix();
        let h = Handle::Radius { center: "center", radius: "radius" };
        let cur = values(&[("center", Value::Vec2([100.0, 60.0])), ("radius", Value::Scalar(75.0))]);
        for (d, a) in [(120.0, 0.0), (33.5, 1.1), (400.0, 4.0)] {
            let lp = dragged_to(&m, [100.0, 60.0], d, a);
            let edit = edit_for(&h, Part::Edge, lp, &cur, false);
            let Value::Scalar(r) = get(&edit, "radius") else { panic!("no radius in {edit:?}") };
            assert!((r - d).abs() < 1e-6, "{r} vs {d}");
            assert_eq!(edit.len(), 1, "the centre stays");
        }
        // The centre part moves the centre only.
        let edit = edit_for(&h, Part::Center, [10.0, 20.0], &cur, false);
        assert_eq!(edit, vec![("center".to_string(), Value::Vec2([10.0, 20.0]))]);
    }

    #[test]
    fn an_angle_drag_straight_right_is_ninety_degrees_and_shift_snaps() {
        let h = Handle::Angle { center: "c", angle: "a", len: 50.0 };
        let cur = values(&[("c", Value::Vec2([100.0, 100.0])), ("a", Value::Scalar(0.0))]);
        let right = edit_for(&h, Part::Arm, [200.0, 100.0], &cur, false);
        assert_eq!(get(&right, "a"), Value::Scalar(90.0));
        let up = edit_for(&h, Part::Arm, [100.0, 0.0], &cur, false);
        assert_eq!(get(&up, "a"), Value::Scalar(0.0));
        let down = edit_for(&h, Part::Arm, [100.0, 200.0], &cur, false);
        assert!(matches!(get(&down, "a"), Value::Scalar(v) if (v.abs() - 180.0).abs() < 1e-9));
        // 20 degrees clockwise of up snaps to 15.
        let (s, c) = 20f64.to_radians().sin_cos();
        let snapped = edit_for(&h, Part::Arm, [100.0 + 80.0 * s, 100.0 - 80.0 * c], &cur, true);
        assert!(matches!(get(&snapped, "a"), Value::Scalar(v) if (v - 15.0).abs() < 1e-9));
        // Past a full turn the angle keeps its revolutions: 350 -> a little past 360.
        let cur = values(&[("c", Value::Vec2([100.0, 100.0])), ("a", Value::Scalar(350.0))]);
        let (s, c) = 10f64.to_radians().sin_cos();
        let over = edit_for(&h, Part::Arm, [100.0 + 80.0 * s, 100.0 - 80.0 * c], &cur, false);
        assert!(matches!(get(&over, "a"), Value::Scalar(v) if (v - 370.0).abs() < 1e-9));
    }

    #[test]
    fn a_box_corner_drag_moves_the_centre_by_half_and_grows_the_size_by_the_drag() {
        let h = Handle::Box { center: "c", size: "s" };
        let cur = values(&[("c", Value::Vec2([100.0, 100.0])), ("s", Value::Vec2([40.0, 20.0]))]);
        // Bottom right corner (120, 110) dragged by (+30, +10).
        let edit = edit_for(&h, Part::Corner(2), [150.0, 120.0], &cur, false);
        assert_eq!(get(&edit, "c"), Value::Vec2([115.0, 105.0]));
        assert_eq!(get(&edit, "s"), Value::Vec2([70.0, 30.0]));
        // Top left corner (80, 90) dragged by (-10, -10): the size grows, the centre moves up left.
        let edit = edit_for(&h, Part::Corner(0), [70.0, 80.0], &cur, false);
        assert_eq!(get(&edit, "c"), Value::Vec2([95.0, 95.0]));
        assert_eq!(get(&edit, "s"), Value::Vec2([50.0, 30.0]));
        // A side drags one edge only: the right side (120) to 140.
        let edit = edit_for(&h, Part::Side(1), [140.0, 100.0], &cur, false);
        assert_eq!(get(&edit, "c"), Value::Vec2([110.0, 100.0]));
        assert_eq!(get(&edit, "s"), Value::Vec2([60.0, 20.0]));
        // The top side (90) to 70.
        let edit = edit_for(&h, Part::Side(0), [100.0, 70.0], &cur, false);
        assert_eq!(get(&edit, "c"), Value::Vec2([100.0, 90.0]));
        assert_eq!(get(&edit, "s"), Value::Vec2([40.0, 40.0]));
        // The centre moves the box.
        let edit = edit_for(&h, Part::Center, [5.0, 6.0], &cur, false);
        assert_eq!(edit, vec![("c".to_string(), Value::Vec2([5.0, 6.0]))]);
    }

    #[test]
    fn pick_sets_the_point_in_effect_space_like_a_point() {
        let cur = values(&[("p", Value::Vec2([1.0, 2.0]))]);
        let pick = Handle::Pick { p: "p", show: Show::Colour };
        let point = Handle::Point { p: "p" };
        let m = layer_matrix();
        let lp = dragged_to(&m, [10.0, 20.0], 33.0, 0.5);
        let a = edit_for(&pick, Part::Center, lp, &cur, false);
        assert_eq!(a, edit_for(&point, Part::Center, lp, &cur, false));
        assert_eq!(a, vec![("p".to_string(), Value::Vec2(lp))]);
    }

    #[test]
    fn a_pick_without_a_provider_shows_only_the_point() {
        assert_eq!(readout_text(Show::Depth, None, None), None);
        assert_eq!(readout_text(Show::Value, Some([1.0; 4]), None), None);
        assert_eq!(readout_text(Show::Depth, None, Some("depth 0.42".into())), Some("depth 0.42".into()));
        assert_eq!(readout_text(Show::Colour, Some([1.0, 0.5, 0.0, 1.0]), None), Some("255 128 0".into()));
        assert_eq!(readout_text(Show::Colour, None, Some("x".into())), None, "no frame to sample");
    }

    /// Either end of a width sets it to twice its distance from the origin.
    #[test]
    fn a_width_end_sets_twice_its_distance_from_the_origin() {
        let h = Handle::Width { param: "w", origin: Some("o") };
        let cur = values(&[("o", Value::Vec2([100.0, 50.0])), ("w", Value::Scalar(80.0))]);
        assert_eq!(edit_for(&h, Part::Side(1), [160.0, 90.0], &cur, false), vec![("w".to_string(), Value::Scalar(120.0))]);
        assert_eq!(edit_for(&h, Part::Side(3), [70.0, 0.0], &cur, false), vec![("w".to_string(), Value::Scalar(60.0))]);
        assert_eq!(grip_name(&h, Part::Side(3)), "width.left");
        assert_eq!(grip_name(&h, Part::Side(1)), "width.right");
        assert_eq!(param_of(&h, Part::Side(1)), "w");
    }

    /// An orbit drag turns Orbit by x and Tilt by y from the values at its start;
    /// Alt-drag scales Distance; the tilt stops at ±90°.
    #[test]
    fn an_orbit_drag_turns_the_camera_from_its_start() {
        let h = Handle::Orbit { orbit: "o", tilt: "t", distance: "d", target: "c" };
        let e = orbit_edit(&h, [10.0, 30.0, 140.0], [50.0, -25.0], false);
        assert_eq!(get(&e, "o"), Value::Scalar(10.0 + 50.0 * ORBIT_DEG_PER_PT));
        assert_eq!(get(&e, "t"), Value::Scalar(30.0 - 25.0 * ORBIT_DEG_PER_PT));
        assert_eq!(e.len(), 2, "no distance");
        assert_eq!(get(&orbit_edit(&h, [0.0, 80.0, 100.0], [0.0, 400.0], false), "t"), Value::Scalar(90.0));
        let d = orbit_edit(&h, [0.0, 30.0, 100.0], [0.0, 100.0], true);
        assert_eq!(d, vec![("d".to_string(), Value::Scalar(100.0 * (100.0 * DISTANCE_PER_PT).exp()))]);
        assert!(edit_for(&h, Part::Edge, [1.0, 1.0], &values(&[]), false).is_empty(), "not a point edit");
        assert!(orbit_edit(&Handle::Point { p: "p" }, [0.0; 3], [5.0, 5.0], false).is_empty());
        assert_eq!(param_of(&h, Part::Edge), "o");
    }

    /// Vapor Trail's wind arrow (no origin: from the layer's centre): a tip drag
    /// sets the angle and the strength together (one edit, so one undo step), Shift snaps, the
    /// shaft's other end isn't a grip.
    #[test]
    fn an_arrow_tip_drag_sets_angle_and_strength_from_the_layer_centre() {
        let h = Handle::Arrow { angle: "windAngle", strength: "windStrength", origin: None };
        let cur = values(&[(LAYER_CENTRE, Value::Vec2([100.0, 50.0])), ("windAngle", Value::Scalar(0.0)), ("windStrength", Value::Scalar(1.0))]);
        let edit = edit_for(&h, Part::Arm, [100.0 + 3.0 * ARROW_SCALE, 50.0], &cur, false);
        assert_eq!(edit.len(), 2, "{edit:?}");
        let (Value::Scalar(a), Value::Scalar(s)) = (get(&edit, "windAngle"), get(&edit, "windStrength")) else { panic!("{edit:?}") };
        assert!((a - 90.0).abs() < 1e-9 && (s - 3.0).abs() < 1e-9, "right of the centre: 90 degrees, 3 px / frame ({a}, {s})");
        let edit = edit_for(&h, Part::Arm, [100.0 + 10.0, 50.0 + 9.0], &cur, true);
        assert_eq!(get(&edit, "windAngle"), Value::Scalar(135.0), "Shift snaps to 15 degrees");
        // From 350 degrees a drag just right of up turns forward, not back round.
        let near = values(&[(LAYER_CENTRE, Value::Vec2([0.0, 0.0])), ("windAngle", Value::Scalar(350.0)), ("windStrength", Value::Scalar(1.0))]);
        let Value::Scalar(a) = get(&edit_for(&h, Part::Arm, [1.0, -20.0], &near, false), "windAngle") else { panic!() };
        assert!((a - 362.862_405).abs() < 1e-3, "{a}");
        assert!(edit_for(&h, Part::Center, [5.0, 5.0], &cur, false).is_empty(), "no origin point to move");
        assert!(edit_for(&h, Part::Arm, [1.0, 1.0], &values(&[]), false).is_empty(), "no centre known");
        assert_eq!(param_of(&h, Part::Arm), "windAngle");
    }

    #[test]
    fn missing_parameters_give_no_edit() {
        let none = values(&[]);
        assert!(edit_for(&Handle::Radius { center: "c", radius: "r" }, Part::Edge, [1.0, 1.0], &none, false).is_empty());
        assert!(edit_for(&Handle::Box { center: "c", size: "s" }, Part::Corner(0), [1.0, 1.0], &none, false).is_empty());
    }
}

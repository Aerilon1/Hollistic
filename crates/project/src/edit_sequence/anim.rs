//! Hollistic (In / Out animations): CapCut-style presets on a clip's edges.
//!
//! A clip's [`ClipMeta::anim_in`] / [`ClipMeta::anim_out`] names a preset ([`PRESETS`]) and a
//! length. Like fades and transitions they are baked by [`sync`](super::sync): every bake removes
//! what the last one wrote and writes the animation again from the clip's own (hand-made) curve,
//! so the animation follows trims, moves and splits, and "None" (clearing the field) removes it
//! exactly.
//!
//! - **Relative to the clip's look.** An In animation keys each property it moves at the clip's
//!   in point with its own value there changed by the preset (Position + 6 % of the frame, Scale
//!   × 0.85, Opacity × 0…) and at the in point + length with its own value there, so motion the
//!   clip already has (a slow push-in on Scale across the clip) continues unchanged afterwards.
//!   An Out animation is the mirror at the out point. The key at the far end is placed on the
//!   clip's curve without changing it ([`insert_on_curve`]: exact for linear, hold and temporal
//!   Bezier segments; spatial segments keep their timing along the path).
//! - **Keys the user made** where an animation needs a key (a push-in's first key at the in
//!   point) are borrowed: the bake records the user's key in [`Baked::hand`] and puts it back
//!   before the next bake (unless the user changed it since, then it is theirs).
//! - **Effects**: Blur In keys a Gaussian Blur and the wipes a Linear Wipe, made and removed by
//!   the transition effect bake (`fx::bake_fx`, tracked in [`ClipMeta::baked_fx`]).
//! - Distances come from the comp size, so a preset looks the same at any resolution.
//!
//! What is rough: a key of the user's strictly inside an animation's span stays and the
//! animation passes through it; a curved motion path split by the rest key keeps its timing
//! but not exactly its shape; a parented layer moves in its parent's space.

use super::fx::{GAUSSIAN_BLUR, LINEAR_WIPE, Op, POSITION, ROTATION, SCALE};
use super::*;

/// The preset id that means "no animation" (removes one).
pub const NONE: &str = "none";

/// The longest In or Out animation (seconds): long wipes draw charts.
pub const MAX_LEN_S: f64 = 600.0;
/// The largest wipe feather (layer pixels).
pub const MAX_FEATHER: f64 = 2000.0;

/// An In or Out animation on a clip edge.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EdgeAnim {
    /// The preset id ([`PRESETS`]); an unknown id bakes nothing.
    pub preset: String,
    /// Length in comp time (clamped to the clip when baked; In and Out share a short clip).
    #[serde(default)]
    pub len: Tick,
    /// The wipes' soft edge in layer pixels (`None`: the preset's, from the comp size).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub feather: Option<f64>,
}

/// Which edge of a clip an animation is on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Edge {
    In,
    Out,
}

impl Edge {
    pub const ALL: [Edge; 2] = [Edge::In, Edge::Out];
    pub fn id(self) -> &'static str {
        match self {
            Edge::In => "in",
            Edge::Out => "out",
        }
    }
    pub fn from_id(s: &str) -> Option<Edge> {
        Edge::ALL.into_iter().find(|e| e.id().eq_ignore_ascii_case(s))
    }
}

/// One In / Out preset.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InOutPreset {
    pub id: &'static str,
    /// The names on the In and Out tabs.
    pub name_in: &'static str,
    pub name_out: &'static str,
    /// A short tile label (the UI adds [`InOutPreset::arrow`]).
    pub label: &'static str,
    /// What it does, for agents and tooltips (In; Out is its mirror).
    pub about: &'static str,
    /// The side a directed preset comes from (In) or goes to (Out).
    pub side: Option<Direction>,
    /// The default length in seconds.
    pub default_s: f64,
    /// The effect it keys, if any.
    pub effect: Option<&'static str>,
    /// Which properties it moves (for agents): `position`, `scale`, `rotation`, `opacity`,
    /// `blur`, `wipe`.
    pub moves: &'static [&'static str],
}

impl InOutPreset {
    pub fn name(&self, edge: Edge) -> &'static str {
        match edge {
            Edge::In => self.name_in,
            Edge::Out => self.name_out,
        }
    }
    /// The arrow of the picture's motion on `edge` (from the left on In moves right; to the left
    /// on Out moves left), empty for undirected presets.
    pub fn arrow(&self, edge: Edge) -> &'static str {
        let Some(side) = self.side else { return "" };
        let toward = match (edge, side) {
            (Edge::Out, d) => d,
            (Edge::In, Direction::Left) => Direction::Right,
            (Edge::In, Direction::Right) => Direction::Left,
            (Edge::In, Direction::Up) => Direction::Down,
            (Edge::In, Direction::Down) => Direction::Up,
        };
        toward.arrow()
    }
}

#[allow(clippy::too_many_arguments)] // a table row
const fn p(
    id: &'static str,
    name_in: &'static str,
    name_out: &'static str,
    label: &'static str,
    about: &'static str,
    side: Option<Direction>,
    default_s: f64,
    effect: Option<&'static str>,
    moves: &'static [&'static str],
) -> InOutPreset {
    InOutPreset { id, name_in, name_out, label, about, side, default_s, effect, moves }
}

const L: Option<Direction> = Some(Direction::Left);
const R: Option<Direction> = Some(Direction::Right);
const T: Option<Direction> = Some(Direction::Up);
const B: Option<Direction> = Some(Direction::Down);
const PO: &[&str] = &["position", "opacity"];

/// Every preset, in the panel's order. `none` first.
pub const PRESETS: &[InOutPreset] = &[
    p(NONE, "None", "None", "None", "No animation: removes the edge's In or Out animation.", None, 0.0, None, &[]),
    p("fade", "Fade In", "Fade Out", "Fade", "Opacity from 0 to the clip's own opacity.", None, 0.6, None, &["opacity"]),
    p(
        "slideFade.left",
        "Slide + Fade from Left",
        "Slide + Fade to Left",
        "Slide + Fade",
        "A short slide (6 % of the frame width) from the left, fading in.",
        L,
        0.6,
        None,
        PO,
    ),
    p(
        "slideFade.right",
        "Slide + Fade from Right",
        "Slide + Fade to Right",
        "Slide + Fade",
        "A short slide (6 % of the frame width) from the right, fading in.",
        R,
        0.6,
        None,
        PO,
    ),
    p(
        "slideFade.top",
        "Slide + Fade from Top",
        "Slide + Fade to Top",
        "Slide + Fade",
        "A short slide (6 % of the frame height) down from above, fading in.",
        T,
        0.6,
        None,
        PO,
    ),
    p(
        "slideFade.bottom",
        "Slide + Fade from Bottom",
        "Slide + Fade to Bottom",
        "Slide + Fade",
        "A short slide (6 % of the frame height) up from below, fading in.",
        B,
        0.6,
        None,
        PO,
    ),
    p("slide.left", "Slide from Left", "Slide to Left", "Slide", "Slides in from beyond the frame's left edge, no fade.", L, 0.7, None, &["position"]),
    p("slide.right", "Slide from Right", "Slide to Right", "Slide", "Slides in from beyond the frame's right edge, no fade.", R, 0.7, None, &["position"]),
    p("slide.top", "Slide from Top", "Slide to Top", "Slide", "Slides in from beyond the frame's top edge, no fade.", T, 0.7, None, &["position"]),
    p("slide.bottom", "Slide from Bottom", "Slide to Bottom", "Slide", "Slides in from beyond the frame's bottom edge, no fade.", B, 0.7, None, &["position"]),
    p(
        "zoomIn",
        "Zoom In",
        "Zoom In",
        "Zoom In",
        "Grows into place from 85 % scale, fading in (Out: grows to 115 % while fading out).",
        None,
        0.6,
        None,
        &["scale", "opacity"],
    ),
    p(
        "zoomOut",
        "Zoom Out",
        "Zoom Out",
        "Zoom Out",
        "Shrinks into place from 115 % scale, fading in (Out: shrinks to 85 % while fading out).",
        None,
        0.6,
        None,
        &["scale", "opacity"],
    ),
    p(
        "pop",
        "Pop",
        "Pop",
        "Pop",
        "Springs up from 50 % scale past its size and settles (Out: a little swell, then shrinks away).",
        None,
        0.5,
        None,
        &["scale", "opacity"],
    ),
    p(
        "rise",
        "Rise",
        "Rise",
        "Rise",
        "Rises a little from below (5 % of the frame height) while growing from 96 % and fading in (Out: rises away).",
        None,
        0.7,
        None,
        &["position", "scale", "opacity"],
    ),
    p("drop", "Drop", "Drop", "Drop", "Drops in from above (8 % of the frame height), fading in (Out: falls away).", None, 0.6, None, PO),
    p(
        "spin",
        "Spin",
        "Spin",
        "Spin",
        "Turns in from -15 degrees while growing from 70 % and fading in (Out: turns away to +15 degrees).",
        None,
        0.6,
        None,
        &["rotation", "scale", "opacity"],
    ),
    p("blur", "Blur In", "Blur Out", "Blur", "Comes into focus from a Gaussian blur while fading in.", None, 0.8, Some(GAUSSIAN_BLUR), &["blur", "opacity"]),
    p(
        "wipe.left",
        "Wipe from Left",
        "Wipe to Left",
        "Wipe",
        "A clean linear reveal across the clip's own picture, starting at its left edge (draws charts; any length).",
        L,
        1.0,
        Some(LINEAR_WIPE),
        &["wipe"],
    ),
    p(
        "wipe.right",
        "Wipe from Right",
        "Wipe to Right",
        "Wipe",
        "A clean linear reveal across the clip's own picture, starting at its right edge.",
        R,
        1.0,
        Some(LINEAR_WIPE),
        &["wipe"],
    ),
    p(
        "wipe.top",
        "Wipe from Top",
        "Wipe to Top",
        "Wipe",
        "A clean linear reveal across the clip's own picture, starting at its top edge.",
        T,
        1.0,
        Some(LINEAR_WIPE),
        &["wipe"],
    ),
    p(
        "wipe.bottom",
        "Wipe from Bottom",
        "Wipe to Bottom",
        "Wipe",
        "A clean linear reveal across the clip's own picture, starting at its bottom edge (grows bars).",
        B,
        1.0,
        Some(LINEAR_WIPE),
        &["wipe"],
    ),
];

/// The preset `id` (any case).
pub fn preset(id: &str) -> Option<&'static InOutPreset> {
    PRESETS.iter().find(|p| p.id.eq_ignore_ascii_case(id))
}

/// The Transform paths a title style keys ([`ClipMeta::style_in`]).
const STYLE_PATHS: [&str; 3] = ["transform/opacity", "transform/scale", "transform/position"];

/// Remove the style's own entrance (In: its Opacity, Scale and Position keys up to
/// [`ClipMeta::style_in`]) or fade-out (Out: its Opacity keys from [`ClipMeta::style_out`]) from a
/// styled title part and clear the mark, so an In / Out animation runs from the part's resting
/// look and every linked part (text and box) moves as one. A property left without keys keeps the
/// value it rested at. Returns whether the part had that edge marked. Keys at those times that
/// were made after the title (a nudge at the playhead) go too; a clip whose keys were retimed
/// (Time Stretch) can lose a key of its own there.
pub fn drop_style_edge(l: &mut Layer, edge: Edge) -> bool {
    let Some(m) = l.clip.as_mut() else { return false };
    let mark = match edge {
        Edge::In => m.style_in.take(),
        Edge::Out => m.style_out.take(),
    };
    let Some(at) = mark else { return false };
    let paths: &[&str] = if edge == Edge::In { &STYLE_PATHS } else { &STYLE_PATHS[..1] };
    for path in paths {
        let Some(p) = l.props.prop_mut(path) else { continue };
        let gone = |k: &Keyframe| if edge == Edge::In { k.time <= at } else { k.time >= at };
        // The key at the edge's resting end: the last of the entrance, the first of the exit.
        let rest = match edge {
            Edge::In => p.keys.iter().rfind(|k| gone(k)),
            Edge::Out => p.keys.iter().find(|k| gone(k)),
        }
        .map(|k| k.value.clone());
        p.keys.retain(|k| !gone(k));
        if p.keys.is_empty()
            && let Some(v) = rest
        {
            p.value = v;
        }
    }
    true
}

// Eases (CSS cubic-bezier x1, y1, x2, y2) of an In animation: from the changed value to the
// clip's own. An Out animation runs them backwards in time ([`reversed`]), so ease-out becomes
// ease-in.
/// Movement and scale: ease-out (quart).
const MOTION: [f64; 4] = [0.25, 1.0, 0.5, 1.0];
/// Opacity and blur: ease-out (cubic).
const FADE: [f64; 4] = [0.33, 1.0, 0.68, 1.0];
/// A slide from off the frame: a strong ease-out (expo).
const FAR: [f64; 4] = [0.16, 1.0, 0.3, 1.0];
/// Pop's scale: overshoots (back).
const BACK: [f64; 4] = [0.34, 1.56, 0.64, 1.0];
/// Pop's opacity: in by the first third.
const QUICK: [f64; 4] = [0.0, 0.0, 0.2, 1.0];
/// A wipe: even, eased at both ends (a drawn line keeps its pace).
const WIPE: [f64; 4] = [0.37, 0.0, 0.63, 1.0];

/// The bezier of a ramp run backwards in time.
pub(super) fn reversed(b: [f64; 4]) -> [f64; 4] {
    [1.0 - b[2], 1.0 - b[3], 1.0 - b[0], 1.0 - b[1]]
}

/// One thing a preset animates.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum Part {
    /// A Transform property changed by `by` ([`Op::Add`]: comp pixels or degrees; [`Op::Mul`]: factors).
    Move { path: &'static str, op: Op, by: [f64; 3], bz: [f64; 4] },
    /// Position from just beyond the frame edge on `side`.
    OffFrame { side: Direction, bz: [f64; 4] },
    /// An effect's parameter from `off` (at the edge) to `rest`.
    Effect { effect: &'static str, statics: Vec<(&'static str, Value)>, param: &'static str, off: f64, rest: f64, bz: [f64; 4] },
}

const OPACITY_MUL: [f64; 3] = [0.0, 0.0, 0.0];

fn fade(bz: [f64; 4]) -> Part {
    Part::Move { path: OPACITY, op: Op::Mul, by: OPACITY_MUL, bz }
}

fn scale(k: f64, bz: [f64; 4]) -> Part {
    Part::Move { path: SCALE, op: Op::Mul, by: [k, k, 1.0], bz }
}

fn shift(d: [f64; 2], bz: [f64; 4]) -> Part {
    Part::Move { path: POSITION, op: Op::Add, by: [d[0], d[1], 0.0], bz }
}

/// The Linear Wipe angle that reveals a picture from `side` (the wipe clears from the opposite
/// side: 270° clears from the right, so the picture grows from the left).
pub fn wipe_reveal_angle(side: Direction) -> f64 {
    match side {
        Direction::Left => 270.0,
        Direction::Right => 90.0,
        Direction::Up => 0.0,
        Direction::Down => 180.0,
    }
}

/// What preset `id` animates on `edge` of a clip in a `w` × `h` comp (in the In sense: the
/// values at the clip's edge; the bake mirrors them in time for Out).
pub(super) fn parts(id: &str, edge: Edge, w: f64, h: f64, feather: Option<f64>) -> Vec<Part> {
    let k = w.min(h).max(1.0) / 1080.0;
    let out = edge == Edge::Out;
    let unit = |d: Direction| d.unit();
    let short = |d: Direction| {
        let u = unit(d);
        [u[0] * 0.06 * w, u[1] * 0.06 * h]
    };
    let Some(pr) = preset(id) else { return vec![] };
    match (pr.id, pr.side) {
        ("fade", _) => vec![fade(FADE)],
        (id, Some(side)) if id.starts_with("slideFade.") => vec![shift(short(side), MOTION), fade(FADE)],
        (id, Some(side)) if id.starts_with("slide.") => vec![Part::OffFrame { side, bz: FAR }],
        (id, Some(side)) if id.starts_with("wipe.") => {
            let feather = feather.filter(|f| f.is_finite()).map_or(24.0 * k, |f| f.clamp(0.0, MAX_FEATHER));
            vec![Part::Effect {
                effect: LINEAR_WIPE,
                statics: vec![("angle", Value::Scalar(wipe_reveal_angle(side))), ("feather", Value::Scalar(feather))],
                param: "completion",
                off: 100.0,
                rest: 0.0,
                bz: WIPE,
            }]
        }
        ("zoomIn", _) => vec![scale(if out { 1.15 } else { 0.85 }, MOTION), fade(FADE)],
        ("zoomOut", _) => vec![scale(if out { 0.85 } else { 1.15 }, MOTION), fade(FADE)],
        ("pop", _) => vec![scale(0.5, BACK), fade(QUICK)],
        ("rise", _) => vec![shift([0.0, if out { -0.05 } else { 0.05 } * h], MOTION), scale(0.96, MOTION), fade(FADE)],
        ("drop", _) => vec![shift([0.0, if out { 0.08 } else { -0.08 } * h], MOTION), fade(FADE)],
        ("spin", _) => {
            vec![Part::Move { path: ROTATION, op: Op::Add, by: [if out { 15.0 } else { -15.0 }, 0.0, 0.0], bz: MOTION }, scale(0.7, MOTION), fade(FADE)]
        }
        ("blur", _) => vec![
            Part::Effect { effect: GAUSSIAN_BLUR, statics: vec![("repeatEdge", Value::Bool(false))], param: "blurriness", off: 30.0 * k, rest: 0.0, bz: FADE },
            fade(FADE),
        ],
        _ => vec![],
    }
}

/// An animation of clip `l` to bake: its edge, parts and span `[a, b)` in comp time.
pub(super) struct Span {
    pub edge: Edge,
    pub parts: Vec<Part>,
    pub a: Tick,
    pub b: Tick,
}

impl Span {
    /// (time of the changed value, time of the clip's own value), comp time.
    pub fn ends(&self) -> (Tick, Tick) {
        match self.edge {
            Edge::In => (self.a, self.b),
            Edge::Out => (self.b, self.a),
        }
    }
    /// The bezier from `a` to `b` of an In-sense ease.
    pub fn bz(&self, bz: [f64; 4]) -> [f64; 4] {
        match self.edge {
            Edge::In => bz,
            Edge::Out => reversed(bz),
        }
    }
}

/// Clip `l`'s In and Out animations, their lengths fitted to the clip (sharing it in proportion
/// when together longer, as fades do). Only a clip with a picture animates.
pub(super) fn spans(l: &Layer, w: f64, h: f64) -> Vec<Span> {
    let Some(c) = l.clip.as_ref().filter(|c| c.video.is_some()) else { return vec![] };
    let dur = l.out_point - l.in_point;
    if dur <= Tick::ZERO {
        return vec![];
    }
    let len = |a: &Option<EdgeAnim>| a.as_ref().filter(|a| a.preset != NONE && preset(&a.preset).is_some()).map_or(Tick::ZERO, |a| a.len.max(Tick::ZERO));
    let (mut li, mut lo) = (len(&c.anim_in), len(&c.anim_out));
    if li.0.saturating_add(lo.0) > dur.0 {
        let total = li.0 as f64 + lo.0 as f64;
        li = Tick((li.0 as f64 * dur.0 as f64 / total) as i64);
        lo = dur - li;
    }
    let mut v = vec![];
    if let Some(a) = c.anim_in.as_ref().filter(|_| li > Tick::ZERO) {
        v.push(Span { edge: Edge::In, parts: parts(&a.preset, Edge::In, w, h, a.feather), a: l.in_point, b: l.in_point + li });
    }
    if let Some(a) = c.anim_out.as_ref().filter(|_| lo > Tick::ZERO) {
        v.push(Span { edge: Edge::Out, parts: parts(&a.preset, Edge::Out, w, h, a.feather), a: l.out_point - lo, b: l.out_point });
    }
    v
}

/// The effect ramps clip `l`'s animations want: (effect, statics, param, [(comp time, value)], bezier).
pub(super) type FxRamp = (&'static str, Vec<(&'static str, Value)>, &'static str, Vec<(Tick, f64)>, [f64; 4]);

pub(super) fn fx_ramps(l: &Layer, w: f64, h: f64) -> Vec<FxRamp> {
    let mut v = vec![];
    for s in spans(l, w, h) {
        for part in &s.parts {
            if let Part::Effect { effect, statics, param, off, rest, bz } = part {
                let (va, vb) = if s.edge == Edge::In { (*off, *rest) } else { (*rest, *off) };
                v.push((*effect, statics.clone(), *param, vec![(s.a, va), (s.b, vb)], s.bz(*bz)));
            }
        }
    }
    v
}

fn secs(t: Tick) -> f64 {
    t.0 as f64 / TICKS_PER_SECOND as f64
}

/// The comp-pixel offset that puts the clip just beyond the frame edge on `side` (at least a
/// whole frame, so a clip whose size isn't known still leaves the frame), measured from its
/// Position, Anchor Point and Scale at layer time `t` (rotation ignored).
fn off_frame(l: &Layer, t: Tick, side: Direction, w: f64, h: f64) -> [f64; 2] {
    let pos = position_at(l, t);
    let anchor = l.props.prop("transform/anchor").map(|p| p.value_at(t).as_vec3()).unwrap_or([w / 2.0, h / 2.0, 0.0]);
    let sc = l.props.prop(SCALE).map(|p| p.value_at(t).as_vec3()).unwrap_or([100.0; 3]);
    let half = reframe_half(l, t, [anchor[0], anchor[1]]).unwrap_or([anchor[0], anchor[1]]);
    let half = [(half[0] * sc[0] / 100.0).abs(), (half[1] * sc[1] / 100.0).abs()];
    let fin = |v: f64, fallback: f64| if v.is_finite() { v } else { fallback };
    let margin = 2.0;
    match side {
        Direction::Left => [-fin((pos[0] + half[0] + margin).max(w), w), 0.0],
        Direction::Right => [fin((w - pos[0] + half[0] + margin).max(w), w), 0.0],
        Direction::Up => [0.0, -fin((pos[1] + half[1] + margin).max(h), h)],
        Direction::Down => [0.0, fin((h - pos[1] + half[1] + margin).max(h), h)],
    }
}

/// The half size (layer pixels) of what an enabled Auto Reframe keeps
/// at layer time `t`: its target aspect's window around the layer centre (`anchor`, where Auto
/// Reframe puts it), as `effectcraft_effects::autoreframe::kept` crops. A slide measured from the
/// whole 16:9 layer started that far beyond the frame, so a reframed clip's Slide from Left showed
/// nothing for its first fifth and then rushed in.
fn reframe_half(l: &Layer, t: Tick, anchor: [f64; 2]) -> Option<[f64; 2]> {
    // `effectcraft_effects::autoreframe::{ID, ASPECTS}`.
    const AUTO_REFRAME: &str = "ec.distort.autoreframe";
    const RATIOS: [f64; 5] = [9.0 / 16.0, 1.0, 4.0 / 5.0, 16.0 / 9.0, 4.0 / 3.0];
    let g = l.props.group("effects")?.groups().find(|g| g.enabled && g.match_id == AUTO_REFRAME)?;
    let aspect = *RATIOS.get(g.prop("aspect").map_or(0, |p| p.value_at(t).as_enum()) as usize).unwrap_or(&(9.0 / 16.0));
    let [ax, ay] = [anchor[0].abs(), anchor[1].abs()];
    Some([ax.min(ay * aspect), ay.min(ax / aspect)])
}

/// Position at layer time `t` (separated dimensions too).
fn position_at(l: &Layer, t: Tick) -> [f64; 2] {
    if let (Some(x), Some(y)) = (l.props.prop("transform/positionX"), l.props.prop("transform/positionY")) {
        return [x.value_at(t).as_vec3()[0], y.value_at(t).as_vec3()[0]];
    }
    let p = l.props.prop(POSITION).map(|p| p.value_at(t).as_vec3()).unwrap_or([0.0; 3]);
    [p[0], p[1]]
}

/// One animated segment of a property: the key with the changed value and the key with the
/// clip's own value, in layer time (as `fx::ramp_keys_bz` makes them).
struct Seg {
    off: Keyframe,
    rest: Keyframe,
}

/// Bake clip `l`'s In / Out animations into its Transform keys, from its hand-made curve (the
/// last bake's keys already removed and borrowed keys put back). Returns what was written.
pub(super) fn bake_keys(l: &mut Layer, w: f64, h: f64) -> Vec<Baked> {
    let spans = spans(l, w, h);
    if spans.is_empty() {
        return vec![];
    }
    let separated = l.props.prop("transform/positionX").is_some() && l.props.prop("transform/positionY").is_some();
    // (path, segments) from the hand-made curve.
    let mut plan: Vec<(&'static str, Vec<Seg>)> = vec![];
    let mut add = |path: &'static str, seg: Seg| match plan.iter_mut().find(|(p, _)| *p == path) {
        Some((_, v)) => v.push(seg),
        None => plan.push((path, vec![seg])),
    };
    for s in &spans {
        let (t_off, t_rest) = s.ends();
        let (lo, lr) = (l.layer_time(t_off), l.layer_time(t_rest));
        if lo == lr {
            continue;
        }
        for part in &s.parts {
            let moves: Vec<(&'static str, Op, [f64; 3], [f64; 4])> = match part {
                Part::Move { path, op, by, bz } if *path == POSITION && separated => {
                    vec![("transform/positionX", *op, [by[0], 0.0, 0.0], *bz), ("transform/positionY", *op, [by[1], 0.0, 0.0], *bz)]
                }
                Part::Move { path, op, by, bz } => vec![(*path, *op, *by, *bz)],
                Part::OffFrame { side, bz } => {
                    let d = off_frame(l, lr, *side, w, h);
                    if separated {
                        vec![("transform/positionX", Op::Add, [d[0], 0.0, 0.0], *bz), ("transform/positionY", Op::Add, [d[1], 0.0, 0.0], *bz)]
                    } else {
                        vec![(POSITION, Op::Add, [d[0], d[1], 0.0], *bz)]
                    }
                }
                Part::Effect { .. } => vec![],
            };
            for (path, op, by, bz) in moves {
                let Some(p) = l.props.prop(path).filter(|p| !p.static_only && p.value.interpolates()) else { continue };
                let v_off = fx::offset(p.value_at(lo), by, op);
                let v_rest = p.value_at(lr);
                let (va, vb) = if s.edge == Edge::In { (v_off, v_rest) } else { (v_rest, v_off) };
                let keys = fx::ramp_keys_bz(l, s.a, s.b, va, vb, s.bz(bz), path == POSITION);
                let (Some(k0), Some(k1)) = (keys.first(), keys.get(1)) else { continue };
                let (off, rest) = if k0.time == lo { (k0.clone(), k1.clone()) } else { (k1.clone(), k0.clone()) };
                add(path, Seg { off, rest });
            }
        }
    }
    let mut baked = vec![];
    for (path, segs) in plan {
        let Some(p) = l.props.prop_mut(path) else { continue };
        let spatial = p.spatial;
        let still = p.value.clone();
        let hand = p.keys.clone();
        let mut work = hand.clone();
        // The clip's own value at the rest ends, as keys on its curve.
        let mut rests: Vec<Tick> = segs.iter().map(|s| s.rest.time).collect();
        rests.sort();
        for t in rests {
            insert_on_curve(&mut work, t, spatial, &still);
        }
        for s in &segs {
            overlay(&mut work, s, spatial);
        }
        for k in &work {
            match hand.iter().find(|h| h.time == k.time) {
                Some(h) if h == k => {}
                Some(h) => baked.push(Baked { path: path.into(), time: k.time, value: Some(k.value.clone()), hand: Some(h.clone()) }),
                None => baked.push(Baked { path: path.into(), time: k.time, value: Some(k.value.clone()), hand: None }),
            }
        }
        p.keys = work;
    }
    baked
}

/// The effective spatial tangents of every key, stored: the keys around a new one keep their
/// path when their neighbours change.
fn freeze_spatial(keys: &mut [Keyframe], idx: &[usize]) {
    let t: Vec<(usize, ([f64; 3], [f64; 3]))> =
        idx.iter().filter(|&&i| i < keys.len()).map(|&i| (i, effectcraft_keyframe::spatial_tangents(keys, i))).collect();
    for (i, (tin, tout)) in t {
        if let Some(k) = keys.get_mut(i)
            && k.spatial_auto
        {
            k.spatial_auto = false;
            k.spatial_in = tin;
            k.spatial_out = tout;
        }
    }
}

/// Auto-Bezier and continuous keys take their eases from their neighbours: store what they show
/// now, so a new neighbour doesn't change their curve.
fn freeze_temporal(keys: &mut [Keyframe], idx: &[usize], spatial: bool) {
    let mut fixed: Vec<(usize, Vec<Ease>, Vec<Ease>)> = vec![];
    for &i in idx {
        let Some(k) = keys.get(i) else { continue };
        if !(k.auto_bezier || k.continuous) {
            continue;
        }
        let dims = if spatial && matches!(k.value, Value::Vec2(_) | Value::Vec3(_)) { 1 } else { k.value.dims().max(1) };
        let side = |out: bool| (0..dims).filter_map(|d| effectcraft_keyframe::side_ease(keys, i, d, spatial, out)).collect::<Vec<Ease>>();
        fixed.push((i, side(false), side(true)));
    }
    for (i, ein, eout) in fixed {
        if let Some(k) = keys.get_mut(i) {
            k.auto_bezier = false;
            k.continuous = false;
            if k.in_interp == Interp::Bezier && !ein.is_empty() {
                k.in_ease = ein;
            }
            if k.out_interp == Interp::Bezier && !eout.is_empty() {
                k.out_ease = eout;
            }
        }
    }
}

fn bez(p: [f64; 4], u: f64) -> f64 {
    let v = 1.0 - u;
    v * v * v * p[0] + 3.0 * v * v * u * p[1] + 3.0 * v * u * u * p[2] + u * u * u * p[3]
}

/// u where the (monotone) time bezier `x` reaches `t`.
fn solve(x: [f64; 4], t: f64) -> f64 {
    let (mut lo, mut hi) = (0.0f64, 1.0f64);
    for _ in 0..64 {
        let mid = 0.5 * (lo + hi);
        if bez(x, mid) < t {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// The four eases of a temporal Bezier segment cut at time fraction `f`: (first key's out, new
/// key's in, new key's out, second key's in). `v0` → `v3` over `dur` seconds with eases `eo`,
/// `ei` (as `effectcraft_keyframe::segment_value` evaluates it).
fn split_eases(v0: f64, v3: f64, eo: Ease, ei: Ease, dur: f64, f: f64) -> [Ease; 4] {
    let (i0, i1) = (eo.influence.clamp(0.0, 1.0), ei.influence.clamp(0.0, 1.0));
    let px = [0.0, i0, 1.0 - i1, 1.0];
    let pv = [v0, v0 + eo.speed * i0 * dur, v3 - ei.speed * i1 * dur, v3];
    let u = solve(px, f);
    let lerp = |a: f64, b: f64| a + (b - a) * u;
    let pt = |p: [f64; 4]| {
        let (q0, q1, q2) = (lerp(p[0], p[1]), lerp(p[1], p[2]), lerp(p[2], p[3]));
        let (r0, r1) = (lerp(q0, q1), lerp(q1, q2));
        (q0, r0, lerp(r0, r1), r1, q2)
    };
    let (qx0, rx0, mx, rx1, qx2) = pt(px);
    let (qv0, rv0, mv, rv1, qv2) = pt(pv);
    // A handle (from, to) on a part `frac` of the segment long; a handle of no length keeps the
    // speed the segment had there.
    let ease = |dx: f64, dv: f64, frac: f64, fallback: f64| {
        if frac <= 1e-9 {
            return Ease { speed: fallback, influence: 1.0 / 6.0 };
        }
        let speed = if dx.abs() > 1e-12 { dv / (dx * dur) } else { fallback };
        Ease { speed: if speed.is_finite() { speed } else { fallback }, influence: (dx.abs() / frac).clamp(0.0, 1.0) }
    };
    // The speed at the cut (for handles that vanish there).
    let mid_speed = if (rx1 - rx0).abs() > 1e-12 { (rv1 - rv0) / ((rx1 - rx0) * dur) } else { (v3 - v0) / dur.max(1e-12) };
    let (fl, fr) = (mx, 1.0 - mx);
    [
        ease(qx0, qv0 - pv[0], fl, eo.speed),
        ease(mx - rx0, mv - rv0, fl, mid_speed),
        ease(rx1 - mx, rv1 - mv, fr, mid_speed),
        ease(1.0 - qx2, pv[3] - qv2, fr, ei.speed),
    ]
}

/// Put a key at layer time `t` on the curve `keys` make, without changing it (see the module
/// docs); `still` is its value without keys. Nothing happens when a key is there already.
fn insert_on_curve(keys: &mut Vec<Keyframe>, t: Tick, spatial: bool, still: &Value) {
    let i = keys.partition_point(|k| k.time < t);
    if keys.get(i).is_some_and(|k| k.time == t) {
        return;
    }
    let active = !keys.iter().any(|k| k.muted);
    // Without keys the property is its static value.
    let value = effectcraft_keyframe::evaluate(keys, t, spatial).unwrap_or_else(|| still.clone());
    let spatial_v = spatial && matches!(value, Value::Vec2(_) | Value::Vec3(_));
    let mut k = Keyframe::new(t, value.clone());
    if spatial_v {
        k.spatial_auto = false;
    }
    if keys.is_empty() {
        keys.push(k);
        return;
    }
    // The neighbours keep their tangents and eases when the new key arrives next to them.
    let around: Vec<usize> = [i.checked_sub(2), i.checked_sub(1), Some(i), Some(i + 1)].into_iter().flatten().collect();
    freeze_temporal(keys, &around, spatial);
    if spatial_v {
        freeze_spatial(keys, &around);
    }
    if i == 0 {
        // Before the first key the curve is flat at its value: hold it there.
        k.out_interp = Interp::Hold;
        keys.insert(0, k);
        return;
    }
    if i >= keys.len() {
        // After the last key it is flat too: the last key's out side must not move it.
        if let Some(a) = keys.last_mut()
            && a.out_interp == Interp::Bezier
        {
            a.out_interp = Interp::Hold;
        }
        keys.push(k);
        return;
    }
    let (a, b) = (i - 1, i);
    let (Some(ka), Some(kb)) = (keys.get(a).cloned(), keys.get(b).cloned()) else { return };
    if ka.out_interp == Interp::Hold || !ka.value.interpolates() || !active {
        k.out_interp = if ka.out_interp == Interp::Hold { Interp::Hold } else { k.out_interp };
        keys.insert(b, k);
        return;
    }
    let (lin_out, lin_in) = (ka.out_interp == Interp::Linear, kb.in_interp != Interp::Bezier);
    if lin_out && lin_in {
        keys.insert(b, k);
        return;
    }
    let dur = secs(kb.time - ka.time).max(1e-12);
    let f = (secs(t - ka.time) / dur).clamp(0.0, 1.0);
    // Per dimension (a spatial value: one, along the path).
    let (v0s, v3s): (Vec<f64>, Vec<f64>) =
        if spatial_v { (vec![0.0], vec![effectcraft_keyframe::spatial_segment_length(keys, a)]) } else { (ka.value.components(), kb.value.components()) };
    if v0s.is_empty() || v0s.len() != v3s.len() {
        keys.insert(b, k);
        return;
    }
    let mut sides: [Vec<Ease>; 4] = Default::default();
    for d in 0..v0s.len() {
        let dv = v3s[d] - v0s[d];
        let linear = Ease { speed: dv / dur, influence: effectcraft_keyframe::LINEAR_SIDE_INFLUENCE };
        let eo = if lin_out { linear } else { effectcraft_keyframe::side_ease(keys, a, d, spatial, true).unwrap_or(linear) };
        let ei = if lin_in { linear } else { effectcraft_keyframe::side_ease(keys, b, d, spatial, false).unwrap_or(linear) };
        for (side, e) in sides.iter_mut().zip(split_eases(v0s[d], v3s[d], eo, ei, dur, f)) {
            side.push(e);
        }
    }
    let [a_out, k_in, k_out, b_in] = sides;
    if let Some(ka) = keys.get_mut(a) {
        ka.out_interp = Interp::Bezier;
        ka.out_ease = a_out;
    }
    if let Some(kb) = keys.get_mut(b) {
        kb.in_interp = Interp::Bezier;
        kb.in_ease = b_in;
    }
    k.in_interp = Interp::Bezier;
    k.in_ease = k_in;
    k.out_interp = Interp::Bezier;
    k.out_ease = k_out;
    keys.insert(b, k);
}

/// Write segment `s` over `keys`: the side of its rest key that faces the changed one, and the
/// changed key (a key already there takes its value and that side).
fn overlay(keys: &mut Vec<Keyframe>, s: &Seg, spatial: bool) {
    // The rest key's side that faces the changed key.
    let rest_faces_out = s.rest.time < s.off.time;
    let set_side = |dst: &mut Keyframe, src: &Keyframe, out: bool| {
        if out {
            dst.out_interp = src.out_interp;
            dst.out_ease = src.out_ease.clone();
        } else {
            dst.in_interp = src.in_interp;
            dst.in_ease = src.in_ease.clone();
        }
    };
    let spatial_v = spatial && matches!(s.rest.value, Value::Vec2(_) | Value::Vec3(_));
    // The anim's path is straight: no tangent on the sides that face each other.
    let straight = |keys: &mut Vec<Keyframe>, i: usize, out: bool| {
        if !spatial_v {
            return;
        }
        freeze_spatial(keys, &[i]);
        if let Some(k) = keys.get_mut(i) {
            k.spatial_auto = false;
            if out {
                k.spatial_out = [0.0; 3];
            } else {
                k.spatial_in = [0.0; 3];
            }
        }
    };
    if let Some(i) = effectcraft_keyframe::key_at(keys, s.rest.time) {
        if let Some(k) = keys.get_mut(i) {
            k.auto_bezier = false;
            k.continuous = false;
            set_side(k, &s.rest, rest_faces_out);
        }
        straight(keys, i, rest_faces_out);
    }
    let off_faces_out = !rest_faces_out;
    let i = match effectcraft_keyframe::key_at(keys, s.off.time) {
        Some(i) => {
            if let Some(k) = keys.get_mut(i) {
                k.value = s.off.value.clone();
                k.auto_bezier = false;
                k.continuous = false;
                k.roving = false;
                set_side(k, &s.off, off_faces_out);
            }
            i
        }
        None => {
            let j = keys.partition_point(|k| k.time < s.off.time);
            let around: Vec<usize> = [j.checked_sub(1), Some(j)].into_iter().flatten().collect();
            freeze_temporal(keys, &around, spatial);
            if spatial_v {
                freeze_spatial(keys, &around);
            }
            let mut k = s.off.clone();
            // Its far side faces only what lies beyond the clip's edge: keep that flat.
            if off_faces_out {
                k.in_interp = Interp::Linear;
                k.in_ease.clear();
            } else {
                k.out_interp = Interp::Hold;
                k.out_ease.clear();
            }
            keys.insert(j, k);
            j
        }
    };
    straight(keys, i, off_faces_out);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lin(t: f64, v: f64) -> Keyframe {
        Keyframe::new(Tick::from_seconds_f64(t), Value::Scalar(v))
    }

    fn at(keys: &[Keyframe], t: f64) -> f64 {
        effectcraft_keyframe::evaluate(keys, Tick::from_seconds_f64(t), false).map(|v| v.as_vec3()[0]).unwrap_or(f64::NAN)
    }

    #[test]
    fn a_key_put_on_a_curve_leaves_it_as_it_was() {
        let eased = vec![lin(0.0, 100.0).eased(), lin(4.0, 130.0).eased()];
        let mut half = vec![lin(0.0, 0.0), lin(2.0, 50.0).eased()];
        half[0].out_interp = Interp::Bezier;
        half[0].out_ease = vec![Ease { speed: 80.0, influence: 0.6 }];
        for (name, keys) in
            [("linear", vec![lin(0.0, 100.0), lin(4.0, 130.0)]), ("eased", eased), ("mixed", half), ("held", vec![lin(0.0, 1.0).hold(), lin(3.0, 9.0)])]
        {
            for cut in [0.3, 1.0, 1.7] {
                let mut k = keys.clone();
                insert_on_curve(&mut k, Tick::from_seconds_f64(cut), false, &Value::Scalar(0.0));
                assert_eq!(k.len(), keys.len() + 1, "{name}");
                for i in 0..=80 {
                    let t = i as f64 * 0.05;
                    assert!((at(&keys, t) - at(&k, t)).abs() < 1e-6, "{name} cut {cut} at {t}: {} vs {}", at(&keys, t), at(&k, t));
                }
            }
        }
        // Before the first key and after the last: flat.
        let mut k = vec![lin(1.0, 5.0).eased(), lin(2.0, 7.0).eased()];
        insert_on_curve(&mut k, Tick::from_seconds_f64(0.5), false, &Value::Scalar(0.0));
        insert_on_curve(&mut k, Tick::from_seconds_f64(3.0), false, &Value::Scalar(0.0));
        for t in [0.0, 0.7, 1.5, 2.5, 3.5] {
            assert!((at(&k, t) - at(&[lin(1.0, 5.0).eased(), lin(2.0, 7.0).eased()], t)).abs() < 1e-9, "{t}");
        }
    }

    #[test]
    fn every_preset_has_parts_on_both_edges_and_its_own_id() {
        let ids: std::collections::HashSet<&str> = PRESETS.iter().map(|p| p.id).collect();
        assert_eq!(ids.len(), PRESETS.len());
        for p in PRESETS {
            for e in Edge::ALL {
                assert_eq!(parts(p.id, e, 1920.0, 1080.0, None).is_empty(), p.id == NONE, "{} {e:?}", p.id);
            }
            assert_eq!(preset(&p.id.to_uppercase()).map(|q| q.id), Some(p.id));
        }
        assert!(reversed(reversed(BACK)).iter().zip(BACK).all(|(a, b)| (a - b).abs() < 1e-12));
    }
}

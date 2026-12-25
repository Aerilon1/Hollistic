//! What Wipe, Push and coloured Dip transitions bake beyond Opacity and Audio
//! Levels.
//!
//! - **Push**: Position keys on both clips over the overlap (the earlier clip leaves by one comp
//!   width or height along the direction, the later one arrives from the other side), recorded
//!   in [`ClipMeta::baked`] like the fade keys. A clip with a Position key of its own inside the
//!   overlap (or separated dimensions) keeps it: nothing is written on it ([`push_warning`]).
//!   Parented and 3D layers move in their parent's space: the parent's transform isn't undone.
//! - **Wipe**: a Linear Wipe at the end of the later clip's effects (applied after its own),
//!   Transition Completion keyed 100 → 0 over the overlap.
//! - **Dip through a colour**: a Tint (black and white to the colour; a Fill in earlier versions) on the
//!   later clip, its Amount keyed 100 → 0
//!   from the middle of the overlap; the clip itself fades in up to the middle (`ramps`).
//!
//! - Hollistic, the CapCut / Filmora set, built the same way from Transform keys and effects
//!   that the GPU renders as the CPU does: Zoom In / Out and Cross Zoom (Scale on both clips,
//!   Cross Zoom with a Radial Blur), Spin (Scale and Rotation on the later clip), Slide (Position
//!   on the later clip), Whip Pan (a Push with a Directional Blur), Cube (Position and a one-axis
//!   Scale on both), Blur Dissolve (Bokeh Blur), Glitch (Wave Warp in square bands and 3D
//!   Glasses splitting red from green and blue; no randomness), Light Flash (Exposure), Circle
//!   Open (a Circle in Stencil Alpha mode), Circle Close (a 32-point Iris Wipe), Split (two Linear
//!   Wipes) and Ripple. Effects that peak at the middle are keyed up on the earlier clip and down
//!   on the later one. Sizes follow the frame's short side.
//!
//! The effect instances are listed in [`ClipMeta::baked_fx`] with a fingerprint of what the bake
//! wrote. The next bake updates or removes an instance that still matches; one the user changed
//! is theirs: it stays, the bake no longer touches it and adds no second one while the
//! transition lasts. Effects need the effect registry (a crate above this one), so they're made
//! by the `FxMaker` the caller of [`sync_with`] passes.

use super::*;
use crate::build::Ids;
use crate::{Node, PropGroup};

/// Transform ▸ Position, what a Push moves.
pub const POSITION: &str = "transform/position";
/// The Linear Wipe effect a Wipe bakes.
pub const LINEAR_WIPE: &str = "ec.transition.linearwipe";
/// The effect a coloured Dip bakes. Tint mapping black and white to the colour:
/// upstream's Fill now replaces the layer (its Opacity is the layer's alpha), so a Fill at 0 %
/// left the incoming clip transparent; Tint's Amount mixes with the clip as Fill's Opacity did.
pub const FILL: &str = "ec.color.tint";

/// Makes a new instance of an effect (by id), sized for a layer of `size` pixels.
pub type FxMaker<'a> = &'a dyn Fn(&str, &mut Ids, [f64; 2]) -> Option<PropGroup>;

/// An effect instance the bake added: its group uid, effect id and the fingerprint of what the
/// bake wrote ([`fingerprint`]).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BakedFx {
    pub uid: u64,
    pub effect: String,
    pub sum: u64,
}

/// Transform ▸ Scale, what the zooms, the spin and the cube scale. Hollistic.
pub const SCALE: &str = "transform/scale";
/// Transform ▸ Rotation, what the spin turns. Hollistic.
pub const ROTATION: &str = "transform/rotation";
/// The Transform properties transitions bake keys on, in the order a bake writes them.
pub(super) const MOVED: [&str; 3] = [POSITION, SCALE, ROTATION];

/// How a [`Move`] changes the clip's own value.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Op {
    /// Adds (Position in comp pixels, Rotation in degrees in the first value).
    Add,
    /// Multiplies each dimension (Scale).
    Mul,
}

/// A baked move of a clip's Transform property `path` between comp times `a` < `b`: from its own
/// value changed by `from` to its own value changed by `to` ([`Op`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Move {
    pub(super) path: &'static str,
    a: Tick,
    b: Tick,
    from: [f64; 3],
    to: [f64; 3],
    op: Op,
    curve: FadeCurve,
}

/// The picture overlap of every transition: (incoming layer, outgoing layer, start, end).
fn video_overlaps(comp: &Comp) -> Vec<(usize, usize, Tick, Tick, Transition)> {
    (0..comp.layers.len())
        .filter_map(|i| {
            let t = comp.layers[i].clip.as_ref()?.transition_in?;
            let j = partner(comp, i, false)?;
            let (a, b) = overlap_span(&comp.layers[j], &comp.layers[i]);
            (b > a).then_some((i, j, a, b, t))
        })
        .collect()
}

/// `l` has a `path` key of its own (not baked) between comp times `a` and `b`, or separated
/// Position dimensions: a transition writes nothing on that property of it.
fn hand_key(l: &Layer, path: &str, a: Tick, b: Tick) -> bool {
    if path == POSITION && l.props.prop("transform/positionX").is_some() {
        return true;
    }
    let Some(p) = l.props.prop(path) else { return true };
    let baked = l.clip.as_ref().map(|c| c.baked.as_slice()).unwrap_or(&[]);
    let (ta, tb) = (l.layer_time(a), l.layer_time(b));
    let (lo, hi) = (ta.min(tb), ta.max(tb));
    p.keys.iter().any(|k| k.time >= lo && k.time <= hi && !baked.iter().any(|x| x.is(path, k)))
}

/// The moving transition (a Push; Hollistic: a zoom, spin, slide, whip pan, cube or cross zoom)
/// on clip `i`'s in edge leaves one of its clips alone (a key of its own on a property it moves,
/// in the overlap): the Edit view shows a ⚠ on it.
pub fn push_warning(comp: &Comp, i: usize) -> bool {
    let Some(l) = comp.layers.get(i) else { return false };
    let Some(t) = l.clip.as_ref().and_then(|c| c.transition_in).filter(|t| t.kind.moves()) else { return false };
    let Some(o) = partner(comp, i, false).and_then(|j| comp.layers.get(j)) else { return false };
    let (a, b) = overlap_span(o, l);
    let paths: Vec<&str> = plan_moves(comp, &t, a, b).into_iter().map(|(_, m)| m.path).collect();
    b > a && MOVED.iter().filter(|p| paths.contains(p)).any(|p| hand_key(l, p, a, b) || hand_key(o, p, a, b))
}

/// Which clip of a transition something is baked on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Side {
    /// The later clip (the one with the transition on its in edge).
    In,
    /// The earlier clip.
    Out,
}

/// The moves transition `t` over `[a, b)` wants, by side.
fn plan_moves(comp: &Comp, t: &Transition, a: Tick, b: Tick) -> Vec<(Side, Move)> {
    let mid = Tick(a.0 + (b.0 - a.0) / 2);
    let u = t.direction.unit();
    let (w, h) = (comp.width as f64, comp.height as f64);
    let d = [u[0] * w, u[1] * h, 0.0];
    let back = [-d[0], -d[1], 0.0];
    let zero = [0.0; 3];
    let k = |v: f64| [v, v, 1.0];
    let mv = |path, a, b, from, to, op| Move { path, a, b, from, to, op, curve: t.curve };
    match t.kind {
        TransitionKind::Push | TransitionKind::WhipPan => {
            vec![(Side::Out, mv(POSITION, a, b, zero, d, Op::Add)), (Side::In, mv(POSITION, a, b, back, zero, Op::Add))]
        }
        TransitionKind::Slide => vec![(Side::In, mv(POSITION, a, b, back, zero, Op::Add))],
        TransitionKind::ZoomIn => vec![(Side::Out, mv(SCALE, a, b, k(1.0), k(2.0), Op::Mul)), (Side::In, mv(SCALE, a, b, k(0.5), k(1.0), Op::Mul))],
        TransitionKind::ZoomOut => vec![(Side::Out, mv(SCALE, a, b, k(1.0), k(0.5), Op::Mul)), (Side::In, mv(SCALE, a, b, k(2.0), k(1.0), Op::Mul))],
        TransitionKind::Spin => {
            vec![(Side::In, mv(SCALE, a, b, k(0.0), k(1.0), Op::Mul)), (Side::In, mv(ROTATION, a, b, [-360.0, 0.0, 0.0], zero, Op::Add))]
        }
        TransitionKind::CrossZoom => {
            vec![(Side::Out, mv(SCALE, a, mid, k(1.0), k(2.0), Op::Mul)), (Side::In, mv(SCALE, mid, b, k(2.0), k(1.0), Op::Mul))]
        }
        // The edge between the two pictures crosses the frame: each clip is squeezed along the
        // move to the part of the frame on its side of the edge, its centre in that part's middle.
        TransitionKind::Cube => {
            let squeeze = |v: f64| if u[0] != 0.0 { [v, 1.0, 1.0] } else { [1.0, v, 1.0] };
            let half = |s: f64| [s * d[0] / 2.0, s * d[1] / 2.0, 0.0];
            vec![
                (Side::Out, mv(POSITION, a, b, zero, half(1.0), Op::Add)),
                (Side::Out, mv(SCALE, a, b, squeeze(1.0), squeeze(0.0), Op::Mul)),
                (Side::In, mv(POSITION, a, b, half(-1.0), zero, Op::Add)),
                (Side::In, mv(SCALE, a, b, squeeze(0.0), squeeze(1.0), Op::Mul)),
            ]
        }
        _ => vec![],
    }
}

/// Every layer's Transform moves from the moving transitions it takes part in.
pub(super) fn moves(comp: &Comp) -> Vec<Vec<Move>> {
    let mut out = vec![vec![]; comp.layers.len()];
    for (i, j, a, b, t) in video_overlaps(comp) {
        if !t.kind.moves() {
            continue;
        }
        for (side, m) in plan_moves(comp, &t, a, b) {
            let k = if side == Side::In { i } else { j };
            if let Some(l) = comp.layers.get(k)
                && !hand_key(l, m.path, a, b)
                && let Some(o) = out.get_mut(k)
            {
                o.push(m);
            }
        }
    }
    out
}

/// Two keys easing a property from `va` at comp time `a` to `vb` at `b` (layer time) with the
/// cubic-bezier `bz` (Hollistic: any, an overshoot too); a reversed clip gets the mirrored ease (as
/// the Opacity ramps do). A vector of a property that isn't `spatial_prop` (Scale) gets one ease
/// per dimension.
pub(super) fn ramp_keys_bz(l: &Layer, a: Tick, b: Tick, va: Value, vb: Value, bz: [f64; 4], spatial_prop: bool) -> Vec<Keyframe> {
    ramp_keys_of(l, a, b, va, vb, bz, spatial_prop)
}

/// The bezier of [`FadeCurve::Linear`]: keys without eases.
const LINEAR_BZ: [f64; 4] = [0.0, 0.0, 1.0, 1.0];

fn ramp_keys_of(l: &Layer, a: Tick, b: Tick, va: Value, vb: Value, curve: [f64; 4], spatial_prop: bool) -> Vec<Keyframe> {
    let (ta, tb) = (l.layer_time(a), l.layer_time(b));
    if ta == tb {
        return vec![];
    }
    let linear = curve == LINEAR_BZ;
    let ([t0, t1], [v0, v1], bz) = if ta < tb {
        ([ta, tb], [va, vb], curve)
    } else {
        let [x1, y1, x2, y2] = curve;
        ([tb, ta], [vb, va], [1.0 - x2, 1.0 - y2, 1.0 - x1, 1.0 - y1])
    };
    // Hollistic: Scale eases each dimension by its own change.
    if !spatial_prop && matches!(v0, Value::Vec2(_) | Value::Vec3(_)) {
        let (c0, c1) = (v0.components(), v1.components());
        let mut k0 = Keyframe::new(t0, v0);
        let mut k1 = Keyframe::new(t1, v1);
        if !linear {
            let eases: Vec<(Ease, Ease)> = c0.iter().zip(&c1).map(|(x, y)| bezier_eases(bz, y - x, (t1 - t0).seconds())).collect();
            k0.out_interp = Interp::Bezier;
            k0.out_ease = eases.iter().map(|e| e.0).collect();
            k1.in_interp = Interp::Bezier;
            k1.in_ease = eases.iter().map(|e| e.1).collect();
        }
        return vec![k0, k1];
    }
    // A scalar's ease speed is signed; a spatial one's is the speed along the path.
    let (dv, spatial) = match (&v0, &v1) {
        (Value::Scalar(x), Value::Scalar(y)) => (y - x, false),
        (Value::Vec3(x), Value::Vec3(y)) => (((y[0] - x[0]).powi(2) + (y[1] - x[1]).powi(2) + (y[2] - x[2]).powi(2)).sqrt(), true),
        (Value::Vec2(x), Value::Vec2(y)) => (((y[0] - x[0]).powi(2) + (y[1] - x[1]).powi(2)).sqrt(), true),
        _ => (0.0, false),
    };
    let mut k0 = Keyframe::new(t0, v0);
    let mut k1 = Keyframe::new(t1, v1);
    if spatial {
        // A straight path: no auto tangents bending it towards the keys around it.
        k0.spatial_auto = false;
        k1.spatial_auto = false;
    }
    if !linear {
        let (e_out, e_in) = bezier_eases(bz, dv, (t1 - t0).seconds());
        k0.out_interp = Interp::Bezier;
        k0.out_ease = vec![e_out];
        k1.in_interp = Interp::Bezier;
        k1.in_ease = vec![e_in];
    }
    vec![k0, k1]
}

pub(super) fn offset(v: Value, d: [f64; 3], op: Op) -> Value {
    match (v, op) {
        (Value::Vec3(p), Op::Add) => Value::Vec3([p[0] + d[0], p[1] + d[1], p[2]]),
        (Value::Vec2(p), Op::Add) => Value::Vec2([p[0] + d[0], p[1] + d[1]]),
        (Value::Scalar(p), Op::Add) => Value::Scalar(p + d[0]),
        (Value::Vec3(p), Op::Mul) => Value::Vec3([p[0] * d[0], p[1] * d[1], p[2] * d[2]]),
        (Value::Vec2(p), Op::Mul) => Value::Vec2([p[0] * d[0], p[1] * d[1]]),
        (Value::Scalar(p), Op::Mul) => Value::Scalar(p * d[0]),
        (v, _) => v,
    }
}

/// The keys of a move (from the hand-made curve `p`).
pub(super) fn move_keys(l: &Layer, p: &crate::Property, m: &Move) -> Vec<Keyframe> {
    let va = offset(p.value_at(l.layer_time(m.a)), m.from, m.op);
    let vb = offset(p.value_at(l.layer_time(m.b)), m.to, m.op);
    ramp_keys_of(l, m.a, m.b, va, vb, m.curve.bezier(), m.path == POSITION)
}

/// An effect instance a transition wants on one of its clips: static values and ramps (param id,
/// (comp time, value) points in time order: two for a plain ramp, three for one that peaks).
struct FxWant {
    effect: &'static str,
    side: Side,
    statics: Vec<(&'static str, Value)>,
    ramps: Vec<(&'static str, Vec<(Tick, f64)>)>,
    /// The ease of each segment (cubic-bezier; Hollistic: In / Out animations use their own).
    curve: [f64; 4],
}

// Hollistic: the effects the CapCut-style transitions bake (every one runs on the GPU too).
/// Blur Dissolve: a lens going out of focus and back.
pub const BOKEH_BLUR: &str = "ec.blur.bokeh";
/// The Blur In / Out animations, and what Blur Dissolve baked in older projects.
pub const GAUSSIAN_BLUR: &str = "ec.blur.gaussian";
/// Whip Pan.
pub const DIRECTIONAL_BLUR: &str = "ec.blur.directional";
/// Cross Zoom (Type: Zoom).
pub const RADIAL_BLUR: &str = "ec.blur.radial";
/// Glitch: the shifted bands.
pub const WAVE_WARP: &str = "ec.distort.wavewarp";
/// Glitch: the split colour channels (Balanced Colored Red Blue at Balance 0: red from one
/// shifted copy, green and blue from the other).
pub const GLASSES: &str = "ec.perspective.3dglasses";
/// Light Flash.
pub const EXPOSURE: &str = "ec.color.exposure";
/// Circle Open (a Circle in Stencil Alpha mode).
pub const CIRCLE: &str = "ec.generate.circle";
/// Circle Close (an Iris Wipe with 32 points: no effect left at radius 0).
pub const IRIS_WIPE: &str = "ec.transition.iriswipe";
/// Ripple.
pub const RIPPLE: &str = "ec.distort.ripple";

/// Every effect a transition can bake (the Edit view and exports tell them from the user's own).
pub const TRANSITION_EFFECTS: [&str; 12] =
    [LINEAR_WIPE, FILL, BOKEH_BLUR, GAUSSIAN_BLUR, DIRECTIONAL_BLUR, RADIAL_BLUR, WAVE_WARP, GLASSES, EXPOSURE, CIRCLE, IRIS_WIPE, RIPPLE];

/// The Linear Wipe angle that brings the incoming picture in moving `d` (the wipe clears the
/// clip from the side it travels from: 90° clears from the left, so the picture grows from the
/// right moving left).
pub fn wipe_angle(d: Direction) -> f64 {
    match d {
        Direction::Left => 90.0,
        Direction::Right => 270.0,
        Direction::Up => 180.0,
        Direction::Down => 0.0,
    }
}

/// The middle of layer `l` (its anchor point at comp time `at`; the comp's middle without one), in
/// layer pixels: where the circles, the ripple and the zoom blur centre.
fn middle(comp: &Comp, l: Option<&Layer>, at: Tick) -> [f64; 2] {
    let anchor = l.and_then(|l| Some(l.props.prop("transform/anchor")?.value_at(l.layer_time(at)).components()));
    match anchor.as_deref() {
        Some([x, y, ..]) if x.is_finite() && y.is_finite() => [*x, *y],
        _ => [comp.width as f64 / 2.0, comp.height as f64 / 2.0],
    }
}

/// The effect instances transition `t` over `[a, b)` from layer `j` into layer `i` wants.
fn kind_wants(comp: &Comp, i: usize, j: usize, a: Tick, b: Tick, t: &Transition) -> Vec<FxWant> {
    let mid = Tick(a.0 + (b.0 - a.0) / 2);
    let (w, h) = (comp.width as f64, comp.height as f64);
    // Sizes follow the frame (tuned at 1080p; the short side, so vertical video looks the same).
    let k = w.min(h).max(1.0) / 1080.0;
    let num = Value::Scalar;
    let want = |effect, side, statics, ramps| FxWant { effect, side, statics, ramps, curve: t.curve.bezier() };
    // Up to the middle on the earlier clip, back down from it on the later one.
    let peak = |id: &'static str, v: f64| -> [(Side, (&'static str, Vec<(Tick, f64)>)); 2] {
        [(Side::Out, (id, vec![(a, 0.0), (mid, v)])), (Side::In, (id, vec![(mid, v), (b, 0.0)]))]
    };
    let centre = middle(comp, comp.layers.get(i), a);
    let centre_out = middle(comp, comp.layers.get(j), a);
    let centre_of = |side: Side| if side == Side::In { centre } else { centre_out };
    // Past the corners of the later clip, measured from its middle.
    let reach = (centre[0].hypot(centre[1]) * 1.02 + 2.0).max(1.0);
    match (t.kind, t.colour) {
        (TransitionKind::Wipe, _) => vec![want(
            LINEAR_WIPE,
            Side::In,
            vec![("angle", num(wipe_angle(t.direction))), ("feather", num(0.0))],
            vec![("completion", vec![(a, 100.0), (b, 0.0)])],
        )],
        (TransitionKind::DipToColour, Some(c)) => {
            let colour = Value::Color([c[0] as f64, c[1] as f64, c[2] as f64, 1.0]);
            vec![want(FILL, Side::In, vec![("black", colour.clone()), ("white", colour)], vec![("amount", vec![(mid, 100.0), (b, 0.0)])])]
        }
        (TransitionKind::BlurDissolve, _) => {
            // The first picture racks out of focus up to the middle, the second one back into it:
            // round, bright highlights, edges repeated so the frame never darkens at its border.
            peak("radius", 34.0 * k)
                .into_iter()
                .map(|(side, r)| {
                    let statics = vec![
                        ("shape", Value::Enum(0)),
                        ("boost", num(30.0)),
                        ("threshold", num(0.8)),
                        ("smoothness", num(35.0)),
                        ("extras/edges", Value::Enum(1)),
                    ];
                    want(BOKEH_BLUR, side, statics, vec![r])
                })
                .collect()
        }
        (TransitionKind::WhipPan, _) => {
            let angle = if t.direction.unit()[0] != 0.0 { 90.0 } else { 0.0 };
            let path = vec![(a, 0.0), (mid, 100.0 * k), (b, 0.0)];
            [Side::Out, Side::In]
                .into_iter()
                .map(|side| want(DIRECTIONAL_BLUR, side, vec![("direction", num(angle))], vec![("length", path.clone())]))
                .collect()
        }
        (TransitionKind::Glitch, _) => {
            let mut v = vec![];
            for (side, height) in peak("height", 60.0 * k) {
                let statics =
                    vec![("waveType", Value::Enum(1)), ("direction", num(0.0)), ("width", num(180.0 * k)), ("speed", num(0.0)), ("pinning", Value::Enum(0))];
                v.push(want(WAVE_WARP, side, statics, vec![height, ("phase", vec![(a, 0.0), (b, 720.0)])]));
            }
            for (side, conv) in peak("sceneConvergence", 30.0 * k) {
                v.push(want(GLASSES, side, vec![("view3d", Value::Enum(5)), ("balance", num(0.0)), ("units", Value::Enum(0))], vec![conv]));
            }
            v
        }
        // Brighter and lifted towards white (Exposure alone leaves a pure colour as it is).
        (TransitionKind::Flash, _) => peak("master/exposure", 1.5)
            .into_iter()
            .zip(peak("master/offset", 0.7))
            .map(|((side, e), (_, o))| want(EXPOSURE, side, vec![], vec![e, o]))
            .collect(),
        (TransitionKind::IrisIn, _) => vec![want(
            CIRCLE,
            Side::In,
            vec![
                ("center", Value::Vec2(centre)),
                ("edge", Value::Enum(0)),
                ("invert", Value::Bool(false)),
                ("opacity", num(100.0)),
                ("blendingMode", Value::Enum(18)),
            ],
            vec![("radius", vec![(a, 0.0), (b, reach)])],
        )],
        (TransitionKind::IrisOut, _) => vec![want(
            IRIS_WIPE,
            Side::In,
            vec![("center", Value::Vec2(centre)), ("points", num(32.0)), ("useInnerRadius", Value::Bool(false)), ("rotation", num(0.0)), ("feather", num(0.0))],
            vec![("outerRadius", vec![(a, reach), (b, 0.0)])],
        )],
        (TransitionKind::SplitHorizontal | TransitionKind::SplitVertical, _) => {
            let angles = if t.kind == TransitionKind::SplitHorizontal { [90.0, 270.0] } else { [0.0, 180.0] };
            angles
                .into_iter()
                .map(|angle| want(LINEAR_WIPE, Side::In, vec![("angle", num(angle)), ("feather", num(0.0))], vec![("completion", vec![(a, 50.0), (b, 0.0)])]))
                .collect()
        }
        (TransitionKind::CrossZoom, _) => peak("amount", 40.0)
            .into_iter()
            .map(|(side, r)| {
                want(RADIAL_BLUR, side, vec![("center", Value::Vec2(centre_of(side))), ("type", Value::Enum(1)), ("antialiasing", Value::Enum(1))], vec![r])
            })
            .collect(),
        (TransitionKind::Ripple, _) => peak("waveHeight", 24.0 * k)
            .into_iter()
            .map(|(side, r)| {
                let statics = vec![
                    ("center", Value::Vec2(centre_of(side))),
                    ("radius", num(100.0)),
                    ("conversion", Value::Enum(0)),
                    ("speed", num(0.0)),
                    ("waveWidth", num(60.0 * k)),
                ];
                want(RIPPLE, side, statics, vec![r, ("phase", vec![(a, 0.0), (b, 360.0)])])
            })
            .collect(),
        _ => vec![],
    }
}

fn wants(comp: &Comp) -> Vec<Vec<FxWant>> {
    let mut out: Vec<Vec<FxWant>> = (0..comp.layers.len()).map(|_| vec![]).collect();
    // Hollistic (In / Out animations): Blur In and the wipes.
    let (w, h) = (comp.width as f64, comp.height as f64);
    for (l, o) in comp.layers.iter().zip(out.iter_mut()) {
        for (effect, statics, param, points, curve) in super::anim::fx_ramps(l, w, h) {
            o.push(FxWant { effect, side: Side::In, statics, ramps: vec![(param, points)], curve });
        }
    }
    for (i, j, a, b, t) in video_overlaps(comp) {
        for w in kind_wants(comp, i, j, a, b, &t) {
            let at = if w.side == Side::In { i } else { j };
            if let Some(o) = out.get_mut(at) {
                o.push(w);
            }
        }
    }
    out
}

/// The keys of a ramp through `points` (comp time, value) on layer `l`: one key per point, each
/// segment eased with `curve` (a reversed clip mirrored, as [`ramp_keys_bz`]).
fn path_keys(l: &Layer, points: &[(Tick, f64)], curve: [f64; 4]) -> Vec<Keyframe> {
    let mut pairs: Vec<Vec<Keyframe>> = points
        .windows(2)
        .map(|s| ramp_keys_of(l, s[0].0, s[1].0, Value::Scalar(s[0].1), Value::Scalar(s[1].1), curve, true))
        .filter(|k| k.len() == 2)
        .collect();
    pairs.sort_by_key(|k| k.first().map(|k| k.time));
    let mut out: Vec<Keyframe> = vec![];
    for pair in pairs {
        let mut it = pair.into_iter();
        let (Some(k0), Some(k1)) = (it.next(), it.next()) else { continue };
        // Two segments meet here: one key with the first one's in side and the second one's out side.
        match out.last_mut() {
            Some(last) if last.time == k0.time => {
                last.out_interp = k0.out_interp;
                last.out_ease = k0.out_ease;
            }
            _ => out.push(k0),
        }
        out.push(k1);
    }
    out
}

/// FNV-1a, stable across builds (the fingerprints are saved with the project).
fn fnv(h: &mut u64, bytes: &[u8]) {
    for b in bytes {
        *h ^= u64::from(*b);
        *h = h.wrapping_mul(0x0100_0000_01b3);
    }
}

fn hash_group(h: &mut u64, g: &PropGroup) {
    fnv(h, g.match_id.as_bytes());
    fnv(h, &[u8::from(g.enabled)]);
    for n in &g.children {
        match n {
            Node::Group(s) => hash_group(h, s),
            Node::Prop(p) => {
                fnv(h, p.match_id.as_bytes());
                fnv(h, serde_json::to_string(&p.value).unwrap_or_default().as_bytes());
                for k in &p.keys {
                    fnv(h, &k.time.0.to_le_bytes());
                    fnv(h, serde_json::to_string(&k.value).unwrap_or_default().as_bytes());
                    fnv(h, format!("{:?}{:?}", k.in_interp, k.out_interp).as_bytes());
                    fnv(h, serde_json::to_string(&(&k.in_ease, &k.out_ease)).unwrap_or_default().as_bytes());
                }
            }
        }
    }
}

/// What an effect instance holds (enabled, values, keys; not its uids or names): a copy of a
/// clip has the same fingerprint as the clip.
pub fn fingerprint(g: &PropGroup) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325;
    hash_group(&mut h, g);
    h
}

/// A resolved [`FxWant`]: its keys in layer time.
struct Resolved {
    effect: &'static str,
    statics: Vec<(&'static str, Value)>,
    keys: Vec<(&'static str, Vec<Keyframe>)>,
}

fn apply(g: &mut PropGroup, w: &Resolved) {
    for (id, v) in &w.statics {
        if let Some(p) = g.prop_mut(id) {
            p.value = v.clone();
            p.keys.clear();
        }
    }
    for (id, keys) in &w.keys {
        if let Some(p) = g.prop_mut(id) {
            if let Some(k) = keys.first() {
                p.value = k.value.clone();
            }
            p.keys = keys.clone();
        }
    }
}

/// Add, update and remove the effect instances the transitions want (see the module docs).
/// `next` allocates the new instances' uids; without `make` no new instance is added.
pub fn bake_fx(comp: &mut Comp, next: &mut u64, make: Option<FxMaker>) {
    let all = wants(comp);
    let size = [comp.width as f64, comp.height as f64];
    for (i, want) in all.into_iter().enumerate() {
        // Hollistic: only the layers with something to bake are copied (the rest stay shared with
        // the undo state: every comp is a sequence now).
        let Some(c) = comp.layers.get(i).and_then(|l| l.clip.as_ref()) else { continue };
        if c.baked_fx.is_empty() && want.is_empty() {
            continue;
        }
        let Some(l) = comp.layers.get_mut(i) else { continue };
        let resolved: Vec<Resolved> = want
            .into_iter()
            .map(|w| Resolved {
                effect: w.effect,
                statics: w.statics,
                keys: w.ramps.into_iter().map(|(id, points)| (id, path_keys(l, &points, w.curve))).collect(),
            })
            .collect();
        let tracked = l.clip.as_mut().map(|c| std::mem::take(&mut c.baked_fx)).unwrap_or_default();
        let kept = bake_layer_fx(&mut l.props, tracked, resolved, next, size, make);
        if let Some(c) = l.clip.as_mut() {
            c.baked_fx = kept;
        }
    }
}

fn bake_layer_fx(props: &mut PropGroup, tracked: Vec<BakedFx>, want: Vec<Resolved>, next: &mut u64, size: [f64; 2], make: Option<FxMaker>) -> Vec<BakedFx> {
    let Some(fx) = props.sub_mut("effects") else { return vec![] };
    let mut want: Vec<Option<Resolved>> = want.into_iter().map(Some).collect();
    let (mut kept, mut remove, mut claimed) = (vec![], vec![], vec![]);
    for b in tracked {
        let group = |n: &Node| match n {
            Node::Group(g) if g.match_id == b.effect => Some(g.uid),
            _ => None,
        };
        // By uid, else (a copy with new uids) by what it holds.
        let at = fx.children.iter().position(|n| group(n) == Some(b.uid)).or_else(|| {
            fx.children.iter().position(|n| matches!(n, Node::Group(g) if g.match_id == b.effect && !claimed.contains(&g.uid) && fingerprint(g) == b.sum))
        });
        let Some(Node::Group(g)) = at.and_then(|i| fx.children.get_mut(i)) else { continue };
        claimed.push(g.uid);
        let ours = fingerprint(g) == b.sum;
        match want.iter_mut().find(|w| w.as_ref().is_some_and(|w| w.effect == b.effect)).and_then(Option::take) {
            Some(w) if ours => {
                apply(g, &w);
                kept.push(BakedFx { uid: g.uid, effect: b.effect, sum: fingerprint(g) });
            }
            // The user's now: left as it is, and no second one.
            Some(_) => kept.push(BakedFx { uid: g.uid, ..b }),
            None if ours => remove.push(g.uid),
            None => {}
        }
    }
    fx.children.retain(|n| !matches!(n, Node::Group(g) if remove.contains(&g.uid)));
    for w in want.into_iter().flatten() {
        let Some(make) = make else { continue };
        let mut ids = Ids(next);
        let Some(mut g) = make(w.effect, &mut ids, size) else { continue };
        apply(&mut g, &w);
        kept.push(BakedFx { uid: g.uid, effect: w.effect.to_string(), sum: fingerprint(&g) });
        fx.children.push(Node::Group(g));
    }
    kept
}

/// `l` without the effect instances its transitions baked (an export writes the transition).
pub fn strip_baked_fx(l: &mut Layer) {
    let uids: Vec<u64> = l.clip.as_ref().map(|c| c.baked_fx.iter().map(|b| b.uid).collect()).unwrap_or_default();
    if let Some(fx) = l.props.sub_mut("effects") {
        fx.children.retain(|n| !matches!(n, Node::Group(g) if uids.contains(&g.uid)));
    }
}

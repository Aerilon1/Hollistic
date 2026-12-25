//! Flow Retime's **Motion Blur** and **Show ▸ Flow**:
//! the motion of an output frame and its one-pass vector blur (`effectcraft_flow::vblur`).
//!
//! - **The motion** ([`motion_field`]): for an in-between `w` of drawing pair `(a, b)`, the pair's
//!   forward flow warped to `w` × the pair weight's change per comp frame (`dw/dframe`, from the
//!   effect's own position math at `t ± 1/16` frame: a ramped speed curve blurs more where it is
//!   fast, playing backwards reverses the vectors). A drawing shown at a whole position takes the
//!   pair the position moves into (a cut there: the one it came from); a held frame (Interp's holds, a cut, a flash, a dissolve's or a
//!   smear's cross-fade, before the first / past the last drawing) has none. The field is the
//!   one the picture is made on: Vectors In / Track Layer's, the FG mattes' layers
//!   (`Motion::of_layered`), else the pair's guided field after the cut guard, Auto Rigidity and
//!   Warp Fix ([`classic::pair_field`]). Motion Blur under Per region and Keep
//!   drawn feel blurs each part before the composite ([`blurred_parts`]): a region's in-between
//!   by its own region's pairs, a Keep held drawn region not at all (sharp). Show ▸
//!   Flow and Pixel Motion Blur's fast path take the same motion as one field ([`frame_motion`]:
//!   the regions' own, blended by their masks; a held drawn region none).
//! - **Motion Blur** (group `motionBlur`: on, Shutter Angle 180, Shutter Phase −90, Max Samples
//!   32): the shown frame blurred along that motion through the registered estimator
//!   ([`flow_lib::Estimator::vblur`]: the GPU's `ofl_vblur`, else the CPU). Motion Weighted and
//!   Cel Synth only (the header notes [`NEEDS_FLOW_NOTE`] for the others); Show's other views
//!   aren't blurred. A draft whose pair has no flow yet isn't blurred.
//! - **Show ▸ Flow**: the motion as a float image at the frame's place: R = x, G = y in layer
//!   pixels per comp frame, B = confidence, A = 1 (the Vectors In of another layer reads it).
//! - **Pixel Motion Blur's fast path** ([`crate::EffectHost::flow_motion`]): the motion of the last
//!   Flow Retime before it, when that one is in a flow mode.

use effectcraft_flow::vblur::{Motion, VblurOpts};
use effectcraft_keyframe::Value;
use effectcraft_project::ParamUi;

use super::{DrawingsState, Plan, Settings, SourcePos, classic, plan_at};
use crate::flow_lib::{self, Estimator};
use crate::{Buf, EffectHost, Image, ParamSpec, Params, p, slider};

pub const ON: &str = "motionBlur/on";
pub const SHUTTER: &str = "motionBlur/shutter";
pub const PHASE: &str = "motionBlur/phase";
pub const MAX_SAMPLES: &str = "motionBlur/maxSamples";

/// The header's note when Motion Blur is on outside Motion Weighted / Cel Synth.
pub const NEEDS_FLOW_NOTE: &str = "motionBlurNeedsFlow";

/// The step of the effect's position the pair weight's rate is measured over (comp frames).
pub const RATE_STEP: f64 = 1.0 / 16.0;

/// The group's parameters, in their order in Effect Controls.
pub fn params() -> Vec<ParamSpec> {
    vec![
        p(ON, "Motion Blur", Value::Bool(false), ParamUi::Checkbox),
        p(SHUTTER, "Shutter Angle", Value::Scalar(180.0), slider(0.0, 720.0, 0.0, 360.0, 1)),
        p(PHASE, "Shutter Phase", Value::Scalar(-90.0), slider(-360.0, 360.0, -180.0, 180.0, 1)),
        p(MAX_SAMPLES, "Max Samples", Value::Scalar(32.0), slider(1.0, 64.0, 1.0, 64.0, 0)),
    ]
}

/// The shutter Motion Blur asks for (`None`: off, or missing in an instance saved before it).
/// Off, the other values don't matter: the settings (and so every key made from them) are the
/// same whatever they are.
pub fn opts(pr: &Params) -> Option<VblurOpts> {
    if !pr.get(ON).is_some_and(Value::as_bool) {
        return None;
    }
    let f = |k: &str, d: f64| pr.get(k).map_or(d, Value::as_f64);
    let fin = |v: f64, d: f64| if v.is_finite() { v } else { d };
    let n = fin(f(MAX_SAMPLES, 32.0), 32.0).round().clamp(1.0, f64::from(effectcraft_flow::vblur::MAX_SAMPLES));
    Some(VblurOpts {
        shutter: fin(f(SHUTTER, 180.0), 180.0).clamp(0.0, 720.0) as f32,
        phase: fin(f(PHASE, -90.0), -90.0).clamp(-360.0, 360.0) as f32,
        max_samples: n as u32,
    })
}

/// An output frame's motion: on the flow's working grid (`grid.v` in its pixels per comp frame)
/// spanning a layer of `layer` pixels.
#[derive(Clone, Debug, PartialEq)]
pub struct MotionField {
    pub grid: Motion,
    pub layer: [f64; 2],
}

impl MotionField {
    /// The motion on buffer `b`'s pixel grid (`b`'s pixels per comp frame): each pixel's layer point
    /// sampled on the grid (bilinear vectors and confidence, nearest occlusion); pixels outside
    /// the layer have none.
    pub fn on(&self, b: &Buf) -> Motion {
        let (w, h) = (b.img.width as usize, b.img.height as usize);
        let g = &self.grid;
        let mut m = Motion::zero(w, h);
        if !(self.layer[0] > 0.0 && self.layer[1] > 0.0 && b.scale > 0.0 && b.scale.is_finite()) || g.w == 0 || g.h == 0 || !g.valid() {
            return m;
        }
        let (kx, ky) = (g.w as f64 / self.layer[0], g.h as f64 / self.layer[1]);
        // Grid px → buffer px.
        let (bx, by) = (b.scale / kx, b.scale / ky);
        for i in 0..w * h {
            let lx = ((i % w) as f64 + 0.5 - b.offset[0]) / b.scale;
            let ly = ((i / w) as f64 + 0.5 - b.offset[1]) / b.scale;
            if !(lx >= 0.0 && ly >= 0.0 && lx < self.layer[0] && ly < self.layer[1]) {
                continue;
            }
            let (gx, gy) = (lx * kx, ly * ky);
            let v = effectcraft_flow::field::sample(&g.v, g.w, g.h, gx, gy);
            m.v[i] = [(f64::from(v[0]) * bx) as f32, (f64::from(v[1]) * by) as f32];
            m.conf[i] = effectcraft_flow::field::sample_scalar(&g.conf, g.w, g.h, gx, gy);
            let (nx, ny) = ((gx.floor() as usize).min(g.w - 1), (gy.floor() as usize).min(g.h - 1));
            m.occ[i] = g.occ.get(ny * g.w + nx).copied().unwrap_or(false);
        }
        m
    }

    /// The motion at layer point `at` (layer px) in the pixels of a `grid`-sized
    /// working grid spanning a layer of `layer` px (per comp frame), its confidence and occlusion,
    /// sampled as [`MotionField::on`] samples; outside the layer (or a malformed field): none.
    fn at_layer(&self, at: [f64; 2], grid: [usize; 2], layer: [f64; 2]) -> ([f32; 2], f32, bool) {
        let g = &self.grid;
        let none = ([0.0; 2], 1.0, false);
        if !(self.layer[0] > 0.0 && self.layer[1] > 0.0 && layer[0] > 0.0 && layer[1] > 0.0) || g.w == 0 || g.h == 0 || !g.valid() {
            return none;
        }
        if !(at[0] >= 0.0 && at[1] >= 0.0 && at[0] < self.layer[0] && at[1] < self.layer[1]) {
            return none;
        }
        let (kx, ky) = (g.w as f64 / self.layer[0], g.h as f64 / self.layer[1]);
        // This grid's px → the asked grid's px.
        let (bx, by) = ((grid[0] as f64 / layer[0]) / kx, (grid[1] as f64 / layer[1]) / ky);
        let (gx, gy) = (at[0] * kx, at[1] * ky);
        let v = effectcraft_flow::field::sample(&g.v, g.w, g.h, gx, gy);
        let conf = effectcraft_flow::field::sample_scalar(&g.conf, g.w, g.h, gx, gy);
        let (nx, ny) = ((gx.floor() as usize).min(g.w - 1), (gy.floor() as usize).min(g.h - 1));
        ([(f64::from(v[0]) * bx) as f32, (f64::from(v[1]) * by) as f32], conf, g.occ.get(ny * g.w + nx).copied().unwrap_or(false))
    }
}

/// Where `plan` stands on pair `(a, b)`: its weight there (a drawing: 0 at `a`, 1 at `b`), or
/// `None` on another pair, a cross-fade.
fn coord(plan: Plan, a: i64, b: i64) -> Option<f64> {
    match plan {
        Plan::Pair { a: pa, b: pb, w, .. } if (pa, pb) == (a, b) => Some(w),
        Plan::Frame(k) if k == a => Some(0.0),
        Plan::Frame(k) if k == b => Some(1.0),
        _ => None,
    }
}

/// The pairs the output stands on and its weight there: an in-between's own; a drawing's the
/// ones the position moves into, forward first (then the one it came from,
/// which [`motion_field`] takes when the forward pair is a cut). Empty: a cross-fade, or a drawing
/// held on both sides.
fn base_pairs(now: Plan, next: Option<Plan>, prev: Option<Plan>) -> Vec<(i64, i64, f64)> {
    match now {
        Plan::Pair { a, b, w, .. } => vec![(a, b, w)],
        Plan::Blend { .. } => vec![],
        Plan::Frame(k) => {
            let mut out: Vec<(i64, i64, f64)> = vec![];
            for p in [next, prev].into_iter().flatten() {
                let c = match p {
                    Plan::Pair { a, b, .. } if a == k => (a, b, 0.0),
                    Plan::Pair { a, b, .. } if b == k => (a, b, 1.0),
                    _ => continue,
                };
                if !out.iter().any(|o| (o.0, o.1) == (c.0, c.1)) {
                    out.push(c);
                }
            }
            out
        }
    }
}

/// The pair `(a, b)` and weight `w` Flow Retime shows at layer time `t`, and the weight's change
/// per comp frame (module docs). `None`: no source, a hold.
pub fn pair_rate(h: &dyn EffectHost, s: &Settings, d: &DrawingsState, t: f64, fps: f64) -> Option<(SourcePos, i64, i64, f64, f64)> {
    pair_rates(h, s, d, t, fps).into_iter().next()
}

/// [`pair_rate`] for each pair the output stands on, in [`base_pairs`]' order.
fn pair_rates(h: &dyn EffectHost, s: &Settings, d: &DrawingsState, t: f64, fps: f64) -> Vec<(SourcePos, i64, i64, f64, f64)> {
    rates_with(t, fps, &|t| plan_at(h, s, d, t, fps))
}

/// [`pair_rates`] of the plans `plan` gives at a layer time (the whole frame's,
/// or one region's: [`region_plan`]).
fn rates_with(t: f64, fps: f64, plan: &dyn Fn(f64) -> Option<(SourcePos, Plan)>) -> Vec<(SourcePos, i64, i64, f64, f64)> {
    if !(fps > 0.0 && fps.is_finite() && t.is_finite()) {
        return vec![];
    }
    let dt = RATE_STEP / fps;
    let Some((sp, now)) = plan(t) else { return vec![] };
    let next = plan(t + dt).map(|x| x.1);
    let prev = plan(t - dt).map(|x| x.1);
    base_pairs(now, next, prev)
        .into_iter()
        .filter_map(|(a, b, w)| {
            let rate = match (next.and_then(|p| coord(p, a, b)), prev.and_then(|p| coord(p, a, b))) {
                (Some(n), Some(p)) => (n - p) / (2.0 * RATE_STEP),
                (Some(n), None) => (n - w) / RATE_STEP,
                (None, Some(p)) => (w - p) / RATE_STEP,
                (None, None) => return None,
            };
            (rate.is_finite() && rate != 0.0).then_some((sp, a, b, w, rate))
        })
        .collect()
}

/// The motion of the frame Flow Retime (settings `s`, drawings `d`) shows at layer time `t`
/// (`fps`: the comp's rate), on the field the picture is made on (module docs; Good fields with
/// `est`). `None`: no motion there (a hold, no flow yet in a draft, not a flow mode, no source).
pub fn motion_field(h: &dyn EffectHost, s: &Settings, d: &DrawingsState, t: f64, fps: f64, est: &dyn Estimator) -> Option<MotionField> {
    if !s.interp.classic() {
        return None;
    }
    motion_of_rates(h, s, pair_rates(h, s, d, t, fps), est)
}

/// The motion of the first of `rates` (a pair, its weight and the weight's rate,
/// [`rates_with`]) with a field ([`motion_field`]'s body).
fn motion_of_rates(h: &dyn EffectHost, s: &Settings, rates: Vec<(SourcePos, i64, i64, f64, f64)>, est: &dyn Estimator) -> Option<MotionField> {
    for (sp, a, b, w, rate) in rates {
        let (w, rate) = (w as f32, rate as f32);
        let grid = match crate::flow_layers::fields(h, s, &sp, a, b, est) {
            Some(crate::flow_layers::LayerFields::One(field)) => Motion::of_pair(&field, false, w, rate),
            Some(crate::flow_layers::LayerFields::Layered(lf)) => Motion::of_layered(&lf, w, rate),
            None => match classic::pair_field(h, s, &sp, a, b, est) {
                classic::PairField::Flow { pf, swapped, .. } => Motion::of_pair(&pf.field, swapped, w, rate),
                classic::PairField::Missing => return None,
                // A drawing whose next pair is a cut moves as it came in.
                classic::PairField::Cut => continue,
            },
        };
        let src = h.flow_pixels(a)?;
        return (src.width > 0 && src.height > 0 && grid.valid()).then(|| MotionField { grid, layer: [f64::from(src.width), f64::from(src.height)] });
    }
    None
}

/// Region `i`'s plan at layer time `t` (Per region's, [`super::region_plans`]).
fn region_plan(h: &dyn EffectHost, s: &Settings, d: &DrawingsState, i: usize, t: f64, fps: f64) -> Option<(SourcePos, Plan)> {
    let (dr, p) = super::region_position(h, s, d, t, fps)?;
    let sp = h.source_position(t)?;
    super::region_parts(dr, s, p, |j| j == i)?.into_iter().next().map(|(plan, _)| (sp, plan))
}

/// The motion of region `i` of the drawings `d` at layer time `t`: [`motion_field`]
/// on the region's own pairs (a region on 2's moves along its pair of drawings, whatever the
/// whole frame's drawings do).
pub fn region_motion(h: &dyn EffectHost, s: &Settings, d: &DrawingsState, i: usize, t: f64, fps: f64, est: &dyn Estimator) -> Option<MotionField> {
    if !s.interp.classic() {
        return None;
    }
    motion_of_rates(h, s, rates_with(t, fps, &|t| region_plan(h, s, d, i, t, fps)), est)
}

/// Per region's / Keep drawn feel's parts `parts` (each the frame made on a plan,
/// with the masks of the regions that show it) with Motion Blur, when it applies: each part
/// blurred along its regions' own motion ([`region_motion`]; regions sharing a plan but moving
/// into different pairs, at a drawing, each get their own copy). A mask that isn't one of `d`'s
/// regions stays sharp. The caller composites them.
pub fn blurred_parts<'m>(
    h: &dyn EffectHost,
    s: &Settings,
    d: &DrawingsState,
    t: f64,
    fps: f64,
    parts: Vec<(Buf, Vec<&'m effectcraft_flow::RegionMask>)>,
) -> Vec<(Buf, Vec<&'m effectcraft_flow::RegionMask>)> {
    let (Some(o), DrawingsState::Ready(dr)) = (s.motion_blur.filter(|_| blurs(s)), d) else { return parts };
    let est = flow_lib::estimator();
    type Rates = Vec<(SourcePos, i64, i64, f64, f64)>;
    let mut out = vec![];
    for (b, masks) in parts {
        // The regions grouped by the pairs and rates they move along.
        let mut groups: Vec<(Vec<(i64, i64, u64, u64)>, Rates, Vec<&effectcraft_flow::RegionMask>)> = vec![];
        for m in masks {
            let rates =
                dr.regions.iter().position(|r| std::ptr::eq(&r.mask, m)).map(|i| rates_with(t, fps, &|t| region_plan(h, s, d, i, t, fps))).unwrap_or_default();
            let key: Vec<(i64, i64, u64, u64)> = rates.iter().map(|r| (r.1, r.2, r.3.to_bits(), r.4.to_bits())).collect();
            match groups.iter_mut().find(|g| g.0 == key) {
                Some(g) => g.2.push(m),
                None => groups.push((key, rates, vec![m])),
            }
        }
        for (_, rates, masks) in groups {
            let part = match motion_of_rates(h, s, rates, &*est) {
                Some(m) => blur_buf(b.clone(), &m, &o, &*est),
                None => b.clone(),
            };
            out.push((part, masks));
        }
    }
    out
}

/// The motion of the frame Flow Retime shows at layer time `t`, as Pixel Motion
/// Blur's fast path ([`crate::EffectHost::flow_motion`]) and Show ▸ Flow take it: where Per
/// region / Keep drawn feel make the frame from the regions, one field of each region's own
/// motion ([`region_motion`]) blended by the regions' masks as the picture's parts are (Keep's
/// held drawn regions: none, as Flow Retime's Motion Blur leaves them sharp); elsewhere the whole
/// frame's ([`motion_field`]). `None`: no motion there.
pub fn frame_motion(h: &dyn EffectHost, s: &Settings, d: &DrawingsState, t: f64, fps: f64, est: &dyn Estimator) -> Option<MotionField> {
    if !s.interp.classic() {
        return None;
    }
    match regions_motion(h, s, d, t, fps, est) {
        Some(m) => m,
        None => motion_field(h, s, d, t, fps, est),
    }
}

/// [`frame_motion`] from the regions covering the frame at layer time `t`. `None`:
/// no region covers it (the whole frame's drawings apply); `Some(None)`: no region moves.
fn regions_motion(h: &dyn EffectHost, s: &Settings, d: &DrawingsState, t: f64, fps: f64, est: &dyn Estimator) -> Option<Option<MotionField>> {
    use effectcraft_flow::RegionMask;
    let (dr, p) = super::region_position(h, s, d, t, fps)?;
    let covered = super::region_plans(dr, s, p)?;
    let held: Vec<&RegionMask> = super::keep_plans(dr, s, p).map(|(_, held)| held.into_iter().map(|x| x.mask).collect()).unwrap_or_default();
    // The regions with their motion (a held one: none), the moving parts first: where no mask
    // weighs, the first part shows (as `composite_keep` / `composite_regions`).
    let mut parts: Vec<(&RegionMask, bool, Option<MotionField>)> = covered
        .into_iter()
        .flat_map(|(_, masks)| masks)
        .map(|m| {
            let is_held = held.iter().any(|x| std::ptr::eq(*x, m));
            let motion =
                if is_held { None } else { dr.regions.iter().position(|r| std::ptr::eq(&r.mask, m)).and_then(|i| region_motion(h, s, d, i, t, fps, est)) };
            (m, is_held, motion)
        })
        .collect();
    parts.sort_by_key(|x| x.1);
    let Some(first) = parts.iter().find_map(|x| x.2.as_ref()) else { return Some(None) };
    let (gw, gh, layer) = (first.grid.w, first.grid.h, first.layer);
    use rayon::prelude::*;
    let cells: Vec<([f32; 2], f32, bool)> = (0..gw * gh)
        .into_par_iter()
        .map(|i| {
            let (u, v) = (((i % gw) as f64 + 0.5) / gw as f64, ((i / gw) as f64 + 0.5) / gh as f64);
            let at = |m: &Option<MotionField>| m.as_ref().map_or(([0.0; 2], 1.0, false), |m| m.at_layer([u * layer[0], v * layer[1]], [gw, gh], layer));
            let (mut acc, mut conf, mut total, mut occ) = ([0.0f32; 2], 0.0f32, 0.0f32, (0.0f32, false));
            for (mask, _, m) in &parts {
                let k = mask.at(u, v);
                if k <= 0.0 {
                    continue;
                }
                let (mv, c, o) = at(m);
                acc = [acc[0] + mv[0] * k, acc[1] + mv[1] * k];
                conf += c * k;
                total += k;
                if k > occ.0 {
                    occ = (k, o);
                }
            }
            match parts.first() {
                _ if total > 0.0 => ([acc[0] / total, acc[1] / total], conf / total, occ.1),
                Some((_, _, m)) => at(m),
                None => ([0.0; 2], 1.0, false),
            }
        })
        .collect();
    let grid =
        Motion { w: gw, h: gh, v: cells.iter().map(|c| c.0).collect(), conf: cells.iter().map(|c| c.1).collect(), occ: cells.iter().map(|c| c.2).collect() };
    Some(Some(MotionField { grid, layer }))
}

/// Motion Blur applies to the frame `s` shows: on, a flow mode, the Result view.
pub fn blurs(s: &Settings) -> bool {
    s.motion_blur.is_some() && s.interp.classic() && !(s.drawings_only || s.cel_view.is_some() || s.show_warp || s.show_confidence || s.show_flow)
}

/// `out` (the frame Flow Retime shows at layer time `t`) with Motion Blur, when it applies.
pub fn blurred(h: &dyn EffectHost, s: &Settings, d: &DrawingsState, t: f64, fps: f64, out: Buf) -> Buf {
    let Some(o) = s.motion_blur.filter(|_| blurs(s)) else { return out };
    let est = flow_lib::estimator();
    match motion_field(h, s, d, t, fps, &*est) {
        Some(m) => blur_buf(out, &m, &o, &*est),
        None => out,
    }
}

/// `b` blurred along `m` over shutter `o` with `est` (its own place kept).
pub fn blur_buf(b: Buf, m: &MotionField, o: &VblurOpts, est: &dyn Estimator) -> Buf {
    let on = m.on(&b);
    if on.still() {
        return b;
    }
    let img = est.vblur(&b.img, &on, o);
    Buf { img, offset: b.offset, scale: b.scale, draw_scale: b.draw_scale }
}

/// Pixel Motion Blur's shutter over a flow-mode Flow Retime: its Shutter Angle (Automatic: 180°)
/// centred on the frame, as its samples are, and Shutter Samples as the sample cap.
pub fn pmb_opts(pr: &Params) -> VblurOpts {
    let angle = if pr.e("shutterControl") == 1 { pr.f("shutterAngle") } else { 180.0 };
    let angle = if angle.is_finite() { angle.clamp(0.0, 720.0) } else { 180.0 };
    let n = pr.f("shutterSamples");
    let n = if n.is_finite() { n.round().clamp(1.0, 64.0) } else { 16.0 };
    VblurOpts { shutter: angle as f32, phase: -(angle as f32) / 2.0, max_samples: n as u32 }
}

/// Pixel Motion Blur's fast path ([`crate::EffectHost::flow_motion`]): its input `b` blurred
/// along `m` in one pass ([`pmb_opts`]).
pub fn pixel_motion_blur(ctx: &crate::EffectCtx, b: Buf, m: &MotionField) -> Buf {
    FAST_PATHS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    blur_buf(b, m, &pmb_opts(ctx.params), &*flow_lib::estimator())
}

static FAST_PATHS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Pixel Motion Blurs that took the fast path so far in this process (tests count them).
pub fn fast_paths() -> u64 {
    FAST_PATHS.load(std::sync::atomic::Ordering::SeqCst)
}

impl MotionField {
    /// No motion (a held frame of a flow-mode Flow Retime): Pixel Motion Blur leaves it sharp.
    pub fn none() -> MotionField {
        MotionField { grid: Motion::zero(1, 1), layer: [1.0, 1.0] }
    }
}

/// Show ▸ Flow at layer time `t`: the motion of the frame Flow Retime shows there as an image at
/// that frame's place (module docs; no motion: zero vectors, confidence 1). `None`: no source.
pub fn flow_view(h: &dyn EffectHost, s: &Settings, d: &DrawingsState, t: f64, fps: f64) -> Option<Buf> {
    let (_, plan) = plan_at(h, s, d, t, fps)?;
    let k = match plan {
        Plan::Frame(k) => k,
        Plan::Pair { a, b, w, .. } | Plan::Blend { a, b, w } => {
            if w < 0.5 {
                a
            } else {
                b
            }
        }
    };
    let place = h.self_frame(k, 0)?;
    let est = flow_lib::estimator();
    // The motion of the Result view's frame: under Per region / Keep drawn feel
    // each region's own (the Show views otherwise follow the whole frame's drawings).
    let result = Settings { show_flow: false, ..s.clone() };
    let on = frame_motion(h, &result, d, t, fps, &*est).map(|m| m.on(&place));
    let (w, hh) = (place.img.width, place.img.height);
    let mut img = Image::filled(w, hh, [0.0, 0.0, 1.0, 1.0]);
    if let Some(m) = on.filter(|m| m.valid() && m.v.len() == img.data.len()) {
        // Buffer px → layer px.
        let k = if place.scale > 0.0 { 1.0 / place.scale as f32 } else { 1.0 };
        for (i, px) in img.data.iter_mut().enumerate() {
            *px = [m.v[i][0] * k, m.v[i][1] * k, m.conf[i], 1.0];
        }
    }
    Some(Buf { img, offset: place.offset, scale: place.scale, draw_scale: place.draw_scale })
}

#[cfg(test)]
#[path = "flow_retime_motion_tests.rs"]
mod tests;

//! Flow Retime's **guides**: for shots the
//! automatic flow and Warp Fix can't read (live action, repetitive texture, painted backgrounds)
//! the user tells the solver where a point goes.
//!
//! - **Parameters** (the collapsed group `guides`, [`params`]): up to [`POINTS`] **guide points**
//!   (`guides/point<n>On` and the keyframable Point `guides/point<n>`, layer pixels, dragged in the
//!   viewer through `crate::handles`) and up to [`PATHS`] **guide paths** (`guides/path<n>On` and
//!   the mask `guides/path<n>`), and `guides/strength` (0-100, default 100). Instances saved
//!   in earlier versions have none of them: every guide is off.
//! - **Per pair** ([`Spec::pair`]): a point gives `(a, b)` = its value at the first comp time
//!   showing the pair's first drawing and at the one showing its second; a guide that doesn't move
//!   between them (an unkeyed one) gives no motion and is skipped. A path keyed at both times
//!   gives correspondences along it (`effectcraft_flow::guides::path_pairs`).
//! - The flow honours them (`effectcraft_flow::guides`): the guided pair's flow is keyed by them
//!   ([`PairGuides::hash`] in `flow_lib`'s request), so a guide change misses exactly the pairs it
//!   touches.

use effectcraft_flow::{Guide, Guides};
use effectcraft_keyframe::Value;
use effectcraft_project::ParamUi;

use crate::flow_lib::{FlowReq, KeyHasher};
use crate::flow_retime::Settings;
use crate::flow_retime::classic::PairFrames;
use crate::{EffectHost, Image, ParamSpec, Params, p, slider};

/// Guide points per instance.
pub const POINTS: usize = 12;
/// Guide paths per instance.
pub const PATHS: usize = 4;
/// Strength's default (and its maximum).
pub const STRENGTH: f64 = 100.0;
/// The strength parameter.
pub const STRENGTH_ID: &str = "guides/strength";

/// Guide point `n`'s (1-based) checkbox and Point ids, and their names.
pub const POINT_IDS: [(&str, &str, &str, &str); POINTS] = [
    ("guides/point1On", "Point 1 On", "guides/point1", "Point 1"),
    ("guides/point2On", "Point 2 On", "guides/point2", "Point 2"),
    ("guides/point3On", "Point 3 On", "guides/point3", "Point 3"),
    ("guides/point4On", "Point 4 On", "guides/point4", "Point 4"),
    ("guides/point5On", "Point 5 On", "guides/point5", "Point 5"),
    ("guides/point6On", "Point 6 On", "guides/point6", "Point 6"),
    ("guides/point7On", "Point 7 On", "guides/point7", "Point 7"),
    ("guides/point8On", "Point 8 On", "guides/point8", "Point 8"),
    ("guides/point9On", "Point 9 On", "guides/point9", "Point 9"),
    ("guides/point10On", "Point 10 On", "guides/point10", "Point 10"),
    ("guides/point11On", "Point 11 On", "guides/point11", "Point 11"),
    ("guides/point12On", "Point 12 On", "guides/point12", "Point 12"),
];

/// Guide path `n`'s (1-based) checkbox and mask ids, and their names.
pub const PATH_IDS: [(&str, &str, &str, &str); PATHS] = [
    ("guides/path1On", "Path 1 On", "guides/path1", "Path 1"),
    ("guides/path2On", "Path 2 On", "guides/path2", "Path 2"),
    ("guides/path3On", "Path 3 On", "guides/path3", "Path 3"),
    ("guides/path4On", "Path 4 On", "guides/path4", "Path 4"),
];

/// The guides group's parameters, in their order in Effect Controls.
pub fn params() -> Vec<ParamSpec> {
    let mut v = vec![];
    for (on, on_name, at, at_name) in POINT_IDS {
        v.push(p(on, on_name, Value::Bool(false), ParamUi::Checkbox));
        v.push(p(at, at_name, Value::Vec2([0.5, 0.5]), ParamUi::Point));
    }
    for (on, on_name, at, at_name) in PATH_IDS {
        v.push(p(on, on_name, Value::Bool(false), ParamUi::Checkbox));
        v.push(p(at, at_name, Value::Scalar(0.0), ParamUi::Mask));
    }
    v.push(p(STRENGTH_ID, "Strength", Value::Scalar(STRENGTH), slider(0.0, STRENGTH, 0.0, STRENGTH, 0)));
    v
}

/// Which guides an instance has on (its parameters at any time: the checkboxes and the masks
/// don't animate).
#[derive(Clone, Debug, PartialEq)]
pub struct Spec {
    /// The enabled points' indices (0-based).
    pub points: Vec<usize>,
    /// The enabled paths: (index 0-based, the mask: 1-based among the layer's enabled masks).
    pub paths: Vec<(usize, usize)>,
    /// 0…1 (`guides/strength` / 100).
    pub strength: f32,
}

/// Is guide point `i` (0-based) on in `pr`?
pub fn point_on(pr: &Params, i: usize) -> bool {
    POINT_IDS.get(i).and_then(|(on, ..)| pr.get(on)).is_some_and(Value::as_bool)
}

/// The guides `pr` has on; `None`: none (or Strength 0), so the flow is the unguided one.
pub fn spec(pr: &Params) -> Option<Spec> {
    let points: Vec<usize> = (0..POINTS).filter(|i| point_on(pr, *i)).collect();
    let paths: Vec<(usize, usize)> = PATH_IDS
        .iter()
        .enumerate()
        .filter(|(_, (on, ..))| pr.get(on).is_some_and(Value::as_bool))
        .filter_map(|(i, (_, _, at, _))| {
            let m = pr.get(at).map_or(0.0, Value::as_f64);
            (m.is_finite() && m >= 1.0).then_some((i, m.round() as usize))
        })
        .collect();
    let strength = pr.get(STRENGTH_ID).map_or(STRENGTH, Value::as_f64);
    let strength = if strength.is_finite() { (strength.clamp(0.0, STRENGTH) / STRENGTH) as f32 } else { 1.0 };
    if (points.is_empty() && paths.is_empty()) || strength <= 0.0 {
        return None;
    }
    Some(Spec { points, paths, strength })
}

// ---------------------------------------------------------------- per pair

/// A drawing pair's guides: from the pair's first drawing (as asked) to its second, layer pixels.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PairGuides {
    pub guides: Guides,
    /// A guide path's vertex counts differ between the drawings: it was resampled by arc length
    /// (the header says so).
    pub resampled: bool,
}

impl PairGuides {
    /// The guides in the pair's key order (`swapped`: the field runs from the second drawing).
    pub fn ordered(&self, swapped: bool) -> Guides {
        if swapped { self.guides.reversed() } else { self.guides.clone() }
    }
}

/// The walk [`drawing_time`] takes at most (comp frames).
pub const MAX_WALK: i64 = 1 << 16;

/// The **layer time** showing drawing `d` nearest `t`, on the comp frame grid at or before `t`
/// (`fps` frames a second; a sub-frame time, e.g. Pixel Motion Blur's shutter samples, finds the
/// same times as its frame): where the position (`pos`: Flow Retime's source frame position at a
/// layer time) crosses `d`. Playing forward that is the first frame at or past `d`, playing
/// backwards the last frame at or past it; a clip already past `d` at layer
/// time 0 shows it there. `None`: no crossing within [`MAX_WALK`] frames, or no position. The
/// engine's Track Guide keys a drawing at the same time (`layer.flowRetimeTrackGuide`).
pub fn drawing_time(pos: &dyn Fn(f64) -> Option<f64>, d: i64, t: f64, fps: f64) -> Option<f64> {
    if !(fps > 0.0 && fps.is_finite() && t.is_finite()) {
        return None;
    }
    let t = (t * fps + 1e-6).floor() / fps;
    let at = |k: i64| t + k as f64 / fps;
    let reached = |k: i64| pos(at(k)).map(|p| p >= d as f64 - 1e-6);
    // Outward from `t`, earlier first: the crossing between frames `k - 1` and `k`.
    let (mut back, mut fwd) = (Some(reached(0)), reached(0));
    for s in 0..MAX_WALK {
        if let Some(here) = back {
            let k = -s;
            if at(k - 1) < -1e-9 {
                if here == Some(true) {
                    return Some(at(k));
                }
                back = None;
            } else {
                let before = reached(k - 1);
                match (before, here) {
                    (Some(false), Some(true)) => return Some(at(k)),
                    (Some(true), Some(false)) => return Some(at(k - 1)),
                    _ => back = Some(before),
                }
            }
        }
        let after = reached(s + 1);
        match (fwd, after) {
            (Some(false), Some(true)) => return Some(at(s + 1)),
            (Some(true), Some(false)) => return Some(at(s)),
            _ => fwd = after,
        }
    }
    None
}

/// Flow Retime's position (`flow_retime::position_at`, the fraction included) at layer time `lt`
/// through `h` with `s`'s time mode.
fn position(h: &dyn EffectHost, s: &Settings, fps: f64, lt: f64) -> Option<f64> {
    let sp = h.source_position(lt)?;
    crate::flow_retime::position_at(lt, s, &sp, fps, |secs| h.source_frame_at_seconds(secs)).map(|(i, w)| i as f64 + w)
}

/// The guides of drawings `a` → `b` of the instance `s` renders through `h` (see the module
/// docs). `None`: no guide on, none that moves between the two drawings, or a host that can't
/// say when they show.
pub fn pair(h: &dyn EffectHost, s: &Settings, a: i64, b: i64) -> Option<PairGuides> {
    let spec = s.guides.as_ref()?;
    let (t, fps) = h.layer_time()?;
    let pos = |lt: f64| position(h, s, fps, lt);
    let (ta, tb) = (drawing_time(&pos, a, t, fps)?, drawing_time(&pos, b, t, fps)?);
    let (pa, pb) = (h.params_at(ta)?, h.params_at(tb)?);
    let mut list = vec![];
    for i in &spec.points {
        let Some((_, _, at, _)) = POINT_IDS.get(*i) else { continue };
        let (Some(va), Some(vb)) = (pa.get(at).map(Value::as_vec2), pb.get(at).map(Value::as_vec2)) else { continue };
        // Unkeyed (or not moving between the drawings): no motion to honour.
        if va != vb {
            list.push(Guide { a: [va[0] as f32, va[1] as f32], b: [vb[0] as f32, vb[1] as f32] });
        }
    }
    let mut resampled = false;
    for (_, mask) in &spec.paths {
        let (Some(ma), Some(mb)) = (h.mask_path_at(*mask, ta), h.mask_path_at(*mask, tb)) else { continue };
        let (pairs, r) = effectcraft_flow::guides::path_pairs(&bez(&ma), &bez(&mb));
        resampled |= r && !pairs.is_empty();
        list.extend(pairs);
    }
    let guides = Guides::new(list, spec.strength);
    (!guides.is_empty()).then_some(PairGuides { guides, resampled })
}

/// A mask path in the flow crate's form.
fn bez(p: &effectcraft_keyframe::ShapePath) -> effectcraft_flow::guides::Bez {
    effectcraft_flow::guides::Bez { vertices: p.vertices.clone(), ins: p.in_tangents.clone(), outs: p.out_tangents.clone(), closed: p.closed }
}

/// The request a guided pair is keyed under: `req` with the guides (key order, layer pixels)
/// folded into its options' hash; other pairs keep their entries.
pub fn guided_req(req: FlowReq, guides: &Guides) -> FlowReq {
    let mut h = KeyHasher::new();
    h.write_str("ec.flow.guided");
    h.write_u64(req.opts_hash);
    h.write_u64(guides.hash());
    let k = h.finish().0;
    FlowReq { opts_hash: (k as u64) ^ ((k >> 64) as u64), ..req }
}

/// Source pixels → the working grid of `working` (nominal size, `size`, else drawing `k`'s pixels).
pub fn to_working_scale(src: &dyn PairFrames, size: Option<(u32, u32)>, k: i64, working: &Image) -> Option<[f32; 2]> {
    let (sw, sh) = src.nominal_size().or(size).or_else(|| src.pixels(k).map(|p| (p.width, p.height)))?;
    (sw > 0 && sh > 0).then(|| [working.width as f32 / sw as f32, working.height as f32 / sh as f32])
}

/// The guides' thin-plate correction of a neural or fused `field` (working grid, from drawing
/// `drawings[0]` to `drawings[1]`, guides `g` on that grid in that order) inside each guide's
/// segment of the drawing it starts on (`flow_cels`; the backward field: the guides reversed, the
/// second drawing's segments). A cel that doesn't fit the field leaves that direction alone.
pub fn correct(src: &dyn PairFrames, drawings: [i64; 2], field: &mut effectcraft_flow::FlowField, g: &Guides) {
    let co = effectcraft_flow::CelOpts::default();
    let (w, h) = (field.w, field.h);
    let fits = |c: &effectcraft_flow::Cel| (c.segments.w, c.segments.h) == (w, h);
    if let Some(c) = crate::flow_cels::cel(src, drawings[0], &co).filter(|c| fits(c)) {
        effectcraft_flow::guides::correct_in_segments(&mut field.fw, w, h, g, &c.segments.labels);
    }
    if let Some(c) = crate::flow_cels::cel(src, drawings[1], &co).filter(|c| fits(c)) {
        effectcraft_flow::guides::correct_in_segments(&mut field.bw, w, h, &g.reversed(), &c.segments.labels);
    }
}

// ---------------------------------------------------------------- Track Guide

/// What Track Guide followed: the point on each drawing it reached (source pixels, drawing order)
/// and where it lost the feature (the drawing it couldn't find it on, if any, per direction).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GuideTrack {
    pub points: Vec<(i64, [f64; 2])>,
    pub lost_forward: Option<i64>,
    pub lost_backward: Option<i64>,
}

/// Extra half-resolution levels of Track Guide's KLT pyramids.
pub const TRACK_LEVELS: usize = 3;

/// Track Guide: the point `at` (source pixels) on `drawings[start]` followed drawing by drawing
/// forward to the last of `drawings` and backward to the first (`effectcraft_track::klt::track` on
/// the drawings' source pixels at the working size, the forward-backward check on; the last step's
/// motion as the next one's guess), stopping where it is lost. `progress(done, total)` returns
/// false to stop (`None`).
pub fn track(src: &dyn PairFrames, drawings: &[i64], start: usize, at: [f64; 2], progress: &dyn Fn(u64, u64) -> bool) -> Option<GuideTrack> {
    use effectcraft_track::klt::{GrayPyramid, LkOpts};
    let first = *drawings.get(start)?;
    let total = drawings.len().saturating_sub(1) as u64;
    let pyramid = |k: i64| -> Option<(GrayPyramid, [f64; 2])> {
        let px = src.pixels(k)?;
        let wk = effectcraft_flow::to_working(&px, px.width, px.height);
        let s = [f64::from(wk.width) / f64::from(px.width.max(1)), f64::from(wk.height) / f64::from(px.height.max(1))];
        Some((GrayPyramid::from_image(&wk, [0.0; 2], 1, TRACK_LEVELS), s))
    };
    let opts = LkOpts::default();
    let mut out = GuideTrack { points: vec![(first, at)], ..GuideTrack::default() };
    let mut done = 0u64;
    for dir in [1i64, -1] {
        let (mut cur, mut p, mut guess) = (start, at, [0.0f64; 2]);
        let mut prev = pyramid(first)?;
        loop {
            let next = if dir > 0 { cur + 1 } else { cur.checked_sub(1).unwrap_or(usize::MAX) };
            let Some(&d) = drawings.get(next) else { break };
            if !progress(done, total) {
                return None;
            }
            done += 1;
            let lost = |out: &mut GuideTrack| {
                if dir > 0 { out.lost_forward = Some(d) } else { out.lost_backward = Some(d) }
            };
            let Some(nxt) = pyramid(d) else {
                lost(&mut out);
                break;
            };
            let (sx, sy) = (prev.1[0], prev.1[1]);
            let q = effectcraft_track::klt::track(&prev.0, &nxt.0, &[[p[0] * sx, p[1] * sy]], Some(&[[guess[0] * sx, guess[1] * sy]]), &opts);
            let Some(Some(q)) = q.first().copied() else {
                lost(&mut out);
                break;
            };
            let q = [q[0] / nxt.1[0], q[1] / nxt.1[1]];
            guess = [q[0] - p[0], q[1] - p[1]];
            p = q;
            out.points.push((d, p));
            (cur, prev) = (next, nxt);
        }
    }
    out.points.sort_by_key(|(d, _)| *d);
    progress(total, total);
    Some(out)
}

/// The header's note (`flow_retime::NOTES`) when a guide path is resampled by length.
pub const RESAMPLED_NOTE: &str = "guidePathResampled";

/// Whether an enabled guide path of instance `g` on `layer` is keyed with different vertex counts
/// (or open and closed): its pairs are resampled by arc length ([`RESAMPLED_NOTE`]).
pub fn paths_resampled(layer: &effectcraft_project::Layer, g: &effectcraft_project::PropGroup) -> bool {
    let Some(sg) = g.sub("guides") else { return false };
    let leaf = |id: &'static str| id.rsplit_once('/').map_or(id, |(_, l)| l);
    // Every mask counts, as in the popup; a disabled one is no path.
    let masks: Vec<&effectcraft_project::PropGroup> = layer.masks().map(|m| m.groups().collect()).unwrap_or_default();
    PATH_IDS.iter().any(|(on, _, at, _)| {
        let mask = sg
            .get(leaf(at))
            .map(|p| p.value.as_f64())
            .filter(|m| m.is_finite() && *m >= 1.0)
            .and_then(|m| masks.get((m.round() as usize).saturating_sub(1)))
            .filter(|g| g.enabled);
        let shapes: Vec<(usize, bool)> = mask
            .and_then(|m| m.get("path"))
            .map(|p| p.keys.iter().filter_map(|k| k.value.as_path().map(|s| (s.vertices.len(), s.closed))).collect())
            .unwrap_or_default();
        sg.get(leaf(on)).is_some_and(|p| p.value.as_bool()) && shapes.windows(2).any(|w| w[0] != w[1])
    })
}

#[cfg(test)]
#[path = "flow_guides_tests.rs"]
mod tests;

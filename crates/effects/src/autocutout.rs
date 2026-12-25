//! Remove Background (Effect ▸ Matte): cut
//! one or more named objects out of a footage or precomp layer with SAM 2.1 masks.
//!
//! The prompts (objects, anchors with points, boxes and strokes, the span) are project data in
//! the hidden **Data** parameter ([`effectcraft_track::cutout::CutoutData`], JSON), so every
//! edit is an undo step. The masks are derived data: the render asks the host for each visible
//! object's mask on the layer's current **source frame** ([`EffectHost::cutout_mask`], answered
//! by `render::cutout_store`), unions them, applies **Choke** and **Feather** and the
//! **Output**. A frame whose mask isn't made yet is drawn with the nearest finished mask of the
//! same segment in a preview, and the effect header says "Tracking…"; a final render stops
//! there (the host reports the step that couldn't run). The model that makes the
//! masks is the worker's; in this package the mask is brought to the layer
//! bilinearly.
//!
//! The layer's own masks: up to four
//! **Include** masks add their area and four **Exclude** masks take theirs away, after the model
//! and before the overrides (model < masks < overrides). They are read from `EffectEnv.masks`
//! (`cutout.useMasks` sets their mode to None, so they don't cut the layer before the effect).
//! **Freeze** ([`frozen`]): the finished matte of every frame in a sidecar folder.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use effectcraft_keyframe::Value;
use effectcraft_project::ParamUi;
use effectcraft_raster::Image;
pub use effectcraft_track::cutout::{Anchor, CutoutData, Object, Override, OverrideKind, Prompt, Segment, Stroke};
use rayon::prelude::*;

use crate::util::Plane;
use crate::util::guided::{GUIDED_EPS, Mapping, resample};
use crate::warp_stab::param;
use crate::{Buf, EffectCtx, EffectHost, EffectSpec, Params, num, p, popup, slider};

/// The effect's id.
pub const ID: &str = "ec.matte.autocutout";
/// The hidden parameter holding the [`CutoutData`] JSON.
pub const DATA: &str = "data";

/// Quality ▸ the SAM 2.1 size (append-only: the index is saved).
pub const QUALITIES: [&str; 2] = ["Best (Base+)", "Fast (Tiny)"];
/// Output (append-only: the index is saved; a later step adds more).
pub const OUTPUTS: [&str; 3] = ["Replace Alpha", "Show Matte", "Keep Everything Except the Pick"];
/// How many Include / Exclude mask slots there are (`include/mask1..4`).
pub const MASK_SLOTS: usize = 4;

#[path = "autocutout_edges.rs"]
pub mod edges;
#[path = "autocutout_frozen.rs"]
pub mod frozen; // Freeze's sidecar frames // Edge Mode, the soft alphas
// Animation Assist, All Characters, Roto Brush 4.0's engine slot; the J&F scores.
#[path = "autocutout_animation.rs"]
pub mod animation;
pub use effectcraft_track::cutout::score;

/// The model id of each Quality, as the worker names the graphs.
pub const MODELS: [&str; 2] = ["sam2.1-base-plus", "sam2.1-tiny"];
/// The model's input side: masks come at this long side.
pub const MODEL_SIDE: u32 = 1024;

/// A mask: an object's matte (0–255 in `matte`, `refine` all zero) at the model's resolution,
/// covering the whole source frame. The same type as Roto Brush's segmentations, so masks live in
/// Roto Brush's segmentation cache (memory and the render disk cache).
pub type Mask = effectcraft_track::roto::FrameSeg;

/// What the effect asks the host for: `object`'s mask on source frame `frame` of the source
/// `stamp` (the depth library's [`crate::source_frame::SourceFrame::source`]), made by `model`
/// from the prompts of the segment whose key is `segment_key`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CutoutReq {
    pub stamp: u64,
    pub frame: i64,
    pub object: u32,
    pub model: &'static str,
    pub segment_key: u64,
    /// The segment's inclusive source frames (where a nearest mask may come from).
    pub segment: [i64; 2],
    /// The segment's bounding anchors outside it (frame, the key of the anchor frame's own
    /// segment): their masks are the nearest ones too. `None` for an anchor frame's segment.
    pub anchors: [Option<(i64, u64)>; 2],
}

/// The host's answer to a [`CutoutReq`].
#[derive(Clone, Debug)]
pub enum CutoutFrame {
    /// The frame's own mask.
    Ready(Arc<Mask>),
    /// Not made yet; `nearest`: the nearest finished mask of the same segment, if any.
    Pending { nearest: Option<Arc<Mask>> },
    /// No mask store (no host, a headless host without one).
    Missing,
}

pub fn specs() -> Vec<EffectSpec> {
    vec![EffectSpec {
        id: ID,
        name: "Remove Background", // Hollistic: was Auto Cutout
        category: "Matte",
        params: vec![
            p("quality", "Quality", Value::Enum(1), popup(&QUALITIES)),
            p("output", "Output", Value::Enum(0), popup(&OUTPUTS)),
            p("feather", "Feather", num(0.0), slider(0.0, 100.0, 0.0, 20.0, 1)),
            p("choke", "Choke", num(0.0), slider(-100.0, 100.0, -20.0, 20.0, 1)),
            // Hollistic: the Edge section's Smooth and Shift (0: as before).
            p("smooth", "Smooth", num(0.0), slider(0.0, 100.0, 0.0, 100.0, 0)),
            p("shift", "Shift Edge", num(0.0), slider(-100.0, 100.0, -100.0, 100.0, 0)),
            p(DATA, "Data", Value::Str(String::new()), ParamUi::Hidden),
            // The layer's masks after the model, and the frozen frames.
            p("include/mask1", "Mask 1", num(0.0), ParamUi::Mask),
            p("include/mask2", "Mask 2", num(0.0), ParamUi::Mask),
            p("include/mask3", "Mask 3", num(0.0), ParamUi::Mask),
            p("include/mask4", "Mask 4", num(0.0), ParamUi::Mask),
            p("exclude/mask1", "Mask 1", num(0.0), ParamUi::Mask),
            p("exclude/mask2", "Mask 2", num(0.0), ParamUi::Mask),
            p("exclude/mask3", "Mask 3", num(0.0), ParamUi::Mask),
            p("exclude/mask4", "Mask 4", num(0.0), ParamUi::Mask),
            p(frozen::FROZEN, "Frozen", Value::Str(String::new()), ParamUi::Hidden),
            // The edges.
            p("edgeMode", "Edge Mode", Value::Enum(0), popup(&edges::EDGE_MODES)),
            p("edgeWidth", "Edge Width", num(6.0), slider(0.5, 200.0, 1.0, 30.0, 1)),
            p("chatter", "Reduce Chatter", num(30.0), slider(0.0, 100.0, 0.0, 100.0, 0)),
            p("motionBlur", "Motion Blur", Value::Bool(false), ParamUi::Checkbox),
            p("decontaminate", "Decontaminate Edge Colors", Value::Bool(true), ParamUi::Checkbox),
            // The animation matte as a hint.
            p("animeAssist", "Animation Assist", Value::Enum(0), popup(&animation::ANIMATION_ASSIST)),
        ],
        render,
        gpu: false,
        float: true,
    }]
}

/// The instance's data (empty or damaged: none).
pub fn data(params: &Params) -> CutoutData {
    match param(params, DATA) {
        Some(Value::Str(s)) => CutoutData::from_json(s),
        _ => CutoutData::default(),
    }
}

/// Says whether a model's files are here (the desktop app's AI host; [`installed_by`]).
static INSTALLED: std::sync::OnceLock<fn(&str) -> bool> = std::sync::OnceLock::new();

/// Tell [`model`] how to look whether a model is installed (the first call counts).
pub fn installed_by(f: fn(&str) -> bool) {
    let _ = INSTALLED.set(f);
}

/// The model id the instance's Quality asks for. Best without its files works with Fast, the one
/// AI Add-ons installs: a project from another computer, or the effect dragged from the Effects
/// panel, failed on every frame.
pub fn model(params: &Params) -> &'static str {
    let i = param(params, "quality").map(Value::as_enum).unwrap_or(1);
    let m = MODELS.get(i as usize).copied().unwrap_or(MODELS[0]);
    usable(m, |x| INSTALLED.get().is_none_or(|f| f(x)))
}

/// `m`, or the other model when only that one is installed.
fn usable(m: &'static str, installed: impl Fn(&str) -> bool) -> &'static str {
    if installed(m) {
        return m;
    }
    MODELS.iter().copied().find(|x| installed(x)).unwrap_or(m)
}

fn f(params: &Params, id: &str) -> f64 {
    let v = param(params, id).map(Value::as_f64).unwrap_or(0.0);
    if v.is_finite() { v } else { 0.0 }
}

/// What the last render of an instance met (the effect header's line).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    /// Every visible object's mask was the frame's own.
    Ready,
    /// A mask is still being made (a nearer one, or none, was drawn).
    Propagating,
    /// The frame came from the frozen frames.
    Frozen,
    /// Frozen, but this frame rendered live (a missing or changed frame, a
    /// changed setting).
    FrozenLive,
    /// A soft alpha isn't made yet: the Hard edge was drawn.
    RefiningEdges,
    /// Soft edges asked, the matting model isn't installed: the Hard edge was drawn.
    NeedsMattingModel,
    /// Exclude masks are set but nothing is picked (no prompt, no Include mask):
    /// the layer passes through untouched.
    ExcludeNeedsSubject,
}

fn statuses() -> &'static Mutex<HashMap<u32, Status>> {
    static S: OnceLock<Mutex<HashMap<u32, Status>>> = OnceLock::new();
    S.get_or_init(Default::default)
}

/// The status of instance `seed`'s last render (`None`: not rendered yet, or nothing to cut).
pub fn last_status(seed: u32) -> Option<Status> {
    statuses().lock().unwrap_or_else(PoisonError::into_inner).get(&seed).copied()
}

fn note_status(seed: u32, s: Option<Status>) {
    let mut m = statuses().lock().unwrap_or_else(PoisonError::into_inner);
    if m.len() > 4096 {
        m.clear();
    }
    match s {
        Some(s) => m.insert(seed, s),
        None => m.remove(&seed),
    };
}

/// The stamp Remove Background's stores key a source by. In a linear working space
/// its own: the models get encoded frames there now, and what was made from the raw linear
/// frames (embeddings, masks, on disk) mustn't pass for their results.
pub fn stamp_of(sf: &crate::source_frame::SourceFrame) -> u64 {
    // And a wide-gamut one's (its frames reach the models converted to sRGB since).
    (if sf.linear { sf.source ^ 0x1950_2950_e5c0_ded0 } else { sf.source }) ^ sf.model_space().salt()
}

/// The requests for source frame `frame` of `stamp`: one per visible object that has a segment
/// there (an object without anchors, or the frame outside the span, asks nothing).
pub fn requests(d: &CutoutData, stamp: u64, frame: i64, model: &'static str) -> Vec<CutoutReq> {
    d.objects
        .iter()
        .filter(|o| o.visible)
        .filter_map(|o| {
            let seg = d.segment_of(o.id, frame)?;
            let own = |i: Option<usize>| {
                let f = d.anchors.get(i?)?.frame;
                (seg.from != seg.to).then(|| (f, d.segment_key(&effectcraft_track::cutout::Segment { from: i, to: i, frames: [f, f] })))
            };
            let anchors = [own(seg.from), own(seg.to)];
            Some(CutoutReq { stamp, frame, object: o.id, model, segment_key: d.segment_key(&seg), segment: seg.frames, anchors })
        })
        .collect()
}

/// A mask as a plane (0–1); `None` when damaged.
pub fn mask_plane(m: &Mask) -> Option<Plane> {
    let n = m.w.checked_mul(m.h)?;
    if n == 0 || m.matte.len() != n {
        return None;
    }
    Some(Plane { w: m.w, h: m.h, data: m.matte.iter().map(|v| f32::from(*v) / 255.0).collect() })
}

/// The union of `masks` on the `w × h` layer grid (each mask covers the whole layer).
/// With `guide` (the picture's luma on that grid, [`guide_on_grid`]) the
/// model's 1024 masks are brought up edge-aware (the joint bilateral upsample, its reach
/// scaled with the resolution ratio), so the cutout's edges follow the picture's at full
/// resolution; without it, bilinear.
pub fn union_on_grid(masks: &[Arc<Mask>], w: usize, h: usize, guide: Option<&Plane>) -> Plane {
    let mut out = Plane::new(w, h);
    for m in masks {
        let Some(pl) = mask_plane(m) else { continue };
        let radius = ((w as f64 / pl.w.max(1) as f64).round() as usize).max(1);
        let up = resample(&pl, (w, h), Mapping::fit((pl.w, pl.h), (w, h)), guide.map(|g| (g, radius, GUIDED_EPS)));
        for (o, v) in out.data.iter_mut().zip(&up.data) {
            *o = o.max(*v);
        }
    }
    out
}

/// The guide of [`union_on_grid`]: `buf`'s luma on the `w × h` layer grid (placed
/// by the buffer's offset, as [`compose`] places the alpha; 0 outside the buffer).
pub fn guide_on_grid(buf: &Buf, w: usize, h: usize) -> Plane {
    let luma = Plane::luma(&buf.img);
    let (ox, oy) = (buf.offset[0].round() as i64, buf.offset[1].round() as i64);
    let mut g = Plane::new(w, h);
    g.data.par_chunks_mut(w.max(1)).enumerate().for_each(|(y, row)| {
        let by = y as i64 + oy;
        for (x, v) in row.iter_mut().enumerate() {
            let bx = x as i64 + ox;
            if bx >= 0 && by >= 0 && (bx as usize) < luma.w && (by as usize) < luma.h {
                *v = luma.data.get(by as usize * luma.w + bx as usize).copied().unwrap_or(0.0);
            }
        }
    });
    g
}

/// Choke (px, positive shrinks, negative grows) and Feather (px, the blur's radius ≈ 2σ), both
/// scaled by `scale` (layer grid pixels per layer pixel).
pub fn shape(alpha: Plane, choke: f64, feather: f64, scale: f64) -> Plane {
    shape_edge(alpha, Edge { choke, feather, ..Edge::default() }, scale)
}

/// Hollistic: the Edge settings, in the order they apply.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Edge {
    /// 0–100: rounds off a jagged or chattering outline; the edge stays as sharp as it was.
    pub smooth: f64,
    /// px: positive shrinks, negative grows.
    pub choke: f64,
    /// px: the blur's radius ≈ 2σ.
    pub feather: f64,
    /// −100–100 %: moves the soft edge out (positive) or in, inside the feather (with no
    /// feather, inside a one-pixel edge).
    pub shift: f64,
}

/// The longest Smooth blur (σ, layer px at Smooth 100).
pub const SMOOTH_MAX_SIGMA: f64 = 8.0;

impl Edge {
    /// The instance's Edge settings (non-finite values count as 0).
    pub fn of(params: &Params) -> Edge {
        Edge { smooth: f(params, "smooth"), choke: f(params, "choke"), feather: f(params, "feather"), shift: f(params, "shift") }
    }
}

/// Hollistic: [`shape`] with Smooth and Shift: Smooth, then Choke, then Feather, then Shift. Each
/// at 0 leaves the matte exactly as it was.
pub fn shape_edge(alpha: Plane, e: Edge, scale: f64) -> Plane {
    let mut a = alpha;
    let sm = (e.smooth.clamp(0.0, 100.0) / 100.0 * SMOOTH_MAX_SIGMA * scale).min(1000.0);
    if sm > 0.05 {
        // Blur the outline round, then make it sharp again: the 0.5 level keeps its place, with an
        // edge about a pixel wide (the blur's slope there is 1 / (σ√(2π))).
        let k = (sm * (2.0 * std::f64::consts::PI).sqrt()).max(1.0) as f32;
        a = crate::util::gauss_plane(&a, sm, sm).map(|v| ((v - 0.5) * k + 0.5).clamp(0.0, 1.0));
    }
    let c = (e.choke * scale).clamp(-1000.0, 1000.0);
    if c.abs() > 1e-3 {
        a = crate::util::morph_frac(&a, c.abs(), c < 0.0);
    }
    let s = (e.feather * scale).clamp(0.0, 1000.0) / 2.0;
    if s > 0.05 {
        a = crate::util::gauss_plane(&a, s, s);
    }
    let sh = (e.shift / 100.0).clamp(-1.0, 1.0);
    if sh.abs() > 1e-3 {
        if s <= 0.05 {
            let one = (0.75 * scale).max(0.3);
            a = crate::util::gauss_plane(&a, one, one);
        }
        // Levels on the soft edge: out moves the opaque level down, in moves the clear one up.
        let lo = (sh.min(0.0).abs() * 0.98) as f32;
        let hi = (1.0 - sh.max(0.0) * 0.98) as f32;
        a = a.map(|v| ((v - lo) / (hi - lo)).clamp(0.0, 1.0));
    }
    a
}

/// The output: the input keyed by `alpha` (layer grid, placed by the buffer's offset), the
/// matte in grey, or the background (the input keyed by the inverse).
fn compose(buf: &Buf, alpha: &Plane, output: u32) -> Buf {
    compose_with(buf, alpha, output, None)
}

/// [`compose`] with Replace Alpha's colours taken from `colours` (straight, layer
/// grid: Decontaminate's) where given.
fn compose_with(buf: &Buf, alpha: &Plane, output: u32, colours: Option<&[[f32; 3]]>) -> Buf {
    let colours = colours.filter(|c| c.len() == alpha.w * alpha.h);
    let (ox, oy) = (buf.offset[0].round() as i64, buf.offset[1].round() as i64);
    let mut out = Buf { img: Image::new(buf.img.width, buf.img.height), offset: buf.offset, scale: buf.scale, draw_scale: buf.draw_scale };
    out.img.rows_mut().for_each(|(by, row)| {
        for (bx, px) in row.iter_mut().enumerate() {
            let (x, y) = (bx as i64 - ox, by as i64 - oy);
            let a = if x >= 0 && y >= 0 && (x as usize) < alpha.w && (y as usize) < alpha.h { alpha.get(x as usize, y as usize) } else { 0.0 }.clamp(0.0, 1.0);
            let src = buf.img.get(bx as i64, by as i64);
            *px = match output {
                1 => {
                    let v = a * src[3];
                    [v, v, v, 1.0]
                }
                2 => {
                    let b = 1.0 - a;
                    [src[0] * b, src[1] * b, src[2] * b, src[3] * b]
                }
                _ => match colours.filter(|_| x >= 0 && y >= 0 && (x as usize) < alpha.w && (y as usize) < alpha.h) {
                    // Decontaminated straight colour, premultiplied again.
                    Some(c) => {
                        let s = c[y as usize * alpha.w + x as usize];
                        let k = a * src[3];
                        [s[0] * k, s[1] * k, s[2] * k, k]
                    }
                    None => [src[0] * a, src[1] * a, src[2] * a, src[3] * a],
                },
            };
        }
    });
    out
}

/// The masks of `reqs` from `host`, each with its object: the ones to draw and whether any frame
/// wasn't ready. and the objects whose masks were all the frame's own.
fn masks(host: &dyn EffectHost, reqs: &[CutoutReq]) -> (Vec<(u32, Arc<Mask>)>, bool, Vec<u32>) {
    let mut out = vec![];
    let mut pending = false;
    let mut stand_in: Vec<u32> = vec![];
    for r in reqs {
        match host.cutout_mask(r) {
            CutoutFrame::Ready(m) => out.push((r.object, m)),
            CutoutFrame::Pending { nearest } => {
                pending = true;
                stand_in.push(r.object);
                out.extend(nearest.map(|m| (r.object, m)));
            }
            CutoutFrame::Missing => {
                pending = true;
                stand_in.push(r.object);
            }
        }
    }
    let own = reqs.iter().map(|r| r.object).filter(|o| !stand_in.contains(o)).collect();
    (out, pending, own)
}

/// The cutout on the `w × h` layer grid (`scale` grid pixels per source pixel):
/// each visible object's mask, then its overrides covering source frame `sf` in order (Force In /
/// Force Out after the model, the most recent winning; `follow` ones carried by the flow), then
/// the union of the objects.
#[allow(clippy::too_many_arguments)]
pub fn objects_on_grid(
    host: Option<&dyn EffectHost>,
    d: &CutoutData,
    sf: &crate::source_frame::SourceFrame,
    found: &[(u32, Arc<Mask>)],
    w: usize,
    h: usize,
    scale: f64,
    guide: Option<&Plane>,
) -> Plane {
    objects_masked(host, d, sf, found, w, h, scale, guide, None)
}

/// The Include / Exclude masks' coverage on the layer grid (`None`: no slot set,
/// or the masks they name are gone).
#[derive(Clone, Debug, Default)]
pub struct LayerMasks {
    pub include: Option<Plane>,
    pub exclude: Option<Plane>,
}

/// The mask numbers (1-based, as the Mask popups count the layer's masks) of
/// `prefix`'s slots.
pub fn mask_slots(params: &Params, prefix: &str) -> Vec<usize> {
    (1..=MASK_SLOTS)
        .filter_map(|i| param(params, &format!("{prefix}/mask{i}")).map(Value::as_f64))
        .filter(|v| v.is_finite() && *v >= 1.0)
        .map(|v| v.round() as usize)
        .collect()
}

/// The coverage of the Include / Exclude masks on the `w × h` layer grid (`scale`
/// grid pixels per layer pixel; mask points are in effect space, the layer's for footage).
pub fn layer_masks(ctx: &EffectCtx, w: usize, h: usize, scale: f64) -> LayerMasks {
    let cov = |prefix: &str| -> Option<Plane> {
        let polys: Vec<(Vec<[f64; 2]>, bool)> = mask_slots(ctx.params, prefix)
            .into_iter()
            .filter_map(|i| ctx.env.mask(i))
            .filter(|m| m.points.len() >= 3)
            .map(|m| (m.points.iter().map(|q| [q[0] * scale, q[1] * scale]).collect(), m.inverted))
            .collect();
        (!polys.is_empty()).then(|| crate::color_fx::polys_coverage(w, h, &polys))
    };
    LayerMasks { include: cov("include"), exclude: cov("exclude") }
}

/// [`objects_on_grid`] with the layer's Include / Exclude masks applied to each
/// visible object after its model mask and before its overrides (model < masks < overrides).
/// With masks and no visible object: the include area less the exclude area.
#[allow(clippy::too_many_arguments)]
pub fn objects_masked(
    host: Option<&dyn EffectHost>,
    d: &CutoutData,
    sf: &crate::source_frame::SourceFrame,
    found: &[(u32, Arc<Mask>)],
    w: usize,
    h: usize,
    scale: f64,
    guide: Option<&Plane>,
    masks: Option<&LayerMasks>,
) -> Plane {
    objects_edged(host, d, sf, found, w, h, scale, guide, masks, None)
}

/// [`objects_masked`] with each object's edges made by `edges` (Edge Mode, Refine
/// Edge strokes; `None`: the guided upsample) after its model mask and before the masks and the
/// overrides. The pair's slice: the objects whose masks are the frame's own (a soft alpha is made
/// only from those).
#[allow(clippy::too_many_arguments)]
pub fn objects_edged(
    host: Option<&dyn EffectHost>,
    d: &CutoutData,
    sf: &crate::source_frame::SourceFrame,
    found: &[(u32, Arc<Mask>)],
    w: usize,
    h: usize,
    scale: f64,
    guide: Option<&Plane>,
    masks: Option<&LayerMasks>,
    edges: Option<(&edges::Edger, &[u32])>,
) -> Plane {
    use effectcraft_track::cutout::overrides as ovr;
    let mut out = Plane::new(w, h);
    let inc = masks.and_then(|m| m.include.as_ref()).filter(|p| p.data.len() == w * h);
    let exc = masks.and_then(|m| m.exclude.as_ref()).filter(|p| p.data.len() == w * h);
    let apply_masks = |pl: &mut Plane| {
        if let Some(c) = inc {
            ovr::apply(&mut pl.data, &c.data, OverrideKind::In);
        }
        if let Some(c) = exc {
            ovr::apply(&mut pl.data, &c.data, OverrideKind::Out);
        }
    };
    if inc.is_some() && !d.objects.iter().any(|o| o.visible) {
        apply_masks(&mut out);
        return out;
    }
    for o in d.objects.iter().filter(|o| o.visible) {
        let mine: Vec<Arc<Mask>> = found.iter().filter(|(id, _)| *id == o.id).map(|(_, m)| m.clone()).collect();
        // Refine Edge strokes are areas for the edges, not forces.
        let ovs: Vec<&Override> = d.overrides_at(o.id, sf.index).into_iter().filter(|o| o.kind != OverrideKind::Refine).collect();
        if mine.is_empty() && ovs.is_empty() && inc.is_none() {
            continue;
        }
        let mut pl = union_on_grid(&mine, w, h, guide);
        if let Some((e, own)) = edges
            && !mine.is_empty()
        {
            pl = e.object(o.id, pl, &mine, own.contains(&o.id));
        }
        apply_masks(&mut pl);
        for ov in ovs {
            let pts = match host {
                Some(hh) => crate::autocutout_follow::carried(hh, sf, ov),
                None => ov.points.clone(),
            };
            let cov = effectcraft_track::cutout::overrides::coverage(&pts, ov.radius, w, h, scale as f32);
            effectcraft_track::cutout::overrides::apply(&mut pl.data, &cov, ov.kind);
        }
        for (a, v) in out.data.iter_mut().zip(&pl.data) {
            *a = a.max(*v);
        }
    }
    out
}

fn render(ctx: &EffectCtx, buf: Buf) -> Buf {
    if ctx.adjustment {
        return buf;
    }
    let Some(host) = ctx.env.host else { return buf };
    let d = data(ctx.params);
    // Nothing prompted yet (or the layer has no source frames): the layer as it is.
    let Some(sf) = host.source_frame() else {
        note_status(ctx.seed, None);
        return buf;
    };
    let sc = if buf.scale > 0.0 { buf.scale } else { 1.0 };
    let (w, h) = (((ctx.layer_size[0] * sc).round() as usize).max(1), ((ctx.layer_size[1] * sc).round() as usize).max(1));
    let output = param(ctx.params, "output").map(Value::as_enum).unwrap_or(0);
    // A frozen frame: the sidecar's matte, whatever the model, the cache and the
    // prompts say (not while Freeze itself takes the live matte).
    let mut frozen_live = false;
    if !frozen::capturing(ctx.seed, sf.index) {
        match frozen::lookup(ctx.params, ctx.layer_size, ctx.fps(), sf.index) {
            frozen::Found::Frame(pl) => {
                note_status(ctx.seed, Some(Status::Frozen));
                let a = if (pl.w, pl.h) == (w, h) { pl } else { resample(&pl, (w, h), Mapping::fit((pl.w, pl.h), (w, h)), None) };
                return compose(&buf, &a, output);
            }
            frozen::Found::Live(_) => frozen_live = true,
            frozen::Found::No => {}
        }
    }
    let lm = layer_masks(ctx, w, h, sc);
    let reqs = requests(&d, stamp_of(&sf), sf.index, model(ctx.params));
    // An object with only overrides on this frame still draws them.
    if lm.include.is_none()
        && reqs.is_empty()
        && !d.objects.iter().any(|o| o.visible && (!d.segments(o.id).is_empty() || !d.overrides_at(o.id, sf.index).is_empty()))
    {
        // Exclude alone has no subject to cut from: the layer, untouched.
        note_status(ctx.seed, lm.exclude.is_some().then_some(Status::ExcludeNeedsSubject));
        return buf;
    }
    // Edge Mode resolved for the shot before a pending mask marks the frame's AI
    // step failed (3388 would then keep no verdict: every pending frame would read the shot again).
    let es = edges::settings(ctx.params);
    let resolved = edges::resolve(&es, host, &d, &sf);
    edges::note_resolved(ctx.seed, resolved);
    let (found, pending, own) = masks(host, &reqs);
    if pending {
        // A final render stops here (the host counts it only then); a preview draws the
        // nearest masks. that frame is provisional: kept out of the layer
        // and disk caches (the mask epoch in their keys restarts in every process, and an
        // export would take a cached preview frame instead of stopping).
        host.provisional();
        host.ai_step_failed(&format!("Remove Background: source frame {} isn't ready", sf.index));
    }
    // The guide and the edges compare encoded colour; Decontaminate's stays `buf`'s.
    let encoded = sf.model_space().conversion().is_some().then(|| Buf {
        img: crate::ai_matte::model_frame(&buf.img, sf.model_space()),
        offset: buf.offset,
        scale: buf.scale,
        draw_scale: buf.draw_scale,
    });
    let guide = guide_on_grid(encoded.as_ref().unwrap_or(&buf), w, h);
    // The edges: Edge Mode resolved for the shot, and the Refine Edge strokes.
    let edger = (resolved.mode != edges::Mode::Plain || edges::has_refine(&d, sf.index))
        .then(|| edges::Edger::new(host, &d, &sf, &reqs, model(ctx.params), es, resolved.mode, &buf, encoded.as_ref(), &guide, w, h, sc, ctx.layer_size));
    let cut = objects_edged(Some(host), &d, &sf, &found, w, h, sc, Some(&guide), Some(&lm), edger.as_ref().map(|e| (e, own.as_slice()))); // overrides; masks
    let phase = edger.as_ref().map(edges::Edger::phase).unwrap_or_default();
    // A frozen instance rendering live says so first.
    note_status(
        ctx.seed,
        Some(if frozen_live {
            Status::FrozenLive
        } else if pending {
            Status::Propagating
        } else if phase == edges::Phase::Refining {
            Status::RefiningEdges
        } else if phase == edges::Phase::NeedsModel {
            Status::NeedsMattingModel
        } else {
            Status::Ready
        }),
    );
    let alpha = shape_edge(cut, Edge::of(ctx.params), sc); // Hollistic: with Smooth and Shift
    frozen::captured(ctx.seed, sf.index, &alpha); // What Freeze writes
    // Decontaminate inside the soft band.
    let colours = match (&edger, es.decontaminate) {
        (Some(e), true) => e.soft_band().and_then(|b| edges::decontaminate(&e.rgb, &alpha, &b, es.width, sc)),
        _ => None,
    };
    compose_with(&buf, &alpha, output, colours.as_deref())
}

#[cfg(test)]
#[path = "autocutout_tests.rs"]
mod tests;

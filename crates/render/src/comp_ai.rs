//! Composition Settings ▸ AI in the renderer (the
//! options: `effectcraft_project::comp_ai`).
//!
//! - **Fill frames ▸ Auto** ([`fill_auto`]): an eligible layer renders as if its Frame Blending
//!   switch were AI ([`switch_of`], one line in `frame_blend_mode`), so the frames, the caches,
//!   prefetch and the export's AI wait are Frame Blending ▸ AI's exactly (no
//!   separate Flow mode; Fill Auto in Neural quality equals Flow Retime Neural by
//!   construction). Like the AI switch it needs the comp's Frame Blending switch on. Frame
//!   interpolation runs before the layer's effects, so a depth effect on the layer reads the
//!   interpolated frames.
//! - **Upscale ▸ Auto** ([`auto_upscale`], one call after the layer's effects in
//!   `content_buf_timed`): footage layers drawn larger than their pixels go through AI Upscale's
//!   Scale ▸ Auto (the plan: ≤ 1 passes through, ≤ 2 → 2×, else 4×, resampled to the need;
//!   its caches, its draft rule and its failure report, which stops an export), with
//!   the comp's model. It runs last, so effects and Flow Retime work at the source size.
//!
//! Explicit choices win: a layer's own Frame Blending mode or Flow Retime effect turns Fill Auto
//! off for it, an AI Upscale effect turns Upscale Auto off for it.
//!
//! **Fill frames ▸ Auto, quality Good** ([`fill_good`]): an eligible layer renders
//! through an **implicit Flow Retime** instance ([`implicit_group`]: Cel Synth, Quality Good,
//! Drawings Auto, the other parameters at their defaults) applied before its own effects
//! ([`implicit_retime`], one line at the top of the renderer's effect stack: Flow Retime reads the
//! footage, so it goes before `cover` and CC Composite's `original`). No Frame Blending mode is
//! involved (no `FrameBlend::Flow`); [`fill_auto`] (Frame Blending ▸ AI) is the Neural
//! quality only. The layer keys fold the choice in ([`fill_key`]); the drawings analysis treats
//! the implicit instance like an explicit one (`flow_drawings`: its uid is [`IMPLICIT_UID`]).

use effectcraft_effects::{Buf, EffectCtx, EffectEnv};
use effectcraft_keyframe::Value;
use effectcraft_project::comp_ai::FillQuality;
use effectcraft_project::{Comp, FootageKind, FrameBlend, GroupKind, ItemKind, Layer, LayerSource, Project, PropGroup, Uid};

use crate::{EvalCtx, FxHost, FxStep, FxTarget, Renderer};

/// Whether `layer` has an enabled effect `id` that renders (its Effects switch on).
fn has_effect(layer: &Layer, id: &str) -> bool {
    layer.switches.effects
        && layer.effects().is_some_and(|fx| fx.groups().any(|g| g.enabled && matches!(&g.kind, GroupKind::Effect { effect } if effect == id)))
}

/// The rate `layer`'s source has its own frames at: a video footage item's (stills and audio
/// have none) or a precomp's.
fn source_fps(project: &Project, layer: &Layer) -> Option<f64> {
    let fps = match &layer.source {
        LayerSource::Footage { item } => match &project.item(*item)?.kind {
            ItemKind::Footage(f) if f.has_video && matches!(f.kind, FootageKind::Video | FootageKind::Sequence) => f.frame_rate.as_f64(),
            _ => return None,
        },
        LayerSource::Comp { item } => project.comp(*item)?.frame_rate.as_f64(),
        _ => return None,
    };
    (fps.is_finite() && fps > 0.0).then_some(fps)
}

/// Fill frames ▸ Auto gives `layer` of `comp` AI in-betweens: the comp's option is Auto, the
/// layer is a video footage or precomp layer (not an adjustment layer), its Frame Blending switch
/// is Off (an explicit mode wins), it has no enabled Flow Retime (the effect wins), and it is
/// slowed or lower-rate (its source rate below the comp's, stretched past 100 %, or Time Remap
/// on). The comp's own Frame Blending switch is the caller's ([`switch_of`] leaves it out).
///
/// At Fill quality Neural only ([`fill_eligible`] is the rule; Good renders through
/// [`fill_good`]).
pub fn fill_auto(project: &Project, comp: &Comp, layer: &Layer) -> bool {
    fill_eligible(project, comp, layer) && comp.ai.as_ref().is_some_and(|a| a.fill_quality == FillQuality::Neural)
}

/// The Fill frames ▸ Auto rule, whatever the quality (see [`fill_auto`]).
pub fn fill_eligible(project: &Project, comp: &Comp, layer: &Layer) -> bool {
    if !comp.ai.as_ref().is_some_and(|a| a.fill_auto()) {
        return false;
    }
    if layer.switches.adjustment || layer.switches.frame_blend != FrameBlend::Off || has_effect(layer, effectcraft_effects::flow_retime::ID) {
        return false;
    }
    let Some(fps) = source_fps(project, layer) else { return false };
    fps < comp.frame_rate.as_f64() - 0.01 || layer.stretch.abs() > 100.0 + 1e-9 || layer.props.get("timeRemap").is_some()
}

/// The Frame Blending switch the renderer reads for `layer` of `comp`: its own, or AI where
/// [`fill_auto`] applies. Without the comp's Frame Blending switch (the caller's).
pub fn switch_of(project: &Project, comp: &Comp, layer: &Layer) -> FrameBlend {
    if fill_auto(project, comp, layer) { FrameBlend::Ai } else { layer.switches.frame_blend }
}

/// Upscale ▸ Auto applies to `layer` of `comp`: the comp's option is Auto (or 4K UHD, which stores
/// Auto), the layer shows a visual footage item (not an adjustment layer) and has no enabled AI
/// Upscale effect (the effect wins).
pub fn upscale_auto(_project: &Project, _comp: &Comp, _layer: &Layer) -> bool {
    // Composition AI upscale is retired. A leftover flag does not upscale.
    false
}

/// What Upscale ▸ Auto's model is now, as a key part: `comp` has Upscale ▸ Auto
/// (or 4K UHD) with the model on Auto, which means AI Engine ▸ Defaults' upscaler (or the first
/// installed one: `ai_auto::resolve`). A changed default re-keys the comp's cached frames. `None`
/// for a comp without it, or with an explicit model (the comp's own settings name that).
pub fn auto_model_key(_comp: &Comp) -> Option<u64> {
    // The comp flag no longer chooses a model. AI Upscale's own Auto does.
    None
}

/// Retired: Composition AI upscale is no longer applied; retained as a false stub for tests.
pub fn will_upscale(_r: &Renderer, _ctx: &EvalCtx, _layer: &Layer) -> bool {
    false
}

// ---------------------------------------------------------------- Fill frames ▸ Good

/// The implicit Flow Retime instance's uid (never a project uid: those count up from 1).
pub const IMPLICIT_UID: Uid = u64::MAX - 0x1210;

/// The effect-host index the implicit instance runs at (before every effect of the stack).
pub(crate) const IMPLICIT_INDEX: usize = usize::MAX - 0x1210;

/// Fill frames ▸ Auto at quality Good gives `layer` of `comp` Flow Retime's Cel Synth in-betweens
/// ([`fill_eligible`]; not a collapsed precomp, which renders in the comp around it). Like the AI
/// switch it needs the comp's Frame Blending switch on.
pub fn fill_good(project: &Project, comp: &Comp, layer: &Layer) -> bool {
    comp.enable_frame_blending
        // And Best (the same instance at Quality ▸ Best).
        && comp.ai.as_ref().is_some_and(|a| matches!(a.fill_quality, FillQuality::Good | FillQuality::Best))
        && !(layer.switches.collapse && matches!(layer.source, LayerSource::Comp { .. }))
        && fill_eligible(project, comp, layer)
}

/// The implicit instance of Fill frames ▸ Good: Flow Retime with Interp ▸ Cel Synth, Quality ▸
/// Good, Drawings ▸ Auto, Segment Anchors off, everything else at its default (the same for every layer: its
/// parameters are static, so its uids are fixed). `None` if the effect isn't registered.
pub fn implicit_group() -> Option<PropGroup> {
    implicit_group_at(FillQuality::Good)
}

/// [`implicit_group`] for Fill frames' quality `q`: Best's runs at Quality ▸ Best
/// (Neural and Good: Good).
pub fn implicit_group_at(q: FillQuality) -> Option<PropGroup> {
    let spec = effectcraft_effects::flow_retime::spec()?;
    let mut next = IMPLICIT_UID - 1000;
    let mut g = effectcraft_effects::instantiate(spec, &mut effectcraft_project::build::Ids(&mut next), spec.name, [0.0, 0.0]);
    g.uid = IMPLICIT_UID;
    let set = |g: &mut PropGroup, id: &str, v: Value| {
        if let Some(p) = g.get_mut(id) {
            p.value = v;
        }
    };
    set(&mut g, "interp", Value::Enum(4));
    set(&mut g, "quality", Value::Enum(if q == FillQuality::Best { 2 } else { 1 }));
    set(&mut g, "drawings", Value::Enum(1));
    // Segment Anchors off: Fill frames renders (and `ai::flow_opts_key`) as before.
    set(&mut g, effectcraft_effects::flow_retime::SEGMENT_ANCHORS, Value::Bool(false));
    // And Tracking Prep None (new instances: Lines now): Fill frames
    // flows as in earlier versions, and as `ai::flow_opts_key` keys it.
    set(&mut g, "trackingPrep", Value::Enum(0));
    Some(g)
}

/// `comp`'s Fill frames quality (Neural without AI options).
fn quality_of(comp: &Comp) -> FillQuality {
    comp.ai.as_ref().map_or(FillQuality::Neural, |a| a.fill_quality)
}

/// The implicit instance of `layer` when [`fill_good`] applies to it.
pub fn implicit_of(project: &Project, comp: &Comp, layer: &Layer) -> Option<PropGroup> {
    fill_good(project, comp, layer).then(|| implicit_group_at(quality_of(comp))).flatten()
}

/// What Fill frames adds to `layer`'s cache keys: its quality where it applies (Neural: Frame
/// Blending ▸ AI; Good: the implicit instance's parameters); `None` where it doesn't.
pub fn fill_key(project: &Project, comp: &Comp, layer: &Layer) -> Option<u64> {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    if fill_good(project, comp, layer) {
        (0x1210_u64, format!("{:?}", implicit_group_at(quality_of(comp)))).hash(&mut h);
    } else if fill_auto(project, comp, layer) {
        0x0520_u64.hash(&mut h);
    } else {
        return None;
    }
    Some(h.finish())
}

/// What a draft of `layer` adds to its cache keys: a draft only looks a pair's
/// flow up (a miss cross-fades), so a Flow Retime layer's draft (or Fill frames ▸ Good's) changes
/// when a flow arrives (a render, Analyze Motion): the flow library's generation. `None` for a
/// full render and other layers.
pub fn draft_flow_key(project: &Project, comp: &Comp, layer: &Layer, draft: bool) -> Option<u64> {
    (draft && (crate::ai::layer_uses_ai_frames(project, comp, layer) || fill_good(project, comp, layer))).then(effectcraft_effects::flow_lib::generation)
}

/// Fill frames ▸ Good on `layer`'s effect stack target (in effect space from `origin`): the
/// implicit Flow Retime, before the layer's own effects (`run_effect_stack`'s first line). Not on
/// an adjustment layer, not for a layer input without effects (`limit` 0: the source the retime
/// itself reads) and not under a forced source position (Flow Retime's own reads). On the GPU
/// when the accelerator takes Flow Retime (Motion Weighted / Cel Synth), else the CPU.
pub(crate) fn implicit_retime(r: &Renderer, ctx: &EvalCtx, layer: &Layer, adjustment: bool, limit: usize, origin: [f64; 2], target: &mut dyn FxTarget) {
    if adjustment || limit == 0 || crate::flow_host::forced(r, layer).is_some() {
        return;
    }
    let Some(g) = implicit_of(ctx.project, ctx.comp, layer) else { return };
    let Some(spec) = effectcraft_effects::flow_retime::spec() else { return };
    let params = effectcraft_effects::flatten_params(&g, &mut |pr| ctx.value(layer, pr));
    let layer_size = ctx.effect_bounds(layer).0;
    let host = FxHost { r, ctx, layer, origin, index: std::sync::atomic::AtomicUsize::new(IMPLICIT_INDEX), stash: Default::default(), original: None };
    let env = EffectEnv {
        host: Some(&host),
        comp_time: ctx.time.seconds(),
        frame_rate: ctx.comp.frame_rate.as_f64(),
        working_space: r.pipe.space,
        working_linear: r.pipe.linear,
        ..EffectEnv::default()
    };
    let ectx = || EffectCtx { params: &params, time: layer.layer_time(ctx.time).seconds(), layer_size, seed: g.uid as u32, adjustment: false, env };
    if let Some(a) = r.active_accel()
        && a.supports_effect(spec.id)
        && target.gpu(&[FxStep { spec, ctx: ectx() }])
    {
        return;
    }
    let ectx = ectx();
    target.cpu(&mut |buf| {
        let mut out = effectcraft_effects::apply(spec, &ectx, buf);
        r.pipe.quantize(&mut out.img);
        out
    });
}

/// `layer`'s input before its first effect at `ctx`'s time when Fill frames ▸
/// Good retimes it: the implicit retime's frame (`run_effect_stack` runs it before effect 0, but
/// [`Renderer::layer_input`] with no effects skips it). `None` where the plain input is that frame.
/// `EffectHost::self_at` reads it for an effect first in the stack (Facet Trace's held frame).
pub(crate) fn retimed_input(r: &Renderer, ctx: &EvalCtx, layer: &Layer) -> Option<Buf> {
    if layer.switches.adjustment || crate::flow_host::forced(r, layer).is_some() {
        return None;
    }
    implicit_of(ctx.project, ctx.comp, layer)?;
    // Kept in the layer cache (an effect's copies read the frames the
    // previous output frames read; a draft's provisional cross-fade isn't kept, `LayerCache::insert`).
    let key = retimed_key(r, ctx, layer);
    if let Some((b, _)) = r.cached(key) {
        return Some((*b).clone());
    }
    // Kept with the source files it read (`Renderer::recorded`).
    let (buf, files) = r.recorded(key, |r| {
        let ctx = &r.with_reads(ctx);
        let raw = r.layer_input(ctx, layer, 0)?;
        let mut target = crate::accel::CpuFx { accel: r.active_accel(), levels: r.pipe.levels, buf: Some((*raw).clone()) };
        implicit_retime(r, ctx, layer, false, 1, ctx.effect_bounds(layer).1, &mut target);
        target.buf
    });
    let buf = buf?;
    if key.is_none() {
        return Some(buf);
    }
    Some((*r.keep(key, std::sync::Arc::new(buf), &files).0).clone())
}

/// The layer cache key of [`retimed_input`]'s frame: the key of the input
/// through the first effect (it folds the implicit instance's terms: Fill frames, the drawings, a
/// draft's flows), derived, so it is neither that input's nor the plain source's.
pub(crate) fn retimed_key(r: &Renderer, ctx: &EvalCtx, layer: &Layer) -> Option<u64> {
    let key = r.cache.and_then(|_| crate::cache::input_key(ctx, layer, r.raster_scale(ctx, layer), r.opts.draft, r.mb_on(ctx, layer), 1));
    r.content_key(ctx, layer, key).map(|k| crate::cache::derive(k, 0x2442_7e71))
}

/// `layer` of `comp` shows a new picture on every comp frame from in-betweens: Fill
/// frames ▸ Auto at Neural with the comp's Frame Blending switch on (Frame Blending ▸ AI,
/// `frame_blend_mode`'s rule), at Good / Best ([`fill_good`]), or an enabled Flow Retime instance
/// (its own Speed / Source Frame too). Generative Fill fills each such comp frame on its own.
pub fn shows_in_betweens(project: &Project, comp: &Comp, layer: &Layer) -> bool {
    (comp.enable_frame_blending && fill_auto(project, comp, layer))
        || fill_good(project, comp, layer)
        || has_effect(layer, effectcraft_effects::flow_retime::ID)
}

/// What a fill reads of `layer` at `ctx`'s time: its input before its effects
/// ([`Renderer::layer_input`] with none), or where a Flow Retime step makes the frames the layer
/// shows, that step's frame: the input through its first enabled Flow Retime instance (and the
/// effects above it), else Fill frames ▸ Good / Best's implicit retime ([`retimed_input`]).
/// Fill frames ▸ Neural needs nothing more: its in-betweens are the input's Frame Blending.
pub fn fill_read(r: &Renderer, ctx: &EvalCtx, layer: &Layer) -> Option<std::sync::Arc<Buf>> {
    if let Some(k) = flow_index(layer) {
        return r.layer_input(ctx, layer, k + 1);
    }
    if let Some(buf) = retimed_input(r, ctx, layer) {
        return Some(std::sync::Arc::new(buf));
    }
    r.layer_input(ctx, layer, 0)
}

/// The stack index of `layer`'s first enabled Flow Retime instance, where its
/// effects render (not an adjustment layer, its Effects switch on).
fn flow_index(layer: &Layer) -> Option<usize> {
    if layer.switches.adjustment || !layer.switches.effects {
        return None;
    }
    layer.effects()?.groups().position(|g| g.enabled && matches!(&g.kind, GroupKind::Effect { effect } if effect == effectcraft_effects::flow_retime::ID))
}

/// [`fill_read`] with the layer's masks off, where it reads through a Flow
/// Retime step: the same in-between without the hole (box tightening keys the hole's pixels
/// against it). `None` where the fill reads the plain input: its unmasked picture is
/// [`Renderer::layer_source`]. The masks' group is left out of a copy of the layer, so the copy's
/// frames have their own cache keys.
pub fn fill_read_unmasked(r: &Renderer, ctx: &EvalCtx, layer: &Layer) -> Option<std::sync::Arc<Buf>> {
    let implicit = !layer.switches.adjustment && crate::flow_host::forced(r, layer).is_none() && implicit_of(ctx.project, ctx.comp, layer).is_some();
    if flow_index(layer).is_none() && !implicit {
        return None;
    }
    let mut bare = layer.clone();
    bare.props.children.retain(|c| !matches!(c, effectcraft_project::Node::Group(g) if g.match_id == "masks"));
    fill_read(r, ctx, &bare)
}

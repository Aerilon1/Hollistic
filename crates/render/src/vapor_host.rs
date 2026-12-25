//! What a stateful effect keys its state by
//! ([`effectcraft_effects::EffectHost::input_identity`]: Facet Trace's held frames).
//!
//! A layer's identity covers everything that makes its input pixels **at every time**, so a
//! stateful effect can reuse states simulated in earlier renders: the source (a footage item's
//! decoded identity, once per project revision through [`crate::key_memo`]; a precomp's content
//! key, the walk of its nested comps; a solid's settings), the layer's timing (start, in / out,
//! stretch, Time Remap is a property), its switches, masks and every property group except the
//! Transform, and its effects **before** `upto` (all of them for another layer), with every
//! keyframe and expression as written; and Composition Settings ▸ AI's part in
//! its pixels (Fill frames, Upscale ▸ Auto's model). Expression *results* that read other layers are not
//! covered here; the effect hashes its own evaluated parameters per frame.

use std::hash::{Hash, Hasher};

use effectcraft_project::{ItemKind, Layer, LayerSource, Node};

use crate::Renderer;
use crate::eval::EvalCtx;

fn hash_debug(h: &mut impl Hasher, v: &impl std::fmt::Debug) {
    format!("{v:?}").hash(h);
}

/// What else changes `layer`'s input pixels without an edit of the layer
/// (the layer cache's `cache::key_any` terms that hold at every time): the colour pipeline, frame
/// blending and, on a layer with an AI step, whether this is a draft (AI steps pass the layer
/// through while scrubbing) and the installed models' fingerprints (a frame read before the AI
/// runtime was up). Without them a sim simulated while scrubbing kept its smoke in the final
/// render and the export.
fn render_state(r: &Renderer, ctx: &EvalCtx, layer: &Layer, upto: Option<usize>) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    crate::color::Pipe::of(&r.project.settings).key().hash(&mut h);
    ctx.comp.enable_frame_blending.hash(&mut h);
    let ai_footage = match &layer.source {
        LayerSource::Footage { item } => r.project.item(*item).is_some_and(|it| matches!(&it.kind, ItemKind::Footage(f) if f.ai_live())),
        _ => false,
    };
    let cutout = crate::cutout_store::state_hash(layer, upto);
    let ai = ai_footage
        || cutout.is_some()
        || crate::cache::uses_ai_matte(layer)
        || crate::cache::uses_ai_restore(layer)
        || crate::ai::layer_uses_ai_frames(r.project, ctx.comp, layer)
        // Fill frames ▸ Good / Best's implicit Flow Retime cross-fades a
        // draft's unmeasured pairs, as an explicit one does.
        || crate::comp_ai::fill_good(r.project, ctx.comp, layer);
    if ai {
        r.opts.draft.hash(&mut h);
        cutout.hash(&mut h);
        crate::ai::processor_fingerprint().hash(&mut h);
        crate::ai::fingerprint().hash(&mut h);
        effectcraft_effects::ai_matte::matter_fingerprint().hash(&mut h);
        effectcraft_effects::ai_filters::restorer_fingerprint().hash(&mut h);
    }
    // And `key_any`'s other terms that hold at every time: Composition Settings ▸
    // AI (Fill frames' quality retimes the layer with no AI switch on it; Upscale ▸ Auto's model
    // changes another layer's pixels), Best's flow model, the flow options, Cel Synth's version,
    // pending vs ready drawings and the files its effects read. Without them a sim simulated on
    // the old input continued on the new one.
    crate::comp_ai::fill_key(r.project, ctx.comp, layer).hash(&mut h);
    crate::ai::best_model_key(r.project, ctx.comp, layer).hash(&mut h);
    crate::ai::flow_opts_key(r.project, ctx.comp, layer).hash(&mut h);
    crate::ai::cel_synth_key(r.project, ctx.comp, layer).hash(&mut h);
    crate::flow_drawings::state_hash_upto(r.project, ctx.comp_id, layer, upto).hash(&mut h);
    effectcraft_effects::file_stamp::layer_files_key(layer, upto).hash(&mut h);
    h.finish()
}

/// The identity of `layer`'s input up to its effect `upto` (exclusive; `None`: every effect).
pub(crate) fn input_identity(r: &Renderer, ctx: &EvalCtx, layer: &Layer, upto: Option<usize>) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    0x7a90_f1d1_u64.hash(&mut h);
    ctx.comp_id.hash(&mut h);
    ctx.comp.frame_rate.as_f64().to_bits().hash(&mut h);
    (ctx.comp.width, ctx.comp.height).hash(&mut h);
    layer.id.hash(&mut h);
    hash_debug(&mut h, &layer.source);
    (layer.start_time, layer.in_point, layer.out_point, layer.stretch.to_bits()).hash(&mut h);
    hash_debug(&mut h, &layer.switches.pixels());
    match &layer.source {
        LayerSource::Footage { item } => {
            if let Some(it) = r.project.item(*item)
                && let ItemKind::Footage(f) = &it.kind
            {
                crate::key_memo::footage_identity(r.project, *item, f, || crate::flow_host::footage_id(r, *item, f)).hash(&mut h);
                hash_debug(&mut h, &it.proxy);
            }
        }
        LayerSource::Comp { item } => {
            crate::key_memo::comp_content_key(r.project, *item).hash(&mut h);
        }
        LayerSource::Solid { item } => {
            if let Some(it) = r.project.item(*item) {
                hash_debug(&mut h, &it.kind);
            }
        }
        _ => {}
    }
    render_state(r, ctx, layer, upto).hash(&mut h);
    for c in &layer.props.children {
        match c {
            Node::Group(g) if g.match_id == "transform" => {}
            Node::Group(g) if layer.effects().is_some_and(|fx| std::ptr::eq(fx, g)) => {
                for (i, e) in g.groups().enumerate() {
                    if upto.is_some_and(|n| i >= n) {
                        break;
                    }
                    hash_debug(&mut h, e);
                }
            }
            other => hash_debug(&mut h, other),
        }
    }
    h.finish()
}

//! Occlusion culling. A 2D layer that paints every canvas pixel fully opaque
//! with Normal blending replaces whatever is below it, so the layers under the topmost such
//! layer (the *occluder*) are neither decoded nor composited: both `draw_comp`s (CPU
//! `Renderer::draw_comp`, GPU `walk::draw_comp`) walk [`drawn_layers`] instead of
//! `Renderer::visible_layers`. Output pixels are byte-identical.
//!
//! Conservative by design: any doubt draws the layer. An occluder is a plain solid, or plain
//! footage without alpha (`AlphaMode::Ignore`: the import probe's "no alpha channel", or
//! Interpret Footage ▸ Ignore), placed pixel-exactly (scale 1 in output pixels, whole-pixel
//! offset) over the whole canvas at this render's scale, with nothing on it that could leave a
//! pixel less than opaque or change how it blends. Layers below that a drawn layer reads (track
//! mattes, `Value::Layer` parameters, Displacement Map sources) are fetched by reference, not
//! by the stack walk, so culling doesn't touch them. 3D compose (`three_d::compose`) and every
//! other caller of `visible_layers` are unaffected.
//!
//! Footage occluders are checked against the frame they will draw: the probe asks the
//! [`crate::FootageSource`] for the same frame `Renderer::source` asks for (the media pool keeps
//! it, so the draw that follows doesn't decode again) and requires its size and an opaque
//! border. A missing file or a frame that fails to decode draws nothing, which would show the
//! layers below: such a layer is never an occluder.

use std::sync::atomic::{AtomicBool, Ordering};

use effectcraft_color::BlendMode;
use effectcraft_effects::Buf;
use effectcraft_project::{AlphaMode, FieldOrder, FootageKind, FrameBlend, ItemId, ItemKind, Layer, LayerSource, PropGroup, Quality};

use crate::{EvalCtx, Image, Renderer, styles};

static ENABLED: AtomicBool = AtomicBool::new(true);

/// Turn culling on or off for the whole process (default on): `effectcraft-cli bench --no-cull`
/// and the tests compare against the unculled walk.
#[doc(hidden)]
pub fn set_enabled(on: bool) {
    ENABLED.store(on, Ordering::Relaxed);
}

/// Whether culling is on (see [`set_enabled`]).
#[doc(hidden)]
pub fn enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

/// The layers a `draw_comp` walks: `visible` (bottom to top, as `Renderer::visible_layers` gives
/// them) without every layer below the topmost occluder. The occluder itself and everything
/// above it (adjustment layers included) are kept. `canvas` is the canvas size in output pixels.
pub fn drawn_layers<'a>(r: &Renderer<'a>, ctx: &EvalCtx<'a>, mut visible: Vec<&'a Layer>, canvas: (u32, u32)) -> Vec<&'a Layer> {
    if !enabled() || visible.len() < 2 || !plain_walk(r) {
        return visible;
    }
    // Top down; the bottom layer has nothing below it to cull.
    if let Some(i) = (1..visible.len()).rev().find(|&i| occludes(r, ctx, visible[i], canvas)) {
        visible.drain(..i);
    }
    visible
}

/// The walk draws its own comp straight into a canvas of its own size: not through a collapsed
/// precomp (outer matrix, opacity, motion blur of the precomp layers, collapsed 3D), and not a
/// host read with a forced source position (Flow Retime).
fn plain_walk(r: &Renderer) -> bool {
    r.outer.is_none() && r.opacity_mul == 1.0 && r.links().next().is_none() && !r.through_lost && r.collapse3d.is_none() && r.source_at.is_none()
}

/// Whether `layer` paints every pixel of a `canvas`-sized output fully opaque with Normal
/// blending at the context time (see the module docs).
pub(crate) fn occludes(r: &Renderer, ctx: &EvalCtx, layer: &Layer, canvas: (u32, u32)) -> bool {
    let sw = &layer.switches;
    if layer.is_3d()
        || sw.adjustment
        || sw.guide
        || sw.collapse
        || sw.ai_protect.is_some()
        || layer.environment
        || layer.blend_mode != BlendMode::Normal
        || layer.preserve_transparency
        || layer.track_matte.is_some()
        || r.quality(layer) == Quality::Wireframe
    {
        return false;
    }
    let any = |g: Option<&PropGroup>| g.is_some_and(|g| !g.children.is_empty());
    // Effects count whether or not they're switched on (conservative), and so do masks.
    if any(layer.masks()) || any(layer.effects()) || styles::active(ctx, layer) {
        return false;
    }
    // A layer another layer uses as its track matte (conservative: being a matte source doesn't
    // change how it draws).
    if ctx.comp.layers.iter().any(|l| l.track_matte.is_some_and(|tm| tm.layer == layer.id)) {
        return false;
    }
    if r.mb_on(ctx, layer)
        || r.layer_opacity(ctx, layer) != 1.0
        || crate::frame_blend_mode(ctx, layer) != FrameBlend::Off
        // Fill frames ▸ Good / Best draws the implicit Flow Retime's in-between, not
        // the frame the probe checks (as `plain_footage::plain`).
        || crate::comp_ai::fill_good(ctx.project, ctx.comp, layer)
    {
        return false;
    }
    match &layer.source {
        LayerSource::Solid { item } => {
            let Some(ItemKind::Solid(sol)) = r.project.item(*item).map(|i| &i.kind) else { return false };
            // `Renderer::source`'s solid: a quantised opaque colour, ceil(size × scale).
            let s = r.opts.scale;
            let w = ((sol.width as f64 * s).ceil() as u32).max(1);
            let h = ((sol.height as f64 * s).ceil() as u32).max(1);
            covers(r, ctx, layer, (w, h), s, canvas)
        }
        LayerSource::Footage { item } => opaque_footage(r, ctx, layer, ctx.media_item(layer, *item), canvas), // Media Replacement
        _ => false,
    }
}

/// A plain footage layer whose frame (as `Renderer::source` gets it) is opaque and covers the
/// canvas. Only frames drawn as delivered qualify: the full frame at a scale of 3/4 or more, the
/// source's reduced frame at Half / Quarter (`FootageSource::frame_reduced`). A frame the
/// renderer resamples itself may soften its edges, so it is not an occluder.
fn opaque_footage(r: &Renderer, ctx: &EvalCtx, layer: &Layer, item: ItemId, canvas: (u32, u32)) -> bool {
    let Some(ItemKind::Footage(f)) = r.project.item(item).map(|i| &i.kind) else { return false };
    let plain = matches!(f.kind, FootageKind::Video | FootageKind::Still)
        && f.has_video
        && !f.missing
        && f.alpha == AlphaMode::Ignore
        && !f.invert_alpha
        && !f.linear_light_applies()
        && f.fields == FieldOrder::Off
        && !f.ai_live()
        && f.layer.is_none()
        && !crate::is_vector_footage(f)
        && r.proxy_for(item).is_none()
        && f.width > 0
        && f.height > 0;
    if !plain {
        return false;
    }
    let lt = ctx.source_time(layer);
    if let Some(level) = r.reduced_level(ctx, layer, item, f) {
        let size = (f.width >> level, f.height >> level);
        // Geometry first: a layer that can't cover the canvas costs no frame.
        if !covers(r, ctx, layer, size, r.opts.scale, canvas) {
            return false;
        }
        return r.read(|| r.footage.frame_reduced(item, f, lt, level)).is_some_and(|img| (img.width, img.height) == size && opaque_border(&img));
    }
    if r.reduced_size(f.width, f.height).is_some() {
        return false;
    }
    let size = (f.width, f.height);
    if !covers(r, ctx, layer, size, 1.0, canvas) {
        return false;
    }
    r.footage_frame(ctx, layer, item, f, lt, None).is_some_and(|img| (img.width, img.height) == size && opaque_border(&img))
}

/// A `size` buffer at `scale` (offset 0, as `Renderer::source` makes it) lands pixel-exactly on
/// whole output pixels, unscaled, and covers the whole canvas.
fn covers(r: &Renderer, ctx: &EvalCtx, layer: &Layer, size: (u32, u32), scale: f64, canvas: (u32, u32)) -> bool {
    let shape = Buf { img: Image { width: size.0, height: size.1, data: Vec::new() }, offset: [0.0; 2], scale, draw_scale: 1.0 };
    let m = r.buf_matrix(ctx, layer, &shape);
    let k = &m.0;
    let whole = |v: f64| v.is_finite() && v == v.round();
    m.is_affine()
        && k[0][0] == 1.0
        && k[1][1] == 1.0
        && k[0][1] == 0.0
        && k[1][0] == 0.0
        && whole(k[0][2])
        && whole(k[1][2])
        && k[0][2] <= 0.0
        && k[1][2] <= 0.0
        && k[0][2] + size.0 as f64 >= canvas.0 as f64
        && k[1][2] + size.1 as f64 >= canvas.1 as f64
}

/// Every pixel on the frame's edge is fully opaque (the interior is, by `AlphaMode::Ignore`;
/// the edge is where a source's own resampling would show).
fn opaque_border(img: &Image) -> bool {
    let (w, h) = (img.width as usize, img.height as usize);
    if w == 0 || h == 0 || img.data.len() != w * h {
        return false;
    }
    let a = |x: usize, y: usize| img.data.get(y * w + x).is_some_and(|p| p[3] == 1.0);
    (0..w).all(|x| a(x, 0) && a(x, h - 1)) && (0..h).all(|y| a(0, y) && a(w - 1, y))
}

#[cfg(test)]
#[path = "tests_occlusion.rs"]
mod tests;

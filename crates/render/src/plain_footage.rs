//! Plain footage composites straight from the decoded frame. A 2D footage layer
//! with nothing on it (no masks, effects, styles, track matte, colour conversion, resample or
//! footage interpretation) is placed from the `Arc<Image>` the [`crate::FootageSource`] hands
//! over (the media pool's frame) instead of a full copy of it that is then re-quantised: the
//! CPU walk (`Renderer::draw_layer`) warps the frame itself, the GPU walk uploads it once per
//! decoded frame (`effectcraft-gpu`'s keyed upload). Output pixels are byte-identical.
//!
//! The bit-depth quantise a layer source gets (`Renderer::masked_source`) is only skipped when
//! it would change nothing: [`on_grid`] checks the frame (bit for bit, stopping at the first
//! pixel off the grid), since a decoded frame's values are on the 8-bit grid only for RGB
//! sources (Y'CbCr conversion lands between the steps). Frames off the grid are quantised into
//! one copy ([`quantized`]) instead of a copy that is then quantised in place.

use std::cell::Cell;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use effectcraft_color::BlendMode;
use effectcraft_effects::Buf;
use effectcraft_project::{FieldOrder, Footage, FootageKind, FrameBlend, ItemId, ItemKind, Layer, LayerSource, PropGroup, Quality};
use effectcraft_raster::{Px, WarpOpts, composite_warp};
use rayon::prelude::*;

use crate::color::{Pipe, Region};
use crate::{EvalCtx, FloatCurve, Image, LayerTiming, Renderer, styles};

static ENABLED: AtomicBool = AtomicBool::new(true);

thread_local! {
    /// (frames placed as decoded, frames quantised into a copy) on this thread (tests).
    static DRAWN: Cell<(u64, u64)> = const { Cell::new((0, 0)) };
}

/// Turn the fast path on or off for the whole process (default on): `effectcraft-cli bench
/// --no-plain-footage` and the tests compare against the copying path.
#[doc(hidden)]
pub fn set_enabled(on: bool) {
    ENABLED.store(on, Ordering::Relaxed);
}

/// Whether the fast path is on (see [`set_enabled`]).
#[doc(hidden)]
pub fn enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

/// Layers drawn by the fast path on this thread: (from the decoded frame itself, from a
/// quantised copy of it). Tests.
#[doc(hidden)]
pub fn drawn() -> (u64, u64) {
    DRAWN.with(Cell::get)
}

/// A plain footage layer's frame, ready to place.
pub struct PlainFrame {
    /// The frame as the footage source hands it over (shared, not copied).
    pub frame: Arc<Image>,
    /// The layer buffer the copying path would make of it: its size, offset and scale, no
    /// pixels (what placement reads).
    pub shape: Buf,
}

/// What [`frame`] found for a layer.
pub enum Plain {
    /// Not a plain footage layer (or the fast path is off): draw it the usual way.
    No,
    /// A plain footage layer without a frame (decode failed): it draws nothing, as the usual
    /// path's missing source does.
    Empty,
    Frame(PlainFrame),
}

/// Whether footage layer `layer` (showing footage `f`, item `item`) composites its frame as
/// decoded: what `Renderer::source` → `masked_source` → effects → styles → blending space would
/// do to it is a no-op apart from the quantise (see the module docs).
pub fn plain(r: &Renderer, ctx: &EvalCtx, layer: &Layer, item: ItemId, f: &Footage) -> bool {
    let sw = &layer.switches;
    if layer.is_3d() || sw.adjustment || r.quality(layer) == Quality::Wireframe {
        return false;
    }
    // Masks and effects count whether or not they're switched on (conservative).
    let any = |g: Option<&PropGroup>| g.is_some_and(|g| !g.children.is_empty());
    if any(layer.masks()) || any(layer.effects()) || styles::active(ctx, layer) || r.track_matte(ctx, layer).is_some() || layer.preserve_transparency {
        return false;
    }
    if r.pipe.to_blend().is_some() || r.pipe.media_in(f).is_some() || r.pipe.float_curve(f) != FloatCurve::Srgb {
        return false;
    }
    if crate::flow_host::forced(r, layer).is_some()
        || crate::comp_ai::fill_good(ctx.project, ctx.comp, layer) // The implicit Flow Retime
        || r.blend_mode(crate::frame_blend_mode(ctx, layer)) != FrameBlend::Off
    {
        return false;
    }
    let footage = matches!(f.kind, FootageKind::Video | FootageKind::Still | FootageKind::Sequence)
        && f.has_video
        && !f.missing
        && !crate::is_vector_footage(f)
        && f.fields == FieldOrder::Off
        && !f.ai_live()
        && !f.invert_alpha
        && !f.linear_light_applies()
        && r.proxy_for(item).is_none()
        && f.width > 0
        && f.height > 0;
    if !footage {
        return false;
    }
    // Delivered at the render size: the full frame from 3/4 scale up, or the source's reduced
    // frame at Half / Quarter. Frames the renderer resamples itself take the usual path.
    r.reduced_level(ctx, layer, item, f).is_some() || r.reduced_size(f.width, f.height).is_none()
}

/// The decoded frame a plain footage layer shows at the context time, as `Renderer::source`
/// asks for it (`footage_frame`, or `frame_reduced` at Half / Quarter).
pub fn frame(r: &Renderer, ctx: &EvalCtx, layer: &Layer) -> Plain {
    if !enabled() {
        return Plain::No;
    }
    let LayerSource::Footage { item } = &layer.source else { return Plain::No };
    let item = &ctx.media_item(layer, *item); // A collapsed instance's Media Replacement
    let Some(ItemKind::Footage(f)) = r.project.item(*item).map(|i| &i.kind) else { return Plain::No };
    if !plain(r, ctx, layer, *item, f) {
        return Plain::No;
    }
    let lt = ctx.source_time(layer);
    // The buffer scale `Renderer::reduced_buf` / `footage_buf` give the frame.
    let (img, scale) = match r.reduced_level(ctx, layer, *item, f) {
        Some(level) => {
            let Some(img) = r.read(|| r.footage.frame_reduced(*item, f, lt, level)) else { return Plain::Empty };
            // Another size is resampled by `footage_buf`: the usual path.
            if (img.width, img.height) != (f.width >> level, f.height >> level) {
                return Plain::No;
            }
            (img, r.opts.scale)
        }
        None => {
            // Hollistic: a large still shown small comes at about its shown size (`still_scale`).
            let Some(img) = r.footage_frame(ctx, layer, *item, f, lt, r.still_size(ctx, layer, f)) else { return Plain::Empty };
            if img.width == 0 {
                return Plain::No;
            }
            let k = f.width.max(1) as f64 / img.width as f64;
            (img, 1.0 / k)
        }
    };
    if img.width == 0 || img.height == 0 || img.data.len() != img.width as usize * img.height as usize {
        return Plain::No;
    }
    let mut shape = Buf { img: Image { width: img.width, height: img.height, data: Vec::new() }, offset: [0.0; 2], scale, draw_scale: 1.0 };
    // `apply_effects_timed` moves the buffer into effect space and back (no effects run).
    let origin = ctx.effect_bounds(layer).1;
    shape.rebase(origin);
    shape.rebase([-origin[0], -origin[1]]);
    Plain::Frame(PlainFrame { frame: img, shape })
}

/// Whether quantising `img` to the bit depth (`Pipe::quantize`) would leave every value as it
/// is, bit for bit (always in 32 bpc). Stops at the first pixel that would change.
pub fn on_grid(pipe: &Pipe, img: &Image) -> bool {
    if pipe.levels.is_none() {
        return true;
    }
    img.data.par_chunks(1 << 14).all(|c| c.iter().all(|p| same(pipe.quantize_px(*p), *p)))
}

/// Whether a layer source `img` still needs `Pipe::quantize` (`Renderer::masked_source`):
/// not when it is on the grid already (always, with the fast path switched off).
pub fn needs_quantize(pipe: &Pipe, img: &Image) -> bool {
    !enabled() || !on_grid(pipe, img)
}

/// `img` quantised to the bit depth, in one pass: what cloning it and `Pipe::quantize` make.
pub fn quantized(pipe: &Pipe, img: &Image) -> Image {
    Image { width: img.width, height: img.height, data: img.data.par_iter().map(|p| pipe.quantize_px(*p)).collect() }
}

fn same(a: Px, b: Px) -> bool {
    a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// A `bench` profile row for a layer the fast path drew (`Renderer::profile`).
#[doc(hidden)]
pub fn record(r: &Renderer, layer: &Layer, process_ms: f64, composite_ms: f64) {
    let Some(prof) = r.profile else { return };
    let timing = LayerTiming { depth: r.depth, layer: layer.name.clone(), process_ms, composite_ms, ..Default::default() };
    if let Ok(mut v) = prof.lock() {
        v.push(timing);
    }
}

/// Count a fast-path draw (`copied`: from a quantised copy).
#[doc(hidden)]
pub fn count(copied: bool) {
    DRAWN.with(|d| {
        let (a, b) = d.get();
        d.set(if copied { (a, b + 1) } else { (a + 1, b) });
    });
}

/// `Renderer::draw_layer` for a plain footage layer: `None` when it isn't one, else the region
/// it may have changed (`Renderer::footprint`, as the usual path returns).
pub(crate) fn draw(r: &Renderer, ctx: &EvalCtx, layer: &Layer, canvas: &mut Image, opacity: f32, blank: bool) -> Option<Region> {
    let t0 = web_time::Instant::now();
    let p = match frame(r, ctx, layer) {
        Plain::No => return None,
        Plain::Empty => return Some(Region::Empty),
        Plain::Frame(p) => p,
    };
    let copy;
    let img: &Image = if on_grid(&r.pipe, &p.frame) {
        &p.frame
    } else {
        copy = quantized(&r.pipe, &p.frame);
        &copy
    };
    count(!std::ptr::eq(img, p.frame.as_ref()));
    let t1 = web_time::Instant::now();
    place(r, ctx, layer, &p.shape, img, canvas, layer.blend_mode, opacity);
    let changed = r.footprint(ctx, layer, &p.shape, opacity, blank);
    record(r, layer, (t1 - t0).as_secs_f64() * 1e3, t1.elapsed().as_secs_f64() * 1e3);
    Some(changed)
}

/// `Renderer::place` of pixels `img` shaped like `shape` (the same placement, warp and
/// motion-blur sub-samples).
#[allow(clippy::too_many_arguments)]
fn place(r: &Renderer, ctx: &EvalCtx, layer: &Layer, shape: &Buf, img: &Image, target: &mut Image, mode: BlendMode, opacity: f32) {
    let pl = r.placement(ctx, layer, shape);
    let opts = WarpOpts { sampling: pl.sampling, opacity, mode, seed: pl.seed, clip: None };
    if let [m] = pl.matrices.as_slice() {
        composite_warp(target, img, m, &opts);
        return;
    }
    let mut acc = Image::new(target.width, target.height);
    let k = 1.0 / pl.matrices.len() as f32;
    for m in &pl.matrices {
        effectcraft_raster::accumulate_warp(&mut acc, img, m, opts.sampling, k);
    }
    target.blend_from(&acc, mode, opacity, pl.seed);
}

#[cfg(test)]
#[path = "tests_plain_footage.rs"]
mod tests;

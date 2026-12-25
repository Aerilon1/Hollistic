//! A plain footage layer on the GPU walk (`effectcraft_render::plain_footage`):
//! its decoded frame uploads once per frame object ([`crate::context::GpuContext::upload_footage`],
//! quantised first only when that changes a value) and is placed as `composite_layer` places
//! the usual path's buffer. The usual path made a fresh quantised copy of the frame every
//! frame, so it uploaded every frame (a still too).

use std::borrow::Cow;

use effectcraft_project::Layer;
use effectcraft_render::plain_footage::{self, Plain};
use effectcraft_render::{EvalCtx, Renderer};

use super::place_src;
use crate::context::{Enc, GpuImage};

/// `walk::draw_layer` for a plain footage layer: `None` when it isn't one, `Some(None)` when the
/// GPU failed (the frame is drawn on the CPU), `Some(Some(()))` when drawn.
pub(super) fn draw(e: &mut Enc, r: &Renderer, ctx: &EvalCtx, layer: &Layer, canvas: &mut GpuImage, opacity: f32) -> Option<Option<()>> {
    let t0 = web_time::Instant::now();
    let p = match plain_footage::frame(r, ctx, layer) {
        Plain::No => return None,
        Plain::Empty => return Some(Some(())),
        Plain::Frame(p) => p,
    };
    let pipe = r.pipe();
    let src = e.g.upload_footage(&p.frame, pipe.levels, || {
        let on = plain_footage::on_grid(&pipe, &p.frame);
        plain_footage::count(!on);
        if on { Cow::Borrowed(p.frame.as_ref()) } else { Cow::Owned(plain_footage::quantized(&pipe, &p.frame)) }
    });
    let Some(src) = src else { return Some(None) };
    plain_footage::record(r, layer, t0.elapsed().as_secs_f64() * 1e3, 0.0);
    // `composite_layer` without a track matte or Preserve Transparency (a plain layer has
    // neither): the comp is quantised after the layer in the same pass.
    Some(place_src(e, r, ctx, layer, &p.shape, src, canvas, layer.blend_mode, opacity, pipe.levels).map(|c| *canvas = c))
}

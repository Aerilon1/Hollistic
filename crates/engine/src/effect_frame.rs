//! A layer rendered up to one of its effects (review
//! 3 B30): what Auto-trace's `input: {effect}`, Remove Background's Convert to Masks and
//! Freeze read. `tracking::source_frame` is the layer's source only (no masks, no effects), so it
//! can't see an effect's matte (Roto Brush, AI Matte, Remove Background).

use std::sync::Arc;

use effectcraft_project::{Comp, ItemId, Layer, Project};
use effectcraft_raster::Image;
use effectcraft_render::{EvalCtx, ExprHost, Renderer};
use effectcraft_time::Tick;

/// Layer `layer` at comp time `t` at 100 %: its source, its masks and its first `upto` effects
/// (by position among the layer's effects, disabled ones counted), as `(image, shift)` with
/// layer point = image pixel + shift (`tracking::source_frame`'s convention, which Auto-trace
/// adds to its outlines). `None` for a layer without pixels.
pub fn effect_frame(
    r: &Renderer,
    project: &Project,
    cid: ItemId,
    comp: &Comp,
    layer: &Layer,
    t: Tick,
    upto: usize,
    expr: Option<&dyn ExprHost>,
) -> Option<(Arc<Image>, [f64; 2])> {
    let ctx = EvalCtx { project, comp_id: cid, comp, time: t, expr, footage: None, property_overrides: &[], media_overrides: &[], reads: None };
    let buf = r.layer_input(&ctx, layer, upto)?;
    let origin = ctx.effect_bounds(layer).1;
    let scale = if buf.scale > 0.0 && buf.scale.is_finite() { buf.scale } else { 1.0 };
    // A buffer point p (effect space) sits at pixel p * scale + offset; effect space is layer
    // space shifted by the effect bounds' origin.
    let shift = [origin[0] - buf.offset[0] / scale, origin[1] - buf.offset[1] / scale];
    if (scale - 1.0).abs() > 1e-9 {
        let w = (buf.img.width as f64 / scale).round().max(1.0) as u32;
        let h = (buf.img.height as f64 / scale).round().max(1.0) as u32;
        return Some((Arc::new(effectcraft_raster::resample(&buf.img, w, h)), shift));
    }
    Some((Arc::new(buf.img.clone()), shift))
}

/// The position (among the layer's effects, as [`effect_frame`]'s `upto` counts) of the effect
/// whose uid is `uid`.
pub fn effect_index(layer: &Layer, uid: u64) -> Option<usize> {
    layer.effects()?.groups().position(|g| g.uid == uid)
}

/// `layer.autoTrace`'s `input`: absent, `null` or `"source"` → `None` (the layer's source, as
/// before); `{effect: uid}` → `Some(upto)`, the layer through that effect.
pub fn input_p(layer: &Layer, v: Option<&serde_json::Value>) -> Result<Option<usize>, String> {
    match v {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(serde_json::Value::String(s)) if s == "source" => Ok(None),
        Some(o) => {
            let uid = o.get("effect").and_then(serde_json::Value::as_u64).ok_or("`input` is \"source\" or {effect: uid}")?;
            let i = effect_index(layer, uid).ok_or_else(|| format!("no effect {uid} on “{}”", layer.name))?;
            Ok(Some(i + 1))
        }
    }
}

/// Auto-trace's frame: the layer through its first `upto` effects ([`effect_frame`]), or its
/// source (`None`: `tracking::source_frame`, as before).
#[allow(clippy::too_many_arguments)]
pub(crate) fn frame_for(
    r: &Renderer,
    project: &Project,
    cid: ItemId,
    comp: &Comp,
    layer: &Layer,
    t: Tick,
    upto: Option<usize>,
    expr: Option<&dyn ExprHost>,
) -> Option<(Arc<Image>, [f64; 2])> {
    match upto {
        Some(upto) => effect_frame(r, project, cid, comp, layer, t, upto, expr),
        // `source_frame` answers the buffer's offset (layer point + offset = image
        // pixel, Track Motion's convention), the opposite of this function's shift.
        None => crate::tracking::source_frame(r, project, cid, comp, layer, t, expr).map(|(img, off)| (img, [-off[0], -off[1]])),
    }
}

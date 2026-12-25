//! Frame Blending ▸ AI Protected Regions ([`effectcraft_project::Switches::ai_protect`]):
//! where the chosen layer's alpha covers a HUD or hard subtitles, an AI in-between (or its Pixel
//! Motion fallback) shows the nearest source frame instead, weighted by that alpha. The mask
//! layer's own pixels (source → masks → effects, its layer space; not its transform) are stretched
//! over the footage frame, so a comp-sized solid with a mask, or a matte image the size of the
//! footage, lines up with footage that fills the comp.
//!
//! Cache keys: the AI in-between itself is cached unprotected (the blend cache); everything made
//! from the protected frame (the footage layer's input key, a processed frame's source id) folds in
//! [`protect_key`]: the mask layer's own content key at that time.

use std::hash::{Hash, Hasher};

use effectcraft_project::{Layer, LayerSource};
use effectcraft_raster::Image;

use crate::Renderer;
use crate::eval::EvalCtx;

/// The mask layer of `layer` at `ctx`'s comp, when `layer` blends with AI and protects regions.
/// A layer can't protect with itself, nor with a layer that protects regions in turn (no chains,
/// no cycles).
pub(crate) fn mask_layer<'c>(ctx: &EvalCtx<'c>, layer: &Layer) -> Option<&'c Layer> {
    // And Flow Retime layers (`ai::layer_uses_ai_frames`).
    if !crate::ai::layer_uses_ai_frames(ctx.project, ctx.comp, layer) {
        return None;
    }
    let id = layer.switches.ai_protect.filter(|id| *id != layer.id)?;
    ctx.comp.layer(id).filter(|m| m.switches.ai_protect.is_none())
}

/// What the protected frames of `layer` depend on beyond the footage: the mask layer and its
/// content at `ctx`'s time (`None`: no protection).
pub fn protect_key(ctx: &EvalCtx, layer: &Layer, scale: f64, draft: bool) -> Option<u64> {
    let m = mask_layer(ctx, layer)?;
    let mut h = std::collections::hash_map::DefaultHasher::new();
    (0x9a0d_7e11_u64, m.id).hash(&mut h);
    match crate::cache::layer_key(ctx, m, scale, draft, false) {
        Some(k) => k.hash(&mut h),
        // Not cacheable (footage, a precomp): the layer as it is and its source frame.
        None => {
            format!("{m:?}").hash(&mut h);
            ctx.source_time(m).0.hash(&mut h);
            if let LayerSource::Footage { item } | LayerSource::Comp { item } | LayerSource::Solid { item } = m.source
                && let Some(it) = ctx.project.item(item)
            {
                format!("{:?}", it.kind).hash(&mut h);
            }
        }
    }
    Some(h.finish())
}

impl Renderer<'_> {
    /// The mask's alpha over a `w × h` footage frame (`None`: no protection, or nothing drawn).
    fn protect_alpha(&self, ctx: &EvalCtx, layer: &Layer, w: u32, h: u32) -> Option<Vec<f32>> {
        let m = mask_layer(ctx, layer)?;
        let buf = self.layer_buf(ctx, m)?;
        // The layer's own size: its source's, or the comp's (text, shapes).
        let (sw, sh) = match crate::eval::source_size(ctx.project, m) {
            (0, _) | (_, 0) => (ctx.comp.width, ctx.comp.height),
            s => s,
        };
        let (fw, fh) = (f64::from(w.max(1)), f64::from(h.max(1)));
        let (kx, ky) = (f64::from(sw) / fw, f64::from(sh) / fh);
        let img = &buf.img;
        let mut out = vec![0f32; w as usize * h as usize];
        let mut any = false;
        for y in 0..h {
            for x in 0..w {
                // Footage pixel centre → mask layer point → mask buffer pixel.
                let (lx, ly) = ((f64::from(x) + 0.5) * kx, (f64::from(y) + 0.5) * ky);
                let (px, py) = buf.to_px([lx, ly]);
                let a = sample_alpha(img, px, py);
                if a > 0.0 {
                    any = true;
                }
                if let Some(o) = out.get_mut(y as usize * w as usize + x as usize) {
                    *o = a;
                }
            }
        }
        any.then_some(out)
    }

    /// `ai` (an in-between of source frames `ia`, `ib` at `w` of the way) with the protected
    /// regions taken from the nearest source frame. `anchor` decodes a source frame.
    pub(crate) fn ai_protected(
        &self,
        ctx: &EvalCtx,
        layer: &Layer,
        ai: Image,
        (ia, ib, w): (i64, i64, f64),
        anchor: &dyn Fn(i64) -> Option<std::sync::Arc<Image>>,
    ) -> Image {
        if mask_layer(ctx, layer).is_none() {
            return ai;
        }
        let Some(alpha) = self.protect_alpha(ctx, layer, ai.width, ai.height) else { return ai };
        let Some(near) = anchor(if w < 0.5 { ia } else { ib }) else { return ai };
        if (near.width, near.height) != (ai.width, ai.height) {
            return ai;
        }
        let mut out = ai;
        for ((p, q), a) in out.data.iter_mut().zip(&near.data).zip(&alpha) {
            let a = a.clamp(0.0, 1.0);
            if a > 0.0 {
                for k in 0..4 {
                    p[k] = p[k] * (1.0 - a) + q[k] * a;
                }
            }
        }
        out
    }
}

/// Bilinear alpha of `img` at pixel coordinates `(x, y)` (pixel centres at +0.5), transparent
/// outside.
fn sample_alpha(img: &Image, x: f64, y: f64) -> f32 {
    let (fx, fy) = (x - 0.5, y - 0.5);
    let (x0, y0) = (fx.floor(), fy.floor());
    let (tx, ty) = ((fx - x0) as f32, (fy - y0) as f32);
    let (x0, y0) = (x0 as i64, y0 as i64);
    let a = |x: i64, y: i64| img.get(x, y)[3];
    let top = a(x0, y0) * (1.0 - tx) + a(x0 + 1, y0) * tx;
    let bot = a(x0, y0 + 1) * (1.0 - tx) + a(x0 + 1, y0 + 1) * tx;
    top * (1.0 - ty) + bot * ty
}

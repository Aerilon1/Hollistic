//! AI Upscale ▸ Model ▸ Classic (no AI) on the GPU (`shaders/fx_sig_upscale.wgsl`,
//! kernels `uc_*`). The CPU render
//! (`effectcraft_effects::ai_upscale` over `upscale_classic::upscale`) is the oracle: the same
//! decisions ([`ai_upscale::classic_run`]: Auto's plan and its Classic fallback, the size limit)
//! and the same Lanczos-3 taps (`upscale_classic::lanczos3_taps`, uploaded as the kernels' data),
//! so the GPU differs from it only by float rounding (and the CPU cache's f16 samples).
//!
//! Passes: `uc_rows` (input → output width), `uc_cols` (→ output size, then the anti-ring clamp
//! against the input), and `uc_sharpen` when Sharpness is above 0. Show ▸ Compare and every model
//! decline (`None`): the CPU renders them. A result the device can't hold declines too.

use effectcraft_effects::EffectCtx;
use effectcraft_effects::ai_upscale::{self, Classic, ClassicRun};
use effectcraft_effects::upscale_classic::{self, Tap};

use crate::context::{Enc, Params};
use crate::effects::GBuf;

/// The kernels' data for one axis: per output index `[first, count, floor, w0 … w(K-1)]` at a
/// fixed stride (`3 + K`, K = the most taps of an index); returns (stride, values).
pub(crate) fn pack(taps: &[Tap]) -> (u32, Vec<f32>) {
    let k = taps.iter().map(|t| t.weights.len()).max().unwrap_or(0);
    let stride = 3 + k;
    let mut v = Vec::with_capacity(taps.len() * stride);
    for t in taps {
        v.push(t.first as f32);
        v.push(t.weights.len() as f32);
        v.push(t.floor as f32);
        v.extend_from_slice(&t.weights);
        v.extend(std::iter::repeat_n(0.0, k - t.weights.len()));
    }
    (stride as u32, v)
}

pub(crate) fn apply(e: &mut Enc, ctx: &EffectCtx, b: GBuf) -> Option<GBuf> {
    let run = match ai_upscale::classic_run(ctx, b.img.width, b.img.height, b.scale) {
        Classic::Model => return None,
        Classic::PassThrough => return Some(b),
        Classic::Run(r) => r,
    };
    if run.compare || !e.g.fits(run.width, run.height) {
        return None;
    }
    let img = upscale(e, &b, &run)?;
    let k = run.ratio;
    let draw_scale = if ai_upscale::expands(ctx.params) { b.draw_scale * k } else { b.draw_scale };
    Some(GBuf { img, offset: [b.offset[0] * k, b.offset[1] * k], scale: b.scale * k, draw_scale })
}

/// The passes of run `r` on `b`'s image.
fn upscale(e: &mut Enc, b: &GBuf, r: &ClassicRun) -> Option<crate::context::GpuImage> {
    let (sx, xs) = pack(&upscale_classic::lanczos3_taps(r.width, r.ratio));
    let (sy, ys) = pack(&upscale_classic::lanczos3_taps(r.height, r.ratio));
    let base = u32::try_from(xs.len()).ok()?;
    let bytes: Vec<u8> = xs.iter().chain(&ys).flat_map(|v| v.to_le_bytes()).collect();
    let data = e.bytes(bytes);
    let mut p = Params::default();
    p.u[0] = [sx, sy, base, 0];
    p.f[0] = [r.opts.anti_ring.clamp(0.0, 1.0), r.opts.sharpness.clamp(0.0, 1.0), upscale_classic::SHARPEN_LOBE, upscale_classic::FLAT];
    let rows = e.scratch(r.width, b.img.height);
    e.pixels("uc_rows", &p, &b.img, None, &rows, Some(&data));
    let cols = e.scratch(r.width, r.height);
    e.pixels("uc_cols", &p, &rows, Some(&b.img), &cols, Some(&data));
    if r.opts.sharpness <= 0.0 || r.opts.sharpness.is_nan() {
        return Some(cols);
    }
    let out = e.scratch(r.width, r.height);
    e.pixels("uc_sharpen", &p, &cols, None, &out, None);
    Some(out)
}

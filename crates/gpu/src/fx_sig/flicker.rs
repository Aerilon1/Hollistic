//! Flicker on the GPU (`shaders/fx_sig_flicker.wgsl`, kernels `fl_*`). The CPU
//! render `effectcraft_effects::flicker` is the oracle and describes the steps; both share its
//! per-frame [`Frame`].
//!
//! Passes: one full-size `fl_main`; with Blur, the levels up to the blur's and one full-size
//! `fl_blur` before it; with a glow kick, Radiant Glow's passes after it.

use effectcraft_effects::EffectCtx;
use effectcraft_effects::flicker::{self as fl, DROPOUT_NONE, Frame};
use effectcraft_effects::pyramid::ratio;
use effectcraft_effects::radiant_glow as rg;

use crate::context::{Enc, GpuImage, Params};
use crate::effects::GBuf;
use crate::pyramid::{FirstLevel, Pyramid};

/// The uniforms of `fl_main` (layout in the WGSL file's header).
fn main_params(fr: &Frame, blur: bool) -> Params {
    let mut p = Params::default();
    let flags = u32::from(fr.jittered()) | u32::from(blur) << 1 | u32::from(fr.has_contrast()) << 2;
    p.u[0] = [fr.curve, flags, fr.variation, fr.dropout];
    p.u[1] = [fr.noise_seed, fr.zi as u32, 0, 0];
    for (row, m) in p.f.iter_mut().zip(&fr.m) {
        *row = [m[0], m[1], m[2], 0.0];
    }
    p.f[3] = [fr.contrast, fr.opacity, fr.jitter[0], fr.jitter[1]];
    p.f[4] = [fr.origin[0], fr.origin[1], fr.inv, fr.zf];
    p
}

/// The blur image (`flicker::blur_image`): levels `l0` and `l0 + 1` mixed by `f`.
fn blur_image(e: &mut Enc, src: &GpuImage, l0: usize, f: f32) -> Option<GpuImage> {
    let pyr = Pyramid::down(e, src, l0 + 1, FirstLevel::Plain);
    let lo = if l0 == 0 { Some(src) } else { pyr.levels.get(l0 - 1) };
    let (lo, hi) = (lo?, pyr.levels.get(l0)?);
    let (w, h) = (src.width, src.height);
    let mut p = Params::default();
    p.f[0] = [ratio(lo.width, w), ratio(lo.height, h), ratio(hi.width, w), ratio(hi.height, h)];
    p.f[1] = [f, 0.0, 0.0, 0.0];
    let out = e.scratch(w, h);
    e.pixels("fl_blur", &p, lo, Some(hi), &out, None);
    Some(out)
}

pub(crate) fn apply(e: &mut Enc, ctx: &EffectCtx, b: GBuf) -> Option<GBuf> {
    let Some(fr) = fl::frame(ctx, b.scale, b.offset) else { return Some(b) };
    let (w, h) = (b.img.width, b.img.height);
    let blurred = match fl::blur_levels(fr.blur, w, h) {
        // The CPU falls back to the sharp buffer when a level is missing: so does the GPU (the
        // run goes to the CPU instead).
        Some((l0, f)) => Some(blur_image(e, &b.img, l0, f)?),
        None => None,
    };
    let p = main_params(&fr, blurred.is_some());
    let out = e.scratch(w, h);
    e.pixels("fl_main", &p, &b.img, blurred.as_ref(), &out, None);
    if fr.glow > 0.0 && fr.dropout == DROPOUT_NONE {
        let pl = rg::kick_plan(f64::from(fr.glow), fr.curve, b.scale, w, h);
        let lit = super::radiant_glow::glow(e, &pl, &out, None);
        return Some(GBuf { img: lit, ..b });
    }
    Some(GBuf { img: out, ..b })
}

//! GPU CAS Sharpen, Line Darken and Line Thin (kernels in
//! `shaders/fx_ai_filters.wgsl`, every entry point prefixed `fai_`): the CPU effects'
//! (`effectcraft_effects::ai_filters`) exact steps, with the constants computed once on the CPU
//! so both sides use the same values. AI Restore runs a model and stays on the CPU.

use effectcraft_effects::EffectCtx;
use effectcraft_effects::ai_filters::{self, LINE_DARKEN_ID, LINE_THIN_ID, SHARPEN_ID};

use crate::context::{Enc, GpuImage, Params};
use crate::effects::GBuf;

/// Compute entry points in `fx_ai_filters.wgsl`.
pub(crate) const KERNELS: &[&str] =
    &["fai_cas", "fai_ld_max", "fai_ld_min", "fai_ld_blur", "fai_ld_out", "fai_lt_dark", "fai_lt_box", "fai_lt_field", "fai_lt_warp"];

/// Effect ids implemented here.
pub(crate) const IDS: &[&str] = &[SHARPEN_ID, LINE_DARKEN_ID, LINE_THIN_ID];

/// Run effect `id` (one of [`IDS`]); `None` = this parameter combination runs on the CPU.
pub(crate) fn apply(e: &mut Enc, id: &str, ctx: &EffectCtx, b: GBuf) -> Option<GBuf> {
    if b.img.width == 0 || b.img.height == 0 {
        return Some(b);
    }
    let img = match id {
        SHARPEN_ID => {
            let mut p = Params::default();
            p.f[0][0] = ai_filters::cas_peak(ctx.params.f("sharpness") as f32 / 100.0);
            run(e, "fai_cas", &p, &b.img, None)
        }
        LINE_DARKEN_ID => {
            let mut p = Params::default();
            p.f[0] = ai_filters::line_darken_settings(ctx.params).consts();
            let a = run(e, "fai_ld_max", &p, &b.img, None);
            let m = run(e, "fai_ld_min", &p, &a, None);
            let q = run(e, "fai_ld_blur", &p, &m, None);
            run(e, "fai_ld_out", &p, &b.img, Some(&q))
        }
        LINE_THIN_ID => {
            let strength = ctx.params.f("strength") as f32;
            if strength <= 0.0 {
                return Some(b);
            }
            let r = ai_filters::thin_radius(ctx.params.f("lineWidth"), b.scale);
            let dark = run(e, "fai_lt_dark", &Params::default(), &b.img, None);
            let mut p = Params::default();
            p.u[0] = [0, r as u32, 0, 0];
            p.f[0][0] = ai_filters::box_inv(r);
            let h = run(e, "fai_lt_box", &p, &dark, None);
            p.u[0][0] = 1;
            let m = run(e, "fai_lt_box", &p, &h, None);
            let field = run(e, "fai_lt_field", &Params::default(), &m, None);
            let mut w = Params::default();
            // The gain follows the buffer's scale (as on the CPU).
            w.f[0][0] = ai_filters::thin_gain_at(strength, b.scale);
            w.f[0][1] = r as f32;
            run(e, "fai_lt_warp", &w, &b.img, Some(&field))
        }
        _ => return None,
    };
    Some(GBuf { img, ..b })
}

/// A same-size per-pixel kernel.
fn run(e: &mut Enc, entry: &str, p: &Params, src: &GpuImage, aux: Option<&GpuImage>) -> GpuImage {
    let out = e.scratch(src.width, src.height);
    e.pixels(entry, p, src, aux, &out, None);
    out
}

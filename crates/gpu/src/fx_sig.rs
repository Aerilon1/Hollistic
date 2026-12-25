//! The signature effects' GPU family (Radiant Glow, Flicker, Bokeh Blur,
//! Facet Trace, Pin Field), registered once in the upstream lists: [`WGSL`] in
//! `context.rs`'s module list, [`kernels`] in its effect-kernel loop, [`IDS`] / [`apply`] in
//! `effects.rs`. Each effect adds a submodule (`fx_sig/<effect>.rs`), its WGSL file to [`WGSL`],
//! its entry points to [`KERNELS`], its id to [`IDS`] and an arm to [`apply`]; nothing upstream
//! changes again.
//!
//! Rules for the family:
//! - **Prefixes.** WGSL functions and entry points start with the effect's prefix: `rg_` Radiant
//!   Glow, `fl_` Flicker, `bk_` Bokeh Blur, `ft_` Facet Trace, `pf_` Pin Field,
//!   `fr_` Flow Retime (its synthesis lives in the flow module, `ofl_`); shared helpers `sig_` (`shaders/fx_sig_common.wgsl`). All WGSL files are one
//!   module, so one validation error turns every kernel off: names must not collide.
//! - **Direct3D 12 / FXC.** Never write a dynamically indexed vector component (`v[i] = …` with
//!   a runtime `i`); spell the channels out (`vec4(r.x, g.y, b.z, a.w)`) or use `vset4`. The
//!   gate's dx12 kernel check (`tests_custom_kernels`) lists this family.
//! - **Fallback.** The kernels build in upstream's effect-kernel loop, never the required list:
//!   one the driver rejects is logged (`kernel … unavailable`) and its effect renders on the CPU
//!   (`Enc::take_missing`). Every effect therefore has a CPU render that matches the kernels.
//! - **No sampler.** The shared bind group reads textures with `textureLoad` only: bilinear is
//!   four loads (`sig_bilerp`). Atomics need a self-contained pipeline and bind
//!   group of their own, like `particles.rs`'s `Pipes` (B4b; Facet Trace builds the first).
//! - **Memory.** Intermediate images come from the [`Enc`] pool (`Enc::scratch` / `Enc::image`)
//!   so they are released and reused; buffers go through `GpuContext::buffer_init` (a failed
//!   allocation is an error for the error scope, not a panic).
//! - **Preview scale and pads** (B6). A pixel-sized parameter is multiplied by the buffer's scale
//!   ([`scaled`]) on both sides, so Half preview matches Full. Room for a spread grows the buffer
//!   through [`pad`] (`GBuf::pad`, `Buf::pad` on the CPU), skipped on adjustment layers as Glow
//!   does. Each effect's `half_preview` test (`tests_fx_sig`) holds it.
//! - **Signal.** Random per-frame values come from `effectcraft_effects::signal::sig`, computed on
//!   the CPU and passed as a uniform (`Params::f`), never a WGSL port.
//! - **Pyramids** come from `crate::pyramid::Pyramid` (CPU twin `effectcraft_effects::pyramid`).

use effectcraft_effects::EffectCtx;

use crate::context::Enc;
use crate::effects::GBuf;

// Integer atomics for deterministic sums (Flow Retime's splat; Facet Trace next).
#[cfg(not(target_arch = "wasm32"))]
pub(crate) mod atomics;
pub(crate) mod bokeh;
// Facet Trace (its own module after the atomics prelude, and `ft_luma` here).
#[cfg(not(target_arch = "wasm32"))]
pub(crate) mod facet;
mod flicker;
// GPU dense optical flow, a self-contained module (`effectcraft_gpu::flow`).
#[cfg(not(target_arch = "wasm32"))]
pub mod flow;
// Pin Field 3D.
pub(crate) mod pinfield;
mod radiant_glow;
// AI Upscale ▸ Classic (no AI).
pub(crate) mod upscale_classic;

/// The family's WGSL (`context.rs` concatenates it into the kernel module).
#[cfg(not(test))]
pub(crate) const WGSL: &str = concat!(
    include_str!("shaders/fx_sig_common.wgsl"),
    include_str!("shaders/fx_sig_glow.wgsl"),
    include_str!("shaders/fx_sig_flicker.wgsl"),
    include_str!("shaders/fx_sig_bokeh.wgsl"),
    include_str!("shaders/fx_sig_retime.wgsl"),
    include_str!("shaders/fx_sig_facet_luma.wgsl"),
    include_str!("shaders/fx_sig_pinfield.wgsl"),
    include_str!("shaders/fx_sig_upscale.wgsl")
);
/// The family's WGSL, with the test kernels (`shaders/fx_sig_test.wgsl`).
#[cfg(test)]
pub(crate) const WGSL: &str = concat!(
    include_str!("shaders/fx_sig_common.wgsl"),
    include_str!("shaders/fx_sig_glow.wgsl"),
    include_str!("shaders/fx_sig_flicker.wgsl"),
    include_str!("shaders/fx_sig_bokeh.wgsl"),
    include_str!("shaders/fx_sig_retime.wgsl"),
    include_str!("shaders/fx_sig_facet_luma.wgsl"),
    include_str!("shaders/fx_sig_pinfield.wgsl"),
    include_str!("shaders/fx_sig_upscale.wgsl"),
    include_str!("shaders/fx_sig_test.wgsl")
);

/// Compute entry points of the family.
#[cfg(not(test))]
pub(crate) const KERNELS: &[&str] = &[
    "sig_pyr_down",
    "sig_pyr_down_karis",
    "sig_pyr_up",
    "rg_down1",
    "rg_up",
    "rg_composite",
    "rg_matte",
    "fl_main",
    "fl_blur",
    "bk_pre",
    "bk_prefix",
    "bk_gather",
    "bk_post",
    "bk_signed",
    "bk_bin",
    "bk_layer",
    "fr_store",
    "ft_luma",
    "pf_grid",
    "pf_raster",
    "uc_rows",
    "uc_cols",
    "uc_sharpen",
];
/// Compute entry points of the family, with the test kernels (but not the broken one, see
/// [`kernels`]).
#[cfg(test)]
pub(crate) const KERNELS: &[&str] = &[
    "sig_pyr_down",
    "sig_pyr_down_karis",
    "sig_pyr_up",
    "rg_down1",
    "rg_up",
    "rg_composite",
    "rg_matte",
    "fl_main",
    "fl_blur",
    "bk_pre",
    "bk_prefix",
    "bk_gather",
    "bk_post",
    "bk_signed",
    "bk_bin",
    "bk_layer",
    "fr_store",
    "ft_luma",
    "pf_grid",
    "pf_raster",
    "uc_rows",
    "uc_cols",
    "uc_sharpen",
    "sig_test_pass",
    "sig_test_threshold",
    "sig_test_composite",
];

/// The kernels `GpuContext::new` builds: [`KERNELS`], plus a deliberately broken one when a test
/// asks for it ([`test_effect::BUILD_BROKEN`]). tests only now (the families
/// list `KERNELS` itself).
#[cfg(test)]
pub(crate) fn kernels() -> &'static [&'static str] {
    #[cfg(test)]
    if test_effect::BUILD_BROKEN.with(std::cell::Cell::get) {
        return test_effect::KERNELS_WITH_BROKEN;
    }
    // A context built without one effect's kernels (its fallback test).
    #[cfg(test)]
    if let Some(prefix) = test_effect::DROP_PREFIX.with(std::cell::Cell::get) {
        return test_effect::kernels_without(prefix);
    }
    KERNELS
}

/// Effect ids implemented here (each also in `effectcraft_effects::GPU_EFFECTS`).
#[cfg(not(test))]
pub(crate) const IDS: &[&str] = &[
    effectcraft_effects::radiant_glow::ID,
    effectcraft_effects::flicker::ID,
    effectcraft_effects::bokeh::ID,
    effectcraft_effects::flow_retime::ID,
    effectcraft_effects::facet::ID,
    effectcraft_effects::pinfield::ID,
    effectcraft_effects::ai_upscale::ID,
];
/// Effect ids implemented here, with the test kit's unregistered test effects.
#[cfg(test)]
pub(crate) const IDS: &[&str] = &[
    effectcraft_effects::radiant_glow::ID,
    effectcraft_effects::flicker::ID,
    effectcraft_effects::bokeh::ID,
    effectcraft_effects::flow_retime::ID,
    effectcraft_effects::facet::ID,
    effectcraft_effects::pinfield::ID,
    effectcraft_effects::ai_upscale::ID,
    test_effect::PASS_ID,
    test_effect::BROKEN_ID,
];

/// Run effect `id` (one of [`IDS`]); `None` = this parameter combination runs on the CPU.
pub(crate) fn apply(e: &mut Enc, id: &str, ctx: &EffectCtx, b: GBuf) -> Option<GBuf> {
    if b.img.width == 0 || b.img.height == 0 {
        return Some(b);
    }
    #[cfg(test)]
    if test_effect::spec(id).is_some() {
        return test_effect::apply(e, id, ctx, b);
    }
    match id {
        effectcraft_effects::radiant_glow::ID => radiant_glow::apply(e, ctx, b),
        effectcraft_effects::flicker::ID => flicker::apply(e, ctx, b),
        effectcraft_effects::bokeh::ID => bokeh::apply(e, ctx, b),
        #[cfg(not(target_arch = "wasm32"))]
        effectcraft_effects::facet::ID => facet::apply(e, ctx, b),
        effectcraft_effects::pinfield::ID => pinfield::apply(e, ctx, b),
        effectcraft_effects::ai_upscale::ID => upscale_classic::apply(e, ctx, b),
        // Motion Weighted / Cel Synth (the other modes: None, the CPU).
        #[cfg(not(target_arch = "wasm32"))]
        effectcraft_effects::flow_retime::ID => flow::retime::apply(e, ctx, b),
        _ => None,
    }
}

/// A length of `px` layer pixels in buffer pixels (Half preview halves it). The CPU render uses
/// the same `px * buf.scale`.
#[cfg_attr(not(test), allow(dead_code))] // Used by the signature effects
pub(crate) fn scaled(px: f64, scale: f64) -> f64 {
    px * scale
}

/// Grow `b` by `px` buffer pixels on every side (rounded up), unless the effect runs on an
/// adjustment layer (its buffer is the comp). `None` when the device can't hold the result.
pub(crate) fn pad(e: &mut Enc, b: &mut GBuf, ctx: &EffectCtx, px: f64) -> Option<()> {
    if ctx.adjustment || !px.is_finite() || px <= 0.0 {
        return Some(());
    }
    b.pad(e, px.ceil().min(16384.0) as u32)
}

/// The test kit's effects (`tests_fx_sig`): unregistered ids the family dispatches in test builds.
#[cfg(test)]
pub(crate) mod test_effect {
    use std::cell::Cell;
    use std::sync::OnceLock;

    use effectcraft_effects::signal::{self, SignalParams};
    use effectcraft_effects::{Buf, EffectCtx, EffectSpec, ParamSpec};
    use effectcraft_keyframe::Value;

    use crate::context::{Enc, Params};
    use crate::effects::GBuf;

    /// Colour × a signal value (0.5..1.5 at 3 Hz, Seed parameter), alpha kept: a pass-through that
    /// still depends on time, seed and instance.
    pub(crate) const PASS_ID: &str = "ec.test.sigpass";
    /// Runs on `sig_test_broken`, which only builds when [`BUILD_BROKEN`] is set.
    pub(crate) const BROKEN_ID: &str = "ec.test.sigbroken";
    pub(crate) const KERNELS_WITH_BROKEN: &[&str] = &[
        "sig_pyr_down",
        "sig_pyr_down_karis",
        "sig_pyr_up",
        "rg_down1",
        "rg_up",
        "rg_composite",
        "rg_matte",
        "fl_main",
        "fl_blur",
        "bk_pre",
        "bk_prefix",
        "bk_gather",
        "bk_post",
        "bk_signed",
        "bk_bin",
        "bk_layer",
        "fr_store",
        "ft_luma",
        "pf_grid",
        "pf_raster",
        "uc_rows",
        "uc_cols",
        "uc_sharpen",
        "sig_test_pass",
        "sig_test_threshold",
        "sig_test_composite",
        "sig_test_broken",
    ];

    thread_local! {
        /// Set on the thread that builds a `GpuContext`: it then also tries `sig_test_broken`.
        pub(crate) static BUILD_BROKEN: Cell<bool> = const { Cell::new(false) };
        /// Set on the thread that builds a `GpuContext`: it then leaves out the
        /// family's kernels with this prefix (an effect whose kernels are all unavailable).
        pub(crate) static DROP_PREFIX: Cell<Option<&'static str>> = const { Cell::new(None) };
    }

    /// [`super::KERNELS`] without the ones starting with `prefix` (one list per prefix, kept).
    pub(crate) fn kernels_without(prefix: &'static str) -> &'static [&'static str] {
        static LISTS: std::sync::Mutex<Vec<(&'static str, &'static [&'static str])>> = std::sync::Mutex::new(Vec::new());
        let Ok(mut lists) = LISTS.lock() else { return super::KERNELS };
        if let Some((_, l)) = lists.iter().find(|(p, _)| *p == prefix) {
            return l;
        }
        let l: &'static [&'static str] = Box::leak(super::KERNELS.iter().copied().filter(|k| !k.starts_with(prefix)).collect::<Vec<_>>().into_boxed_slice());
        lists.push((prefix, l));
        l
    }

    /// The pass-through's gain at this context (CPU and GPU use this one value).
    pub(crate) fn gain(ctx: &EffectCtx) -> f32 {
        let p = SignalParams { frequency: 3.0, octaves: 2, min: 0.5, max: 1.5, ..Default::default() };
        signal::sig(signal::seed(ctx.params.f("seed"), ctx.seed), ctx.time, &p)
    }

    fn render(ctx: &EffectCtx, mut b: Buf) -> Buf {
        let g = gain(ctx);
        for p in &mut b.img.data {
            *p = [p[0] * g, p[1] * g, p[2] * g, p[3]];
        }
        b
    }

    fn spec_for(id: &'static str) -> EffectSpec {
        EffectSpec {
            id,
            name: "Signature Test",
            category: "Test",
            params: vec![ParamSpec {
                id: "seed",
                name: "Seed",
                default: Value::Scalar(0.0),
                ui: effectcraft_project::ParamUi::Slider { min: 0.0, max: 1000.0, slider_min: 0.0, slider_max: 100.0, decimals: 0 },
            }],
            render,
            gpu: true,
            float: true,
        }
    }

    /// The spec of [`PASS_ID`] or [`BROKEN_ID`] (both render the pass-through on the CPU).
    pub(crate) fn spec(id: &str) -> Option<&'static EffectSpec> {
        static PASS: OnceLock<EffectSpec> = OnceLock::new();
        static BROKEN: OnceLock<EffectSpec> = OnceLock::new();
        match id {
            PASS_ID => Some(PASS.get_or_init(|| spec_for(PASS_ID))),
            BROKEN_ID => Some(BROKEN.get_or_init(|| spec_for(BROKEN_ID))),
            _ => None,
        }
    }

    pub(crate) fn apply(e: &mut Enc, id: &str, ctx: &EffectCtx, b: GBuf) -> Option<GBuf> {
        let mut p = Params::default();
        p.f[0][0] = gain(ctx);
        let entry = if id == BROKEN_ID { "sig_test_broken" } else { "sig_test_pass" };
        let out = e.scratch(b.img.width, b.img.height);
        e.pixels(entry, &p, &b.img, None, &out, None);
        Some(GBuf { img: out, ..b })
    }
}

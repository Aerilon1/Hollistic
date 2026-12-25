//! The line map on the GPU:
//! `effectcraft_flow::line_map` as `ofl_lmax` (the dilations), `ofl_xdog` (the difference of
//! Gaussians), `ofl_blackhat` (the closings minus the image, gated by the XDoG's 3 × 3 maximum:
//! the response) and `ofl_hyst` (hysteresis by [`HYST_PASSES`] propagation passes, where the CPU
//! floods without a limit), in a module of its own (`shaders/fx_sig_flow_lines.wgsl`): a kernel
//! that fails there disables this path only. The CPU uploads the luma plane and reads back the
//! response and the line state; the soft map is made from them as the CPU does.
//!
//! Quantisation and segments stay on the CPU (connected components). the GPU flow
//! takes Tracking Prep ▸ Lines' structure image now, made on the CPU by `flow::structure` (its
//! line channel stays the CPU's map, so the GPU flow starts from the CPU's exact inputs).
//!
//! The binary map agrees with the CPU's on ≥ 99.5 % of pixels (a response within float rounding
//! of a threshold, or a weak path longer than the passes, may differ).

use effectcraft_flow::{LineMap, LineOpts, lines};
use effectcraft_raster::Image;

use super::Backend;
use super::graph::{Graph, Params, groups16};
use crate::context::GpuContext;
use crate::fx_sig::atomics::{self, Family};

/// Hysteresis propagation passes (a weak run of the line longer than this from every seed is
/// left out, where the CPU keeps it).
pub const HYST_PASSES: usize = 24;

/// The module's WGSL and kernels.
pub(crate) const WGSL: &str = include_str!("../../shaders/fx_sig_flow_lines.wgsl");
pub(crate) const KERNELS: &[&str] = &["ofl_lmax", "ofl_xdog", "ofl_blackhat", "ofl_hyst"];

static FAMILY: Family = Family { label: "effectcraft flow lines", body: WGSL, kernels: KERNELS, ro: super::pipes::RO, rw: super::pipes::RW, acc: false };

/// The line module's pipelines of `ctx`'s device (built on first use; `None` when the module
/// failed).
pub(crate) fn pipes(ctx: &GpuContext) -> Option<std::sync::Arc<atomics::Pipes>> {
    atomics::cached(ctx, &FAMILY)
}

/// The line map of `img` on `ctx` when it can, else on the CPU (`effectcraft_flow::line_map`),
/// and where it was made.
pub fn line_map(ctx: &GpuContext, img: &Image, opts: &LineOpts) -> (LineMap, Backend) {
    let (w, h) = (img.width as usize, img.height as usize);
    let cpu = |why: &str| {
        if !why.is_empty() {
            log::debug!("gpu line map: running on the CPU: {why}");
        }
        (effectcraft_flow::line_map(img, opts), Backend::Cpu)
    };
    if w == 0 || h == 0 || img.data.len() != w * h || u32::try_from(w * h).is_err() {
        return cpu("");
    }
    if ctx.check_health().is_err() {
        return cpu("the GPU context is retired");
    }
    let Some(p) = pipes(ctx) else { return cpu("the line module is unavailable") };
    if !p.has_all(KERNELS) {
        return cpu("line kernels unavailable");
    }
    let luma = lines::luma_of(img);
    let (wu, hu) = (w as u32, h as u32);
    let params = |u0: [u32; 4]| Params { u: [u0, [0; 4], [0; 4], [0; 4]], ..Params::default() };
    let mut g = Graph::default();
    let l = g.upload(&luma);
    let (d1, d2, dog, resp) = (g.buf(w * h), g.buf(w * h), g.buf(w * h), g.buf(w * h));
    let groups = groups16(w, h);
    g.run("ofl_lmax", params([wu, hu, 0, 0]), &[l], &[d1, d2], groups);
    let (k1, k2) = (lines::gauss_taps(lines::XDOG_SIGMA), lines::gauss_taps(lines::XDOG_SIGMA * lines::XDOG_K));
    if k1.len() > 9 || k2.len() > 9 {
        return cpu("Gaussian taps beyond the kernel's 9");
    }
    let mut xp = params([wu, hu, (k1.len() / 2) as u32, (k2.len() / 2) as u32]);
    for (base, k) in [(0usize, &k1), (3, &k2)] {
        for (j, v) in k.iter().enumerate() {
            xp.f[base + j / 4][j % 4] = *v;
        }
    }
    g.run("ofl_xdog", xp, &[l], &[dog], groups);
    let mut bp = params([wu, hu, 0, 0]);
    bp.f[0][0] = lines::XDOG_GAIN;
    g.run("ofl_blackhat", bp, &[l, d1, d2, dog], &[resp], groups);
    let mut hp = params([wu, hu, 1, 0]);
    hp.f[0] = [opts.high, opts.low, 0.0, 0.0];
    let (mut a, mut b) = (g.buf(w * h), g.buf(w * h));
    g.run("ofl_hyst", hp, &[resp], &[a], groups);
    hp.u[0][2] = 0;
    for _ in 0..HYST_PASSES {
        g.run("ofl_hyst", hp, &[resp, a], &[b], groups);
        std::mem::swap(&mut a, &mut b);
    }
    let out = match g.execute(ctx, &p, &[resp, a]) {
        Ok(o) => o,
        Err(e) => return cpu(&e),
    };
    let (Some(r), Some(state)) = (out.first(), out.get(1)) else { return cpu("a malformed readback") };
    if r.len() < w * h || state.len() < w * h {
        return cpu("a short readback");
    }
    let binary: Vec<bool> = state[..w * h].iter().map(|v| *v > 0.5).collect();
    let high = opts.high.max(1e-6);
    let soft = r[..w * h].iter().zip(&binary).map(|(v, on)| if *on { (v / high).clamp(0.0, 1.0) } else { 0.0 }).collect();
    (LineMap { w, h, soft, binary }, Backend::Gpu)
}

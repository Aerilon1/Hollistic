//! The flow module's shader module, bind group layout and pipelines, built once
//! per device ([`pipes`]) and kept in a cache keyed by the device's context inside `fx_sig` (not
//! a field of upstream's `GpuContext`).
//!
//! Built through [`crate::fx_sig::atomics`]' generic pipeline set and per-context
//! cache; the synthesis ([`SYNTH_KERNELS`]: the softmax splat sums in its fixed point) is a second
//! module of the family set, with the accumulator.

use std::sync::Arc;

use crate::context::GpuContext;
use crate::fx_sig::atomics::{self, Family};

/// The flow estimate's WGSL.
pub(crate) const WGSL: &str = include_str!("../../shaders/fx_sig_flow.wgsl");

/// Every compute entry point of the module. One that fails to build makes the whole GPU flow path
/// unavailable (the CPU reference runs instead).
pub(crate) const KERNELS: &[&str] = &[
    "ofl_blur_h",
    "ofl_down",
    "ofl_grad",
    "ofl_grad2",
    "ofl_seed",
    "ofl_upsample",
    "ofl_dis_patch",
    "ofl_dis_dense",
    "ofl_refine_coef",
    "ofl_sor_red",
    "ofl_sor_black",
    "ofl_refine_apply",
    "ofl_consist",
    // fusion.
    "ofl_fuse_cost",
    "ofl_box",
    "ofl_fuse_label",
    "ofl_fuse_mode",
    // The warp detector's Jacobian test and Auto Rigidity's replacement.
    "ofl_jac",
    "ofl_rigid",
    // Guides (DIS's start and the refinement's term).
    "ofl_guide_start",
    "ofl_guide_coef",
    // Vector motion blur (the tiles', the neighbourhoods' longest vectors, the filter).
    "ofl_vb_tile",
    "ofl_vb_near",
    "ofl_vblur",
    // The segment anchors' hint (the coarsest level's start).
    "ofl_hint_start",
];

/// Read-only storage bindings (1…6) and read-write ones (7, 8) after the uniform (0).
pub(crate) const RO: usize = 6;
pub(crate) const RW: usize = 2;

/// The estimate's family (no accumulator).
static FAMILY: Family = Family { label: "effectcraft flow", body: WGSL, kernels: KERNELS, ro: RO, rw: RW, acc: false };

/// The synthesis's module (`shaders/fx_sig_flow_synth.wgsl` after the atomics
/// prelude): a module of its own because the estimate's binds all eight storage buffers a stage
/// has by default and the splat needs the accumulator.
pub(crate) const SYNTH_WGSL: &str = include_str!("../../shaders/fx_sig_flow_synth.wgsl");

/// The synthesis's kernels: one that fails makes the GPU synthesis unavailable
/// (Motion Weighted / Cel Synth then synthesise on the CPU).
pub(crate) const SYNTH_KERNELS: &[&str] = &[
    "ofl_fscale",
    "ofl_splat",
    "ofl_norm",
    "ofl_pp_down",
    "ofl_pp_up",
    "ofl_fs_tile",
    "ofl_fs_dilate",
    "ofl_failsafe",
    "ofl_mw",
    // Cel Synth's palette snap and line layer.
    "ofl_palette_build",
    "ofl_palette_snap",
    "ofl_line_splat",
    "ofl_line_thin",
    "ofl_line_comp",
    // The hold by the splats' agreement.
    "ofl_agree",
    "ofl_fs_tile_q",
];

/// The synthesis's bindings: four read-only (1…4), two read-write (5, 6), the
/// accumulator (9).
pub(crate) const SYNTH_RO: usize = 4;
pub(crate) const SYNTH_RW: usize = 2;

static SYNTH_FAMILY: Family = Family { label: "effectcraft flow synthesis", body: SYNTH_WGSL, kernels: SYNTH_KERNELS, ro: SYNTH_RO, rw: SYNTH_RW, acc: true };

/// A module built for one device.
pub(crate) type FlowPipes = atomics::Pipes;

impl atomics::Pipes {
    /// Every kernel of the family built (the estimate's or the synthesis's; a test hook can drop
    /// one).
    pub(crate) fn complete(&self) -> bool {
        self.has_all(self.kernels)
    }
}

/// The flow estimate's pipelines of `ctx`'s device, built on first use (a failed module is logged
/// once and remembered: `None` from then on); see [`atomics::cached`] for the per-context key.
pub(crate) fn pipes(ctx: &GpuContext) -> Option<Arc<FlowPipes>> {
    atomics::cached(ctx, &FAMILY)
}

/// The synthesis's pipelines of `ctx`'s device.
pub(crate) fn synth_pipes(ctx: &GpuContext) -> Option<Arc<FlowPipes>> {
    atomics::cached(ctx, &SYNTH_FAMILY)
}

/// Test hook: a kernel treated as missing on this thread.
#[cfg(test)]
pub(crate) use crate::fx_sig::atomics::test_hook;

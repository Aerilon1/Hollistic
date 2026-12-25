//! GPU CAS Sharpen, Line Darken and Line Thin vs the CPU effects (the oracle): direct
//! on a buffer at full and half resolution, as adjustment, and composited at 8 and 32 bpc. Run with
//! `WGPU_BACKEND=dx12` too: Direct3D 12 compiles the kernels with FXC.

use effectcraft_effects::ai_filters::{LINE_DARKEN_ID, LINE_THIN_ID, SHARPEN_ID};

use crate::tests::{effect_case, gpu, n};

/// Every kernel compiled on this backend (with `WGPU_BACKEND=dx12`: FXC accepted them; a kernel
/// it rejects is skipped at start-up and its effect would quietly render on the CPU).
#[test]
fn ai_filter_kernels_compile() {
    let Some(g) = gpu() else { return };
    for k in crate::fx_ai_filters::KERNELS {
        assert!(g.ctx.has_kernel(k), "{k} is unavailable on {}", g.ctx.name);
    }
}

#[test]
fn cas_sharpen() {
    effect_case(SHARPEN_ID, &[]);
    effect_case(SHARPEN_ID, &[("sharpness", n(100.0))]);
    effect_case(SHARPEN_ID, &[("sharpness", n(0.0))]);
}

#[test]
fn line_darken() {
    effect_case(LINE_DARKEN_ID, &[]);
    effect_case(LINE_DARKEN_ID, &[("strength", n(200.0)), ("lumaCap", n(255.0)), ("threshold", n(0.0))]);
    effect_case(LINE_DARKEN_ID, &[("thinning", n(128.0)), ("strength", n(96.0))]);
}

#[test]
fn line_thin() {
    effect_case(LINE_THIN_ID, &[]);
    effect_case(LINE_THIN_ID, &[("strength", n(100.0)), ("lineWidth", n(4.0))]);
    effect_case(LINE_THIN_ID, &[("strength", n(0.0))]);
}

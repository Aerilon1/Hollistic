//! Direct3D 12 fixes. An effect kernel the backend couldn't compile (skipped at init, as
//! D3D12's FXC did with several) makes its effect render on the CPU instead of drawing black, and
//! passes writing the same image run in order (wgpu-hal's D3D12 backend left out the barrier).
#![cfg(not(target_arch = "wasm32"))]
#![allow(clippy::expect_used)] // Test setup.

use effectcraft_effects::{Buf, EffectCtx, Params};
use effectcraft_keyframe::Value;
use effectcraft_project::BitDepth;
use effectcraft_render::{Accelerator, Backend, FxStep, RenderOpts, Renderer};
use effectcraft_time::Tick;

use crate::Gpu;
use crate::context::{Enc, GpuContext};
use crate::tests::{Pattern, Scene, diff, gpu, hold_gpu_lock, n, opts, pattern, tolerance};

/// Color Balance runs on `fx_color`'s `fxc_point` kernel.
const ID: &str = "ec.color.colorbalance";
const KERNEL: &str = "fxc_point";

fn vals() -> Vec<(&'static str, Value)> {
    vec![("shadowRed", n(40.0)), ("midGreen", n(-30.0)), ("hiBlue", n(60.0))]
}

/// Whether `g` runs the effect on a buffer (`false` = declined: the renderer runs it on the CPU).
fn runs_effect(g: &Gpu) -> bool {
    let spec = effectcraft_effects::find(ID).expect("the effect exists");
    let size = [70.0, 44.0];
    let mut params = Params { values: spec.params.iter().map(|ps| (ps.id.to_string(), effectcraft_effects::default_value(ps, size))).collect() };
    for (k, v) in vals() {
        params.values.insert(k.to_string(), v);
    }
    let buf = Buf { img: pattern(7, 70, 44), offset: [0.0, 0.0], scale: 1.0, draw_scale: 1.0 };
    let ctx = EffectCtx { params: &params, time: 0.25, layer_size: size, seed: 11, adjustment: false, env: Default::default() };
    g.effects(&[FxStep { spec, ctx }], &buf, None).is_some()
}

#[test]
fn effect_without_its_kernel_renders_on_the_cpu() {
    hold_gpu_lock();
    // With every kernel, the GPU runs the effect.
    let Some(full) = gpu() else { return };
    assert!(runs_effect(full), "{ID} runs on the GPU");
    let Some(mut ctx) = GpuContext::headless() else { return };
    assert!(ctx.has_kernel(KERNEL));
    ctx.forget_kernel(KERNEL);
    let g = Gpu::from_context(ctx);
    // Without its kernel, the GPU declines it instead of returning a black buffer.
    assert!(!runs_effect(&g), "{ID} without {KERNEL} is declined");
    // A frame with the effect on a layer matches the CPU render (the effect ran on the CPU).
    let mut s = Scene::new(BitDepth::Bpc32);
    let bg = s.solid([0.15, 0.1, 0.2], 97, 61);
    s.push(bg);
    let mut l = s.footage(70, 44);
    s.effect(&mut l, ID, &vals());
    s.push(l);
    let cpu = Renderer::new(&s.p, &Pattern, RenderOpts { backend: Backend::Cpu, ..opts() }).comp_frame_cpu(s.cid, Tick::ZERO);
    let mut r = Renderer::new(&s.p, &Pattern, RenderOpts { backend: Backend::Gpu, ..opts() });
    r.accel = Some(&g);
    let img = g.render(&r, s.cid, Tick::ZERO).expect("the GPU renders the frame");
    let d = diff(&cpu, &img, tolerance(BitDepth::Bpc32));
    assert_eq!(d.over, 0, "{ID} without {KERNEL}: {} of {} pixels differ from the CPU (max {}); worst {:?}", d.over, d.total, d.max, d.worst);
}

/// Two passes writing one image in a row (a slow kernel, then a fast clear): the second must
/// land after the first. On Direct3D 12 they raced before `Enc::uav_barrier` (the clear's last
/// workgroups ran while the slow kernel's were still writing).
#[test]
fn consecutive_writes_to_one_image_stay_in_order() {
    let Some(g) = gpu() else { return };
    let (w, h) = (1024, 512);
    let mut e = Enc::new(&g.ctx);
    let src = e.zeros(w, h);
    let zero = e.zeros(1, 1);
    for i in 0..4 {
        let img = e.scratch(w, h);
        // Median over a 17 × 17 window: thousands of loads per pixel.
        let mut slow = crate::context::Params::default();
        slow.u[0] = [8, 0, 0, 0];
        e.pixels("fxn_median", &slow, &src, None, &img, None);
        let v = 0.25 + i as f32 * 0.1;
        let mut fill = crate::context::Params::default();
        fill.f[0] = [v; 4];
        e.pixels("fill", &fill, &zero, None, &img, None);
        let out = e.download(&img).expect("read back");
        let bad = out.data.iter().filter(|px| **px != [v; 4]).count();
        assert_eq!(bad, 0, "pass {i}: {bad} of {} pixels not written in order", out.data.len());
    }
}

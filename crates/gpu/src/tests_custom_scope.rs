//! A frame thread's GPU attempt (`Gpu::within_memory`) that uses a texture
//! whose allocation failed elsewhere fails like an allocation failure (the caller renders the
//! frame on the CPU) instead of reaching the device's uncaptured-error handler (wgpu's default
//! panics the frame thread; the app's retires the GPU compositor). Seen as "Texture with ''
//! label is invalid" panics in `ec-frame` workers in `effectcraft-regress perf --gpu`.

use crate::tests::gpu;

#[test]
fn an_invalid_texture_fails_the_attempt_instead_of_escaping_it() {
    let Some(g) = gpu() else { return };
    let device = g.device();
    // A texture whose creation failed on "another thread": its own scope took the error.
    let other = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let bad = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d { width: 0, height: 0, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    assert!(pollster::block_on(other.pop()).is_some(), "the failed creation reached its own scope");
    // This thread's attempt uses it (a shared upload or pooled texture).
    let attempt = g.within_memory(|| bad.create_view(&Default::default()));
    let Err(e) = attempt else { panic!("the attempt must fail") };
    assert!(e.to_string().contains("invalid"), "{e}");
    // The compositor stays usable.
    assert!(g.context().check_health().is_ok());
    assert!(g.within_memory(|| 7).is_ok_and(|v| v == 7));
}

use effectcraft_project::BitDepth;
use effectcraft_render::{Accelerator, Backend, RenderOpts, Renderer};
use effectcraft_time::Tick;

use crate::tests::{Pattern, Scene, diff, n, set, tolerance};
use crate::{Gpu, GpuContext, ScopeError};

/// A footage layer with a Gaussian Blur (its buffer padded by the blur) over a background.
fn blurred_scene(w: u32) -> Scene {
    let mut s = Scene::new(BitDepth::Bpc32);
    let bg = s.solid([0.15, 0.1, 0.2], 97, 61);
    s.push(bg);
    let mut l = s.footage(w, 44);
    s.effect(&mut l, "ec.blur.gaussian", &[("blurriness", n(6.0))]);
    set(&mut l, "transform/rotation", effectcraft_keyframe::Value::Scalar(8.0));
    s.push(l);
    s
}

fn cpu_frame(s: &Scene) -> effectcraft_raster::Image {
    Renderer::new(&s.p, &Pattern, RenderOpts { backend: Backend::Cpu, ..Default::default() }).comp_frame_cpu(s.cid, Tick::ZERO)
}

/// The scopes say which error it was; validation is not out of memory.
#[test]
fn a_validation_error_is_told_apart_from_running_out_of_memory() {
    let Some(g) = gpu() else { return };
    g.fail_next_scoped_calls(1);
    let e = g.within_scopes(|| g.scoped("a test call", || Some(1))).expect_err("the nested failure fails the attempt");
    assert!(matches!(e, ScopeError::Validation(_)) && !e.is_out_of_memory(), "{e:?}");
    assert_eq!(e.kind(), "GPU validation error");
    assert!(ScopeError::OutOfMemory("x".into()).is_out_of_memory());
    // `within_memory` (upstream's callers) still gets the message.
    g.fail_next_scoped_calls(1);
    assert!(g.within_memory(|| g.scoped("a test call", || Some(1))).is_err());
    assert!(g.within_scopes(|| 3).is_ok_and(|v| v == 3), "nothing left over for the next attempt");
}

/// Auto's CPU side (the CPU compositor with the GPU accelerator) runs a layer's
/// effects on the GPU. One whose chain fails renders them on the CPU (same pixels as the CPU
/// render), nothing escapes to the uncaptured handler (it panics under test), and the compositor
/// stays usable.
#[test]
fn a_failed_effect_chain_on_the_cpu_side_renders_its_effects_on_the_cpu() {
    let Some(g) = gpu() else { return };
    let s = blurred_scene(70);
    let want = cpu_frame(&s);
    let mut r = Renderer::new(&s.p, &Pattern, RenderOpts { backend: Backend::Auto, ..Default::default() });
    r.accel = Some(g as &dyn Accelerator);
    g.fail_next_scoped_calls(1);
    let got = r.comp_frame_cpu(s.cid, Tick::ZERO);
    assert_eq!(got.data, want.data, "the failed chain's effects ran on the CPU");
    assert!(g.context().check_health().is_ok(), "the GPU compositor stays available");
    // Inside an attempt (the frame worker's), the same failure fails it: it renders again on the CPU.
    g.fail_next_scoped_calls(1);
    assert!(matches!(g.within_scopes(|| r.comp_frame_cpu(s.cid, Tick::ZERO)), Err(ScopeError::Validation(_))));
    // The next frame's chain runs on the GPU again.
    let again = g.within_scopes(|| r.comp_frame_cpu(s.cid, Tick::ZERO)).expect("no failure left");
    let d = diff(&want, &again, tolerance(BitDepth::Bpc32));
    assert_eq!(d.over, 0, "{d:?}");
}

/// The export's GPU frames (`Accelerator::comp_frame` outside any attempt) are
/// scoped: a failed one comes back `None` (the CPU renders it) instead of reaching the handler.
#[test]
fn a_failed_gpu_frame_outside_an_attempt_is_declined() {
    let Some(g) = gpu() else { return };
    let s = blurred_scene(70);
    let mut r = Renderer::new(&s.p, &Pattern, RenderOpts { backend: Backend::Gpu, ..Default::default() });
    r.accel = Some(g as &dyn Accelerator);
    g.fail_next_scoped_calls(1);
    assert!(g.comp_frame(&r, s.cid, Tick::ZERO).is_none(), "declined");
    assert!(g.context().check_health().is_ok());
    assert!(g.comp_frame(&r, s.cid, Tick::ZERO).is_some(), "the next frame renders on the GPU");
}

/// A device of its own whose textures are at most `max` px.
fn small_limits(max: u32) -> Option<Gpu> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle().with_env());
    let adapter = crate::primary::primary_or(&instance, wgpu::PowerPreference::default())?; // The primary GPU
    let required_limits = wgpu::Limits { max_texture_dimension_2d: max, max_buffer_size: adapter.limits().max_buffer_size, ..wgpu::Limits::default() };
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("effectcraft gpu (2000 small limits)"),
        required_limits,
        ..Default::default()
    }))
    .ok()?;
    GpuContext::new(&adapter, device, queue).ok().map(Gpu::from_context)
}

/// An effect whose padded buffer is a pixel (or a few) over the device's texture
/// limit renders on the CPU: the same pixels as the CPU render within the GPU tolerance, on the
/// CPU side and on the GPU compositor, and no error escapes (wgpu's default handler panics).
#[test]
fn an_effect_over_the_texture_limit_renders_on_the_cpu() {
    if gpu().is_none() {
        return;
    }
    const MAX: u32 = 256;
    let Some(g) = small_limits(MAX) else { return };
    assert_eq!(g.context().max_dim, MAX);
    // Gaussian Blur 6 pads the 44 px tall buffer well inside the limit, and a width of
    // MAX - pad … MAX + 1 crosses it (the padded texture is one pixel over at some width).
    let mut composited = 0;
    for w in MAX - 40..=MAX + 1 {
        let s = blurred_scene(w);
        let want = cpu_frame(&s);
        for backend in [Backend::Auto, Backend::Gpu] {
            let mut r = Renderer::new(&s.p, &Pattern, RenderOpts { backend, ..Default::default() });
            r.accel = Some(&g as &dyn Accelerator);
            let got = match backend {
                // A frame the compositor declines (a layer over the limit) renders on the CPU.
                Backend::Gpu => match g.within_scopes(|| g.render(&r, s.cid, Tick::ZERO)).expect("no GPU error") {
                    Some(img) => {
                        composited += 1;
                        img
                    }
                    None => want.clone(),
                },
                _ => g.within_scopes(|| r.comp_frame_cpu(s.cid, Tick::ZERO)).expect("no GPU error"),
            };
            let d = diff(&want, &got, tolerance(BitDepth::Bpc32));
            assert_eq!(d.over, 0, "width {w} {backend:?}: {d:?}");
        }
    }
    assert!(composited > 0, "the GPU composited the frames inside the limit");
    assert!(g.context().check_health().is_ok());
}

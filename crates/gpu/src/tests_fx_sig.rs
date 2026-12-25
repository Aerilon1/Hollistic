//! The signature effects' shared test kit, bench and the `fx_sig` family's own checks.
//!
//! Every signature effect package (Radiant Glow, Flicker, Jolt, Bokeh Blur, Facet Trace, Pin
//! Field) calls the kit for its id and a few looks:
//! - [`determinism`]: frames 0..24 rendered in random order and on several threads equal a
//!   sequential render, CPU and GPU (the effect alone, and in a comp once it is registered).
//! - [`half_preview`]: Half resolution ≈ Full downsampled (PSNR ≥ 40 dB), CPU and GPU.
//! - [`premultiplied_edge`]: a layer fading to 50 % alpha gets no dark fringe.
//! - [`bit_depths`]: GPU = CPU at 8 and 32 bpc (`effect_case` for a registered effect).
//! - [`tiny_and_empty`]: 8 × 8, 1 × 1 and empty buffers don't panic, CPU and GPU.
//! - [`backends`]: Vulkan and Direct3D 12 agree within the GPU tolerance (skipped without both).
//! - [`golden`]: the CPU render of a look at 256 × 144 against a reviewed PNG under
//!   `crates/gpu/tests/golden/sig/`, written only with `EFFECTCRAFT_BLESS_SIG=1`.
//! - [`sig_bench`] (call it from an `#[ignore]` test): GPU and host milliseconds at 4K.
//!
//! The kit's own tests run on `fx_sig::test_effect`'s unregistered pass-through effect, so they
//! exercise the effect-alone paths; the comp paths run once a real effect uses the kit.
//! Run with `WGPU_BACKEND=dx12` too: Direct3D 12 compiles the kernels with FXC.
#![allow(clippy::expect_used, clippy::panic)] // Test setup and the kit's assertions.

use std::path::Path;
use std::sync::OnceLock;

use effectcraft_effects::pyramid as cpu_pyr;
use effectcraft_effects::{Buf, EffectCtx, EffectSpec, Params};
use effectcraft_keyframe::Value;
use effectcraft_project::BitDepth;
use effectcraft_raster::{Image, Px};
use effectcraft_render::{Accelerator, Backend, FxStep, RenderOpts, Renderer};
use effectcraft_time::Tick;

use crate::Gpu;
use crate::context::{Enc, GpuContext, Params as KParams};
use crate::effects::GBuf;
use crate::fx_sig::test_effect::{self, BROKEN_ID, PASS_ID};
use crate::pyramid::{FirstLevel, LastLevel, Pyramid};
use crate::tests::{Pattern, Scene, compare_at, diff, effect_case, gpu, hold_gpu_lock, n, opts};

/// The instance seed of every kit render.
const SEED: u32 = 11;

// ---------------------------------------------------------------- devices

/// A context of its own on `backends` (no adapter: `None`). Like `GpuContext::request`, without
/// the environment's backend override.
fn context_on(backends: wgpu::Backends) -> Option<GpuContext> {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = backends;
    let instance = wgpu::Instance::new(desc);
    // Both backends on the primary GPU, not each backend's first card.
    let adapter = crate::primary::primary_or(&instance, wgpu::PowerPreference::HighPerformance)?;
    let limits = adapter.limits();
    let required_limits = wgpu::Limits {
        max_texture_dimension_2d: limits.max_texture_dimension_2d.min(16384),
        max_buffer_size: limits.max_buffer_size,
        ..wgpu::Limits::default()
    };
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("effectcraft gpu (fx_sig tests)"),
        required_limits,
        ..Default::default()
    }))
    .ok()?;
    GpuContext::new(&adapter, device, queue).map_err(|e| eprintln!("fx_sig tests: {backends:?}: {e}")).ok()
}

/// A Direct3D 12 device (shared by the tests; the caller holds the GPU lock).
pub(crate) fn dx12() -> Option<&'static Gpu> {
    static G: OnceLock<Option<Gpu>> = OnceLock::new();
    hold_gpu_lock();
    G.get_or_init(|| context_on(wgpu::Backends::DX12).map(Gpu::from_context)).as_ref()
}

/// A Vulkan device (shared by the tests; the caller holds the GPU lock).
pub(crate) fn vulkan() -> Option<&'static Gpu> {
    static G: OnceLock<Option<Gpu>> = OnceLock::new();
    hold_gpu_lock();
    G.get_or_init(|| context_on(wgpu::Backends::VULKAN).map(Gpu::from_context)).as_ref()
}

/// Run `f` on the shared test device and, when that isn't Direct3D 12, on a Direct3D 12 one too
/// (FXC compiles the kernels there).
pub(crate) fn on_each_device(mut f: impl FnMut(&Gpu)) {
    let Some(g) = gpu() else { return };
    f(g);
    if !g.ctx.name.ends_with("(Dx12)")
        && let Some(d) = dx12()
    {
        f(d);
    }
}

// ---------------------------------------------------------------- inputs and runs

/// The spec of `id`: a registered effect or one of the kit's test effects.
fn spec_of(id: &str) -> &'static EffectSpec {
    test_effect::spec(id).or_else(|| effectcraft_effects::find(id)).unwrap_or_else(|| panic!("no effect {id}"))
}

fn params_of(spec: &EffectSpec, size: [f64; 2], vals: &[(&str, Value)]) -> Params {
    let mut params = Params { values: spec.params.iter().map(|ps| (ps.id.to_string(), effectcraft_effects::default_value(ps, size))).collect() };
    for (k, v) in vals {
        params.values.insert(k.to_string(), v.clone());
    }
    params
}

/// A smooth premultiplied test image: colour gradients, an over-range (HDR) spot and a soft
/// round alpha edge. Smooth, so a Half render can be compared with a downsampled Full one.
pub(crate) fn smooth_pattern(w: u32, h: u32) -> Image {
    let mut img = Image::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let (u, v) = ((x as f32 + 0.5) / w as f32, (y as f32 + 0.5) / h as f32);
            let spot = 3.0 * (-((u - 0.35).powi(2) + (v - 0.4).powi(2)) * 60.0).exp();
            let r = 0.5 + 0.5 * (u * 6.0).sin() + spot;
            let g = 0.5 + 0.5 * (v * 4.0).cos() + spot * 0.8;
            let b = (u + v) * 0.5;
            let d = ((u - 0.5).powi(2) + (v - 0.5).powi(2)).sqrt();
            let a = ((0.48 - d) * 6.0).clamp(0.0, 1.0);
            img.set(x, y, [r * a, g * a, b * a, a]);
        }
    }
    img
}

/// `img` at half size, each pixel the mean of a 2 × 2 block (even sizes).
fn box2(img: &Image) -> Image {
    let (w, h) = (img.width / 2, img.height / 2);
    let mut out = Image::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let (x2, y2) = (x as i64 * 2, y as i64 * 2);
            let q = [img.get(x2, y2), img.get(x2 + 1, y2), img.get(x2, y2 + 1), img.get(x2 + 1, y2 + 1)];
            let mut p = [0.0; 4];
            for (c, v) in p.iter_mut().enumerate() {
                *v = (q[0][c] + q[1][c] + q[2][c] + q[3][c]) * 0.25;
            }
            out.set(x, y, p);
        }
    }
    out
}

/// A deterministic permutation of `0..n`.
fn shuffled(n: usize, seed: u64) -> Vec<usize> {
    let mut v: Vec<usize> = (0..n).collect();
    let mut s = seed | 1;
    for i in (1..n).rev() {
        s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        v.swap(i, (s >> 33) as usize % (i + 1));
    }
    v
}

fn ctx_of<'a>(params: &'a Params, size: [f64; 2], time: f64, adjustment: bool) -> EffectCtx<'a> {
    // A parameter naming the kit's kick track gets the kick host (comp time =
    // layer time); every other run has no host, as before.
    let env = match params.values.values().any(|v| *v == Value::Layer(Some(KICK_LAYER))) {
        true => effectcraft_effects::EffectEnv { host: Some(&KICKS), comp_time: time, ..Default::default() },
        false => Default::default(),
    };
    EffectCtx { params, time, layer_size: size, seed: SEED, adjustment, env }
}

/// The kit's audio layer: a footage layer with sound whose source (= comp time)
/// holds a synthetic kick drum at 120 BPM from 0.48 s ([`kick`]). Name it in a layer parameter
/// (`Value::Layer(Some(KICK_LAYER))`) and the kit's runs read it.
pub(crate) const KICK_LAYER: u64 = 0x4b1c;

struct Kicks;

static KICKS: Kicks = Kicks;

/// A kick `t` seconds after its hit: a decaying 50 Hz body with a falling pitch, 0.3 s long.
pub(crate) fn kick(t: f64) -> f32 {
    if !(0.0..0.3).contains(&t) {
        return 0.0;
    }
    (0.9 * (-t / 0.08).exp() * (std::f64::consts::TAU * (50.0 * t + 2.4 * (1.0 - (-t / 0.02).exp()))).sin()) as f32
}

impl effectcraft_effects::EffectHost for Kicks {
    fn layer(&self, _: u64, _: bool) -> Option<effectcraft_effects::LayerPixels> {
        None
    }
    fn audio(&self, id: u64, start: f64, frames: usize, rate: u32) -> Option<Vec<f32>> {
        if id != KICK_LAYER {
            return None;
        }
        let first = (start * f64::from(rate)).floor() as i64;
        let at = |n: i64| {
            let t = n as f64 / f64::from(rate) - 0.48;
            if t < 0.0 { 0.0 } else { kick(t - (t / 0.5).floor() * 0.5) }
        };
        Some((first..first + frames as i64).flat_map(|n| [at(n), at(n)]).collect())
    }
    fn audio_source(&self, id: u64) -> Option<effectcraft_effects::audio_feat::AudioSource> {
        (id == KICK_LAYER).then_some(effectcraft_effects::audio_feat::AudioSource::affine(0x4b1c_0001, 0, (0.0, 1.0), [f64::NEG_INFINITY, f64::INFINITY]))
    }
}

/// The effect alone on `img` (a buffer at `scale`, layer size = image size / scale) on the CPU.
pub(crate) fn run_cpu(id: &str, vals: &[(&str, Value)], img: &Image, scale: f64, time: f64, adjustment: bool) -> Buf {
    let spec = spec_of(id);
    let size = [img.width as f64 / scale, img.height as f64 / scale];
    let params = params_of(spec, size, vals);
    (spec.render)(&ctx_of(&params, size, time, adjustment), Buf { img: img.clone(), offset: [0.0, 0.0], scale, draw_scale: 1.0 })
}

/// [`run_cpu`] on device `g`: `None` when the GPU declines (the renderer then uses the CPU).
pub(crate) fn run_gpu(g: &Gpu, id: &str, vals: &[(&str, Value)], img: &Image, scale: f64, time: f64, adjustment: bool) -> Option<Buf> {
    let spec = spec_of(id);
    let size = [img.width as f64 / scale, img.height as f64 / scale];
    let params = params_of(spec, size, vals);
    let buf = Buf { img: img.clone(), offset: [0.0, 0.0], scale, draw_scale: 1.0 };
    g.effects(&[FxStep { spec, ctx: ctx_of(&params, size, time, adjustment) }], &buf, None)
}

fn assert_same(a: &Buf, b: &Buf, what: &str) {
    assert_eq!((a.img.width, a.img.height, a.offset, a.scale), (b.img.width, b.img.height, b.offset, b.scale), "{what}: geometry");
    let same = a.img.data.iter().zip(&b.img.data).all(|(p, q)| p.iter().zip(q).all(|(x, y)| x.to_bits() == y.to_bits()));
    assert!(same, "{what}: pixels differ");
}

pub(crate) fn assert_close(cpu: &Buf, gpu: &Buf, tol: f32, what: &str) {
    assert_eq!((cpu.img.width, cpu.img.height, cpu.offset, cpu.scale), (gpu.img.width, gpu.img.height, gpu.offset, gpu.scale), "{what}: geometry");
    let d = diff(&cpu.img, &gpu.img, tol);
    assert_eq!(d.over, 0, "{what}: {} of {} values over {tol} (max {}); worst {:?}", d.over, d.total, d.max, d.worst);
}

// ---------------------------------------------------------------- the kit

/// Frames 0..24 (layer times f / 24 s) in random order and on 4 threads equal a sequential render
/// of the same frames, on the CPU and the GPU; in a comp too when the effect is registered.
pub(crate) fn determinism(id: &str, vals: &[(&str, Value)]) {
    let img = smooth_pattern(64, 40);
    let times: Vec<f64> = (0..24).map(|f| f as f64 / 24.0).collect();
    let check = |label: &str, render: &(dyn Fn(f64) -> Option<Buf> + Sync)| {
        let seq: Vec<Option<Buf>> = times.iter().map(|t| render(*t)).collect();
        let same = |f: usize, got: Option<Buf>, how: &str| match (&seq[f], got) {
            (Some(a), Some(b)) => assert_same(a, &b, &format!("{id} {label} frame {f} {how}")),
            (None, None) => {}
            _ => panic!("{id} {label} frame {f} {how}: rendered once, declined once"),
        };
        for f in shuffled(times.len(), 0x5eed) {
            same(f, render(times[f]), "in random order");
        }
        std::thread::scope(|s| {
            for k in 0..4 {
                let (times, same) = (&times, &same);
                s.spawn(move || {
                    for f in (k..times.len()).step_by(4) {
                        same(f, render(times[f]), "on a thread");
                    }
                });
            }
        });
    };
    check("cpu", &|t| Some(run_cpu(id, vals, &img, 1.0, t, false)));
    if let Some(g) = gpu() {
        check("gpu", &|t| run_gpu(g, id, vals, &img, 1.0, t, false));
    }
    if effectcraft_effects::find(id).is_none() {
        return;
    }
    // In a comp (30 fps): the renderer's host (other times, other layers) and its caches.
    let mut s = Scene::new(BitDepth::Bpc32);
    let mut l = s.footage(70, 44);
    s.effect(&mut l, id, vals);
    s.push(l);
    let frame = |backend: Backend, f: usize| -> Option<Image> {
        let t = Tick::from_seconds_f64(f as f64 / 30.0);
        let mut r = Renderer::new(&s.p, &Pattern, RenderOpts { backend, ..opts() });
        match backend {
            Backend::Gpu => {
                let g = gpu()?;
                r.accel = Some(g);
                g.render(&r, s.cid, t)
            }
            _ => Some(r.comp_frame_cpu(s.cid, t)),
        }
    };
    for backend in [Backend::Cpu, Backend::Gpu] {
        if backend == Backend::Gpu && gpu().is_none() {
            continue;
        }
        let seq: Vec<Option<Image>> = (0..24).map(|f| frame(backend, f)).collect();
        for f in shuffled(24, 0xc0ffee) {
            assert_eq!(frame(backend, f), seq[f], "{id} {backend:?} comp frame {f} in random order");
        }
        // Other threads use the device the test thread already holds the lock for.
        let g = gpu();
        std::thread::scope(|sc| {
            for k in 0..4 {
                let (seq, s) = (&seq, &s);
                sc.spawn(move || {
                    for f in (k..24).step_by(4) {
                        let t = Tick::from_seconds_f64(f as f64 / 30.0);
                        let mut r = Renderer::new(&s.p, &Pattern, RenderOpts { backend, ..opts() });
                        let img = match (backend, g) {
                            (Backend::Gpu, Some(g)) => {
                                r.accel = Some(g);
                                g.render(&r, s.cid, t)
                            }
                            _ => Some(r.comp_frame_cpu(s.cid, t)),
                        };
                        assert_eq!(img, seq[f], "{backend:?} comp frame {f} on a thread");
                    }
                });
            }
        });
    }
}

/// PSNR (dB) of `half` against `full` sampled at each half pixel's layer point (a 2 × 2 mean at
/// even alignment), over the area both cover; peak = the largest full value (at least 1).
fn psnr_half(full: &Buf, half: &Buf) -> f64 {
    let (mut se, mut count, mut peak) = (0.0f64, 0usize, 1.0f64);
    for y in 0..half.img.height {
        for x in 0..half.img.width {
            let lx = (x as f64 + 0.5 - half.offset[0]) / half.scale;
            let ly = (y as f64 + 0.5 - half.offset[1]) / half.scale;
            let (fx, fy) = (lx * full.scale + full.offset[0], ly * full.scale + full.offset[1]);
            if fx < 1.0 || fy < 1.0 || fx > full.img.width as f64 - 1.0 || fy > full.img.height as f64 - 1.0 {
                continue;
            }
            let a = full.img.sample_bilinear(fx, fy);
            let b = half.img.get(x as i64, y as i64);
            for c in 0..4 {
                let d = f64::from(a[c] - b[c]);
                se += d * d;
                peak = peak.max(f64::from(a[c].abs()));
            }
            count += 4;
        }
    }
    if count == 0 || se == 0.0 {
        return f64::INFINITY;
    }
    10.0 * (peak * peak / (se / count as f64)).log10()
}

/// A Half-resolution render (input and pixel parameters at scale 0.5) matches the Full render
/// downsampled: PSNR ≥ 40 dB, CPU and GPU. Pixel-sized parameters must follow `buf.scale`.
pub(crate) fn half_preview(id: &str, vals: &[(&str, Value)]) {
    half_preview_min(id, vals, 40.0);
}

/// [`half_preview`] with another floor (dB), for a look whose Half picture can't hold 40.
pub(crate) fn half_preview_min(id: &str, vals: &[(&str, Value)], min_db: f64) {
    let full_in = smooth_pattern(128, 80);
    let half_in = box2(&full_in);
    let check = |label: &str, run: &dyn Fn(&Image, f64) -> Option<Buf>| {
        let (Some(full), Some(half)) = (run(&full_in, 1.0), run(&half_in, 0.5)) else { return };
        let p = psnr_half(&full, &half);
        assert!(p >= min_db, "{id} {vals:?} {label}: Half preview is {p:.1} dB from Full downsampled (needs {min_db})");
    };
    check("cpu", &|img, s| Some(run_cpu(id, vals, img, s, 0.5, false)));
    if let Some(g) = gpu() {
        check("gpu", &|img, s| run_gpu(g, id, vals, img, s, 0.5, false));
    }
}

/// The darkest un-premultiplied luma among pixels with alpha above 2 %, relative to that of the
/// most opaque pixel, and where: `None` when it is at least 0.9 (no dark fringe).
fn dark_fringe(img: &Image) -> Option<(usize, f32)> {
    let straight = |p: &Px| (0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]) / p[3];
    let top = img.data.iter().filter(|p| p[3] > 0.02).max_by(|a, b| a[3].total_cmp(&b[3]))?;
    let reference = straight(top);
    img.data.iter().enumerate().filter(|(_, p)| p[3] > 0.02).map(|(i, p)| (i, straight(p) / reference)).find(|(_, r)| r.is_nan() || *r < 0.9)
}

/// White fading from 0 to 50 % alpha (premultiplied): the effect leaves no dark fringe where the
/// layer is partly transparent (colour divided by alpha stays ≥ 0.9 × the most opaque pixel's).
pub(crate) fn premultiplied_edge(id: &str, vals: &[(&str, Value)]) {
    let mut img = Image::new(64, 16);
    for y in 0..16 {
        for x in 0..64 {
            let a = 0.5 * x as f32 / 63.0;
            img.set(x, y, [a, a, a, a]);
        }
    }
    let cpu = run_cpu(id, vals, &img, 1.0, 0.5, false);
    assert_eq!(dark_fringe(&cpu.img), None, "{id} {vals:?} cpu: a dark fringe (pixel, relative luma)");
    if let Some(g) = gpu()
        && let Some(out) = run_gpu(g, id, vals, &img, 1.0, 0.5, false)
    {
        assert_eq!(dark_fringe(&out.img), None, "{id} {vals:?} gpu: a dark fringe (pixel, relative luma)");
    }
}

/// GPU = CPU at 8 and 32 bpc: `effect_case` (alone, as adjustment, composited, Half) for a
/// registered effect; the effect alone on 8-bit-quantised and float input otherwise.
pub(crate) fn bit_depths(id: &str, vals: &[(&str, Value)]) {
    if effectcraft_effects::find(id).is_some() {
        effect_case(id, vals);
        return;
    }
    let Some(g) = gpu() else { return };
    for quantised in [true, false] {
        let mut img = smooth_pattern(70, 44);
        if quantised {
            img.quantize(255.0);
        }
        for (scale, adjustment) in [(1.0, false), (0.5, false), (1.0, true)] {
            let cpu = run_cpu(id, vals, &img, scale, 0.25, adjustment);
            let out = run_gpu(g, id, vals, &img, scale, 0.25, adjustment).expect("the GPU runs the effect");
            assert_close(&cpu, &out, 1e-3, &format!("{id} {vals:?} quantised {quantised} scale {scale} adj {adjustment}"));
        }
    }
}

/// 8 × 8, 1 × 1 and empty buffers don't panic on the CPU or the GPU, and agree where both run.
pub(crate) fn tiny_and_empty(id: &str, vals: &[(&str, Value)]) {
    for (w, h) in [(8, 8), (1, 1), (0, 0), (0, 5), (3, 0)] {
        let img = smooth_pattern(w, h);
        let cpu = run_cpu(id, vals, &img, 1.0, 0.5, false);
        if let Some(g) = gpu()
            && let Some(out) = run_gpu(g, id, vals, &img, 1.0, 0.5, false)
            && !cpu.img.is_empty()
        {
            assert_close(&cpu, &out, 1e-3, &format!("{id} {vals:?} {w}×{h}"));
        }
    }
    if effectcraft_effects::find(id).is_some() {
        let mut s = Scene::new(BitDepth::Bpc32);
        let mut l = s.footage(8, 8);
        s.effect(&mut l, id, vals);
        s.push(l);
        crate::tests::check(&format!("{id} 8×8 layer"), compare_at(&s, opts(), Tick::ZERO), 0.0);
    }
}

/// Vulkan and Direct3D 12 give the same result within the GPU tolerance (1e-3), at two times.
/// Skipped (with a note) unless both adapters exist.
pub(crate) fn backends(id: &str, vals: &[(&str, Value)]) {
    let (Some(vk), Some(dx)) = (vulkan(), dx12()) else {
        eprintln!("{id} backends: SKIPPED (needs Vulkan and Direct3D 12 adapters)");
        return;
    };
    let img = smooth_pattern(70, 44);
    for t in [0.0, 0.37] {
        let a = run_gpu(vk, id, vals, &img, 1.0, t, false).expect("Vulkan runs the effect");
        let b = run_gpu(dx, id, vals, &img, 1.0, t, false).expect("Direct3D 12 runs the effect");
        assert_close(&a, &b, 1e-3, &format!("{id} {vals:?} Vulkan vs Direct3D 12 at {t}"));
    }
}

/// `img` as 8-bit RGBA bytes (premultiplied, clamped).
fn rgba8(img: &Image) -> Vec<u8> {
    img.data.iter().flat_map(|p| p.map(|c| (c.clamp(0.0, 1.0) * 255.0).round() as u8)).collect()
}

/// Compare the CPU render of look `look` (`vals`, fixed seed, time 0.5 s, 256 × 144) with the PNG
/// in `dir`; with `bless`, write it instead. Up to 0.1 % of the values may be off by one level.
fn golden_in(dir: &Path, bless: bool, id: &str, look: &str, vals: &[(&str, Value)]) -> Result<(), String> {
    golden_on(dir, bless, &smooth_pattern(256, 144), id, look, vals)
}

/// [`golden_in`] on a plate of the caller's.
pub(crate) fn golden_on(dir: &Path, bless: bool, plate: &Image, id: &str, look: &str, vals: &[(&str, Value)]) -> Result<(), String> {
    let out = run_cpu(id, vals, plate, 1.0, 0.5, false);
    let bytes = rgba8(&out.img);
    let file = dir.join(format!("{}-{look}.png", id.replace('.', "_")));
    if bless {
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let png = image::RgbaImage::from_raw(out.img.width, out.img.height, bytes).ok_or("image size")?;
        png.save(&file).map_err(|e| format!("{}: {e}", file.display()))?;
        eprintln!("blessed {} (review it before committing)", file.display());
        return Ok(());
    }
    let want =
        image::open(&file).map_err(|e| format!("no golden {}: {e} (render it with EFFECTCRAFT_BLESS_SIG=1 and review the PNG)", file.display()))?.to_rgba8();
    if want.dimensions() != (out.img.width, out.img.height) {
        return Err(format!("{}: {:?}, the render is {}×{}", file.display(), want.dimensions(), out.img.width, out.img.height));
    }
    let off: Vec<i16> = want.as_raw().iter().zip(&bytes).map(|(a, b)| i16::from(*a) - i16::from(*b)).filter(|d| *d != 0).collect();
    let far = off.iter().filter(|d| d.abs() > 1).count();
    if far > 0 || off.len() * 1000 > bytes.len() {
        return Err(format!("{}: {} values differ ({far} by more than one level)", file.display(), off.len()));
    }
    Ok(())
}

/// The golden image of look `look` (see [`golden_in`]) under `crates/gpu/tests/golden/sig/`,
/// written only when `EFFECTCRAFT_BLESS_SIG=1` (never automatically).
#[allow(dead_code)] // Called by the signature effect packages
pub(crate) fn golden(id: &str, look: &str, vals: &[(&str, Value)]) {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/golden/sig");
    let bless = std::env::var_os("EFFECTCRAFT_BLESS_SIG").is_some_and(|v| v == "1");
    if let Err(e) = golden_in(&dir, bless, id, look, vals) {
        panic!("{id} look {look}: {e}");
    }
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    v.get(v.len() / 2).copied().unwrap_or(0.0)
}

/// Time effect `id` (an `fx_sig` effect) on a `w` × `h` image resident on the GPU: 3 warm-up
/// frames, then the median of 20 of the GPU time (submit → wait; the shared test device has no
/// timestamp queries) and the host time (planning, parameter uploads, recording), printed
/// separately. Call it from an `#[ignore]` test.
pub(crate) fn sig_bench(id: &str, vals: &[(&str, Value)], (w, h): (u32, u32)) {
    let Some(g) = gpu() else {
        eprintln!("sig_bench {id}: SKIPPED (no adapter)");
        return;
    };
    assert!(crate::fx_sig::IDS.contains(&id), "{id} is not in the fx_sig family");
    let spec = spec_of(id);
    let size = [w as f64, h as f64];
    let params = params_of(spec, size, vals);
    let Some(src) = g.ctx.upload_image(&smooth_pattern(w, h)) else {
        eprintln!("sig_bench {id}: SKIPPED ({w}×{h} doesn't fit the device)");
        return;
    };
    g.wait();
    let (mut host, mut dev) = (Vec::new(), Vec::new());
    for i in 0..23 {
        let ctx = ctx_of(&params, size, i as f64 / 24.0, false);
        let mut e = Enc::new(&g.ctx);
        let t0 = std::time::Instant::now();
        let out = crate::fx_sig::apply(&mut e, id, &ctx, GBuf { img: src.clone(), offset: [0.0, 0.0], scale: 1.0, draw_scale: 1.0 });
        let t1 = std::time::Instant::now();
        e.submit();
        g.wait();
        let t2 = std::time::Instant::now();
        assert!(out.is_some() && !e.take_missing(), "{id} runs on the GPU");
        if i >= 3 {
            host.push((t1 - t0).as_secs_f64() * 1e3);
            dev.push((t2 - t1).as_secs_f64() * 1e3);
        }
    }
    eprintln!("sig_bench {id} {w}×{h} on {}: GPU {:.2} ms, host {:.2} ms per frame (median of 20)", g.ctx.name, median(&mut dev), median(&mut host));
}

// ---------------------------------------------------------------- the family

/// Every `fx_sig` id is a registered GPU effect (the kit's test effects aside).
#[test]
fn fx_sig_ids_are_registered_effects() {
    for id in crate::fx_sig::IDS.iter().filter(|id| test_effect::spec(id).is_none()) {
        assert!(effectcraft_effects::find(id).is_some(), "{id} is not registered");
        assert!(effectcraft_effects::GPU_EFFECTS.contains(id), "{id} is not in GPU_EFFECTS");
    }
}

/// A family kernel the driver rejects (here one over every device's workgroup limit) leaves the
/// compositor on: the context builds, lists the kernel as unavailable, keeps the rest of the
/// family, and an effect that needs it is declined (the renderer runs it on the CPU) while the
/// others still run on the GPU.
#[test]
fn a_failing_fx_sig_kernel_falls_back() {
    hold_gpu_lock();
    if gpu().is_none() {
        return;
    }
    test_effect::BUILD_BROKEN.with(|b| b.set(true));
    let ctx = pollster::block_on(GpuContext::request());
    test_effect::BUILD_BROKEN.with(|b| b.set(false));
    let ctx = ctx.expect("the compositor stays on with a broken fx_sig kernel");
    // Effect kernels build on first use (upstream's lazy families): ask for the broken one.
    assert!(!ctx.has_kernel("sig_test_broken"), "the broken kernel doesn't build");
    let names: Vec<&str> = ctx.unavailable_kernels().iter().map(|(e, _)| *e).collect();
    assert!(names.contains(&"sig_test_broken"), "the broken kernel is listed: {names:?}");
    for k in crate::fx_sig::KERNELS {
        assert!(ctx.has_kernel(k), "{k} still builds");
    }
    let g = Gpu::from_context(ctx);
    let img = smooth_pattern(40, 24);
    assert!(run_gpu(&g, BROKEN_ID, &[], &img, 1.0, 0.5, false).is_none(), "an effect on the broken kernel is declined");
    let pass = run_gpu(&g, PASS_ID, &[], &img, 1.0, 0.5, false).expect("the rest of the family runs");
    assert_close(&run_cpu(PASS_ID, &[], &img, 1.0, 0.5, false), &pass, 1e-6, "pass-through beside a broken kernel");
}

/// Pixel sizes follow the preview scale; pads grow the buffer (rounded up, offset moved) except
/// on adjustment layers.
#[test]
fn pads_follow_the_scale_and_skip_adjustment_layers() {
    assert_eq!(crate::fx_sig::scaled(9.0, 0.5), 4.5);
    let Some(g) = gpu() else { return };
    let params = Params { values: Default::default() };
    for (adjustment, size, offset) in [(false, (26, 18), 5.0), (true, (16, 8), 0.0)] {
        let ctx = ctx_of(&params, [16.0, 8.0], 0.0, adjustment);
        let mut e = Enc::new(&g.ctx);
        let img = g.ctx.upload_image(&Image::new(16, 8)).expect("upload");
        let mut b = GBuf { img, offset: [0.0, 0.0], scale: 0.5, draw_scale: 1.0 };
        let px = crate::fx_sig::scaled(9.0, b.scale);
        crate::fx_sig::pad(&mut e, &mut b, &ctx, px).expect("fits");
        assert_eq!(((b.img.width, b.img.height), b.offset), (size, [offset, offset]), "adjustment {adjustment}");
    }
}

// ---------------------------------------------------------------- the pyramid

/// A random HDR image (0..8, premultiplied, alpha 0..1).
fn hdr_image(w: u32, h: u32) -> Image {
    let mut img = Image::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let r = effectcraft_raster::hash_noise(x, y, 1);
            let a = effectcraft_raster::hash_noise(x, y, 4);
            let v = [r * r * 8.0, effectcraft_raster::hash_noise(x, y, 2) * 2.0, effectcraft_raster::hash_noise(x, y, 3), a];
            img.set(x, y, [v[0] * a, v[1] * a, v[2] * a, a]);
        }
    }
    img
}

fn assert_images_close(cpu: &Image, gpu: &Image, what: &str) {
    assert_eq!((cpu.width, cpu.height), (gpu.width, gpu.height), "{what}: size");
    for (i, (a, b)) in cpu.data.iter().zip(&gpu.data).enumerate() {
        for c in 0..4 {
            let tol = 1e-4 * a[c].abs().max(1.0);
            assert!((a[c] - b[c]).abs() <= tol, "{what}: pixel {i} channel {c}: cpu {} gpu {}", a[c], b[c]);
        }
    }
}

const THRESHOLD: f32 = 1.0;
const COMPOSITE: f32 = 0.75;

/// The GPU pyramid of `src` against the CPU twin: every level, then the way up as `last`.
fn pyramid_case(g: &Gpu, src: &Image, levels: usize, karis: bool, prepass: bool, last: u8) {
    let what = format!("{} {}×{} levels {levels} karis {karis} prepass {prepass} last {last}", g.ctx.name, src.width, src.height);
    let weights = [1.0, 0.8, 0.6, 0.5, 0.4, 0.3];
    let thr = |p: Px| if cpu_pyr::luma(p) >= THRESHOLD { p } else { [0.0; 4] };
    let cpu_levels = cpu_pyr::down(src, levels, karis, if prepass { Some(&thr) } else { None });
    let full = (last != 0).then_some((src.width, src.height));
    let mut cpu_up = cpu_pyr::up(&cpu_levels, &weights, full);
    if last == 2
        && let Some(u) = &mut cpu_up
    {
        for (p, s) in u.data.iter_mut().zip(&src.data) {
            *p = [s[0] + p[0] * COMPOSITE, s[1] + p[1] * COMPOSITE, s[2] + p[2] * COMPOSITE, s[3] + p[3] * COMPOSITE];
        }
    }
    let Some(gsrc) = g.ctx.upload_image(src) else { return };
    let mut e = Enc::new(&g.ctx);
    let mut tp = KParams::default();
    tp.f[0][0] = THRESHOLD;
    let first = match (prepass, karis) {
        (true, _) => FirstLevel::Prepass { entry: "sig_test_threshold", params: &tp, karis },
        (false, true) => FirstLevel::Karis,
        (false, false) => FirstLevel::Plain,
    };
    let pyr = Pyramid::down(&mut e, &gsrc, levels, first);
    assert_eq!(pyr.levels.len(), cpu_levels.len(), "{what}: levels");
    for (k, (c, gl)) in cpu_levels.iter().zip(&pyr.levels).enumerate() {
        let got = e.download(gl).expect("level readback");
        assert_images_close(c, &got, &format!("{what}: level {}", k + 1));
    }
    let mut cp = KParams::default();
    cp.f[0][0] = COMPOSITE;
    let last = match last {
        0 => LastLevel::Level1,
        1 => LastLevel::Full,
        _ => LastLevel::Composite { entry: "sig_test_composite", params: &cp },
    };
    let up = pyr.up(&mut e, &weights, last);
    match (cpu_up, up) {
        (Some(c), Some(gu)) => {
            let got = e.download(&gu).expect("up readback");
            assert_images_close(&c, &got, &format!("{what}: up"));
        }
        (None, None) => {}
        (c, gu) => panic!("{what}: cpu up {:?}, gpu up {:?}", c.map(|i| (i.width, i.height)), gu.map(|i| (i.width, i.height))),
    }
    assert!(!e.take_missing(), "{what}: every pyramid kernel ran");
}

/// GPU pyramid = CPU twin (6 levels down and up, random HDR image, ≤ 1e-4 relative to values
/// above 1), plain, Karis-weighted, with a prepass and a composite, on the test device and on
/// Direct3D 12.
#[test]
fn pyramid_cpu_matches_gpu() {
    let src = hdr_image(97, 61);
    on_each_device(|g| {
        pyramid_case(g, &src, 6, false, false, 1);
        pyramid_case(g, &src, 6, true, false, 0);
        pyramid_case(g, &src, 6, true, true, 2);
        pyramid_case(g, &hdr_image(64, 32), 3, false, true, 1);
    });
}

/// Odd and tiny sources (1 × 1 has no levels) build and run on the GPU like the CPU twin.
#[test]
fn pyramid_odd_sizes_on_the_gpu() {
    on_each_device(|g| {
        for (w, h) in [(1, 1), (3, 5), (1, 9), (2, 1)] {
            pyramid_case(g, &hdr_image(w, h), 6, true, false, 1);
            pyramid_case(g, &hdr_image(w, h), 6, false, true, 2);
        }
    });
}

/// A firefly through the GPU's Karis-weighted first level stays within the CPU twin's bound.
#[test]
fn karis_tames_a_firefly_on_the_gpu() {
    let mut src = Image::new(32, 32);
    src.set(13, 14, [1000.0, 1000.0, 1000.0, 1.0]);
    on_each_device(|g| {
        let Some(gsrc) = g.ctx.upload_image(&src) else { return };
        let mut e = Enc::new(&g.ctx);
        let pyr = Pyramid::down(&mut e, &gsrc, 1, FirstLevel::Karis);
        let l1 = e.download(&pyr.levels[0]).expect("readback");
        let max = l1.data.iter().map(|p| cpu_pyr::luma(*p)).fold(0.0f32, f32::max);
        assert!(max <= cpu_pyr::karis_bound() + 1e-3, "{}: {max}", g.ctx.name);
    });
}

// ---------------------------------------------------------------- the kit's own tests

fn seed(v: f64) -> Vec<(&'static str, Value)> {
    vec![("seed", n(v))]
}

#[test]
fn kit_determinism() {
    determinism(PASS_ID, &seed(3.0));
}

#[test]
fn kit_half_preview() {
    half_preview(PASS_ID, &seed(3.0));
}

#[test]
fn kit_premultiplied_edge() {
    premultiplied_edge(PASS_ID, &seed(3.0));
    // The check finds a fringe: a dark band where alpha is low.
    let mut img = Image::new(16, 1);
    for x in 0..16 {
        let a = 0.5 * x as f32 / 15.0;
        let c = if x < 4 { a * 0.5 } else { a };
        img.set(x, 0, [c, c, c, a]);
    }
    assert!(dark_fringe(&img).is_some());
}

#[test]
fn kit_bit_depths() {
    bit_depths(PASS_ID, &seed(3.0));
}

#[test]
fn kit_tiny_and_empty() {
    tiny_and_empty(PASS_ID, &seed(3.0));
}

#[test]
fn kit_backends() {
    backends(PASS_ID, &seed(3.0));
}

#[test]
fn kit_golden_blesses_and_compares() {
    let dir = std::env::temp_dir().join(format!("effectcraft-sig-golden-{}", std::process::id()));
    golden_in(&dir, true, PASS_ID, "a", &seed(3.0)).expect("bless");
    golden_in(&dir, false, PASS_ID, "a", &seed(3.0)).expect("the same render matches");
    assert!(golden_in(&dir, false, PASS_ID, "a", &seed(4.0)).is_err(), "another seed differs");
    assert!(golden_in(&dir, false, PASS_ID, "missing", &seed(3.0)).is_err(), "no golden is an error, never written");
    let _ = std::fs::remove_dir_all(&dir);
}

/// The signal reaches the GPU as the same uniform: the pass-through agrees with the CPU between
/// frames too (motion-blur sub-samples).
#[test]
fn kit_signal_uniform_matches_between_frames() {
    let Some(g) = gpu() else { return };
    let img = smooth_pattern(32, 20);
    for k in 0..16 {
        let t = k as f64 / 96.0;
        let cpu = run_cpu(PASS_ID, &seed(9.0), &img, 1.0, t, false);
        let out = run_gpu(g, PASS_ID, &seed(9.0), &img, 1.0, t, false).expect("the GPU runs it");
        assert_close(&cpu, &out, 1e-6, &format!("sub-frame {t}"));
    }
}

/// `cargo test -p effectcraft-gpu --profile gate sig_bench -- --ignored --nocapture`
#[test]
#[ignore = "benchmark: run by hand"]
fn kit_sig_bench_4k() {
    sig_bench(PASS_ID, &seed(3.0), (3840, 2160));
}

/// The kit's Vulkan and Direct3D 12 devices (the `backends` parity checks) both open
/// the primary GPU of a two-GPU machine (the discrete adapter in the lowest PCI slot), not
/// each backend's first card: on boots where Vulkan listed the other card first the parity checks
/// compared two different cards. Skips on a machine with one discrete GPU or under `WGPU_POWER_PREF`.
#[test]
fn the_kits_devices_open_the_primary_gpu() {
    if std::env::var_os("WGPU_POWER_PREF").is_some() {
        return;
    }
    for (backends, device) in [(wgpu::Backends::VULKAN, vulkan as fn() -> Option<&'static Gpu>), (wgpu::Backends::DX12, dx12)] {
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = backends;
        let instance = wgpu::Instance::new(desc);
        let infos: Vec<wgpu::AdapterInfo> = pollster::block_on(instance.enumerate_adapters(backends)).iter().map(wgpu::Adapter::get_info).collect();
        let rows: Vec<(bool, &str)> = infos.iter().map(|i| (i.device_type == wgpu::DeviceType::DiscreteGpu, i.device_pci_bus_id.as_str())).collect();
        let Some(want) = crate::primary::primary_index(&rows).and_then(|i| infos.get(i)) else {
            eprintln!("{backends:?}: one discrete GPU here, nothing to check");
            continue;
        };
        let Some(g) = device() else { continue };
        let want = format!("{} ({:?})", want.name, want.backend);
        assert_eq!(g.ctx.name, want, "{backends:?}: the kit's device is not the primary GPU");
    }
}

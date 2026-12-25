//! Bokeh Blur on the GPU against its CPU oracle, the signature kit, the block prefix
//! precision, a context without the `bk_` kernels and the bench. Run with `WGPU_BACKEND=dx12` too
//! (FXC compiles the `bk_` kernels there).
#![allow(clippy::expect_used, clippy::panic)] // Test setup and assertions.

use effectcraft_effects::bokeh::{self as bk, ID};
use effectcraft_effects::{Buf, EffectCtx, EffectEnv, Params};
use effectcraft_keyframe::Value;
use effectcraft_project::BitDepth;
use effectcraft_raster::Image;
use effectcraft_render::{Accelerator, Backend, FxStep, RenderOpts, Renderer};
use effectcraft_time::Tick;

use crate::Gpu;
use crate::context::GpuContext;
use crate::fx_sig::test_effect;
use crate::tests::{Pattern, Scene, diff, gpu, hold_gpu_lock, n, opts, tolerance};
use crate::tests_fx_sig::{backends, bit_depths, determinism, half_preview, premultiplied_edge, run_cpu, run_gpu, sig_bench, smooth_pattern, tiny_and_empty};

fn e(i: u32) -> Value {
    Value::Enum(i)
}

/// Looks that reach every branch of the kernels (no grain: [`grain_looks`]).
fn looks() -> Vec<Vec<(&'static str, Value)>> {
    vec![
        vec![],
        vec![("shape", e(4)), ("radius", n(12.0)), ("rotation", n(30.0)), ("boost", n(100.0)), ("threshold", n(0.3)), ("highlights/saturation", n(80.0))],
        vec![("shape", e(1)), ("radius", n(9.0)), ("aperture/bladeCurvature", n(-0.5)), ("aperture/aspect", n(2.0)), ("aperture/rim", n(0.7))],
        vec![("shape", e(6)), ("radius", n(10.0)), ("aperture/bubble", e(1)), ("aperture/rim", n(0.4)), ("extras/chromaticFringe", n(8.0))],
        vec![("shape", e(3)), ("radius", n(7.0)), ("aperture/bubble", e(2)), ("extras/edges", e(1)), ("smoothness", n(100.0))],
        vec![("shape", e(4)), ("radius", n(60.0)), ("boost", n(50.0))],
        vec![("shape", e(8)), ("radius", n(30.0)), ("extras/quality", e(1)), ("extras/chromaticFringe", n(-5.0)), ("smoothness", n(0.0))],
        vec![("radius", n(0.0))],
    ]
}

/// Looks with Noise (the grain sits on buffer pixels, so Half preview can't match Full).
fn grain_looks() -> Vec<Vec<(&'static str, Value)>> {
    vec![vec![("radius", n(5.0)), ("extras/noise", n(40.0))], vec![("radius", n(0.0)), ("extras/noise", n(100.0)), ("boost", n(0.0))]]
}

/// A dark ground with a few small HDR point lights (premultiplied, partly transparent at the
/// top).
fn point_lights(w: u32, h: u32) -> Image {
    let mut img = Image::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let a = (y as f32 / h as f32 * 3.0).min(1.0);
            let g = 0.05 + 0.1 * x as f32 / w as f32;
            img.set(x, y, [g * a, g * a, g * a, a]);
        }
    }
    for (i, (fx, fy)) in [(0.2, 0.3), (0.7, 0.6), (0.5, 0.9), (0.9, 0.1)].into_iter().enumerate() {
        let (x, y) = ((fx * w as f32) as u32, (fy * h as f32) as u32);
        let v = [8.0, 30.0, 2.0, 120.0][i];
        img.set(x.min(w - 1), y.min(h - 1), [v, v * 0.7, v * 0.4, 1.0]);
    }
    img
}

fn ctx_with<'a>(params: &'a Params, size: [f64; 2], env: EffectEnv<'a>) -> EffectCtx<'a> {
    EffectCtx { params, time: 0.25, layer_size: size, seed: 11, adjustment: false, env }
}

/// The effect alone on the CPU and on `g` with an explicit environment (working space).
fn pair(g: &Gpu, vals: &[(&str, Value)], img: &Image, scale: f64, env: EffectEnv) -> (Buf, Option<Buf>) {
    let spec = effectcraft_effects::find(ID).expect("registered");
    let size = [img.width as f64 / scale, img.height as f64 / scale];
    let mut params = Params { values: spec.params.iter().map(|ps| (ps.id.to_string(), effectcraft_effects::default_value(ps, size))).collect() };
    for (k, v) in vals {
        params.values.insert(k.to_string(), v.clone());
    }
    let buf = Buf { img: img.clone(), offset: [0.0, 0.0], scale, draw_scale: 1.0 };
    let cpu = (spec.render)(&ctx_with(&params, size, env), buf.clone());
    let out = g.effects(&[FxStep { spec, ctx: ctx_with(&params, size, env) }], &buf, None);
    (cpu, out)
}

fn assert_close(cpu: &Buf, out: &Buf, what: &str) {
    assert_eq!((cpu.img.width, cpu.img.height, cpu.offset, cpu.scale), (out.img.width, out.img.height, out.offset, out.scale), "{what}: geometry");
    let d = diff(&cpu.img, &out.img, 1e-3);
    assert_eq!(d.over, 0, "{what}: {} of {} values over 1e-3 (max {}); worst {:?}", d.over, d.total, d.max, d.worst);
}

/// CPU = GPU on every shape, rim, bubble, the ladder, Exact, the fringe and the grain, in three
/// working spaces, at Full and Half.
#[test]
fn cpu_matches_gpu() {
    let Some(g) = gpu() else { return };
    let envs = [
        ("srgb", EffectEnv::default()),
        ("linear", EffectEnv { working_linear: true, ..Default::default() }),
        ("rec709", EffectEnv { working_space: Some(effectcraft_color::ColorSpace::Rec709), ..Default::default() }),
    ];
    for (label, img) in [("gradients", smooth_pattern(90, 56)), ("point lights", point_lights(83, 47))] {
        for vals in looks().into_iter().chain(grain_looks()) {
            for (ename, env) in envs {
                for scale in [1.0, 0.5] {
                    let (cpu, out) = pair(g, &vals, &img, scale, env);
                    let out = out.expect("the GPU runs Bokeh Blur");
                    assert_close(&cpu, &out, &format!("{label} {vals:?} {ename} scale {scale}"));
                }
            }
        }
    }
}

/// Every shape at Exact against the CPU (the polygons' spans, both rotations).
#[test]
fn every_shape_matches_the_cpu() {
    let Some(g) = gpu() else { return };
    let img = point_lights(64, 48);
    for shape in 0..bk::SHAPES.len() as u32 {
        for quality in [0, 1] {
            let vals = [("shape", e(shape)), ("radius", n(26.0)), ("rotation", n(17.0)), ("extras/quality", e(quality))];
            let (cpu, out) = pair(g, &vals, &img, 1.0, EffectEnv::default());
            assert_close(&cpu, &out.expect("the GPU runs it"), &format!("shape {shape} quality {quality}"));
        }
    }
}

/// The block prefix sums keep a dark gradient beside a hot highlight exact on the GPU too (a
/// whole-row `f32` prefix would be ~1e-4 off here).
#[test]
fn dark_gradient_stays_precise_on_the_gpu() {
    let Some(g) = gpu() else { return };
    let (w, h, split) = (3840u32, 4u32, 1920u32);
    let mut img = Image::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let v = if x < split { 200.0 } else { 0.001 + 0.009 * (x - split) as f32 / (w - split) as f32 };
            img.set(x, y, [v, v, v, 1.0]);
        }
    }
    let vals = [("radius", n(6.0)), ("boost", n(0.0)), ("smoothness", n(0.0)), ("extras/quality", e(1)), ("extras/edges", e(1))];
    let env = EffectEnv { working_linear: true, ..Default::default() };
    let (cpu, out) = pair(g, &vals, &img, 1.0, env);
    let out = out.expect("the GPU runs it");
    let mut worst = 0.0f32;
    for y in 0..h {
        for x in split + 10..w {
            let (a, b) = (cpu.img.get(x as i64, y as i64), out.img.get(x as i64, y as i64));
            worst = worst.max((a[0] - b[0]).abs());
        }
    }
    assert!(worst <= 1e-5, "the dark gradient is {worst} from the CPU");
}

#[test]
fn bokeh_kit() {
    for vals in looks() {
        determinism(ID, &vals);
        half_preview(ID, &vals);
        bit_depths(ID, &vals);
        tiny_and_empty(ID, &vals);
    }
    for vals in grain_looks() {
        determinism(ID, &vals);
        bit_depths(ID, &vals);
        tiny_and_empty(ID, &vals);
    }
    premultiplied_edge(ID, &[]);
    premultiplied_edge(ID, &[("extras/edges", e(1))]);
}

#[test]
fn bokeh_backends() {
    for vals in looks().into_iter().chain(grain_looks()) {
        backends(ID, &vals);
    }
}

/// On an adjustment layer the buffer keeps its size (edges repeat) and the GPU matches the CPU.
#[test]
fn adjustment_layers_do_not_pad() {
    let img = smooth_pattern(40, 24);
    let cpu = run_cpu(ID, &[("radius", n(30.0))], &img, 1.0, 0.0, true);
    assert_eq!((cpu.img.width, cpu.img.height, cpu.offset), (40, 24, [0.0, 0.0]));
    let Some(g) = gpu() else { return };
    let out = run_gpu(g, ID, &[("radius", n(30.0))], &img, 1.0, 0.0, true).expect("the GPU runs it");
    assert_close(&cpu, &out, "adjustment layer");
}

/// A context whose `bk_` kernels didn't build (as when a driver rejects them) keeps the
/// compositor on: Bokeh Blur is declined on the GPU, the rest of the family still runs there, and
/// a comp with Bokeh Blur renders through the CPU twin to the CPU's result.
#[test]
fn missing_bokeh_kernels_fall_back_to_the_cpu() {
    hold_gpu_lock();
    if gpu().is_none() {
        return;
    }
    test_effect::DROP_PREFIX.with(|d| d.set(Some("bk_")));
    let ctx = pollster::block_on(GpuContext::request());
    test_effect::DROP_PREFIX.with(|d| d.set(None));
    let ctx = ctx.expect("the compositor stays on without the bk_ kernels");
    for k in ["bk_pre", "bk_prefix", "bk_gather", "bk_post", "bk_signed", "bk_bin", "bk_layer"] {
        assert!(!ctx.has_kernel(k), "{k} was left out");
    }
    assert!(ctx.has_kernel("sig_pyr_down") && ctx.has_kernel("rg_up"), "the rest of the family builds");
    let g = Gpu::from_context(ctx);
    let img = smooth_pattern(40, 24);
    assert!(run_gpu(&g, ID, &[], &img, 1.0, 0.0, false).is_none(), "Bokeh Blur is declined on the GPU");
    assert!(run_gpu(&g, effectcraft_effects::radiant_glow::ID, &[], &img, 1.0, 0.0, false).is_some(), "Radiant Glow still runs");

    let mut s = Scene::new(BitDepth::Bpc32);
    let mut l = s.footage(48, 32);
    s.effect(&mut l, ID, &[("radius", n(6.0)), ("shape", e(4))]);
    s.push(l);
    let cpu = Renderer::new(&s.p, &Pattern, RenderOpts { backend: Backend::Cpu, ..opts() }).comp_frame_cpu(s.cid, Tick::ZERO);
    let mut r = Renderer::new(&s.p, &Pattern, RenderOpts { backend: Backend::Gpu, ..opts() });
    r.accel = Some(&g);
    let img = g.render(&r, s.cid, Tick::ZERO).expect("the frame renders");
    let d = diff(&cpu, &img, tolerance(BitDepth::Bpc32));
    assert_eq!(d.over, 0, "the CPU twin's frame: {} of {} values over (max {}); worst {:?}", d.over, d.total, d.max, d.worst);
}

/// `cargo test -p effectcraft-gpu --profile gate bokeh_bench -- --ignored --nocapture`: the target
/// is ≤ 6 ms per 4K frame at radius 100 (hexagon and circle, Quality ▸ Auto); Exact is reported.
#[test]
#[ignore = "benchmark: run by hand"]
fn bokeh_bench_4k() {
    sig_bench(ID, &[("radius", n(100.0)), ("shape", e(4)), ("boost", n(50.0))], (3840, 2160));
    sig_bench(ID, &[("radius", n(100.0)), ("shape", e(0)), ("boost", n(50.0))], (3840, 2160));
    sig_bench(ID, &[("radius", n(400.0)), ("shape", e(4))], (3840, 2160));
    sig_bench(ID, &[("radius", n(24.0)), ("shape", e(4))], (3840, 2160));
    sig_bench(ID, &[("radius", n(100.0)), ("shape", e(4)), ("aperture/bubble", e(2)), ("extras/chromaticFringe", n(5.0))], (3840, 2160));
    sig_bench(ID, &[("radius", n(100.0)), ("shape", e(4)), ("smoothness", n(0.0)), ("extras/quality", e(1))], (3840, 2160));
}

// ---------------------------------------------------------------- Blur Map

/// Hands the effect `map` as every layer (the Blur Map layer).
struct MapHost(Image);

impl effectcraft_effects::EffectHost for MapHost {
    fn layer(&self, _: u64, _: bool) -> Option<effectcraft_effects::LayerPixels> {
        let size = [self.0.width as f64, self.0.height as f64];
        Some(effectcraft_effects::LayerPixels { buf: Buf { img: self.0.clone(), offset: [0.0; 2], scale: 1.0, draw_scale: 1.0 }, size })
    }
    fn audio(&self, _: u64, _: f64, _: usize, _: u32) -> Option<Vec<f32>> {
        None
    }
}

/// A depth-like map: a near disc, a far ramp, a mid patch, a soft edge (opaque).
fn depth_map(w: u32, h: u32) -> Image {
    let mut img = Image::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let (fx, fy) = (x as f32 / w as f32, y as f32 / h as f32);
            let disc = ((fx - 0.35).powi(2) + (fy - 0.5).powi(2)).sqrt() < 0.2;
            let v = if disc {
                0.9
            } else if fx > 0.6 && fy < 0.5 {
                0.55
            } else {
                0.1 + 0.4 * fy
            };
            img.set(x, y, [v, v, v, if fx > 0.9 { 0.6 } else { 1.0 }]);
        }
    }
    img
}

fn map_looks() -> Vec<Vec<(&'static str, Value)>> {
    let layer = ("blurMap/layer", Value::Layer(Some(1)));
    vec![
        vec![layer.clone(), ("radius", n(9.0)), ("blurMap/focusValue", n(0.9))],
        vec![layer.clone(), ("radius", n(9.0)), ("blurMap/focusValue", n(0.3)), ("blurMap/preventBleed", Value::Bool(false))],
        vec![layer.clone(), ("radius", n(60.0)), ("shape", e(4)), ("boost", n(80.0)), ("blurMap/focusValue", n(0.5)), ("blurMap/range", n(0.2))],
        vec![layer.clone(), ("radius", n(60.0)), ("blurMap/focusValue", n(0.5)), ("blurMap/preventBleed", Value::Bool(false)), ("aperture/rim", n(0.5))],
        vec![layer.clone(), ("radius", n(30.0)), ("extras/quality", e(1)), ("extras/chromaticFringe", n(8.0)), ("blurMap/invert", Value::Bool(true))],
        vec![layer.clone(), ("radius", n(12.0)), ("blurMap/channel", e(1)), ("extras/edges", e(1)), ("aperture/bubble", e(2))],
        vec![layer.clone(), ("radius", n(8.0)), ("blurMap/focusFrom", e(1)), ("blurMap/focusPoint", Value::Vec2([20.0, 20.0])), ("extras/noise", n(30.0))],
    ]
}

/// CPU = GPU with a Blur Map layer: both sides of the focus, Prevent Foreground Bleed on and off,
/// the per-bin ladder, Exact, the fringe, Invert, the Alpha channel, padding, a picked focus and
/// the grain, in two working spaces, at Full and Half.
#[test]
fn blur_map_cpu_matches_gpu() {
    let Some(g) = gpu() else { return };
    let host = MapHost(depth_map(90, 56));
    let envs = [
        ("srgb", EffectEnv { host: Some(&host), ..Default::default() }),
        ("linear", EffectEnv { host: Some(&host), working_linear: true, ..Default::default() }),
    ];
    for (label, img) in [("gradients", smooth_pattern(90, 56)), ("point lights", point_lights(90, 56))] {
        for vals in map_looks() {
            for (ename, env) in envs {
                for scale in [1.0, 0.5] {
                    let (cpu, out) = pair(g, &vals, &img, scale, env);
                    let out = out.expect("the GPU runs Bokeh Blur with a map");
                    assert_close(&cpu, &out, &format!("{label} {vals:?} {ename} scale {scale}"));
                }
            }
        }
    }
}

/// A map layer of another size than the layer (and a half-resolution map
/// buffer with an offset): the GPU's `fit` places it as the CPU's `util::fit_layer` does (centred),
/// and the picked focus reads the same map pixel.
struct SizedMap {
    img: Image,
    size: [f64; 2],
    scale: f64,
    offset: [f64; 2],
}

impl effectcraft_effects::EffectHost for SizedMap {
    fn layer(&self, _: u64, _: bool) -> Option<effectcraft_effects::LayerPixels> {
        Some(effectcraft_effects::LayerPixels { buf: Buf { img: self.img.clone(), offset: self.offset, scale: self.scale, draw_scale: 1.0 }, size: self.size })
    }
    fn audio(&self, _: u64, _: f64, _: usize, _: u32) -> Option<Vec<f32>> {
        None
    }
}

#[test]
fn blur_map_of_another_size_matches_the_cpu() {
    let Some(g) = gpu() else { return };
    let hosts = [
        ("smaller", SizedMap { img: depth_map(60, 36), size: [60.0, 36.0], scale: 1.0, offset: [0.0; 2] }),
        ("larger, half resolution", SizedMap { img: depth_map(64, 40), size: [128.0, 80.0], scale: 0.5, offset: [1.5, -2.0] }),
    ];
    let layer = ("blurMap/layer", Value::Layer(Some(1)));
    let looks = [
        vec![layer.clone(), ("radius", n(9.0)), ("blurMap/focusValue", n(0.9))],
        vec![layer.clone(), ("radius", n(30.0)), ("blurMap/focusValue", n(0.3)), ("blurMap/preventBleed", Value::Bool(false))],
        vec![layer.clone(), ("radius", n(8.0)), ("blurMap/focusFrom", e(1)), ("blurMap/focusPoint", Value::Vec2([30.0, 28.0]))],
    ];
    let img = smooth_pattern(90, 56);
    for (label, host) in &hosts {
        for vals in &looks {
            for scale in [1.0, 0.5] {
                let env = EffectEnv { host: Some(host), ..Default::default() };
                let (cpu, out) = pair(g, vals, &img, scale, env);
                let out = out.expect("the GPU runs Bokeh Blur with a map");
                assert_close(&cpu, &out, &format!("{label} {vals:?} scale {scale}"));
            }
        }
    }
}

/// `cargo test -p effectcraft-gpu --profile gate blur_map_bench -- --ignored --nocapture`: 4K,
/// radius 100, hexagon, with a Blur Map (Prevent Foreground Bleed on and off) next to the plain
/// blur. No millisecond target: the numbers are recorded.
#[test]
#[ignore = "benchmark: run by hand"]
fn blur_map_bench_4k() {
    let Some(g) = gpu() else { return };
    let (w, h) = (3840u32, 2160u32);
    let host = MapHost(depth_map(w, h));
    let size = [w as f64, h as f64];
    let spec = effectcraft_effects::find(ID).expect("registered");
    let src = g.ctx.upload_image(&smooth_pattern(w, h)).expect("4K fits");
    let run = |label: &str, vals: &[(&str, Value)]| {
        let mut params = Params { values: spec.params.iter().map(|ps| (ps.id.to_string(), effectcraft_effects::default_value(ps, size))).collect() };
        for (k, v) in vals {
            params.values.insert(k.to_string(), v.clone());
        }
        let mut times = Vec::new();
        for i in 0..13 {
            let ctx = EffectCtx {
                params: &params,
                time: i as f64 / 24.0,
                layer_size: size,
                seed: 3,
                adjustment: false,
                env: EffectEnv { host: Some(&host), ..Default::default() },
            };
            let mut e = crate::context::Enc::new(&g.ctx);
            let t0 = std::time::Instant::now();
            let out = crate::fx_sig::apply(&mut e, ID, &ctx, crate::effects::GBuf { img: src.clone(), offset: [0.0, 0.0], scale: 1.0, draw_scale: 1.0 });
            e.submit();
            g.wait();
            assert!(out.is_some() && !e.take_missing(), "{label} runs on the GPU");
            if i >= 3 {
                times.push(t0.elapsed().as_secs_f64() * 1e3);
            }
        }
        times.sort_by(f64::total_cmp);
        eprintln!("bokeh {label} 4K on {}: {:.2} ms per frame (median of 10, host + GPU)", g.ctx.name, times[times.len() / 2]);
    };
    let base = [("radius", n(100.0)), ("shape", e(4)), ("boost", n(50.0))];
    let map = [("blurMap/layer", Value::Layer(Some(1))), ("blurMap/focusValue", n(0.9))];
    run("plain", &base);
    run("map, prevent on", &[base.as_slice(), &map].concat());
    run("map, prevent off", &[base.as_slice(), &map, &[("blurMap/preventBleed", Value::Bool(false))]].concat());
    run("map, prevent on, Exact", &[base.as_slice(), &map, &[("extras/quality", e(1))]].concat());
}

//! Flicker on the GPU against its CPU oracle, the signature kit and the bench. Run
//! with `WGPU_BACKEND=dx12` too (FXC compiles the `fl_` kernels there).
#![allow(clippy::expect_used, clippy::panic)] // Test setup and assertions.

use effectcraft_effects::flicker::{self as fl, ID};
use effectcraft_effects::{Buf, EffectCtx, EffectEnv, Params};
use effectcraft_keyframe::Value;
use effectcraft_raster::Image;
use effectcraft_render::{Accelerator, FxStep};

use crate::Gpu;
use crate::context::Enc;
use crate::effects::GBuf;
use crate::tests::{diff, gpu, n};
use crate::tests_fx_sig::{backends, bit_depths, determinism, half_preview, premultiplied_edge, run_gpu, sig_bench, smooth_pattern, tiny_and_empty};

fn e(i: u32) -> Value {
    Value::Enum(i)
}

/// Looks that reach every branch of the kernels (and the glow kick).
fn looks() -> Vec<Vec<(&'static str, Value)>> {
    vec![
        vec![],
        vec![
            ("targets/contrast", n(60.0)),
            ("targets/saturation", n(-50.0)),
            ("targets/hue", n(40.0)),
            ("targets/rgbGain", n(70.0)),
            ("targets/hueLag", n(0.2)),
        ],
        vec![
            ("mode", e(2)),
            ("targets/blur", n(6.0)),
            ("targets/jitter", n(2.5)),
            ("targets/opacity", n(60.0)),
            ("spatial/variation", e(1)),
            ("spatial/regionScale", n(20.0)),
        ],
        vec![("mode", e(3)), ("targets/glowKick", n(1.5)), ("spatial/variation", e(2)), ("targets/blur", n(1.5))],
        vec![("mode", e(4)), ("rate", n(3.0)), ("targets/decorrelate", n(100.0)), ("targets/rgbGain", n(100.0)), ("targets/brightnessLag", n(-0.3))],
        vec![("mode", e(1)), ("dropouts/probability", n(40.0)), ("dropouts/color", e(1)), ("dropouts/length", n(2.0))],
        vec![("targets/blur", n(40.0)), ("targets/brightness", n(0.0)), ("randomness", n(0.0)), ("mode", e(4))],
    ]
}

/// A dark ground with a few small HDR points (premultiplied, partly transparent at the top).
fn points(w: u32, h: u32) -> Image {
    let mut img = Image::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let a = (y as f32 / h as f32 * 3.0).min(1.0);
            let g = 0.05 + 0.3 * x as f32 / w as f32;
            img.set(x, y, [g * a, g * 0.8 * a, g * 0.5 * a, a]);
        }
    }
    for (i, (fx, fy)) in [(0.2, 0.3), (0.7, 0.6), (0.5, 0.9)].into_iter().enumerate() {
        let (x, y) = ((fx * w as f32) as u32, (fy * h as f32) as u32);
        let v = [6.0, 25.0, 2.0][i];
        img.set(x.min(w - 1), y.min(h - 1), [v, v * 0.7, v * 0.4, 1.0]);
    }
    img
}

fn ctx_with<'a>(params: &'a Params, size: [f64; 2], time: f64, env: EffectEnv<'a>) -> EffectCtx<'a> {
    EffectCtx { params, time, layer_size: size, seed: 11, adjustment: false, env }
}

fn params_for(vals: &[(&str, Value)], size: [f64; 2]) -> Params {
    let spec = effectcraft_effects::find(ID).expect("registered");
    let mut params = Params { values: spec.params.iter().map(|ps| (ps.id.to_string(), effectcraft_effects::default_value(ps, size))).collect() };
    for (k, v) in vals {
        params.values.insert(k.to_string(), v.clone());
    }
    params
}

/// The effect alone on the CPU and on `g`, at `time`, in an explicit environment.
fn pair(g: &Gpu, vals: &[(&str, Value)], img: &Image, scale: f64, time: f64, env: EffectEnv) -> (Buf, Option<Buf>) {
    let spec = effectcraft_effects::find(ID).expect("registered");
    let size = [img.width as f64 / scale, img.height as f64 / scale];
    let params = params_for(vals, size);
    let buf = Buf { img: img.clone(), offset: [0.0, 0.0], scale, draw_scale: 1.0 };
    let cpu = (spec.render)(&ctx_with(&params, size, time, env), buf.clone());
    let out = g.effects(&[FxStep { spec, ctx: ctx_with(&params, size, time, env) }], &buf, None);
    (cpu, out)
}

fn assert_close(cpu: &Buf, out: &Buf, what: &str) {
    assert_eq!((cpu.img.width, cpu.img.height, cpu.offset, cpu.scale), (out.img.width, out.img.height, out.offset, out.scale), "{what}: geometry");
    let d = diff(&cpu.img, &out.img, 1e-3);
    assert_eq!(d.over, 0, "{what}: {} of {} values over 1e-3 (max {}); worst {:?}", d.over, d.total, d.max, d.worst);
}

#[test]
fn flicker_cpu_matches_gpu() {
    let Some(g) = gpu() else { return };
    let envs = [
        ("srgb", EffectEnv::default()),
        ("linear", EffectEnv { working_linear: true, ..Default::default() }),
        ("rec709", EffectEnv { working_space: Some(effectcraft_color::ColorSpace::Rec709), ..Default::default() }),
    ];
    for (label, img) in [("gradients", smooth_pattern(90, 56)), ("points", points(83, 47))] {
        for vals in looks() {
            for (ename, env) in envs {
                for scale in [1.0, 0.5] {
                    for t in [0.0, 0.37, 1.21] {
                        let (cpu, out) = pair(g, &vals, &img, scale, t, env);
                        let out = out.expect("the GPU runs Flicker");
                        assert_close(&cpu, &out, &format!("{label} {vals:?} {ename} scale {scale} t {t}"));
                    }
                }
            }
        }
    }
}

#[test]
fn flicker_amount_zero_is_bit_exact_on_the_gpu() {
    let Some(g) = gpu() else { return };
    let img = smooth_pattern(48, 30);
    for vals in looks() {
        let mut vals = vals.clone();
        vals.push(("amount", n(0.0)));
        let out = run_gpu(g, ID, &vals, &img, 1.0, 0.4, false).expect("the GPU runs it");
        let same = out.img.data.iter().zip(&img.data).all(|(p, q)| p.iter().zip(q).all(|(a, b)| a.to_bits() == b.to_bits()));
        assert!(same, "{vals:?}: Amount 0 changed the pixels");
    }
}

#[test]
fn noise_regions_match_cpu() {
    let Some(g) = gpu() else { return };
    let img = smooth_pattern(96, 64);
    let vals = [
        ("spatial/variation", e(1)),
        ("spatial/regionScale", n(7.0)),
        ("spatial/regionSpeed", n(3.0)),
        ("targets/brightness", n(2.0)),
        ("targets/opacity", n(70.0)),
    ];
    for t in [0.0, 0.13, 0.5, 7.9, 1000.25] {
        let (cpu, out) = pair(g, &vals, &img, 1.0, t, EffectEnv::default());
        assert_close(&cpu, &out.expect("the GPU runs it"), &format!("noise regions at {t}"));
    }
}

#[test]
fn uniform_is_spatially_constant_on_the_gpu() {
    let Some(g) = gpu() else { return };
    let img = Image::filled(30, 20, [0.3, 0.2, 0.1, 0.8]);
    let vals = [("targets/contrast", n(50.0)), ("targets/hue", n(30.0)), ("targets/rgbGain", n(50.0)), ("targets/opacity", n(50.0))];
    for t in [0.1, 0.77] {
        let out = run_gpu(g, ID, &vals, &img, 1.0, t, false).expect("the GPU runs it");
        let first = out.img.data[0];
        assert!(out.img.data.iter().all(|p| *p == first), "Uniform varies across a flat frame at {t}");
    }
}

/// Working textures one `fx_sig::apply` of Flicker takes from the pool (the device is held by
/// this test: `gpu()` serialises GPU tests).
fn textures_taken(g: &Gpu, vals: &[(&str, Value)], img: &Image, t: f64) -> u64 {
    let size = [img.width as f64, img.height as f64];
    let params = params_for(vals, size);
    let ctx = ctx_with(&params, size, t, EffectEnv::default());
    let src = g.ctx.upload_image(img).expect("upload");
    let before = g.ctx.pool_stats();
    let mut enc = Enc::new(&g.ctx);
    let out = crate::fx_sig::apply(&mut enc, ID, &ctx, GBuf { img: src, offset: [0.0, 0.0], scale: 1.0, draw_scale: 1.0 });
    enc.submit();
    g.wait();
    assert!(out.is_some() && !enc.take_missing(), "Flicker runs on the GPU");
    let after = g.ctx.pool_stats();
    (after.0 + after.1) - (before.0 + before.1)
}

#[test]
fn glow_kick_zero_allocates_no_glow_scratch() {
    let Some(g) = gpu() else { return };
    let img = points(64, 48);
    let off = textures_taken(g, &[("targets/glowKick", n(0.0))], &img, 0.3);
    assert!(off <= 1, "kick 0 takes only the output image: {off}");
    // A sine at 1 Hz, 1 at 0.5 s: the kick runs Radiant Glow's levels.
    let on = textures_taken(g, &[("targets/glowKick", n(1.0)), ("mode", e(3)), ("rate", n(1.0)), ("randomness", n(0.0))], &img, 0.5);
    assert!(on > off, "the kick's pyramid takes working images: {on} vs {off}");
}

#[test]
fn flicker_kit() {
    for vals in looks() {
        determinism(ID, &vals);
        half_preview(ID, &vals);
        bit_depths(ID, &vals);
        tiny_and_empty(ID, &vals);
    }
    premultiplied_edge(ID, &[]);
    premultiplied_edge(ID, &[("targets/opacity", n(50.0)), ("targets/rgbGain", n(30.0)), ("targets/decorrelate", n(0.0))]);
}

#[test]
fn flicker_backends() {
    for vals in looks() {
        backends(ID, &vals);
    }
}

/// The frame helpers agree with what the GPU path reads: no blur levels for a 1 × 1 buffer.
#[test]
fn blur_levels_need_a_pyramid() {
    assert_eq!(fl::blur_levels(3.0, 1, 1), None);
    assert_eq!(fl::blur_levels(0.0, 64, 64), None);
    assert_eq!(fl::blur_levels(1.5, 64, 64), Some((1, 0.5)));
    // Clamped to the last level pair.
    assert_eq!(fl::blur_levels(99.0, 4, 4), Some((1, 1.0)));
}

/// `cargo test -p effectcraft-gpu --profile gate flicker_bench -- --ignored --nocapture`: the
/// target is ≤ 1 ms per 4K frame, ≤ 3 ms with the glow kick.
#[test]
#[ignore = "benchmark: run by hand"]
fn flicker_bench_4k() {
    sig_bench(ID, &[], (3840, 2160));
    sig_bench(ID, &[("targets/contrast", n(50.0)), ("targets/hue", n(20.0)), ("targets/jitter", n(3.0)), ("spatial/variation", e(1))], (3840, 2160));
    sig_bench(ID, &[("targets/blur", n(20.0))], (3840, 2160));
    sig_bench(ID, &[("targets/glowKick", n(1.0))], (3840, 2160));
}

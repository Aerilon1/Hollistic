//! Radiant Glow on the GPU against its CPU oracle, the signature kit, the wide-radius
//! memory cap, the matte layer and the bench. Run with `WGPU_BACKEND=dx12` too (FXC compiles
//! the `rg_` kernels there).
#![allow(clippy::expect_used, clippy::panic)] // Test setup and assertions.

use effectcraft_effects::radiant_glow::{self as rg, ID};
use effectcraft_effects::{Buf, EffectCtx, EffectEnv, Params};
use effectcraft_keyframe::Value;
use effectcraft_project::BitDepth;
use effectcraft_raster::Image;
use effectcraft_render::{Accelerator, Backend, FxStep, RenderOpts, Renderer};
use effectcraft_time::Tick;

use crate::Gpu;
use crate::tests::{Pattern, Scene, check, compare_at, diff, gpu, n, opts};
use crate::tests_fx_sig::{
    backends, bit_depths, determinism, half_preview_min, premultiplied_edge, run_cpu, run_gpu, sig_bench, smooth_pattern, tiny_and_empty,
};

fn e(i: u32) -> Value {
    Value::Enum(i)
}

/// Looks that reach every branch of the kernels.
fn looks() -> Vec<Vec<(&'static str, Value)>> {
    vec![
        vec![],
        vec![("advanced/source", e(1)), ("radius", n(40.0)), ("falloff", n(90.0)), ("exposure", n(1.5))],
        vec![("advanced/chromaticSpread", n(1.0)), ("advanced/aspect", n(4.0)), ("advanced/angle", n(30.0)), ("radius", n(60.0))],
        vec![("advanced/composite", e(1)), ("advanced/rollOff", n(40.0)), ("color", e(1)), ("knee", n(0.1))],
        vec![("advanced/composite", e(2)), ("advanced/alpha", e(1)), ("advanced/padEdges", e(1)), ("advanced/aspect", n(0.3))],
        vec![("amount", n(0.0))],
    ]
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

#[test]
fn cpu_matches_gpu() {
    let Some(g) = gpu() else { return };
    let envs = [
        ("srgb", EffectEnv::default()),
        ("linear", EffectEnv { working_linear: true, ..Default::default() }),
        ("rec709", EffectEnv { working_space: Some(effectcraft_color::ColorSpace::Rec709), ..Default::default() }),
    ];
    for (label, img) in [("gradients", smooth_pattern(90, 56)), ("point lights", point_lights(83, 47))] {
        for vals in looks() {
            for (ename, env) in envs {
                for scale in [1.0, 0.5] {
                    let (cpu, out) = pair(g, &vals, &img, scale, env);
                    let out = out.expect("the GPU runs Radiant Glow");
                    assert_close(&cpu, &out, &format!("{label} {vals:?} {ename} scale {scale}"));
                }
            }
        }
    }
}

#[test]
fn hdr_1000_has_no_nan_on_the_gpu() {
    let Some(g) = gpu() else { return };
    let mut img = Image::filled(40, 30, [0.1, 0.1, 0.1, 1.0]);
    for y in 8..20 {
        for x in 10..25 {
            img.set(x, y, [1000.0, 1000.0, 1000.0, 1.0]);
        }
    }
    for vals in looks() {
        let out = run_gpu(g, ID, &vals, &img, 1.0, 0.5, false).expect("the GPU runs it");
        assert!(out.img.data.iter().flatten().all(|v| v.is_finite()), "{vals:?}: NaN or infinity");
    }
}

#[test]
fn radiant_glow_kit() {
    for (k, vals) in looks().into_iter().enumerate() {
        determinism(ID, &vals);
        // Look 4 stacks Glow Only, Pad Edges None and a vertical streak (Aspect 0.3): each option
        // alone keeps the Half preview 42+ dB from Full, together 35 dB at any radius (measured at
        // 40 to 600 px, so not a pixel parameter that misses the preview scale, which would be far
        // lower). Glow Only shows the glow's finest octave, which a Half buffer can't hold.
        half_preview_min(ID, &vals, if k == 4 { 32.0 } else { 40.0 });
        bit_depths(ID, &vals);
        tiny_and_empty(ID, &vals);
    }
    // White fading to 50 % alpha: Keep (the glow brightens, alpha stays) and Glow Only.
    premultiplied_edge(ID, &[("advanced/alpha", e(1))]);
    premultiplied_edge(ID, &[("advanced/composite", e(2))]);
}

#[test]
fn radiant_glow_backends() {
    for vals in looks() {
        backends(ID, &vals);
    }
}

/// A 4K layer at radius 4000: the pad is capped, the GPU runs it (no CPU fallback) and its
/// working images stay within 1 GB.
#[test]
fn radius_4000_stays_on_the_gpu() {
    let (w, h) = (3840u32, 2160u32);
    let vals = [("radius", n(4000.0))];
    let spec = effectcraft_effects::find(ID).expect("registered");
    let size = [w as f64, h as f64];
    let mut params = Params { values: spec.params.iter().map(|ps| (ps.id.to_string(), effectcraft_effects::default_value(ps, size))).collect() };
    params.values.insert("radius".into(), n(4000.0));
    let ctx = ctx_with(&params, size, EffectEnv::default());
    let pad = rg::pad_px(&ctx, 1.0, w, h);
    let (pw, ph) = (w + 2 * pad, h + 2 * pad);
    let plan = rg::plan(&ctx, 1.0, pw, ph);
    let px = |w: u32, h: u32| w as u64 * h as u64;
    let levels: u64 = effectcraft_effects::pyramid::level_sizes(pw, ph, plan.levels).iter().map(|(lw, lh)| px(*lw, *lh)).sum();
    // The input, the padded buffer, the output, the levels and the up chain (RGBA f32).
    let bytes = 16 * (px(w, h) + 2 * px(pw, ph) + 2 * levels);
    assert!(bytes <= 1 << 30, "{bytes} bytes of working images (pad {pad}, {} levels)", plan.levels);
    assert!(plan.levels >= 10, "a 4000 px radius uses the wide levels: {}", plan.levels);
    let Some(g) = gpu() else { return };
    let img = smooth_pattern(w, h);
    let out = run_gpu(g, ID, &vals, &img, 1.0, 0.0, false).expect("radius 4000 runs on the GPU");
    assert_eq!((out.img.width, out.img.height), (pw, ph));
}

/// Source ▸ Layer Matte reads another layer: editing that layer's effect re-renders the glow (the
/// cache key follows it), and the GPU matches the CPU.
#[test]
fn editing_the_matte_layer_rerenders() {
    let mut s = Scene::new(BitDepth::Bpc32);
    let mut matte = s.solid([1.0, 1.0, 1.0], 30, 20);
    s.effect(&mut matte, "ec.blur.gaussian", &[("blurriness", n(4.0))]);
    let matte_id = s.push(matte);
    let mut l = s.footage(70, 44);
    s.effect(&mut l, ID, &[("advanced/source", e(2)), (rg::MATTE_LAYER, Value::Layer(Some(matte_id.0))), ("radius", n(20.0))]);
    s.push(l);
    check("matte glow", compare_at(&s, opts(), Tick::ZERO), 0.0);

    let render = |s: &Scene, cache: Option<&effectcraft_render::LayerCache>| {
        let mut r = Renderer::new(&s.p, &Pattern, RenderOpts { backend: Backend::Cpu, ..opts() });
        r.cache = cache;
        r.comp_frame_cpu(s.cid, Tick::ZERO)
    };
    let cache = effectcraft_render::LayerCache::default();
    let before = render(&s, Some(&cache));
    {
        let comp = s.p.comp_mut(s.cid).expect("comp");
        let m = comp.layers.iter_mut().find(|l| l.id == matte_id).expect("the matte layer");
        m.props.prop_mut("effects/#1/blurriness").expect("blurriness").value = n(14.0);
    }
    let cached = render(&s, Some(&cache));
    let fresh = render(&s, None);
    assert!(cached.data == fresh.data, "a cached render after the matte edit equals a fresh one");
    assert!(before.data != fresh.data, "the matte edit changed the glow");
    check("matte glow after the edit", compare_at(&s, opts(), Tick::ZERO), 0.0);
}

/// On an adjustment layer the buffer keeps its size (no pad, whatever the radius) and the GPU
/// matches the CPU.
#[test]
fn adjustment_layers_do_not_pad() {
    let img = smooth_pattern(40, 24);
    let cpu = run_cpu(ID, &[("radius", n(300.0))], &img, 1.0, 0.0, true);
    assert_eq!((cpu.img.width, cpu.img.height, cpu.offset), (40, 24, [0.0, 0.0]));
    let Some(g) = gpu() else { return };
    let out = run_gpu(g, ID, &[("radius", n(300.0))], &img, 1.0, 0.0, true).expect("the GPU runs it");
    assert_close(&cpu, &out, "adjustment layer");
}

/// `cargo test -p effectcraft-gpu --profile gate radiant_glow_bench -- --ignored --nocapture`:
/// the target is ≤ 3 ms per 4K frame at radius 100 and 2000, and doubling the radius changes
/// the GPU time by ≤ 10 %.
#[test]
#[ignore = "benchmark: run by hand"]
fn radiant_glow_bench_4k() {
    for radius in [100.0, 1000.0, 2000.0] {
        sig_bench(ID, &[("radius", n(radius)), ("advanced/padEdges", e(1))], (3840, 2160));
    }
    sig_bench(ID, &[("radius", n(2000.0))], (3840, 2160));
    sig_bench(ID, &[("radius", n(100.0)), ("advanced/aspect", n(4.0))], (3840, 2160));
}

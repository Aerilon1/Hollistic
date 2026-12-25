//! AI Upscale ▸ Classic (no AI) on the GPU (`fx_sig/upscale_classic.rs`) against its
//! CPU reference (`effectcraft_effects::upscale_classic::upscale`, and the effect's CPU render), on
//! the shared device and on Direct3D 12 (FXC compiles the `uc_` kernels there); what declines to
//! the CPU (a model, Show ▸ Compare), Auto meaning Classic without a resolver, and the bench.
#![allow(clippy::expect_used, clippy::panic)] // Test setup and assertions.

use effectcraft_effects::ai_upscale::{CLASSIC_INDEX, ID};
use effectcraft_effects::upscale_classic::{self, Opts};
use effectcraft_effects::{Buf, EffectCtx, EffectEnv, Params};
use effectcraft_keyframe::Value;
use effectcraft_raster::Image;

use crate::Gpu;
use crate::context::Enc;
use crate::effects::GBuf;
use crate::tests::{diff, effect_case, n};
use crate::tests_fx_sig::{assert_close, on_each_device, run_cpu, run_gpu, sig_bench, smooth_pattern, tiny_and_empty};

fn e(i: u32) -> Value {
    Value::Enum(i)
}

/// Model ▸ Classic at an explicit Scale (index 0 = 2×, 1 = 4×).
fn classic(scale: u32) -> Vec<(&'static str, Value)> {
    vec![("model", e(CLASSIC_INDEX)), ("scale", e(scale))]
}

/// Hard edges with alpha: a bright bar, a diagonal step and a transparent corner (premultiplied),
/// where the anti-ring clamp and the sharpening's limits act.
fn edges(w: u32, h: u32) -> Image {
    let mut img = Image::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let v = if x == w / 3 {
                0.95
            } else if x + y < (w + h) / 2 {
                0.1
            } else {
                0.8
            };
            let a = if x < 4 && y < 4 {
                0.0
            } else if y < 3 {
                0.5
            } else {
                1.0
            };
            img.set(x, y, [v * a, v * 0.7 * a, v * 0.4 * a, a]);
        }
    }
    img
}

/// The controls of a look (Sharpness / Anti-ring 0..100 → 0..1, defaults 50 / 100).
fn opts_of(vals: &[(&str, Value)]) -> Opts {
    let get = |id: &str, d: f32| {
        vals.iter().find(|(k, _)| *k == id).map_or(d, |(_, v)| match v {
            Value::Scalar(s) => *s as f32 / 100.0,
            _ => d,
        })
    };
    Opts { sharpness: get("classicSharpness", upscale_classic::DEFAULT_SHARPNESS), anti_ring: get("classicAntiRing", 1.0) }
}

/// The looks: the defaults, no sharpening, full sharpening without the clamp, a half clamp.
fn looks(scale: u32) -> Vec<Vec<(&'static str, Value)>> {
    let mut v = vec![classic(scale)];
    for extra in [
        vec![("classicSharpness", n(0.0))],
        vec![("classicSharpness", n(100.0)), ("classicAntiRing", n(0.0))],
        vec![("classicSharpness", n(30.0)), ("classicAntiRing", n(50.0))],
    ] {
        let mut l = classic(scale);
        l.extend(extra);
        v.push(l);
    }
    v
}

/// `gpu` matches `cpu` within `tol`, but for near-ties of the sharpening's per-pixel limit (a branch
/// on a difference of nearly equal sums, which float rounding can flip): at most 0.1 % of the
/// pixels, each within 1e-2 (relative above 1, `diff`).
fn assert_near(cpu: &Image, gpu: &Image, tol: f32, what: &str) {
    let d = diff(cpu, gpu, tol);
    let ties = d.total / 1000;
    assert!(
        d.over <= ties && d.max < 1e-2,
        "{what}: {} of {} pixels over {tol} (allowed {ties} below 1e-2; max {}); worst {:?}",
        d.over,
        d.total,
        d.max,
        d.worst
    );
}

/// The GPU result equals the CPU reference (float rounding: 2e-4) and the effect's CPU render
/// (whose results pass through the memory cache's f16 samples: 1e-3), with the same geometry, for
/// 2× and 4×, every look, smooth and hard-edged inputs, odd sizes and Half preview — on the shared
/// device and on Direct3D 12 ([`assert_near`]: Sharpness 100 without the clamp flips a few
/// near-ties around the HDR spot, measured 4 of 12 320 pixels at 0.6 %).
#[test]
fn classic_upscale_gpu_matches_the_cpu() {
    on_each_device(|g| {
        for (label, img) in [("smooth", smooth_pattern(70, 44)), ("edges", edges(37, 23))] {
            for (scale_index, ratio) in [(0u32, 2.0f64), (1, 4.0)] {
                for vals in looks(scale_index) {
                    for buf_scale in [1.0, 0.5] {
                        let what = format!("{} {label} ×{ratio} {vals:?} buffer scale {buf_scale}", g.ctx.name);
                        let out = run_gpu(g, ID, &vals, &img, buf_scale, 0.0, false).unwrap_or_else(|| panic!("{what}: the GPU runs Classic"));
                        let (w, h) = upscale_classic::size_for(img.width, img.height, ratio);
                        assert_eq!((out.img.width, out.img.height, out.scale), (w, h, buf_scale * ratio), "{what}: geometry");
                        let reference = upscale_classic::upscale(&img, w, h, ratio, &opts_of(&vals));
                        assert_near(&reference, &out.img, 2e-4, &format!("{what} vs the reference"));
                        let cpu = run_cpu(ID, &vals, &img, buf_scale, 0.0, false);
                        assert_eq!((cpu.offset, cpu.scale), (out.offset, out.scale), "{what}: geometry");
                        assert_near(&cpu.img, &out.img, 1e-3, &format!("{what} vs the CPU render"));
                    }
                }
            }
        }
    });
}

fn ctx_of<'a>(params: &'a Params, size: [f64; 2], adjustment: bool) -> EffectCtx<'a> {
    EffectCtx { params, time: 0.0, layer_size: size, seed: 7, adjustment, env: EffectEnv::default() }
}

fn params_of(vals: &[(&str, Value)], size: [f64; 2]) -> Params {
    let spec = effectcraft_effects::find(ID).expect("registered");
    let mut params = Params { values: spec.params.iter().map(|ps| (ps.id.to_string(), effectcraft_effects::default_value(ps, size))).collect() };
    for (k, v) in vals {
        params.values.insert(k.to_string(), v.clone());
    }
    params
}

/// `fx_sig::apply` of AI Upscale with `vals` on `img` (an adjustment layer when `adjustment`):
/// `None` when it declines (the renderer then runs the effect on the CPU).
fn apply(g: &Gpu, vals: &[(&str, Value)], img: &Image, adjustment: bool) -> Option<(u32, u32, f64)> {
    let size = [img.width as f64, img.height as f64];
    let params = params_of(vals, size);
    let src = g.ctx.upload_image(img).expect("upload");
    let mut enc = Enc::new(&g.ctx);
    let out = crate::fx_sig::apply(&mut enc, ID, &ctx_of(&params, size, adjustment), GBuf { img: src, offset: [0.0, 0.0], scale: 1.0, draw_scale: 1.0 });
    enc.submit();
    g.wait();
    assert!(!enc.take_missing(), "every uc_ kernel built");
    out.map(|b| (b.img.width, b.img.height, b.scale))
}

/// A model declines (the CPU runs it through the ML worker), so does Show ▸ Compare (drawn on the
/// CPU); an adjustment layer passes through as it is (the CPU does the same).
#[test]
fn models_and_compare_decline_and_adjustment_layers_pass_through() {
    on_each_device(|g| {
        let img = smooth_pattern(24, 16);
        assert_eq!(apply(g, &[("model", e(1)), ("scale", e(0))], &img, false), None, "Compact runs on the CPU");
        let mut compare = classic(0);
        compare.push(("show", e(1)));
        assert_eq!(apply(g, &compare, &img, false), None, "Show ▸ Compare runs on the CPU");
        assert_eq!(apply(g, &classic(0), &img, true), Some((24, 16, 1.0)), "an adjustment layer keeps the comp's size");
        assert_eq!(apply(g, &classic(1), &img, false), Some((96, 64, 4.0)));
    });
}

/// With no resolver (no AI runtime) Auto means Classic: it runs on the GPU, Scale ▸
/// Auto without a host answer at 2×, and matches the CPU render.
#[test]
fn auto_without_a_resolver_is_classic_on_the_gpu() {
    on_each_device(|g| {
        let img = smooth_pattern(40, 30);
        let vals = [("model", e(0))];
        let out = run_gpu(g, ID, &vals, &img, 1.0, 0.0, false).expect("Auto runs Classic on the GPU");
        assert_eq!((out.img.width, out.img.height, out.scale), (80, 60, 2.0));
        assert_close(&run_cpu(ID, &vals, &img, 1.0, 0.0, false), &out, 1e-3, "Auto = Classic");
    });
}

/// 8 × 8, 1 × 1 and empty buffers; a footage layer with Classic composited at 8 and 32 bpc, Full
/// and Half, on the GPU compositor against the CPU one.
#[test]
fn classic_upscale_kit() {
    tiny_and_empty(ID, &classic(0));
    effect_case(ID, &classic(0));
    effect_case(ID, &[("model", e(CLASSIC_INDEX)), ("scale", e(1)), ("classicSharpness", n(80.0))]);
}

/// 1080p → 4K (2×) per frame on the GPU: no sharpening, the defaults, then no sharpening again (the
/// first run also brings the card up to speed: read the later rows). `--ignored --nocapture`.
#[test]
#[ignore = "bench: prints timings, run with --ignored --nocapture"]
fn classic_upscale_bench_1080p_to_4k() {
    let mut plain = classic(0);
    plain.push(("classicSharpness", n(0.0)));
    sig_bench(ID, &plain, (1920, 1080));
    sig_bench(ID, &classic(0), (1920, 1080));
    sig_bench(ID, &plain, (1920, 1080));
}

/// The CPU reference's time for the same frame, for the record. `--ignored --nocapture`.
#[test]
#[ignore = "bench: prints timings, run with --ignored --nocapture"]
fn classic_upscale_cpu_time_1080p_to_4k() {
    let img = smooth_pattern(1920, 1080);
    let o = Opts::default();
    let mut ms = Vec::new();
    for _ in 0..5 {
        let t = std::time::Instant::now();
        let out: Buf = Buf { img: upscale_classic::upscale(&img, 3840, 2160, 2.0, &o), offset: [0.0; 2], scale: 2.0, draw_scale: 1.0 };
        ms.push(t.elapsed().as_secs_f64() * 1e3);
        assert_eq!(out.img.width, 3840);
    }
    ms.sort_by(f64::total_cmp);
    eprintln!("classic upscale CPU 1920×1080 → 3840×2160: {:.1} ms (median of 5)", ms[2]);
}

/// Masked footage with a leading Classic AI Upscale (both alone and followed by a GPU blur):
/// GPU `seal_plate` mask multiply matches the CPU renderer within GPU rounding tolerance at 8 and 32 bpc.
#[test]
fn masked_leading_classic_upscale_with_gpu_effect_matches_cpu() {
    use std::sync::Arc;

    use effectcraft_color::Label;
    use effectcraft_keyframe::ShapePath;
    use effectcraft_project::build::{self, Ids};
    use effectcraft_project::{AlphaMode, BitDepth, Comp, Footage, FootageKind, ItemId, ItemKind, LayerSource, MaskMode, Project};
    use effectcraft_render::{Backend, FootageSource, RenderOpts, Renderer};
    use effectcraft_time::{FrameRate, Tick};

    use crate::tests::gpu;

    let Some(g) = gpu() else { return };
    let mut p = Project::default();
    let comp = Comp::new(64, 48, FrameRate::FPS_24, Tick::from_seconds_f64(1.0));
    let cid = p.add_item("Comp", Label::Sandstone, None, ItemKind::Comp(comp.clone().into()));
    let fid = p.add_item(
        "clip",
        Label::Aqua,
        None,
        ItemKind::Footage(Footage {
            path: "gpu-upscale-mask.mov".into(),
            kind: FootageKind::Video,
            width: 32,
            height: 24,
            pixel_aspect: 1.0,
            frame_rate: FrameRate::FPS_24,
            duration: Tick::from_seconds_f64(1.0),
            has_video: true,
            alpha: AlphaMode::Ignore,
            loop_count: 1,
            ..Default::default()
        }),
    );
    let mut layer = build::layer(&mut p, &comp, "clip", LayerSource::Footage { item: fid }, (32, 24), None);
    let mut next = p.next_id;
    let mut mask = build::mask(&mut Ids(&mut next), "FeatherMask", ShapePath::rect([16.0, 12.0], 20.0, 14.0), MaskMode::Add, [255, 255, 0]);
    if let Some(f) = mask.get_mut("feather") {
        f.value = Value::Vec2([3.0, 3.0]);
    }
    if let Some(op) = mask.get_mut("opacity") {
        op.value = Value::Scalar(80.0);
    }
    layer.props.sub_mut("masks").unwrap().children.push(mask.into());

    let up_spec = effectcraft_effects::find(ID).unwrap();
    let mut up = effectcraft_effects::instantiate(up_spec, &mut Ids(&mut next), up_spec.name, [32.0, 24.0]);
    if let Some(mp) = up.get_mut("model") {
        mp.value = e(CLASSIC_INDEX);
    }
    if let Some(sp) = up.get_mut("scale") {
        sp.value = e(0);
    }
    layer.props.sub_mut("effects").unwrap().children.push(up.into());
    p.next_id = next;
    p.comp_mut(cid).unwrap().layers.push(layer);

    struct PatSrc;
    impl FootageSource for PatSrc {
        fn frame(&self, _: ItemId, f: &Footage, _: Tick) -> Option<Arc<Image>> {
            Some(Arc::new(edges(f.width, f.height)))
        }
    }

    for with_blur in [false, true] {
        let mut proj = p.clone();
        if with_blur {
            let mut next = proj.next_id;
            let blur_spec = effectcraft_effects::find("ec.blur.gaussian").unwrap();
            let mut blur = effectcraft_effects::instantiate(blur_spec, &mut Ids(&mut next), blur_spec.name, [32.0, 24.0]);
            if let Some(bp) = blur.get_mut("blurriness") {
                bp.value = Value::Scalar(2.5);
            }
            proj.next_id = next;
            proj.comp_mut(cid).unwrap().layers[0].props.sub_mut("effects").unwrap().children.push(blur.into());
        }
        for depth in [BitDepth::Bpc8, BitDepth::Bpc32] {
            proj.settings.bit_depth = depth;
            let cpu = Renderer::new(&proj, &PatSrc, RenderOpts::default()).comp_frame(cid, Tick::ZERO);
            let gpu_img =
                Renderer::new(&proj, &PatSrc, RenderOpts { backend: Backend::Gpu, ..RenderOpts::default() }).with_accel(Some(g)).comp_frame(cid, Tick::ZERO);
            let tol = if depth == BitDepth::Bpc8 { 1.0 / 255.0 + 1e-4 } else { 1e-3 };
            assert_near(&cpu, &gpu_img, tol, &format!("with_blur={with_blur} depth={depth:?}"));
        }
    }
}

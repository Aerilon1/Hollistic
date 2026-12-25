//! Warp Stabilizer's GPU kernel (the homography methods with Stabilize Only / Crop / Crop,
//! Auto-scale framing) vs the CPU effect (the oracle): direct on a buffer at full and half
//! resolution, as adjustment, composited at 8 and 32 bpc and at several frames, on a frame as
//! large as the dev PC's 1440p footage's coordinates need; and the settings the GPU declines
//! (Subspace Warp, Synthesize Edges, Show Track Points) render on the CPU in a GPU run.

use effectcraft_effects::warp_stab::{self, ANALYSIS, GpuWarp, ID};
use effectcraft_keyframe::Value;
use effectcraft_project::BitDepth;
use effectcraft_render::RenderOpts;
use effectcraft_time::Tick;
use effectcraft_track::stabilize::{FrameMotion, WarpAnalysis};

use crate::tests::{Scene, check, compare_at, diff, effect_case, gpu, opts, pattern, set};

/// A shaky analysis of a `w` × `h` layer, 25 fps from layer time 0: jittering translation, a
/// little rotation and zoom pulsing, and a slight perspective sway (so every method corrects
/// something different).
fn analysis(n: usize, w: f64, h: f64) -> String {
    let mut a = WarpAnalysis { version: 1, start: 0.0, frame_duration: 1.0 / 25.0, size: [w, h], detailed: false, frames: vec![], tracks: vec![] };
    for k in 0..n {
        let mut fm = FrameMotion::default();
        if k > 0 {
            let j = |m: usize, s: f64| (((k * m) % 7) as f64 - 3.0) * s;
            let (dx, dy) = (j(5, 0.013 * w), j(3, 0.011 * h));
            let (ang, zoom) = (j(2, 0.004), 1.0 + j(4, 0.003));
            let (a, b) = (zoom * ang.cos(), zoom * ang.sin());
            fm.t = [dx, dy];
            fm.s = [a, b, dx, dy];
            fm.h = [a, -b, dx, b, a, dy, j(6, 2e-5 / w), j(1, 1.5e-5 / h)];
        }
        a.frames.push(fm);
    }
    a.to_json()
}

fn e(v: u32) -> Value {
    Value::Enum(v)
}

/// The instance values: `analysis` with method / framing / result / Preserve Scale.
fn vals(json: &str, method: u32, framing: u32, result: u32, preserve: bool) -> Vec<(&'static str, Value)> {
    vec![
        (ANALYSIS, Value::Str(json.into())),
        ("stabilization/method", e(method)),
        ("borders/framing", e(framing)),
        ("stabilization/result", e(result)),
        ("stabilization/preserveScale", Value::Bool(preserve)),
    ]
}

/// The GPU tests' layer (70 × 44, `effect_direct` renders at layer time 0.25 = frame 6).
const W: f64 = 70.0;
const H: f64 = 44.0;

#[test]
fn homography_methods_and_framings_match_the_cpu() {
    let json = analysis(20, W, H);
    for method in 0..3 {
        for framing in 0..3 {
            let v = vals(&json, method, framing, 0, true);
            let params = effectcraft_effects::Params { values: v.iter().map(|(k, x)| (k.to_string(), x.clone())).collect() };
            let ctx = effectcraft_effects::EffectCtx { params: &params, time: 0.25, layer_size: [W, H], seed: 1, adjustment: false, env: Default::default() };
            let Some(GpuWarp::Warp { src, .. }) = warp_stab::gpu_warp(&ctx, 1.0) else { panic!("method {method} framing {framing}: a warp") };
            assert!(src.apply([35.0, 22.0]) != [35.0, 22.0], "method {method} framing {framing}: frame 6 moves");
            effect_case(ID, &v);
        }
    }
    // No Motion, Preserve Scale off, Additional Scale and the auto-scale limits.
    effect_case(ID, &vals(&json, 2, 2, 1, false));
    effect_case(ID, &vals(&json, 1, 1, 1, false));
    let mut v = vals(&json, 1, 2, 0, false);
    v.extend([("borders/additionalScale", Value::Scalar(130.0)), ("borders/autoScale/actionSafeMargin", Value::Scalar(8.0))]);
    effect_case(ID, &v);
    let mut v = vals(&json, 0, 0, 0, true);
    v.extend([("borders/additionalScale", Value::Scalar(70.0)), ("stabilization/smoothness", Value::Scalar(5.0))]);
    effect_case(ID, &v);
}

#[test]
fn unanalysed_and_other_sizes_pass_through_on_the_gpu() {
    // Not analysed, and analysed for another layer size: the input unchanged (as on the CPU).
    effect_case(ID, &vals("", 1, 2, 0, true));
    effect_case(ID, &vals(&analysis(20, 64.0, 48.0), 1, 2, 0, true));
}

/// Every frame of the clip, composited (layer rotated, over a background) at 8 and 32 bpc.
#[test]
fn composited_frames_match_the_cpu() {
    let json = analysis(20, W, H);
    for depth in [BitDepth::Bpc8, BitDepth::Bpc32] {
        let mut s = Scene::new(depth);
        let bg = s.solid([0.15, 0.1, 0.2], 97, 61);
        s.push(bg);
        let mut l = s.footage(W as u32, H as u32);
        s.effect(&mut l, ID, &vals(&json, 1, 2, 0, true));
        set(&mut l, "transform/rotation", Value::Scalar(8.0));
        s.push(l);
        for k in [0, 3, 7, 12, 19] {
            let t = Tick::from_seconds_f64(k as f64 / 25.0);
            check(&format!("warp stabilizer frame {k} {depth:?}"), compare_at(&s, opts(), t), 0.0);
            check(&format!("warp stabilizer frame {k} {depth:?} half"), compare_at(&s, RenderOpts { scale: 0.5, ..opts() }, t), 0.0);
        }
    }
}

/// Settings the kernel doesn't do render on the CPU inside a GPU run (`gpu_declines`): the
/// composite still matches the CPU render, and the direct kernel refuses them.
#[test]
fn declined_settings_render_on_the_cpu() {
    let json = analysis(20, W, H);
    let cases = [vals(&json, 3, 2, 0, true), vals(&json, 1, 3, 0, true), {
        let mut v = vals(&json, 1, 2, 0, true);
        v.push(("advanced/showTrackPoints", Value::Bool(true)));
        v
    }];
    for v in &cases {
        let spec = effectcraft_effects::find(ID).unwrap();
        let mut params =
            effectcraft_effects::Params { values: spec.params.iter().map(|ps| (ps.id.to_string(), effectcraft_effects::default_value(ps, [W, H]))).collect() };
        for (k, x) in v {
            params.values.insert(k.to_string(), x.clone());
        }
        assert!(warp_stab::gpu_declines(&params), "{v:?}");
        assert!(effectcraft_effects::gpu_declines(ID, &mut || params.clone()));
        let ctx = effectcraft_effects::EffectCtx { params: &params, time: 0.25, layer_size: [W, H], seed: 1, adjustment: false, env: Default::default() };
        assert!(!effectcraft_effects::catalog::gpu_supported(ID, &ctx));
        if let Some(g) = gpu() {
            let buf = effectcraft_effects::Buf { img: pattern(7, W as u32, H as u32), offset: [0.0; 2], scale: 1.0, draw_scale: 1.0 };
            let ran = effectcraft_render::Accelerator::effects(g, &[effectcraft_render::FxStep { spec, ctx }], &buf, None);
            assert!(ran.is_none(), "the kernel declines {v:?}");
        }
        for depth in [BitDepth::Bpc8, BitDepth::Bpc32] {
            let mut s = Scene::new(depth);
            let mut l = s.footage(W as u32, H as u32);
            s.effect(&mut l, ID, v);
            s.effect(&mut l, "ec.color.exposure", &[("master/exposure", Value::Scalar(0.5))]);
            s.push(l);
            check(&format!("declined {v:?} {depth:?}"), compare_at(&s, opts(), Tick::from_seconds_f64(0.2)), 0.0);
        }
    }
}

/// A 1280 × 720 frame (f32 positions up to the frame size): the kernel's single-precision
/// homography lands on the CPU's f64 positions within the usual 32-bit tolerance.
#[test]
fn a_large_frame_matches_the_cpu() {
    let Some(g) = gpu() else { return };
    let (w, h) = (1280.0, 720.0);
    let json = analysis(20, w, h);
    let spec = effectcraft_effects::find(ID).unwrap();
    for (method, framing, scale) in [(1, 2, 1.0), (2, 1, 1.0), (0, 0, 0.5), (2, 2, 0.5)] {
        let mut params =
            effectcraft_effects::Params { values: spec.params.iter().map(|ps| (ps.id.to_string(), effectcraft_effects::default_value(ps, [w, h]))).collect() };
        for (k, x) in vals(&json, method, framing, 0, true) {
            params.values.insert(k.to_string(), x);
        }
        let ctx = || effectcraft_effects::EffectCtx { params: &params, time: 0.33, layer_size: [w, h], seed: 1, adjustment: false, env: Default::default() };
        assert!(matches!(warp_stab::gpu_warp(&ctx(), scale), Some(GpuWarp::Warp { .. })), "a warp, not a pass-through");
        let buf = effectcraft_effects::Buf { img: pattern(5, (w * scale) as u32, (h * scale) as u32), offset: [0.0; 2], scale, draw_scale: 1.0 };
        let cpu = (spec.render)(&ctx(), buf.clone());
        let out = effectcraft_render::Accelerator::effects(g, &[effectcraft_render::FxStep { spec, ctx: ctx() }], &buf, None).expect("the GPU warps it");
        assert_eq!((out.offset, out.scale), (cpu.offset, cpu.scale), "geometry");
        let d = diff(&cpu.img, &out.img, 1e-3);
        // Crop and frame edges are decisions on a position: f32 may put a pixel exactly on an edge
        // on the other side (a handful of pixels in a 900K-pixel frame), never more.
        assert!(cpu.img.data != buf.img.data, "the frame moves");
        eprintln!("warp_stab large frame method {method} framing {framing} scale {scale}: {} over, max {} on {}", d.over, d.max, g.ctx.name);
        assert!(
            d.over * 10_000 <= d.total,
            "method {method} framing {framing} scale {scale}: {} of {} pixels over 1e-3 (max {}); worst {:?}",
            d.over,
            d.total,
            d.max,
            d.worst
        );
    }
}

/// A 97 × 61 footage sequence (a new picture each frame, kept while asked for, as the media pool
/// keeps decoded frames).
#[derive(Default)]
struct Frames(std::sync::Mutex<std::collections::HashMap<i64, std::sync::Arc<effectcraft_raster::Image>>>);

impl effectcraft_render::FootageSource for Frames {
    fn frame(&self, _item: effectcraft_project::ItemId, f: &effectcraft_project::Footage, t: Tick) -> Option<std::sync::Arc<effectcraft_raster::Image>> {
        let i = f.frame_rate.frame_at(t);
        Some(self.0.lock().unwrap().entry(i).or_insert_with(|| std::sync::Arc::new(pattern(3 + i as u32 * 7, f.width, f.height))).clone())
    }
}

/// The stabilized clip stays on the GPU in the compositor: per frame, the decoded picture
/// uploads once and the only readback is the finished frame. Before, the effect read the frame
/// back, warped it on the CPU and uploaded the result; a declined setting (Subspace Warp) still
/// does, and both match the CPU render.
#[test]
fn a_stabilized_clip_stays_on_the_gpu() {
    use effectcraft_project::{AlphaMode, Footage, FootageKind, ItemKind, LayerSource};
    use effectcraft_render::{Backend, Renderer};
    let Some(g) = gpu() else { return };
    let (w, h) = (97u32, 61u32);
    let json = analysis(20, w as f64, h as f64);
    for (method, readbacks) in [(1, 1), (3, 2)] {
        let mut s = Scene::new(BitDepth::Bpc32);
        let f = Footage {
            path: "clip.exr".into(),
            kind: FootageKind::Sequence,
            width: w,
            height: h,
            pixel_aspect: 1.0,
            frame_rate: effectcraft_time::FrameRate::FPS_30,
            duration: Tick::from_seconds_f64(1.0),
            has_video: true,
            alpha: AlphaMode::Premultiplied,
            ..Default::default()
        };
        let fid = s.p.add_item("Clip", effectcraft_color::Label::Lavender, None, ItemKind::Footage(f));
        let mut l = effectcraft_project::build::layer(&mut s.p, &s.comp, "Clip", LayerSource::Footage { item: fid }, (w, h), None);
        s.effect(&mut l, ID, &vals(&json, method, 2, 0, true));
        s.push(l);
        let src = Frames::default();
        let mut r = Renderer::new(&s.p, &src, RenderOpts { backend: Backend::Gpu, ..opts() });
        r.accel = Some(g);
        for k in 1..6 {
            let t = Tick::from_seconds_f64(k as f64 / 30.0);
            let before = g.ctx.transfer_stats();
            let img = g.render(&r, s.cid, t).expect("the GPU renders the frame");
            let after = g.ctx.transfer_stats();
            assert_eq!(after.uploads - before.uploads, readbacks, "method {method} frame {k}: uploads (the picture, plus the CPU step's result)");
            assert_eq!(after.readbacks - before.readbacks, readbacks, "method {method} frame {k}: readbacks (the frame, plus the CPU step's input)");
            let cpu = Renderer::new(&s.p, &src, RenderOpts { backend: Backend::Cpu, ..opts() }).comp_frame_cpu(s.cid, t);
            check(&format!("clip method {method} frame {k}"), Some(diff(&cpu, &img, crate::tests::tolerance(BitDepth::Bpc32))), 0.0);
        }
    }
}

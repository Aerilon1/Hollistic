//! Pin Field 3D on the GPU against its CPU oracle, the grid readback, the
//! signature kit and the bench. Run with `WGPU_BACKEND=dx12` too (FXC compiles `pf_grid` there).
#![allow(clippy::expect_used, clippy::panic)] // Test setup and assertions.

use effectcraft_effects::pinfield::{self as pf, Geo, ID, Inputs, Settings};
use effectcraft_effects::{Buf, EffectCtx, Params};
use effectcraft_keyframe::Value;
use effectcraft_raster::Image;

use crate::context::Enc;
use crate::tests::n;
use crate::tests_fx_sig::{
    KICK_LAYER, assert_close, backends, bit_depths, determinism, half_preview_min, on_each_device, run_cpu, run_gpu, smooth_pattern, tiny_and_empty,
};

fn e(i: u32) -> Value {
    Value::Enum(i)
}

/// Looks that reach every branch: Lines (each direction) and Points, the colour modes, light,
/// depth fade, glow, the backgrounds, smoothing, noise, an orbit and the kit's kick track.
fn looks() -> Vec<Vec<(&'static str, Value)>> {
    vec![
        vec![],
        vec![("mode", e(pf::MODE_POINTS)), ("pointSize", n(4.0)), ("colour", e(pf::COLOUR_GRADIENT)), ("background", e(pf::BG_BLACK))],
        vec![("lines", e(pf::LINES_BOTH)), ("colour", e(pf::COLOUR_SOLID)), ("glow", n(80.0)), ("glowRadius", n(30.0)), ("light", n(100.0))],
        vec![
            ("lines", e(pf::LINES_V)),
            ("background", e(pf::BG_SOURCE)),
            ("smoothing", n(6.0)),
            ("mapTo", e(pf::MAP_SATURATION)),
            ("invert", Value::Bool(true)),
        ],
        vec![("noise", n(15.0)), ("camera/orbit", n(35.0)), ("camera/tilt", n(60.0)), ("depthFade", n(90.0)), ("lineWidth", n(3.0))],
        vec![
            ("mapTo", e(pf::MAP_SPECTRUM)),
            ("audioLayer", Value::Layer(Some(KICK_LAYER))),
            ("travel", Value::Bool(true)),
            ("colour", e(pf::COLOUR_GRADIENT)),
            ("columns", n(32.0)),
            ("rows", n(24.0)),
        ],
        // Pins (each shape), Mesh (both styles), specular, a seen-from-below mesh.
        vec![("mode", e(pf::MODE_PINS)), ("columns", n(24.0)), ("rows", n(14.0)), ("height", n(60.0)), ("light", n(80.0)), ("camera/orbit", n(25.0))],
        vec![
            ("mode", e(pf::MODE_PINS)),
            ("pinShape", e(pf::PIN_CYLINDER)),
            ("columns", n(20.0)),
            ("rows", n(12.0)),
            ("height", n(40.0)),
            ("specular", n(50.0)),
            ("colour", e(pf::COLOUR_GRADIENT)),
            ("background", e(pf::BG_BLACK)),
        ],
        vec![
            ("mode", e(pf::MODE_PINS)),
            ("pinShape", e(pf::PIN_SPHERE)),
            ("pinSize", n(90.0)),
            ("columns", n(20.0)),
            ("rows", n(12.0)),
            ("specular", n(70.0)),
            ("shininess", n(16.0)),
            ("glow", n(60.0)),
        ],
        vec![("mode", e(pf::MODE_MESH)), ("meshStyle", e(pf::MESH_WIRE)), ("columns", n(30.0)), ("rows", n(18.0)), ("specular", n(40.0))],
        vec![
            ("mode", e(pf::MODE_MESH)),
            ("columns", n(40.0)),
            ("rows", n(24.0)),
            ("smoothing", n(4.0)),
            ("specular", n(30.0)),
            ("background", e(pf::BG_SOURCE)),
        ],
        vec![("mode", e(pf::MODE_MESH)), ("columns", n(24.0)), ("rows", n(16.0)), ("camera/tilt", n(-30.0)), ("depthFade", n(80.0))],
    ]
}

#[test]
fn pinfield_cpu_matches_gpu_at_320x180() {
    let img = smooth_pattern(320, 180);
    on_each_device(|g| {
        for vals in looks() {
            for scale in [1.0, 0.5] {
                let input = if scale == 1.0 { img.clone() } else { smooth_pattern(160, 90) };
                for t in [0.0, 0.62] {
                    let cpu = run_cpu(ID, &vals, &input, scale, t, false);
                    let out = run_gpu(g, ID, &vals, &input, scale, t, false).expect("the GPU runs Pin Field");
                    assert_close(&cpu, &out, 1e-3, &format!("{vals:?} scale {scale} t {t} on {}", g.ctx.name));
                }
            }
        }
    });
}

/// Degenerate geometry: a flat field seen edge on (Tilt 0) projects the
/// middle column's vertical edges to zero-length lines and its points onto one spot (coincident
/// discs); a camera inside the field drops what is behind it. Both paths agree and stay finite.
#[test]
fn pinfield_degenerate_geometry_matches_on_cpu_and_gpu() {
    let img = smooth_pattern(160, 90);
    let flat = [("height", n(0.0)), ("camera/tilt", n(0.0)), ("columns", n(5.0)), ("rows", n(4.0)), ("depthFade", n(0.0)), ("colour", e(pf::COLOUR_SOLID))];
    let looks: Vec<Vec<(&str, Value)>> = vec![
        [&flat[..], &[("lines", e(pf::LINES_V)), ("lineWidth", n(6.0))]].concat(),
        [&flat[..], &[("mode", e(pf::MODE_POINTS)), ("pointSize", n(8.0)), ("depthFade", n(60.0))]].concat(),
        vec![("lines", e(pf::LINES_BOTH)), ("camera/distance", n(1.0)), ("camera/tilt", n(5.0))],
    ];
    on_each_device(|g| {
        for vals in &looks {
            let cpu = run_cpu(ID, vals, &img, 1.0, 0.2, false);
            assert!(cpu.img.data.iter().flatten().all(|c| c.is_finite()), "{vals:?}");
            let out = run_gpu(g, ID, vals, &img, 1.0, 0.2, false).expect("the GPU runs Pin Field");
            assert_close(&cpu, &out, 1e-3, &format!("{vals:?} on {}", g.ctx.name));
        }
        // The zero-length lines are discs: the middle column's spot (the target) is covered.
        let cpu = run_cpu(ID, &looks[0], &img, 1.0, 0.2, false);
        assert!(cpu.img.data[45 * 160 + 80][3] > 0.9, "a zero-length line draws its disc: {:?}", cpu.img.data[45 * 160 + 80]);
    });
}

/// Values on a 1/256 lattice and cells of 2 × 2 pixels: every sum is exact in any order, so the
/// readback, and the plan built from it, are bit-identical to the CPU's.
#[test]
fn the_grid_readback_and_the_plan_are_bit_identical() {
    let (w, h) = (96u32, 54u32);
    let mut img = Image::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let q = |k: u32| ((x * 7 + y * 13 + k * 31) % 256) as f32 / 256.0;
            img.set(x, y, [q(0), q(1), q(2), 1.0]);
        }
    }
    on_each_device(|g| {
        for vals in
            [vec![("columns", n(48.0)), ("rows", n(27.0))], vec![("columns", n(48.0)), ("rows", n(27.0)), ("mode", e(pf::MODE_POINTS)), ("light", n(80.0))]]
        {
            let size = [f64::from(w), f64::from(h)];
            let spec = effectcraft_effects::find(ID).expect("registered");
            let mut params = Params { values: spec.params.iter().map(|ps| (ps.id.to_string(), effectcraft_effects::default_value(ps, size))).collect() };
            for (k, v) in &vals {
                params.values.insert(k.to_string(), v.clone());
            }
            let ctx = EffectCtx { params: &params, time: 0.3, layer_size: size, seed: 11, adjustment: false, env: Default::default() };
            let s = Settings::new(&ctx);
            let src = g.ctx.upload_image(&img).expect("upload");
            let mut enc = Enc::new(&g.ctx);
            let sums = crate::fx_sig::pinfield::grid_sums(&mut enc, &src, s.cols, s.rows).expect("readback");
            assert!(!enc.take_missing(), "pf_grid runs on {}", g.ctx.name);
            let cpu = pf::grid_sums(&img, s.cols, s.rows);
            assert!(sums.iter().flatten().zip(cpu.iter().flatten()).all(|(a, b)| a.to_bits() == b.to_bits()), "sums on {}", g.ctx.name);
            let geo = Geo { w, h, offset: [0.0, 0.0], scale: 1.0 };
            let plan = |sums: &[[f32; 4]]| {
                let inp = Inputs { own: Some(pf::grid_from_sums(sums, s.cols, s.rows, w, h)), ..Default::default() };
                format!("{:?}", pf::plan(&s, &inp, &ctx, geo).sprites)
            };
            assert_eq!(plan(&sums), plan(&cpu), "the plan from the readback on {}", g.ctx.name);
            assert_eq!(plan(&cpu), format!("{:?}", pf::cpu_plan(&ctx, &Buf { img: img.clone(), offset: [0.0, 0.0], scale: 1.0, draw_scale: 1.0 }).sprites));
        }
    });
}

#[test]
fn pinfield_kit() {
    for vals in looks() {
        determinism(ID, &vals);
        bit_depths(ID, &vals);
        tiny_and_empty(ID, &vals);
    }
    // Half preview (35 dB: anti-aliased edges re-rasterised at half size measure 37): cells of 4 × 4
    // Full pixels (2 × 2 at Half: the same means) and items of
    // their layer-pixel width.
    let grid = [("columns", n(32.0)), ("rows", n(20.0))];
    half_preview_min(ID, &[grid[0].clone(), grid[1].clone(), ("lineWidth", n(4.0))], 35.0);
    half_preview_min(ID, &[grid[0].clone(), grid[1].clone(), ("mode", e(pf::MODE_POINTS)), ("pointSize", n(6.0))], 35.0);
}

#[test]
fn pinfield_backends() {
    for vals in looks() {
        backends(ID, &vals);
    }
}

/// `cargo test -p effectcraft-gpu --profile gate pinfield_bench -- --ignored --nocapture`: 4K with
/// 500 × 300 lines (the target is ≤ 6 ms on the GPU with analytic AA), and the CPU plan at
/// 512 × 512 (B22: lower the cap if it passes 3 ms).
#[test]
#[ignore = "benchmark: run by hand"]
fn pinfield_bench_4k() {
    let vals = [("columns", n(500.0)), ("rows", n(300.0)), ("lineWidth", n(1.5))];
    crate::tests_fx_sig::sig_bench(ID, &vals, (3840, 2160));
    let both = [("columns", n(500.0)), ("rows", n(300.0)), ("lines", e(pf::LINES_BOTH))];
    crate::tests_fx_sig::sig_bench(ID, &both, (3840, 2160));
    // The CPU plan alone at the cap.
    let size = [3840.0, 2160.0];
    let spec = effectcraft_effects::find(ID).expect("registered");
    let mut params = Params { values: spec.params.iter().map(|ps| (ps.id.to_string(), effectcraft_effects::default_value(ps, size))).collect() };
    for (k, v) in [("columns", n(512.0)), ("rows", n(512.0)), ("light", n(50.0))] {
        params.values.insert(k.to_string(), v);
    }
    let ctx = EffectCtx { params: &params, time: 0.3, layer_size: size, seed: 11, adjustment: false, env: Default::default() };
    let s = Settings::new(&ctx);
    let grid = pf::grid(&smooth_pattern(512, 512), 512, 512);
    let inp = Inputs { own: Some(grid), ..Default::default() };
    let geo = Geo { w: 3840, h: 2160, offset: [0.0, 0.0], scale: 1.0 };
    let mut times = vec![];
    for _ in 0..12 {
        let t0 = std::time::Instant::now();
        let plan = pf::plan(&s, &inp, &ctx, geo);
        times.push(t0.elapsed().as_secs_f64() * 1e3);
        assert!(!plan.sprites.sprites.is_empty());
    }
    times.sort_by(f64::total_cmp);
    eprintln!("pinfield CPU plan 512 × 512 lines: {:.2} ms (median of 12)", times[6]);
    // Pins at their cap (256 × 256, boxes) and a solid Mesh at 512 × 512: the CPU
    // plans and the whole effect at 4K.
    for (label, vals) in [
        ("pins 256 × 256 boxes", vec![("mode", e(pf::MODE_PINS)), ("columns", n(256.0)), ("rows", n(256.0))]),
        ("pins 256 × 256 cylinders", vec![("mode", e(pf::MODE_PINS)), ("pinShape", e(pf::PIN_CYLINDER)), ("columns", n(256.0)), ("rows", n(256.0))]),
        ("mesh 512 × 512 solid", vec![("mode", e(pf::MODE_MESH)), ("columns", n(512.0)), ("rows", n(512.0))]),
    ] {
        let mut params = params.clone();
        for (k, v) in &vals {
            params.values.insert(k.to_string(), v.clone());
        }
        let ctx = EffectCtx { params: &params, time: 0.3, layer_size: size, seed: 11, adjustment: false, env: Default::default() };
        let s = Settings::new(&ctx);
        let inp = Inputs { own: Some(pf::grid(&smooth_pattern(512, 512), s.cols, s.rows)), ..Default::default() };
        let mut times = vec![];
        for _ in 0..12 {
            let t0 = std::time::Instant::now();
            let plan = pf::plan(&s, &inp, &ctx, geo);
            times.push(t0.elapsed().as_secs_f64() * 1e3);
            assert!(plan.solids.as_ref().is_some_and(|so| !so.items.is_empty()));
        }
        times.sort_by(f64::total_cmp);
        eprintln!("pinfield CPU plan {label}: {:.2} ms (median of 12)", times[6]);
        crate::tests_fx_sig::sig_bench(ID, &vals, (3840, 2160));
    }
}

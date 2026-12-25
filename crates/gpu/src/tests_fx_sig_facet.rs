//! Facet Trace on the GPU against its CPU oracle: the plan input read back
//! bit-identically, exact fills, the Jump Flood map, a whole 4K frame in one cell, strokes, the
//! signature kit and the bench. Run with `WGPU_BACKEND=dx12` too (FXC compiles the `ft_` kernels).
#![allow(clippy::expect_used, clippy::panic)] // Test setup and assertions.

use effectcraft_effects::facet::{self as ft, ID, cells, plan};
use effectcraft_effects::{EffectCtx, Params};
use effectcraft_keyframe::Value;
use effectcraft_raster::Image;

use crate::context::Enc;
use crate::tests::{gpu, n};
use crate::tests_fx_sig::{
    assert_close, backends, bit_depths, determinism, half_preview_min, on_each_device, premultiplied_edge, run_cpu, run_gpu, smooth_pattern, tiny_and_empty,
};

fn e(i: u32) -> Value {
    Value::Enum(i)
}

/// Looks reaching every branch of the kernels: both styles, each fill, shading, strokes in both
/// colour modes, points, jitter, fill opacity and mix.
pub(crate) fn looks() -> Vec<Vec<(&'static str, Value)>> {
    vec![
        vec![],
        vec![("style", e(1)), ("detail", n(4000.0))],
        vec![("fill", e(ft::FILL_GRADIENT)), ("shading", n(70.0)), ("stroke/width", n(1.5)), ("stroke/colourMode", e(0))],
        vec![("style", e(1)), ("fill", e(ft::FILL_PALETTE)), ("stroke/width", n(2.0)), ("stroke/points", n(3.0)), ("shading", n(40.0))],
        vec![("fill", e(ft::FILL_CENTROID)), ("motion/jitter", n(4.0)), ("motion/evolution", n(3.0)), ("mix", n(60.0))],
        vec![("fillOpacity", n(0.0)), ("stroke/width", n(1.0)), ("stroke/points", n(2.0)), ("edgeFocus", n(100.0))],
        // Contours (both modes), Build (both build-ins), Extrude and Shatter-out.
        vec![("style", e(ft::STYLE_CONTOURS))],
        vec![("style", e(ft::STYLE_CONTOURS)), ("contours/mode", e(1)), ("contours/levels", n(3.0)), ("fill", e(ft::FILL_PALETTE)), ("mix", n(80.0))],
        vec![("build/order", e(1)), ("build/progress", n(55.0)), ("build/in", e(1))],
        vec![("build/order", e(3)), ("build/progress", n(40.0)), ("stroke/width", n(1.0)), ("stroke/colourMode", e(0))],
        vec![("style", e(1)), ("extrude/amount", n(60.0)), ("shading", n(40.0))],
        vec![("shatter/progress", n(30.0)), ("shatter/force", n(80.0)), ("fill", e(ft::FILL_GRADIENT)), ("stroke/points", n(2.0))],
    ]
}

fn ctx_params(vals: &[(&str, Value)]) -> Params {
    let spec = effectcraft_effects::find(ID).expect("registered");
    let mut p = Params { values: spec.params.iter().map(|ps| (ps.id.to_string(), ps.default.clone())).collect() };
    for (k, v) in vals {
        p.values.insert(k.to_string(), v.clone());
    }
    p
}

/// A test image with HDR values, negative values, transparency and sharp edges.
fn plate(w: u32, h: u32) -> Image {
    let mut img = smooth_pattern(w, h);
    for y in 0..h {
        for x in 0..w {
            if (x / 7 + y / 5) % 4 == 0 {
                let a = if x % 3 == 0 { 0.4 } else { 1.0 };
                img.set(x, y, [3.0 * a, -0.2 * a, (x % 11) as f32 / 11.0 * a, a]);
            }
        }
    }
    img
}

#[test]
fn facet_plan_input_read_back_is_bit_identical() {
    on_each_device(|g| {
        for (w, h, gsz) in [(70, 44, 4), (128, 80, 2), (33, 9, 4), (1, 1, 4), (257, 130, 1)] {
            let img = plate(w, h);
            let src = g.ctx.upload_image(&img).expect("upload");
            let mut enc = Enc::new(&g.ctx);
            let got = crate::fx_sig::facet::luma(&mut enc, &src, gsz).expect("read back");
            assert_eq!(got, plan::luma_of(&img, gsz), "{w}×{h} cells of {gsz} on {}", g.ctx.name);
        }
    });
}

/// The CPU render and the GPU one of `vals` on `img` at scale 1.
fn both(g: &crate::Gpu, vals: &[(&str, Value)], img: &Image) -> (effectcraft_effects::Buf, effectcraft_effects::Buf) {
    let cpu = run_cpu(ID, vals, img, 1.0, 0.25, false);
    let out = run_gpu(g, ID, vals, img, 1.0, 0.25, false).expect("the GPU runs Facet Trace");
    (cpu, out)
}

fn assert_bits(a: &Image, b: &Image, what: &str) {
    let worst = a.data.iter().zip(&b.data).enumerate().find(|(_, (p, q))| p.iter().zip(*q).any(|(x, y)| x.to_bits() != y.to_bits()));
    assert!(worst.is_none(), "{what}: first difference {worst:?}");
}

#[test]
fn facet_cpu_and_gpu_fills_are_exactly_equal() {
    on_each_device(|g| {
        let img = plate(97, 61);
        for vals in [vec![], vec![("style", e(1))], vec![("detail", n(20_000.0)), ("edgeFocus", n(0.0))], vec![("style", e(1)), ("fill", e(ft::FILL_CENTROID))]]
        {
            let (cpu, out) = both(g, &vals, &img);
            assert_bits(&cpu.img, &out.img, &format!("{vals:?} on {}", g.ctx.name));
        }
    });
}

/// Contours: the band ids and their means are exactly the CPU's (the fills are
/// flat, so the pictures are bit-identical); the moved cells of Build / Extrude / Shatter-out
/// match within the kit's tolerance (the inverse map's float order may differ by an FMA).
#[test]
fn facet_contours_and_moved_cells_match_the_cpu() {
    on_each_device(|g| {
        let img = plate(97, 61);
        for vals in [
            vec![("style", e(ft::STYLE_CONTOURS))],
            vec![("style", e(ft::STYLE_CONTOURS)), ("contours/levels", n(16.0)), ("contours/smoothness", n(0.0))],
            vec![("style", e(ft::STYLE_CONTOURS)), ("contours/mode", e(1)), ("contours/levels", n(4.0)), ("fill", e(ft::FILL_CENTROID))],
        ] {
            let (cpu, out) = both(g, &vals, &img);
            assert_bits(&cpu.img, &out.img, &format!("{vals:?} on {}", g.ctx.name));
        }
        for vals in [
            vec![("build/order", e(2)), ("build/progress", n(50.0)), ("build/softness", n(0.0))],
            vec![("style", e(1)), ("build/order", e(4)), ("build/progress", n(60.0)), ("build/in", e(1))],
            vec![("extrude/amount", n(100.0)), ("extrude/sideLight", n(30.0)), ("stroke/width", n(1.0))],
            vec![("style", e(1)), ("shatter/progress", n(25.0)), ("shatter/force", n(60.0)), ("shatter/gravity", n(100.0)), ("stroke/points", n(2.0))],
        ] {
            let (cpu, out) = both(g, &vals, &img);
            assert_close(&cpu, &out, 1e-3, &format!("{vals:?} on {}", g.ctx.name));
        }
    });
}

#[test]
fn facet_four_seeds_give_the_same_voronoi_regions_on_the_gpu() {
    let Some(g) = gpu() else { return };
    let mut img = Image::new(40, 30);
    for (i, p) in img.data.iter_mut().enumerate() {
        *p = [(i % 40) as f32 / 40.0, (i / 40) as f32 / 30.0, 0.5, 1.0];
    }
    let seeds = vec![[10, 8], [30, 8], [10, 22], [30, 22]];
    let tris = ft::delaunay::triangulate(&seeds);
    let (adj_off, adj) = ft::delaunay::neighbours(4, &tris);
    let pl = plan::Plan {
        w: 40,
        h: 30,
        style: ft::STYLE_CRYSTALS,
        points: seeds,
        tris,
        adj_off,
        adj,
        cells: vec![plan::Cell { shade: 1.0, fa: 1.0, fb: 1.0, ..Default::default() }; 4],
        ..Default::default()
    };
    let pr = ctx_params(&[]);
    let ctx = EffectCtx { params: &pr, time: 0.0, layer_size: [40.0, 30.0], seed: 1, adjustment: false, env: Default::default() };
    let s = ft::Settings::of(&ctx, 40, 30, 1.0);
    let cpu = cells::render(&pl, &s, &img);
    // The four quadrants' means.
    for (x, y) in [(5, 5), (35, 5), (5, 25), (35, 25)] {
        let q = |v: u32, half: u32| v >= half;
        let members: Vec<_> = (0..1200).filter(|i| q(i % 40, 20) == q(x, 20) && q(i / 40, 15) == q(y, 15)).map(|i| img.data[i as usize]).collect();
        let mean = members.iter().map(|p| p[0]).sum::<f32>() / members.len() as f32;
        assert!((cpu.get(i64::from(x), i64::from(y))[0] - mean).abs() < 1e-3);
    }
    let src = g.ctx.upload_image(&img).expect("upload");
    let pipes = crate::fx_sig::facet::pipes(&g.ctx).expect("module");
    let mut enc = Enc::new(&g.ctx);
    let out = crate::fx_sig::facet::run(&mut enc, pipes, &pl, &s, &src, None).expect("runs");
    let got = enc.download(&out).expect("download");
    assert_bits(&cpu, &got, "four seeds");
}

#[test]
fn facet_a_whole_4k_frame_in_one_cell_on_the_gpu() {
    let Some(g) = gpu() else { return };
    let (w, h) = (3840, 2160);
    let mut img = Image::new(w, h);
    for (i, p) in img.data.iter_mut().enumerate() {
        *p = [if i % 2 == 0 { 1.0 } else { 0.5 }, 0.25, if i % 3 == 0 { 65504.0 } else { 0.0 }, 1.0];
    }
    let pl = plan::Plan {
        w,
        h,
        style: ft::STYLE_CRYSTALS,
        points: vec![[1920, 1080]],
        adj_off: vec![0, 0],
        cells: vec![plan::Cell { shade: 1.0, fa: 1.0, fb: 1.0, ..Default::default() }],
        ..Default::default()
    };
    let pr = ctx_params(&[]);
    let ctx = EffectCtx { params: &pr, time: 0.0, layer_size: [f64::from(w), f64::from(h)], seed: 1, adjustment: false, env: Default::default() };
    let s = ft::Settings::of(&ctx, w, h, 1.0);
    let Some(src) = g.ctx.upload_image(&img) else {
        eprintln!("facet 4K: SKIPPED (doesn't fit the device)");
        return;
    };
    let pipes = crate::fx_sig::facet::pipes(&g.ctx).expect("module");
    let mut enc = Enc::new(&g.ctx);
    let out = crate::fx_sig::facet::run(&mut enc, pipes, &pl, &s, &src, None).expect("runs");
    let got = enc.download(&out).expect("download");
    let p = got.get(100, 100);
    assert_eq!([p[0], p[1], p[3]], [0.75, 0.25, 1.0]);
    assert!((p[2] - 65504.0 / 3.0).abs() < 0.01, "{p:?}");
    // One colour everywhere (Mix's `src + (c − src) · 1` rounds where the source is 65504).
    let off: Vec<_> = got
        .data
        .iter()
        .enumerate()
        .filter(|(_, q)| q.iter().zip(&p).any(|(a, b)| (a - b).abs() > 0.01))
        .take(5)
        .map(|(i, q)| (i % 3840, i / 3840, *q))
        .collect();
    assert!(off.is_empty(), "one colour everywhere: {off:?}");
}

#[test]
fn facet_strokes_and_points_match_within_a_level() {
    on_each_device(|g| {
        let img = plate(80, 50);
        for vals in [
            vec![("stroke/width", n(1.0))],
            vec![("style", e(1)), ("stroke/width", n(1.0)), ("stroke/points", n(2.5))],
            vec![("fill", e(ft::FILL_GRADIENT)), ("stroke/width", n(2.0)), ("stroke/colourMode", e(0))],
        ] {
            let (cpu, out) = both(g, &vals, &img);
            assert_close(&cpu, &out, 1.0 / 255.0, &format!("{vals:?} on {}", g.ctx.name));
        }
    });
}

#[test]
fn facet_kit() {
    for vals in looks() {
        determinism(ID, &vals);
        // Points move with the resolution (a plan cell is 4 px at Full, 2 at Half), so a Half
        // picture is a close relative of the Full one, not its downsample.
        half_preview_min(ID, &vals, 14.0);
        bit_depths(ID, &vals);
        tiny_and_empty(ID, &vals);
    }
    premultiplied_edge(ID, &[]);
    premultiplied_edge(ID, &[("style", e(1)), ("stroke/width", n(1.0)), ("stroke/colourMode", e(0))]);
}

#[test]
fn facet_backends() {
    for vals in looks() {
        backends(ID, &vals);
    }
}

/// `cargo test -p effectcraft-gpu --profile gate facet_bench -- --ignored --nocapture`: targets
/// ≤ 8 ms at 4K with about 20 000 triangles, ≤ 4 ms for Crystals (the numbers are recorded in
/// the package's Written section).
#[test]
#[ignore = "benchmark: run by hand"]
fn facet_bench_4k() {
    // 20 000 triangles ≈ 10 000 points on 8.3 MP: 1200 points per megapixel.
    // The plan alone (a new source every frame rebuilds it; the bench's still frame hits the
    // cache after the first frame).
    let img = smooth_pattern(3840, 2160);
    let l = plan::luma_of(&img, 4);
    for style in [0, 1] {
        let pr = ctx_params(&[("detail", n(1200.0)), ("style", e(style))]);
        let ctx = EffectCtx { params: &pr, time: 0.0, layer_size: [3840.0, 2160.0], seed: 1, adjustment: false, env: Default::default() };
        let s = ft::Settings::of(&ctx, 3840, 2160, 1.0);
        let mut times = vec![];
        let mut cells = 0;
        for _ in 0..7 {
            let t0 = std::time::Instant::now();
            cells = plan::build(&l, 3840, 2160, &s.plan).cells.len();
            times.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        times.sort_by(f64::total_cmp);
        eprintln!("facet plan 4K style {style}: {cells} cells, {:.2} ms (median of 7)", times[3]);
    }
    crate::tests_fx_sig::sig_bench(ID, &[("detail", n(1200.0))], (3840, 2160));
    crate::tests_fx_sig::sig_bench(ID, &[("detail", n(1200.0)), ("style", e(1))], (3840, 2160));
    crate::tests_fx_sig::sig_bench(ID, &[("detail", n(1200.0)), ("stroke/width", n(1.5)), ("fill", e(ft::FILL_GRADIENT))], (3840, 2160));
    // Contours (Luma, 5 levels; Colour, 3 levels) and a shatter in flight.
    crate::tests_fx_sig::sig_bench(ID, &[("style", e(ft::STYLE_CONTOURS))], (3840, 2160));
    crate::tests_fx_sig::sig_bench(ID, &[("style", e(ft::STYLE_CONTOURS)), ("contours/mode", e(1)), ("contours/levels", n(3.0))], (3840, 2160));
    crate::tests_fx_sig::sig_bench(ID, &[("detail", n(1200.0)), ("shatter/progress", n(30.0)), ("extrude/amount", n(30.0))], (3840, 2160));
}

/// Facet Trace's source may be another `Enc`'s pooled image (the frame's
/// input, or a held frame): its run names it (`Exec::new` → `Enc::uses`), so the owner doesn't hand
/// the texture to its next intermediate while Facet's passes still read it (the race).
#[test]
fn facet_marks_another_encoders_source_escaped() {
    let Some(g) = gpu() else { return };
    let (w, h) = (40, 30);
    let mut a = Enc::new(&g.ctx);
    let src = a.scratch(w, h);
    assert!(!src.is_escaped(), "a fresh pooled image is its owner's");
    let pl = plan::Plan {
        w,
        h,
        style: ft::STYLE_CRYSTALS,
        points: vec![[20, 15]],
        adj_off: vec![0, 0],
        cells: vec![plan::Cell { shade: 1.0, fa: 1.0, fb: 1.0, ..Default::default() }],
        ..Default::default()
    };
    let pr = ctx_params(&[]);
    let ctx = EffectCtx { params: &pr, time: 0.0, layer_size: [f64::from(w), f64::from(h)], seed: 1, adjustment: false, env: Default::default() };
    let s = ft::Settings::of(&ctx, w, h, 1.0);
    let pipes = crate::fx_sig::facet::pipes(&g.ctx).expect("module");
    let mut b = Enc::new(&g.ctx);
    crate::fx_sig::facet::run(&mut b, pipes, &pl, &s, &src, None).expect("runs");
    assert!(src.is_escaped(), "Facet Trace in another encoder read the source without naming it");
}

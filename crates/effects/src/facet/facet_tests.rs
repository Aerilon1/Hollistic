//! Facet Trace's spec and plan: popups, point counts, edge focus, the Hold cache.
#![allow(clippy::expect_used, clippy::panic)] // Test assertions.

use effectcraft_keyframe::Value;
use effectcraft_raster::Image;

use super::*;
use crate::{Buf, EffectCtx, EffectEnv, EffectHost, LayerPixels, Params};

#[test]
fn facet_popups_are_append_only() {
    // Saved projects store indices: new entries go at the end only.
    assert_eq!(&STYLES[..2], ["Triangles", "Crystals"]);
    assert_eq!(FILLS, ["Average", "Centroid", "Gradient", "Palette"]);
    assert_eq!(STROKE_COLOURS, ["Source", "Solid"]);
    let spec = crate::find(ID).expect("registered");
    let opts = |id: &str| match &spec.params.iter().find(|p| p.id == id).expect(id).ui {
        ParamUi::Popup { options } => options.clone(),
        other => panic!("{id}: {other:?}"),
    };
    assert_eq!(opts("style"), STYLES.to_vec());
    assert_eq!(opts("fill"), FILLS.to_vec());
    assert_eq!(opts("stroke/colourMode"), STROKE_COLOURS.to_vec());
    // Contours appended; the earlier popups.
    assert_eq!(STYLES, ["Triangles", "Crystals", "Contours"]);
    assert_eq!(contours::MODES, ["Luma", "Colour"]);
    assert_eq!(animate::BUILDS, ["Off", "Random", "Left to Right", "From Centre", "By Brightness"]);
    assert_eq!(animate::BUILD_INS, ["Scale", "Fade"]);
    assert_eq!(opts("contours/mode"), contours::MODES.to_vec());
    assert_eq!(opts("build/order"), animate::BUILDS.to_vec());
    assert_eq!(opts("build/in"), animate::BUILD_INS.to_vec());
    assert!(crate::GPU_EFFECTS.contains(&ID) && crate::READS_OTHER_TIMES.contains(&ID) && crate::is_time_dependent(ID));
}

fn params(vals: &[(&str, Value)]) -> Params {
    let spec = crate::find(ID).expect("registered");
    let mut p = Params { values: spec.params.iter().map(|ps| (ps.id.to_string(), ps.default.clone())).collect() };
    for (k, v) in vals {
        p.values.insert(k.to_string(), v.clone());
    }
    p
}

fn smooth(w: u32, h: u32) -> Image {
    let mut img = Image::new(w, h);
    for y in 0..h {
        for x in 0..w {
            img.set(x, y, [x as f32 / w as f32, y as f32 / h as f32, 0.5, 1.0]);
        }
    }
    img
}

fn plan_for(img: &Image, vals: &[(&str, Value)]) -> plan::Plan {
    let pr = params(vals);
    let ctx =
        EffectCtx { params: &pr, time: 0.0, layer_size: [f64::from(img.width), f64::from(img.height)], seed: 5, adjustment: false, env: Default::default() };
    let s = Settings::of(&ctx, img.width, img.height, 1.0);
    plan::build(&plan::luma_of(img, 4), img.width, img.height, &s.plan)
}

#[test]
fn facet_point_count_follows_detail() {
    let img = smooth(640, 360);
    let mp = 640.0 * 360.0 / 1e6;
    for detail in [300.0, 1500.0, 6000.0] {
        let plan = plan_for(&img, &[("detail", Value::Scalar(detail)), ("edgeFocus", Value::Scalar(0.0))]);
        let want = detail * mp;
        let got = plan.points.len() as f64;
        assert!((got - want).abs() <= (0.05 * want).max(8.0), "detail {detail}: {got} points, want {want:.0} ± 5 % (8 when few)");
    }
}

#[test]
fn facet_edge_focus_puts_the_points_on_edges() {
    // Two vertical steps (at x = 160 and 320) on a flat ground.
    let (w, h) = (512, 288);
    let mut img = Image::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let v = if (160..320).contains(&x) { 0.9 } else { 0.1 };
            img.set(x, y, [v, v, v, 1.0]);
        }
    }
    let plan = plan_for(&img, &[("detail", Value::Scalar(3000.0)), ("edgeFocus", Value::Scalar(100.0))]);
    let near = plan.points.iter().filter(|p| (p[0] - 160).abs() <= 4 || (p[0] - 320).abs() <= 4).count();
    let share = near as f64 / plan.points.len() as f64;
    assert!(share >= 0.7, "{near} of {} points ({:.0} %) within 4 px of the edges", plan.points.len(), share * 100.0);
}

#[test]
fn facet_luma_is_integer_and_rounds_like_the_kernel() {
    let mut img = Image::new(5, 3);
    img.set(0, 0, [1.0, 1.0, 1.0, 1.0]);
    img.set(1, 0, [2.0, -1.0, 0.5, 1.0]);
    let l = plan::luma_of(&img, 4);
    assert_eq!((l.w, l.h), (2, 1));
    // Block 0: 12 pixels, two non-zero: r = 255 + 255 = 510 → 43, g = 255 → 21, b = 255 + 128.
    assert_eq!(l.data[0], [43, 21, 32, 27]);
    assert_eq!(l.data[1], [0, 0, 0, 0]);
}

/// A host whose `self_at` gives the frame of the requested time (a brightness ramp).
struct Frames(Image);

impl EffectHost for Frames {
    fn layer(&self, _: u64, _: bool) -> Option<LayerPixels> {
        None
    }
    fn audio(&self, _: u64, _: f64, _: usize, _: u32) -> Option<Vec<f32>> {
        None
    }
    fn self_at(&self, t: f64, _: usize) -> Option<Buf> {
        Some(Buf { img: frame(&self.0, t), offset: [0.0; 2], scale: 1.0, draw_scale: 1.0 })
    }
}

fn frame(img: &Image, t: f64) -> Image {
    let k = 0.5 + t as f32;
    Image { data: img.data.iter().map(|p| [p[0] * k, p[1], p[2], p[3]]).collect(), ..img.clone() }
}

#[test]
fn facet_hold_two_renders_the_pair_from_one_plan() {
    let base = smooth(96, 64);
    let host = Frames(base.clone());
    let pr = params(&[("motion/hold", Value::Scalar(2.0)), ("motion/jitter", Value::Scalar(3.0)), ("motion/evolution", Value::Scalar(4.0))]);
    let spec = crate::find(ID).expect("registered");
    let run = |f: u32| {
        let t = f64::from(f) / 24.0;
        let env = EffectEnv { frame_rate: 24.0, host: Some(&host), ..Default::default() };
        let ctx = EffectCtx { params: &pr, time: t, layer_size: [96.0, 64.0], seed: 9, adjustment: false, env };
        (spec.render)(&ctx, Buf { img: frame(&base, t), offset: [0.0; 2], scale: 1.0, draw_scale: 1.0 }).img
    };
    let before = plan::builds();
    let (a, b) = (run(6), run(7));
    assert_eq!(plan::builds() - before, 1, "frames 6 and 7 share their hold frame's plan");
    assert_eq!(a, b, "Hold 2: the pair shows one picture");
    let c = run(8);
    assert_eq!(plan::builds() - before, 2, "frame 8 starts the next hold");
    assert_ne!(a, c);
}

#[test]
fn facet_renders_alike_at_any_time_without_motion() {
    let img = smooth(40, 30);
    let pr = params(&[]);
    let spec = crate::find(ID).expect("registered");
    let run = |t: f64| {
        let ctx = EffectCtx { params: &pr, time: t, layer_size: [40.0, 30.0], seed: 9, adjustment: false, env: Default::default() };
        (spec.render)(&ctx, Buf { img: img.clone(), offset: [0.0; 2], scale: 1.0, draw_scale: 1.0 }).img
    };
    assert_eq!(run(0.0), run(2.5));
    assert_ne!(run(0.0), img, "the default look changes the picture");
}

#[test]
fn facet_tiny_and_empty_buffers() {
    let spec = crate::find(ID).expect("registered");
    let pr = params(&[("style", Value::Enum(1)), ("stroke/width", Value::Scalar(2.0)), ("stroke/points", Value::Scalar(3.0))]);
    for (w, h) in [(0, 0), (1, 1), (2, 1), (0, 4), (8, 8)] {
        let ctx = EffectCtx { params: &pr, time: 0.0, layer_size: [f64::from(w), f64::from(h)], seed: 1, adjustment: false, env: Default::default() };
        let out = (spec.render)(&ctx, Buf { img: smooth(w, h), offset: [0.0; 2], scale: 1.0, draw_scale: 1.0 });
        assert_eq!((out.img.width, out.img.height), (w, h));
        assert!(out.img.data.iter().all(|p| p.iter().all(|c| c.is_finite())));
    }
}

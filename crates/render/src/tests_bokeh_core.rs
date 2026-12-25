//! Bokeh Blur's copy of the 3D renderer's span gather
//! (`effectcraft_effects::bokeh_core`) equals the original (`three_d::bokeh`) on fixed inputs.
//! When this fails, upstream changed the original: port the change to the copy (and the `bk_`
//! kernels if the arithmetic moved), then re-run Bokeh Blur's tests.
#![allow(clippy::expect_used)] // Test assertions.

use effectcraft_effects::bokeh_core as copy;
use effectcraft_raster::Image;

use crate::three_d::bokeh as orig;

fn irises() -> Vec<(orig::Iris, copy::Iris)> {
    let mut v = Vec::new();
    for sides in [0u32, 3, 4, 5, 6, 7, 8, 9, 10] {
        for (rotation, roundness, aspect, fringe) in [(0.0, 0.0, 1.0, 0.0), (23.0, 0.6, 1.0, 0.0), (-40.0, -0.5, 1.8, 0.7), (90.0, 1.0, 0.4, 1.5)] {
            v.push((orig::Iris { sides, rotation, roundness, aspect, fringe }, copy::Iris { sides, rotation, roundness, aspect, fringe }));
        }
    }
    v
}

/// Premultiplied colours with a few hot pixels, some transparent.
fn image(w: u32, h: u32) -> Image {
    let mut img = Image::new(w, h);
    for (i, p) in img.data.iter_mut().enumerate() {
        let f = |k: usize| ((i * 7919 + k * 104_729) % 1000) as f32 / 1000.0;
        let a = if i % 11 == 0 { 0.0 } else { 0.3 + 0.7 * f(3) };
        let hot = if i % 37 == 0 { 25.0 } else { 1.0 };
        *p = [f(0) * a * hot, f(1) * a, f(2) * a, a];
    }
    img
}

#[test]
fn spans_and_kernels_equal_the_original() {
    for (o, c) in irises() {
        for r in [0.2, 0.5, 2.0, 7.3, 25.0] {
            if o.sides != 0 {
                assert_eq!(o.spans(r), c.spans(r), "spans of {o:?} at {r}");
            }
            assert_eq!(orig::kernel_spans(&o, r), copy::kernel_spans(&c, r), "kernel of {o:?} at {r}");
        }
    }
}

#[test]
fn gather_equals_the_original() {
    let img = image(61, 37);
    for (o, c) in irises().into_iter().filter(|(o, _)| o.sides != 0) {
        for r in [1.5, 6.0, 14.0] {
            let want = orig::bokeh_blur(&img, &o, r);
            let (kernels, norm) = copy::kernel_spans(&c, r).expect("a kernel");
            let got = copy::span_gather(&img, &kernels, norm);
            assert!(want.data == got.data, "{o:?} at {r}: the copy's gather differs");
        }
    }
}

#[test]
fn row_prefix_and_prefix_at_equal_the_original() {
    // Exercised through a one-row, one-span kernel: the gather is then prefix_at(x + x1 + ½) −
    // prefix_at(x + x0 + ½) of the row prefix (both sides public only through the gather).
    let img = image(300, 1);
    let iris = orig::Iris { sides: 4, rotation: 45.0, roundness: 1.0, aspect: 100.0, fringe: 0.0 };
    let want = orig::bokeh_blur(&img, &iris, 3.3);
    let ci = copy::Iris { sides: 4, rotation: 45.0, roundness: 1.0, aspect: 100.0, fringe: 0.0 };
    let (kernels, norm) = copy::kernel_spans(&ci, 3.3).expect("a kernel");
    assert!(want.data == copy::span_gather(&img, &kernels, norm).data);
    let pre = copy::row_prefix(&img);
    assert_eq!(pre[0].len(), 301);
    assert_eq!(copy::prefix_at(&pre[0], -1.0), [0.0; 4]);
    assert_eq!(copy::prefix_at(&pre[0], 1e9), pre[0][300]);
}

/// A static layer with Bokeh Blur renders once across two frames at Noise 0 (the
/// layer cache keeps it); with Noise the grain changes, so the second frame renders again.
#[test]
fn bokeh_without_noise_keeps_its_layer_cache() {
    use effectcraft_color::Label;
    use effectcraft_keyframe::Value;
    use effectcraft_project::build::{self, Ids};
    use effectcraft_project::{Comp, ItemKind, LayerSource, Project, Solid};
    use effectcraft_time::{FrameRate, Tick};

    let scene = |noise: f64| {
        let mut p = Project::default();
        p.settings.bit_depth = effectcraft_project::BitDepth::Bpc32;
        let comp = Comp::new(64, 48, FrameRate::FPS_30, Tick::from_seconds_f64(2.0));
        let cid = p.add_item("Comp", Label::Sandstone, None, ItemKind::Comp(comp.clone().into()));
        let sid = p.add_item("Solid", Label::Red, None, ItemKind::Solid(Solid { color: [0.9, 0.6, 0.2], width: 32, height: 24, pixel_aspect: 1.0 }));
        let mut l = build::layer(&mut p, &comp, "Solid", LayerSource::Solid { item: sid }, (32, 24), None);
        let spec = effectcraft_effects::find(effectcraft_effects::bokeh::ID).expect("Bokeh Blur");
        let mut next = p.next_id;
        let mut g = effectcraft_effects::instantiate(spec, &mut Ids(&mut next), spec.name, [32.0, 24.0]);
        p.next_id = next;
        g.prop_mut("radius").expect("radius").value = Value::Scalar(4.0);
        g.prop_mut("extras/noise").expect("noise").value = Value::Scalar(noise);
        l.props.sub_mut("effects").expect("effects").children.push(g.into());
        p.comp_mut(cid).expect("comp").layers.push(l);
        (p, cid)
    };
    let render = |p: &Project, cid, t: f64, cache: Option<&crate::LayerCache>| {
        let mut r = crate::Renderer::new(p, &crate::NoFootage, crate::RenderOpts::default());
        r.cache = cache;
        r.comp_frame(cid, Tick::from_seconds_f64(t))
    };
    for (noise, renders) in [(0.0, 1), (30.0, 2)] {
        let (p, cid) = scene(noise);
        let cache = crate::LayerCache::default();
        render(&p, cid, 0.1, Some(&cache));
        let first = cache.stats().misses;
        let b = render(&p, cid, 0.2, Some(&cache));
        let second = cache.stats().misses;
        assert_eq!(if second > first { 2 } else { 1 }, renders, "Noise {noise}: misses {first} then {second}");
        assert!(b.data == render(&p, cid, 0.2, None).data, "Noise {noise}: the cached frame equals a fresh render");
    }
}

//! Contours: one band per pixel, exact band means, bands in order.
#![allow(clippy::expect_used, clippy::panic)] // Test assertions.

use effectcraft_keyframe::Value;
use effectcraft_raster::Image;

use super::*;
use crate::facet::{ID, STYLE_CONTOURS, cells, plan};
use crate::{Buf, EffectCtx, Params};

fn params(vals: &[(&str, Value)]) -> Params {
    let spec = crate::find(ID).expect("registered");
    let mut p = Params { values: spec.params.iter().map(|ps| (ps.id.to_string(), ps.default.clone())).collect() };
    for (k, v) in vals {
        p.values.insert(k.to_string(), v.clone());
    }
    p
}

fn render(img: &Image, vals: &[(&str, Value)]) -> Image {
    let pr = params(vals);
    let spec = crate::find(ID).expect("registered");
    let ctx =
        EffectCtx { params: &pr, time: 0.0, layer_size: [f64::from(img.width), f64::from(img.height)], seed: 1, adjustment: false, env: Default::default() };
    (spec.render)(&ctx, Buf { img: img.clone(), offset: [0.0; 2], scale: 1.0, draw_scale: 1.0 }).img
}

fn contour_plan(img: &Image, levels: u32, colour: bool, smoothness: f64) -> plan::Plan {
    let pp = plan::PlanParams {
        style: STYLE_CONTOURS,
        levels,
        contour_colour: colour,
        smoothness,
        layer_area: f64::from(img.width * img.height),
        ..Default::default()
    };
    plan::build(&plan::luma_of(img, 4), img.width, img.height, &pp)
}

#[test]
fn facet_contours_give_every_pixel_exactly_one_region() {
    let mut img = Image::new(83, 47);
    for (i, p) in img.data.iter_mut().enumerate() {
        let v = ((i * 37) % 101) as f32 / 100.0;
        *p = [v, 1.0 - v, (i % 7) as f32 / 6.0, 1.0];
    }
    for colour in [false, true] {
        let plan = contour_plan(&img, 5, colour, 0.4);
        let ids = cells::cell_ids(&plan);
        assert_eq!(ids.len(), (83 * 47) as usize);
        assert!(ids.iter().all(|&id| (id as usize) < plan.cells.len()), "colour {colour}: an id outside the bands");
        let s = cells::sums(&img, &ids, plan.cells.len());
        assert_eq!(s.iter().map(|c| c[4]).sum::<i64>(), 83 * 47, "colour {colour}: each pixel counted once");
    }
}

#[test]
fn facet_contours_two_tones_give_two_regions_with_their_exact_means() {
    // Left: dark noise around 0.2, right: bright noise around 0.8, on a 4-px-aligned split: the
    // band boundary (the bilinear field's crossing of ½) falls between pixels 31 and 32.
    let (w, h) = (64u32, 32u32);
    let mut img = Image::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let n = ((x * 7 + y * 13) % 5) as f32 * 0.01;
            let v = if x < 32 { 0.2 + n } else { 0.8 - n };
            img.set(x, y, [v, v, v * 0.9, 1.0]);
        }
    }
    let out = render(&img, &[("style", Value::Enum(STYLE_CONTOURS)), ("contours/levels", Value::Scalar(2.0)), ("contours/smoothness", Value::Scalar(0.0))]);
    for (side, xs) in [(0, 0..32u32), (1, 32..64u32)] {
        let px: Vec<[f32; 4]> = (0..h).flat_map(|y| xs.clone().map(move |x| (x, y))).map(|(x, y)| img.get(i64::from(x), i64::from(y))).collect();
        for k in 0..4 {
            let total: i64 = px.iter().map(|p| cells::quantize(p[k])).sum();
            let want = cells::mean(total, px.len() as i64);
            for x in xs.clone() {
                for y in 0..h {
                    // Mix 100 % is `src + (c − src) · 1`: the band mean within float rounding.
                    let got = out.get(i64::from(x), i64::from(y))[k];
                    assert!((got - want).abs() <= 1e-6, "side {side} pixel ({x}, {y}) channel {k}: {got}, the band mean {want}");
                }
            }
        }
    }
}

#[test]
fn facet_contours_four_levels_on_a_gradient_are_four_bands_in_order() {
    let (w, h) = (256u32, 16u32);
    let mut img = Image::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let v = (x as f32 + 0.5) / w as f32;
            img.set(x, y, [v, v, v, 1.0]);
        }
    }
    let plan = contour_plan(&img, 4, false, 0.0);
    let ids = cells::cell_ids(&plan);
    for y in 0..h as usize {
        let row = &ids[y * w as usize..(y + 1) * w as usize];
        assert!(row.windows(2).all(|p| p[0] <= p[1]), "row {y}: bands out of order");
        let mut bands: Vec<u32> = row.to_vec();
        bands.dedup();
        assert_eq!(bands, [0, 1, 2, 3], "row {y}");
    }
    // The bands are about a quarter of the width each.
    for b in 0..4 {
        let n = ids[..w as usize].iter().filter(|&&i| i == b).count();
        assert!((48..=80).contains(&n), "band {b}: {n} px");
    }
}

#[test]
fn facet_contours_threshold_and_band_are_monotonic() {
    let l = plan::Luma { w: 2, h: 1, g: 4, data: vec![[0; 4], [255; 4]] };
    let f = field(&l, 6, false, 0.0);
    let mut last = 0;
    for x in 0..8 {
        let b = band(sample(&f, 0, x, 0), &f);
        assert!(b >= last && b < 6);
        last = b;
    }
    assert_eq!(band(sample(&f, 0, 0, 0), &f), 0);
    assert_eq!(band(sample(&f, 0, 7, 0), &f), 5);
}

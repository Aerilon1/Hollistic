//! Build, Extrude and Shatter-out: progress ends, the order, depth, the
//! ballistic paths and their purity.
#![allow(clippy::expect_used, clippy::panic)] // Test assertions.

use effectcraft_keyframe::Value;
use effectcraft_raster::Image;

use super::*;
use crate::facet::{ID, cells, plan};
use crate::{Buf, EffectCtx, Params};

fn params(vals: &[(&str, Value)]) -> Params {
    let spec = crate::find(ID).expect("registered");
    let mut p = Params { values: spec.params.iter().map(|ps| (ps.id.to_string(), ps.default.clone())).collect() };
    for (k, v) in vals {
        p.values.insert(k.to_string(), v.clone());
    }
    p
}

fn render(img: &Image, vals: &[(&str, Value)], t: f64) -> Image {
    let pr = params(vals);
    let spec = crate::find(ID).expect("registered");
    let ctx =
        EffectCtx { params: &pr, time: t, layer_size: [f64::from(img.width), f64::from(img.height)], seed: 3, adjustment: false, env: Default::default() };
    (spec.render)(&ctx, Buf { img: img.clone(), offset: [0.0; 2], scale: 1.0, draw_scale: 1.0 }).img
}

fn plate(w: u32, h: u32) -> Image {
    let mut img = Image::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let v = ((x * 5 + y * 3) % 23) as f32 / 23.0;
            img.set(x, y, [v, 0.5 * v + 0.2, (x as f32 / w as f32), 1.0]);
        }
    }
    img
}

fn n(v: f64) -> Value {
    Value::Scalar(v)
}

#[test]
fn facet_build_at_zero_draws_nothing_and_at_full_draws_the_style() {
    let img = plate(64, 40);
    for order in [BUILD_RANDOM, BUILD_LEFT_RIGHT, BUILD_CENTRE, BUILD_BRIGHTNESS] {
        let zero = render(&img, &[("build/order", Value::Enum(order)), ("build/progress", n(0.0))], 0.0);
        assert!(zero.data.iter().all(|p| *p == [0.0; 4]), "order {order}: progress 0 leaves the layer transparent");
        let half_mix = render(&img, &[("build/order", Value::Enum(order)), ("build/progress", n(0.0)), ("mix", n(0.0))], 0.0);
        assert_eq!(half_mix, img, "order {order}: Mix 0 shows the original");
        let full = render(&img, &[("build/order", Value::Enum(order)), ("build/progress", n(100.0))], 0.0);
        assert_eq!(full, render(&img, &[], 0.0), "order {order}: progress 100 is the plain style");
    }
}

#[test]
fn facet_build_left_to_right_at_half_shows_the_left_cells() {
    let (w, h) = (96u32, 48u32);
    let img = plate(w, h);
    let vals = [("build/order", Value::Enum(BUILD_LEFT_RIGHT)), ("build/progress", n(50.0)), ("build/softness", n(0.0))];
    let out = render(&img, &vals, 0.0);
    let full = render(&img, &[], 0.0);
    // The static plan's cells and their centroids.
    let pr = params(&vals);
    let ctx = EffectCtx { params: &pr, time: 0.0, layer_size: [f64::from(w), f64::from(h)], seed: 3, adjustment: false, env: Default::default() };
    let s = crate::facet::Settings::of(&ctx, w, h, 1.0);
    let l = plan::luma_of(&img, 4);
    let p = plan::build(&l, w, h, &s.plan);
    let ids = cells::cell_ids(&p);
    let polys = polygons(&p);
    for (i, &id) in ids.iter().enumerate() {
        let left = centroid(&polys[id as usize])[0] < 0.5 * f64::from(w);
        let (got, want) = (out.data[i], full.data[i]);
        if left {
            for k in 0..4 {
                assert!((got[k] - want[k]).abs() <= 1e-4, "pixel {i} of a left cell: {got:?} vs {want:?}");
            }
        } else {
            assert_eq!(got, [0.0; 4], "pixel {i} of a right cell is drawn");
        }
    }
}

/// Two triangles of one size side by side (a square split down its diagonal is not equal-shaped
/// in luma, so use two separate squares' worth of points): the bright one is drawn larger.
#[test]
fn facet_extrude_draws_a_brighter_cell_larger() {
    let (w, h) = (64u32, 32u32);
    let points = vec![[0, 0], [32, 0], [64, 0], [0, 32], [32, 32], [64, 32]];
    let tris = crate::facet::delaunay::triangulate(&points);
    let p = plan::Plan { w, h, style: 0, points, border: vec![0; tris.len()], cells: vec![plan::Cell::default(); tris.len()], tris, ..Default::default() };
    // Left half dark, right half bright.
    let l = plan::Luma { w: 16, h: 8, g: 4, data: (0..128).map(|i| if i % 16 < 8 { [20; 4] } else { [235; 4] }).collect() };
    let a = Anim { extrude: 1.0, layer_centre: [32.0, 16.0], side_light: 0.5, ..Default::default() };
    let area = |v: &[[i32; 2]; 3]| {
        let (a, b, c) = (v[0], v[1], v[2]);
        (i64::from(b[0] - a[0]) * i64::from(c[1] - a[1]) - i64::from(b[1] - a[1]) * i64::from(c[0] - a[0])).abs()
    };
    let pieces = pieces(&p, &l, &a);
    let polys = polygons(&p);
    let mut dark = 0;
    let mut bright = 0;
    for pc in pieces.iter().filter(|pc| !pc.side) {
        if centroid(&polys[pc.cell as usize])[0] < 32.0 {
            dark += area(&pc.v);
        } else {
            bright += area(&pc.v);
        }
    }
    assert!(bright > dark, "bright tops {bright}, dark tops {dark} (quarter pixels²)");
    // Back to front: the dark (shallow) cells come first.
    let first_bright = pieces.iter().position(|pc| centroid(&polys[pc.cell as usize])[0] >= 32.0).expect("a bright piece");
    assert!(pieces[first_bright..].iter().all(|pc| centroid(&polys[pc.cell as usize])[0] >= 32.0), "draw order by depth");
    assert_eq!(pieces, super::pieces(&p, &l, &a), "pieces are a pure function");
}

#[test]
fn facet_shatter_at_zero_is_the_plain_style_and_any_order_renders_alike() {
    let img = plate(64, 48);
    assert_eq!(render(&img, &[("shatter/progress", n(0.0))], 0.0), render(&img, &[], 0.0));
    let vals = [("shatter/progress", n(40.0)), ("extrude/amount", n(30.0)), ("build/order", Value::Enum(BUILD_RANDOM)), ("build/progress", n(70.0))];
    let a = render(&img, &vals, 0.0);
    let b = render(&img, &vals, 3.0);
    assert_eq!(a, b, "the motion is a function of the parameters, not of the frame order");
    assert_ne!(a, render(&img, &[], 0.0));
}

#[test]
fn facet_a_shattered_cell_follows_the_parabola() {
    let a = Anim { shatter: 0.5, centre: [0.0, 0.0], force: 300.0, gravity: 900.0, spin: 90.0, seed: 7, ..Default::default() };
    let c = [40.0, 10.0];
    let dt = 0.1;
    let at = |k: u32| shatter_motion(&a, 5, c, dt * f64::from(k)).0;
    for k in 1..6 {
        let (p0, p1, p2) = (at(k - 1), at(k), at(k + 1));
        let ax = p2[0] - 2.0 * p1[0] + p0[0];
        let ay = p2[1] - 2.0 * p1[1] + p0[1];
        assert!(ax.abs() < 1e-9, "no horizontal acceleration: {ax}");
        assert!((ay - a.gravity * dt * dt).abs() < 1e-9, "gravity: {ay}");
    }
    assert_eq!(at(0), [0.0, 0.0]);
    // Away from the centre (within ±0.3 rad of the radial direction).
    let v = [at(1)[0], at(1)[1] - 0.5 * a.gravity * dt * dt];
    let ang = v[1].atan2(v[0]) - c[1].atan2(c[0]);
    assert!(v[0] > 0.0 && ang.abs() <= 0.3 + 1e-9, "{v:?}");
}

/// With every cell in place (Build all but done), Crystals' moved-cell
/// pieces tile the frame: no pixel is left uncovered (the cells' polygons were clipped in f64, so
/// a vertex two cells share rounded to different quarter pixels and left pinholes).
#[test]
fn facet_crystal_pieces_in_place_leave_no_holes() {
    for (w, h, detail, seed) in [(321u32, 181u32, 2500.0, 3u32), (400, 225, 4000.0, 8), (257, 143, 6000.0, 21), (97, 61, 4000.0, 2)] {
        let img = plate(w, h);
        let pr = params(&[("style", Value::Enum(crate::facet::STYLE_CRYSTALS)), ("detail", n(detail))]);
        let ctx = EffectCtx { params: &pr, time: 0.0, layer_size: [f64::from(w), f64::from(h)], seed, adjustment: false, env: Default::default() };
        let s = crate::facet::Settings::of(&ctx, w, h, 1.0);
        let l = plan::luma_of(&img, 4);
        let p = plan::build(&l, w, h, &s.plan);
        // Random keys are below 1 − 2⁻⁴⁰: every cell visible at scale 1.
        let a = Anim { build: BUILD_RANDOM, progress: 1.0 - 2f64.powi(-40), softness: 0.0, ..Default::default() };
        let pcs = pieces(&p, &l, &a);
        let (cols, off, list) = piece_bins(&pcs, w, h);
        let holes: Vec<(u32, u32)> =
            (0..h).flat_map(|y| (0..w).map(move |x| (x, y))).filter(|&(x, y)| piece_at(&pcs, cols, &off, &list, x, y).is_none()).collect();
        assert!(holes.is_empty(), "{w}×{h}, {} cells: uncovered pixels {holes:?}", p.cells.len());
    }
}

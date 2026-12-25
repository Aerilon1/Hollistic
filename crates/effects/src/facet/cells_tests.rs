//! Facet Trace's per-pixel stages: coverage, Jump Flood, exact means, strokes.
#![allow(clippy::expect_used, clippy::panic)] // Test assertions.

use effectcraft_raster::Image;

use super::*;
use crate::facet::plan::{self, Plan, PlanParams};

fn pattern(w: u32, h: u32) -> Image {
    let mut img = Image::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let a = if (x + y) % 7 == 0 { 0.5 } else { 1.0 };
            let v = [((x * 13 + y * 7) % 31) as f32 / 31.0, y as f32 / h as f32, ((x * x + y) % 17) as f32 / 17.0];
            img.set(x, y, [v[0] * a, v[1] * a, v[2] * a, a]);
        }
    }
    img
}

fn plan_of(img: &Image, style: u32, detail: f64) -> Plan {
    let l = plan::luma_of(img, 4);
    let pp = PlanParams { style, detail, edge_focus: 0.5, seed: 3, layer_area: f64::from(img.width * img.height), ..Default::default() };
    plan::build(&l, img.width, img.height, &pp)
}

#[test]
fn facet_every_pixel_is_in_exactly_one_triangle() {
    for (w, h) in [(97, 61), (64, 64), (8, 8), (1, 1), (3, 40)] {
        let img = pattern(w, h);
        let plan = plan_of(&img, 0, 4000.0);
        let dbl = |p: [i32; 2]| [2 * i64::from(p[0]), 2 * i64::from(p[1])];
        for y in 0..h {
            for x in 0..w {
                let p = [2 * i64::from(x) + 1, 2 * i64::from(y) + 1];
                let n = plan
                    .tris
                    .iter()
                    .filter(|t| covers(dbl(plan.points[t[0] as usize]), dbl(plan.points[t[1] as usize]), dbl(plan.points[t[2] as usize]), p))
                    .count();
                assert_eq!(n, 1, "{w}×{h}: pixel ({x}, {y}) is in {n} triangles");
            }
        }
        let ids = tri_ids(&plan);
        assert!(ids.iter().all(|&i| i != NONE), "{w}×{h}: the binned raster misses pixels");
    }
}

fn seeds_plan(w: u32, h: u32, seeds: &[[i32; 2]]) -> Plan {
    let tris = crate::facet::delaunay::triangulate(seeds);
    let (adj_off, adj) = crate::facet::delaunay::neighbours(seeds.len(), &tris);
    Plan {
        w,
        h,
        style: crate::facet::STYLE_CRYSTALS,
        points: seeds.to_vec(),
        tris,
        adj_off,
        adj,
        cells: vec![plan::Cell { shade: 1.0, fa: 1.0, fb: 1.0, ..Default::default() }; seeds.len()],
        ..Default::default()
    }
}

#[test]
fn facet_four_seeds_give_the_expected_voronoi_regions() {
    let plan = seeds_plan(40, 30, &[[10, 8], [30, 8], [10, 22], [30, 22]]);
    let ids = jfa_ids(&plan);
    for y in 0..30u32 {
        for x in 0..40u32 {
            let want = u32::from(x >= 20) + 2 * u32::from(y >= 15) + 1;
            assert_eq!(ids[(y * 40 + x) as usize], want, "pixel ({x}, {y})");
        }
    }
}

#[test]
fn facet_jump_flood_is_within_a_tenth_of_a_percent_of_the_nearest_seed() {
    let img = pattern(320, 200);
    let plan = plan_of(&img, 1, 6000.0);
    let ids = jfa_ids(&plan);
    assert!(ids.iter().all(|&i| i != 0), "every pixel has a cell");
    let mut wrong = 0;
    for y in 0..200u32 {
        for x in 0..320u32 {
            let got = dist2(x, y, plan.points[(ids[(y * 320 + x) as usize] - 1) as usize]);
            let best = plan.points.iter().map(|p| dist2(x, y, *p)).min().expect("seeds");
            if got != best {
                wrong += 1;
            }
        }
    }
    assert!(wrong * 1000 <= 320 * 200, "{wrong} of {} pixels aren't in their nearest seed's cell", 320 * 200);
}

#[test]
fn facet_cell_colour_is_the_exact_mean_of_its_pixels() {
    let img = pattern(53, 37);
    for style in [0, 1] {
        let plan = plan_of(&img, style, 3000.0);
        let ids = cell_ids(&plan);
        let s = sums(&img, &ids, plan.cells.len());
        for (c, sm) in s.iter().enumerate() {
            let px: Vec<_> = img.data.iter().zip(&ids).filter(|(_, i)| **i == c as u32).map(|(p, _)| *p).collect();
            assert_eq!(sm[4], px.len() as i64);
            if px.is_empty() {
                continue;
            }
            for k in 0..4 {
                // The exact mean in fixed point: integer sum over the count, rounded.
                let total: i64 = px.iter().map(|p| (f64::from(p[k]) * 4096.0).round() as i64).sum();
                let want = ((total as f64 / px.len() as f64).round() / 4096.0) as f32;
                assert!((mean(sm[k], sm[4]) - want).abs() <= 1.0 / 4096.0 + 1e-7, "style {style} cell {c} channel {k}");
                assert_eq!(sm[k], total, "style {style} cell {c} channel {k}: fixed-point sum");
            }
        }
    }
}

#[test]
fn facet_a_whole_4k_frame_in_one_cell_does_not_overflow() {
    let (w, h) = (3840, 2160);
    let mut img = Image::new(w, h);
    for (i, p) in img.data.iter_mut().enumerate() {
        let v = if i % 2 == 0 { 1.0 } else { 0.5 };
        *p = [v, 0.25, 65504.0 * f32::from(u8::from(i % 3 == 0)), 1.0];
    }
    let plan = seeds_plan(w, h, &[[1920, 1080]]);
    let ids = jfa_ids(&plan).into_iter().map(|i| i - 1).collect::<Vec<_>>();
    assert!(ids.iter().all(|&i| i == 0));
    let s = sums(&img, &ids, 1);
    let n = i64::from(w * h);
    assert_eq!(s[0][4], n);
    assert_eq!(mean(s[0][0], n), 0.75);
    assert_eq!(mean(s[0][1], n), 0.25);
    assert_eq!(mean(s[0][3], n), 1.0);
    assert!((mean(s[0][2], n) - 65504.0 / 3.0).abs() < 0.01, "{}", mean(s[0][2], n));
}

#[test]
fn facet_a_one_pixel_stroke_covers_the_edge_pixels() {
    // Two triangles split along the diagonal of a 16 × 16 frame: the stroke darkens the pixels
    // whose centres are within 1 px of the diagonal and no others; the border isn't stroked.
    let img = Image::filled(16, 16, [1.0, 1.0, 1.0, 1.0]);
    let pts = vec![[0, 0], [16, 0], [0, 16], [16, 16]];
    let tris = crate::facet::delaunay::triangulate(&pts);
    assert_eq!(tris.len(), 2);
    let shared = |a: u32, b: u32| tris.iter().filter(|t| t.contains(&a) && t.contains(&b)).count() == 2;
    let border = tris.iter().map(|t| (0..3).fold(0u8, |m, k| if shared(t[k], t[(k + 1) % 3]) { m } else { m | 1 << k })).collect();
    let diag: Vec<u32> = (0..4).filter(|&v| tris.iter().all(|t| t.contains(&v))).collect();
    let (da, db) = ([pts[diag[0] as usize][0] as f32, pts[diag[0] as usize][1] as f32], [pts[diag[1] as usize][0] as f32, pts[diag[1] as usize][1] as f32]);
    let mut plan = Plan { w: 16, h: 16, style: 0, points: pts, tris, border, ..Default::default() };
    plan.cells = vec![plan::Cell { shade: 1.0, fa: 1.0, fb: 1.0, ..Default::default() }; 2];
    let mut s = crate::facet::Settings::of(&test_ctx(), 16, 16, 1.0);
    s.stroke_px = 1.0;
    s.stroke_solid = Some([0.0, 0.0, 0.0, 1.0]);
    let out = render(&plan, &s, &img);
    for y in 0..16u32 {
        for x in 0..16u32 {
            let d = seg_dist([x as f32 + 0.5, y as f32 + 0.5], da, db);
            let want = 1.0 - coverage(1.0, d);
            let got = out.get(i64::from(x), i64::from(y))[0];
            assert!((got - want).abs() < 1e-6, "pixel ({x}, {y}): {got}, want {want}");
            if d >= 1.0 {
                assert_eq!(got, 1.0, "pixel ({x}, {y}) far from the edge");
            }
        }
    }
}

fn test_ctx() -> crate::EffectCtx<'static> {
    use std::sync::OnceLock;
    static PARAMS: OnceLock<crate::Params> = OnceLock::new();
    let params = PARAMS.get_or_init(|| {
        let spec = crate::find(crate::facet::ID).expect("registered");
        crate::Params { values: spec.params.iter().map(|p| (p.id.to_string(), p.default.clone())).collect() }
    });
    crate::EffectCtx { params, time: 0.0, layer_size: [16.0, 16.0], seed: 1, adjustment: false, env: Default::default() }
}

/// Hollistic: the first thresholds used to fill the noise tile row by row, so few points stood in
/// bands across the picture.
#[test]
fn few_points_are_spread_over_the_whole_tile() {
    let tile = plan::blue_noise();
    for share in [0.01f32, 0.02, 0.05] {
        let mut quarters = [0usize; 16];
        for (i, _) in tile.iter().enumerate().filter(|(_, t)| **t < share) {
            quarters[i / plan::TILE / 16 * 4 + i % plan::TILE / 16] += 1;
        }
        let want = share * 256.0;
        assert!(quarters.iter().all(|n| (*n as f32 - want).abs() <= want.mul_add(0.5, 1.0)), "{share}: {quarters:?}, want about {want}");
    }
}

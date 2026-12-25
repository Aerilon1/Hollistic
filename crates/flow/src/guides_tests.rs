//! The guides' tests.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use effectcraft_track::solve::Homography;

use super::*;
use crate::estimate::{FlowOpts, Seed, estimate, estimate_guided, seed};
use crate::tests_support::grey;

const PERIOD: f64 = 8.0;
/// The true motion: three pixels right.
const SHIFT: f64 = 3.0;

fn stripes(x: f64, _y: f64) -> f32 {
    (0.5 + 0.4 * (std::f64::consts::TAU * x / PERIOD).sin()) as f32
}

/// Stripes moved [`SHIFT`] right, with a seed one period off (−5 px): DIS reads the period wrong
/// everywhere.
fn wrong_pair(w: u32, h: u32) -> (effectcraft_raster::Image, effectcraft_raster::Image, Seed) {
    let a = grey(w, h, stripes);
    let b = grey(w, h, |x, y| stripes(x - SHIFT, y));
    let mut s = seed(&a, &b, &FlowOpts::good());
    s.motion = Some(Homography::translation([SHIFT - PERIOD, 0.0]));
    (a, b, s)
}

/// The mean end-point error of the forward field within `r` px of `c` against the true motion.
fn epe_near(f: &crate::FlowField, c: [f32; 2], r: f32) -> f64 {
    let (mut s, mut n) = (0.0f64, 0usize);
    for y in 0..f.h {
        for x in 0..f.w {
            if (x as f32 + 0.5 - c[0]).hypot(y as f32 + 0.5 - c[1]) <= r {
                let v = f.fw[y * f.w + x];
                s += (f64::from(v[0]) - SHIFT).hypot(f64::from(v[1]));
                n += 1;
            }
        }
    }
    s / n.max(1) as f64
}

/// A repetitive texture DIS reads one period off is read right around a single guide.
#[test]
fn one_guide_fixes_a_period_error_in_its_region() {
    let (a, b, s) = wrong_pair(128, 96);
    let g = Guides::new(vec![Guide { a: [64.0, 48.0], b: [64.0 + SHIFT as f32, 48.0] }], 1.0);
    let plain = estimate_guided(&a, &b, &FlowOpts::good(), Some(s.clone()), None, &Guides::default()).unwrap();
    let guided = estimate_guided(&a, &b, &FlowOpts::good(), Some(s), None, &g).unwrap();
    let (e0, e1) = (epe_near(&plain, [64.0, 48.0], 10.0), epe_near(&guided, [64.0, 48.0], 10.0));
    assert!(e0 > 4.0, "the setup: DIS one period off ({e0})");
    assert!(e1 < 0.5, "guided EPE {e1}");
    // The backward field honours the guide reversed.
    let bw = guided.bw[48 * 128 + 67];
    assert!((f64::from(bw[0]) + SHIFT).abs() < 0.5 && bw[1].abs() < 0.5, "{bw:?}");
}

/// No guides, or strength 0, is the unguided flow to the bit.
#[test]
fn no_guides_change_nothing() {
    let a = grey(96, 64, crate::tests_support::texture);
    let b = grey(96, 64, |x, y| crate::tests_support::texture(x - 2.25, y + 1.5));
    let base = estimate(&a, &b, &FlowOpts::good()).unwrap();
    let off = Guides::new(vec![Guide { a: [40.0, 30.0], b: [50.0, 30.0] }], 0.0);
    for g in [Guides::default(), off] {
        assert!(g.is_empty());
        assert_eq!(estimate_guided(&a, &b, &FlowOpts::good(), None, None, &g).unwrap(), base);
    }
}

/// The guided field is the same on any thread count (the determinism rule).
#[test]
fn guided_flow_is_thread_independent() {
    let (a, b, s) = wrong_pair(96, 64);
    let g = Guides::new(vec![Guide { a: [30.0, 30.0], b: [33.0, 30.0] }, Guide { a: [70.5, 20.25], b: [73.5, 20.25] }], 0.8);
    let run = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        pool.install(|| estimate_guided(&a, &b, &FlowOpts::good(), Some(s.clone()), None, &g).unwrap())
    };
    assert_eq!(run(1), run(8));
}

#[test]
fn the_hash_moves_with_every_guide_value() {
    let g = Guides::new(vec![Guide { a: [1.0, 2.0], b: [3.0, 4.0] }], 1.0);
    let mut seen = vec![g.hash()];
    for k in 0..4 {
        let mut o = g.clone();
        let v = if k < 2 { &mut o.list[0].a[k] } else { &mut o.list[0].b[k - 2] };
        *v += 0.25;
        seen.push(o.hash());
    }
    seen.push(Guides { strength: 0.5, ..g.clone() }.hash());
    seen.push(Guides::new(vec![g.list[0], g.list[0]], 1.0).hash());
    let n = seen.len();
    seen.sort_unstable();
    seen.dedup();
    assert_eq!(seen.len(), n);
    assert_eq!(g.reversed().reversed(), g);
    assert_eq!(Guides::new(vec![Guide { a: [f32::NAN, 0.0], b: [0.0; 2] }], 2.0), Guides { list: vec![], strength: 1.0 });
}

/// The level terms split a guide bilinearly onto its four pixels and scale with the level.
#[test]
fn level_terms_are_bilinear_and_scaled() {
    let g = Guides::new(vec![Guide { a: [10.0, 10.5], b: [14.0, 12.5] }], 1.0);
    let l0 = g.level(32, 32, 0);
    let sum: f32 = l0.terms.iter().map(|t| t[0]).sum();
    assert!((sum - LAMBDA).abs() < 1.0, "{sum}");
    // x = 10.0 sits between the centres of columns 9 and 10, y = 10.5 on row 10's.
    assert!((l0.terms[10 * 32 + 9][0] - LAMBDA / 2.0).abs() < 1.0);
    assert!((l0.terms[10 * 32 + 10][1] / l0.terms[10 * 32 + 10][0] - 4.0).abs() < 1e-4);
    assert_eq!(l0.start[10 * 32 + 10], [1.0, 4.0, 2.0]);
    assert_eq!(l0.start[31 * 32 + 31], [0.0; 3], "far away: no start");
    assert_eq!(l0.start[10 * 32 + 26], [1.0, 4.0, 2.0], "within the radius");
    let l2 = g.level(8, 8, 2);
    let i = 2 * 8 + 2;
    assert!(l2.terms[i][0] > 0.0);
    assert!((l2.terms[i][1] / l2.terms[i][0] - 1.0).abs() < 1e-4, "the displacement in level pixels");
    // Off the grid: nothing.
    assert!(!Guides::new(vec![Guide { a: [-5.0, 3.0], b: [0.0, 3.0] }], 1.0).level(16, 16, 0).any());
}

fn circle(c: [f64; 2], r: f64, n: usize) -> Bez {
    let k = 4.0 / 3.0 * (std::f64::consts::PI / (2.0 * n as f64)).tan() * r;
    let mut b = Bez { closed: true, ..Bez::default() };
    for i in 0..n {
        let t = std::f64::consts::TAU * i as f64 / n as f64;
        let (s, co) = t.sin_cos();
        b.vertices.push([c[0] + r * co, c[1] + r * s]);
        b.outs.push([-k * s, k * co]);
        b.ins.push([k * s, -k * co]);
    }
    b
}

#[test]
fn path_pairs_match_parameters_or_resample() {
    let a = circle([40.0, 40.0], 20.0, 4);
    let mv = |b: &Bez, d: [f64; 2]| Bez { vertices: b.vertices.iter().map(|v| [v[0] + d[0], v[1] + d[1]]).collect(), ..b.clone() };
    let b = mv(&a, [3.0, -2.0]);
    let (pairs, resampled) = path_pairs(&a, &b);
    assert!(!resampled);
    assert_eq!(pairs.len(), 4 * PATH_SAMPLES);
    assert!(pairs.iter().all(|g| ((g.b[0] - g.a[0]) - 3.0).abs() < 1e-4 && ((g.b[1] - g.a[1]) + 2.0).abs() < 1e-4));
    // Another vertex count: by arc length, a note.
    let b6 = mv(&circle([40.0, 40.0], 20.0, 6), [3.0, -2.0]);
    let (pairs, resampled) = path_pairs(&a, &b6);
    assert!(resampled);
    assert_eq!(pairs.len(), 6 * PATH_SAMPLES);
    assert!(pairs.iter().all(|g| (g.b[0] - g.a[0] - 3.0).hypot(g.b[1] - g.a[1] + 2.0) < 1.0), "{:?}", pairs.iter().take(4).collect::<Vec<_>>());
    // An unkeyed path (the same at both drawings) and a degenerate one give nothing.
    assert!(path_pairs(&a, &a).0.is_empty());
    assert!(path_pairs(&Bez { vertices: vec![[0.0; 2]], ..Bez::default() }, &b).0.is_empty());
    // An open path ends on its last vertex.
    let open = Bez { closed: false, ..a.clone() };
    let (pairs, _) = path_pairs(&open, &Bez { closed: false, ..b });
    assert_eq!(pairs.len(), 3 * PATH_SAMPLES + 1);
}

/// A path keyed on two drawings of a moving contour constrains the flow along it.
#[test]
fn a_path_constrains_the_flow_along_it() {
    let (a, b, s) = wrong_pair(128, 96);
    let ca = circle([64.0, 48.0], 24.0, 4);
    let cb = Bez { vertices: ca.vertices.iter().map(|v| [v[0] + SHIFT, v[1]]).collect(), ..ca.clone() };
    let (list, _) = path_pairs(&ca, &cb);
    let f = estimate_guided(&a, &b, &FlowOpts::good(), Some(s), None, &Guides::new(list.clone(), 1.0)).unwrap();
    let (mut e, mut n) = (0.0f64, 0usize);
    for g in &list {
        let v = crate::pins::sample(&f.fw, f.w, f.h, [f64::from(g.a[0]), f64::from(g.a[1])]).unwrap();
        e += (v[0] - SHIFT).hypot(v[1]);
        n += 1;
    }
    let epe = e / n as f64;
    assert!(epe < 0.5, "EPE along the path {epe}");
}

/// A guide on one segment corrects that segment's flow and leaves the neighbouring one's alone.
#[test]
fn a_guide_never_bends_the_neighbouring_cel() {
    let (w, h) = (64usize, 48usize);
    let labels: Vec<u32> = (0..w * h).map(|i| if i % w < 32 { 1 } else { 2 }).collect();
    let base: Vec<[f32; 2]> = (0..w * h).map(|i| [0.25, (i % 7) as f32 * 0.1]).collect();
    let mut v = base.clone();
    let g = Guides::new(vec![Guide { a: [20.5, 24.5], b: [26.5, 24.5] }], 1.0);
    correct_in_segments(&mut v, w, h, &g, &labels);
    let at = v[24 * w + 20];
    assert!((at[0] - 6.0).abs() < 0.05 && at[1].abs() < 0.05, "{at:?}");
    for i in 0..w * h {
        if labels[i] == 2 {
            assert_eq!(v[i], base[i], "pixel {i} of the other cel");
        }
    }
    assert!((0..w * h).filter(|i| labels[*i] == 1).any(|i| v[i] != base[i]));
    // No labels of the grid's size, or no guides: unchanged.
    let mut u = base.clone();
    correct_in_segments(&mut u, w, h, &g, &labels[1..]);
    correct_in_segments(&mut u, w, h, &Guides::default(), &labels);
    assert_eq!(u, base);
}

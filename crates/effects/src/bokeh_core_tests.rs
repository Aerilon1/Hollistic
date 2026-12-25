//! The block prefix sums and the invertible boost (the copy's parity with the 3D
//! renderer is `effectcraft-render` `tests_bokeh_core`).

use super::*;

/// A deterministic pseudo-random value in 0..1.
fn rnd(i: u64) -> f32 {
    let h = crate::flicker::hash32((i as u32) ^ crate::flicker::hash32((i >> 32) as u32 ^ 0x5bd1_e995));
    (h >> 8) as f32 / 16_777_216.0
}

/// A `w` × `h` image of random premultiplied colours, some HDR.
fn noise_image(w: u32, h: u32, seed: u64) -> Image {
    let mut img = Image::new(w, h);
    for (i, p) in img.data.iter_mut().enumerate() {
        let k = seed * 1_000_003 + i as u64 * 4;
        let a = 0.25 + 0.75 * rnd(k + 3);
        let hot = if rnd(k + 7) > 0.97 { 40.0 } else { 1.0 };
        *p = [rnd(k) * a * hot, rnd(k + 1) * a, rnd(k + 2) * a * hot, a];
    }
    img
}

/// `kernels` as `[dy, x0, x1, weight]` rows.
fn flat(kernels: &[(f32, Vec<(i32, f64, f64)>)]) -> Vec<[f32; 4]> {
    kernels.iter().flat_map(|(wt, sp)| sp.iter().map(move |&(dy, x0, x1)| [dy as f32, x0 as f32, x1 as f32, *wt])).collect()
}

/// The sum over `[0, t)` of `row` in `f64`, linear inside a pixel.
fn prefix64(row: &[Px], t: f64, c: usize) -> f64 {
    let t = t.clamp(0.0, row.len() as f64);
    let i = t.floor() as usize;
    let mut s: f64 = row[..i.min(row.len())].iter().map(|p| f64::from(p[c])).sum();
    if i < row.len() {
        s += (t - i as f64) * f64::from(row[i][c]);
    }
    s
}

#[test]
fn block_gather_matches_the_copy() {
    // Rows longer than a block, so spans cross block boundaries.
    let img = noise_image(600, 23, 1);
    let pre = block_prefix(&img);
    for sides in [3, 6, 8] {
        for r in [3.0, 9.5, 30.0] {
            let iris = Iris { sides, rotation: 17.0, roundness: 0.3, aspect: 1.4, fringe: 0.5 };
            let (kernels, norm) = kernel_spans(&iris, r).expect("a kernel");
            let want = span_gather(&img, &kernels, norm);
            let spans = flat(&kernels);
            let mut worst = 0.0f32;
            for y in 0..img.height {
                for x in 0..img.width {
                    let g = gather_px(&pre, &img, &spans, x, y, false);
                    let w = want.data[(y * img.width + x) as usize];
                    for c in 0..4 {
                        let e = (g[c] / norm - w[c]).abs() / w[c].abs().max(1.0);
                        worst = worst.max(e);
                    }
                }
            }
            assert!(worst < 1e-3, "sides {sides} r {r}: block gather is {worst} from the copy");
        }
    }
}

/// A 0.001–0.01 gradient beside a ×100 highlight on a 3840-px row (the row sums to ~4·10⁵):
/// with blocks every span over the gradient is within 1e-5 of an `f64` reference. Without
/// blocks (the copy's whole-row `f32` prefix) the error is about the ulp of the row sum, ~3e-2
/// (the package's estimate; the test prints the measured value).
#[test]
fn dark_gradient_next_to_a_hot_highlight() {
    let w = 3840u32;
    let split = 1920usize;
    let mut img = Image::new(w, 1);
    for (i, p) in img.data.iter_mut().enumerate() {
        let v = if i < split { 200.0 } else { 0.001 + 0.009 * (i - split) as f32 / (w as usize - split) as f32 };
        *p = [v, v, v, 1.0];
    }
    let pre = block_prefix(&img);
    let whole = row_prefix(&img);
    let (mut worst, mut worst_whole) = (0.0f64, 0.0f64);
    let mut x = split as f64 + 0.3;
    while x + 42.0 < w as f64 {
        for (x0, x1) in [(x, x + 41.0), (x + 0.7, x + 5.2), (x + 0.25, x + 0.75)] {
            // The reference at the same (f32) positions.
            let (x0, x1) = (f64::from(x0 as f32), f64::from(x1 as f32));
            let want = prefix64(&img.data, x1, 0) - prefix64(&img.data, x0, 0);
            let got = span_sum(&pre, &img, 0, x0 as f32, x1 as f32, false)[0];
            worst = worst.max((f64::from(got) - want).abs());
            let old = prefix_at(&whole[0], x1)[0] - prefix_at(&whole[0], x0)[0];
            worst_whole = worst_whole.max((f64::from(old) - want).abs());
        }
        x += 13.37;
    }
    eprintln!("dark gradient: block prefix error {worst:e}, whole-row prefix error {worst_whole:e}");
    assert!(worst <= 1e-5, "block prefix error {worst}");
}

/// Spans of every length and position (across block edges, at the row's ends, outside it)
/// against an `f64` reference, transparent and repeating.
#[test]
fn span_sums_match_a_reference_everywhere() {
    let img = noise_image(700, 1, 2);
    let pre = block_prefix(&img);
    let row = &img.data;
    let n = row.len() as f64;
    let ext = |t: f64, c: usize, repeat: bool| {
        let mut s = prefix64(row, t, c);
        if repeat {
            s += (t.min(0.0)) * f64::from(row[0][c]);
            s += (t.max(n) - n) * f64::from(row[row.len() - 1][c]);
        }
        s
    };
    for i in 0..400u64 {
        let a = -40.0 + rnd(i * 2) as f64 * 780.0;
        let len = (rnd(i * 2 + 1) as f64).powi(2) * 600.0;
        let (a, b) = if i % 7 == 0 { (256.0, 512.0) } else { (a, a + len) };
        // The reference at the same (f32) positions.
        let (a, b) = (f64::from(a as f32), f64::from(b as f32));
        for repeat in [false, true] {
            let got = span_sum(&pre, &img, 0, a as f32, b as f32, repeat);
            for c in 0..4 {
                let want = ext(b, c, repeat) - ext(a, c, repeat);
                // Logic errors are a pixel (≥ 0.1) off; rounding next to the hot pixels ~1e-4.
                let tol = 1e-3 + 1e-5 * want.abs();
                assert!((f64::from(got[c]) - want).abs() <= tol, "[{a}, {b}) repeat {repeat} c {c}: {} vs {want}", got[c]);
            }
        }
    }
}

#[test]
fn rows_outside_skip_or_repeat() {
    let img = Image::filled(5, 3, [0.5, 0.5, 0.5, 1.0]);
    let pre = block_prefix(&img);
    // A 3 × 3 box at a corner: transparent counts 4 pixels, repeating all 9.
    let spans = [[-1.0, -1.5, 1.5, 1.0], [0.0, -1.5, 1.5, 1.0], [1.0, -1.5, 1.5, 1.0]];
    let t = gather_px(&pre, &img, &spans, 0, 0, false);
    let r = gather_px(&pre, &img, &spans, 0, 0, true);
    assert!((t[3] - 4.0).abs() < 1e-5 && (r[3] - 9.0).abs() < 1e-5, "{t:?} {r:?}");
    assert_eq!(gather_px(&pre, &Image::new(0, 0), &spans, 0, 0, true), [0.0; 4]);
}

#[test]
fn boost_round_trips() {
    for gain in [0.05f32, 0.25, 1.0, 2.5, MAX_GAIN] {
        for t in [0.0f32, 0.3, 0.8, MAX_THRESHOLD] {
            // Luminances 0…1000.
            for i in 0..20_000 {
                let l = if i < 10_000 { i as f32 / 5000.0 } else { 10f32.powf(-4.0 + 7.0 * (i - 10_000) as f32 / 10_000.0) };
                let back = unboost_l(boost_l(l, gain, t), gain, t);
                assert!((back - l).abs() <= 1e-5 * l.abs().max(1e-3), "gain {gain} t {t}: {l} → {back}");
            }
            // Random HDR colours, with a saturation lift.
            for i in 0..2000u64 {
                let k = rnd(i * 4 + 3) * 50.0;
                let c = [rnd(i * 4) * k, rnd(i * 4 + 1) * k, rnd(i * 4 + 2) * k];
                let back = unboost_rgb(boost_rgb(c, gain, t, 0.7), gain, t, 0.7);
                for j in 0..3 {
                    assert!((back[j] - c[j]).abs() <= 1e-5 * c[j].abs().max(lum(c).abs()).max(1e-3), "gain {gain} t {t}: {c:?} → {back:?}");
                }
            }
        }
    }
}

#[test]
fn boost_is_strictly_increasing() {
    for gain in [0.0f32, 0.1, 1.0, MAX_GAIN] {
        for t in [0.0f32, 0.5, MAX_THRESHOLD] {
            let mut prev = boost_l(0.0, gain, t);
            for i in 1..=200_000 {
                let l = i as f32 / 100_000.0;
                let b = boost_l(l, gain, t);
                assert!(b > prev, "gain {gain} t {t}: boost({l}) = {b} ≤ {prev}");
                prev = b;
            }
            assert!(boost_l(1000.0, gain, t) > boost_l(999.0, gain, t));
        }
    }
}

#[test]
fn boost_keeps_luminance_and_lifts_saturation() {
    let c = [1.0f32, 0.8, 0.6];
    let b = boost_rgb(c, 1.0, 0.5, 1.0);
    let (s, _) = knee(lum(c), 0.5);
    assert!((lum(b) - boost_l(lum(c), 1.0, 0.5)).abs() < 1e-5, "{b:?}");
    assert!((b[0] - b[2]) / lum(b) > (c[0] - c[2]) / lum(c) * (1.0 + 0.9 * s), "more saturated: {b:?}");
    // Below the threshold nothing changes.
    let low = boost_rgb([0.2, 0.3, 0.1], 2.0, 0.5, 1.0);
    assert!(low.iter().zip([0.2, 0.3, 0.1]).all(|(a, b)| (a - b).abs() < 1e-6), "{low:?}");
}

/// [`gather_row`] is [`gather_px`] bit for bit for any spans, a reversed
/// one (`x0 > x1`, which the kernels never make) included: with repeating edges its edge terms
/// aren't 0, so the inside-the-row shortcut must not drop them.
#[test]
fn gather_row_keeps_a_reversed_spans_edge_terms() {
    let (w, h) = (9u32, 4u32);
    let img = noise_image(w, h, 3);
    let pre = block_prefix(&img);
    let spans = [[0.0, 1.5, -2.5, 1.0], [1.0, -1.0, 2.0, 0.5], [-2.0, 6.0, 3.0, 0.25]];
    let live = vec![true; w as usize];
    for repeat in [false, true] {
        for y in 0..h {
            let mut got = vec![[0.0f32; 4]; w as usize];
            gather_row(&pre, &img, &spans, y, repeat, &live, &mut got);
            for (x, g) in got.iter().enumerate() {
                let want = gather_px(&pre, &img, &spans, x as u32, y, repeat);
                assert!(g.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()), "repeat {repeat} at ({x}, {y}): {g:?} vs {want:?}");
            }
        }
    }
}

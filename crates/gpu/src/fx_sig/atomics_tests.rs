//! The atomics module: exact fixed-point sums on the GPU (both stages), the same
//! bits in any order, a whole 4K frame in one sum, the CPU twins, the scale rules. The GPU tests
//! skip without an adapter; run them on Vulkan and with `WGPU_BACKEND=dx12`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use super::*;
use crate::fx_sig::flow::graph::{Graph, Params, groups16};
use crate::tests::gpu;

/// A family of its own (the test kernels): what another `fx_sig` member reusing the module does.
static TEST: Family = Family {
    label: "effectcraft atomics test",
    body: include_str!("../shaders/fx_sig_atomics_test.wgsl"),
    kernels: &["at_test_sum", "at_test_tile", "at_test_read"],
    ro: 4,
    rw: 2,
    acc: true,
};

fn lcg(s: &mut u64) -> f32 {
    *s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
    ((*s >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
}

/// The raw i64 sums of an accumulator read back as f32 words.
fn sums(words: &[f32]) -> Vec<i64> {
    words.as_chunks::<2>().0.iter().map(|c| ((u64::from(c[1].to_bits()) << 32) | u64::from(c[0].to_bits())) as i64).collect()
}

/// Run `kernel` over `values` / `bins` (`w × h`) at `one` into `n` sums: the sums and their
/// `at_f32` readings.
fn run(kernel: &'static str, values: &[f32], bins: &[f32], w: usize, h: usize, one: f32, n: usize) -> Option<(Vec<i64>, Vec<f32>)> {
    let g = gpu()?;
    let p = cached(&g.ctx, &TEST).expect("the test family builds");
    assert!(p.missing.is_empty(), "{:?}", p.missing);
    let mut gr = Graph::default();
    let (v, b) = (gr.upload(values), gr.upload(bins));
    let acc = gr.buf(2 * n);
    let mut pr = Params::default();
    pr.u[0] = [w as u32, h as u32, 0, 0];
    pr.f[0] = [one, 0.0, 0.0, 0.0];
    gr.run_acc(kernel, pr, &[v, b], &[], Some(acc), groups16(w, h));
    let out = gr.buf(n);
    let mut rp = Params::default();
    rp.u[0] = [n as u32, 0, 0, 0];
    gr.run_acc("at_test_read", rp, &[], &[out], Some(acc), [(n as u32).div_ceil(64), 1, 1]);
    let r = gr.execute(&g.ctx, &p, &[acc, out]).expect("runs");
    Some((sums(&r[0]), r[1].clone()))
}

/// The CPU twin of the global stage.
fn cpu_sums(values: &[f32], bins: &[f32], one: f32, n: usize) -> Vec<i64> {
    let mut s = vec![0i64; n];
    for (v, b) in values.iter().zip(bins) {
        s[*b as usize] = s[*b as usize].wrapping_add(quantize(*v, one));
    }
    s
}

#[test]
fn global_sums_equal_the_cpu_twin_exactly() {
    let (w, h, n) = (97usize, 61usize, 13usize);
    let mut seed = 5u64;
    // Signed values spanning magnitudes, with large weights (the splat's range: up to 2^41).
    let values: Vec<f32> = (0..w * h).map(|i| lcg(&mut seed) * if i % 7 == 0 { 2.0e12 } else { 3.0 }).collect();
    let bins: Vec<f32> = (0..w * h).map(|i| (i * 31 % n) as f32).collect();
    let Some((got, reads)) = run("at_test_sum", &values, &bins, w, h, 1.0, n) else { return };
    let want = cpu_sums(&values, &bins, 1.0, n);
    assert_eq!(got, want, "exact i64 sums");
    for (r, s) in reads.iter().zip(&want) {
        assert_eq!(r.to_bits(), to_f32(*s).to_bits(), "at_f32 equals its twin for {s}");
    }
    // Fractions at a fixed-point scale.
    let small: Vec<f32> = (0..w * h).map(|_| lcg(&mut seed) * 0.9).collect();
    let one = Scale { bits: 20 }.one();
    let (got, _) = run("at_test_sum", &small, &bins, w, h, one, n).unwrap();
    assert_eq!(got, cpu_sums(&small, &bins, one, n));
}

#[test]
fn sums_are_the_same_bits_in_any_order() {
    let (w, h, n) = (64usize, 48usize, 5usize);
    let mut seed = 11u64;
    let values: Vec<f32> = (0..w * h).map(|_| lcg(&mut seed) * 1.0e9).collect();
    let bins: Vec<f32> = (0..w * h).map(|i| (i % n) as f32).collect();
    let Some((a, _)) = run("at_test_sum", &values, &bins, w, h, 1.0, n) else { return };
    // The same contributions, reversed (other threads add them, in another order).
    let rv: Vec<f32> = values.iter().rev().copied().collect();
    let rb: Vec<f32> = bins.iter().rev().copied().collect();
    let (b, _) = run("at_test_sum", &rv, &rb, w, h, 1.0, n).unwrap();
    assert_eq!(a, b);
    let (c, _) = run("at_test_sum", &values, &bins, w, h, 1.0, n).unwrap();
    assert_eq!(a, c, "two runs: the same bits");
}

/// The two-stage path (tile partials in workgroup memory, then the global sum) on a whole 4K
/// frame in one sum: 8.3 M values at 2^12 (≈ 2^35, past any u32) without overflow, mean exact.
#[test]
fn a_whole_4k_frame_in_one_sum_doesnt_overflow() {
    let (w, h) = (3840usize, 2160usize);
    let scale = Scale::fit(1.0, (w * h) as u64, 12).unwrap();
    assert_eq!(scale.bits, 12);
    let tile = Scale::fit_tile(1.0, 256, 12).unwrap();
    assert_eq!(tile.bits, 12, "a 16 × 16 tile of SDR values fits an i32 at 2^12");
    let mut seed = 3u64;
    let values: Vec<f32> = (0..w * h).map(|_| 0.5 + 0.49 * lcg(&mut seed)).collect();
    let bins = vec![0.0f32; w * h];
    let one = scale.one();
    let Some((got, _)) = run("at_test_tile", &values, &bins, w, h, one, 4) else { return };
    let want: i64 = values.iter().map(|v| i64::from((v * one).round_ties_even() as i32)).sum();
    assert_eq!(got[0], want);
    assert!(want > i64::from(u32::MAX), "the sum is past 32 bits: {want}");
    let mean = got[0] as f64 / f64::from(one) / (w * h) as f64;
    let exact = values.iter().map(|v| f64::from(*v)).sum::<f64>() / (w * h) as f64;
    assert!((mean - exact).abs() < 1e-6, "{mean} vs {exact}");
}

#[test]
fn twins_and_scales() {
    for v in [0.0f32, 1.0, -1.0, 3.5, -3.5, 2.5, -2.5, 1.0e12, -1.0e12, 4_294_967_296.0, -4_294_967_297.0] {
        let q = quantize(v, 1.0);
        assert_eq!(q, v.round_ties_even() as i64, "{v}");
        assert_eq!(to_f32(q), v.round_ties_even(), "{v}");
    }
    assert_eq!(quantize(f32::NAN, 1.0), 0);
    assert_eq!(to_f32(i64::MIN + 1), -(i64::MAX as f32));
    // The splat's bound: colour ≤ 64 × weight ≤ e^10 at 2^20, a million contributions.
    assert_eq!(Scale::fit(64.0 * 22_027.0, 1 << 20, 20), Some(Scale { bits: 20 }));
    assert_eq!(Scale::fit(64.0 * 22_027.0, 1 << 30, 20), Some(Scale { bits: 11 }));
    // Half floats in a 16 × 16 tile keep 6 bits in an i32.
    assert_eq!(Scale::fit_tile(65_504.0, 256, 12), Some(Scale { bits: 6 }));
    assert_eq!(Scale::fit(f64::NAN, 1, 12), None);
    assert_eq!(Scale::fit(1.0e30, 1, 12), None);
}

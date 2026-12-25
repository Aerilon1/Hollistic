//! Camera Lens Blur ▸ Gamma on the GPU against the CPU: small irises add the
//! raised pixels directly, large ones (over 256 pixels) through the row tree (`gen_row_tree`).

use effectcraft_keyframe::Value;

use crate::tests::{effect_case, n};

#[test]
fn camera_lens_gamma_matches_the_cpu() {
    // Small iris (direct sums), then large ones (the row tree), with the edges repeated, in
    // linear and below 1.
    effect_case("ec.blur.cameralens", &[("blurRadius", n(4.0)), ("gamma", n(10.0))]);
    effect_case("ec.blur.cameralens", &[("blurRadius", n(14.0)), ("gamma", n(10.0)), ("irisProperties/irisShape", Value::Enum(3))]);
    effect_case("ec.blur.cameralens", &[("blurRadius", n(12.0)), ("gamma", n(3.0)), ("repeatEdge", Value::Bool(true)), ("useLinear", Value::Bool(true))]);
    effect_case("ec.blur.cameralens", &[("blurRadius", n(13.0)), ("gamma", n(0.5))]);
}

/// Review: the row tree is there for long rows, where an f32 prefix difference loses the raised
/// dark pixels next to bright ones; a 2400 px row, bright on the left, grey 0.3 on the right
/// (0.3^10 = 6e-6, below a 1200-wide prefix's rounding), keeps its grey on the GPU as on the CPU.
/// An overbright pixel (its raised colour past f32) stays finite on both.
#[test]
fn long_rows_keep_their_dark_pixels() {
    use crate::tests_fx_sig::{on_each_device, run_cpu, run_gpu};
    use effectcraft_raster::Image;
    let (w, h) = (2400u32, 6u32);
    let mut img = Image::new(w, h);
    for (i, p) in img.data.iter_mut().enumerate() {
        let x = i as u32 % w;
        let v = match x {
            1700 => 1.0e4,
            0..1200 => 1.0,
            _ => 0.3,
        };
        *p = [v, v, v, 1.0];
    }
    let vals = [("blurRadius", n(12.0)), ("gamma", n(10.0)), ("repeatEdge", Value::Bool(true))];
    let cpu = run_cpu("ec.blur.cameralens", &vals, &img, 1.0, 0.0, false);
    on_each_device(|g| {
        let gpu = run_gpu(g, "ec.blur.cameralens", &vals, &img, 1.0, 0.0, false).expect("the GPU runs it");
        assert!(gpu.img.data.iter().all(|p| p.iter().all(|c| c.is_finite())), "{}: non-finite pixels", g.ctx.name);
        for x in [1400u32, 2000, 2390] {
            let (c, gp) = (cpu.img.data[(3 * w + x) as usize][0], gpu.img.data[(3 * w + x) as usize][0]);
            assert!((c - 0.3).abs() < 1e-3 && (gp - c).abs() < 1e-3, "{}: x {x}: CPU {c}, GPU {gp}", g.ctx.name);
        }
    });
}

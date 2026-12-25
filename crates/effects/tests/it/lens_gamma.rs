//! Camera Lens Blur ▸ Gamma reproduces a lens blur plug-in's Gamma as measured
//! in After Effects: a 4 × 4 white dot on a 0.15 grey ground under a hexagonal iris of radius
//! 26.5 px (flat on top) comes out 160 / 255 at Gamma 10 (the plug-in's 1000), 60 / 255 at Gamma 3
//! and 40 / 255 at Gamma 1, flat over the whole iris; and the grey ground stays 0.15 at any Gamma.

use effectcraft_effects::{Buf, EffectCtx, Params, find};
use effectcraft_keyframe::Value;
use effectcraft_raster::Image;

fn dot_center(gamma: f64) -> (f32, f32) {
    let (w, h) = (160u32, 120u32);
    let mut img = Image::new(w, h);
    for (i, p) in img.data.iter_mut().enumerate() {
        let (x, y) = (i as u32 % w, i as u32 / w);
        let v = if (78..82).contains(&x) && (58..62).contains(&y) { 1.0 } else { 0.15 };
        *p = [v, v, v, 1.0];
    }
    let s = find("ec.blur.cameralens").unwrap();
    let mut params = Params { values: s.params.iter().map(|p| (p.id.to_string(), p.default.clone())).collect() };
    for (k, v) in [
        ("blurRadius", Value::Scalar(26.5)),
        ("irisProperties/irisShape", Value::Enum(3)),
        ("irisProperties/irisRotation", Value::Scalar(90.0)),
        ("repeatEdge", Value::Bool(true)),
        ("gamma", Value::Scalar(gamma)),
    ] {
        params.values.insert(k.to_string(), v);
    }
    let ctx = EffectCtx { params: &params, time: 0.0, layer_size: [f64::from(w), f64::from(h)], seed: 1, adjustment: false, env: Default::default() };
    let out = (s.render)(&ctx, Buf { img, offset: [0.0, 0.0], scale: 1.0, draw_scale: 1.0 }).img;
    let at = |x: u32, y: u32| out.data[(y * out.width + x) as usize][1];
    // The centre and a point 18 px to the side (still inside the iris); the far corner.
    assert!((at(80, 60) - at(98, 60)).abs() < 0.02 || gamma < 2.0, "flat bokeh at Gamma {gamma}");
    (at(80, 60), at(5, 5))
}

#[test]
fn gamma_matches_the_measured_plugin() {
    for (g, want) in [(10.0, 160.0 / 255.0), (3.0, 60.0 / 255.0), (1.0, 40.0 / 255.0)] {
        let (c, ground) = dot_center(g);
        assert!((c - want).abs() < 0.015, "Gamma {g}: {c} vs {want}");
        assert!((ground - 0.15).abs() < 1e-4, "Gamma {g}: ground {ground}");
    }
}

/// Review: an overbright pixel whose colour raised to Gamma passes f32's range (above about 7000
/// at Gamma 10) made the row's prefix sums infinite and every iris after it NaN.
#[test]
fn an_overbright_pixel_does_not_poison_its_row() {
    let (w, h) = (400u32, 40u32);
    let mut img = Image::new(w, h);
    for (i, p) in img.data.iter_mut().enumerate() {
        let x = i as u32 % w;
        let v = if x == 20 { 1.0e4 } else { 0.2 };
        *p = [v, v, v, 1.0];
    }
    let s = find("ec.blur.cameralens").unwrap();
    let mut params = Params { values: s.params.iter().map(|p| (p.id.to_string(), p.default.clone())).collect() };
    params.values.insert("blurRadius".into(), Value::Scalar(12.0));
    params.values.insert("repeatEdge".into(), Value::Bool(true));
    params.values.insert("gamma".into(), Value::Scalar(10.0));
    let ctx = EffectCtx { params: &params, time: 0.0, layer_size: [f64::from(w), f64::from(h)], seed: 1, adjustment: false, env: Default::default() };
    let out = (s.render)(&ctx, Buf { img, offset: [0.0, 0.0], scale: 1.0, draw_scale: 1.0 }).img;
    assert!(out.data.iter().all(|p| p.iter().all(|c| c.is_finite())), "non-finite pixels");
    // Far from the bright pixel the grey stays grey; next to it the blur is bright.
    let at = |x: u32, y: u32| out.data[(y * w + x) as usize][0];
    assert!((at(300, 20) - 0.2).abs() < 1e-3, "{}", at(300, 20));
    assert!(at(25, 20) > 100.0, "{}", at(25, 20));
}

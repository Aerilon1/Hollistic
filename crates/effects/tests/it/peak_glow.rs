//! Peak Glow reproduces a deep glow plug-in's response as measured in After
//! Effects 2020 (Radius 150, Spread 33, Exposure 1, Screen; 8-bit references plus an 8-stop
//! copy for the faint parts): the glow beside a 16 px dot, beside a half-plane edge, over a
//! uniform 0.25 field, and the non-linearity: a 64 px square and a 200 px disc glow alike just
//! outside their edges (a linear glow gives the disc far more), Spread 10 ends the glow sooner.

use effectcraft_effects::{Buf, EffectCtx, Params, find};
use effectcraft_keyframe::Value;
use effectcraft_raster::Image;

const N: usize = 640;
const C: usize = N / 2;

fn picture(inside: impl Fn(f64, f64) -> f32) -> Image {
    let mut img = Image::new(N as u32, N as u32);
    for (i, p) in img.data.iter_mut().enumerate() {
        let (x, y) = ((i % N) as f64 + 0.5, (i / N) as f64 + 0.5);
        let v = inside(x, y);
        *p = [v, v, v, 1.0];
    }
    img
}

fn glow(img: Image, spread: f64) -> Image {
    let s = find("ec.stylize.peakglow").expect("Peak Glow is registered");
    let mut params = Params { values: s.params.iter().map(|p| (p.id.to_string(), p.default.clone())).collect() };
    params.values.insert("radius".into(), Value::Scalar(150.0));
    params.values.insert("spread".into(), Value::Scalar(spread));
    let ctx = EffectCtx { params: &params, time: 0.0, layer_size: [N as f64, N as f64], seed: 1, adjustment: true, env: Default::default() };
    (s.render)(&ctx, Buf { img, offset: [0.0, 0.0], scale: 1.0, draw_scale: 1.0 }).img
}

fn at(img: &Image, x: usize) -> f32 {
    img.data[C * N + x][1]
}

fn near(got: f32, want: f32, tol: f32, what: &str) {
    assert!((got - want).abs() <= tol, "{what}: {got} vs the plug-in's {want}");
}

#[test]
fn the_dot_the_edge_and_the_field_glow_as_measured() {
    let dot = glow(picture(|x, y| if (x - C as f64).abs() < 8.0 && (y - C as f64).abs() < 8.0 { 1.0 } else { 0.0 }), 33.0);
    for (d, want) in [(4, 0.442), (8, 0.317), (16, 0.199), (32, 0.105)] {
        near(at(&dot, C + 8 + d), want, 0.03, &format!("dot, {d} px out"));
    }
    let edge = glow(picture(|x, _| if x < C as f64 { 1.0 } else { 0.0 }), 33.0);
    for (d, want) in [(2, 0.827), (8, 0.556), (16, 0.399), (32, 0.227), (64, 0.053)] {
        near(at(&edge, C + d - 1), want, 0.04, &format!("edge, {d} px out"));
    }
    let field = glow(picture(|_, _| 0.25), 33.0);
    near(at(&field, C), 0.509, 0.04, "uniform 0.25 field");
}

#[test]
fn a_square_and_a_disc_glow_alike_beside_their_edges() {
    let sq = glow(picture(|x, y| if (x - C as f64).abs() < 32.0 && (y - C as f64).abs() < 32.0 { 1.0 } else { 0.0 }), 33.0);
    let disc = glow(picture(|x, y| if (x - C as f64).hypot(y - C as f64) < 100.0 { 1.0 } else { 0.0 }), 33.0);
    // Measured 0.493 / 0.501 at 8 px and 0.187 / 0.195 at 32 px outside the edge.
    for (d, sq_want, disc_want) in [(8, 0.493, 0.501), (32, 0.187, 0.195)] {
        near(at(&sq, C + 32 + d), sq_want, 0.03, &format!("64 px square, {d} px out"));
        near(at(&disc, C + 100 + d), disc_want, 0.03, &format!("200 px disc, {d} px out"));
    }
}

#[test]
fn spread_10_ends_the_glow_sooner() {
    let sq = glow(picture(|x, y| if (x - C as f64).abs() < 32.0 && (y - C as f64).abs() < 32.0 { 1.0 } else { 0.0 }), 10.0);
    // Measured 0.234 at 8 px, 0.079 at 16 px and nothing at 32 px outside the edge.
    near(at(&sq, C + 32 + 8), 0.234, 0.04, "8 px out");
    near(at(&sq, C + 32 + 16), 0.079, 0.04, "16 px out");
    near(at(&sq, C + 32 + 32), 0.003, 0.02, "32 px out");
}

/// Review: a NaN Exposure or Threshold Smooth (an expression's result) left the whole layer NaN;
/// a non-finite Exposure is 0 (no glow) and a non-finite Threshold Smooth is 0 (hard gate).
#[test]
fn non_finite_parameters_leave_finite_pixels() {
    let s = find("ec.stylize.peakglow").expect("Peak Glow is registered");
    for (k, v) in [("exposure", f64::NAN), ("thresholdSmooth", f64::NAN), ("exposure", f64::INFINITY)] {
        let mut params = Params { values: s.params.iter().map(|p| (p.id.to_string(), p.default.clone())).collect() };
        params.values.insert("radius".into(), Value::Scalar(40.0));
        params.values.insert("threshold".into(), Value::Scalar(50.0));
        params.values.insert(k.into(), Value::Scalar(v));
        let img = picture(|x, y| if (x - C as f64).abs() < 8.0 && (y - C as f64).abs() < 8.0 { 1.0 } else { 0.3 });
        let ctx = EffectCtx { params: &params, time: 0.0, layer_size: [N as f64, N as f64], seed: 1, adjustment: true, env: Default::default() };
        let out = (s.render)(&ctx, Buf { img, offset: [0.0, 0.0], scale: 1.0, draw_scale: 1.0 }).img;
        assert!(out.data.iter().all(|p| p.iter().all(|c| c.is_finite())), "{k} = {v}: non-finite pixels");
    }
}

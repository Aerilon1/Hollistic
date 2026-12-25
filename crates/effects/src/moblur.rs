//! sub-frame weighting for Pixel Motion Blur over AI frames.
//!
//! When the layer plays footage with Frame Blending ▸ AI, Pixel Motion Blur's samples inside the
//! shutter window are AI in-between frames, and they are combined with a weight curve and,
//! optionally, in linear light (the frame engine's motion blur: light adds up linearly, so a
//! bright highlight smears like a long exposure instead of greying out):
//!
//! - **Equal**: every sample counts the same (a box shutter).
//! - **Gaussian**: a bell centred on the frame (σ = a quarter of the window): a soft, symmetric
//!   trail.
//! - **Pyramid**: a triangle peaking at the centre.
//! - **Ascending** / **Descending**: weights growing (falling) through the window, so the trail
//!   fades in behind (ahead of) the subject.
//!
//! The window is Pixel Motion Blur's own: Shutter Angle / 360 of a frame, centred on the frame
//! time, Shutter Samples evenly spaced from its start to its end ([`shutter_times`]).

use effectcraft_color::{linear_to_srgb, srgb_to_linear};
use effectcraft_raster::Image;
use rayon::prelude::*;

use crate::EffectCtx;

/// The weight curves, in popup order.
pub const WEIGHTS: [&str; 5] = ["Equal", "Gaussian", "Pyramid", "Ascending", "Descending"];

/// A weight curve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Weights {
    Equal,
    GaussianSym,
    Pyramid,
    Ascending,
    Descending,
}

impl Weights {
    /// Popup choice `i` ([`WEIGHTS`]); out of range: Equal.
    pub fn from_index(i: u32) -> Weights {
        match i {
            1 => Weights::GaussianSym,
            2 => Weights::Pyramid,
            3 => Weights::Ascending,
            4 => Weights::Descending,
            _ => Weights::Equal,
        }
    }
}

/// Pixel Motion Blur (`ctx`) weights its samples here: its layer plays AI
/// frames and AI Frames Weights / Linear Light change the result. Equal weights without linear
/// light are the plain mean, rendered as before (also on the GPU): projects saved before these
/// parameters existed render unchanged.
pub fn applies(ctx: &EffectCtx) -> bool {
    (Weights::from_index(ctx.params.e("aiWeights")) != Weights::Equal || linear(ctx)) && ctx.env.host.is_some_and(|h| h.ai_frames())
}

/// Blend in linear light: AI Frames Linear Light on (missing, as in an
/// instance saved before it existed: off) and the working space not linear already.
pub fn linear(ctx: &EffectCtx) -> bool {
    ctx.params.b("aiLinear") && !ctx.env.working_linear
}

/// `n` weights of `mode` for samples evenly spaced through the window, summing to 1.
pub fn weights(mode: Weights, n: usize) -> Vec<f64> {
    if n == 0 {
        return vec![];
    }
    if n == 1 {
        return vec![1.0];
    }
    let last = (n - 1) as f64;
    let raw: Vec<f64> = (0..n)
        .map(|i| {
            let i = i as f64;
            // Position in the window, −1 (start) … 1 (end).
            let u = 2.0 * i / last - 1.0;
            match mode {
                Weights::Equal => 1.0,
                Weights::GaussianSym => (-0.5 * (u / 0.5).powi(2)).exp(),
                Weights::Pyramid => 1.0 - u.abs() * last / (last + 2.0),
                Weights::Ascending => i + 1.0,
                Weights::Descending => last - i + 1.0,
            }
        })
        .collect();
    let sum: f64 = raw.iter().sum();
    raw.into_iter().map(|w| w / sum).collect()
}

/// Pixel Motion Blur's sample times (layer seconds): `n` samples over a shutter of `angle`
/// degrees at `fps`, centred on `t`.
pub fn shutter_times(t: f64, fps: f64, angle: f64, n: usize) -> Vec<f64> {
    let span = angle.clamp(0.0, 720.0) / 360.0 / fps.max(1e-9);
    (0..n).map(|i| t - span * 0.5 + if n > 1 { span * i as f64 / (n - 1) as f64 } else { span * 0.5 }).collect()
}

/// `frames` (premultiplied, the same size) combined with `weights`; `linear`: in linear light
/// (straight colour through the sRGB transfer, alpha weighted as it is).
pub fn blend(frames: &[Image], weights: &[f64], linear: bool) -> Image {
    let Some(first) = frames.first() else { return Image::default() };
    let (w, h) = (first.width, first.height);
    let mut out = Image::new(w, h);
    let ws: Vec<f32> = weights.iter().map(|v| *v as f32).collect();
    out.data.par_iter_mut().enumerate().for_each(|(i, o)| {
        let mut acc = [0.0f32; 4];
        for (f, k) in frames.iter().zip(&ws) {
            let Some(p) = f.data.get(i) else { continue };
            if linear {
                // Premultiplied linear: straight colour decoded, multiplied by alpha again.
                let a = p[3];
                // Through a table (`to_linear`): this runs per sample, channel and pixel.
                let lin = |c: f32| if a > 1e-6 { to_linear(c / a) * a } else { 0.0 };
                acc[0] += lin(p[0]) * k;
                acc[1] += lin(p[1]) * k;
                acc[2] += lin(p[2]) * k;
                acc[3] += a * k;
            } else {
                for c in 0..4 {
                    acc[c] += p[c] * k;
                }
            }
        }
        if linear {
            let a = acc[3];
            let enc = |c: f32| if a > 1e-6 { to_srgb(c / a) * a } else { 0.0 };
            *o = [enc(acc[0]), enc(acc[1]), enc(acc[2]), a];
        } else {
            *o = acc;
        }
    });
    out
}

/// Intervals of the sRGB transfer tables ([`to_linear`], [`to_srgb`]).
const LUT_N: usize = 4096;

/// The sRGB transfer's curved parts sampled at `LUT_N + 1` points: decoding by the
/// encoded value, encoding by the square root of the linear value (the curve is steep near 0).
struct Luts {
    decode: Vec<f32>,
    encode: Vec<f32>,
}

fn luts() -> &'static Luts {
    static L: std::sync::OnceLock<Luts> = std::sync::OnceLock::new();
    L.get_or_init(|| {
        let at = |i: usize| i as f64 / LUT_N as f64;
        Luts {
            decode: (0..=LUT_N).map(|i| ((at(i) + 0.055) / 1.055).powf(2.4) as f32).collect(),
            encode: (0..=LUT_N).map(|i| (1.055 * (at(i) * at(i)).powf(1.0 / 2.4) - 0.055) as f32).collect(),
        }
    })
}

/// `table` at `x` in 0..=1, interpolated; `None` outside the table.
fn lookup(table: &[f32], x: f32) -> Option<f32> {
    let p = x * LUT_N as f32;
    let i = (p as usize).min(LUT_N - 1);
    let (a, b) = (*table.get(i)?, *table.get(i + 1)?);
    Some(a + (b - a) * (p - i as f32))
}

/// [`srgb_to_linear`] within about 1e-7 (the curved part from the table; the straight
/// part and values outside 0..1, such as super-whites, exactly).
fn to_linear(v: f32) -> f32 {
    if v > 0.04045 && v <= 1.0 { lookup(&luts().decode, v).unwrap_or_else(|| srgb_to_linear(v)) } else { srgb_to_linear(v) }
}

/// [`linear_to_srgb`] within about 1e-7, as [`to_linear`].
fn to_srgb(v: f32) -> f32 {
    if v > 0.003_130_8 && v <= 1.0 { lookup(&luts().encode, v.sqrt()).unwrap_or_else(|| linear_to_srgb(v)) } else { linear_to_srgb(v) }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The tables match the exact transfer closely, everywhere in 0..1 and beyond.
    #[test]
    fn transfer_tables_match_the_exact_curves() {
        let (mut dmax, mut emax) = (0.0f32, 0.0f32);
        for i in -2000..=1_200_000 {
            let v = i as f32 / 1_000_000.0;
            dmax = dmax.max((to_linear(v) - srgb_to_linear(v)).abs());
            emax = emax.max((to_srgb(v) - linear_to_srgb(v)).abs());
        }
        assert!(dmax < 5e-7 && emax < 5e-7, "decode {dmax}, encode {emax}");
        for v in [-0.5, 0.0, 0.04045, 0.003_130_8, 1.0, 1.5, 40.0] {
            assert_eq!(to_linear(v), srgb_to_linear(v), "{v}");
        }
        assert_eq!(to_srgb(1.5), linear_to_srgb(1.5));
        // NaN goes the exact way too.
        assert!(to_linear(f32::NAN).is_nan() && to_srgb(f32::NAN) == linear_to_srgb(f32::NAN));
    }

    /// Blending in linear light through the tables gives what the exact curves gave.
    #[test]
    fn linear_blend_matches_the_exact_transfer() {
        let frame = |k: u32| {
            let mut img = Image::new(37, 23);
            for (i, p) in img.data.iter_mut().enumerate() {
                let x = ((i as u32).wrapping_mul(2_654_435_761).wrapping_add(k * 97) % 10_007) as f32 / 10_007.0;
                let a = if i % 7 == 0 { 0.0 } else { 0.25 + 0.75 * ((i % 5) as f32 / 4.0) };
                *p = [x * a, (1.0 - x) * a, (x * 1.3 % 1.0) * a, a];
            }
            img
        };
        let frames: Vec<Image> = (0..16).map(frame).collect();
        let w = weights(Weights::GaussianSym, 16);
        let got = blend(&frames, &w, true);
        let ws: Vec<f32> = w.iter().map(|v| *v as f32).collect();
        for (i, o) in got.data.iter().enumerate() {
            let mut acc = [0.0f32; 4];
            for (f, k) in frames.iter().zip(&ws) {
                let p = f.data[i];
                let a = p[3];
                for c in 0..3 {
                    acc[c] += if a > 1e-6 { srgb_to_linear(p[c] / a) * a } else { 0.0 } * k;
                }
                acc[3] += a * k;
            }
            let a = acc[3];
            for c in 0..3 {
                let want = if a > 1e-6 { linear_to_srgb(acc[c] / a) * a } else { 0.0 };
                assert!((o[c] - want).abs() < 2e-6, "pixel {i} channel {c}: {} vs {want}", o[c]);
            }
            assert_eq!(o[3], a);
        }
    }

    const ALL: [Weights; 5] = [Weights::Equal, Weights::GaussianSym, Weights::Pyramid, Weights::Ascending, Weights::Descending];

    #[test]
    fn weights_sum_to_one() {
        for mode in ALL {
            for n in 1..=64 {
                let w = weights(mode, n);
                assert_eq!(w.len(), n);
                assert!((w.iter().sum::<f64>() - 1.0).abs() < 1e-12, "{mode:?} {n}");
                assert!(w.iter().all(|v| *v > 0.0), "{mode:?} {n}: every sample counts");
            }
        }
        assert!(weights(Weights::Pyramid, 0).is_empty());
    }

    #[test]
    fn modes_differ_as_expected() {
        let n = 9;
        let eq = weights(Weights::Equal, n);
        assert!(eq.iter().all(|v| (v - 1.0 / 9.0).abs() < 1e-12));
        for mode in [Weights::GaussianSym, Weights::Pyramid] {
            let w = weights(mode, n);
            // Symmetric, peaking at the centre, falling outwards.
            for i in 0..n {
                assert!((w[i] - w[n - 1 - i]).abs() < 1e-12, "{mode:?}");
            }
            for i in 0..n / 2 {
                assert!(w[i] < w[i + 1], "{mode:?} rises to the centre");
            }
            assert!(w[n / 2] > eq[n / 2]);
        }
        // The bell is narrower than the triangle: less at the ends.
        assert!(weights(Weights::GaussianSym, n)[0] < weights(Weights::Pyramid, n)[0]);
        let up = weights(Weights::Ascending, n);
        let down = weights(Weights::Descending, n);
        for i in 0..n - 1 {
            assert!(up[i] < up[i + 1] && down[i] > down[i + 1]);
            assert!((up[i] - down[n - 1 - i]).abs() < 1e-12, "mirror images");
        }
        assert_eq!(Weights::from_index(3), Weights::Ascending);
        assert_eq!(Weights::from_index(99), Weights::Equal);
        assert_eq!(WEIGHTS.len(), ALL.len());
    }

    #[test]
    fn the_shutter_window_is_centred_and_spans_the_angle() {
        // 180° at 24 fps: half a frame (1/48 s) centred on t.
        let t = shutter_times(1.0, 24.0, 180.0, 5);
        assert!((t[0] - (1.0 - 1.0 / 96.0)).abs() < 1e-12 && (t[4] - (1.0 + 1.0 / 96.0)).abs() < 1e-12);
        assert!((t[2] - 1.0).abs() < 1e-12);
        // 360°: a whole frame; 0°: every sample at t; one sample: at t.
        let t = shutter_times(0.5, 25.0, 360.0, 3);
        assert!((t[2] - t[0] - 0.04).abs() < 1e-12);
        assert!(shutter_times(0.5, 25.0, 0.0, 4).iter().all(|v| (v - 0.5).abs() < 1e-12));
        assert_eq!(shutter_times(0.5, 25.0, 180.0, 1), [0.5]);
        // The angle is limited to 720°.
        let t = shutter_times(0.0, 10.0, 5000.0, 2);
        assert!((t[1] - t[0] - 0.2).abs() < 1e-12);
    }

    #[test]
    fn linear_light_blends_brighter_than_encoded_values() {
        let black = Image::filled(2, 2, [0.0, 0.0, 0.0, 1.0]);
        let white = Image::filled(2, 2, [1.0, 1.0, 1.0, 1.0]);
        let w = [0.5, 0.5];
        let enc = blend(&[black.clone(), white.clone()], &w, false);
        let lin = blend(&[black.clone(), white.clone()], &w, true);
        assert!((enc.data[0][0] - 0.5).abs() < 1e-6);
        // Half the light: linear_to_srgb(0.5) ≈ 0.735.
        assert!((lin.data[0][0] - linear_to_srgb(0.5)).abs() < 1e-5, "{}", lin.data[0][0]);
        assert_eq!(lin.data[0][3], 1.0);
        // Alpha averages; transparent samples add no colour.
        let clear = Image::filled(2, 2, [0.0; 4]);
        let half = blend(&[clear, white.clone()], &w, true);
        assert!((half.data[0][3] - 0.5).abs() < 1e-6 && (half.data[0][0] - 0.5).abs() < 1e-5, "{:?}", half.data[0]);
        // Equal frames stay the frame either way.
        let grey = Image::filled(2, 2, [0.3, 0.4, 0.5, 1.0]);
        let same = blend(&[grey.clone(), grey.clone(), grey.clone()], &weights(Weights::Pyramid, 3), true);
        for (a, b) in same.data[0].iter().zip(grey.data[0]) {
            assert!((a - b).abs() < 1e-5);
        }
    }
}

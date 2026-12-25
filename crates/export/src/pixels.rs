//! True 10-bit export. A frame reaches its encoder as [`Pixels`]: 8-bit RGBA for
//! 8-bit targets (exactly the bytes [`crate::Cx::pixels`] always made) or 16-bit RGBA for the
//! encoders that keep more than 8 bits (HEVC Main10, AV1 10-bit, NVENC P010, ProRes), so a 16 or
//! 32 bpc gradient no longer goes through an 8-bit stage on its way to a 10-bit file.
//!
//! The 16-bit rules mirror the 8-bit ones (`Image::to_rgba8` / `to_rgba8_over`, the
//! premultiplied and alpha-matte rules in `pipeline.rs`) with `65535` in place of `255`, and the
//! BT.709 limited-range converters mirror `rgba_to_yuv420_bits` (`hevc_av1.rs`) and
//! `rgba_to_yuv_10` (`encode.rs`) with `v / 65535` in place of `v / 255`.

use effectcraft_project::render_queue::{AlphaMode, Channels};
use effectcraft_raster::Image;
use rayon::prelude::*;

use crate::{ExportError, Result};

/// One output frame for an encoder: straight-alpha RGBA, 8 or 16 bits per sample.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Pixels {
    Rgba8(Vec<u8>),
    Rgba16(Vec<u16>),
    /// Already the software H.264 encoder's 8-bit 4:2:0 planes, converted on the
    /// frame workers (`encode::Convert`).
    Yuv420 {
        y: Vec<u8>,
        u: Vec<u8>,
        v: Vec<u8>,
    },
    /// Already NVENC's host picture (NV12 / P010), converted on the frame workers.
    SemiPlanar(Vec<u8>),
}

impl Pixels {
    pub(crate) fn as_rgba8(&self) -> Option<&[u8]> {
        match self {
            Pixels::Rgba8(v) => Some(v),
            _ => None,
        }
    }

    pub(crate) fn as_rgba16(&self) -> Option<&[u16]> {
        match self {
            Pixels::Rgba16(v) => Some(v),
            _ => None,
        }
    }

    /// The 8-bit samples, or the error of an 8-bit-only encoder handed a 16-bit frame (the
    /// writers only make 16-bit frames for encoders whose `wants_deep` is true).
    pub(crate) fn eight(&self) -> Result<&[u8]> {
        self.as_rgba8().ok_or_else(|| ExportError::Encode("expected 8-bit pixels".into()))
    }
}

/// An 8 or 16-bit unorm sample (the NVENC converter is generic over it).
pub(crate) trait Sample: Copy + Send + Sync {
    /// The sample as 0–1, with the 8-bit converters' exact arithmetic for `u8` (`v / 255`).
    fn unit(self) -> f32;
}

impl Sample for u8 {
    #[inline(always)]
    fn unit(self) -> f32 {
        effectcraft_raster::yuv::UNIT8[self as usize]
    }
}

impl Sample for u16 {
    fn unit(self) -> f32 {
        self as f32 / 65535.0
    }
}

/// `v` (0–1) as a 16-bit unorm sample.
fn unorm16(v: f32) -> u16 {
    (v.clamp(0.0, 1.0) * 65535.0 + 0.5) as u16
}

/// 16-bit RGBA of the requested channels (the 16-bit twin of `Cx::pixels` before its fit): RGB
/// over the comp background (opaque), RGB + Alpha straight or premultiplied, or the alpha matte.
pub(crate) fn to_rgba16(img: &Image, background: [f32; 3], channels: Channels, alpha_mode: AlphaMode) -> Vec<u16> {
    let mut out = vec![0u16; img.data.len() * 4];
    out.par_chunks_mut(4).zip(img.data.par_iter()).for_each(|(o, p)| {
        let a = p[3].clamp(0.0, 1.0);
        match channels {
            Channels::Rgb => {
                let k = 1.0 - a;
                for c in 0..3 {
                    o[c] = unorm16(p[c] + background[c] * k);
                }
                o[3] = 65535;
            }
            Channels::Rgba => {
                match alpha_mode {
                    AlphaMode::Straight => {
                        let inv = if a > 0.0 { 1.0 / p[3] } else { 0.0 };
                        for c in 0..3 {
                            o[c] = unorm16(p[c] * inv);
                        }
                    }
                    AlphaMode::Premultiplied => {
                        for c in 0..3 {
                            o[c] = (p[c].clamp(0.0, a) * 65535.0 + 0.5) as u16;
                        }
                    }
                }
                o[3] = (a * 65535.0 + 0.5) as u16;
            }
            Channels::Alpha => {
                let m = (a * 65535.0 + 0.5) as u16;
                o.copy_from_slice(&[m, m, m, 65535]);
            }
        }
    });
    out
}

/// BT.709 limited-range 4:2:0 planes at `bits` from 16-bit RGBA (2×2 chroma average; alpha
/// ignored): `rgba_to_yuv420_bits` from `v / 65535`. Chroma planes are `ceil(w/2)` × `ceil(h/2)`.
pub(crate) fn rgba16_to_yuv420_bits(rgba: &[u16], w: usize, h: usize, bits: u8, y: &mut Vec<u16>, u: &mut Vec<u16>, v: &mut Vec<u16>) {
    let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
    let scale = (1u32 << bits.saturating_sub(8)) as f32;
    let (lo, hi) = (scale, 254.0 * scale + (scale - 1.0));
    y.resize(w * h, 0);
    u.resize(cw * ch, 0);
    v.resize(cw * ch, 0);
    if w == 0 || h == 0 {
        return;
    }
    y.par_chunks_mut(w * 2).zip(u.par_chunks_mut(cw).zip(v.par_chunks_mut(cw))).enumerate().for_each_init(
        || vec![(0f32, 0f32, 0f32); cw],
        |acc, (cy, (yr, (ur, vr)))| {
            let rows = yr.len() / w;
            acc.fill((0.0, 0.0, 0.0));
            for dy in 0..rows {
                let Some(src) = rgba.get((cy * 2 + dy) * w * 4..(cy * 2 + dy + 1) * w * 4) else { return };
                for (x, s) in src.as_chunks::<4>().0.iter().enumerate() {
                    let (r, g, b) = (s[0] as f32 / 65535.0, s[1] as f32 / 65535.0, s[2] as f32 / 65535.0);
                    let l = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                    yr[dy * w + x] = effectcraft_raster::yuv::round_pos((16.0 + 219.0 * l) * scale).clamp(lo, hi) as u16;
                    let a = &mut acc[x / 2];
                    a.0 += (b - l) / 1.8556;
                    a.1 += (r - l) / 1.5748;
                    a.2 += 1.0;
                }
            }
            for (cx, a) in acc.iter().enumerate() {
                ur[cx] = effectcraft_raster::yuv::round_pos((128.0 + 224.0 * a.0 / a.2) * scale).clamp(lo, hi) as u16;
                vr[cx] = effectcraft_raster::yuv::round_pos((128.0 + 224.0 * a.1 / a.2) * scale).clamp(lo, hi) as u16;
            }
        },
    );
}

/// BT.709 limited-range 10-bit 4:2:2 (horizontal chroma average) or 4:4:4 from 16-bit RGBA:
/// ProRes's `rgba_to_yuv_10` from `v / 65535`.
pub(crate) fn rgba16_to_yuv_10(rgba: &[u16], w: usize, h: usize, full_chroma: bool, y: &mut [u16], cb: &mut [u16], cr: &mut [u16]) {
    let cw = if full_chroma { w } else { w.div_ceil(2) };
    if w == 0 || h == 0 {
        return;
    }
    let yuv = |s: &[u16; 4]| {
        let (r, g, b) = (s[0] as f32 / 65535.0, s[1] as f32 / 65535.0, s[2] as f32 / 65535.0);
        let l = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        (effectcraft_raster::yuv::round_pos(64.0 + 876.0 * l).clamp(4.0, 1019.0) as u16, (b - l) / 1.8556, (r - l) / 1.5748)
    };
    y.par_chunks_mut(w).zip(cb.par_chunks_mut(cw).zip(cr.par_chunks_mut(cw))).enumerate().for_each(|(row, (yr, (cbr, crr)))| {
        let Some(src) = rgba.get(row * w * 4..(row + 1) * w * 4) else { return };
        let px = src.as_chunks::<4>().0;
        let out_c = cw.min(cbr.len()).min(crr.len());
        if full_chroma {
            for ((s, yo), (cbo, cro)) in px.iter().zip(yr.iter_mut()).zip(cbr[..out_c].iter_mut().zip(crr[..out_c].iter_mut())) {
                let (yy, u, v) = yuv(s);
                *yo = yy;
                *cbo = effectcraft_raster::yuv::round_pos(512.0 + 896.0 * u).clamp(4.0, 1019.0) as u16;
                *cro = effectcraft_raster::yuv::round_pos(512.0 + 896.0 * v).clamp(4.0, 1019.0) as u16;
            }
        } else {
            for cx in 0..out_c {
                let a = cx * 2;
                let (Some(sa), Some(ya)) = (px.get(a), yr.get_mut(a)) else { break };
                let (yy0, u0, v0) = yuv(sa);
                *ya = yy0;
                let (u1, v1) = if let (Some(sb), Some(yb)) = (px.get(a + 1), yr.get_mut(a + 1)) {
                    let (yy1, u1, v1) = yuv(sb);
                    *yb = yy1;
                    (u1, v1)
                } else {
                    (u0, v0)
                };
                cbr[cx] = effectcraft_raster::yuv::round_pos(512.0 + 896.0 * ((u0 + u1) * 0.5)).clamp(4.0, 1019.0) as u16;
                crr[cx] = effectcraft_raster::yuv::round_pos(512.0 + 896.0 * ((v0 + v1) * 0.5)).clamp(4.0, 1019.0) as u16;
            }
        }
    });
}

/// A 16-bit alpha sample as a 10-bit one (rounded).
pub(crate) fn alpha16_to_10(a: u16) -> u16 {
    ((a as u32 * 1023 + 32767) / 65535) as u16
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;
    use crate::encode::VideoEncoder;
    use effectcraft_project::render_queue::{CodecProfile, OutputFormat, OutputModule, RateControlMode};
    use effectcraft_time::FrameRate;

    /// A deterministic pseudo-random float in `-0.1..1.2` (outside 0–1 too: clamping is part of
    /// the rules).
    fn rnd(state: &mut u64) -> f32 {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*state >> 40) as f32 / (1u64 << 24) as f32) * 1.3 - 0.1
    }

    /// The 8-bit rules of `Cx::pixels` (before its fit).
    fn rgba8(img: &Image, bg: [f32; 3], channels: Channels, mode: AlphaMode) -> Vec<u8> {
        match channels {
            Channels::Rgb => img.to_rgba8_over(bg),
            Channels::Rgba => match mode {
                AlphaMode::Straight => img.to_rgba8(),
                AlphaMode::Premultiplied => img
                    .data
                    .iter()
                    .flat_map(|p| {
                        let a = p[3].clamp(0.0, 1.0);
                        [0, 1, 2].map(|c| (p[c].clamp(0.0, a) * 255.0 + 0.5) as u8).into_iter().chain([(a * 255.0 + 0.5) as u8])
                    })
                    .collect(),
            },
            Channels::Alpha => img
                .data
                .iter()
                .flat_map(|p| {
                    let a = (p[3].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    [a, a, a, 255]
                })
                .collect(),
        }
    }

    const RULES: [(Channels, AlphaMode); 4] = [
        (Channels::Rgb, AlphaMode::Straight),
        (Channels::Rgba, AlphaMode::Straight),
        (Channels::Rgba, AlphaMode::Premultiplied),
        (Channels::Alpha, AlphaMode::Straight),
    ];

    #[test]
    fn rgba16_matches_rgba8_after_rounding() {
        let mut s = 7u64;
        let mut img = Image::new(64, 64);
        for p in img.data.iter_mut() {
            let a = rnd(&mut s).clamp(0.0, 1.0);
            // Premultiplied colour (the renderer's), sometimes brighter than its alpha.
            *p = [rnd(&mut s) * a.max(0.05), rnd(&mut s) * a, rnd(&mut s), a];
        }
        img.data[0] = [0.3, 0.2, 0.1, 0.0];
        let bg = [0.1, 0.5, 0.9];
        for (channels, mode) in RULES {
            let eight = rgba8(&img, bg, channels, mode);
            let deep = to_rgba16(&img, bg, channels, mode);
            assert_eq!(eight.len(), deep.len());
            // `(v16 + 128) / 257` is exactly the 8-bit rounding on reals; in f32 a value within
            // rounding error of a half step may land on either side, so allow a rare ±1.
            let mut off = 0;
            for (i, (e, d)) in eight.iter().zip(&deep).enumerate() {
                let back = ((*d as u32 + 128) / 257) as u8;
                assert!(back.abs_diff(*e) <= 1, "{channels:?} {mode:?} sample {i}: {back} vs {e}");
                off += usize::from(back != *e);
            }
            assert!(off * 1000 <= eight.len(), "{channels:?} {mode:?}: {off} of {} samples differ", eight.len());
        }
    }

    #[test]
    fn rgba16_keeps_steps_rgba8_loses() {
        let mut img = Image::new(1024, 1);
        for (x, p) in img.data.iter_mut().enumerate() {
            let v = x as f32 / 1023.0;
            *p = [v, v, v, 1.0];
        }
        let deep = to_rgba16(&img, [0.0; 3], Channels::Rgb, AlphaMode::Straight);
        let eight = rgba8(&img, [0.0; 3], Channels::Rgb, AlphaMode::Straight);
        let d: std::collections::BTreeSet<u16> = deep.chunks(4).map(|p| p[0]).collect();
        let e: std::collections::BTreeSet<u8> = eight.chunks(4).map(|p| p[0]).collect();
        assert_eq!(d.len(), 1024);
        assert!(e.len() <= 256, "{}", e.len());
    }

    /// A 2×2-tiled frame of u8 samples and the same frame as u16 (`v × 257`).
    fn frame_pair(w: usize, h: usize) -> (Vec<u8>, Vec<u16>) {
        let mut s = 11u64;
        let eight: Vec<u8> = (0..w * h * 4).map(|_| (rnd(&mut s).clamp(0.0, 1.0) * 255.0) as u8).collect();
        let deep = eight.iter().map(|&v| v as u16 * 257).collect();
        (eight, deep)
    }

    #[test]
    fn ten_bit_planes_from_16_bit_match_the_u8_ones_on_8_bit_input() {
        for (w, h) in [(2, 2), (7, 5), (16, 9)] {
            let (eight, deep) = frame_pair(w, h);
            for bits in [8u8, 10] {
                let (mut y8, mut u8_, mut v8) = (vec![], vec![], vec![]);
                crate::hevc_av1::rgba_to_yuv420_bits(&eight, w, h, bits, &mut y8, &mut u8_, &mut v8);
                let (mut y, mut u, mut v) = (vec![], vec![], vec![]);
                rgba16_to_yuv420_bits(&deep, w, h, bits, &mut y, &mut u, &mut v);
                for (a, b) in [(&y8, &y), (&u8_, &u), (&v8, &v)] {
                    assert_eq!(a.len(), b.len());
                    assert!(a.iter().zip(b.iter()).all(|(a, b)| a.abs_diff(*b) <= 1), "{w}x{h} at {bits} bits: {a:?} vs {b:?}");
                }
            }
            for full in [false, true] {
                let cw = if full { w } else { w.div_ceil(2) };
                let planes = || (vec![0u16; w * h], vec![0u16; cw * h], vec![0u16; cw * h]);
                let (mut y8, mut cb8, mut cr8) = planes();
                let (mut y, mut cb, mut cr) = planes();
                crate::encode::rgba_to_yuv_10(&eight, w, h, full, &mut y8, &mut cb8, &mut cr8);
                rgba16_to_yuv_10(&deep, w, h, full, &mut y, &mut cb, &mut cr);
                for (a, b) in [(&y8, &y), (&cb8, &cb), (&cr8, &cr)] {
                    assert!(a.iter().zip(b.iter()).all(|(a, b)| a.abs_diff(*b) <= 1), "ProRes {w}x{h} 444 {full}");
                }
            }
        }
        for a in [0u8, 1, 127, 128, 254, 255] {
            assert_eq!(alpha16_to_10(a as u16 * 257), ((a as u32 * 1023 + 127) / 255) as u16, "alpha {a}");
        }
    }

    #[test]
    fn deep_planes_have_more_than_256_luma_codes() {
        let (w, h) = (1024, 2);
        let mut img = Image::new(w as u32, h as u32);
        for (i, p) in img.data.iter_mut().enumerate() {
            let v = (i % w) as f32 / (w - 1) as f32;
            *p = [v, v, v, v];
        }
        let deep = to_rgba16(&img, [0.0; 3], Channels::Rgb, AlphaMode::Straight);
        let (mut y, mut u, mut v) = (vec![], vec![], vec![]);
        rgba16_to_yuv420_bits(&deep, w, h, 10, &mut y, &mut u, &mut v);
        let codes: std::collections::BTreeSet<u16> = y.iter().copied().collect();
        assert!(codes.len() > 800, "{} luma codes from a 1024-step ramp", codes.len());
        let (mut y, mut cb, mut cr) = (vec![0u16; w * h], vec![0u16; w * h / 2], vec![0u16; w * h / 2]);
        rgba16_to_yuv_10(&deep, w, h, false, &mut y, &mut cb, &mut cr);
        let codes: std::collections::BTreeSet<u16> = y.iter().copied().collect();
        assert!(codes.len() > 800, "ProRes: {} luma codes", codes.len());
        let alpha = to_rgba16(&img, [0.0; 3], Channels::Rgba, AlphaMode::Straight);
        let codes: std::collections::BTreeSet<u16> = alpha.chunks(4).map(|p| alpha16_to_10(p[3])).collect();
        assert!(codes.len() > 1000, "ProRes alpha: {} codes", codes.len());
    }

    #[test]
    fn eight_bit_only_encoders_refuse_deep_pixels() {
        assert!(Pixels::Rgba16(vec![0; 4]).eight().is_err());
        assert_eq!(Pixels::Rgba8(vec![1, 2, 3, 4]).eight().unwrap(), &[1, 2, 3, 4]);
        let mut raw = crate::uncompressed::Raw::new(1, 1, true).unwrap();
        assert!(!raw.wants_deep());
        assert!(raw.encode(&Pixels::Rgba16(vec![0; 4]), 0).is_err());
    }

    fn module(format: OutputFormat, profile: CodecProfile) -> OutputModule {
        let mut om = OutputModule::for_format(format);
        om.codec.profile = profile;
        om.codec.rate_control = RateControlMode::Quality;
        om.codec.quality = 90;
        om
    }

    /// The 8-bit HEVC / AV1 encoders still take the 8-bit converter's planes: their packets
    /// equal an encoder fed `rgba_to_yuv420_bits` directly (the code in earlier versions), so 8-bit
    /// exports don't change.
    #[test]
    fn main_8_bit_output_is_byte_identical() {
        let (w, h) = (64usize, 48usize);
        let rate = FrameRate::new(24, 1);
        let frames: Vec<Vec<u8>> = (0..3).map(|k| frame_pair(w, h).0.iter().map(|v| v.wrapping_add(k * 9)).collect()).collect();
        let planes = |rgba: &[u8]| {
            let (mut y, mut u, mut v) = (vec![], vec![], vec![]);
            crate::hevc_av1::rgba_to_yuv420_bits(rgba, w, h, 8, &mut y, &mut u, &mut v);
            (y, u, v)
        };

        let om = module(OutputFormat::Hevc, CodecProfile::Main);
        // upstream's encoders take the colour codes; the old encoder gets the same.
        let codes = crate::encode::Codes { primaries: 1, transfer: 1, matrix: 1 };
        let mut ours = crate::hevc_av1::Hevc::new(w as u32, h as u32, rate, &om, codes).unwrap();
        assert!(!ours.wants_deep());
        let mut cfg = crate::hevc_av1::hevc_config(w as u32, h as u32, rate, &om);
        (cfg.colour_primaries, cfg.transfer_characteristics, cfg.matrix_coeffs) = (1, 1, 1);
        let mut old = craft_video::hevc::Encoder::new(cfg).unwrap();
        for (k, f) in frames.iter().enumerate() {
            let got = ours.encode(&Pixels::Rgba8(f.clone()), k as u64).unwrap();
            let (y, u, v) = planes(f);
            let want = old.encode(&craft_video::hevc::Frame { y: &y, u: &u, v: &v, y_stride: w, uv_stride: w.div_ceil(2) }).unwrap();
            assert_eq!(got.len(), 1);
            assert!(got[0].data == want.data, "HEVC Main frame {k}");
        }

        let om = module(OutputFormat::Av1, CodecProfile::Main);
        let mut ours = crate::hevc_av1::Av1::new(w as u32, h as u32, rate, &om, codes).unwrap();
        assert!(!ours.wants_deep());
        let mut cfg = crate::hevc_av1::av1_config(w as u32, h as u32, rate, &om);
        (cfg.color_primaries, cfg.transfer_characteristics, cfg.matrix_coefficients) = (1, 1, 1);
        let mut old = craft_video::av1::Encoder::new(cfg).unwrap();
        for (k, f) in frames.iter().enumerate() {
            let got = ours.encode(&Pixels::Rgba8(f.clone()), k as u64).unwrap();
            let (y, u, v) = planes(f);
            let want = old.encode(&craft_video::av1::Frame { y: &y, u: &u, v: &v, y_stride: w, uv_stride: w.div_ceil(2) }).unwrap();
            assert_eq!(got.len(), 1);
            assert!(got[0].data == want.data, "AV1 8-bit frame {k}");
        }

        // The 10-bit flavours ask for 16-bit frames.
        let om = module(OutputFormat::Hevc, CodecProfile::Main10);
        assert!(crate::hevc_av1::Hevc::new(w as u32, h as u32, rate, &om, codes).unwrap().wants_deep());
        assert!(crate::hevc_av1::Av1::new(w as u32, h as u32, rate, &om, codes).unwrap().wants_deep());
    }
}

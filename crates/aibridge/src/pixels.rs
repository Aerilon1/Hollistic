//! Frame transport format between the app and the ML worker's frame engine
//! (`interp`): float16, row-major H × W × C, straight (unpremultiplied) colour, channel 4 =
//! alpha. Opaque frames travel as 3 channels.

use effectcraft_raster::Image;
use half::f16;
use rayon::prelude::*;

/// Every pixel is opaque (alpha ≥ 0.999).
pub fn opaque(img: &Image) -> bool {
    img.data.par_iter().all(|p| p[3] >= 0.999)
}

/// [`opaque`] and a 64-bit digest of every value of the frame, in one
/// parallel pass (about the cost of [`opaque`] alone: the pass is memory-bound). The digest
/// names the content: frames that differ anywhere get different digests (barring a 64-bit
/// collision), so a frame the ML worker keeps under it is never a stale or a different frame.
pub fn scan(img: &Image) -> (bool, u64) {
    const CHUNK: usize = 4096;
    img.data
        .par_chunks(CHUNK)
        .enumerate()
        .map(|(i, px)| {
            let mut h = (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x6a09_e667_f3bc_c909;
            let mut opaque = true;
            for p in px {
                opaque &= p[3] >= 0.999;
                for v in p {
                    h = (h.rotate_left(23) ^ u64::from(v.to_bits())).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                }
            }
            (opaque, mix(h))
        })
        .reduce(|| (true, 0), |a, b| (a.0 && b.0, a.1.wrapping_add(b.1)))
}

/// A 64-bit finaliser (splitmix64): every input bit affects every output bit.
fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Premultiplied RGBA → straight float16 with `c` (3 or 4) channels, little-endian bytes.
pub fn encode(img: &Image, c: usize) -> Vec<u8> {
    let mut out = vec![0u8; img.data.len() * c * 2];
    out.par_chunks_mut(c * 2).zip(img.data.par_iter()).for_each(|(o, p)| {
        let a = p[3];
        let k = if a > 1e-6 && a < 0.999 { 1.0 / a } else { 1.0 };
        for (i, v) in [p[0] * k, p[1] * k, p[2] * k, a].iter().take(c).enumerate() {
            if let Some(d) = o.get_mut(i * 2..i * 2 + 2) {
                d.copy_from_slice(&f16::from_f32(*v).to_le_bytes());
            }
        }
    });
    out
}

/// [`encode`]'s inverse: `None` when `bytes` is not a `w` × `h` × `c` frame.
pub fn decode(bytes: &[u8], w: u32, h: u32, c: usize) -> Option<Image> {
    let n = w as usize * h as usize;
    if !(c == 3 || c == 4) || bytes.len() != n * c * 2 {
        return None;
    }
    let mut img = Image::new(w, h);
    img.data.par_iter_mut().zip(bytes.par_chunks(c * 2)).for_each(|(p, b)| {
        let v = |i: usize| b.get(i * 2..i * 2 + 2).map_or(0.0, |s| f16::from_le_bytes([s[0], s[1]]).to_f32());
        let a = if c == 4 { v(3).clamp(0.0, 1.0) } else { 1.0 };
        *p = [v(0) * a, v(1) * a, v(2) * a, a];
    });
    Some(img)
}

/// An unsigned 16-bit frame (`upscale`'s output: straight colour, 0..65535 =
/// 0..1, `c` = 3 or 4 channels, little-endian) as a premultiplied image; `None` when `bytes` is
/// not a `w` × `h` × `c` frame.
pub fn decode_u16(bytes: &[u8], w: u32, h: u32, c: usize) -> Option<Image> {
    let n = w as usize * h as usize;
    if !(c == 3 || c == 4) || bytes.len() != n * c * 2 {
        return None;
    }
    const K: f32 = 1.0 / 65535.0;
    let mut img = Image::new(w, h);
    let rows = (w as usize).max(1);
    img.data.par_chunks_mut(rows).zip(bytes.par_chunks(rows * c * 2)).for_each(|(row, b)| {
        let v = |i: usize| b.get(i * 2..i * 2 + 2).map_or(0.0, |s| f32::from(u16::from_le_bytes([s[0], s[1]])) * K);
        for (x, p) in row.iter_mut().enumerate() {
            let i = x * c;
            let a = if c == 4 { v(i + 3) } else { 1.0 };
            *p = [v(i) * a, v(i + 1) * a, v(i + 2) * a, a];
        }
    });
    Some(img)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn img(alpha: f32) -> Image {
        let mut im = Image::new(5, 3);
        for (i, p) in im.data.iter_mut().enumerate() {
            let v = i as f32 / 15.0;
            *p = [v * alpha, (1.0 - v) * alpha, 0.25 * alpha, alpha];
        }
        im
    }

    #[test]
    fn opaque_frames_round_trip_through_three_channels() {
        let a = img(1.0);
        assert!(opaque(&a));
        let b = decode(&encode(&a, 3), 5, 3, 3).unwrap();
        for (p, q) in a.data.iter().zip(&b.data) {
            for c in 0..4 {
                assert!((p[c] - q[c]).abs() < 1e-3, "{p:?} {q:?}");
            }
        }
    }

    #[test]
    fn alpha_travels_straight_and_comes_back_premultiplied() {
        let a = img(0.5);
        assert!(!opaque(&a));
        let bytes = encode(&a, 4);
        // Straight colour on the wire: the first pixel's green is 1.0, not 0.5.
        assert!((f16::from_le_bytes([bytes[2], bytes[3]]).to_f32() - 1.0).abs() < 1e-3);
        let b = decode(&bytes, 5, 3, 4).unwrap();
        for (p, q) in a.data.iter().zip(&b.data) {
            for c in 0..4 {
                assert!((p[c] - q[c]).abs() < 2e-3, "{p:?} {q:?}");
            }
        }
    }

    /// The scan agrees with `opaque` and its digest follows every value,
    /// whatever the pixel's position or the chunk it falls in.
    #[test]
    fn the_scan_finds_opacity_and_digests_every_value() {
        let mut big = Image::new(97, 101);
        for (i, p) in big.data.iter_mut().enumerate() {
            *p = [(i % 7) as f32 * 0.1, 0.5, 0.25, 1.0];
        }
        let (opaque_big, d) = scan(&big);
        assert!(opaque_big && opaque(&big));
        assert_eq!(scan(&big.clone()).1, d);
        for i in [0, 4095, 4096, 4097, big.data.len() - 1] {
            for c in 0..4 {
                let mut e = big.clone();
                e.data[i][c] = -e.data[i][c] - 1.0;
                assert_ne!(scan(&e).1, d, "pixel {i} channel {c}");
            }
        }
        // Two pixels swapped: another frame.
        let mut s = big.clone();
        s.data.swap(3, 5000);
        assert_ne!(scan(&s).1, d);
        let (o, _) = scan(&img(0.5));
        assert!(!o && !opaque(&img(0.5)));
        assert_eq!(scan(&Image::new(0, 0)), (true, 0));
    }

    /// u16 frames come back premultiplied, exact to 1/65535.
    #[test]
    fn u16_frames_decode_premultiplied() {
        let px = |v: [u16; 4], c: usize| v[..c].iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let rgb: Vec<u8> = [[65535u16, 0, 32768, 0], [0, 65535, 0, 0]].iter().flat_map(|p| px(*p, 3)).collect();
        let img = decode_u16(&rgb, 2, 1, 3).unwrap();
        assert_eq!(img.data[0][0], 1.0);
        assert!((img.data[0][2] - 0.5).abs() < 1e-4 && img.data[1] == [0.0, 1.0, 0.0, 1.0]);
        let rgba: Vec<u8> = px([65535, 32768, 0, 32768], 4);
        let img = decode_u16(&rgba, 1, 1, 4).unwrap();
        assert!((img.data[0][0] - 0.5).abs() < 1e-4 && (img.data[0][1] - 0.25).abs() < 1e-4 && (img.data[0][3] - 0.5).abs() < 1e-4);
        assert!(decode_u16(&rgba, 1, 1, 3).is_none() && decode_u16(&rgba, 2, 1, 4).is_none());
    }

    #[test]
    fn wrong_sizes_are_rejected() {
        assert!(decode(&[0; 10], 5, 3, 3).is_none());
        assert!(decode(&encode(&img(1.0), 3), 5, 3, 2).is_none());
    }
}

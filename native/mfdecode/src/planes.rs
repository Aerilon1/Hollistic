//! Semi-planar decoder surfaces (NV12, P010) to planar 4:2:0 planes, cropped to the picture the
//! bitstream says to show. Pure code: it is tested on every platform.

use crate::{Crop, Planes};

/// Planar Y, U, V planes of `crop` from a semi-planar surface: `rows` luma rows `pitch` bytes
/// apart, then the interleaved U/V plane starting at `pitch * rows` (half as many rows). `bits` 8
/// reads NV12 (one byte a sample); 9–16 read P010 / P016 (two little-endian bytes, the value in the
/// high bits), returned in the low bits of `u16`.
pub(crate) fn from_semi_planar(src: &[u8], pitch: usize, rows: usize, crop: Crop, bits: u32) -> Result<Planes, String> {
    let deep = bits > 8;
    let bytes = if deep { 2 } else { 1 };
    let (x, y, w, h) = (crop.x as usize, crop.y as usize, crop.width as usize, crop.height as usize);
    if w == 0 || h == 0 || x % 2 != 0 || y % 2 != 0 {
        return Err(format!("Media Foundation: unusable picture window {w}x{h} at {x},{y}"));
    }
    let row = w.checked_mul(bytes).ok_or("Media Foundation: picture too large")?;
    let x_bytes = x * bytes;
    if x_bytes.saturating_add(row) > pitch || y.saturating_add(h) > rows {
        return Err(format!("Media Foundation: the decoded surface (pitch {pitch}, {rows} rows) is smaller than the picture {w}x{h} at {x},{y}"));
    }
    let (cx, cy, cw, ch) = (x / 2, y / 2, w.div_ceil(2), h.div_ceil(2));
    let crow = cw * 2 * bytes;
    let chroma_base = pitch.checked_mul(rows).ok_or("Media Foundation: surface too large")?;
    // The last byte read, computed checked: every offset below stays under it (no overflow).
    let end = (cy + ch - 1)
        .checked_mul(pitch)
        .and_then(|o| o.checked_add(chroma_base))
        .and_then(|o| o.checked_add(cx * 2 * bytes + crow))
        .ok_or("Media Foundation: surface too large")?;
    if end > src.len() {
        return Err("Media Foundation: the decoded surface is shorter than its size says".into());
    }
    let luma = |r: usize| src.get((y + r) * pitch + x_bytes..(y + r) * pitch + x_bytes + row);
    let chroma = |r: usize| {
        let start = chroma_base + (cy + r) * pitch + cx * 2 * bytes;
        src.get(start..start + crow)
    };
    let short = || "Media Foundation: the decoded surface is shorter than its size says".to_string();
    if deep {
        let shift = 16 - bits.min(16);
        let mut yp = Vec::with_capacity(w * h);
        for r in 0..h {
            let s = luma(r).ok_or_else(short)?;
            yp.extend(s.as_chunks::<2>().0.iter().map(|&p| u16::from_le_bytes(p) >> shift));
        }
        let (mut u, mut v) = (Vec::with_capacity(cw * ch), Vec::with_capacity(cw * ch));
        for r in 0..ch {
            let s = chroma(r).ok_or_else(short)?;
            for &[a, b, c, d] in s.as_chunks::<4>().0 {
                u.push(u16::from_le_bytes([a, b]) >> shift);
                v.push(u16::from_le_bytes([c, d]) >> shift);
            }
        }
        Ok(Planes::U16([yp, u, v]))
    } else {
        let mut yp = Vec::with_capacity(w * h);
        for r in 0..h {
            yp.extend_from_slice(luma(r).ok_or_else(short)?);
        }
        let (mut u, mut v) = (Vec::with_capacity(cw * ch), Vec::with_capacity(cw * ch));
        for r in 0..ch {
            let s = chroma(r).ok_or_else(short)?;
            for &[a, b] in s.as_chunks::<2>().0 {
                u.push(a);
                v.push(b);
            }
        }
        Ok(Planes::U8([yp, u, v]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A 6x4 NV12 surface (pitch 8, 4 rows) whose samples say where they are.
    fn nv12() -> Vec<u8> {
        let mut s = vec![0u8; 8 * 4 + 8 * 2];
        for r in 0..4 {
            for c in 0..8 {
                s[r * 8 + c] = (r * 10 + c) as u8;
            }
        }
        for r in 0..2 {
            for c in 0..4 {
                s[32 + r * 8 + c * 2] = (100 + r * 10 + c) as u8;
                s[32 + r * 8 + c * 2 + 1] = (200 + r * 10 + c) as u8;
            }
        }
        s
    }

    #[test]
    fn nv12_is_cropped_and_deinterleaved() {
        let p = from_semi_planar(&nv12(), 8, 4, Crop { x: 2, y: 2, width: 4, height: 2 }, 8).unwrap();
        let Planes::U8([y, u, v]) = p else { panic!("8-bit") };
        assert_eq!(y, [22, 23, 24, 25, 32, 33, 34, 35]);
        assert_eq!(u, [111, 112]);
        assert_eq!(v, [211, 212]);
    }

    /// An odd width keeps the last chroma column (it covers the last luma column).
    #[test]
    fn odd_sizes_keep_the_last_chroma_sample() {
        let p = from_semi_planar(&nv12(), 8, 4, Crop { x: 0, y: 0, width: 5, height: 3 }, 8).unwrap();
        let Planes::U8([y, u, v]) = p else { panic!("8-bit") };
        assert_eq!(y.len(), 15);
        assert_eq!(u, [100, 101, 102, 110, 111, 112]);
        assert_eq!(v.len(), 6);
    }

    #[test]
    fn p010_values_come_back_in_the_low_bits() {
        // 2x2 luma, one U/V pair; pitch 4 bytes.
        let mut s = Vec::new();
        for v in [1023u16, 0, 512, 64, 300, 700] {
            s.extend_from_slice(&(v << 6).to_le_bytes());
        }
        let p = from_semi_planar(&s, 4, 2, Crop { x: 0, y: 0, width: 2, height: 2 }, 10).unwrap();
        let Planes::U16([y, u, v]) = p else { panic!("10-bit") };
        assert_eq!(y, [1023, 0, 512, 64]);
        assert_eq!((u, v), (vec![300], vec![700]));
    }

    /// A surface smaller than the picture, or a short buffer, is an error, not a panic.
    #[test]
    fn short_surfaces_are_errors() {
        let s = nv12();
        assert!(from_semi_planar(&s, 8, 4, Crop { x: 0, y: 0, width: 10, height: 4 }, 8).is_err());
        assert!(from_semi_planar(&s, 8, 4, Crop { x: 0, y: 2, width: 4, height: 4 }, 8).is_err());
        assert!(from_semi_planar(&s[..40], 8, 4, Crop { x: 0, y: 0, width: 8, height: 4 }, 8).is_err());
        assert!(from_semi_planar(&s, 8, 4, Crop { x: 1, y: 0, width: 4, height: 4 }, 8).is_err());
        assert!(from_semi_planar(&[], usize::MAX, usize::MAX, Crop { x: 0, y: 0, width: 4, height: 4 }, 8).is_err());
    }
}

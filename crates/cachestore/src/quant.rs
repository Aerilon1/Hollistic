//! Compact sample encodings for cache payloads (little-endian).
//!
//! - f16 for embeddings, flow fields and model intermediates: values past ±65504 saturate, NaN
//!   becomes 0, relative error ≤ 2⁻¹¹ for normal values.
//! - u16 for 0..1 data such as depth: clamped and rounded, error ≤ 1/131070.
//! - u8 for 0..1 masks and thumbnails: error ≤ 1/510.
//!
//! Processed audio stays f32 (D-S6): f16 isn't lossless for an exported mix.

use half::f16;

/// The largest finite f16.
const F16_MAX: f32 = 65504.0;

pub fn f16_encode(values: &[f32]) -> Vec<u8> {
    let mut out = vec![0u8; values.len() * 2];
    let _ = f16_encode_into(values, &mut out);
    out
}

/// Encode `values` into `out` as little-endian f16 bytes (`out.len() == values.len() * 2`).
pub fn f16_encode_into(values: &[f32], out: &mut [u8]) -> bool {
    if Some(out.len()) != values.len().checked_mul(2) {
        return false;
    }
    let (dst, _) = out.as_chunks_mut::<2>();
    for (&v, slot) in values.iter().zip(dst) {
        let v = if v.is_nan() { 0.0 } else { v.clamp(-F16_MAX, F16_MAX) };
        *slot = f16::from_f32(v).to_le_bytes();
    }
    true
}

/// Encode `values` into `out` as little-endian f16 bytes while rounding `values` in place to the
/// decoded f16 values (`out.len() == values.len() * 2`).
pub fn f16_encode_round_into(values: &mut [f32], out: &mut [u8]) -> bool {
    if Some(out.len()) != values.len().checked_mul(2) {
        return false;
    }
    let (dst, _) = out.as_chunks_mut::<2>();
    for (v, slot) in values.iter_mut().zip(dst) {
        let clamped = if v.is_nan() { 0.0 } else { v.clamp(-F16_MAX, F16_MAX) };
        let h = f16::from_f32(clamped);
        *slot = h.to_le_bytes();
        *v = h.to_f32();
    }
    true
}

/// `None` for an odd byte length (a truncated buffer).
pub fn f16_decode(bytes: &[u8]) -> Option<Vec<f32>> {
    if !bytes.len().is_multiple_of(2) {
        return None;
    }
    let mut out = vec![0.0f32; bytes.len() / 2];
    f16_decode_into(bytes, &mut out).then_some(out)
}

/// Decode little-endian f16 `bytes` directly into `out` (`bytes.len() == out.len() * 2`).
pub fn f16_decode_into(bytes: &[u8], out: &mut [f32]) -> bool {
    if Some(bytes.len()) != out.len().checked_mul(2) {
        return false;
    }
    let (src, _) = bytes.as_chunks::<2>();
    for (&c, dst) in src.iter().zip(out) {
        *dst = f16::from_le_bytes(c).to_f32();
    }
    true
}

fn unit(v: f32) -> f64 {
    if v.is_nan() { 0.0 } else { f64::from(v.clamp(0.0, 1.0)) }
}

/// 0..1 values (clamped; NaN is 0) as u16, rounded to the nearest of 65536 steps.
pub fn u16_encode_unit(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 2);
    for &v in values {
        let q = (unit(v) * 65535.0).round() as u16;
        out.extend_from_slice(&q.to_le_bytes());
    }
    out
}

/// `None` for an odd byte length (a truncated buffer).
pub fn u16_decode_unit(bytes: &[u8]) -> Option<Vec<f32>> {
    if !bytes.len().is_multiple_of(2) {
        return None;
    }
    Some(bytes.as_chunks::<2>().0.iter().map(|&c| (f64::from(u16::from_le_bytes(c)) / 65535.0) as f32).collect())
}

/// 0..1 values (clamped; NaN is 0) as u8, rounded to the nearest of 256 steps.
pub fn u8_encode_unit(values: &[f32]) -> Vec<u8> {
    values.iter().map(|&v| (unit(v) * 255.0).round() as u8).collect()
}

pub fn u8_decode_unit(bytes: &[u8]) -> Vec<f32> {
    bytes.iter().map(|&b| (f64::from(b) / 255.0) as f32).collect()
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
    use super::*;

    /// Values spread over 0..1 including both ends and many in-between rounding points.
    fn unit_values() -> Vec<f32> {
        let mut v: Vec<f32> = (0..=20_000).map(|i| i as f32 / 20_000.0).collect();
        v.extend((0..1000).map(|i| (i as f32 + 0.5) / 65535.0));
        v.extend((0..255).map(|i| (i as f32 + 0.5) / 255.0));
        v
    }

    #[test]
    fn f16_relative_error_and_small_integers() {
        // Normal f16 values span 2^-14 .. 65504.
        let mut x = 6.2e-5f32;
        let mut values = vec![];
        while x < 65000.0 {
            values.push(x);
            values.push(-x);
            x *= 1.000_37;
        }
        let back = f16_decode(&f16_encode(&values)).unwrap();
        assert_eq!(back.len(), values.len());
        for (a, b) in values.iter().zip(&back) {
            let rel = ((f64::from(*a) - f64::from(*b)) / f64::from(*a)).abs();
            assert!(rel <= 1.0 / 2048.0, "{a} -> {b}: {rel}");
        }
        let ints: Vec<f32> = (-2048..=2048).map(|i| i as f32).collect();
        assert_eq!(f16_decode(&f16_encode(&ints)).unwrap(), ints);
    }

    #[test]
    fn f16_saturates_and_maps_nan_to_zero() {
        let back = f16_decode(&f16_encode(&[1e9, -1e9, f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 65504.0])).unwrap();
        assert_eq!(back, [65504.0, -65504.0, 65504.0, -65504.0, 0.0, 65504.0]);
        assert!(back.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn u16_and_u8_errors() {
        let v = unit_values();
        let back = u16_decode_unit(&u16_encode_unit(&v)).unwrap();
        // The bound itself is exact (computed in f64); the slack covers the decoded value's f32
        // rounding (≤ 2^-25).
        for (a, b) in v.iter().zip(&back) {
            assert!((f64::from(*a) - f64::from(*b)).abs() <= 1.0 / 131_070.0 + 1e-7, "{a} -> {b}");
        }
        let back = u8_decode_unit(&u8_encode_unit(&v));
        for (a, b) in v.iter().zip(&back) {
            assert!((f64::from(*a) - f64::from(*b)).abs() <= 1.0 / 510.0 + 1e-7, "{a} -> {b}");
        }
        assert_eq!(u16_decode_unit(&u16_encode_unit(&[0.0, 1.0])).unwrap(), [0.0, 1.0]);
        assert_eq!(u8_decode_unit(&u8_encode_unit(&[0.0, 1.0])), [0.0, 1.0]);
    }

    #[test]
    fn unit_encodings_clamp_and_map_nan_to_zero() {
        let odd = [-0.5, 1.5, f32::NAN, f32::INFINITY, f32::NEG_INFINITY];
        assert_eq!(u16_decode_unit(&u16_encode_unit(&odd)).unwrap(), [0.0, 1.0, 0.0, 1.0, 0.0]);
        assert_eq!(u8_decode_unit(&u8_encode_unit(&odd)), [0.0, 1.0, 0.0, 1.0, 0.0]);
    }

    #[test]
    fn truncated_buffers_are_none() {
        let e = f16_encode(&[1.0, 2.0, 3.0]);
        assert_eq!(f16_decode(&e[..5]), None);
        assert_eq!(f16_decode(&e[..4]).unwrap(), [1.0, 2.0]);
        let e = u16_encode_unit(&[0.25, 0.5]);
        assert_eq!(u16_decode_unit(&e[..3]), None);
        assert_eq!(f16_decode(&[]), Some(vec![]));
        assert_eq!(u16_decode_unit(&[]), Some(vec![]));
    }

    #[test]
    fn f16_into_helpers_match_allocating_round_trip() {
        let input = [0.0f32, 0.123456, -0.75, 1e9, -1e9, f32::NAN, f32::INFINITY, 65504.0];
        let want_bytes = f16_encode(&input);
        let want_vals = f16_decode(&want_bytes).unwrap();
        let mut buf = input;
        let mut out_bytes = vec![0u8; input.len() * 2];
        assert!(f16_encode_round_into(&mut buf, &mut out_bytes));
        assert_eq!(out_bytes, want_bytes);
        assert_eq!(buf, want_vals.as_slice());
        let mut decoded = vec![0.0f32; input.len()];
        assert!(f16_decode_into(&out_bytes, &mut decoded));
        assert_eq!(decoded, want_vals);
        assert!(!f16_encode_into(&input, &mut out_bytes[..2]));
        assert!(!f16_encode_round_into(&mut buf, &mut out_bytes[..2]));
        assert!(!f16_decode_into(&out_bytes[..3], &mut decoded));
    }
}

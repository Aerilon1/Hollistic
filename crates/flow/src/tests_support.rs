//! Test helpers: a smooth multi-octave value-noise texture that can be sampled anywhere, so a
//! moved frame is exact (no resampling of the test input).

use effectcraft_raster::Image;
use effectcraft_track::Plane;

fn hash(i: i64, j: i64, o: u64) -> f64 {
    let mut v = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (j as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F) ^ o.wrapping_mul(0x1656_67B1_9E37_79F9);
    v ^= v >> 29;
    v = v.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    v ^= v >> 32;
    (v % 10_000) as f64 / 10_000.0
}

fn value_noise(x: f64, y: f64, period: f64, o: u64) -> f64 {
    let (fx, fy) = (x / period, y / period);
    let (i, j) = (fx.floor(), fy.floor());
    let (tx, ty) = (fx - i, fy - j);
    let s = |t: f64| t * t * (3.0 - 2.0 * t);
    let (sx, sy) = (s(tx), s(ty));
    let (i, j) = (i as i64, j as i64);
    let a = hash(i, j, o) + (hash(i + 1, j, o) - hash(i, j, o)) * sx;
    let b = hash(i, j + 1, o) + (hash(i + 1, j + 1, o) - hash(i, j + 1, o)) * sx;
    a + (b - a) * sy
}

/// Smooth texture in 0.1..0.9 with features from 8 to 256 px.
pub fn texture(x: f64, y: f64) -> f32 {
    let mut v = 0.0;
    let mut amp = 0.5;
    let mut norm = 0.0;
    for (k, period) in [256.0, 128.0, 64.0, 32.0, 16.0, 8.0].into_iter().enumerate() {
        v += amp * value_noise(x, y, period, k as u64);
        norm += amp;
        amp *= 0.7;
    }
    (0.1 + 0.8 * v / norm) as f32
}

/// A one-channel plane of `f` at pixel centres.
pub fn luma_plane(w: usize, h: usize, f: impl Fn(f64, f64) -> f32) -> Plane {
    let mut p = Plane::new(w, h, 1);
    for y in 0..h {
        for x in 0..w {
            p.data[y * w + x] = f(x as f64 + 0.5, y as f64 + 0.5);
        }
    }
    p
}

/// An opaque grey image of `f` at pixel centres.
pub fn grey(w: u32, h: u32, f: impl Fn(f64, f64) -> f32) -> Image {
    let mut img = Image::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let v = f(x as f64 + 0.5, y as f64 + 0.5);
            img.set(x, y, [v, v, v, 1.0]);
        }
    }
    img
}

/// Mean end-point error of `v` against a constant `d`, `border` px in from the edges.
pub fn epe_const(v: &[[f32; 2]], w: usize, h: usize, d: [f32; 2], border: usize) -> f64 {
    let (mut s, mut n) = (0.0f64, 0usize);
    for y in border..h.saturating_sub(border) {
        for x in border..w.saturating_sub(border) {
            let e = v[y * w + x];
            s += ((e[0] - d[0]) as f64).hypot((e[1] - d[1]) as f64);
            n += 1;
        }
    }
    s / n.max(1) as f64
}

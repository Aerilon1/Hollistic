//! The plane helpers the cutout and matte models share (they came with the depth
//! models, which Hollistic removed).

use rayon::prelude::*;

/// A `w × h` plane resized to `ow × oh` bilinearly (pixel centres aligned, edges clamped),
/// each value mapped by `f`.
pub fn resize_bilinear(src: &[f32], (w, h): (usize, usize), (ow, oh): (usize, usize), f: impl Fn(f32) -> f32 + Sync) -> Vec<f32> {
    let mut out = vec![0f32; ow * oh];
    if w == 0 || h == 0 {
        return out;
    }
    let (sx, sy) = (w as f32 / ow.max(1) as f32, h as f32 / oh.max(1) as f32);
    let at = |x: usize, y: usize| src.get(y.min(h - 1) * w + x.min(w - 1)).copied().unwrap_or(0.0);
    out.par_chunks_mut(ow.max(1)).enumerate().for_each(|(y, row)| {
        let fy = ((y as f32 + 0.5) * sy - 0.5).max(0.0);
        let (y0, ty) = (fy.floor() as usize, fy - fy.floor());
        for (x, o) in row.iter_mut().enumerate() {
            let fx = ((x as f32 + 0.5) * sx - 0.5).max(0.0);
            let (x0, tx) = (fx.floor() as usize, fx - fx.floor());
            let top = at(x0, y0) * (1.0 - tx) + at(x0 + 1, y0) * tx;
            let bot = at(x0, y0 + 1) * (1.0 - tx) + at(x0 + 1, y0 + 1) * tx;
            *o = f(top * (1.0 - ty) + bot * ty);
        }
    });
    out
}

/// A sample as the models were trained on it: 0..1 (HDR highlights and
/// negative wide-gamut values clamped, non-finite ones 0).
#[inline]
pub fn unit(v: f32) -> f32 {
    if v.is_nan() { 0.0 } else { v.clamp(0.0, 1.0) }
}

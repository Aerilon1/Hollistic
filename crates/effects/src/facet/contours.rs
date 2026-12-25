//! Facet Trace's **Contours** style (vector posterize): flat colour regions with
//! smooth outlines.
//!
//! The ¼-resolution plan input ([`super::plan::Luma`], ×16) is smoothed with an integer box blur
//! (twice, radius from Smoothness), then each output pixel's centre reads it **bilinearly in
//! integers** (weights in 1 / (2g)², exact) and counts the band thresholds below it: Levels bands
//! of luma, or Levels³ colour bands (r, g, b each banded). The band boundaries are the iso-lines
//! of the bilinear field, so the outlines are smooth curves at full resolution, not ¼-res steps.
//! A band is one cell: its colour is the mean of all its pixels from the fixed-point sums
//! ([`super::cells`]), the same on the GPU (`ft_contour_ids` computes the same integers).
//!
//! Every pixel gets exactly one band (the count is a function of the pixel), so regions never
//! overlap or leave holes.

use super::plan::Luma;

pub const MODES: [&str; 2] = ["Luma", "Colour"];
pub const MODE_LUMA: u32 = 0;
pub const MODE_COLOUR: u32 = 1;

/// Largest box radius (plan cells) Smoothness 100 gives.
pub const MAX_RADIUS: u32 = 6;
/// The field's top value (255 × 16).
pub const TOP: u32 = 255 * 16;

/// The smoothed planes `[l, r, g, b]` (×16), `w × h` plan cells of `g` pixels.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Field {
    pub w: u32,
    pub h: u32,
    pub g: u32,
    pub levels: u32,
    pub colour: bool,
    /// Four planes one after the other: luma, red, green, blue.
    pub planes: Vec<u32>,
}

/// Box blur of radius `r` (clamped edges, rounded integer mean) along rows then columns.
fn blur(src: &[u32], w: usize, h: usize, r: usize) -> Vec<u32> {
    if r == 0 || w == 0 || h == 0 {
        return src.to_vec();
    }
    let n = (2 * r + 1) as u32;
    let mut tmp = vec![0u32; w * h];
    for y in 0..h {
        for x in 0..w {
            let s: u32 = (0..2 * r + 1).map(|k| src[y * w + (x + k).saturating_sub(r).min(w - 1)]).sum();
            tmp[y * w + x] = (s + n / 2) / n;
        }
    }
    let mut out = vec![0u32; w * h];
    for y in 0..h {
        for x in 0..w {
            let s: u32 = (0..2 * r + 1).map(|k| tmp[(y + k).saturating_sub(r).min(h - 1) * w + x]).sum();
            out[y * w + x] = (s + n / 2) / n;
        }
    }
    out
}

/// The field of `l` for `levels` bands, `colour` banding and `smoothness` 0..=1.
pub fn field(l: &Luma, levels: u32, colour: bool, smoothness: f64) -> Field {
    let (w, h) = (l.w as usize, l.h as usize);
    let r = (smoothness.clamp(0.0, 1.0) * f64::from(MAX_RADIUS)).round() as usize;
    let mut planes = Vec::with_capacity(4 * w * h);
    for ch in [3usize, 0, 1, 2] {
        let p: Vec<u32> = l.data.iter().map(|c| u32::from(c[ch]) * 16).collect();
        planes.extend(blur(&blur(&p, w, h, r), w, h, r));
    }
    Field { w: l.w, h: l.h, g: l.g.max(1), levels: levels.clamp(2, 16), colour, planes }
}

/// Cells of a field: Levels or Levels³.
pub fn cell_count(f: &Field) -> usize {
    let l = f.levels as usize;
    if f.colour { l * l * l } else { l }
}

/// Threshold `k` (1..levels) in field units.
pub fn threshold(k: u32, levels: u32) -> u32 {
    (k * TOP + levels / 2) / levels.max(1)
}

/// The bilinear numerator (denominator `(2g)²`) of plane `p` at pixel (`x`, `y`)'s centre.
pub fn sample(f: &Field, p: usize, x: u32, y: u32) -> u32 {
    let d = 2 * f.g as i64;
    let axis = |v: u32, n: u32| {
        let num = 2 * i64::from(v) + 1 - f.g as i64;
        let i0 = num.div_euclid(d);
        let fr = num - i0 * d;
        let c0 = i0.clamp(0, i64::from(n) - 1) as usize;
        let c1 = (i0 + 1).clamp(0, i64::from(n) - 1) as usize;
        (c0, c1, fr as u32)
    };
    let (x0, x1, fx) = axis(x, f.w);
    let (y0, y1, fy) = axis(y, f.h);
    let base = p * (f.w * f.h) as usize;
    let at = |cx: usize, cy: usize| f.planes.get(base + cy * f.w as usize + cx).copied().unwrap_or(0);
    let d = d as u32;
    at(x0, y0) * (d - fx) * (d - fy) + at(x1, y0) * fx * (d - fy) + at(x0, y1) * (d - fx) * fy + at(x1, y1) * fx * fy
}

/// The band (0..levels) of a bilinear numerator.
pub fn band(v: u32, f: &Field) -> u32 {
    let d2 = 4 * f.g * f.g;
    (1..f.levels).filter(|&k| v >= threshold(k, f.levels) * d2).count() as u32
}

/// Pixel (`x`, `y`)'s region.
pub fn id_at(f: &Field, x: u32, y: u32) -> u32 {
    if f.colour {
        let b = |p| band(sample(f, p, x, y), f);
        (b(1) * f.levels + b(2)) * f.levels + b(3)
    } else {
        band(sample(f, 0, x, y), f)
    }
}

/// Every pixel's region in a `w × h` buffer.
pub fn ids(f: &Field, w: u32, h: u32) -> Vec<u32> {
    use rayon::prelude::*;
    (0..w * h).into_par_iter().map(|i| id_at(f, i % w, i / w)).collect()
}

#[cfg(test)]
#[path = "contours_tests.rs"]
mod tests;

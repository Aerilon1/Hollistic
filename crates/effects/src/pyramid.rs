//! The CPU twin of the GPU image pyramid (`effectcraft-gpu` `pyramid.rs`, kernels
//! `sig_pyr_down`, `sig_pyr_down_karis` and `sig_pyr_up` in `fx_sig_common.wgsl`).
//!
//! Radiant Glow and Bokeh Blur's large radii blur through a pyramid: each level is
//! half the size of the one before (rounded up, at least 1 × 1), made with a 13-tap filter; the
//! way up adds each level, weighted, to a 3 × 3 tent upsample of the smaller levels. The cost no
//! longer depends on the radius.
//!
//! Both sides do the same arithmetic in `f32`, in the same order, with the same hand-written
//! bilinear sample (the GPU has no sampler in the shared bind group), and both take the size
//! ratios from [`ratio`]. CPU and GPU then agree to float rounding (fused multiply-adds on the
//! GPU), which `pyramid_cpu_matches_gpu` holds to 1e-4.
//!
//! - **Down** ([`down`]): output pixel `(x, y)` of a level sits at `((x + ½)·sx, (y + ½)·sy)` in
//!   the level above (`sx = w_above / w`); 13 bilinear taps around it at ±1 and ±2 texels
//!   ([`DOWN_TAPS`]), weights summing to 1. The first level can be **Karis-weighted**: each tap
//!   weighs `1 / (1 + luma)`, renormalised, so a single very bright pixel (a firefly) can't
//!   flood its neighbourhood; it can also run a per-texel **prepass** first (a threshold folded
//!   into the first level).
//! - **Up** ([`up`]): from the smallest level, `U_n = w_n·L_n` and `U_k = w_k·L_k + tent(U_k+1)`;
//!   the result is `U_1` (half size) or a last tent upsample of it to the source size.
//!
//! Edges repeat (clamped sampling). Pixels are premultiplied RGBA; alpha is filtered like colour.

use effectcraft_raster::{Image, Px};
use rayon::prelude::*;

/// Most levels a pyramid has (a 16 384 px side halves to 1 in 15 steps).
pub const MAX_LEVELS: usize = 16;

/// The 13 down taps: (x, y) offset in texels of the level above and weight. Order matters (the
/// GPU sums in the same order).
pub const DOWN_TAPS: [(f32, f32, f32); 13] = [
    (-2.0, -2.0, 0.03125),
    (0.0, -2.0, 0.0625),
    (2.0, -2.0, 0.03125),
    (-2.0, 0.0, 0.0625),
    (0.0, 0.0, 0.125),
    (2.0, 0.0, 0.0625),
    (-2.0, 2.0, 0.03125),
    (0.0, 2.0, 0.0625),
    (2.0, 2.0, 0.03125),
    (-1.0, -1.0, 0.125),
    (1.0, -1.0, 0.125),
    (-1.0, 1.0, 0.125),
    (1.0, 1.0, 0.125),
];

/// The 3 × 3 tent taps of the upsample (row-major), offsets in texels of the smaller level.
pub const UP_TAPS: [(f32, f32, f32); 9] = [
    (-1.0, -1.0, 0.0625),
    (0.0, -1.0, 0.125),
    (1.0, -1.0, 0.0625),
    (-1.0, 0.0, 0.125),
    (0.0, 0.0, 0.25),
    (1.0, 0.0, 0.125),
    (-1.0, 1.0, 0.0625),
    (0.0, 1.0, 0.125),
    (1.0, 1.0, 0.0625),
];

/// An upper bound on the summed weight of the [`DOWN_TAPS`] that can see one texel of the level
/// above (at most the 4 centre taps and the middle one, 0.125 each; at an even ratio only two):
/// a lone bright pixel on black, Karis-weighted, reaches at most `1 / (1 − KARIS_REACH)` luma in
/// level 1 ([`karis_bound`]).
pub const KARIS_REACH: f32 = 0.625;

/// The most luma a single bright texel on black can give a Karis-weighted level-1 pixel (each
/// tap's weighted value is below 1; the taps that don't see it keep their weight).
pub fn karis_bound() -> f32 {
    1.0 / (1.0 - KARIS_REACH)
}

/// The size of the level below a `w` × `h` one.
pub fn down_size(w: u32, h: u32) -> (u32, u32) {
    (w.div_ceil(2).max(1), h.div_ceil(2).max(1))
}

/// Sizes of levels 1..=`levels` below a `w` × `h` source (fewer when it reaches 1 × 1; none for an
/// empty source).
pub fn level_sizes(w: u32, h: u32, levels: usize) -> Vec<(u32, u32)> {
    let mut out = Vec::new();
    let (mut cw, mut ch) = (w, h);
    if cw == 0 || ch == 0 {
        return out;
    }
    for _ in 0..levels.min(MAX_LEVELS) {
        if cw == 1 && ch == 1 {
            break;
        }
        (cw, ch) = down_size(cw, ch);
        out.push((cw, ch));
    }
    out
}

/// `from / to` as `f32`: the step between pixel centres of a `to`-pixel level read from a
/// `from`-pixel one. GPU kernels get this value as a uniform, so both sides use the same number.
pub fn ratio(from: u32, to: u32) -> f32 {
    from as f32 / to.max(1) as f32
}

/// Rec. 709 luma of premultiplied colour, negatives counted as 0 (the Karis weight).
pub fn luma(p: Px) -> f32 {
    (0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]).max(0.0)
}

/// The texels (x, y), (x + 1, y), (x, y + 1), (x + 1, y + 1) when all four are
/// inside `img` (the bilinear samplers' fast paths: there every edge rule reads them as they are).
#[inline]
pub(crate) fn inside(img: &Image, x: i64, y: i64) -> Option<[Px; 4]> {
    let (w, h) = (i64::from(img.width), i64::from(img.height));
    if x < 0 || y < 0 || x + 1 >= w || y + 1 >= h {
        return None;
    }
    let (i, w) = (usize::try_from(y * w + x).ok()?, img.width as usize);
    let top = img.data.get(i..i + 2)?;
    let bot = img.data.get(i + w..i + w + 2)?;
    Some([top[0], top[1], bot[0], bot[1]])
}

/// Bilinear sample at continuous coordinates (pixel centres at +0.5), edges repeating. The same
/// steps as `sig_bilerp` in `fx_sig_common.wgsl`. `img` must not be empty.
pub fn bilerp(img: &Image, x: f32, y: f32) -> Px {
    let fx = x - 0.5;
    let fy = y - 0.5;
    let x0 = fx.floor();
    let y0 = fy.floor();
    let tx = fx - x0;
    let ty = fy - y0;
    let (xi, yi) = (x0 as i64, y0 as i64);
    let a = img.get_clamped(xi, yi);
    let b = img.get_clamped(xi.saturating_add(1), yi);
    let c = img.get_clamped(xi, yi.saturating_add(1));
    let d = img.get_clamped(xi.saturating_add(1), yi.saturating_add(1));
    let mut o = [0.0; 4];
    for i in 0..4 {
        let top = a[i] + (b[i] - a[i]) * tx;
        let bot = c[i] + (d[i] - c[i]) * tx;
        o[i] = top + (bot - top) * ty;
    }
    o
}

/// [`bilerp`] where the caller knows the 2 × 2 footprint is inside `img`: the
/// same arithmetic without the clamps (a footprint that isn't takes the clamped path).
#[inline]
pub fn bilerp_inside(img: &Image, x: f32, y: f32) -> Px {
    let fx = x - 0.5;
    let fy = y - 0.5;
    let x0 = fx.floor();
    let y0 = fy.floor();
    let tx = fx - x0;
    let ty = fy - y0;
    let Some([a, b, c, d]) = inside(img, x0 as i64, y0 as i64) else { return bilerp(img, x, y) };
    let mut o = [0.0; 4];
    for i in 0..4 {
        let top = a[i] + (b[i] - a[i]) * tx;
        let bot = c[i] + (d[i] - c[i]) * tx;
        o[i] = top + (bot - top) * ty;
    }
    o
}

/// One down pixel (see the module docs). `sx`, `sy` = [`ratio`] of the level above to this one.
pub fn down_px(src: &Image, x: u32, y: u32, sx: f32, sy: f32, karis: bool) -> Px {
    let cx = (x as f32 + 0.5) * sx;
    let cy = (y as f32 + 0.5) * sy;
    let mut acc = [0.0f32; 4];
    let mut wsum = 0.0f32;
    for (ox, oy, w) in DOWN_TAPS {
        let t = bilerp(src, cx + ox, cy + oy);
        let w = if karis { w / (1.0 + luma(t)) } else { w };
        for i in 0..4 {
            acc[i] += t[i] * w;
        }
        wsum += w;
    }
    [acc[0] / wsum, acc[1] / wsum, acc[2] / wsum, acc[3] / wsum]
}

/// One up pixel: `w · src(x, y)` (when `src` is given) plus the tent upsample of `small`.
/// `sx`, `sy` = [`ratio`] of `small` to this level.
pub fn up_px(src: Option<(&Image, f32)>, small: Option<&Image>, x: u32, y: u32, sx: f32, sy: f32) -> Px {
    let mut acc = match src {
        Some((s, w)) => {
            let p = s.get_clamped(x as i64, y as i64);
            [p[0] * w, p[1] * w, p[2] * w, p[3] * w]
        }
        None => [0.0; 4],
    };
    if let Some(small) = small.filter(|s| !s.is_empty()) {
        let u = (x as f32 + 0.5) * sx;
        let v = (y as f32 + 0.5) * sy;
        for (ox, oy, w) in UP_TAPS {
            let t = bilerp(small, u + ox, v + oy);
            for i in 0..4 {
                acc[i] += t[i] * w;
            }
        }
    }
    acc
}

fn build(w: u32, h: u32, f: impl Fn(u32, u32) -> Px + Sync) -> Image {
    let mut out = Image::new(w, h);
    if out.is_empty() {
        return out;
    }
    let row = w as usize;
    out.data.par_chunks_mut(row).enumerate().for_each(|(y, px)| {
        for (x, p) in px.iter_mut().enumerate() {
            *p = f(x as u32, y as u32);
        }
    });
    out
}

/// A per-texel function folded into the first level (a threshold).
pub type Prepass<'a> = &'a (dyn Fn(Px) -> Px + Sync);

/// The down levels 1..=`levels` of `src` (see the module docs): Karis-weighted first level when
/// `karis`, after `prepass` per texel when given. Empty for an empty source.
pub fn down(src: &Image, levels: usize, karis: bool, prepass: Option<Prepass>) -> Vec<Image> {
    let sizes = level_sizes(src.width, src.height, levels);
    let mut out: Vec<Image> = Vec::with_capacity(sizes.len());
    let first = prepass.map(|f| {
        let mut img = src.clone();
        img.data.par_iter_mut().for_each(|p| *p = f(*p));
        img
    });
    for (i, (w, h)) in sizes.into_iter().enumerate() {
        let above = match (i, out.last()) {
            (0, _) => first.as_ref().unwrap_or(src),
            (_, Some(l)) => l,
            (_, None) => break,
        };
        let (sx, sy) = (ratio(above.width, w), ratio(above.height, h));
        let k = karis && i == 0;
        let img = build(w, h, |x, y| down_px(above, x, y, sx, sy, k));
        out.push(img);
    }
    out
}

/// The way up over `levels` (from [`down`]), level `k` weighted by `weights[k − 1]` (1 when
/// missing). `full` = the source size for a last tent upsample to it; `None` returns `U_1` at
/// level 1's size. `None` without levels.
pub fn up(levels: &[Image], weights: &[f32], full: Option<(u32, u32)>) -> Option<Image> {
    let mut acc: Option<Image> = None;
    for (k, level) in levels.iter().enumerate().rev() {
        let w = weights.get(k).copied().unwrap_or(1.0);
        let small = acc.as_ref();
        let (sx, sy) = small.map(|s| (ratio(s.width, level.width), ratio(s.height, level.height))).unwrap_or((0.0, 0.0));
        acc = Some(build(level.width, level.height, |x, y| up_px(Some((level, w)), small, x, y, sx, sy)));
    }
    let u1 = acc?;
    match full {
        Some((w, h)) if w > 0 && h > 0 => {
            let (sx, sy) = (ratio(u1.width, w), ratio(u1.height, h));
            Some(build(w, h, |x, y| up_px(None, Some(&u1), x, y, sx, sy)))
        }
        _ => Some(u1),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn level_sizes_halve_round_up_and_stop_at_one() {
        assert_eq!(level_sizes(8, 5, 10), vec![(4, 3), (2, 2), (1, 1)]);
        assert_eq!(level_sizes(1, 1, 4), vec![]);
        assert_eq!(level_sizes(0, 7, 4), vec![]);
        assert_eq!(level_sizes(3, 5, 1), vec![(2, 3)]);
        assert_eq!(level_sizes(16384, 3, 99).len(), 14);
    }

    #[test]
    fn down_taps_and_up_taps_sum_to_one() {
        assert_eq!(DOWN_TAPS.iter().map(|t| t.2).sum::<f32>(), 1.0);
        assert_eq!(UP_TAPS.iter().map(|t| t.2).sum::<f32>(), 1.0);
    }

    #[test]
    fn a_flat_image_stays_flat() {
        let img = Image::filled(37, 21, [0.25, 0.5, 2.0, 1.0]);
        for karis in [false, true] {
            let levels = down(&img, 6, karis, None);
            for l in &levels {
                for p in &l.data {
                    for (c, want) in p.iter().zip([0.25, 0.5, 2.0, 1.0]) {
                        assert!((c - want).abs() < 1e-5, "{p:?}");
                    }
                }
            }
            let u = up(&levels, &[1.0; 6], Some((37, 21))).expect("levels");
            assert_eq!((u.width, u.height), (37, 21));
            let n = levels.len() as f32;
            assert!(u.data.iter().all(|p| (p[3] - n).abs() < 1e-4), "the sum of {n} weighted flat levels");
        }
    }

    #[test]
    fn karis_tames_a_firefly() {
        let mut img = Image::new(32, 32);
        img.set(13, 14, [1000.0, 1000.0, 1000.0, 1.0]);
        let plain = down(&img, 1, false, None);
        let karis = down(&img, 1, true, None);
        let max = |l: &Image| l.data.iter().map(|p| luma(*p)).fold(0.0f32, f32::max);
        // 1000 / 16, not the > 100 written blind: at a ratio of 2 every tap
        // sits between texels, so the firefly reaches an output pixel through two taps of 0.125
        // that each read it with a bilinear weight of ¼. Still ~20 × the Karis bound.
        assert!(max(&plain[0]) > 60.0, "unweighted, the firefly spreads: {}", max(&plain[0]));
        assert!(max(&karis[0]) <= karis_bound() + 1e-4, "Karis-weighted: {} > {}", max(&karis[0]), karis_bound());
        // Every position of the firefly inside a 2 × 2 cell.
        for (fx, fy) in [(12, 12), (13, 12), (12, 13), (13, 13)] {
            let mut img = Image::new(16, 16);
            img.set(fx, fy, [1000.0, 1000.0, 1000.0, 1.0]);
            let k = down(&img, 1, true, None);
            assert!(max(&k[0]) <= karis_bound() + 1e-4, "firefly at {fx},{fy}: {}", max(&k[0]));
        }
    }

    #[test]
    fn prepass_runs_before_the_first_level() {
        let img = Image::filled(8, 8, [0.3, 0.3, 0.3, 1.0]);
        let zero = |p: Px| if luma(p) < 0.5 { [0.0; 4] } else { p };
        let levels = down(&img, 2, false, Some(&zero));
        assert!(levels.iter().all(|l| l.data.iter().all(|p| *p == [0.0; 4])));
    }

    #[test]
    fn odd_and_tiny_sizes_do_not_panic() {
        for (w, h) in [(1, 1), (3, 5), (1, 9), (0, 0), (0, 4), (2, 1)] {
            let img = Image::filled(w, h, [0.5, 0.5, 0.5, 0.5]);
            let levels = down(&img, 6, true, None);
            let _ = up(&levels, &[0.5, 1.0], Some((w, h)));
            let _ = up(&levels, &[], None);
        }
    }
}

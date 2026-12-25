//! Forward softmax splatting (FLOW §4.2 item 1).
//!
//! Every source pixel moves to `x + t·v(x)` and lands on the four output pixels around it with a
//! bilinear footprint, weighted by `exp(z)` (`z` clamped to ±[`Z_RANGE`], as GMFSS's metric): where
//! several source pixels land on one output pixel the one with the larger `z` (confident, not
//! occluded) wins instead of averaging.
//!
//! **Determinism.** Sums are kept in **fixed point** (`value × weight × 2^20` and
//! `weight × 2^20`, [`FIXED_BITS`]) and added with integer atomics. Integer addition is
//! associative, so the result is the same bits whatever the thread count or order; float atomics
//! or a thread-order-dependent float sum would not be. The GPU splat uses the same
//! quantisation.

use std::sync::atomic::{AtomicI64, Ordering};

use effectcraft_raster::Image;
use rayon::prelude::*;

/// Fixed-point fraction bits of the accumulation.
pub const FIXED_BITS: u32 = 20;
const ONE: f64 = (1u64 << FIXED_BITS) as f64;

/// `z` is clamped to `[−Z_RANGE, Z_RANGE]`.
pub const Z_RANGE: f32 = 10.0;

/// Colour values are clamped to ±this before quantising (keeps a pixel's sum far from `i64`
/// overflow: ≈ 6 M full-weight contributions).
const COLOR_LIMIT: f32 = 64.0;

/// Channels of one accumulated pixel: premultiplied r, g, b, a and the source confidence (each ×
/// weight), the weight, and the coverage (the bilinear footprint alone, no weight).
pub const CHANNELS: usize = 7;
const WEIGHT: usize = 5;
const COVER: usize = 6;

/// The splat weight for a source pixel of confidence `conf` (0..1) and occlusion `occ` (it is
/// hidden in the other frame): `z = 4·conf − 6·occ` (starting values). A non-finite confidence counts as 0.
pub fn splat_z(conf: f32, occ: bool) -> f32 {
    let c = if conf.is_finite() { conf.clamp(0.0, 1.0) } else { 0.0 };
    4.0 * c - if occ { 6.0 } else { 0.0 }
}

/// Warp Fix ▸ In front: the splat z of its region (past any confidence term).
pub const Z_FRONT: f32 = Z_RANGE;
/// Warp Fix ▸ Behind: the splat z of its region.
pub const Z_BEHIND: f32 = -Z_RANGE;

/// A per-pixel splat z that replaces [`splat_z`]'s (Warp Fix ▸ In front / Behind):
/// one plane per side of a pair (`a` on A's grid, `b` on B's), `w x h`; NaN: no override.
#[derive(Clone, Debug, PartialEq)]
pub struct ZOverride {
    pub w: usize,
    pub h: usize,
    pub a: Vec<f32>,
    pub b: Vec<f32>,
}

impl ZOverride {
    /// The planes on a `w x h` grid (nearest sample; the same grid: a copy).
    pub fn scaled_to(&self, w: usize, h: usize) -> ZOverride {
        if (w, h) == (self.w, self.h) || self.w == 0 || self.h == 0 {
            return self.clone();
        }
        let pick = |p: &[f32]| -> Vec<f32> {
            (0..w * h)
                .map(|i| {
                    let x = (((i % w) as f64 + 0.5) * self.w as f64 / w as f64) as usize;
                    let y = (((i / w) as f64 + 0.5) * self.h as f64 / h as f64) as usize;
                    p.get(y.min(self.h - 1) * self.w + x.min(self.w - 1)).copied().unwrap_or(f32::NAN)
                })
                .collect()
        };
        ZOverride { w, h, a: pick(&self.a), b: pick(&self.b) }
    }

    /// `z` with `over`'s values where they are set (planes of another length: unchanged).
    pub fn apply(over: &[f32], z: &mut [f32]) {
        if over.len() != z.len() {
            return;
        }
        for (v, o) in z.iter_mut().zip(over) {
            if o.is_finite() {
                *v = *o;
            }
        }
    }
}

/// Fixed-point sums per output pixel ([`CHANNELS`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Accum {
    pub w: usize,
    pub h: usize,
    pub sums: Vec<[i64; CHANNELS]>,
}

/// One resolved output pixel of an [`Accum`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Splatted {
    /// The weighted mean premultiplied colour.
    pub color: [f32; 4],
    /// The weighted mean source confidence.
    pub conf: f32,
    /// How much of a pixel the footprints cover (1: fully).
    pub cover: f32,
}

impl Accum {
    /// Output pixel `i`: `None` where nothing landed.
    pub fn at(&self, i: usize) -> Option<Splatted> {
        let s = self.sums.get(i)?;
        let wt = s[WEIGHT];
        if wt <= 0 || s[COVER] <= 0 {
            return None;
        }
        let d = wt as f64;
        let c = |k: usize| (s[k] as f64 / d) as f32;
        Some(Splatted { color: [c(0), c(1), c(2), c(3)], conf: c(4), cover: (s[COVER] as f64 / ONE) as f32 })
    }
}

/// Splat `src` (premultiplied) along `field` (one vector per source pixel, pixels of the source
/// grid) scaled by `t`, each pixel weighted by `exp(z)` and carrying `conf`, onto an `out_w ×
/// out_h` grid of the same pixel scale. Malformed input (lengths that don't match the source)
/// gives an empty accumulation (nothing covered).
pub fn splat(src: &Image, field: &[[f32; 2]], t: f32, z: &[f32], conf: &[f32], out_w: usize, out_h: usize) -> Accum {
    splat_skip(src, field, t, z, conf, out_w, out_h, None)
}

/// [`splat`] without the source pixels `skip` marks (the line layer's fill
/// exclusion; a mask of another length is ignored). `None`: exactly [`splat`].
#[allow(clippy::too_many_arguments)]
pub fn splat_skip(src: &Image, field: &[[f32; 2]], t: f32, z: &[f32], conf: &[f32], out_w: usize, out_h: usize, skip: Option<&[bool]>) -> Accum {
    let (w, h) = (src.width as usize, src.height as usize);
    let skip = skip.filter(|s| s.len() == w * h);
    let n = out_w * out_h;
    let acc: Vec<[AtomicI64; CHANNELS]> = (0..n).map(|_| Default::default()).collect();
    let ok = field.len() == w * h && z.len() == w * h && conf.len() == w * h && src.data.len() == w * h;
    if ok && n > 0 && t.is_finite() {
        let td = f64::from(t);
        (0..h).into_par_iter().for_each(|y| {
            for x in 0..w {
                let i = y * w + x;
                if skip.is_some_and(|s| s[i]) {
                    continue;
                }
                let v = field[i];
                let px = x as f64 + 0.5 + td * f64::from(v[0]) - 0.5;
                let py = y as f64 + 0.5 + td * f64::from(v[1]) - 0.5;
                if !px.is_finite() || !py.is_finite() || px <= -1.0 || py <= -1.0 || px >= out_w as f64 || py >= out_h as f64 {
                    continue;
                }
                let zi = if z[i].is_finite() { z[i].clamp(-Z_RANGE, Z_RANGE) } else { -Z_RANGE };
                let e = f64::from(zi).exp();
                let c = src.data[i].map(|v| if v.is_finite() { v.clamp(-COLOR_LIMIT, COLOR_LIMIT) } else { 0.0 });
                let q = if conf[i].is_finite() { conf[i].clamp(0.0, 1.0) } else { 0.0 };
                let (x0, y0) = (px.floor(), py.floor());
                let (tx, ty) = (px - x0, py - y0);
                let (x0, y0) = (x0 as i64, y0 as i64);
                for (dx, dy, f) in [(0, 0, (1.0 - tx) * (1.0 - ty)), (1, 0, tx * (1.0 - ty)), (0, 1, (1.0 - tx) * ty), (1, 1, tx * ty)] {
                    let (ox, oy) = (x0 + dx, y0 + dy);
                    if ox < 0 || oy < 0 || ox >= out_w as i64 || oy >= out_h as i64 {
                        continue;
                    }
                    let wq = (e * f * ONE).round() as i64;
                    let cov = (f * ONE).round() as i64;
                    if wq <= 0 || cov <= 0 {
                        continue;
                    }
                    let Some(cell) = acc.get(oy as usize * out_w + ox as usize) else { continue };
                    let wf = wq as f64;
                    for k in 0..4 {
                        cell[k].fetch_add((f64::from(c[k]) * wf).round() as i64, Ordering::Relaxed);
                    }
                    cell[4].fetch_add((f64::from(q) * wf).round() as i64, Ordering::Relaxed);
                    cell[WEIGHT].fetch_add(wq, Ordering::Relaxed);
                    cell[COVER].fetch_add(cov, Ordering::Relaxed);
                }
            }
        });
    }
    Accum { w: out_w, h: out_h, sums: acc.into_iter().map(|a| a.map(AtomicI64::into_inner)).collect() }
}

/// forward-splat a scalar map (a depth map's nearness: larger is nearer) along
/// `field` scaled by `t` onto the same `w × h` grid (AIE §B3): every value lands on the **one**
/// output pixel its moved centre falls in (no bilinear footprint, no weights) and where several
/// land the **largest** (the nearest surface) is kept, so depth is never averaged across an edge.
/// A max doesn't depend on the order: the result is deterministic. Returns the map (0 where
/// nothing landed) and its coverage; malformed input (lengths that don't match `w × h`, a `t`
/// that isn't a number) covers nothing. Non-finite values and vectors are skipped.
pub fn splat_nearest(depth: &[f32], field: &[[f32; 2]], t: f32, w: usize, h: usize) -> (Vec<f32>, Vec<bool>) {
    let (out, cover, _) = splat_nearest_ranked(depth, field, t, w, h, None);
    (out, cover)
}

/// A [`ZOverride`] plane's order of a pixel: In front 1, Behind −1, none 0.
pub fn z_rank(z: f32) -> i8 {
    if !z.is_finite() || z == 0.0 {
        0
    } else if z > 0.0 {
        1
    } else {
        -1
    }
}

/// [`splat_nearest`] whose collisions are decided by `z` first (a [`ZOverride`]
/// plane on the same grid, Warp Fix ▸ In front / Behind; another length or `None`: no order):
/// the higher [`z_rank`] wins, the larger value breaks a tie. Also returns each output pixel's
/// rank (0 where nothing landed). `None` gives exactly [`splat_nearest`]'s map.
pub fn splat_nearest_ranked(depth: &[f32], field: &[[f32; 2]], t: f32, w: usize, h: usize, z: Option<&[f32]>) -> (Vec<f32>, Vec<bool>, Vec<i8>) {
    let n = w * h;
    let mut out = vec![0.0f32; n];
    let mut cover = vec![false; n];
    let mut ranks = vec![0i8; n];
    if depth.len() != n || field.len() != n || !t.is_finite() {
        return (out, cover, ranks);
    }
    let z = z.filter(|z| z.len() == n);
    let td = f64::from(t);
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let d = depth[i];
            let v = field[i];
            if !d.is_finite() {
                continue;
            }
            let px = x as f64 + 0.5 + td * f64::from(v[0]);
            let py = y as f64 + 0.5 + td * f64::from(v[1]);
            if !px.is_finite() || !py.is_finite() || px < 0.0 || py < 0.0 || px >= w as f64 || py >= h as f64 {
                continue;
            }
            let o = py.floor() as usize * w + px.floor() as usize;
            let r = z.and_then(|z| z.get(i)).map_or(0, |v| z_rank(*v));
            if let (Some(c), Some(slot), Some(rk)) = (cover.get_mut(o), out.get_mut(o), ranks.get_mut(o))
                && (!*c || r > *rk || (r == *rk && d > *slot))
            {
                *slot = d;
                *c = true;
                *rk = r;
            }
        }
    }
    (out, cover, ranks)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests_support::{grey, texture};

    /// Every output value is one of the input values (never a mix), the nearest
    /// wins a collision, and the order of the pixels doesn't matter.
    #[test]
    fn values_are_never_averaged() {
        let (w, h) = (37usize, 23usize);
        let depth: Vec<f32> = (0..w * h).map(|i| ((i * 7919) % 101) as f32 / 100.0).collect();
        let field: Vec<[f32; 2]> = (0..w * h).map(|i| [((i % 9) as f32 - 4.0) * 0.83, ((i % 5) as f32 - 2.0) * 1.37]).collect();
        let (out, cover) = splat_nearest(&depth, &field, 0.6, w, h);
        assert!(cover.iter().filter(|c| **c).count() > w * h / 3);
        for (v, c) in out.iter().zip(&cover) {
            if *c {
                assert!(depth.contains(v), "{v} is an input value");
            } else {
                assert_eq!(*v, 0.0);
            }
        }
        // Two pixels landing on one: the nearer (larger) wins, whichever comes first.
        let (o, c) = splat_nearest(&[0.2, 0.9], &[[1.0, 0.0], [0.0, 0.0]], 1.0, 2, 1);
        assert_eq!((o, c), (vec![0.0, 0.9], vec![false, true]));
        let (o, _) = splat_nearest(&[0.9, 0.2], &[[0.0, 0.0], [-1.0, 0.0]], 1.0, 2, 1);
        assert_eq!(o[0], 0.9);
        // Malformed input covers nothing.
        assert!(!splat_nearest(&[1.0], &[[0.0; 2]; 2], 1.0, 2, 1).1.iter().any(|c| *c));
    }

    /// An In front pixel wins a collision though it is farther, a Behind one loses
    /// though it is nearer; no order (or a plane of another length) is [`splat_nearest`].
    #[test]
    fn the_depth_order_decides_collisions() {
        let (d, f) = ([0.2f32, 0.9], [[1.0f32, 0.0], [0.0, 0.0]]);
        let (o, _, r) = splat_nearest_ranked(&d, &f, 1.0, 2, 1, Some(&[Z_FRONT, f32::NAN]));
        assert_eq!((o[1], r[1]), (0.2, 1), "In front wins");
        let (o, _, r) = splat_nearest_ranked(&d, &f, 1.0, 2, 1, Some(&[f32::NAN, Z_BEHIND]));
        assert_eq!((o[1], r[1]), (0.2, 0), "Behind loses");
        let plain = splat_nearest(&d, &f, 1.0, 2, 1);
        for z in [None, Some(&[Z_FRONT][..])] {
            let (o, c, r) = splat_nearest_ranked(&d, &f, 1.0, 2, 1, z);
            assert_eq!(((o, c), r), (plain.clone(), vec![0, 0]));
        }
    }

    /// A uniform integer translation shifts the map exactly.
    #[test]
    fn an_integer_translation_shifts_the_map() {
        let (w, h) = (30usize, 20usize);
        let depth: Vec<f32> = (0..w * h).map(|i| (i % 97) as f32 / 96.0).collect();
        let field = vec![[4.0f32, -2.0]; w * h];
        let (out, cover) = splat_nearest(&depth, &field, 0.5, w, h);
        for y in 0..h {
            for x in 0..w {
                let (sx, sy) = (x as i64 - 2, y as i64 + 1);
                let i = y * w + x;
                if sx < 0 || sy >= h as i64 {
                    assert!(!cover[i]);
                } else {
                    assert!(cover[i]);
                    assert_eq!(out[i], depth[sy as usize * w + sx as usize]);
                }
            }
        }
    }

    fn pool(n: usize) -> rayon::ThreadPool {
        rayon::ThreadPoolBuilder::new().num_threads(n).build().unwrap()
    }

    #[test]
    fn splat_is_thread_independent() {
        let (w, h) = (97usize, 61usize);
        let img = grey(w as u32, h as u32, texture);
        // A swirl with fractional vectors and colliding targets, varied z.
        let field: Vec<[f32; 2]> = (0..w * h).map(|i| [((i % 13) as f32 - 6.0) * 0.37, ((i % 7) as f32 - 3.0) * 0.81]).collect();
        let z: Vec<f32> = (0..w * h).map(|i| ((i % 11) as f32 - 5.0) * 1.3).collect();
        let conf: Vec<f32> = (0..w * h).map(|i| (i % 5) as f32 / 4.0).collect();
        let one = pool(1).install(|| splat(&img, &field, 0.6, &z, &conf, w, h));
        let eight = pool(8).install(|| splat(&img, &field, 0.6, &z, &conf, w, h));
        assert_eq!(one, eight, "bit-identical on 1 and 8 threads");
        assert!(one.sums.iter().any(|s| s[WEIGHT] > 0));
    }

    /// A uniform translation by an integer vector puts every pixel exactly on another one.
    #[test]
    fn integer_translation_reproduces_the_shift() {
        let (w, h) = (40usize, 30usize);
        let img = grey(w as u32, h as u32, texture);
        let field = vec![[3.0f32, -2.0]; w * h];
        let z = vec![splat_z(1.0, false); w * h];
        let conf = vec![1.0; w * h];
        let acc = splat(&img, &field, 1.0, &z, &conf, w, h);
        let mut covered = 0;
        for y in 0..h {
            for x in 0..w {
                let got = acc.at(y * w + x);
                let (sx, sy) = (x as i64 - 3, y as i64 + 2);
                if sx < 0 || sy >= h as i64 {
                    assert!(got.is_none(), "({x}, {y}) has no source");
                    continue;
                }
                let s = got.unwrap();
                let want = img.data[sy as usize * w + sx as usize];
                for k in 0..4 {
                    assert!((s.color[k] - want[k]).abs() <= 1e-6, "({x}, {y}) {k}: {} vs {}", s.color[k], want[k]);
                }
                assert!((s.cover - 1.0).abs() < 1e-5 && (s.conf - 1.0).abs() < 1e-6);
                covered += 1;
            }
        }
        assert_eq!(covered, (w - 3) * (h - 2));
    }

    /// Where two pixels land on one, the higher z wins (softmax, not an average).
    #[test]
    fn higher_z_wins_a_collision() {
        let mut img = Image::new(2, 1);
        img.data = vec![[1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]];
        let field = vec![[1.0, 0.0], [0.0, 0.0]];
        let acc = splat(&img, &field, 1.0, &[splat_z(1.0, false), splat_z(0.0, true)], &[1.0, 0.0], 2, 1);
        let s = acc.at(1).unwrap();
        assert!(s.color[0] > 0.999 && s.color[2] < 1e-3, "{:?}", s.color);
        assert!(acc.at(0).is_none());
        // Malformed input: nothing covered.
        assert!(splat(&img, &[[0.0; 2]], 1.0, &[0.0], &[0.0], 2, 1).at(0).is_none());
    }
}

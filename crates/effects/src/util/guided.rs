//! edge-aware upsampling (one
//! owner: the depth library's maps, the Remove Background masks and the Generative
//! Fill reuse it). A low-resolution plane (a depth map at the model's size) is brought onto a
//! picture's pixel grid with its edges following the picture (the guide: its luma).
//!
//! A joint bilateral upsample (Kopf et al. 2007) on the bilinear taps:
//! - every output pixel takes the centre-aligned bilinear taps of the low plane (the 2 × 2
//!   samples around it; where the low plane is denser than the output, the samples inside the
//!   pixel's footprint), each weighted by its bilinear weight × `exp(−(g − ĝ)² / (2·eps))`: `g`
//!   is the guide at the pixel, `ĝ` the guide's mean over that sample's footprint;
//! - when those taps keep less than [`FALLBACK`] of their weight (the pixel's guide value
//!   matches none of them: a low sample straddling an edge, a thin structure), the samples within
//!   a wider reach (tent weights) are used instead, so the pixel takes the value of the side it
//!   belongs to;
//! - a flat guide gives exactly the bilinear resize: a plane at the guide's size comes back as
//!   it is, a constant plane stays constant.
//!
//! Not [`super::guided_filter`] on the bilinear resize (the package's first idea): its box means
//! leak the ramp to both sides of an edge (a 4× step keeps a 4-pixel 10–90 % transition), and
//! with a flat guide it box-blurs the plane.

use rayon::prelude::*;

use super::Plane;

/// The share of the bilinear taps' weight the range weights must keep, else the wider reach is
/// used.
pub const FALLBACK: f32 = 0.1;

/// [`guided_upsample`]'s range variance (guide luma 0…1): differences of 0.05 keep 78 % of a
/// tap's weight, 0.15 about 10 %, 0.3 almost nothing.
pub const GUIDED_EPS: f32 = 5e-3;

/// Where an output pixel lands in the low plane: low x = `ax · (x + 0.5) + bx` in low pixels
/// (the low plane's pixel centres at `i + 0.5`), the same for y.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mapping {
    pub ax: f64,
    pub bx: f64,
    pub ay: f64,
    pub by: f64,
}

impl Mapping {
    /// A `low`-sized plane stretched over an `out`-sized one (each covers the other).
    pub fn fit(low: (usize, usize), out: (usize, usize)) -> Mapping {
        Mapping { ax: low.0 as f64 / out.0.max(1) as f64, bx: 0.0, ay: low.1 as f64 / out.1.max(1) as f64, by: 0.0 }
    }

    fn identity(&self) -> bool {
        self.ax == 1.0 && self.bx == 0.0 && self.ay == 1.0 && self.by == 0.0
    }
}

/// `low` brought to `guide`'s size with its edges following `guide` (luma 0…1): the reach
/// from the scale (`radius = max(1, round(guide.w / low.w))`) and [`GUIDED_EPS`].
pub fn guided_upsample(low: &Plane, guide: &Plane) -> Plane {
    let s = guide.w as f64 / low.w.max(1) as f64;
    guided_upsample_with(low, guide, (s.round() as usize).max(1), GUIDED_EPS)
}

/// `low` brought to `guide`'s size (centre-aligned, each plane covering the other) with its
/// edges following `guide`: `radius` (guide pixels) widens the fallback reach, `eps` is the
/// range variance (see the module docs).
pub fn guided_upsample_with(low: &Plane, guide: &Plane, radius: usize, eps: f32) -> Plane {
    resample(low, (guide.w, guide.h), Mapping::fit((low.w, low.h), (guide.w, guide.h)), Some((guide, radius, eps)))
}

/// `low` resampled onto a `w × h` grid placed by `m`: bilinear (centre-aligned, edges clamped;
/// the samples' mean over each pixel's footprint where `low` is denser than the grid), or with
/// `guide` (`w × h`, its radius and eps) the joint bilateral upsample of the module docs. An
/// identity placement without a guide returns `low` as it is.
pub fn resample(low: &Plane, (w, h): (usize, usize), m: Mapping, guide: Option<(&Plane, usize, f32)>) -> Plane {
    if low.w == 0 || low.h == 0 || w == 0 || h == 0 || low.data.len() < low.w * low.h {
        return Plane::new(w, h);
    }
    if guide.is_none() && m.identity() && (low.w, low.h) == (w, h) {
        return low.clone();
    }
    let guide = guide.filter(|(g, ..)| (g.w, g.h) == (w, h) && g.data.len() >= w * h);
    let reach = guide.map_or(2, |(_, r, _)| ((r as f64 * m.ax.max(m.ay)).ceil() as usize + 1).clamp(2, 16));
    let ax = Axis::new(w, low.w, m.ax, m.bx, reach);
    let ay = Axis::new(h, low.h, m.ay, m.by, reach);
    let at = |i: usize, j: usize| low.data.get(j * low.w + i).copied().unwrap_or(0.0);
    let mut out = Plane::new(w, h);
    match guide {
        None => out.data.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
            let ny = ay.near.get(y).map_or(&[][..], Vec::as_slice);
            for (x, o) in row.iter_mut().enumerate() {
                let nx = ax.near.get(x).map_or(&[][..], Vec::as_slice);
                *o = mean(nx, ny, &at, |_, _| 1.0).map_or(0.0, |(v, _)| v);
            }
        }),
        Some((g, _, eps)) => {
            let means = footprint_means(g, (low.w, low.h), &m);
            let two_eps = 2.0 * eps.max(1e-8);
            out.data.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
                let ny = ay.near.get(y).map_or(&[][..], Vec::as_slice);
                let wy = ay.wide.get(y).map_or(&[][..], Vec::as_slice);
                for (x, o) in row.iter_mut().enumerate() {
                    let nx = ax.near.get(x).map_or(&[][..], Vec::as_slice);
                    let gv = g.data.get(y * w + x).copied().unwrap_or(0.0);
                    let range = |i: usize, j: usize| {
                        let d = gv - means.data.get(j * means.w + i).copied().unwrap_or(gv);
                        (-(d * d) / two_eps).exp()
                    };
                    let total: f32 = nx.iter().map(|t| t.1).sum::<f32>() * ny.iter().map(|t| t.1).sum::<f32>();
                    *o = match mean(nx, ny, &at, range) {
                        Some((v, kept)) if kept >= FALLBACK * total => v,
                        near => {
                            let wx = ax.wide.get(x).map_or(&[][..], Vec::as_slice);
                            match mean(wx, wy, &at, range) {
                                Some((v, _)) => v,
                                None => near.map_or_else(|| mean(nx, ny, &at, |_, _| 1.0).map_or(0.0, |(v, _)| v), |(v, _)| v),
                            }
                        }
                    };
                }
            });
        }
    }
    out
}

/// The weighted mean of the low samples `tx × ty` (weights × `range(i, j)`) and the weight
/// kept; `None` when no weight is left.
fn mean(tx: &[(usize, f32)], ty: &[(usize, f32)], at: &impl Fn(usize, usize) -> f32, range: impl Fn(usize, usize) -> f32) -> Option<(f32, f32)> {
    let (mut s, mut sw) = (0f32, 0f32);
    for &(j, wy) in ty {
        for &(i, wx) in tx {
            let k = wx * wy;
            if k <= 0.0 {
                continue;
            }
            let k = k * range(i, j);
            s += k * at(i, j);
            sw += k;
        }
    }
    (sw > 1e-20).then(|| (s / sw, sw))
}

/// One axis's taps per output index: (low index, weight).
struct Axis {
    /// The bilinear taps, or the footprint's samples where the low plane is denser.
    near: Vec<Vec<(usize, f32)>>,
    /// The fallback: tent weights over `reach` low samples on each side.
    wide: Vec<Vec<(usize, f32)>>,
}

impl Axis {
    fn new(n: usize, low: usize, a: f64, b: f64, reach: usize) -> Axis {
        let last = low.saturating_sub(1);
        let centre = |x: usize| (a * (x as f64 + 0.5) + b - 0.5).clamp(0.0, last as f64);
        let near = (0..n)
            .map(|x| {
                if a > 1.5 {
                    // Denser: the samples whose centres fall inside the pixel's footprint.
                    let (lo, hi) = (a * x as f64 + b, a * (x as f64 + 1.0) + b);
                    let first = (lo - 0.5).ceil().max(0.0) as usize;
                    let end = ((hi - 0.5).ceil().max(0.0) as usize).min(low);
                    if first < end {
                        let k = 1.0 / (end - first) as f32;
                        return (first..end).map(|i| (i, k)).collect();
                    }
                    return vec![(((a * (x as f64 + 0.5) + b).floor().max(0.0) as usize).min(last), 1.0)];
                }
                let u = centre(x);
                let i0 = u.floor() as usize;
                let t = (u - i0 as f64) as f32;
                vec![(i0.min(last), 1.0 - t), ((i0 + 1).min(last), t)]
            })
            .collect();
        let r = reach.max(1) as f64;
        let wide = (0..n)
            .map(|x| {
                let u = centre(x);
                let f = u.floor() as i64;
                (f - reach as i64 + 1..=f + reach as i64)
                    .filter(|i| (0..low as i64).contains(i))
                    .map(|i| (i as usize, (1.0 - (u - i as f64).abs() / r).max(0.0) as f32))
                    .filter(|t| t.1 > 0.0)
                    .collect()
            })
            .collect();
        Axis { near, wide }
    }
}

/// The guide's mean over each low sample's footprint (the guide pixels whose centres land in
/// it; the nearest one when none does), as a `low`-sized plane.
fn footprint_means(g: &Plane, (lw, lh): (usize, usize), m: &Mapping) -> Plane {
    // Per low index: the range of guide indices (start, end) along one axis.
    let ranges = |n: usize, low: usize, a: f64, b: f64| -> Vec<(usize, usize)> {
        let a = a.max(1e-12);
        (0..low)
            .map(|j| {
                let start = (((j as f64 - b) / a - 0.5).ceil().max(0.0) as usize).min(n);
                let end = (((j as f64 + 1.0 - b) / a - 0.5).ceil().max(0.0) as usize).min(n);
                if start < end {
                    (start, end)
                } else {
                    let near = (((j as f64 + 0.5 - b) / a - 0.5).round().max(0.0) as usize).min(n.saturating_sub(1));
                    (near, near + 1)
                }
            })
            .collect()
    };
    let rx = ranges(g.w, lw, m.ax, m.bx);
    let ry = ranges(g.h, lh, m.ay, m.by);
    // Columns first (each guide row to `lw` means), then rows.
    let mut cols = Plane::new(lw, g.h);
    cols.data.par_chunks_mut(lw.max(1)).enumerate().for_each(|(y, row)| {
        let src = g.data.get(y * g.w..(y + 1) * g.w).unwrap_or(&[]);
        for (o, &(s, e)) in row.iter_mut().zip(&rx) {
            let part = src.get(s..e).unwrap_or(&[]);
            *o = if part.is_empty() { 0.0 } else { part.iter().sum::<f32>() / part.len() as f32 };
        }
    });
    let mut out = Plane::new(lw, lh);
    out.data.par_chunks_mut(lw.max(1)).zip(&ry).for_each(|(row, &(s, e))| {
        for (i, o) in row.iter_mut().enumerate() {
            let (mut sum, mut n) = (0f32, 0usize);
            for y in s..e {
                if let Some(v) = cols.data.get(y * lw + i) {
                    sum += v;
                    n += 1;
                }
            }
            *o = if n == 0 { 0.0 } else { sum / n as f32 };
        }
    });
    out
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

    use super::*;

    /// Pixels of `row` strictly between 10 % and 90 % of a 0…1 step.
    fn transition(row: &[f32]) -> usize {
        row.iter().filter(|v| **v > 0.1 && **v < 0.9).count()
    }

    fn step(w: usize, h: usize, at: usize, lo: f32, hi: f32) -> Plane {
        Plane { w, h, data: (0..w * h).map(|i| if i % w < at { lo } else { hi }).collect() }
    }

    /// A 4× upsample of a step map with a step guide: the guided result's 10–90 % transition
    /// is at most 2 px, the bilinear one's at least 4.
    #[test]
    fn guided_step_edge_is_sharp() {
        let low = step(16, 4, 8, 0.0, 1.0);
        let guide = step(64, 16, 32, 0.2, 0.8);
        let up = guided_upsample(&low, &guide);
        let bil = resample(&low, (64, 16), Mapping::fit((16, 4), (64, 16)), None);
        for y in 0..16 {
            let row = |p: &Plane| p.data[y * 64..(y + 1) * 64].to_vec();
            assert!(transition(&row(&up)) <= 2, "row {y}: {:?}", row(&up));
            assert!(transition(&row(&bil)) >= 4, "row {y}: {:?}", row(&bil));
        }
        // The edge sits where the guide's is.
        assert!(up.data[31] < 0.1 && up.data[32] > 0.9, "{:?}", &up.data[28..36]);
    }

    /// An edge that doesn't fall on the low grid (a 3× upsample, the low sample over it a mix)
    /// still follows the guide: the fallback reach finds each side's value.
    #[test]
    fn an_edge_inside_a_low_sample_follows_the_guide() {
        for (mix, edge) in [(1.0 / 3.0, 25), (0.5, 26)] {
            let mut low = step(16, 3, 9, 0.0, 1.0);
            for y in 0..3 {
                low.data[y * 16 + 8] = mix;
            }
            let guide = step(48, 9, edge, 0.2, 0.8);
            let up = guided_upsample(&low, &guide);
            for y in 0..9 {
                let row = &up.data[y * 48..(y + 1) * 48];
                assert_eq!(transition(row), 0, "edge {edge}, row {y}: {row:?}");
                assert!(row[edge - 1] < 0.1 && row[edge] > 0.9, "edge {edge}: {row:?}");
            }
        }
    }

    /// A constant map stays constant whatever the guide.
    #[test]
    fn a_constant_map_stays_constant() {
        let low = Plane { w: 10, h: 6, data: vec![0.37; 60] };
        let guide = Plane { w: 37, h: 23, data: (0..37 * 23).map(|i| ((i * 7919) % 101) as f32 / 100.0).collect() };
        let up = guided_upsample(&low, &guide);
        assert_eq!((up.w, up.h), (37, 23));
        assert!(up.data.iter().all(|v| (v - 0.37).abs() < 1e-5), "{:?}", up.data);
    }

    /// A map at the guide's size comes back as it is with a flat guide (and with any guide: each
    /// pixel's own sample matches it exactly).
    #[test]
    fn a_map_at_the_guides_size_is_unchanged() {
        let low = Plane { w: 20, h: 12, data: (0..240).map(|i| ((i * 37) % 97) as f32 / 96.0).collect() };
        let flat = Plane { w: 20, h: 12, data: vec![0.5; 240] };
        let busy = Plane { w: 20, h: 12, data: (0..240).map(|i| ((i * 13) % 17) as f32 / 16.0).collect() };
        for g in [&flat, &busy] {
            let up = guided_upsample(&low, g);
            assert!(up.data.iter().zip(&low.data).all(|(a, b)| (a - b).abs() < 1e-4));
        }
        assert_eq!(resample(&low, (20, 12), Mapping::fit((20, 12), (20, 12)), None), low);
    }

    /// A plane denser than the grid is averaged over each pixel's footprint (no aliasing).
    #[test]
    fn a_denser_plane_is_area_averaged() {
        let checker = Plane { w: 8, h: 8, data: (0..64).map(|i| ((i % 8 + i / 8) % 2) as f32).collect() };
        let down = resample(&checker, (4, 4), Mapping::fit((8, 8), (4, 4)), None);
        assert!(down.data.iter().all(|v| (v - 0.5).abs() < 1e-6), "{:?}", down.data);
    }
}

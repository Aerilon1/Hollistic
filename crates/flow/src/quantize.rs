//! Colour quantisation (FLOW §4.1 item 2): every pixel of a cel gets the index of
//! one of at most [`QuantOpts::max_colours`] palette colours, the input of [`crate::segments`].
//!
//! 1. A 3 × 3 median per channel on straight RGB (clamped to 0..1): single-pixel noise and specks
//!    go, edges stay.
//! 2. The colours are binned (6 bits per channel) and the palette is built from the bins of
//!    **flat** pixels (no 4-neighbour differs by more than [`FLAT_TOL`]; when under 10 % of the
//!    frame is flat — noise, painted backgrounds — every pixel counts): most populous first (ties:
//!    the lower bin), a bin within [`QuantOpts::merge_de`] (CIE76 ΔE, Lab of the values read as
//!    sRGB, D65) of an existing colour joins it, else it starts a new one while there is room.
//!    Antialiased edge pixels are never flat, so they never become colours of their own.
//! 3. Every bin goes to its nearest colour; a colour is the mean of its pixels. The palette is
//!    ordered by population (descending), then by Lab value: deterministic, and the same on any
//!    thread count (integer histograms, sequential merging).

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use effectcraft_raster::Image;

/// Neighbours within this (8-bit levels per channel, after the median) keep a pixel flat.
pub const FLAT_TOL: u8 = 2;

/// Bits per channel of a colour bin.
const BITS: u32 = 6;

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct QuantOpts {
    /// Colours closer than this (ΔE) merge.
    pub merge_de: f32,
    /// At most this many colours (1..=255).
    pub max_colours: u32,
}

impl Default for QuantOpts {
    fn default() -> Self {
        QuantOpts { merge_de: 4.0, max_colours: 64 }
    }
}

impl QuantOpts {
    /// Every field as stable bits, in declaration order (cache keys).
    pub fn fields(&self) -> [(&'static str, u64); 2] {
        [("mergeDe", self.merge_de.to_bits() as u64), ("maxColours", self.max_colours as u64)]
    }
}

/// A quantised frame.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Quantized {
    pub w: usize,
    pub h: usize,
    /// Each pixel's palette index.
    pub index: Vec<u8>,
    /// The palette's colours (straight RGB) …
    pub rgb: Vec<[f32; 3]>,
    /// … in Lab …
    pub lab: Vec<[f32; 3]>,
    /// … and how many pixels have each.
    pub population: Vec<u32>,
}

/// sRGB-encoded value → linear.
fn lin(v: f32) -> f32 {
    if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
}

/// CIE Lab (D65) of a straight RGB colour read as sRGB.
pub fn lab(rgb: [f32; 3]) -> [f32; 3] {
    let [r, g, b] = rgb.map(|v| lin(v.clamp(0.0, 1.0)));
    let x = (0.412_456_4 * r + 0.357_576_1 * g + 0.180_437_5 * b) / 0.950_47;
    let y = 0.212_672_9 * r + 0.715_152_2 * g + 0.072_175 * b;
    let z = (0.019_333_9 * r + 0.119_192 * g + 0.950_304_1 * b) / 1.088_83;
    let f = |t: f32| if t > 0.008_856 { t.cbrt() } else { 7.787 * t + 16.0 / 116.0 };
    let (fx, fy, fz) = (f(x), f(y), f(z));
    [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)]
}

/// CIE76 ΔE².
pub fn de2(a: [f32; 3], b: [f32; 3]) -> f32 {
    (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)
}

/// Straight RGB of a premultiplied pixel in 8 bits (alpha ≤ 0 or non-finite: black).
fn straight8(p: [f32; 4]) -> [u8; 3] {
    if !p[3].is_finite() || p[3] <= 0.0 {
        return [0; 3];
    }
    let c = |v: f32| {
        let s = v / p[3];
        if s.is_finite() { (s.clamp(0.0, 1.0) * 255.0).round() as u8 } else { 0 }
    };
    [c(p[0]), c(p[1]), c(p[2])]
}

/// The median of nine values (a sorting network's 19 compare-exchanges; the tests' oracle).
#[cfg(test)]
fn median9(mut v: [u8; 9]) -> u8 {
    const NET: [(usize, usize); 19] = [
        (1, 2),
        (4, 5),
        (7, 8),
        (0, 1),
        (3, 4),
        (6, 7),
        (1, 2),
        (4, 5),
        (7, 8),
        (0, 3),
        (5, 8),
        (4, 7),
        (3, 6),
        (1, 4),
        (2, 5),
        (4, 7),
        (4, 2),
        (6, 4),
        (4, 2),
    ];
    for (a, b) in NET {
        if v[a] > v[b] {
            v.swap(a, b);
        }
    }
    v[4]
}

fn sort3(a: u8, b: u8, c: u8) -> (u8, u8, u8) {
    let (a, b) = (a.min(b), a.max(b));
    let (b, c) = (b.min(c), b.max(c));
    let (a, b) = (a.min(b), a.max(b));
    (a, b, c)
}

fn med3(a: u8, b: u8, c: u8) -> u8 {
    a.max(b).min(a.min(b).max(c))
}

/// The 3 × 3 per-channel median of `img`'s straight RGB in 8 bits (edges repeated): each column's
/// three values sorted, then the median of (the largest low, the median middle, the smallest
/// high) — exactly the median of the nine.
pub fn median3(img: &Image) -> Vec<[u8; 3]> {
    let (w, h) = (img.width as usize, img.height as usize);
    if img.data.len() != w * h || w == 0 || h == 0 {
        return vec![];
    }
    let s: Vec<[u8; 3]> = img.data.par_iter().map(|p| straight8(*p)).collect();
    let mut out = vec![[0u8; 3]; w * h];
    out.par_chunks_mut(w).enumerate().for_each_init(
        || vec![[(0u8, 0u8, 0u8); 3]; w],
        |cols, (y, row)| {
            let (r0, r1, r2) = (y.saturating_sub(1) * w, y * w, (y + 1).min(h - 1) * w);
            for (x, c) in cols.iter_mut().enumerate() {
                for (k, ck) in c.iter_mut().enumerate() {
                    *ck = sort3(s[r0 + x][k], s[r1 + x][k], s[r2 + x][k]);
                }
            }
            for (x, o) in row.iter_mut().enumerate() {
                let (a, b, c) = (&cols[x.saturating_sub(1)], &cols[x], &cols[(x + 1).min(w - 1)]);
                for k in 0..3 {
                    let lo = a[k].0.max(b[k].0).max(c[k].0);
                    let mid = med3(a[k].1, b[k].1, c[k].1);
                    let hi = a[k].2.min(b[k].2).min(c[k].2);
                    o[k] = med3(lo, mid, hi);
                }
            }
        },
    );
    out
}

fn bin_of(c: [u8; 3]) -> usize {
    let s = 8 - BITS;
    ((usize::from(c[0] >> s) << (2 * BITS)) | (usize::from(c[1] >> s) << BITS)) | usize::from(c[2] >> s)
}

/// Quantise `img` (see the module docs). An empty or malformed image gives an empty result of its
/// size.
pub fn quantize(img: &Image, opts: &QuantOpts) -> Quantized {
    let (w, h) = (img.width as usize, img.height as usize);
    let rgb = median3(img);
    if rgb.len() != w * h || rgb.is_empty() {
        return Quantized { w, h, index: vec![0; w * h], ..Quantized::default() };
    }
    let flat: Vec<bool> = (0..w * h)
        .into_par_iter()
        .map(|i| {
            let (x, y) = (i % w, i / w);
            let c = rgb[i];
            let near = |j: usize| (0..3).all(|k| rgb[j][k].abs_diff(c[k]) <= FLAT_TOL);
            (x == 0 || near(i - 1)) && (x + 1 == w || near(i + 1)) && (y == 0 || near(i - w)) && (y + 1 == h || near(i + w))
        })
        .collect();
    let all_seed = flat.iter().filter(|f| **f).count() * 10 < w * h;
    let bins: Vec<usize> = rgb.par_iter().map(|c| bin_of(*c)).collect();
    let n_bins = 1usize << (3 * BITS);
    let mut count = vec![0u32; n_bins];
    let mut seed = vec![0u32; n_bins];
    let mut sum = vec![[0u64; 3]; n_bins];
    let mut seed_sum = vec![[0u64; 3]; n_bins];
    for i in 0..w * h {
        let b = bins[i];
        let c = rgb[i].map(u64::from);
        count[b] += 1;
        if all_seed || flat[i] {
            seed[b] += 1;
            for k in 0..3 {
                seed_sum[b][k] += c[k];
            }
        }
        for k in 0..3 {
            sum[b][k] += c[k];
        }
    }
    let present: Vec<usize> = (0..n_bins).filter(|b| count[*b] > 0).collect();
    let mean8 = |s: [u64; 3], n: u64| -> [f32; 3] { s.map(|v| v as f32 / n.max(1) as f32 / 255.0) };
    let bin_lab: Vec<[f32; 3]> = present.iter().map(|b| lab(mean8(sum[*b], u64::from(count[*b])))).collect();
    // Seeds: most populous flat bins first.
    let mut order: Vec<usize> = (0..present.len()).filter(|k| seed[present[*k]] > 0).collect();
    order.sort_by(|a, b| seed[present[*b]].cmp(&seed[present[*a]]).then(present[*a].cmp(&present[*b])));
    let max = opts.max_colours.clamp(1, 255) as usize;
    let merge2 = opts.merge_de.max(0.0).powi(2);
    let mut centres: Vec<[f32; 3]> = vec![];
    let nearest = |centres: &[[f32; 3]], l: [f32; 3]| -> Option<(usize, f32)> {
        centres.iter().enumerate().map(|(k, c)| (k, de2(*c, l))).min_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)))
    };
    for k in order {
        let l = bin_lab[k];
        match nearest(&centres, l) {
            Some((_, d)) if d <= merge2 => {}
            _ if centres.len() < max => centres.push(l),
            _ => {}
        }
    }
    if centres.is_empty() {
        centres.push(bin_lab.first().copied().unwrap_or([0.0; 3]));
    }
    // Every bin to its nearest colour; the colours' means (of their flat pixels when they have
    // any: antialiased pixels don't pull a fill's colour) and populations.
    let mut of_bin = vec![0usize; n_bins];
    let mut pop = vec![0u64; centres.len()];
    let mut csum = vec![[0u64; 3]; centres.len()];
    let mut fpop = vec![0u64; centres.len()];
    let mut fsum = vec![[0u64; 3]; centres.len()];
    for (k, b) in present.iter().enumerate() {
        let e = nearest(&centres, bin_lab[k]).map_or(0, |(e, _)| e);
        of_bin[*b] = e;
        pop[e] += u64::from(count[*b]);
        fpop[e] += u64::from(seed[*b]);
        for c in 0..3 {
            csum[e][c] += sum[*b][c];
            fsum[e][c] += seed_sum[*b][c];
        }
    }
    let rgb_of: Vec<[f32; 3]> = (0..centres.len()).map(|e| if fpop[e] > 0 { mean8(fsum[e], fpop[e]) } else { mean8(csum[e], pop[e]) }).collect();
    let lab_of: Vec<[f32; 3]> = rgb_of.iter().map(|c| lab(*c)).collect();
    let mut rank: Vec<usize> = (0..centres.len()).filter(|e| pop[*e] > 0).collect();
    rank.sort_by(|a, b| {
        pop[*b].cmp(&pop[*a]).then_with(|| (0..3).map(|c| lab_of[*a][c].total_cmp(&lab_of[*b][c])).find(|o| o.is_ne()).unwrap_or(std::cmp::Ordering::Equal))
    });
    let mut remap = vec![0u8; centres.len()];
    for (new, old) in rank.iter().enumerate() {
        remap[*old] = new as u8;
    }
    let index = bins.par_iter().map(|b| remap[of_bin[*b]]).collect();
    Quantized {
        w,
        h,
        index,
        rgb: rank.iter().map(|e| rgb_of[*e]).collect(),
        lab: rank.iter().map(|e| lab_of[*e]).collect(),
        population: rank.iter().map(|e| pop[*e].min(u64::from(u32::MAX)) as u32).collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lines::tests::{SHAPES, cel_ss};

    const BG: [f32; 3] = [0.92, 0.9, 0.85];

    #[test]
    fn a_flat_cel_with_antialiased_edges_gives_its_colours() {
        // No outlines (width 0): the background and the five fills, antialiased where they meet.
        let (img, _) = cel_ss(320, 240, 0.0, 4, &|_, _| BG);
        let q = quantize(&img, &QuantOpts::default());
        let mut want: Vec<[f32; 3]> = SHAPES.iter().map(|s| s.5).collect();
        want.push(BG);
        assert_eq!(q.rgb.len(), want.len(), "palette {:?}", q.rgb);
        for c in &want {
            let best = q.lab.iter().map(|l| de2(*l, lab(*c)).sqrt()).fold(f32::MAX, f32::min);
            assert!(best < 1.5, "{c:?}: nearest colour ΔE {best}");
        }
        assert!(q.population.windows(2).all(|p| p[0] >= p[1]), "ordered by population");
        assert_eq!(q.population.iter().map(|p| *p as usize).sum::<usize>(), 320 * 240);
        assert!(q.index.iter().all(|i| (*i as usize) < q.rgb.len()));
    }

    #[test]
    fn at_most_max_colours_and_tiny_frames() {
        // A smooth gradient: many colours, capped.
        let img = crate::tests_support::grey(256, 64, |x, y| ((x / 256.0) * 0.5 + (y / 64.0) * 0.5) as f32);
        let q = quantize(&img, &QuantOpts { max_colours: 8, ..QuantOpts::default() });
        assert!(q.rgb.len() <= 8 && !q.rgb.is_empty());
        let q = quantize(&img, &QuantOpts::default());
        assert!(q.rgb.len() <= 64);
        for (w, h) in [(1, 1), (2, 1), (3, 3)] {
            let q = quantize(&Image::filled(w, h, [0.2, 0.4, 0.6, 1.0]), &QuantOpts::default());
            assert_eq!((q.rgb.len(), q.index.len()), (1, (w * h) as usize));
        }
        assert!(quantize(&Image::new(0, 0), &QuantOpts::default()).index.is_empty());
        let mut bad = Image::filled(4, 4, [0.5, 0.5, 0.5, 1.0]);
        bad.data[5] = [f32::NAN, f32::INFINITY, -1.0, 1.0];
        bad.data[6] = [0.0; 4];
        assert!(quantize(&bad, &QuantOpts::default()).rgb.iter().flatten().all(|v| v.is_finite()));
    }

    #[test]
    fn thread_independent() {
        let (img, _) = cel_ss(200, 150, 2.5, 4, &|x, _| [0.5 + 0.4 * (x / 200.0) as f32, 0.7, 0.6]);
        let run = |n: usize| rayon::ThreadPoolBuilder::new().num_threads(n).build().unwrap().install(|| quantize(&img, &QuantOpts::default()));
        assert_eq!(run(1), run(8));
    }

    #[test]
    fn the_median_filter_is_the_median_of_nine() {
        let mut v = 777u64;
        let mut img = Image::new(23, 17);
        for p in img.data.iter_mut() {
            let mut c = [0.0f32; 4];
            for x in c.iter_mut().take(3) {
                v = v.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                *x = ((v >> 56) as f32 / 255.0).min(1.0);
            }
            c[3] = 1.0;
            *p = c;
        }
        let m = median3(&img);
        let at = |x: i64, y: i64| straight8(img.get_clamped(x, y));
        for y in 0..17i64 {
            for x in 0..23i64 {
                for k in 0..3 {
                    let mut nine = [0u8; 9];
                    let mut n = 0;
                    for dy in -1..=1 {
                        for dx in -1..=1 {
                            nine[n] = at(x + dx, y + dy)[k];
                            n += 1;
                        }
                    }
                    assert_eq!(m[(y * 23 + x) as usize][k], median9(nine), "({x}, {y}) channel {k}");
                }
            }
        }
    }

    #[test]
    fn the_median_network_is_a_median() {
        let mut v = 12345u64;
        for _ in 0..2000 {
            let mut a = [0u8; 9];
            for x in a.iter_mut() {
                v = v.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                *x = (v >> 60) as u8 * 16;
            }
            let mut s = a;
            s.sort_unstable();
            assert_eq!(median9(a), s[4], "{a:?}");
        }
    }
}

//! The **line map** (FLOW §4.1 item 1): the thin dark outlines of a cel, the most
//! reliable texture in animation.
//!
//! On straight luma at the working size ([`crate::structure`]'s channel 0):
//!
//! 1. a **black-hat** (grey closing minus the image) with square structuring elements of radius 1
//!    and 2, averaged: only dark strokes up to 5 px wide respond (a wider dark area is not filled
//!    by the closing, a step edge or a ramp gives 0);
//! 2. an **XDoG** response, `G(kσ) − G(σ)` with σ 0.8, k 1.6 (positive on dark ridges), scaled by
//!    [`XDOG_GAIN`];
//! 3. combined as `min(black-hat, XDoG)`: both must agree, so the black-hat's pixel noise (the
//!    XDoG blurs it away) and the XDoG's halo beside thick dark areas (the black-hat is 0 there)
//!    drop out;
//! 4. **hysteresis**: pixels at or above [`LineOpts::high`] seed lines that grow (8-connected)
//!    through pixels at or above [`LineOpts::low`] → the binary map; the soft map is the response
//!    over `high`, clamped to [0, 1], on binary pixels (0 elsewhere).
//!
//! Light lines on dark art (inverted line art) give no response: that is Tracking Prep ▸ Edge's
//! case (the gradient channel).
//!
//! **Not the bench's line extractor.** `retime-bench` has its own frozen `LINES_V1` extractor (the
//! line Chamfer metric): tuning this map must never move that metric, so the
//! two stay separate code.
//!
//! Deterministic on any thread count: every pass is a per-pixel gather in a fixed order, and the
//! hysteresis result is the connected set, independent of visiting order.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use effectcraft_raster::Image;

/// Moves every key of a line map, of the segments built on it and of a flow whose structure image
/// has the lines channel (part of `StructureOpts::fields` when that channel is on).
pub const LINE_MAP_VERSION: u32 = 1;

/// XDoG's inner σ and the ratio of the outer one.
pub const XDOG_SIGMA: f32 = 0.8;
pub const XDOG_K: f32 = 1.6;
/// The XDoG response is scaled by this to compare with the black-hat (a 1-3 px stroke of
/// contrast c gives a DoG of about 0.15-0.2 c).
pub const XDOG_GAIN: f32 = 5.0;

/// The hysteresis thresholds (luma units of the combined response).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LineOpts {
    /// A pixel at or above this starts a line.
    pub high: f32,
    /// A pixel at or above this continues one.
    pub low: f32,
}

impl Default for LineOpts {
    fn default() -> Self {
        LineOpts { high: 0.12, low: 0.05 }
    }
}

impl LineOpts {
    /// Every field as stable bits, in declaration order (cache keys).
    pub fn fields(&self) -> [(&'static str, u64); 2] {
        [("high", self.high.to_bits() as u64), ("low", self.low.to_bits() as u64)]
    }
}

/// A frame's line map.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LineMap {
    pub w: usize,
    pub h: usize,
    /// In [0, 1]: the response over `high` on line pixels, 0 elsewhere.
    pub soft: Vec<f32>,
    /// Line pixels.
    pub binary: Vec<bool>,
}

impl LineMap {
    /// Line pixels.
    pub fn count(&self) -> usize {
        self.binary.iter().filter(|b| **b).count()
    }

    /// Bytes kept (cache budgets).
    pub fn bytes(&self) -> usize {
        self.soft.len() * 4 + self.binary.len()
    }
}

/// Straight BT.709 luma of every pixel (alpha ≤ 0 or non-finite: 0), as the structure image's
/// channel 0.
pub fn luma_of(img: &Image) -> Vec<f32> {
    img.data.par_iter().map(|p| crate::structure::straight_luma(*p)).collect()
}

/// The line map of `img` (see the module docs).
pub fn line_map(img: &Image, opts: &LineOpts) -> LineMap {
    let (w, h) = (img.width as usize, img.height as usize);
    if img.data.len() != w * h {
        return LineMap { w, h, soft: vec![0.0; w * h], binary: vec![false; w * h] };
    }
    line_map_luma(&luma_of(img), w, h, opts)
}

/// [`line_map`] of a luma plane (`luma.len() == w * h`, else an empty map of that size).
pub fn line_map_luma(luma: &[f32], w: usize, h: usize, opts: &LineOpts) -> LineMap {
    if luma.len() != w * h || w == 0 || h == 0 {
        return LineMap { w, h, soft: vec![0.0; w * h], binary: vec![false; w * h] };
    }
    let r = response(luma, w, h);
    let binary = hysteresis(&r, w, h, opts.high, opts.low);
    let high = opts.high.max(1e-6);
    let soft = r.par_iter().zip(&binary).map(|(v, b)| if *b { (v / high).clamp(0.0, 1.0) } else { 0.0 }).collect();
    LineMap { w, h, soft, binary }
}

/// The combined response `min(black-hat, XDOG_GAIN · max₃ₓ₃ XDoG)` (≥ 0) of a luma plane.
pub fn response(luma: &[f32], w: usize, h: usize) -> Vec<f32> {
    if luma.len() != w * h || w == 0 || h == 0 {
        return vec![0.0; w * h];
    }
    let clean: Vec<f32> = luma.par_iter().map(|v| if v.is_finite() { *v } else { 0.0 }).collect();
    let bh = blackhat(&clean, w, h);
    let dog = dog(&clean, w, h);
    drop(clean);
    // The XDoG's 3 × 3 maximum: a stroke's antialiased fringe takes its centre's evidence.
    let mut out = minmax(&dog, w, h, 1, true);
    out.par_iter_mut().zip(&bh).for_each(|(o, b)| *o = b.min(XDOG_GAIN * *o).max(0.0));
    out
}

/// The mean of the black-hats at radius 1 and 2 (square elements, edges repeated).
pub fn blackhat(luma: &[f32], w: usize, h: usize) -> Vec<f32> {
    // A plane that isn't `w × h` (or is empty): zeros, never a panic.
    if luma.len() != w * h || w == 0 || h == 0 {
        return vec![0.0; w * h];
    }
    let (d1, d2) = minmax12(luma, luma, w, h, true);
    let (c1, c2) = minmax12(&d1, &d2, w, h, false);
    drop((d1, d2));
    let mut out = c2;
    out.par_iter_mut().zip(luma.par_iter().zip(&c1)).for_each(|(o, (v, c1))| *o = (0.5 * ((c1 - v) + (*o - v))).max(0.0));
    out
}

/// [`minmax`] of `a` at radius 1 and of `b` at radius 2 in one pass.
fn minmax12(a: &[f32], b: &[f32], w: usize, h: usize, max: bool) -> (Vec<f32>, Vec<f32>) {
    let pick = |x: f32, y: f32| if max { x.max(y) } else { x.min(y) };
    let (mut o1, mut o2) = (vec![0.0f32; w * h], vec![0.0f32; w * h]);
    o1.par_chunks_mut(w).zip(o2.par_chunks_mut(w)).enumerate().for_each_init(
        || (vec![0.0f32; w], vec![0.0f32; w]),
        |(c1, c2), (y, (row1, row2))| {
            for (col, src, r) in [(&mut *c1, a, 1usize), (&mut *c2, b, 2usize)] {
                col.copy_from_slice(&src[y * w..(y + 1) * w]);
                for yy in y.saturating_sub(r)..=(y + r).min(h - 1) {
                    for (c, v) in col.iter_mut().zip(&src[yy * w..(yy + 1) * w]) {
                        *c = pick(*c, *v);
                    }
                }
            }
            for x in 0..w {
                let (l1, h1, l2, h2) = (x.saturating_sub(1), (x + 1).min(w - 1), x.saturating_sub(2), (x + 2).min(w - 1));
                row1[x] = c1[l1..=h1].iter().copied().reduce(pick).unwrap_or(c1[x]);
                row2[x] = c2[l2..=h2].iter().copied().reduce(pick).unwrap_or(c2[x]);
            }
        },
    );
    (o1, o2)
}

/// Square max (`max`) or min filter of radius `r`, edges repeated: separable, both passes per
/// output row (no intermediate image).
fn minmax(src: &[f32], w: usize, h: usize, r: usize, max: bool) -> Vec<f32> {
    let pick = |a: f32, b: f32| if max { a.max(b) } else { a.min(b) };
    let mut out = vec![0.0f32; w * h];
    out.par_chunks_mut(w).enumerate().for_each_init(
        || vec![0.0f32; w],
        |col, (y, row)| {
            let (y0, y1) = (y.saturating_sub(r), (y + r).min(h - 1));
            col.copy_from_slice(&src[y * w..(y + 1) * w]);
            for yy in y0..=y1 {
                for (c, v) in col.iter_mut().zip(&src[yy * w..(yy + 1) * w]) {
                    *c = pick(*c, *v);
                }
            }
            for (x, o) in row.iter_mut().enumerate() {
                let (x0, x1) = (x.saturating_sub(r), (x + r).min(w - 1));
                *o = col[x0..=x1].iter().copied().reduce(pick).unwrap_or(col[x]);
            }
        },
    );
    out
}

/// The normalised Gaussian taps of `sigma`, radius ⌈3σ⌉.
pub fn gauss_taps(sigma: f32) -> Vec<f32> {
    let r = (sigma * 3.0).ceil().max(1.0) as i32;
    let k: Vec<f32> = (-r..=r).map(|i| (-((i * i) as f32) / (2.0 * sigma * sigma)).exp()).collect();
    let s: f32 = k.iter().sum();
    k.into_iter().map(|v| v / s).collect()
}

/// `G(kσ) − G(σ)` (XDoG's difference of Gaussians, [`XDOG_SIGMA`], [`XDOG_K`]): both separable
/// blurs in one pass (vertical, then horizontal, per output row), edges repeated.
fn dog(src: &[f32], w: usize, h: usize) -> Vec<f32> {
    let (k1, k2) = (gauss_taps(XDOG_SIGMA), gauss_taps(XDOG_SIGMA * XDOG_K));
    let (r1, r2) = (k1.len() / 2, k2.len() / 2);
    let cl = |v: isize, n: usize| v.clamp(0, n as isize - 1) as usize;
    let mut out = vec![0.0f32; w * h];
    out.par_chunks_mut(w).enumerate().for_each_init(
        || (vec![0.0f32; w], vec![0.0f32; w]),
        |(c1, c2), (y, row)| {
            for (col, k, r) in [(&mut *c1, &k1, r1), (&mut *c2, &k2, r2)] {
                col.fill(0.0);
                for (j, kv) in k.iter().enumerate() {
                    let yy = cl(y as isize + j as isize - r as isize, h);
                    for (c, v) in col.iter_mut().zip(&src[yy * w..(yy + 1) * w]) {
                        *c += kv * v;
                    }
                }
            }
            let tap = |col: &[f32], k: &[f32], r: usize, x: usize| -> f32 {
                if x >= r && x + r < w {
                    col[x - r..=x + r].iter().zip(k).map(|(v, kv)| kv * v).sum()
                } else {
                    k.iter().enumerate().map(|(j, kv)| kv * col[cl(x as isize + j as isize - r as isize, w)]).sum()
                }
            };
            for (x, o) in row.iter_mut().enumerate() {
                *o = tap(c2, &k2, r2, x) - tap(c1, &k1, r1, x);
            }
        },
    );
    out
}

/// Pixels at or above `high`, grown 8-connected through pixels at or above `low`.
pub fn hysteresis(r: &[f32], w: usize, h: usize, high: f32, low: f32) -> Vec<bool> {
    let mut out = vec![false; w * h];
    if r.len() != w * h {
        return out;
    }
    let mut stack: Vec<usize> = vec![];
    for s in 0..w * h {
        if out[s] || r[s] < high {
            continue;
        }
        out[s] = true;
        stack.push(s);
        grow(r, w, h, low, &mut out, &mut stack);
    }
    out
}

/// Flood `out` from the pixels on `stack` through pixels at or above `low` (8-connected).
fn grow(r: &[f32], w: usize, h: usize, low: f32, out: &mut [bool], stack: &mut Vec<usize>) {
    while let Some(i) = stack.pop() {
        let (x, y) = (i % w, i / w);
        for dy in -1isize..=1 {
            for dx in -1isize..=1 {
                let (nx, ny) = (x as isize + dx, y as isize + dy);
                if nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize {
                    continue;
                }
                let j = ny as usize * w + nx as usize;
                if !out[j] && r[j] >= low {
                    out[j] = true;
                    stack.push(j);
                }
            }
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// The public passes take any plane: an empty or short one gives zeros instead
    /// of panicking (`par_chunks_mut(0)`, an out-of-range row).
    #[test]
    fn the_public_passes_survive_empty_and_short_planes() {
        assert!(blackhat(&[], 0, 0).is_empty());
        assert!(blackhat(&[], 0, 3).is_empty());
        assert_eq!(blackhat(&[0.5; 3], 2, 2), vec![0.0; 4]);
        assert_eq!(response(&[0.5; 3], 2, 2), vec![0.0; 4]);
        assert_eq!(hysteresis(&[], 0, 0, 0.1, 0.05), Vec::<bool>::new());
    }

    /// The shapes of the synthetic cel: (kind, a, b, c, d, colour) in fractions of the frame
    /// (circle: centre x, centre y, radius in heights; box: x0, y0, x1, y1). They don't overlap.
    pub(crate) const SHAPES: [(bool, f64, f64, f64, f64, [f32; 3]); 5] = [
        (true, 0.25, 0.3, 0.15, 0.0, [0.9, 0.3, 0.3]),
        (true, 0.7, 0.65, 0.18, 0.0, [0.3, 0.6, 0.9]),
        (false, 0.5, 0.1, 0.9, 0.4, [0.95, 0.85, 0.4]),
        (false, 0.08, 0.6, 0.4, 0.92, [0.4, 0.8, 0.4]),
        (false, 0.42, 0.45, 0.52, 0.6, [0.8, 0.5, 0.9]),
    ];
    pub(crate) const INK: [f32; 3] = [0.08, 0.06, 0.1];

    /// Signed distance (px, negative inside) from `(x, y)` to shape `s` of a `w × h` frame.
    pub(crate) fn shape_dist(s: &(bool, f64, f64, f64, f64, [f32; 3]), x: f64, y: f64, w: f64, h: f64) -> f64 {
        let &(circle, a, b, c, d, _) = s;
        if circle {
            return (x - a * w).hypot(y - b * h) - c * h;
        }
        let (x0, y0, x1, y1) = (a * w, b * h, c * w, d * h);
        let (dx, dy) = ((x0 - x).max(x - x1), (y0 - y).max(y - y1));
        if dx <= 0.0 && dy <= 0.0 { dx.max(dy) } else { dx.max(0.0).hypot(dy.max(0.0)) }
    }

    /// A synthetic cel (`w × h`): background `bg`, the five flat [`SHAPES`] outlined by `width` px
    /// [`INK`] strokes centred on their borders, rendered with `ss × ss` supersampling. Returns the
    /// image and each pixel's stroke coverage (0..1).
    pub(crate) fn cel_ss(w: u32, h: u32, width: f64, ss: u32, bg: &dyn Fn(f64, f64) -> [f32; 3]) -> (Image, Vec<f32>) {
        let (fw, fh) = (w as f64, h as f64);
        let mut img = Image::new(w, h);
        let mut cov = vec![0.0f32; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                let (mut acc, mut lc) = ([0.0f32; 3], 0.0f32);
                for sy in 0..ss {
                    for sx in 0..ss {
                        let px = x as f64 + (sx as f64 + 0.5) / ss as f64;
                        let py = y as f64 + (sy as f64 + 0.5) / ss as f64;
                        let mut c = bg(px, py);
                        for s in &SHAPES {
                            let d = shape_dist(s, px, py, fw, fh);
                            if d.abs() <= width / 2.0 {
                                c = INK;
                                lc += 1.0;
                                break;
                            }
                            if d < 0.0 {
                                c = s.5;
                            }
                        }
                        for k in 0..3 {
                            acc[k] += c[k];
                        }
                    }
                }
                let n = (ss * ss) as f32;
                img.set(x, y, [acc[0] / n, acc[1] / n, acc[2] / n, 1.0]);
                cov[(y * w + x) as usize] = lc / n;
            }
        }
        (img, cov)
    }

    /// [`cel_ss`] with 4 × 4 supersampling (antialiased outlines, like real cels).
    pub(crate) fn cel(w: u32, h: u32, width: f64, bg: impl Fn(f64, f64) -> [f32; 3]) -> (Image, Vec<f32>) {
        cel_ss(w, h, width, 4, &bg)
    }

    /// Recall against the stroke core (coverage ≥ 0.5) and precision against its footprint
    /// (coverage > 0.1: an antialiased fringe pixel is part of the drawn stroke).
    pub(crate) fn scores(m: &LineMap, cov: &[f32]) -> (f64, f64) {
        let core = cov.iter().filter(|c| **c >= 0.5).count();
        let hit = m.binary.iter().zip(cov).filter(|(b, c)| **b && **c >= 0.5).count();
        let found = m.count();
        let good = m.binary.iter().zip(cov).filter(|(b, c)| **b && **c > 0.1).count();
        (hit as f64 / core.max(1) as f64, good as f64 / found.max(1) as f64)
    }

    fn flat(_: f64, _: f64) -> [f32; 3] {
        [0.92, 0.9, 0.85]
    }

    #[test]
    fn outlines_of_a_cel_are_found() {
        for width in [2.0, 2.5, 3.0] {
            let (img, cov) = cel(320, 240, width, flat);
            let m = line_map(&img, &LineOpts::default());
            let (recall, precision) = scores(&m, &cov);
            assert!(recall >= 0.95 && precision >= 0.9, "width {width}: recall {recall:.3}, precision {precision:.3}");
            assert!(m.soft.iter().all(|v| (0.0..=1.0).contains(v)));
            assert!(m.soft.iter().zip(&m.binary).all(|(s, b)| (*s > 0.0) == *b));
        }
    }

    #[test]
    fn a_textured_or_gradient_background_keeps_the_outlines() {
        let grad = |x: f64, y: f64| {
            let v = (0.55 + 0.35 * (x / 320.0) + 0.05 * (y / 240.0)) as f32;
            [v, v * 0.95, v * 0.9]
        };
        let tex = |x: f64, y: f64| {
            let v = 0.75 + 0.15 * crate::tests_support::texture(x * 3.0, y * 3.0);
            [v, v, v * 0.95]
        };
        for (name, bg) in [("gradient", &grad as &dyn Fn(f64, f64) -> [f32; 3]), ("texture", &tex)] {
            let (img, cov) = cel(320, 240, 2.5, bg);
            let (recall, precision) = scores(&line_map(&img, &LineOpts::default()), &cov);
            assert!(recall >= 0.95 && precision >= 0.9, "{name}: recall {recall:.3}, precision {precision:.3}");
        }
    }

    #[test]
    fn smooth_gradients_flat_fills_and_inverted_lines_give_no_lines() {
        let o = LineOpts::default();
        let ramp = crate::tests_support::grey(200, 120, |x, y| (0.1 + 0.8 * (x / 200.0) * (0.5 + 0.5 * y / 120.0)) as f32);
        assert_eq!(line_map(&ramp, &o).count(), 0, "a soft gradient");
        let radial = crate::tests_support::grey(200, 120, |x, y| (0.9 - 0.6 * ((x - 100.0).hypot(y - 60.0) / 120.0).powi(2)) as f32);
        assert_eq!(line_map(&radial, &o).count(), 0, "a radial gradient");
        // White lines on black: inverted art (Tracking Prep ▸ Edge's case).
        let inv = crate::tests_support::grey(200, 120, |x, y| if (x - 100.0).abs() < 1.2 || (y - 60.0).abs() < 1.2 { 0.95 } else { 0.05 });
        assert_eq!(line_map(&inv, &o).count(), 0, "inverted lines");
        // A thick dark area (wider than the black-hat's 5 px) is a fill, not a line.
        let thick = crate::tests_support::grey(200, 120, |x, _| if (x - 100.0).abs() < 15.0 { 0.05 } else { 0.9 });
        assert_eq!(line_map(&thick, &o).count(), 0, "a 30 px dark band");
        let flat = Image::filled(64, 64, [0.5, 0.5, 0.5, 1.0]);
        assert_eq!(line_map(&flat, &o).count(), 0);
    }

    #[test]
    fn thin_lines_noise_and_tiny_frames() {
        let o = LineOpts::default();
        // A 1 px line of full contrast is found along its length.
        let thin = crate::tests_support::grey(100, 60, |x, _| if (x - 50.5).abs() < 0.25 { 0.05 } else { 0.9 });
        let m = line_map(&thin, &o);
        let on_col = (0..60).filter(|y| m.binary[y * 100 + 50]).count();
        assert_eq!(on_col, 60, "the 1 px line, every row");
        assert!(m.count() <= 3 * 60, "{} pixels for a 60-pixel line", m.count());
        // Noise (σ ≈ 0.02) on a cel: few false lines, the outlines still found.
        let (mut img, cov) = cel(320, 240, 2.5, flat);
        for (i, p) in img.data.iter_mut().enumerate() {
            let n = (crate::tests_support::texture(i as f64 * 7.31, i as f64 * 0.17) - 0.5) * 0.07;
            for c in p.iter_mut().take(3) {
                *c += n;
            }
        }
        let m = line_map(&img, &o);
        let (recall, _) = scores(&m, &cov);
        let false_px = m.binary.iter().zip(&cov).filter(|(b, c)| **b && **c == 0.0).count();
        assert!(recall >= 0.9, "noisy recall {recall:.3}");
        assert!(false_px * 100 < cov.len(), "{false_px} false line pixels");
        // Tiny and degenerate frames.
        for (w, h) in [(1, 1), (2, 3), (5, 1)] {
            let m = line_map(&Image::filled(w, h, [0.1, 0.1, 0.1, 1.0]), &o);
            assert_eq!((m.w, m.h, m.binary.len()), (w as usize, h as usize, (w * h) as usize));
        }
        assert_eq!(line_map(&Image::new(0, 0), &o).binary.len(), 0);
        let mut bad = Image::filled(8, 8, [0.5, 0.5, 0.5, 1.0]);
        bad.data[10] = [f32::NAN, f32::INFINITY, 0.0, 1.0];
        assert!(line_map(&bad, &o).soft.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn thread_independent() {
        let (img, _) = cel(160, 120, 2.5, flat);
        let one = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap().install(|| line_map(&img, &LineOpts::default()));
        let eight = rayon::ThreadPoolBuilder::new().num_threads(8).build().unwrap().install(|| line_map(&img, &LineOpts::default()));
        assert_eq!(one, eight);
    }
}

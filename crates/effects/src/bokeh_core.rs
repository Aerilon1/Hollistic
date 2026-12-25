//! The span-gather core of Bokeh Blur ([`crate::bokeh`]).
//!
//! **The copy.** [`Iris`] (`boundary`, `inside`, [`Iris::spans`]), [`row_prefix`],
//! [`prefix_at`], [`span_gather`] and [`kernel_spans`] are copied from the 3D renderer's bokeh
//! (`effectcraft-render` `three_d/bokeh.rs`, upstream): `effects` sits below `render` and can't
//! call it. They stay identical: `effectcraft-render`'s `tests_bokeh_core` holds the copy to the
//! original on fixed inputs, so an upstream change to the original fails a test instead of
//! drifting silently. Don't edit the copied functions; change the original's twin first.
//!
//! **Block prefix sums** ([`block_prefix`], [`span_sum`]). The original's row prefix sums run
//! the whole row in `f32`: next to a hot highlight a 3840-px row sums to ~4·10⁵, and the
//! difference of two such sums (a span) loses everything below ~0.03, which shows as noise in
//! the dark parts of a blur. Here every row is cut into blocks of [`BLOCK`] pixels, each with
//! its own forward sums (from the block's start), backward sums (to the block's end) and total:
//! - a span that crosses blocks is the backward sum of its first block's part + the totals of
//!   the blocks in between + the forward sum of its last block's part: only in-span pixels are
//!   ever added;
//! - a span inside one block takes, per channel, the forward or the backward difference,
//!   whichever subtracts the smaller sums (a highlight on one side of the span stays out).
//!
//! The GPU kernels `bk_prefix` / `bk_gather` (`effectcraft-gpu` `shaders/fx_sig_bokeh.wgsl`)
//! do the same arithmetic in the same order, packed into one texture per row:
//! columns `0..w` forward, `w..2w` backward, `2w..2w + blocks` the block totals.
//!
//! **The highlight boost** ([`boost_rgb`], [`unboost_rgb`]): `boost(l) = l · (1 + 4·gain ·
//! smoothstep(threshold, 1, l))` on luminance, strictly increasing on `[0, ∞)` (the original's
//! `boost_highlights` jumps at the threshold and can't be undone), with a saturation lift that
//! keeps the luminance. After the blur the inverse ([`unboost_l`], a bracketed Newton with
//! [`NEWTON_STEPS`] steps on both sides) compresses the highlights back, so a lone bright pixel
//! becomes a bright, crisp disc and flat areas come back unchanged.

use effectcraft_raster::{Image, Px};
use rayon::prelude::*;

// ---------------------------------------------------------------- the copy (render::three_d::bokeh)

/// Camera iris (copy of `render::three_d::bokeh::Iris`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Iris {
    /// 0 = Fast Rectangle, else the number of sides (3–10).
    pub sides: u32,
    /// Degrees.
    pub rotation: f64,
    /// −1…1: 1 = circular, negative pinches the sides inwards.
    pub roundness: f64,
    /// Width / height of the aperture.
    pub aspect: f64,
    /// Rim brightness: 0 = none, 1 = the rim is twice as bright (Iris Diffraction Fringe / 100).
    pub fringe: f64,
}

impl Default for Iris {
    fn default() -> Self {
        Iris { sides: 0, rotation: 0.0, roundness: 0.0, aspect: 1.0, fringe: 0.0 }
    }
}

impl Iris {
    /// Normalised boundary distance (1 = circumscribed circle) of the iris at angle `a`.
    fn boundary(&self, a: f64) -> f64 {
        let n = self.sides.max(3) as f64;
        let seg = std::f64::consts::TAU / n;
        let rel = (a - self.rotation.to_radians()).rem_euclid(seg) - seg * 0.5;
        let poly = (std::f64::consts::PI / n).cos() / rel.cos();
        let r = self.roundness.clamp(-1.0, 1.0);
        // Positive: towards the circumscribed circle; negative: the sides bow inwards (the
        // vertices stay put, the edge midpoints move in).
        if r >= 0.0 { poly + (1.0 - poly) * r } else { (poly + (1.0 - poly) * r * 2.0).max(0.05) }
    }

    /// Whether the kernel offset (dx, dy) lies inside an iris of radius `r`.
    fn inside(&self, r: f64, dx: f64, dy: f64) -> bool {
        let a = self.aspect.clamp(0.01, 100.0).sqrt();
        let (u, v) = (dx / a, dy * a);
        let d = u.hypot(v);
        d < 1e-9 || d <= self.boundary(v.atan2(u)) * r
    }

    /// The kernel as horizontal spans: for every row offset `dy`, the (fractional) x extent
    /// `[x0, x1]` of the iris of radius `r` at that height. The iris is convex for roundness ≥ 0;
    /// a pinched iris keeps its outermost extent per row.
    pub fn spans(&self, r: f64) -> Vec<(i32, f64, f64)> {
        let a = self.aspect.clamp(0.01, 100.0).sqrt();
        let (ext_x, ext_y) = (r * a + 1.0, (r / a).ceil() as i32 + 1);
        let mut out = Vec::new();
        for dy in -ext_y..=ext_y {
            let y = dy as f64;
            // Coarse scan, then bisection of both ends.
            let step = 0.5;
            let mut first = None;
            let mut last = None;
            let mut x = -ext_x;
            while x <= ext_x {
                if self.inside(r, x, y) {
                    first.get_or_insert(x);
                    last = Some(x);
                }
                x += step;
            }
            let (Some(f), Some(l)) = (first, last) else { continue };
            let refine = |inside_x: f64, outside_x: f64| {
                let (mut i, mut o) = (inside_x, outside_x);
                for _ in 0..12 {
                    let m = (i + o) * 0.5;
                    if self.inside(r, m, y) { i = m } else { o = m }
                }
                (i + o) * 0.5
            };
            out.push((dy, refine(f, f - step), refine(l, l + step)));
        }
        out
    }
}

/// Prefix sums of each row (per channel): `p[x]` = sum of pixels `0..x`.
pub fn row_prefix(img: &Image) -> Vec<Vec<[f32; 4]>> {
    let w = img.width as usize;
    img.data
        .par_chunks(w.max(1))
        .map(|row| {
            let mut acc = [0.0f32; 4];
            let mut v = Vec::with_capacity(w + 1);
            v.push(acc);
            for p in row {
                for c in 0..4 {
                    acc[c] += p[c];
                }
                v.push(acc);
            }
            v
        })
        .collect()
}

/// Continuous prefix: sum over [0, t) with linear interpolation inside a pixel.
#[inline]
pub fn prefix_at(p: &[[f32; 4]], t: f64) -> [f32; 4] {
    let n = p.len() - 1;
    if t <= 0.0 {
        return [0.0; 4];
    }
    if t >= n as f64 {
        return p[n];
    }
    let i = t.floor() as usize;
    let f = (t - i as f64) as f32;
    let (a, b) = (p[i], p[i + 1]);
    [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f, a[3] + (b[3] - a[3]) * f]
}

/// Gather with span kernels: `(weight, spans)` pairs summed, then normalised by `norm`.
pub fn span_gather(img: &Image, kernels: &[(f32, Vec<(i32, f64, f64)>)], norm: f32) -> Image {
    let pre = row_prefix(img);
    let (w, h) = (img.width as usize, img.height as i64);
    let mut out = Image::new(img.width, img.height);
    let inv = 1.0 / norm;
    out.data.par_chunks_mut(w.max(1)).enumerate().for_each(|(y, row)| {
        for (x, o) in row.iter_mut().enumerate() {
            let mut acc = [0.0f32; 4];
            for (wt, spans) in kernels {
                for &(dy, x0, x1) in spans {
                    let sy = y as i64 + dy as i64;
                    if sy < 0 || sy >= h {
                        continue;
                    }
                    let pr = &pre[sy as usize];
                    let (hi, lo) = (prefix_at(pr, x as f64 + x1 + 0.5), prefix_at(pr, x as f64 + x0 + 0.5));
                    for c in 0..4 {
                        acc[c] += (hi[c] - lo[c]) * wt;
                    }
                }
            }
            *o = acc.map(|v| v * inv);
        }
    });
    out
}

/// Weighted row-span kernels and their normalisation.
pub type Kernels = (Vec<(f32, Vec<(i32, f64, f64)>)>, f32);

/// The bokeh kernel of radius `r` as weighted row spans (see [`Iris::spans`]) and the sum of
/// weights; `None` when the blur does nothing (radius below 0.3 px). Fast Rectangle is the box
/// of the iris' width and height (one span per row covering whole pixels); the diffraction
/// fringe adds the rim as the full iris minus a shrunken one.
pub fn kernel_spans(iris: &Iris, r: f64) -> Option<Kernels> {
    if r < 0.3 {
        return None;
    }
    if iris.sides == 0 {
        let a = iris.aspect.clamp(0.01, 100.0).sqrt();
        let rx = (r * a).round().max(0.0) as i32;
        let ry = (r / a).round().max(0.0) as i32;
        if rx == 0 && ry == 0 {
            return None;
        }
        let spans = (-ry..=ry).map(|dy| (dy, -rx as f64 - 0.5, rx as f64 + 0.5)).collect();
        return Some((vec![(1.0, spans)], ((2 * rx + 1) * (2 * ry + 1)) as f32));
    }
    let outer = iris.spans(r);
    let area = |sp: &[(i32, f64, f64)]| sp.iter().map(|s| (s.2 - s.1) as f32).sum::<f32>();
    let mut kernels = vec![(1.0f32, outer)];
    if iris.fringe > 0.0 {
        let rim = (r * 0.15).max(1.0);
        let inner = if r - rim > 0.5 { iris.spans(r - rim) } else { Vec::new() };
        let f = iris.fringe as f32;
        kernels[0].0 = 1.0 + f;
        kernels.push((-f, inner));
    }
    let norm: f32 = kernels.iter().map(|(wt, sp)| wt * area(sp)).sum();
    (norm > 0.0).then_some((kernels, norm))
}

// ---------------------------------------------------------------- block prefix sums (new)

/// Pixels per prefix block.
pub const BLOCK: u32 = 256;

/// Blocks of a `w`-pixel row (at least 1).
pub fn blocks(w: u32) -> u32 {
    w.div_ceil(BLOCK).max(1)
}

/// The packed prefix image's width for a `w`-pixel image: forward sums, backward sums, block
/// totals.
pub fn packed_width(w: u32) -> u32 {
    2 * w + blocks(w)
}

fn add4(a: Px, b: Px) -> Px {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]]
}

fn sub4(a: Px, b: Px) -> Px {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]]
}

fn mul4(a: Px, s: f32) -> Px {
    [a[0] * s, a[1] * s, a[2] * s, a[3] * s]
}

/// The packed block prefix sums of `img` (`bk_prefix`): row `y`, column `i < w` = the sum of
/// pixels `[block start, i)`; column `w + i` = the sum of `[i, block end)`; column `2w + k` =
/// block `k`'s total (forward order).
pub fn block_prefix(img: &Image) -> Image {
    block_prefix_rows(img, &|_| true)
}

/// [`block_prefix`] of the rows `rows` is true for (the others stay 0: a gather
/// that never reads them).
pub fn block_prefix_rows(img: &Image, rows: &(dyn Fn(usize) -> bool + Sync)) -> Image {
    let w = img.width;
    let pw = packed_width(w);
    let mut out = Image::new(pw, img.height);
    if w == 0 || img.height == 0 {
        return out;
    }
    let (wu, pwu, b) = (w as usize, pw as usize, BLOCK as usize);
    out.data.par_chunks_mut(pwu).enumerate().for_each(|(y, row)| {
        if !rows(y) {
            return;
        }
        let Some(src) = img.data.get(y * wu..(y + 1) * wu) else { return };
        for k in 0..blocks(w) as usize {
            let (s, e) = (k * b, ((k + 1) * b).min(wu));
            let mut acc = [0.0f32; 4];
            for i in s..e {
                row[i] = acc;
                acc = add4(acc, src[i]);
            }
            row[2 * wu + k] = acc;
            let mut acc = [0.0f32; 4];
            for i in (s..e).rev() {
                acc = add4(acc, src[i]);
                row[wu + i] = acc;
            }
        }
    });
    out
}

/// Row `y` of `img` (empty outside it).
fn row_of(img: &Image, y: u32) -> &[Px] {
    let (w, y) = (img.width as usize, y as usize);
    img.data.get(y * w..(y + 1) * w).unwrap_or(&[])
}

/// Pixel `i` of `row`, transparent outside (was `texel(img, x, y)` on the image).
fn at(row: &[Px], i: u32) -> Px {
    row.get(i as usize).copied().unwrap_or([0.0; 4])
}

/// The sum over `[tl, th)` (prefix positions, `0 ≤ tl ≤ th ≤ w`, linear inside a pixel) of a
/// `w`-pixel row `work` (`w > 0`), from its packed prefix row `pre` (`bk_sum`).
/// on row slices (the same arithmetic as on the images before).
fn sum_clamped(pre: &[Px], work: &[Px], w: u32, tl: f32, th: f32) -> Px {
    let row = |c: u32| at(pre, c);
    let px = |i: u32| at(work, i);
    let il = (tl.floor() as u32).min(w - 1);
    let ih = (th.floor() as u32).min(w - 1);
    let (fl, fh) = (tl - il as f32, th - ih as f32);
    let (kl, kh) = (il / BLOCK, ih / BLOCK);
    let (pl, ph) = (px(il), px(ih));
    let fwd_h = add4(row(ih), mul4(ph, fh));
    let bwd_l = sub4(row(w + il), mul4(pl, fl));
    if kl == kh {
        let fwd_l = add4(row(il), mul4(pl, fl));
        let bwd_h = sub4(row(w + ih), mul4(ph, fh));
        let a = sub4(fwd_h, fwd_l);
        let b = sub4(bwd_l, bwd_h);
        return std::array::from_fn(|c| if fwd_h[c].abs() <= bwd_l[c].abs() { a[c] } else { b[c] });
    }
    let mut s = bwd_l;
    for k in kl + 1..kh {
        s = add4(s, row(2 * w + k));
    }
    add4(s, fwd_h)
}

/// The sum over `[tl, th)` (prefix positions, `tl ≤ th`) of row `y` of `work` (`bk_span`):
/// outside the row the pixels are transparent, or with `repeat` the edge pixels repeat.
pub fn span_sum(pre: &Image, work: &Image, y: u32, tl: f32, th: f32, repeat: bool) -> Px {
    span_sum_row(row_of(pre, y), row_of(work, y), work.width, tl, th, repeat)
}

/// [`span_sum`] on a `w`-pixel row `work` and its packed prefix row `pre`.
fn span_sum_row(pre: &[Px], work: &[Px], w: u32, tl: f32, th: f32, repeat: bool) -> Px {
    if w == 0 {
        return [0.0; 4];
    }
    let wf = w as f32;
    let a = tl.clamp(0.0, wf);
    let b = th.clamp(0.0, wf).max(a);
    let mut s = sum_clamped(pre, work, w, a, b);
    if repeat {
        let left = th.min(0.0) - tl.min(0.0);
        let right = th.max(wf) - tl.max(wf);
        s = add4(add4(s, mul4(at(work, 0), left)), mul4(at(work, w - 1), right));
    }
    s
}

/// One gathered pixel (`bk_list`): the weighted span sums of `spans` (`[dy, x0, x1, weight]`
/// each) around `(x, y)`, not yet normalised. Rows outside the image are skipped, or with
/// `repeat` clamped.
pub fn gather_px(pre: &Image, work: &Image, spans: &[[f32; 4]], x: u32, y: u32, repeat: bool) -> Px {
    let h = work.height as i32;
    let mut acc = [0.0f32; 4];
    if h == 0 {
        return acc;
    }
    for s in spans {
        let mut sy = y as i32 + s[0] as i32;
        if sy < 0 || sy >= h {
            if !repeat {
                continue;
            }
            sy = sy.clamp(0, h - 1);
        }
        let tl = x as f32 + s[1] + 0.5;
        let th = x as f32 + s[2] + 0.5;
        acc = add4(acc, mul4(span_sum(pre, work, sy as u32, tl, th, repeat), s[3]));
    }
    acc
}

/// [`gather_px`] of the pixels `x` of row `y` where `live[x]`, into `out[x]`
/// (`out` is zeroed first; the others stay 0). Each pixel adds the same span sums in the same
/// order as [`gather_px`] (bit for bit); the spans go outside the pixels, so each source row is
/// read along once per span instead of 2r + 1 rows per pixel. With `repeat`, a span inside the
/// row skips the edge terms when the edge pixels are finite: they are `edge · 0` there, and adding
/// ±0 leaves a span sum as it is (a sum of finite pixels is never −0: the prefix sums start at +0).
pub fn gather_row(pre: &Image, work: &Image, spans: &[[f32; 4]], y: u32, repeat: bool, live: &[bool], out: &mut [Px]) {
    out.fill([0.0; 4]);
    let (w, h) = (work.width, work.height as i32);
    if h == 0 || w == 0 {
        return;
    }
    let wf = w as f32;
    for s in spans {
        let mut sy = y as i32 + s[0] as i32;
        if sy < 0 || sy >= h {
            if !repeat {
                continue;
            }
            sy = sy.clamp(0, h - 1);
        }
        let (prow, wrow) = (row_of(pre, sy as u32), row_of(work, sy as u32));
        let edges = repeat && !at(wrow, 0).iter().chain(&at(wrow, w - 1)).all(|v| v.is_finite());
        for (x, (o, &on)) in out.iter_mut().zip(live).enumerate() {
            if !on {
                continue;
            }
            let tl = x as f32 + s[1] + 0.5;
            let th = x as f32 + s[2] + 0.5;
            // A reversed span (`th < tl`, which `bokeh::append` never makes) keeps its edge terms.
            let rep = repeat && (edges || tl < 0.0 || th > wf || th < tl);
            *o = add4(*o, mul4(span_sum_row(prow, wrow, w, tl, th, rep), s[3]));
        }
    }
}

// ---------------------------------------------------------------- the invertible boost (new)

/// The largest threshold (the boost's knee runs from the threshold to 1).
pub const MAX_THRESHOLD: f32 = 0.99;
/// The largest gain (Boost 400 %): [`unboost_l`]'s Newton converges to 1e-5 up to about 6.
pub const MAX_GAIN: f32 = 4.0;
/// Newton steps of [`unboost_l`] (the same on the GPU).
pub const NEWTON_STEPS: u32 = 8;

/// `smoothstep(t, 1, l)` and its derivative in `l` (`bk_knee`); `t ≤` [`MAX_THRESHOLD`].
pub fn knee(l: f32, t: f32) -> (f32, f32) {
    let d = 1.0 - t;
    let x = ((l - t) / d).clamp(0.0, 1.0);
    (x * x * (3.0 - 2.0 * x), 6.0 * x * (1.0 - x) / d)
}

/// The boosted luminance: `l · (1 + 4·gain·smoothstep(t, 1, l))`.
pub fn boost_l(l: f32, gain: f32, t: f32) -> f32 {
    let (s, _) = knee(l, t);
    l * (1.0 + 4.0 * gain * s)
}

/// The inverse of [`boost_l`] (`bk_unboost_l`): exact below the threshold and above the knee's
/// top, else [`NEWTON_STEPS`] Newton steps kept inside a shrinking bracket (a step that would
/// leave it bisects instead).
pub fn unboost_l(lb: f32, gain: f32, t: f32) -> f32 {
    let g4 = 4.0 * gain;
    let top = 1.0 + g4;
    if gain <= 0.0 || lb <= t {
        return lb;
    }
    if lb >= top {
        return lb / top;
    }
    let (mut lo, mut hi) = (t, 1.0f32);
    let mut l = t + (lb - t) * (1.0 - t) / (top - t);
    for _ in 0..NEWTON_STEPS {
        let (s, ds) = knee(l, t);
        let f = l * (1.0 + g4 * s) - lb;
        let df = 1.0 + g4 * s + l * g4 * ds;
        if f > 0.0 {
            hi = l;
        } else {
            lo = l;
        }
        let n = l - f / df;
        l = if n >= lo && n <= hi { n } else { (lo + hi) * 0.5 };
    }
    l
}

/// Rec. 709 luminance of straight colour (negatives kept).
pub fn lum(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

/// The boosted straight linear colour (`bk_boost`): luminance through [`boost_l`], chroma lifted
/// by `1 + saturation · smoothstep` (the luminance is kept).
pub fn boost_rgb(c: [f32; 3], gain: f32, t: f32, saturation: f32) -> [f32; 3] {
    let l = lum(c);
    let (s, _) = knee(l, t);
    let k = 1.0 + 4.0 * gain * s;
    let m = 1.0 + saturation * s;
    [(l + (c[0] - l) * m) * k, (l + (c[1] - l) * m) * k, (l + (c[2] - l) * m) * k]
}

/// The inverse of [`boost_rgb`] (`bk_unboost`).
pub fn unboost_rgb(c: [f32; 3], gain: f32, t: f32, saturation: f32) -> [f32; 3] {
    let l = unboost_l(lum(c), gain, t);
    let (s, _) = knee(l, t);
    let k = 1.0 + 4.0 * gain * s;
    let m = 1.0 + saturation * s;
    [l + (c[0] / k - l) / m, l + (c[1] / k - l) / m, l + (c[2] / k - l) / m]
}

#[cfg(test)]
#[path = "bokeh_core_tests.rs"]
mod tests;

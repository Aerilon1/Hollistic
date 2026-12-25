//! Classic (no-AI) upscaling: the CPU reference behind AI Upscale ▸ Model ▸ Classic
//! (no AI), and the candidates `effectcraft-cli upscale-bench` measures against each other.
//!
//! Written clean-room from the published descriptions of the methods (no code read or copied):
//!
//! - [`Method::Bicubic`] — Catmull-Rom, separable (the baseline the compositor already has).
//! - [`Method::Lanczos3`] — windowed sinc, 3 lobes, separable (the classic "sharp" baseline).
//! - [`Method::Lanczos3Clamped`] — the same with its ringing clamped to the four nearest input
//!   pixels' range (a separable form of the anti-ringing resamplers).
//! - [`Method::Ewa`] — elliptical weighted average with a Jinc (Bessel) kernel windowed by a wider
//!   Jinc, 3 lobes (radius 3.2383 input pixels): round, so diagonal edges don't stair-step like a
//!   separable filter's; its ringing is clamped to the four nearest input pixels' range.
//! - [`Method::Easu`] — edge-adaptive: a Lanczos-2 kernel over the 4×4 neighbourhood, rotated to
//!   the local luma gradient, stretched along an edge (smooth lines, no jaggies) and narrowed across
//!   it, with a negative lobe that is full on clean edges and halved in texture; clamped to the four
//!   nearest input pixels' range.
//! - [`Method::Edi`] — edge-directed interpolation for line art: the size is doubled (twice for
//!   more than 2×) by filling each new pixel along whichever diagonal / axis the image varies least
//!   on (a directional-cubic scheme), then resampled to the exact output grid with Catmull-Rom.
//!
//! [`sharpen`] is the robust contrast-adaptive sharpening that follows a resample: a 4-neighbour
//! negative lobe whose weight is limited, per pixel, so the result never leaves its neighbours'
//! range (no halo can appear). [`upscale`] is the effect's pipeline (the bench's pick: clamped
//! Lanczos-3, then [`sharpen`]).
//!
//! Geometry: output pixel `x` (centre `x + 0.5`) is input point `(x + 0.5) / ratio`, the size math
//! of every AI Upscale result (`Buf::scale` × ratio), so a layer's points keep their place.
//! Images are premultiplied RGBA; every filter runs on all four channels alike, so straight colour
//! never shifts. Deterministic: `rayon` maps only, no reductions across pixels.

use std::sync::OnceLock;

use effectcraft_raster::{Image, Px};
use rayon::prelude::*;

/// The output's version: a change of any method's pixels moves it (AI Upscale's cache keys
/// include it, so an older result is never reused).
pub const VERSION: u32 = 2; // The sharpening ignores channels flat to rounding

/// The resampling methods.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Method {
    Bicubic,
    Lanczos3,
    Lanczos3Clamped,
    Ewa,
    Easu,
    Edi,
}

impl Method {
    pub const ALL: [Method; 6] = [Method::Bicubic, Method::Lanczos3, Method::Lanczos3Clamped, Method::Ewa, Method::Easu, Method::Edi];

    /// The bench's name.
    pub fn name(self) -> &'static str {
        match self {
            Method::Bicubic => "bicubic",
            Method::Lanczos3 => "lanczos3",
            Method::Lanczos3Clamped => "lanczos3ar",
            Method::Ewa => "ewa",
            Method::Easu => "easu",
            Method::Edi => "edi",
        }
    }

    pub fn parse(s: &str) -> Option<Method> {
        Method::ALL.into_iter().find(|m| m.name() == s)
    }

    /// The baselines run raw (no anti-ring clamp): they show what the clamp buys.
    pub fn is_baseline(self) -> bool {
        matches!(self, Method::Bicubic | Method::Lanczos3)
    }
}

/// The controls of the effect's classic pipeline.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Opts {
    /// 0..1: the robust sharpening after the resample (0 = none).
    pub sharpness: f32,
    /// 0..1: how far ringing is clamped to the nearest input pixels' range (1 = fully).
    pub anti_ring: f32,
}

impl Default for Opts {
    fn default() -> Self {
        Opts { sharpness: DEFAULT_SHARPNESS, anti_ring: 1.0 }
    }
}

/// The effect's default Sharpness (0..1).
pub const DEFAULT_SHARPNESS: f32 = 0.5;

/// The size of a `w × h` image × `ratio` (a partly covered last row or column counts), at least 1.
pub fn size_for(w: u32, h: u32, ratio: f64) -> (u32, u32) {
    let side = |n: u32| {
        let v = (f64::from(n) * ratio - 1e-9).ceil();
        if v.is_finite() { v.clamp(1.0, f64::from(u32::MAX)) as u32 } else { 1 }
    };
    (side(w), side(h))
}

/// The effect's pipeline: `img` to `w × h`, output pixel `x` = input point `(x + 0.5) / ratio`:
/// the clamped Lanczos-3, then [`sharpen`]: the bench's pick for live action and line art alike
/// (the edge-directed path tied it on line art at about three times the cost, so no line-art mode).
pub fn upscale(img: &Image, w: u32, h: u32, ratio: f64, o: &Opts) -> Image {
    let out = resample(img, Method::Lanczos3Clamped, w, h, ratio, o.anti_ring);
    if !o.sharpness.is_finite() || o.sharpness <= 0.0 {
        return out;
    }
    sharpen(&out, o.sharpness)
}

/// `img` resampled to `w × h` by `m` (output pixel `x` = input point `(x + 0.5) / ratio`), with
/// ringing clamped by `anti_ring` (0..1; the baselines ignore it). An empty input, a zero size or
/// a ratio that isn't finite and positive: a transparent `w × h`.
pub fn resample(img: &Image, m: Method, w: u32, h: u32, ratio: f64, anti_ring: f32) -> Image {
    if img.is_empty() || w == 0 || h == 0 || !ratio.is_finite() || ratio <= 0.0 || img.data.len() != img.width as usize * img.height as usize {
        return Image::new(w, h);
    }
    let ring = if anti_ring.is_finite() { anti_ring.clamp(0.0, 1.0) } else { 1.0 };
    match m {
        Method::Bicubic => separable(img, w, h, ratio, 2.0, &catmull_rom, None),
        Method::Lanczos3 => separable(img, w, h, ratio, 3.0, &lanczos3, None),
        Method::Lanczos3Clamped => separable(img, w, h, ratio, 3.0, &lanczos3, Some(ring)),
        Method::Ewa => gather(img, w, h, ratio, ring, &ewa_px),
        Method::Easu => {
            let lum = luma_plane(img);
            gather(img, w, h, ratio, ring, &|img, cx, cy, scale| easu_px(img, &lum, cx, cy, scale))
        }
        Method::Edi => edi(img, w, h, ratio, ring),
    }
}

// ---------------------------------------------------------------- shared pieces

/// Rec. 709 luma of a premultiplied pixel.
#[inline]
fn luma(p: Px) -> f32 {
    0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]
}

fn luma_plane(img: &Image) -> Vec<f32> {
    img.data.par_iter().map(|p| luma(*p)).collect()
}

/// Premultiplied invariants after a filter with negative lobes: no negative channel, alpha ≤ 1.
#[inline]
fn tidy(p: Px) -> Px {
    let a = if p[3].is_finite() { p[3].clamp(0.0, 1.0) } else { 0.0 };
    let c = |v: f32| if v.is_finite() { v.max(0.0) } else { 0.0 };
    [c(p[0]), c(p[1]), c(p[2]), a]
}

#[inline]
fn anti_ring_at(img: &Image, x0: i64, y0: i64, p: Px, ring: f32) -> Px {
    let q = [
        img.get_clamped(x0, y0),
        img.get_clamped(x0.saturating_add(1), y0),
        img.get_clamped(x0, y0.saturating_add(1)),
        img.get_clamped(x0.saturating_add(1), y0.saturating_add(1)),
    ];
    let mut o = p;
    for (k, v) in o.iter_mut().enumerate() {
        let mn = q[0][k].min(q[1][k]).min(q[2][k]).min(q[3][k]);
        let mx = q[0][k].max(q[1][k]).max(q[2][k]).max(q[3][k]);
        *v += (v.clamp(mn, mx) - *v) * ring;
    }
    o
}

/// `p` pulled toward the per-channel range of the four input pixels around `(cx, cy)` (input
/// index space: pixel `i` at `i`) by `ring` (1 = clamped).
#[inline]
fn anti_ring(img: &Image, cx: f64, cy: f64, p: Px, ring: f32) -> Px {
    if ring <= 0.0 {
        return p;
    }
    anti_ring_at(img, cx.floor() as i64, cy.floor() as i64, p, ring)
}

/// The input point of output index `o` (input index space: pixel `i` at `i`).
#[inline]
fn src_pos(o: u32, ratio: f64) -> f64 {
    (f64::from(o) + 0.5) / ratio - 0.5
}

/// A per-output-pixel resampler: `f(img, cx, cy, kernel scale)` at each output pixel's input
/// point, then the anti-ring clamp and [`tidy`].
fn gather(img: &Image, w: u32, h: u32, ratio: f64, ring: f32, f: &(dyn Fn(&Image, f64, f64, f64) -> Px + Sync)) -> Image {
    // Shrinking widens the kernel (an anti-aliased minify); bounded so the taps stay few.
    let scale = ratio.clamp(0.25, 1.0);
    let mut out = Image::new(w, h);
    out.data.par_chunks_mut(w as usize).enumerate().for_each(|(y, row)| {
        let cy = src_pos(y as u32, ratio);
        for (x, o) in row.iter_mut().enumerate() {
            let cx = src_pos(x as u32, ratio);
            let p = f(img, cx, cy, scale);
            *o = tidy(anti_ring(img, cx, cy, p, ring));
        }
    });
    out
}

// ---------------------------------------------------------------- separable baselines

fn sinc(x: f64) -> f64 {
    if x.abs() < 1e-9 {
        1.0
    } else {
        let t = std::f64::consts::PI * x;
        t.sin() / t
    }
}

fn lanczos3(x: f64) -> f64 {
    if x.abs() < 3.0 { sinc(x) * sinc(x / 3.0) } else { 0.0 }
}

fn catmull_rom(x: f64) -> f64 {
    let x = x.abs();
    if x < 1.0 {
        1.5 * x * x * x - 2.5 * x * x + 1.0
    } else if x < 2.0 {
        -0.5 * x * x * x + 2.5 * x * x - 4.0 * x + 2.0
    } else {
        0.0
    }
}

/// Flattened per-axis tap table: `(first, start_in_weights, len, floor)` per output pixel.
struct TapTable {
    items: Vec<(i64, usize, usize, i64)>,
    weights: Vec<f32>,
}

/// The first input index, floor, and normalised weights of each output index along one axis,
/// stored flat with one shared f64 scratch buffer (avoids per-output-pixel heap allocations).
fn flat_taps(n_out: u32, ratio: f64, radius: f64, k: &dyn Fn(f64) -> f64) -> TapTable {
    let scale = ratio.clamp(0.25, 1.0);
    let support = radius / scale;
    let approx_taps = (support * 2.0).ceil().max(1.0) as usize + 2;
    let mut items = Vec::with_capacity(n_out as usize);
    let mut weights = Vec::with_capacity(n_out as usize * approx_taps);
    let mut scratch = Vec::with_capacity(approx_taps);
    for o in 0..n_out {
        let c = src_pos(o, ratio);
        let floor = c.floor() as i64;
        let (i0, i1) = ((c - support).ceil() as i64, (c + support).floor() as i64);
        scratch.clear();
        let mut s = 0.0f64;
        for i in i0..=i1 {
            let w = k((c - i as f64) * scale);
            s += w;
            scratch.push(w);
        }
        let s = if s.abs() > 1e-9 { s } else { 1.0 };
        let start = weights.len();
        weights.extend(scratch.iter().map(|v| (v / s) as f32));
        items.push((i0, start, scratch.len(), floor));
    }
    TapTable { items, weights }
}

/// One output index of [`upscale`]'s clamped Lanczos-3 along an axis, for the GPU
/// kernels (`effectcraft-gpu`'s `upscale_classic`), which run these exact taps.
#[derive(Clone, Debug, PartialEq)]
pub struct Tap {
    /// The input index of the first weight (edges repeat).
    pub first: i64,
    /// The input index left of the output pixel's input point (the anti-ring clamp's pair).
    pub floor: i64,
    /// The normalised weights, in order.
    pub weights: Vec<f32>,
}

/// [`upscale`]'s Lanczos-3 taps of the `n_out` output indices of one axis at
/// `ratio` (the CPU path's own numbers).
pub fn lanczos3_taps(n_out: u32, ratio: f64) -> Vec<Tap> {
    let table = flat_taps(n_out, ratio, 3.0, &lanczos3);
    table.items.into_iter().map(|(first, start, len, floor)| Tap { first, floor, weights: table.weights[start..start + len].to_vec() }).collect()
}

/// [`sharpen`]'s strongest negative lobe (the GPU kernel's limit too).
pub const SHARPEN_LOBE: f32 = SHARPEN_LOBE_MAX;

/// A separable resample with kernel `k` of `radius` (rows first, then columns), optionally fusing
/// [`anti_ring_at`] directly into the vertical pass so the image is traversed once.
fn separable(img: &Image, w: u32, h: u32, ratio: f64, radius: f64, k: &dyn Fn(f64) -> f64, ring: Option<f32>) -> Image {
    let tx = flat_taps(w, ratio, radius, k);
    let ty = flat_taps(h, ratio, radius, k);
    let ring = ring.filter(|&r| r > 0.0);
    let mut tmp = Image::new(w, img.height);
    tmp.data.par_chunks_mut(w as usize).enumerate().for_each(|(y, row)| {
        for (o, &(i0, start, len, _)) in row.iter_mut().zip(&tx.items) {
            let ws = &tx.weights[start..start + len];
            let mut a = [0.0f32; 4];
            for (j, &wt) in ws.iter().enumerate() {
                let p = img.get_clamped(i0 + j as i64, y as i64);
                for c in 0..4 {
                    a[c] += p[c] * wt;
                }
            }
            *o = a;
        }
    });
    let mut out = Image::new(w, h);
    out.data.par_chunks_mut(w as usize).enumerate().for_each(|(y, row)| {
        let Some(&(i0, start, len, y_floor)) = ty.items.get(y) else { return };
        let ws = &ty.weights[start..start + len];
        for (x, o) in row.iter_mut().enumerate() {
            let mut a = [0.0f32; 4];
            for (j, &wt) in ws.iter().enumerate() {
                let p = tmp.get_clamped(x as i64, i0 + j as i64);
                for c in 0..4 {
                    a[c] += p[c] * wt;
                }
            }
            let p = tidy(a);
            *o = match ring {
                Some(r) => {
                    let x_floor = tx.items.get(x).map_or(0, |t| t.3);
                    tidy(anti_ring_at(img, x_floor, y_floor, p, r))
                }
                None => p,
            };
        }
    });
    out
}

// ---------------------------------------------------------------- EWA Jinc

/// The Jinc kernel's radius: its third zero (input pixels).
const EWA_RADIUS: f64 = 3.238_315_484_166_236;
/// Jinc's first zero (the window is Jinc stretched so this lands on [`EWA_RADIUS`]).
const JINC_ZERO1: f64 = 1.219_669_891_266_504_5;
/// Entries of the kernel table over r² in [0, R²].
const EWA_LUT: usize = 4096;

/// Bessel J1 by its integral form, (1/π)∫₀^π cos(τ − x sin τ) dτ (Simpson, 256 intervals; exact
/// to ~1e-9 over the kernel's range).
fn bessel_j1(x: f64) -> f64 {
    const N: usize = 256;
    let h = std::f64::consts::PI / N as f64;
    let f = |t: f64| (t - x * t.sin()).cos();
    let mut s = f(0.0) + f(std::f64::consts::PI);
    for i in 1..N {
        s += f(i as f64 * h) * if i % 2 == 1 { 4.0 } else { 2.0 };
    }
    s * h / 3.0 / std::f64::consts::PI
}

/// Jinc normalised to 1 at 0: 2·J1(πr)/(πr).
fn jinc(r: f64) -> f64 {
    if r.abs() < 1e-9 {
        1.0
    } else {
        let t = std::f64::consts::PI * r;
        2.0 * bessel_j1(t) / t
    }
}

/// The windowed Jinc weight's table over r² in [0, R²].
fn ewa_table() -> &'static [f32] {
    static T: OnceLock<Vec<f32>> = OnceLock::new();
    T.get_or_init(|| {
        let r2max = EWA_RADIUS * EWA_RADIUS;
        (0..=EWA_LUT)
            .map(|i| {
                let r = (i as f64 / EWA_LUT as f64 * r2max).sqrt();
                (jinc(r) * jinc(r * JINC_ZERO1 / EWA_RADIUS)) as f32
            })
            .collect()
    })
}

/// Table `t` (entries evenly over r² in [0, `max`]) at `r2`, linearly; outside: 0.
#[inline]
fn lut(t: &[f32], r2: f32, max: f32) -> f32 {
    if !(r2 >= 0.0 && r2 < max) {
        return 0.0;
    }
    let f = r2 / max * t.len().saturating_sub(1) as f32;
    let i = f as usize;
    let (a, b) = (t.get(i).copied().unwrap_or(0.0), t.get(i + 1).copied().unwrap_or(0.0));
    a + (b - a) * (f - i as f32)
}

fn ewa_px(img: &Image, cx: f64, cy: f64, scale: f64) -> Px {
    let t = ewa_table();
    let r2max = (EWA_RADIUS * EWA_RADIUS) as f32;
    let reach = EWA_RADIUS / scale;
    let (x0, x1) = ((cx - reach).ceil() as i64, (cx + reach).floor() as i64);
    let (y0, y1) = ((cy - reach).ceil() as i64, (cy + reach).floor() as i64);
    let mut a = [0.0f32; 4];
    let mut ws = 0.0f32;
    for y in y0..=y1 {
        let dy = (y as f64 - cy) * scale;
        for x in x0..=x1 {
            let dx = (x as f64 - cx) * scale;
            let wt = lut(t, (dx * dx + dy * dy) as f32, r2max);
            if wt == 0.0 {
                continue;
            }
            let p = img.get_clamped(x, y);
            for c in 0..4 {
                a[c] += p[c] * wt;
            }
            ws += wt;
        }
    }
    if ws.abs() < 1e-6 {
        return img.sample_bilinear_clamped(cx + 0.5, cy + 0.5);
    }
    a.map(|v| v / ws)
}

// ---------------------------------------------------------------- edge-adaptive (EASU-style)

/// Entries of the Lanczos-2 table over r² in [0, 4].
const L2_LUT: usize = 1024;

/// Lanczos-2's table over r² in [0, 4].
fn l2_table() -> &'static [f32] {
    static T: OnceLock<Vec<f32>> = OnceLock::new();
    T.get_or_init(|| {
        (0..=L2_LUT)
            .map(|i| {
                let r = (i as f64 / L2_LUT as f64 * 4.0).sqrt();
                (sinc(r) * sinc(r / 2.0)) as f32
            })
            .collect()
    })
}

/// How clean an edge three samples along one axis make (0..1): 1 for a step or a ramp (the
/// outer difference is as large as the larger inner one), 0 for a one-pixel line or noise (the
/// sides agree while the centre differs).
#[inline]
fn edgeness(l: f32, c: f32, r: f32) -> f32 {
    let m = (r - c).abs().max((c - l).abs());
    if m < 1e-6 { 0.0 } else { ((r - l).abs() / m).clamp(0.0, 1.0) }
}

fn easu_px(img: &Image, lum: &[f32], cx: f64, cy: f64, scale: f64) -> Px {
    let t = l2_table();
    let (bx, by) = (cx.floor() as i64, cy.floor() as i64);
    let (fx, fy) = ((cx - bx as f64) as f32, (cy - by as f64) as f32);
    let (w, h) = (i64::from(img.width), i64::from(img.height));
    let l = |x: i64, y: i64| -> f32 {
        let (x, y) = (x.clamp(0, w - 1), y.clamp(0, h - 1));
        lum.get((y * w + x) as usize).copied().unwrap_or(0.0)
    };
    // The gradient and the edge's cleanness at the four nearest pixels, bilinearly weighted.
    let (mut gx, mut gy, mut len) = (0.0f32, 0.0f32, 0.0f32);
    for (j, wy) in [(0i64, 1.0 - fy), (1, fy)] {
        for (i, wx) in [(0i64, 1.0 - fx), (1, fx)] {
            let wt = wx * wy;
            let (x, y) = (bx + i, by + j);
            let (lc, ll, lr, lu, ld) = (l(x, y), l(x - 1, y), l(x + 1, y), l(x, y - 1), l(x, y + 1));
            gx += (lr - ll) * wt;
            gy += (ld - lu) * wt;
            len += 0.5 * (edgeness(ll, lc, lr) + edgeness(lu, lc, ld)) * wt;
        }
    }
    let g2 = gx * gx + gy * gy;
    let (dx, dy, len) = if g2 > 1e-12 {
        let g = g2.sqrt();
        // A faint gradient (noise, a smooth ramp) stays isotropic: full adaptation from a
        // two-pixel luma difference of 1/8 up.
        (gx / g, gy / g, len * len * (g * 8.0).min(1.0))
    } else {
        (1.0, 0.0, 0.0)
    };
    // Across the edge (along the gradient) the kernel narrows a little; along it, it stretches.
    let across = 1.0 + 0.2 * len;
    let along = 1.0 / (1.0 + len);
    let lobe = 0.5 + 0.5 * len;
    let mut a = [0.0f32; 4];
    let mut ws = 0.0f32;
    let s = scale as f32;
    for j in -1..=2i64 {
        for i in -1..=2i64 {
            let (ox, oy) = (((bx + i) as f64 - cx) as f32 * s, ((by + j) as f64 - cy) as f32 * s);
            let u = (ox * dx + oy * dy) * across;
            let v = (-ox * dy + oy * dx) * along;
            let mut wt = lut(t, u * u + v * v, 4.0);
            if wt == 0.0 {
                continue;
            }
            if wt < 0.0 {
                wt *= lobe;
            }
            let p = img.get_clamped(bx + i, by + j);
            for c in 0..4 {
                a[c] += p[c] * wt;
            }
            ws += wt;
        }
    }
    if ws.abs() < 1e-6 {
        return img.sample_bilinear_clamped(cx + 0.5, cy + 0.5);
    }
    a.map(|v| v / ws)
}

// ---------------------------------------------------------------- edge-directed (line art)

/// The four-tap cubic midpoint weights (−1, 9, 9, −1) / 16.
#[inline]
fn mid4(a: Px, b: Px, c: Px, d: Px) -> Px {
    let mut o = [0.0f32; 4];
    for k in 0..4 {
        o[k] = (9.0 * (b[k] + c[k]) - a[k] - d[k]) / 16.0;
    }
    o
}

/// The two directional estimates mixed by how much the image varies along each direction
/// (`v1` along the first, `v2` along the second): one wins outright past a 15 % difference,
/// else inverse-power weights.
#[inline]
fn directional(p1: Px, v1: f32, p2: Px, v2: f32) -> Px {
    let (v1, v2) = (f64::from(v1) * 255.0, f64::from(v2) * 255.0);
    if (1.0 + v1) / (1.0 + v2) > 1.15 {
        return p2;
    }
    if (1.0 + v2) / (1.0 + v1) > 1.15 {
        return p1;
    }
    let w1 = 1.0 / (1.0 + v1.powi(5));
    let w2 = 1.0 / (1.0 + v2.powi(5));
    let s = w1 + w2;
    let (w1, w2) = ((w1 / s) as f32, (w2 / s) as f32);
    [0, 1, 2, 3].map(|k| p1[k] * w1 + p2[k] * w2)
}

/// `src` doubled by edge-directed interpolation: output index `2i` holds input pixel `i`.
fn edi_double(src: &Image) -> Image {
    let (w, h) = (i64::from(src.width), i64::from(src.height));
    let lum = luma_plane(src);
    let o = |x: i64, y: i64| src.get_clamped(x, y);
    let ol = |x: i64, y: i64| lum.get((y.clamp(0, h - 1) * w + x.clamp(0, w - 1)) as usize).copied().unwrap_or(0.0);
    // Step 1: the centres of each 2×2 quad (between input (i, j) and (i + 1, j + 1)).
    let mut diag = Image::new(src.width, src.height);
    diag.data.par_chunks_mut(src.width as usize).enumerate().for_each(|(j, row)| {
        let j = j as i64;
        for (i, d) in row.iter_mut().enumerate() {
            let i = i as i64;
            // Variation along "\" (down-right) and "/" (up-right) over the 4×4 window.
            let (mut vd, mut vu) = (0.0f32, 0.0f32);
            for y in j - 1..=j + 1 {
                for x in i - 1..=i + 1 {
                    vd += (ol(x, y) - ol(x + 1, y + 1)).abs();
                    vu += (ol(x, y + 1) - ol(x + 1, y)).abs();
                }
            }
            let pd = mid4(o(i - 1, j - 1), o(i, j), o(i + 1, j + 1), o(i + 2, j + 2));
            let pu = mid4(o(i - 1, j + 2), o(i, j + 1), o(i + 1, j), o(i + 2, j - 1));
            *d = directional(pd, vd, pu, vu);
        }
    });
    let dlum = luma_plane(&diag);
    // The known samples of the doubled grid: input pixels at (even, even), quad centres at
    // (odd, odd); clamped to the grid (an index past an edge repeats the edge's own kind).
    let known = |x: i64, y: i64| -> (Px, f32) {
        if x.rem_euclid(2) == 0 {
            let (i, j) = (x.div_euclid(2), y.div_euclid(2));
            (o(i, j), ol(i, j))
        } else {
            let (i, j) = ((x - 1).div_euclid(2).clamp(0, w - 1), (y - 1).div_euclid(2).clamp(0, h - 1));
            let k = (j * w + i) as usize;
            (diag.data.get(k).copied().unwrap_or([0.0; 4]), dlum.get(k).copied().unwrap_or(0.0))
        }
    };
    let (ow, oh) = (src.width * 2, src.height * 2);
    let mut out = Image::new(ow, oh);
    out.data.par_chunks_mut(ow as usize).enumerate().for_each(|(y, row)| {
        let y = y as i64;
        for (x, px) in row.iter_mut().enumerate() {
            let x = x as i64;
            *px = match (x % 2, y % 2) {
                (0, 0) => o(x / 2, y / 2),
                (1, 1) => known(x, y).0,
                _ => {
                    // Step 2: the rest, along the row or the column of known samples.
                    let k = |a: i64, b: i64| known(x + a, y + b);
                    let lk = |a: i64, b: i64| k(a, b).1;
                    let vh = (lk(-1, 0) - lk(1, 0)).abs()
                        + (lk(-1, -2) - lk(1, -2)).abs()
                        + (lk(-1, 2) - lk(1, 2)).abs()
                        + (lk(-2, -1) - lk(0, -1)).abs()
                        + (lk(0, -1) - lk(2, -1)).abs()
                        + (lk(-2, 1) - lk(0, 1)).abs()
                        + (lk(0, 1) - lk(2, 1)).abs();
                    let vv = (lk(0, -1) - lk(0, 1)).abs()
                        + (lk(-2, -1) - lk(-2, 1)).abs()
                        + (lk(2, -1) - lk(2, 1)).abs()
                        + (lk(-1, -2) - lk(-1, 0)).abs()
                        + (lk(-1, 0) - lk(-1, 2)).abs()
                        + (lk(1, -2) - lk(1, 0)).abs()
                        + (lk(1, 0) - lk(1, 2)).abs();
                    let ph = mid4(k(-3, 0).0, k(-1, 0).0, k(1, 0).0, k(3, 0).0);
                    let pv = mid4(k(0, -3).0, k(0, -1).0, k(0, 1).0, k(0, 3).0);
                    directional(ph, vh, pv, vv)
                }
            };
        }
    });
    out
}

/// Catmull-Rom of `img` at index point `(x, y)` (sample `i` at `i`), edges repeated.
fn cubic_at(img: &Image, x: f64, y: f64) -> Px {
    let (x0, y0) = (x.floor(), y.floor());
    let (tx, ty) = (x - x0, y - y0);
    let wx = [catmull_rom(tx + 1.0), catmull_rom(tx), catmull_rom(1.0 - tx), catmull_rom(2.0 - tx)];
    let wy = [catmull_rom(ty + 1.0), catmull_rom(ty), catmull_rom(1.0 - ty), catmull_rom(2.0 - ty)];
    let (x0, y0) = (x0 as i64, y0 as i64);
    let mut a = [0.0f32; 4];
    for (j, wyj) in wy.iter().enumerate() {
        for (i, wxi) in wx.iter().enumerate() {
            let p = img.get_clamped(x0 - 1 + i as i64, y0 - 1 + j as i64);
            let k = (wxi * wyj) as f32;
            for c in 0..4 {
                a[c] += p[c] * k;
            }
        }
    }
    a
}

/// The largest doubled image the edge-directed path builds (pixels), so a huge ratio can't size
/// a buffer past what the effect would ever output.
const EDI_MAX_PIXELS: u64 = 16384 * 16384;

fn edi(img: &Image, w: u32, h: u32, ratio: f64, ring: f32) -> Image {
    // Doublings: enough to reach the ratio (1 to 3), fewer when the buffer would be too large.
    let mut g = img.clone();
    let mut n = 0u32;
    while n < 3 && (n == 0 || f64::from(1u32 << n) < ratio) {
        let px = u64::from(g.width) * 2 * u64::from(g.height) * 2;
        if px > EDI_MAX_PIXELS {
            break;
        }
        g = edi_double(&g);
        n += 1;
    }
    let k = f64::from(1u32 << n);
    let mut out = Image::new(w, h);
    out.data.par_chunks_mut(w as usize).enumerate().for_each(|(y, row)| {
        let cy = src_pos(y as u32, ratio);
        // Input index point c is doubled-grid index c·2ⁿ (index 2ⁿ·i holds input pixel i).
        let gy = cy * k;
        for (x, o) in row.iter_mut().enumerate() {
            let cx = src_pos(x as u32, ratio);
            let p = cubic_at(&g, cx * k, gy);
            *o = tidy(anti_ring(img, cx, cy, p, ring));
        }
    });
    out
}

// ---------------------------------------------------------------- robust sharpening

/// The strongest negative lobe [`sharpen`] uses (−0.25 would divide by zero).
const SHARPEN_LOBE_MAX: f32 = 0.1875;

/// A channel whose neighbourhood spans no more than this (relative above 1; a 40th of
/// an 8-bit level, so what it could overshoot is invisible) doesn't limit [`sharpen`]'s lobe: its
/// limit, a ratio of two differences that small, is mostly float rounding, and the lobe is shared
/// by the channels (a noisy limit from a flat channel moved the sharpening of the others).
pub const FLAT: f32 = 1e-4;

/// Robust contrast-adaptive sharpening of `img` (premultiplied), `sharpness` 0..1: each pixel
/// becomes `(c + l·(n + s + e + w)) / (1 + 4l)` with a negative `l` limited so no channel leaves
/// the range of the pixel and its four neighbours (no halo, no clipping), scaled by `sharpness`.
pub fn sharpen(img: &Image, sharpness: f32) -> Image {
    let s = if sharpness.is_finite() { sharpness.clamp(0.0, 1.0) } else { 0.0 };
    if s == 0.0 || img.is_empty() || img.data.len() != img.width as usize * img.height as usize {
        return img.clone();
    }
    let mut out = Image::new(img.width, img.height);
    out.data.par_chunks_mut(img.width as usize).enumerate().for_each(|(y, row)| {
        let y = y as i64;
        for (x, o) in row.iter_mut().enumerate() {
            let x = x as i64;
            let c = img.get_clamped(x, y);
            let nb = [img.get_clamped(x, y - 1), img.get_clamped(x, y + 1), img.get_clamped(x - 1, y), img.get_clamped(x + 1, y)];
            let mut l = -SHARPEN_LOBE_MAX;
            for k in 0..4 {
                let sum = nb[0][k] + nb[1][k] + nb[2][k] + nb[3][k];
                let mn = nb.iter().fold(c[k], |m, p| m.min(p[k]));
                let mx = nb.iter().fold(c[k], |m, p| m.max(p[k]));
                // A channel flat to within [`FLAT`] can't halo: it doesn't limit the lobe
                // (an unclamped resample leaves alpha 1 − 1 ulp at some pixels, which turned their
                // sharpening off: the lobe's limit is a ratio of two rounding errors there).
                if mx - mn <= FLAT * mx.abs().max(1.0) {
                    continue;
                }
                // (c + l·S)/(1 + 4l) ≥ mn ⇔ l·(S − 4mn) ≥ mn − c.
                let lo = sum - 4.0 * mn;
                if lo > 1e-7 {
                    l = l.max((mn - c[k]) / lo);
                }
                // (c + l·S)/(1 + 4l) ≤ mx ⇔ l·(S − 4mx) ≤ mx − c (S − 4mx < 0 flips it).
                let hi = sum - 4.0 * mx;
                if hi < -1e-7 {
                    l = l.max((mx - c[k]) / hi);
                }
            }
            let l = l.min(0.0) * s;
            let d = 1.0 + 4.0 * l;
            if d <= 1e-3 {
                *o = c;
                continue;
            }
            *o = tidy([0, 1, 2, 3].map(|k| (c[k] + l * (nb[0][k] + nb[1][k] + nb[2][k] + nb[3][k])) / d));
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A huge input position used to overflow the `+ 1` neighbour index after the `as i64` cast.
    #[test]
    fn anti_ring_survives_extreme_positions() {
        let img = Image::filled(2, 2, [0.5; 4]);
        for v in [f64::MAX, -f64::MAX, f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            let _ = anti_ring(&img, v, v, [0.1; 4], 1.0);
            let _ = anti_ring(&img, 0.5, v, [0.1; 4], 1.0);
        }
    }

    #[test]
    fn fused_lanczos3_clamped_is_bit_identical_to_two_pass() {
        let mut img = Image::new(23, 17);
        for y in 0..17 {
            for x in 0..23 {
                let v = if x < 11 { 0.1 } else { 0.9 };
                let a = if x < 3 && y < 3 { 0.25 } else { 1.0 };
                img.set(x, y, [v * a, (1.0 - v) * 0.5 * a, v * 0.3 * a, a]);
            }
        }
        for (ratio, ring) in [(2.0, 1.0f32), (2.75, 0.65), (4.0, 1.0), (2.0, 0.0)] {
            let (w, h) = size_for(img.width, img.height, ratio);
            let raw = resample(&img, Method::Lanczos3, w, h, ratio, ring);
            let mut unfused = raw.clone();
            unfused.data.par_chunks_mut(w as usize).enumerate().for_each(|(y, row)| {
                let cy = src_pos(y as u32, ratio);
                for (x, o) in row.iter_mut().enumerate() {
                    *o = tidy(anti_ring(&img, src_pos(x as u32, ratio), cy, *o, ring));
                }
            });
            let fused = resample(&img, Method::Lanczos3Clamped, w, h, ratio, ring);
            assert_eq!(fused.data, unfused.data, "ratio {ratio} ring {ring}");
        }
        let no_sharp = upscale(&img, 46, 34, 2.0, &Opts { sharpness: 0.0, anti_ring: 1.0 });
        assert_eq!(no_sharp.data, resample(&img, Method::Lanczos3Clamped, 46, 34, 2.0, 1.0).data);
    }
}

//! Pixel Motion Blur ▸ Method ▸ Vector Smear: the frame smeared in one pass
//! along its own motion vectors to the neighbouring frames, as a vector motion blur plug-in does.
//!
//! Upstream's method (Sampled Frames) builds each shutter instant between two frames along a
//! block-matching field and, where the two warped frames disagree (a fast part whose vectors are
//! off), falls back to a cross-fade of the unwarped frames: averaged over the shutter, a fast part
//! (a scarf whipping 300 px in an animation cut) became two or three see-through copies of itself, the
//! "warp errors" of the user's imported project (Comp 1 frames 358-361).
//!
//! Here no in-between is made:
//! 1. **Vectors:** the coarse-to-fine block search (`raster::flow::block_flow_window`: a 4-level
//!    pyramid, so a [`SEARCH_RADIUS`] at its top reaches 8 × as far at full size) from this frame
//!    to the frame after it and to the frame before it, on a working copy whose long side is at
//!    most [`WORK_SIDE`]. Neighbouring frames are the layer's own (source, masks and the effects
//!    before this one) at ± one comp frame.
//! 2. **Fail-safe:** a side whose frame is another shot (dissimilarity over the cut threshold) is
//!    dropped. Per pixel, a side's vector counts only where the frame it points into matches
//!    (luma error averaged over a 9 × 9 box under [`MATCH_ERROR`]); where both count and agree they
//!    are averaged, else the better match is taken; where neither counts the motion is zero, so
//!    the pixel stays sharp instead of ghosting.
//! 3. **Smear:** the vectors box-smoothed ([`SMOOTH_RADIUS`]) and scaled to the frame, then the
//!    frame blurred along them by the registered estimator's vector blur (the GPU's when there is
//!    one; `flow_retime::motion::pmb_opts`: Shutter Angle centred on the frame, Shutter Samples as
//!    the cap raised to the vector blur's most samples).

use effectcraft_flow::Motion;
use effectcraft_raster::{cuts, flow::Flow};
use rayon::prelude::*;

use crate::{Buf, EffectCtx, Image};

/// Pixel Motion Blur's Method popup.
pub const METHOD: &str = "method";
/// Its items: upstream's sampled in-between frames, and this module's smear.
pub const METHODS: [&str; 2] = ["Sampled Frames", "Vector Smear"];
/// Method ▸ Vector Smear.
pub const SMEAR: u32 = 1;

/// Longest side of the working copy the vectors are searched on.
pub const WORK_SIDE: u32 = 960;
/// Vector spacing and matching block on the working copy (px).
const TILE: u32 = 8;
const WINDOW: u32 = 16;
/// The search radius at the pyramid's top (its pixels are 8 working pixels).
pub const SEARCH_RADIUS: i32 = 24;
/// A vector counts where the frame it points into differs by less than this (mean luma, 0..1,
/// over the [`ERROR_BOX`] box).
pub const MATCH_ERROR: f32 = 0.05;
/// The radius of the box the match error is averaged over (9 × 9 working px: a chance match of
/// a few pixels in another picture doesn't count).
const ERROR_BOX: usize = 4;
/// Two sides agree when their vectors differ by at most this many working pixels plus a quarter
/// of their length.
const AGREE: f32 = 2.0;
/// Box radius (working px) the combined vectors are smoothed over: at 2 the block search's 8 px
/// tiles showed as blocks and combs in the smear (frames 357-358).
const SMOOTH_RADIUS: usize = 10;

/// Whether this Pixel Motion Blur smears.
pub fn on(ctx: &EffectCtx) -> bool {
    ctx.env.host.is_some() && ctx.params.e(METHOD) == SMEAR
}

/// The smeared frame (`None`: no host, no frames, or cancelled; the caller falls back).
pub fn blur(ctx: &EffectCtx) -> Option<Buf> {
    let fps = ctx.fps();
    if !(fps > 0.0 && fps.is_finite() && ctx.time.is_finite()) {
        return None;
    }
    if ctx.env.host.is_some_and(|h| h.cancelled()) {
        return None;
    }
    let dt = 1.0 / fps;
    let (grid, imgs) = crate::time_fx::time_frames(ctx, &[ctx.time - dt, ctx.time, ctx.time + dt])?;
    if ctx.env.host.is_some_and(|h| h.cancelled()) {
        return None;
    }
    let [prev, now, next] = <[Image; 3]>::try_from(imgs).ok()?;
    let (w, h) = (now.width, now.height);
    if w == 0 || h == 0 {
        return None;
    }
    let max_side = if grid.scale >= 1.0 || !grid.scale.is_finite() || grid.scale <= 0.0 {
        WORK_SIDE
    } else {
        ((f64::from(WORK_SIDE) * grid.scale.sqrt()).round() as u32).clamp(240, WORK_SIDE)
    };
    let cancelled = || ctx.env.host.is_some_and(|h| h.cancelled());
    let motion = frame_motion_with(&prev, &now, &next, max_side, &cancelled)?;
    if cancelled() {
        return None;
    }
    let on_grid = resample(&motion, w as usize, h as usize);
    if on_grid.still() {
        return Some(Buf { img: now, ..grid });
    }
    let est = crate::flow_lib::estimator();
    // Long smears take up to the vector blur's most samples (Shutter Samples' 16 stepped a 90 px
    // smear into combs); short ones take as few as their length needs.
    let opts = effectcraft_flow::VblurOpts { max_samples: effectcraft_flow::vblur::MAX_SAMPLES, ..crate::flow_retime::motion::pmb_opts(ctx.params) };
    let img = est.vblur(&now, &on_grid, &opts);
    Some(Buf { img, ..grid })
}

/// The motion of `now` per frame on its working grid (see the module docs).
pub fn frame_motion(prev: &Image, now: &Image, next: &Image) -> Motion {
    frame_motion_with(prev, now, next, WORK_SIDE, &|| false).unwrap_or_else(|| {
        let (ww, wh) = work_size_for(now.width, now.height, WORK_SIDE);
        Motion::zero(ww as usize, wh as usize)
    })
}

fn frame_motion_with(prev: &Image, now: &Image, next: &Image, max_side: u32, cancelled: &dyn Fn() -> bool) -> Option<Motion> {
    if cancelled() {
        return None;
    }
    let (ww, wh) = work_size_for(now.width, now.height, max_side);
    let scale = f64::from(max_side) / f64::from(WORK_SIDE);
    let search_radius = ((f64::from(SEARCH_RADIUS) * scale).round() as i32).max(4);
    let smooth_radius = ((SMOOTH_RADIUS as f64 * scale).round() as usize).max(2);
    let work = |i: &Image| if (i.width, i.height) == (ww, wh) { i.clone() } else { effectcraft_raster::resample(i, ww, wh) };
    let (wp, wn, wx) = (work(prev), work(now), work(next));
    let ln = luma(&wn);
    // (vectors from `now` towards the other frame, their match error) per working pixel; the
    // frame before gives the motion into `now` reversed.
    let side = |other: &Image, sign: f32| -> Option<(Vec<[f32; 2]>, Vec<f32>)> {
        if cancelled() {
            return None;
        }
        let d = cuts::dissimilarity(&cuts::signature(&wn), &cuts::signature(other));
        if !d.is_finite() || d > crate::flow_retime::classic::CUT_GUARD_ON {
            return None;
        }
        let f = effectcraft_raster::flow::block_flow_window(&wn, other, TILE, WINDOW, search_radius);
        if cancelled() {
            return None;
        }
        let lo = luma(other);
        Some(vectors(&f, &ln, &lo, ww as usize, wh as usize, sign))
    };
    let fwd = side(&wx, 1.0);
    if cancelled() {
        return None;
    }
    let bwd = side(&wp, -1.0);
    if cancelled() {
        return None;
    }
    let n = (ww * wh) as usize;
    let mut m = Motion::zero(ww as usize, wh as usize);
    for i in 0..n {
        let pick = |s: &Option<(Vec<[f32; 2]>, Vec<f32>)>| s.as_ref().and_then(|(v, e)| Some((*v.get(i)?, *e.get(i)?))).filter(|(_, e)| *e < MATCH_ERROR);
        m.v[i] = match (pick(&fwd), pick(&bwd)) {
            (Some((a, ea)), Some((b, eb))) => {
                let len = (a[0].hypot(a[1]) + b[0].hypot(b[1])) * 0.5;
                if (a[0] - b[0]).hypot(a[1] - b[1]) <= AGREE + 0.25 * len {
                    [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5]
                } else if ea <= eb {
                    a
                } else {
                    b
                }
            }
            (Some((v, _)), None) | (None, Some((v, _))) => v,
            (None, None) => [0.0; 2],
        };
    }
    Some(smooth(m, smooth_radius))
}

/// The working size for a `w × h` frame (long side ≤ `max_side`, at least 2 px a side).
fn work_size_for(w: u32, h: u32, max_side: u32) -> (u32, u32) {
    let k = (f64::from(max_side) / f64::from(w.max(h).max(1))).min(1.0);
    (((f64::from(w) * k).round() as u32).max(2), ((f64::from(h) * k).round() as u32).max(2))
}

/// Rec. 709 luma of every pixel, alpha-weighted.
fn luma(img: &Image) -> Vec<f32> {
    img.data.iter().map(|p| (0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]) * p[3].clamp(0.0, 1.0)).collect()
}

/// Per working pixel: the vector of `f` (× `sign`) and how badly it matches (`a`'s luma against
/// `b`'s where the vector lands, averaged over the [`ERROR_BOX`] box).
fn vectors(f: &Flow, a: &[f32], b: &[f32], w: usize, h: usize, sign: f32) -> (Vec<[f32; 2]>, Vec<f32>) {
    let n = w * h;
    let mut v = vec![[0.0f32; 2]; n];
    let mut err = vec![1.0f32; n];
    if a.len() != n || b.len() != n || w == 0 || h == 0 {
        return (v, err);
    }
    let at = |p: &[f32], x: f64, y: f64| -> f32 {
        let (fx, fy) = ((x - 0.5).clamp(0.0, (w - 1) as f64), (y - 0.5).clamp(0.0, (h - 1) as f64));
        let (x0, y0) = (fx.floor() as usize, fy.floor() as usize);
        let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
        let (tx, ty) = ((fx - x0 as f64) as f32, (fy - y0 as f64) as f32);
        let g = |x: usize, y: usize| p.get(y * w + x).copied().unwrap_or(0.0);
        let top = g(x0, y0) + (g(x1, y0) - g(x0, y0)) * tx;
        let bot = g(x0, y1) + (g(x1, y1) - g(x0, y1)) * tx;
        top + (bot - top) * ty
    };
    let mut raw = vec![1.0f32; n];
    for i in 0..n {
        let (x, y) = ((i % w) as f64 + 0.5, (i / w) as f64 + 0.5);
        let d = f.at(x, y);
        v[i] = [d[0] * sign, d[1] * sign];
        let e = (a[i] - at(b, x + f64::from(d[0]), y + f64::from(d[1]))).abs();
        raw[i] = if e.is_finite() { e } else { 1.0 };
    }
    // The box mean of the error (two separable passes).
    let mut h_pass = vec![0.0f32; n];
    h_pass.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let base = y * w;
        for (x, dst) in row.iter_mut().enumerate() {
            let (s, e) = (x.saturating_sub(ERROR_BOX), (x + ERROR_BOX).min(w - 1));
            let sum: f32 = (s..=e).map(|k| raw.get(base + k).copied().unwrap_or(1.0)).sum();
            *dst = sum / (e - s + 1) as f32;
        }
    });
    err.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let (a, b) = (y.saturating_sub(ERROR_BOX), (y + ERROR_BOX).min(h - 1));
        for (x, dst) in row.iter_mut().enumerate() {
            let sum: f32 = (a..=b).map(|ky| h_pass.get(ky * w + x).copied().unwrap_or(1.0)).sum();
            *dst = sum / (b - a + 1) as f32;
        }
    });
    (v, err)
}

/// `m` with its vectors box-filtered over `r` pixels each way (two separable passes), full
/// confidence and no occlusion: the blur gathers evenly along the smoothed motion.
fn smooth(mut m: Motion, r: usize) -> Motion {
    let (w, h) = (m.w, m.h);
    if !m.valid() || w == 0 || h == 0 || r == 0 {
        return m;
    }
    let mut once = vec![[0.0f32; 2]; w * h];
    once.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let base = y * w;
        for (x, dst) in row.iter_mut().enumerate() {
            let (a, b) = (x.saturating_sub(r), (x + r).min(w - 1));
            let mut acc = [0.0f32; 2];
            for j in a..=b {
                let v = m.v.get(base + j).copied().unwrap_or([0.0; 2]);
                acc = [acc[0] + v[0], acc[1] + v[1]];
            }
            let n = (b - a + 1) as f32;
            *dst = [acc[0] / n, acc[1] / n];
        }
    });
    let mut out = vec![[0.0f32; 2]; w * h];
    out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let (a, b) = (y.saturating_sub(r), (y + r).min(h - 1));
        let n = (b - a + 1) as f32;
        for (x, dst) in row.iter_mut().enumerate() {
            let mut acc = [0.0f32; 2];
            for ky in a..=b {
                let v = once.get(ky * w + x).copied().unwrap_or([0.0; 2]);
                acc = [acc[0] + v[0], acc[1] + v[1]];
            }
            *dst = [acc[0] / n, acc[1] / n];
        }
    });
    m.v = out;
    m.conf.iter_mut().for_each(|c| *c = 1.0);
    m.occ.iter_mut().for_each(|o| *o = false);
    m
}

/// `m` (on its working grid) on a `w × h` grid, its vectors in that grid's pixels.
fn resample(m: &Motion, w: usize, h: usize) -> Motion {
    if (m.w, m.h) == (w, h) || m.w == 0 || m.h == 0 || !m.valid() {
        return m.clone();
    }
    let (kx, ky) = (m.w as f64 / w as f64, m.h as f64 / h as f64);
    let (sx, sy) = ((1.0 / kx) as f32, (1.0 / ky) as f32);
    let mut out = Motion::zero(w, h);
    for i in 0..w * h {
        let (x, y) = (((i % w) as f64 + 0.5) * kx, ((i / w) as f64 + 0.5) * ky);
        let v = effectcraft_flow::field::sample(&m.v, m.w, m.h, x, y);
        out.v[i] = [v[0] * sx, v[1] * sy];
    }
    out
}

#[cfg(test)]
#[path = "pmb_smear_tests.rs"]
mod tests;

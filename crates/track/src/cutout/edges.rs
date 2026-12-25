//! Remove Background's edges:
//! what happens to an object's mask once it is brought up to the layer, before the layer's
//! Include / Exclude masks and the paint overrides.
//!
//! - **Hard** ([`hard`]): the guided-upsampled mask is a strong prior for a graph cut (Roto
//!   Brush's energy: `roto::maxflow`, the 8-connected contrast-sensitive n-links) inside a band of
//!   ±`width` pixels around its edge, with the line map as barriers: an n-link across an ink
//!   line costs almost nothing, so the edge lands on the drawn line instead of beside it, and the
//!   band's line pixels then go to the side they are nearer (the edge on the line's centre). Then
//!   [`finish`]: `roto::refine::matte_alpha` with feather 0, Reduce Chatter from the neighbouring
//!   frames' masks and the optional matte motion blur.
//! - **Soft** ([`trimap`], [`with_soft`], [`soft_chatter`]): a trimap from the mask (the unknown
//!   band of ±`width` between the eroded and the dilated mask, plus the Refine Edge strokes), the
//!   matting model's alpha used inside the unknown band, Reduce Chatter there with the
//!   neighbours' refined alphas. Decontamination is `roto::refine::decontaminate` (the effect).
//!
//! Every function works on one plane of the layer grid (`w × h`, row major); nothing here reads
//! frames or caches.

use rayon::prelude::*;

use crate::roto::matting;
use crate::roto::maxflow::{Graph, Segment};
use crate::roto::refine::{MatteParams, matte_alpha};
use crate::roto::{FrameSeg, rle};

/// The trimap's value for the unknown band (0: background, 255: foreground).
pub const UNKNOWN: u8 = 128;

/// The n-link weight of two equal neighbours (Roto Brush's γ).
const GAMMA: f64 = 50.0;
/// How much the mask's probability weighs against the n-links.
const PRIOR_WEIGHT: f64 = 6.0;
/// How strongly the line map cuts an n-link: weight / (1 + LINE_GAIN · strength²).
const LINE_GAIN: f64 = 400.0;
/// A pixel at or above this line strength is on a line (split between its sides).
pub const LINE_ON: f32 = 0.5;
/// Fixed-point scale of the energies.
const K: f64 = 16.0;
const INF: i64 = 1 << 40;

fn sized(w: usize, h: usize, planes: &[usize]) -> Option<usize> {
    let n = w.checked_mul(h).filter(|n| *n > 0 && *n <= rle::MAX_PLANE_BYTES)?;
    planes.iter().all(|l| *l == n).then_some(n)
}

/// The pixels within `width` pixels of `alpha`'s 0.5 edge (on either side).
///
/// The distance transforms run on the edge's bounding box grown by the
/// band, not the whole plane (they were most of a Hard frame's cost, and they scale with the
/// frame, not the edge). Exact: a pixel's nearest pixel of the other side has an 8-neighbour on
/// the pixel's own side (the step towards it), so it is an edge pixel and inside the box, and a
/// band pixel is within `width` of it.
pub fn band(alpha: &[f32], w: usize, h: usize, width: f32) -> Vec<bool> {
    let Some(n) = sized(w, h, &[alpha.len()]) else { return vec![false; alpha.len()] };
    let inside: Vec<bool> = alpha.iter().map(|a| *a >= 0.5).collect();
    let mut out = vec![false; n];
    // The edge pixels: an 8-neighbour on the other side.
    let edge: Vec<bool> = (0..n)
        .into_par_iter()
        .map(|i| {
            let (x, y) = (i % w, i / w);
            let (x0, x1, y0, y1) = (x.saturating_sub(1), (x + 1).min(w - 1), y.saturating_sub(1), (y + 1).min(h - 1));
            (y0..=y1).any(|yy| (x0..=x1).any(|xx| inside[yy * w + xx] != inside[i]))
        })
        .collect();
    let r = width.max(0.5);
    let Some([x0, y0, x1, y1]) = bbox(&edge, w, h, r.ceil() as usize + 1) else { return out };
    let (cw, ch) = (x1 - x0, y1 - y0);
    let crop_in: Vec<bool> = (0..cw * ch).map(|j| inside[(y0 + j / cw) * w + x0 + j % cw]).collect();
    let crop_out: Vec<bool> = crop_in.iter().map(|v| !v).collect();
    let to_in = matting::distance(&crop_in, cw, ch);
    let to_out = matting::distance(&crop_out, cw, ch);
    for j in 0..cw * ch {
        out[(y0 + j / cw) * w + x0 + j % cw] = if crop_in[j] { to_out[j] <= r } else { to_in[j] <= r };
    }
    out
}

/// The bounding box `[x0, y0, x1, y1)` of `sel`, grown by `pad` (clamped to the plane).
pub fn bbox(sel: &[bool], w: usize, h: usize, pad: usize) -> Option<[usize; 4]> {
    sized(w, h, &[sel.len()])?;
    let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0, 0);
    for (i, s) in sel.iter().enumerate() {
        if *s {
            let (x, y) = (i % w, i / w);
            x0 = x0.min(x);
            y0 = y0.min(y);
            x1 = x1.max(x + 1);
            y1 = y1.max(y + 1);
        }
    }
    (x1 > x0).then(|| [x0.saturating_sub(pad), y0.saturating_sub(pad), (x1 + pad).min(w), (y1 + pad).min(h)])
}

/// Hard edges: `alpha` (the upsampled mask, 0-1) re-cut inside the ±`width` band with `rgb`
/// (straight colour) and `lines` (line strength ≥ 0, 0 off the lines; `None`: no barriers).
/// The result is binary (0 or 1). Malformed input comes back thresholded.
pub fn hard(rgb: &[[f32; 3]], alpha: &[f32], lines: Option<&[f32]>, w: usize, h: usize, width: f32) -> Vec<f32> {
    let thresholded = || alpha.iter().map(|a| if *a >= 0.5 { 1.0 } else { 0.0 }).collect::<Vec<f32>>();
    if sized(w, h, &[rgb.len(), alpha.len()]).is_none() || lines.is_some_and(|l| l.len() != alpha.len()) {
        return thresholded();
    }
    let free = band(alpha, w, h, width.max(1.0));
    let Some([bx0, by0, bx1, by1]) = bbox(&free, w, h, 1) else { return thresholded() };
    let mut labels: Vec<u8> = alpha.iter().map(|a| u8::from(*a >= 0.5)).collect();
    // The band's nodes (row-major inside its box).
    let mut idx = vec![u32::MAX; w * h];
    let mut nodes = vec![];
    for y in by0..by1 {
        for x in bx0..bx1 {
            let i = y * w + x;
            if free[i] {
                idx[i] = nodes.len() as u32;
                nodes.push(i);
            }
        }
    }
    // β = 1 / (2⟨‖ΔI‖²⟩) over the band's right and down pairs.
    let (mut s, mut cnt) = (0.0f64, 0.0f64);
    for &i in &nodes {
        let (x, y) = (i % w, i / w);
        for j in [(x + 1 < w).then(|| i + 1), (y + 1 < h).then(|| i + w)].into_iter().flatten() {
            s += d2(rgb[i], rgb[j]);
            cnt += 1.0;
        }
    }
    let beta = if s <= 1e-12 { 1.0 } else { cnt / (2.0 * s) };
    let line_at = |i: usize| lines.map_or(0.0, |l| f64::from(l[i].max(0.0)));
    let costs: Vec<(i64, i64)> = nodes
        .par_iter()
        .map(|&i| {
            let p = f64::from(alpha[i]).clamp(0.02, 0.98);
            let (cf, cb) = (PRIOR_WEIGHT * -p.ln(), PRIOR_WEIGHT * -(1.0 - p).ln());
            let m = cf.min(cb);
            (((cb - m) * K).round() as i64, ((cf - m) * K).round() as i64)
        })
        .collect();
    let mut g = Graph::new(nodes.len(), nodes.len() * 4);
    const NB: [(i64, i64); 8] = [(1, 0), (0, 1), (1, 1), (-1, 1), (-1, 0), (0, -1), (-1, -1), (1, -1)];
    for (n, &i) in nodes.iter().enumerate() {
        let (x, y) = ((i % w) as i64, (i / w) as i64);
        g.add_tweights(n, costs[n].0, costs[n].1);
        for (k, (dx, dy)) in NB.iter().enumerate() {
            let (nx, ny) = (x + dx, y + dy);
            if nx < 0 || ny < 0 || nx >= w as i64 || ny >= h as i64 {
                continue;
            }
            let j = ny as usize * w + nx as usize;
            let dist = if *dx != 0 && *dy != 0 { std::f64::consts::SQRT_2 } else { 1.0 };
            let l = line_at(i).max(line_at(j));
            let wt = ((GAMMA / dist * (-beta * d2(rgb[i], rgb[j])).exp() / (1.0 + LINE_GAIN * l * l)) * K).round() as i64;
            if wt <= 0 {
                continue;
            }
            if idx[j] == u32::MAX {
                // A fixed neighbour outside the band: disagreeing with it costs the edge.
                if labels[j] != 0 {
                    g.add_tweights(n, wt.min(INF), 0);
                } else {
                    g.add_tweights(n, 0, wt.min(INF));
                }
            } else if k < 4 {
                let c = wt.min(i64::from(i32::MAX)) as i32;
                g.add_edge(n, idx[j] as usize, c, c);
            }
        }
    }
    g.maxflow();
    for (n, &i) in nodes.iter().enumerate() {
        labels[i] = u8::from(g.segment(n) == Segment::Source);
    }
    // The cut runs along a line but on either of its sides: split the line pixels of the band
    // between the sides they are nearer, so the edge lands on the line's centre.
    // On the band's box grown by the band (an ink line's sides are within
    // it), not the whole plane.
    if let Some(l) = lines {
        let pad = width.max(1.0).ceil() as usize + 4;
        let (x0, y0, x1, y1) = (bx0.saturating_sub(pad), by0.saturating_sub(pad), (bx1 + pad).min(w), (by1 + pad).min(h));
        let (cw, ch) = (x1 - x0, y1 - y0);
        let at = |j: usize| (y0 + j / cw) * w + x0 + j % cw;
        let on = |i: usize| l[i] >= LINE_ON;
        let fg: Vec<bool> = (0..cw * ch).map(|j| labels[at(j)] != 0 && !on(at(j))).collect();
        let bg: Vec<bool> = (0..cw * ch).map(|j| labels[at(j)] == 0 && !on(at(j))).collect();
        if fg.iter().any(|v| *v) && bg.iter().any(|v| *v) {
            let (to_fg, to_bg) = (matting::distance(&fg, cw, ch), matting::distance(&bg, cw, ch));
            for &i in &nodes {
                if on(i) {
                    let j = (i / w - y0) * cw + i % w - x0;
                    labels[i] = u8::from(to_fg[j] < to_bg[j]);
                }
            }
        }
    }
    labels.iter().map(|v| f32::from(*v)).collect()
}

fn d2(a: [f32; 3], b: [f32; 3]) -> f64 {
    f64::from((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2))
}

fn seg_of(binary: &[f32], w: usize, h: usize) -> FrameSeg {
    FrameSeg { w, h, matte: binary.iter().map(|v| u8::from(*v >= 0.5)).collect(), refine: vec![0; w * h], ..Default::default() }
}

/// The Hard edge's finish: Roto Brush's `matte_alpha` on the binary `hard` plane with feather 0
/// and the matte motion blur between the neighbouring frames' masks `prev` / `next` (same grid,
/// thresholded at 0.5), then Reduce Chatter `chatter` (0-100 %, Roto Brush's weight) towards them
/// only inside the ±`width` band around `hard`'s edge: Roto Brush's own chatter blends the whole
/// frame, which leaves a ghost where a moving subject stood in the next frame.
#[allow(clippy::too_many_arguments)]
pub fn finish(
    rgb: &[[f32; 3]],
    hard: &[f32],
    prev: Option<&[f32]>,
    next: Option<&[f32]>,
    w: usize,
    h: usize,
    width: f32,
    chatter: f64,
    motion_blur: bool,
) -> Vec<f32> {
    if sized(w, h, &[rgb.len(), hard.len()]).is_none() {
        return hard.to_vec();
    }
    let ok = |p: &&[f32]| p.len() == hard.len();
    let (prev, next) = (prev.filter(ok), next.filter(ok));
    // Without the motion blur `matte_alpha` (feather, shift and contrast 0,
    // no refine band, no chatter) gives the binary plane back: skip its full-plane copies.
    let mut a = if motion_blur {
        let p = MatteParams { rb_chatter: 0.0, motion_blur, higher_quality: false, decontaminate: false, smooth: 0.0, ..MatteParams::default() };
        let (ps, ns) = (prev.map(|p| seg_of(p, w, h)), next.map(|p| seg_of(p, w, h)));
        matte_alpha(rgb, &seg_of(hard, w, h), ps.as_ref(), ns.as_ref(), &p, 0.0, 1.0)
    } else {
        hard.iter().map(|v| if *v >= 0.5 { 1.0 } else { 0.0 }).collect()
    };
    let nb: Vec<&[f32]> = [prev, next].into_iter().flatten().collect();
    if chatter <= 0.0 || nb.is_empty() || a.len() != hard.len() {
        return a;
    }
    let k = (chatter / 100.0).clamp(0.0, 1.0) as f32 * (nb.len() as f32 / (nb.len() as f32 + 1.0));
    let b = band(hard, w, h, width);
    for ((i, v), _) in a.iter_mut().enumerate().zip(&b).filter(|(_, in_band)| **in_band) {
        let m = nb.iter().map(|n| n.get(i).map_or(0.0, |x| f32::from(u8::from(*x >= 0.5)))).sum::<f32>() / nb.len() as f32;
        *v += (m - *v) * k;
    }
    a
}

/// The trimap the matting model refines: the unknown band (±`width` around `alpha`'s edge; `None`:
/// no band) plus the pixels `extra` covers (> 0.5: the Refine Edge strokes), elsewhere 255 inside
/// the mask and 0 outside.
pub fn trimap(alpha: &[f32], extra: Option<&[f32]>, w: usize, h: usize, width: Option<f32>) -> Vec<u8> {
    let n = alpha.len();
    let b = match width {
        Some(r) => band(alpha, w, h, r),
        None => vec![false; n],
    };
    let extra = extra.filter(|e| e.len() == n);
    (0..n)
        .map(|i| {
            if b[i] || extra.is_some_and(|e| e[i] > 0.5) {
                UNKNOWN
            } else if alpha[i] >= 0.5 {
                255
            } else {
                0
            }
        })
        .collect()
}

/// Whether `tri` has an unknown pixel.
pub fn has_unknown(tri: &[u8]) -> bool {
    tri.contains(&UNKNOWN)
}

/// `base` with the matting model's `soft` alpha (0-255) inside `tri`'s unknown band.
pub fn with_soft(base: &[f32], soft: &[u8], tri: &[u8]) -> Vec<f32> {
    if soft.len() != base.len() || tri.len() != base.len() {
        return base.to_vec();
    }
    base.iter().zip(soft).zip(tri).map(|((b, s), t)| if *t == UNKNOWN { f32::from(*s) / 255.0 } else { *b }).collect()
}

/// Soft Reduce Chatter: inside `tri`'s unknown band, `a` moves towards the mean of the
/// neighbouring frames' refined alphas (`chatter` 100 % = half way), nowhere else.
pub fn soft_chatter(a: &mut [f32], neighbours: &[&[f32]], tri: &[u8], chatter: f64) {
    let nb: Vec<&[f32]> = neighbours.iter().copied().filter(|v| v.len() == a.len()).collect();
    if nb.is_empty() || tri.len() != a.len() || chatter <= 0.0 {
        return;
    }
    let k = ((chatter / 100.0).clamp(0.0, 1.0) * 0.5) as f32;
    for (i, v) in a.iter_mut().enumerate() {
        if tri[i] == UNKNOWN {
            let m = nb.iter().map(|p| p[i]).sum::<f32>() / nb.len() as f32;
            *v += (m - *v) * k;
        }
    }
}

#[cfg(test)]
#[path = "tests_edges.rs"]
mod tests;

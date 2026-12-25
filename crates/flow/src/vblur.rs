//! **vector motion blur** (FLOW §4.2 item 6):
//! a frame blurred along its own per-pixel motion in one pass, instead of rendering and averaging
//! in-betweens.
//!
//! - [`Motion`]: an output frame's motion, pixels of its grid per comp frame, with the pair's
//!   confidence and occlusion where each vector came from. [`Motion::of_pair`] makes it from a
//!   drawing pair's field: the forward flow warped to the in-between's time (sampled at
//!   `x − w·fw(x)`) × the pair weight's change per comp frame.
//! - [`vblur`]: a reconstruction filter (after McGuire et al. 2012, "A reconstruction filter for
//!   plausible motion blur"; our own implementation, no shared code): each pixel gathers along
//!   the longest motion near it (the [`TILE`]-px tiles' longest vectors, then the longest within
//!   the blur's reach, [`tile_max`] / [`neighbour_max`]), `N = clamp(ceil(|v_n| · S / 1.5 px), 1,
//!   max)` samples at the shutter instants `s = φ + S · (k + ½) / N` (`S` = angle / 360, `φ` =
//!   phase / 360, in comp frames: −90° with 180° centres the shutter on the frame), bilinear,
//!   premultiplied, summed in sample order. Speed stands in for depth (a faster surface is in
//!   front: a cel over its background): a sample in front counts where its own blur reaches the
//!   pixel, one behind where the pixel's blur reaches it, the same surface where both do; one
//!   occluded in the pair counts [`OCCLUDED`]. So a moving cel's blur spills over a still
//!   background without smearing the background itself, and a still frame stays exact.
//! - Pure f32 arithmetic in a fixed order, the same as the GPU kernel's (`ofl_vblur`, 1/255).
//!   Deterministic on any thread count (rayon maps rows by index).

use effectcraft_raster::Image;
use rayon::prelude::*;

use crate::field::{FlowField, sample, sample_scalar};

/// Bumped by any change that moves a blurred pixel (Flow Retime's frame keys hold it).
pub const VBLUR_VERSION: u32 = 1;

/// The most samples a pixel takes (the GPU kernel's fixed loop bound).
pub const MAX_SAMPLES: u32 = 64;

/// Samples are at most this far apart along the blur (pixels).
pub const SPACING: f32 = 1.5;

/// The weight of a sample occluded in the pair.
pub const OCCLUDED: f32 = 0.25;

/// The tile size of the gather direction's search (pixels).
pub const TILE: usize = 16;

/// The most tiles a neighbourhood reaches on each side (blurs past `TILE · MAX_NEAR` px gather
/// along a direction found nearer).
pub const MAX_NEAR: usize = 4;

/// Speeds within this share of the faster one (+ ½ px) are the same surface.
pub const SAME_SPEED: f32 = 0.25;

/// An output frame's motion on a `w × h` grid: `v` in pixels of that grid per comp frame (the
/// direction the content moves), `conf` (0..1) and `occ` where each vector came from in the pair.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Motion {
    pub w: usize,
    pub h: usize,
    pub v: Vec<[f32; 2]>,
    pub conf: Vec<f32>,
    pub occ: Vec<bool>,
}

impl Motion {
    /// No motion, full confidence.
    pub fn zero(w: usize, h: usize) -> Motion {
        let n = w * h;
        Motion { w, h, v: vec![[0.0; 2]; n], conf: vec![1.0; n], occ: vec![false; n] }
    }

    /// Every plane has `w × h` entries.
    pub fn valid(&self) -> bool {
        let n = self.w * self.h;
        self.v.len() == n && self.conf.len() == n && self.occ.len() == n
    }

    /// No vector moves (or nothing to blur).
    pub fn still(&self) -> bool {
        self.v.iter().all(|v| v[0] == 0.0 && v[1] == 0.0)
    }

    /// The longest vector (non-finite ones count 0).
    pub fn max_len(&self) -> f32 {
        self.v.iter().map(|v| len(*v)).filter(|l| l.is_finite()).fold(0.0, f32::max)
    }

    /// Every vector × `k` (the confidence and occlusion kept).
    pub fn times(mut self, k: f32) -> Motion {
        for v in &mut self.v {
            *v = [v[0] * k, v[1] * k];
        }
        self
    }

    /// The motion of the in-between `w` (0..1) of a pair whose field is `f`, × `rate` (the pair
    /// weight's change per comp frame; negative: playing backwards). `reverse`: the field runs
    /// from the pair's second drawing to its first (its key order), so the pair's forward flow is
    /// `f.bw`. Each pixel takes the forward vector where its content was in the first drawing,
    /// `x − w · fw(x)`, with the confidence and occlusion there.
    pub fn of_pair(f: &FlowField, reverse: bool, w: f32, rate: f32) -> Motion {
        let (fw, conf, occ) = if reverse { (&f.bw, &f.conf_bw, &f.occ_bw) } else { (&f.fw, &f.conf, &f.occ_fw) };
        let (gw, gh) = (f.w, f.h);
        let n = gw * gh;
        if n == 0 || fw.len() != n || conf.len() != n || occ.len() != n || !w.is_finite() || !rate.is_finite() {
            return Motion::zero(gw, gh);
        }
        let px: Vec<([f32; 2], f32, bool)> = (0..n)
            .into_par_iter()
            .map(|i| {
                let (x, y) = ((i % gw) as f64 + 0.5, (i / gw) as f64 + 0.5);
                let v = fw[i];
                let (sx, sy) = (x - f64::from(w * v[0]), y - f64::from(w * v[1]));
                let s = sample(fw, gw, gh, sx, sy);
                let c = sample_scalar(conf, gw, gh, sx, sy);
                let (nx, ny) = (sx.floor().clamp(0.0, (gw - 1) as f64) as usize, sy.floor().clamp(0.0, (gh - 1) as f64) as usize);
                let o = occ.get(ny * gw + nx).copied().unwrap_or(false);
                let fin = |a: f32| if a.is_finite() { a } else { 0.0 };
                ([fin(s[0] * rate), fin(s[1] * rate)], if c.is_finite() { c.clamp(0.0, 1.0) } else { 0.0 }, o)
            })
            .collect();
        let mut m = Motion { w: gw, h: gh, v: Vec::with_capacity(n), conf: Vec::with_capacity(n), occ: Vec::with_capacity(n) };
        for (v, c, o) in px {
            m.v.push(v);
            m.conf.push(c);
            m.occ.push(o);
        }
        m
    }

    /// The motion of the in-between `w` of a layered pair (the FG mattes, `crate::layers`; its
    /// fields run from the pair's first drawing): the background's, and over it each FG layer's
    /// where its matte moved to `w` (`layers::warp_matte`) is at least `LAYER_MIN` (FG 2, then FG
    /// 1 on top, as `synth_layered` composites them). The blur's occlusion rule then keeps each
    /// layer's blur to its own pixels.
    pub fn of_layered(lf: &crate::layers::LayeredFlow, w: f32, rate: f32) -> Motion {
        let mut m = Motion::of_pair(&lf.bg, false, w, rate);
        let n = lf.w * lf.h;
        if lf.fg.len() != lf.mattes.len() || !m.valid() || m.v.len() != n {
            return m;
        }
        let lw = crate::layers::layer_weights(&lf.mattes, n);
        for (k, f) in lf.fg.iter().enumerate().rev() {
            let Some((wa, wb)) = lw.get(k + 1) else { continue };
            let matte = crate::layers::warp_matte(wa, wb, f, w);
            let fm = Motion::of_pair(f, false, w, rate);
            if matte.len() != n || !fm.valid() || fm.v.len() != n {
                continue;
            }
            for i in 0..n {
                if matte[i] >= crate::layers::LAYER_MIN {
                    m.v[i] = fm.v[i];
                    m.conf[i] = fm.conf[i];
                    m.occ[i] = fm.occ[i];
                }
            }
        }
        m
    }

    /// The motion resampled to `w × h` with its vectors scaled to that grid (bilinear vectors and
    /// confidence, nearest occlusion), as `FlowField::scaled_to`.
    pub fn scaled_to(&self, w: usize, h: usize) -> Motion {
        if (self.w, self.h) == (w, h) {
            return self.clone();
        }
        if self.w == 0 || self.h == 0 || w == 0 || h == 0 || !self.valid() {
            return Motion::zero(w, h);
        }
        let (kx, ky) = (w as f64 / self.w as f64, h as f64 / self.h as f64);
        let mut out = Motion::zero(w, h);
        for i in 0..w * h {
            let (sx, sy) = (((i % w) as f64 + 0.5) / kx, ((i / w) as f64 + 0.5) / ky);
            let v = sample(&self.v, self.w, self.h, sx, sy);
            out.v[i] = [(f64::from(v[0]) * kx) as f32, (f64::from(v[1]) * ky) as f32];
            out.conf[i] = sample_scalar(&self.conf, self.w, self.h, sx, sy);
            let (nx, ny) = ((sx.floor() as usize).min(self.w - 1), (sy.floor() as usize).min(self.h - 1));
            out.occ[i] = self.occ.get(ny * self.w + nx).copied().unwrap_or(false);
        }
        out
    }
}

/// The shutter a blur integrates over.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VblurOpts {
    /// Shutter angle in degrees (360 = one comp frame).
    pub shutter: f32,
    /// Shutter phase in degrees: where the shutter opens relative to the frame (−angle / 2
    /// centres it).
    pub phase: f32,
    /// The most samples a pixel takes (1..[`MAX_SAMPLES`]).
    pub max_samples: u32,
}

impl Default for VblurOpts {
    fn default() -> Self {
        VblurOpts { shutter: 180.0, phase: -90.0, max_samples: 32 }
    }
}

impl VblurOpts {
    /// The shutter as fractions of a comp frame: (span, opening), finite and the span 0..2.
    pub fn frames(&self) -> (f32, f32) {
        let s = if self.shutter.is_finite() { self.shutter.clamp(0.0, 720.0) / 360.0 } else { 0.5 };
        let p = if self.phase.is_finite() { self.phase.clamp(-720.0, 720.0) / 360.0 } else { -s / 2.0 };
        (s, p)
    }

    /// The sample cap, 1..[`MAX_SAMPLES`].
    pub fn cap(&self) -> u32 {
        self.max_samples.clamp(1, MAX_SAMPLES)
    }

    /// Samples for a pixel moving `len` px per comp frame.
    pub fn samples(&self, len: f32) -> u32 {
        let (s, _) = self.frames();
        let n = (len * s / SPACING).ceil();
        if n.is_finite() && n >= 1.0 { (n.min(MAX_SAMPLES as f32) as u32).min(self.cap()) } else { 1 }
    }

    /// How far from its frame's instant the shutter reaches, in comp frames (centred 180°: ¼).
    pub fn reach(&self) -> f32 {
        let (s, p) = self.frames();
        p.abs().max((p + s).abs())
    }

    /// The blur moves nothing: a zero shutter.
    pub fn none(&self) -> bool {
        self.frames().0 <= 0.0
    }
}

fn len(v: [f32; 2]) -> f32 {
    (v[0] * v[0] + v[1] * v[1]).sqrt()
}

/// The four bilinear taps of continuous coordinates (pixel centres at +0.5) on a `w × h` grid,
/// edges repeated: (index, weight) in the order `ofl_vblur` reads them.
fn taps(w: usize, h: usize, x: f32, y: f32) -> [(usize, f32); 4] {
    let fx = (x - 0.5).clamp(0.0, (w - 1) as f32);
    let fy = (y - 0.5).clamp(0.0, (h - 1) as f32);
    let (x0, y0) = (fx.floor(), fy.floor());
    let (tx, ty) = (fx - x0, fy - y0);
    let (x0, y0) = (x0 as usize, y0 as usize);
    let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
    [(y0 * w + x0, (1.0 - tx) * (1.0 - ty)), (y0 * w + x1, tx * (1.0 - ty)), (y1 * w + x0, (1.0 - tx) * ty), (y1 * w + x1, tx * ty)]
}

/// `img` bilinear at continuous coordinates (its taps' weighted sum, in their order).
fn bilinear(img: &Image, x: f32, y: f32) -> [f32; 4] {
    let mut o = [0.0f32; 4];
    for (j, b) in taps(img.width as usize, img.height as usize, x, y) {
        let c = img.data.get(j).copied().unwrap_or([0.0; 4]);
        for q in 0..4 {
            o[q] += c[q] * b;
        }
    }
    o
}

/// The grid index nearest continuous coordinates (clamped into the grid).
fn nearest(w: usize, h: usize, x: f32, y: f32) -> usize {
    let cx = x.floor().clamp(0.0, (w - 1) as f32) as usize;
    let cy = y.floor().clamp(0.0, (h - 1) as f32) as usize;
    cy * w + cx
}

/// The longest vector of each `TILE × TILE` tile (the first of equals in row order), tiles in row
/// order: `ofl_vb_tile`.
pub fn tile_max(m: &Motion) -> (Vec<[f32; 2]>, usize, usize) {
    let (tw, th) = (m.w.div_ceil(TILE), m.h.div_ceil(TILE));
    let tiles: Vec<[f32; 2]> = (0..tw * th)
        .into_par_iter()
        .map(|t| {
            let (x0, y0) = ((t % tw) * TILE, (t / tw) * TILE);
            let (mut best, mut bl) = ([0.0f32; 2], 0.0f32);
            for y in y0..(y0 + TILE).min(m.h) {
                for x in x0..(x0 + TILE).min(m.w) {
                    let v = m.v.get(y * m.w + x).copied().unwrap_or([0.0; 2]);
                    let l = len(v);
                    if l.is_finite() && l > bl {
                        (best, bl) = (v, l);
                    }
                }
            }
            best
        })
        .collect();
    (tiles, tw, th)
}

/// The longest tile vector within `r` tiles of each tile (rows then columns, the first of equals):
/// the direction a pixel gathers along, `ofl_vb_near`.
pub fn neighbour_max(tiles: &[[f32; 2]], tw: usize, th: usize, r: usize) -> Vec<[f32; 2]> {
    (0..tw * th)
        .into_par_iter()
        .map(|t| {
            let (tx, ty) = ((t % tw) as i64, (t / tw) as i64);
            let (mut best, mut bl) = ([0.0f32; 2], 0.0f32);
            for dy in -(r as i64)..=r as i64 {
                for dx in -(r as i64)..=r as i64 {
                    let (x, y) = (tx + dx, ty + dy);
                    if x < 0 || y < 0 || x >= tw as i64 || y >= th as i64 {
                        continue;
                    }
                    let v = tiles.get(y as usize * tw + x as usize).copied().unwrap_or([0.0; 2]);
                    let l = len(v);
                    if l > bl {
                        (best, bl) = (v, l);
                    }
                }
            }
            best
        })
        .collect()
}

/// The tiles a neighbourhood spans for blurs reaching `reach` px: 1..[`MAX_NEAR`].
pub fn near_radius(reach: f32) -> usize {
    let r = (reach / TILE as f32).ceil();
    if r.is_finite() && r >= 1.0 { (r as usize).min(MAX_NEAR) } else { 1 }
}

/// The weight of a sample `d` px away whose blur reaches `r` px: falls linearly to 0 at `r`.
fn cone(d: f32, r: f32) -> f32 {
    if r > 0.0 { (1.0 - d / r).clamp(0.0, 1.0) } else { 0.0 }
}

/// 1 inside a blur reaching `r` px, 0 past it (smoothly over ±5 % of `r`); a zero reach covers
/// only its own pixel.
fn cylinder(d: f32, r: f32) -> f32 {
    if r <= 0.0 {
        return if d <= 0.0 { 1.0 } else { 0.0 };
    }
    let t = ((d - 0.95 * r) / (0.1 * r)).clamp(0.0, 1.0);
    1.0 - t * t * (3.0 - 2.0 * t)
}

/// Sample `y` (`ly`: its speed, `ry`: its reach) seen from pixel `x` (`lx`, `rx`) `d` px away:
/// the reconstruction filter's weight with speed as depth (the faster surface is in front, a cel
/// over its background). A surface in front counts where its blur reaches `x`; one behind where
/// `x`'s blur reaches it; the same surface where both blurs cover the distance.
fn weight(d: f32, lx: f32, rx: f32, ly: f32, ry: f32) -> f32 {
    let same = SAME_SPEED * lx.max(ly) + 0.5;
    let front = if ly - lx > same { 1.0 } else { 0.0 };
    let behind = if lx - ly > same { 1.0 } else { 0.0 };
    front * cone(d, ry) + behind * cone(d, rx) + 2.0 * cylinder(d, ry) * cylinder(d, rx)
}

/// `img` (premultiplied) blurred along `m` (scaled to `img`'s size when it differs) over the
/// shutter `o` (module docs). An empty image, a zero shutter or still motion: `img` unchanged.
pub fn vblur(img: &Image, m: &Motion, o: &VblurOpts) -> Image {
    let (w, h) = (img.width as usize, img.height as usize);
    if w == 0 || h == 0 || img.data.len() != w * h || o.none() || !m.valid() || m.still() {
        return img.clone();
    }
    let scaled;
    let m = if (m.w, m.h) == (w, h) {
        m
    } else {
        scaled = m.scaled_to(w, h);
        &scaled
    };
    let (s, ph) = o.frames();
    let reach = o.reach();
    let (tiles, tw, _) = tile_max(m);
    let near = neighbour_max(&tiles, tw, h.div_ceil(TILE), near_radius(m.max_len() * reach));
    let mut out = img.clone();
    out.data.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for (x, px) in row.iter_mut().enumerate() {
            let i = y * w + x;
            let vn = near.get((y / TILE) * tw + x / TILE).copied().unwrap_or([0.0; 2]);
            let ln = len(vn);
            let (Some(&v), Some(&own)) = (m.v.get(i), img.data.get(i)) else { continue };
            if ln * s <= 0.5 || !ln.is_finite() {
                continue;
            }
            let lx = len(v);
            let rx = lx * reach;
            let n = o.samples(ln);
            let (cx, cy) = (x as f32 + 0.5, y as f32 + 0.5);
            let mut total = 1.0 / rx.max(0.5);
            let mut acc = [own[0] * total, own[1] * total, own[2] * total, own[3] * total];
            for k in 0..n {
                let t = ph + s * (k as f32 + 0.5) / n as f32;
                let (sx, sy) = (cx - vn[0] * t, cy - vn[1] * t);
                let j = nearest(w, h, sx, sy);
                let ly = len(m.v.get(j).copied().unwrap_or([0.0; 2]));
                let mut a = weight(ln * t.abs(), lx, rx, ly, ly * reach);
                if m.occ.get(j).copied().unwrap_or(false) {
                    a *= OCCLUDED;
                }
                if a > 0.0 {
                    let c = bilinear(img, sx, sy);
                    for q in 0..4 {
                        acc[q] += c[q] * a;
                    }
                    total += a;
                }
            }
            *px = [acc[0] / total, acc[1] / total, acc[2] / total, acc[3] / total];
        }
    });
    out
}

#[cfg(test)]
#[path = "tests_vblur.rs"]
mod tests;

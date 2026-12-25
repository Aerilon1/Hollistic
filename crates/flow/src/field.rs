//! Flow field types: the full-precision [`FlowField`] and its packed cache form [`Packed`].

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// Bumped by any change that moves vectors (part of every cache key). 2: the
/// camera search accepts a fit failing on the reduced copy at full resolution (`global`).
/// illum — 3: pairwise luma CDF + structure-texture normalization in `structure_pair`; 4: bounded
/// illum LUTs and 3×3 bilateral flow cleanup; 5: quadratic unclipped spatial illum + symmetric shadow LUT;
/// 6: default local-contrast structure normalization (sigma 6), refine alpha 52, DIS bg_lead 925.
pub const FLOW_VERSION: u32 = 6;

/// Packed vectors are 1/16 px.
pub const PACK_SCALE: f32 = 16.0;

/// Which of a field's two directions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Dir {
    /// A → B.
    Fw,
    /// B → A.
    Bw,
}

/// Dense flow between two frames, both directions, on a `w × h` grid. Vectors are in pixels of
/// this grid: `fw[x]` takes pixel `x` of A to its position in B, `bw[x]` pixel `x` of B to A.
/// `conf` (0..1, forward: on A's grid), `conf_bw` (backward: on B's) and the occlusion masks are
/// filled by the consistency stage; until then they are ones / false.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FlowField {
    pub w: usize,
    pub h: usize,
    pub fw: Vec<[f32; 2]>,
    pub bw: Vec<[f32; 2]>,
    pub conf: Vec<f32>,
    pub conf_bw: Vec<f32>,
    pub occ_fw: Vec<bool>,
    pub occ_bw: Vec<bool>,
}

/// Bilinear sample of a vector field at continuous coordinates (pixel centres at +0.5), edges
/// repeated; `[0, 0]` for an empty or malformed field.
pub fn sample(v: &[[f32; 2]], w: usize, h: usize, x: f64, y: f64) -> [f32; 2] {
    if w == 0 || h == 0 || v.len() != w * h {
        return [0.0; 2];
    }
    let fx = (x - 0.5).clamp(0.0, (w - 1) as f64);
    let fy = (y - 0.5).clamp(0.0, (h - 1) as f64);
    let (x0, y0) = (fx.floor() as usize, fy.floor() as usize);
    let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
    let (tx, ty) = ((fx - x0 as f64) as f32, (fy - y0 as f64) as f32);
    let g = |c: usize, r: usize| v[r * w + c];
    let mut o = [0.0; 2];
    for i in 0..2 {
        let top = g(x0, y0)[i] + (g(x1, y0)[i] - g(x0, y0)[i]) * tx;
        let bot = g(x0, y1)[i] + (g(x1, y1)[i] - g(x0, y1)[i]) * tx;
        o[i] = top + (bot - top) * ty;
    }
    o
}

/// Bilinear sample of a scalar plane (same conventions as [`sample`]).
pub fn sample_scalar(v: &[f32], w: usize, h: usize, x: f64, y: f64) -> f32 {
    if w == 0 || h == 0 || v.len() != w * h {
        return 0.0;
    }
    let fx = (x - 0.5).clamp(0.0, (w - 1) as f64);
    let fy = (y - 0.5).clamp(0.0, (h - 1) as f64);
    let (x0, y0) = (fx.floor() as usize, fy.floor() as usize);
    let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
    let (tx, ty) = ((fx - x0 as f64) as f32, (fy - y0 as f64) as f32);
    let top = v[y0 * w + x0] + (v[y0 * w + x1] - v[y0 * w + x0]) * tx;
    let bot = v[y1 * w + x0] + (v[y1 * w + x1] - v[y1 * w + x0]) * tx;
    top + (bot - top) * ty
}

impl FlowField {
    /// No motion, full confidence, nothing occluded.
    pub fn zero(w: usize, h: usize) -> FlowField {
        let n = w * h;
        FlowField {
            w,
            h,
            fw: vec![[0.0; 2]; n],
            bw: vec![[0.0; 2]; n],
            conf: vec![1.0; n],
            conf_bw: vec![1.0; n],
            occ_fw: vec![false; n],
            occ_bw: vec![false; n],
        }
    }

    /// The vector of direction `dir` at continuous coordinates (pixel centres at +0.5).
    pub fn at(&self, dir: Dir, x: f64, y: f64) -> [f32; 2] {
        match dir {
            Dir::Fw => sample(&self.fw, self.w, self.h, x, y),
            Dir::Bw => sample(&self.bw, self.w, self.h, x, y),
        }
    }

    /// The field resampled to `w × h` with its vectors scaled to that grid (a field estimated at
    /// the working size, used at any output size).
    pub fn scaled_to(&self, w: usize, h: usize) -> FlowField {
        if self.w == 0 || self.h == 0 || w == 0 || h == 0 {
            return FlowField::zero(w, h);
        }
        let (kx, ky) = (w as f64 / self.w as f64, h as f64 / self.h as f64);
        let src = |x: usize, y: usize| (((x as f64 + 0.5) / kx), ((y as f64 + 0.5) / ky));
        let mut out = FlowField::zero(w, h);
        // Row by row in parallel (the same values: 4K frames on a 1080p
        // field took ~350 ms on one thread, the projected Motion Weighted's largest part).
        let FlowField { fw, bw, conf, conf_bw, occ_fw, occ_bw, .. } = &mut out;
        fw.par_chunks_mut(w)
            .zip(bw.par_chunks_mut(w))
            .zip(conf.par_chunks_mut(w))
            .zip(conf_bw.par_chunks_mut(w))
            .zip(occ_fw.par_chunks_mut(w))
            .zip(occ_bw.par_chunks_mut(w))
            .enumerate()
            .for_each(|(y, (((((fw, bw), conf), conf_bw), occ_fw), occ_bw))| {
                for (x, fwx) in fw.iter_mut().enumerate() {
                    let (sx, sy) = src(x, y);
                    let f = self.at(Dir::Fw, sx, sy);
                    let b = self.at(Dir::Bw, sx, sy);
                    *fwx = [(f[0] as f64 * kx) as f32, (f[1] as f64 * ky) as f32];
                    bw[x] = [(b[0] as f64 * kx) as f32, (b[1] as f64 * ky) as f32];
                    conf[x] = sample_scalar(&self.conf, self.w, self.h, sx, sy);
                    conf_bw[x] = sample_scalar(&self.conf_bw, self.w, self.h, sx, sy);
                    let (nx, ny) = ((sx.floor() as usize).min(self.w - 1), (sy.floor() as usize).min(self.h - 1));
                    let j = ny * self.w + nx;
                    occ_fw[x] = self.occ_fw.get(j).copied().unwrap_or(false);
                    occ_bw[x] = self.occ_bw.get(j).copied().unwrap_or(false);
                }
            });
        out
    }

    /// The packed form (1/16 px vectors saturating at ±2047.9375 px, u8 confidence, occlusion
    /// bits). Non-finite values pack as 0.
    pub fn pack(&self) -> Packed {
        let q = |v: f32| {
            let s = v * PACK_SCALE;
            if s.is_finite() { s.round().clamp(-(i16::MAX as f32), i16::MAX as f32) as i16 } else { 0 }
        };
        let n = self.w * self.h;
        let get = |v: &Vec<[f32; 2]>, i: usize| v.get(i).copied().unwrap_or([0.0; 2]);
        let c8 = |v: &Vec<f32>, i: usize| {
            let c = v.get(i).copied().unwrap_or(0.0);
            if c.is_finite() { (c.clamp(0.0, 1.0) * 255.0).round() as u8 } else { 0 }
        };
        Packed {
            w: self.w,
            h: self.h,
            fw: (0..n).map(|i| get(&self.fw, i).map(q)).collect(),
            bw: (0..n).map(|i| get(&self.bw, i).map(q)).collect(),
            conf: (0..n).map(|i| c8(&self.conf, i)).collect(),
            conf_bw: (0..n).map(|i| c8(&self.conf_bw, i)).collect(),
            occ: (0..n).map(|i| self.occ_fw.get(i).copied().unwrap_or(false) as u8 | (self.occ_bw.get(i).copied().unwrap_or(false) as u8) << 1).collect(),
        }
    }
}

/// The cache form of a [`FlowField`] (≈ 12 MB raw for 1080p fw + bw).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Packed {
    pub w: usize,
    pub h: usize,
    /// 1/16 px.
    pub fw: Vec<[i16; 2]>,
    pub bw: Vec<[i16; 2]>,
    /// Forward and backward confidence × 255.
    pub conf: Vec<u8>,
    pub conf_bw: Vec<u8>,
    /// Bit 0 forward occluded, bit 1 backward occluded.
    pub occ: Vec<u8>,
}

impl Packed {
    pub fn unpack(&self) -> FlowField {
        let n = self.w * self.h;
        let v = |p: Option<&[i16; 2]>| p.map_or([0.0; 2], |p| [p[0] as f32 / PACK_SCALE, p[1] as f32 / PACK_SCALE]);
        FlowField {
            w: self.w,
            h: self.h,
            fw: (0..n).map(|i| v(self.fw.get(i))).collect(),
            bw: (0..n).map(|i| v(self.bw.get(i))).collect(),
            conf: (0..n).map(|i| self.conf.get(i).map_or(0.0, |c| *c as f32 / 255.0)).collect(),
            conf_bw: (0..n).map(|i| self.conf_bw.get(i).map_or(0.0, |c| *c as f32 / 255.0)).collect(),
            occ_fw: (0..n).map(|i| self.occ.get(i).is_some_and(|o| o & 1 != 0)).collect(),
            occ_bw: (0..n).map(|i| self.occ.get(i).is_some_and(|o| o & 2 != 0)).collect(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(s: &mut u64) -> f32 {
        *s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        ((*s >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
    }

    #[test]
    fn pack_round_trips_within_a_32nd() {
        let mut s = 7u64;
        let (w, h) = (13, 9);
        let mut f = FlowField::zero(w, h);
        for i in 0..w * h {
            f.fw[i] = [lcg(&mut s) * 300.0, lcg(&mut s) * 300.0];
            f.bw[i] = [lcg(&mut s) * 2000.0, lcg(&mut s) * 0.7];
            f.conf[i] = lcg(&mut s).abs();
            f.conf_bw[i] = lcg(&mut s).abs();
            f.occ_fw[i] = lcg(&mut s) > 0.0;
            f.occ_bw[i] = lcg(&mut s) > 0.3;
        }
        let back = f.pack().unpack();
        for i in 0..w * h {
            for k in 0..2 {
                assert!((back.fw[i][k] - f.fw[i][k]).abs() <= 1.0 / 32.0 + 1e-4);
                assert!((back.bw[i][k] - f.bw[i][k]).abs() <= 1.0 / 32.0 + 1e-4);
            }
            assert!((back.conf[i] - f.conf[i]).abs() <= 0.5 / 255.0 + 1e-6);
            assert!((back.conf_bw[i] - f.conf_bw[i]).abs() <= 0.5 / 255.0 + 1e-6);
        }
        assert_eq!((back.occ_fw, back.occ_bw), (f.occ_fw, f.occ_bw));
    }

    #[test]
    fn pack_saturates() {
        let mut f = FlowField::zero(3, 1);
        f.fw = vec![[5000.0, -5000.0], [f32::NAN, f32::INFINITY], [2047.9, -2047.9]];
        let p = f.pack();
        assert_eq!(p.fw[0], [i16::MAX, -i16::MAX], "clamps, no wrap");
        assert_eq!(p.fw[1], [0, 0], "non-finite packs as 0");
        let u = p.unpack();
        assert!((u.fw[0][0] - 2047.9375).abs() < 1e-3 && (u.fw[2][1] + 2047.9).abs() < 1.0 / 32.0);
    }

    #[test]
    fn scaled_to_doubles_vectors() {
        let mut f = FlowField::zero(4, 3);
        f.fw = vec![[1.5, -0.5]; 12];
        f.bw = vec![[-2.0, 1.0]; 12];
        let d = f.scaled_to(8, 6);
        assert_eq!((d.w, d.h, d.fw.len()), (8, 6, 48));
        assert!(d.fw.iter().all(|v| *v == [3.0, -1.0]) && d.bw.iter().all(|v| *v == [-4.0, 2.0]));
        assert!(d.conf.iter().all(|c| *c == 1.0));
        assert_eq!(FlowField::default().scaled_to(2, 2), FlowField::zero(2, 2));
        // Bilinear between pixel centres.
        let mut g = FlowField::zero(2, 1);
        g.fw = vec![[0.0, 0.0], [2.0, 0.0]];
        assert_eq!(g.at(Dir::Fw, 1.0, 0.5), [1.0, 0.0]);
    }
}

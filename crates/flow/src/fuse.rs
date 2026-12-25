//! **flow fusion** (FLOW §4.1 item 5): per
//! pixel and direction, the best of several motion candidates (our refined flow, the neural
//! GMFlow flow, the camera's global motion; the segment anchors), then the refinement and a
//! fresh consistency pass. The Quality ▸ Best tier's field.
//!
//! For a pixel `x` of A and candidate `k` with forward vector `v = fw_k(x)`:
//!
//! - **cost** `c_k(x) = ρ + λ_fb · max(0, min(e, fb_cap) − fb_free) + λ_line · ℓ`: `ρ` the structure image's weighted mean absolute residual
//!   `|B(x + v) − A(x)|` ([`OUT_COST`] when `x + v` leaves the frame), `e = |v + bw_k(x + v)|` the
//!   candidate's own forward-backward round trip; `ℓ` the **line misalignment**
//!   (FLOW §4.1 item 5): the mean over the 3 × 3 window around `x` of `|L_A(x + d) − L_B(x + d + v)|`
//!   on the two frames' soft line maps ([`crate::lines`]; `λ_line` 0 in [`FuseOpts::best`], 1 in
//!   [`FuseOpts::lines`], Tracking Prep ▸ Lines; 0 where `x + v` leaves the frame);
//! - **label**: the candidate with the lowest cost averaged over a box around `x` (edges
//!   repeated), decided at the smallest of three boxes (`windows`, 3 × 3 to 33 × 33) where the
//!   winner leads by more than `tie`: a flat cel interior, where every candidate matches, takes
//!   the decision of the edges around it; undecided at every box, the first candidate within
//!   `tie` of the best (ties go to the earlier candidate, the same on CPU and GPU);
//! - **mode filter**: each label is replaced by the `5 × 5` binomial-weighted mode of the labels
//!   around it (integer weights `[1 4 6 4 1]²`, ties to the earlier candidate): deterministic and
//!   the same on the GPU;
//! - the fused field takes each pixel's winner's vector, then **the refinement** on the
//!   full-resolution level ([`refine`], seeded by the fused field) and **consistency** (confidence,
//!   occlusion) from scratch.
//!
//! The backward direction is the same with A and B swapped. Deterministic: every stage is a map
//! gathered by index (no reduction depends on thread order).

use effectcraft_raster::Image;
use effectcraft_track::Plane;
use effectcraft_track::solve::Homography;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::FlowError;
use crate::consistency::{OccOpts, consistency_with};
use crate::dis::{MAX_CH, same_size};
use crate::field::{FlowField, sample, sample_scalar};
use crate::pyramid::Level;
use crate::refine::{RefineOpts, refine};
use crate::structure::{StructureOpts, structure};

/// Bumped by any change that moves fused vectors (part of [`FuseOpts::hash`]).
pub const FUSE_VERSION: u32 = 1;

/// The most candidates a fusion takes (one per [`Kind`]).
pub const MAX_CANDIDATES: usize = 4;

/// A residual's cost where the candidate's vector leaves the frame (structure-image units: about
/// 13 8-bit levels, a clear mismatch).
pub const OUT_COST: f32 = 0.05;

/// The mode filter's radius (5 × 5) and its binomial weights per axis.
pub const MODE_RADIUS: usize = 2;
pub const MODE_TAPS: [u32; 5] = [1, 4, 6, 4, 1];

/// Where a candidate comes from (its order in [`fuse`]'s list breaks ties, not its kind).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Kind {
    /// The refined DIS field (the Good tier's).
    Dis,
    /// The ML worker's GMFlow flow.
    Neural,
    /// The camera's global motion ([`homography_field`]).
    Homography,
    /// Segment-anchored flow (empty until then).
    Anchored,
}

/// One motion candidate: a field on the frames' grid (another size is resampled; an empty field
/// is left out).
#[derive(Clone, Debug, PartialEq)]
pub struct Candidate {
    pub kind: Kind,
    pub field: FlowField,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FuseOpts {
    /// The structure image the costs and the refinement use.
    pub structure: StructureOpts,
    /// Weight of the forward-backward error (structure units per pixel).
    pub lambda_fb: f32,
    /// The forward-backward error counts from this (px: a neural flow's round trips are off by
    /// about a pixel where they are right)…
    pub fb_free: f32,
    /// …up to this (px).
    pub fb_cap: f32,
    /// Weight of the line-alignment error (1 with Tracking Prep ▸ Lines,
    /// [`FuseOpts::lines`]; 0: the line maps aren't made).
    pub lambda_line: f32,
    /// The cost boxes' radii, small to large (1 = 3 × 3): a pixel is decided at the smallest box
    /// where its winner leads by more than `tie` (a flat cel interior, where every candidate
    /// matches, takes the decision of the edges around it).
    pub windows: [u32; 3],
    /// The lead (structure units) a box's winner needs to decide there.
    pub tie: f32,
    /// The refinement after the fusion.
    pub refine: RefineOpts,
    /// [`FUSE_VERSION`].
    pub version: u32,
    /// The occlusion term of the fused field's consistency (on with Tracking Prep ▸
    /// Lines, [`FuseOpts::lines`]; in the key only when on).
    #[serde(default)]
    pub occ: OccOpts,
}

impl Default for FuseOpts {
    fn default() -> Self {
        FuseOpts::best()
    }
}

impl FuseOpts {
    /// Quality ▸ Best's defaults (measured on the retime bench, docs/retime-bench.md).
    pub fn best() -> FuseOpts {
        FuseOpts {
            structure: StructureOpts::default(),
            lambda_fb: 0.01,
            fb_free: 2.0,
            fb_cap: 4.0,
            lambda_line: 0.0,
            windows: [1, 4, 16],
            tie: 0.001,
            refine: RefineOpts::default(),
            version: FUSE_VERSION,
            occ: OccOpts::default(),
        }
    }

    /// Best with Tracking Prep ▸ Lines: the line-alignment term on (`λ_line` 1).
    pub fn lines() -> FuseOpts {
        FuseOpts { lambda_line: 1.0, occ: OccOpts::on(), ..FuseOpts::best() }
    }

    /// The fusion options of Tracking Prep `prep` (Lines: [`FuseOpts::lines`]).
    pub fn for_prep(prep: crate::structure::Prep) -> FuseOpts {
        if prep.base() == crate::structure::Prep::Lines { FuseOpts::lines() } else { FuseOpts::best() } // base
    }

    /// The line term is on (the fusion makes both frames' line maps).
    pub fn uses_lines(&self) -> bool {
        self.lambda_line > 0.0 && self.lambda_line.is_finite()
    }

    /// Every setting as `(name, bits)`, in declaration order.
    pub fn fields(&self) -> Vec<(String, u64)> {
        let mut v: Vec<(String, u64)> = vec![];
        v.extend(self.structure.fields().iter().map(|(n, b)| (format!("structure.{n}"), *b)));
        v.push(("lambdaFb".into(), self.lambda_fb.to_bits() as u64));
        v.push(("fbFree".into(), self.fb_free.to_bits() as u64));
        v.push(("fbCap".into(), self.fb_cap.to_bits() as u64));
        v.push(("lambdaLine".into(), self.lambda_line.to_bits() as u64));
        v.extend(self.windows.iter().enumerate().map(|(i, r)| (format!("windows.{i}"), u64::from(*r))));
        v.push(("tie".into(), self.tie.to_bits() as u64));
        v.extend(self.refine.fields().iter().map(|(n, b)| (format!("refine.{n}"), *b)));
        v.push(("version".into(), self.version as u64));
        // The line maps' settings, only when the line term is on (keys without it
        // didn't move).
        if self.uses_lines() {
            v.push(("lineMap".into(), u64::from(crate::lines::LINE_MAP_VERSION)));
            v.extend(crate::lines::LineOpts::default().fields().iter().map(|(n, b)| (format!("lineOpts.{n}"), *b)));
        }
        v.extend(self.occ.fields().into_iter().map(|(n, b)| (format!("occ.{n}"), b)));
        v
    }

    /// FNV-1a 64 of [`fields`](Self::fields) (as `FlowOpts::hash`: the cache-key contract).
    pub fn hash(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mut eat = |b: u8| {
            h ^= b as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        };
        for (name, bits) in self.fields() {
            name.bytes().for_each(&mut eat);
            eat(0);
            bits.to_le_bytes().into_iter().for_each(&mut eat);
        }
        h
    }
}

/// The camera's motion as a field on a `w × h` grid: `fw = H(p) − p`, `bw = H⁻¹(p) − p` (no
/// homography, or one without an inverse: no motion; a non-finite vector: 0).
pub fn homography_field(hm: Option<&Homography>, w: usize, h: usize) -> FlowField {
    let mut f = FlowField::zero(w, h);
    let Some(hm) = hm else { return f };
    let inv = hm.inverse();
    let at = |m: &Homography, i: usize| {
        let p = [(i % w) as f64 + 0.5, (i / w) as f64 + 0.5];
        let q = m.apply(p);
        let v = [(q[0] - p[0]) as f32, (q[1] - p[1]) as f32];
        if v[0].is_finite() && v[1].is_finite() { v } else { [0.0; 2] }
    };
    f.fw = (0..w * h).into_par_iter().map(|i| at(hm, i)).collect();
    if let Some(inv) = inv {
        f.bw = (0..w * h).into_par_iter().map(|i| at(&inv, i)).collect();
    } else {
        f.fw = vec![[0.0; 2]; w * h];
    }
    f
}

/// Per-pixel costs of one candidate in one direction: `there` (from `from`'s pixels into `to`)
/// and its own way `back`.
fn costs(there: &[[f32; 2]], back: &[[f32; 2]], from: &Plane, to: &Plane, weights: &[f32], opts: &FuseOpts, lines: Option<(&[f32], &[f32])>) -> Vec<f32> {
    let (w, h) = (from.w, from.h);
    let ch = from.ch.min(MAX_CH);
    let wsum: f32 = weights.iter().take(ch).map(|v| v.max(0.0)).sum();
    (0..w * h)
        .into_par_iter()
        .map(|i| {
            let (x, y) = ((i % w) as f64 + 0.5, (i / w) as f64 + 0.5);
            let v = there[i];
            let (qx, qy) = (x + v[0] as f64, y + v[1] as f64);
            let rho = if !(0.0..w as f64).contains(&qx) || !(0.0..h as f64).contains(&qy) || wsum <= 0.0 {
                OUT_COST
            } else {
                let mut buf = [0.0f32; MAX_CH];
                to.sample(qx, qy, &mut buf[..ch]);
                let mut r = 0.0f32;
                for c in 0..ch {
                    r += weights.get(c).copied().unwrap_or(0.0).max(0.0) * (buf[c] - from.data[i * from.ch + c]).abs();
                }
                r / wsum
            };
            let bv = sample(back, w, h, qx, qy);
            let e = (v[0] + bv[0]).hypot(v[1] + bv[1]);
            let mut c = rho + opts.lambda_fb * (e.min(opts.fb_cap) - opts.fb_free).max(0.0);
            // The line misalignment over the 3 × 3 window.
            if let Some((lf, lt)) = lines
                && (0.0..w as f64).contains(&qx)
                && (0.0..h as f64).contains(&qy)
            {
                c += opts.lambda_line * line_misalignment(lf, lt, w, h, i, v);
            }
            if c.is_finite() { c } else { f32::MAX }
        })
        .collect()
}

/// The mean over the 3 × 3 window around pixel `i` of `|L_from(x + d) − L_to(x + d + v)|`
/// (`L_from` at the pixel, edges repeated; `L_to` bilinear, as the GPU's `ofl_fuse_cost`), summed
/// row by row in f32.
pub fn line_misalignment(lf: &[f32], lt: &[f32], w: usize, h: usize, i: usize, v: [f32; 2]) -> f32 {
    if lf.len() != w * h || lt.len() != w * h || w == 0 || h == 0 {
        return 0.0;
    }
    let (x, y) = ((i % w) as i64, (i / w) as i64);
    let mut s = 0.0f32;
    for dy in -1i64..=1 {
        for dx in -1i64..=1 {
            let (xx, yy) = ((x + dx).clamp(0, w as i64 - 1), (y + dy).clamp(0, h as i64 - 1));
            let here = lf[yy as usize * w + xx as usize];
            let there = sample_scalar(lt, w, h, xx as f64 + 0.5 + f64::from(v[0]), yy as f64 + 0.5 + f64::from(v[1]));
            s += (here - there).abs();
        }
    }
    s / 9.0
}

/// The mean of `v` over the `(2r + 1)²` box around each pixel (edges repeated): a horizontal then
/// a vertical pass, each summing left to right (top to bottom) in f32, as the GPU's `ofl_box`.
pub fn box_mean(v: &[f32], w: usize, h: usize, r: usize) -> Vec<f32> {
    let r = r as isize;
    let k = (2 * r + 1) as f32;
    let pass = |src: &[f32], horizontal: bool| -> Vec<f32> {
        (0..w * h)
            .into_par_iter()
            .map(|i| {
                let (x, y) = ((i % w) as isize, (i / w) as isize);
                let mut s = 0.0f32;
                for d in -r..=r {
                    let j = if horizontal {
                        y as usize * w + (x + d).clamp(0, w as isize - 1) as usize
                    } else {
                        (y + d).clamp(0, h as isize - 1) as usize * w + x as usize
                    };
                    s += src[j];
                }
                s / k
            })
            .collect()
    };
    pass(&pass(v, true), false)
}

/// Each pixel's cheapest candidate (`costs[k]`: candidate `k`'s per-pixel plane), deciding at the
/// smallest box of `windows` where the winner leads by more than `tie`; undecided at every box,
/// the first candidate within `tie` of the largest box's best (ties go to the earlier candidate).
fn pick(costs: &[Vec<f32>], w: usize, h: usize, windows: &[u32], tie: f32) -> Vec<u8> {
    let boxed: Vec<Vec<Vec<f32>>> = windows.iter().map(|r| costs.iter().map(|c| box_mean(c, w, h, *r as usize)).collect()).collect();
    (0..w * h)
        .into_par_iter()
        .map(|i| {
            let mut label = 0u8;
            for (lv, level) in boxed.iter().enumerate() {
                let (mut best, mut bc, mut second) = (0usize, f32::INFINITY, f32::INFINITY);
                for (k, plane) in level.iter().enumerate() {
                    let c = plane[i];
                    if c < bc {
                        (best, second, bc) = (k, bc, c);
                    } else if c < second {
                        second = c;
                    }
                }
                label = best as u8;
                if second - bc > tie {
                    break;
                }
                if lv + 1 == boxed.len() {
                    // Undecided everywhere: the first candidate within `tie` of the best.
                    label = level.iter().position(|p| p[i] <= bc + tie).unwrap_or(best) as u8;
                }
            }
            label
        })
        .collect()
}

/// The 5 × 5 binomial-weighted mode of `labels` (edges repeated; ties to the lower label).
pub fn mode_filter(labels: &[u8], w: usize, h: usize) -> Vec<u8> {
    let r = MODE_RADIUS as isize;
    (0..w * h)
        .into_par_iter()
        .map(|i| {
            let (x, y) = ((i % w) as isize, (i / w) as isize);
            let mut votes = [0u32; MAX_CANDIDATES];
            for dy in -r..=r {
                let yy = (y + dy).clamp(0, h as isize - 1) as usize;
                for dx in -r..=r {
                    let xx = (x + dx).clamp(0, w as isize - 1) as usize;
                    let wt = MODE_TAPS[(dy + r) as usize] * MODE_TAPS[(dx + r) as usize];
                    if let Some(v) = votes.get_mut(labels[yy * w + xx] as usize) {
                        *v += wt;
                    }
                }
            }
            let mut best = 0usize;
            for (k, v) in votes.iter().enumerate() {
                if *v > votes[best] {
                    best = k;
                }
            }
            best as u8
        })
        .collect()
}

/// The candidates as fields on `w × h` (resampled when needed; empty ones left out), at most
/// [`MAX_CANDIDATES`].
pub fn usable(candidates: &[Candidate], w: usize, h: usize) -> Vec<FlowField> {
    candidates
        .iter()
        .filter(|c| c.field.w > 0 && c.field.h > 0 && c.field.fw.len() == c.field.w * c.field.h && c.field.bw.len() == c.field.fw.len())
        .take(MAX_CANDIDATES)
        .map(|c| if (c.field.w, c.field.h) == (w, h) { c.field.clone() } else { c.field.scaled_to(w, h) })
        .collect()
}

/// The smoothed labels of both directions (`fw` on A's grid, `bw` on B's) for `cands` (already
/// [`usable`]) on the structure images `sa`, `sb`. The GPU's `ofl_label` / `ofl_mode` are checked
/// against these.
pub fn labels(sa: &Plane, sb: &Plane, cands: &[FlowField], opts: &FuseOpts) -> (Vec<u8>, Vec<u8>) {
    labels_lines(sa, sb, None, cands, opts)
}

/// [`labels`] with the two frames' soft line maps (`(A's, B's)`, used when
/// [`FuseOpts::uses_lines`]).
pub fn labels_lines(sa: &Plane, sb: &Plane, lines: Option<(&[f32], &[f32])>, cands: &[FlowField], opts: &FuseOpts) -> (Vec<u8>, Vec<u8>) {
    let (w, h) = (sa.w, sa.h);
    let weights = opts.structure.weights();
    let lines = lines.filter(|(a, b)| opts.uses_lines() && a.len() == w * h && b.len() == w * h);
    let one = |from: &Plane, to: &Plane, fw: bool| {
        let lp = lines.map(|(a, b)| if fw { (a, b) } else { (b, a) });
        let c: Vec<Vec<f32>> = cands
            .iter()
            .map(|f| if fw { costs(&f.fw, &f.bw, from, to, &weights, opts, lp) } else { costs(&f.bw, &f.fw, from, to, &weights, opts, lp) })
            .collect();
        mode_filter(&pick(&c, w, h, &opts.windows, opts.tie), w, h)
    };
    (one(sa, sb, true), one(sb, sa, false))
}

/// The fused flow between two frames of one size (FLOW §4.1 item 5; see the module docs). No
/// usable candidate: zero motion, refined. Frames of different sizes → [`FlowError::Size`].
pub fn fuse(a: &Image, b: &Image, candidates: &[Candidate], opts: &FuseOpts) -> Result<FlowField, FlowError> {
    same_size(a, b)?;
    let (w, h) = (a.width as usize, a.height as usize);
    if w == 0 || h == 0 {
        return Ok(FlowField::zero(w, h));
    }
    let (sa, sb) = (structure(a, &opts.structure), structure(b, &opts.structure));
    // The line term's maps.
    let lines = opts.uses_lines().then(|| fuse_line_maps(a, b));
    Ok(fuse_planes_lines(&sa, &sb, lines.as_ref().map(|(x, y)| (x.as_slice(), y.as_slice())), candidates, opts))
}

/// The soft line maps the line term compares (`lines::line_map`, default options).
pub fn fuse_line_maps(a: &Image, b: &Image) -> (Vec<f32>, Vec<f32>) {
    let o = crate::lines::LineOpts::default();
    let (la, lb) = rayon::join(|| crate::lines::line_map(a, &o), || crate::lines::line_map(b, &o));
    (la.soft, lb.soft)
}

/// [`fuse`] on the structure images (one size).
pub fn fuse_planes(sa: &Plane, sb: &Plane, candidates: &[Candidate], opts: &FuseOpts) -> FlowField {
    fuse_planes_lines(sa, sb, None, candidates, opts)
}

/// [`fuse_planes`] with the frames' soft line maps for the line term.
pub fn fuse_planes_lines(sa: &Plane, sb: &Plane, lines: Option<(&[f32], &[f32])>, candidates: &[Candidate], opts: &FuseOpts) -> FlowField {
    let (w, h) = (sa.w, sa.h);
    let cands = usable(candidates, w, h);
    let weights = opts.structure.weights();
    let mut f = FlowField::zero(w, h);
    if (sb.w, sb.h) != (w, h) || sa.ch != sb.ch {
        return f;
    }
    if !cands.is_empty() {
        let (lf, lb) = labels_lines(sa, sb, lines, &cands, opts);
        let take = |l: &[u8], fw: bool| -> Vec<[f32; 2]> {
            l.iter().enumerate().map(|(i, k)| cands.get(*k as usize).map_or([0.0; 2], |c| if fw { c.fw[i] } else { c.bw[i] })).collect()
        };
        f.fw = take(&lf, true);
        f.bw = take(&lb, false);
    }
    let (la, lb) = (Level::new(sa.clone()), Level::new(sb.clone()));
    refine(&la, &lb, &mut f.fw, &opts.refine, &weights, None);
    refine(&lb, &la, &mut f.bw, &opts.refine, &weights, None);
    consistency_with(sa, sb, &weights, &mut f, &opts.occ); // The occlusion term
    f
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests_support::{grey, texture};

    /// A frame of two regions: the left half moves by `l`, the right by `r` (each its own
    /// texture), and the true forward field.
    fn two_regions(w: u32, h: u32, l: [f64; 2], r: [f64; 2]) -> (Image, Image, Vec<[f32; 2]>) {
        let half = w as f64 / 2.0;
        let t2 = |x: f64, y: f64| texture(x * 1.3 + 700.0, y * 0.9 + 300.0);
        let a = grey(w, h, |x, y| if x < half { texture(x, y) } else { t2(x, y) });
        let b = grey(w, h, |x, y| if x < half { texture(x - l[0], y - l[1]) } else { t2(x - r[0], y - r[1]) });
        let truth = (0..(w * h) as usize)
            .map(|i| if ((i % w as usize) as f64 + 0.5) < half { [l[0] as f32, l[1] as f32] } else { [r[0] as f32, r[1] as f32] })
            .collect();
        (a, b, truth)
    }

    fn constant(w: usize, h: usize, d: [f32; 2]) -> FlowField {
        let mut f = FlowField::zero(w, h);
        f.fw = vec![d; w * h];
        f.bw = vec![[-d[0], -d[1]]; w * h];
        f
    }

    /// Mean EPE away from the frame's edges and the region border (± `band` px around `x = w/2`).
    fn epe(v: &[[f32; 2]], truth: &[[f32; 2]], w: usize, h: usize, band: usize) -> f64 {
        let (mut s, mut n) = (0.0, 0usize);
        for y in 12..h - 12 {
            for x in 12..w - 12 {
                if x.abs_diff(w / 2) <= band {
                    continue;
                }
                let (p, q) = (v[y * w + x], truth[y * w + x]);
                s += f64::from(p[0] - q[0]).hypot(f64::from(p[1] - q[1]));
                n += 1;
            }
        }
        s / n.max(1) as f64
    }

    /// The homography candidate is right on the left half, DIS's on the right: the fused field
    /// takes each region's winner and beats both.
    #[test]
    fn fusion_takes_each_regions_winner() {
        let (w, h) = (192usize, 128usize);
        let (l, r) = ([3.0, 1.0], [-4.0, 2.0]);
        let (a, b, truth) = two_regions(w as u32, h as u32, l, r);
        let cam = homography_field(Some(&Homography::translation(l)), w, h);
        let dis = constant(w, h, [r[0] as f32, r[1] as f32]);
        let cands = [Candidate { kind: Kind::Dis, field: dis.clone() }, Candidate { kind: Kind::Homography, field: cam.clone() }];
        let f = fuse(&a, &b, &cands, &FuseOpts::best()).unwrap();
        let (e_f, e_d, e_c) = (epe(&f.fw, &truth, w, h, 10), epe(&dis.fw, &truth, w, h, 10), epe(&cam.fw, &truth, w, h, 10));
        assert!(e_f < 0.2 && e_f < e_d && e_f < e_c, "fused {e_f}, dis {e_d}, camera {e_c}");
        // Backward too (B's left half moved by l: its vectors are −l).
        let tb: Vec<[f32; 2]> = truth.iter().map(|v| [-v[0], -v[1]]).collect();
        assert!(epe(&f.bw, &tb, w, h, 12) < 0.25);
        assert!(f.conf.len() == w * h && f.occ_fw.len() == w * h);
    }

    /// One candidate alone fuses to itself, refined (and its consistency recomputed).
    #[test]
    fn one_candidate_fuses_to_itself_refined() {
        let (w, h) = (128usize, 96usize);
        let a = grey(w as u32, h as u32, texture);
        let b = grey(w as u32, h as u32, |x, y| texture(x - 2.5, y + 1.0));
        let mut c = constant(w, h, [2.0, -1.0]);
        c.fw[5] = [9.0, 9.0];
        let f = fuse(&a, &b, &[Candidate { kind: Kind::Dis, field: c.clone() }], &FuseOpts::best()).unwrap();
        let so = StructureOpts::default();
        let (sa, sb) = (structure(&a, &so), structure(&b, &so));
        let (la, lb) = (Level::new(sa.clone()), Level::new(sb.clone()));
        let mut want = c;
        refine(&la, &lb, &mut want.fw, &RefineOpts::default(), &so.weights(), None);
        refine(&lb, &la, &mut want.bw, &RefineOpts::default(), &so.weights(), None);
        crate::consistency::consistency(&sa, &sb, &so.weights(), &mut want);
        assert_eq!(f, want);
    }

    /// The same bits on 1 and 8 threads.
    #[test]
    fn thread_independent() {
        let (w, h) = (160usize, 96usize);
        let (a, b, _) = two_regions(w as u32, h as u32, [2.0, 0.5], [-3.0, 1.5]);
        let mut noisy = constant(w, h, [-3.0, 1.5]);
        for (i, v) in noisy.fw.iter_mut().enumerate() {
            v[0] += ((i * 7919) % 13) as f32 * 0.1 - 0.6;
        }
        let cands = vec![
            Candidate { kind: Kind::Dis, field: noisy },
            Candidate { kind: Kind::Neural, field: constant(w, h, [0.0, 0.0]) },
            Candidate { kind: Kind::Homography, field: homography_field(Some(&Homography::translation([2.0, 0.5])), w, h) },
        ];
        let run = |n: usize| rayon::ThreadPoolBuilder::new().num_threads(n).build().unwrap().install(|| fuse(&a, &b, &cands, &FuseOpts::best()).unwrap());
        assert_eq!(run(1), run(8));
    }

    #[test]
    fn the_mode_filter_breaks_ties_by_order_and_removes_specks() {
        let (w, h) = (9usize, 9usize);
        let mut l = vec![1u8; w * h];
        l[4 * w + 4] = 2;
        assert!(mode_filter(&l, w, h).iter().all(|v| *v == 1), "a lone label goes");
        // Half 0, half 1 (vertical split at x = 4.5 with column 4 shared): ties go to 0.
        let split: Vec<u8> = (0..w * h).map(|i| u8::from(i % w >= 5)).collect();
        let m = mode_filter(&split, w, h);
        assert_eq!(m[4 * w + 2], 0);
        assert_eq!(m[4 * w + 7], 1);
    }

    #[test]
    fn degenerate_inputs_are_defined() {
        let a = grey(32, 24, texture);
        let f = fuse(&a, &a, &[], &FuseOpts::best()).unwrap();
        assert!(f.fw.iter().all(|v| v[0].is_finite()) && f.fw.len() == 32 * 24);
        assert!(fuse(&a, &grey(31, 24, texture), &[], &FuseOpts::best()).is_err());
        assert!(fuse(&Image::new(0, 0), &Image::new(0, 0), &[], &FuseOpts::best()).unwrap().fw.is_empty());
        // A candidate of another size is resampled; an empty one is left out.
        let c = [Candidate { kind: Kind::Anchored, field: FlowField::default() }, Candidate { kind: Kind::Dis, field: constant(16, 12, [1.0, 0.0]) }];
        assert_eq!(usable(&c, 32, 24).len(), 1);
        assert_eq!(usable(&c, 32, 24)[0].fw[0], [2.0, 0.0]);
    }

    #[test]
    fn every_setting_moves_the_hash() {
        let base = FuseOpts::best();
        let mut hashes = vec![base.hash()];
        for k in 0..10 {
            let mut o = base;
            match k {
                9 => o.occ = OccOpts::on(),
                0 => o.lambda_fb += 0.01,
                1 => o.fb_cap += 1.0,
                8 => o.fb_free += 1.0,
                2 => o.lambda_line += 1.0,
                3 => o.windows[2] += 1,
                4 => o.tie += 0.01,
                5 => o.refine.alpha += 1.0,
                6 => o.structure.luma = 0.5,
                _ => o.version += 1,
            }
            hashes.push(o.hash());
        }
        let n = hashes.len();
        hashes.sort_unstable();
        hashes.dedup();
        assert_eq!(hashes.len(), n);
        // Off, the occlusion term's settings are not in the key.
        let mut off = base;
        off.occ.rho = 9.0;
        assert_eq!(off.hash(), base.hash());
        assert!(FuseOpts::lines().occ.enabled() && !base.occ.enabled());
    }

    #[test]
    fn the_homography_field_is_the_camera() {
        let f = homography_field(Some(&Homography::translation([3.0, -1.0])), 8, 6);
        assert!(f.fw.iter().all(|v| (v[0] - 3.0).abs() < 1e-6 && (v[1] + 1.0).abs() < 1e-6));
        assert!(f.bw.iter().all(|v| (v[0] + 3.0).abs() < 1e-6 && (v[1] - 1.0).abs() < 1e-6));
        assert_eq!(homography_field(None, 4, 4), FlowField::zero(4, 4));
    }

    /// Flat cels with 2 px dark outlines move by (3, 1); "DIS" has the fills right
    /// but its outlines 2 px off, the camera's homography is right everywhere: with the line term
    /// the fusion takes the homography along the outlines.
    #[test]
    fn the_line_term_picks_the_aligned_outlines() {
        let (w, h) = (160usize, 120usize);
        let d = [3.0f64, 1.0];
        let ring = |x: f64, y: f64, cx: f64, cy: f64, r: f64| ((x - cx).hypot(y - cy) - r).abs() < 1.0;
        let cel = move |x: f64, y: f64| -> f32 {
            if ring(x, y, 60.0, 60.0, 30.0) || ring(x, y, 110.0, 55.0, 20.0) || (x - 30.0).abs() < 1.0 && (20.0..100.0).contains(&y) {
                0.08
            } else if (x - 60.0).hypot(y - 60.0) < 30.0 {
                0.75
            } else if (x - 110.0).hypot(y - 55.0) < 20.0 {
                0.55
            } else {
                0.9
            }
        };
        let a = grey(w as u32, h as u32, cel);
        let b = grey(w as u32, h as u32, move |x, y| cel(x - d[0], y - d[1]));
        let truth = [d[0] as f32, d[1] as f32];
        let lines_a = crate::lines::line_map(&a, &crate::lines::LineOpts::default());
        // DIS: right in the fills, 2 px off within 3 px of an outline (both directions).
        let near = |i: usize| {
            let (x, y) = ((i % w) as i64, (i / w) as i64);
            (-3..=3).any(|dy| {
                (-3..=3).any(|dx| {
                    let (xx, yy) = (x + dx, y + dy);
                    xx >= 0 && yy >= 0 && (xx as usize) < w && (yy as usize) < h && lines_a.binary[yy as usize * w + xx as usize]
                })
            })
        };
        let mut dis = constant(w, h, truth);
        for i in 0..w * h {
            if near(i) {
                dis.fw[i] = [truth[0] + 2.0, truth[1]];
            }
        }
        let cam = homography_field(Some(&Homography::translation(d)), w, h);
        let cands = [Candidate { kind: Kind::Dis, field: dis }, Candidate { kind: Kind::Homography, field: cam }];
        let so = StructureOpts::default();
        let (sa, sb) = (structure(&a, &so), structure(&b, &so));
        let (la, lb) = fuse_line_maps(&a, &b);
        let usable_c = usable(&cands, w, h);
        let (labels_on, _) = labels_lines(&sa, &sb, Some((&la, &lb)), &usable_c, &FuseOpts::lines());
        let on_lines: Vec<usize> = (0..w * h).filter(|i| lines_a.binary[*i] && (i % w) > 8 && (i % w) < w - 8 && (i / w) > 8 && (i / w) < h - 8).collect();
        assert!(on_lines.len() > 200);
        let homography = on_lines.iter().filter(|i| labels_on[**i] == 1).count();
        assert!(homography * 100 >= on_lines.len() * 95, "{homography} of {} outline pixels", on_lines.len());
        let f = fuse(&a, &b, &cands, &FuseOpts::lines()).unwrap();
        let epe: f32 = on_lines.iter().map(|i| (f.fw[*i][0] - truth[0]).hypot(f.fw[*i][1] - truth[1])).sum::<f32>() / on_lines.len() as f32;
        assert!(epe < 0.3, "outline EPE {epe}");
        // Off, the term isn't computed (`labels` without maps equals the maps ignored).
        let off = FuseOpts::best();
        assert_eq!(labels(&sa, &sb, &usable_c, &off), labels_lines(&sa, &sb, Some((&la, &lb)), &usable_c, &off));
        assert_ne!(FuseOpts::lines().hash(), off.hash());
        assert_eq!(FuseOpts::for_prep(crate::Prep::None), off);
    }
}

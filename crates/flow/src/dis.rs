//! Dense Inverse Search (Kroeger, Timofte, Dai & Van Gool, "Fast Optical Flow using Dense
//! Inverse Search", ECCV 2016), coarse to fine on the structure-image pyramid, both directions,
//! seeded by the global homography (FLOW §4.1 item 3).
//!
//! Per level: every `patch × patch` patch on a `stride` grid (the last row / column aligned to
//! the edge) runs inverse-compositional Gauss–Newton for a translation on the patch (all
//! channels, weighted; not mean-normalised, see `Patch::solve`), starting from the coarser
//! level's field at the patch centre or from the background hypothesis (the global motion, else
//! none) when that matches better, and keeps the best vector it evaluated. A textureless patch
//! takes the background hypothesis (it can't see its own motion). Densification is
//! a gather: each pixel averages the patches covering it, weighted by `1 / max(1, |d|·255)` with
//! `d` the pixel's own weighted photometric error under that patch's vector (the paper's
//! per-pixel weight; intensities here are 0..1).
//!
//! Deterministic by construction: each patch is independent, each pixel is a gather, every sum
//! runs in a fixed order, and rayon only maps (results collected by index).

use effectcraft_raster::Image;
use effectcraft_track::Plane;
use effectcraft_track::solve::Homography;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::FlowError;
use crate::field::{FlowField, sample};
use crate::global::global_motion;
use crate::pyramid::{Level, MAX_LEVELS, Pyramid};
use crate::structure::{StructureOpts, structure};

/// Most channels a structure image may have.
pub const MAX_CH: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DisOpts {
    /// Patch side (level pixels).
    pub patch: usize,
    /// Patch grid spacing.
    pub stride: usize,
    /// Gauss–Newton iterations per patch.
    pub iters: usize,
    /// The coarsest level's shorter side is at least this.
    pub min_side: usize,
    /// Finest level DIS runs on (0 = full resolution; above, the field is upsampled).
    pub finest: usize,
    /// The share (per mille) of the background start's error a patch's propagated
    /// start must beat to be kept ([`BG_LEAD`] in earlier versions; Motion Sensitivity moves it,
    /// `FlowOpts::sensitive`). In the key only when not [`BG_LEAD`].
    #[serde(default = "bg_lead_default")]
    pub bg_lead: u16,
}

/// [`DisOpts::bg_lead`]'s default (`0.925`).
pub const BG_LEAD: u16 = 925;

fn bg_lead_default() -> u16 {
    BG_LEAD
}

impl Default for DisOpts {
    fn default() -> Self {
        DisOpts { patch: 8, stride: 4, iters: 16, min_side: 32, finest: 0, bg_lead: BG_LEAD }
    }
}

impl DisOpts {
    /// Every field in declaration order (the cache-key contract). `bgLead` only
    /// when not the default (the keys of every flow before it didn't move).
    pub fn fields(&self) -> Vec<(&'static str, u64)> {
        let mut v = vec![
            ("patch", self.patch as u64),
            ("stride", self.stride as u64),
            ("iters", self.iters as u64),
            ("minSide", self.min_side as u64),
            ("finest", self.finest as u64),
        ];
        if self.bg_lead != BG_LEAD {
            v.push(("bgLead", u64::from(self.bg_lead)));
        }
        v
    }

    /// [`DisOpts::bg_lead`] as a factor (the f32 the GPU kernel takes).
    pub fn lead(&self) -> f32 {
        if self.bg_lead == BG_LEAD { 0.925 } else { f32::from(self.bg_lead.clamp(500, 1000)) / 1000.0 }
    }

    /// The factor the CPU patch compares in f64: at the default the literal
    /// `0.925`, else [`DisOpts::lead`] (the GPU kernel's f32).
    pub fn cpu_lead(&self) -> f64 {
        if self.bg_lead == BG_LEAD { 0.925 } else { f64::from(self.lead()) }
    }
}

/// Patch origins along a side of `n`: every `s` from 0, plus `n − p` (empty when `n < p`).
fn grid(n: usize, p: usize, s: usize) -> Vec<usize> {
    if n < p || p == 0 {
        return vec![];
    }
    let mut v: Vec<usize> = (0..=n - p).step_by(s.max(1)).collect();
    if v.last() != Some(&(n - p)) {
        v.push(n - p);
    }
    v
}

/// For each coordinate, the range of patch indices whose patch covers it.
fn cover(origins: &[usize], p: usize, n: usize) -> Vec<(usize, usize)> {
    (0..n).map(|x| (origins.partition_point(|&o| o + p <= x), origins.partition_point(|&o| o <= x))).collect()
}

/// Bilinear sample of every channel of `pl` (edges repeated) into `out`.
#[inline]
fn sample_all(pl: &Plane, x: f64, y: f64, out: &mut [f32; MAX_CH]) {
    let ch = pl.ch.min(MAX_CH);
    pl.sample(x, y, &mut out[..ch]);
}

struct Patch<'a> {
    a: &'a Level,
    b: &'a Level,
    w: [f32; MAX_CH],
    ch: usize,
    p: usize,
    /// `DisOpts::cpu_lead` (0.95 by default).
    lead: f64,
}

#[derive(Default)]
struct PatchScratch {
    t: Vec<f32>,
    gx: Vec<f32>,
    gy: Vec<f32>,
    mw: Vec<f64>,
}

impl Patch<'_> {
    /// Gauss–Newton for the patch at `(px, py)` from the propagated vector `u0` or the background
    /// hypothesis `bg` (the camera's motion, or none), whichever matches better; a textureless
    /// patch takes `bg`. `hint` (a segment anchor's motion) is a third start, taken
    /// when it matches clearly better than the other two.
    fn solve(&self, px: usize, py: usize, u0: [f32; 2], bg: [f32; 2], hint: Option<[f32; 2]>, iters: usize, scratch: &mut PatchScratch) -> [f32; 2] {
        let (p, ch) = (self.p, self.ch);
        let n = p * p;
        let aw = self.a.w();
        scratch.t.resize(n * ch, 0.0);
        scratch.gx.resize(n * ch, 0.0);
        scratch.gy.resize(n * ch, 0.0);
        let t = &mut scratch.t[..n * ch];
        let gx = &mut scratch.gx[..n * ch];
        let gy = &mut scratch.gy[..n * ch];
        for j in 0..p {
            for i in 0..p {
                let src = ((py + j) * aw + px + i) * ch;
                let dst = (j * p + i) * ch;
                t[dst..dst + ch].copy_from_slice(&self.a.img.data[src..src + ch]);
                gx[dst..dst + ch].copy_from_slice(&self.a.gx.data[src..src + ch]);
                gy[dst..dst + ch].copy_from_slice(&self.a.gy.data[src..src + ch]);
            }
        }
        // Each pixel's data weight (a layer's matte; 1 without one).
        let masked = self.a.mask.is_some();
        if masked {
            scratch.mw.clear();
            scratch.mw.extend((0..n).map(|k| self.a.data_weight((py + k / p) * aw + px + k % p) as f64));
        }
        let mw = &scratch.mw;
        let m = |k: usize| if masked { mw[k] } else { 1.0 };
        if masked && mw.iter().sum::<f64>() < MASKED_MIN * n as f64 {
            // Mostly another layer's pixels: this patch can't see its layer's motion.
            return hint.unwrap_or(bg);
        }
        let (mut h00, mut h01, mut h11) = (0.0f64, 0.0f64, 0.0f64);
        for k in 0..n {
            for c in 0..ch {
                let (x, y, w) = (gx[k * ch + c] as f64, gy[k * ch + c] as f64, self.w[c] as f64 * m(k));
                h00 += w * x * x;
                h01 += w * x * y;
                h11 += w * y * y;
            }
        }
        let tr = h00 + h11;
        // A textureless patch can't see its own motion: a segment anchor's is the
        // better guess than the camera's.
        if tr <= 1e-12 || !tr.is_finite() {
            return hint.unwrap_or(bg);
        }
        // A little damping for conditioning (a patch on one straight edge).
        let lam = 1e-3 * tr;
        let (a00, a11) = (h00 + lam, h11 + lam);
        let det = a00 * a11 - h01 * h01;
        if det <= 1e-18 || !det.is_finite() {
            return hint.unwrap_or(bg);
        }
        let inv = [a11 / det, -h01 / det, a00 / det];
        let mut buf = [0.0f32; MAX_CH];
        // Error and gradient-weighted residual at `u`. Not mean-normalised (unlike the paper):
        // cels have no lighting changes to absorb, and a normalised patch can't see motion along
        // a gentle gradient (a sky), which only changes the patch's mean.
        let mut eval = |u: [f64; 2]| -> (f64, f64, f64) {
            let (mut e, mut b0, mut b1) = (0.0f64, 0.0f64, 0.0f64);
            for j in 0..p {
                for i in 0..p {
                    let (x, y) = ((px + i) as f64 + 0.5 + u[0], (py + j) as f64 + 0.5 + u[1]);
                    sample_all(&self.b.img, x, y, &mut buf);
                    let k = (j * p + i) * ch;
                    let mk = m(j * p + i);
                    for c in 0..ch {
                        let r = (buf[c] - t[k + c]) as f64;
                        let w = self.w[c] as f64 * mk;
                        e += w * r * r;
                        b0 += w * gx[k + c] as f64 * r;
                        b1 += w * gy[k + c] as f64 * r;
                    }
                }
            }
            (e, b0, b1)
        };
        // Two starts: the propagated vector and the background hypothesis. The coarse levels blur a
        // moving cel's motion into the static (often flat) surroundings, and that error doubles
        // with every level, so the propagated vector has to match clearly better to be kept.
        let prop = [u0[0] as f64, u0[1] as f64];
        let bgv = [bg[0] as f64, bg[1] as f64];
        let (mut start, mut start_ev) = if prop == bgv {
            (prop, None)
        } else {
            let ep = eval(prop);
            let eb = eval(bgv);
            if ep.0 < self.lead * eb.0 { (prop, Some(ep)) } else { (bgv, Some(eb)) }
        };
        if let Some(hv) = hint.map(|v| [v[0] as f64, v[1] as f64])
            && hv != start
        {
            let eh = eval(hv);
            let es = *start_ev.get_or_insert_with(|| eval(start));
            if eh.0 < HINT_LEAD * es.0 {
                start = hv;
                start_ev = Some(eh);
            }
        }
        let u_start = [start[0] as f32, start[1] as f32];
        let mut u = start;
        let mut best = (f64::INFINITY, start);
        for iter in 0..iters {
            let (e, b0, b1) = if iter == 0 { start_ev.unwrap_or_else(|| eval(u)) } else { eval(u) };
            if e < best.0 {
                best = (e, u);
            }
            let du = [inv[0] * b0 + inv[1] * b1, inv[1] * b0 + inv[2] * b1];
            if !du[0].is_finite() || !du[1].is_finite() {
                break;
            }
            u = [u[0] - du[0], u[1] - du[1]];
            if du[0] * du[0] + du[1] * du[1] < 1e-6 {
                break;
            }
        }
        let e = eval(u).0;
        if e < best.0 {
            best = (e, u);
        }
        let v = best.1;
        // A patch that ran further than its own size from the start lost its way.
        if (v[0] - start[0]).hypot(v[1] - start[1]) > p as f64 || !v[0].is_finite() || !v[1].is_finite() {
            return u_start;
        }
        [v[0] as f32, v[1] as f32]
    }
}

/// The share of the other starts' error a [`Hint`] must beat to be a patch's start.
pub const HINT_LEAD: f64 = 0.95;

/// A masked patch whose mean data weight is below this takes the background
/// hypothesis (its pixels are mostly another layer's).
pub const MASKED_MIN: f64 = 0.25;

/// A dense motion hint at full resolution (the segment anchors' field,
/// `anchors::anchor_field`): where its confidence is at least `min_conf` it is the coarsest
/// level's start and a third start of every patch (sampled nearest at the patch centre, so a
/// segment's motion never blends with its neighbour's).
#[derive(Clone, Copy, Debug)]
pub struct Hint<'a> {
    pub v: &'a [[f32; 2]],
    pub conf: &'a [f32],
    pub w: usize,
    pub h: usize,
    pub min_conf: f32,
}

impl Hint<'_> {
    /// The hint at a level `lw × lh` point `(x, y)`, in that level's pixels. The level's scale is
    /// the pyramid's power of two (a level is `ceil(w / 2^l)` wide but its coordinates are exactly
    /// `/ 2^l`, [`crate::pyramid`]); the ratio `w / lw` read 1080p's 34-row
    /// level as 31.8, not 32 (the hint 8 rows off at the bottom, its motion 0.8 % too long).
    pub fn at(&self, lw: usize, lh: usize, x: f64, y: f64) -> Option<[f32; 2]> {
        if lw == 0 || lh == 0 || self.w == 0 || self.h == 0 || self.v.len() != self.w * self.h || self.conf.len() != self.v.len() {
            return None;
        }
        let ratio = self.w.max(self.h) as f64 / lw.max(lh) as f64;
        let k = 2f64.powi(ratio.log2().round().clamp(0.0, 30.0) as i32);
        let (kx, ky) = (k, k);
        let (fx, fy) = ((x * kx).floor(), (y * ky).floor());
        if !(fx >= 0.0 && fy >= 0.0) {
            return None;
        }
        let (ix, iy) = ((fx as usize).min(self.w - 1), (fy as usize).min(self.h - 1));
        let i = iy * self.w + ix;
        let v = self.v[i];
        (self.conf[i] >= self.min_conf && v[0].is_finite() && v[1].is_finite()).then(|| [(v[0] as f64 / kx) as f32, (v[1] as f64 / ky) as f32])
    }
}

/// One DIS level: the dense field at this level from `init` (this level's grid). `bg` is the
/// background hypothesis on the same grid (the camera's motion; `None` = no motion).
pub fn dis_level(a: &Level, b: &Level, init: &[[f32; 2]], bg: Option<&[[f32; 2]]>, opts: &DisOpts, weights: &[f32]) -> Vec<[f32; 2]> {
    dis_level_hinted(a, b, init, bg, None, opts, weights)
}

/// [`dis_level`] with a [`Hint`] (the same field as [`dis_level`] without one).
pub fn dis_level_hinted(
    a: &Level,
    b: &Level,
    init: &[[f32; 2]],
    bg: Option<&[[f32; 2]]>,
    hint: Option<&Hint<'_>>,
    opts: &DisOpts,
    weights: &[f32],
) -> Vec<[f32; 2]> {
    let (w, h, ch) = (a.w(), a.h(), a.img.ch);
    let p = opts.patch.max(2);
    if (b.w(), b.h(), b.img.ch) != (w, h, ch) || ch == 0 || ch > MAX_CH || init.len() != w * h || w < p || h < p {
        return init.to_vec();
    }
    let mut wts = [0.0f32; MAX_CH];
    for (c, v) in wts.iter_mut().enumerate().take(ch) {
        *v = weights.get(c).copied().unwrap_or(0.0).max(0.0);
    }
    let wsum: f32 = wts.iter().sum();
    if wsum <= 0.0 {
        return init.to_vec();
    }
    let (xs, ys) = (grid(w, p, opts.stride), grid(h, p, opts.stride));
    let nx = xs.len();
    let patch = Patch { a, b, w: wts, ch, p, lead: opts.cpu_lead() };
    let vecs: Vec<[f32; 2]> = (0..nx * ys.len())
        .into_par_iter()
        .map_init(PatchScratch::default, |scratch, k| {
            let (px, py) = (xs[k % nx], ys[k / nx]);
            let half = p as f64 / 2.0;
            let (cx, cy) = (px as f64 + half, py as f64 + half);
            let u0 = sample(init, w, h, cx, cy);
            let bgv = bg.map_or([0.0; 2], |f| sample(f, w, h, cx, cy));
            let hv = hint.and_then(|t| t.at(w, h, cx, cy));
            patch.solve(px, py, u0, bgv, hv, opts.iters, scratch)
        })
        .collect();
    let (cx, cy) = (cover(&xs, p, w), cover(&ys, p, h));
    (0..w * h)
        .into_par_iter()
        .map(|i| {
            let (x, y) = (i % w, i / w);
            let ((c0, c1), (r0, r1)) = (cx[x], cy[y]);
            let mut buf = [0.0f32; MAX_CH];
            let (mut acc, mut ws) = ([0.0f64; 2], 0.0f64);
            for r in r0..r1 {
                for c in c0..c1 {
                    let u = vecs[r * nx + c];
                    sample_all(&b.img, x as f64 + 0.5 + u[0] as f64, y as f64 + 0.5 + u[1] as f64, &mut buf);
                    let mut d = 0.0f32;
                    for k in 0..ch {
                        d += wts[k] * (buf[k] - a.img.data[i * ch + k]).abs();
                    }
                    let wt = 1.0 / (d / wsum * 255.0).max(1.0) as f64;
                    acc[0] += wt * u[0] as f64;
                    acc[1] += wt * u[1] as f64;
                    ws += wt;
                }
            }
            if ws > 0.0 { [(acc[0] / ws) as f32, (acc[1] / ws) as f32] } else { init[i] }
        })
        .collect()
}

/// `f` on a `cw × ch` grid → the next finer `fw × fh` grid (coordinates and vectors × 2).
pub fn upsample(f: &[[f32; 2]], (cw, ch): (usize, usize), (fw, fh): (usize, usize)) -> Vec<[f32; 2]> {
    (0..fw * fh)
        .into_par_iter()
        .map(|i| {
            let v = sample(f, cw, ch, ((i % fw) as f64 + 0.5) / 2.0, ((i / fw) as f64 + 0.5) / 2.0);
            [v[0] * 2.0, v[1] * 2.0]
        })
        .collect()
}

/// The seed at level `level` (`w × h`): `H(p) − p` in that level's pixels, or zero.
fn seed_field(seed: Option<&Homography>, w: usize, h: usize, level: usize) -> Vec<[f32; 2]> {
    let Some(hm) = seed else { return vec![[0.0; 2]; w * h] };
    let k = (1u64 << level.min(30)) as f64;
    (0..w * h)
        .into_par_iter()
        .map(|i| {
            let p = [((i % w) as f64 + 0.5) * k, ((i / w) as f64 + 0.5) * k];
            let q = hm.apply(p);
            let v = [((q[0] - p[0]) / k) as f32, ((q[1] - p[1]) / k) as f32];
            if v[0].is_finite() && v[1].is_finite() { v } else { [0.0; 2] }
        })
        .collect()
}

/// A per-level step after DIS (the variational refinement): `(level index, A's level, B's
/// level, the field)`.
pub type PerLevel<'a> = &'a (dyn Fn(usize, &Level, &Level, &mut Vec<[f32; 2]>) + Sync);

/// Coarse to fine from A to B: the dense level-0 field (empty for an empty pyramid).
pub fn coarse_to_fine(a: &Pyramid, b: &Pyramid, opts: &DisOpts, weights: &[f32], seed: Option<&Homography>, per_level: PerLevel<'_>) -> Vec<[f32; 2]> {
    coarse_to_fine_hinted(a, b, opts, weights, seed, None, per_level)
}

/// [`coarse_to_fine`] with a [`Hint`] (FLOW §4.1 item 3: DIS seeded by the
/// segment anchors as well as the global homography): the coarsest level starts from the hint
/// where it is confident, and every level's patches try it as a third start.
pub fn coarse_to_fine_hinted(
    a: &Pyramid,
    b: &Pyramid,
    opts: &DisOpts,
    weights: &[f32],
    seed: Option<&Homography>,
    hint: Option<&Hint<'_>>,
    per_level: PerLevel<'_>,
) -> Vec<[f32; 2]> {
    coarse_to_fine_guided(a, b, opts, weights, seed, hint, &[], per_level)
}

/// [`coarse_to_fine_hinted`] with the guides' terms per level (`guides[l]`: level
/// `l`'s, [`crate::guides::Guides::level`]): before each level's DIS the field and the background
/// hypothesis take the guides' displacements around them ([`crate::guides::LevelGuides::start`]).
/// No terms: exactly [`coarse_to_fine_hinted`].
#[allow(clippy::too_many_arguments)]
pub fn coarse_to_fine_guided(
    a: &Pyramid,
    b: &Pyramid,
    opts: &DisOpts,
    weights: &[f32],
    seed: Option<&Homography>,
    hint: Option<&Hint<'_>>,
    guides: &[crate::guides::LevelGuides],
    per_level: PerLevel<'_>,
) -> Vec<[f32; 2]> {
    let n = a.levels.len().min(b.levels.len());
    let Some(top) = n.checked_sub(1) else { return vec![] };
    let size = |l: usize| (a.levels[l].w(), a.levels[l].h());
    if (0..n).any(|l| size(l) != (b.levels[l].w(), b.levels[l].h())) {
        let (w, h) = size(0);
        return vec![[0.0; 2]; w * h];
    }
    let finest = opts.finest.min(top);
    let (tw, th) = size(top);
    let mut f = seed_field(seed, tw, th, top);
    if let Some(t) = hint {
        f.par_iter_mut().enumerate().for_each(|(i, v)| {
            if let Some(hv) = t.at(tw, th, (i % tw) as f64 + 0.5, (i / tw) as f64 + 0.5) {
                *v = hv;
            }
        });
    }
    for l in (finest..=top).rev() {
        if l < top {
            f = upsample(&f, size(l + 1), size(l));
        }
        let mut bg = seed.map(|_| seed_field(seed, size(l).0, size(l).1, l));
        // DIS starts from the guides around them (a zero background without a seed
        // is what `None` means).
        if let Some(g) = guides.get(l).filter(|g| g.any()) {
            let mut b0 = bg.take().unwrap_or_else(|| vec![[0.0; 2]; f.len()]);
            g.start(&mut f, &mut b0);
            bg = Some(b0);
        }
        f = dis_level_hinted(&a.levels[l], &b.levels[l], &f, bg.as_deref(), hint, opts, weights);
        per_level(l, &a.levels[l], &b.levels[l], &mut f);
    }
    for l in (0..finest).rev() {
        f = upsample(&f, size(l + 1), size(l));
    }
    f
}

fn nothing(_: usize, _: &Level, _: &Level, _: &mut Vec<[f32; 2]>) {}

/// Both directions: `fw` from A to B (seeded by `seed`), `bw` from B to A (seeded by its inverse).
/// Confidence ones, nothing occluded (a later step fills them).
pub fn dis_pair(a: &Pyramid, b: &Pyramid, opts: &DisOpts, weights: &[f32], seed: Option<&Homography>) -> FlowField {
    let inv = seed.and_then(Homography::inverse);
    let fw = coarse_to_fine(a, b, opts, weights, seed, &nothing);
    let bw = coarse_to_fine(b, a, opts, weights, inv.as_ref(), &nothing);
    let (w, h) = a.levels.first().map_or((0, 0), |l| (l.w(), l.h()));
    FlowField { w, h, fw, bw, ..FlowField::zero(w, h) }
}

/// Check that two frames have one size.
pub(crate) fn same_size(a: &Image, b: &Image) -> Result<(), FlowError> {
    if (a.width, a.height) != (b.width, b.height) {
        return Err(FlowError::Size { a: (a.width, a.height), b: (b.width, b.height) });
    }
    Ok(())
}

/// DIS flow between two frames: structure image → pyramid → global motion seed → [`dis_pair`].
/// Non-finite pixels count as 0.
pub fn estimate_dis(a: &Image, b: &Image, opts: &DisOpts) -> Result<FlowField, FlowError> {
    same_size(a, b)?;
    let so = StructureOpts::default();
    let (sa, sb) = (structure(a, &so), structure(b, &so));
    let (pa, pb) = (Pyramid::build(&sa, opts.min_side, MAX_LEVELS), Pyramid::build(&sb, opts.min_side, MAX_LEVELS));
    let seed = global_motion(&sa, &sb);
    let f = dis_pair(&pa, &pb, opts, &so.weights(), seed.as_ref());
    Ok(if f.w == 0 { FlowField::zero(a.width as usize, a.height as usize) } else { f })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests_support::{epe_const, grey, texture};

    fn shifted(w: u32, h: u32, d: [f64; 2]) -> (Image, Image) {
        (grey(w, h, texture), grey(w, h, |x, y| texture(x - d[0], y - d[1])))
    }

    fn pyramids(a: &Image, b: &Image, opts: &DisOpts) -> (Pyramid, Pyramid) {
        let so = StructureOpts::default();
        (Pyramid::build(&structure(a, &so), opts.min_side, MAX_LEVELS), Pyramid::build(&structure(b, &so), opts.min_side, MAX_LEVELS))
    }

    /// The CPU's default background lead matches the f64 literal 0.925.
    #[test]
    fn default_cpu_lead_is_the_old_literal() {
        let d = DisOpts::default();
        assert_eq!(d.cpu_lead().to_bits(), 0.925f64.to_bits());
        assert_ne!(f64::from(d.lead()).to_bits(), 0.925f64.to_bits(), "the f32 widened is not it");
        let up = DisOpts { bg_lead: 990, ..d };
        assert_eq!(up.cpu_lead(), f64::from(up.lead()), "off the default: the GPU's factor");
    }

    #[test]
    fn grid_covers_every_pixel() {
        assert_eq!(grid(20, 8, 4), [0, 4, 8, 12]);
        assert_eq!(grid(21, 8, 4), [0, 4, 8, 12, 13]);
        assert!(grid(7, 8, 4).is_empty());
        let c = cover(&grid(21, 8, 4), 8, 21);
        assert_eq!((c[0], c[5], c[20]), ((0, 1), (0, 2), (4, 5)));
        assert!(c.iter().all(|(a, b)| a < b));
    }

    #[test]
    fn subpixel_translation() {
        let d = [3.25, -1.5];
        let (a, b) = shifted(256, 192, d);
        let opts = DisOpts::default();
        let (pa, pb) = pyramids(&a, &b, &opts);
        let f = dis_pair(&pa, &pb, &opts, &[1.0], None);
        let e = epe_const(&f.fw, f.w, f.h, [3.25, -1.5], 16);
        assert!(e < 0.1, "EPE {e}");
    }

    #[test]
    fn large_motion_with_levels() {
        let d = [40.0, 12.0];
        let (a, b) = shifted(1024, 576, d);
        let opts = DisOpts::default();
        let (pa, pb) = pyramids(&a, &b, &opts);
        assert_eq!(pa.levels.len(), 5);
        let f = dis_pair(&pa, &pb, &opts, &[1.0], None);
        let e = epe_const(&f.fw, f.w, f.h, [40.0, 12.0], 48);
        assert!(e < 0.5, "EPE {e}");
    }

    #[test]
    fn threads_do_not_change_bits() {
        let (a, b) = shifted(200, 120, [5.5, 2.25]);
        let run = |threads: usize| {
            let Ok(pool) = rayon::ThreadPoolBuilder::new().num_threads(threads).build() else { panic!("pool") };
            pool.install(|| estimate_dis(&a, &b, &DisOpts::default()))
        };
        let (one, eight) = (run(1).unwrap(), run(8).unwrap());
        let bits = |f: &FlowField| f.fw.iter().chain(&f.bw).flat_map(|v| v.map(f32::to_bits)).collect::<Vec<u32>>();
        assert_eq!(bits(&one), bits(&eight));
    }

    #[test]
    fn a_frame_smaller_than_a_patch_has_zero_flow() {
        let (a, b) = shifted(6, 5, [1.0, 0.0]);
        let f = estimate_dis(&a, &b, &DisOpts::default()).unwrap();
        assert_eq!((f.w, f.h), (6, 5));
        assert!(f.fw.iter().chain(&f.bw).all(|v| *v == [0.0, 0.0]));
        assert!(estimate_dis(&a, &Image::new(5, 5), &DisOpts::default()).is_err());
        let e = estimate_dis(&Image::new(0, 0), &Image::new(0, 0), &DisOpts::default()).unwrap();
        assert!(e.fw.is_empty());
    }

    /// A 150 px camera pan: beyond the coarsest level's reach unseeded, recovered with the
    /// global homography seed.
    #[test]
    fn the_seed_carries_a_large_pan() {
        let d = [150.0, 6.0];
        let (a, b) = shifted(512, 288, d);
        let opts = DisOpts::default();
        let (pa, pb) = pyramids(&a, &b, &opts);
        let so = StructureOpts::default();
        let seed = global_motion(&structure(&a, &so), &structure(&b, &so));
        assert!(seed.is_some());
        let seeded = dis_pair(&pa, &pb, &opts, &[1.0], seed.as_ref());
        let plain = dis_pair(&pa, &pb, &opts, &[1.0], None);
        // Pixels whose target stays in the frame.
        let interior = |f: &FlowField| {
            let (mut s, mut n) = (0.0f64, 0usize);
            for y in 16..f.h - 16 {
                for x in 16..f.w - 170 {
                    let v = f.fw[y * f.w + x];
                    s += ((v[0] - 150.0) as f64).hypot((v[1] - 6.0) as f64);
                    n += 1;
                }
            }
            s / n as f64
        };
        let (es, ep) = (interior(&seeded), interior(&plain));
        assert!(es < 0.5 && es < ep, "seeded {es}, unseeded {ep}");
    }

    /// A hint is read nearest at full resolution, scaled to the level, and only
    /// where confident; an empty or mis-sized hint is none.
    #[test]
    fn hints_are_scaled_and_gated() {
        let v = vec![[8.0f32, -4.0]; 16];
        let mut conf = vec![1.0f32; 16];
        conf[0] = 0.2;
        let t = Hint { v: &v, conf: &conf, w: 4, h: 4, min_conf: 0.5 };
        assert_eq!(t.at(2, 2, 1.5, 1.5), Some([4.0, -2.0]));
        assert_eq!(t.at(2, 2, 0.25, 0.25), None);
        assert_eq!(t.at(0, 2, 0.5, 0.5), None);
        assert_eq!(Hint { v: &[], conf: &[], w: 0, h: 0, min_conf: 0.5 }.at(4, 4, 1.0, 1.0), None);
        assert_eq!(Hint { v: &v[..3], conf: &conf, w: 4, h: 4, min_conf: 0.5 }.at(4, 4, 1.0, 1.0), None);
        // A level of a 1080-row frame is 34 rows (ceil(1080 / 32)) at scale
        // 32, not 1080 / 34: the last row reads full-res row 1072, the motion is divided by 32.
        let (w, h) = (1920usize, 1080usize);
        let v = vec![[0.0f32, 64.0]; w * h];
        let conf: Vec<f32> = (0..w * h).map(|i| if i / w >= 1068 { 0.0 } else { 1.0 }).collect();
        let t = Hint { v: &v, conf: &conf, w, h, min_conf: 0.5 };
        assert_eq!(t.at(60, 34, 30.5, 10.5), Some([0.0, 2.0]));
        assert_eq!(t.at(60, 34, 30.5, 33.5), None);
        // No hint: the hinted level is the plain level.
        let (a, b) = shifted(96, 64, [2.5, -1.0]);
        let opts = DisOpts::default();
        let (pa, pb) = pyramids(&a, &b, &opts);
        let init = vec![[0.0f32; 2]; 96 * 64];
        let (l0a, l0b) = (&pa.levels[0], &pb.levels[0]);
        assert_eq!(dis_level(l0a, l0b, &init, None, &opts, &[1.0]), dis_level_hinted(l0a, l0b, &init, None, None, &opts, &[1.0]));
    }

    #[test]
    fn backward_is_minus_forward_on_a_translation() {
        let (a, b) = shifted(256, 192, [6.5, -3.0]);
        let f = estimate_dis(&a, &b, &DisOpts::default()).unwrap();
        let e = epe_const(&f.bw, f.w, f.h, [-6.5, 3.0], 24);
        assert!(e < 0.15, "bw EPE {e}");
        assert!(epe_const(&f.fw, f.w, f.h, [6.5, -3.0], 24) < 0.15);
    }
}

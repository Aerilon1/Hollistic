//! The full estimate (the Good tier's CPU reference): structure → pyramid → global seed → DIS in
//! both directions with the variational refinement on every level → consistency → occlusion.
//!
//! [`FlowOpts::hash`] is the cache-key contract: a stable FNV-1a hash of every setting in
//! declaration order (never `DefaultHasher`, whose output may change between builds), so cached
//! fields survive rebuilds and any setting change gets a new key.

use effectcraft_raster::Image;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::FlowError;
use crate::consistency::{OccOpts, consistency, consistency_with};
use crate::dis::{DisOpts, Hint, coarse_to_fine_guided, same_size};
use crate::field::{FLOW_VERSION, FlowField};
use crate::global::global_motion;
use crate::matching::MatchOpts;
use crate::pyramid::{MAX_LEVELS, Pyramid};
use crate::refine::{RefineOpts, refine_guided};
use crate::smooth::{SmoothOpts, frame_weight, weight_pyramid};
use crate::structure::{StructureOpts, structure};

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FlowOpts {
    pub structure: StructureOpts,
    pub dis: DisOpts,
    pub refine: RefineOpts,
    /// [`FLOW_VERSION`] (part of the hash).
    pub version: u32,
    /// Segment matching: its anchors seed DIS (in the key only when on).
    #[serde(default)]
    pub matching: MatchOpts,
    /// edge-aware smoothness (Tracking Prep ▸ Lines; in the key only when on).
    #[serde(default)]
    pub smooth: SmoothOpts,
    /// The occlusion term (Tracking Prep ▸ Lines; in the key only when on).
    #[serde(default)]
    pub occ: OccOpts,
    /// The camera's global motion (KLT + RANSAC, [`global_motion`]) seeds DIS and is
    /// every patch's background hypothesis; off (Quality ▸ Draft), DIS starts from no motion at
    /// the coarsest level and the costliest CPU stage is skipped. In the key only when off.
    #[serde(default = "yes")]
    pub global_seed: bool,
}

fn yes() -> bool {
    true
}

impl Default for FlowOpts {
    fn default() -> Self {
        FlowOpts::good()
    }
}

impl FlowOpts {
    /// The Good tier's defaults. with the strict round trip ([`OccOpts::on`]) when
    /// [`crate::Tuning::DEFAULT`] says so (it does).
    pub fn good() -> FlowOpts {
        FlowOpts {
            structure: StructureOpts::default(),
            dis: DisOpts::default(),
            refine: RefineOpts::default(),
            version: FLOW_VERSION,
            matching: MatchOpts::default(),
            smooth: SmoothOpts::default(),
            occ: if crate::Tuning::DEFAULT.strict_occ { OccOpts::on() } else { OccOpts::default() },
            global_seed: true,
        }
    }

    /// The Good tier with segment matching on (its anchors seed DIS).
    pub fn anchored() -> FlowOpts {
        FlowOpts { matching: MatchOpts::on(), ..FlowOpts::good() }
    }

    /// The Good tier with Tracking Prep `prep` (the structure image's channels).
    /// Lines also turns on the edge-aware smoothness ([`SmoothOpts::on`]).
    /// And the occlusion term ([`OccOpts::on`]). an anchored prep
    /// ([`crate::Prep::anchored`]) turns segment matching on ([`MatchOpts::on`], [`FlowOpts::anchored`]).
    pub fn prepped(prep: crate::structure::Prep) -> FlowOpts {
        FlowOpts::prepped_occ(prep, crate::Tuning::DEFAULT.strict_occ)
    }

    /// [`FlowOpts::prepped`] with the strict round trip for every prep
    /// (`strict_occ`), or only for Lines (`crate::Tuning::strict_occ`'s sweep).
    pub fn prepped_occ(prep: crate::structure::Prep, strict_occ: bool) -> FlowOpts {
        let lines = prep.base() == crate::structure::Prep::Lines;
        let smooth = if lines { SmoothOpts::on() } else { SmoothOpts::default() };
        let occ = if lines || strict_occ { OccOpts::on() } else { OccOpts::default() };
        let matching = if prep.anchored() { MatchOpts::on() } else { MatchOpts::default() };
        // And the prep's Motion Sensitivity.
        let mut opts = FlowOpts { structure: StructureOpts::prepped(prep), smooth, occ, matching, ..FlowOpts::good() }.sensitive(prep.sensitivity());
        if lines {
            opts.refine.alpha = 20.0;
        }
        opts
    }

    /// **Motion Sensitivity** `s` (`-50..=50`; 0: these options unchanged, bit for
    /// bit): how readily the flow follows motion of its own against its surroundings. Up, the
    /// refinement's smoothness weight falls (α × 4^−s/50: ¼ at +50, × 4 at −50) and a patch keeps
    /// its own propagated motion against the camera's more readily (DIS's background lead 0.95 +
    /// 0.04 s/50); down, the field follows the camera and its neighbours.
    pub fn sensitive(mut self, s: i8) -> FlowOpts {
        let s = s.clamp(-crate::structure::SENSITIVITY_RANGE, crate::structure::SENSITIVITY_RANGE);
        if s == 0 {
            return self;
        }
        let t = f32::from(s) / f32::from(crate::structure::SENSITIVITY_RANGE);
        self.refine.alpha *= 4f32.powf(-t);
        self.dis.bg_lead = (f32::from(crate::dis::BG_LEAD) + 40.0 * t).round() as u16;
        self
    }

    /// Quality ▸ Draft's DIS (where the app has a GPU; the CPU's Draft stays block
    /// matching, [`estimate_draft`]): the Good pipeline coarser — no global-motion seed (the
    /// costliest CPU stage), patches every 6 px, 8 Gauss–Newton steps, nothing finer than half
    /// resolution (the field is upsampled to the full), two fixed-point passes of three sweeps in
    /// the refinement. Tracking Prep `prep` without its Segment Anchors (the drawings' cels are a
    /// Good / Best cost) and its sensitivity.
    pub fn draft(prep: crate::structure::Prep) -> FlowOpts {
        let mut o = FlowOpts::prepped(prep.with_anchors(false));
        o.global_seed = false;
        o.dis.stride = 6;
        o.dis.iters = 8;
        o.dis.finest = 1;
        o.refine.outer = 2;
        o.refine.inner = 3;
        o
    }

    /// Every setting as `(name, bits)`, in declaration order.
    pub fn fields(&self) -> Vec<(String, u64)> {
        let mut v: Vec<(String, u64)> = vec![];
        v.extend(self.structure.fields().iter().map(|(n, b)| (format!("structure.{n}"), *b)));
        v.extend(self.dis.fields().iter().map(|(n, b)| (format!("dis.{n}"), *b)));
        v.extend(self.refine.fields().iter().map(|(n, b)| (format!("refine.{n}"), *b)));
        v.push(("version".into(), self.version as u64));
        v.extend(self.matching.fields().into_iter().map(|(n, b)| (format!("matching.{n}"), b)));
        v.extend(self.smooth.fields().into_iter().map(|(n, b)| (format!("smooth.{n}"), b)));
        v.extend(self.occ.fields().into_iter().map(|(n, b)| (format!("occ.{n}"), b)));
        if !self.global_seed {
            v.push(("globalSeed".into(), 0));
        }
        v
    }

    /// FNV-1a 64 of [`fields`](Self::fields): name bytes, a 0 byte, the value's 8 little-endian
    /// bytes, per field.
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

/// Anchors seed DIS where their confidence is at least this.
pub const ANCHOR_MIN_CONF: f32 = 0.5;

/// No motion and the given confidence everywhere.
fn still(w: usize, h: usize, conf: f32) -> FlowField {
    let mut f = FlowField::zero(w, h);
    f.conf.fill(conf);
    f.conf_bw.fill(conf);
    f
}

fn transparent(img: &Image) -> bool {
    img.data.iter().all(|p| p[3].is_nan() || p[3] <= 0.0)
}

/// The finished flow between two frames of one size. Degenerate inputs have defined results:
/// identical frames → zero flow, confidence 1, nothing occluded; frames smaller than a patch or
/// fully transparent → zero flow, confidence 0; different sizes → [`FlowError::Size`].
pub fn estimate(a: &Image, b: &Image, opts: &FlowOpts) -> Result<FlowField, FlowError> {
    estimate_seeded(a, b, opts, None)
}

/// The CPU half of a Good estimate that needs neither pyramid: the two structure
/// images and the global-motion seed ([`global_motion`], the costly part: KLT + RANSAC). Made by
/// [`seed`] ahead of [`estimate_seeded`] (on another thread while the previous pair computes), so
/// an in-order run overlaps it with the GPU's work; the field is the same either way.
#[derive(Clone, Debug)]
pub struct Seed {
    pub sa: effectcraft_track::Plane,
    pub sb: effectcraft_track::Plane,
    pub motion: Option<effectcraft_track::solve::Homography>,
    /// The structure options the planes were made with (a seed of other options is not used).
    pub structure: StructureOpts,
    /// The frames' size.
    pub size: (u32, u32),
}

impl Seed {
    /// Made from frames of `size` with `opts` (else [`estimate_seeded`] makes its own).
    /// A seed with a global motion never serves options without one.
    pub fn fits(&self, size: (u32, u32), opts: &FlowOpts) -> bool {
        self.size == size && self.structure == opts.structure && (opts.global_seed || self.motion.is_none())
    }
}

/// Illum — the pair's structure planes with pairwise luma normalization before any
/// blended local-contrast normalisation so both components align consistently across lighting changes.
pub fn structure_pair(a: &Image, b: &Image, opts: &StructureOpts) -> (effectcraft_track::Plane, effectcraft_track::Plane) {
    if opts.contrast > 0.0 && opts.contrast.is_finite() && opts.contrast_mix > 0.0 && opts.contrast_mix < 1.0 {
        let plain_opts = StructureOpts { contrast: 0.0, contrast_mix: 0.0, ..*opts };
        let (mut sa, mut sb) = rayon::join(|| structure(a, &plain_opts), || structure(b, &plain_opts));
        crate::illum::normalize_pair_masked(&mut sa, &mut sb, Some((a, b)));
        rayon::join(|| crate::structure::apply_contrast_ch0(&mut sa, a, opts), || crate::structure::apply_contrast_ch0(&mut sb, b, opts));
        (sa, sb)
    } else {
        let (mut sa, mut sb) = rayon::join(|| structure(a, opts), || structure(b, opts));
        if opts.contrast <= 0.0 {
            crate::illum::normalize_pair_masked(&mut sa, &mut sb, Some((a, b)));
        }
        (sa, sb)
    }
}

/// [`Seed`] of frames `a`, `b` (exactly what [`estimate`] computes before its
/// pyramids).
pub fn seed(a: &Image, b: &Image, opts: &FlowOpts) -> Seed {
    let (sa, sb) = structure_pair(a, b, &opts.structure);
    let motion = if opts.global_seed { global_motion(&sa, &sb) } else { None };
    Seed { sa, sb, motion, structure: opts.structure, size: (a.width, a.height) }
}

/// [`estimate`] with the structure images and seed made ahead (`None`, or a seed
/// that doesn't fit: made here). The same field as [`estimate`] for a seed of the same frames.
pub fn estimate_seeded(a: &Image, b: &Image, opts: &FlowOpts, pre: Option<Seed>) -> Result<FlowField, FlowError> {
    estimate_anchored(a, b, opts, pre, None)
}

/// [`estimate_seeded`] with the segment anchors' field made ahead
/// (`anchors::segment_anchors` under the seed's global motion: a host with cached segments, or a
/// caller that also wants the matches). `None` with matching on: made here; ignored with matching
/// off or of another size.
pub fn estimate_anchored(a: &Image, b: &Image, opts: &FlowOpts, pre: Option<Seed>, anchors: Option<&FlowField>) -> Result<FlowField, FlowError> {
    estimate_guided(a, b, opts, pre, anchors, &crate::guides::Guides::default())
}

/// [`estimate_anchored`] honouring `guides` (`crate::guides`: the term in the
/// refinement of every level and DIS's start around each guide, both directions; the backward
/// field gets them reversed). No guides: exactly [`estimate_anchored`]. Identical frames still
/// give no motion (nothing moved), whatever the guides say.
pub fn estimate_guided(
    a: &Image,
    b: &Image,
    opts: &FlowOpts,
    pre: Option<Seed>,
    anchors: Option<&FlowField>,
    guides: &crate::guides::Guides,
) -> Result<FlowField, FlowError> {
    same_size(a, b)?;
    let (w, h) = (a.width as usize, a.height as usize);
    if w == 0 || h == 0 {
        return Ok(FlowField::zero(w, h));
    }
    if transparent(a) || transparent(b) || w < opts.dis.patch.max(2) || h < opts.dis.patch.max(2) {
        return Ok(still(w, h, 0.0));
    }
    if a.data == b.data {
        return Ok(still(w, h, 1.0));
    }
    let Seed { sa, sb, motion: seed, .. } = match pre.filter(|p| p.fits((a.width, a.height), opts)) {
        Some(p) => p,
        None => self::seed(a, b, opts),
    };
    let weights = opts.structure.weights();
    let (pa, pb) = (Pyramid::build(&sa, opts.dis.min_side, MAX_LEVELS), Pyramid::build(&sb, opts.dis.min_side, MAX_LEVELS));
    let inv = seed.and_then(|s| s.inverse());
    let ro = opts.refine;
    let wts = weights.clone();
    // The edge-aware weights per level: the forward field on A's, the backward on B's.
    let (wa, wb) = if opts.smooth.edge_aware {
        let so = opts.smooth;
        let (fa, fb) = rayon::join(|| frame_weight(a, &so), || frame_weight(b, &so));
        (weight_pyramid(fa, &pa.sizes()), weight_pyramid(fb, &pb.sizes()))
    } else {
        (vec![], vec![])
    };
    // The guides' terms per level, forward on A's grid, reversed on B's.
    let (gf, gb) = if guides.is_empty() {
        (vec![], vec![])
    } else {
        let rev = guides.reversed();
        let per = |g: &crate::guides::Guides| pa.sizes().iter().enumerate().map(|(l, (lw, lh))| g.level(*lw, *lh, l)).collect::<Vec<_>>();
        (per(guides), per(&rev))
    };
    let step_fw =
        |l: usize, la: &crate::pyramid::Level, lb: &crate::pyramid::Level, f: &mut Vec<[f32; 2]>| refine_guided(la, lb, f, &ro, &wts, wa.get(l), gf.get(l));
    let step_bw =
        |l: usize, la: &crate::pyramid::Level, lb: &crate::pyramid::Level, f: &mut Vec<[f32; 2]>| refine_guided(la, lb, f, &ro, &wts, wb.get(l), gb.get(l));
    // The segment anchors' field as DIS's hint, both ways.
    let made = match anchors.filter(|f| (f.w, f.h) == (w, h)) {
        Some(_) => None,
        None => opts.matching.enabled.then(|| crate::anchors::segment_anchors(a, b, seed.as_ref(), &opts.matching).field),
    };
    let anchored = if opts.matching.enabled { made.as_ref().or(anchors.filter(|f| (f.w, f.h) == (w, h))) } else { None };
    let hint = |fw: bool| {
        anchored.map(|f| Hint { v: if fw { &f.fw } else { &f.bw }, conf: if fw { &f.conf } else { &f.conf_bw }, w: f.w, h: f.h, min_conf: ANCHOR_MIN_CONF })
    };
    let (hf, hb) = (hint(true), hint(false));
    let fw = coarse_to_fine_guided(&pa, &pb, &opts.dis, &weights, seed.as_ref(), hf.as_ref(), &gf, &step_fw);
    let bw = coarse_to_fine_guided(&pb, &pa, &opts.dis, &weights, inv.as_ref(), hb.as_ref(), &gb, &step_bw);
    if fw.len() != w * h || bw.len() != w * h {
        return Ok(still(w, h, 0.0));
    }
    let mut f = FlowField { fw, bw, ..FlowField::zero(w, h) };
    consistency_with(&sa, &sb, &weights, &mut f, &opts.occ); // The occlusion term
    // Filter isolated noise spikes with an edge-preserving 3×3 bilateral pass while keeping sharp
    // luma and motion discontinuities intact.
    bilateral_smooth_dir(&sa, &mut f.fw);
    bilateral_smooth_dir(&sb, &mut f.bw);
    Ok(f)
}

/// Edge-preserving 3×3 bilateral post-filter weighted by channel-0 luma similarity and flow
/// agreement so sub-pixel grain noise smooths out without bleeding across cel edges or seams.
fn bilateral_smooth_dir(plane: &effectcraft_track::Plane, field: &mut [[f32; 2]]) {
    let (w, h, ch) = (plane.w, plane.h, plane.ch.max(1));
    if w < 3 || h < 3 || field.len() != w * h || plane.data.len() < w * h * ch {
        return;
    }
    const LUMA_S2: f32 = 0.04 * 0.04;
    const FLOW_S2: f32 = 0.35 * 0.35;
    let src = field.to_owned();
    field.par_chunks_exact_mut(w).enumerate().for_each(|(y, out_row)| {
        let y0 = y.saturating_sub(1);
        let y1 = (y + 1).min(h - 1);
        for (x, out) in out_row.iter_mut().enumerate() {
            let idx = y * w + x;
            let v0 = src[idx];
            if !v0[0].is_finite() || !v0[1].is_finite() {
                continue;
            }
            let l0 = plane.data[idx * ch];
            let l0 = if l0.is_finite() { l0 } else { 0.0 };
            let x0 = x.saturating_sub(1);
            let x1 = (x + 1).min(w - 1);
            let mut sx = 0.0f32;
            let mut sy = 0.0f32;
            let mut sw = 0.0f32;
            for ny in y0..=y1 {
                for nx in x0..=x1 {
                    let ni = ny * w + nx;
                    let vn = src[ni];
                    if !vn[0].is_finite() || !vn[1].is_finite() {
                        continue;
                    }
                    let ln = plane.data[ni * ch];
                    let dl = if ln.is_finite() { ln - l0 } else { 0.0 };
                    let dvx = vn[0] - v0[0];
                    let dvy = vn[1] - v0[1];
                    let dv2 = dvx * dvx + dvy * dvy;
                    let wgt = (-(dl * dl) / LUMA_S2 - dv2 / FLOW_S2).exp();
                    let spatial = if nx == x && ny == y { 2.0 } else { 1.0 };
                    let wt = wgt * spatial;
                    sx += wt * vn[0];
                    sy += wt * vn[1];
                    sw += wt;
                }
            }
            if sw > 0.0 {
                *out = [sx / sw, sy / sw];
            }
        }
    });
}

/// The Draft tier: Pixel Motion's block matching (`raster::flow::block_flow(8,
/// 4)`, both directions) sampled at every pixel, then the same consistency stage as
/// [`estimate`] (confidence and occlusion on the default structure image). Degenerate inputs as
/// [`estimate`].
pub fn estimate_draft(a: &Image, b: &Image) -> Result<FlowField, FlowError> {
    same_size(a, b)?;
    let (w, h) = (a.width as usize, a.height as usize);
    if w == 0 || h == 0 {
        return Ok(FlowField::zero(w, h));
    }
    if transparent(a) || transparent(b) || w < 2 || h < 2 {
        return Ok(still(w, h, 0.0));
    }
    if a.data == b.data {
        return Ok(still(w, h, 1.0));
    }
    let dense = |f: &effectcraft_raster::flow::Flow| -> Vec<[f32; 2]> { (0..w * h).map(|i| f.at((i % w) as f64 + 0.5, (i / w) as f64 + 0.5)).collect() };
    let fw = dense(&effectcraft_raster::flow::block_flow(a, b, 8, 4));
    let bw = dense(&effectcraft_raster::flow::block_flow(b, a, 8, 4));
    let so = StructureOpts::default();
    let (sa, sb) = (structure(a, &so), structure(b, &so));
    let mut f = FlowField { fw, bw, ..FlowField::zero(w, h) };
    consistency(&sa, &sb, &so.weights(), &mut f);
    Ok(f)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests_support::{epe_const, grey, texture};

    /// `FlowOpts::good()`'s key (bumped in FLOW_VERSION 6 for hybrid local-contrast default structure, alpha 48, and bg_lead 925).
    const PINNED: u64 = 13_759_611_555_732_900_774;

    #[test]
    fn every_setting_moves_the_hash() {
        // Start from plain structure and plain occlusion so optional fields sit in `cel`.
        let base = FlowOpts { structure: StructureOpts::plain(), occ: OccOpts::default(), ..FlowOpts::good() };
        let h0 = base.hash();
        let mut variants = vec![];
        let mut o = base;
        o.structure.luma = 0.5;
        variants.push(o);
        let mut o = base;
        o.structure.gradient = 0.25;
        variants.push(o);
        // Optional structure channels and local-contrast window in the key only when on.
        let mut cel = vec![];
        for (l, sg) in [(0.3, 0.0), (0.0, 0.5), (0.3, 0.5)] {
            let mut o = base;
            o.structure.lines = l;
            o.structure.segments = sg;
            cel.push(o);
        }
        for (c, m) in [(crate::structure::CONTRAST_SIGMA, crate::structure::DEFAULT_CONTRAST_MIX), (crate::structure::CONTRAST_SIGMA, 1.0)] {
            let mut o = base;
            o.structure.contrast = c;
            o.structure.contrast_mix = m;
            cel.push(o);
        }
        for k in 0..5 {
            let mut o = base;
            match k {
                0 => o.dis.patch += 1,
                1 => o.dis.stride += 1,
                2 => o.dis.iters += 1,
                3 => o.dis.min_side += 1,
                _ => o.dis.finest += 1,
            }
            variants.push(o);
        }
        for k in 0..6 {
            let mut o = base;
            match k {
                0 => o.refine.alpha += 1.0,
                1 => o.refine.gamma += 1.0,
                2 => o.refine.delta += 1.0,
                3 => o.refine.outer += 1,
                4 => o.refine.inner += 1,
                _ => o.refine.omega += 0.1,
            }
            variants.push(o);
        }
        let mut o = base;
        o.version += 1;
        variants.push(o);
        assert_eq!(variants.len(), base.fields().len(), "one variant per field");
        variants.extend(cel);
        let mut hashes: Vec<u64> = variants.iter().map(FlowOpts::hash).collect();
        assert!(hashes.iter().all(|h| *h != h0));
        hashes.sort_unstable();
        hashes.dedup();
        assert_eq!(hashes.len(), variants.len());
    }

    /// Matching on moves the hash, and so does flipping each of its settings; off,
    /// its settings are not in the key (`hash_is_pinned` holds the earlier key).
    #[test]
    fn every_matching_setting_moves_the_hash() {
        let on = FlowOpts::anchored();
        assert_ne!(on.hash(), FlowOpts::good().hash());
        let mut variants = vec![];
        let mut o = on;
        o.matching.gate += 0.5;
        variants.push(o);
        for k in 0..4 {
            let mut o = on;
            o.matching.weights[k] += 0.5;
            variants.push(o);
        }
        for k in 0..2 {
            let mut o = on;
            o.matching.radius[k] += 0.05;
            variants.push(o);
        }
        let mut hashes: Vec<u64> = variants.iter().map(FlowOpts::hash).collect();
        hashes.push(on.hash());
        hashes.sort_unstable();
        hashes.dedup();
        assert_eq!(hashes.len(), variants.len() + 1);
        let mut off = FlowOpts::good();
        off.matching.gate = 9.0;
        assert_eq!(off.hash(), FlowOpts::good().hash());
    }

    /// The occlusion term on moves the hash, and so does each of its settings; off,
    /// its settings are not in the key (`hash_is_pinned` holds); Tracking Prep ▸ Lines turns it on.
    #[test]
    fn every_occlusion_setting_moves_the_hash() {
        let on = FlowOpts { occ: OccOpts { boundary: true, photometric: true, ..OccOpts::default() }, ..FlowOpts::good() };
        assert_ne!(on.hash(), FlowOpts::good().hash());
        let mut variants = vec![];
        for k in 0..5 {
            let mut o = on;
            match k {
                0 => o.occ.boundary = false,
                1 => o.occ.photometric = false,
                2 => o.occ.boundary_scale += 0.25,
                3 => o.occ.round_trip_scale += 1.0,
                _ => o.occ.rho += 0.01,
            }
            variants.push(o);
        }
        let mut hashes: Vec<u64> = variants.iter().map(FlowOpts::hash).collect();
        hashes.push(on.hash());
        hashes.sort_unstable();
        hashes.dedup();
        assert_eq!(hashes.len(), variants.len() + 1);
        let plain = FlowOpts { occ: OccOpts::default(), ..FlowOpts::good() };
        let mut off = plain;
        off.occ.rho = 9.0;
        off.occ.boundary_scale = 0.1;
        assert_eq!(off.hash(), plain.hash());
        let lines = FlowOpts::prepped(crate::structure::Prep::Lines);
        assert!(lines.occ.enabled());
        assert_ne!(lines.hash(), FlowOpts { occ: OccOpts::default(), ..lines }.hash());
        // The strict round trip for every prep by default; off only for None.
        assert_eq!(FlowOpts::prepped(crate::structure::Prep::None).occ, OccOpts::on());
        assert!(!FlowOpts::prepped_occ(crate::structure::Prep::None, false).occ.enabled());
        assert_eq!(FlowOpts::prepped_occ(crate::structure::Prep::Lines, false), lines);
    }

    /// An anchored prep is its base prep with segment matching on: the same
    /// structure image, `FlowOpts::anchored` for None, another hash; the base preps' options (and
    /// so their keys) are unchanged; `with_anchors` / `base` round-trip.
    #[test]
    fn anchored_preps_add_matching_only() {
        use crate::structure::Prep;
        for p in [Prep::None, Prep::Edge, Prep::Lines] {
            let a = p.with_anchors(true);
            assert!(a.anchored() && !p.anchored(), "{p:?}");
            assert_eq!((a.base(), p.base(), a.with_anchors(false), p.with_anchors(false)), (p, p, p, p));
            let (on, off) = (FlowOpts::prepped(a), FlowOpts::prepped(p));
            assert!(on.matching.enabled && !off.matching.enabled);
            assert_eq!(FlowOpts { matching: off.matching, ..on }, off, "{p:?}: only matching differs");
            assert_ne!(on.hash(), off.hash());
        }
        assert_eq!(FlowOpts::prepped(Prep::NoneAnchored), FlowOpts::anchored());
        assert_eq!(FlowOpts::prepped(Prep::None).hash(), FlowOpts::good().hash());
    }

    /// An accidental change of the hash function (or of a default) shows up here, not as
    /// silently orphaned cache entries. the tuned defaults (FLOW_VERSION 2, the
    /// strict round trip) moved it on purpose; version 1's plain-rule key was
    /// 7_355_349_230_697_792_339.
    #[test]
    fn hash_is_pinned() {
        assert_eq!(FlowOpts::good().hash(), PINNED, "{:?}", FlowOpts::good().fields());
    }

    /// The default structure image (luma only) gives the flow it gave before the
    /// line and segment channels existed: the field's bits are pinned (written in earlier versions
    /// changed `structure`; with the plain occlusion rule it was written with).
    #[test]
    fn the_default_structure_flow_is_pinned() {
        let a = grey(96, 64, texture);
        let b = grey(96, 64, |x, y| texture(x - 2.25, y + 1.5));
        let f = estimate(&a, &b, &FlowOpts { occ: OccOpts::default(), ..FlowOpts::good() }).unwrap();
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mut eat = |v: u32| {
            for byte in v.to_le_bytes() {
                h ^= byte as u64;
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
        };
        for v in f.fw.iter().chain(&f.bw) {
            eat(v[0].to_bits());
            eat(v[1].to_bits());
        }
        for c in f.conf.iter().chain(&f.conf_bw) {
            eat(c.to_bits());
        }
        for o in f.occ_fw.iter().chain(&f.occ_bw) {
            eat(u32::from(*o));
        }
        assert_eq!(h, 11_257_665_581_654_710_163, "field hash");
    }

    #[test]
    fn illumination_shift_and_spatial_ramp_do_not_corrupt_flow() {
        let a = grey(256, 192, texture);
        // Global shadow lift + compression-like dark wash across a translated cel/scene.
        let b_lift = grey(256, 192, |x, y| (texture(x - 4.5, y + 2.0) * 0.88 + 0.10).clamp(0.0, 1.0));
        let f_lift = estimate(&a, &b_lift, &FlowOpts::good()).unwrap();
        let epe_lift = epe_const(&f_lift.fw, f_lift.w, f_lift.h, [4.5, -2.0], 20);
        let mean_conf_lift = f_lift.conf.iter().sum::<f32>() / f_lift.conf.len() as f32;
        assert!(epe_lift < 0.25, "shadow-lift epe {epe_lift}");
        assert!(mean_conf_lift > 0.85, "shadow-lift conf {mean_conf_lift}");

        // Spatial lighting ramp across the frame on top of translation.
        let b_ramp = grey(256, 192, |x, y| (texture(x - 4.5, y + 2.0) + 0.12_f32 * (x as f32 / 256.0_f32)).clamp(0.0, 1.0));
        let f_ramp = estimate(&a, &b_ramp, &FlowOpts::good()).unwrap();
        let epe_ramp = epe_const(&f_ramp.fw, f_ramp.w, f_ramp.h, [4.5, -2.0], 20);
        assert!(epe_ramp < 0.25, "spatial-ramp epe {epe_ramp}");

        // Swapping frame order also recovers exact reverse motion in the interior.
        let f_swap = estimate(&b_lift, &a, &FlowOpts::good()).unwrap();
        let epe_swap = epe_const(&f_swap.fw, f_swap.w, f_swap.h, [-4.5, 2.0], 20);
        assert!(epe_swap < 0.25, "swapped shadow-lift epe {epe_swap}");
        let mut interior_diff = 0.0_f64;
        let mut count = 0usize;
        for y in 20..(f_lift.h - 20) {
            for x in 20..(f_lift.w - 20) {
                let i = y * f_lift.w + x;
                interior_diff += f64::from(f_lift.bw[i][0] - f_swap.fw[i][0]).hypot(f64::from(f_lift.bw[i][1] - f_swap.fw[i][1]));
                count += 1;
            }
        }
        let mean_diff = interior_diff / count.max(1) as f64;
        assert!(mean_diff < 0.05, "interior symmetry diff {mean_diff}");
    }

    #[test]
    fn degenerate_inputs_are_defined() {
        let a = grey(64, 48, texture);
        let same = estimate(&a, &a, &FlowOpts::good()).unwrap();
        assert!(same.fw.iter().chain(&same.bw).all(|v| *v == [0.0, 0.0]));
        assert!(same.conf.iter().chain(&same.conf_bw).all(|c| *c == 1.0));
        assert!(!same.occ_fw.iter().chain(&same.occ_bw).any(|o| *o));
        let tiny = estimate(&grey(5, 4, texture), &grey(5, 4, |x, y| texture(x + 1.0, y)), &FlowOpts::good()).unwrap();
        assert!(tiny.fw.iter().all(|v| *v == [0.0, 0.0]) && tiny.conf.iter().all(|c| *c == 0.0));
        let clear = estimate(&Image::new(64, 48), &a, &FlowOpts::good()).unwrap();
        assert!(clear.fw.iter().all(|v| *v == [0.0, 0.0]) && clear.conf.iter().all(|c| *c == 0.0));
        assert_eq!(estimate(&a, &grey(64, 47, texture), &FlowOpts::good()), Err(FlowError::Size { a: (64, 48), b: (64, 47) }));
        let mut nan = a.clone();
        nan.data[100] = [f32::NAN, f32::INFINITY, 0.0, 1.0];
        let f = estimate(&nan, &grey(64, 48, |x, y| texture(x - 1.0, y)), &FlowOpts::good()).unwrap();
        assert!(f.fw.iter().chain(&f.bw).all(|v| v[0].is_finite() && v[1].is_finite()));
        assert!(estimate(&Image::new(0, 0), &Image::new(0, 0), &FlowOpts::good()).unwrap().fw.is_empty());
    }

    #[test]
    fn a_translation_is_estimated_and_confident() {
        let a = grey(256, 192, texture);
        let b = grey(256, 192, |x, y| texture(x - 4.5, y + 2.0));
        let f = estimate(&a, &b, &FlowOpts::good()).unwrap();
        assert!(epe_const(&f.fw, f.w, f.h, [4.5, -2.0], 16) < 0.1);
        assert!(epe_const(&f.bw, f.w, f.h, [-4.5, 2.0], 16) < 0.1);
        let inner = (16..176).flat_map(|y| (16..240).map(move |x| y * 256 + x));
        let low = inner.clone().filter(|i| f.conf[*i] < 0.5).count();
        assert!(low * 50 < 160 * 224, "{low} low-confidence pixels inside");
        assert!(!inner.into_iter().any(|i| f.occ_fw[i]));
    }

    /// The Draft tier's block field finds a translation, both ways, with the
    /// consistency stage's confidence.
    #[test]
    fn the_draft_estimate_finds_a_translation() {
        let a = grey(256, 192, texture);
        let b = grey(256, 192, |x, y| texture(x - 4.5, y + 2.0));
        let f = estimate_draft(&a, &b).unwrap();
        assert!(epe_const(&f.fw, f.w, f.h, [4.5, -2.0], 16) < 0.5);
        assert!(epe_const(&f.bw, f.w, f.h, [-4.5, 2.0], 16) < 0.5);
        let mean: f32 = f.conf.iter().sum::<f32>() / f.conf.len() as f32;
        assert!(mean > 0.5, "{mean}");
        assert_eq!(estimate_draft(&a, &a).unwrap().conf, vec![1.0; 256 * 192]);
        assert!(estimate_draft(&a, &grey(8, 8, texture)).is_err());
    }
}

//! Layered flow (FLOW §2, §4.1 item 7): a shot whose character crosses a busy
//! background is solved and synthesised per layer, so the background never smears with the
//! character.
//!
//! - **Layers.** One or two FG mattes (alpha = foreground, on both drawings) make two or three
//!   layers: FG 1 on top, then FG 2, then the background ([`layer_weights`]: FG 2's weight is its
//!   matte where FG 1 isn't, the background's what neither takes).
//! - **Per-layer flow** ([`estimate_masked`]): the Good estimate with each pixel's data term
//!   weighted by its layer's weight (DIS's patches and the refinement's data terms,
//!   `pyramid::Level::mask`; a patch mostly outside the layer takes the layer's own camera, the
//!   global motion of the masked structure images) and the smoothness cut where the weight
//!   changes (the matte edge), so a layer's field is never dragged by its neighbour's.
//! - **Per-layer synthesis** ([`synth_layered`]): each layer is splatted from its own pixels only
//!   (Cel Synth's splat with the other layers' pixels skipped, its holes filled from its own
//!   pixels), its matte moved by the same field (a nearest splat from both drawings, then a 1 px
//!   feather); the in-between is the background, then FG 2, then FG 1 over it by their moved
//!   mattes. Holes behind a moving character come from the background's other drawing.
//!
//! No mattes: [`estimate_layered`] is [`crate::estimate`] and [`synth_layered`] is
//! [`crate::cel_synth`], bit for bit. The layered path has no fail-safe hold, line layer or
//! palette snap (their tiles and strokes span the layers).

use effectcraft_raster::Image;
use effectcraft_track::Plane;
use rayon::prelude::*;

use crate::FlowError;
use crate::consistency::consistency_with;
use crate::dis::{coarse_to_fine, same_size};
use crate::estimate::{FlowOpts, estimate};
use crate::field::FlowField;
use crate::global::global_motion;
use crate::pyramid::{Level, MAX_LEVELS, Pyramid};
use crate::refine::refine_guided;
use crate::smooth::{frame_weight, weight_pyramid};
use crate::structure::structure;
use crate::synth::{SynthOpts, cel_splat_skip, cel_synth};

/// Bumped by any change that moves a layered field or in-between (part of their keys).
pub const LAYERS_VERSION: u32 = 1;

/// A pixel whose layer weight is below this is another layer's (skipped by its splat).
pub const LAYER_MIN: f32 = 0.5;

/// One FG layer's matte on both drawings of a pair (`w × h` each, 0..1, alpha = foreground).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Matte {
    pub a: Vec<f32>,
    pub b: Vec<f32>,
}

impl Matte {
    /// The matte resampled to `w × h` (bilinear) from `sw × sh`.
    pub fn scaled(&self, (sw, sh): (usize, usize), (w, h): (usize, usize)) -> Matte {
        Matte { a: resample(&self.a, sw, sh, w, h), b: resample(&self.b, sw, sh, w, h) }
    }
}

/// A plane resampled to `w × h` (pixel centres, bilinear; `sw × sh` source).
pub fn resample(v: &[f32], sw: usize, sh: usize, w: usize, h: usize) -> Vec<f32> {
    if (sw, sh) == (w, h) {
        return v.to_vec();
    }
    let (kx, ky) = (sw as f64 / w.max(1) as f64, sh as f64 / h.max(1) as f64);
    (0..w * h).into_par_iter().map(|i| crate::field::sample_scalar(v, sw, sh, ((i % w) as f64 + 0.5) * kx, ((i / w) as f64 + 0.5) * ky)).collect()
}

/// The fields of a layered pair (all on one `w × h` grid): the background's and each FG layer's
/// (FG 1 first), and the FG mattes they were solved with.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LayeredFlow {
    pub w: usize,
    pub h: usize,
    pub bg: FlowField,
    pub fg: Vec<FlowField>,
    pub mattes: Vec<Matte>,
}

impl LayeredFlow {
    /// The layer count (the background and each FG layer).
    pub fn layers(&self) -> usize {
        1 + self.fg.len()
    }

    /// Every field and matte brought to `w × h` (fields: [`FlowField::scaled_to`]).
    pub fn scaled_to(&self, w: usize, h: usize) -> LayeredFlow {
        if (self.w, self.h) == (w, h) {
            return self.clone();
        }
        LayeredFlow {
            w,
            h,
            bg: self.bg.scaled_to(w, h),
            fg: self.fg.iter().map(|f| f.scaled_to(w, h)).collect(),
            mattes: self.mattes.iter().map(|m| m.scaled((self.w, self.h), (w, h))).collect(),
        }
    }

    /// Bytes kept (cache budgets).
    pub fn bytes(&self) -> usize {
        let field = |f: &FlowField| f.fw.len() * 16 + f.conf.len() * 8 + f.occ_fw.len() * 2;
        field(&self.bg) + self.fg.iter().map(field).sum::<usize>() + self.mattes.iter().map(|m| (m.a.len() + m.b.len()) * 4).sum::<usize>()
    }
}

fn clean(v: f32) -> f32 {
    if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 }
}

/// The layers' data weights on both drawings, `[background, FG 1, FG 2, …]` (`n` pixels each):
/// FG 1 is its matte, each next FG layer its matte where the ones above aren't, the background
/// what is left. Mattes of another length are skipped.
pub fn layer_weights(mattes: &[Matte], n: usize) -> Vec<(Vec<f32>, Vec<f32>)> {
    let side = |get: &dyn Fn(&Matte) -> &Vec<f32>| -> Vec<Vec<f32>> {
        let mut taken = vec![0.0f32; n];
        let mut out = vec![];
        for m in mattes.iter().filter(|m| m.a.len() == n && m.b.len() == n) {
            let wt: Vec<f32> = get(m).iter().zip(&taken).map(|(v, t)| clean(*v) * (1.0 - t)).collect();
            taken.iter_mut().zip(&wt).for_each(|(t, w)| *t = (*t + w).min(1.0));
            out.push(wt);
        }
        let mut all = vec![taken.iter().map(|t| 1.0 - t).collect()];
        all.extend(out);
        all
    };
    let (a, b) = (side(&|m| &m.a), side(&|m| &m.b));
    a.into_iter().zip(b).collect()
}

fn still(w: usize, h: usize, conf: f32) -> FlowField {
    let mut f = FlowField::zero(w, h);
    f.conf.fill(conf);
    f.conf_bw.fill(conf);
    f
}

/// `p` with every channel weighted by `wt` (the global motion of one layer's pixels).
fn weighted(p: &Plane, wt: &[f32]) -> Plane {
    let mut out = p.clone();
    let ch = p.ch.max(1);
    out.data.iter_mut().enumerate().for_each(|(i, v)| *v *= wt.get(i / ch).copied().unwrap_or(0.0));
    out
}

/// The structure pyramid of `s` with `wt` (`w × h`) as every level's data weight.
fn masked_pyramid(s: &Plane, wt: &[f32], min_side: usize) -> Pyramid {
    let mut pyr = Pyramid::build(s, min_side, MAX_LEVELS);
    let m = Plane { w: s.w, h: s.h, ch: 1, data: wt.to_vec() };
    let mp = Pyramid::build(&m, min_side, MAX_LEVELS);
    for (l, ml) in pyr.levels.iter_mut().zip(mp.levels) {
        l.mask = Some(ml.img);
    }
    pyr
}

/// The smoothness weight cut at the layer's edge: `1 − max |Δ weight|` to the right / down
/// neighbour, times `base` (the edge-aware weight) when it fits.
fn cut_plane(l: &Level, base: Option<&Plane>) -> Plane {
    let (w, h) = (l.w(), l.h());
    let mut out = Plane::new(w, h, 1);
    let base = base.filter(|p| p.w == w && p.h == h && p.data.len() == w * h);
    out.data.par_iter_mut().enumerate().for_each(|(i, v)| {
        let (x, y) = (i % w, i / w);
        let m = l.data_weight(i);
        let dx = if x + 1 < w { (l.data_weight(i + 1) - m).abs() } else { 0.0 };
        let dy = if y + 1 < h { (l.data_weight(i + w) - m).abs() } else { 0.0 };
        *v = (1.0 - dx.max(dy)).clamp(0.0, 1.0) * base.map_or(1.0, |p| p.data[i]);
    });
    out
}

/// The Good field of one layer: `wa` / `wb` (`w × h`, 0..1) its weight on each drawing (see the
/// module docs). Weights of another size: the unlayered [`estimate`]. Degenerate inputs as
/// [`estimate`].
pub fn estimate_masked(a: &Image, b: &Image, wa: &[f32], wb: &[f32], opts: &FlowOpts) -> Result<FlowField, FlowError> {
    same_size(a, b)?;
    let (w, h) = (a.width as usize, a.height as usize);
    let n = w * h;
    if wa.len() != n || wb.len() != n {
        return estimate(a, b, opts);
    }
    if n == 0 {
        return Ok(FlowField::zero(w, h));
    }
    if w < opts.dis.patch.max(2) || h < opts.dis.patch.max(2) {
        return Ok(still(w, h, 0.0));
    }
    if a.data == b.data {
        return Ok(still(w, h, 1.0));
    }
    let (sa, sb) = rayon::join(|| structure(a, &opts.structure), || structure(b, &opts.structure));
    let seed = global_motion(&weighted(&sa, wa), &weighted(&sb, wb));
    let inv = seed.and_then(|s| s.inverse());
    let weights = opts.structure.weights();
    let (pa, pb) = rayon::join(|| masked_pyramid(&sa, wa, opts.dis.min_side), || masked_pyramid(&sb, wb, opts.dis.min_side));
    let (ea, eb) = if opts.smooth.edge_aware {
        let so = opts.smooth;
        let (fa, fb) = rayon::join(|| frame_weight(a, &so), || frame_weight(b, &so));
        (weight_pyramid(fa, &pa.sizes()), weight_pyramid(fb, &pb.sizes()))
    } else {
        (vec![], vec![])
    };
    let cuts = |p: &Pyramid, e: &[Plane]| -> Vec<Plane> { p.levels.iter().enumerate().map(|(l, lv)| cut_plane(lv, e.get(l))).collect() };
    let (ca, cb) = (cuts(&pa, &ea), cuts(&pb, &eb));
    let ro = opts.refine;
    let step_fw = |l: usize, la: &Level, lb: &Level, f: &mut Vec<[f32; 2]>| refine_guided(la, lb, f, &ro, &weights, ca.get(l), None);
    let step_bw = |l: usize, la: &Level, lb: &Level, f: &mut Vec<[f32; 2]>| refine_guided(la, lb, f, &ro, &weights, cb.get(l), None);
    let (fw, bw) = rayon::join(
        || coarse_to_fine(&pa, &pb, &opts.dis, &weights, seed.as_ref(), &step_fw),
        || coarse_to_fine(&pb, &pa, &opts.dis, &weights, inv.as_ref(), &step_bw),
    );
    if fw.len() != n || bw.len() != n {
        return Ok(still(w, h, 0.0));
    }
    let mut f = FlowField { fw, bw, ..FlowField::zero(w, h) };
    consistency_with(&sa, &sb, &weights, &mut f, &opts.occ);
    Ok(f)
}

/// The layered flow of `a` → `b` with FG `mattes` (FG 1 first, at the frames' size; others are
/// skipped): each layer's [`estimate_masked`]. No mattes: the background is [`estimate`]'s field.
pub fn estimate_layered(a: &Image, b: &Image, mattes: &[Matte], opts: &FlowOpts) -> Result<LayeredFlow, FlowError> {
    same_size(a, b)?;
    let (w, h) = (a.width as usize, a.height as usize);
    let n = w * h;
    let mattes: Vec<Matte> = mattes.iter().filter(|m| m.a.len() == n && m.b.len() == n).cloned().collect();
    if mattes.is_empty() {
        return Ok(LayeredFlow { w, h, bg: estimate(a, b, opts)?, fg: vec![], mattes });
    }
    let lw = layer_weights(&mattes, n);
    let fields: Result<Vec<FlowField>, FlowError> = lw.par_iter().map(|(x, y)| estimate_masked(a, b, x, y, opts)).collect();
    let mut fields = fields?.into_iter();
    let bg = fields.next().unwrap_or_else(|| still(w, h, 0.0));
    Ok(LayeredFlow { w, h, bg, fg: fields.collect(), mattes })
}

/// A layer's matte moved `t` of the way along `f` (on its grid): A's forward by `t·fw`, B's
/// backward by `(1 − t)·bw`, each a nearest splat keeping the larger value where several land,
/// the two sides' union, then a 1 px (3 × 3) feather.
pub fn warp_matte(ma: &[f32], mb: &[f32], f: &FlowField, t: f32) -> Vec<f32> {
    let (w, h) = (f.w, f.h);
    let n = w * h;
    if ma.len() != n || mb.len() != n || f.fw.len() != n || f.bw.len() != n || !t.is_finite() {
        return vec![0.0; n];
    }
    let mut m = vec![0.0f32; n];
    let mut splat = |src: &[f32], v: &[[f32; 2]], k: f32| {
        for i in 0..n {
            let s = clean(src[i]);
            if s <= 0.0 {
                continue;
            }
            let (qx, qy) = ((i % w) as f32 + 0.5 + k * v[i][0], (i / w) as f32 + 0.5 + k * v[i][1]);
            if !(qx >= 0.0 && qy >= 0.0 && qx < w as f32 && qy < h as f32) {
                continue;
            }
            let c = (qy as usize).min(h - 1) * w + (qx as usize).min(w - 1);
            m[c] = m[c].max(s);
        }
    };
    splat(ma, &f.fw, t);
    splat(mb, &f.bw, 1.0 - t);
    (0..n)
        .into_par_iter()
        .map(|i| {
            let (x, y) = (i % w, i / w);
            let (mut s, mut c) = (0.0f32, 0.0f32);
            for yy in y.saturating_sub(1)..=(y + 1).min(h - 1) {
                for xx in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                    s += m[yy * w + xx];
                    c += 1.0;
                }
            }
            s / c
        })
        .collect()
}

/// The in-between `t` of `a` → `b` from the layered flow `lf` (at the images' size, see
/// [`LayeredFlow::scaled_to`]; another size or no FG layer: [`cel_synth`] on its background
/// field with `opts`). See the module docs.
pub fn synth_layered(a: &Image, b: &Image, lf: &LayeredFlow, t: f32, opts: &SynthOpts) -> Image {
    let (w, h) = (a.width as usize, a.height as usize);
    let n = w * h;
    if lf.fg.is_empty() || (lf.w, lf.h) != (w, h) || (b.width, b.height) != (a.width, a.height) || lf.mattes.len() != lf.fg.len() {
        return cel_synth(a, b, &lf.bg, t, opts);
    }
    if !t.is_finite() || t <= 0.0 {
        return a.clone();
    }
    if t >= 1.0 {
        return b.clone();
    }
    let lw = layer_weights(&lf.mattes, n);
    let fields: Vec<&FlowField> = std::iter::once(&lf.bg).chain(lf.fg.iter()).collect();
    let parts: Vec<(Image, Vec<f32>)> = lw
        .par_iter()
        .zip(fields.par_iter())
        .enumerate()
        .map(|(k, ((wa, wb), f))| {
            let skip = |v: &[f32]| v.iter().map(|x| *x < LAYER_MIN).collect::<Vec<bool>>();
            let img = cel_splat_skip(a, b, f, t, Some(&skip(wa)), Some(&skip(wb)));
            let m = if k == 0 { vec![] } else { warp_matte(wa, wb, f, t) };
            (img, m)
        })
        .collect();
    let mut it = parts.into_iter();
    let Some((mut out, _)) = it.next() else { return cel_synth(a, b, &lf.bg, t, opts) };
    let fgs: Vec<(Image, Vec<f32>)> = it.collect();
    // The background, then FG 2, then FG 1 over it.
    for (img, m) in fgs.iter().rev() {
        out.data.par_iter_mut().zip(img.data.par_iter()).zip(m.par_iter()).for_each(|((o, p), k)| {
            let k = clean(*k);
            *o = std::array::from_fn(|c| o[c] * (1.0 - k) + p[c] * k);
        });
    }
    out
}

#[cfg(test)]
#[path = "tests_layers.rs"]
mod tests;

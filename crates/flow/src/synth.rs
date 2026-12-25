//! in-between synthesis from a two-way [`FlowField`] (FLOW §4.2 items 1, 3, 5;
//! §2): **Cel Synth** ([`cel_synth`]) and **Motion Weighted** ([`motion_weighted`]).
//!
//! - **Cel Synth:** A is splatted forward by `t·fw` and B backward by `(1 − t)·bw`
//!   ([`crate::splat`], softmax weights from confidence and occlusion, [`splat_z`]). Per output
//!   pixel the two sides combine with the temporal weights `(1 − t)` / `t` times each side's
//!   splatted confidence and coverage, so flat regions get the confidence-weighted blend of both
//!   warps; a pixel only one side reaches takes that side; pixels neither reaches (holes) are
//!   filled by [`crate::fill::pull_push`]. Two misaligned cels are never averaged into mush where
//!   one side is confident.
//! - **Motion Weighted:** Pixel Motion's backward gather with the dense field: A sampled at
//!   `x − t·fw(x)`, B at `x + (1 − t)·fw(x)`, blended by `t` and each side's confidence. No
//!   splat, no holes; cheaper, ghosts where the motion field is wrong.
//! - Both finish with the fail-safe hold ([`crate::failsafe`]): unmatchable regions show the
//!   nearer drawing.
//!
//! - Cel Synth's **line layer** and **palette snap** ([`SynthOpts::line_layer`],
//!   [`SynthOpts::palette_snap`]; [`cel_synth_prepped`]): the outlines leave the fill splat
//!   ([`crate::line_layer`]: one drawing's strokes warped, re-thinned to their width and composited
//!   over the fill), flat areas snap back to the drawings' palette ([`crate::palette`]). Order:
//!   splat (lines excluded) → pull-push → palette snap → line layer → fail-safe. Both off: the
//!   first version's synthesis bit for bit.
//!
//! Colour is premultiplied throughout. The field must be at the images' size (estimate at the
//! working size, then [`FlowField::scaled_to`]). `t ≤ 0` / `t ≥ 1` return A / B exactly.

use effectcraft_raster::Image;
use rayon::prelude::*;

use crate::failsafe;
use crate::field::{FlowField, sample_scalar};
use crate::fill::pull_push;
use crate::line_layer::{self, Side, Strokes};
use crate::palette;
use crate::quantize::Quantized;
use crate::splat::{ZOverride, splat_skip, splat_z};
use crate::tuning::{DISAGREE_SIGMA, HoldRule, Tuning};

/// Cel Synth's version (1: the first; 2: the line layer and the palette
/// snap; 3, the hold by the splats' agreement): Flow Retime folds it into every
/// Cel Synth in-between's keys.
pub const CEL_SYNTH_VERSION: u32 = 3;

/// What Cel Synth in-betweens are keyed by: [`CEL_SYNTH_VERSION`], the line
/// layer's and the palette's versions and the line map / quantiser settings both are made with
/// (`CelOpts::default().hash()`, which holds `LINE_MAP_VERSION`), FNV-1a 64 (stable across
/// builds). A bump of any of them moves every Cel Synth frame key and preparation.
pub fn cel_synth_identity() -> u64 {
    identity_of([
        u64::from(CEL_SYNTH_VERSION),
        u64::from(line_layer::LINE_LAYER_VERSION),
        u64::from(palette::PALETTE_VERSION),
        crate::segments::CelOpts::default().hash(),
    ])
}

fn identity_of(parts: [u64; 4]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in parts.iter().flat_map(|p| p.to_le_bytes()) {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// Added to each side's confidence so two unconfident sides still blend by time.
const CONF_FLOOR: f32 = 1e-3;

/// Coverage below this is a hole.
const MIN_COVER: f32 = 1e-3;

/// Synthesis settings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SynthOpts {
    /// Tiles whose mean confidence is below this hold the nearer drawing (Flow Retime's Hold
    /// Below Confidence; 0: never).
    pub hold_below: f32,
    /// The fail-safe's tile side in pixels of the images (16 at the working size).
    pub tile: usize,
    /// The fail-safe's seam in pixels of the images (6 at the working size).
    pub feather: f32,
    /// Cel Synth draws the outlines as their own layer (Flow Retime's Line Layer).
    pub line_layer: bool,
    /// Cel Synth snaps flat areas to the drawings' palette within this ΔE76
    /// (Flow Retime's Palette Snap; 0: off).
    pub palette_snap: f32,
    /// Which tiles the fail-safe holds ([`HoldRule`]; Motion Weighted always by
    /// the confidence).
    pub hold_rule: HoldRule,
    /// The held tiles grow by one tile (3 × 3) before the seam.
    pub hold_dilate: bool,
}

impl Default for SynthOpts {
    fn default() -> Self {
        let t = &Tuning::DEFAULT;
        SynthOpts { hold_below: t.hold_below, tile: 16, feather: 6.0, line_layer: false, palette_snap: 0.0, hold_rule: t.hold_rule, hold_dilate: t.hold_dilate }
    }
}

impl SynthOpts {
    /// The defaults scaled from the working size to images `k` times as large (a Half preview of
    /// a 4K source: `k` = 1920 / 1920 … the buffer width over the working width).
    pub fn scaled(hold_below: f32, k: f64) -> SynthOpts {
        let k = if k.is_finite() && k > 0.0 { k } else { 1.0 };
        SynthOpts { hold_below, tile: ((16.0 * k).round() as usize).max(2), feather: (6.0 * k) as f32, ..SynthOpts::default() }
    }

    /// These options with Cel Synth's Line Layer and Palette Snap (ΔE76; a value
    /// that isn't a number: 0).
    pub fn with_cel(self, line_layer: bool, palette_snap: f32) -> SynthOpts {
        let palette_snap = if palette_snap.is_finite() { palette_snap.max(0.0) } else { 0.0 };
        SynthOpts { line_layer, palette_snap, ..self }
    }

    /// The line layer or the palette snap is on.
    pub fn cel_extras(&self) -> bool {
        self.line_layer || self.palette_snap > 0.0
    }
}

/// `a`, `b` and `field` agree in size.
fn fits(a: &Image, b: &Image, f: &FlowField) -> bool {
    let n = a.data.len();
    a.width == b.width
        && a.height == b.height
        && f.w == a.width as usize
        && f.h == a.height as usize
        && b.data.len() == n
        && [f.fw.len(), f.bw.len(), f.conf.len(), f.conf_bw.len(), f.occ_fw.len(), f.occ_bw.len()].iter().all(|l| *l == n)
}

/// The nearer of `a` / `b` at `t`, or one of them exactly at the ends; `None` in between.
fn ends(a: &Image, b: &Image, f: &FlowField, t: f32) -> Option<Image> {
    if !t.is_finite() || t <= 0.0 {
        return Some(a.clone());
    }
    if t >= 1.0 {
        return Some(b.clone());
    }
    if !fits(a, b, f) {
        return Some(if t < 0.5 { a.clone() } else { b.clone() });
    }
    None
}

fn mix2(pa: [f32; 4], wa: f32, pb: [f32; 4], wb: f32) -> [f32; 4] {
    let s = wa + wb;
    if s <= 0.0 || !s.is_finite() {
        return pa;
    }
    std::array::from_fn(|k| (pa[k] * wa + pb[k] * wb) / s)
}

/// The fail-safe hold by the flow's confidence (or by `agree`, the splats'
/// agreement, under [`HoldRule::Disagreement`] when the caller has it).
fn fail_safe(out: &mut Image, a: &Image, b: &Image, field: &FlowField, t: f32, opts: &SynthOpts, agree: Option<&[f32]>) {
    let mask = match (opts.hold_rule, agree) {
        (HoldRule::Disagreement, Some(q)) => failsafe::hold_mask_of(q, field.w, field.h, opts.hold_below, opts.tile, opts.feather, opts.hold_dilate),
        _ => failsafe::hold_mask_with(field, opts.hold_below, opts.tile, opts.feather, opts.hold_dilate),
    };
    if let Some(mask) = mask {
        failsafe::apply(out, a, b, t, &mask);
    }
}

/// How well two splatted colours agree: `exp(−(d / DISAGREE_SIGMA)²)` of their
/// largest channel difference.
fn agreement(pa: [f32; 4], pb: [f32; 4]) -> f32 {
    let d = (0..4).map(|k| (pa[k] - pb[k]).abs()).fold(0.0f32, f32::max) / DISAGREE_SIGMA;
    if d.is_finite() { (-d * d).exp() } else { 0.0 }
}

/// Cel Synth without the fail-safe (the bidirectional splat and the hole fill).
pub fn cel_splat(a: &Image, b: &Image, field: &FlowField, t: f32) -> Image {
    cel_splat_skip(a, b, field, t, None, None)
}

/// [`cel_splat`] without the source pixels `skip_a` / `skip_b` mark (the line
/// layer's fill exclusion); `None`, `None`: exactly [`cel_splat`].
pub fn cel_splat_skip(a: &Image, b: &Image, field: &FlowField, t: f32, skip_a: Option<&[bool]>, skip_b: Option<&[bool]>) -> Image {
    cel_splat_z(a, b, field, t, skip_a, skip_b, None)
}

/// [`cel_splat_skip`] with Warp Fix's splat depth `z` (on the field's grid; `None`:
/// exactly [`cel_splat_skip`]).
pub fn cel_splat_z(a: &Image, b: &Image, field: &FlowField, t: f32, skip_a: Option<&[bool]>, skip_b: Option<&[bool]>, z: Option<&ZOverride>) -> Image {
    cel_splat_agree(a, b, field, t, skip_a, skip_b, z, false).0
}

/// [`cel_splat_z`] and, with `want`, the two sides' [`agreement`] per pixel (NaN
/// where only one side or neither reaches; `None` at the ends or for mismatched sizes).
#[allow(clippy::too_many_arguments)]
fn cel_splat_agree(
    a: &Image,
    b: &Image,
    field: &FlowField,
    t: f32,
    skip_a: Option<&[bool]>,
    skip_b: Option<&[bool]>,
    z: Option<&ZOverride>,
    want: bool,
) -> (Image, Option<Vec<f32>>) {
    if let Some(e) = ends(a, b, field, t) {
        return (e, None);
    }
    let (w, h) = (field.w, field.h);
    let mut za: Vec<f32> = field.conf.iter().zip(&field.occ_fw).map(|(c, o)| splat_z(*c, *o)).collect();
    let mut zb: Vec<f32> = field.conf_bw.iter().zip(&field.occ_bw).map(|(c, o)| splat_z(*c, *o)).collect();
    if let Some(z) = z.filter(|z| (z.w, z.h) == (w, h)) {
        ZOverride::apply(&z.a, &mut za);
        ZOverride::apply(&z.b, &mut zb);
    }
    // One side at a time: the accumulation is the large buffer.
    let side_a: Vec<_> = {
        let acc = splat_skip(a, &field.fw, t, &za, &field.conf, w, h, skip_a);
        (0..w * h).into_par_iter().map(|i| acc.at(i)).collect()
    };
    let side_b: Vec<_> = {
        let acc = splat_skip(b, &field.bw, 1.0 - t, &zb, &field.conf_bw, w, h, skip_b);
        (0..w * h).into_par_iter().map(|i| acc.at(i)).collect()
    };
    let mut cover = vec![1.0f32; w * h];
    let mut out = Image::new(a.width, a.height);
    out.data.par_iter_mut().zip(cover.par_iter_mut()).enumerate().for_each(|(i, (px, cov))| {
        let sa = side_a[i].filter(|s| s.cover >= MIN_COVER);
        let sb = side_b[i].filter(|s| s.cover >= MIN_COVER);
        *px = match (sa, sb) {
            (Some(pa), Some(pb)) => {
                let wa = (1.0 - t) * (pa.conf + CONF_FLOOR) * pa.cover.min(1.0);
                let wb = t * (pb.conf + CONF_FLOOR) * pb.cover.min(1.0);
                mix2(pa.color, wa, pb.color, wb)
            }
            (Some(pa), None) => pa.color,
            (None, Some(pb)) => pb.color,
            (None, None) => {
                *cov = 0.0;
                [0.0; 4]
            }
        };
    });
    pull_push(&mut out, &cover);
    let agree = want.then(|| {
        (0..w * h)
            .into_par_iter()
            .map(|i| match (side_a[i].filter(|s| s.cover >= MIN_COVER), side_b[i].filter(|s| s.cover >= MIN_COVER)) {
                (Some(pa), Some(pb)) => agreement(pa.color, pb.color),
                _ => f32::NAN,
            })
            .collect()
    });
    (out, agree)
}

/// Cel Synth: the in-between `t` (0 = `a`, 1 = `b`) of two premultiplied frames along `field`
/// (at their size), with the fail-safe hold.
pub fn cel_synth(a: &Image, b: &Image, field: &FlowField, t: f32, opts: &SynthOpts) -> Image {
    cel_synth_prepped(a, b, field, t, opts, None)
}

/// What Cel Synth's line layer and palette snap need of one drawing (at the
/// synthesis size): its strokes and its quantisation. Per drawing, not per in-between: a caller
/// that synthesises several frames of a pair makes them once ([`drawing_prep`]).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DrawingPrep {
    pub strokes: Strokes,
    pub quant: Quantized,
}

impl DrawingPrep {
    /// Made at `w × h`.
    pub fn fits(&self, w: usize, h: usize) -> bool {
        self.strokes.fits(w, h) && (self.quant.w, self.quant.h) == (w, h) && self.quant.index.len() == w * h
    }

    /// Bytes kept (cache budgets).
    pub fn bytes(&self) -> usize {
        self.strokes.bytes() + self.quant.index.len()
    }
}

/// [`DrawingPrep`] of `img`.
pub fn drawing_prep(img: &Image) -> DrawingPrep {
    let (strokes, quant) = rayon::join(|| line_layer::strokes(img), || palette::quantized(img));
    DrawingPrep { strokes, quant }
}

/// Which drawing draws the line layer of `field` at `t` (the nearer, or near the
/// middle the one whose skeleton is more confident: [`line_layer::side`]).
pub fn line_side(pa: &DrawingPrep, pb: &DrawingPrep, field: &FlowField, t: f32) -> Side {
    line_layer::side(t, line_layer::mean_conf(&pa.strokes, &field.conf), line_layer::mean_conf(&pb.strokes, &field.conf_bw))
}

/// [`cel_synth`] with the drawings' [`DrawingPrep`]s made ahead (`None`, or ones of
/// another size: made here when the line layer or the palette snap is on).
pub fn cel_synth_prepped(a: &Image, b: &Image, field: &FlowField, t: f32, opts: &SynthOpts, preps: Option<(&DrawingPrep, &DrawingPrep)>) -> Image {
    cel_synth_z(a, b, field, t, opts, preps, None)
}

/// [`cel_synth_prepped`] with Warp Fix's splat depth `z` (In front / Behind; on the
/// field's grid, `None`: exactly [`cel_synth_prepped`]).
pub fn cel_synth_z(
    a: &Image,
    b: &Image,
    field: &FlowField,
    t: f32,
    opts: &SynthOpts,
    preps: Option<(&DrawingPrep, &DrawingPrep)>,
    z: Option<&ZOverride>,
) -> Image {
    if let Some(e) = ends(a, b, field, t) {
        return e;
    }
    let want = opts.hold_rule == HoldRule::Disagreement && opts.hold_below > 0.0;
    if !opts.cel_extras() {
        let (mut out, agree) = cel_splat_agree(a, b, field, t, None, None, z, want);
        fail_safe(&mut out, a, b, field, t, opts, agree.as_deref());
        return out;
    }
    let (w, h) = (field.w, field.h);
    let made;
    let (pa, pb) = match preps.filter(|(x, y)| x.fits(w, h) && y.fits(w, h)) {
        Some(p) => p,
        None => {
            made = rayon::join(|| drawing_prep(a), || drawing_prep(b));
            (&made.0, &made.1)
        }
    };
    let (mut out, agree) = if opts.line_layer {
        cel_splat_agree(a, b, field, t, Some(&pa.strokes.mask), Some(&pb.strokes.mask), z, want)
    } else {
        cel_splat_agree(a, b, field, t, None, None, z, want)
    };
    if opts.palette_snap > 0.0 {
        let pal = palette::palettes(&pa.quant, &pb.quant);
        palette::snap(&mut out, a, b, (&pa.quant, &pb.quant), &field.fw, t, &pal, opts.palette_snap);
    }
    if opts.line_layer {
        let (s, v, tau, src) = match line_side(pa, pb, field, t) {
            Side::A => (&pa.strokes, &field.fw, t, a),
            Side::B => (&pb.strokes, &field.bw, 1.0 - t, b),
        };
        let d = line_layer::draw(s, v, tau);
        line_layer::composite(&mut out, src, &d, v, tau);
    }
    fail_safe(&mut out, a, b, field, t, opts, agree.as_deref());
    out
}

/// Motion Weighted: A gathered at `x − t·fw(x)`, B at `x + (1 − t)·fw(x)` (bilinear, edges
/// clamped), blended by `t` and the confidence at each sample, then the fail-safe hold.
pub fn motion_weighted(a: &Image, b: &Image, field: &FlowField, t: f32, opts: &SynthOpts) -> Image {
    if let Some(e) = ends(a, b, field, t) {
        return e;
    }
    let (w, h) = (field.w, field.h);
    let td = f64::from(t);
    let mut out = Image::new(a.width, a.height);
    out.rows_mut().for_each(|(y, row)| {
        for (x, px) in row.iter_mut().enumerate() {
            let v = field.fw[y * w + x];
            let (cx, cy) = (x as f64 + 0.5, y as f64 + 0.5);
            let (vx, vy) = (f64::from(v[0]), f64::from(v[1]));
            let (ax, ay) = (cx - td * vx, cy - td * vy);
            let (bx, by) = (cx + (1.0 - td) * vx, cy + (1.0 - td) * vy);
            let pa = a.sample_bilinear_clamped(ax, ay);
            let pb = b.sample_bilinear_clamped(bx, by);
            let qa = sample_scalar(&field.conf, w, h, ax, ay);
            let qb = sample_scalar(&field.conf_bw, w, h, bx, by);
            let clean = |q: f32| if q.is_finite() { q.clamp(0.0, 1.0) } else { 0.0 };
            *px = mix2(pa, (1.0 - t) * (clean(qa) + CONF_FLOOR), pb, t * (clean(qb) + CONF_FLOOR));
        }
    });
    fail_safe(&mut out, a, b, field, t, opts, None);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests_support::{grey, texture};

    /// A field of the uniform translation `d`, fully confident.
    fn uniform(w: usize, h: usize, d: [f32; 2]) -> FlowField {
        let mut f = FlowField::zero(w, h);
        f.fw.fill(d);
        f.bw.fill([-d[0], -d[1]]);
        f
    }

    #[test]
    fn the_ends_are_the_drawings() {
        let (w, h) = (48u32, 32u32);
        let a = grey(w, h, texture);
        let b = grey(w, h, |x, y| texture(x - 4.0, y));
        let f = uniform(48, 32, [4.0, 0.0]);
        let o = SynthOpts::default();
        assert_eq!(cel_synth(&a, &b, &f, 0.0, &o), a);
        assert_eq!(cel_synth(&a, &b, &f, 1.0, &o), b);
        assert_eq!(motion_weighted(&a, &b, &f, 0.0, &o), a);
        assert_eq!(motion_weighted(&a, &b, &f, 1.0, &o), b);
        // A field of another size: the nearer drawing.
        assert_eq!(cel_synth(&a, &b, &FlowField::zero(3, 3), 0.7, &o), b);
    }

    fn psnr(a: &Image, b: &Image, pick: impl Fn(usize, usize) -> bool) -> f64 {
        let (mut s, mut n) = (0.0f64, 0usize);
        for y in 0..a.height as usize {
            for x in 0..a.width as usize {
                if !pick(x, y) {
                    continue;
                }
                let (p, q) = (a.data[y * a.width as usize + x], b.data[y * a.width as usize + x]);
                for k in 0..3 {
                    s += f64::from(p[k] - q[k]).powi(2);
                }
                n += 3;
            }
        }
        10.0 * (1.0 / (s / n.max(1) as f64).max(1e-12)).log10()
    }

    /// A flat grey square slides right over a textured, static background: the background it
    /// uncovers is hidden in A and seen in B, so the in-between takes it from B.
    #[test]
    fn a_disocclusion_is_filled_from_the_side_that_sees_it() {
        let (w, h) = (128usize, 64usize);
        let (x0, size, d) = (30.0, 24.0, 16.0);
        let scene = |sx: f64| {
            move |x: f64, y: f64| {
                if x >= sx && x < sx + size && (20.0..44.0).contains(&y) { 0.95 } else { texture(x, y) }
            }
        };
        let a = grey(w as u32, h as u32, scene(x0));
        let b = grey(w as u32, h as u32, scene(x0 + d));
        let t = 0.5f32;
        let gt = grey(w as u32, h as u32, scene(x0 + d * 0.5));
        // The analytic field: the square moves by d, the background stays; A's background under
        // B's square is occluded forward, B's background under A's square backward.
        let inside = |x: usize, y: usize, sx: f64| (x as f64 + 0.5) >= sx && (x as f64 + 0.5) < sx + size && (20.0..44.0).contains(&(y as f64 + 0.5));
        let mut f = FlowField::zero(w, h);
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                if inside(x, y, x0) {
                    f.fw[i] = [d as f32, 0.0];
                } else if inside(x, y, x0 + d) {
                    f.occ_fw[i] = true;
                    f.conf[i] = 0.0;
                }
                if inside(x, y, x0 + d) {
                    f.bw[i] = [-d as f32, 0.0];
                } else if inside(x, y, x0) {
                    f.occ_bw[i] = true;
                    f.conf_bw[i] = 0.0;
                }
            }
        }
        let out = cel_synth(&a, &b, &f, t, &SynthOpts { hold_below: 0.0, ..SynthOpts::default() });
        // The strip uncovered by t = 0.5 (A's square there, background in the GT).
        let uncovered = |x: usize, y: usize| inside(x, y, x0) && !inside(x, y, x0 + d * 0.5);
        let p = psnr(&out, &gt, uncovered);
        assert!(p >= 30.0, "uncovered strip PSNR {p:.1} dB");
        let whole = psnr(&out, &gt, |_, _| true);
        assert!(whole >= 30.0, "whole frame {whole:.1} dB");
    }

    /// On a uniform translation Motion Weighted and Cel Synth agree within 1/255 away from the
    /// borders.
    #[test]
    fn motion_weighted_equals_cel_synth_on_a_translation() {
        let (w, h) = (96usize, 64usize);
        let d = [5.0f32, -3.0];
        let a = grey(w as u32, h as u32, texture);
        let b = grey(w as u32, h as u32, |x, y| texture(x - f64::from(d[0]), y - f64::from(d[1])));
        let f = uniform(w, h, d);
        let o = SynthOpts::default();
        for t in [0.25f32, 0.5, 0.7] {
            let mw = motion_weighted(&a, &b, &f, t, &o);
            let cs = cel_synth(&a, &b, &f, t, &o);
            let mut worst = 0.0f32;
            for y in 8..h - 8 {
                for x in 8..w - 8 {
                    let (p, q) = (mw.data[y * w + x], cs.data[y * w + x]);
                    for k in 0..4 {
                        worst = worst.max((p[k] - q[k]).abs());
                    }
                }
            }
            assert!(worst <= 1.0 / 255.0, "t {t}: {worst}");
        }
    }

    /// An unmatchable sparkle region shows the nearer drawing exactly; the rest is interpolated.
    #[test]
    fn an_unmatchable_sparkle_holds_the_nearer_drawing() {
        let (w, h) = (128usize, 96usize);
        let d = [4.0f32, 0.0];
        let sparkle = |x: f64, y: f64, seed: u64| {
            let v = ((x as u64).wrapping_mul(73_856_093) ^ (y as u64).wrapping_mul(19_349_663) ^ seed).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40;
            (v % 1000) as f32 / 1000.0
        };
        let in_sparkle = |x: f64, y: f64| (48.0..80.0).contains(&x) && (32.0..64.0).contains(&y);
        let a = grey(w as u32, h as u32, |x, y| if in_sparkle(x, y) { sparkle(x, y, 1) } else { texture(x, y) });
        let b = grey(w as u32, h as u32, |x, y| if in_sparkle(x, y) { sparkle(x, y, 2) } else { texture(x - 4.0, y) });
        let mut f = uniform(w, h, d);
        for y in 0..h {
            for x in 0..w {
                if in_sparkle(x as f64 + 0.5, y as f64 + 0.5) {
                    let i = y * w + x;
                    f.conf[i] = 0.05;
                    f.conf_bw[i] = 0.05;
                }
            }
        }
        let o = SynthOpts::default();
        for (t, near) in [(0.3f32, &a), (0.8, &b)] {
            let out = cel_synth(&a, &b, &f, t, &o);
            for y in 32..64 {
                for x in 48..80 {
                    assert_eq!(out.data[y * w + x], near.data[y * w + x], "t {t} ({x}, {y}) holds");
                }
            }
            // Far from the held tiles (dilated by one tile, plus the seam) it is the synthesis.
            let plain = cel_splat(&a, &b, &f, t);
            for y in 0..h {
                for x in 0..w {
                    if !(16..112).contains(&x) || y >= 90 {
                        assert_eq!(out.data[y * w + x], plain.data[y * w + x], "t {t} ({x}, {y}) interpolated");
                    }
                }
            }
            assert_ne!(plain.data[10 * w + 8], near.data[10 * w + 8], "the rest really moves");
        }
    }

    /// The real estimate on the same sparkle pair finds the region unconfident.
    #[test]
    fn the_estimate_finds_a_sparkle_unconfident() {
        let (w, h) = (192u32, 128u32);
        let sparkle = |x: f64, y: f64, seed: u64| {
            let v = ((x as u64).wrapping_mul(73_856_093) ^ (y as u64).wrapping_mul(19_349_663) ^ seed).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40;
            (v % 1000) as f32 / 1000.0
        };
        let in_sparkle = |x: f64, y: f64| (64.0..112.0).contains(&x) && (40.0..88.0).contains(&y);
        let a = grey(w, h, |x, y| if in_sparkle(x, y) { sparkle(x, y, 1) } else { texture(x, y) });
        let b = grey(w, h, |x, y| if in_sparkle(x, y) { sparkle(x, y, 2) } else { texture(x - 3.0, y) });
        let f = crate::estimate(&a, &b, &crate::FlowOpts::good()).unwrap();
        let mask = failsafe::hold_mask(&f, 0.35, 16, 6.0).expect("something held");
        let held = |x: usize, y: usize| mask[y * w as usize + x];
        assert_eq!(held(88, 64), 1.0, "the sparkle's centre is held");
        assert_eq!(held(10, 10), 0.0, "the textured pan isn't");
    }

    /// Dark runs (luma < 0.6) along row `y` of a grey image.
    fn runs(img: &Image, y: usize) -> usize {
        let w = img.width as usize;
        let dark: Vec<bool> = (0..w).map(|x| img.data[y * w + x][0] < 0.6).collect();
        dark.windows(2).filter(|p| !p[0] && p[1]).count() + usize::from(dark.first() == Some(&true))
    }

    /// `no_double_strokes`: rings move 12 px but the field says 6 (both ways), so
    /// plain Cel Synth shows every outline twice at t = 0.5; with the line layer each row crosses
    /// as many strokes as the true in-between's, drawn at the source width (±0.5 px).
    #[test]
    fn no_double_strokes() {
        use crate::line_layer::tests::{ring_width, rings};
        let (w, h) = (180u32, 100u32);
        let a = rings(w, h, [50.0, 50.0], 3.0);
        let b = rings(w, h, [62.0, 50.0], 3.0);
        let gt = rings(w, h, [56.0, 50.0], 3.0);
        let f = uniform(w as usize, h as usize, [6.0, 0.0]);
        let plain = cel_synth(&a, &b, &f, 0.5, &SynthOpts::default());
        let opts = SynthOpts::default().with_cel(true, 0.0);
        let out = cel_synth(&a, &b, &f, 0.5, &opts);
        let rows = 30..70usize;
        let doubled = rows.clone().filter(|y| runs(&plain, *y) > runs(&gt, *y)).count();
        assert!(doubled > 20, "the plain synthesis doubles the strokes ({doubled} rows)");
        for y in rows {
            assert_eq!(runs(&out, y), runs(&gt, y), "row {y}");
        }
        let lm = |img: &Image| crate::lines::line_map(img, &crate::lines::LineOpts::default()).binary;
        let (lo, la) = (lm(&out), lm(&a));
        let (wo, wa) = (ring_width(|i| lo[i], w as usize, h as usize, [59.0, 50.0]), ring_width(|i| la[i], w as usize, h as usize, [50.0, 50.0]));
        assert!((wo - wa).abs() <= 0.5, "stroke width {wo} vs the source's {wa}");
        // Prepped ahead, the same pixels; off, the plain synthesis.
        let (pa, pb) = (drawing_prep(&a), drawing_prep(&b));
        assert_eq!(cel_synth_prepped(&a, &b, &f, 0.5, &opts, Some((&pa, &pb))), out);
        assert_eq!(cel_synth_prepped(&a, &b, &f, 0.5, &SynthOpts::default(), Some((&pa, &pb))), plain);
    }

    /// The line layer and the palette snap on odd sizes (1 × 1, one row,
    /// one column, odd widths), alpha-only and half-transparent drawings and a wild field: no
    /// panic, the output's size, finite values.
    #[test]
    fn the_extras_take_odd_sizes_and_alpha_only_drawings() {
        let opts = SynthOpts::default().with_cel(true, 20.0);
        for (w, h) in [(1u32, 1u32), (2, 1), (1, 7), (3, 5), (33, 17), (65, 33)] {
            for kind in 0..3 {
                let make = |o: f64| {
                    let mut img = grey(w, h, move |x, y| texture(x + o, y) * 0.5 + if (x as i64 + y as i64) % 7 == 0 { 0.0 } else { 0.45 });
                    for p in &mut img.data {
                        match kind {
                            1 => *p = [0.0, 0.0, 0.0, 0.0],
                            2 => *p = p.map(|v| v * 0.5),
                            _ => {}
                        }
                    }
                    img
                };
                let (a, b) = (make(0.0), make(3.0));
                let (wu, hu) = (w as usize, h as usize);
                let mut f = uniform(wu, hu, [2.5, -1.5]);
                for (i, v) in f.fw.iter_mut().enumerate() {
                    if i % 3 == 0 {
                        *v = [1e6, f32::NAN];
                    }
                }
                for t in [0.25, 0.5, 0.75] {
                    let out = cel_synth(&a, &b, &f, t, &opts);
                    assert_eq!((out.width, out.height), (w, h));
                    assert!(out.data.iter().all(|p| p.iter().all(|v| v.is_finite())), "{w}x{h} kind {kind} t {t}");
                }
            }
        }
    }

    /// The Cel Synth identity moves with each of its parts (the line layer's
    /// and the palette's versions and the line map / quantiser settings were in no key).
    #[test]
    fn the_cel_synth_identity_holds_every_part() {
        let parts = [
            u64::from(CEL_SYNTH_VERSION),
            u64::from(line_layer::LINE_LAYER_VERSION),
            u64::from(palette::PALETTE_VERSION),
            crate::segments::CelOpts::default().hash(),
        ];
        assert_eq!(cel_synth_identity(), identity_of(parts));
        for k in 0..4 {
            let mut p = parts;
            p[k] += 1;
            assert_ne!(identity_of(p), cel_synth_identity(), "part {k}");
        }
    }
}

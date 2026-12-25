//! The structure image flow is computed on (FLOW §4.1 item 1, luma part).
//!
//! Channel order is fixed: luma, gradient, then lines and segments. A channel whose weight
//! is 0 is left out (so the default structure image is luma only), and [`StructureOpts::weights`]
//! lists the weights of the channels present, in that order.
//!
//! Channel 2 is the soft line map ([`crate::lines`]) blurred by
//! [`LINE_CHANNEL_BLUR`], channel 3 the segment-id gradient (1 where a pixel's 4-neighbour has
//! another segment label, [`crate::segments`]; line pixels count as a label of their own), both
//! with [`CelOpts::default`]. They are 0 by default (existing flows don't change: an option at 0
//! is left out of the key as well); **Tracking Prep** ([`Prep`]) sets them. Measured on the
//! retime bench's synthetic set (1250 Written): the line channel at weight 0.3 lowers the refined
//! flow's EPE 4.30 → 4.11 px; the segment-id gradient raised it at every weight tried (0.1-0.5:
//! 4.33-4.49), so Tracking Prep ▸ Lines leaves it off (the channel stays for the later steps).
//!
//! **Tracking Prep ▸ Contrast** (live action): channel 0 is the luma's local
//! contrast normalisation instead of the luma ([`StructureOpts::contrast`], [`contrast_normalise`]),
//! so low-contrast texture (a dim wall, a face in shadow) weighs as much in DIS as a bright edge.
//! The GPU flow uploads the structure image the CPU makes here, so both backends see the same.

use std::hash::{Hash, Hasher};

use effectcraft_raster::Image;
use effectcraft_track::Plane;

use crate::segments::{CelOpts, LINE};

/// σ (px) of the Gaussian on the line map in structure channel 2 (part of the key
/// when the channel is on).
pub const LINE_CHANNEL_BLUR: f32 = 1.5;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct StructureOpts {
    /// Weight of channel 0, BT.709 luma of straight colour.
    pub luma: f32,
    /// Weight of the contrast-normalised gradient magnitude (0 = channel left out).
    pub gradient: f32,
    /// Weight of the soft line map (channel 2; 0 = left out).
    #[serde(default)]
    pub lines: f32,
    /// Weight of the segment-id gradient (channel 3; 0 = left out).
    #[serde(default)]
    pub segments: f32,
    /// σ (px) of the window channel 0's local contrast normalisation uses (0 = off:
    /// plain luma; [`contrast_normalise`]). In the key only when on.
    #[serde(default)]
    pub contrast: f32,
    /// twixtor-warp3 — blend weight (`0..=1`) of local-contrast normalisation vs plain luma
    /// in channel 0 (`1.0` = pure local contrast). Default `0.70` preserves coarse pyramid signal
    /// for large motions while balancing shadows and local light changes.
    #[serde(default = "default_contrast_mix")]
    pub contrast_mix: f32,
}

fn default_contrast_mix() -> f32 {
    1.0
}

impl Default for StructureOpts {
    fn default() -> Self {
        StructureOpts { luma: 1.0, gradient: 0.0, lines: 0.0, segments: 0.0, contrast: CONTRAST_SIGMA, contrast_mix: DEFAULT_CONTRAST_MIX }
    }
}

/// Tracking Prep ▸ Contrast's window σ (px at the working size).
pub const CONTRAST_SIGMA: f32 = 6.0;

/// twixtor-warp3 — share of local-contrast normalisation mixed with luma by default (`0.50`
/// preserves 50% low-frequency luma so coarse pyramid levels keep tracking large shifts).
pub const DEFAULT_CONTRAST_MIX: f32 = 0.50;

/// The noise floor (luma, 0..1) of the local standard deviation in
/// [`contrast_normalise`]: a flat patch's grain isn't stretched into texture.
pub const CONTRAST_FLOOR: f32 = 0.01;

/// Flow Retime's **Tracking Prep** (FLOW §2): what the structure image adds to
/// luma. Flow input only, never output pixels. the kind of a [`Prep`] (which also
/// carries Motion Sensitivity); the order is the index flow keys and the warp index use.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PrepKind {
    /// Luma only (the flow in earlier versions).
    #[default]
    None,
    /// + the gradient channel (weight 1): inverted line art, painted edges.
    Edge,
    /// + the line map (weight 0.3; the segment-id gradient measured worse and stays off).
    Lines,
    /// [`Prep::None`], [`Prep::Edge`], [`Prep::Lines`] with segment matching on:
    /// the segment anchors seed DIS (`FlowOpts::prepped`; Flow Retime's Segment Anchors). Not in
    /// the Tracking Prep popup: [`Prep::with_anchors`] makes them.
    NoneAnchored,
    EdgeAnchored,
    LinesAnchored,
    /// Channel 0 is the luma's local contrast normalisation (live action:
    /// [`StructureOpts::contrast`]); and with segment matching on.
    Contrast,
    ContrastAnchored,
}

/// The flow's input options Flow Retime threads through every flow request: the
/// Tracking Prep kind ([`PrepKind`]: the structure image, Segment Anchors) and **Motion
/// Sensitivity** (`-50..=50`, 0 the default: [`crate::FlowOpts::sensitive`]). A plain kind (the
/// constants `Prep::None` … `Prep::ContrastAnchored`, sensitivity 0) is the prep it was before
/// The same options, the same keys, the same `Debug` text and serde form (a kind's name;
/// serde never carries the sensitivity, which only Flow Retime's parameter sets).
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(from = "PrepKind", into = "PrepKind")]
pub struct Prep {
    kind: PrepKind,
    sensitivity: i8,
}

#[allow(non_upper_case_globals)]
impl Prep {
    pub const None: Prep = Prep::of(PrepKind::None);
    pub const Edge: Prep = Prep::of(PrepKind::Edge);
    pub const Lines: Prep = Prep::of(PrepKind::Lines);
    pub const NoneAnchored: Prep = Prep::of(PrepKind::NoneAnchored);
    pub const EdgeAnchored: Prep = Prep::of(PrepKind::EdgeAnchored);
    pub const LinesAnchored: Prep = Prep::of(PrepKind::LinesAnchored);
    pub const Contrast: Prep = Prep::of(PrepKind::Contrast);
    pub const ContrastAnchored: Prep = Prep::of(PrepKind::ContrastAnchored);
}

/// The most Motion Sensitivity moves from its default either way.
pub const SENSITIVITY_RANGE: i8 = 50;

impl Prep {
    /// Kind `kind` at the default Motion Sensitivity.
    pub const fn of(kind: PrepKind) -> Prep {
        Prep { kind, sensitivity: 0 }
    }

    /// The Tracking Prep kind.
    pub fn kind(self) -> PrepKind {
        self.kind
    }

    /// The kind's index (`PrepKind` order: what flow keys and the warp index hold).
    pub fn index(self) -> u8 {
        self.kind as u8
    }

    /// Motion Sensitivity, `-50..=50` (0: the default).
    pub fn sensitivity(self) -> i8 {
        self.sensitivity
    }

    /// This prep at Motion Sensitivity `s` (clamped to `±SENSITIVITY_RANGE`).
    pub fn with_sensitivity(self, s: i8) -> Prep {
        Prep { sensitivity: s.clamp(-SENSITIVITY_RANGE, SENSITIVITY_RANGE), ..self }
    }

    /// The structure image's part (the anchors dropped; and the
    /// sensitivity: a plain kind, so `p.base() == Prep::Lines` reads as before).
    pub fn base(self) -> Prep {
        Prep::of(match self.kind {
            PrepKind::None | PrepKind::NoneAnchored => PrepKind::None,
            PrepKind::Edge | PrepKind::EdgeAnchored => PrepKind::Edge,
            PrepKind::Lines | PrepKind::LinesAnchored => PrepKind::Lines,
            PrepKind::Contrast | PrepKind::ContrastAnchored => PrepKind::Contrast,
        })
    }

    /// The segment anchors seed the flow.
    pub fn anchored(self) -> bool {
        matches!(self.kind, PrepKind::NoneAnchored | PrepKind::EdgeAnchored | PrepKind::LinesAnchored | PrepKind::ContrastAnchored)
    }

    /// This prep with the segment anchors on or off (its
    /// sensitivity kept).
    pub fn with_anchors(self, on: bool) -> Prep {
        let kind = match (self.base().kind, on) {
            (PrepKind::Edge, true) => PrepKind::EdgeAnchored,
            (PrepKind::Lines, true) => PrepKind::LinesAnchored,
            (PrepKind::Contrast, true) => PrepKind::ContrastAnchored,
            (_, true) => PrepKind::NoneAnchored,
            (base, false) => base,
        };
        Prep { kind, ..self }
    }
}

impl From<PrepKind> for Prep {
    fn from(kind: PrepKind) -> Prep {
        Prep::of(kind)
    }
}

impl From<Prep> for PrepKind {
    fn from(p: Prep) -> PrepKind {
        p.kind
    }
}

/// A plain kind prints as before (`Lines`: the AI depth effects' keys hash this
/// text); a non-default sensitivity adds `~s<n>`.
impl std::fmt::Debug for Prep {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.sensitivity == 0 { write!(f, "{:?}", self.kind) } else { write!(f, "{:?}~s{}", self.kind, self.sensitivity) }
    }
}

impl StructureOpts {
    /// Raw unnormalised luma structure options (no local-contrast normalisation).
    pub fn plain() -> StructureOpts {
        StructureOpts { contrast: 0.0, contrast_mix: 0.0, ..StructureOpts::default() }
    }

    /// The structure image of Tracking Prep `prep` ([`Prep::None`]: the default).
    pub fn prepped(prep: Prep) -> StructureOpts {
        // The anchors don't change the structure image (nor does the
        // sensitivity).
        match prep.base().kind {
            PrepKind::Edge => StructureOpts { gradient: 1.0, ..StructureOpts::default() },
            PrepKind::Lines => StructureOpts { lines: 0.3, ..StructureOpts::default() },
            PrepKind::Contrast => StructureOpts { contrast: CONTRAST_SIGMA, contrast_mix: 1.0, ..StructureOpts::default() },
            _ => StructureOpts::default(),
        }
    }

    /// Every field, in declaration order, as stable bits (the cache-key contract: a new field is
    /// appended here). the line and segment weights, and then the line map's
    /// settings and [`crate::LINE_MAP_VERSION`] (`CelOpts::hash`), are listed only when one of
    /// those channels is on, so the keys of flows without them didn't move.
    pub fn fields(&self) -> Vec<(&'static str, u64)> {
        let mut v = vec![("luma", self.luma.to_bits() as u64), ("gradient", self.gradient.to_bits() as u64)];
        if self.cel_channels() {
            v.push(("lines", self.lines.to_bits() as u64));
            v.push(("segments", self.segments.to_bits() as u64));
            v.push(("cel", CelOpts::default().hash()));
            v.push(("lineBlur", LINE_CHANNEL_BLUR.to_bits() as u64));
        }
        // The contrast normalisation, only when on (keys without it didn't move).
        if self.contrast > 0.0 && self.contrast_mix > 0.0 {
            v.push(("contrast", self.contrast.to_bits() as u64));
            v.push(("contrastFloor", CONTRAST_FLOOR.to_bits() as u64));
            if (self.contrast_mix - 1.0).abs() > 1e-6 {
                v.push(("contrastMix", self.contrast_mix.to_bits() as u64));
            }
        }
        v
    }

    /// The line map or segment channel is on.
    pub fn cel_channels(&self) -> bool {
        self.lines > 0.0 || self.segments > 0.0
    }

    /// Channels the structure image has.
    pub fn channels(&self) -> usize {
        1 + usize::from(self.gradient > 0.0) + usize::from(self.lines > 0.0) + usize::from(self.segments > 0.0)
    }

    /// The weight of each channel present.
    pub fn weights(&self) -> Vec<f32> {
        let mut w = vec![self.luma.max(0.0)];
        for c in [self.gradient, self.lines, self.segments] {
            if c > 0.0 {
                w.push(c);
            }
        }
        w
    }
}

impl Hash for StructureOpts {
    fn hash<H: Hasher>(&self, state: &mut H) {
        for (name, bits) in self.fields() {
            name.hash(state);
            bits.hash(state);
        }
    }
}

/// BT.709 luma of a premultiplied pixel's straight colour (alpha ≤ 0 or non-finite → 0).
pub(crate) fn straight_luma(p: [f32; 4]) -> f32 {
    if p[3].is_nan() || p[3] <= 0.0 || p[3].is_infinite() {
        return 0.0;
    }
    let c = |v: f32| if v.is_finite() { v } else { 0.0 };
    let l = (0.2126 * c(p[0]) + 0.7152 * c(p[1]) + 0.0722 * c(p[2])) / p[3];
    if l.is_finite() { l } else { 0.0 }
}

fn blend_contrast_ch0(luma: &[f32], img: &Image, w: usize, h: usize, opts: &StructureOpts) -> Vec<f32> {
    if opts.contrast <= 0.0 || !opts.contrast.is_finite() || opts.contrast_mix <= 0.0 || img.data.len() != w * h || luma.len() != w * h {
        return luma.to_vec();
    }
    let norm = contrast_normalise(luma, w, h, opts.contrast);
    let mix = opts.contrast_mix.clamp(0.0, 1.0);
    img.data
        .par_iter()
        .zip(luma.par_iter().zip(norm.par_iter()))
        .map(|(px, (&l, &n))| if !px[3].is_finite() || px[3] <= 0.0 { 0.0 } else { (1.0 - mix) * l + mix * n })
        .collect()
}

/// twixtor-warp3 — apply `contrast_mix` blending in-place to channel 0 of `plane` after
/// pairwise illumination normalisation has aligned the luma component.
pub(crate) fn apply_contrast_ch0(plane: &mut Plane, img: &Image, opts: &StructureOpts) {
    if opts.contrast <= 0.0 || !opts.contrast.is_finite() || opts.contrast_mix <= 0.0 {
        return;
    }
    let (w, h, ch) = (plane.w, plane.h, plane.ch);
    if ch == 0 || w * h == 0 || plane.data.len() != w * h * ch || img.data.len() != w * h {
        return;
    }
    let luma: Vec<f32> = (0..w * h).map(|i| plane.data[i * ch]).collect();
    let blended = blend_contrast_ch0(&luma, img, w, h, opts);
    for (i, v) in blended.into_iter().enumerate() {
        plane.data[i * ch] = v;
    }
}

/// The structure image of `img` ([`StructureOpts::channels`] channels).
pub fn structure(img: &Image, opts: &StructureOpts) -> Plane {
    let (w, h) = (img.width as usize, img.height as usize);
    let ch = opts.channels();
    let mut out = Plane::new(w, h, ch);
    if w == 0 || h == 0 || img.data.len() != w * h {
        return out;
    }
    let luma: Vec<f32> = img.data.par_iter().map(|p| straight_luma(*p)).collect();
    let ch0 = blend_contrast_ch0(&luma, img, w, h, opts);
    let grad = if opts.gradient > 0.0 {
        let l = Plane { w, h, ch: 1, data: luma.clone() };
        let (gx, gy) = l.gradients();
        let mag = Plane { w, h, ch: 1, data: gx.data.iter().zip(&gy.data).map(|(a, b)| a.hypot(*b)).collect() };
        let local = mag.gaussian(2.0);
        // Contrast-normalised: the gradient over its neighbourhood's mean, clamped and scaled to 0..1.
        Some(mag.data.iter().zip(&local.data).map(|(m, l)| (m / (l + 0.02)).clamp(0.0, 4.0) * 0.25).collect::<Vec<f32>>())
    } else {
        None
    };
    // Channels 2 and 3 (the line map alone when segments are off).
    let cel_opts = CelOpts::default();
    let (soft, seg) = if opts.segments > 0.0 {
        let c = crate::segments::cel(img, &cel_opts);
        (Some(c.lines.soft), Some(label_edges(&c.segments.labels, w, h)))
    } else if opts.lines > 0.0 {
        (Some(crate::lines::line_map_luma(&luma, w, h, &cel_opts.lines).soft), None)
    } else {
        (None, None)
    };
    // The line channel is the soft map blurred (a wider basin for DIS than 1-3 px strokes).
    let soft = soft.filter(|_| opts.lines > 0.0).map(|sf| Plane { w, h, ch: 1, data: sf }.gaussian(f64::from(LINE_CHANNEL_BLUR)).data);
    let extra: Vec<&Vec<f32>> = [grad.as_ref(), soft.as_ref(), seg.as_ref()].into_iter().flatten().collect();
    for i in 0..w * h {
        out.data[i * ch] = ch0[i];
        for (k, c) in extra.iter().enumerate() {
            if let Some(v) = c.get(i) {
                out.data[i * ch + 1 + k] = *v;
            }
        }
    }
    out
}

/// `luma` (`w × h`) normalised to its local contrast: `0.5 + (l − μ) / (4 (σ_l +
/// CONTRAST_FLOOR))`, clamped to 0..1, with μ and σ_l the Gaussian (σ `sigma` px) mean and standard
/// deviation around each pixel. Deterministic (separable blurs, every pixel by index); a malformed
/// size gives the luma back.
pub fn contrast_normalise(luma: &[f32], w: usize, h: usize, sigma: f32) -> Vec<f32> {
    if luma.len() != w * h || w == 0 || h == 0 || sigma.is_nan() || sigma <= 0.0 {
        return luma.to_vec();
    }
    if w * h <= 1 {
        return vec![0.5; w * h];
    }
    let plane = |data: Vec<f32>| Plane { w, h, ch: 1, data };
    let mean = plane(luma.to_vec()).gaussian(f64::from(sigma)).data;
    let sq = plane(luma.iter().map(|l| l * l).collect()).gaussian(f64::from(sigma)).data;
    luma.par_iter()
        .zip(mean.par_iter().zip(sq.par_iter()))
        .map(|(l, (m, q))| {
            if (l - m).abs() < 1e-6 {
                return 0.5;
            }
            let sd = (q - m * m).max(0.0).sqrt();
            let v = 0.5 + (l - m) / (4.0 * (sd + CONTRAST_FLOOR));
            if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.5 }
        })
        .collect()
}

/// 1 where a pixel's 4-neighbour has another label ([`LINE`] counts as one), else 0.
pub fn label_edges(labels: &[u32], w: usize, h: usize) -> Vec<f32> {
    if labels.len() != w * h {
        return vec![0.0; w * h];
    }
    (0..w * h)
        .into_par_iter()
        .map(|i| {
            let (x, y, l) = (i % w, i / w, labels[i]);
            let differs =
                (x > 0 && labels[i - 1] != l) || (x + 1 < w && labels[i + 1] != l) || (y > 0 && labels[i - w] != l) || (y + 1 < h && labels[i + w] != l);
            if differs { 1.0 } else { 0.0 }
        })
        .collect()
}

/// The [`LINE`] label (for callers of [`label_edges`]).
pub const LINE_LABEL: u32 = LINE;

#[cfg(test)]
mod tests {
    use super::*;

    fn picture(alpha: f32) -> Image {
        let mut img = Image::new(16, 8);
        for y in 0..8u32 {
            for x in 0..16u32 {
                let c = [x as f32 / 16.0, y as f32 / 8.0, 0.5];
                img.set(x, y, [c[0] * alpha, c[1] * alpha, c[2] * alpha, alpha]);
            }
        }
        img
    }

    /// The same picture straight (opaque) and premultiplied at 40 % alpha: one structure image.
    #[test]
    fn premultiplied_and_straight_give_the_same_structure() {
        for opts in [StructureOpts::default(), StructureOpts { luma: 1.0, gradient: 0.5, ..StructureOpts::default() }] {
            let a = structure(&picture(1.0), &opts);
            let b = structure(&picture(0.4), &opts);
            assert_eq!(a.ch, opts.channels());
            assert_eq!(a.data.len(), 16 * 8 * opts.channels());
            for (x, y) in a.data.iter().zip(&b.data) {
                assert!((x - y).abs() < 1e-5, "{x} vs {y}");
            }
        }
        let t = structure(&Image::new(4, 4), &StructureOpts::default());
        assert!(t.data.iter().all(|v| *v == 0.0), "alpha 0 → 0");
        let mut bad = picture(1.0);
        bad.data[3] = [f32::NAN, f32::INFINITY, 0.0, 1.0];
        assert!(structure(&bad, &StructureOpts::default()).data.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn options_hash_by_field() {
        use std::collections::hash_map::DefaultHasher;
        let h = |o: &StructureOpts| {
            let mut s = DefaultHasher::new();
            o.hash(&mut s);
            s.finish()
        };
        let d = StructureOpts::default();
        assert_eq!(h(&d), h(&StructureOpts::default()));
        assert_ne!(h(&d), h(&StructureOpts { gradient: 0.1, ..d }));
        assert_eq!(d.weights(), [1.0]);
        assert_eq!(StructureOpts { gradient: 0.5, ..d }.weights(), [1.0, 0.5]);
        // Plain has no extra fields, default includes local contrast
        assert_eq!(StructureOpts::plain().fields().len(), 2, "channels at 0 stay out of the key");
        assert_eq!(d.fields().len(), 5, "default includes contrast sigma, floor, and mix");
        let preps = [Prep::None, Prep::Edge, Prep::Lines, Prep::Contrast].map(StructureOpts::prepped);
        assert_eq!(preps[0], d);
        assert_eq!(preps[2].weights(), [1.0, 0.3]);
        assert_eq!(preps[2].channels(), 2);
        assert_eq!(StructureOpts { gradient: 1.0, lines: 1.0, segments: 0.5, ..d }.weights(), [1.0, 1.0, 1.0, 0.5]);
        let mut hs: Vec<u64> = preps.iter().map(h).collect();
        hs.sort_unstable();
        hs.dedup();
        assert_eq!(hs.len(), 4);
        assert_ne!(h(&StructureOpts { lines: 1.0, ..d }), h(&StructureOpts { segments: 1.0, ..d }));
    }

    /// Channels 2 and 3 of a cel: the line map's soft values on the outlines, the
    /// segment-id gradient on the borders of segments and lines; luma unchanged.
    #[test]
    fn line_and_segment_channels() {
        let (img, cov) = crate::lines::tests::cel(160, 120, 2.5, |_, _| [0.92, 0.9, 0.85]);
        let lum = structure(&img, &StructureOpts::default());
        let s = structure(&img, &StructureOpts { lines: 1.0, segments: 0.5, ..StructureOpts::default() });
        assert_eq!(s.ch, 3);
        let n = 160 * 120;
        for i in 0..n {
            assert_eq!(s.data[i * 3], lum.data[i], "luma unchanged");
        }
        // The blurred line map peaks on the ink.
        let ink: Vec<usize> = (0..n).filter(|i| cov[*i] >= 0.5).collect();
        let on_ink = ink.iter().map(|i| s.data[i * 3 + 1]).sum::<f32>() / ink.len() as f32;
        let off = (0..n).filter(|i| cov[*i] == 0.0).map(|i| s.data[i * 3 + 1]).sum::<f32>() / (n - ink.len()) as f32;
        assert!(on_ink > 0.4 && off < 0.05, "mean on the ink {on_ink}, elsewhere {off}");
        // Segment borders lie on and next to the lines; flat interiors are 0.
        assert!((0..n).all(|i| s.data[i * 3 + 2] == 0.0 || s.data[i * 3 + 2] == 1.0));
        assert_eq!(s.data[(60 * 160 + 2) * 3 + 2], 0.0, "inside the background");
        let only_lines = structure(&img, &StructureOpts { lines: 1.0, ..StructureOpts::default() });
        assert_eq!(only_lines.ch, 2);
        for i in 0..n {
            assert_eq!(only_lines.data[i * 2 + 1], s.data[i * 3 + 1], "one line map either way");
        }
        let edge = structure(&img, &StructureOpts::prepped(Prep::Edge));
        assert_eq!(edge.ch, 2);
        // Degenerate.
        assert_eq!(structure(&Image::new(0, 0), &StructureOpts::prepped(Prep::Lines)).data.len(), 0);
        let tiny = structure(&Image::filled(1, 1, [0.5, 0.5, 0.5, 1.0]), &StructureOpts { lines: 1.0, segments: 0.5, ..StructureOpts::default() });
        assert_eq!(tiny.data, vec![0.5, 0.0, 0.0]);
    }
}

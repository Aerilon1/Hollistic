//! The frame engine's restoration as layer effects.
//!
//! - **AI Restore** (`ec.ai.restore`): a restoration model (denoise, deblock, deblur, …) on the
//!   layer, run by whatever the app installed with [`set_restorer`] (the desktop app and the CLI:
//!   the ML worker through `effectcraft-aibridge`). Footage layers aren't in the renderer's layer
//!   cache, so results are kept in a process-wide content cache ([`cached`]): the same pixels
//!   with the same model and settings never run the model twice. Without a restorer, or when it
//!   fails, the layer passes through (not cached).
//! - Three weight-free filters, CPU and GPU (`effectcraft-gpu` `fx_ai_filters`), also used as
//!   restoration steps of Interpret Footage ▸ AI Processing ([`run_filter`], [`FILTERS`]):
//!   - **CAS Sharpen** (`ec.ai.sharpen`): contrast-adaptive sharpening (the published AMD
//!     FidelityFX CAS filter): per channel, a negative-lobed cross kernel whose weight follows
//!     how much headroom the 3×3 neighbourhood leaves, so flat and already-contrasty areas are
//!     left alone and nothing rings.
//!   - **Line Darken** (`ec.ai.linedarken`): darkens dark lines on bright ground (the classic
//!     animation line darkener): a 3×3 grey closing (max, then min) estimates the ground; where the
//!     pixel is darker than it by more than Threshold, the difference is added again × Strength;
//!     Thinning blends towards a version on the dilated ground, which narrows the lines.
//!   - **Line Thin** (`ec.ai.linethin`): narrows dark lines by warping: the darkness above its
//!     local mean (a box of Line Width) is smoothed and each pixel samples against its gradient,
//!     so the edges of a line take the ground's colour and its core stays.
//!
//! Lines are found on the luma of the layer composited over white (transparent pixels count as
//! ground); colour is changed on straight (unpremultiplied) values and alpha is kept.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::{Arc, Mutex, OnceLock, PoisonError, RwLock};

use effectcraft_keyframe::Value;
use effectcraft_raster::{Image, Px};
use rayon::prelude::*;

use crate::util::{premul, unpremul};
use crate::{Buf, EffectCtx, EffectSpec, ParamUi, Params, num, p, popup, slider};

pub const RESTORE_ID: &str = "ec.ai.restore";
pub const SHARPEN_ID: &str = "ec.ai.sharpen";
pub const LINE_DARKEN_ID: &str = "ec.ai.linedarken";
pub const LINE_THIN_ID: &str = "ec.ai.linethin";

/// The restoration models AI Restore offers: (model, label), the ML worker's offered `restore`
/// models in their order (`effectcraft_ml_protocol::OFFERED_RESTORE_MODELS`). the
/// models without weights left the popup (hidden entries: the worker still knows them); a saved
/// instance on one opens on the default ([`label_alias`], [`old_model_index`]); Restormer's
/// defocus deblur appended.
pub const MODELS: &[(&str, &str)] = &[
    ("scunet", "Denoise (SCUNet)"),
    ("deh264_real", "H.264 artefacts (RealPLKSR)"),
    ("deh264_span", "H.264 artefacts (SPAN)"),
    ("dehalo", "Dehalo"),
    ("restormer_defocus", "Deblur, out of focus · Best (Restormer)"),
    // Appended (the popup stores indices); its label is the earlier one, so an old
    // save on HurrDeblur opens on HurrDeblur again.
    ("hurrdeblur", "Deblur (HurrDeblur)"),
];

/// The Model popup in earlier versions. A look stores the index without its label, so
/// `effectcraft-looks` reads a look made then through this list.
pub const OLD_MODEL_OPTIONS: [&str; 11] = [
    "Denoise (SCUNet)",
    "Deblock (DRUNet)",
    "Deblur (NAFNet)",
    "JPEG artefacts (RealPLKSR)",
    "Anime clean-up (Anime1080Fixer)",
    "Anime artefacts (GateR v3)",
    "Deband (deepDeband)",
    "H.264 artefacts (RealPLKSR)",
    "H.264 artefacts (SPAN)",
    "Deblur (HurrDeblur)",
    "Dehalo",
];

/// The new label of a saved Model option `label` of effect `fx`'s parameter `pid`:
/// a retired model's label (one no longer in [`MODELS`]) opens on the default (the first model),
/// with one log line; `None`: unchanged.
pub fn label_alias(fx: &str, pid: &str, label: &str) -> Option<&'static str> {
    if fx != RESTORE_ID || pid != "model" || !OLD_MODEL_OPTIONS.contains(&label) || MODELS.iter().any(|m| m.1 == label) {
        return None;
    }
    let default = MODELS.first().map(|m| m.1)?;
    log::info!("AI Restore: the model \"{label}\" is no longer offered; the instance uses \"{default}\"");
    Some(default)
}

/// The Model index today of index `i` of [`OLD_MODEL_OPTIONS`]: a kept
/// model's new index; a retired one or an index past the old list: 0 (the default).
pub fn old_model_index(i: u32) -> u32 {
    let Some(label) = usize::try_from(i).ok().and_then(|i| OLD_MODEL_OPTIONS.get(i)) else { return 0 };
    MODELS.iter().position(|m| m.1 == *label).and_then(|k| u32::try_from(k).ok()).unwrap_or(0)
}

/// The weight-free restoration steps of Interpret Footage ▸ AI Processing: (method, label);
/// [`run_filter`] runs them.
pub const FILTERS: &[(&str, &str)] = &[("cas", "Sharpen (CAS)"), ("linedarken", "Darken lines"), ("linethin", "Thin lines")];

pub fn specs() -> Vec<EffectSpec> {
    let labels: Vec<&str> = MODELS.iter().map(|(_, l)| *l).collect();
    vec![
        EffectSpec {
            id: RESTORE_ID,
            name: "AI Restore",
            category: "AI",
            params: vec![
                p("model", "Model", Value::Enum(0), popup(&labels)),
                // hidden: DRUNet left the popup (kept for old projects' values).
                p("strength", "Strength (DRUNet)", num(15.0 / 255.0 * 100.0), ParamUi::Hidden),
            ],
            render: restore,
            gpu: false,
            float: true,
        },
        EffectSpec {
            id: SHARPEN_ID,
            name: "CAS Sharpen",
            category: "AI",
            params: vec![p("sharpness", "Sharpness", num(50.0), slider(0.0, 100.0, 0.0, 100.0, 1))],
            render: sharpen,
            gpu: false,
            float: true,
        },
        EffectSpec {
            id: LINE_DARKEN_ID,
            name: "Line Darken",
            category: "AI",
            params: vec![
                p("strength", "Strength", num(48.0), slider(0.0, 256.0, 0.0, 256.0, 0)),
                p("lumaCap", "Luma Cap", num(191.0), slider(0.0, 255.0, 0.0, 255.0, 0)),
                p("threshold", "Threshold", num(4.0), slider(0.0, 255.0, 0.0, 64.0, 0)),
                p("thinning", "Thinning", num(0.0), slider(0.0, 256.0, 0.0, 256.0, 0)),
            ],
            render: line_darken_fx,
            gpu: false,
            float: true,
        },
        EffectSpec {
            id: LINE_THIN_ID,
            name: "Line Thin",
            category: "AI",
            params: vec![
                p("strength", "Strength", num(50.0), slider(0.0, 100.0, 0.0, 100.0, 1)),
                p("lineWidth", "Line Width", num(2.0), slider(1.0, 8.0, 1.0, 8.0, 0)),
            ],
            render: line_thin_fx,
            gpu: false,
            float: true,
        },
    ]
}

// ---------------------------------------------------------------- shared helpers

/// Rec. 709 luma of `p` (premultiplied) composited over white: transparent pixels are ground.
#[inline]
pub fn luma_on_white(p: Px) -> f32 {
    let y = 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
    y + (1.0 - p[3].clamp(0.0, 1.0))
}

/// One value per pixel.
#[derive(Clone, Debug, PartialEq)]
pub struct Plane {
    pub w: usize,
    pub h: usize,
    pub v: Vec<f32>,
}

impl Plane {
    fn of(img: &Image, f: impl Fn(Px) -> f32 + Sync) -> Plane {
        Plane { w: img.width as usize, h: img.height as usize, v: img.data.par_iter().map(|p| f(*p)).collect() }
    }

    /// The value at `(x, y)`, clamped to the edge.
    #[inline]
    pub fn at(&self, x: i64, y: i64) -> f32 {
        let xi = x.clamp(0, self.w as i64 - 1) as usize;
        let yi = y.clamp(0, self.h as i64 - 1) as usize;
        self.v.get(yi * self.w + xi).copied().unwrap_or(0.0)
    }

    fn map(&self, f: impl Fn(i64, i64) -> f32 + Sync) -> Plane {
        let w = self.w;
        let mut v = vec![0.0; self.v.len()];
        v.par_chunks_mut(w.max(1)).enumerate().for_each(|(y, row)| {
            for (x, o) in row.iter_mut().enumerate() {
                *o = f(x as i64, y as i64);
            }
        });
        Plane { w, h: self.h, v }
    }

    /// 3×3 maximum (`max`) or minimum, clamped to the edge, rows first then columns (the GPU's
    /// order).
    fn extreme3(&self, max: bool) -> Plane {
        let pick = |a: f32, b: f32| if max { a.max(b) } else { a.min(b) };
        self.map(|x, y| {
            let mut m = self.at(x - 1, y - 1);
            for (dx, dy) in [(0, -1), (1, -1), (-1, 0), (0, 0), (1, 0), (-1, 1), (0, 1), (1, 1)] {
                m = pick(m, self.at(x + dx, y + dy));
            }
            m
        })
    }
}

/// A frame's pixel at `(x, y)` clamped to the edge.
#[inline]
fn px(img: &Image, x: i64, y: i64) -> Px {
    let xi = x.clamp(0, img.width as i64 - 1) as usize;
    let yi = y.clamp(0, img.height as i64 - 1) as usize;
    img.data.get(yi * img.width as usize + xi).copied().unwrap_or([0.0; 4])
}

/// Bilinear sample of `img` at `(x, y)` (pixel centres at +0.5), clamped to the edge.
#[inline]
pub fn sample_clamped(img: &Image, x: f32, y: f32) -> Px {
    let fx = x - 0.5;
    let fy = y - 0.5;
    let x0 = fx.floor();
    let y0 = fy.floor();
    let tx = fx - x0;
    let ty = fy - y0;
    let (xi, yi) = (x0 as i64, y0 as i64);
    let a = px(img, xi, yi);
    let b = px(img, xi.saturating_add(1), yi);
    let c = px(img, xi, yi.saturating_add(1));
    let d = px(img, xi.saturating_add(1), yi.saturating_add(1));
    let mut o = [0.0; 4];
    for k in 0..4 {
        let top = a[k] + (b[k] - a[k]) * tx;
        let bottom = c[k] + (d[k] - c[k]) * tx;
        o[k] = top + (bottom - top) * ty;
    }
    o
}

// ---------------------------------------------------------------- CAS

/// CAS's peak weight for `sharpness` 0..1 (`-1 / lerp(8, 5, s)`).
pub fn cas_peak(sharpness: f32) -> f32 {
    -1.0 / (8.0 - 3.0 * sharpness.clamp(0.0, 1.0))
}

/// One channel of CAS: the 3×3 neighbourhood `n` (row-major, `n[4]` the centre).
#[inline]
pub fn cas_channel(n: [f32; 9], peak: f32) -> f32 {
    let [a, b, c, d, e, f, g, h, i] = n;
    let mn = b.min(d).min(e).min(f).min(h);
    let mn2 = mn.min(a).min(c).min(g).min(i);
    let mx = b.max(d).max(e).max(f).max(h);
    let mx2 = mx.max(a).max(c).max(g).max(i);
    let (mn, mx) = (mn + mn2, mx + mx2);
    let amp = if mx > 0.0 { (mn.min(2.0 - mx) / mx).clamp(0.0, 1.0).sqrt() } else { 0.0 };
    let w = amp * peak;
    let out = (b * w + d * w + f * w + h * w + e) / (1.0 + 4.0 * w);
    out.max(0.0)
}

/// CAS Sharpen on `img` (premultiplied), `sharpness` 0..1.
pub fn cas(img: &Image, sharpness: f32) -> Image {
    let peak = cas_peak(sharpness);
    let st: Vec<Px> = img.data.par_iter().map(|p| straight(*p)).collect();
    let src = Image { width: img.width, height: img.height, data: st };
    let mut out = img.clone();
    let w = img.width as usize;
    out.data.par_chunks_mut(w.max(1)).enumerate().for_each(|(y, row)| {
        let y = y as i64;
        for (x, o) in row.iter_mut().enumerate() {
            let x = x as i64;
            let n: [Px; 9] = [
                px(&src, x - 1, y - 1),
                px(&src, x, y - 1),
                px(&src, x + 1, y - 1),
                px(&src, x - 1, y),
                px(&src, x, y),
                px(&src, x + 1, y),
                px(&src, x - 1, y + 1),
                px(&src, x, y + 1),
                px(&src, x + 1, y + 1),
            ];
            let ch = |k: usize| cas_channel(n.map(|q| q[k]), peak);
            let a = o[3];
            *o = premul([ch(0), ch(1), ch(2)], a);
        }
    });
    out
}

/// Straight colour with alpha (`[r, g, b, a]`).
#[inline]
fn straight(p: Px) -> Px {
    let (c, a) = unpremul(p);
    [c[0], c[1], c[2], a]
}

// ---------------------------------------------------------------- Line Darken

/// Line Darken's settings in the classic filter's 8-bit units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LineDarken {
    /// 0..256 (128 = the difference added once more).
    pub strength: f32,
    /// Ground brighter than this (0..255) counts as this.
    pub luma_cap: f32,
    /// Pixels at most this much darker than the ground (0..255) are left alone.
    pub threshold: f32,
    /// 0..256: how much the lines narrow (0 = off).
    pub thinning: f32,
}

impl Default for LineDarken {
    fn default() -> Self {
        LineDarken { strength: 48.0, luma_cap: 191.0, threshold: 4.0, thinning: 0.0 }
    }
}

impl LineDarken {
    /// The per-pixel constants (the GPU kernels get the same values): strength / 128, luma cap
    /// and threshold / 255, thinning / 16.
    pub fn consts(&self) -> [f32; 4] {
        [self.strength / 128.0, self.luma_cap / 255.0, self.threshold / 255.0, self.thinning / 16.0]
    }
}

/// Line Darken's per-pixel step ([`LineDarken::consts`] `k`): luma `y`, its closing `exin`,
/// dilation `ymax` and the blurred thinning mask `mask` (ignored without thinning) → the new luma.
#[inline]
pub fn line_darken_luma(k: [f32; 4], y: f32, exin: f32, ymax: f32, mask: f32) -> f32 {
    let diff = line_darken_diff(k, y, exin);
    let thick = y + diff * k[0];
    if k[3] <= 0.0 {
        return thick;
    }
    let thin = ymax + diff * (k[0] + 1.0);
    thin + (thick - thin) * mask
}

/// How much darker than its (capped) ground `exin` the pixel `y` is (≤ 0; 0 within Threshold).
#[inline]
pub fn line_darken_diff(k: [f32; 4], y: f32, exin: f32) -> f32 {
    let capped = exin.min(k[1]);
    if capped > y + k[2] { y - capped } else { 0.0 }
}

/// The thinning mask before its 3×3 blur: 1 off the lines, towards 0 on strong ones.
#[inline]
pub fn line_darken_mask(k: [f32; 4], y: f32, exin: f32) -> f32 {
    (1.0 + line_darken_diff(k, y, exin) * k[3]).clamp(0.0, 1.0)
}

/// 1/9 as the CPU and the GPU kernels write it.
pub const NINTH: f32 = 0.111_111_11;

/// 3×3 mean, clamped to the edge (the GPU's order: rows top to bottom, left to right).
fn box3(p: &Plane) -> Plane {
    p.map(|x, y| {
        let mut s = 0.0;
        for dy in -1..=1 {
            for dx in -1..=1 {
                s += p.at(x + dx, y + dy);
            }
        }
        s * NINTH
    })
}

/// Line Darken on `img` (premultiplied).
pub fn line_darken(img: &Image, s: &LineDarken) -> Image {
    if img.is_empty() {
        return img.clone();
    }
    let k = s.consts();
    let y = Plane::of(img, luma_on_white);
    let ymax = y.extreme3(true);
    let exin = ymax.extreme3(false);
    let mask = if s.thinning > 0.0 {
        let m0 = Plane { w: y.w, h: y.h, v: y.v.par_iter().zip(&exin.v).map(|(yv, e)| line_darken_mask(k, *yv, *e)).collect() };
        Some(box3(&m0))
    } else {
        None
    };
    let mut out = img.clone();
    out.data.par_iter_mut().enumerate().for_each(|(i, o)| {
        let (yv, e, ym) = (y.v[i], exin.v[i], ymax.v[i]);
        let m = mask.as_ref().map_or(1.0, |m| m.v[i]);
        let d = line_darken_luma(k, yv, e, ym, m) - yv;
        if d != 0.0 {
            let (c, a) = unpremul(*o);
            *o = premul([(c[0] + d).max(0.0), (c[1] + d).max(0.0), (c[2] + d).max(0.0)], a);
        }
    });
    out
}

// ---------------------------------------------------------------- Line Thin

/// Pixels a line pixel moves per unit of darkness gradient at Strength 100.
pub const THIN_GAIN: f32 = 6.0;

/// Line Thin's displacement gain for Strength `strength` (0..100; the GPU kernels get the same
/// value).
pub fn thin_gain(strength: f32) -> f32 {
    strength.clamp(0.0, 100.0) / 100.0 * THIN_GAIN
}

/// Line Thin's gain on a buffer at `scale` (the GPU kernels get the same
/// value). A line's edge is as steep in buffer pixels at any resolution, so the displacement
/// (buffer pixels) follows the scale: a half-resolution preview thins lines as much as the full
/// render instead of twice as much.
pub fn thin_gain_at(strength: f32, scale: f64) -> f32 {
    thin_gain(strength) * scale.max(0.0) as f32
}

/// Line Thin's window radius in buffer pixels for Line Width `width` at buffer `scale`.
pub fn thin_radius(width: f64, scale: f64) -> usize {
    (width.clamp(1.0, 8.0) * scale).round().clamp(1.0, 16.0) as usize
}

/// `1 / (2r + 1)` (the GPU kernels get the same value).
pub fn box_inv(r: usize) -> f32 {
    1.0 / (2 * r + 1) as f32
}

/// Mean over a `2r + 1` run along x (`horizontal`) or y, clamped to the edge, summed in order.
fn box_line(p: &Plane, r: usize, horizontal: bool) -> Plane {
    let inv = box_inv(r);
    let r = r as i64;
    p.map(|x, y| {
        let mut s = 0.0;
        for k in -r..=r {
            s += if horizontal { p.at(x + k, y) } else { p.at(x, y + k) };
        }
        s * inv
    })
}

/// The smoothed darkness excess Line Thin follows: `max(0, L − mean(L))` (L = 1 − luma over
/// white, the mean over a `2r + 1` box) under a 3×3 binomial blur.
pub fn thin_field(img: &Image, r: usize) -> Plane {
    let l = Plane::of(img, |q| 1.0 - luma_on_white(q));
    let m = box_line(&box_line(&l, r, true), r, false);
    let d = Plane { w: l.w, h: l.h, v: l.v.iter().zip(&m.v).map(|(a, b)| (a - b).max(0.0)).collect() };
    d.map(|x, y| {
        let k = [1.0f32, 2.0, 1.0];
        let mut s = 0.0;
        for (j, ky) in k.iter().enumerate() {
            for (i, kx) in k.iter().enumerate() {
                s += d.at(x + i as i64 - 1, y + j as i64 - 1) * kx * ky;
            }
        }
        s / 16.0
    })
}

/// Line Thin's displacement at `(x, y)` of `field` for gain `k` (Strength / 100 × [`THIN_GAIN`]),
/// limited to `r` pixels.
#[inline]
pub fn thin_offset(field: &Plane, x: i64, y: i64, k: f32, r: f32) -> (f32, f32) {
    let gx = (field.at(x + 1, y) - field.at(x - 1, y)) * 0.5;
    let gy = (field.at(x, y + 1) - field.at(x, y - 1)) * 0.5;
    ((-k * gx).clamp(-r, r), (-k * gy).clamp(-r, r))
}

/// Line Thin on `img` (premultiplied): Strength 0..100, window radius `r` (buffer pixels).
pub fn line_thin(img: &Image, strength: f32, r: usize) -> Image {
    line_thin_gain(img, thin_gain(strength), r)
}

/// [`line_thin`] with displacement gain `k` ([`thin_gain_at`]).
pub fn line_thin_gain(img: &Image, k: f32, r: usize) -> Image {
    if img.is_empty() || k <= 0.0 {
        return img.clone();
    }
    let field = thin_field(img, r);
    let mut out = img.clone();
    let w = img.width as usize;
    out.data.par_chunks_mut(w.max(1)).enumerate().for_each(|(y, row)| {
        for (x, o) in row.iter_mut().enumerate() {
            let (dx, dy) = thin_offset(&field, x as i64, y as i64, k, r as f32);
            *o = sample_clamped(img, x as f32 + 0.5 + dx, y as f32 + 0.5 + dy);
        }
    });
    out
}

// ---------------------------------------------------------------- effects

fn sharpen(ctx: &EffectCtx, mut b: Buf) -> Buf {
    let s = ctx.params.f("sharpness") as f32 / 100.0;
    b.img = cas(&b.img, s);
    b
}

/// Line Darken's settings from an effect's parameters.
pub fn line_darken_settings(pr: &Params) -> LineDarken {
    LineDarken {
        strength: pr.f("strength").clamp(0.0, 256.0) as f32,
        luma_cap: pr.f("lumaCap").clamp(0.0, 255.0) as f32,
        threshold: pr.f("threshold").clamp(0.0, 255.0) as f32,
        thinning: pr.f("thinning").clamp(0.0, 256.0) as f32,
    }
}

fn line_darken_fx(ctx: &EffectCtx, mut b: Buf) -> Buf {
    b.img = line_darken(&b.img, &line_darken_settings(ctx.params));
    b
}

fn line_thin_fx(ctx: &EffectCtx, mut b: Buf) -> Buf {
    let r = thin_radius(ctx.params.f("lineWidth"), b.scale);
    b.img = line_thin_gain(&b.img, thin_gain_at(ctx.params.f("strength") as f32, b.scale), r);
    b
}

/// A weight-free restoration step of Interpret Footage ▸ AI Processing (`method` from
/// [`FILTERS`], `params` with the effect's parameter ids and units; missing ones take the
/// effect's defaults). `None` for another method.
pub fn run_filter(method: &str, params: &BTreeMap<String, f64>, img: &Image) -> Option<Image> {
    let get = |k: &str, d: f64| params.get(k).copied().filter(|v| v.is_finite()).unwrap_or(d);
    match method {
        "cas" => Some(cas(img, (get("sharpness", 50.0) / 100.0) as f32)),
        "linedarken" => {
            let d = LineDarken::default();
            let s = LineDarken {
                strength: get("strength", d.strength as f64).clamp(0.0, 256.0) as f32,
                luma_cap: get("lumaCap", d.luma_cap as f64).clamp(0.0, 255.0) as f32,
                threshold: get("threshold", d.threshold as f64).clamp(0.0, 255.0) as f32,
                thinning: get("thinning", d.thinning as f64).clamp(0.0, 256.0) as f32,
            };
            Some(line_darken(img, &s))
        }
        "linethin" => Some(line_thin(img, get("strength", 50.0) as f32, thin_radius(get("lineWidth", 2.0), 1.0))),
        _ => None,
    }
}

// ---------------------------------------------------------------- AI Restore

/// What runs AI Restore's models (the app installs one; see the module docs).
pub trait Restorer: Send + Sync {
    /// Identity of the restorer's output, its state included (a fallback moves it), for the
    /// keys of composites holding its results.
    fn fingerprint(&self) -> u64;
    /// Identity of what a successful [`restore`](Self::restore) returns (the content cache's
    /// key). Defaults to the fingerprint.
    fn identity(&self) -> u64 {
        self.fingerprint()
    }
    /// Model `method` with `params` on `img` (premultiplied RGBA), or `None` to leave it as it is
    /// (not cached).
    fn restore(&self, method: &str, params: &BTreeMap<String, f64>, img: &Image) -> Option<Image>;
    /// Draft renders (scrubbing) restore too; off = the layer passes through
    /// while scrubbing.
    fn on_draft(&self) -> bool {
        true
    }
    /// Model `model` upscaling `img` (premultiplied RGBA) `factor` times (2 or 4)
    /// for AI Upscale ([`crate::ai_upscale`]), or `None` (not upscaled, not cached). An answer of
    /// another size than `factor ×` the input is not an upscale either. Defaults to `None`.
    fn upscale(&self, _model: &str, _factor: u8, _img: &Image) -> Option<Image> {
        None
    }
    /// A temporal upscaler `model` ([`crate::ai_upscale_seq`]) on the last of
    /// `frames`: the frames of its chunk, oldest first (the first starts the carried state), each
    /// with its tag in `tags` (frames `0..=k` hashed in order); `key` names the sequence. The
    /// result depends on every frame of the chunk. Defaults to [`upscale`](Self::upscale) of the
    /// last frame alone (the first-frame step).
    fn upscale_seq(&self, model: &str, factor: u8, key: &str, frames: &[&Image], tags: &[u64]) -> Option<Image> {
        let _ = (key, tags);
        self.upscale(model, factor, frames.last()?)
    }
    /// The identity of [`upscale`](Self::upscale)'s results in the disk cache
    /// (AI Upscale's `upscale` kind, read by later sessions): stable across processes and builds,
    /// and different wherever the results differ (a CPU and a CUDA worker). `None`: not known yet
    /// (the disk tier is skipped; the memory cache still works). Defaults to
    /// [`identity`](Self::identity).
    fn store_identity(&self) -> Option<u64> {
        Some(self.identity())
    }
}

fn restorer_slot() -> &'static RwLock<Option<Arc<dyn Restorer>>> {
    static S: OnceLock<RwLock<Option<Arc<dyn Restorer>>>> = OnceLock::new();
    S.get_or_init(|| RwLock::new(None))
}

/// Install (or remove) the process-wide restorer.
pub fn set_restorer(r: Option<Arc<dyn Restorer>>) {
    match restorer_slot().write() {
        Ok(mut g) => *g = r,
        Err(e) => *e.into_inner() = r,
    }
}

/// The installed restorer.
pub fn restorer() -> Option<Arc<dyn Restorer>> {
    match restorer_slot().read() {
        Ok(g) => g.clone(),
        Err(e) => e.into_inner().clone(),
    }
}

/// [`Restorer::fingerprint`] of the installed restorer (0 without one): the renderer folds it
/// into the keys of layers that use AI Restore.
pub fn restorer_fingerprint() -> u64 {
    restorer().map_or(0, |r| r.fingerprint())
}

/// The content cache's budget.
pub const CACHE_BYTES: usize = 512 << 20;

struct Cache {
    map: HashMap<u64, Arc<Image>>,
    order: VecDeque<u64>,
    bytes: usize,
}

fn cache() -> &'static Mutex<Cache> {
    static C: OnceLock<Mutex<Cache>> = OnceLock::new();
    C.get_or_init(|| Mutex::new(Cache { map: HashMap::new(), order: VecDeque::new(), bytes: 0 }))
}

fn image_bytes(img: &Image) -> usize {
    img.data.len().saturating_mul(16)
}

/// A restored frame by its key ([`restore_key`]).
pub fn cached(key: u64) -> Option<Arc<Image>> {
    cache().lock().unwrap_or_else(PoisonError::into_inner).map.get(&key).cloned()
}

fn insert(key: u64, img: Arc<Image>) {
    let n = image_bytes(&img);
    if n > CACHE_BYTES / 4 {
        return;
    }
    let mut c = cache().lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(old) = c.map.insert(key, img) {
        c.bytes = c.bytes.saturating_sub(image_bytes(&old));
        c.order.retain(|k| *k != key);
    }
    c.bytes += n;
    c.order.push_back(key);
    while c.bytes > CACHE_BYTES {
        let Some(k) = c.order.pop_front() else { break };
        if let Some(old) = c.map.remove(&k) {
            c.bytes = c.bytes.saturating_sub(image_bytes(&old));
        }
    }
}

/// Drop every cached restoration (Edit ▸ Purge).
pub fn purge() {
    let mut c = cache().lock().unwrap_or_else(PoisonError::into_inner);
    c.map.clear();
    c.order.clear();
    c.bytes = 0;
}

/// A digest of every value of `img` and its size (rows hashed in parallel, combined in order).
pub fn digest(img: &Image) -> u64 {
    const FNV: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    let w = (img.width as usize).max(1);
    let rows: Vec<u64> = img
        .data
        .par_chunks(w)
        .map(|row| {
            let mut h = FNV;
            for p in row {
                for v in p {
                    h = (h ^ u64::from(v.to_bits())).wrapping_mul(PRIME);
                }
            }
            h
        })
        .collect();
    let mut h = FNV ^ (u64::from(img.width) << 32 | u64::from(img.height));
    for r in rows {
        h = (h ^ r).wrapping_mul(PRIME).rotate_left(29);
    }
    h
}

/// The content cache key of `method` with `params` on frame `digest` by restorer `identity`.
pub fn restore_key(identity: u64, method: &str, params: &BTreeMap<String, f64>, digest: u64) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    (0x00a1_4e57_u64, identity, method, digest).hash(&mut h);
    for (k, v) in params {
        (k, v.to_bits()).hash(&mut h);
    }
    h.finish()
}

/// AI Restore's model and settings from its parameters.
pub fn restore_settings(pr: &Params) -> (&'static str, BTreeMap<String, f64>) {
    let i = pr.e("model") as usize;
    let model = MODELS.get(i).or(MODELS.first()).map_or("scunet", |m| m.0);
    let mut params = BTreeMap::new();
    if model == "dpir" {
        params.insert("strength".to_string(), pr.f("strength").clamp(0.0, 100.0));
    }
    (model, params)
}

fn restore(ctx: &EffectCtx, mut b: Buf) -> Buf {
    let Some(r) = restorer() else { return b };
    if b.img.is_empty() || crate::ai_draft_skip(ctx, r.on_draft()) {
        return b;
    }
    let (model, params) = restore_settings(ctx.params);
    let key = restore_key(r.identity(), model, &params, digest(&b.img));
    if let Some(hit) = cached(key) {
        b.img = (*hit).clone();
        return b;
    }
    if let Some(out) = r.restore(model, &params, &b.img)
        && out.width == b.img.width
        && out.height == b.img.height
    {
        insert(key, Arc::new(out.clone()));
        b.img = out;
    }
    b
}

#[cfg(test)]
#[path = "ai_filters_tests.rs"]
mod tests;

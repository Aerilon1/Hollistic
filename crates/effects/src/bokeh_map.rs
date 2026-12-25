//! Bokeh Blur ▸ Blur Map: a per-pixel radius from any layer (a depth map, a
//! gradient, a painted matte), sharp where the map equals the focus value, with crisp bokeh shapes
//! and no glow of a sharp subject into the blurred background.
//!
//! **The map.** The layer is fitted to the buffer ([`crate::util::fit_layer`], centred) and read
//! as Luminance (premultiplied, so transparency is 0) or Alpha, clamped to 0…1. Each pixel's
//! signed nearness ([`signed`]) is `s = sign(v − f) · a` with
//! `a = clamp((|v − f| − range/2) / max(max(f, 1 − f) − range/2, 1e-3), 0, 1)`: its blur radius is
//! `radius · a`, larger map values are nearer (Invert flips the side). With Focus From ▸ Point,
//! `f` is the map under Focus Point ([`focus_at`]).
//!
//! **The layered gather.** The radii are split into [`BINS`] geometric bins up to the radius
//! (each twice the one before, [`Bins`]) plus the sharp bin 0; each pixel belongs to its two neighbouring bins by a linear
//! hat in radius ([`hat`]), on its own side (near bins for `s > 0`, far ones for `s < 0`). Each
//! bin is gathered at its own ladder level ([`crate::bokeh::ladder_level`] of the bin radius:
//! small bins full size, big ones on the ½ / ¼ / ⅛ pyramid of the boosted image) with Bokeh
//! Blur's own aperture, prefix sums and boost:
//!
//! - **Prevent Foreground Bleed** on: three images per bin, near colour `X = (rgb·mN, mN)`, far
//!   colour `Y = (rgb·mF, mF)` and the alpha pack `Z = (a·mN, mN, a·mF, mF)` (gathered with the
//!   green aperture only). The far bins are composited back to front with `over` onto bin 0 at full
//!   size, the near bins front to back with `under`, then near `under` far: a farther bin never
//!   covers a nearer pixel (its own pixels only), a nearer blurred bin spreads over the farther
//!   ones. The result is divided by the composited membership `T` (the holes a nearer subject
//!   leaves in a farther bin are filled by that bin's own neighbours, not by the subject).
//! - off: the plain variable-radius gather (each bin's whole image gathered at the bin radius,
//!   blended per pixel by its hat weights), which glows like Camera Lens Blur without the option.
//!
//! Then Bokeh Blur's compress step ([`crate::bokeh::post_px`]). The GPU kernels `bk_signed`,
//! `bk_bin` and `bk_layer` (`effectcraft-gpu` `fx_sig/bokeh.rs`) run the same steps in the same
//! order; this CPU render is their oracle. A pixel wholly in bin 0 with nothing near over it is
//! the input pixel exactly on the CPU (the GPU's round trip is within 1e-6 of it).

use std::sync::{Mutex, PoisonError};

use effectcraft_keyframe::Value;
use effectcraft_project::ParamUi;
use effectcraft_raster::{Image, Px};
use rayon::prelude::*;

use crate::bokeh::{self as bk, Kernel, Plan};
use crate::pyramid::{self, bilerp, level_sizes, ratio};
use crate::util::gen_image;
use crate::{Buf, EffectCtx, LayerPixels, ParamSpec, num, p, popup, slider};

/// The map layer parameter.
pub const LAYER: &str = "blurMap/layer";
/// Focus Point (a viewer pick, `crate::handles`).
pub const FOCUS_POINT: &str = "blurMap/focusPoint";

// Popups: append-only from the first release (`bokeh_map_popups_are_append_only`).
pub const CHANNELS: [&str; 2] = ["Luminance", "Alpha"];
pub const FOCUS_FROM: [&str; 2] = ["Value", "Point"];

pub const FOCUS_VALUE: u32 = 0;
pub const FOCUS_POINT_MODE: u32 = 1;

/// Radius bins besides the sharp bin 0.
pub const BINS: usize = 7;
/// Each bin's radius is twice the one before: the smallest is `radius / 64` (bins below
/// [`crate::bokeh::MIN_RADIUS`] don't blur). Fixed shares of the radius keep the result the same
/// at every preview scale.
pub const STEP: f64 = 2.0;
/// Composited membership below which the result is left undivided.
pub const EPS_T: f32 = 1e-4;

/// Bokeh Blur's Blur Map rows (appended to its parameters).
pub fn params() -> Vec<ParamSpec> {
    vec![
        p(LAYER, "Blur Map Layer", Value::Layer(None), ParamUi::Layer),
        p("blurMap/channel", "Channel", Value::Enum(0), popup(&CHANNELS)),
        p("blurMap/focusFrom", "Focus From", Value::Enum(0), popup(&FOCUS_FROM)),
        p("blurMap/focusValue", "Focus Value", num(0.5), slider(0.0, 1.0, 0.0, 1.0, 2)),
        p(FOCUS_POINT, "Focus Point", Value::Vec2([0.5, 0.5]), ParamUi::Point),
        p("blurMap/range", "In-Focus Range", num(0.05), slider(0.0, 1.0, 0.0, 1.0, 2)),
        p("blurMap/invert", "Invert Map", Value::Bool(false), ParamUi::Checkbox),
        p("blurMap/preventBleed", "Prevent Foreground Bleed", Value::Bool(true), ParamUi::Checkbox),
    ]
}

/// One instance's map settings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MapPlan {
    /// Read the map's alpha (else its premultiplied luminance).
    pub alpha: bool,
    /// The focus value 0…1.
    pub focus: f32,
    /// In-Focus Range 0…1.
    pub range: f32,
    pub invert: bool,
    pub prevent: bool,
}

/// The map value of a (premultiplied) map pixel, 0…1 (0 for NaN).
pub fn map_value(px: Px, alpha: bool) -> f32 {
    let v = if alpha { px[3] } else { 0.2126 * px[0] + 0.7152 * px[1] + 0.0722 * px[2] };
    if v.is_nan() { 0.0 } else { v.clamp(0.0, 1.0) }
}

/// The signed nearness of map value `v` (see the module docs), −1…1.
pub fn signed(v: f32, focus: f32, range: f32, invert: bool) -> f32 {
    let half = range * 0.5;
    let den = (focus.max(1.0 - focus) - half).max(1e-3);
    let a = (((v - focus).abs() - half) / den).clamp(0.0, 1.0);
    let s = if v > focus {
        a
    } else if v < focus {
        -a
    } else {
        0.0
    };
    if invert { -s } else { s }
}

/// The radius bins of a plan radius `radius` (buffer pixels, full size): `radii[i − 1]` is bin
/// `i`'s radius, `pos[i]` its share of the radius (`pos[0] = 0`, the last is 1).
#[derive(Clone, Debug, PartialEq)]
pub struct Bins {
    pub radii: Vec<f64>,
    pub pos: Vec<f32>,
}

impl Bins {
    pub fn new(radius: f64) -> Bins {
        let r = if radius.is_finite() { radius.max(0.0) } else { 0.0 };
        let radii: Vec<f64> = if r <= 0.0 { vec![r] } else { (0..BINS).map(|i| r / STEP.powi((BINS - 1 - i) as i32)).collect() };
        let pos = std::iter::once(0.0).chain(radii.iter().map(|c| if r > 0.0 { (c / r) as f32 } else { 1.0 })).collect();
        Bins { radii, pos }
    }

    /// Bins besides bin 0.
    pub fn count(&self) -> usize {
        self.radii.len()
    }

    /// Bin `i`'s hat (`lo`, `mid`, `hi`) for [`hat`]: bin 0 has no rising side, the last no
    /// falling side.
    pub fn hat_of(&self, i: usize) -> [f32; 3] {
        let at = |k: usize| self.pos.get(k).copied().unwrap_or(1.0);
        let mid = at(i);
        let lo = if i == 0 { mid } else { at(i - 1) };
        let hi = if i >= self.count() { mid } else { at(i + 1) };
        [lo, mid, hi]
    }
}

/// The membership (0…1) of `t = |s|` in the bin with hat `[lo, mid, hi]`: 1 at `mid`, falling
/// linearly to 0 at `lo` and `hi` (a side with `lo = mid` or `hi = mid` stays 1 beyond `mid`).
pub fn hat(t: f32, [lo, mid, hi]: [f32; 3]) -> f32 {
    if t <= mid {
        if mid > lo { ((t - lo) / (mid - lo)).clamp(0.0, 1.0) } else { 1.0 }
    } else if hi > mid {
        ((hi - t) / (hi - mid)).clamp(0.0, 1.0)
    } else {
        1.0
    }
}

/// Bin `h`'s near and far memberships of signed nearness `s` (bin 0: both its membership).
pub fn sides(s: f32, h: [f32; 3], bin0: bool) -> (f32, f32) {
    let m = hat(s.abs(), h);
    if bin0 {
        (m, m)
    } else if s > 0.0 {
        (m, 0.0)
    } else if s < 0.0 {
        (0.0, m)
    } else {
        (0.0, 0.0)
    }
}

/// The ladder level bin radius `r` is gathered at on a `w` × `h` buffer.
pub fn bin_level(r: f64, exact: bool, w: u32, h: u32) -> usize {
    let l = bk::ladder_level(r, exact);
    l.min(level_sizes(w, h, l).len())
}

// ---------------------------------------------------------------- the instance

/// The map settings of an instance with a map layer chosen, and that layer; `None` without one
/// (Bokeh Blur then blurs uniformly). Remembers the focus value for the viewer's readout.
pub fn plan(ctx: &EffectCtx) -> Option<(MapPlan, LayerPixels)> {
    let pr = ctx.params;
    let o = ctx.layer_param(LAYER, true)?;
    let alpha = pr.e("blurMap/channel") == 1;
    let fin = |v: f64, d: f64| if v.is_finite() { v } else { d };
    let value = fin(pr.f("blurMap/focusValue"), 0.5).clamp(0.0, 1.0) as f32;
    let focus = if pr.e("blurMap/focusFrom") == FOCUS_POINT_MODE {
        let pt = pr.v2(FOCUS_POINT);
        let f = focus_at(ctx, &o, pt, alpha);
        remember(ctx.seed, pt, f);
        f
    } else {
        value
    };
    let mp = MapPlan {
        alpha,
        focus,
        range: fin(pr.f("blurMap/range"), 0.0).clamp(0.0, 1.0) as f32,
        invert: pr.b("blurMap/invert"),
        prevent: pr.b("blurMap/preventBleed"),
    };
    Some((mp, o))
}

/// The map value under layer point `pt` (effect space, as `util::fit_layer` places the map:
/// centred), 0 outside it.
pub fn focus_at(ctx: &EffectCtx, o: &LayerPixels, pt: [f64; 2], alpha: bool) -> f32 {
    if o.buf.img.is_empty() || !pt[0].is_finite() || !pt[1].is_finite() {
        return 0.0;
    }
    let (dx, dy) = ((o.size[0] - ctx.layer_size[0]) * 0.5, (o.size[1] - ctx.layer_size[1]) * 0.5);
    let x = (pt[0] + dx) * o.buf.scale + o.buf.offset[0];
    let y = (pt[1] + dy) * o.buf.scale + o.buf.offset[1];
    map_value(o.buf.img.sample_bilinear(x, y), alpha)
}

/// The signed nearness plane (channel 0) of the map `o` fitted to buffer `b`.
pub fn signed_plane(ctx: &EffectCtx, b: &Buf, o: &LayerPixels, mp: &MapPlan) -> Image {
    let mut img = crate::util::fit_layer(ctx, b, o, false);
    for px in &mut img.data {
        *px = [signed(map_value(*px, mp.alpha), mp.focus, mp.range, mp.invert), 0.0, 0.0, 0.0];
    }
    img
}

// ---------------------------------------------------------------- the viewer's readout

/// The focus value each instance (by seed) last read under its Focus Point.
static FOCUS: Mutex<Vec<(u32, [f64; 2], f32)>> = Mutex::new(Vec::new());
const FOCUS_MAX: usize = 16;

fn remember(seed: u32, pt: [f64; 2], v: f32) {
    let mut g = FOCUS.lock().unwrap_or_else(PoisonError::into_inner);
    g.retain(|(s, ..)| *s != seed);
    g.insert(0, (seed, pt, v));
    g.truncate(FOCUS_MAX);
}

/// The map value instance `seed` last read under its Focus Point, when that point is within half
/// a pixel of `pt` (the viewer's "map 0.42 here").
pub fn map_here(seed: u32, pt: [f64; 2]) -> Option<f32> {
    let g = FOCUS.lock().unwrap_or_else(PoisonError::into_inner);
    g.iter().find(|(s, q, _)| *s == seed && (q[0] - pt[0]).abs() <= 0.5 && (q[1] - pt[1]).abs() <= 0.5).map(|(.., v)| *v)
}

// ---------------------------------------------------------------- the CPU render

/// `k` with every channel on the green aperture (the alpha pack's gather).
pub fn green_only(k: &Kernel) -> Kernel {
    let g = k.lists[1];
    Kernel { data: k.data.clone(), lists: [g, g, g], split: false }
}

/// Tile side of the CPU's live masks ([`Live`]).
const TILE: u32 = 16;

/// Which [`TILE`]² tiles of a level the CPU gathers: those within reach of a tile that has a
/// member of the bin. Elsewhere every sample is 0, so the gather is 0 there anyway (the GPU
/// gathers everything).
#[derive(Clone)]
struct Live {
    tw: u32,
    th: u32,
    on: Vec<bool>,
}

impl Live {
    /// No tile of a `w` × `h` level.
    fn none(w: u32, h: u32) -> Live {
        let (tw, th) = (w.div_ceil(TILE).max(1), h.div_ceil(TILE).max(1));
        Live { tw, th, on: vec![false; (tw * th) as usize] }
    }

    /// `n` masks of a `w` × `h` level, marked by `mark(y, &mut masks)` for every
    /// row `y < rows`, the rows in parallel (an earlier version scanned the level once per mask, on one thread).
    fn by_rows(w: u32, h: u32, rows: u32, n: usize, mark: impl Fn(usize, &mut [Live]) + Sync) -> Vec<Live> {
        let none = || vec![Live::none(w, h); n];
        (0..rows as usize)
            .into_par_iter()
            .with_min_len(4 * TILE as usize)
            .fold(none, |mut m, y| {
                mark(y, &mut m);
                m
            })
            .reduce(none, |a, b| a.iter().zip(&b).map(|(a, b)| a.or(b)).collect())
    }

    fn mark(&mut self, tx: u32, ty: u32) {
        let i = (ty.min(self.th - 1) * self.tw + tx.min(self.tw - 1)) as usize;
        if let Some(m) = self.on.get_mut(i) {
            *m = true;
        }
    }

    fn any(&self) -> bool {
        self.on.iter().any(|v| *v)
    }

    fn or(&self, o: &Live) -> Live {
        Live { on: self.on.iter().zip(&o.on).map(|(a, b)| *a || *b).collect(), ..self.clone() }
    }

    /// Dilated by `d` tiles.
    fn grow(&self, d: u32) -> Live {
        let mut out = Live::none(self.tw * TILE, self.th * TILE);
        for ty in 0..self.th {
            for tx in 0..self.tw {
                if !self.on.get((ty * self.tw + tx) as usize).copied().unwrap_or(false) {
                    continue;
                }
                for y in ty.saturating_sub(d)..(ty + d + 1).min(self.th) {
                    for x in tx.saturating_sub(d)..(tx + d + 1).min(self.tw) {
                        out.mark(x, y);
                    }
                }
            }
        }
        out
    }

    fn at(&self, x: u32, y: u32) -> bool {
        self.on.get(((y / TILE) * self.tw + x / TILE) as usize).copied().unwrap_or(true)
    }
}

/// The tiles holding a near and a far member of each bin (by bin, `None` for a
/// bin whose level is missing), one parallel pass over the map per ladder level: `s` is read once
/// per pixel for all the level's bins (an earlier version kept a membership plane per bin, made on one thread).
fn member_tiles(s: &Image, bins: &Bins, levels: &[usize], size: impl Fn(usize) -> Option<(u32, u32)>) -> Vec<Option<[Live; 2]>> {
    let (w, h) = (s.width, s.height);
    let mut out: Vec<Option<[Live; 2]>> = vec![None; bins.count()];
    let mut done: Vec<usize> = Vec::new();
    for &l in levels {
        if done.contains(&l) {
            continue;
        }
        done.push(l);
        let Some((lw, lh)) = size(l) else { continue };
        let rs = (ratio(w, lw), ratio(h, lh));
        let idx: Vec<usize> = (0..levels.len()).filter(|&i| levels.get(i) == Some(&l)).collect();
        let hats: Vec<[f32; 3]> = idx.iter().map(|&i| bins.hat_of(i + 1)).collect();
        let masks = Live::by_rows(lw, lh, lh, 2 * idx.len(), |y, m| {
            for x in 0..lw as usize {
                let v = s_at(s, x, y, l, rs);
                let (tx, ty) = (x as u32 / TILE, y as u32 / TILE);
                for (j, hh) in hats.iter().enumerate() {
                    let (a, b) = sides(v, *hh, false);
                    for (k, on) in [(2 * j, a != 0.0), (2 * j + 1, b != 0.0)] {
                        if on && let Some(t) = m.get_mut(k) {
                            t.mark(tx, ty);
                        }
                    }
                }
            }
        });
        let mut it = masks.into_iter();
        for &i in &idx {
            if let (Some(n), Some(f), Some(o)) = (it.next(), it.next(), out.get_mut(i)) {
                *o = Some([n, f]);
            }
        }
    }
    out
}

/// The kernel's reach in pixels (its spans' largest offset, plus one).
fn reach(k: &Kernel) -> u32 {
    let m = k.data.as_chunks::<4>().0.iter().fold(0.0f32, |m, s| m.max(s[0].abs()).max(s[1].abs()).max(s[2].abs()));
    if m.is_finite() { m.ceil() as u32 + 1 } else { u32::MAX / 2 }
}

/// The gather of `img` at working radius `r` (with `green`, every channel on green's aperture)
/// at the tiles within its reach (and `extra` tiles more) of `seed`'s, or `img` when that radius
/// doesn't blur.
fn gather(pl: &Plan, img: &Image, r: f64, green: bool, seed: &Live, extra: u32) -> Image {
    let Some(k) = bk::kernel(pl, r) else { return img.clone() };
    let k = if green { green_only(&k) } else { (*k).clone() };
    let live = seed.grow(reach(&k).div_ceil(TILE) + extra);
    bk::gather_image_where(img, &k, pl.repeat, &|x, y| live.at(x, y))
}

/// `s` (full size) at the pixel centres of a `w` × `h` level of a `fw` × `fh` buffer (`bk_bin`).
fn s_at(s: &Image, x: usize, y: usize, level: usize, (rx, ry): (f32, f32)) -> f32 {
    if level == 0 { s.get(x as i64, y as i64)[0] } else { bilerp(s, (x as f32 + 0.5) * rx, (y as f32 + 0.5) * ry)[0] }
}

/// A gathered level read at full-size pixel `(x, y)` (bilinear from a smaller level).
fn read(img: &Image, level: usize, x: usize, y: usize, (sx, sy): (f32, f32)) -> Px {
    if level == 0 { img.get(x as i64, y as i64) } else { bilerp(img, (x as f32 + 0.5) * sx, (y as f32 + 0.5) * sy) }
}

fn over(acc: &mut [f32; 4], c: Px) {
    let m = c[3].clamp(0.0, 1.0);
    let k = 1.0 - m;
    *acc = [c[0] + k * acc[0], c[1] + k * acc[1], c[2] + k * acc[2], m + k * acc[3]];
}

fn under(acc: &mut [f32; 4], c: Px) {
    let m = c[3].clamp(0.0, 1.0);
    let k = 1.0 - acc[3];
    *acc = [acc[0] + k * c[0], acc[1] + k * c[1], acc[2] + k * c[2], acc[3] + k * m];
}

fn over_a(acc: &mut [f32; 2], v: f32, m: f32) {
    let m = m.clamp(0.0, 1.0);
    let k = 1.0 - m;
    *acc = [v + k * acc[0], m + k * acc[1]];
}

fn under_a(acc: &mut [f32; 2], v: f32, m: f32) {
    let m = m.clamp(0.0, 1.0);
    let k = 1.0 - acc[1];
    *acc = [acc[0] + k * v, acc[1] + k * m];
}

/// One gathered bin: its level and images (`None`: all zero, or for the alpha pack of an opaque
/// level, the colour images' memberships).
struct Bin {
    level: usize,
    ratios: (f32, f32),
    imgs: [Option<Image>; 3],
}

impl Bin {
    fn read(&self, k: usize, x: usize, y: usize) -> Option<Px> {
        self.imgs.get(k)?.as_ref().map(|img| read(img, self.level, x, y, self.ratios))
    }
}

/// The effect with a blur map on a (padded) buffer: `s` is the signed nearness plane (channel 0,
/// `src`'s size). The GPU path's steps, on the CPU (which leaves out the images that are all
/// zero, and an opaque level's alpha pack, `(mN, mN, mF, mF)` there: the same values).
pub fn process(pl: &Plan, mp: &MapPlan, src: &Image, s: &Image, origin: [i32; 2]) -> Image {
    let (w, h) = (src.width, src.height);
    if w == 0 || h == 0 || s.width != w || s.height != h {
        return src.clone();
    }
    let pre = bk::pre_image(pl, src); // In parallel (the same pixels)
    let bins = Bins::new(pl.radius);
    // Quality ▸ Exact asked for level 0 at a radius the ladder would have reduced.
    let exact = pl.level == 0 && bk::ladder_level(pl.radius, false) > 0;
    let levels: Vec<usize> = bins.radii.iter().map(|&r| bin_level(r, exact, w, h)).collect();
    let top = levels.iter().copied().max().unwrap_or(0);
    let pyr = if top > 0 { pyramid::down(&pre, top, false, None) } else { Vec::new() };
    let work = |l: usize| if l == 0 { Some(&pre) } else { pyr.get(l - 1) };
    // Once per level (an earlier version scanned it once per bin).
    let opaque: Vec<bool> = (0..=top).map(|l| mp.prevent && levels.contains(&l) && work(l).is_some_and(|wk| wk.data.par_iter().all(|q| q[3] == 1.0))).collect();
    let tiles = if mp.prevent { member_tiles(s, &bins, &levels, |l| work(l).map(|wk| (wk.width, wk.height))) } else { Vec::new() };
    let mut gathered: Vec<Option<Bin>> = Vec::with_capacity(bins.count());
    for (i, (&r, &l)) in bins.radii.iter().zip(&levels).enumerate() {
        let hh = bins.hat_of(i + 1);
        let Some(wk) = work(l) else {
            gathered.push(None);
            continue;
        };
        let (lw, lh) = (wk.width, wk.height);
        let rs = (ratio(w, lw), ratio(h, lh));
        let rl = r * (lw as f64 / w as f64);
        let bin = |imgs| Some(Bin { level: l, ratios: (ratio(lw, w), ratio(lh, h)), imgs });
        if mp.prevent {
            // The memberships are worked out where they're needed (the tiles in
            // `member_tiles`, the images in their own parallel passes) instead of kept in a plane.
            let at = |x: usize, y: usize| sides(s_at(s, x, y, l, rs), hh, false);
            let Some(Some([n_at, f_at])) = tiles.get(i) else {
                gathered.push(None);
                continue;
            };
            let (any_n, any_f) = (n_at.any(), f_at.any());
            if !any_n && !any_f {
                gathered.push(None);
                continue;
            }
            let px = |x: usize, y: usize| wk.get(x as i64, y as i64);
            let colour = |near: bool| {
                gen_image(lw, lh, |x, y| {
                    let (q, (n, f)) = (px(x, y), at(x, y));
                    let k = if near { n } else { f };
                    [q[0] * k, q[1] * k, q[2] * k, k]
                })
            };
            let xi = any_n.then(|| gather(pl, &colour(true), rl, false, n_at, 0));
            let yi = any_f.then(|| gather(pl, &colour(false), rl, false, f_at, 0));
            let zi = (!opaque.get(l).copied().unwrap_or(false)).then(|| {
                let z = gen_image(lw, lh, |x, y| {
                    let (q, (n, f)) = (px(x, y), at(x, y));
                    [q[3] * n, n, q[3] * f, f]
                });
                gather(pl, &z, rl, true, &n_at.or(f_at), 0)
            });
            gathered.push(bin([xi, yi, zi]));
        } else {
            // The level's tiles under the full-size pixels that weigh this bin (and a tile more
            // for the bilinear reads).
            let (sx, sy) = (ratio(lw, w), ratio(lh, h));
            let wu = w as usize;
            let seed = Live::by_rows(lw, lh, h, 1, |y, m| {
                let row = s.data.get(y * wu..(y + 1) * wu).unwrap_or(&[]);
                for (x, q) in row.iter().enumerate() {
                    if hat(q[0].abs(), hh) > 0.0
                        && let Some(m) = m.first_mut()
                    {
                        m.mark(((x as f32 + 0.5) * sx) as u32 / TILE, ((y as f32 + 0.5) * sy) as u32 / TILE);
                    }
                }
            });
            let Some(seed) = seed.first() else {
                gathered.push(None);
                continue;
            };
            let used = seed.any();
            gathered.push(if used { bin([Some(gather(pl, wk, rl, false, seed, 2)), None, None]) } else { None });
        }
    }
    let h0 = bins.hat_of(0);
    let keep_input = pl.noise <= 0.0;
    gen_image(w, h, |x, y| {
        let sp = s.get(x as i64, y as i64)[0];
        let m0 = hat(sp.abs(), h0);
        let q = pre.get(x as i64, y as i64);
        if !mp.prevent {
            let mut acc = [q[0] * m0, q[1] * m0, q[2] * m0, q[3] * m0];
            for (i, b) in gathered.iter().enumerate() {
                let Some(c) = b.as_ref().and_then(|b| b.read(0, x, y)) else { continue };
                let wt = hat(sp.abs(), bins.hat_of(i + 1));
                acc = [acc[0] + c[0] * wt, acc[1] + c[1] * wt, acc[2] + c[2] * wt, acc[3] + c[3] * wt];
            }
            if keep_input && m0 == 1.0 {
                return src.get(x as i64, y as i64);
            }
            return bk::post_px(pl, acc, x as u32, y as u32, origin);
        }
        let (mut far, mut fa) = ([0.0f32; 4], [0.0f32; 2]);
        let (mut near, mut na) = ([0.0f32; 4], [0.0f32; 2]);
        let mut near_seen = false;
        for b in gathered.iter().rev() {
            let Some(b) = b else { continue };
            let (xc, yc) = (b.read(0, x, y).unwrap_or([0.0; 4]), b.read(1, x, y).unwrap_or([0.0; 4]));
            let z = b.read(2, x, y).unwrap_or([xc[3], xc[3], yc[3], yc[3]]);
            over(&mut far, yc);
            over_a(&mut fa, z[2], z[3]);
            under(&mut near, xc);
            under_a(&mut na, z[0], z[1]);
            near_seen |= xc.iter().any(|v| *v != 0.0) || z[0] != 0.0 || z[1] != 0.0;
        }
        over(&mut far, [q[0] * m0, q[1] * m0, q[2] * m0, m0]);
        over_a(&mut fa, q[3] * m0, m0);
        if keep_input && m0 == 1.0 && !near_seen {
            return src.get(x as i64, y as i64);
        }
        under(&mut near, far);
        under_a(&mut na, fa[0], fa[1]);
        let t = near[3];
        let c = if t > EPS_T { [near[0] / t, near[1] / t, near[2] / t, na[0] / t] } else { [near[0], near[1], near[2], na[0]] };
        bk::post_px(pl, c, x as u32, y as u32, origin)
    })
}

#[cfg(test)]
#[path = "bokeh_map_tests.rs"]
mod tests;

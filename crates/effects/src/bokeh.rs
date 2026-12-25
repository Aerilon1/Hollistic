//! Bokeh Blur (`ec.blur.bokeh`): a smooth lens blur where every bright point becomes
//! a crisp, bright copy of the aperture.
//!
//! The steps (the GPU kernels `bk_*` in `effectcraft-gpu` `shaders/fx_sig_bokeh.wgsl` do the same
//! arithmetic in the same order; this CPU render is their oracle):
//!
//! 1. **Pad** ([`Plan::pad_px`]): with Edges ▸ Transparent the buffer grows by the kernel's
//!    reach (capped by Radiant Glow's pixel budget); Repeat and adjustment layers don't pad and
//!    repeat the edge pixels instead.
//! 2. **Boost** ([`pre_px`], `bk_pre`): decode to linear light (the working space's curve,
//!    [`rg::curve`]), then the invertible highlight boost of [`crate::bokeh_core`] (luminance
//!    above Threshold is multiplied up to `1 + 4·Boost`, Saturation lifts its chroma).
//! 3. **Ladder** ([`Plan::level`]): a working radius above [`LADDER_RADIUS`] px blurs a smaller
//!    copy (½, ¼ or ⅛ size, the plain 13-tap pyramid of [`crate::pyramid`]) at the radius scaled
//!    to it, so the cost stops growing with the radius; Quality ▸ Exact always blurs full size.
//! 4. **Gather** ([`gather_image`], `bk_prefix` + `bk_gather`): the aperture ([`kernel`]: the
//!    iris' row spans, with Smoothness, the rims and the per-channel Chromatic Fringe) summed
//!    from block prefix sums ([`crate::bokeh_core::span_sum`]).
//! 5. **Compress** ([`post_px`], `bk_post`): the blurred image (bilinearly upsampled from the
//!    ladder's level), the boost undone, Noise re-added as luminance-matched grain, encoded back.
//!    The grain is a hash of (layer seed, frame time, layer pixel), so the effect is in
//!    [`crate::TIME_DEPENDENT`]; the layer cache keys it by time only while Noise is above 0
//!    ([`time_dependent`], 2400).
//!
//! **Blur Map.** With a map layer the gather is [`crate::bokeh_map`]'s layered
//! one: [`gather_image`] per radius bin, [`Plan::radius`] the largest radius.

use std::sync::{Arc, Mutex};

use effectcraft_keyframe::Value;
use effectcraft_project::ParamUi;
use effectcraft_raster::{Image, Px};

use crate::bokeh_core::{self as core, Iris};
use crate::flicker::hash32;
use crate::pyramid::{self, bilerp, level_sizes, ratio};
use crate::radiant_glow::{self as rg, EPS_A};
use crate::util::gen_image;
use crate::{Buf, EffectCtx, EffectSpec, Params, num, p, popup, slider};

pub const ID: &str = "ec.blur.bokeh";

// Popups: append-only from the first release (`bokeh_popups_are_append_only`).
pub const SHAPES: [&str; 9] = ["Circle", "Triangle", "Square", "Pentagon", "Hexagon", "Heptagon", "Octagon", "Nonagon", "Decagon"];
pub const BUBBLES: [&str; 3] = ["Off", "Rim", "Onion Ring"];
pub const QUALITIES: [&str; 2] = ["Auto", "Exact"];
pub const EDGES: [&str; 2] = ["Transparent", "Repeat"];

pub const BUBBLE_OFF: u32 = 0;
pub const BUBBLE_RIM: u32 = 1;
pub const BUBBLE_ONION: u32 = 2;

/// The largest working radius (buffer pixels) blurred at full size with Quality ▸ Auto.
pub const LADDER_RADIUS: f64 = 24.0;
/// The ladder's smallest level (⅛ size).
pub const MAX_LEVEL: usize = 3;
/// Radii below this (pixels) don't blur.
pub const MIN_RADIUS: f64 = 0.3;
/// The grain's amplitude at Noise 100 % and luminance 1 (a triangle on ±this).
pub const NOISE_SCALE: f32 = 0.25;
/// Smoothness 100 % spreads the aperture's edge over ± this share of the radius (at least 1 px).
pub const SMOOTH_SPREAD: f64 = 0.08;

pub fn specs() -> Vec<EffectSpec> {
    vec![EffectSpec {
        id: ID,
        name: "Bokeh Blur",
        category: "Blur & Sharpen",
        params: vec![
            p("radius", "Radius", num(20.0), slider(0.0, 2000.0, 0.0, 200.0, 1)),
            p("shape", "Shape", Value::Enum(0), popup(&SHAPES)),
            p("rotation", "Rotation", num(0.0), ParamUi::Angle),
            p("boost", "Boost (%)", num(25.0), slider(0.0, 400.0, 0.0, 100.0, 0)),
            p("threshold", "Threshold", num(0.8), slider(0.0, 0.99, 0.0, 0.99, 2)),
            p("smoothness", "Smoothness (%)", num(25.0), slider(0.0, 100.0, 0.0, 100.0, 0)),
            p("aperture/bladeCurvature", "Blade Curvature", num(0.0), slider(-1.0, 1.0, -1.0, 1.0, 2)),
            p("aperture/aspect", "Aspect", num(1.0), slider(0.1, 10.0, 0.25, 4.0, 2)),
            p("aperture/rim", "Rim", num(0.0), slider(0.0, 1.0, 0.0, 1.0, 2)),
            p("aperture/bubble", "Bubble", Value::Enum(0), popup(&BUBBLES)),
            p("highlights/saturation", "Saturation (%)", num(0.0), slider(0.0, 200.0, 0.0, 100.0, 0)),
            p("extras/chromaticFringe", "Chromatic Fringe (%)", num(0.0), slider(-20.0, 20.0, -10.0, 10.0, 1)),
            p("extras/noise", "Noise (%)", num(0.0), slider(0.0, 100.0, 0.0, 100.0, 0)),
            p("extras/quality", "Quality", Value::Enum(0), popup(&QUALITIES)),
            p("extras/edges", "Edges", Value::Enum(0), popup(&EDGES)),
        ]
        .into_iter()
        .chain(crate::bokeh_map::params()) // Blur Map
        .collect(),
        render,
        gpu: true,
        float: true,
    }]
}

/// Effect Controls hides Blade Curvature while Shape is Circle
/// (`catalog::param_shown`): a circle has no blades.
pub fn shown(param: &str, e: &dyn Fn(&str) -> u32) -> bool {
    match param {
        "aperture/bladeCurvature" => e("shape") != 0,
        // The focus the Focus From popup doesn't use.
        "blurMap/focusValue" => e("blurMap/focusFrom") == crate::bokeh_map::FOCUS_VALUE,
        crate::bokeh_map::FOCUS_POINT => e("blurMap/focusFrom") == crate::bokeh_map::FOCUS_POINT_MODE,
        _ => true,
    }
}

/// Whether an instance's output changes with the frame time, given its current
/// values (`value` by spec id): only the Noise grain does, so at Noise 0 the layer cache keeps
/// its frames (`render` `cache.rs` `time_dependent`). Unreadable: time dependent. Same test as
/// [`plan_from`]'s `noise` (a non-finite Noise adds no grain).
pub fn time_dependent(value: &dyn Fn(&str) -> Option<Value>) -> bool {
    value("extras/noise").is_none_or(|v| {
        let n = v.as_f64();
        n.is_finite() && n > 0.0
    })
}

// ---------------------------------------------------------------- plan (shared with the GPU)

/// Everything the CPU render and the GPU kernels share for one frame.
#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    /// Transfer curve of the buffer: 0 linear, 1 sRGB, 2 gamma 2.4 ([`rg::curve`]).
    pub curve: u32,
    /// Boost / 100 (0 = no boost), ≤ [`core::MAX_GAIN`].
    pub gain: f32,
    /// ≤ [`core::MAX_THRESHOLD`].
    pub threshold: f32,
    /// Saturation / 100.
    pub saturation: f32,
    /// The blur radius in buffer pixels (full size). With a blur map: its largest radius.
    pub radius: f64,
    /// The aperture (sides, rotation, blade curvature, aspect; `fringe` unused).
    pub iris: Iris,
    /// Rim brightness 0..1.
    pub rim: f64,
    /// Bubble popup ([`BUBBLE_OFF`], [`BUBBLE_RIM`], [`BUBBLE_ONION`]).
    pub bubble: u32,
    /// Smoothness 0..1.
    pub smoothness: f64,
    /// Chromatic Fringe / 100: red's aperture is `1 + fringe` times green's, blue's `1 − fringe`.
    pub fringe: f64,
    /// The ladder level the radius asks for (0 = full size); see [`Plan::work_level`].
    pub level: usize,
    /// Edges repeat (Edges ▸ Repeat, or an adjustment layer); else transparent and padded.
    pub repeat: bool,
    /// Noise / 100.
    pub noise: f32,
    /// The grain's seed for this frame (layer seed × frame time).
    pub noise_seed: u32,
}

/// The ladder level for working radius `r` (buffer pixels): 0 up to [`LADDER_RADIUS`], else the
/// first halving that brings it there, at most [`MAX_LEVEL`]; always 0 with `exact`.
pub fn ladder_level(r: f64, exact: bool) -> usize {
    if exact || !r.is_finite() || r <= LADDER_RADIUS {
        return 0;
    }
    ((r / LADDER_RADIUS).log2().ceil().max(0.0) as usize).min(MAX_LEVEL)
}

/// The plan for a buffer at `scale`.
pub fn plan(ctx: &EffectCtx, scale: f64) -> Plan {
    plan_from(ctx.params, rg::curve(ctx), scale, ctx.adjustment, ctx.seed, ctx.time)
}

/// [`plan`] from the parameters, the buffer's transfer curve, its scale, whether the layer is
/// an adjustment layer, the layer seed and the time.
pub fn plan_from(pr: &Params, curve: u32, scale: f64, adjustment: bool, seed: u32, time: f64) -> Plan {
    let fin = |v: f64, d: f64| if v.is_finite() { v } else { d };
    let scale = if scale.is_finite() && scale > 0.0 { scale } else { 1.0 };
    let radius = fin(pr.f("radius"), 0.0).clamp(0.0, 100_000.0) * scale;
    let shape = pr.e("shape").min(SHAPES.len() as u32 - 1);
    let iris = Iris {
        sides: if shape == 0 { 8 } else { shape + 2 },
        rotation: fin(pr.f("rotation"), 0.0),
        roundness: if shape == 0 { 1.0 } else { fin(pr.f("aperture/bladeCurvature"), 0.0).clamp(-1.0, 1.0) },
        aspect: fin(pr.f("aperture/aspect"), 1.0).clamp(0.1, 10.0),
        fringe: 0.0,
    };
    let frame = fin(time * 1000.0, 0.0).round() as i64 as u32;
    Plan {
        curve,
        gain: (fin(pr.f("boost"), 0.0) / 100.0).clamp(0.0, f64::from(core::MAX_GAIN)) as f32,
        threshold: fin(pr.f("threshold"), 0.8).clamp(0.0, f64::from(core::MAX_THRESHOLD)) as f32,
        saturation: (fin(pr.f("highlights/saturation"), 0.0) / 100.0).clamp(0.0, 2.0) as f32,
        radius,
        iris,
        rim: fin(pr.f("aperture/rim"), 0.0).clamp(0.0, 1.0),
        bubble: pr.e("aperture/bubble").min(BUBBLE_ONION),
        smoothness: (fin(pr.f("smoothness"), 0.0) / 100.0).clamp(0.0, 1.0),
        fringe: (fin(pr.f("extras/chromaticFringe"), 0.0) / 100.0).clamp(-0.2, 0.2),
        level: ladder_level(radius, pr.e("extras/quality") == 1),
        repeat: pr.e("extras/edges") == 1 || adjustment,
        noise: (fin(pr.f("extras/noise"), 0.0) / 100.0).clamp(0.0, 1.0) as f32,
        noise_seed: hash32(seed ^ hash32(frame)),
    }
}

impl Plan {
    /// Nothing to do: no blur and no grain (the buffer stays bit for bit).
    pub fn is_noop(&self) -> bool {
        self.radius < MIN_RADIUS && self.noise <= 0.0
    }

    /// The ladder level used on a `w` × `h` buffer (fewer when it can't halve that often).
    pub fn work_level(&self, w: u32, h: u32) -> usize {
        self.level.min(level_sizes(w, h, self.level).len())
    }

    /// The kernel's reach from a pixel (buffer pixels, full size): the largest aperture
    /// (chromatic fringe, smoothness) stretched by the aspect, plus a pixel.
    pub fn reach(&self) -> f64 {
        let a = self.iris.aspect.sqrt();
        let r = self.radius * (1.0 + self.fringe.abs()) * (1.0 + SMOOTH_SPREAD * self.smoothness) + self.smoothness;
        r * a.max(1.0 / a) + 2.0
    }

    /// Transparent pixels to add on every side of a `w` × `h` buffer: the reach plus the
    /// ladder's filter margin, capped so the padded buffer stays within Radiant Glow's budget
    /// ([`rg::PAD_BUDGET_PX`], [`rg::MAX_SIDE`]); 0 with repeating edges.
    pub fn pad_px(&self, w: u32, h: u32) -> u32 {
        if self.repeat || self.radius < MIN_RADIUS || w == 0 || h == 0 {
            return 0;
        }
        // The filter margin of Auto's level, also with Exact (both pad alike).
        let want = self.reach() + 3.0 * (1u32 << ladder_level(self.radius, false)) as f64;
        if !want.is_finite() || want <= 0.0 {
            return 0;
        }
        let (w, h) = (w as f64, h as f64);
        // (w + 2d)(h + 2d) ≤ B: 4d² + 2(w + h)d + wh − B ≤ 0.
        let b = 2.0 * (w + h);
        let budget = (-b + (b * b - 16.0 * (w * h - rg::PAD_BUDGET_PX)).max(0.0).sqrt()) / 8.0;
        let side = (rg::MAX_SIDE - w.max(h)) / 2.0;
        want.ceil().min(budget).min(side).max(0.0).floor() as u32
    }
}

/// The grain origin of a buffer: its offset rounded (the grain stays on the layer when the
/// buffer is padded).
pub fn origin(offset: [f64; 2]) -> [i32; 2] {
    let r = |v: f64| if v.is_finite() { v.round().clamp(-1.0e9, 1.0e9) as i32 } else { 0 };
    [r(offset[0]), r(offset[1])]
}

// ---------------------------------------------------------------- the kernel

/// The aperture as span lists (`[dy, x0, x1, weight]` each) for the red, green and blue
/// channels (alpha follows green), and `1 / Σ weight · width` per channel. The GPU uploads
/// `data` as is.
#[derive(Clone, Debug, PartialEq)]
pub struct Kernel {
    pub data: Vec<f32>,
    /// (first span, span count, 1 / norm) of red, green and blue.
    pub lists: [(u32, u32, f32); 3],
    /// Red and blue have their own lists (Chromatic Fringe ≠ 0).
    pub split: bool,
}

impl Kernel {
    /// Channel `c`'s spans (0 red, 1 green, 2 blue).
    pub fn spans(&self, c: usize) -> &[[f32; 4]] {
        let Some(&(off, count, _)) = self.lists.get(c) else { return &[] };
        let (s, e) = (off as usize * 4, (off + count) as usize * 4);
        self.data.get(s..e).map(|d| d.as_chunks::<4>().0).unwrap_or(&[])
    }
}

type Weighted = Vec<(f32, Vec<(i32, f64, f64)>)>;

/// One channel's weighted spans at radius `rho` (Smoothness, rims, bubble).
fn channel(pl: &Plan, rho: f64) -> Weighted {
    let radii: Vec<(f64, f32)> = if pl.smoothness > 0.0 {
        let d = pl.smoothness * (SMOOTH_SPREAD * rho).max(1.0);
        let third = 1.0 / 3.0;
        vec![((rho - d).max(0.5 * rho), third), (rho, third), (rho + d, third)]
    } else {
        vec![(rho, 1.0)]
    };
    let rim = pl.rim as f32;
    let mut out: Weighted = Vec::new();
    for (r, u) in radii {
        let ring = (0.15 * r).max(1.0);
        match pl.bubble {
            BUBBLE_RIM => {
                out.push((u * (1.0 + rim), pl.iris.spans(r)));
                if r - ring > 0.5 {
                    out.push((-u * (rim + 0.8), pl.iris.spans(r - ring)));
                }
            }
            BUBBLE_ONION => {
                out.push((u, pl.iris.spans(r)));
                let q = u * (0.5 + rim);
                let thin = (0.08 * r).max(1.0);
                for j in 0..3 {
                    let rj = r * (1.0 - 0.3 * j as f64);
                    if rj < MIN_RADIUS {
                        continue;
                    }
                    out.push((q, pl.iris.spans(rj)));
                    if rj - thin > 0.5 {
                        out.push((-q, pl.iris.spans(rj - thin)));
                    }
                }
            }
            _ => {
                if rim > 0.0 && r - ring > 0.5 {
                    out.push((u * (1.0 + rim), pl.iris.spans(r)));
                    out.push((-u * rim, pl.iris.spans(r - ring)));
                } else {
                    out.push((u, pl.iris.spans(r)));
                }
            }
        }
    }
    out
}

/// Append `w` to `data`: (first span, count, 1 / norm), `None` when its norm isn't positive.
/// The spans are mirrored (`−dy`, `[−x1, −x0]`): a gather reads the kernel turned by 180°, so a
/// point light then shows the aperture as drawn (a pentagon's vertex at Rotation's angle).
fn append(data: &mut Vec<f32>, w: &Weighted) -> Option<(u32, u32, f32)> {
    let off = (data.len() / 4) as u32;
    let mut norm = 0.0f32;
    for (wt, spans) in w {
        for &(dy, x0, x1) in spans {
            data.extend_from_slice(&[-dy as f32, -x1 as f32, -x0 as f32, *wt]);
            norm += wt * (x1 - x0) as f32;
        }
    }
    let count = (data.len() / 4) as u32 - off;
    (norm > 0.0 && norm.is_finite()).then_some((off, count, 1.0 / norm))
}

/// Kernels recently built (the same parameters on every frame of a playback).
static CACHE: Mutex<Vec<(Vec<u64>, Arc<Kernel>)>> = Mutex::new(Vec::new());
const CACHE_SIZE: usize = 24; // A blur map uses up to 7 radii a frame (was 8)

/// The aperture of `pl` at radius `r` (working pixels); `None` when it doesn't blur.
pub fn kernel(pl: &Plan, r: f64) -> Option<Arc<Kernel>> {
    if !r.is_finite() || r < MIN_RADIUS {
        return None;
    }
    let i = &pl.iris;
    let key = vec![
        r.to_bits(),
        u64::from(i.sides),
        i.rotation.to_bits(),
        i.roundness.to_bits(),
        i.aspect.to_bits(),
        pl.rim.to_bits(),
        u64::from(pl.bubble),
        pl.smoothness.to_bits(),
        pl.fringe.to_bits(),
    ];
    if let Ok(c) = CACHE.lock()
        && let Some((_, k)) = c.iter().find(|(k, _)| *k == key)
    {
        return Some(k.clone());
    }
    let k = Arc::new(build_kernel(pl, r)?);
    if let Ok(mut c) = CACHE.lock() {
        if c.len() >= CACHE_SIZE {
            c.remove(0);
        }
        c.push((key, k.clone()));
    }
    Some(k)
}

fn build_kernel(pl: &Plan, r: f64) -> Option<Kernel> {
    let mut data = Vec::new();
    let split = pl.fringe.abs() > 1e-4;
    let g = append(&mut data, &channel(pl, r))?;
    if !split {
        return Some(Kernel { data, lists: [g, g, g], split });
    }
    let red = append(&mut data, &channel(pl, r * (1.0 + pl.fringe)))?;
    let blue = append(&mut data, &channel(pl, (r * (1.0 - pl.fringe)).max(MIN_RADIUS)))?;
    Some(Kernel { data, lists: [red, g, blue], split })
}

// ---------------------------------------------------------------- per-pixel steps

/// Straight colour of a premultiplied pixel (`a > EPS_A`).
fn straight(c: [f32; 3], a: f32) -> [f32; 3] {
    [c[0] / a, c[1] / a, c[2] / a]
}

/// The boosted linear premultiplied pixel (`bk_pre`).
pub fn pre_px(pl: &Plan, p: Px) -> Px {
    let l = rg::lin(pl.curve, p);
    let a = p[3];
    if pl.gain <= 0.0 || a <= EPS_A {
        return [l[0], l[1], l[2], a];
    }
    let c = core::boost_rgb(straight(l, a), pl.gain, pl.threshold, pl.saturation);
    [c[0] * a, c[1] * a, c[2] * a, a]
}

/// [`pre_px`] of every pixel of `src`, in parallel (a loop on one thread before:
/// the same pixels).
pub fn pre_image(pl: &Plan, src: &Image) -> Image {
    use rayon::prelude::*;
    Image { width: src.width, height: src.height, data: src.data.par_iter().map(|p| pre_px(pl, *p)).collect() }
}

fn unit(h: u32) -> f32 {
    (h >> 8) as f32 * (1.0 / 16_777_216.0)
}

/// The grain at layer pixel `(ix, iy)` (`bk_grain`): a triangle distribution on (−1, 1).
pub fn grain(seed: u32, ix: i32, iy: i32) -> f32 {
    let h1 = hash32(ix as u32 ^ hash32(iy as u32 ^ seed));
    let h2 = hash32(h1 ^ 0x9e37_79b9);
    unit(h1) + unit(h2) - 1.0
}

/// The output pixel at `(x, y)` from the blurred linear pixel `q` (`bk_post`): unboost, grain,
/// encode.
pub fn post_px(pl: &Plan, q: Px, x: u32, y: u32, origin: [i32; 2]) -> Px {
    let a = q[3];
    let mut c = [q[0], q[1], q[2]];
    if a > EPS_A {
        if pl.gain > 0.0 {
            let u = core::unboost_rgb(straight(c, a), pl.gain, pl.threshold, pl.saturation);
            c = [u[0] * a, u[1] * a, u[2] * a];
        }
        if pl.noise > 0.0 {
            let n = grain(pl.noise_seed, (x as i32).wrapping_sub(origin[0]), (y as i32).wrapping_sub(origin[1]));
            let l = core::lum(straight(c, a)).max(0.0).sqrt();
            let amp = n * pl.noise * NOISE_SCALE * l * a;
            c = [c[0] + amp, c[1] + amp, c[2] + amp];
        }
    }
    if pl.curve == 0 {
        return [c[0], c[1], c[2], a];
    }
    if a.is_nan() || a <= EPS_A {
        return [0.0, 0.0, 0.0, a.max(0.0)];
    }
    let e = |v: f32| rg::encode(pl.curve, v / a) * a;
    [e(c[0]), e(c[1]), e(c[2]), a]
}

/// The blur of the working image `work` with aperture `k` (`bk_prefix` + `bk_gather`).
pub fn gather_image(work: &Image, k: &Kernel, repeat: bool) -> Image {
    gather_image_where(work, k, repeat, &|_, _| true)
}

/// [`gather_image`] at the pixels where `live` is true, transparent elsewhere
/// (the Blur Map's bins skip the pixels no member of the bin reaches). by rows
/// ([`core::gather_row`]: the same sums, the spans outside the pixels), with the prefix sums of
/// only the rows a live pixel's spans read, and the rows without a live pixel skipped.
pub fn gather_image_where(work: &Image, k: &Kernel, repeat: bool, live: &(dyn Fn(u32, u32) -> bool + Sync)) -> Image {
    use rayon::prelude::*;
    let (w, h) = (work.width, work.height);
    let mut out = Image::new(w, h);
    if w == 0 || h == 0 {
        return out;
    }
    let lists: &[usize] = if k.split { &[1, 0, 2] } else { &[1] };
    let mut dys: Vec<i32> = lists.iter().flat_map(|&c| k.spans(c).iter().map(|s| s[0] as i32)).collect();
    dys.sort_unstable();
    dys.dedup();
    let any_row: Vec<bool> = (0..h).into_par_iter().map(|y| (0..w).any(|x| live(x, y))).collect();
    let mut read = vec![false; h as usize];
    let hi = h as i32 - 1;
    for y in (0..h as i32).filter(|&y| any_row.get(y as usize).copied().unwrap_or(false)) {
        for &dy in &dys {
            let sy = y.saturating_add(dy);
            if ((0..=hi).contains(&sy) || repeat)
                && let Some(r) = read.get_mut(sy.clamp(0, hi) as usize)
            {
                *r = true;
            }
        }
    }
    let pre = core::block_prefix_rows(work, &|y| read.get(y).copied().unwrap_or(false));
    let inv = |c: usize| k.lists.get(c).map_or(0.0, |l| l.2);
    let wu = w as usize;
    out.data.par_chunks_mut(wu).enumerate().for_each_init(
        || (vec![false; wu], vec![[0.0f32; 4]; wu], vec![[0.0f32; 4]; wu], vec![[0.0f32; 4]; wu]),
        |(on, r_buf, g_buf, b_buf), (y, row)| {
            if !any_row.get(y).copied().unwrap_or(false) {
                return;
            }
            let yu = y as u32;
            for (x, slot) in on.iter_mut().enumerate() {
                *slot = live(x as u32, yu);
            }
            let fill = |c: usize, buf: &mut [[f32; 4]]| {
                buf.fill([0.0; 4]);
                core::gather_row(&pre, work, k.spans(c), yu, repeat, on, buf);
                let s = inv(c);
                for p in buf.iter_mut() {
                    *p = [p[0] * s, p[1] * s, p[2] * s, p[3] * s];
                }
            };
            fill(1, g_buf);
            if !k.split {
                for ((o, p), &l) in row.iter_mut().zip(g_buf.iter()).zip(on.iter()) {
                    if l {
                        *o = *p;
                    }
                }
                return;
            }
            fill(0, r_buf);
            fill(2, b_buf);
            for (x, o) in row.iter_mut().enumerate() {
                if on.get(x).copied().unwrap_or(false)
                    && let (Some(r), Some(g), Some(b)) = (r_buf.get(x), g_buf.get(x), b_buf.get(x))
                {
                    *o = [r[0], g[1], b[2], g[3]];
                }
            }
        },
    );
    out
}

// ---------------------------------------------------------------- the CPU render

fn render(ctx: &EffectCtx, mut b: Buf) -> Buf {
    if b.img.is_empty() {
        return b;
    }
    let pl = plan(ctx, b.scale);
    if pl.is_noop() {
        return b;
    }
    b.pad(pl.pad_px(b.img.width, b.img.height));
    // With a Blur Map layer, the layered gather.
    if let Some((mp, o)) = crate::bokeh_map::plan(ctx) {
        let s = crate::bokeh_map::signed_plane(ctx, &b, &o, &mp);
        b.img = crate::bokeh_map::process(&pl, &mp, &b.img, &s, origin(b.offset));
        return b;
    }
    b.img = process(&pl, &b.img, origin(b.offset));
    b
}

/// The effect on a (padded) buffer: the GPU path's steps, on the CPU.
pub fn process(pl: &Plan, src: &Image, origin: [i32; 2]) -> Image {
    let (w, h) = (src.width, src.height);
    if w == 0 || h == 0 {
        return src.clone();
    }
    let pre = pre_image(pl, src); // In parallel
    let lvl = pl.work_level(w, h);
    let levels = if lvl > 0 { pyramid::down(&pre, lvl, false, None) } else { Vec::new() };
    let work = levels.last().unwrap_or(&pre);
    let r = pl.radius * (work.width as f64 / w as f64);
    let blurred = match kernel(pl, r) {
        Some(k) => gather_image(work, &k, pl.repeat),
        None => work.clone(),
    };
    let (sx, sy) = (ratio(blurred.width, w), ratio(blurred.height, h));
    gen_image(w, h, |x, y| {
        let q = if lvl > 0 { bilerp(&blurred, (x as f32 + 0.5) * sx, (y as f32 + 0.5) * sy) } else { blurred.get(x as i64, y as i64) };
        post_px(pl, q, x as u32, y as u32, origin)
    })
}

#[cfg(test)]
#[path = "bokeh_tests.rs"]
mod tests;

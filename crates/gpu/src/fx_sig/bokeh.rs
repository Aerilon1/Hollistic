//! Bokeh Blur on the GPU (`shaders/fx_sig_bokeh.wgsl`, kernels `bk_*`). The CPU
//! render `effectcraft_effects::bokeh` is the oracle and describes the steps; both share its
//! [`Plan`] and [`bk::kernel`] (uploaded as the `data` buffer).
//!
//! Passes: `bk_pre` (full size: linear light, boost), the ladder's levels (`sig_pyr_down`, plain),
//! `bk_prefix` and `bk_gather` at the working size, `bk_post` (full size: bilinear upsample,
//! unboost, grain, encode). The 3D renderer's `bokeh_*` kernels (`bokeh.rs`) are not used.

use effectcraft_effects::EffectCtx;
use effectcraft_effects::LayerPixels;
use effectcraft_effects::bokeh::{self as bk, Kernel, Plan};
use effectcraft_effects::bokeh_core::{blocks, packed_width};
use effectcraft_effects::bokeh_map::{self as bm, Bins, MapPlan};
use effectcraft_effects::pyramid::ratio;

use crate::context::{Enc, GpuImage, Params};
use crate::effects::GBuf;
use crate::pyramid::{FirstLevel, Pyramid};

pub(crate) fn apply(e: &mut Enc, ctx: &EffectCtx, mut b: GBuf) -> Option<GBuf> {
    let pl = bk::plan(ctx, b.scale);
    if pl.is_noop() {
        return Some(b);
    }
    let pad = pl.pad_px(b.img.width, b.img.height);
    super::pad(e, &mut b, ctx, f64::from(pad))?;
    // With a Blur Map layer, the layered gather.
    if let Some((mp, o)) = bm::plan(ctx) {
        let map = fit(e, ctx, &b, &o)?;
        let out = run_map(e, &pl, &mp, &b.img, &map, bk::origin(b.offset))?;
        return Some(GBuf { img: out, ..b });
    }
    let out = run(e, &pl, &b.img, bk::origin(b.offset))?;
    Some(GBuf { img: out, ..b })
}

/// The uniforms of `bk_pre`.
fn pre_params(pl: &Plan) -> Params {
    let mut p = Params::default();
    p.u[0] = [pl.curve, 0, 0, 0];
    p.f[0] = [pl.gain, pl.threshold, pl.saturation, 0.0];
    p
}

/// The uniforms of `bk_gather`.
fn gather_params(pl: &Plan, k: &Kernel) -> Params {
    let [r, g, b] = k.lists;
    let mut p = Params::default();
    p.u[0] = [g.0, g.1, u32::from(pl.repeat) | u32::from(k.split) << 1, 0];
    p.u[1] = [r.0, r.1, b.0, b.1];
    p.f[0] = [g.2, r.2, b.2, 0.0];
    p
}

/// The uniforms of `bk_post` (`resample`: the blurred image is a ladder level).
fn post_params(pl: &Plan, resample: bool, ratios: (f32, f32), origin: [i32; 2]) -> Params {
    let mut p = Params::default();
    let flags = u32::from(resample) | u32::from(pl.noise > 0.0) << 1;
    p.u[0] = [pl.curve, flags, pl.noise_seed, 0];
    p.u[1] = [origin[0] as u32, origin[1] as u32, 0, 0];
    p.f[0] = [pl.gain, pl.threshold, pl.saturation, pl.noise];
    p.f[1] = [ratios.0, ratios.1, 0.0, 0.0];
    p
}

/// The effect's passes on the (padded) `src`; `None` when the packed prefix doesn't fit the
/// device (the frame then renders on the CPU). The bench calls it directly.
pub(crate) fn run(e: &mut Enc, pl: &Plan, src: &GpuImage, origin: [i32; 2]) -> Option<GpuImage> {
    let (w, h) = (src.width, src.height);
    let pre = e.scratch(w, h);
    e.pixels("bk_pre", &pre_params(pl), src, None, &pre, None);

    let lvl = pl.work_level(w, h);
    let pyramid = (lvl > 0).then(|| Pyramid::down(e, &pre, lvl, FirstLevel::Plain));
    let work = pyramid.as_ref().and_then(|p| p.levels.last()).unwrap_or(&pre).clone();

    let r = pl.radius * (work.width as f64 / w as f64);
    let blurred = match bk::kernel(pl, r) {
        Some(k) => gather(e, pl, &k, &work)?,
        None => work,
    };

    let ratios = (ratio(blurred.width, w), ratio(blurred.height, h));
    let out = e.scratch(w, h);
    e.pixels("bk_post", &post_params(pl, lvl > 0, ratios, origin), &blurred, None, &out, None);
    Some(out)
}

/// `bk_prefix` + `bk_gather` of `work` with aperture `k`; `None` when the packed prefix doesn't fit
/// the device.
fn gather(e: &mut Enc, pl: &Plan, k: &Kernel, work: &GpuImage) -> Option<GpuImage> {
    let pw = packed_width(work.width);
    if !e.g.fits(pw, work.height) {
        return None;
    }
    let prefix = e.scratch(pw, work.height);
    let groups = (blocks(work.width).div_ceil(16), work.height.div_ceil(16));
    e.dispatch("bk_prefix", &Params::default(), crate::context::KernelImages { src: work, aux: None, out: &prefix }, None, groups);
    let data = e.data(&k.data);
    let out = e.scratch(work.width, work.height);
    e.pixels("bk_gather", &gather_params(pl, k), &prefix, Some(work), &out, Some(&data));
    Some(out)
}

// ---------------------------------------------------------------- Blur Map

/// The map layer `o` resampled into `b`'s grid (`util::fit_layer`, centred: `fx_key::fitted`'s
/// steps with the layer the plan already read).
fn fit(e: &mut Enc, ctx: &EffectCtx, b: &GBuf, o: &LayerPixels) -> Option<GpuImage> {
    let (w, h) = (b.img.width, b.img.height);
    if o.buf.img.is_empty() {
        return Some(e.image(w, h));
    }
    let (dx, dy) = ((o.size[0] - ctx.layer_size[0]) * 0.5, (o.size[1] - ctx.layer_size[1]) * 0.5);
    let inv = 1.0 / b.scale.max(1e-9);
    let mut data = Vec::with_capacity((w + h) as usize);
    data.extend((0..w).map(|x| (((x as f64 + 0.5 - b.offset[0]) * inv + dx) * o.buf.scale + o.buf.offset[0]) as f32));
    data.extend((0..h).map(|y| (((y as f64 + 0.5 - b.offset[1]) * inv + dy) * o.buf.scale + o.buf.offset[1]) as f32));
    let src = e.g.upload_image(&o.buf.img)?;
    let buf = e.data(&data);
    let out = e.scratch(w, h);
    e.pixels("fxk_fit", &Params::default(), &src, None, &out, Some(&buf));
    Some(out)
}

/// `bk_bin`'s uniforms.
fn bin_params(mode: u32, side: u32, resample: bool, hat: [f32; 3], ratios: (f32, f32)) -> Params {
    let mut p = Params::default();
    p.u[0] = [mode, side, u32::from(resample), 0];
    p.f[0] = [hat[0], hat[1], hat[2], 0.0];
    p.f[1] = [ratios.0, ratios.1, 0.0, 0.0];
    p
}

/// `bk_layer`'s uniforms.
fn layer_params(mode: u32, pair: u32, resample: bool, ratios: (f32, f32)) -> Params {
    let mut p = Params::default();
    p.u[0] = [mode, pair, u32::from(resample), 0];
    p.f[1] = [ratios.0, ratios.1, 0.0, 0.0];
    p
}

/// `bk_layer` mode `mode` (pair `pair`) of accumulator `acc` with `layer` (bilinear from a smaller
/// level).
fn layer(e: &mut Enc, mode: u32, pair: u32, acc: &GpuImage, layer: &GpuImage) -> GpuImage {
    let (w, h) = (acc.width, acc.height);
    let resample = (layer.width, layer.height) != (w, h);
    let out = e.scratch(w, h);
    e.pixels("bk_layer", &layer_params(mode, pair, resample, (ratio(layer.width, w), ratio(layer.height, h))), acc, Some(layer), &out, None);
    out
}

/// `bk_bin` mode `mode` (side `side`) of level `work` against the signed plane `s`.
fn bin(e: &mut Enc, mode: u32, side: u32, hat: [f32; 3], work: &GpuImage, s: &GpuImage) -> GpuImage {
    let resample = (work.width, work.height) != (s.width, s.height);
    let (w, h, ratios) = if mode == 2 {
        (s.width, s.height, (ratio(work.width, s.width), ratio(work.height, s.height)))
    } else {
        (work.width, work.height, (ratio(s.width, work.width), ratio(s.height, work.height)))
    };
    let out = e.scratch(w, h);
    e.pixels("bk_bin", &bin_params(mode, side, resample, hat, ratios), work, Some(s), &out, None);
    out
}

/// The gather of `img` at working radius `r` (`green`: every channel on green's aperture), or
/// `img` when that radius doesn't blur.
fn gather_at(e: &mut Enc, pl: &Plan, img: GpuImage, r: f64, green: bool) -> Option<GpuImage> {
    match bk::kernel(pl, r) {
        Some(k) if green => gather(e, pl, &bm::green_only(&k), &img),
        Some(k) => gather(e, pl, &k, &img),
        None => Some(img),
    }
}

/// The Blur Map's passes on the (padded) `src` with the fitted `map` (`bokeh_map::process`'s
/// steps: every bin, empty ones too). The bench calls it directly.
pub(crate) fn run_map(e: &mut Enc, pl: &Plan, mp: &MapPlan, src: &GpuImage, map: &GpuImage, origin: [i32; 2]) -> Option<GpuImage> {
    let (w, h) = (src.width, src.height);
    let pre = e.scratch(w, h);
    e.pixels("bk_pre", &pre_params(pl), src, None, &pre, None);
    let mut sp = Params::default();
    sp.u[0] = [u32::from(mp.alpha), u32::from(mp.invert), 0, 0];
    sp.f[0] = [mp.focus, mp.range, 0.0, 0.0];
    let s = e.scratch(w, h);
    e.pixels("bk_signed", &sp, map, None, &s, None);

    let bins = Bins::new(pl.radius);
    // Quality ▸ Exact asked for level 0 at a radius the ladder would have reduced.
    let exact = pl.level == 0 && bk::ladder_level(pl.radius, false) > 0;
    let levels: Vec<usize> = bins.radii.iter().map(|&r| bm::bin_level(r, exact, w, h)).collect();
    let top = levels.iter().copied().max().unwrap_or(0);
    let pyramid = (top > 0).then(|| Pyramid::down(e, &pre, top, FirstLevel::Plain));
    let work = |l: usize| -> Option<GpuImage> { if l == 0 { Some(pre.clone()) } else { pyramid.as_ref().and_then(|p| p.levels.get(l - 1)).cloned() } };
    let h0 = bins.hat_of(0);

    let blended = if mp.prevent {
        let (mut far, mut fa, mut near, mut na) = (e.image(w, h), e.image(w, h), e.image(w, h), e.image(w, h));
        for i in (0..bins.count()).rev() {
            let (Some(&r), Some(&l)) = (bins.radii.get(i), levels.get(i)) else { continue };
            let wk = work(l)?;
            let hh = bins.hat_of(i + 1);
            let rl = r * (wk.width as f64 / w as f64);
            let xi = bin(e, 0, 1, hh, &wk, &s);
            let xi = gather_at(e, pl, xi, rl, false)?;
            let yi = bin(e, 0, 2, hh, &wk, &s);
            let yi = gather_at(e, pl, yi, rl, false)?;
            let zi = bin(e, 1, 1, hh, &wk, &s);
            let zi = gather_at(e, pl, zi, rl, true)?;
            far = layer(e, 0, 0, &far, &yi);
            fa = layer(e, 2, 1, &fa, &zi);
            near = layer(e, 1, 0, &near, &xi);
            na = layer(e, 3, 0, &na, &zi);
        }
        let x0 = bin(e, 0, 0, h0, &pre, &s);
        let z0 = bin(e, 1, 0, h0, &pre, &s);
        far = layer(e, 0, 0, &far, &x0);
        fa = layer(e, 2, 1, &fa, &z0);
        near = layer(e, 1, 0, &near, &far);
        na = layer(e, 3, 0, &na, &fa);
        layer(e, 4, 0, &near, &na)
    } else {
        let zeros = e.zeros(w, h);
        let w0 = bin(e, 2, 0, h0, &pre, &s);
        let mut acc = layer(e, 5, 0, &zeros, &w0);
        for i in 0..bins.count() {
            let (Some(&r), Some(&l)) = (bins.radii.get(i), levels.get(i)) else { continue };
            let wk = work(l)?;
            let rl = r * (wk.width as f64 / w as f64);
            let g = gather_at(e, pl, wk, rl, false)?;
            let wi = bin(e, 2, 0, bins.hat_of(i + 1), &g, &s);
            acc = layer(e, 5, 0, &acc, &wi);
        }
        acc
    };

    let out = e.scratch(w, h);
    e.pixels("bk_post", &post_params(pl, false, (1.0, 1.0), origin), &blended, None, &out, None);
    Some(out)
}

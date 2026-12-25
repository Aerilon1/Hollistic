//! Radiant Glow on the GPU (`shaders/fx_sig_glow.wgsl`, kernels `rg_*`). The CPU
//! render `effectcraft_effects::radiant_glow` is the oracle and describes the steps; both share
//! its [`Plan`].
//!
//! Full-size passes: the first downsample (with the glow source's prepass folded in) reads the
//! buffer, the composite (with the last tent upsample folded in) writes it. Layer Matte adds two:
//! the matted source and the level-0 glow `U_0`.

use effectcraft_effects::EffectCtx;
use effectcraft_effects::pyramid::{level_sizes, ratio};
use effectcraft_effects::radiant_glow::{self as rg, Plan, SOURCE_MATTE, SOURCE_WHOLE};

use crate::context::{Enc, GpuImage, Params};
use crate::effects::GBuf;
use crate::pyramid::{FirstLevel, Pyramid};

/// The uniforms every `rg_` kernel reads (prepass `mode`, curve, threshold, tint, up taps).
fn base(pl: &Plan, mode: u32) -> Params {
    let mut p = Params::default();
    p.u[0] = [pl.curve, mode, u32::from(pl.tint.is_some()), 0];
    p.f[0] = [pl.threshold, pl.knee, 0.0, 0.0];
    let t = pl.tint.unwrap_or([0.0; 3]);
    p.f[1] = [t[0], t[1], t[2], 0.0];
    p.f[4] = [pl.tent.along[0], pl.tent.along[1], pl.tent.across[0], pl.tent.across[1]];
    p.f[5] = [pl.tent.inv, 0.0, 0.0, 0.0];
    p.u[2] = [pl.tent.n, 0, 0, 0];
    p
}

/// `ratio(small, out)` on both axes, (0, 0) without `small`.
fn ratios(small: Option<&GpuImage>, w: u32, h: u32) -> (f32, f32) {
    small.map(|s| (ratio(s.width, w), ratio(s.height, h))).unwrap_or((0.0, 0.0))
}

pub(crate) fn apply(e: &mut Enc, ctx: &EffectCtx, mut b: GBuf) -> Option<GBuf> {
    let pad = rg::pad_px(ctx, b.scale, b.img.width, b.img.height);
    super::pad(e, &mut b, ctx, f64::from(pad))?;
    let pl = rg::plan(ctx, b.scale, b.img.width, b.img.height);
    if pl.gain <= 0.0 {
        return Some(b);
    }
    let (w, h) = (b.img.width, b.img.height);

    // Layer Matte with a layer chosen: the glow source is this layer × the matte's alpha.
    let matte = if pl.source == SOURCE_MATTE { crate::fx_key::fitted(e, ctx, &b, rg::MATTE_LAYER, true, false)? } else { None };
    let matted = matte.map(|m| {
        let out = e.scratch(w, h);
        e.pixels("rg_matte", &Params::default(), &b.img, Some(&m), &out, None);
        out
    });
    let out = glow(e, &pl, &b.img, matted.as_ref());
    Some(GBuf { img: out, ..b })
}

/// The glow of plan `pl` composited over `img` (`matted` = the matted glow source of Layer
/// Matte). Flicker's glow kick calls it with `kick_plan`.
pub(crate) fn glow(e: &mut Enc, pl: &Plan, img: &GpuImage, matted: Option<&GpuImage>) -> GpuImage {
    let (w, h) = (img.width, img.height);
    let (gsrc, mode) = match matted {
        Some(s) => (s.clone(), SOURCE_WHOLE),
        None => (img.clone(), pl.mode()),
    };

    // Down: level 1 with the prepass (Karis-weighted), then the family's plain levels.
    let mut levels: Vec<GpuImage> = Vec::with_capacity(pl.levels);
    if let Some(&(lw, lh)) = level_sizes(w, h, pl.levels).first() {
        let mut p = base(pl, mode);
        p.f[3] = [ratio(w, lw), ratio(h, lh), 0.0, 0.0];
        let l1 = e.scratch(lw, lh);
        e.pixels("rg_down1", &p, &gsrc, None, &l1, None);
        let rest = Pyramid::down(e, &l1, pl.levels.saturating_sub(1), FirstLevel::Plain);
        levels.push(l1);
        levels.extend(rest.levels);
    }

    // Up: U_k = W_k ⊙ L_k + tent(U_k+1).
    let mut acc: Option<GpuImage> = None;
    for (k, level) in levels.iter().enumerate().rev() {
        let mut p = base(pl, mode);
        let (sx, sy) = ratios(acc.as_ref(), level.width, level.height);
        p.u[1] = [1, u32::from(acc.is_some()), 0, 0];
        p.f[2] = pl.weights.get(k).copied().unwrap_or([0.0; 4]);
        p.f[3] = [sx, sy, 0.0, 0.0];
        let out = e.scratch(level.width, level.height);
        e.pixels("rg_up", &p, level, acc.as_ref(), &out, None);
        acc = Some(out);
    }

    // The composite, with the last upsample (and the level-0 term) folded in.
    let (sx, sy) = ratios(acc.as_ref(), w, h);
    let mut p = base(pl, mode);
    p.f[3] = [sx, sy, pl.roll, 0.0];
    let out = e.scratch(w, h);
    match matted {
        Some(s) => {
            let mut q = base(pl, SOURCE_WHOLE);
            q.u[1] = [1, u32::from(acc.is_some()), 1, 0];
            q.f[2] = pl.w0;
            q.f[3] = [sx, sy, 0.0, 0.0];
            let u0 = e.scratch(w, h);
            e.pixels("rg_up", &q, s, acc.as_ref(), &u0, None);
            p.u[1] = [0, 1, pl.composite, u32::from(pl.keep_alpha)];
            e.pixels("rg_composite", &p, img, Some(&u0), &out, None);
        }
        None => {
            p.u[1] = [u32::from(acc.is_some()), 0, pl.composite, u32::from(pl.keep_alpha)];
            p.f[2] = pl.w0;
            e.pixels("rg_composite", &p, img, acc.as_ref(), &out, None);
        }
    }
    out
}

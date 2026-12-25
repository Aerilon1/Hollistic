//! The GPU image pyramid of the signature effects (Radiant Glow, Bokeh
//! Blur's large radii): 13-tap downsample (Karis-weighted first level on request, with an
//! optional per-texel prepass), tent upsample with per-level weights and an optional composite
//! on the last level. Kernels `sig_pyr_down`, `sig_pyr_down_karis` and `sig_pyr_up` in
//! `shaders/fx_sig_common.wgsl`; the CPU twin and the arithmetic's description are
//! `effectcraft_effects::pyramid` (same taps, same order, same [`ratio`] uniforms), which the
//! tests hold the GPU to.
//!
//! Every level is a scratch image from the [`Enc`] pool, released when the [`Pyramid`] drops.

// The signature effects are its users; until then only the tests call it.
#![cfg_attr(not(test), allow(dead_code))]

use effectcraft_effects::pyramid::{level_sizes, ratio};

use crate::context::{Enc, GpuImage, Params};

/// How the first level is made.
pub(crate) enum FirstLevel<'a> {
    /// The plain 13-tap filter.
    Plain,
    /// Karis-weighted taps (a firefly can't flood its neighbourhood).
    Karis,
    /// Kernel `entry` (same size, `src` → `out`, with `params`) runs on every texel of the
    /// source first, e.g. an effect's threshold; then the first level, Karis-weighted when
    /// `karis`.
    Prepass { entry: &'a str, params: &'a Params, karis: bool },
}

/// What [`Pyramid::up`] returns.
pub(crate) enum LastLevel<'a> {
    /// `U_1`, at level 1's size (half the source).
    Level1,
    /// A last tent upsample of `U_1` to the source size.
    Full,
    /// Kernel `entry` with `src` = the source (before any prepass), `aux` = [`LastLevel::Full`]'s
    /// image and `params`, at the source size (the effect's composite).
    Composite { entry: &'a str, params: &'a Params },
}

/// A source image and its down levels (level 1 first).
pub(crate) struct Pyramid {
    pub source: GpuImage,
    pub levels: Vec<GpuImage>,
}

impl Pyramid {
    /// Levels 1..=`levels` of `src` (fewer when it reaches 1 × 1; none when it's empty).
    pub(crate) fn down(e: &mut Enc, src: &GpuImage, levels: usize, first: FirstLevel) -> Pyramid {
        let sizes = level_sizes(src.width, src.height, levels);
        let mut out: Vec<GpuImage> = Vec::with_capacity(sizes.len());
        if sizes.is_empty() {
            return Pyramid { source: src.clone(), levels: out };
        }
        let (top, karis) = match first {
            FirstLevel::Plain => (src.clone(), false),
            FirstLevel::Karis => (src.clone(), true),
            FirstLevel::Prepass { entry, params, karis } => {
                let pre = e.scratch(src.width, src.height);
                e.pixels(entry, params, src, None, &pre, None);
                (pre, karis)
            }
        };
        for (i, (w, h)) in sizes.into_iter().enumerate() {
            let img = {
                let above = if i == 0 { &top } else { out.last().unwrap_or(&top) };
                let mut p = Params::default();
                p.f[0] = [ratio(above.width, w), ratio(above.height, h), 0.0, 0.0];
                let entry = if karis && i == 0 { "sig_pyr_down_karis" } else { "sig_pyr_down" };
                let img = e.scratch(w, h);
                e.pixels(entry, &p, above, None, &img, None);
                img
            };
            out.push(img);
        }
        Pyramid { source: src.clone(), levels: out }
    }

    /// The way up: `U_n = w_n·L_n`, `U_k = w_k·L_k + tent(U_k+1)` with `w_k = weights[k − 1]` (1
    /// when missing), then `last`. `None` without levels.
    pub(crate) fn up(&self, e: &mut Enc, weights: &[f32], last: LastLevel) -> Option<GpuImage> {
        let mut acc: Option<GpuImage> = None;
        for (k, level) in self.levels.iter().enumerate().rev() {
            let w = weights.get(k).copied().unwrap_or(1.0);
            let (sx, sy) = acc.as_ref().map(|s| (ratio(s.width, level.width), ratio(s.height, level.height))).unwrap_or((0.0, 0.0));
            let mut p = Params::default();
            p.f[0] = [w, sx, sy, 0.0];
            p.u[0] = [u32::from(acc.is_some()), 1, 0, 0];
            let out = e.scratch(level.width, level.height);
            e.pixels("sig_pyr_up", &p, level, acc.as_ref(), &out, None);
            acc = Some(out);
        }
        let u1 = acc?;
        match last {
            LastLevel::Level1 => Some(u1),
            LastLevel::Full => Some(self.full(e, &u1)),
            LastLevel::Composite { entry, params } => {
                let full = self.full(e, &u1);
                let out = e.scratch(self.source.width, self.source.height);
                e.pixels(entry, params, &self.source, Some(&full), &out, None);
                Some(out)
            }
        }
    }

    /// `U_1` tent-upsampled to the source size.
    fn full(&self, e: &mut Enc, u1: &GpuImage) -> GpuImage {
        let (w, h) = (self.source.width, self.source.height);
        let mut p = Params::default();
        p.f[0] = [0.0, ratio(u1.width, w), ratio(u1.height, h), 0.0];
        p.u[0] = [1, 0, 0, 0];
        let out = e.scratch(w, h);
        e.pixels("sig_pyr_up", &p, &self.source, Some(u1), &out, None);
        out
    }
}

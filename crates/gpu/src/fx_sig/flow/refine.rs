//! The variational refinement on the GPU (`flow::refine`): per fixed-point
//! iteration `ofl_refine_coef` (the per-pixel data-term coefficients and smoothness weight at
//! the current increment), then `inner` red-black SOR sweeps (`ofl_sor_red` / `ofl_sor_black`:
//! each colour reads only the other one, so a dispatch never races itself), and finally
//! `ofl_refine_apply` (field += increment). Consecutive dispatches on one buffer are separate
//! compute passes: wgpu orders them (on Direct3D 12 with a UAV barrier, storage read-write being
//! an exclusive use). the smoothness weight plane (`flow::smooth`, edge-aware) is
//! bound when there is one; otherwise every pixel weighs 1 (no buffer).

use effectcraft_flow::RefineOpts;

use super::graph::{B, Graph, Params, groups16};
use super::pyramid::GLevel;

/// Buffers both directions share (level-0 sized, reused level by level).
pub(crate) struct Scratch {
    /// The background hypothesis.
    pub(crate) bg: B,
    /// DIS patch vectors.
    pub(crate) vecs: B,
    /// The refinement's increment.
    pub(crate) du: B,
    /// The per-pixel system.
    pub(crate) sys: B,
}

impl Scratch {
    pub(crate) fn new(g: &mut Graph, w: usize, h: usize, patches: usize) -> Scratch {
        let n = w * h;
        Scratch { bg: g.buf(2 * n), vecs: g.buf(2 * patches.max(1)), du: g.buf(2 * n), sys: g.buf(6 * n) }
    }
}

/// Refine `field` (A → B on this level's grid) in place; `weight`: the level's
/// smoothness weight plane (`None`: 1 everywhere).
/// `guide`: the level's guide terms (`flow::guides::LevelGuides::terms`, three
/// floats a pixel), added to the system after each `ofl_refine_coef` (`ofl_guide_coef`).
/// `cw`: the structure image's channel weights (the levels' `ch` channels).
#[allow(clippy::too_many_arguments)]
pub(crate) fn refine(g: &mut Graph, a: &GLevel, b: &GLevel, field: B, opts: &RefineOpts, cw: &[f32], s: &Scratch, weight: Option<B>, guide: Option<B>) {
    let (w, h) = (a.w, a.h);
    if w == 0 || h == 0 {
        return;
    }
    let dims = [w as u32, h as u32, 0, 0];
    let (wv, _) = super::pyramid::weights4(cw, a.ch);
    let mut coef = Params::default();
    coef.u[0] = [w as u32, h as u32, u32::from(weight.is_some()), a.ch as u32];
    coef.f[0] = [opts.alpha, opts.gamma, opts.delta, wv[0]];
    coef.f[1] = wv;
    let mut sor = Params::default();
    sor.u[0] = dims;
    sor.f[0] = [opts.omega, 0.0, 0.0, 0.0];
    let gr = groups16(w, h);
    g.clear(s.du);
    for _ in 0..opts.outer {
        match weight {
            Some(wt) => g.run("ofl_refine_coef", coef, &[a.pack, b.pack, b.pack2, field, s.du, wt], &[s.sys], gr),
            None => g.run("ofl_refine_coef", coef, &[a.pack, b.pack, b.pack2, field, s.du], &[s.sys], gr),
        }
        if let Some(gt) = guide {
            g.run("ofl_guide_coef", sor, &[gt, field], &[s.sys], gr);
        }
        for _ in 0..opts.inner {
            g.run("ofl_sor_red", sor, &[s.sys, field], &[s.du], gr);
            g.run("ofl_sor_black", sor, &[s.sys, field], &[s.du], gr);
        }
    }
    g.run("ofl_refine_apply", sor, &[s.du], &[field], gr);
}

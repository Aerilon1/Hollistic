//! DIS on the GPU: `ofl_seed` (the global motion's field at a
//! level), `ofl_upsample` (the coarser level's field), `ofl_dis_patch` (one 8 × 8 workgroup per
//! patch: Gauss–Newton with fixed-order workgroup reductions, the CPU's start choice, best-vector
//! and revert rules) and `ofl_dis_dense` (the per-pixel gather densification), coarse to fine as
//! `flow::dis::coarse_to_fine`, with the refinement on every level ([`super::refine`]).

use effectcraft_flow::DisOpts;

use super::graph::{B, Graph, Params, groups16};
use super::pyramid::GLevel;
use super::refine::{self, Scratch};

/// The patch side the kernel is built for (its workgroup is 8 × 8).
pub(crate) const PATCH: usize = 8;

/// Patch origins along a side of `n` (`flow::dis::grid`): (regular ones, total).
pub(crate) fn grid(n: usize, stride: usize) -> (usize, usize) {
    if n < PATCH {
        return (0, 0);
    }
    let s = stride.max(1);
    let nreg = (n - PATCH) / s + 1;
    let extra = usize::from((nreg - 1) * s != n - PATCH);
    (nreg, nreg + extra)
}

/// A homography (`track::solve::Homography`'s rows) as the seed kernel's parameters: the rows of
/// `H − I` and `2^level`.
fn seed_params(w: usize, h: usize, seed: Option<&[[f64; 3]; 3]>, level: usize) -> Params {
    let mut p = Params { u: [[w as u32, h as u32, u32::from(seed.is_some()), 0], [0; 4], [0; 4], [0; 4]], ..Params::default() };
    if let Some(m) = seed {
        let k = (1u64 << level.min(30)) as f32;
        p.f[0] = [(m[0][0] - 1.0) as f32, m[0][1] as f32, m[0][2] as f32, k];
        p.f[1] = [m[1][0] as f32, (m[1][1] - 1.0) as f32, m[1][2] as f32, 0.0];
        p.f[2] = [m[2][0] as f32, m[2][1] as f32, (m[2][2] - 1.0) as f32, 0.0];
    }
    p
}

/// One level's guide planes on the device (`flow::guides::LevelGuides`): DIS's
/// start and the refinement's terms, three floats a pixel each.
#[derive(Clone, Copy)]
pub(crate) struct Guide {
    pub(crate) start: B,
    pub(crate) terms: B,
}

/// `guides`' planes per level of `sizes` (none for no guides, or a level without
/// any).
pub(crate) fn guide_planes(g: &mut Graph, guides: &effectcraft_flow::Guides, sizes: &[(usize, usize)]) -> Vec<Guide> {
    if guides.is_empty() {
        return vec![];
    }
    let flat = |v: &[[f32; 3]]| v.iter().flatten().copied().collect::<Vec<f32>>();
    sizes
        .iter()
        .enumerate()
        .map(|(l, (w, h))| {
            let lg = guides.level(*w, *h, l);
            Guide { start: g.upload(&flat(&lg.start)), terms: g.upload(&flat(&lg.terms)) }
        })
        .collect()
}

/// A segment anchors' hint on the device (`flow::dis::Hint`): the full-resolution
/// field (`v`, two floats a pixel) and its confidence, `w × h`, read where at least `min_conf`.
#[derive(Clone, Copy)]
pub(crate) struct GHint {
    pub(crate) v: B,
    pub(crate) conf: B,
    pub(crate) w: usize,
    pub(crate) h: usize,
    pub(crate) min_conf: f32,
}

impl GHint {
    /// The level scale `flow::dis::Hint::at` reads a `lw × lh` level with: the pyramid's power of
    /// two nearest the size ratio.
    pub(crate) fn scale(&self, lw: usize, lh: usize) -> f32 {
        if lw == 0 || lh == 0 {
            return 1.0;
        }
        let ratio = self.w.max(self.h) as f64 / lw.max(lh) as f64;
        2f64.powi(ratio.log2().round().clamp(0.0, 30.0) as i32) as f32
    }
}

/// One direction's work buffers (two fields, swapped as levels go).
pub(crate) struct Fields {
    pub(crate) f: B,
    pub(crate) g: B,
}

/// One DIS level from the field in `fields.f` (this level's grid); the result is left in
/// `fields.f`. `bg` holds the background hypothesis on this grid. `weights`: the
/// structure image's channel weights (`StructureOpts::weights`, for the levels' `ch` channels).
/// `hint`: the segment anchors' hint (a third start per patch).
#[allow(clippy::too_many_arguments)]
pub(crate) fn dis_level(g: &mut Graph, a: &GLevel, b: &GLevel, fields: &mut Fields, bg: B, vecs: B, opts: &DisOpts, weights: &[f32], hint: Option<&GHint>) {
    let (w, h) = (a.w, a.h);
    let ((nrx, nx), (nry, ny)) = (grid(w, opts.stride), grid(h, opts.stride));
    if nx == 0 || ny == 0 {
        return;
    }
    let stride = opts.stride.max(1) as u32;
    let (wv, wsum) = super::pyramid::weights4(weights, a.ch);
    let mut p = Params::default();
    p.u[0] = [w as u32, h as u32, nx as u32, ny as u32];
    p.u[1] = [stride, opts.iters as u32, nrx as u32, nry as u32];
    p.u[2] = [a.ch as u32, 0, 0, 0];
    p.f[1] = wv;
    // The background lead (Motion Sensitivity; 0.95 by default) in f[2].w.
    p.f[2] = [0.0, 0.0, 0.0, opts.lead()];
    match hint {
        // The hint in r4 / r5.
        Some(t) => {
            p.u[2] = [a.ch as u32, 1, t.w as u32, t.h as u32];
            p.f[2] = [t.min_conf, t.scale(w, h), effectcraft_flow::dis::HINT_LEAD as f32, opts.lead()];
            g.run("ofl_dis_patch", p, &[a.pack, b.pack, fields.f, bg, t.v, t.conf], &[vecs], [nx as u32, ny as u32, 1]);
        }
        None => g.run("ofl_dis_patch", p, &[a.pack, b.pack, fields.f, bg], &[vecs], [nx as u32, ny as u32, 1]),
    }
    let mut d = p;
    d.u[1][1] = 0;
    d.f[0] = [wv[0], wsum, 0.0, 0.0];
    g.run("ofl_dis_dense", d, &[a.pack, b.pack, vecs, fields.f], &[fields.g], groups16(w, h));
    std::mem::swap(&mut fields.f, &mut fields.g);
}

/// Coarse to fine from A to B (`flow::dis::coarse_to_fine` with the refinement on every
/// level, unless `with_refine` is false): the level-0 field ends in `fields.f`.
/// `cw`: the structure image's channel weights.
#[allow(clippy::too_many_arguments)]
pub(crate) fn coarse_to_fine(
    g: &mut Graph,
    a: &[GLevel],
    b: &[GLevel],
    seed: Option<&[[f64; 3]; 3]>,
    opts: &effectcraft_flow::FlowOpts,
    cw: &[f32],
    fields: &mut Fields,
    s: &Scratch,
    with_refine: bool,
    weights: &[B],
    guides: &[Guide],
    hint: Option<&GHint>,
) {
    let n = a.len().min(b.len());
    let Some(top) = n.checked_sub(1) else { return };
    let finest = opts.dis.finest.min(top);
    let (tw, th) = (a[top].w, a[top].h);
    g.run("ofl_seed", seed_params(tw, th, seed, top), &[], &[fields.f], groups16(tw, th));
    // The coarsest level starts from the hint where it is confident.
    if let Some(t) = hint {
        let mut p = Params { u: [[tw as u32, th as u32, t.w as u32, t.h as u32], [0; 4], [0; 4], [0; 4]], ..Params::default() };
        p.f[0] = [t.min_conf, t.scale(tw, th), 0.0, 0.0];
        g.run("ofl_hint_start", p, &[t.v, t.conf, t.v, t.conf, t.v, t.conf], &[fields.f], groups16(tw, th));
    }
    for l in (finest..=top).rev() {
        let (w, h) = (a[l].w, a[l].h);
        if l < top {
            upsample(g, fields, (a[l + 1].w, a[l + 1].h), (w, h));
        }
        g.run("ofl_seed", seed_params(w, h, seed, l), &[], &[s.bg], groups16(w, h));
        // DIS starts from the guides around them.
        let guide = guides.get(l);
        if let Some(gd) = guide {
            let p = Params { u: [[w as u32, h as u32, 0, 0], [0; 4], [0; 4], [0; 4]], ..Params::default() };
            g.run("ofl_guide_start", p, &[gd.start], &[fields.f, s.bg], groups16(w, h));
        }
        dis_level(g, &a[l], &b[l], fields, s.bg, s.vecs, &opts.dis, cw, hint);
        g.mark(format!("L{l} dis")); // Profiling stages.
        if with_refine {
            // edge-aware; guided.
            refine::refine(g, &a[l], &b[l], fields.f, &opts.refine, cw, s, weights.get(l).copied(), guide.map(|gd| gd.terms));
            g.mark(format!("L{l} refine"));
        }
    }
    for l in (0..finest).rev() {
        upsample(g, fields, (a[l + 1].w, a[l + 1].h), (a[l].w, a[l].h));
    }
}

fn upsample(g: &mut Graph, fields: &mut Fields, (cw, ch): (usize, usize), (w, h): (usize, usize)) {
    let p = Params { u: [[w as u32, h as u32, cw as u32, ch as u32], [0; 4], [0; 4], [0; 4]], ..Params::default() };
    g.run("ofl_upsample", p, &[fields.f], &[fields.g], groups16(w, h));
    std::mem::swap(&mut fields.f, &mut fields.g);
}

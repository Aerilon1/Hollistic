//! Flow fusion on the GPU (`flow::fuse`):
//! per candidate and direction `ofl_fuse_cost` (photometric + forward-backward cost), the three
//! box means (`ofl_box`, horizontal then vertical), `ofl_fuse_label` (the smallest box that decides)
//! and `ofl_fuse_mode` (the 5 × 5 binomial mode and the winner's vector), then the refinement
//! on the full-resolution level and the consistency, read back once.
//!
//! The CPU makes the structure images (luma) and uploads them with the candidates; everything
//! else runs on the device. Unsupported options (a gradient channel), more than
//! [`MAX_CANDIDATES`] candidates, a missing kernel or any GPU failure → `flow::fuse` on the CPU
//! ([`super::Backend::Cpu`]). Labels agree with the CPU's on ≥ 99.5 % of pixels (f32 sums in the
//! same order; a near-tie may still fall the other way), the field within the tolerance.

use effectcraft_flow::fuse::{Candidate, FuseOpts, MAX_CANDIDATES, OUT_COST, usable};
use effectcraft_flow::{FlowError, FlowField};
use effectcraft_raster::Image;

use super::graph::{B, Graph, Params, groups16};
use super::{Backend, consistency, pipes, pyramid, refine};
use crate::context::GpuContext;

/// A fused field, where it was computed, and (the GPU's) both directions' labels (tests).
#[derive(Clone, Debug, PartialEq)]
pub struct FuseResult {
    pub field: FlowField,
    pub backend: Backend,
    pub labels: Option<(Vec<u8>, Vec<u8>)>,
    /// Wall time (ms).
    pub ms: f64,
}

/// [`effectcraft_flow::fuse`] of two frames of one size on `ctx` when it can, else on the CPU.
/// `Err` only for frames of different sizes.
pub fn fuse(ctx: &GpuContext, a: &Image, b: &Image, candidates: &[Candidate], opts: &FuseOpts) -> Result<FuseResult, FlowError> {
    let t0 = web_time::Instant::now();
    if (a.width, a.height) != (b.width, b.height) {
        return Err(FlowError::Size { a: (a.width, a.height), b: (b.width, b.height) });
    }
    let ms = |t0: web_time::Instant| t0.elapsed().as_secs_f64() * 1e3;
    let cpu = |why: &str| -> Result<FuseResult, FlowError> {
        if !why.is_empty() {
            log::debug!("gpu flow fusion: running on the CPU: {why}");
        }
        let field = effectcraft_flow::fuse(a, b, candidates, opts)?;
        Ok(FuseResult { field, backend: Backend::Cpu, labels: None, ms: ms(t0) })
    };
    let (w, h) = (a.width as usize, a.height as usize);
    if let Some(why) = unsupported(opts) {
        return cpu(why);
    }
    let cands = usable(candidates, w, h);
    if cands.is_empty() || w < 2 || h < 2 {
        return cpu("");
    }
    if ctx.check_health().is_err() {
        return cpu("the GPU context is retired");
    }
    let Some(p) = pipes::pipes(ctx) else { return cpu("the flow module is unavailable") };
    if !p.complete() {
        return cpu("flow kernels unavailable");
    }
    let so = opts.structure;
    let (sa, sb) = (effectcraft_flow::structure(a, &so), effectcraft_flow::structure(b, &so));
    let wl = so.weights().first().copied().unwrap_or(1.0);
    // The line term's soft line maps (made on the CPU, as `flow::fuse` makes them).
    let lines = opts.uses_lines().then(|| effectcraft_flow::fuse::fuse_line_maps(a, b));
    let (g, reads) = graph_lines(&sa.data, &sb.data, lines.as_ref().map(|(x, y)| (x.as_slice(), y.as_slice())), (w, h), &cands, opts, wl);
    let parts = match g.execute(ctx, &p, &reads) {
        Ok(parts) => parts,
        Err(e) => return cpu(&e),
    };
    let mut parts = parts;
    let (Some(lb), Some(lf)) = (parts.pop(), parts.pop()) else { return cpu("a malformed readback") };
    let Some(field) = consistency::field(w, h, parts) else { return cpu("a malformed readback") };
    let label = |v: Vec<f32>| v.into_iter().take(w * h).map(|l| l as u8).collect::<Vec<u8>>();
    Ok(FuseResult { field, backend: Backend::Gpu, labels: Some((label(lf), label(lb))), ms: ms(t0) })
}

/// Options the kernels don't cover.
fn unsupported(opts: &FuseOpts) -> Option<&'static str> {
    if opts.structure.channels() != 1 || opts.structure.luma <= 0.0 || !opts.structure.luma.is_finite() {
        return Some("the GPU fusion takes a luma-only structure image");
    }
    None
}

/// Whether [`fuse`] would run `opts` on `ctx`'s GPU now.
pub fn available(ctx: &GpuContext, opts: &FuseOpts) -> bool {
    unsupported(opts).is_none() && ctx.check_health().is_ok() && pipes::pipes(ctx).is_some_and(|p| p.complete())
}

/// One direction's labels and fused field: costs, boxes, label, mode.
fn direction(g: &mut Graph, fields: &[(B, B)], from: &pyramid::GLevel, to: &pyramid::GLevel, opts: &FuseOpts, wl: f32, lines: Option<(B, B)>) -> (B, B) {
    let (w, h) = (from.w, from.h);
    let n = w * h;
    let k = fields.len();
    let costs = g.buf(k * n);
    for (i, (there, back)) in fields.iter().enumerate() {
        let mut p = Params::default();
        p.u[0] = [w as u32, h as u32, i as u32, u32::from(lines.is_some())];
        p.f[0] = [wl, wl.max(0.0), opts.lambda_fb, opts.fb_free];
        p.f[1] = [opts.fb_cap, OUT_COST, opts.lambda_line, 0.0];
        match lines {
            // The line term: the from-frame's and the to-frame's soft line maps.
            Some((lf, lt)) => g.run("ofl_fuse_cost", p, &[*there, *back, from.pack, to.pack, lf, lt], &[costs], groups16(w, h)),
            None => g.run("ofl_fuse_cost", p, &[*there, *back, from.pack, to.pack], &[costs], groups16(w, h)),
        }
    }
    let tmp = g.buf(k * n);
    let mut boxed = vec![];
    for r in opts.windows {
        let out = g.buf(k * n);
        let mut p = Params::default();
        let [gx, gy, _] = groups16(w, h);
        p.u[0] = [w as u32, h as u32, r, 1];
        g.run("ofl_box", p, &[costs], &[tmp], [gx, gy, k as u32]);
        p.u[0] = [w as u32, h as u32, r, 0];
        g.run("ofl_box", p, &[tmp], &[out], [gx, gy, k as u32]);
        boxed.push(out);
    }
    let raw = g.buf(n);
    let mut p = Params::default();
    p.u[0] = [w as u32, h as u32, k as u32, 0];
    p.f[0] = [opts.tie, 0.0, 0.0, 0.0];
    g.run("ofl_fuse_label", p, &boxed, &[raw], groups16(w, h));
    let fused = g.buf(2 * n);
    let labels = g.buf(n);
    let mut ro = vec![raw];
    ro.extend((0..MAX_CANDIDATES).map(|i| fields.get(i).or(fields.first()).map_or(raw, |f| f.0)));
    let mut p = Params::default();
    p.u[0] = [w as u32, h as u32, 0, 0];
    g.run("ofl_fuse_mode", p, &ro, &[fused, labels], groups16(w, h));
    (fused, labels)
}

/// The fusion's graph and its readback order (fw, bw, conf, occ fw, conf bw, occ bw, labels fw,
/// labels bw).
/// With the two frames' soft line maps (the line term, when `opts` has it).
pub(crate) fn graph_lines(
    la: &[f32],
    lb: &[f32],
    lines: Option<(&[f32], &[f32])>,
    (w, h): (usize, usize),
    cands: &[FlowField],
    opts: &FuseOpts,
    wl: f32,
) -> (Graph, Vec<B>) {
    let mut g = Graph::default();
    let sizes = [(w, h)];
    let pa = g.upload(la);
    let pb = g.upload(lb);
    let a0 = pyramid::build(&mut g, pa, &sizes, 1);
    let b0 = pyramid::build(&mut g, pb, &sizes, 1);
    let (Some(a0), Some(b0)) = (a0.first().copied(), b0.first().copied()) else { return (g, vec![]) };
    let flat = |v: &[[f32; 2]]| -> Vec<f32> { v.iter().flat_map(|p| [p[0], p[1]]).collect() };
    let up: Vec<(B, B)> = cands.iter().take(MAX_CANDIDATES).map(|c| (g.upload(&flat(&c.fw)), g.upload(&flat(&c.bw)))).collect();
    let fw_fields: Vec<(B, B)> = up.clone();
    let bw_fields: Vec<(B, B)> = up.iter().map(|(f, b)| (*b, *f)).collect();
    let lmaps = lines.filter(|(x, y)| opts.uses_lines() && x.len() == w * h && y.len() == w * h).map(|(x, y)| (g.upload(x), g.upload(y)));
    let (ff, lf) = direction(&mut g, &fw_fields, &a0, &b0, opts, wl, lmaps);
    let (fb, lbl) = direction(&mut g, &bw_fields, &b0, &a0, opts, wl, lmaps.map(|(x, y)| (y, x)));
    let s = refine::Scratch::new(&mut g, w, h, 1);
    refine::refine(&mut g, &a0, &b0, ff, &opts.refine, &[wl], &s, None, None);
    refine::refine(&mut g, &b0, &a0, fb, &opts.refine, &[wl], &s, None, None);
    let cf = consistency::one_way(&mut g, ff, fb, &a0, &b0, &[wl], &opts.occ);
    let cb = consistency::one_way(&mut g, fb, ff, &b0, &a0, &[wl], &opts.occ);
    (g, vec![ff, fb, cf.conf, cf.occ, cb.conf, cb.occ, lf, lbl])
}

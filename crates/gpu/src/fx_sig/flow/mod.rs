//! GPU dense optical flow: the Good tier
//! of `crates/flow` ([`effectcraft_flow::estimate`], `FlowOpts::good()`) on the GPU, with the CPU
//! reference as the fallback and the oracle. Public entry: [`estimate`] (`effectcraft_gpu::flow`).
//!
//! - **A self-contained module** (`shaders/fx_sig_flow.wgsl`, prefix `ofl_`; [`pipes`]): its own
//!   shader module, one bind group layout (a uniform block + six read-only and two read-write
//!   storage buffers) and pipelines, built on first use per device and kept in a device-keyed
//!   cache here (not in upstream's `GpuContext`). A compile error disables GPU flow only, never
//!   the compositor's kernels; a kernel that fails to build is logged once (`kernel ofl_…
//!   unavailable`) and the whole path reports unavailable.
//! - **Storage buffers, not textures:** flow works on one-channel f32 planes, interleaved level
//!   packs ([img, gx, gy], [gxx, gxy, gyy]), two-component fields and six-float systems, none of
//!   which is the RGBA texture the effect kernels bind.
//! - **What runs where.** The CPU resamples to the working size (`flow::to_working`), makes the
//!   structure image (luma) and the global-motion seed (`flow::global_motion`: KLT + RANSAC) —
//!   exactly the CPU reference's inputs, so the GPU starts from the same seed — and uploads the two
//!   luma planes. The GPU builds both pyramids ([`pyramid`]), runs DIS with the refinement on
//!   every level in both directions ([`dis`], [`refine`]) and the consistency ([`consistency`]);
//!   one readback returns the finished `FlowField`.
//! - **FXC (Direct3D 12).** No write to a dynamically indexed vector component, no function-local
//!   arrays (the DIS patch lives in registers and workgroup memory), barriers only in uniform
//!   control flow: the Gauss–Newton loop runs a fixed number of iterations (`DisOpts::iters`, a
//!   uniform) with the CPU's early stops as a mask. `tests_custom_kernels::flow_module_compiles`
//!   runs under the gate's `WGPU_BACKEND=dx12`.
//! - **Determinism.** No atomics; every reduction (the patch Hessian and error sums) runs in a
//!   fixed tree order; red-black SOR passes read only the other colour. Two runs give the same
//!   bits. Against the CPU (f64 accumulators in places, other rounding) the field agrees within a
//!   tolerance (`tests_fx_flow`).
//! - **Fallback.** Unsupported options (more than four structure channels, segment
//!   matching; a patch other than 8), degenerate inputs (sizes, transparent, identical, tiny), a missing kernel, a
//!   validation or allocation error or a failed readback → `flow::estimate` on the CPU, and
//!   [`FlowResult::backend`] says [`Backend::Cpu`] (a later step keys its cache by it).
//! - **Memory.** Every buffer is allocated for the pair and released after it (no residency);
//!   [`FlowStats::buffer_bytes_peak`] is their exact tally. The working size caps the long side at
//!   1920, so a 4K source costs what 1080p does.
//!
//! **speed without moving a pixel**: the
//! seed can be made ahead ([`effectcraft_flow::Seed`], on another thread while the previous pair
//! computes), and the app's [`GpuEstimator`] keeps its buffers between pairs ([`resident::Keep`]:
//! the pool, cleared before use, and the pyramids of the last two frames, so pair k's B is pair
//! k+1's A without a second upload). [`profile`] times every stage (the bench's per-stage table).
//!
//! The **synthesis** ([`synth`]: Motion Weighted and Cel Synth, the softmax
//! splat in [`crate::fx_sig::atomics`]' fixed point, [`splat`]) shares the module, and
//! [`retime`] runs Flow Retime's Motion Weighted / Cel Synth on the GPU compositor.
//!
//! [`fuse`]: Quality ▸ Best's fusion of flow candidates (`flow::fuse`) on the GPU.
//!
//! [`warp`]: the warp detector's fold-over / shear test (`ofl_jac`) and Auto
//! Rigidity's feathered replacement (`ofl_rigid`), checked against `flow::warp_detect` /
//! `flow::rigidity`.
//!
//! [`vblur`]: vector motion blur (`ofl_vblur`), Flow Retime's Motion Blur and
//! Pixel Motion Blur's fast path through the app's estimator.
//!
//! [`structure`]: the line map (`flow::lines`) on the GPU, [`line_map`].
//!
//! **Tracking Prep's channels**:
//! the structure image may have up to [`MAX_CHANNELS`] channels (Edge: + the gradient, Lines: +
//! the line map, made on the CPU as `flow::structure` makes them). Its planes are uploaded
//! channel-planar ([`pyramid::planar`]), every pyramid kernel runs once per channel (the
//! dispatch's z), the packs interleave the channels per pixel, and DIS, the refinement and the
//! consistency sum them with `StructureOpts::weights` as the CPU does. One channel keeps the layout
//! and sums from earlier versions (luma's weight 1 multiplies exactly). Segment matching stays on the
//! CPU.

pub(crate) mod consistency;
pub(crate) mod dis;
// Flow fusion (Quality ▸ Best).
pub mod fuse;
pub(crate) mod graph;
// Cel Synth's line layer and palette snap.
pub(crate) mod line_layer;
pub(crate) mod pipes;
pub(crate) mod pyramid;
pub(crate) mod refine;
// What the app's estimator keeps between pairs.
pub(crate) mod resident;
// The synthesis and the effect.
pub(crate) mod retime;
pub(crate) mod splat;
// The line map on the GPU (a module of its own).
pub mod structure;
pub mod synth;
// The warp detector's Jacobian test and Auto Rigidity's replacement.
pub mod warp;
// Vector motion blur.
pub mod vblur;

pub use retime::{GpuEstimator, IDLE_RELEASE};

use std::sync::atomic::{AtomicBool, Ordering};

use effectcraft_flow::{FlowError, FlowField, FlowOpts, Seed};
use effectcraft_raster::Image;

use crate::Gpu;
use crate::context::GpuContext;

/// Where a field was computed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Backend {
    Gpu,
    Cpu,
}

/// What one estimate cost.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FlowStats {
    /// Bytes of every GPU buffer the pair allocated (0 on the CPU).
    pub buffer_bytes_peak: u64,
    /// Wall time of the whole estimate (ms).
    pub ms: f64,
    /// Of which the CPU's part on the GPU path: working size, structure, global motion (ms).
    pub cpu_ms: f64,
    /// Kernel dispatches (0 on the CPU).
    pub dispatches: usize,
    /// A profiled estimate's stages ([`profile`]), in order, as (name, ms):
    /// `structure` and `seed` on the CPU (or `seed made ahead`), then `setup` (buffers, uploads,
    /// clears), `pyramid`, `L<n> dis` / `L<n> refine` per level and direction, `consistency`,
    /// `readback`. Empty otherwise.
    pub stages: Vec<(String, f64)>,
    /// Luma planes uploaded (2 for a new pair; 1 when one frame's pyramid was kept
    /// from the previous pair).
    pub uploads: usize,
    /// Bytes the estimator keeps on the device after this pair (0 without one).
    pub resident_bytes: u64,
}

/// A field and where it came from.
#[derive(Clone, Debug, PartialEq)]
pub struct FlowResult {
    pub field: FlowField,
    pub backend: Backend,
    pub stats: FlowStats,
}

/// The flow between two frames of one size, at `flow::working_size`, on `gpu` when it can (see
/// the module docs), else on the CPU. `Err` only for frames of different sizes.
pub fn estimate(gpu: &Gpu, a: &Image, b: &Image, opts: &FlowOpts) -> Result<FlowResult, FlowError> {
    estimate_on(&gpu.ctx, a, b, opts)
}

/// The line map of `img` on `gpu` when it can, else on the CPU
/// ([`structure::line_map`]).
pub fn line_map(gpu: &Gpu, img: &Image, opts: &effectcraft_flow::LineOpts) -> (effectcraft_flow::LineMap, Backend) {
    structure::line_map(&gpu.ctx, img, opts)
}

/// [`estimate`] timing every stage (each stage is submitted and waited for, so the
/// total is a little longer than an unprofiled estimate's): [`FlowStats::stages`].
pub fn profile(gpu: &Gpu, a: &Image, b: &Image, opts: &FlowOpts) -> Result<FlowResult, FlowError> {
    estimate_with(&gpu.ctx, a, b, opts, With { profile: true, ..With::default() })
}

/// [`estimate`] on a context (the compositor's effects hold one, not a [`Gpu`]).
pub(crate) fn estimate_on(ctx: &GpuContext, a: &Image, b: &Image, opts: &FlowOpts) -> Result<FlowResult, FlowError> {
    estimate_with(ctx, a, b, opts, With::default())
}

/// What an estimate may use besides its frames.
#[derive(Default)]
pub(crate) struct With<'k> {
    /// The seed made ahead (`flow::seed` of the same frames; one that doesn't fit is remade).
    pub(crate) seed: Option<Seed>,
    /// The estimator's buffers kept between pairs.
    pub(crate) keep: Option<&'k mut resident::Keep>,
    /// Time every stage.
    pub(crate) profile: bool,
    /// The pair's guides (on the frames' grid: the working size; `None`: none).
    pub(crate) guides: Option<&'k effectcraft_flow::Guides>,
    /// The segment anchors' field made ahead (`flow::anchors_of`; on the frames'
    /// grid; used with matching on, else ignored; `None` with it on: made here).
    pub(crate) anchors: Option<&'k FlowField>,
}

/// [`estimate_on`] with `with`.
pub(crate) fn estimate_with(ctx: &GpuContext, a: &Image, b: &Image, opts: &FlowOpts, with: With<'_>) -> Result<FlowResult, FlowError> {
    let t0 = web_time::Instant::now();
    if (a.width, a.height) != (b.width, b.height) {
        return Err(FlowError::Size { a: (a.width, a.height), b: (b.width, b.height) });
    }
    let (wa, wb) = (working(a), working(b));
    let guides = with.guides.filter(|g| !g.is_empty());
    let anchors_in = with.anchors;
    let cpu = |why: &str| -> Result<FlowResult, FlowError> {
        if !why.is_empty() {
            note_fallback(why);
        }
        // With the guides (none: exactly `flow::estimate`); and the anchors.
        let field = match (guides, anchors_in) {
            (None, None) => effectcraft_flow::estimate(&wa, &wb, opts)?,
            (g, an) => effectcraft_flow::estimate_guided(&wa, &wb, opts, None, an, g.unwrap_or(&effectcraft_flow::Guides::default()))?,
        };
        Ok(FlowResult { field, backend: Backend::Cpu, stats: FlowStats { ms: t0.elapsed().as_secs_f64() * 1e3, ..FlowStats::default() } })
    };
    if let Some(why) = unsupported(opts) {
        return cpu(why);
    }
    // A retired context (device lost, readback deadline) computes nothing.
    if let Err(why) = ctx.check_health() {
        // And keeps nothing.
        if let Some(k) = with.keep {
            k.clear();
        }
        return cpu(&why);
    }
    if degenerate(&wa, &wb) {
        return cpu("");
    }
    let Some(p) = pipes::pipes(ctx) else { return cpu("the flow module is unavailable") };
    if !p.complete() {
        let names: Vec<&str> = p.missing.iter().map(|(k, _)| *k).collect();
        return cpu(&format!("flow kernels unavailable: {}", if names.is_empty() { "(a test hook)".to_string() } else { names.join(", ") }));
    }
    match run(ctx, &p, &wa, &wb, opts, t0, with) {
        Ok((field, stats)) => Ok(FlowResult { field, backend: Backend::Gpu, stats }),
        Err(e) => cpu(&e),
    }
}

/// `img` at the working size (a frame already that size is used as it is, no copy).
fn working(img: &Image) -> std::borrow::Cow<'_, Image> {
    if effectcraft_flow::working_size(img.width, img.height) == (img.width, img.height) {
        std::borrow::Cow::Borrowed(img)
    } else {
        std::borrow::Cow::Owned(effectcraft_flow::to_working(img, img.width, img.height))
    }
}

/// Options the kernels don't cover: `None` when they do.
/// A structure image of up to [`MAX_CHANNELS`] channels (Tracking Prep ▸ Edge /
/// Lines) with finite weights. segment matching too (its anchors are a hint).
pub(crate) fn unsupported(opts: &FlowOpts) -> Option<&'static str> {
    let so = &opts.structure;
    if so.channels() > MAX_CHANNELS || so.luma <= 0.0 || !so.weights().iter().all(|w| w.is_finite()) {
        return Some("the GPU flow takes a structure image of luma and up to three channels with finite weights");
    }
    if opts.dis.patch != dis::PATCH {
        return Some("the GPU flow's DIS patch is 8 × 8");
    }
    None
}

/// The most structure channels the kernels sum (their weights are one `vec4`).
pub const MAX_CHANNELS: usize = 4;

/// Where [`estimate`] would compute `opts` on `ctx` now (before any input is seen):
/// the GPU when the options are supported, the context is healthy and every estimate kernel built. The flow cache keys
/// a pair by it, so a fallback never serves a GPU entry (degenerate inputs aside: their answer is
/// the CPU's on both).
pub fn backend_for(ctx: &GpuContext, opts: &FlowOpts) -> Backend {
    if unsupported(opts).is_some() || ctx.check_health().is_err() || !pipes::pipes(ctx).is_some_and(|p| p.complete()) { Backend::Cpu } else { Backend::Gpu }
}

/// Inputs `flow::estimate` answers without computing (it gives the same result anyway).
fn degenerate(a: &Image, b: &Image) -> bool {
    let transparent = |img: &Image| img.data.iter().all(|p| p[3].is_nan() || p[3] <= 0.0);
    a.width < dis::PATCH as u32 || a.height < dis::PATCH as u32 || transparent(a) || transparent(b) || a.data == b.data
}

fn note_fallback(why: &str) {
    static SAID: AtomicBool = AtomicBool::new(false);
    if !SAID.swap(true, Ordering::Relaxed) {
        log::warn!("gpu flow: running on the CPU: {why}");
    } else {
        log::debug!("gpu flow: running on the CPU: {why}");
    }
}

/// The graph of a whole estimate between the working-size frames (`wa`, `wb`) and its readback
/// order (fw, bw, conf, occ fw, conf bw, occ bw), optionally without the refinement (DIS alone, to check it against the CPU's).
#[cfg(test)]
pub(crate) fn graph_with(wa: &Image, wb: &Image, opts: &FlowOpts, refine: bool) -> (graph::Graph, Vec<graph::B>, (usize, usize), std::time::Duration) {
    let b = graph_full(wa, wb, opts, refine, None, None, None, None);
    (b.g, b.reads, b.size, b.cpu)
}

/// A recorded estimate and what it leaves to keep.
pub(crate) struct Built {
    pub(crate) g: graph::Graph,
    pub(crate) reads: Vec<graph::B>,
    pub(crate) size: (usize, usize),
    /// The CPU's part (structure images and seed).
    pub(crate) cpu: std::time::Duration,
    /// The CPU's stages (profiling).
    pub(crate) cpu_stages: Vec<(String, f64)>,
    /// Pyramids built in this graph: each frame's luma plane and its levels (to keep).
    pub(crate) fresh: Vec<(Vec<f32>, Vec<pyramid::GLevel>)>,
    /// The level sizes.
    pub(crate) sizes: Vec<(usize, usize)>,
}

/// [`graph_with`] from a seed made ahead (`pre`, used when it fits) and with the
/// pyramids `keep` holds for either frame (bound as they are: no upload, no rebuild).
/// And `guides` (`flow::guides`, on the frames' grid; reversed for the backward
/// field) when there are any. and with matching on the segment anchors' hints
/// (`anchors`, else made here as `flow::estimate_guided` makes them).
#[allow(clippy::too_many_arguments)]
pub(crate) fn graph_full(
    wa: &Image,
    wb: &Image,
    opts: &FlowOpts,
    refine: bool,
    pre: Option<Seed>,
    keep: Option<&resident::Keep>,
    guides: Option<&effectcraft_flow::Guides>,
    anchors: Option<&FlowField>,
) -> Built {
    let t = web_time::Instant::now();
    let so = opts.structure;
    let ms = |t: web_time::Instant| t.elapsed().as_secs_f64() * 1e3;
    let (sa, sb, seed, mut cpu_stages) = match pre.filter(|p| p.fits((wa.width, wa.height), opts)) {
        Some(p) => (p.sa, p.sb, p.motion, vec![("seed made ahead".to_string(), 0.0)]),
        None => {
            // `flow::seed`'s two steps, timed apart.
            let (sa, sb) = (effectcraft_flow::structure(wa, &so), effectcraft_flow::structure(wb, &so));
            let t1 = ms(t);
            let tt = web_time::Instant::now();
            // None without the global seed (Quality ▸ Draft), as `flow::seed`.
            let seed = if opts.global_seed { effectcraft_flow::global_motion(&sa, &sb) } else { None };
            (sa, sb, seed, vec![("structure".to_string(), t1), ("seed".to_string(), ms(tt))])
        }
    };
    // Every channel's weight (Tracking Prep's channels after luma).
    let cw = so.weights();
    let ch = sa.ch.max(1);
    let inv = seed.as_ref().and_then(|s| s.inverse());
    // The segment anchors (matching on): the field made ahead when it fits, else
    // `flow::segment_anchors` under the seed's global motion, as the CPU estimate makes it.
    let made;
    let anchored = if opts.matching.enabled {
        match anchors.filter(|f| (f.w, f.h) == (wa.width as usize, wa.height as usize)) {
            Some(f) => Some(f),
            None => {
                let tm = web_time::Instant::now();
                made = effectcraft_flow::segment_anchors(wa, wb, seed.as_ref(), &opts.matching).field;
                cpu_stages.push(("matching".to_string(), ms(tm)));
                Some(&made)
            }
        }
    } else {
        None
    };
    let cpu = t.elapsed();
    let (w, h) = (sa.w, sa.h);
    let mut g = graph::Graph::default();
    let sizes = pyramid::sizes(w, h, opts.dis.min_side);
    let mut fresh = vec![];
    // A frame's structure plane, channel-planar (luma only: the plane itself).
    let mut side = |g: &mut graph::Graph, luma: Vec<f32>| -> Vec<pyramid::GLevel> {
        if let Some(levels) = keep.and_then(|k| k.levels(g, &luma, &sizes, ch)) {
            return levels;
        }
        let p0 = g.upload(&luma);
        let levels = pyramid::build(g, p0, &sizes, ch);
        fresh.push((luma, levels.clone()));
        levels
    };
    let pa = side(&mut g, pyramid::planar(&sa.data, ch));
    let pb = side(&mut g, pyramid::planar(&sb.data, ch));
    g.mark("pyramid");
    let (_, nx) = dis::grid(w, opts.dis.stride);
    let (_, ny) = dis::grid(h, opts.dis.stride);
    let s = refine::Scratch::new(&mut g, w, h, nx * ny);
    let mut fwd = dis::Fields { f: g.buf(2 * w * h), g: g.buf(2 * w * h) };
    let mut bwd = dis::Fields { f: g.buf(2 * w * h), g: g.buf(2 * w * h) };
    // The edge-aware smoothness weights per level (made on the CPU from each frame's
    // cel, as `flow::estimate` makes them): the forward field on A's, the backward on B's.
    let (wa_l, wb_l): (Vec<graph::B>, Vec<graph::B>) = if opts.smooth.edge_aware && refine {
        let so = opts.smooth;
        let (fa, fb) = (effectcraft_flow::smooth::frame_weight(wa, &so), effectcraft_flow::smooth::frame_weight(wb, &so));
        let up = |g: &mut graph::Graph, p| effectcraft_flow::smooth::weight_pyramid(p, &sizes).into_iter().map(|l| g.upload(&l.data)).collect();
        (up(&mut g, fa), up(&mut g, fb))
    } else {
        (vec![], vec![])
    };
    // The guides' planes per level (forward on A's grid, reversed on B's).
    let (ga, gb) = match guides.filter(|g| !g.is_empty()) {
        Some(gd) => (dis::guide_planes(&mut g, gd, &sizes), dis::guide_planes(&mut g, &gd.reversed(), &sizes)),
        None => (vec![], vec![]),
    };
    // The hints: the anchor field's forward half for the forward field, its
    // backward half for the backward one.
    let flat = |v: &[[f32; 2]]| v.iter().flatten().copied().collect::<Vec<f32>>();
    let hint = |g: &mut graph::Graph, v: &[[f32; 2]], c: &[f32], f: &FlowField| dis::GHint {
        v: g.upload(&flat(v)),
        conf: g.upload(c),
        w: f.w,
        h: f.h,
        min_conf: effectcraft_flow::estimate::ANCHOR_MIN_CONF,
    };
    let (hf, hb) = match anchored {
        Some(f) => (Some(hint(&mut g, &f.fw, &f.conf, f)), Some(hint(&mut g, &f.bw, &f.conf_bw, f))),
        None => (None, None),
    };
    dis::coarse_to_fine(&mut g, &pa, &pb, seed.as_ref().map(|s| &s.0), opts, &cw, &mut fwd, &s, refine, &wa_l, &ga, hf.as_ref());
    dis::coarse_to_fine(&mut g, &pb, &pa, inv.as_ref().map(|s| &s.0), opts, &cw, &mut bwd, &s, refine, &wb_l, &gb, hb.as_ref());
    let reads = match (pa.first(), pb.first()) {
        (Some(a0), Some(b0)) => {
            let cf = consistency::one_way(&mut g, fwd.f, bwd.f, a0, b0, &cw, &opts.occ);
            let cb = consistency::one_way(&mut g, bwd.f, fwd.f, b0, a0, &cw, &opts.occ);
            g.mark("consistency");
            vec![fwd.f, bwd.f, cf.conf, cf.occ, cb.conf, cb.occ]
        }
        _ => vec![],
    };
    Built { g, reads, size: (w, h), cpu, cpu_stages, fresh, sizes }
}

fn run(
    ctx: &GpuContext,
    p: &pipes::FlowPipes,
    wa: &Image,
    wb: &Image,
    opts: &FlowOpts,
    t0: web_time::Instant,
    with: With<'_>,
) -> Result<(FlowField, FlowStats), String> {
    let With { seed, mut keep, profile, guides, anchors } = with;
    // A keep of another device starts over.
    if let Some(k) = keep.as_deref_mut() {
        k.bind(ctx);
    }
    let built = graph_full(wa, wb, opts, true, seed, keep.as_deref(), guides, anchors);
    let Built { g, reads, size: (w, h), cpu, mut cpu_stages, fresh, sizes } = built;
    if reads.is_empty() {
        return Err("GPU flow: an empty pyramid".into());
    }
    let read_floats = (2 + 2 + 4) * w * h;
    let uploads = fresh.len();
    // The new pyramids stay on the device when there is a keep.
    let to_keep: Vec<graph::B> = if keep.is_some() { fresh.iter().flat_map(|(_, lv)| lv.iter().flat_map(|l| [l.pack, l.pack2])).collect() } else { vec![] };
    let ch = opts.structure.channels().max(1);
    if let Some(k) = keep.as_deref_mut() {
        k.set_shape((w, h, ch, opts.dis.min_side, opts.dis.stride));
    }
    let exec = graph::Exec { pool: keep.as_deref_mut().map(|k| &mut k.pool), stages: profile.then_some(&mut cpu_stages) };
    let (parts, kept) = match g.execute_with(ctx, p, &reads, &to_keep, exec) {
        Ok(r) => r,
        Err(e) => {
            // Whatever the pool held may be in any state now.
            if let Some(k) = keep {
                k.clear();
            }
            return Err(e);
        }
    };
    let mut resident_bytes = 0;
    if let Some(k) = keep {
        let mut it = kept.into_iter();
        for (luma, levels) in fresh {
            let bufs: Vec<(wgpu::Buffer, wgpu::Buffer)> = levels.iter().filter_map(|_| Some((it.next()?, it.next()?))).collect();
            k.add(luma, sizes.clone(), levels.first().map_or(1, |l| l.ch), bufs);
        }
        resident_bytes = k.bytes();
    }
    let field = consistency::field(w, h, parts).ok_or("GPU flow: a malformed readback")?;
    let stats = FlowStats {
        buffer_bytes_peak: g.bytes(read_floats),
        ms: t0.elapsed().as_secs_f64() * 1e3,
        cpu_ms: cpu.as_secs_f64() * 1e3,
        dispatches: g.runs(),
        stages: if profile { cpu_stages } else { vec![] },
        uploads,
        resident_bytes,
    };
    Ok((field, stats))
}

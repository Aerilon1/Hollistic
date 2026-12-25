//! Flow Retime's Motion Weighted and Cel Synth on the GPU:
//! the CPU synthesis (`effectcraft_flow::synth`) is the oracle.
//!
//! - **The pair** ([`upload`] → [`Resident`]): frames A and B (premultiplied rgba at the render's
//!   size) and the field brought to that size (`ofl_fscale`, `FlowField::scaled_to`'s twin; the
//!   field arrives at the working size). Uploaded once per pair and kept: the frames of a pair only
//!   differ in `t`, so each runs the synthesis kernels alone.
//! - **Cel Synth:** the bidirectional splat ([`super::splat`], integer atomics), pull-push for the
//!   holes (`ofl_pp_down` / `ofl_pp_up`, `fill::pull_push`'s levels), then the fail-safe.
//! - **Motion Weighted:** the backward gather (`ofl_mw`), then the fail-safe.
//! - **The fail-safe** (`failsafe::hold_mask` / `apply`): per tile the mean of each pixel's better
//!   direction (`ofl_fs_tile`, a fixed tree sum), the 3 × 3 dilation (`ofl_fs_dilate`), the hold
//!   with its feathered seam (`ofl_failsafe`). The tile and the seam scale from the working size
//!   as the CPU's do (`SynthOpts::scaled`).
//! - `t ≤ 0` / `t ≥ 1` give A / B exactly, without the GPU; frames and a field that don't fit give
//!   the nearer frame (the CPU's `ends`).
//!
//! **Determinism:** the splat's sums are integers (any order, the same bits); every other kernel
//! writes each pixel from its own reads. Two runs give the same bits. Against the CPU (f64 sums
//! there, f32 here) every channel agrees within 1/255 on the fixtures (`tests_fx_flow`).
//!
//! Cel Synth's **Line Layer** and **Palette Snap** ([`Look`], [`super::line_layer`]):
//! the drawings' preparations go up once per resident pair; the fill splat skips the outlines,
//! then the snap and the line layer run before the fail-safe (the CPU's order).
//!
//! **Limits:** the splat's accumulator (56 bytes per pixel) and every image must fit one storage
//! binding (128 MiB by default: up to 1080p-class frames for the accumulator); a larger frame
//! returns `Err` and the effect renders on the CPU.

use std::sync::{Arc, Mutex, OnceLock, Weak};

use effectcraft_flow::{FlowField, HoldRule, SynthOpts};
use effectcraft_raster::Image;

use super::graph::{B, Graph, Params, groups16};
use super::pipes::{self, FlowPipes};
use super::splat;
use crate::context::GpuContext;

/// Which synthesis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    MotionWeighted,
    CelSynth,
}

/// A pair on the GPU at the render's size.
pub(crate) struct Resident {
    pub a: wgpu::Buffer,
    pub b: wgpu::Buffer,
    pub vec: wgpu::Buffer,
    pub aux: wgpu::Buffer,
    pub w: usize,
    pub h: usize,
    /// The render's size over the field's (the fail-safe's tile and seam scale by it).
    pub k: f64,
    /// The drawings' preparations, uploaded on the first frame that needs them.
    pub(crate) cel: Mutex<Option<Arc<super::line_layer::CelBufs>>>,
}

/// Cel Synth's Line Layer and Palette Snap (ΔE76; 0: off).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Look {
    pub line_layer: bool,
    pub palette_snap: f32,
}

impl Look {
    /// Nothing on: the earlier synthesis.
    pub fn off() -> Look {
        Look::default()
    }

    /// Something on for `mode` (Cel Synth only).
    pub fn on(&self, mode: Mode) -> bool {
        mode == Mode::CelSynth && (self.line_layer || self.palette_snap > 0.0)
    }
}

/// A storage buffer (the graph's usage) holding `bytes`, written from the borrowed
/// slice (no copy into a `Vec` first).
fn storage_from(ctx: &GpuContext, bytes: &[u8]) -> wgpu::Buffer {
    let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC;
    let size = (bytes.len().max(4) as u64).div_ceil(4) * 4;
    let buf = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: Some("flow"), size, usage, mapped_at_creation: false });
    ctx.queue.write_buffer(&buf, 0, bytes);
    buf
}

/// The field's two buffers' contents: vectors `[fw.x, fw.y, bw.x, bw.y]`, aux `[conf, conf_bw,
/// occ_fw, occ_bw]` (occlusion 0 / 1); `None` when its planes don't match its size.
/// as pixels (uploaded as they are, not copied to bytes first).
pub(crate) fn field_planes(f: &FlowField) -> Option<(Vec<[f32; 4]>, Vec<[f32; 4]>)> {
    let n = f.w * f.h;
    if n == 0 || [f.fw.len(), f.bw.len(), f.conf.len(), f.conf_bw.len(), f.occ_fw.len(), f.occ_bw.len()].iter().any(|l| *l != n) {
        return None;
    }
    let mut vec: Vec<[f32; 4]> = Vec::with_capacity(n);
    let mut aux: Vec<[f32; 4]> = Vec::with_capacity(n);
    for i in 0..n {
        vec.push([f.fw[i][0], f.fw[i][1], f.bw[i][0], f.bw[i][1]]);
        aux.push([f.conf[i], f.conf_bw[i], f32::from(u8::from(f.occ_fw[i])), f32::from(u8::from(f.occ_bw[i]))]);
    }
    Some((vec, aux))
}

/// The GPU synthesis's pipelines on `ctx` (`Err`: the module, or one of its kernels, is
/// unavailable).
pub(crate) fn synth_pipes(ctx: &GpuContext) -> Result<Arc<FlowPipes>, String> {
    let p = pipes::synth_pipes(ctx).ok_or("the synthesis module is unavailable")?;
    if !p.complete() {
        let names: Vec<&str> = p.missing.iter().map(|(k, _)| *k).collect();
        return Err(format!("synthesis kernels unavailable: {}", if names.is_empty() { "(a test hook)".to_string() } else { names.join(", ") }));
    }
    Ok(p)
}

/// `w × h` frames fit the device's storage bindings (the accumulator is the largest).
pub(crate) fn fits_device(ctx: &GpuContext, w: usize, h: usize) -> bool {
    let limits = ctx.device.limits();
    let max = limits.max_storage_buffer_binding_size.min(limits.max_buffer_size);
    w > 0 && h > 0 && splat::acc_bytes(w, h) <= max
}

thread_local! {
    /// Frames [`upload`] sent on this thread (tests: a frame shared by two pairs goes
    /// up once).
    pub(crate) static FRAME_UPLOADS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Upload frames `a`, `b` (one size) and `field` (any size: brought to theirs) as a resident
/// pair. a frame already on the device (`reuse`: another resident pair's buffer of
/// the same pixels) is bound as it is.
pub(crate) fn upload(ctx: &GpuContext, p: &FlowPipes, a: &Image, b: &Image, field: &FlowField, reuse: [Option<&wgpu::Buffer>; 2]) -> Result<Resident, String> {
    let (w, h) = (a.width as usize, a.height as usize);
    if (b.width, b.height) != (a.width, a.height) || a.data.len() != w * h || b.data.len() != w * h {
        return Err("GPU synthesis: the frames differ in size".into());
    }
    if !fits_device(ctx, w, h) {
        return Err(format!("GPU synthesis: {w} × {h} is over the device's storage binding size"));
    }
    let (vec, aux) = field_planes(field).ok_or("GPU synthesis: a malformed field")?;
    let mut g = Graph::default();
    // Frames and field planes go up from borrowed slices as buffers of the graph's
    // usage, bound like a kept frame (the same bytes on the device as the graph's 1210 upload gave).
    let frame = |g: &mut Graph, img: &Image, kept: Option<&wgpu::Buffer>| match kept.filter(|k| k.size() == (img.data.len() * 16) as u64) {
        Some(k) => g.external(k),
        None => {
            FRAME_UPLOADS.with(|n| n.set(n.get() + 1));
            g.external(&storage_from(ctx, bytemuck::cast_slice::<[f32; 4], u8>(&img.data)))
        }
    };
    let (ga, gb) = (frame(&mut g, a, reuse[0]), frame(&mut g, b, reuse[1]));
    let (sv, sa) = (
        g.external(&storage_from(ctx, bytemuck::cast_slice::<[f32; 4], u8>(&vec))),
        g.external(&storage_from(ctx, bytemuck::cast_slice::<[f32; 4], u8>(&aux))),
    );
    drop((vec, aux));
    let (gv, gx) = if (field.w, field.h) == (w, h) {
        (sv, sa)
    } else {
        let (dv, dx) = (g.buf(4 * w * h), g.buf(4 * w * h));
        let mut sp = Params::default();
        sp.u[0] = [field.w as u32, field.h as u32, w as u32, h as u32];
        sp.f[0] = [(w as f64 / field.w as f64) as f32, (h as f64 / field.h as f64) as f32, 0.0, 0.0];
        g.run("ofl_fscale", sp, &[sv, sa], &[dv, dx], groups16(w, h));
        (dv, dx)
    };
    let (_, kept) = g.execute_keep(ctx, p, &[], &[ga, gb, gv, gx])?;
    let [ka, kb, kv, kx]: [wgpu::Buffer; 4] = kept.try_into().map_err(|_| "GPU synthesis: buffers missing".to_string())?;
    let k = if field.w > 0 { w as f64 / field.w as f64 } else { 1.0 };
    Ok(Resident { a: ka, b: kb, vec: kv, aux: kx, w, h, k, cel: Mutex::new(None) })
}

/// The fail-safe on `out` (in place) for the pair's field at `t`. by the splats'
/// agreement `agree` under `HoldRule::Disagreement` (Cel Synth), the 3 × 3 dilation as
/// `opts.hold_dilate` says.
fn fail_safe(g: &mut Graph, pair: &splat::Pair, out: B, t: f32, opts: &SynthOpts, agree: Option<B>) {
    if opts.hold_below <= 0.0 || !opts.hold_below.is_finite() {
        return;
    }
    let (w, h) = (pair.w, pair.h);
    let tile = opts.tile.max(1);
    let (tw, th) = (w.div_ceil(tile), h.div_ceil(tile));
    let feather = if opts.feather.is_finite() { opts.feather.max(0.0) } else { 0.0 };
    let reach = feather.ceil() as usize;
    let span = reach.div_ceil(tile);
    let mut p = Params::default();
    p.u[0] = [w as u32, h as u32, tile as u32, 0];
    p.u[1] = [tw as u32, th as u32, reach as u32, span as u32];
    p.f[0] = [opts.hold_below, 0.0, 0.0, 0.0];
    let low = g.buf(tw * th);
    match agree.filter(|_| opts.hold_rule == HoldRule::Disagreement) {
        Some(q) => g.run("ofl_fs_tile_q", p, &[q], &[low], [tw as u32, th as u32, 1]),
        None => g.run("ofl_fs_tile", p, &[pair.vec, pair.aux], &[low], [tw as u32, th as u32, 1]),
    }
    let held = if opts.hold_dilate {
        let held = g.buf(tw * th);
        g.run("ofl_fs_dilate", p, &[low], &[held], groups16(tw, th));
        held
    } else {
        low
    };
    let mut fp = p;
    fp.f[0] = [feather, 0.0, 0.0, 0.0];
    let near = if t < 0.5 { pair.a } else { pair.b };
    g.run("ofl_failsafe", fp, &[held, near], &[out], groups16(w, h));
}

/// Pull-push `colour` (`w × h`, in place) by its coverage.
fn pull_push(g: &mut Graph, colour: B, cover: B, w: usize, h: usize) {
    let mut levels = vec![(colour, cover, w, h)];
    while let Some(&(c, k, lw, lh)) = levels.last() {
        if lw <= 1 && lh <= 1 {
            break;
        }
        let (cw, ch) = (lw.div_ceil(2), lh.div_ceil(2));
        let (nc, nk) = (g.buf(4 * cw * ch), g.buf(cw * ch));
        let mut p = Params::default();
        p.u[0] = [lw as u32, lh as u32, cw as u32, ch as u32];
        g.run("ofl_pp_down", p, &[c, k], &[nc, nk], groups16(cw, ch));
        levels.push((nc, nk, cw, ch));
    }
    for l in (0..levels.len().saturating_sub(1)).rev() {
        let (Some(&(fc, fk, fw, fh)), Some(&(cc, _, cw, ch))) = (levels.get(l), levels.get(l + 1)) else { continue };
        let mut p = Params::default();
        p.u[0] = [fw as u32, fh as u32, cw as u32, ch as u32];
        g.run("ofl_pp_up", p, &[cc, fk], &[fc], groups16(fw, fh));
    }
}

/// The synthesis graph of resident pair `r` at `t` (0 < t < 1): its output colour buffer.
/// With `look` and the drawings' preparations `cel` (Cel Synth; none: off).
fn graph(g: &mut Graph, r: &Resident, t: f32, mode: Mode, hold_below: f32, look: Look, cel: Option<&super::line_layer::CelBufs>) -> B {
    let pair = splat::Pair { a: g.external(&r.a), b: g.external(&r.b), vec: g.external(&r.vec), aux: g.external(&r.aux), w: r.w, h: r.h };
    let opts = SynthOpts::scaled(hold_below, r.k);
    let cel = cel.filter(|_| look.on(mode));
    let mut agree = None;
    let out = match mode {
        Mode::CelSynth => {
            let masks = cel.filter(|_| look.line_layer).map(|c| super::line_layer::masks(g, c));
            let want = opts.hold_rule == HoldRule::Disagreement && opts.hold_below > 0.0;
            let (out, cover, q) = splat::cel_splat_agree(g, &pair, t, masks, want);
            agree = q;
            pull_push(g, out, cover, r.w, r.h);
            if let Some(c) = cel {
                if look.palette_snap > 0.0 {
                    super::line_layer::snap(g, &pair, out, c, t, look.palette_snap);
                }
                if look.line_layer {
                    super::line_layer::draw(g, &pair, out, c, t);
                }
            }
            out
        }
        Mode::MotionWeighted => {
            let out = g.buf(4 * r.w * r.h);
            let mut p = Params::default();
            p.u[0] = [r.w as u32, r.h as u32, 0, 0];
            p.f[0] = [t, splat::CONF_FLOOR, 0.0, 0.0];
            g.run("ofl_mw", p, &[pair.a, pair.b, pair.vec, pair.aux], &[out], groups16(r.w, r.h));
            out
        }
    };
    fail_safe(g, &pair, out, t, &opts, agree);
    out
}

/// What the drawings' preparations of a pair are made from: made ahead
/// (`preps`), else made here from the frames `imgs`; `field`'s confidences pick the line side.
pub(crate) struct CelSrc<'a> {
    pub(crate) preps: Option<(&'a effectcraft_flow::DrawingPrep, &'a effectcraft_flow::DrawingPrep)>,
    pub(crate) imgs: Option<(&'a Image, &'a Image)>,
    pub(crate) field: &'a FlowField,
}

/// The drawings' preparations of resident pair `r` on the device: kept from an
/// earlier frame, else uploaded from `src` and kept.
pub(crate) fn cel_of(ctx: &GpuContext, p: &FlowPipes, r: &Resident, src: &CelSrc<'_>) -> Result<Arc<super::line_layer::CelBufs>, String> {
    let mut slot = r.cel.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(c) = slot.as_ref() {
        return Ok(c.clone());
    }
    let made;
    let (pa, pb) = match src.preps.filter(|(x, y)| x.fits(r.w, r.h) && y.fits(r.w, r.h)) {
        Some(pp) => pp,
        None => {
            let (a, b) = src.imgs.ok_or("GPU synthesis: no drawing preparations")?;
            made = (effectcraft_flow::drawing_prep(a), effectcraft_flow::drawing_prep(b));
            (&made.0, &made.1)
        }
    };
    let c = Arc::new(super::line_layer::upload(ctx, p, pa, pb, src.field, r.w, r.h)?);
    *slot = Some(c.clone());
    Ok(c)
}

/// The in-between `t` (0 < t < 1) of resident pair `r` as a storage buffer (rgba f32 per pixel,
/// `r.w × r.h`), submitted but not waited for. with Cel Synth's `look` (the
/// drawings' preparations from `src`, kept with the pair).
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_look(
    ctx: &GpuContext,
    p: &FlowPipes,
    r: &Resident,
    t: f32,
    mode: Mode,
    hold_below: f32,
    look: Look,
    src: Option<&CelSrc<'_>>,
) -> Result<wgpu::Buffer, String> {
    let cel = match src.filter(|_| look.on(mode)) {
        Some(s) => Some(cel_of(ctx, p, r, s)?),
        None => None,
    };
    let mut g = Graph::default();
    let out = graph(&mut g, r, t, mode, hold_below, look, cel.as_deref());
    let (_, kept) = g.execute_keep(ctx, p, &[], &[out])?;
    kept.into_iter().next().ok_or_else(|| "GPU synthesis: no output".to_string())
}

/// The CPU's ends: A at `t ≤ 0`, B at `t ≥ 1`, the nearer frame when the field doesn't fit the
/// frames' size ratio check (`None`: synthesise).
fn ends(a: &Image, b: &Image, field: &FlowField, t: f32) -> Option<Image> {
    if !t.is_finite() || t <= 0.0 {
        return Some(a.clone());
    }
    if t >= 1.0 {
        return Some(b.clone());
    }
    let ok = (a.width, a.height) == (b.width, b.height) && a.width > 0 && a.height > 0 && field.w > 0 && field.h > 0;
    (!ok).then(|| if t < 0.5 { a.clone() } else { b.clone() })
}

/// The in-between `t` of `a` → `b` along `field` (any size; brought to the frames') with `mode`
/// and Hold Below Confidence `hold_below`, read back: what [`crate::flow`]'s callers outside the
/// compositor use (tests, the bench). `Err` when the GPU can't (the caller runs the CPU's).
pub fn synthesize(ctx: &GpuContext, a: &Image, b: &Image, field: &FlowField, t: f32, mode: Mode, hold_below: f32) -> Result<Image, String> {
    synthesize_look(ctx, a, b, field, t, mode, hold_below, Look::off(), None)
}

/// [`synthesize`] with Cel Synth's `look` (the drawings' preparations `preps`, made
/// here when `None`).
#[allow(clippy::too_many_arguments)]
pub fn synthesize_look(
    ctx: &GpuContext,
    a: &Image,
    b: &Image,
    field: &FlowField,
    t: f32,
    mode: Mode,
    hold_below: f32,
    look: Look,
    preps: Option<(&effectcraft_flow::DrawingPrep, &effectcraft_flow::DrawingPrep)>,
) -> Result<Image, String> {
    if let Some(e) = ends(a, b, field, t) {
        return Ok(e);
    }
    let p = synth_pipes(ctx)?;
    let r = upload(ctx, &p, a, b, field, [None, None])?;
    let cel = if look.on(mode) { Some(cel_of(ctx, &p, &r, &CelSrc { preps, imgs: Some((a, b)), field })?) } else { None };
    let mut g = Graph::default();
    let out = graph(&mut g, &r, t, mode, hold_below, look, cel.as_deref());
    let mut parts = g.execute(ctx, &p, &[out])?;
    let data = parts.pop().ok_or("GPU synthesis: no readback")?;
    let px: Vec<[f32; 4]> = data.as_chunks::<4>().0.to_vec();
    if px.len() != r.w * r.h {
        return Err("GPU synthesis: a short readback".into());
    }
    let mut img = Image::new(a.width, a.height);
    img.data = px;
    Ok(img)
}

/// The in-between of a pair already resident (`synthesize` without the upload), read back:
/// the bench's "frame of a cached pair".
pub fn synthesize_resident(ctx: &GpuContext, r: &ResidentPair, t: f32, mode: Mode, hold_below: f32) -> Result<Image, String> {
    synthesize_resident_look(ctx, r, t, mode, hold_below, Look::off())
}

/// [`synthesize_resident`] with Cel Synth's `look` (the preparations made and kept
/// with the pair on its first frame).
pub fn synthesize_resident_look(ctx: &GpuContext, r: &ResidentPair, t: f32, mode: Mode, hold_below: f32, look: Look) -> Result<Image, String> {
    let p = synth_pipes(ctx)?;
    let cel = if look.on(mode) { Some(cel_of(ctx, &p, &r.0, &CelSrc { preps: None, imgs: Some((&r.1, &r.2)), field: &r.3 })?) } else { None };
    let mut g = Graph::default();
    let out = graph(&mut g, &r.0, t, mode, hold_below, look, cel.as_deref());
    let mut parts = g.execute(ctx, &p, &[out])?;
    let data = parts.pop().ok_or("GPU synthesis: no readback")?;
    let mut img = Image::new(r.0.w as u32, r.0.h as u32);
    img.data = data.as_chunks::<4>().0.to_vec();
    Ok(img)
}

/// A pair uploaded for [`synthesize_resident`] (opaque; with its frames and field,
/// which [`synthesize_resident_look`] prepares the drawings from).
pub struct ResidentPair(pub(crate) Resident, pub(crate) Image, pub(crate) Image, pub(crate) FlowField);

/// Upload a pair for [`synthesize_resident`].
pub fn upload_pair(ctx: &GpuContext, a: &Image, b: &Image, field: &FlowField) -> Result<ResidentPair, String> {
    let p = synth_pipes(ctx)?;
    upload(ctx, &p, a, b, field, [None, None]).map(|r| ResidentPair(r, a.clone(), b.clone(), field.clone()))
}

// ---------------------------------------------------------------- the compositor's resident pairs

/// What a resident pair was uploaded from: the frames (by [`FrameKey`], was a
/// copy of each compared byte for byte) and the field (its cache entry, by address).
struct Entry {
    id: Weak<crate::display_free::DisplayFree>,
    field: Weak<dyn std::any::Any + Send + Sync>,
    a: FrameKey,
    b: FrameKey,
    pair: Arc<Resident>,
}

/// Resident pairs kept per device (two layers retimed at once keep theirs).
const KEEP: usize = 2;

/// Pixels of a frame [`FrameKey`] keeps as its collision check.
const KEY_SAMPLES: usize = 256;

/// A frame's identity for the resident cache without a copy of its 33 MB (1225
/// follow-up item 3): its size, two independent 64-bit hashes of every pixel's bits and, as the
/// collision check, [`KEY_SAMPLES`] pixels at a fixed stride. Equal pixels give equal keys; two
/// different frames would need both hashes and every sample to collide.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct FrameKey {
    w: u32,
    h: u32,
    hash: [u64; 2],
    samples: Vec<[u32; 4]>,
}

impl FrameKey {
    pub(crate) fn of(img: &Image) -> FrameKey {
        let bits = |p: &[f32; 4]| [p[0].to_bits(), p[1].to_bits(), p[2].to_bits(), p[3].to_bits()];
        // Four independent lanes (two pixels at a time: no long multiply chain).
        let mut h = [0x243F_6A88_85A3_08D3u64, 0x1319_8A2E_0370_7344, 0xA409_3822_299F_31D0, 0x082E_FA98_EC4E_6C89];
        let mix = |h: &mut u64, v: u64, k: u64| *h = (h.rotate_left(23) ^ v).wrapping_mul(k);
        let words = |p: &[f32; 4]| {
            let [r, g, b, a] = bits(p);
            (u64::from(r) | (u64::from(g) << 32), u64::from(b) | (u64::from(a) << 32))
        };
        for c in img.data.chunks(2) {
            if let Some(p) = c.first() {
                let (x, y) = words(p);
                mix(&mut h[0], x, 0x9E37_79B9_7F4A_7C15);
                mix(&mut h[1], y, 0xC2B2_AE3D_27D4_EB4F);
            }
            if let Some(p) = c.get(1) {
                let (x, y) = words(p);
                mix(&mut h[2], x, 0x1656_67B1_9E37_79F9);
                mix(&mut h[3], y, 0x85EB_CA77_C2B2_AE63);
            }
        }
        let n = img.data.len();
        let step = (n / KEY_SAMPLES).max(1);
        let samples = img.data.iter().step_by(step).take(KEY_SAMPLES).map(bits).collect();
        let hash = [h[0] ^ h[2].rotate_left(17) ^ (n as u64), h[1] ^ h[3].rotate_left(29)];
        FrameKey { w: img.width, h: img.height, hash, samples }
    }
}

fn resident_cache() -> &'static Mutex<Vec<Entry>> {
    static CACHE: OnceLock<Mutex<Vec<Entry>>> = OnceLock::new();
    CACHE.get_or_init(Default::default)
}

/// Drop the resident pairs of contexts that are gone (`DisplayFree`'s drop): they
/// held the device and two frames and a field of video memory until the next lookup.
pub(crate) fn forget_dead() {
    let dead: Vec<_> = {
        let mut c = resident_cache().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let (dead, live) = std::mem::take(&mut *c).into_iter().partition(|e| e.id.strong_count() == 0);
        *c = live;
        dead
    };
    drop(dead); // outside the lock
}

/// Bytes of the resident pairs kept on `ctx`'s device (a frame two pairs share
/// counts twice).
pub(crate) fn resident_bytes(ctx: &GpuContext) -> u64 {
    let id = Arc::downgrade(&ctx.display_free);
    let c = resident_cache().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    c.iter().filter(|e| e.id.ptr_eq(&id)).map(|e| [&e.pair.a, &e.pair.b, &e.pair.vec, &e.pair.aux].iter().map(|b| b.size()).sum::<u64>()).sum()
}

/// Resident pairs of the context `id` names (tests).
#[cfg(test)]
pub(crate) fn resident_for(id: &Weak<crate::display_free::DisplayFree>) -> usize {
    resident_cache().lock().map(|c| c.iter().filter(|e| e.id.ptr_eq(id)).count()).unwrap_or(0)
}

/// The resident pair of frames `a`, `b` and the field `field` (its cache entry `owner`, compared
/// by address) on `ctx`: kept from an earlier frame of the pair, else uploaded (and kept, the
/// oldest of [`KEEP`] dropped).
pub(crate) fn resident(
    ctx: &GpuContext,
    p: &FlowPipes,
    a: &Image,
    b: &Image,
    field: &FlowField,
    owner: &Arc<dyn std::any::Any + Send + Sync>,
) -> Result<Arc<Resident>, String> {
    let id = Arc::downgrade(&ctx.display_free);
    let (ka, kb) = (FrameKey::of(a), FrameKey::of(b)); // Outside the lock
    let mut c = resident_cache().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    c.retain(|e| e.id.strong_count() > 0 && e.field.strong_count() > 0);
    if let Some(pos) = c.iter().position(|e| e.id.ptr_eq(&id) && std::ptr::addr_eq(e.field.as_ptr(), Arc::as_ptr(owner)) && e.a == ka && e.b == kb) {
        let e = c.remove(pos);
        let pair = e.pair.clone();
        c.push(e);
        return Ok(pair);
    }
    // A frame another pair has on the device (in order: this pair's A is the last
    // pair's B) isn't uploaded again.
    let find = |img: &FrameKey| {
        c.iter().filter(|e| e.id.ptr_eq(&id)).find_map(|e| {
            if e.b == *img {
                Some(e.pair.b.clone())
            } else if e.a == *img {
                Some(e.pair.a.clone())
            } else {
                None
            }
        })
    };
    let reuse = [find(&ka), find(&kb)];
    drop(c);
    let pair = Arc::new(upload(ctx, p, a, b, field, [reuse[0].as_ref(), reuse[1].as_ref()])?);
    let mut c = resident_cache().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if c.len() >= KEEP {
        c.remove(0);
    }
    c.push(Entry { id, field: Arc::downgrade(owner), a: ka, b: kb, pair: pair.clone() });
    Ok(pair)
}

//! Restoration (`restore`): same-size clean-up networks through ONNX Runtime
//! (Interpret Footage ▸ AI Processing's restoration steps, the AI Restore effect).
//!
//! Every method is a fully convolutional ONNX model with one image input (`1×3×H×W`, NCHW, or
//! NHWC when its input shape says so; `1×4×H×W` for models that take a strength map as a fourth
//! channel, DRUNet's noise level) and one output of the same size, dynamic height and width.
//! The registry has one entry per method and precision (`scunet-fp32`, `dehalo-fp16`, …;
//! [`super::upscale::export_id`]); a request prefers its precision and takes the other when
//! only that one is installed.
//!
//! A request runs one or more models in order:
//! 1. The input frame from its file (float16, `interp`'s format).
//! 2. Its colour as the model's tensor, padded at the right and bottom to the method's multiple
//!    ([`Method::multiple`]: the U-Nets and window transformers need their downsampling depth,
//!    deband 256) by reflection, cropped back after the network.
//! 3. Between models the frame stays in memory (float16); the last one's output is clamped to
//!    0..1 and written as unsigned 16-bit (default) or float16.
//! 4. Alpha (4-channel frames) is not run through the networks: it is copied.
//!
//! A request that runs out of video memory is retried in tiles as `upscale`'s is
//! (the same levels, [`super::upscale::tile_for`]: 1024, 512, 256 px tiles with 32 px of context;
//! Restormer at 1080p needs them), each tile padded to the method's multiple on its own. SCUNet
//! and Restormer start in 512 px tiles ([`tile_of`]).
//!
//! The weight-free restoration filters (CAS, line darkening and thinning) are not here: the
//! app runs them itself (`effectcraft_effects::ai_filters`), no frame transfer needed.

use std::path::Path;
use std::time::Instant;

use effectcraft_ml_protocol::{ErrorKind, FrameFormat, RESTORE_MODELS, RestoreParams, RestoreReply};
use half::f16;

use super::onnx::{self, Layout, OnnxModel, Pad, Planes, View};
use super::upscale::{TILE_MARGIN, crop_frame, export_id, tile_rects, to_f16, to_u16};
use crate::engine::{Engine, Job, JobError};

/// A restoration method.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Method {
    pub name: &'static str,
    /// Input height and width must be multiples of this (the network's downsampling depth).
    pub multiple: usize,
    /// The default strength (0..1) of a model that takes a strength map as a fourth input
    /// channel (used only when the export's input has 4 channels).
    pub strength: f32,
    /// A float16 export can exist (some networks only work in float32).
    pub half: bool,
    /// The weights as the frame engine publishes them (named in the "not installed" message).
    pub weights: &'static str,
}

/// The methods, in [`RESTORE_MODELS`] order. Pad multiples: SCUNet's 8-pixel windows over three
/// 2× downsamplings (64), DRUNet's three (8), NAFNet's four (16), deband's (256); the compact
/// conv nets and the PLKSR/SPAN blocks take any size. GateR v3's depth isn't documented: 16 is
/// assumed (a larger multiple than needed only costs a few padded rows).
pub const METHODS: &[Method] = &[
    // Denoise: SCUNet (Swin-conv U-Net), float32 only.
    Method { name: "scunet", multiple: 64, strength: 0.0, half: false, weights: "scunet_color_real_psnr_fp32_op17_slim.onnx" },
    // Deblock: DPIR's DRUNet (strength = the noise level map, 15/255 by default).
    Method { name: "dpir", multiple: 8, strength: 15.0 / 255.0, half: true, weights: "drunet_deblocking_color.pth (export to ONNX)" },
    // Deblur: NAFNet (GoPro, width 64).
    Method { name: "nafnet", multiple: 16, strength: 0.0, half: true, weights: "NAFNet-GoPro-width64.pth (export to ONNX)" },
    // JPEG artefacts: RealPLKSR.
    Method { name: "real-plksr", multiple: 1, strength: 0.0, half: true, weights: "1xDeJPG_realplksr_otf.pth (export to ONNX)" },
    // Animation: compression and blur clean-up (SuperUltraCompact).
    Method { name: "anime1080fixer", multiple: 1, strength: 0.0, half: true, weights: "1x_Anime1080Fixer_SuperUltraCompact_op20_fp16_clamp.onnx" },
    // Animation: artefact removal (GateR v3).
    Method { name: "gater3", multiple: 16, strength: 0.0, half: true, weights: "1x_umzi_adc_gater3_v1_fp16_op17.onnx" },
    // Deband: deepDeband-f, float32 only, 256-pixel blocks.
    Method { name: "deepdeband", multiple: 256, strength: 0.0, half: false, weights: "deepdeband_f.pth (export to ONNX)" },
    // H.264 artefacts: RealPLKSR and SPAN variants.
    Method { name: "deh264_real", multiple: 1, strength: 0.0, half: true, weights: "1xDeH264_realplksr_fp16_op22_slim.onnx" },
    Method { name: "deh264_span", multiple: 1, strength: 0.0, half: true, weights: "1x_DeH264_SPAN_fp16_op20_slim.onnx" },
    // Deblur (SuperUltraCompact).
    Method { name: "hurrdeblur", multiple: 1, strength: 0.0, half: true, weights: "1x_HurrDeblur_SuperUltraCompact_fp16_op20.onnx" },
    // Dehalo (Compact).
    Method { name: "dehalo", multiple: 1, strength: 0.0, half: true, weights: "1x_DeHalo_v1_Compact_fp16_op20.onnx" },
    // Defocus deblur: Restormer (single-image defocus, DPDD), a 4-level U-Net (8).
    Method { name: "restormer_defocus", multiple: 8, strength: 0.0, half: true, weights: "single_image_defocus_deblurring.pth (export to ONNX)" },
];

/// `preload` of restoration export `id` (`<method>-fp16|fp32`), opened as
/// `restore` opens it.
pub(crate) fn preload_id(engine: &Engine, _: &Job, id: &str) -> Option<Result<(), JobError>> {
    METHODS.iter().any(|m| export_id(m.name, true) == id || export_id(m.name, false) == id).then(|| load(engine, id).map(|_| ()))
}

/// Export `id` with the session options `restore` opens it with ([`tuning`]).
fn load(engine: &Engine, id: &str) -> Result<std::sync::Arc<OnnxModel>, JobError> {
    onnx::load_with(engine, id, tuning(engine, id))
}

/// The session options of restoration export `id`: NHWC convolutions for the
/// plain conv nets that run faster so ([`super::upscale::nhwc_for`]: DeH264 SPAN 1.8×, DeHalo
/// 1.4× on 512 px tiles), unless a run of that session failed (then untuned, as `upscale`).
pub(crate) fn tuning(engine: &Engine, id: &str) -> onnx::Tuning {
    onnx::Tuning { prefer_nhwc: super::upscale::tuned(engine, id) && super::upscale::nhwc_for(id), ..onnx::Tuning::default() }
}

/// The method `name` (`None`: unknown).
pub fn method(name: &str) -> Option<&'static Method> {
    METHODS.iter().find(|m| m.name == name)
}

/// The export to run for `m`: the requested precision (float32 for methods without a float16
/// one), else the other, whichever is installed first; `missing_model` starting with the
/// method's name (the host marks that method as not installed).
pub fn choose(engine: &Engine, m: &Method, half: bool) -> Result<String, JobError> {
    let half = half && m.half;
    let cands = [export_id(m.name, half), export_id(m.name, !half)];
    let known: Vec<&String> = cands.iter().filter(|id| engine.registry.get(id).is_some()).collect();
    if let Some(id) = known.iter().find(|id| engine.registry.get(id).is_some_and(|s| engine.dirs.locate(s).is_some())) {
        return Ok((*id).clone());
    }
    match known.first() {
        Some(id) => match engine.require(id) {
            Ok(_) => Ok((*id).clone()),
            Err(JobError::Failed(ErrorKind::MissingModel, why)) => Err(JobError::missing_model(format!("{}: {why}", m.name))),
            Err(e) => Err(e),
        },
        None => Err(JobError::missing_model(format!(
            "{}: no ONNX export of this restoration model is installed or registered (its weights: {})",
            m.name, m.weights
        ))),
    }
}

/// `restore`: see the module docs.
pub fn restore(engine: &Engine, job: &Job, p: &RestoreParams) -> Result<RestoreReply, JobError> {
    let t0 = Instant::now();
    if p.models.is_empty() {
        return Err(JobError::bad_request("restore needs at least one model"));
    }
    let mut methods = vec![];
    for name in &p.models {
        let name = name.trim();
        let m = method(name).ok_or_else(|| JobError::bad_request(format!("unknown restoration model \"{name}\" (known: {})", RESTORE_MODELS.join(", "))))?;
        methods.push(m);
    }
    let (w, h, c) = (p.width as usize, p.height as usize, p.channels as usize);
    if p.width == 0 || p.height == 0 || p.width > onnx::MAX_SIDE || p.height > onnx::MAX_SIDE {
        return Err(JobError::bad_request(format!("frame size {}×{} out of range (at most {} a side)", p.width, p.height, onnx::MAX_SIDE)));
    }
    if !(c == 3 || c == 4) {
        return Err(JobError::bad_request(format!("channels must be 3 or 4, not {c}")));
    }
    if p.input.is_empty() || p.out.is_empty() {
        return Err(JobError::bad_request("restore needs an input and an output file"));
    }
    // Every model is checked before any runs (a missing one fails the request at once).
    let ids = methods.iter().map(|m| choose(engine, m, p.half)).collect::<Result<Vec<String>, JobError>>()?;
    // 1. The frame.
    let tr = Instant::now();
    let frame = onnx::read_frame(Path::new(&p.input), w, h, c)?;
    let read_ms = ms(tr);
    job.check()?;
    // 4. Alpha, copied.
    let alpha: Option<Vec<f32>> = (c == 4).then(|| frame.as_chunks::<4>().0.iter().map(|px| px[3].to_f32().clamp(0.0, 1.0)).collect());
    // 2–3. The models in order.
    let tn = Instant::now();
    let mut cur = frame;
    let mut cc = c;
    let mut out: Option<Output> = None;
    let mut provider = "cpu";
    let n = methods.len();
    let mut tiles = 1usize;
    for (k, (m, id)) in methods.iter().zip(&ids).enumerate() {
        job.check()?;
        if n > 1 {
            job.progress(k as f64 / n as f64, "Restoring");
        }
        let mut model = load(engine, id)?; // Its session options
        provider = model.provider;
        let layout = model.layout;
        let strength = p.strength.get(k).filter(|s| **s >= 0.0).map_or(m.strength, |s| s.min(1.0) as f32);
        let last = k + 1 == n;
        let format = p.format;
        let take_in = |layout: Layout, v: View<'_>, tc: usize, padded: (usize, usize)| -> Output {
            match (last, format) {
                (false, _) => Output::Frame(onnx::to_frame(&v.to_planes(), None, layout, tc, padded, (w, h))),
                (true, FrameFormat::U16) => Output::U16(to_u16(v, layout, tc, padded, (w, h), alpha.as_deref())),
                (true, FrameFormat::F16) => Output::F16(to_f16(v, layout, tc, padded, (w, h), alpha.as_deref())),
            }
        };
        let take = |v: View<'_>, tc: usize, padded: (usize, usize)| take_in(layout, v, tc, padded);
        // The retry level's tiles (none: the whole frame), at most the method's own.
        let mut run = |model: &OnnxModel| -> Result<Output, JobError> {
            match tile_of(job.level(), m) {
                None => run_pass(engine, model, m, &cur, (w, h, cc), strength, &take),
                // Tile by tile (an interleaved frame), then the same output.
                Some(t) => {
                    let rects = aligned(tile_rects((w, h), t, TILE_MARGIN), m.multiple);
                    tiles = tiles.max(rects.len());
                    let frame = run_tiled(engine, job, model, m, &cur, (w, h, cc), strength, &rects)?;
                    Ok(take_in(Layout::Nhwc, View::F16(&frame), 3, (w, h)))
                }
            }
        };
        let ran = match run(&model) {
            // The tuned (NHWC) session failed on this model: untuned from now on.
            Err(JobError::Failed(kind, why)) if kind != ErrorKind::Oom && model.tuning.prefer_nhwc => {
                log::warn!("{id}: the tuned session failed ({why}); loading it untuned");
                super::upscale::untune(engine, id);
                model = load(engine, id)?;
                run(&model)?
            }
            r => r?,
        };
        match ran {
            Output::Frame(f) => {
                cur = f;
                cc = 3;
            }
            o => out = Some(o),
        }
    }
    let run_ms = ms(tn);
    // The output.
    let tw = Instant::now();
    match out {
        Some(Output::U16(v)) => onnx::write_frame_u16(Path::new(&p.out), &v)?,
        Some(Output::F16(v)) => onnx::write_frame(Path::new(&p.out), &v)?,
        _ => return Err(JobError::internal("no restoration model ran")),
    }
    let write_ms = ms(tw);
    Ok(RestoreReply {
        output: p.out.clone(),
        width: p.width,
        height: p.height,
        channels: c as u8,
        format: p.format,
        models: ids,
        tiles: u32::try_from(tiles).unwrap_or(u32::MAX),
        provider: provider.into(),
        ms: ms(t0),
        read_ms,
        run_ms,
        write_ms,
    })
}

/// The largest tile a method runs in: SCUNet's whole 1080p frame runs out of the
/// 5060 Ti's 16 GB and Restormer's fills it (27 s a frame; 13.5 s in 512 px tiles).
/// Others: whole frames until a retry.
fn largest_tile(m: &Method) -> Option<usize> {
    matches!(m.name, "scunet" | "restormer_defocus").then_some(512)
}

/// The tile size retry `level` runs method `m` in (none: the whole frame).
/// A method that starts in tiles retries in the next smaller ones (the
/// engine retries once, one level up: the same size would run out again), down to the smallest.
pub fn tile_of(level: u8, m: &Method) -> Option<usize> {
    super::upscale::capped_tile(level, largest_tile(m)) // Shared with `upscale`
}

/// `rects` with each input's left and top edge moved back to a multiple of
/// `multiple` (at most `multiple − 1` more context), so a tile's pixels sit on the same
/// downsampling grid as in the whole frame (a U-Net's pooling would otherwise see other blocks).
pub fn aligned(rects: Vec<super::upscale::Tile>, multiple: usize) -> Vec<super::upscale::Tile> {
    let m = multiple.max(1);
    rects
        .into_iter()
        .map(|mut t| {
            let (dx, dy) = (t.input.x % m, t.input.y % m);
            t.input.x -= dx;
            t.input.w = t.input.w.saturating_add(dx);
            t.input.y -= dy;
            t.input.h = t.input.h.saturating_add(dy);
            t
        })
        .collect()
}

/// One model over a `w × h × c` frame tile by tile (`rects`): each tile's input
/// runs through [`run_pass`] (padded to the method's multiple on its own) and lands in the output,
/// a `w × h` frame (float16, 3 channels interleaved, clamped at 0). A cancel stops between tiles.
/// The tiles are cross-faded over the [`TILE_MARGIN`] px around each
/// inner core edge ([`feather`], [`Blend`]) instead of cut at it: Restormer's attention spans the
/// whole tile, so neighbouring tiles differ in tone and a hard cut left a step along every edge.
#[allow(clippy::too_many_arguments)]
fn run_tiled(
    engine: &Engine,
    job: &Job,
    model: &OnnxModel,
    m: &Method,
    frame: &[f16],
    (w, h, c): (usize, usize, usize),
    strength: f32,
    rects: &[super::upscale::Tile],
) -> Result<Vec<f16>, JobError> {
    let mut blend = Blend::new(w, h);
    let layout = model.layout;
    let n = rects.len().max(1);
    for (i, t) in rects.iter().enumerate() {
        job.check()?;
        if n > 1 {
            job.progress(i as f64 / n as f64, "Restoring");
        }
        let input = crop_frame(frame, (w, c), t.input);
        let size = (t.input.w, t.input.h);
        let whole = |v: View<'_>, tc: usize, padded: (usize, usize)| super::upscale::core_of(v, layout, tc, padded, (0, 0), size);
        let part = run_pass(engine, model, m, &input, (t.input.w, t.input.h, c), strength, &whole)?;
        blend.add(t, &part, TILE_MARGIN);
    }
    Ok(blend.finish())
}

/// Tile `t`'s weight (0..1) at frame column or row `p`, along one axis
/// (`core` = the core's start and length on it, `len` = the frame's): 1 inside the core away from
/// its inner edges, a linear ramp over `margin / 2` px each side of an inner edge (0.5 on it), 0
/// beyond. Outer edges (the frame's) have no ramp.
pub fn feather(p: usize, (start, n): (usize, usize), len: usize, margin: usize) -> f32 {
    let (end, at) = (start.saturating_add(n), p as f32 + 0.5);
    let mut wt = 1f32;
    // The ramps span the inner half of the context `tile_rects` gave the edge (`margin`, less near
    // the frame's): the outer half, which saw the tile's padding, weighs nothing.
    if start > 0 {
        let m = margin.min(start).max(1) as f32;
        wt = wt.min(((at - (start as f32 - m / 2.0)) / m).clamp(0.0, 1.0));
    }
    if end < len {
        let m = margin.min(len - end).max(1) as f32;
        wt = wt.min(((end as f32 + m / 2.0 - at) / m).clamp(0.0, 1.0));
    }
    wt
}

/// A `w × h` 3-channel frame summed from weighted tiles ([`feather`]) and
/// divided by the weights.
pub struct Blend {
    w: usize,
    h: usize,
    sum: Vec<f32>,
    weight: Vec<f32>,
}

impl Blend {
    pub fn new(w: usize, h: usize) -> Self {
        let n = w.saturating_mul(h);
        Self { w, h, sum: vec![0.0; n.saturating_mul(3)], weight: vec![0.0; n] }
    }

    /// Tile `t`'s result `part` (its whole input rectangle, 3 channels interleaved).
    pub fn add(&mut self, t: &super::upscale::Tile, part: &[f16], margin: usize) {
        let (core, r) = (t.core, t.input);
        for y in 0..r.h {
            let fy = r.y + y;
            let wy = feather(fy, (core.y, core.h), self.h, margin);
            if wy <= 0.0 || fy >= self.h {
                continue;
            }
            for x in 0..r.w {
                let fx = r.x + x;
                let wt = wy * feather(fx, (core.x, core.w), self.w, margin);
                if wt <= 0.0 || fx >= self.w {
                    continue;
                }
                let at = y * r.w + x;
                let (Some(src), Some(wsum)) = (part.get(at * 3..at * 3 + 3), self.weight.get_mut(fy * self.w + fx)) else { continue };
                *wsum += wt;
                if let Some(dst) = self.sum.get_mut((fy * self.w + fx) * 3..(fy * self.w + fx) * 3 + 3) {
                    for (d, s) in dst.iter_mut().zip(src) {
                        *d += wt * s.to_f32();
                    }
                }
            }
        }
    }

    /// The blended frame (float16, 3 channels interleaved).
    pub fn finish(self) -> Vec<f16> {
        self.sum.as_chunks::<3>().0.iter().zip(&self.weight).flat_map(|(px, wt)| px.map(|v| f16::from_f32(if *wt > 0.0 { v / wt } else { 0.0 }))).collect()
    }
}

/// What a model's output becomes.
enum Output {
    /// The next model's input frame (float16, 3 channels).
    Frame(Vec<f16>),
    /// The reply's samples.
    U16(Vec<u16>),
    F16(Vec<f16>),
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.0
}

/// How many image channels `model` takes (3, or 4 with a strength map), from its input shape.
pub fn input_channels(model: &OnnxModel) -> usize {
    let dims = model.inputs.first().map(|i| i.dims.as_slice()).unwrap_or(&[]);
    let c = match (model.layout, dims) {
        (Layout::Nchw, [_, c, _, _]) | (Layout::Nhwc, [_, _, _, c]) => *c,
        _ => 3,
    };
    if c == 4 { 4 } else { 3 }
}

/// `t` (3 channels, `layout`, `pw × ph`) with a fourth channel of constant `v`.
pub fn with_constant_channel(t: Planes, layout: Layout, (pw, ph): (usize, usize), v: f32) -> Planes {
    let n = pw * ph;
    fn go<T: Copy>(d: Vec<T>, layout: Layout, n: usize, v: T) -> Vec<T> {
        match layout {
            Layout::Nchw => {
                let mut d = d;
                d.resize(n * 4, v);
                d
            }
            Layout::Nhwc => {
                let mut out = Vec::with_capacity(n * 4);
                for px in d.as_chunks::<3>().0 {
                    out.extend_from_slice(px);
                    out.push(v);
                }
                out.resize(n * 4, v);
                out
            }
        }
    }
    match t {
        Planes::F16(d) => Planes::F16(go(d, layout, n, f16::from_f32(v))),
        Planes::F32(d) => Planes::F32(go(d, layout, n, v)),
    }
}

/// One model over the colour of a `w × h × c` frame: `take` gets the output tensor where it
/// lies, its channel count and its padded size. An out-of-memory unloads the model before
/// answering `oom`.
fn run_pass<R>(
    engine: &Engine,
    model: &OnnxModel,
    m: &Method,
    frame: &[f16],
    (w, h, c): (usize, usize, usize),
    strength: f32,
    take: &dyn Fn(View<'_>, usize, (usize, usize)) -> R,
) -> Result<R, JobError> {
    let (pw, ph) = (onnx::pad_to(w, m.multiple), onnx::pad_to(h, m.multiple));
    let pad = if (pw, ph) == (w, h) { Pad::Zero } else { Pad::Reflect };
    if !model.seen((ph, pw)) {
        log::info!("{}: first run at {pw}×{ph} (picks the convolution algorithms)", model.id);
    }
    let mut input = onnx::to_tensor(frame, (w, h, c), &[0, 1, 2], (pw, ph), pad, model.elem, model.layout);
    let tc = input_channels(model);
    if tc == 4 {
        input = with_constant_channel(input, model.layout, (pw, ph), strength);
    }
    let name = model.inputs.first().map(|i| i.name.clone()).ok_or_else(|| JobError::internal(format!("{} has no input", model.id)))?;
    let r = model.run_view(&[(name.as_str(), &input, model.layout.shape(tc, pw, ph))], |shape, data| match model.layout.split(shape) {
        Some((oc, oh, ow)) if oc >= 3 && oh == ph && ow == pw && data.len() >= oc * ow * oh => Ok(take(data, oc, (ow, oh))),
        _ => Err(JobError::internal(format!("{}: unexpected output shape {shape:?} for a {pw}×{ph} input", model.id))),
    });
    match r {
        Ok(r) => r,
        Err(JobError::Failed(ErrorKind::Oom, msg)) => {
            engine.unload(Some(std::slice::from_ref(&model.id)));
            Err(JobError::Failed(ErrorKind::Oom, msg))
        }
        Err(e) => Err(e),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vision::onnx::Elem;

    fn elem_of(p: &Planes) -> Elem {
        match p {
            Planes::F16(_) => Elem::F16,
            Planes::F32(_) => Elem::F32,
        }
    }

    #[test]
    fn methods_follow_the_protocol_list_and_have_pad_multiples() {
        let names: Vec<&str> = METHODS.iter().map(|m| m.name).collect();
        assert_eq!(names, RESTORE_MODELS);
        assert_eq!(method("deepdeband").map(|m| m.multiple), Some(256));
        assert_eq!(method("scunet").map(|m| (m.multiple, m.half)), Some((64, false)));
        assert_eq!(method("dpir").map(|m| m.multiple), Some(8));
        assert_eq!(method("nafnet").map(|m| m.multiple), Some(16));
        assert!(method("dpir").is_some_and(|m| m.strength > 0.0));
        assert!(method("nope").is_none());
        // A padded 1080p frame per multiple.
        assert_eq!(onnx::pad_to(1080, 256), 1280);
        assert_eq!(onnx::pad_to(1080, 64), 1088);
        assert_eq!(onnx::pad_to(1920, 64), 1920);
        assert_eq!(onnx::pad_to(1080, 1), 1080);
    }

    #[test]
    fn a_strength_channel_is_appended_in_either_layout() {
        // 2×1, 3 channels, values 1..6.
        let nchw = Planes::F32(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let Planes::F32(v) = with_constant_channel(nchw, Layout::Nchw, (2, 1), 0.5) else { panic!() };
        assert_eq!(v, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 0.5, 0.5]);
        let nhwc = Planes::F16([1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0].iter().map(|x| f16::from_f32(*x)).collect());
        let p = with_constant_channel(nhwc, Layout::Nhwc, (2, 1), 0.25);
        assert_eq!(elem_of(&p), Elem::F16);
        let Planes::F16(v) = p else { panic!() };
        let v: Vec<f32> = v.iter().map(|x| x.to_f32()).collect();
        assert_eq!(v, [1.0, 2.0, 3.0, 0.25, 4.0, 5.0, 6.0, 0.25]);
    }

    /// Tile inputs start on the method's multiple; cores and right / bottom edges
    /// stay where they were, so every pixel is still covered once.
    #[test]
    fn tile_inputs_start_on_the_methods_multiple() {
        let rects = super::super::upscale::tile_rects((601, 333), 256, super::super::upscale::TILE_MARGIN);
        let got = aligned(rects.clone(), 8);
        assert!(rects.iter().any(|t| t.input.x % 8 != 0), "the fixture needs an unaligned tile");
        for (a, b) in rects.iter().zip(&got) {
            assert_eq!(a.core, b.core);
            assert_eq!((b.input.x % 8, b.input.y % 8), (0, 0));
            assert_eq!((b.input.x + b.input.w, b.input.y + b.input.h), (a.input.x + a.input.w, a.input.y + a.input.h));
            assert!(a.input.x - b.input.x < 8 && a.input.y - b.input.y < 8);
        }
        assert_eq!(aligned(rects.clone(), 1), rects);
    }

    /// SCUNet and Restormer run in 512 px tiles from the first try (smaller at a
    /// later retry level); the rest whole until a retry.
    #[test]
    fn heavy_methods_start_in_tiles() {
        let (scunet, restormer, dehalo) = (method("scunet").unwrap(), method("restormer_defocus").unwrap(), method("dehalo").unwrap());
        assert_eq!(tile_of(0, scunet), Some(512));
        assert_eq!(tile_of(0, restormer), Some(512));
        assert_eq!((tile_of(0, dehalo), tile_of(1, dehalo)), (None, Some(1024)));
        // The engine retries an out-of-memory run once, one level up: that
        // level's tiles are smaller than the ones that failed (512 px tiles retried as 512 px
        // tiles ran out again), down to the smallest.
        for m in METHODS {
            let tiles: Vec<usize> = (0..=super::super::upscale::LEVELS).map(|l| tile_of(l, m).unwrap_or(usize::MAX)).collect();
            for (l, pair) in tiles.windows(2).enumerate() {
                assert!(pair[1] < pair[0] || pair[1] == 256, "{}: level {} runs {:?}, level {l} {:?}", m.name, l + 1, pair[1], pair[0]);
            }
        }
        assert_eq!((tile_of(1, scunet), tile_of(3, restormer)), (Some(256), Some(256)));
    }

    /// Tiles cross-fade over the context around each inner edge: the weights
    /// of the tiles over any pixel add up to 1 (odd sizes, aligned inputs, frames smaller than a
    /// tile), a tile adds nothing outside its input, equal tiles give the frame back exactly and
    /// two tiles of different tone meet in a ramp, not a step.
    #[test]
    fn tiles_cross_fade_at_their_edges() {
        use super::super::upscale::{TILE_MARGIN, tile_rects};
        for ((w, h), tile, multiple) in [((601, 333), 256, 8), ((700, 420), 256, 64), ((1920, 1080), 512, 64), ((100, 40), 256, 1), ((300, 290), 256, 1)] {
            let rects = aligned(tile_rects((w, h), tile, TILE_MARGIN), multiple);
            let mut total = vec![0f32; w * h];
            for t in &rects {
                for y in 0..h {
                    for x in 0..w {
                        let wt = feather(x, (t.core.x, t.core.w), w, TILE_MARGIN) * feather(y, (t.core.y, t.core.h), h, TILE_MARGIN);
                        let inside = (t.input.x..t.input.x + t.input.w).contains(&x) && (t.input.y..t.input.y + t.input.h).contains(&y);
                        assert!(inside || wt == 0.0, "{w}×{h}: {t:?} weighs {wt} at ({x}, {y})");
                        total[y * w + x] += wt;
                    }
                }
            }
            assert!(total.iter().all(|s| (s - 1.0).abs() < 1e-4), "{w}×{h} @{tile}: weights {:?}", total.iter().find(|s| (*s - 1.0).abs() >= 1e-4));
        }
        // Two tiles side by side: 0.25 and 0.75 meet in a ramp over the 64 px around the edge.
        let rects = tile_rects((300, 4), 256, TILE_MARGIN);
        assert_eq!(rects.len(), 2);
        let mut blend = Blend::new(300, 4);
        let mut same = Blend::new(300, 4);
        for (t, v) in rects.iter().zip([0.25f32, 0.75]) {
            blend.add(t, &vec![f16::from_f32(v); t.input.w * t.input.h * 3], TILE_MARGIN);
            same.add(t, &vec![f16::from_f32(0.5); t.input.w * t.input.h * 3], TILE_MARGIN);
        }
        assert!(same.finish().iter().all(|v| v.to_f32() == 0.5));
        let row: Vec<f32> = blend.finish().iter().step_by(3).take(300).map(|v| v.to_f32()).collect();
        let edge = rects[1].core.x;
        assert_eq!((row[0], row[edge - TILE_MARGIN - 1], row[edge + TILE_MARGIN], row[299]), (0.25, 0.25, 0.75, 0.75));
        assert!((row[edge] - 0.5).abs() < 0.01, "{}", row[edge]);
        let steps = row.windows(2).map(|p| (p[1] - p[0]).abs()).fold(0f32, f32::max);
        assert!(steps < 0.5 / 30.0, "the largest step is {steps}");
        // The outer half of the context (it saw the tile's padding) weighs nothing.
        assert_eq!(feather(edge - TILE_MARGIN / 2 - 1, (edge, 44), 300, TILE_MARGIN), 0.0);
        assert!(feather(edge - TILE_MARGIN / 2, (edge, 44), 300, TILE_MARGIN) > 0.0);
    }
}

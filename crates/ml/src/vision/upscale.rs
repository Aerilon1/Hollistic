//! Upscaling (`upscale`): 2× super-resolution networks through ONNX Runtime
//! (Interpret Footage ▸ AI Processing).
//!
//! Every method is a fully convolutional ONNX model with one image input (`1×3×H×W`, NCHW, or
//! NHWC when its input shape says so) and one output `factor ×` the size, dynamic height and
//! width. The registry has one entry per method and precision (`compact-fp16`, `span-fp32`, …;
//! [`export_id`]); a request prefers its precision and takes the other when only that one is
//! installed.
//!
//! A request:
//! 1. The input frame from its file (float16, `interp`'s format).
//! 2. Its colour as the model's tensor, padded at the right and bottom to the method's multiple
//!    ([`Method::multiple`]: 4 for the CUGAN cascade, 1 for the plain conv nets) by reflection,
//!    as the methods' reference does (no padding at all when the size already fits).
//! 3. The network once per 2× (4× = twice), the output cropped back and clamped to 0..1.
//! 4. Alpha (4-channel frames) is not run through the network: it is resized bilinearly (the
//!    models are trained on colour; a matte only needs to stay aligned and smooth).
//! 5. Written as unsigned 16-bit (default) or float16, pixel-interleaved.
//!
//! The whole frame runs in one pass: a 1080p → 4K pass of the Compact model holds well under the
//! card's memory. a request that runs out of memory is retried once in tiles
//! ([`crate::engine::Engine::run_levels`]): the job's level ([`crate::engine::Job::level`]) 1, 2, 3
//! cuts each pass's input into tiles of at most 1024, 512 or 256 px ([`tile_rects`]), each with
//! [`TILE_MARGIN`] px of context on its inner edges, run through the network one by one and cropped
//! to their cores before they land in the output; the reply's `tiles` says how many (the most of
//! any pass). The level that worked is recorded, so later frames of that size start tiled.
//! Temporal models (AnimeSR: previous/next frame and a recurrent state) are listed but need an
//! export and a frame-sequence request this command doesn't have yet: they answer as not
//! installed, or, registered, as not supported. RealViformer (temporal, a carried
//! state per sequence) runs in [`super::realviformer`].

use std::path::Path;
use std::time::Instant;

use effectcraft_ml_protocol::{DEFAULT_UPSCALE_MODEL, ErrorKind, FrameFormat, UPSCALE_MODELS, UpscaleParams, UpscaleReply};
use half::f16;
use rayon::prelude::*;

use super::onnx::{self, Layout, OnnxModel, Pad, View};
use crate::engine::{Engine, Job, JobError};

/// The retry levels' tile sizes (level 1, 2, 3; level 0 is the whole frame).
pub const TILES: [usize; 3] = [1024, 512, 256];
/// Retry levels `upscale` has ([`crate::plan::levels`]).
pub const LEVELS: u8 = 3;
/// Context around a tile's core on its inner edges (input pixels).
pub const TILE_MARGIN: usize = 32;

/// The tile size of retry `level` (`None`: the whole frame).
pub fn tile_for(level: u8) -> Option<usize> {
    let i = usize::from(level.checked_sub(1)?);
    TILES.get(i).or(TILES.last()).copied()
}

/// The tile size retry `level` runs in for a method that starts in tiles of at most
/// `cap` px (none: [`tile_for`]): level 0 is `cap`, each retry the next smaller of [`TILES`] (the
/// engine retries once, one level up: the same size would run out again), down to the smallest.
/// (The rule for `restore::tile_of`, moved here for the upscalers.)
pub fn capped_tile(level: u8, cap: Option<usize>) -> Option<usize> {
    let Some(cap) = cap else { return tile_for(level) };
    let smaller: Vec<usize> = TILES.iter().copied().filter(|t| *t < cap).collect();
    match usize::from(level).checked_sub(1) {
        None => Some(cap),
        Some(k) => smaller.get(k).or(smaller.last()).copied().or(Some(cap)),
    }
}

/// The tile size retry `level` runs upscaler `m` in (none: the whole frame).
pub fn tile_of(level: u8, m: &Method) -> Option<usize> {
    capped_tile(level, largest_tile(m))
}

/// The largest tile an upscaler starts in (none: whole frames until a retry). 4xBHI
/// (a 4× model asked for 2×: a 7680×4320 result before the shrink) fills the 16 GB card on whole
/// 1080p frames: the fifth run took 24.1 s with no memory left (the first 9.0 s), against 9.1 s at
/// 5.7 GB in 1024 px tiles and 11.9 s in 512 px ones (idle 5060 Ti). The others ran faster
/// whole than tiled with memory to spare.
fn largest_tile(m: &Method) -> Option<usize> {
    match m.name {
        "bhi_realplksr" => Some(1024),
        // RealViformer's whole 1080p frame asks for 4.3 GB buffers and runs out; 1024
        // px tiles fill the card (15.7 GB peak, 8.5 s), 512 px ones take 8.2 GB (15.3 s; idle 5060 Ti).
        "realviformer" => Some(512),
        _ => None,
    }
}

/// A rectangle of pixels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Rect {
    pub x: usize,
    pub y: usize,
    pub w: usize,
    pub h: usize,
}

/// One tile: the `core` it contributes to the output, and the `input` it runs on
/// (the core plus up to the margin on each inner edge, inside the frame).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Tile {
    pub core: Rect,
    pub input: Rect,
}

/// The spans of a side of `n` pixels: (core start, core length, input start, input length). A
/// side that fits in `tile` is one span; a longer one is cut into equal cores of at most
/// `tile − 2·margin`, so no input is longer than `tile`.
fn spans(n: usize, tile: usize, margin: usize) -> Vec<(usize, usize, usize, usize)> {
    if n == 0 {
        return Vec::new();
    }
    if n <= tile {
        return vec![(0, n, 0, n)];
    }
    let step = tile.saturating_sub(margin.saturating_mul(2)).max(1);
    let k = n.div_ceil(step);
    (0..k)
        .map(|i| {
            let a = i.saturating_mul(n) / k;
            let b = (i + 1).saturating_mul(n) / k;
            let s = a.saturating_sub(margin);
            let e = b.saturating_add(margin).min(n);
            (a, b.saturating_sub(a), s, e.saturating_sub(s))
        })
        .collect()
}

/// The tiles of a `w × h` frame for tiles of `tile` px with `margin` px of context
/// on inner edges, row by row. Their cores cover every pixel exactly once; a frame that fits in
/// one tile is one tile (no margin).
pub fn tile_rects((w, h): (usize, usize), tile: usize, margin: usize) -> Vec<Tile> {
    let (xs, ys) = (spans(w, tile, margin), spans(h, tile, margin));
    let mut out = Vec::with_capacity(xs.len().saturating_mul(ys.len()));
    for &(cy, ch, iy, ih) in &ys {
        for &(cx, cw, ix, iw) in &xs {
            out.push(Tile { core: Rect { x: cx, y: cy, w: cw, h: ch }, input: Rect { x: ix, y: iy, w: iw, h: ih } });
        }
    }
    out
}

/// An upscaling method.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Method {
    pub name: &'static str,
    /// The model's own factor (the output is this many times the input per pass).
    pub native: u32,
    /// Input height and width must be multiples of this (the CUGAN cascade's skip connections
    /// line up only at multiples of 4; plain conv nets take any size).
    pub multiple: usize,
    /// It needs the neighbouring frames and a recurrent state (AnimeSR).
    pub temporal: bool,
}

/// The methods, in [`UPSCALE_MODELS`] order.
pub const METHODS: &[Method] = &[
    // Real-ESRGAN Compact (SRVGG): plain 3×3 convs and a pixel shuffle.
    Method { name: "compact", native: 2, multiple: 1, temporal: false },
    // SPAN: conv blocks with parameter-free attention.
    Method { name: "span", native: 2, multiple: 1, temporal: false },
    // ShuffleCUGAN: a two-level down/up cascade.
    Method { name: "cugan", native: 2, multiple: 4, temporal: false },
    // RTMoSR: conv blocks.
    Method { name: "rtmosr", native: 2, multiple: 1, temporal: false },
    // AnimeSR v2: recurrent, 4× native (its reference resizes the result to 2×).
    Method { name: "animesr", native: 4, multiple: 4, temporal: true },
    // The Best / Fast picks: RealPLKSR
    // (DySample) 2× and 4×, RCAN 2×, SPAN 2×; fully convolutional, any size.
    Method { name: "public_realplksr", native: 2, multiple: 1, temporal: false },
    Method { name: "bhi_realplksr", native: 4, multiple: 1, temporal: false },
    Method { name: "animesharp4", native: 2, multiple: 1, temporal: false },
    Method { name: "anisd_realplksr", native: 2, multiple: 1, temporal: false },
    Method { name: "vhs2hd", native: 2, multiple: 1, temporal: false },
    Method { name: "liveaction_span", native: 2, multiple: 1, temporal: false },
    Method { name: "anisd_span", native: 2, multiple: 1, temporal: false },
    // RealViformer ×4: recurrent (a carried state, [`super::realviformer`]); its
    // step pads to multiples of 32 itself.
    Method { name: "realviformer", native: 4, multiple: 32, temporal: true },
];

/// The method `name` (`None`: unknown).
pub fn method(name: &str) -> Option<&'static Method> {
    METHODS.iter().find(|m| m.name == name)
}

/// The registry id of `method`'s export in a precision (`compact-fp16`).
pub fn export_id(method: &str, half: bool) -> String {
    format!("{method}-{}", if half { "fp16" } else { "fp32" })
}

/// The export to run: the requested precision, else the other, whichever is installed first;
/// `missing_model` naming the preferred one (or saying the method has no export at all).
pub fn choose(engine: &Engine, method: &str, half: bool) -> Result<String, JobError> {
    let cands = [export_id(method, half), export_id(method, !half)];
    let known: Vec<&String> = cands.iter().filter(|id| engine.registry.get(id).is_some()).collect();
    if let Some(id) = known.iter().find(|id| engine.registry.get(id).is_some_and(|s| engine.dirs.locate(s).is_some())) {
        return Ok((*id).clone());
    }
    match known.first() {
        Some(id) => {
            engine.require(id)?;
            Ok((*id).clone())
        }
        None => Err(JobError::missing_model(format!("{method}: no ONNX export of this upscaler is installed or registered"))),
    }
}

/// `upscale`: see the module docs.
pub fn upscale(engine: &Engine, job: &Job, p: &UpscaleParams) -> Result<UpscaleReply, JobError> {
    let t0 = Instant::now();
    let name = p.model.as_deref().map(str::trim).filter(|m| !m.is_empty()).unwrap_or(DEFAULT_UPSCALE_MODEL);
    let Some(m) = method(name) else {
        return Err(JobError::bad_request(format!("unknown upscaling model \"{name}\" (known: {})", UPSCALE_MODELS.join(", "))));
    };
    if !(p.factor == 2 || p.factor == 4) {
        return Err(JobError::bad_request(format!("factor must be 2 or 4, not {}", p.factor)));
    }
    let (w, h, c) = (p.width as usize, p.height as usize, p.channels as usize);
    // A 4× model asked for 2× makes a 4× frame first.
    let max_in = onnx::MAX_SIDE / u32::from(p.factor).max(m.native);
    if p.width == 0 || p.height == 0 || p.width > max_in || p.height > max_in {
        return Err(JobError::bad_request(format!("frame size {}×{} out of range for {}× (at most {max_in} a side)", p.width, p.height, p.factor)));
    }
    if !(c == 3 || c == 4) {
        return Err(JobError::bad_request(format!("channels must be 3 or 4, not {c}")));
    }
    if p.input.is_empty() || p.out.is_empty() {
        return Err(JobError::bad_request("upscale needs an input and an output file"));
    }
    let id = choose(engine, m.name, p.half)?;
    if m.temporal && m.name == super::realviformer::NAME {
        return super::realviformer::upscale(engine, job, p, m, &id);
    }
    if m.temporal {
        return Err(JobError::bad_request(format!("{}: temporal upscalers (previous and next frames) are not supported by this worker yet", m.name)));
    }
    // 1. The frame.
    let tr = Instant::now();
    let frame = onnx::read_frame(Path::new(&p.input), w, h, c)?;
    let read_ms = ms(tr);
    job.check()?;
    // 2–3. The passes; 4. alpha.
    let tn = Instant::now();
    let mut model = load(engine, &id)?;
    let passes = if p.factor == 4 && m.native == 2 { 2 } else { 1 };
    let (ow, oh) = (w * p.factor as usize, h * p.factor as usize);
    // How much the passes' result is larger than asked (a 4× model for 2×: 2); it
    // is averaged down to the asked size after the last pass.
    let shrink = shrink_of(m.native, passes, p.factor);
    // The retry level: tiles of this size (none: the whole frame).
    let tile = tile_of(job.level(), m); // At most the method's own
    let mut tiles = 1usize;
    let alpha = (c == 4).then(|| resize_alpha(&frame, (w, h), (ow, oh)));
    let (mut cur, mut cw, mut ch, mut cc) = (frame.as_slice(), w, h, c);
    let mut owned: Vec<f16>;
    let mut out: Option<Output> = None;
    for pass in 0..passes {
        job.check()?;
        if passes > 1 {
            job.progress(pass as f64 / passes as f64, "Upscaling");
        }
        // A result to shrink stays a frame until it is shrunk.
        let last = pass + 1 == passes && shrink == 1;
        // The output where it lies: the next pass's frame, or the reply's samples (no copy of
        // the tensor).
        let (layout, format) = (model.layout, p.format);
        let next = (cw * m.native as usize, ch * m.native as usize); // The model's own factor
        let take = |v: View<'_>, tc: usize, padded: (usize, usize)| -> Output {
            match (last, format) {
                (false, _) => Output::Frame(onnx::to_frame(&v.to_planes(), None, layout, tc, padded, next)),
                (true, FrameFormat::U16) => Output::U16(to_u16(v, layout, tc, padded, (ow, oh), alpha.as_deref())),
                (true, FrameFormat::F16) => Output::F16(to_f16(v, layout, tc, padded, (ow, oh), alpha.as_deref())),
            }
        };
        // The whole frame, or tile by tile.
        let run_once = |model: &OnnxModel| -> Result<(Output, usize), JobError> {
            let Some(t) = tile else { return run_pass(engine, model, m, cur, (cw, ch, cc), &take).map(|o| (o, 1)) };
            let rects = tile_rects((cw, ch), t, TILE_MARGIN);
            let n = rects.len().max(1);
            let on_tile = |i: usize| job.progress((pass as f64 + i as f64 / n as f64) / passes as f64, "Upscaling");
            let frame = run_tiled(engine, job, model, m, cur, (cw, ch, cc), &rects, &on_tile)?;
            let o = match (last, format) {
                (false, _) => Output::Frame(frame),
                (true, FrameFormat::U16) => Output::U16(to_u16(View::F16(&frame), Layout::Nhwc, 3, next, (ow, oh), alpha.as_deref())),
                (true, FrameFormat::F16) => Output::F16(to_f16(View::F16(&frame), Layout::Nhwc, 3, next, (ow, oh), alpha.as_deref())),
            };
            Ok((o, rects.len()))
        };
        let (o, n) = match run_once(&model) {
            // The tuned session failed on this model: untuned from now on. only a
            // tuned (NHWC) session falls back.
            Err(JobError::Failed(kind, why)) if kind != ErrorKind::Oom && model.tuning.prefer_nhwc => {
                log::warn!("{id}: the tuned session failed ({why}); loading it untuned");
                untune(engine, &id);
                model = load(engine, &id)?;
                run_once(&model)?
            }
            r => r?,
        };
        tiles = tiles.max(n);
        match o {
            Output::Frame(f) => {
                owned = f;
                cur = owned.as_slice();
                (cw, ch, cc) = (next.0, next.1, 3);
            }
            o => out = Some(o),
        }
    }
    // The result of a model larger than asked, averaged down to the asked size.
    if out.is_none() && shrink > 1 {
        let small = shrink_frame(cur, (cw, ch), shrink);
        out = Some(match p.format {
            FrameFormat::U16 => Output::U16(to_u16(View::F16(&small), Layout::Nhwc, 3, (ow, oh), (ow, oh), alpha.as_deref())),
            FrameFormat::F16 => Output::F16(to_f16(View::F16(&small), Layout::Nhwc, 3, (ow, oh), (ow, oh), alpha.as_deref())),
        });
    }
    let run_ms = ms(tn);
    // 5. The output.
    let tw = Instant::now();
    match out {
        Some(Output::U16(v)) => onnx::write_frame_u16(Path::new(&p.out), &v)?,
        Some(Output::F16(v)) => onnx::write_frame(Path::new(&p.out), &v)?,
        _ => return Err(JobError::internal("no upscaling pass ran")),
    }
    let write_ms = ms(tw);
    Ok(UpscaleReply {
        output: p.out.clone(),
        width: ow as u32,
        height: oh as u32,
        channels: c as u8,
        format: p.format,
        model: id,
        passes: passes as u8,
        tiles: u32::try_from(tiles).unwrap_or(u32::MAX),
        provider: model.provider.into(),
        ms: ms(t0),
        read_ms,
        run_ms,
        write_ms,
        replayed: 0,
    })
}

/// How many times larger than `factor` the `passes` of a `native`× model make a
/// frame (1: exactly the asked size).
pub fn shrink_of(native: u32, passes: usize, factor: u8) -> usize {
    let made = (native as usize).saturating_pow(u32::try_from(passes).unwrap_or(1));
    (made / usize::from(factor).max(1)).max(1)
}

/// A `w × h` 3-channel interleaved frame, each sample clamped to 0..1, averaged over
/// `k × k` blocks (`w / k × h / k`).
pub fn shrink_frame(frame: &[f16], (w, h): (usize, usize), k: usize) -> Vec<f16> {
    let k = k.max(1);
    let (sw, sh) = (w / k, h / k);
    let mut out = vec![f16::ZERO; sw.saturating_mul(sh).saturating_mul(3)];
    let inv = 1.0 / (k * k) as f32;
    out.par_chunks_mut(sw.saturating_mul(3).max(1)).enumerate().for_each(|(y, row)| {
        for (x, px) in row.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            let mut acc = [0f32; 3];
            for dy in 0..k {
                for dx in 0..k {
                    let i = ((y * k + dy) * w + x * k + dx) * 3;
                    for (ch, a) in acc.iter_mut().enumerate() {
                        // Clamped first, as a 4× result's own samples are (a model overshoots at edges).
                        *a += frame.get(i + ch).map_or(0.0, |v| v.to_f32().clamp(0.0, 1.0));
                    }
                }
            }
            for (v, a) in px.iter_mut().zip(acc) {
                *v = f16::from_f32(a * inv);
            }
        }
    });
    out
}

fn lock<T>(m: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Whether `id` loads with the tuned CUDA options (until a run of it failed).
pub(crate) fn tuned(engine: &Engine, id: &str) -> bool {
    !lock(&engine.vision.untuned).contains(id)
}

/// A tuned session of `id` failed to run: unload it; it loads untuned from now on.
pub(crate) fn untune(engine: &Engine, id: &str) {
    lock(&engine.vision.untuned).insert(id.to_string());
    engine.unload(Some(&[id.to_string()]));
}

/// Whether export `id` (`<method>-fp16|fp32`) runs its convolutions in NHWC when
/// tuned. The 512 px tiles on the 5060 Ti (median of five warm runs, NHWC vs NCHW): Compact
/// 15 vs 21 ms, the restoration SPAN / Compact nets 25 vs 45 ms (DeH264 SPAN) and 15 vs 21 ms
/// (DeHalo); RealPLKSR is slower in NHWC (2xPublic float32 1707 vs 1412 ms, 4xBHI 989 vs 942
/// ms, AniSD / VHS2HD ~2 %), so are SCUNet (320 vs 242 ms) and Restormer (951 vs 914 ms); and
/// the NHWC session of AnimeSharpV4 (RCAN) and both SPAN 2× exports fails its first run (a
/// `Clip` / `DepthToSpace` buffer of the input's size reused for the 2× output), which cost each
/// worker one failed frame and a reload ([`upscale`]'s fallback). The methods 2474 didn't
/// measure keep what they had (upscalers NHWC, restoration NCHW).
pub(crate) fn nhwc_for(id: &str) -> bool {
    let method = id.strip_suffix("-fp16").or_else(|| id.strip_suffix("-fp32")).unwrap_or(id);
    match method {
        "public_realplksr" | "bhi_realplksr" | "anisd_realplksr" | "vhs2hd" | "animesharp4" | "liveaction_span" | "anisd_span" => false,
        "realviformer" => false, // NCHW, as the other transformer nets (Restormer)
        "deh264_span" | "dehalo" => true,
        m => METHODS.iter().any(|u| u.name == m),
    }
}

/// The model `id`: NHWC convolutions (30 % faster), unless a run of that session failed.
fn load(engine: &Engine, id: &str) -> Result<std::sync::Arc<OnnxModel>, JobError> {
    onnx::load_with(engine, id, tuning(engine, id))
}

/// The session options `upscale` opens export `id` with ([`load`]).
pub(crate) fn tuning(engine: &Engine, id: &str) -> onnx::Tuning {
    onnx::Tuning { prefer_nhwc: tuned(engine, id) && nhwc_for(id), ..onnx::Tuning::default() } // Per method
}

/// `preload` of upscaler export `id` (`<method>-fp16|fp32`), opened as `upscale`
/// opens it (the tuned NHWC session).
pub(crate) fn preload_id(engine: &Engine, _: &Job, id: &str) -> Option<Result<(), JobError>> {
    UPSCALE_MODELS.iter().any(|m| export_id(m, true) == id || export_id(m, false) == id).then(|| load(engine, id).map(|_| ()))
}

/// What a pass's output becomes.
enum Output {
    /// The next pass's input frame (float16, 3 channels).
    Frame(Vec<f16>),
    /// The reply's samples.
    U16(Vec<u16>),
    F16(Vec<f16>),
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.0
}

/// One pass over the colour of a `w × h × c` frame: `take` gets the output tensor where it
/// lies, its channel count and its padded size (`native·pw × native·ph`). An out-of-memory unloads the
/// model before answering `oom`.
fn run_pass<R>(
    engine: &Engine,
    model: &OnnxModel,
    m: &Method,
    frame: &[f16],
    (w, h, c): (usize, usize, usize),
    take: &dyn Fn(View<'_>, usize, (usize, usize)) -> R,
) -> Result<R, JobError> {
    let (pw, ph) = (onnx::pad_to(w, m.multiple), onnx::pad_to(h, m.multiple));
    // Reflection as the reference pads; nothing to pad: the zero path is the same and fast.
    let pad = if (pw, ph) == (w, h) { Pad::Zero } else { Pad::Reflect };
    if !model.seen((ph, pw)) {
        log::info!("{}: first run at {pw}×{ph} (picks the convolution algorithms)", model.id);
    }
    let input = onnx::to_tensor(frame, (w, h, c), &[0, 1, 2], (pw, ph), pad, model.elem, model.layout);
    let name = model.inputs.first().map(|i| i.name.clone()).ok_or_else(|| JobError::internal(format!("{} has no input", model.id)))?;
    let factor = m.native as usize;
    let r = model.run_view(&[(name.as_str(), &input, model.layout.shape(3, pw, ph))], |shape, data| match model.layout.split(shape) {
        Some((tc, oh, ow)) if tc >= 3 && oh == ph * factor && ow == pw * factor && data.len() >= tc * ow * oh => Ok(take(data, tc, (ow, oh))),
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

/// One pass of a `w × h × c` frame tile by tile (`rects`, [`tile_rects`]): each
/// tile's input runs through [`run_pass`] and its core lands in the output, a `native·w × native·h` frame
/// (float16, 3 channels interleaved, clamped at 0 like [`onnx::to_frame`]). `on_tile(i)` runs
/// before tile `i`; a cancel stops between tiles.
#[allow(clippy::too_many_arguments)]
fn run_tiled(
    engine: &Engine,
    job: &Job,
    model: &OnnxModel,
    m: &Method,
    frame: &[f16],
    (w, h, c): (usize, usize, usize),
    rects: &[Tile],
    on_tile: &dyn Fn(usize),
) -> Result<Vec<f16>, JobError> {
    let f = m.native as usize;
    let ow = w.saturating_mul(f);
    let mut out = vec![f16::ZERO; ow.saturating_mul(h.saturating_mul(f)).saturating_mul(3)];
    let layout = model.layout;
    for (i, t) in rects.iter().enumerate() {
        job.check()?;
        on_tile(i);
        let input = crop_frame(frame, (w, c), t.input);
        let at = (t.core.x.saturating_sub(t.input.x).saturating_mul(f), t.core.y.saturating_sub(t.input.y).saturating_mul(f));
        let size = (t.core.w.saturating_mul(f), t.core.h.saturating_mul(f));
        let core = |v: View<'_>, tc: usize, padded: (usize, usize)| core_of(v, layout, tc, padded, at, size);
        let part = run_pass(engine, model, m, &input, (t.input.w, t.input.h, c), &core)?;
        paste(&mut out, ow, &part, (t.core.x.saturating_mul(f), t.core.y.saturating_mul(f)), size);
    }
    Ok(out)
}

/// The pixels of `r` from a frame `w` wide with `c` channels per pixel.
pub(crate) fn crop_frame(frame: &[f16], (w, c): (usize, usize), r: Rect) -> Vec<f16> {
    let row_len = r.w.saturating_mul(c);
    let mut out = Vec::with_capacity(row_len.saturating_mul(r.h));
    for y in r.y..r.y.saturating_add(r.h) {
        let start = y.saturating_mul(w).saturating_add(r.x).saturating_mul(c);
        match frame.get(start..start.saturating_add(row_len)) {
            Some(row) => out.extend_from_slice(row),
            None => out.resize(out.len().saturating_add(row_len), f16::ZERO),
        }
    }
    out
}

/// The `w × h` pixels at `(x0, y0)` of an image tensor (`layout`, `tc` channels,
/// padded size `padded`) as 3 interleaved float16 channels, clamped at 0.
pub(crate) fn core_of(img: View<'_>, layout: Layout, tc: usize, padded: (usize, usize), (x0, y0): (usize, usize), (w, h): (usize, usize)) -> Vec<f16> {
    let mut out = vec![f16::ZERO; w.saturating_mul(h).saturating_mul(3)];
    out.par_chunks_mut(w.saturating_mul(3).max(1)).enumerate().for_each(|(y, row)| {
        for (x, px) in row.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            for (k, v) in px.iter_mut().enumerate() {
                *v = f16::from_f32(value(img, layout, tc, padded, k, x0 + x, y0 + y).max(0.0));
            }
        }
    });
    out
}

/// `part` (`w × h`, 3 channels) into `out` (`ow` wide, 3 channels) at `(x0, y0)`.
pub(crate) fn paste(out: &mut [f16], ow: usize, part: &[f16], (x0, y0): (usize, usize), (w, h): (usize, usize)) {
    let row_len = w.saturating_mul(3);
    for y in 0..h {
        let from = y.saturating_mul(row_len);
        let at = y0.saturating_add(y).saturating_mul(ow).saturating_add(x0).saturating_mul(3);
        if let (Some(src), Some(dst)) = (part.get(from..from.saturating_add(row_len)), out.get_mut(at..at.saturating_add(row_len))) {
            dst.copy_from_slice(src);
        }
    }
}

/// Channel 4 of a `w × h × 4` frame resized bilinearly to `ow × oh` (pixel centres aligned),
/// clamped to 0..1.
pub fn resize_alpha(frame: &[f16], (w, h): (usize, usize), (ow, oh): (usize, usize)) -> Vec<f32> {
    let at = |x: usize, y: usize| frame.get((y * w + x) * 4 + 3).map_or(0.0, |v| v.to_f32());
    let (sx, sy) = (w as f32 / ow.max(1) as f32, h as f32 / oh.max(1) as f32);
    let mut out = vec![0f32; ow * oh];
    out.par_chunks_mut(ow.max(1)).enumerate().for_each(|(y, row)| {
        let fy = ((y as f32 + 0.5) * sy - 0.5).clamp(0.0, (h.saturating_sub(1)) as f32);
        let (y0, ty) = (fy.floor() as usize, fy.fract());
        let y1 = (y0 + 1).min(h.saturating_sub(1));
        for (x, o) in row.iter_mut().enumerate() {
            let fx = ((x as f32 + 0.5) * sx - 0.5).clamp(0.0, (w.saturating_sub(1)) as f32);
            let (x0, tx) = (fx.floor() as usize, fx.fract());
            let x1 = (x0 + 1).min(w.saturating_sub(1));
            let top = at(x0, y0) * (1.0 - tx) + at(x1, y0) * tx;
            let bottom = at(x0, y1) * (1.0 - tx) + at(x1, y1) * tx;
            *o = (top * (1.0 - ty) + bottom * ty).clamp(0.0, 1.0);
        }
    });
    out
}

/// Value `k` (0..2) of output pixel `(x, y)` of an image tensor (`layout`, `tc` channels,
/// `pw × ph`).
#[inline]
fn value(img: View<'_>, layout: Layout, tc: usize, (pw, ph): (usize, usize), k: usize, x: usize, y: usize) -> f32 {
    img.at(layout.index(tc, pw, ph, k, x, y))
}

/// The top-left `w × h` of an image tensor as pixel-interleaved u16 (0..1 → 0..65535), with the
/// alpha plane `alpha` as a fourth channel when given.
pub fn to_u16(img: View<'_>, layout: Layout, tc: usize, padded: (usize, usize), (w, h): (usize, usize), alpha: Option<&[f32]>) -> Vec<u16> {
    let c = if alpha.is_some() { 4 } else { 3 };
    let q = |v: f32| (v.clamp(0.0, 1.0) * 65535.0 + 0.5) as u16;
    let mut out = vec![0u16; w * h * c];
    let (pw, ph) = padded;
    out.par_chunks_mut((w * c).max(1)).enumerate().for_each(|(y, row)| {
        // The common case: float16 NCHW, three planes' rows zipped.
        if let (View::F16(d), Layout::Nchw, None) = (img, layout, alpha) {
            let plane = |k: usize| d.get((k * ph + y) * pw..(k * ph + y) * pw + w);
            if let (Some(r0), Some(r1), Some(r2)) = (plane(0), plane(1), plane(2)) {
                for (((px, a), b), cc) in row.as_chunks_mut::<3>().0.iter_mut().zip(r0).zip(r1).zip(r2) {
                    px[0] = q(a.to_f32());
                    px[1] = q(b.to_f32());
                    px[2] = q(cc.to_f32());
                }
                return;
            }
        }
        for (x, px) in row.chunks_exact_mut(c).enumerate() {
            for (k, v) in px.iter_mut().take(3).enumerate() {
                *v = q(value(img, layout, tc, padded, k, x, y));
            }
            if let (Some(a), Some(v)) = (alpha, px.get_mut(3)) {
                *v = q(a.get(y * w + x).copied().unwrap_or(0.0));
            }
        }
    });
    out
}

/// [`to_u16`] as float16 (colour clamped to 0..1).
pub fn to_f16(img: View<'_>, layout: Layout, tc: usize, padded: (usize, usize), (w, h): (usize, usize), alpha: Option<&[f32]>) -> Vec<f16> {
    let c = if alpha.is_some() { 4 } else { 3 };
    let mut out = vec![f16::ZERO; w * h * c];
    out.par_chunks_mut((w * c).max(1)).enumerate().for_each(|(y, row)| {
        for (x, px) in row.chunks_exact_mut(c).enumerate() {
            for (k, v) in px.iter_mut().take(3).enumerate() {
                *v = f16::from_f32(value(img, layout, tc, padded, k, x, y).clamp(0.0, 1.0));
            }
            if let (Some(a), Some(v)) = (alpha, px.get_mut(3)) {
                *v = f16::from_f32(a.get(y * w + x).copied().unwrap_or(0.0));
            }
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vision::onnx::{Elem, Planes};

    /// `v` as a tensor of precision `elem`.
    fn planes_of(elem: Elem, v: &[f32]) -> Planes {
        match elem {
            Elem::F16 => Planes::F16(v.iter().map(|x| f16::from_f32(*x)).collect()),
            Elem::F32 => Planes::F32(v.to_vec()),
        }
    }

    #[test]
    fn methods_follow_the_protocol_list_and_have_pad_multiples() {
        let names: Vec<&str> = METHODS.iter().map(|m| m.name).collect();
        assert_eq!(names, UPSCALE_MODELS);
        assert_eq!(method("cugan").map(|m| m.multiple), Some(4));
        assert_eq!(method("compact").map(|m| (m.multiple, m.native)), Some((1, 2)));
        assert!(method("animesr").is_some_and(|m| m.temporal));
        assert!(method("nope").is_none());
        assert_eq!(export_id("compact", true), "compact-fp16");
        assert_eq!(export_id("span", false), "span-fp32");
    }

    /// A model larger than asked is averaged down: a 4× model for 2× halves its
    /// result over 2 × 2 blocks; a 2× model (one pass for 2×, two for 4×) and a 4× model for 4× are
    /// exact.
    #[test]
    fn a_larger_result_is_averaged_down_to_the_asked_size() {
        assert_eq!((shrink_of(4, 1, 2), shrink_of(4, 1, 4), shrink_of(2, 1, 2), shrink_of(2, 2, 4)), (2, 1, 1, 1));
        assert_eq!(method("bhi_realplksr").map(|m| m.native), Some(4));
        // 4×2 → 2×1: the means of the 2 × 2 blocks, per channel (block 0: pixels 0, 1, 4, 5).
        let f: Vec<f16> = (0..4 * 2 * 3).map(|i| f16::from_f32(i as f32 / 32.0)).collect();
        let got: Vec<f32> = shrink_frame(&f, (4, 2), 2).iter().map(|v| v.to_f32() * 32.0).collect();
        assert_eq!(got, [7.5, 8.5, 9.5, 13.5, 14.5, 15.5]);
        assert_eq!(shrink_frame(&f, (4, 2), 1), f, "k = 1 is a copy");
        // Overshoot is clamped before the mean, as in the 4× result: (0 + 0.5 + 0.5 + 0.5) / 4,
        // not (-0.5 + 0.5 + 0.5 + 0.5) / 4.
        let o: Vec<f16> = [-0.5f32, 0.5, 0.5, 0.5].iter().flat_map(|v| [f16::from_f32(*v); 3]).collect();
        let got: Vec<f32> = shrink_frame(&o, (2, 2), 2).iter().map(|v| v.to_f32()).collect();
        assert_eq!(got, [0.375; 3]);
        assert!(shrink_frame(&[], (0, 0), 2).is_empty());
    }

    /// The cores of the tiles cover every pixel once, at every level and for odd
    /// sizes, 1×1 and frames smaller than a tile; inputs stay inside the frame, hold their core,
    /// have the margin on inner edges only and are never longer than the tile.
    #[test]
    fn tile_cores_cover_every_pixel_once() {
        assert_eq!(tile_for(0), None);
        assert_eq!((tile_for(1), tile_for(2), tile_for(3), tile_for(9)), (Some(1024), Some(512), Some(256), Some(256)));
        for (w, h) in [(1, 1), (7, 13), (255, 257), (1025, 3), (1920, 1080), (3840, 2160), (257, 1)] {
            for tile in TILES {
                let rects = tile_rects((w, h), tile, TILE_MARGIN);
                let mut hits = vec![0u8; w * h];
                for t in &rects {
                    let (c, i) = (t.core, t.input);
                    assert!(c.w > 0 && c.h > 0, "{w}×{h} @{tile}: {t:?}");
                    assert!(i.x <= c.x && i.y <= c.y && c.x + c.w <= i.x + i.w && c.y + c.h <= i.y + i.h, "{t:?}");
                    assert!(i.x + i.w <= w && i.y + i.h <= h, "{w}×{h}: {t:?}");
                    assert!(i.w <= tile && i.h <= tile, "{w}×{h} @{tile}: {t:?}");
                    // Inner edges have the margin, outer edges none.
                    assert_eq!(c.x - i.x, if c.x == 0 { 0 } else { TILE_MARGIN.min(c.x) }, "{t:?}");
                    assert_eq!((i.x + i.w) - (c.x + c.w), if c.x + c.w == w { 0 } else { TILE_MARGIN.min(w - c.x - c.w) }, "{t:?}");
                    for y in c.y..c.y + c.h {
                        for x in c.x..c.x + c.w {
                            hits[y * w + x] += 1;
                        }
                    }
                }
                assert!(hits.iter().all(|n| *n == 1), "{w}×{h} @{tile}: a pixel covered {:?} times", hits.iter().find(|n| **n != 1));
                if w <= tile && h <= tile {
                    assert_eq!(rects, [Tile { core: Rect { x: 0, y: 0, w, h }, input: Rect { x: 0, y: 0, w, h } }], "fits in one tile");
                }
            }
        }
        assert_eq!(tile_rects((3840, 2160), 512, TILE_MARGIN).len(), 9 * 5);
        assert!(tile_rects((0, 5), 256, TILE_MARGIN).is_empty());
    }

    /// A tile is copied out of a frame, and a core lands where it belongs.
    #[test]
    fn tiles_crop_and_paste_in_place() {
        let frame: Vec<f16> = (0..4 * 3 * 2).map(|i| f16::from_f32(i as f32)).collect(); // 4×3, 2 channels
        let r = Rect { x: 1, y: 1, w: 2, h: 2 };
        let got: Vec<f32> = crop_frame(&frame, (4, 2), r).iter().map(|v| v.to_f32()).collect();
        assert_eq!(got, [10.0, 11.0, 12.0, 13.0, 18.0, 19.0, 20.0, 21.0]);
        let mut out = vec![f16::ZERO; 3 * 2 * 3];
        let part: Vec<f16> = (1..=6).map(|i| f16::from_f32(i as f32)).collect(); // 2×1
        paste(&mut out, 3, &part, (1, 1), (2, 1));
        let got: Vec<f32> = out.iter().map(|v| v.to_f32()).collect();
        assert_eq!(&got[..12], &[0.0; 12]);
        assert_eq!(&got[12..], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        // A NHWC tensor's core, clamped at 0.
        let t = planes_of(Elem::F32, &[-1.0, 0.5, 0.25, 1.0, 2.0, 3.0]); // 2×1, 3 channels
        let core: Vec<f32> = core_of(t.view(), Layout::Nhwc, 3, (2, 1), (1, 0), (1, 1)).iter().map(|v| v.to_f32()).collect();
        assert_eq!(core, [1.0, 2.0, 3.0]);
        let first: Vec<f32> = core_of(t.view(), Layout::Nhwc, 3, (2, 1), (0, 0), (1, 1)).iter().map(|v| v.to_f32()).collect();
        assert_eq!(first, [0.0, 0.5, 0.25]);
    }

    #[test]
    fn alpha_resizes_bilinearly_with_aligned_centres() {
        // 2×1 alpha 0 | 1 → 4×2: 0, ¼, ¾, 1 per row (edges clamp).
        let f: Vec<f16> = [0.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0].iter().map(|v| f16::from_f32(*v)).collect();
        let a = resize_alpha(&f, (2, 1), (4, 2));
        assert_eq!(a, [0.0, 0.25, 0.75, 1.0, 0.0, 0.25, 0.75, 1.0]);
        // A constant matte stays constant.
        let g: Vec<f16> = (0..3 * 3 * 4).map(|i| f16::from_f32(if i % 4 == 3 { 0.5 } else { 0.0 })).collect();
        assert!(resize_alpha(&g, (3, 3), (6, 6)).iter().all(|v| (*v - 0.5).abs() < 1e-6));
    }

    #[test]
    fn outputs_crop_clamp_and_quantise() {
        // A 3-plane NCHW tensor 3×2 padded from 2×1: value = index·0.1 − 0.2.
        let v: Vec<f32> = (0..3 * 3 * 2).map(|i| i as f32 * 0.1 - 0.2).collect();
        for elem in [Elem::F16, Elem::F32] {
            let t = planes_of(elem, &v);
            let u = to_u16(t.view(), Layout::Nchw, 3, (3, 2), (2, 1), None);
            let want = |i: usize| ((v[i].clamp(0.0, 1.0) * 65535.0) + 0.5) as u16;
            // Pixel (0,0): planes at 0, 6, 12; pixel (1,0): 1, 7, 13.
            let close = |a: u16, b: u16| (a as i32 - b as i32).abs() <= 40;
            for (got, i) in u.iter().zip([0usize, 6, 12, 1, 7, 13]) {
                assert!(close(*got, want(i)), "{elem:?} {got} {}", want(i));
            }
            let f = to_f16(t.view(), Layout::Nchw, 3, (3, 2), (2, 1), Some(&[0.25, 1.0]));
            assert_eq!(f.len(), 8);
            assert_eq!(f[3].to_f32(), 0.25);
            assert_eq!(f[7].to_f32(), 1.0);
            assert!(f.iter().all(|x| (0.0..=1.0).contains(&x.to_f32())));
            // The fast and the general paths agree.
            let general = to_u16(t.view(), Layout::Nchw, 3, (3, 2), (2, 1), Some(&[0.0, 0.0]));
            for (x, px) in general.as_chunks::<4>().0.iter().enumerate() {
                assert_eq!(&px[..3], &u[x * 3..x * 3 + 3]);
            }
        }
    }
}

//! Frame interpolation (`interp`): RIFE through ONNX Runtime.
//!
//! Each RIFE version is an ONNX export with inputs `img0`, `img1` and `timestep` and one output
//! (the in-between frame), dynamic height and width. Hollistic's exports take the frames
//! pixel-interleaved (`1×H×W×3`, NHWC) and the timestep as one value (`1×1×1×1`), and return
//! `1×H×W×3` clamped at 0; exports in the usual NCHW form (`1×3×H×W` frames, a `1×1×H×W`
//! timestep map) run too (the layout and timestep form come from the model's input shapes).
//! The flow pyramid's scale is fixed per export, so a version has one registry entry per scale
//! and precision (`rife4.22-fp16`, `rife4.22-s0.5-fp32`, …; [`variant_id`]).
//!
//! A request:
//! 1. Frames: read from their files (and kept by `aKey`/`bKey`), or taken from the frames kept
//!    ([`Frames`]); a frame with neither → `miss`.
//! 2. Variant ([`choose`]): frames larger than 1920×1080 run at scale 0.5 in float32 (RIFE in
//!    float16 breaks down there); else the requested scale, or with `dynamicScale` the pick of
//!    [`pick_scale`] (SSIM of the pair at ≤ 256 px: big changes get the coarser pyramid), else 1.
//!    When that export isn't installed, the closest one that is (ensemble → without, the other
//!    precision, scale 1).
//! 3. Padding to the model's multiple ([`pad_multiple`]: 64, more for the 4.25 family and
//!    scale 0.5), zeros at the right and bottom as RIFE's reference does.
//! 4. One network pass per timestep (a frame with alpha: a second pass on the alpha plane
//!    fed as grey, its mean kept), cropped, colour clamped at 0 and alpha to 0..1, written.
//!
//! Requests are independent: the network keeps no features from one pair to the next, so a
//! scene cut needs no reset (the host holds the nearest frame across cuts anyway).
//! [`plan`] gives the exact timesteps of a frame-rate change over one source interval in
//! integers (for callers that render a sequence at a new rate).
//!
//! GMFSS Fortuna (`gmfss-union`, two graphs; it ran out of memory on 6 GB cards) is gone,
//! and with it the kept pair flows and `flowFile` synthesis: RIFE runs its own flow.

use std::collections::VecDeque;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Instant;

use effectcraft_ml_protocol::{DEFAULT_INTERP_MODEL, INTERP_MODELS, InterpParams, InterpReply};
use half::f16;
use rayon::prelude::*;

use super::onnx::{self, Elem, OnnxModel, Pad, Planes};
use crate::engine::{Engine, Job, JobError};

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Frames the worker keeps by key (consecutive pairs share a frame; further timesteps of a pair
/// reuse both).
pub const KEPT: usize = 8;

/// And at most this many bytes of them (frames and the tensors made from
/// them), keeping at least the last two (a pair): eight 4K frames with their float32 tensors
/// held about 1.2 GB.
pub const KEPT_BYTES: usize = 512 << 20;

/// The flow-pyramid scales an export can have.
pub const SCALES: [f64; 3] = [0.5, 1.0, 2.0];

/// Frames above this (in both directions) run at scale 0.5 in float32.
pub const UHD: (u32, u32) = (1920, 1080);

/// Side of the copy [`pick_scale`] compares.
const ANALYSIS_SIDE: usize = 256;

/// The pad multiple of `method` at `scale`: its coarsest block downsamples by 4 × (8 or 16) /
/// scale, and never less than 64 (what the reference pads to). (the deleted
/// 4.25-lite pyramid's 128 case is gone.)
pub fn pad_multiple(method: &str, scale: f64) -> usize {
    let at_one: f64 = if method.starts_with("rife4.25") { 64.0 } else { 32.0 };
    let s = if scale > 0.0 { scale } else { 1.0 };
    (at_one / s).max(64.0).round() as usize
}

/// The registry id of `method`'s export at `scale` and precision (`rife4.22-s0.5-fp32`).
pub fn variant_id(method: &str, scale: f64, half: bool, ensemble: bool) -> String {
    let ens = if ensemble { "-ens" } else { "" };
    let sc = if (scale - 1.0).abs() < 1e-9 { String::new() } else { format!("-s{scale}") };
    format!("{method}{ens}{sc}-{}", if half { "fp16" } else { "fp32" })
}

/// `s` snapped to the nearest of [`SCALES`] (in octaves).
pub fn snap_scale(s: f64) -> f64 {
    if !(s.is_finite() && s > 0.0) {
        return 1.0;
    }
    let l = s.log2();
    SCALES.iter().copied().min_by(|a, b| (a.log2() - l).abs().total_cmp(&(b.log2() - l).abs())).unwrap_or(1.0)
}

/// The model [`DEFAULT_INTERP_MODEL`] replaced as the default (RIFE 4.22 before 4.25).
pub const PREVIOUS_DEFAULT_MODEL: &str = "rife4.22";

/// Whether any export of `method` (any scale or precision) is installed.
pub fn has_export(engine: &Engine, method: &str) -> bool {
    SCALES.iter().any(|&sc| {
        [true, false].into_iter().any(|half| {
            let id = variant_id(method, sc, half, false);
            engine.registry.get(&id).is_some_and(|s| engine.dirs.locate(s).is_some())
        })
    })
}

/// The model to run for a request naming `method`. The default model without any
/// installed export (a machine that has only the previous default's) runs the previous default
/// instead, so AI frames keep working; the reply names the export that ran.
pub fn available_method<'a>(engine: &Engine, method: &'a str) -> &'a str {
    if method == DEFAULT_INTERP_MODEL && !has_export(engine, method) && has_export(engine, PREVIOUS_DEFAULT_MODEL) {
        // Said once per process, not on every frame.
        static WARNED: AtomicBool = AtomicBool::new(false);
        if first_time(&WARNED) {
            log::warn!("{method}: no export installed, using {PREVIOUS_DEFAULT_MODEL}");
        }
        return PREVIOUS_DEFAULT_MODEL;
    }
    method
}

/// Whether `flag` was still unset (and sets it): for a message said once per process.
pub fn first_time(flag: &AtomicBool) -> bool {
    !flag.swap(true, Ordering::Relaxed)
}

/// The variant a request runs: scale, precision, ensemble.
#[derive(Clone, Debug, PartialEq)]
pub struct Choice {
    pub id: String,
    pub scale: f64,
    pub half: bool,
    pub ensemble: bool,
}

/// The candidates for `want` (scale, half, ensemble), best first: the request, without ensemble,
/// in the other precision, at scale 1.
pub fn candidates(method: &str, scale: f64, half: bool, ensemble: bool) -> Vec<Choice> {
    let mut out: Vec<Choice> = vec![];
    let mut push = |scale: f64, half: bool, ensemble: bool| {
        let c = Choice { id: variant_id(method, scale, half, ensemble), scale, half, ensemble };
        if !out.contains(&c) {
            out.push(c);
        }
    };
    let ens: &[bool] = if ensemble { &[true, false] } else { &[false] };
    for &e in ens {
        for sc in [scale, 1.0] {
            push(sc, half, e);
            push(sc, !half, e);
        }
    }
    out
}

/// The variant to run: the first candidate whose file is there, else `missing_model` naming
/// the preferred one (or saying the method has no export at all).
pub fn choose(engine: &Engine, method: &str, scale: f64, half: bool, ensemble: bool) -> Result<Choice, JobError> {
    choose_among(engine, method, candidates(method, scale, half, ensemble))
}

/// The session options `interp` opens export `id` with: an interpolation export
/// (`<method>[-ens][-s<scale>]-fp16|fp32`) RIFE's shrinking arena; `None`: not an
/// interpolation export.
pub fn preload_tuning(id: &str) -> Option<onnx::Tuning> {
    for m in INTERP_MODELS {
        let ours = SCALES.iter().any(|&s| [true, false].iter().any(|&half| [false, true].iter().any(|&ens| variant_id(m, s, half, ens) == id)));
        if ours {
            return Some(onnx::FRAME_ARENA);
        }
    }
    None
}

/// `preload` of interpolation export `id`, opened as `interp` opens it.
pub(crate) fn preload_id(engine: &Engine, _: &Job, id: &str) -> Option<Result<(), JobError>> {
    let tuning = preload_tuning(id)?;
    Some(onnx::load_with(engine, id, tuning).map(|_| ()))
}

/// [`choose`] over a list of candidates, best first.
pub fn choose_among(engine: &Engine, method: &str, cands: Vec<Choice>) -> Result<Choice, JobError> {
    let known: Vec<&Choice> = cands.iter().filter(|c| engine.registry.get(&c.id).is_some()).collect();
    if let Some(c) = known.iter().find(|c| engine.registry.get(&c.id).is_some_and(|s| engine.dirs.locate(s).is_some())) {
        return Ok((*c).clone());
    }
    match known.first() {
        Some(c) => {
            engine.require(&c.id)?;
            Ok((*c).clone())
        }
        None => Err(JobError::missing_model(format!("{method}: no ONNX export of this model is installed or registered"))),
    }
}

/// A frame as sent (`w × h × c` float16, straight colour).
pub struct Frame {
    pub key: u64,
    pub w: usize,
    pub h: usize,
    pub c: usize,
    pub data: Vec<f16>,
    /// The frame as model input, made once per form (consecutive pairs use a frame twice).
    tensors: Mutex<Vec<(TensorForm, Arc<Planes>)>>,
}

/// The form of a model input made from a frame: padded size, precision, layout, channels.
type TensorForm = ((usize, usize), Elem, onnx::Layout, [usize; 3]);

impl Frame {
    pub fn new(key: u64, w: usize, h: usize, c: usize, data: Vec<f16>) -> Frame {
        Frame { key, w, h, c, data, tensors: Mutex::new(vec![]) }
    }

    /// Memory the frame holds: its values and the tensors made from it.
    pub fn bytes(&self) -> usize {
        let size = |t: &Planes| match t {
            Planes::F16(v) => v.len() * 2,
            Planes::F32(v) => v.len() * 4,
        };
        let tensors: usize = lock(&self.tensors).iter().map(|(_, t)| size(t)).sum();
        self.data.len() * 2 + tensors
    }

    /// Channels `pick` as a `pw × ph` input tensor (zero padding) of `model`, cached.
    pub(super) fn tensor(&self, model: &OnnxModel, pick: [usize; 3], pad: (usize, usize)) -> Arc<Planes> {
        let form = (pad, model.elem, model.layout, pick);
        let mut cache = lock(&self.tensors);
        if let Some((_, t)) = cache.iter().find(|(f, _)| *f == form) {
            return t.clone();
        }
        let t = Arc::new(onnx::to_tensor(&self.data, (self.w, self.h, self.c), &pick, pad, Pad::Zero, model.elem, model.layout));
        // One form per frame in practice (two with alpha); a different model replaces them.
        if cache.len() >= 4 {
            cache.remove(0);
        }
        cache.push((form, t.clone()));
        t
    }
}

/// The frames kept by key, newest last (a 1080p frame is about 12 MB).
#[derive(Default)]
pub struct Frames(Mutex<VecDeque<Arc<Frame>>>);

impl Frames {
    pub fn get(&self, key: u64, w: usize, h: usize, c: usize) -> Option<Arc<Frame>> {
        lock(&self.0).iter().find(|f| f.key == key && (f.w, f.h, f.c) == (w, h, c)).cloned()
    }

    pub fn put(&self, f: Arc<Frame>) {
        self.put_within(f, KEPT_BYTES);
    }

    /// [`put`](Self::put) with a byte budget.
    pub fn put_within(&self, f: Arc<Frame>, budget: usize) {
        let mut q = lock(&self.0);
        q.retain(|x| x.key != f.key);
        q.push_back(f);
        while q.len() > KEPT || (q.len() > 2 && q.iter().map(|x| x.bytes()).sum::<usize>() > budget) {
            q.pop_front();
        }
    }

    pub fn clear(&self) {
        lock(&self.0).clear();
    }

    pub fn len(&self) -> usize {
        lock(&self.0).len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Luma of a `w × h × c` frame shrunk (box filter) so its long side is at most `side`.
fn small_luma(f: &[f16], w: usize, h: usize, c: usize, side: usize) -> (Vec<f32>, usize, usize) {
    let k = w.max(h).div_ceil(side.max(1)).max(1);
    let (sw, sh) = (w.div_ceil(k), h.div_ceil(k));
    let mut out = vec![0f32; sw * sh];
    out.par_chunks_mut(sw).enumerate().for_each(|(y, row)| {
        for (x, o) in row.iter_mut().enumerate() {
            let (mut sum, mut n) = (0f32, 0f32);
            for yy in y * k..((y + 1) * k).min(h) {
                for xx in x * k..((x + 1) * k).min(w) {
                    let i = (yy * w + xx) * c;
                    let px = |ch: usize| f.get(i + ch).map_or(0.0, |v| v.to_f32());
                    sum += 0.299 * px(0) + 0.587 * px(1) + 0.114 * px(2);
                    n += 1.0;
                }
            }
            *o = if n > 0.0 { sum / n } else { 0.0 };
        }
    });
    (out, sw, sh)
}

/// Mean SSIM of two `w × h` planes (data range 1) with an 11-tap Gaussian window (σ 1.5),
/// over the positions where the window fits (the whole plane when it is smaller).
pub fn ssim(a: &[f32], b: &[f32], w: usize, h: usize) -> f64 {
    const C1: f64 = 0.01 * 0.01;
    const C2: f64 = 0.03 * 0.03;
    let r = 5usize.min((w.min(h).saturating_sub(1)) / 2);
    let g: Vec<f64> = (0..=2 * r).map(|i| (-((i as f64 - r as f64).powi(2)) / (2.0 * 1.5 * 1.5)).exp()).collect();
    let gs: f64 = g.iter().sum();
    let g: Vec<f64> = g.iter().map(|v| v / gs).collect();
    if w == 0 || h == 0 || a.len() < w * h || b.len() < w * h {
        return 1.0;
    }
    let (x0, x1, y0, y1) = (r, w - r, r, h - r);
    let (total, count) = (y0..y1)
        .into_par_iter()
        .map(|y| {
            let mut total = 0f64;
            for x in x0..x1 {
                let (mut ma, mut mb, mut aa, mut bb, mut ab) = (0f64, 0f64, 0f64, 0f64, 0f64);
                for (j, gy) in g.iter().enumerate() {
                    for (i, gx) in g.iter().enumerate() {
                        let k = (y + j - r) * w + (x + i - r);
                        let (p, q) = (a[k] as f64, b[k] as f64);
                        let wt = gx * gy;
                        ma += wt * p;
                        mb += wt * q;
                        aa += wt * p * p;
                        bb += wt * q * q;
                        ab += wt * p * q;
                    }
                }
                let (va, vb, cov) = (aa - ma * ma, bb - mb * mb, ab - ma * mb);
                total += ((2.0 * ma * mb + C1) * (2.0 * cov + C2)) / ((ma * ma + mb * mb + C1) * (va + vb + C2));
            }
            (total, (x1 - x0) as f64)
        })
        .reduce(|| (0.0, 0.0), |p, q| (p.0 + q.0, p.1 + q.1));
    if count > 0.0 { total / count } else { 1.0 }
}

/// The pyramid scale for a pair (dynamic scale): SSIM of their luma at ≤ 256 px → `0.5 + 1.5 ·
/// ssim²`, snapped to 0.5 / 1 / 2. A pair that changed a lot gets the coarse pyramid (it sees
/// larger motion), a near-duplicate the fine one.
pub fn pick_scale(a: &Frame, b: &Frame) -> f64 {
    let (la, sw, sh) = small_luma(&a.data, a.w, a.h, a.c, ANALYSIS_SIDE);
    let (lb, _, _) = small_luma(&b.data, b.w, b.h, b.c, ANALYSIS_SIDE);
    let s = ssim(&la, &lb, sw, sh).clamp(0.0, 1.0);
    snap_scale(0.5 + 1.5 * s * s)
}

/// The pyramid scale and precision a request asks for (before [`choose`] finds what is
/// installed): frames larger than [`UHD`] in both directions run at scale 0.5 in float32
/// whatever was asked; else the requested scale (snapped), the dynamic pick, or 1.
pub fn requested(p: &InterpParams, dynamic: impl FnOnce() -> f64) -> (f64, bool) {
    if p.width > UHD.0 && p.height > UHD.1 {
        (0.5, false)
    } else if let Some(s) = p.scale {
        (snap_scale(s), p.half)
    } else if p.dynamic_scale {
        (dynamic(), p.half)
    } else {
        (1.0, p.half)
    }
}

/// One timestep of a frame-rate change: output frame `index` lies `num / den` of the way from
/// source frame `prev` to `cur`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Step {
    pub index: i64,
    pub num: i64,
    pub den: i64,
}

impl Step {
    pub fn t(&self) -> f64 {
        if self.den == 0 { 0.0 } else { self.num as f64 / self.den as f64 }
    }
}

/// The output frames of a rate change by `rate_num / rate_den` (output frames per source
/// frame) that fall in the source interval `(prev, cur]`, with their exact positions in it.
/// Output frame `o` sits at source position `o · rate_den / rate_num`; in integers, the
/// fraction of the interval is `(o · rate_den − prev · rate_num) / (rate_num · (cur − prev))`.
/// The last step is `1` (the frame `cur` itself) when an output frame lands on it. An interval
/// widened by removed duplicates (`cur − prev > 1`) gets proportionally more steps.
pub fn plan(prev: i64, cur: i64, rate_num: i64, rate_den: i64) -> Vec<Step> {
    if cur <= prev || rate_num <= 0 || rate_den <= 0 {
        return vec![];
    }
    let (a, b) = (prev as i128 * rate_num as i128, cur as i128 * rate_num as i128);
    let d = rate_den as i128;
    // Outputs o with a < o·d ≤ b.
    let first = a.div_euclid(d) + 1;
    let last = b.div_euclid(d);
    let den = rate_num as i128 * (cur - prev) as i128;
    (first..=last).filter_map(|o| Some(Step { index: i64::try_from(o).ok()?, num: i64::try_from(o * d - a).ok()?, den: i64::try_from(den).ok()? })).collect()
}

/// A request's frame: from its file (kept under `key`), else from the frames kept (`None`: no
/// longer kept).
pub(super) fn frame(engine: &Engine, file: Option<&str>, key: Option<u64>, (w, h, c): (usize, usize, usize)) -> Result<Option<(Arc<Frame>, bool)>, JobError> {
    match (file, key) {
        (Some(path), _) => {
            let f = Arc::new(Frame::new(key.unwrap_or(0), w, h, c, onnx::read_frame(Path::new(path), w, h, c)?));
            if key.is_some() {
                engine.vision.frames.put(f.clone());
            }
            Ok(Some((f, false)))
        }
        (None, Some(k)) => Ok(engine.vision.frames.get(k, w, h, c).map(|f| (f, true))),
        (None, None) => Err(JobError::bad_request("each frame needs a file (a, b) or a key the worker keeps (aKey, bKey)")),
    }
}

/// `interp`: see the module docs.
pub fn interp(engine: &Engine, job: &Job, p: &InterpParams) -> Result<InterpReply, JobError> {
    let t0 = Instant::now();
    let method = p.model.as_deref().map(str::trim).filter(|m| !m.is_empty()).unwrap_or(DEFAULT_INTERP_MODEL);
    if !INTERP_MODELS.contains(&method) {
        return Err(JobError::bad_request(format!("unknown interpolation model \"{method}\" (known: {})", INTERP_MODELS.join(", "))));
    }
    let (w, h, c) = (p.width as usize, p.height as usize, p.channels as usize);
    if p.width == 0 || p.height == 0 || p.width > onnx::MAX_SIDE || p.height > onnx::MAX_SIDE {
        return Err(JobError::bad_request(format!("frame size {}×{} out of range", p.width, p.height)));
    }
    if !(c == 3 || c == 4) {
        return Err(JobError::bad_request(format!("channels must be 3 or 4, not {c}")));
    }
    if p.t.is_empty() || p.t.len() != p.out.len() {
        return Err(JobError::bad_request(format!("{} timesteps but {} outputs", p.t.len(), p.out.len())));
    }
    if let Some(t) = p.t.iter().find(|t| !(t.is_finite() && (0.0..=1.0).contains(*t))) {
        return Err(JobError::bad_request(format!("timestep {t} is not in 0..1")));
    }
    // The default model not being installed at all falls back to the previous default.
    let method = available_method(engine, method);
    // 1. The frames.
    let fa = frame(engine, p.a.as_deref(), p.a_key, (w, h, c))?;
    let fb = frame(engine, p.b.as_deref(), p.b_key, (w, h, c))?;
    let (Some((a, ra)), Some((b, rb))) = (fa, fb) else {
        return Ok(InterpReply { miss: true, model: method.into(), ..InterpReply::default() });
    };
    job.check()?;
    // 2. The variant.
    let (scale, half) = requested(p, || pick_scale(&a, &b));
    let choice = choose(engine, method, scale, half, p.ensemble)?;
    // Its arena shrinks after each run (RIFE 4.25 at 1080p kept ~15.8 GB).
    let model = onnx::load_with(engine, &choice.id, onnx::FRAME_ARENA)?;
    let names = input_names(&model)?;
    job.check()?;
    // 3. Padding, 4. the passes.
    let mul = pad_multiple(method, choice.scale);
    let (pw, ph) = (onnx::pad_to(w, mul), onnx::pad_to(h, mul));
    if !model.seen((ph, pw)) {
        log::info!("{}: first run at {pw}×{ph} (picks the convolution algorithms)", choice.id);
    }
    let colour = (a.tensor(&model, [0, 1, 2], (pw, ph)), b.tensor(&model, [0, 1, 2], (pw, ph)));
    let alpha = (c == 4).then(|| (a.tensor(&model, [3, 3, 3], (pw, ph)), b.tensor(&model, [3, 3, 3], (pw, ph))));
    let mut outputs = Vec::with_capacity(p.t.len());
    for (i, (&t, out)) in p.t.iter().zip(&p.out).enumerate() {
        job.check()?;
        if p.t.len() > 1 {
            job.progress(i as f64 / p.t.len() as f64, "Interpolating");
        }
        let (img, tc) = run_pass(engine, &model, names, &colour, t, (pw, ph))?;
        // Colour clamped at 0 (as the reference does); alpha: the mean of the grey pass's three
        // channels, clamped to 0..1.
        let frame = match &alpha {
            Some(al) => {
                let (am, ac) = run_pass(engine, &model, names, al, t, (pw, ph))?;
                if ac != tc {
                    return Err(JobError::internal(format!("{}: the alpha pass returned {ac} channels", model.id)));
                }
                onnx::to_frame(&img, Some(&am), model.layout, tc, (pw, ph), (w, h))
            }
            None => onnx::into_frame(img, model.layout, tc, (pw, ph), (w, h)),
        };
        onnx::write_frame(Path::new(out), &frame)?;
        outputs.push(out.clone());
    }
    Ok(InterpReply {
        outputs,
        miss: false,
        model: choice.id,
        scale: choice.scale,
        half: model.elem == Elem::F16,
        ensemble: choice.ensemble,
        provider: model.provider.into(),
        ms: t0.elapsed().as_secs_f64() * 1000.0,
        reused: u8::from(ra) + u8::from(rb),
        flow_used: false,
    })
}

/// One network pass at timestep `t`: the output tensor and its channel count. An
/// out-of-memory unloads the model (its memory arena never shrinks) before answering `oom`.
fn run_pass(
    engine: &Engine,
    model: &OnnxModel,
    [n0, n1, nt]: [&str; 3],
    (a, b): &(Arc<Planes>, Arc<Planes>),
    t: f64,
    (pw, ph): (usize, usize),
) -> Result<(Planes, usize), JobError> {
    // The timestep: one value (`1×1×1×1`) or a map the size of the frames.
    let scalar = model.input(nt).is_some_and(|i| i.dims.len() == 4 && i.dims.iter().all(|d| *d == 1));
    let (ts, ts_shape) =
        if scalar { (Planes::filled(model.elem, 1, t as f32), vec![1, 1, 1, 1]) } else { (Planes::filled(model.elem, pw * ph, t as f32), vec![1, 1, ph, pw]) };
    let img_shape = model.layout.shape(3, pw, ph);
    match model.run(&[(n0, a.as_ref(), img_shape.clone()), (n1, b.as_ref(), img_shape), (nt, &ts, ts_shape)]) {
        Ok((shape, data)) => match model.layout.split(&shape) {
            Some((tc, oh, ow)) if tc >= 3 && oh == ph && ow == pw && data.len() >= tc * pw * ph => Ok((data, tc)),
            _ => Err(JobError::internal(format!("{}: unexpected output shape {shape:?}", model.id))),
        },
        Err(JobError::Failed(effectcraft_ml_protocol::ErrorKind::Oom, m)) => {
            engine.unload(Some(std::slice::from_ref(&model.id)));
            Err(JobError::Failed(effectcraft_ml_protocol::ErrorKind::Oom, m))
        }
        Err(e) => Err(e),
    }
}

/// The model's inputs for the two frames and the timestep: by name (`img0`, `img1`,
/// `timestep`), else the first three in order.
fn input_names(model: &OnnxModel) -> Result<[&str; 3], JobError> {
    let by_name = ["img0", "img1", "timestep"].map(|n| model.input(n).map(|i| i.name.as_str()));
    if let [Some(a), Some(b), Some(t)] = by_name {
        return Ok([a, b, t]);
    }
    match model.inputs.as_slice() {
        [a, b, t, ..] => Ok([a.name.as_str(), b.name.as_str(), t.name.as_str()]),
        _ => Err(JobError::internal(format!("{}: expected inputs img0, img1, timestep; the model has {:?}", model.id, model.inputs))),
    }
}

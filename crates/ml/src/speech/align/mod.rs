//! Forced alignment with the MMS aligner (Pratap et al., 2023: a multilingual wav2vec2 CTC
//! model over romanised letters) and the worker's `align` command: where each word of a known
//! transcript starts and ends. Auto Captions refines Whisper's word times with it.
//!
//! Pipeline per segment (as torchaudio's `MMS_FA` bundle and its aligner do): the segment's
//! 16 kHz samples, normalised to zero mean and unit variance → [`model::Wav2Vec2`]
//! (log-probabilities over [`LABELS`], one frame per 20 ms) → the words romanised
//! ([`roman::normalise`]) and spelled in labels → [`ctc::forced_align`] (Viterbi) →
//! [`ctc::merge_tokens`] → per word: the first letter's start, the last letter's end and the
//! mean letter probability. Frame `f` is at `f · samples / frames / 16000` s into the segment.
//!
//! The `align` command merges segments less than [`REGION_GAP`] apart into
//! regions and runs the network once per region (long regions in overlapping windows, windows
//! batched on CUDA: [`Aligner::emissions`]); Viterbi still runs per segment, on its frames.
//!
//! Weights: torchaudio's `MMS_FA` checkpoint `model.pt` (registry id [`MODEL_ID`]; the models
//! folder's `mms/model.pt`, else PyTorch's hub cache), read with `candle_core::pickle`, f32.

pub mod ctc;
pub mod model;
pub mod numbers;
pub mod roman;

use std::path::Path;

use candle_core::{DType, Device};
use effectcraft_ml_protocol::{AlignParams, AlignReply, AlignedWord};

use crate::audio;
use crate::engine::{Engine, Job, JobError};
use crate::speech::timing::{self, Timings};

/// The registry id of the aligner.
pub const MODEL_ID: &str = "mms-fa";

/// The output labels (index = emission column; `-` is the CTC blank), the bundle's dictionary
/// without its star token.
pub const LABELS: [char; 28] =
    ['-', 'a', 'i', 'e', 'n', 'o', 'u', 't', 's', 'r', 'm', 'k', 'l', 'd', 'g', 'h', 'y', 'b', 'p', 'w', 'c', 'v', 'j', 'z', 'f', '\'', 'q', 'x'];

/// The CTC blank's label.
pub const BLANK: usize = 0;

/// Rows of the checkpoint's head that are not labels (fairseq dictionary specials).
pub const REMOVE_AUX: [usize; 3] = [1, 2, 3];

/// Shortest stretch worth aligning (as before: 0.1 s).
pub const MIN_SECONDS: f64 = 0.1;

/// Longest stretch run through the network at once. Longer audio is cut into windows of
/// [`WINDOW_CORE`] frames that see [`WINDOW_CONTEXT`] frames either side (attention is global,
/// so a 10-minute clip would need tens of GB in one pass).
pub const MAX_PASS_FRAMES: usize = 2_250;
pub const WINDOW_CORE: usize = 1_500;
pub const WINDOW_CONTEXT: usize = 250;

/// The label of `c` (a letter of [`LABELS`], not the blank).
pub fn label(c: char) -> Option<usize> {
    LABELS.iter().position(|&l| l == c).filter(|&i| i != BLANK)
}

/// The loaded aligner.
pub struct Aligner {
    pub net: model::Wav2Vec2,
}

/// Normalised 16 kHz samples: zero mean, unit variance (`layer_norm` over the whole waveform,
/// ε = 1e-5).
pub fn normalise_waveform(x: &[f32]) -> Vec<f32> {
    if x.is_empty() {
        return Vec::new();
    }
    let n = x.len() as f64;
    let mean = x.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let var = x.iter().map(|&v| (f64::from(v) - mean).powi(2)).sum::<f64>() / n;
    let scale = 1.0 / (var + 1e-5).sqrt();
    x.iter().map(|&v| ((f64::from(v) - mean) * scale) as f32).collect()
}

/// One aligned word: frames `[start, end)` and its mean letter probability.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WordSpan {
    pub start: usize,
    pub end: usize,
    pub conf: f32,
}

/// Place `words` (each already in labels; empty ones get `None`) on `emission` (`frames ×
/// labels` log-probabilities). All `None` when they don't fit.
pub fn align_words(emission: &[f32], labels: usize, words: &[Vec<usize>]) -> Vec<Option<WordSpan>> {
    let flat: Vec<usize> = words.iter().flatten().copied().collect();
    let mut out = vec![None; words.len()];
    let Some((path, scores)) = ctc::forced_align(emission, labels, &flat, BLANK) else { return out };
    let probs: Vec<f32> = scores.iter().map(|s| s.exp()).collect();
    let spans = ctc::merge_tokens(&path, &probs, BLANK);
    if spans.len() != flat.len() {
        return out;
    }
    let mut k = 0;
    for (o, w) in out.iter_mut().zip(words) {
        if w.is_empty() {
            continue;
        }
        let Some(sp) = spans.get(k..k + w.len()) else { break };
        k += w.len();
        if let (Some(first), Some(last)) = (sp.first(), sp.last()) {
            *o = Some(WordSpan { start: first.start, end: last.end, conf: sp.iter().map(|s| s.score).sum::<f32>() / sp.len() as f32 });
        }
    }
    out
}

/// An aligned word shorter than this (seconds)…
pub const SQUEEZED_SECONDS: f64 = 0.06;
/// …next to a pause at least this long (seconds) was squeezed out of its place (the aligner
/// had too few letters for it): it keeps the transcriber's time instead.
pub const SQUEEZE_GAP_SECONDS: f64 = 0.25;

/// Place the displayed `tokens` of one stretch on `emission` (`frames × labels`,
/// frames `frame_s` seconds apart): each token as the aligner reads it ([`roman::aligner_text`],
/// numbers spelled out for `language`), its span mapped back to the token. A token with nothing
/// to align, or one squeezed under [`SQUEEZED_SECONDS`] next to a pause of
/// [`SQUEEZE_GAP_SECONDS`], gets `None` (the caller keeps the transcriber's own time); the
/// other tokens keep theirs.
pub fn align_tokens(emission: &[f32], labels: usize, tokens: &[String], language: Option<&str>, frame_s: f64) -> Vec<Option<WordSpan>> {
    let words: Vec<Vec<usize>> = tokens.iter().map(|w| roman::aligner_text(w, language).chars().filter_map(label).collect()).collect();
    let mut spans = align_words(emission, labels, &words);
    let placed: Vec<Option<WordSpan>> = spans.clone();
    for (i, s) in spans.iter_mut().enumerate() {
        let Some(w) = *s else { continue };
        if (w.end.saturating_sub(w.start)) as f64 * frame_s >= SQUEEZED_SECONDS {
            continue;
        }
        // A side without an aligned neighbour is the stretch's padding, not a pause.
        let before = placed.get(..i).and_then(|p| p.iter().rev().flatten().next()).map_or(w.start, |p| p.end);
        let after = placed.get(i + 1..).and_then(|p| p.iter().flatten().next()).map_or(w.end, |p| p.start);
        let gap = w.start.saturating_sub(before).max(after.saturating_sub(w.end)) as f64 * frame_s;
        if gap >= SQUEEZE_GAP_SECONDS {
            *s = None;
        }
    }
    spans
}

impl Aligner {
    /// Read `model.pt` onto `device` (in [`CUDA_DTYPE`] on CUDA, f32 on the CPU).
    pub fn load(path: &Path, device: &Device) -> Result<Aligner, JobError> {
        Aligner::load_as(path, device, if device.is_cuda() { CUDA_DTYPE } else { DType::F32 })
    }

    /// [`Self::load`] running the network in `dtype`.
    pub fn load_as(path: &Path, device: &Device, dtype: DType) -> Result<Aligner, JobError> {
        let w = model::Weights::read(path, device).map_err(|e| JobError::from_message(format!("loading {}: {e}", path.display())))?.with_dtype(dtype);
        Aligner::from_weights(&w)
    }

    pub fn from_weights(w: &model::Weights) -> Result<Aligner, JobError> {
        let net = model::Wav2Vec2::load(w, &REMOVE_AUX).map_err(|e| JobError::internal(e.to_string()))?;
        if net.labels != LABELS.len() {
            return Err(JobError::internal(format!("the MMS checkpoint has {} labels, expected {}", net.labels, LABELS.len())));
        }
        Ok(Aligner { net })
    }

    /// Log-probabilities (`frames × labels`, row-major) of raw 16 kHz samples, and the frame
    /// count. Long audio runs in overlapping windows on the same frame grid.
    pub fn emission(&self, x: &[f32], job: Option<&Job>) -> Result<(Vec<f32>, usize), JobError> {
        self.emission_with(x, job, (MAX_PASS_FRAMES, WINDOW_CORE, WINDOW_CONTEXT))
    }

    /// [`emission`](Self::emission) with the window sizes given (`(max one pass, core,
    /// context)` in frames; tests force windows on short clips).
    pub fn emission_with(&self, x: &[f32], job: Option<&Job>, windows: (usize, usize, usize)) -> Result<(Vec<f32>, usize), JobError> {
        let (max_pass, core, context) = windows;
        let x = normalise_waveform(x);
        let frames = model::frames(x.len());
        if frames == 0 {
            return Ok((Vec::new(), 0));
        }
        if frames <= max_pass || core == 0 {
            let e = self.net.forward(&x)?;
            return Ok((e.flatten_all()?.to_vec1::<f32>()?, frames));
        }
        let labels = LABELS.len();
        let mut out = Vec::with_capacity(frames * labels);
        let mut a = 0;
        while a < frames {
            // A safe point between windows (no model lock is held).
            if let Some(j) = job {
                j.checkpoint()?;
            }
            let b = (a + core).min(frames);
            let (w0, w1) = (a.saturating_sub(context), (b + context).min(frames));
            // Frames w0..w1 need samples [HOP·w0, HOP·(w1 − 1) + FIELD).
            let s0 = w0 * model::HOP;
            let s1 = ((w1 - 1) * model::HOP + model::FIELD).min(x.len());
            let piece = x.get(s0..s1).ok_or_else(|| JobError::internal("alignment window outside the audio"))?;
            let e = self.net.forward(piece)?;
            let rows = e.narrow(0, a - w0, b - a)?.flatten_all()?.to_vec1::<f32>()?;
            out.extend(rows);
            a = b;
        }
        Ok((out, frames))
    }
}

/// What the aligner runs in on CUDA: f32 until the f16 / bf16 trial
/// (`tests::half_precision_matches_f32`, live) shows one within 20 ms of f32 on the fixture;
/// adopt it here. The CPU always runs f32.
pub const CUDA_DTYPE: DType = DType::F32;

/// Segments at most this far apart (seconds) share one network run.
pub const REGION_GAP: f64 = 1.0;
/// At most this many windows go through the network at once (CUDA)…
pub const MAX_BATCH: usize = 8;
/// …and at most this much attention per pass (windows × frames²): four full windows of
/// [`WINDOW_CORE`] + 2 [`WINDOW_CONTEXT`] frames, about 1 GB of f32 attention scores per layer.
pub const BATCH_ATTENTION: usize = 4 * (WINDOW_CORE + 2 * WINDOW_CONTEXT) * (WINDOW_CORE + 2 * WINDOW_CONTEXT);

/// A stretch of the audio the network runs over once: samples
/// `[start, end)` and the segments (indices) in it.
#[derive(Clone, Debug, PartialEq)]
pub struct Region {
    pub start: usize,
    pub end: usize,
    pub segments: Vec<usize>,
}

/// Consecutive segments (sample ranges; `None`: nothing to align there)
/// that overlap or are at most `gap` samples apart, merged into regions, in order.
pub fn regions(segments: &[Option<(usize, usize)>], gap: usize) -> Vec<Region> {
    let mut out: Vec<Region> = Vec::new();
    for (k, s) in segments.iter().enumerate() {
        let Some((a, b)) = *s else { continue };
        match out.last_mut() {
            Some(r) if a <= r.end.saturating_add(gap) && b.saturating_add(gap) >= r.start => {
                r.start = r.start.min(a);
                r.end = r.end.max(b);
                r.segments.push(k);
            }
            _ => out.push(Region { start: a, end: b, segments: vec![k] }),
        }
    }
    out
}

/// One network pass over region `region`: samples `[s0, s1)` of its normalised audio, whose
/// output rows `skip .. skip + (b − a)` are the region's frames `a..b`.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Window {
    region: usize,
    s0: usize,
    s1: usize,
    skip: usize,
    a: usize,
    b: usize,
}

/// The passes over `samples` samples as [`Aligner::emission_with`] makes them (`windows`:
/// max one pass, core, context in frames).
fn windows_of(region: usize, samples: usize, windows: (usize, usize, usize)) -> Vec<Window> {
    let (max_pass, core, context) = windows;
    let frames = model::frames(samples);
    if frames == 0 {
        return Vec::new();
    }
    if frames <= max_pass || core == 0 {
        return vec![Window { region, s0: 0, s1: samples, skip: 0, a: 0, b: frames }];
    }
    let mut out = Vec::new();
    let mut a = 0;
    while a < frames {
        let b = (a + core).min(frames);
        let (w0, w1) = (a.saturating_sub(context), (b + context).min(frames));
        // Frames w0..w1 need samples [HOP·w0, HOP·(w1 − 1) + FIELD).
        let (s0, s1) = (w0 * model::HOP, ((w1 - 1) * model::HOP + model::FIELD).min(samples));
        out.push(Window { region, s0, s1, skip: a - w0, a, b });
        a = b;
    }
    out
}

/// Consecutive windows grouped into passes: at most `batch` each, within [`BATCH_ATTENTION`],
/// and of similar length (the shortest at least ¾ of the longest, so little of a pass is
/// padding). A window alone is always a pass.
fn batches(windows: &[Window], batch: usize) -> Vec<std::ops::Range<usize>> {
    let mut out = Vec::new();
    let (mut start, mut lo, mut hi) = (0, 0, 0);
    for (i, w) in windows.iter().enumerate() {
        let n = model::frames(w.s1 - w.s0).max(1);
        if i > start {
            let (l, h, count) = (lo.min(n), hi.max(n), i - start + 1);
            if count <= batch && l * 4 >= h * 3 && count * h * h <= BATCH_ATTENTION {
                (lo, hi) = (l, h);
                continue;
            }
            out.push(start..i);
            start = i;
        }
        (lo, hi) = (n, n);
    }
    if start < windows.len() {
        out.push(start..windows.len());
    }
    out
}

impl Aligner {
    /// The log-probabilities of every region (`frames × labels`,
    /// row-major, and the frame count), each region's samples normalised on their own and cut
    /// into [`Self::emission_with`]'s windows; consecutive windows (of one region or the next)
    /// go through the network together, up to `batch` at a time ([`batches`]). The job's
    /// checkpoint runs before every pass (no model lock is held there: only the weights and the
    /// samples are alive); `done(fraction of the passes)` after each.
    pub fn emissions(
        &self,
        x: &[f32],
        regions: &[(usize, usize)],
        job: Option<&Job>,
        windows: (usize, usize, usize),
        batch: usize,
        done: &mut dyn FnMut(f64),
    ) -> Result<Vec<(Vec<f32>, usize)>, JobError> {
        let labels = LABELS.len();
        let norm: Vec<Vec<f32>> = regions.iter().map(|&(a, b)| normalise_waveform(x.get(a..b.max(a)).unwrap_or(&[]))).collect();
        let mut out: Vec<(Vec<f32>, usize)> = norm
            .iter()
            .map(|r| {
                let f = model::frames(r.len());
                (vec![0f32; f * labels], f)
            })
            .collect();
        let plan: Vec<Window> = norm.iter().enumerate().flat_map(|(i, r)| windows_of(i, r.len(), windows)).collect();
        let passes = batches(&plan, batch.max(1));
        for (n, range) in passes.iter().enumerate() {
            if let Some(j) = job {
                j.checkpoint()?;
            }
            let ws = plan.get(range.clone()).unwrap_or_default();
            let pieces = ws
                .iter()
                .map(|w| norm.get(w.region).and_then(|r| r.get(w.s0..w.s1)).ok_or_else(|| JobError::internal("alignment window outside the audio")))
                .collect::<Result<Vec<&[f32]>, JobError>>()?;
            let rows: Vec<Vec<f32>> = match (pieces.as_slice(), ws) {
                // One window: the single-utterance path, as before.
                ([one], [w]) => vec![self.net.forward(one)?.narrow(0, w.skip, w.b - w.a)?.flatten_all()?.to_vec1::<f32>()?],
                _ => {
                    let e = self.net.forward_batch(&pieces)?;
                    ws.iter()
                        .enumerate()
                        .map(|(i, w)| e.get(i)?.narrow(0, w.skip, w.b - w.a)?.flatten_all()?.to_vec1::<f32>())
                        .collect::<candle_core::Result<_>>()?
                }
            };
            for (w, r) in ws.iter().zip(rows) {
                let dst = out.get_mut(w.region).and_then(|(buf, _)| buf.get_mut(w.a * labels..w.b * labels));
                match dst {
                    Some(d) if d.len() == r.len() => d.copy_from_slice(&r),
                    _ => return Err(JobError::internal("alignment window of the wrong size")),
                }
            }
            done((n + 1) as f64 / passes.len() as f64);
        }
        Ok(out)
    }
}

/// The `align` command.
pub fn align(engine: &Engine, job: &Job, p: &AlignParams) -> Result<AlignReply, JobError> {
    // Stage timings, only when the request asks.
    let timings = p.timings.then(Timings::new);
    let mut reply = align_timed(engine, job, p, timings.as_ref())?;
    reply.timings = timings.as_ref().map(Timings::to_map);
    Ok(reply)
}

/// Load (or reuse) the aligner (split out of [`align_timed`] for `preload`).
fn aligner(engine: &Engine, job: &Job) -> Result<std::sync::Arc<Aligner>, JobError> {
    let (spec, path) = engine.require(MODEL_ID)?;
    let size = spec.size;
    let device = engine.device.candle.clone();
    job.progress(-1.0, "Loading the aligner");
    let model = engine.model(MODEL_ID, || Ok((Aligner::load(&path, &device)?, size)))?;
    job.check()?;
    Ok(model)
}

/// `preload` of the aligner ([`MODEL_ID`]), loaded as `align` loads it.
pub(crate) fn preload_id(engine: &Engine, job: &Job, id: &str) -> Option<Result<(), JobError>> {
    (id == MODEL_ID).then(|| aligner(engine, job).map(|_| ()))
}

/// [`align`] with the stages timed into `timings`.
/// The segments are merged into regions ([`regions`]: a gap of at most
/// [`REGION_GAP`]); the network runs once per region ([`Aligner::emissions`], windows batched on
/// CUDA), and Viterbi runs per segment on its frames of the region's emission. The reply is as
/// before: one entry per word, `None` where a word wasn't placed (a segment shorter than
/// [`MIN_SECONDS`] or without letters gets `None`s).
fn align_timed(engine: &Engine, job: &Job, p: &AlignParams, timings: Option<&Timings>) -> Result<AlignReply, JobError> {
    let total: usize = p.segments.iter().map(|s| s.words.len()).sum();
    if total == 0 {
        return Ok(AlignReply { words: Vec::new(), model: MODEL_ID.into(), ..AlignReply::default() });
    }
    // The samples `recognise` read for this piece, when it just did.
    let audio = crate::audio_cache::read(&p.audio)?;
    let offset = p.audio.span().0.unwrap_or(0.0).max(0.0);
    let model = aligner(engine, job)?;
    let rate = f64::from(audio::RATE);
    let len = audio.len();
    let index = |t: Option<f64>, default: usize| t.map(|t| (((t - offset) * rate).round().max(0.0) as usize).min(len)).unwrap_or(default);
    // Numbers spelled out for the aligner (`align_tokens`).
    let language = p.language.as_deref();
    let spans: Vec<Option<(usize, usize)>> = p
        .segments
        .iter()
        .map(|seg| {
            let (a, b) = (index(seg.start, 0), index(seg.end, len));
            let b = b.max(a);
            let letters = seg.words.iter().any(|w| roman::aligner_text(w, language).chars().any(|c| label(c).is_some()));
            (letters && (b - a) as f64 >= MIN_SECONDS * rate).then_some((a, b))
        })
        .collect();
    let regions = regions(&spans, (REGION_GAP * rate) as usize);
    let ranges: Vec<(usize, usize)> = regions.iter().map(|r| (r.start, r.end)).collect();
    // The profile's batch on CUDA (MAX_BATCH at 16 GB, fewer on small cards).
    let batch = if model.net.device().is_cuda() { engine.profile().align_batch.clamp(1, MAX_BATCH) } else { 1 };
    job.progress(0.0, "Aligning");
    let emissions = {
        let _t = timing::stage(timings, timing::EMISSION);
        // The host read that ends each pass waits for the GPU, so the stage is charged what the
        // network cost.
        model.emissions(&audio, &ranges, Some(job), (MAX_PASS_FRAMES, WINDOW_CORE, WINDOW_CONTEXT), batch, &mut |f| job.progress(0.95 * f, "Aligning"))?
    };
    // Where each segment's words start in the reply.
    let first: Vec<usize> = p
        .segments
        .iter()
        .scan(0, |at, s| {
            let here = *at;
            *at += s.words.len();
            Some(here)
        })
        .collect();
    let mut out: Vec<Option<AlignedWord>> = vec![None; total];
    let _t = timing::stage(timings, timing::VITERBI);
    for (region, (emission, frames)) in regions.iter().zip(&emissions) {
        if *frames == 0 {
            continue;
        }
        // Samples per frame of this region (a little over [`model::HOP`]: the receptive field).
        let per = (region.end - region.start) as f64 / *frames as f64;
        let ratio = per / rate;
        for &k in &region.segments {
            let (Some(seg), Some(Some((a, b))), Some(&w0)) = (p.segments.get(k), spans.get(k).copied(), first.get(k)) else { continue };
            let f0 = (((a - region.start) as f64 / per).floor() as usize).min(*frames);
            let f1 = (((b - region.start) as f64 / per).ceil() as usize).min(*frames);
            let Some(slice) = emission.get(f0 * LABELS.len()..f1 * LABELS.len()).filter(|s| !s.is_empty()) else { continue };
            let placed = align_tokens(slice, LABELS.len(), &seg.words, language, ratio);
            let t0 = offset + region.start as f64 / rate + f0 as f64 * ratio;
            for (i, s) in placed.into_iter().enumerate() {
                if let (Some(s), Some(o)) = (s, out.get_mut(w0 + i)) {
                    *o = Some(AlignedWord { start: t0 + s.start as f64 * ratio, end: t0 + s.end as f64 * ratio, conf: s.conf });
                }
            }
        }
    }
    job.progress(1.0, "Aligning");
    Ok(AlignReply { words: out, model: MODEL_ID.into(), ..AlignReply::default() })
}

#[cfg(test)]
mod tests;

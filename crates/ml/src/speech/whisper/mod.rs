//! Speech recognition with Whisper (Radford et al., 2022) and the worker's `recognise` (words
//! with times, segments, language) and `transcribe` (text) commands.
//!
//! Pipeline: 16 kHz mono → [`vad`] (silences out, a map back to the audio) → [`mel`] (log-mel of
//! the speech stream) → per 30 s window: [`model::AudioEncoder`] → language detection on the
//! first window → [`decode`] (prompt `<|startofprev|>` + hotwords + style hint, suppress lists,
//! timestamp rules, greedy with temperature fallback) → segments at the timestamp tokens →
//! [`align`] (word times by DTW over the alignment heads' cross-attention) → times mapped back
//! ([`transcribe`]). The recipe is faster-whisper's `transcribe` with `vad_filter`,
//! `word_timestamps` and `condition_on_previous_text=False` (what Auto Captions used before),
//! decoded greedily.
//!
//! Weights: Hugging Face `openai/whisper-<name>` `model.safetensors` + `tokenizer.json`
//! (registry ids `whisper-<name>` and `whisper-<name>-tokenizer`, folder `whisper/<name>/`),
//! bf16 on CUDA, f32 on the CPU; f16 on a card without bf16 (Turing).

pub mod align;
pub mod beam;
pub mod decode;
pub mod mel;
pub mod model;
pub mod rounds;
pub mod rules;
pub mod silero;
pub mod tokenizer;
pub mod transcribe;
pub mod vad;

use std::path::Path;

use candle_core::{DType, Device};
use effectcraft_ml_protocol::{ErrorKind, Quality, RSegment, RWord, RecogniseParams, RecogniseReply, Task, TranscribeParams, TranscribeReply, VadModel};

use crate::engine::{Engine, Job, JobError};
use crate::speech::precision::Precision;
use crate::speech::timing::Timings;
use crate::weights::SafeTensors;

/// One Whisper model the worker knows.
#[derive(Debug, PartialEq, Eq)]
pub struct Variant {
    /// The name hosts use (`large-v3-turbo`).
    pub name: &'static str,
    /// Registry id of `model.safetensors`.
    pub model_id: &'static str,
    /// Registry id of `tokenizer.json`.
    pub tokenizer_id: &'static str,
    /// `(decoder layer, head)` pairs whose cross-attention follows the audio (the model's
    /// `generation_config.json` `alignment_heads`).
    pub alignment_heads: &'static [(usize, usize)],
}

/// The default model.
pub const DEFAULT: &str = "large-v3-turbo";

/// Every model, largest first (the registry has the same entries).
pub const VARIANTS: &[Variant] = &[
    Variant {
        name: "large-v3-turbo",
        model_id: "whisper-large-v3-turbo",
        tokenizer_id: "whisper-large-v3-turbo-tokenizer",
        alignment_heads: &[(2, 4), (2, 11), (3, 3), (3, 6), (3, 11), (3, 14)],
    },
    Variant {
        name: "large-v3",
        model_id: "whisper-large-v3",
        tokenizer_id: "whisper-large-v3-tokenizer",
        alignment_heads: &[(7, 0), (10, 17), (12, 18), (13, 12), (16, 1), (17, 14), (19, 11), (21, 4), (24, 1), (25, 6)],
    },
    Variant {
        name: "medium",
        model_id: "whisper-medium",
        tokenizer_id: "whisper-medium-tokenizer",
        alignment_heads: &[(13, 15), (15, 4), (15, 15), (16, 1), (20, 0), (23, 4)],
    },
    Variant {
        name: "small",
        model_id: "whisper-small",
        tokenizer_id: "whisper-small-tokenizer",
        alignment_heads: &[(5, 3), (5, 9), (8, 0), (8, 4), (8, 7), (8, 8), (9, 0), (9, 7), (9, 9), (10, 5)],
    },
    Variant {
        name: "base",
        model_id: "whisper-base",
        tokenizer_id: "whisper-base-tokenizer",
        alignment_heads: &[(3, 1), (4, 2), (4, 3), (4, 7), (5, 1), (5, 2), (5, 4), (5, 6)],
    },
    Variant {
        name: "tiny",
        model_id: "whisper-tiny",
        tokenizer_id: "whisper-tiny-tokenizer",
        alignment_heads: &[(2, 2), (3, 0), (3, 2), (3, 3), (3, 4), (3, 5)],
    },
];

/// The variant named `name` (a model name or its registry id; `None`/empty: the default).
pub fn variant(name: Option<&str>) -> Result<&'static Variant, JobError> {
    let n = name.map(str::trim).filter(|n| !n.is_empty()).unwrap_or(DEFAULT);
    let n = n.strip_prefix("whisper-").unwrap_or(n);
    VARIANTS.iter().find(|v| v.name == n).ok_or_else(|| {
        let names: Vec<&str> = VARIANTS.iter().map(|v| v.name).collect();
        JobError::bad_request(format!("unknown Whisper model \"{n}\" (one of {})", names.join(", ")))
    })
}

/// A loaded model: network, tokenizer and front end on one device.
pub struct Recogniser {
    pub variant: &'static Variant,
    pub model: model::Whisper,
    pub tok: tokenizer::Tokenizer,
    pub mel: mel::Mel,
    /// What the network runs in (bf16 / f16 on CUDA, f32 on the CPU).
    pub precision: Precision,
}

impl Recogniser {
    /// Load `weights` + `tokenizer` onto `device` at `precision` (the card's,
    /// [`crate::speech::precision::of`]; an f16 load past f16's range loads f32).
    pub fn load(variant: &'static Variant, weights: &Path, tokenizer: &Path, device: &Device, precision: Precision) -> Result<Recogniser, JobError> {
        let tok = tokenizer::Tokenizer::load(tokenizer).map_err(JobError::internal)?;
        let (model, precision) = crate::speech::precision::load(precision, &weights.display().to_string(), |dtype: DType| {
            let mut st = SafeTensors::open(weights).map_err(JobError::internal)?;
            model::Whisper::load(&mut st, dtype, device).map_err(|e| JobError::from_message(format!("loading {}: {e}", weights.display())))
        })?;
        if model.dims.vocab <= tok.timestamp_begin as usize {
            return Err(JobError::internal(format!("{}: the tokenizer doesn't match the model", tokenizer.display())));
        }
        let mel = mel::Mel::new(model.dims.n_mels, device)?;
        Ok(Recogniser { variant, model, tok, mel, precision })
    }
}

/// The language parameter: `None` for detection.
fn language(p: &RecogniseParams) -> Option<String> {
    p.language.as_deref().map(|l| l.trim().to_ascii_lowercase()).filter(|l| !l.is_empty() && l != "auto")
}

/// `preload` of a Whisper model by its weights id (`whisper-large-v3-turbo`, the id
/// it loads under), loaded as `recognise` loads it.
pub(crate) fn preload_id(engine: &Engine, job: &Job, id: &str) -> Option<Result<(), JobError>> {
    let v = VARIANTS.iter().find(|v| v.model_id == id)?;
    Some(load_variant(engine, job, v, None).map(|_| ()))
}

/// Load (or reuse) the model `p` asks for.
/// At a split recognition's precision when it asks for one.
fn recogniser(engine: &Engine, job: &Job, p: &RecogniseParams) -> Result<std::sync::Arc<Recogniser>, JobError> {
    let v = variant(p.model.as_deref())?;
    load_variant(engine, job, v, asked_precision(p)?)
}

/// The precision a split recognition asks for (`None`: the card's own).
fn asked_precision(p: &RecogniseParams) -> Result<Option<Precision>, JobError> {
    match p.split.as_ref().and_then(|s| s.precision.as_deref()) {
        None => Ok(None),
        Some("f16") => Ok(Some(Precision::F16)),
        Some("bf16") => Ok(Some(Precision::Bf16)),
        Some("f32") => Ok(Some(Precision::F32)),
        Some(other) => Err(JobError::bad_request(format!("unknown precision \"{other}\""))),
    }
}

/// The id Whisper `id` is resident under at `asked` on a device whose own precision
/// is `own`: its own id unless another precision is asked for (`<id>@f16`), so the card's own copy
/// and its cost-table entry keep their names.
pub fn resident_id(id: &str, asked: Option<Precision>, own: Precision) -> String {
    match asked {
        Some(p) if p != own => format!("{id}@{}", p.name()),
        _ => id.to_string(),
    }
}

/// Load (or reuse) Whisper model `v` (split out of [`recogniser`] for `preload`).
fn load_variant(engine: &Engine, job: &Job, v: &'static Variant, asked: Option<Precision>) -> Result<std::sync::Arc<Recogniser>, JobError> {
    // Both files missing: one error naming both, so the host offers one
    // download of the pair instead of asking again after the first.
    let (spec, weights, tokenizer) = match (engine.require(v.model_id), engine.require(v.tokenizer_id)) {
        (Ok((spec, w)), Ok((_, t))) => (spec, w, t),
        (Err(JobError::Failed(ErrorKind::MissingModel, a)), Err(JobError::Failed(ErrorKind::MissingModel, b))) => {
            return Err(JobError::missing_model(format!("{a}; {b}")));
        }
        (Err(e), _) | (_, Err(e)) => return Err(e),
    };
    let size = spec.size;
    let device = engine.device.candle.clone();
    // bf16 where the card has it, else f16.
    let own = crate::speech::precision::of(&engine.device, crate::speech::precision::SpeechModel::Whisper);
    // A split's precision on CUDA (the CPU stays f32).
    let precision = asked.filter(|_| device.is_cuda()).unwrap_or(own);
    let id = resident_id(v.model_id, Some(precision), own);
    job.progress(-1.0, "Loading the speech model");
    let r = engine.model(&id, || Ok((Recogniser::load(v, &weights, &tokenizer, &device, precision)?, size)))?;
    job.check()?;
    Ok(r)
}

/// The decoding `p` asks for on a model on CUDA (`cuda`) or the CPU.
pub fn quality(p: &RecogniseParams, cuda: bool) -> Quality {
    Quality::resolve(p.quality, cuda)
}

fn settings(p: &RecogniseParams, words: bool, cuda: bool) -> transcribe::Settings {
    transcribe::Settings {
        beam: (quality(p, cuda) == Quality::Accurate).then(beam::BeamOptions::default),
        regions: None,
        // Set by `run` from the engine's admission and the job's retry level.
        batch: 1,
        // A translation is always timed by DTW (no host aligns it afterwards).
        segment_word_times: p.word_times == Some(effectcraft_ml_protocol::WordTimes::Segment) && !translating(p),
        language: language(p),
        hotwords: p.hotwords.clone(),
        verbatim: p.verbatim,
        hint: p.hint.clone(),
        word_timestamps: words,
        fallback: p.fallback.unwrap_or(true),
        vad: p.vad.unwrap_or(true).then(vad::VadOptions::default),
        language_only: p.language_only,
        translate: translating(p),
        // A split recognition's plan or share.
        plan: p.split.as_ref().is_some_and(|x| x.plan),
        share: p.split.as_ref().and_then(|x| x.share).map(|[a, b]| (a as usize, b as usize)),
    }
}

/// Whether `p` asks for the translate task.
fn translating(p: &RecogniseParams) -> bool {
    p.task == Some(Task::Translate)
}

/// The models trained for translation (`large-v3-turbo` was fine-tuned for
/// transcription only).
pub const TRANSLATORS: &[&str] = &["large-v3", "medium"];

/// A translation on a model not trained for it is a bad request.
pub fn check_task(p: &RecogniseParams) -> Result<(), JobError> {
    if translating(p) && !TRANSLATORS.contains(&variant(p.model.as_deref())?.name) {
        return Err(JobError::bad_request("translation needs Whisper large-v3 (or medium)"));
    }
    Ok(())
}

/// Run the recogniser on `p.audio`; times are shifted by the span's start.
fn run(
    engine: &Engine,
    job: &Job,
    p: &RecogniseParams,
    words: bool,
    timings: Option<&Timings>,
) -> Result<(std::sync::Arc<Recogniser>, transcribe::Output, f64), JobError> {
    // Before anything is read or loaded.
    check_task(p)?;
    let audio = crate::audio_cache::read(&p.audio)?; // `align` reuses it
    let offset = p.audio.span().0.unwrap_or(0.0).max(0.0);
    let r = recogniser(engine, job, p)?;
    job.progress(0.0, "Recognising");
    // Long speech is decoded several windows at a time: as many as the measured
    // memory allows, halved per retry level after running out of memory (level 3: one at a time).
    let cuda = r.model.decoder.device().is_cuda();
    let batch = rounds::batch_at(engine.speech_batch(r.variant.model_id, cuda), job.level());
    let mut s = transcribe::Settings { batch: usize::from(batch), ..settings(p, words, cuda) };
    // The neural voice detector's regions (the energy detector's when it can't run).
    // A split's share detects nothing: it takes the plan's regions.
    let given: Vec<(usize, usize)> = p.split.as_ref().map(|x| x.regions.iter().map(|[a, b]| (*a as usize, *b as usize)).collect()).unwrap_or_default();
    if !given.is_empty() {
        s.regions = Some(given);
    } else if let Some(o) = s.vad.filter(|_| p.vad_model.unwrap_or_default() == VadModel::Neural && !p.language_only) {
        let _t = crate::speech::timing::stage(timings, crate::speech::timing::VAD);
        s.regions = silero::regions(engine, job, &audio, &o)?;
    }
    let out = transcribe::run(&r, &audio, &s, job, &|f| job.progress(f.clamp(0.0, 0.999), "Recognising"), timings)?;
    // A batched run's peak is kept under the batch it decoded at (the window loop's stays under
    // its command's bucket).
    if out.rounds > 0 {
        job.set_batch(u8::try_from(out.batch).unwrap_or(u8::MAX));
        // The leftovers per round (how often skipped speech was decoded again).
        log::debug!("recognised in {} rounds at batch {}: {:?}", out.rounds, out.batch, out.round_counts);
    }
    #[cfg(test)]
    tests::LAST_ROUNDS.with(|c| c.replace(out.round_counts.clone()));
    Ok((r, out, offset))
}

fn segment(s: &transcribe::Segment, offset: f64) -> RSegment {
    RSegment {
        start: s.start + offset,
        end: s.end + offset,
        text: s.text.trim().to_string(),
        no_speech: s.no_speech as f32,
        avg_logprob: s.avg_logprob as f32,
        compression: s.compression as f32,
        temperature: s.temperature as f32,
    }
}

fn probability(p: &RecogniseParams, out: &transcribe::Output) -> f32 {
    if language(p).is_some() { 1.0 } else { out.language_probability as f32 }
}

/// The reply's `engine`: `whisper <model> <fast|accurate>`; and
/// the precision when it isn't bf16 on CUDA (`tag`: `f16`), so a transcript's recipe and its cache
/// name record it (bf16 and the CPU: the names of before).
pub fn engine_name(v: &Variant, q: Quality, tag: Option<&str>) -> String {
    match tag {
        Some(t) => format!("whisper {} {} {t}", v.name, q.name()),
        None => format!("whisper {} {}", v.name, q.name()),
    }
}

/// The `recognise` command.
pub fn recognise(engine: &Engine, job: &Job, p: &RecogniseParams) -> Result<RecogniseReply, JobError> {
    // Stage timings, only when the request asks.
    let timings = p.timings.then(Timings::new);
    let (r, out, offset) = run(engine, job, p, true, timings.as_ref())?;
    let mut words = Vec::new();
    for (i, s) in out.segments.iter().enumerate() {
        for w in &s.words {
            let text = w.word.trim();
            if text.is_empty() {
                continue;
            }
            let conf = if w.probability.is_finite() { w.probability as f32 } else { 0.0 };
            words.push(RWord { text: text.to_string(), start: w.start + offset, end: w.end + offset, conf, seg: i as u32 });
        }
    }
    Ok(RecogniseReply {
        language: out.language.clone(),
        language_probability: probability(p, &out),
        // And the quality it decoded at: a transcript's recipe names it, so a
        // request for the other quality recognises again.
        engine: {
            let cuda = r.model.decoder.device().is_cuda();
            engine_name(r.variant, quality(p, cuda), r.precision.tag(cuda))
        },
        model: r.variant.model_id.into(),
        words,
        segments: out.segments.iter().map(|s| segment(s, offset)).collect(),
        duration: out.duration,
        speech: out.speech,
        timings: timings.as_ref().map(Timings::to_map),
        // A split's plan.
        pieces: p.split.as_ref().is_some_and(|x| x.plan).then(|| out.pieces.iter().map(|&(a, b)| [a as u32, b as u32]).collect()),
        regions: p.split.as_ref().is_some_and(|x| x.plan).then(|| out.regions.iter().flatten().map(|&(a, b)| [a as u64, b as u64]).collect()),
    })
}

/// The `transcribe` command.
pub fn transcribe(engine: &Engine, job: &Job, p: &TranscribeParams) -> Result<TranscribeReply, JobError> {
    let (r, out, offset) = run(engine, job, p, false, None)?;
    let text: String = out.segments.iter().map(|s| s.text.as_str()).collect::<String>().trim().to_string();
    Ok(TranscribeReply {
        text,
        language: out.language.clone(),
        language_probability: probability(p, &out),
        model: r.variant.model_id.into(),
        segments: out.segments.iter().map(|s| segment(s, offset)).collect(),
        duration: out.duration,
    })
}

#[cfg(test)]
mod tests;

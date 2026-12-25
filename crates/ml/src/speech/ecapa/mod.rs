//! Speaker embedding (ECAPA-TDNN, speechbrain `spkrec-ecapa-voxceleb`) and the worker's
//! `similarity` command: the cosine similarity of each input's 192-d embedding to a reference
//! voice's. Speech Studio ranks its takes by it.
//!
//! Pipeline (as speechbrain's `EncoderClassifier.encode_batch`): 16 kHz mono →
//! [`fbank::Fbank`] (80 log-mel bins, sentence mean normalisation) → [`model::EcapaTdnn`] → the
//! embedding (not length-normalised). Weights: the checkpoint `embedding_model.ckpt` (a
//! `torch.save`d state dict read with `candle_core::pickle`), registry id [`MODEL_ID`].
//! Reference embeddings are cached per loaded model by (path, size, modification time, span).

pub mod fbank;
pub mod model;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::SystemTime;

use candle_core::Device;
use effectcraft_ml_protocol::{AudioRef, SimilarityParams, SimilarityReply, SpeakerEmbedParams, SpeakerEmbedReply};

use crate::audio;
use crate::engine::{Engine, Job, JobError};

/// The registry id of the embedding model.
pub const MODEL_ID: &str = "ecapa-voxceleb";

/// Shortest clip worth embedding (the network needs a few frames; less is not a voice).
pub const MIN_SECONDS: f64 = 0.1;

/// Reference embeddings kept per loaded model.
const CACHE: usize = 64;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct RefKey {
    path: PathBuf,
    size: u64,
    mtime: Option<SystemTime>,
    start: Option<u64>,
    end: Option<u64>,
}

/// The loaded model.
pub struct Ecapa {
    fbank: fbank::Fbank,
    net: model::EcapaTdnn,
    refs: Mutex<HashMap<RefKey, Arc<Vec<f32>>>>,
}

impl Ecapa {
    /// Read `embedding_model.ckpt` onto `device`.
    pub fn load(path: &Path, device: &Device) -> Result<Ecapa, JobError> {
        let w = model::Weights::read(path, device).map_err(|e| JobError::from_message(format!("loading {}: {e}", path.display())))?;
        Ecapa::from_weights(&w, device)
    }

    pub fn from_weights(w: &model::Weights, device: &Device) -> Result<Ecapa, JobError> {
        Ok(Ecapa { fbank: fbank::Fbank::new(device)?, net: model::EcapaTdnn::load(w)?, refs: Mutex::new(HashMap::new()) })
    }

    /// The front end, for parity tests.
    pub fn fbank(&self) -> &fbank::Fbank {
        &self.fbank
    }

    pub fn net(&self) -> &model::EcapaTdnn {
        &self.net
    }

    /// The 192-d embedding of 16 kHz mono `x`.
    pub fn embed(&self, x: &[f32]) -> Result<Vec<f32>, JobError> {
        if (x.len() as f64) < MIN_SECONDS * f64::from(audio::RATE) {
            return Err(JobError::bad_request(format!("the clip is too short to compare voices (at least {MIN_SECONDS} s of audio)")));
        }
        let feats = self.fbank.normalised(x)?;
        Ok(self.net.forward(&feats)?.to_vec1::<f32>()?)
    }

    /// The embedding of `r` (16 kHz mono from its file and span) and whether it came from the
    /// cache.
    pub fn reference(&self, r: &AudioRef) -> Result<(Arc<Vec<f32>>, bool), JobError> {
        let path = PathBuf::from(r.path());
        let md = std::fs::metadata(&path).map_err(|e| JobError::bad_request(format!("{}: {e}", path.display())))?;
        let (start, end) = r.span();
        let key = RefKey { path: path.clone(), size: md.len(), mtime: md.modified().ok(), start: start.map(f64::to_bits), end: end.map(f64::to_bits) };
        if let Some(e) = self.refs.lock().unwrap_or_else(PoisonError::into_inner).get(&key) {
            return Ok((e.clone(), true));
        }
        let e = Arc::new(self.embed(&read(r)?).map_err(|e| named(e, r.path()))?);
        let mut refs = self.refs.lock().unwrap_or_else(PoisonError::into_inner);
        if refs.len() >= CACHE {
            refs.clear();
        }
        refs.insert(key, e.clone());
        Ok((e, false))
    }
}

/// `r` as 16 kHz mono (`bad_request` when it can't be read).
pub fn read(r: &AudioRef) -> Result<Vec<f32>, JobError> {
    let (start, end) = r.span();
    audio::load(Path::new(r.path()), start, end).map_err(JobError::bad_request)
}

/// `e` with `path` in front of its message (the reference's errors name
/// its file too, as the inputs' do).
fn named(e: JobError, path: &str) -> JobError {
    match e {
        JobError::Failed(k, m) => JobError::Failed(k, format!("{path}: {m}")),
        other => other,
    }
}

/// Cosine similarity (0 when either vector is all zeros).
pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let (mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        let (x, y) = (f64::from(*x), f64::from(*y));
        ab += x * y;
        aa += x * x;
        bb += y * y;
    }
    let den = (aa * bb).sqrt();
    if den > 0.0 { (ab / den) as f32 } else { 0.0 }
}

/// The `similarity` command.
pub fn similarity(engine: &Engine, job: &Job, p: &SimilarityParams) -> Result<SimilarityReply, JobError> {
    if p.inputs.is_empty() {
        return Err(JobError::bad_request("similarity: no inputs"));
    }
    let (spec, path) = engine.require(MODEL_ID)?;
    let size = spec.size;
    let device = engine.device.candle.clone();
    job.progress(-1.0, "Loading the voice model");
    let model = engine.model(MODEL_ID, || Ok((Ecapa::load(&path, &device)?, size)))?;
    job.check()?;
    let n = p.inputs.len() as f64 + 1.0;
    job.progress(1.0 / n, "Comparing voices");
    let (reference, cached) = model.reference(&p.reference)?;
    let mut scores = Vec::with_capacity(p.inputs.len());
    for (i, input) in p.inputs.iter().enumerate() {
        job.check()?;
        let e = model.embed(&read(input)?).map_err(|e| named(e, input.path()))?;
        scores.push(cosine(&reference, &e));
        job.progress((i as f64 + 2.0) / n, "Comparing voices");
    }
    Ok(SimilarityReply { scores, model: MODEL_ID.into(), cached })
}

/// Spans embedded between two checkpoints of `speakerEmbed`.
const SPEAKER_BATCH: usize = 8;

/// `v` scaled to unit length (a zero vector stays zero).
pub fn unit(v: &[f32]) -> Vec<f32> {
    let n = v.iter().map(|x| f64::from(*x) * f64::from(*x)).sum::<f64>().sqrt();
    if n > 0.0 { v.iter().map(|x| (f64::from(*x) / n) as f32).collect() } else { v.to_vec() }
}

/// The samples of `span` (`[start, end]` seconds) of 16 kHz mono `x`, cut on the
/// 16 kHz grid as a `similarity` span is. A span shorter than [`MIN_SECONDS`] is widened around
/// its middle (Find Speakers hands over a lone short word's span); `None` when `x` itself is
/// shorter than that.
pub fn speaker_span(x: &[f32], span: [f64; 2]) -> Result<Option<&[f32]>, String> {
    let [a, b] = span;
    if !a.is_finite() || !b.is_finite() || b < a {
        return Err(format!("the span [{a}, {b}] is not a start before an end in seconds"));
    }
    let rate = f64::from(audio::RATE);
    let want = (MIN_SECONDS * rate).ceil() as usize;
    if x.len() < want {
        return Ok(None);
    }
    let (mut i, mut j) = (audio::sample_at(a, audio::RATE, x.len()), audio::sample_at(b, audio::RATE, x.len()));
    if j.saturating_sub(i) < want {
        let mid = (i + j) / 2;
        i = mid.saturating_sub(want / 2).min(x.len() - want);
        j = i + want;
    }
    Ok(x.get(i..j))
}

/// The `speakerEmbed` command: the L2-normalised ECAPA embedding of each span of
/// one file (read once), `SPEAKER_BATCH` spans between checkpoints, so a viewer or an export
/// waiting on the model lane runs in between.
pub fn speaker_embed(engine: &Engine, job: &Job, p: &SpeakerEmbedParams) -> Result<SpeakerEmbedReply, JobError> {
    if p.spans.is_empty() {
        return Err(JobError::bad_request("speakerEmbed: no spans"));
    }
    let (spec, path) = engine.require(MODEL_ID)?;
    let size = spec.size;
    let device = engine.device.candle.clone();
    // The spans come first: a bad one is the caller's mistake, whatever the model is doing.
    let audio_path = p.audio.path();
    let x = read(&AudioRef::Path(audio_path.to_string())).map_err(|e| named(e, audio_path))?;
    let (s, e) = p.audio.span();
    let x = audio::span(&x, audio::RATE, s, e).map_err(JobError::bad_request)?;
    let mut clips: Vec<&[f32]> = Vec::with_capacity(p.spans.len());
    for span in &p.spans {
        match speaker_span(x, *span).map_err(JobError::bad_request)? {
            Some(c) => clips.push(c),
            None => {
                return Err(JobError::bad_request(format!("{audio_path}: the clip is too short to compare voices (at least {MIN_SECONDS} s of audio)")));
            }
        }
    }
    job.progress(-1.0, "Loading the voice model");
    let model = engine.model(MODEL_ID, || Ok((Ecapa::load(&path, &device)?, size)))?;
    let total = clips.len() as f64;
    let mut embeddings = Vec::with_capacity(clips.len());
    for chunk in clips.chunks(SPEAKER_BATCH) {
        job.checkpoint()?;
        for clip in chunk {
            embeddings.push(unit(&model.embed(clip).map_err(|e| named(e, audio_path))?));
        }
        job.progress(embeddings.len() as f64 / total, "Telling voices apart");
    }
    Ok(SpeakerEmbedReply { embeddings })
}

#[cfg(test)]
mod tests;

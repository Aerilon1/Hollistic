//! The worker's `separate` command: the
//! voice of a WAV file, written as a float32 WAV at the input's rate, channel count and length.
//!
//! `dfn3` (Fast) runs DeepFilterNet3 ([`super::dfn`]) at 48 kHz: the worker resamples each
//! channel there and back (`effectcraft-resample`), so callers send and get their own rate.
//! Channels that are the same samples run once. The three graphs are registry models
//! [`MODEL_IDS`] run through ONNX Runtime (CUDA, CPU as fallback); missing ones answer
//! `missing_model` and never download.
//!
//! `htdemucs` (Best) runs the separation network first ([`super::separate_best`]),
//! then, with `mode: "best"`, a second stage on its voice (ClearVoice's denoiser;
//! DeepFilterNet3 before). `mode: "music"` (Voice
//! Isolation Music) is the network alone, as no mode is.

use std::path::Path;
use std::sync::Arc;

use effectcraft_ml_protocol::{ErrorKind, SeparateParams, SeparateReply};

use super::dfn::{self, Features, Gains, NB_DF, NB_ERB, Nets};
use super::{Audio, read_wav, resample, write_wav_f32_channels};
use crate::engine::{Engine, Job, JobError};
use crate::vision::onnx::{self, OnnxModel};

/// The encoder, the ERB decoder and the deep-filter decoder.
pub const MODEL_IDS: [&str; 3] = ["dfn3-enc", "dfn3-erb-dec", "dfn3-df-dec"];

/// What a missing model's error says (the host shows it as it is).
pub const MISSING: &str = "Voice isolation needs its models (DeepFilterNet3): Help > AI Add-ons";

/// What `separate` runs for `model` and `mode`: `None` DFN3 alone (Fast),
/// `Some(false)` the separation network alone (no mode, or `music`: Voice Isolation Music),
/// `Some(true)` the network, then ClearVoice's denoiser (`best`, DFN3 before).
pub(crate) fn separator(model: &str, mode: Option<&str>) -> Result<Option<bool>, String> {
    // `htdemucs` (Best): the separation network, then ClearVoice for `best`.
    match (model, mode) {
        ("dfn3", None | Some("fast")) => Ok(None),
        ("htdemucs", None | Some("music")) => Ok(Some(false)),
        ("htdemucs", Some("best")) => Ok(Some(true)),
        ("dfn3", Some(m)) => Err(format!("dfn3 has no mode \"{m}\" (fast)")),
        ("htdemucs", Some(m)) => Err(format!("htdemucs has no mode \"{m}\" (best, music)")),
        (m, _) => Err(format!("unknown separator \"{m}\" (known: dfn3, htdemucs)")),
    }
}

/// Run `separate`.
pub fn separate(engine: &Engine, job: &Job, p: &SeparateParams) -> Result<SeparateReply, JobError> {
    let best = separator(&p.model, p.mode.as_deref()).map_err(JobError::bad_request)?;
    let audio = read_wav(Path::new(&p.input)).map_err(JobError::bad_request)?;
    // A card without room for the separation network runs Fast instead, and says so (the
    // progress line, and the reply names the separator that ran).
    let fall_back = best.is_some_and(|b| super::separate_best::falls_back(engine, b));
    let label = if fall_back { super::separate_best::FELL_BACK } else { "Isolating voice" };
    let mut progress = |fraction: f64| {
        job.progress(fraction, label);
        job.checkpoint()
    };
    let (voice, model) = match best {
        Some(_) if fall_back => {
            log::info!("separate: {}", super::separate_best::FELL_BACK);
            (separate_with(&audio, &OrtNets::load(engine)?, p.atten_limit_db, &mut progress)?, "dfn3".to_string())
        }
        None => (separate_with(&audio, &OrtNets::load(engine)?, p.atten_limit_db, &mut progress)?, p.model.clone()),
        Some(best) => (super::separate_best::run(engine, &audio, best, &mut progress)?, p.model.clone()),
    };
    write_wav_f32_channels(Path::new(&p.output), &voice, audio.rate, audio.channels).map_err(JobError::internal)?;
    Ok(SeparateReply { output: p.output.clone(), seconds: audio.frames() as f64 / f64::from(audio.rate.max(1)), rate: audio.rate, model })
}

/// Per channel of `audio`, the first channel with the same samples (itself when none).
/// Shared with Best's ClearVoice stage (`separate_best::clean_with`).
pub(crate) fn firsts(audio: &Audio) -> Vec<usize> {
    let ch = usize::from(audio.channels.max(1));
    let frames = audio.frames();
    let mut firsts: Vec<usize> = Vec::with_capacity(ch);
    for c in 0..ch {
        let same = (0..c).find(|&d| firsts.get(d) == Some(&d) && (0..frames).all(|i| audio.samples.get(i * ch + c) == audio.samples.get(i * ch + d)));
        firsts.push(same.unwrap_or(c));
    }
    firsts
}

/// The voice of `audio` (interleaved, its rate and length) through `nets`. `progress(0 … 1)`
/// between the stages.
pub fn separate_with(
    audio: &Audio,
    nets: &dyn Nets,
    atten_limit_db: Option<f32>,
    progress: &mut dyn FnMut(f64) -> Result<(), JobError>,
) -> Result<Vec<f32>, JobError> {
    let ch = usize::from(audio.channels.max(1));
    let frames = audio.frames();
    let rate = audio.rate.max(1);
    let channel = |c: usize| -> Vec<f32> { audio.samples.iter().skip(c).step_by(ch).copied().collect() };
    // Channels with the same samples as an earlier one reuse its result.
    let firsts = firsts(audio);
    let runs = firsts.iter().enumerate().filter(|(c, f)| c == *f).count().max(1) as f64;
    let mut done = 0.0;
    let mut voices: Vec<Option<Vec<f32>>> = vec![None; ch];
    for c in 0..ch {
        if firsts.get(c) != Some(&c) {
            continue;
        }
        let x = channel(c);
        let x48 = if rate == dfn::SR { x } else { resample(&x, rate, dfn::SR) };
        let base = done;
        let y48 = dfn::enhance(&x48, nets, atten_limit_db, &mut |f| progress((base + f) / runs))?;
        let mut y = if rate == dfn::SR { y48 } else { resample(&y48, dfn::SR, rate) };
        y.resize(frames, 0.0);
        if let Some(v) = voices.get_mut(c) {
            *v = Some(y);
        }
        done += 1.0;
    }
    let mut out = vec![0f32; frames * ch];
    for c in 0..ch {
        let src = firsts.get(c).copied().unwrap_or(c);
        let Some(Some(v)) = voices.get(src) else { continue };
        for (i, s) in v.iter().enumerate() {
            if let Some(o) = out.get_mut(i * ch + c) {
                *o = *s;
            }
        }
    }
    Ok(out)
}

/// The three ONNX sessions.
pub(crate) struct OrtNets {
    enc: Arc<OnnxModel>,
    erb: Arc<OnnxModel>,
    df: Arc<OnnxModel>,
}

impl OrtNets {
    pub(crate) fn load(engine: &Engine) -> Result<OrtNets, JobError> {
        let load = |id: &str| {
            onnx::load(engine, id).map_err(|e| match e {
                // Not in the registry (no verified download yet) or not downloaded.
                JobError::Failed(ErrorKind::BadRequest | ErrorKind::MissingModel, why) if why.contains(id) => {
                    JobError::missing_model(format!("{MISSING} ({why})"))
                }
                e => e,
            })
        };
        let [enc, erb, df] = MODEL_IDS;
        Ok(OrtNets { enc: load(enc)?, erb: load(erb)?, df: load(df)? })
    }
}

/// Output `name` of a run.
fn output<'a>(outs: &'a [(String, Vec<usize>, Vec<f32>)], name: &str, model: &str) -> Result<&'a (String, Vec<usize>, Vec<f32>), JobError> {
    outs.iter().find(|o| o.0 == name).ok_or_else(|| JobError::internal(format!("{model}: no output {name}")))
}

/// A run's output as the next graph's input (same name, values, shape).
fn port(o: &(String, Vec<usize>, Vec<f32>)) -> (&str, &[f32], Vec<usize>) {
    (o.0.as_str(), o.2.as_slice(), o.1.clone())
}

impl Nets for OrtNets {
    fn run(&self, f: &Features) -> Result<Gains, JobError> {
        let s = f.frames;
        let enc = self.enc.run_outputs(&[("feat_erb", &f.erb, vec![1, 1, s, NB_ERB]), ("feat_spec", &f.cplx, vec![1, 2, s, NB_DF])], &[])?;
        let get = |n: &str| output(&enc, n, &self.enc.id);
        let (e0, e1, e2, e3, emb, c0) = (get("e0")?, get("e1")?, get("e2")?, get("e3")?, get("emb")?, get("c0")?);
        let m = self.erb.run_outputs(&[port(emb), port(e3), port(e2), port(e1), port(e0)], &[])?;
        let coefs = self.df.run_outputs(&[port(emb), port(c0)], &[])?;
        let first =
            |v: Vec<(String, Vec<usize>, Vec<f32>)>, id: &str| v.into_iter().next().map(|o| o.2).ok_or_else(|| JobError::internal(format!("{id}: no output")));
        Ok(Gains { erb: first(m, &self.erb.id)?, coefs: first(coefs, &self.df.id)? })
    }
}

#[cfg(test)]
#[path = "separate_tests.rs"]
mod tests;

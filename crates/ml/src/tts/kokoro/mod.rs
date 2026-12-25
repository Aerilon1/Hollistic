//! Kokoro-82M English voices in the worker (`synthesise`): Dub to English on the graphics
//! card. The model code is FilmCraft's pure-Rust Kokoro (`filmcraft-tts`, MIT OR Apache-2.0, the
//! same organisation) ported to this worker's candle and given the worker's device; the editor
//! still turns the text into phonemes (it has the pronunciation dictionary) and keeps its own CPU
//! copy for when there is no usable graphics card.
//!
//! The model is loaded once (through [`Engine::model`], so the worker's memory planning sees it
//! and unloads it like any other) and kept for the next request; a request speaks many lines.
//! A line with a `room` learns its length from the cheap duration part of the pass first and, when
//! it is too long, is spoken at the faster pace it needs in the same pass (the editor used to speak
//! it twice).

mod dsp;
mod layers;
mod model;
pub mod weights;

use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use effectcraft_ml_protocol::{SYNTH_RATE, SynthPart, SynthesiseParams, SynthesiseReply};

use crate::engine::{Engine, Job, JobError};

pub use model::SAMPLE_RATE;

/// The id the model is kept under (memory planning, the worker's model list).
pub const MODEL_ID: &str = "kokoro-82m";
/// Longest phoneme string one forward pass takes.
pub const MAX_PHONEMES: usize = 510;
/// Silence between two sentences of a line (ms) and the longest pause kept (ms), as the editor's.
const SENTENCE_GAP_MS: u64 = 120;
const MAX_PAUSE_MS: u64 = 2_000;
/// The fastest pace.
const FASTEST: f64 = 2.0;
/// The video memory a request is planned to take until the cost table has measured it: the
/// weights (0.33 GB in f32) and a long line's activations, about 5 % over.
pub const FIRST_NEED: u64 = 1_200_000_000;

/// A loaded model and its vocabulary.
pub struct Kokoro {
    model: model::Model,
    vocab: HashMap<char, u32>,
}

impl Kokoro {
    pub fn load(dir: &Path, dev: &candle_core::Device) -> Result<Kokoro, String> {
        let vocab = weights::read_config(&dir.join(weights::CONFIG))?;
        let w = weights::Weights::load(&dir.join(weights::WEIGHTS), dev)?;
        Ok(Kokoro { model: model::Model::load(&w, dev)?, vocab })
    }

    /// Phoneme ids of `phonemes`; symbols outside the vocabulary are dropped.
    pub fn ids(&self, phonemes: &str) -> Vec<u32> {
        phonemes.chars().filter_map(|c| self.vocab.get(&c).copied()).collect()
    }

    pub fn device(&self) -> &candle_core::Device {
        self.model.device()
    }
}

/// The phoneme chunks of a line as passes (ids at most [`MAX_PHONEMES`] each) and pauses.
enum Piece {
    Speak(Vec<u32>),
    Pause(usize),
}

fn pieces(k: &Kokoro, parts: &[SynthPart]) -> Vec<Piece> {
    let mut out = vec![];
    for p in parts {
        match p {
            SynthPart::Pause { millis } => out.push(Piece::Pause((u64::from(*millis).min(MAX_PAUSE_MS) * u64::from(SAMPLE_RATE) / 1000) as usize)),
            SynthPart::Phonemes(text) => {
                let ids = k.ids(text);
                for c in ids.chunks(MAX_PHONEMES) {
                    if !c.is_empty() {
                        out.push(Piece::Speak(c.to_vec()));
                    }
                }
            }
        }
    }
    out
}

/// Speak one line: its pieces at `speed`, or, with `room`, at the pace that fits it (up to
/// `speed · max_speedup`, at most 2) found from the durations before the audio is made. Returns
/// the samples and the pace used. Seeds follow the pieces (`index + 1`) as the editor's do.
pub fn speak_line(k: &Kokoro, voice: &[f32], parts: &[SynthPart], speed: f64, room: Option<f64>, max_speedup: f64) -> Result<(Vec<f32>, f64), String> {
    let speed = if speed.is_finite() { speed.clamp(0.5, FASTEST) } else { 1.0 };
    let pieces = pieces(k, parts);
    // The text part of every spoken piece first: how long the line is at `speed`.
    let mut prepared: Vec<Option<(model::Prepared, candle_core::Tensor)>> = Vec::with_capacity(pieces.len());
    for p in &pieces {
        prepared.push(match p {
            Piece::Speak(ids) => {
                let style = weights::style_for(voice, ids.len(), k.device())?;
                Some((k.model.prepare(ids, &style)?, style))
            }
            Piece::Pause(_) => None,
        });
    }
    let gap = (SENTENCE_GAP_MS * u64::from(SAMPLE_RATE) / 1000) as usize;
    let length_at = |pace: f64| -> usize {
        let mut n = 0usize;
        let mut spoke = false;
        for (p, pr) in pieces.iter().zip(&prepared) {
            match (p, pr) {
                (Piece::Pause(s), _) => n += s,
                (Piece::Speak(_), Some((pr, _))) => {
                    if spoke {
                        n += gap;
                    }
                    n += model::frames_at(&pr.raw, pace).iter().sum::<usize>() * model::SAMPLES_PER_FRAME;
                    spoke = true;
                }
                _ => {}
            }
        }
        n
    };
    let mut pace = speed;
    if let Some(room) = room.filter(|r| r.is_finite() && *r > 0.0) {
        let len = length_at(speed) as f64 / f64::from(SAMPLE_RATE);
        let max = if max_speedup.is_finite() { max_speedup.max(1.0) } else { 1.0 };
        let f = (len / room).clamp(1.0, max);
        if f > 1.0 + 1e-6 {
            let faster = (speed * f).min(FASTEST);
            if length_at(faster) < length_at(speed) {
                pace = faster;
            }
        }
    }
    let mut out: Vec<f32> = vec![];
    let mut spoke = false;
    for (i, (p, pr)) in pieces.iter().zip(&prepared).enumerate() {
        match (p, pr) {
            (Piece::Pause(n), _) => out.resize(out.len().saturating_add(*n), 0.0),
            (Piece::Speak(_), Some((pr, style))) => {
                if spoke {
                    out.resize(out.len().saturating_add(gap), 0.0);
                }
                let s = k.model.finish(pr, style, pace, i as u64 + 1)?;
                out.extend(s.into_iter().map(|x| if x.is_finite() { x } else { 0.0 }));
                spoke = true;
            }
            _ => {}
        }
    }
    if !spoke {
        out.clear();
    }
    Ok((out, pace))
}

/// The model folder's checkpoint, as the request names it.
fn checkpoint(dir: &str) -> Result<PathBuf, JobError> {
    let d = PathBuf::from(dir);
    if dir.trim().is_empty() || !d.join(weights::WEIGHTS).is_file() || !d.join(weights::CONFIG).is_file() {
        return Err(JobError::missing_model(format!("the English voice (Kokoro-82M) isn't in {dir}")));
    }
    Ok(d)
}

/// Run `synthesise`.
pub fn synthesise(engine: &Engine, job: &Job, p: &SynthesiseParams) -> Result<SynthesiseReply, JobError> {
    if SAMPLE_RATE != SYNTH_RATE {
        return Err(JobError::internal("the voice's rate isn't the protocol's"));
    }
    let dir = checkpoint(&p.dir)?;
    let voice = weights::read_styles(Path::new(&p.voice)).map_err(JobError::bad_request)?;
    if p.output.trim().is_empty() {
        return Err(JobError::bad_request("synthesise needs an output file"));
    }
    let dev = engine.device.candle.clone();
    let k: Arc<Kokoro> = engine.model(MODEL_ID, || {
        let t0 = std::time::Instant::now();
        let k = Kokoro::load(&dir, &dev).map_err(|e| JobError::internal(format!("the English voice can't be loaded: {e}")))?;
        log::info!("synthesise: Kokoro-82M loaded on {} in {:.1} s", if dev.is_cuda() { "cuda" } else { "cpu" }, t0.elapsed().as_secs_f64());
        Ok((k, weights::WEIGHTS_SIZE))
    })?;
    let mut file = std::io::BufWriter::new(std::fs::File::create(&p.output).map_err(|e| JobError::internal(format!("{}: {e}", p.output)))?);
    let (mut samples, mut speeds) = (Vec::with_capacity(p.lines.len()), Vec::with_capacity(p.lines.len()));
    let n = p.lines.len().max(1);
    for (i, line) in p.lines.iter().enumerate() {
        job.progress(i as f64 / n as f64, "Speaking the English lines");
        job.checkpoint()?;
        let (a, pace) = speak_line(&k, &voice, &line.parts, line.speed, line.room, line.max_speedup)
            .map_err(|e| JobError::internal(format!("the English voice failed: {e}")))?;
        for x in &a {
            file.write_all(&x.to_le_bytes()).map_err(|e| JobError::internal(format!("{}: {e}", p.output)))?;
        }
        samples.push(a.len());
        speeds.push(pace);
    }
    file.flush().map_err(|e| JobError::internal(format!("{}: {e}", p.output)))?;
    job.progress(1.0, "Speaking the English lines");
    Ok(SynthesiseReply { output: p.output.clone(), samples, speeds, device: if dev.is_cuda() { "cuda".into() } else { "cpu".into() } })
}

/// Tests with the real model run when `EFFECTCRAFT_KOKORO_DIR` names a folder holding
/// `config.json`, `kokoro-v1_0.pth` and `af_heart.f32` (the voice's styles as raw float32, as the
/// editor sends them); they skip otherwise.
#[cfg(test)]
mod tests {
    use super::*;

    /// A folder without the model answers `missing_model` (the editor then speaks on the CPU).
    #[test]
    fn a_missing_model_is_missing_model() {
        for dir in ["", "Z:/nowhere/kokoro"] {
            match checkpoint(dir) {
                Err(JobError::Failed(effectcraft_ml_protocol::ErrorKind::MissingModel, _)) => {}
                other => panic!("{dir}: {other:?}"),
            }
        }
    }

    #[test]
    fn speaks_on_the_device_and_fits_the_room_in_one_pass() {
        let Some(dir) = std::env::var_os("EFFECTCRAFT_KOKORO_DIR").map(PathBuf::from) else { return };
        let dev = candle_core::Device::cuda_if_available(0).unwrap_or(candle_core::Device::Cpu);
        let k = Kokoro::load(&dir, &dev).unwrap();
        let styles = std::env::var_os("EFFECTCRAFT_KOKORO_STYLES").map_or_else(|| dir.join("af_heart.f32"), PathBuf::from);
        let voice = weights::read_styles(&styles).unwrap();
        let parts = vec![SynthPart::Phonemes("həlˈO wˈɜɹld.".into()), SynthPart::Pause { millis: 200 }, SynthPart::Phonemes("ðɪs ɪz ə tˈɛst.".into())];
        let t0 = std::time::Instant::now();
        let (a, pace) = speak_line(&k, &voice, &parts, 1.0, None, 1.35).unwrap();
        eprintln!("kokoro on {:?}: {:.2} s of speech in {:.2} s", dev, a.len() as f64 / 24_000.0, t0.elapsed().as_secs_f64());
        assert_eq!(pace, 1.0);
        let secs = a.len() as f64 / 24_000.0;
        assert!((1.0..6.0).contains(&secs), "{secs}");
        assert!(a.iter().fold(0f32, |m, x| m.max(x.abs())) > 0.05);
        let (b, faster) = speak_line(&k, &voice, &parts, 1.0, Some(secs / 1.2), 1.35).unwrap();
        assert!(faster > 1.1 && b.len() < a.len(), "{faster} {} {}", b.len(), a.len());
        let (c, _) = speak_line(&k, &voice, &parts, 1.0, Some(secs * 2.0), 1.35).unwrap();
        assert_eq!(c, a, "a line that fits is spoken as it comes, the same every time");
    }
}

//! The worker's `enhance` command:
//! speech enhancement of a WAV file, 48 kHz float32 mono out. It replaces the Python bridge
//! (`python/bridges/enhance.py`) Speech Studio's Enhancer and Voice Isolation's Restore used.
//!
//! - **`sidon`** ([`super::sidon`]): restoration to 48 kHz by Sidon, any input rate. Both networks
//!   open with [`onnx::FRAME_ARENA`] (a 96 s chunk after shorter ones runs out of memory without
//!   the shrinking arena) and TF32 off (parity with the bridge).
//! - **`clearvoice`** ([`super::clearvoice`]): MossFormer2 denoise and / or restore at 48 kHz (the
//!   input is resampled there). Restore's session runs TF32 (the bridge's torch does; without it
//!   restore takes 1.5x the bridge's time, with it 1.25x).
//!
//! The channels are averaged. Clips under [`ENHANCE_MIN_SECONDS`] are refused (they come back
//! silent or fail inside the networks; the restore front end needs 256 samples). The networks are
//! registry models installed by hand ([`MODEL_IDS`], `audio/clearvoice/` and `audio/sidon/`),
//! never downloaded; a missing one answers `missing_model`. Progress and cancel run between
//! windows / chunks, and a cancel also stops a network run in flight. `preload` opens the
//! sessions ahead of time with their own options ([`preload_id`]): ClearVoice's take 12-14 s to
//! build, so Speech Studio asks for them when the engine is picked. and after the
//! first build they open from optimised copies in the worker's cache folder in about half that
//! (`load`; never next to the exports).

use std::path::Path;
use std::sync::Arc;

use effectcraft_ml_protocol::{ENHANCE_ENGINES, ENHANCE_MIN_SECONDS, EnhanceParams, EnhanceReply, ErrorKind};

use super::clearvoice::{self, SE_FEATS, SR_MELS};
use super::sidon::{self, FEATS, HIDDEN};
use super::{Audio, read_wav, resample, write_wav_f32};
use crate::engine::{Engine, Job, JobError};
use crate::vision::onnx::{self, OnnxModel, Tuning};

/// ClearVoice's denoise network (`MossFormer2_SE_48K`) and restore network (`MossFormer2_SR_48K`).
pub const CV_SE: &str = "clearvoice-se";
pub const CV_SR: &str = "clearvoice-sr";
/// Sidon's encoder (w2v-BERT 2.0 + LoRA) and decoder (the vocoder).
pub const SIDON_FE: &str = "sidon-fe";
pub const SIDON_DEC: &str = "sidon-dec";
/// Every model `enhance` loads.
pub const MODEL_IDS: [&str; 4] = [CV_SE, CV_SR, SIDON_FE, SIDON_DEC];

/// What a missing model's error says (the host shows it as it is).
pub const MISSING: &str = "Speech enhancement needs its models (ClearVoice, Sidon): Help > AI Add-ons";

/// The video memory a job is planned to take until the cost table has measured its peak
/// ([`first_need`]): the dip of the free memory from a clean worker (GPU 0 over idle, nvidia-smi,
/// RTX 5060 Ti, 2026-10-31): ClearVoice 2.0 GB for both networks, Sidon
/// 8.8 GB at a 96 s chunk (1.2 GB of it the loaded networks; 4 GB at 60 s). About 5 % over.
pub const FIRST_NEED_CLEARVOICE: u64 = 2_100_000_000;
pub const FIRST_NEED_SIDON: u64 = 9_300_000_000;
/// Sidon's first-job need per retry level (96 / 48 s chunks): the measured 96 s
/// dip, then the 48 s one (3.16 GB over idle with both networks on the RTX 2080 Ti, the same with
/// heuristic and exhaustive cuDNN search, 2026-11-08 GPU turn), about 5 % over.
pub const SIDON_NEED: [u64; 2] = [FIRST_NEED_SIDON, 3_300_000_000];

/// How many times the clip's length each engine takes on the CPU, for the estimate
/// shown before the first step: the low-end PC's (6 cores; ClearVoice about 8× real time, Sidon
/// about 1.5×). A 16-thread CPU measured 2.8× and 0.52×.
pub const CPU_FACTOR_CLEARVOICE: f64 = 8.0;
pub const CPU_FACTOR_SIDON: f64 = 1.5;

/// "1 min 20 s", "45 s".
fn span(secs: f64) -> String {
    let s = secs.max(0.0).round() as u64;
    match (s / 60, s % 60) {
        (0, s) => format!("{s} s"),
        (m, 0) => format!("{m} min"),
        (m, s) => format!("{m} min {s} s"),
    }
}

/// The progress line of `enhance` on the CPU (warn, don't refuse): before the first
/// step an estimate from the clip's `seconds` and the engine's CPU factor, then the time left at
/// the pace so far (`fraction` done in `elapsed`).
pub fn cpu_progress_line(engine: &str, seconds: f64, fraction: f64, elapsed: std::time::Duration) -> String {
    let factor = if engine == "clearvoice" { CPU_FACTOR_CLEARVOICE } else { CPU_FACTOR_SIDON };
    if fraction < 0.05 || elapsed.as_secs_f64() < 1.0 {
        return format!("Enhancing on the CPU (slow): up to about {} for this {} clip", span(seconds * factor), span(seconds));
    }
    let left = elapsed.as_secs_f64() * (1.0 - fraction.min(1.0)) / fraction;
    format!("Enhancing on the CPU (slow): about {} left", span(left))
}

/// The first Sidon level whose need fits `room` (the bytes a job may take,
/// [`Engine::job_vram`]); the shortest chunk when none does.
pub fn budget_level(room: u64) -> u8 {
    (0..=sidon::LEVELS).find(|l| SIDON_NEED.get(usize::from(*l)).is_some_and(|n| *n <= room)).unwrap_or(sidon::LEVELS)
}

/// The session options of model `id`. Restore: TF32. Sidon: the shrinking arena. Denoise: the
/// defaults (TF32 makes no difference to it).
pub fn tuning(id: &str) -> Tuning {
    match id {
        CV_SR => Tuning { tf32: true, ..Tuning::default() },
        SIDON_FE | SIDON_DEC => onnx::FRAME_ARENA,
        _ => Tuning::default(),
    }
}

/// The engine `p` asks for (`sidon` when absent).
pub fn engine_of(p: &EnhanceParams) -> Result<&str, JobError> {
    let name = p.engine.as_deref().map(str::trim).filter(|e| !e.is_empty()).unwrap_or("sidon");
    if ENHANCE_ENGINES.contains(&name) {
        Ok(name)
    } else {
        Err(JobError::bad_request(format!("unknown engine \"{name}\" (known: {})", ENHANCE_ENGINES.join(", "))))
    }
}

/// The registry ids a request loads (those the registry has), for admission and the cost table
/// ([`crate::plan::plan`]).
pub fn planned(registry: &crate::models::Registry, p: &EnhanceParams) -> Vec<String> {
    let ids: &[&str] = match engine_of(p) {
        Ok("clearvoice") => match (p.denoise.unwrap_or(true), p.restore.unwrap_or(true)) {
            (true, true) => &[CV_SE, CV_SR],
            (true, false) => &[CV_SE],
            (false, true) => &[CV_SR],
            (false, false) => &[],
        },
        Ok(_) => &[SIDON_FE, SIDON_DEC],
        Err(_) => &[],
    };
    ids.iter().filter(|id| registry.get(id).is_some()).map(|id| (*id).to_string()).collect()
}

/// The video memory a job running `models` is planned to take beside `need` (the plan's,
/// [`Engine::planned_need`]): at least the first-job floor while the cost table has no peak for
/// it; the measured one after (the review fix: the first job plans its dip, not the file size).
/// Sidon's floor is that of the level the job starts at ([`Engine::start_level`]).
pub fn first_need(engine: &Engine, models: &[String], bucket: crate::memory::Bucket, need: u64) -> u64 {
    if models.is_empty() || engine.peak_measured(models, bucket) {
        return need;
    }
    let floor = if models.iter().any(|m| m == SIDON_FE) {
        let level = engine.start_level("enhance", &crate::costs::job_key(models), bucket);
        SIDON_NEED.get(usize::from(level)).copied().unwrap_or(FIRST_NEED_SIDON)
    } else {
        FIRST_NEED_CLEARVOICE
    };
    need.max(floor)
}

/// ClearVoice opens through an optimised copy of its export (`onnx::load_with_copy`):
/// its sessions took 7.1 / 7.6 s to build from the exports (9605 / 10324 nodes after
/// optimising; 8.5 / 12.8 s on a busier run), 2.9 / 5.1 s from the copies; a cold 2 s job
/// 8.7 s instead of 16-17 s for the two sessions alone.
fn load(engine: &Engine, id: &str) -> Result<Arc<OnnxModel>, JobError> {
    let open = if matches!(id, CV_SE | CV_SR) { onnx::load_with_copy } else { onnx::load_with };
    open(engine, id, tuning(id)).map_err(|e| match e {
        // Not in the registry or not installed.
        JobError::Failed(ErrorKind::BadRequest | ErrorKind::MissingModel, why) if why.contains(id) => JobError::missing_model(format!("{MISSING} ({why})")),
        e => e,
    })
}

/// `preload`'s claim on the enhancers' networks: they open with their own session options.
pub(crate) fn preload_id(engine: &Engine, _job: &Job, id: &str) -> Option<Result<(), JobError>> {
    MODEL_IDS.contains(&id).then(|| load(engine, id).map(|_| ()))
}

fn first(outs: Vec<(String, Vec<usize>, Vec<f32>)>, id: &str) -> Result<Vec<f32>, JobError> {
    outs.into_iter().next().map(|o| o.2).ok_or_else(|| JobError::internal(format!("{id}: no output")))
}

/// ClearVoice's networks in ONNX Runtime (only those the stages need). and Voice
/// Isolation Best's second stage (`separate_best`).
pub(crate) struct ClearNets {
    se: Option<Arc<OnnxModel>>,
    sr: Option<Arc<OnnxModel>>,
}

impl ClearNets {
    pub(crate) fn load(engine: &Engine, denoise: bool, restore: bool) -> Result<ClearNets, JobError> {
        Ok(ClearNets { se: denoise.then(|| load(engine, CV_SE)).transpose()?, sr: restore.then(|| load(engine, CV_SR)).transpose()? })
    }

    fn provider(&self) -> &'static str {
        self.se.as_ref().or(self.sr.as_ref()).map_or("cpu", |m| m.provider)
    }
}

impl clearvoice::Networks for ClearNets {
    fn mask(&self, feats: &[f32], frames: usize) -> Result<Vec<f32>, JobError> {
        let m = self.se.as_ref().ok_or_else(|| JobError::internal("denoise without its network"))?;
        first(m.run_outputs(&[("feats", feats, vec![1, frames, SE_FEATS])], &[])?, &m.id)
    }

    fn restore(&self, mel: &[f32], frames: usize) -> Result<Vec<f32>, JobError> {
        let m = self.sr.as_ref().ok_or_else(|| JobError::internal("restore without its network"))?;
        first(m.run_outputs(&[("mel", mel, vec![1, SR_MELS, frames])], &[])?, &m.id)
    }
}

/// Sidon's networks in ONNX Runtime.
struct SidonNets {
    fe: Arc<OnnxModel>,
    dec: Arc<OnnxModel>,
}

impl sidon::Networks for SidonNets {
    fn encode(&self, feats: &[f32], frames: usize) -> Result<Vec<f32>, JobError> {
        first(self.fe.run_outputs(&[("feats", feats, vec![1, frames, FEATS])], &[])?, &self.fe.id)
    }

    fn decode(&self, hidden: &[f32], frames: usize) -> Result<Vec<f32>, JobError> {
        first(self.dec.run_outputs(&[("hidden", hidden, vec![1, HIDDEN, frames])], &[])?, &self.dec.id)
    }
}

/// Run `enhance`.
pub fn enhance(engine: &Engine, job: &Job, p: &EnhanceParams) -> Result<EnhanceReply, JobError> {
    let name = engine_of(p)?;
    let audio = read_wav(Path::new(&p.input)).map_err(JobError::bad_request)?;
    check_length(&audio)?;
    // On the CPU the lines say so, with an estimate and then the time left.
    let cpu = !engine.device.ort.cuda;
    let seconds = audio.frames() as f64 / f64::from(audio.rate.max(1));
    let t0 = std::time::Instant::now();
    job.progress(0.0, &if cpu { cpu_progress_line(name, seconds, 0.0, std::time::Duration::ZERO) } else { "Starting".to_string() });
    let mut progress = |fraction: f64| {
        if cpu {
            job.progress(fraction, &cpu_progress_line(name, seconds, fraction, t0.elapsed()));
        } else {
            job.progress(fraction, "Enhancing");
        }
        job.checkpoint()
    };
    // A share of a split run is Sidon's only (ClearVoice is time-seeded).
    if p.chunks.is_some() && name == "clearvoice" {
        return Err(JobError::bad_request("only Sidon runs in shares"));
    }
    let mut part_of: Option<(u64, u32)> = None;
    let (y, stages, device) = if name == "clearvoice" {
        let (denoise, restore) = (p.denoise.unwrap_or(true), p.restore.unwrap_or(true));
        let nets = ClearNets::load(engine, denoise, restore)?;
        let seed = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0x2730, |d| d.as_nanos() as u64);
        let y = run_clearvoice(&audio, &nets, denoise, restore, seed, &mut progress)?;
        let stages = [(denoise, "denoise"), (restore, "restore")].into_iter().filter(|s| s.0).map(|s| s.1.to_string()).collect();
        (y, stages, nets.provider())
    } else {
        let nets = SidonNets { fe: load(engine, SIDON_FE)?, dec: load(engine, SIDON_DEC)? };
        let device = nets.fe.provider;
        // The retry level's chunk (96 s unless a small card's room or an earlier
        // out-of-memory asked for less).
        let chunk = sidon::chunk_at(job.level());
        if chunk < sidon::CHUNK {
            log::info!("sidon: {} s chunks (this card's video memory)", chunk / sidon::IN_RATE as usize);
        }
        // One card's share on the grid the split chose.
        let y = match p.chunks {
            Some([from, to]) => {
                let chunk = p.chunk.map_or(chunk, |c| c as usize);
                let part =
                    sidon::enhance_part(&audio.mono(), audio.rate, &nets, sidon::Framing::Aligned, chunk, Some(from as usize..to as usize), &mut progress)?;
                part_of = Some((part.n_out as u64, u32::try_from(part.chunks).unwrap_or(u32::MAX)));
                part.samples
            }
            None => run_sidon_chunked(&audio, &nets, chunk, &mut progress)?,
        };
        (y, vec!["sidon".to_string()], device)
    };
    job.check()?;
    if y.iter().any(|v| !v.is_finite()) {
        return Err(JobError::internal("the enhanced audio has invalid samples"));
    }
    write_wav_f32(Path::new(&p.output), &y, clearvoice::RATE).map_err(JobError::internal)?;
    job.progress(1.0, "Done");
    Ok(EnhanceReply {
        output: p.output.clone(),
        seconds: y.len() as f64 / f64::from(clearvoice::RATE),
        rate: clearvoice::RATE,
        engine: name.to_string(),
        stages,
        device: device.to_string(),
        n_out: part_of.map(|p| p.0),
        chunk_count: part_of.map(|p| p.1),
    })
}

/// `bad_request` for a clip under [`ENHANCE_MIN_SECONDS`].
pub fn check_length(audio: &Audio) -> Result<(), JobError> {
    let seconds = audio.frames() as f64 / f64::from(audio.rate.max(1));
    if audio.rate == 0 || seconds < ENHANCE_MIN_SECONDS {
        return Err(JobError::bad_request(format!("the clip is too short to enhance ({seconds:.2} s; at least {ENHANCE_MIN_SECONDS:.2} s)")));
    }
    Ok(())
}

/// ClearVoice's chain on `audio` (channels averaged, resampled to 48 kHz).
pub fn run_clearvoice(
    audio: &Audio,
    nets: &dyn clearvoice::Networks,
    denoise: bool,
    restore: bool,
    seed: u64,
    progress: &mut dyn FnMut(f64) -> Result<(), JobError>,
) -> Result<Vec<f32>, JobError> {
    check_length(audio)?;
    let mono = audio.mono();
    let x = if audio.rate == clearvoice::RATE { mono } else { resample(&mono, audio.rate, clearvoice::RATE) };
    clearvoice::enhance(&x, nets, denoise, restore, Some(seed), progress)
}

/// Sidon on `audio` (channels averaged): 48 kHz, in step with the input.
pub fn run_sidon(audio: &Audio, nets: &dyn sidon::Networks, progress: &mut dyn FnMut(f64) -> Result<(), JobError>) -> Result<Vec<f32>, JobError> {
    run_sidon_chunked(audio, nets, sidon::CHUNK, progress)
}

/// [`run_sidon`] in passes of `chunk` samples at 16 kHz ([`sidon::chunk_at`]).
pub fn run_sidon_chunked(
    audio: &Audio,
    nets: &dyn sidon::Networks,
    chunk: usize,
    progress: &mut dyn FnMut(f64) -> Result<(), JobError>,
) -> Result<Vec<f32>, JobError> {
    check_length(audio)?;
    sidon::enhance_chunked(&audio.mono(), audio.rate, nets, sidon::Framing::Aligned, chunk, progress)
}

#[cfg(test)]
#[path = "enhance_tests.rs"]
mod tests;

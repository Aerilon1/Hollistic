//! `separate {model: "htdemucs"}`:
//! Voice Isolation's Best mode. The separation network ([`super::demucs`]) pulls the voice out of
//! music and effects; with `mode: "best"` DeepFilterNet3 ([`super::separate::separate_with`]) then
//! cleans the noise left in it.
//!
//! Best's second stage is ClearVoice's MossFormer2 SE 48K denoiser ([`clean_with`],
//! [`super::clearvoice`]) instead of DeepFilterNet3 (in the A/B it beat network + DFN3 on
//! every material). It runs per distinct input channel (channels with the same samples run once,
//! on their voices' mean) at 48 kHz, its dither seeded with [`BEST_SEED`] (the enhancer's `enhance`
//! seeds from the clock), so the same chunk renders the same voice. Its export is checked before
//! the network runs and loaded only after the network is released (never beside it); a missing
//! one fails with [`clearvoice_hint`], never with DFN3's voice. The paragraph below describes the
//! network's pass; read "the second stage" for "DFN3".
//!
//! Each channel is resampled to 44.1 kHz; channels go through the network in pairs (a mono
//! input, or an odd last channel, is sent as both channels of a pair and the two voices averaged);
//! the voice is resampled back to the input's rate before the DFN3 pass (which resamples to its
//! own 48 kHz only when the input isn't at it). Progress is reported per segment, and each report
//! is a checkpoint, so a cancel stops within one segment.
//!
//! The network is loaded for the job and unloaded once its pass is done, unless it is pinned
//! (it never sits beside DFN3 or the next job's models). The export has no
//! download source (handoff ruling 12): a missing file answers `missing_model` with "install the
//! model file at …"; its registry row (size and SHA-256) comes with the export.

use std::path::PathBuf;
use std::sync::{Arc, Mutex, PoisonError};

use effectcraft_ml_protocol::ErrorKind;

use super::clearvoice;
use super::demucs::{self, BINS, Branches, INPUT_MIX, INPUT_SPEC, MODEL_FILE, MODEL_ID, Network, OUTPUT_SPEC, OUTPUT_TIME};
use super::enhance::{CV_SE, ClearNets};
use super::{Audio, resample};
use crate::engine::{Engine, JobError};
use crate::models::{Dirs, Registry, relative_path};
use crate::vision::onnx::{self, OnnxModel};

/// What a missing separation model's error starts with.
/// Music runs the same network, so its missing model names Music too.
pub const MISSING_BEST: &str = "Voice Isolation Best and Music need their separation model";
/// The share of the progress the network's pass takes when the second stage follows.
const NET_SHARE: f64 = 0.75;
/// What a missing ClearVoice denoise export's error starts with (Best's).
pub const MISSING_CLEARVOICE: &str = "Voice Isolation Best needs ClearVoice's denoise model";
/// The seed of ClearVoice's dither in Best (fixed: a chunk renders the same voice
/// every time; the training-time dither itself stays on).
pub const BEST_SEED: u64 = 0x2326;
/// The shortest input ClearVoice gets (48 kHz samples): shorter voices are padded
/// with silence to it and cut back (the enhancer refuses clips under `ENHANCE_MIN_SECONDS`: they
/// come back silent or fail inside the networks).
pub const CLEAN_MIN: usize = (effectcraft_ml_protocol::ENHANCE_MIN_SECONDS * clearvoice::RATE as f64) as usize;

/// Where ClearVoice's denoise export goes, as Best's error says it.
pub fn clearvoice_hint(registry: &Registry, dirs: &Dirs) -> String {
    let builtin = Registry::builtin();
    let path = match registry.get(CV_SE).or_else(|| builtin.get(CV_SE)) {
        Some(spec) => dirs.path(spec),
        None => Err(format!("{CV_SE} has no registry row")),
    };
    match path {
        Ok(p) => format!("{MISSING_CLEARVOICE}: install the model file at {}", p.display()),
        // In plain words (the detail in the log).
        Err(e) => {
            log::info!("{MISSING_CLEARVOICE} ({CV_SE}): {e}");
            format!("{MISSING_CLEARVOICE}, and no folder for AI models is chosen yet: choose one in Help > AI Add-ons (Change folder…)")
        }
    }
}

/// Where the export goes, as the error says it.
pub fn install_hint(registry: &Registry, dirs: &Dirs) -> String {
    let path: Result<PathBuf, String> = match registry.get(MODEL_ID) {
        Some(spec) => dirs.path(spec),
        None => match (dirs.models.as_deref(), relative_path(MODEL_FILE)) {
            (Some(d), Some(rel)) => Ok(d.join(rel)),
            _ => Err("no models folder is chosen yet".into()),
        },
    };
    match path {
        Ok(p) => format!("{MISSING_BEST}: install the model file at {}", p.display()),
        // In plain words (was "(htdemucs…onnx): no models folder is set (--models-dir / …)").
        Err(e) => {
            log::info!("{MISSING_BEST} ({MODEL_FILE}): {e}");
            format!("{MISSING_BEST}, and no folder for AI models is chosen yet: choose one in Help > AI Add-ons (Change folder…)")
        }
    }
}

/// The registry ids a Best request loads (those the registry has), for admission and the cost
/// table ([`crate::plan::plan`]).
/// Best's second model is ClearVoice's denoiser (was DFN3's three graphs).
pub fn planned(registry: &Registry, best: bool) -> Vec<String> {
    let second: &[&str] = if best { &[CV_SE] } else { &[] };
    std::iter::once(MODEL_ID).chain(second.iter().copied()).filter(|id| registry.get(id).is_some()).map(str::to_string).collect()
}

/// The video memory a separation job is planned to take until the cost
/// table has measured its peak ([`crate::plan::plan`]): one 7.8 s segment through the fp32 export
/// dipped the free memory by 6.06 GB (the network alone) and 6.76 GB (Best, with DFN3) from a clean
/// worker (`vision::tests_memory::measure_voice_isolation`, RTX 5060 Ti, 2026-10-31), while the
/// file's estimate plans about 0.9 / 2.5 GB: a first job beside idle models took the editor's
/// reserve or ran out of video memory. The table resets with every registry change, so this is
/// every install's first job, not only the machine's. About 5 % over the measured dips.
pub const FIRST_NEED: u64 = 6_400_000_000;
/// [`FIRST_NEED`] for `mode: "best"`. kept with ClearVoice as
/// the second stage: it loads only once the network is released (ClearVoice's two networks dipped
/// 2.0 GB, `enhance::FIRST_NEED_CLEARVOICE`), so the network's dip stays the peak; the cost table's
/// new key (`htdemucs-vocals` + `clearvoice-se`) measures the real one after the first job.
pub const FIRST_NEED_BEST: u64 = 7_100_000_000;

/// What a job running `models` (`planned`) is planned to take beside
/// `need` (the plan's, [`Engine::planned_need`]): at least [`FIRST_NEED`] / [`FIRST_NEED_BEST`]
/// while the cost table has no peak for it; the measured one after.
pub fn first_need(engine: &Engine, models: &[String], bucket: crate::memory::Bucket, best: bool, need: u64) -> u64 {
    if !models.iter().any(|m| m == MODEL_ID) || engine.peak_measured(models, bucket) {
        return need;
    }
    need.max(if best { FIRST_NEED_BEST } else { FIRST_NEED })
}

/// What a request that fell back to Fast says ([`falls_back`]).
pub const FELL_BACK: &str = "Voice Isolation used Fast: Best needs more graphics memory than this card has";

/// Whether a job planned to take `need` fits a card that gives one job `room` bytes
/// (`None`: no GPU reading, the network runs where it can).
pub fn fits(room: Option<u64>, need: u64) -> bool {
    room.is_none_or(|r| need <= r)
}

/// Whether a Best (`best`) or Music request runs Fast (DFN3) instead: the card can't give
/// the separation network's job the memory it is planned to take. On a 6 GB card one job gets
/// about 4.6 GB while Best's first job plans 7.1 GB: it was admitted anyway and ran out of video
/// memory, or waited. A measured peak that fits (the cost table) lets the network run.
pub fn falls_back(engine: &Engine, best: bool) -> bool {
    let models = planned(&engine.registry, best);
    if !models.iter().any(|m| m == MODEL_ID) {
        // Not installed: the job fails with where to get it.
        return false;
    }
    let bucket = crate::memory::Bucket::One;
    let need = first_need(engine, &models, bucket, best, engine.planned_need(&models, bucket));
    !fits(engine.job_vram(), need)
}

/// Whether the separation network may stay loaded after its pass, for the next chunk of the
/// same file (each chunk is a request: it was loaded again for every ~27 s, about 1.8 s each):
/// only when the job's room holds it beside Best's second stage, so it never crowds the denoiser.
pub fn keep_network(room: Option<u64>, best: bool) -> bool {
    let need = if best { FIRST_NEED + super::enhance::FIRST_NEED_CLEARVOICE } else { FIRST_NEED };
    room.is_some_and(|r| need <= r)
}

/// What loads Best's second stage (called once the network is released).
pub type LoadCleaner<'a> = &'a mut dyn FnMut() -> Result<Box<dyn clearvoice::Networks>, JobError>;

/// Run a Best request on `audio`: the voice, interleaved like it.
/// `best`: then ClearVoice's denoiser (DFN3's `atten_limit_db` no longer applies).
pub fn run(engine: &Engine, audio: &Audio, best: bool, progress: &mut dyn FnMut(f64) -> Result<(), JobError>) -> Result<Vec<f32>, JobError> {
    // ClearVoice's export must be there before minutes of work (it loads after the network).
    if best {
        engine.require(CV_SE).map_err(|e| missing_clearvoice(engine, e))?;
    }
    let sep = OrtSeparator::load(engine)?;
    let mut load = || -> Result<Box<dyn clearvoice::Networks>, JobError> {
        let nets = ClearNets::load(engine, true, false).map_err(|e| missing_clearvoice(engine, e))?;
        Ok(Box::new(nets))
    };
    let cleaner: Option<LoadCleaner> = if best { Some(&mut load) } else { None };
    // Kept loaded for the next chunk when the card has room for it beside the denoiser.
    let keep = keep_network(engine.job_vram(), best);
    with(audio, &sep, cleaner, progress, &mut || {
        sep.release();
        if !keep {
            engine.unload_with(Some(&[MODEL_ID.to_string()]), false);
        }
    })
}

/// ClearVoice's denoise export not in the registry or not installed: where it goes.
fn missing_clearvoice(engine: &Engine, e: JobError) -> JobError {
    match e {
        JobError::Failed(ErrorKind::BadRequest | ErrorKind::MissingModel, why) if why.contains(CV_SE) => {
            JobError::missing_model(clearvoice_hint(&engine.registry, &engine.dirs))
        }
        e => e,
    }
}

fn missing(engine: &Engine, e: JobError) -> JobError {
    match e {
        // Not in the registry (the export's row comes with it) or not installed.
        JobError::Failed(ErrorKind::BadRequest | ErrorKind::MissingModel, why) if why.contains(MODEL_ID) => {
            JobError::missing_model(install_hint(&engine.registry, &engine.dirs))
        }
        e => e,
    }
}

/// The voice of `audio` through `net`; `after_net` runs once the network's pass is done (the
/// unload). `progress(0 … 1)` per segment and per second-stage window. with
/// `cleaner` (Best), its networks are loaded after `after_net` and ClearVoice's denoiser cleans the
/// voice ([`clean_with`]; DFN3 before).
pub fn with(
    audio: &Audio,
    net: &dyn Network,
    cleaner: Option<LoadCleaner>,
    progress: &mut dyn FnMut(f64) -> Result<(), JobError>,
    after_net: &mut dyn FnMut(),
) -> Result<Vec<f32>, JobError> {
    let ch = usize::from(audio.channels.max(1));
    let frames = audio.frames();
    let rate = audio.rate.max(1);
    let to_model = |c: usize| -> Vec<f32> {
        let x: Vec<f32> = audio.samples.iter().skip(c).step_by(ch).copied().collect();
        if rate == demucs::SR { x } else { resample(&x, rate, demucs::SR) }
    };
    let share = if cleaner.is_some() { NET_SHARE } else { 1.0 };
    let pairs = ch.div_ceil(2);
    let mut voices: Vec<Vec<f32>> = Vec::with_capacity(ch);
    for p in 0..pairs {
        let a = to_model(2 * p);
        let b = (2 * p + 1 < ch).then(|| to_model(2 * p + 1));
        let single = b.is_none();
        let pair = vec![a.clone(), b.unwrap_or(a)];
        let base = p as f64;
        let v = demucs::voice(&pair, net, &mut |d, t| progress(share * (base + d as f64 / t.max(1) as f64) / pairs as f64))?;
        let mut v = v.into_iter();
        let (l, r) = (v.next().unwrap_or_default(), v.next().unwrap_or_default());
        if single {
            voices.push(l.iter().zip(&r).map(|(x, y)| 0.5 * (x + y)).collect());
        } else {
            voices.push(l);
            voices.push(r);
        }
    }
    after_net();
    let mut out = vec![0f32; frames * ch];
    for (c, v) in voices.into_iter().enumerate().take(ch) {
        let mut y = if rate == demucs::SR { v } else { resample(&v, demucs::SR, rate) };
        y.resize(frames, 0.0);
        for (i, s) in y.iter().enumerate() {
            if let Some(o) = out.get_mut(i * ch + c) {
                *o = *s;
            }
        }
    }
    let Some(load) = cleaner else {
        progress(1.0)?;
        return Ok(out);
    };
    let nets = load()?;
    let voice = Audio { rate, channels: audio.channels.max(1), samples: out };
    clean_with(&voice, &super::separate::firsts(audio), nets.as_ref(), &mut |f| progress(share + (1.0 - share) * f))
}

/// Best's second stage: ClearVoice's denoiser (dither seeded with [`BEST_SEED`]) on
/// `voice` (interleaved, its rate and length), at 48 kHz. Channels whose input was the same
/// (`firsts`, [`super::separate::firsts`] of the input) run once, on the mean of their voices, and
/// get the same result; a voice under [`CLEAN_MIN`] is padded with silence and cut back.
/// `progress(0 … 1)` per window.
pub fn clean_with(
    voice: &Audio,
    firsts: &[usize],
    nets: &dyn clearvoice::Networks,
    progress: &mut dyn FnMut(f64) -> Result<(), JobError>,
) -> Result<Vec<f32>, JobError> {
    let ch = usize::from(voice.channels.max(1));
    let frames = voice.frames();
    let rate = voice.rate.max(1);
    let first = |c: usize| firsts.get(c).copied().unwrap_or(c);
    let runs = (0..ch).filter(|c| first(*c) == *c).count().max(1) as f64;
    let mut out = vec![0f32; frames * ch];
    let mut done = 0.0;
    for c in (0..ch).filter(|c| first(*c) == *c) {
        let group: Vec<usize> = (0..ch).filter(|d| first(*d) == c).collect();
        let n = group.len().max(1) as f32;
        let x: Vec<f32> = (0..frames).map(|i| group.iter().map(|d| voice.samples.get(i * ch + d).copied().unwrap_or(0.0)).sum::<f32>() / n).collect();
        let mut x48 = if rate == clearvoice::RATE { x } else { resample(&x, rate, clearvoice::RATE) };
        let len48 = x48.len();
        if len48 < CLEAN_MIN {
            x48.resize(CLEAN_MIN, 0.0);
        }
        let base = done;
        let mut y48 = clearvoice::enhance(&x48, nets, true, false, Some(BEST_SEED), &mut |f| progress((base + f) / runs))?;
        y48.truncate(len48);
        let mut y = if rate == clearvoice::RATE { y48 } else { resample(&y48, clearvoice::RATE, rate) };
        y.resize(frames, 0.0);
        for d in &group {
            for (i, s) in y.iter().enumerate() {
                if let Some(o) = out.get_mut(i * ch + d) {
                    *o = *s;
                }
            }
        }
        done += 1.0;
    }
    progress(1.0)?;
    Ok(out)
}

/// The export in ONNX Runtime (released when its pass is done).
struct OrtSeparator(Mutex<Option<Arc<OnnxModel>>>);

impl OrtSeparator {
    fn load(engine: &Engine) -> Result<OrtSeparator, JobError> {
        let m = onnx::load(engine, MODEL_ID).map_err(|e| missing(engine, e))?;
        Ok(OrtSeparator(Mutex::new(Some(m))))
    }

    fn release(&self) {
        self.0.lock().unwrap_or_else(PoisonError::into_inner).take();
    }
}

impl Network for OrtSeparator {
    fn run(&self, mix: &[f32], z: &[f32], channels: usize, length: usize, frames: usize) -> Result<Branches, JobError> {
        let model = self.0.lock().unwrap_or_else(PoisonError::into_inner).clone().ok_or_else(|| JobError::internal(format!("{MODEL_ID}: already released")))?;
        let id = &model.id;
        let mut outs = model.run_outputs(&[(INPUT_MIX, mix, vec![1, channels, length]), (INPUT_SPEC, z, vec![1, 2 * channels, BINS, frames])], &[])?;
        let mut get = |name: &str| -> Result<(Vec<usize>, Vec<f32>), JobError> {
            let i = outs.iter().position(|o| o.0 == name).ok_or_else(|| JobError::internal(format!("{id}: no output {name}")))?;
            let o = outs.swap_remove(i);
            Ok((o.1, o.2))
        };
        let (time_shape, time) = get(OUTPUT_TIME)?;
        let (_, spec) = get(OUTPUT_SPEC)?;
        let stems = time_shape.get(1).copied().unwrap_or(1);
        Ok(Branches { stems, time, spec })
    }
}

#[cfg(test)]
#[path = "separate_best_tests.rs"]
mod tests;

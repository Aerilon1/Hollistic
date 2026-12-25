//! The neural voice detector: the Silero VAD (v5, MIT; Silero Team, 2024), an
//! ONNX model run through ONNX Runtime, in place of [`super::vad`]'s energy detector, so music
//! and noise don't count as speech (the energy detector keeps them, and Whisper writes words
//! over them).
//!
//! The model reads 16 kHz audio in 32 ms windows (512 samples, after the previous window's last
//! 64 as context) and carries a recurrent state (`2 × 1 × 128`) from window to window; each
//! window gets a speech probability. The probabilities become speech regions as the reference's
//! `get_speech_timestamps` makes them (hysteresis: speech starts at 0.5, ends below 0.35 after
//! the minimum silence), then the same [`VadOptions`] as the energy detector apply (300 ms
//! minimum silence, 200 ms padding): [`regions`] returns the region list
//! [`super::vad::speech_regions`] returns, so the chunk map and the rounds take it unchanged.
//!
//! The model is registry id [`MODEL_ID`] under the models folder, downloaded only when the user
//! asks for it. Missing (or failing to load or run), [`regions`] says so and the energy detector
//! is used, with a log line. The session runs on the CPU, one thread: the network is tiny and is
//! run once per 32 ms window, where a GPU's launch cost per run is larger than the work.

use std::path::PathBuf;
use std::sync::{Arc, Mutex, PoisonError};

use crate::engine::{Engine, Job, JobError};
use crate::vision::onnx::{self, OnnxModel, Tuning};

use super::vad::VadOptions;

/// Registry id of the model file.
pub const MODEL_ID: &str = "silero-vad";
/// Samples per window at 16 kHz.
pub const WINDOW: usize = 512;
/// Samples of the previous window the model sees first.
const CONTEXT: usize = 64;
/// The recurrent state's size (`2 × batch 1 × 128`).
const STATE: usize = 2 * 128;
/// Speech starts at this probability…
pub const THRESHOLD: f32 = 0.5;
/// …and ends below this one.
pub const NEG_THRESHOLD: f32 = THRESHOLD - 0.15;
const RATE: usize = 16_000;

/// The session, once opened (with the file it was opened from).
static SESSION: Mutex<Option<(PathBuf, Arc<OnnxModel>)>> = Mutex::new(None);

/// Load the model (CPU, one thread). `missing_model` when it isn't downloaded.
///
/// Kept here, not in the engine's model table: a model the engine loads during a job joins the
/// job's cost key (`costs::job_key`), so Whisper's measured batch peaks would be kept under
/// `silero-vad+whisper-…` while the batch planner reads them under Whisper's own id (and never
/// found them). The session is a few MB of host memory and is never on the GPU.
pub fn load(engine: &Engine) -> Result<Arc<OnnxModel>, JobError> {
    let (_, path) = engine.require(MODEL_ID)?;
    if !engine.device.has_ort() {
        let why = engine.device.ort.error.clone().unwrap_or_else(|| "ONNX Runtime is not loaded".into());
        return Err(JobError::internal(format!("the voice detector needs ONNX Runtime: {why}")));
    }
    let mut held = SESSION.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some((p, m)) = held.as_ref()
        && *p == path
    {
        return Ok(m.clone());
    }
    let tuning = Tuning { intra_threads: 1, ..Tuning::default() };
    let m = Arc::new(onnx::open_with(MODEL_ID, &path, false, tuning)?);
    log::info!("{MODEL_ID}: ONNX session on the CPU ({}, inputs {:?}, outputs {:?})", path.display(), m.inputs, m.outputs);
    *held = Some((path, m.clone()));
    Ok(m)
}

/// The model's inputs and outputs by name (v5: `input`, `state`, `sr` → `output`, `stateN`).
struct Ports {
    input: String,
    state: String,
    /// The sample-rate input and its shape (absent in a 16 kHz-only export).
    sr: Option<(String, Vec<usize>)>,
    prob: usize,
    state_out: usize,
}

fn ports(m: &OnnxModel) -> Result<Ports, JobError> {
    let find = |name: &str| m.inputs.iter().find(|i| i.name == name);
    let input = find("input").or(m.inputs.first()).map(|i| i.name.clone()).ok_or_else(|| JobError::internal("voice detector: no inputs"))?;
    let state = find("state")
        .or_else(|| m.inputs.iter().find(|i| i.dims.len() == 3))
        .map(|i| i.name.clone())
        .ok_or_else(|| JobError::internal(format!("voice detector: no state input (inputs {:?})", m.inputs)))?;
    let sr = find("sr").map(|i| (i.name.clone(), i.dims.iter().map(|d| (*d).max(1) as usize).collect()));
    let out = |name: &str, or: usize| m.outputs.iter().position(|o| o == name).unwrap_or(or);
    let (prob, state_out) = (out("output", 0), out("stateN", 1));
    if m.outputs.len() < 2 {
        return Err(JobError::internal(format!("voice detector: expected a probability and a state output, got {:?}", m.outputs)));
    }
    Ok(Ports { input, state, sr, prob, state_out })
}

/// The speech probability of each 512-sample window of 16 kHz `x` (the last one zero-padded).
pub fn probabilities(m: &OnnxModel, x: &[f32], job: &Job) -> Result<Vec<f32>, JobError> {
    let p = ports(m)?;
    let mut state = vec![0f32; STATE];
    let mut frame = vec![0f32; CONTEXT + WINDOW];
    let rate = [RATE as i64];
    let mut out = Vec::with_capacity(x.len().div_ceil(WINDOW));
    for (i, chunk) in x.chunks(WINDOW).enumerate() {
        if i % 512 == 0 {
            job.check()?;
        }
        // The context is the end of the previous frame.
        frame.copy_within(WINDOW.., 0);
        let fresh = frame.get_mut(CONTEXT..).unwrap_or(&mut []);
        fresh.fill(0.0);
        for (f, s) in fresh.iter_mut().zip(chunk) {
            *f = *s;
        }
        let floats = [(p.input.as_str(), frame.as_slice(), vec![1, CONTEXT + WINDOW]), (p.state.as_str(), state.as_slice(), vec![2, 1, 128])];
        let ints: Vec<(&str, &[i64], Vec<usize>)> = p.sr.iter().map(|(n, shape)| (n.as_str(), &rate[..], shape.clone())).collect();
        let outs = m.run_outputs(&floats, &ints)?;
        let prob = outs.get(p.prob).and_then(|o| o.2.first().copied()).ok_or_else(|| JobError::internal("voice detector: no probability"))?;
        match outs.get(p.state_out) {
            Some(o) if o.2.len() == STATE => state.copy_from_slice(&o.2),
            _ => return Err(JobError::internal("voice detector: the state output has the wrong size")),
        }
        out.push(prob);
    }
    Ok(out)
}

/// Speech regions (sample ranges of audio `len` samples long: sorted, padded, not overlapping)
/// from window probabilities `probs` (one per [`WINDOW`] samples): the reference's
/// `get_speech_timestamps` with `o`'s minimum silence, minimum speech and padding.
pub fn regions_from(probs: &[f32], len: usize, o: &VadOptions) -> Vec<(usize, usize)> {
    let secs = |s: f64| (s.max(0.0) * RATE as f64).round() as usize;
    let (min_silence, min_speech, pad) = (secs(o.min_silence), secs(o.min_speech), secs(o.pad));
    let mut speech: Vec<(usize, usize)> = Vec::new();
    let mut start: Option<usize> = None;
    let mut temp_end: Option<usize> = None;
    for (i, p) in probs.iter().enumerate() {
        let at = WINDOW * i;
        if *p >= THRESHOLD {
            temp_end = None;
            if start.is_none() {
                start = Some(at);
            }
            continue;
        }
        if *p < NEG_THRESHOLD
            && let Some(s) = start
        {
            let end = *temp_end.get_or_insert(at);
            if at - end < min_silence {
                continue;
            }
            if end.saturating_sub(s) > min_speech {
                speech.push((s, end));
            }
            start = None;
            temp_end = None;
        }
    }
    if let Some(s) = start
        && len.saturating_sub(s) > min_speech
    {
        speech.push((s, len));
    }
    // Padding: half of a short gap to each side, else `pad`.
    let n = speech.len();
    for i in 0..n {
        if i == 0
            && let Some(first) = speech.first_mut()
        {
            first.0 = first.0.saturating_sub(pad);
        }
        let (end, next_start) = match (speech.get(i), speech.get(i + 1)) {
            (Some(a), Some(b)) => (a.1, Some(b.0)),
            (Some(a), None) => (a.1, None),
            _ => continue,
        };
        match next_start {
            Some(ns) => {
                let silence = ns.saturating_sub(end);
                let (e, s) =
                    if silence < 2 * pad { (end + silence / 2, ns.saturating_sub(silence / 2)) } else { ((end + pad).min(len), ns.saturating_sub(pad)) };
                if let Some(a) = speech.get_mut(i) {
                    a.1 = e;
                }
                if let Some(b) = speech.get_mut(i + 1) {
                    b.0 = s;
                }
            }
            None => {
                if let Some(a) = speech.get_mut(i) {
                    a.1 = (end + pad).min(len);
                }
            }
        }
    }
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(speech.len());
    for (a, b) in speech.into_iter().map(|(a, b)| (a.min(len), b.min(len))).filter(|(a, b)| b > a) {
        match out.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => out.push((a, b)),
        }
    }
    out
}

/// The neural detector's speech regions of 16 kHz `x`, or `None` when it can't run (not
/// downloaded, no ONNX Runtime, a failed run: logged), for the energy detector to take over.
/// Only a cancel is an error.
pub fn regions(engine: &Engine, job: &Job, x: &[f32], o: &VadOptions) -> Result<Option<Vec<(usize, usize)>>, JobError> {
    let run = || -> Result<Vec<(usize, usize)>, JobError> {
        let m = load(engine)?;
        let probs = probabilities(&m, x, job)?;
        Ok(regions_from(&probs, x.len(), o))
    };
    match run() {
        Ok(r) => Ok(Some(r)),
        Err(JobError::Cancelled) => Err(JobError::Cancelled),
        Err(e) => {
            log::info!("the neural voice detector didn't run ({e}); the energy detector cuts the silences");
            Ok(None)
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

    use super::*;
    use crate::config::Config;
    use crate::speech::whisper::vad;

    /// Window probabilities: `(seconds, probability)` stretches one after another.
    fn curve(parts: &[(f64, f32)]) -> (Vec<f32>, usize) {
        let mut p = Vec::new();
        for (secs, prob) in parts {
            p.extend(std::iter::repeat_n(*prob, (secs * RATE as f64 / WINDOW as f64).round() as usize));
        }
        let len = p.len() * WINDOW;
        (p, len)
    }

    fn s(samples: usize) -> f64 {
        samples as f64 / RATE as f64
    }

    /// Speech, 10 s the model hears as music (probability near zero), speech: two regions, each
    /// padded by 200 ms, and nothing of the music bed past the padding.
    #[test]
    fn the_music_bed_is_not_speech() {
        let (p, len) = curve(&[(1.0, 0.02), (2.0, 0.93), (10.0, 0.04), (2.0, 0.9), (1.0, 0.02)]);
        let r = regions_from(&p, len, &VadOptions::default());
        assert_eq!(r.len(), 2, "{r:?}");
        let ((a0, a1), (b0, b1)) = (r[0], r[1]);
        // (Each stretch is a whole number of 32 ms windows: up to 50 ms off.)
        assert!((s(a0) - 0.8).abs() < 0.07 && (s(a1) - 3.2).abs() < 0.07, "{r:?}");
        assert!((s(b0) - 12.8).abs() < 0.07 && (s(b1) - 15.2).abs() < 0.07, "{r:?}");
        // The bed is 3.0 .. 13.0 s: at most the padding of it is kept.
        let kept: f64 = r.iter().map(|&(a, b)| (s(b).min(13.0) - s(a).max(3.0)).max(0.0)).sum();
        assert!(kept <= 0.45, "{kept} s of the music bed kept");
    }

    /// Hysteresis: a dip that stays above 0.35 doesn't end speech; a quiet stretch shorter than
    /// the minimum silence doesn't either; a longer one does; a blip shorter than the minimum
    /// speech is dropped.
    #[test]
    fn speech_ends_after_the_minimum_silence_below_the_lower_threshold() {
        let o = VadOptions::default();
        let (p, len) = curve(&[(1.0, 0.9), (1.0, 0.4), (1.0, 0.9), (0.2, 0.1), (1.0, 0.9)]);
        assert_eq!(regions_from(&p, len, &o).len(), 1, "a dip to 0.4 and 200 ms of quiet keep it one region");
        let (p, len) = curve(&[(1.0, 0.9), (1.0, 0.1), (1.0, 0.9)]);
        assert_eq!(regions_from(&p, len, &o).len(), 2);
        let (p, len) = curve(&[(1.0, 0.0), (0.032, 0.9), (1.0, 0.0)]);
        assert!(regions_from(&p, len, &VadOptions { min_speech: 0.05, ..o }).is_empty(), "a 32 ms blip isn't speech");
        // Two regions closer than twice the padding share the gap.
        let (p, len) = curve(&[(1.0, 0.9), (0.33, 0.1), (1.0, 0.9)]);
        let r = regions_from(&p, len, &o);
        assert_eq!(r.len(), 1, "{r:?}");
        assert!(regions_from(&[], 0, &o).is_empty());
    }

    /// Without the model (here: not in the registry, no models folder) the neural detector
    /// says so and the energy detector's regions are used: what the recogniser always did.
    #[test]
    fn a_missing_model_falls_back_to_the_energy_detector() {
        let (engine, _) = crate::testutil::engine(Config::default(), vec![]);
        let job = engine.register(1).unwrap();
        // 1 s of silence, 1 s of a tone, 1 s of silence.
        let mut x = vec![0f32; 3 * RATE];
        for (i, v) in x.iter_mut().enumerate().skip(RATE).take(RATE) {
            *v = 0.3 * (i as f32 * 0.07).sin();
        }
        let o = VadOptions::default();
        assert_eq!(regions(&engine, &job, &x, &o).unwrap(), None);
        assert!(load(&engine).is_err());
        let (stream, map) = vad::collect_with(&x, Some(&o), None);
        assert_eq!((stream.clone(), map.clone()), vad::collect(&x, Some(&o)));
        assert!(stream.len() < x.len() && stream.len() >= RATE, "the energy detector cut the silences: {}", stream.len());
    }

    /// `vad: false` turns both detectors off: the whole clip, whatever regions were found.
    #[test]
    fn no_vad_keeps_everything() {
        let x = vec![0.1f32; RATE];
        let (stream, map) = vad::collect_with(&x, None, Some(&[(100, 200)]));
        assert_eq!((stream.len(), map), (x.len(), vad::ChunkMap::identity(x.len())));
        // Regions given are used as they are (clamped to the clip).
        let (stream, _) = vad::collect_with(&x, Some(&VadOptions::default()), Some(&[(100, 200), (900, 99_999)]));
        assert_eq!(stream.len(), 100 + (x.len() - 900));
    }

    /// Live: the real model on speech, 10 s of a dense chord-and-noise bed, speech (plan item 3).
    /// Skips while the model isn't downloaded.
    #[test]
    #[ignore = "needs the silero-vad model and ONNX Runtime"]
    fn live_the_neural_regions_exclude_a_music_bed() {
        let Some(path) = crate::testutil::model_file(MODEL_ID) else {
            eprintln!("{MODEL_ID} is not downloaded: skipped");
            return;
        };
        let speech = crate::audio::load(&crate::testutil::testdata("speech_a.wav"), None, None).unwrap();
        let speech = speech.get(..10 * RATE).unwrap_or(&speech).to_vec();
        let bed = music_bed(10 * RATE);
        let mut x = speech.clone();
        x.extend(&bed);
        x.extend(&speech);
        eprintln!("{}", path.display());
        let Some(engine) = ort_engine() else { return };
        let job = engine.register(1).unwrap();
        let m = load(&engine).unwrap();
        let r = regions_from(&probabilities(&m, &x, &job).unwrap(), x.len(), &VadOptions::default());
        let (from, to) = (speech.len(), speech.len() + bed.len());
        let kept: usize = r.iter().map(|&(a, b)| b.min(to).saturating_sub(a.max(from))).sum();
        eprintln!("regions {:?}; {:.2} s of the 10 s bed kept", r.iter().map(|&(a, b)| (s(a), s(b))).collect::<Vec<_>>(), s(kept));
        assert!(s(kept) <= 0.5, "{} s of the music bed counted as speech", s(kept));
        assert!(r.iter().any(|&(a, _)| a < RATE) && r.iter().any(|&(_, b)| b > to + RATE), "both speech parts found");
    }

    /// Live: the downloaded v5.1.2 file has the ports [`ports`] reads: inputs `input`, `state` and
    /// `sr`, outputs `output` and `stateN`. Skips while the model isn't downloaded.
    #[test]
    #[ignore = "needs the silero-vad model and ONNX Runtime"]
    fn live_the_model_has_the_expected_ports() {
        if crate::testutil::model_file(MODEL_ID).is_none() {
            eprintln!("{MODEL_ID} is not downloaded: skipped");
            return;
        }
        let Some(engine) = ort_engine() else { return };
        let m = load(&engine).unwrap();
        eprintln!("inputs {:?}, outputs {:?}", m.inputs, m.outputs);
        for name in ["input", "state", "sr"] {
            assert!(m.inputs.iter().any(|i| i.name == name), "input {name} in {:?}", m.inputs);
        }
        assert_eq!(m.outputs, ["output", "stateN"]);
        let p = ports(&m).unwrap();
        assert_eq!((p.input.as_str(), p.state.as_str(), p.prob, p.state_out), ("input", "state", 0, 1));
        assert!(p.sr.is_some());
    }

    /// live: the detector's session stays out of the engine's model table
    /// (c65f818c: loaded through `Engine::model` it joined every recognise job's cost key, so
    /// Whisper's batch peaks were never found), and five minutes of speech give regions (the
    /// time is printed: the session runs once per 32 ms window on one CPU thread). Skips while
    /// the model isn't downloaded.
    #[test]
    #[ignore = "needs the silero-vad model and ONNX Runtime"]
    fn live_the_voice_detector_stays_out_of_the_model_table() {
        if crate::testutil::model_file(MODEL_ID).is_none() {
            eprintln!("{MODEL_ID} is not downloaded: skipped");
            return;
        }
        let Some(engine) = ort_engine() else { return };
        let job = engine.register(1).unwrap();
        let speech = crate::audio::load(&crate::testutil::testdata("speech_a.wav"), None, None).unwrap();
        let x: Vec<f32> = speech.iter().copied().cycle().take(300 * RATE).collect();
        let t0 = std::time::Instant::now();
        let r = regions(&engine, &job, &x, &VadOptions::default()).unwrap().expect("the detector ran");
        eprintln!("{} regions over 300 s of speech in {:.2} s", r.len(), t0.elapsed().as_secs_f64());
        assert!(!r.is_empty());
        assert!(!engine.loaded().iter().any(|m| m == MODEL_ID), "{:?}", engine.loaded());
        assert!(!engine.framed_models().iter().any(|m| m == MODEL_ID));
    }

    /// An engine with ONNX Runtime (`EFFECTCRAFT_ORT_DIR`, else the machine's `runtime.json`)
    /// and the models folder, as the vision live tests make theirs.
    fn ort_engine() -> Option<Arc<Engine>> {
        let rt: serde_json::Value = std::env::var_os("APPDATA")
            .and_then(|a| std::fs::read_to_string(std::path::Path::new(&a).join("Hollistic").join("runtime.json")).ok())
            .and_then(|t| serde_json::from_str(&t).ok())
            .unwrap_or_default();
        let from_runtime = || {
            let p = std::path::PathBuf::from(rt.get("ortDir")?.as_str()?);
            Some(if p.is_absolute() { p } else { std::path::PathBuf::from(rt.get("root")?.as_str()?).join(p) })
        };
        let ort_dir = std::env::var_os("EFFECTCRAFT_ORT_DIR").map(std::path::PathBuf::from).or_else(from_runtime)?;
        let config = Config { ort_dir: Some(ort_dir), models_dir: crate::testutil::models_dir(), ..Config::default() };
        let device = crate::device::init(&config);
        if !device.has_ort() {
            eprintln!("skipping: {:?}", device.ort.error);
            return None;
        }
        let sink = crate::engine::Sink::new(Box::new(crate::testutil::Buf::default()));
        Some(Arc::new(Engine::new(config, device, crate::models::Registry::builtin(), sink)))
    }

    /// Chords (A minor, F, C, G; 1 s each) with every note's harmonics, plus pink-ish noise.
    fn music_bed(n: usize) -> Vec<f32> {
        const CHORDS: [[f32; 3]; 4] = [[220.0, 261.63, 329.63], [174.61, 220.0, 261.63], [261.63, 329.63, 392.0], [196.0, 246.94, 293.66]];
        let mut seed = 0x1810u64;
        let mut lp = 0f32;
        (0..n)
            .map(|i| {
                let t = i as f32 / RATE as f32;
                let c = CHORDS[(i / RATE) % CHORDS.len()];
                let tone: f32 = c.iter().map(|f| (1..=4).map(|h| (std::f32::consts::TAU * f * h as f32 * t).sin() / h as f32).sum::<f32>()).sum();
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                lp += 0.3 * (((seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0 - lp);
                0.06 * tone + 0.05 * lp
            })
            .collect()
    }
}

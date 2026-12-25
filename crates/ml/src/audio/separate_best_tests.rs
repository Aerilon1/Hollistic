//! Best mode's channels, rates, passes and messages with stand-in networks; the
//! live export is `--ignored` (it waits for the user's download OK):
//!
//! `cargo test --release -p effectcraft-ml --features cuda --lib audio::separate_best -- --ignored --nocapture`
//!
//! with `EFFECTCRAFT_ML_REGISTRY` naming a registry file whose `htdemucs-vocals` (and `dfn3-*`)
//! entries give the exports' sizes and SHA-256, and the runtime's `cuda\bin` on `PATH`.

use std::cell::Cell;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;
use std::time::{Duration, Instant};

use super::*;
use crate::audio::separate::{OrtNets, separate_with};
use crate::models::ModelSpec;

/// The waveform branch is the mix: the voice is the input. Counts its segments.
struct PassTime(Cell<usize>);
impl Network for PassTime {
    fn run(&self, mix: &[f32], z: &[f32], _: usize, _: usize, _: usize) -> Result<Branches, JobError> {
        self.0.set(self.0.get() + 1);
        let mut time = vec![0f32; 3 * mix.len()];
        time.extend_from_slice(mix);
        Ok(Branches { stems: 4, time, spec: vec![0.0; 4 * z.len()] })
    }
}

fn pass() -> PassTime {
    PassTime(Cell::new(0))
}

/// A ClearVoice denoiser stand-in: a per-frame soft gate on the loudest of the
/// frame's log mel banks (a mask that follows the input, the same wherever the frame sits in a
/// window); counts its windows.
struct Gate(Rc<Cell<usize>>);
impl clearvoice::Networks for Gate {
    fn mask(&self, feats: &[f32], frames: usize) -> Result<Vec<f32>, JobError> {
        self.0.set(self.0.get() + 1);
        let mut m = Vec::with_capacity(frames * clearvoice::SE_BINS);
        for t in 0..frames {
            let banks = &feats[t * clearvoice::SE_FEATS..t * clearvoice::SE_FEATS + clearvoice::SE_MELS];
            let level = banks.iter().copied().fold(f32::MIN, f32::max);
            let g = 1.0 / (1.0 + (-(level - 22.0) / 1.5).exp());
            m.extend(std::iter::repeat_n(g, clearvoice::SE_BINS));
        }
        Ok(m)
    }
    fn restore(&self, _: &[f32], _: usize) -> Result<Vec<f32>, JobError> {
        panic!("Best never restores")
    }
}

fn gate() -> (Rc<Cell<usize>>, Box<dyn clearvoice::Networks>) {
    let n = Rc::new(Cell::new(0));
    (n.clone(), Box::new(Gate(n)))
}

/// Speech-like test material: tone bursts (a voice) with pauses over steady noise.
fn bursts(frames: usize, rate: u32, seed: u64) -> Vec<f32> {
    let mut s = seed | 1;
    (0..frames)
        .map(|i| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let t = i as f32 / rate as f32;
            let on = if (t * 1.7).fract() < 0.6 { 1.0 } else { 0.0 };
            let v = on * 0.3 * ((std::f32::consts::TAU * 1200.0 * t).sin() + 0.5 * (std::f32::consts::TAU * 2400.0 * t).sin());
            v + ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.002
        })
        .collect()
}

fn tone(frames: usize, rate: u32, hz: f32) -> Vec<f32> {
    (0..frames).map(|i| (std::f32::consts::TAU * hz * i as f32 / rate as f32).sin() * 0.3).collect()
}

fn interleave(chs: &[Vec<f32>]) -> Vec<f32> {
    let n = chs.first().map_or(0, Vec::len);
    (0..n).flat_map(|i| chs.iter().map(move |c| c[i])).collect()
}

fn max_err(a: &[f32], b: &[f32], skip: usize) -> f32 {
    a.iter().zip(b).skip(skip).take(a.len().saturating_sub(2 * skip)).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max)
}

#[test]
fn stereo_at_the_models_rate_comes_back_exactly() {
    let frames = 44_100 + 123;
    let audio = Audio { rate: 44_100, channels: 2, samples: interleave(&[tone(frames, 44_100, 330.0), tone(frames, 44_100, 550.0)]) };
    let (net, released) = (pass(), Cell::new(false));
    let mut seen = vec![];
    let out = with(
        &audio,
        &net,
        None,
        &mut |f| {
            seen.push(f);
            Ok(())
        },
        &mut || released.set(true),
    )
    .unwrap();
    assert_eq!(out.len(), audio.samples.len());
    assert!(max_err(&out, &audio.samples, 0) <= 1e-5, "{}", max_err(&out, &audio.samples, 0));
    assert_eq!(net.0.get(), 1, "one segment");
    assert!(released.get());
    assert!(seen.windows(2).all(|w| w[0] <= w[1]) && seen.last() == Some(&1.0), "{seen:?}");
}

#[test]
fn mono_and_odd_channels_go_as_pairs_and_keep_their_rate_and_length() {
    let frames = 48_000 + 77;
    let x = tone(frames, 48_000, 440.0);
    let mono = Audio { rate: 48_000, channels: 1, samples: x.clone() };
    let out = with(&mono, &pass(), None, &mut |_| Ok(()), &mut || {}).unwrap();
    assert_eq!(out.len(), frames);
    // Resampled to 44.1 kHz and back: the tone survives away from the ends.
    assert!(max_err(&out, &x, 2_000) < 2e-3, "{}", max_err(&out, &x, 2_000));
    let three = Audio { rate: 44_100, channels: 3, samples: interleave(&[tone(9_000, 44_100, 200.0), tone(9_000, 44_100, 300.0), tone(9_000, 44_100, 400.0)]) };
    let net = pass();
    let out = with(&three, &net, None, &mut |_| Ok(()), &mut || {}).unwrap();
    assert_eq!(net.0.get(), 2, "(0, 1) and (2, 2)");
    assert!(max_err(&out, &three.samples, 0) <= 1e-5);
}

/// Best loads ClearVoice only after the network is released (never beside
/// it), runs it once for a stereo pair with the same samples (both channels get its voice) and
/// reports progress past the network's share up to 1.
#[test]
fn best_runs_clearvoice_after_the_separator_is_released() {
    let frames = 48_000;
    let audio = Audio { rate: 48_000, channels: 2, samples: interleave(&[tone(frames, 48_000, 300.0), tone(frames, 48_000, 300.0)]) };
    let released = Rc::new(Cell::new(false));
    let (windows, loaded_after) = (Rc::new(Cell::new(0)), Rc::new(Cell::new(false)));
    let mut load = || -> Result<Box<dyn clearvoice::Networks>, JobError> {
        loaded_after.set(released.get());
        Ok(Box::new(Gate(windows.clone())))
    };
    let mut seen = vec![];
    let out = with(
        &audio,
        &pass(),
        Some(&mut load),
        &mut |f| {
            seen.push(f);
            Ok(())
        },
        &mut || released.set(true),
    )
    .unwrap();
    assert_eq!(out.len(), audio.samples.len());
    assert!(loaded_after.get(), "ClearVoice loaded after the release");
    assert_eq!(windows.get(), 1, "one window, once for the two equal channels");
    assert!(out.chunks(2).all(|f| f[0] == f[1]), "both channels get the one voice");
    assert!(seen.iter().any(|f| *f > NET_SHARE) && seen.last() == Some(&1.0), "{seen:?}");
    assert!(seen.windows(2).all(|w| w[0] <= w[1]), "{seen:?}");
}

/// Different channels each get their own ClearVoice pass, at the input's rate and
/// length; a voice shorter than ClearVoice's minimum is padded and cut back (not refused); the
/// dither is seeded, so a rerun is the same voice; a cancel stops between windows.
#[test]
fn clearvoice_runs_per_channel_keeps_rate_and_length_and_repeats_itself() {
    let frames = 44_100 * 5 + 31;
    let voice = Audio { rate: 44_100, channels: 2, samples: interleave(&[bursts(frames, 44_100, 1), bursts(frames, 44_100, 2)]) };
    let (n, nets) = gate();
    let a = clean_with(&voice, &[0, 1], nets.as_ref(), &mut |_| Ok(())).unwrap();
    assert_eq!(a.len(), voice.samples.len());
    assert_eq!(n.get(), 4, "two 48 kHz windows per channel");
    let b = clean_with(&voice, &[0, 1], nets.as_ref(), &mut |_| Ok(())).unwrap();
    assert_eq!(a, b, "seeded: the same chunk renders the same voice");
    assert!(a.chunks(2).any(|f| f[0] != f[1]));
    // The gate passes the bursts and lowers the pauses.
    let rms = |x: &[f32]| (x.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / x.len().max(1) as f64).sqrt();
    let left: Vec<f32> = a.iter().step_by(2).copied().collect();
    let x: Vec<f32> = voice.samples.iter().step_by(2).copied().collect();
    let on = 44_100 / 10..44_100 * 3 / 10; // inside the first burst
    let off = 44_100 * 38 / 100..44_100 * 55 / 100; // inside the first pause
    assert!(rms(&left[on.clone()]) > 0.5 * rms(&x[on]), "voice kept");
    assert!(rms(&left[off.clone()]) < 0.5 * rms(&x[off]), "pause lowered");
    // Shorter than ClearVoice's minimum (0.1 s, mono): padded, cut back, finite.
    let short = Audio { rate: 48_000, channels: 1, samples: bursts(4_800, 48_000, 3) };
    let s = clean_with(&short, &[0], nets.as_ref(), &mut |_| Ok(())).unwrap();
    assert_eq!(s.len(), 4_800);
    assert!(s.iter().all(|v| v.is_finite()));
    // A cancel at the first window's report.
    let r = clean_with(&voice, &[0, 1], nets.as_ref(), &mut |_| Err(JobError::Cancelled));
    assert!(matches!(r, Err(JobError::Cancelled)));
}

/// `x` (mono) rendered as the processed-audio cache does (`render::processed_audio`, see
/// `separate_tests::chunked`): chunks of `chunk` frames, each with `context` frames each side
/// (silence before the start), keeping `fade` frames more each side, crossfaded over `2 · fade`
/// frames around a seam with a raised cosine (`Seam::Crossfade`).
fn chunked(x: &[f32], render: &mut dyn FnMut(&[f32]) -> Vec<f32>, chunk: usize, context: usize, fade: usize) -> Vec<f32> {
    let mut entries: Vec<Vec<f32>> = vec![];
    let mut start = 0;
    while start < x.len() {
        let end = (start + chunk).min(x.len());
        let lead = context.min(start);
        let mut input = vec![0f32; context - lead];
        input.extend_from_slice(&x[start - lead..(end + context).min(x.len())]);
        let y = render(&input);
        let mut e = y[context - fade..(context + end - start + fade).min(y.len())].to_vec();
        e.resize(end - start + 2 * fade, 0.0);
        entries.push(e);
        start = end;
    }
    let mut out = Vec::with_capacity(x.len());
    for (k, e) in entries.iter().enumerate() {
        let n = e.len() - 2 * fade;
        for o in 0..n {
            let mut v = e[fade + o];
            let (side, j, t) = if o < fade && k > 0 {
                (entries.get(k - 1), Some(fade + chunk + o), (o + fade) as f64 / (2 * fade) as f64)
            } else if o + fade >= n && fade > 0 {
                (entries.get(k + 1), (o + fade).checked_sub(n), 1.0 - (o + fade - n) as f64 / (2 * fade) as f64)
            } else {
                (None, None, 0.0)
            };
            if let (Some(nb), Some(j)) = (side, j) {
                let a = t.clamp(0.0, 1.0) * std::f64::consts::FRAC_PI_2;
                let (w_nb, w_own) = (a.cos().powi(2), a.sin().powi(2));
                v = (f64::from(nb[j]) * w_nb + f64::from(v) * w_own) as f32;
            }
            out.push(v);
        }
    }
    out
}

/// What `effects::audio_voice` sets (the ml crate can't see it): context (s) and crossfade (ms).
const SEAM_CONTEXT_S: usize = 5;
const SEAM_FADE_MS: usize = 250;

/// Around each seam of `parts` (chunked) against `one` (one pass): the difference's level in the
/// half second before and the second after, in dB of `one`'s level; the step at the seam beyond
/// one pass's own; and the level jump (dB) between the 100 ms before and after the seam, beyond
/// one pass's own.
fn seams(parts: &[f32], one: &[f32], at: &[usize], rate: usize) -> Vec<(f64, f32, f64)> {
    let rms = |x: &[f32]| (x.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / x.len().max(1) as f64).sqrt();
    let level = rms(one);
    at.iter()
        .map(|&seam| {
            let (from, to) = (seam - rate / 2, seam + rate);
            let diff: Vec<f32> = parts[from..to].iter().zip(&one[from..to]).map(|(a, b)| a - b).collect();
            let db = 20.0 * (rms(&diff) / level).max(1e-9).log10();
            let step = (parts[seam] - parts[seam - 1]).abs() - (one[seam] - one[seam - 1]).abs();
            let w = rate / 10;
            let jump = |x: &[f32]| 20.0 * (rms(&x[seam..seam + w]).max(1e-9) / rms(&x[seam - w..seam]).max(1e-9)).log10();
            (db, step, (jump(parts) - jump(one)).abs())
        })
        .collect()
}

/// Best's voice in the cache's 30 s chunks (5 s of context each side, 250 ms
/// crossfade) meets one pass at every seam: no click, no level jump. ClearVoice's 4 s windows sit
/// on each request's own grid, so the chunks' windows differ from one pass's; the context and the
/// crossfade hide that (the real networks: `live_best_chunk_seams_match_one_pass`).
#[test]
fn best_chunks_meet_one_pass_without_a_click_or_a_level_jump() {
    let rate = 48_000usize;
    let x = bursts(70 * rate, rate as u32, 7);
    let mut render = |input: &[f32]| -> Vec<f32> {
        let audio = Audio { rate: rate as u32, channels: 1, samples: input.to_vec() };
        let (_, nets) = gate();
        let mut nets = Some(nets);
        let mut load = || nets.take().ok_or(JobError::Cancelled);
        with(&audio, &pass(), Some(&mut load), &mut |_| Ok(()), &mut || {}).unwrap()
    };
    let one = render(&x);
    let parts = chunked(&x, &mut render, 30 * rate, SEAM_CONTEXT_S * rate, SEAM_FADE_MS * rate / 1000);
    assert_eq!(parts.len(), x.len());
    for (i, (db, step, jump)) in seams(&parts, &one, &[30 * rate, 60 * rate], rate).into_iter().enumerate() {
        eprintln!("seam {}: {db:.1} dB vs the voice, step {step:+.5}, level jump {jump:.3} dB", i + 1);
        assert!(db <= -40.0, "seam {}: {db:.1} dB", i + 1);
        assert!(step <= 0.01, "seam {}: a click ({step:+.4})", i + 1);
        assert!(jump <= 0.1, "seam {}: a level jump of {jump:.3} dB", i + 1);
    }
}

#[test]
fn a_cancel_stops_after_the_segment_it_came_in() {
    // Three segments' worth at 44.1 kHz.
    let frames = demucs::SEGMENT * 2;
    let audio = Audio { rate: 44_100, channels: 1, samples: tone(frames, 44_100, 220.0) };
    let net = pass();
    let released = Cell::new(false);
    let r = with(&audio, &net, None, &mut |_| Err(JobError::Cancelled), &mut || released.set(true));
    assert!(matches!(r, Err(JobError::Cancelled)));
    assert_eq!(net.0.get(), 1);
    assert!(!released.get(), "the job's end unloads it then");
}

fn row(id: &str) -> ModelSpec {
    ModelSpec {
        id: id.into(),
        file: MODEL_FILE.into(),
        sha256: "0".repeat(64),
        size: 1,
        licence: "MIT".into(),
        kind: effectcraft_ml_protocol::ModelKind::Onnx,
        source: None,
        base: crate::models::Base::Models,
        torch_hub: None,
    }
}

#[test]
fn a_missing_export_says_where_to_install_it() {
    let dirs = Dirs { models: Some(PathBuf::from(r"D:\m")), ..Dirs::default() };
    let want = PathBuf::from(r"D:\m").join("audio").join("htdemucs").join("htdemucs_vocals.onnx");
    // The built-in row and the export's own path say the same.
    let hint = install_hint(&Registry::builtin(), &dirs);
    assert_eq!(hint, format!("{MISSING_BEST}: install the model file at {}", want.display()));
    // Music needs the same file: its error says so, not "Best" alone.
    assert!(hint.starts_with("Voice Isolation Best and Music need"), "{hint}");
    let mut r = Registry::default();
    r.add(row(MODEL_ID)).unwrap();
    assert_eq!(install_hint(&r, &dirs), hint);
    // In plain words (no flag or variable names).
    let none = install_hint(&r, &Dirs::default());
    assert!(none.contains("no folder for AI models") && !none.contains("--") && !none.contains("EFFECTCRAFT"), "{none}");
    // Never a download: the built-in registry has no row with a source for it.
    assert!(Registry::builtin().get(MODEL_ID).is_none_or(|s| s.source.is_none()));
}

#[test]
fn the_plan_names_what_the_registry_has() {
    // The built-in rows. Best: the export and ClearVoice's
    // denoiser (no DFN3 graph, no ClearVoice restore network).
    assert_eq!(planned(&Registry::builtin(), true), [MODEL_ID, CV_SE]);
    assert_eq!(planned(&Registry::builtin(), false), [MODEL_ID]);
    let mut r = Registry::default();
    r.add(row(MODEL_ID)).unwrap();
    assert_eq!(planned(&r, true), [MODEL_ID]);
    r.add(row(CV_SE)).unwrap();
    r.add(row("dfn3-enc")).unwrap();
    assert_eq!(planned(&r, false), [MODEL_ID]);
    assert_eq!(planned(&r, true), [MODEL_ID, CV_SE]);
}

/// A missing ClearVoice denoise export: Best says where to install it (like
/// Music's separation model) and the host keeps the message as it is (`aibridge`
/// `missing_message`: it starts with "Voice Isolation" and says "install the model file").
#[test]
fn a_missing_clearvoice_export_says_where_to_install_it() {
    let dirs = Dirs { models: Some(PathBuf::from(r"D:\m")), ..Dirs::default() };
    let want = PathBuf::from(r"D:\m").join("audio").join("clearvoice").join("mossformer2_se_48k.onnx");
    let hint = clearvoice_hint(&Registry::builtin(), &dirs);
    assert_eq!(hint, format!("{MISSING_CLEARVOICE}: install the model file at {}", want.display()));
    assert!(hint.starts_with("Voice Isolation Best") && hint.contains("install the model file"), "{hint}");
    // A registry without its row still names the built-in place; no models folder says so.
    assert_eq!(clearvoice_hint(&Registry::default(), &dirs), hint);
    assert!(clearvoice_hint(&Registry::builtin(), &Dirs::default()).contains("no folder for AI models"));
    assert!(!hint.contains("DeepFilterNet") && !hint.contains("dfn3"));
}

/// Best with ClearVoice's export missing fails before the network runs
/// (not after minutes of work), with the install hint; nothing falls back to DFN3's voice.
#[test]
fn best_without_clearvoice_fails_with_its_hint_before_the_network_runs() {
    let dir = crate::testutil::temp("2326-missing-clearvoice");
    let config = crate::config::Config { models_dir: Some(dir.clone()), ..crate::config::Config::default() };
    let cv = ModelSpec { id: CV_SE.into(), file: "audio/clearvoice/mossformer2_se_48k.onnx".into(), ..row(CV_SE) };
    let (e, _) = crate::testutil::engine(config, vec![row(MODEL_ID), cv]);
    let audio = Audio { rate: 48_000, channels: 1, samples: tone(48_000, 48_000, 300.0) };
    let mut reports = 0;
    let err = run(&e, &audio, true, &mut |_| {
        reports += 1;
        Ok(())
    })
    .unwrap_err();
    let msg = format!("{err:?}");
    let want = clearvoice_hint(&e.registry, &e.dirs);
    assert!(matches!(&err, JobError::Failed(ErrorKind::MissingModel, m) if *m == want), "{msg}");
    assert!(want.contains(&dir.join("audio").join("clearvoice").display().to_string()), "{want}");
    assert_eq!(reports, 0, "nothing ran");
    let _ = std::fs::remove_dir_all(&dir);
}

/// SI-SDR of `est` against `reference` (dB).
fn si_sdr(est: &[f32], reference: &[f32]) -> f64 {
    let dot: f64 = est.iter().zip(reference).map(|(a, b)| f64::from(*a) * f64::from(*b)).sum();
    let energy: f64 = reference.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>().max(1e-12);
    let a = dot / energy;
    let (mut s, mut e) = (0.0, 0.0);
    for (x, r) in est.iter().zip(reference) {
        let t = a * f64::from(*r);
        s += t * t;
        e += (f64::from(*x) - t).powi(2);
    }
    10.0 * (s / e.max(1e-12)).log10()
}

/// A music-like bed: a chord with a beat.
fn music(frames: usize, rate: u32) -> Vec<f32> {
    (0..frames)
        .map(|i| {
            let t = i as f32 / rate as f32;
            let chord: f32 = [110.0f32, 138.6, 164.8, 220.0].iter().map(|f| (std::f32::consts::TAU * f * t).sin()).sum::<f32>() * 0.1;
            let beat = (t * 2.0).fract();
            chord + (std::f32::consts::TAU * 60.0 * t).sin() * (-beat * 12.0).exp() * 0.4
        })
        .collect()
}

/// The shared ONNX Runtime engine with `EFFECTCRAFT_ML_REGISTRY`'s rows; `None` (skip) without
/// CUDA or without the export.
fn live() -> Option<Arc<Engine>> {
    let shared = crate::vision::tests::ort_engine()?;
    if shared.device.vram().is_none() {
        eprintln!("skipping: no CUDA device (build with --features cuda, cuda\\bin on PATH)");
        return None;
    }
    let extra = std::env::var_os("EFFECTCRAFT_ML_REGISTRY").map(PathBuf::from);
    let registry = Registry::load(extra.as_deref()).map(|(r, _)| r).unwrap_or_else(|_| Registry::builtin());
    let config = crate::config::Config { registry: extra, ..shared.config.clone() };
    let e = Arc::new(Engine::new(config, shared.device.share(), registry, crate::engine::Sink::new(Box::new(crate::testutil::Buf::default()))));
    if e.require(MODEL_ID).is_err() {
        eprintln!("skipping: {}", install_hint(&e.registry, &e.dirs));
        return None;
    }
    Some(e)
}

#[test]
#[ignore = "needs the separation export and CUDA (the user's download OK)"]
fn live_best_beats_fast_on_speech_over_music() {
    let Some(e) = live() else { return };
    let speech = super::super::read_wav(&crate::testutil::testdata("speech_a.wav")).unwrap();
    let clean = speech.mono();
    let bed = music(clean.len(), speech.rate);
    // 0 dB: the bed scaled to the speech's energy.
    let energy = |x: &[f32]| x.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>();
    let g = (energy(&clean) / energy(&bed).max(1e-12)).sqrt() as f32;
    let mix: Vec<f32> = clean.iter().zip(&bed).map(|(s, m)| s + g * m).collect();
    let audio = Audio { rate: speech.rate, channels: 1, samples: mix.clone() };
    let before = si_sdr(&mix, &clean);
    let t0 = Instant::now();
    let best = run(&e, &audio, true, &mut |_| Ok(())).unwrap();
    let best_ms = t0.elapsed().as_millis();
    let fast = separate_with(&audio, &OrtNets::load(&e).unwrap(), None, &mut |_| Ok(())).unwrap();
    let (gain_best, gain_fast) = (si_sdr(&best, &clean) - before, si_sdr(&fast, &clean) - before);
    eprintln!("SI-SDR improvement: best {gain_best:.2} dB ({best_ms} ms for {:.1} s), fast {gain_fast:.2} dB", clean.len() as f64 / f64::from(speech.rate));
    assert!(gain_best >= gain_fast + 3.0, "best {gain_best:.2} dB, fast {gain_fast:.2} dB");
}

/// The margin `live_best_chunk_seams_match_one_pass` holds (dB of the
/// one-pass voice's level around a seam). Measured 2026-11-09 (RTX 5060 Ti, other builds
/// compiling): Best −24.0 / −29.4 dB at the two seams, Music (the network alone) the same to
/// 0.1 dB; steps ≤ 1e-4, level jumps ≤ 0.135 dB; chunked SI-SDR 16.90 dB vs one pass 17.00 dB.
/// Over babble (where ClearVoice works) against a one pass from 0 s, Best's
/// seams read −24.7 / −20.9 dB because that pass's ClearVoice grid is 1 s off the chunks'; against
/// the closer of it and a pass on the chunks' phase −29.1 / −26.9 (Music −29.6 / −30.6), while the
/// two unchunked passes differ by −20.3 dB there by themselves; steps ≤ 1e-3, jumps ≤ 0.031 dB
/// (2026-11-09, RTX 5060 Ti, other builds running).
const LIVE_SEAM_MARGIN_DB: f64 = -22.0;

/// Best (the network, then ClearVoice) in the cache's 30 s chunks (5 s of
/// context, 250 ms crossfade) against one pass, with the real networks, on 70 s of speech over
/// music and (the difference around each seam (dB of the voice's level), the step at the
/// seam and the level jump, against Music's (the network alone) on the same chunks. Prints the
/// numbers. `cargo test -p effectcraft-ml --profile gate --features cuda --lib
/// live_best_chunk -- --ignored --nocapture` (the runtime's `cuda\bin` on `PATH`).
#[test]
#[ignore = "needs the separation and ClearVoice exports and CUDA"]
fn live_best_chunk_seams_match_one_pass() {
    let Some(e) = live() else { return };
    if e.require(CV_SE).is_err() {
        eprintln!("skipping: {}", clearvoice_hint(&e.registry, &e.dirs));
        return;
    }
    let rate = 48_000usize;
    let speech = super::super::read_wav(&crate::testutil::testdata("speech_a.wav")).unwrap();
    let s48 = resample(&speech.mono(), speech.rate, rate as u32);
    let n = 70 * rate;
    let clean: Vec<f32> = (0..n).map(|i| s48[i % s48.len()]).collect();
    let bed = music(n, rate as u32);
    let energy = |x: &[f32]| x.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>();
    let g = (energy(&clean) / energy(&bed).max(1e-12)).sqrt() as f32 * 0.5;
    let over_music: Vec<f32> = clean.iter().zip(&bed).map(|(s, m)| s + g * m).collect();
    // And speech over babble (four time-reversed, offset copies of the take)
    // at +6 dB, where ClearVoice does the work (babble is where it beat the network alone;
    // over the chord bed or steady noise the network leaves little and ClearVoice is close to a
    // pass-through, so those materials can't show its windows moving a seam).
    let rev: Vec<f32> = s48.iter().rev().copied().collect();
    let babble: Vec<f32> = (0..n).map(|i| [3, 7, 11, 17].iter().map(|o| rev[(i + o * rate) % rev.len()]).sum()).collect();
    let gb = (energy(&clean) / energy(&babble).max(1e-12)).sqrt() as f32 * 0.5;
    let in_babble: Vec<f32> = clean.iter().zip(&babble).map(|(s, b)| s + gb * b).collect();
    for (material, x) in [("over music", &over_music), ("over babble", &in_babble)] {
        // Best, and Music (the network alone) for scale: the network's own segment grid moves
        // with each request too.
        let (mut worst, mut grids) = ([f64::NEG_INFINITY; 2], [f64::NEG_INFINITY; 2]);
        for (k, best) in [true, false].into_iter().enumerate() {
            let mut render = |input: &[f32]| run(&e, &Audio { rate: rate as u32, channels: 1, samples: input.to_vec() }, best, &mut |_| Ok(())).unwrap();
            // Two one-pass references: from 0 s, and with chunk 0's lead-in of
            // silence (ClearVoice's 3 s hop grid then has the chunks' phase: 30 s chunks keep it, a
            // pass from 0 s sits 1 s off it). Two unchunked passes on those grids differ by
            // themselves on babble (SI-SDR 11.60 vs 10.91 dB, 100 ms levels by 0.7 dB), so a seam
            // is measured against the closer of the two: a fault is a seam neither pass explains.
            let lead = SEAM_CONTEXT_S * rate;
            let t0 = Instant::now();
            let one = render(x);
            let one_s = t0.elapsed().as_secs_f64();
            let phased = render(&[vec![0f32; lead], x.to_vec()].concat()).split_off(lead);
            let parts = chunked(x, &mut render, 30 * rate, SEAM_CONTEXT_S * rate, SEAM_FADE_MS * rate / 1000);
            let name = if best { "Best" } else { "Music" };
            eprintln!(
                "{material}, {name}: one pass of 70 s {one_s:.1} s; SI-SDR one pass {:.2} dB (chunks' phase {:.2} dB), chunked {:.2} dB",
                si_sdr(&one, &clean),
                si_sdr(&phased, &clean),
                si_sdr(&parts, &clean)
            );
            let at = [30 * rate, 60 * rate];
            // How far the two unchunked passes are apart there (what a grid shift alone does).
            let apart = seams(&phased, &one, &at, rate).iter().map(|s| s.0).fold(f64::NEG_INFINITY, f64::max);
            grids[k] = apart;
            eprintln!("{material}, {name}: the two passes differ by {apart:.1} dB around the seams");
            let (a, b) = (seams(&parts, &one, &at, rate), seams(&parts, &phased, &at, rate));
            for (i, (p, q)) in a.into_iter().zip(b).enumerate() {
                let (db, step, jump) = (p.0.min(q.0), p.1.min(q.1), p.2.min(q.2));
                eprintln!(
                    "{material}, {name} seam {}: {db:.1} dB vs the voice, step {step:+.5}, level jump {jump:.3} dB (vs one pass {:.1} / {:.3}; chunks' phase {:.1} / {:.3})",
                    i + 1,
                    p.0,
                    p.2,
                    q.0,
                    q.2
                );
                worst[k] = worst[k].max(db);
                assert!(jump <= 0.5, "{material}, {name} seam {}: a level jump of {jump:.3} dB", i + 1);
                assert!(step <= 0.02, "{material}, {name} seam {}: a click ({step:+.4})", i + 1);
            }
        }
        eprintln!("{material} worst: Best {:.1} dB, Music {:.1} dB", worst[0], worst[1]);
        assert!(worst[0] <= LIVE_SEAM_MARGIN_DB, "{material}: a Best seam differs from one pass by {:.1} dB (margin {LIVE_SEAM_MARGIN_DB} dB)", worst[0]);
        // The seams add nothing beyond Music's, or beyond what moving ClearVoice's grid alone does
        // to an unchunked pass (over babble its output depends on the grid).
        let allowed = worst[1].max(grids[0]) + 1.0;
        assert!(worst[0] <= allowed, "{material}: the seams move Best's voice: {worst:?}, the grids alone {grids:?}");
    }
}

#[test]
#[ignore = "needs the separation export and CUDA (the user's download OK)"]
fn live_cancel_mid_job_returns_within_two_seconds() {
    let Some(e) = live() else { return };
    let audio = Audio { rate: 44_100, channels: 2, samples: interleave(&[music(44_100 * 60, 44_100), music(44_100 * 60, 44_100)]) };
    // The cancel comes 100 ms after the first segment's report (a fixed 3 s missed
    // it: on this GPU the minute is done in under 3 s); a cancel is seen at the next report.
    let mut cancel_at: Option<Instant> = None;
    let mut reports = 0;
    let r = run(&e, &audio, false, &mut |_| {
        reports += 1;
        let at = *cancel_at.get_or_insert_with(|| Instant::now() + Duration::from_millis(100));
        if Instant::now() >= at {
            return Err(JobError::Cancelled);
        }
        Ok(())
    });
    assert!(matches!(r, Err(JobError::Cancelled)), "{r:?}");
    let late = cancel_at.map_or(Duration::ZERO, |at| at.elapsed());
    eprintln!("returned {} ms after the cancel point ({reports} reports)", late.as_millis());
    assert!(late <= Duration::from_secs(2), "{late:?}");
}

/// Parity (plan item 2's go / no-go): our STFT + the ONNX network + our inverse STFT and branch
/// sum against the reference forward's vocals on the export script's 4 fixtures
/// (`..\model-export\htdemucs\fixtures\fixture<i>_{mix,vocals}.f32`, planar `[2, 343980]`):
/// SI-SDR ≥ 60 dB on every channel.
#[test]
#[ignore = "needs the separation export, its fixtures and CUDA (the user's download OK)"]
fn live_parity_with_the_reference_forward() {
    let Some(e) = live() else { return };
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../model-export/htdemucs/fixtures");
    let read = |name: String| -> Option<Vec<Vec<f32>>> {
        let b = std::fs::read(dir.join(name)).ok()?;
        let v: Vec<f32> = b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
        Some(v.chunks(demucs::SEGMENT).map(<[f32]>::to_vec).collect())
    };
    let sep = OrtSeparator::load(&e).unwrap();
    for i in 0..4 {
        let (Some(mix), Some(want)) = (read(format!("fixture{i}_mix.f32")), read(format!("fixture{i}_vocals.f32"))) else {
            eprintln!("skipped: no fixtures in {}", dir.display());
            return;
        };
        let got = demucs::segment_voice(&mix, &sep).unwrap();
        for (g, w) in got.iter().zip(&want) {
            let db = si_sdr(g, w);
            eprintln!("fixture {i}: SI-SDR {db:.1} dB");
            assert!(db >= 60.0, "fixture {i}: {db:.1} dB");
        }
    }
}

/// The go / no-go timing: one 7.8 s stereo segment through the export
/// (our STFT, the network, our inverse STFT and branch sum) on the GPU, the model loaded once.
/// Prints the first run (CUDA's warm-up) and the next five; fails past the No-go line (3 s).
#[test]
#[ignore = "needs the separation export and CUDA (the user's download OK)"]
fn live_one_segment_time() {
    let Some(e) = live() else { return };
    let seg: Vec<Vec<f32>> = (0..2).map(|c| music(demucs::SEGMENT, demucs::SR).iter().map(|v| v * (1.0 - 0.3 * c as f32)).collect()).collect();
    let t0 = Instant::now();
    let sep = OrtSeparator::load(&e).unwrap();
    let load_ms = t0.elapsed().as_millis();
    let mut runs = vec![];
    for _ in 0..6 {
        let t = Instant::now();
        let v = demucs::segment_voice(&seg, &sep).unwrap();
        runs.push(t.elapsed().as_secs_f64());
        assert!(v.iter().flatten().all(|s| s.is_finite()));
    }
    let mut warm = runs[1..].to_vec();
    warm.sort_by(f64::total_cmp);
    eprintln!("load {load_ms} ms; first {:.0} ms; warm median {:.0} ms, max {:.0} ms", runs[0] * 1e3, warm[2] * 1e3, warm[4] * 1e3);
    assert!(warm[2] <= 3.0, "No-go: {:.2} s per segment", warm[2]);
}

/// A 6 GB card (the target's GTX 1660) can't give Best's first job the 7.1 GB it plans:
/// the request runs Fast (and says so) instead of running out of video memory; an 11 GB card
/// runs Best and keeps the network loaded from one chunk to the next (beside the denoiser);
/// without a GPU reading the network runs where it can and is released after each pass.
#[test]
fn the_plan_respects_the_card() {
    const GIB: u64 = 1 << 30;
    let room = |total: u64| crate::memory::Budget::Permille(850).bytes(total) - crate::memory::MARGIN;
    assert!(!fits(Some(room(6 * GIB)), FIRST_NEED_BEST), "Best doesn't fit a 6 GB card");
    assert!(!fits(Some(room(6 * GIB)), FIRST_NEED), "nor the network alone");
    assert!(!keep_network(Some(room(6 * GIB)), true));
    assert!(fits(Some(room(11 * GIB)), FIRST_NEED_BEST));
    assert!(keep_network(Some(room(11 * GIB)), true), "loaded once for the whole file");
    assert!(fits(None, FIRST_NEED_BEST));
    assert!(!keep_network(None, true));
    // A measured peak that fits lets it run (the plan's need is the cost table's then).
    assert!(fits(Some(room(6 * GIB)), 3 * GIB));
    assert!(FELL_BACK.contains("Fast") && !FELL_BACK.contains("VRAM"));
}

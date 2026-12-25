//! `separate`'s channels and rates (stand-in networks; the live models are
//! `--ignored`).

use super::*;
use crate::audio::dfn::{DF_LOOKAHEAD, DF_ORDER};

/// Gains of one and a pass-through deep filter: the output is the input.
struct Identity;
impl Nets for Identity {
    fn run(&self, f: &Features) -> Result<Gains, JobError> {
        let mut coefs = vec![0f32; f.frames * NB_DF * DF_ORDER * 2];
        for t in 0..f.frames {
            for k in 0..NB_DF {
                coefs[((t * NB_DF + k) * DF_ORDER + (DF_ORDER - 1 - DF_LOOKAHEAD)) * 2] = 1.0;
            }
        }
        Ok(Gains { erb: vec![1.0; f.frames * NB_ERB], coefs })
    }
}

/// Counts its runs.
struct Counting(std::sync::atomic::AtomicUsize);
impl Nets for Counting {
    fn run(&self, f: &Features) -> Result<Gains, JobError> {
        self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Identity.run(f)
    }
}

fn tone(frames: usize, rate: u32, hz: f32) -> Vec<f32> {
    (0..frames).map(|i| (std::f32::consts::TAU * hz * i as f32 / rate as f32).sin() * 0.3).collect()
}

#[test]
fn a_44k_request_comes_back_at_44k_with_its_length() {
    let frames = 44_100 + 77;
    let (l, r) = (tone(frames, 44_100, 440.0), tone(frames, 44_100, 660.0));
    let samples: Vec<f32> = l.iter().zip(&r).flat_map(|(a, b)| [*a, *b]).collect();
    let audio = Audio { rate: 44_100, channels: 2, samples };
    let mut seen = vec![];
    let out = separate_with(&audio, &Identity, None, &mut |f| {
        seen.push(f);
        Ok(())
    })
    .unwrap();
    assert_eq!(out.len(), audio.samples.len());
    // Resampled to 48 kHz and back: the tone survives (away from the ends).
    let err = (2_000..frames - 2_000).map(|i| (out[i * 2] - l[i]).abs().max((out[i * 2 + 1] - r[i]).abs())).fold(0f32, f32::max);
    assert!(err < 2e-3, "{err}");
    assert!(seen.windows(2).all(|w| w[0] <= w[1]) && seen.last() == Some(&1.0), "{seen:?}");
}

#[test]
fn identical_channels_run_once() {
    let x = tone(9_600, 48_000, 300.0);
    let samples: Vec<f32> = x.iter().flat_map(|v| [*v, *v]).collect();
    let nets = Counting(0.into());
    let out = separate_with(&Audio { rate: 48_000, channels: 2, samples }, &nets, None, &mut |_| Ok(())).unwrap();
    assert_eq!(nets.0.load(std::sync::atomic::Ordering::SeqCst), 1);
    assert!(out.as_chunks::<2>().0.iter().all(|p| p[0] == p[1]));
    // A cancel between the stages stops it.
    let r = separate_with(&Audio { rate: 48_000, channels: 1, samples: x }, &Identity, None, &mut |_| Err(JobError::Cancelled));
    assert!(matches!(r, Err(JobError::Cancelled)));
}

#[test]
fn a_float_wav_with_two_channels_reads_back() {
    let dir = std::env::temp_dir().join(format!("ec-separate-wav-{}", std::process::id()));
    let p = dir.join("two.wav");
    let x = vec![0.25f32, -0.5, 0.125, 1.0];
    write_wav_f32_channels(&p, &x, 22_050, 2).unwrap();
    let a = read_wav(&p).unwrap();
    assert_eq!((a.rate, a.channels, a.samples.clone()), (22_050, 2, x));
    let _ = std::fs::remove_dir_all(&dir);
}

/// Without the models (DFN3 has no registry rows yet: they come with the
/// user's download OK; Best's export isn't installed) both modes answer `missing_model`, Fast with
/// its hint once and the graph it missed, Best with where to install the export. Never a
/// download, never a silent pass-through. Skipped without ONNX Runtime (`runtime.json`).
#[test]
fn missing_models_answer_missing_model_with_one_hint() {
    let Some(engine) = crate::vision::tests::ort_engine() else { return };
    match OrtNets::load(&engine) {
        Ok(_) => eprintln!("DFN3 is installed: the missing-model half skipped"),
        Err(JobError::Failed(ErrorKind::MissingModel, why)) => {
            assert!(why.starts_with(MISSING) && why.matches("needs its models").count() == 1 && why.contains("dfn3-enc"), "{why}");
        }
        Err(e) => panic!("Fast: {e:?}"),
    }
    let audio = Audio { rate: 48_000, channels: 1, samples: tone(4_800, 48_000, 300.0) };
    // Best checks ClearVoice's export first, then loads the separation network.
    match crate::audio::separate_best::run(&engine, &audio, true, &mut |_| Ok(())) {
        Ok(_) => eprintln!("the separation and ClearVoice exports are installed: the missing-model half skipped"),
        Err(JobError::Failed(ErrorKind::MissingModel, why)) => {
            use crate::audio::separate_best::{MISSING_BEST, MISSING_CLEARVOICE};
            assert!((why.starts_with(MISSING_BEST) || why.starts_with(MISSING_CLEARVOICE)) && why.contains("install the model file at"), "{why}");
        }
        Err(e) => panic!("Best: {e:?}"),
    }
}

// DeepFilterNet3 with the real graphs (`<models>/audio/dfn3/`, the user's files
// of 2026-10-30) against the reference package's output. The fixtures
// (`..\model-export\dfn3-fixture\{cpu1s,live}_{noisy,enhanced}.f32`, 48 kHz mono, outside git) are
// speech at 5 dB SNR over white noise and a 120 Hz hum and the reference's `enhance` of it on the
// CPU (`make_live_ref.py` there). Each test skips without the models or the fixture.

/// The fixture folder (`EFFECTCRAFT_DFN3_FIXTURE` overrides it).
fn dfn3_fixture() -> std::path::PathBuf {
    std::env::var_os("EFFECTCRAFT_DFN3_FIXTURE")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../model-export/dfn3-fixture"))
}

fn read_f32(p: &std::path::Path) -> Option<Vec<f32>> {
    let b = std::fs::read(p).ok()?;
    Some(b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect())
}

/// The energy of `a − b` relative to `b`'s (dB).
fn error_db(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let e: f64 = a.iter().zip(b).map(|(x, y)| (f64::from(*x) - f64::from(*y)).powi(2)).sum();
    let s: f64 = b.iter().map(|y| f64::from(*y).powi(2)).sum();
    10.0 * (e.max(1e-30) / s.max(1e-30)).log10()
}

/// The three graphs on the shared ONNX Runtime engine; `None` (skip) without them.
fn dfn3_nets() -> Option<(Arc<crate::engine::Engine>, OrtNets)> {
    let engine = crate::vision::tests::ort_engine()?;
    match OrtNets::load(&engine) {
        Ok(n) => Some((engine, n)),
        Err(e) => {
            eprintln!("skipping: {e:?}");
            None
        }
    }
}

/// The reference's output of fixture `name` vs ours (dB), and our output.
fn dfn3_parity(nets: &OrtNets, name: &str) -> Option<(f64, Vec<f32>)> {
    let dir = dfn3_fixture();
    let (Some(x), Some(want)) = (read_f32(&dir.join(format!("{name}_noisy.f32"))), read_f32(&dir.join(format!("{name}_enhanced.f32")))) else {
        eprintln!("skipping: no {name} fixture in {}", dir.display());
        return None;
    };
    let got = dfn::enhance(&x, nets, None, &mut |_| Ok(())).unwrap();
    let db = error_db(&got, &want);
    eprintln!("{name}: ours vs the reference {db:.1} dB ({} s)", x.len() / dfn::SR as usize);
    Some((db, got))
}

/// The release graphs take our features as they are: input / output names, the encoder's
/// `1×2×S×96` complex layout and the two-frame lookahead shift (a wrong one is far off the
/// reference). Runs in the workspace tests (CPU execution provider) when the models are installed.
#[test]
fn dfn3_graphs_run_on_one_second_like_the_reference() {
    let Some((_engine, nets)) = dfn3_nets() else { return };
    let x: Vec<f32> = tone(dfn::SR as usize, dfn::SR, 300.0).iter().enumerate().map(|(i, v)| v + ((i * 7919 % 101) as f32 / 101.0 - 0.5) * 0.2).collect();
    let y = dfn::enhance(&x, &nets, None, &mut |_| Ok(())).unwrap();
    assert_eq!(y.len(), x.len());
    assert!(y.iter().all(|v| v.is_finite()), "the graphs gave non-finite samples");
    let Some((db, _)) = dfn3_parity(&nets, "cpu1s") else { return };
    assert!(db <= -50.0, "1 s fixture: {db:.1} dB from the reference");
}

/// `--ignored` live (the CUDA worker build): the 6 s fixture within −50 dB of the reference.
#[test]
#[ignore = "needs the DFN3 models and the reference fixture; run with the CUDA build"]
fn live_dfn3_matches_the_reference_output() {
    let Some((engine, nets)) = dfn3_nets() else { return };
    eprintln!("device: {} (CUDA: {})", engine.device.label, engine.device.vram().is_some());
    let Some((db, _)) = dfn3_parity(&nets, "live") else { return };
    assert!(db <= -50.0, "{db:.1} dB from the reference");
}

/// 70 s of noisy speech at 48 kHz: the speech fixture looped, 5 dB over noise and a hum.
fn noisy_speech_70s() -> Vec<f32> {
    let speech = super::super::read_wav(&crate::testutil::testdata("speech_a.wav")).unwrap();
    let s48 = resample(&speech.mono(), speech.rate, dfn::SR);
    let n = 70 * dfn::SR as usize;
    let clean: Vec<f32> = (0..n).map(|i| s48[i % s48.len()]).collect();
    let mut seed = 2310u64;
    let noise: Vec<f32> = (0..n)
        .map(|i| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 3.4 + 2.0 * (std::f32::consts::TAU * 120.0 * i as f32 / dfn::SR as f32).sin()
        })
        .collect();
    let energy = |x: &[f32]| x.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>();
    let g = ((energy(&clean) / energy(&noise)).sqrt() * 10f64.powf(-5.0 / 20.0)) as f32;
    clean.iter().zip(&noise).map(|(s, v)| s + g * v).collect()
}

/// `x` rendered as the processed-audio cache does (`render::processed_audio`): chunks of
/// `chunk` frames on an absolute grid, each from `context` frames before (silence before the
/// start) to `context` after (up to the end); `fade` = 0 crops them (`Seam::Crop`), else each
/// keeps `fade` frames more on both sides and the reader crossfades the `2 · fade` frames
/// around a seam with a raised cosine (`Seam::Crossfade`; the two overlaps agree closely, so the
/// reader's correlation gain is 1).
fn chunked(x: &[f32], nets: &dyn Nets, chunk: usize, context: usize, fade: usize) -> Vec<f32> {
    let mut entries: Vec<Vec<f32>> = vec![];
    let mut start = 0;
    while start < x.len() {
        let end = (start + chunk).min(x.len());
        let lead = context.min(start);
        let mut input = vec![0f32; context - lead];
        input.extend_from_slice(&x[start - lead..(end + context).min(x.len())]);
        let y = dfn::enhance(&input, nets, None, &mut |_| Ok(())).unwrap();
        // The entry: `fade` frames before the chunk (zeros before the start) to `fade` after.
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
            // `t`: this chunk's share runs from 0 at the far edge of the overlap to 1.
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

/// Voice Isolation's 30 s chunks against one pass, around each seam, with
/// the old seam (1 s of context, cropped) and the new one ([`SEAM_CONTEXT_S`] of context and a
/// [`SEAM_FADE_MS`] crossfade, `effects::audio_voice`): the difference's level in the half second
/// before and the second after each seam relative to the one-pass voice's level. A cold start
/// differs most in its first seconds (DFN3's running normalisations and recurrent state:
/// −11 … −21 dB in the first second, −30 … −46 dB by the fifth, measured 2026-10-31), so the
/// context, not the crossfade, does most of the work; the crossfade removes the step.
#[test]
#[ignore = "needs the DFN3 models (live)"]
fn live_chunk_seams_match_one_pass() {
    let Some((_engine, nets)) = dfn3_nets() else { return };
    let x = noisy_speech_70s();
    let sr = dfn::SR as usize;
    let one = dfn::enhance(&x, &nets, None, &mut |_| Ok(())).unwrap();
    let rms = (one.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / one.len() as f64).sqrt();
    let level = |a: &[f32], b: &[f32]| -> f64 {
        let e = (a.iter().zip(b).map(|(p, q)| f64::from(p - q).powi(2)).sum::<f64>() / a.len() as f64).sqrt();
        20.0 * (e / rms).max(1e-9).log10()
    };
    let chunk = 30 * sr;
    let mut worst = [f64::NEG_INFINITY; 2];
    for (i, (context, fade)) in [(sr, 0), (SEAM_CONTEXT_S * sr, SEAM_FADE_MS * sr / 1000)].into_iter().enumerate() {
        let parts = chunked(&x, &nets, chunk, context, fade);
        assert_eq!(parts.len(), x.len());
        for seam in [chunk, 2 * chunk] {
            let (from, to) = (seam - sr / 2, seam + sr);
            let db = level(&parts[from..to], &one[from..to]);
            let step = (parts[seam] - parts[seam - 1]).abs() - (one[seam] - one[seam - 1]).abs();
            eprintln!("context {} s, fade {} ms, seam at {} s: {db:.1} dB vs the voice, step {step:+.4}", context / sr, fade * 1000 / sr, seam / sr);
            worst[i] = worst[i].max(db);
        }
    }
    eprintln!("worst: old seam {:.1} dB, new seam {:.1} dB", worst[0], worst[1]);
    assert!(worst[1] <= SEAM_MARGIN_DB, "a seam differs from one pass by {:.1} dB (margin {SEAM_MARGIN_DB} dB)", worst[1]);
    assert!(worst[1] < worst[0] - 6.0, "the new seam isn't clearly better: {worst:?}");
}

/// What `effects::audio_voice` sets (the ml crate can't see it): context (s) and crossfade (ms).
const SEAM_CONTEXT_S: usize = 5;
const SEAM_FADE_MS: usize = 250;
/// The recorded margin for [`live_chunk_seams_match_one_pass`] (2026-10-31).
const SEAM_MARGIN_DB: f64 = -30.0;

/// Voice Isolation Music's request (`htdemucs`, `music`) runs the separation
/// network alone, as a request without a mode does; Best and Fast are unchanged and an unknown
/// mode names the ones there are. Its plan loads no DFN3 graph (`plan.rs` `best_separation_plans_its_network`).
#[test]
fn music_runs_the_network_alone() {
    assert_eq!(separator("htdemucs", Some("music")), Ok(Some(false)));
    assert_eq!(separator("htdemucs", None), Ok(Some(false)));
    assert_eq!(separator("htdemucs", Some("best")), Ok(Some(true)));
    assert_eq!(separator("dfn3", Some("fast")), Ok(None));
    assert_eq!(separator("dfn3", None), Ok(None));
    let e = separator("htdemucs", Some("karaoke")).unwrap_err();
    assert!(e.contains("best, music"), "{e}");
    assert!(separator("dfn3", Some("music")).is_err());
    assert!(separator("nope", Some("music")).unwrap_err().contains("unknown separator"));
}

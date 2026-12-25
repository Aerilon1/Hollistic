//! Speech enhancement over the ML worker: the request, Restore's resampling and level
//! matching, and (`--ignored`, a CUDA worker and the installed enhancement models) the real
//! worker: `EFFECTCRAFT_ML_WORKER=<a CUDA build> cargo test -p effectcraft-aibridge --profile gate --lib
//! enhance -- --ignored --nocapture`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::path::PathBuf;

use super::*;
use crate::runtime::Runtime;

#[test]
fn errors_keep_the_workers_words_and_resampling_keeps_the_tone() {
    let oom = MlError::Failed { kind: ErrorKind::Oom, message: "out of video memory".into() };
    assert!(error_text(&oom).ends_with("close other AI work and retry"), "{}", error_text(&oom));
    let missing = MlError::Failed {
        kind: ErrorKind::MissingModel,
        message: "Speech enhancement needs its models (ClearVoice, Sidon): Help > AI Add-ons (sidon-fe is not downloaded (D:/m/audio/sidon/sidon_fe.onnx))"
            .into(),
    };
    assert!(error_text(&missing).contains("D:/m/audio/sidon/sidon_fe.onnx"), "{}", error_text(&missing));
    // Same rate: the samples, cut or padded to the length.
    assert_eq!(resample(&[1.0, 2.0, 3.0], 48_000, 48_000, 4), [1.0, 2.0, 3.0, 0.0]);
    // 48 kHz -> 44.1 kHz: a 1 kHz tone keeps its level and phase away from the edges.
    let x: Vec<f32> = (0..48_000).map(|i| (std::f64::consts::TAU * 1000.0 * i as f64 / 48_000.0).sin() as f32 * 0.5).collect();
    let y = resample(&x, 48_000, 44_100, 44_100);
    assert_eq!(y.len(), 44_100);
    let err = (1_000..43_000).map(|i| (y[i] - (std::f64::consts::TAU * 1000.0 * i as f64 / 44_100.0).sin() as f32 * 0.5).abs()).fold(0f32, f32::max);
    assert!(err < 2e-3, "{err}");
}

/// Restore's output keeps the voice's level (Sidon's own level is unrelated to it);
/// silence stays silent and a silent result isn't blown up.
#[test]
fn restored_audio_takes_the_voice_level() {
    let reference: Vec<f32> = (0..4_800).map(|i| (i as f32 * 0.07).sin() * 0.05).collect();
    let mut y: Vec<f32> = (0..4_800).map(|i| (i as f32 * 0.07).sin() * 0.9).collect();
    match_level(&mut y, &reference);
    let rms = |x: &[f32]| (x.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / x.len() as f64).sqrt();
    assert!((rms(&y) / rms(&reference) - 1.0).abs() < 1e-4, "{} vs {}", rms(&y), rms(&reference));
    let mut z = y.clone();
    match_level(&mut z, &[0.0; 4_800]);
    assert!(z.iter().all(|v| *v == 0.0), "a silent voice gives silence");
    let mut quiet = vec![0.0f32; 100];
    match_level(&mut quiet, &reference);
    assert!(quiet.iter().all(|v| *v == 0.0));
}

/// Without a worker the restorer says why, and leaves no file behind.
#[test]
fn without_a_worker_the_restorer_says_so() {
    let host = Arc::new(MlHost::new(Runtime::default(), Err("no worker exe here".into())));
    let r = SidonRestorer::with_host(host);
    let audio = vec![0.1f32; 4_800];
    let e = r.restore(&RestoreReq { audio: &audio, rate: 48_000 }, &|| false).unwrap_err();
    assert!(e.contains("no worker exe here"), "{e}");
}

fn live_host() -> Arc<MlHost> {
    let config = std::env::var_os("APPDATA").map(|a| PathBuf::from(a).join("Hollistic"));
    let exe = match std::env::var_os("EFFECTCRAFT_ML_WORKER") {
        Some(p) => Ok(PathBuf::from(p)),
        None => Ok(crate::worker::tests::worker_exe()),
    };
    Arc::new(MlHost::new(Runtime::locate(config.as_deref()), exe))
}

/// Restore through the real worker: a 5 s clip comes back at the same length and rate on both
/// channels, with the voice's level; a cancelled call ends within 2 s (never downloads).
#[test]
#[ignore = "live: needs the ML worker, the models and a GPU"]
fn live_restore_and_cancel() {
    let host = live_host();
    let r = SidonRestorer::with_host(host.clone());
    let x: Vec<f32> = (0..5 * 48_000).map(|i| ((i as f32 * 0.03).sin() * (i as f32 * 0.0007).sin()) * 0.4).collect();
    let audio: Vec<f32> = x.iter().flat_map(|v| [*v, *v]).collect();
    match r.restore(&RestoreReq { audio: &audio, rate: 48_000 }, &|| false) {
        Ok(y) => assert_eq!(y.len(), audio.len()),
        Err(e) if e.contains("needs its models") => {
            eprintln!("skipping: {e}");
            return;
        }
        Err(e) => panic!("{e}"),
    }
    let flag = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let f2 = flag.clone();
    let long: Vec<f32> = audio.iter().cycle().take(audio.len() * 12).copied().collect();
    let t = std::thread::spawn(move || r.restore(&RestoreReq { audio: &long, rate: 48_000 }, &|| f2.load(std::sync::atomic::Ordering::Relaxed)));
    std::thread::sleep(std::time::Duration::from_millis(1500));
    let at = std::time::Instant::now();
    flag.store(true, std::sync::atomic::Ordering::Relaxed);
    let res = t.join().unwrap();
    assert!(at.elapsed() < std::time::Duration::from_secs(2), "{:?}", at.elapsed());
    assert!(res.is_err_and(|e| e == "cancelled"));
    host.stop();
}

/// The GPU turn: Voice Isolation's Sidon over 3 and 10 minutes on the 5060 Ti
/// alone, on the Auto card alone (the 2080 Ti) and split across both: the median wall time of
/// `EFFECTCRAFT_SPLIT_RUNS` runs after a warm-up, and the split's samples against the 2080 Ti's
/// unsplit run (the length exactly; the difference as an SNR: two cards' kernels round apart).
/// Both GPUs idle, Hollistic closed:
/// `cargo test -p effectcraft-aibridge --profile gate --lib split_sidon_live -- --ignored --nocapture`.
#[test]
#[ignore = "needs the AI runtime, the Sidon exports, both cards and a CUDA worker"]
fn split_sidon_live() {
    use crate::route::Mode;
    use crate::split::tests::{SPLITS, live_runs, live_set, live_two_cards, median};
    let Some((host, router)) = live_two_cards() else { return };
    for minutes in [3usize, 10] {
        // A voice-like signal: a gliding tone with syllable-rate bursts and a little noise.
        let mut state = 0x3454_5d01u32;
        let x: Vec<f32> = (0..minutes * 60 * 48_000)
            .map(|i| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let t = i as f32 / 48_000.0;
                let noise = ((state >> 9) as f32 / (1u32 << 23) as f32 - 0.5) * 0.02;
                (t * 2.0 * std::f32::consts::PI * (140.0 + 30.0 * (t * 0.7).sin())).sin() * (t * 4.0 * std::f32::consts::PI).sin().max(0.0) * 0.3 + noise
            })
            .collect();
        let audio: Vec<f32> = x.iter().flat_map(|v| [*v, *v]).collect();
        let r = SidonRestorer::with_host(host.clone());
        let mut outs = std::collections::BTreeMap::new();
        for (name, mode, split) in [("5060 Ti alone", Some(Mode::Primary), false), ("2080 Ti alone", None, false), ("split", None, true)] {
            live_set(&router, mode, split);
            let before = SPLITS.load(std::sync::atomic::Ordering::SeqCst);
            let mut times = vec![];
            let mut last = vec![];
            for run in 0..=live_runs() {
                let t = std::time::Instant::now();
                last = match r.restore(&RestoreReq { audio: &audio, rate: 48_000 }, &|| false) {
                    Ok(y) => y,
                    Err(e) if e.contains("needs its models") => {
                        eprintln!("skipping: {e}");
                        return;
                    }
                    Err(e) => panic!("{name}: {e}"),
                };
                if run > 0 {
                    times.push(t.elapsed().as_secs_f64());
                }
            }
            let splits = SPLITS.load(std::sync::atomic::Ordering::SeqCst) - before;
            let m = median(times);
            eprintln!(
                "{minutes} min, {name}: {m:.2} s ({:.1}x real time), split {splits} times, second worker up {}",
                minutes as f64 * 60.0 / m,
                router.second.running_pid().is_some()
            );
            // The planner may keep a short job on one card (its cold start): only no-split runs are checked.
            assert!(split || splits == 0, "{name}: split {splits} times");
            assert_eq!(last.len(), audio.len());
            outs.insert(name, last);
        }
        let snr = |a: &[f32], b: &[f32]| {
            let signal: f64 = a.iter().map(|v| f64::from(*v).powi(2)).sum();
            let diff: f64 = a.iter().zip(b).map(|(p, q)| f64::from(p - q).powi(2)).sum();
            10.0 * (signal / diff.max(f64::MIN_POSITIVE)).log10()
        };
        let (fast, one, two) = (&outs["5060 Ti alone"], &outs["2080 Ti alone"], &outs["split"]);
        eprintln!(
            "{minutes} min: SNR of the split vs the 2080 Ti alone {:.1} dB, vs the 5060 Ti alone {:.1} dB; the two cards alone {:.1} dB",
            snr(one, two),
            snr(fast, two),
            snr(one, fast)
        );
        // Per 30 s (stereo 48 kHz): which card's run each stretch of the split matches.
        let w = 30 * 2 * 48_000;
        let parts: Vec<String> = (0..two.len().div_ceil(w))
            .map(|i| {
                let r = i * w..((i + 1) * w).min(two.len());
                format!("{:.0}/{:.0}", snr(&fast[r.clone()], &two[r.clone()]), snr(&one[r.clone()], &two[r]))
            })
            .collect();
        eprintln!("    per 30 s, dB vs the 5060 Ti / vs the 2080 Ti: {}", parts.join(" "));
        assert!(two.iter().all(|v| v.is_finite()));
        // GPU-turn fix: the split equals the unsplit run but for the cards' rounding.
        assert!(snr(one, two) > 60.0, "the split isn't the 2080 Ti's unsplit run");
    }
    live_set(&router, None, false);
    host.stop();
    router.second.stop();
}

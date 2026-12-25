//! `audio-isolate`: the render path with a stand-in separator, the metrics and the
//! table; the live run against the ML worker is `--ignored`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use super::*;

/// Keeps 70 % of the input as the "voice".
struct Seventy;
impl Separator for Seventy {
    fn separate(&self, req: &SeparateReq, _: &dyn Fn() -> bool) -> Result<Vec<f32>, String> {
        Ok(req.audio.iter().map(|v| v * 0.7).collect())
    }
}

fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("ec-cli-audio-isolate-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// A 2 s stereo fixture at 44.1 kHz: a tone over seeded noise.
fn fixture() -> Wav {
    let rate = 44_100;
    let mut x = 0x1234_5678u64;
    let samples = (0..2 * rate as usize)
        .flat_map(|i| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let n = (x >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
            let t = (i as f32 * 0.0313).sin() * 0.3;
            [t + 0.1 * n, t - 0.1 * n]
        })
        .collect();
    Wav { rate, channels: 2, samples }
}

fn data_bytes(path: &Path) -> Vec<u8> {
    let b = std::fs::read(path).unwrap();
    let at = b.windows(4).position(|w| w == b"data").unwrap();
    b[at + 8..].to_vec()
}

#[test]
fn audio_isolate_keeps_the_length_and_rate() {
    let w = fixture();
    for o in [Opts::default(), Opts { output: 1, amount: 50.0, ..Opts::default() }, Opts { output: 2, dereverb: 100.0, ..Opts::default() }] {
        let out = isolate(&w, &o, Some(&Seventy)).unwrap();
        assert_eq!((out.rate, out.channels, out.samples.len()), (w.rate, w.channels, w.samples.len()), "{o:?}");
        assert!(out.samples.iter().all(|v| v.is_finite()));
    }
    // Mono in, mono out.
    let mono = Wav { rate: 22_050, channels: 1, samples: w.samples.iter().step_by(2).copied().collect() };
    let out = isolate(&mono, &Opts::default(), Some(&Seventy)).unwrap();
    assert_eq!((out.rate, out.channels, out.samples.len()), (22_050, 1, mono.samples.len()));
    // Without a worker the error says so; more than two channels is refused.
    assert!(isolate(&w, &Opts::default(), None).unwrap_err().contains("AI worker"));
    let quad = Wav { rate: 48_000, channels: 4, samples: vec![0.0; 400] };
    assert!(isolate(&quad, &Opts::default(), Some(&Seventy)).unwrap_err().contains("4 channels"));
}

#[test]
fn audio_isolate_amount_zero_writes_the_input_bit_exact() {
    let d = scratch("amount0");
    let w = fixture();
    let (inp, out) = (d.join("in.wav"), d.join("out.wav"));
    write_wav(&inp, &w).unwrap();
    let r = isolate(&read_wav(&inp).unwrap(), &Opts { amount: 0.0, output: 1, ..Opts::default() }, None).unwrap();
    write_wav(&out, &r).unwrap();
    assert_eq!(data_bytes(&out), data_bytes(&inp));
    // Through the separator too (Voice, Amount 0 in the mix): the dry input sample for sample.
    let st = steps(&Opts { amount: 0.0, ..Opts::default() });
    let stereo = w.samples.clone();
    let wet = render_chunks(&VOICE_ISOLATION, &Job { sep: Some(&Seventy), rest: None }, &stereo, w.rate, &st).unwrap();
    let mut mixed = vec![0.0; stereo.len()];
    VOICE_ISOLATION.mix(&stereo, &wet, &st, &mut mixed);
    assert_eq!(mixed.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), stereo.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn audio_isolate_reads_pcm_wavs() {
    let d = scratch("pcm");
    let p = d.join("pcm16.wav");
    let s: [i16; 4] = [0, 16_384, -32_768, 32_767];
    let mut b = Vec::new();
    b.extend_from_slice(b"RIFF");
    b.extend_from_slice(&(36u32 + 8).to_le_bytes());
    b.extend_from_slice(b"WAVEfmt ");
    b.extend_from_slice(&16u32.to_le_bytes());
    b.extend_from_slice(&1u16.to_le_bytes());
    b.extend_from_slice(&2u16.to_le_bytes());
    b.extend_from_slice(&8_000u32.to_le_bytes());
    b.extend_from_slice(&32_000u32.to_le_bytes());
    b.extend_from_slice(&4u16.to_le_bytes());
    b.extend_from_slice(&16u16.to_le_bytes());
    b.extend_from_slice(b"data");
    b.extend_from_slice(&8u32.to_le_bytes());
    for v in s {
        b.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(&p, &b).unwrap();
    let w = read_wav(&p).unwrap();
    assert_eq!((w.rate, w.channels), (8_000, 2));
    assert_eq!(w.samples, [0.0, 0.5, -1.0, 32_767.0 / 32_768.0]);
    std::fs::write(&p, b"RIFF\0\0\0\0WAVEjunk").unwrap();
    assert!(read_wav(&p).is_err());
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn audio_isolate_render_chunks_match_one_render_over_the_whole_input() {
    // The cache's test effect (a low-pass with 2 s of memory) over 70 s at 8 kHz: three chunks,
    // each with its context, give the one-pass low-pass.
    effectcraft_effects::audio_rack::cached::install_test_effects();
    let c = effectcraft_effects::audio_rack::cached::get(effectcraft_effects::audio_rack::cached::TEST_ID).unwrap();
    let rate = 8_000;
    let x: Vec<f32> = (0..70 * rate as usize * 2).map(|i| ((i * 7919 % 101) as f32 / 50.0) - 1.0).collect();
    let mut p = Params::default();
    p.values.insert("cutoff".into(), Value::Scalar(300.0));
    let st = vec![Step { at: 0, params: p }];
    let y = render_chunks(c, &Job { sep: None, rest: None }, &x, rate, &st).unwrap();
    let want = effectcraft_effects::audio_rack::cached::test_lowpass(&x, rate, 300.0);
    assert_eq!(y.len(), want.len());
    let err = y.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    assert!(err <= 1e-6, "{err}");
}

#[test]
fn audio_isolate_si_sdr() {
    let s: Vec<f64> = (0..48_000).map(|i| (i as f64 * 0.01).sin() + 0.3 * (i as f64 * 0.037).cos()).collect();
    assert_eq!(si_sdr(&s, &s), SI_SDR_CAP);
    let neg: Vec<f64> = s.iter().map(|v| -v).collect();
    assert_eq!(si_sdr(&neg, &s), SI_SDR_CAP);
    // Scale doesn't matter.
    let half: Vec<f64> = s.iter().map(|v| v * 0.5).collect();
    assert_eq!(si_sdr(&half, &s), SI_SDR_CAP);
    // A known 10 dB mix: s plus a component orthogonal to it, 10 dB below.
    let n0: Vec<f64> = (0..48_000).map(|i| ((i * 7919 % 1013) as f64 / 506.0) - 1.0).collect();
    let mean = n0.iter().sum::<f64>() / n0.len() as f64;
    let sm = s.iter().sum::<f64>() / s.len() as f64;
    let sc: Vec<f64> = s.iter().map(|v| v - sm).collect();
    let mut n: Vec<f64> = n0.iter().map(|v| v - mean).collect();
    let proj = n.iter().zip(&sc).map(|(a, b)| a * b).sum::<f64>() / sc.iter().map(|v| v * v).sum::<f64>();
    n.iter_mut().zip(&sc).for_each(|(a, b)| *a -= proj * b);
    let es = sc.iter().map(|v| v * v).sum::<f64>();
    let en = n.iter().map(|v| v * v).sum::<f64>();
    let g = (es / en / 10.0).sqrt();
    let est: Vec<f64> = s.iter().zip(&n).map(|(a, b)| a + g * b).collect();
    let v = si_sdr(&est, &s);
    assert!((v - 10.0).abs() <= 0.01, "{v}");
    // make_mix lands on its SNR.
    let m = make_mix(&s, &n0, 5.0, 3);
    let noise: Vec<f64> = m.iter().zip(&s).map(|(a, b)| a - b).collect();
    let snr = 20.0 * (rms(&s) / rms(&noise)).log10();
    assert!((snr - 5.0).abs() < 1e-9, "{snr}");
    assert_eq!(make_mix(&s, &n0, 5.0, 3), m, "seeded");
}

#[test]
fn audio_isolate_eval_table_header_is_stable() {
    assert_eq!(
        header().join("\t"),
        concat!(
            "mix\ttype\tsnr_db\tinput_si_sdr\tinput_ecapa\tfast_si_sdr\tfast_si_sdri\tfast_ecapa\tfast_s_per_min\tbest_si_sdr\tbest_si_sdri\tbest_ecapa\tbest_s_per_min",
            // The Sidon-only and Best + Restore columns.
            "\tsidon_si_sdr\tsidon_si_sdri\tsidon_ecapa\tsidon_s_per_min",
            "\tbest_restore_si_sdr\tbest_restore_si_sdri\tbest_restore_ecapa\tbest_restore_s_per_min"
        )
    );
    let row = Row {
        mix: "a-music-0db".into(),
        kind: "music".into(),
        snr_db: 0.0,
        scores: vec![
            Score { si_sdr: Some(0.1), ecapa: Some(0.5), ..Score::default() },
            Score { si_sdr: Some(5.0), ecapa: Some(0.6), s_per_min: Some(2.0), ..Score::default() },
            Score { si_sdr: Some(9.0), ecapa: Some(0.4), s_per_min: Some(30.0), ..Score::default() },
        ],
    };
    assert_eq!(cells(&row).len(), header().len());
    assert_eq!(cells(&row)[5..7], ["5.00".to_string(), "4.90".to_string()]);
    let acc = acceptance(&[row]);
    assert!(acc[0].contains("+4.00") && acc[0].ends_with("PASS"), "{acc:?}");
    assert!(acc[1].contains("a-music-0db best") && acc[1].ends_with("FAIL"), "{acc:?}");
}

/// With several clean takes (rows go take by take) each mix type's acceptance is
/// printed once, over all of its rows.
#[test]
fn audio_isolate_acceptance_lists_each_type_once() {
    let row = |mix: &str, kind: &str, fast: f64, best: f64| Row {
        mix: mix.into(),
        kind: kind.into(),
        snr_db: 0.0,
        scores: vec![Score::default(), Score { si_sdr: Some(fast), ..Score::default() }, Score { si_sdr: Some(best), ..Score::default() }],
    };
    let rows = [
        row("a-noise-0db", "noise", 1.0, 2.0),
        row("a-music-0db", "music", 1.0, 5.0),
        row("b-noise-0db", "noise", 1.0, 2.0),
        row("b-music-0db", "music", 1.0, 2.0),
    ];
    let acc = acceptance(&rows);
    let music: Vec<&String> = acc.iter().filter(|a| a.starts_with("music: Best beats Fast")).collect();
    assert_eq!(music.len(), 1, "{acc:?}");
    assert!(music[0].contains("+2.50"), "the mean over both takes: {acc:?}");
    assert_eq!(acc.iter().filter(|a| a.starts_with("noise:")).count(), 1, "{acc:?}");
}

/// The eval end to end with the stand-in separator (no ECAPA): A/B files and one row per mix.
#[test]
fn audio_isolate_eval_writes_ab_files_per_mix() {
    let d = scratch("eval");
    let (clean, music, out) = (d.join("clean"), d.join("music"), d.join("out"));
    std::fs::create_dir_all(&clean).unwrap();
    std::fs::create_dir_all(&music).unwrap();
    let w = fixture();
    write_wav(&clean.join("take1.wav"), &w).unwrap();
    write_wav(&music.join("m.wav"), &Wav { rate: 22_050, channels: 1, samples: (0..22_050).map(|i| (i as f32 * 0.11).sin() * 0.2).collect() }).unwrap();
    let rows = run_eval(&wavs_in(&clean).unwrap(), &[("music", wavs_in(&music).unwrap())], &out, Some(&Seventy), None, None).unwrap();
    assert_eq!(rows.len(), SNRS.len());
    for r in &rows {
        for m in ["input", "fast", "best"] {
            assert!(out.join(&r.mix).join(format!("{m}.wav")).is_file(), "{} {m}", r.mix);
        }
        // Without a restorer the Sidon-only and Restore columns aren't run.
        assert!(r.scores[..3].iter().all(|s| s.si_sdr.is_some() && s.error.is_none()), "{r:?}");
        assert!(r.scores[3..].iter().all(|s| *s == Score::default()), "{r:?}");
    }
    assert_eq!(rows[0].mix, "take1-music-0db");
    let _ = std::fs::remove_dir_all(&d);
}

/// Live: the ML worker named by `EFFECTCRAFT_ML_WORKER` (the CPU build is enough) with the models
/// of the local runtime.json; skipped when it isn't set or DeepFilterNet3 isn't installed.
#[test]
#[ignore = "live: needs the ML worker and the speech models"]
fn audio_isolate_live_through_the_worker() {
    if std::env::var_os("EFFECTCRAFT_ML_WORKER").is_none() {
        eprintln!("skipping: EFFECTCRAFT_ML_WORKER isn't set");
        return;
    }
    let w = fixture();
    let (host, sep) = worker();
    let r = isolate(&w, &Opts::default(), Some(&sep));
    host.stop();
    match r {
        Ok(out) => assert_eq!((out.rate, out.channels, out.samples.len()), (w.rate, w.channels, w.samples.len())),
        Err(e) if e.contains("needs its models") || e.contains("install the model") => eprintln!("skipping: {e}"),
        Err(e) => panic!("{e}"),
    }
}

/// A stand-in restorer (halves the audio).
struct Halve;
impl Restorer for Halve {
    fn restore(&self, req: &RestoreReq, _: &dyn Fn() -> bool) -> Result<Vec<f32>, String> {
        Ok(req.audio.iter().map(|v| v * 0.5).collect())
    }
}

/// `--restore`: Restore in the render, Sidon only on the input, both columns in eval.
#[test]
fn audio_isolate_restore_paths() {
    let w = fixture();
    let plain = isolate(&w, &Opts::default(), Some(&Seventy)).unwrap();
    let restored = isolate_with(&w, &Opts { restore: true, ..Opts::default() }, Some(&Seventy), Some(&Halve)).unwrap();
    assert_eq!(restored.samples.len(), plain.samples.len());
    assert_ne!(restored.samples, plain.samples);
    assert!(isolate(&w, &Opts { restore: true, ..Opts::default() }, Some(&Seventy)).unwrap_err().contains("Restore"));
    let s = sidon_only(&w, Some(&Halve)).unwrap();
    assert_eq!(s.samples, w.samples.iter().map(|v| v * 0.5).collect::<Vec<_>>());
    assert!(sidon_only(&w, None).is_err());
    let d = scratch("eval-restore");
    let (clean, noise, out) = (d.join("clean"), d.join("noise"), d.join("out"));
    std::fs::create_dir_all(&clean).unwrap();
    std::fs::create_dir_all(&noise).unwrap();
    write_wav(&clean.join("take.wav"), &w).unwrap();
    let n = Wav { rate: 44_100, channels: 1, samples: (0..44_100).map(|i| ((i * 7919 % 211) as f32 / 105.0 - 1.0) * 0.1).collect() };
    write_wav(&noise.join("n.wav"), &n).unwrap();
    let rows = run_eval(&wavs_in(&clean).unwrap(), &[("noise", wavs_in(&noise).unwrap())], &out, Some(&Seventy), Some(&Halve), None).unwrap();
    for r in &rows {
        assert!(r.scores.iter().all(|s| s.si_sdr.is_some()), "{r:?}");
        for m in METHODS {
            assert!(out.join(&r.mix).join(format!("{m}.wav")).is_file(), "{} {m}", r.mix);
        }
    }
    assert!(acceptance(&rows).iter().any(|a| a.contains("Best beats Sidon only")), "{:?}", acceptance(&rows));
    let _ = std::fs::remove_dir_all(&d);
}

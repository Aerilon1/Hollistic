//! `audio-isolate bench`: the generated material and the metrics on known cases
//! (the live run against the ML worker is the command itself).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use super::*;

fn tone(n: usize, hz: f64) -> Vec<f64> {
    (0..n).map(|i| 0.3 * (std::f64::consts::TAU * hz * i as f64 / f64::from(RATE)).sin()).collect()
}

/// The leak reads 0 dB when the whole voice stayed in the background, far below when none did,
/// and −6 dB when half of it did; the self-leak of a voice that is half the mix reads 0 dB.
#[test]
fn the_leak_measures_the_voice_left_in_the_background() {
    let n = RATE as usize;
    let voice = tone(n, 440.0);
    let bed = pink(n, 7);
    let mix: Vec<f64> = voice.iter().zip(&bed).map(|(a, b)| a + b).collect();
    let none = vec![0.0; n];
    assert!(leak_db(&mix, &none, &voice).abs() < 0.5, "{}", leak_db(&mix, &none, &voice));
    assert!(leak_db(&mix, &voice, &voice) < -30.0, "{}", leak_db(&mix, &voice, &voice));
    let half: Vec<f64> = voice.iter().map(|v| 0.5 * v).collect();
    assert!((leak_db(&mix, &half, &voice) + 6.02).abs() < 0.5, "{}", leak_db(&mix, &half, &voice));
    let half_mix: Vec<f64> = mix.iter().map(|v| 0.5 * v).collect();
    assert!(self_leak_db(&mix, &half_mix).abs() < 0.01);
    assert!(self_leak_db(&mix, &voice) < -20.0, "{}", self_leak_db(&mix, &voice));
    // The mix passed through unchanged reads as low as a clean split (no Background).
    assert_eq!(self_leak_db(&mix, &mix), FLOOR_DB);
    assert_eq!(leak_db(&mix, &none, &none), FLOOR_DB, "a silent reference");
}

/// Flatness orders noise over a tone, and the 3-8 kHz share reads a low-passed copy as duller.
#[test]
fn flatness_and_the_high_band_order_noise_tone_and_dulled() {
    let n = RATE as usize;
    let mut r = Rng(3);
    let white: Vec<f64> = (0..n).map(|_| 0.1 * r.unit()).collect();
    let noise = pink(n, 3);
    let t = tone(n, 300.0);
    let (fwhite, fnoise, ft) = (frames(&white), frames(&noise), frames(&t));
    let all = vec![true; fnoise.len()];
    let (a, b) = (flatness(&fwhite, &all).unwrap(), flatness(&ft, &all).unwrap());
    assert!(a > 0.4 && b < 0.05, "{a} {b}");
    assert!(flatness(&fnoise, &all).unwrap() < a, "pink is less flat than white");
    // A one-pole low-pass at 1 kHz takes the highs down.
    let k = 1.0 - (-std::f64::consts::TAU * 1_000.0 / f64::from(RATE)).exp();
    let mut lp = 0.0;
    let dull: Vec<f64> = noise
        .iter()
        .map(|v| {
            lp += k * (v - lp);
            lp
        })
        .collect();
    let d = hf_db(&frames(&dull), &fnoise, &all).unwrap();
    assert!(d < -6.0, "{d}");
    assert!(hf_db(&fnoise, &fnoise, &all).unwrap().abs() < 1e-9);
    // No frame kept: no number.
    assert_eq!(flatness(&fnoise, &vec![false; fnoise.len()]), None);
}

/// The voiced frames are the loud ones: a burst in silence keeps only its frames.
#[test]
fn voiced_frames_follow_the_reference() {
    let n = RATE as usize;
    let mut x = vec![0.0; n];
    for (i, v) in tone(n / 4, 500.0).into_iter().enumerate() {
        x[n / 2 + i] = v;
    }
    let m = voiced(&frames(&x));
    let on = m.iter().filter(|v| **v).count();
    assert!(on > 3 && on < m.len() / 2, "{on} of {}", m.len());
    assert!(!m[0] && !m[m.len() - 1]);
}

/// The generators are seeded (a rerun mixes the same), at their level, and the beds differ.
#[test]
fn the_generated_material_is_seeded_and_levelled() {
    let n = RATE as usize * 2;
    assert_eq!(pink(n, 5), pink(n, 5));
    assert_ne!(pink(n, 5), pink(n, 6));
    for x in [pink(n, 5), room_tone(n, 5), chord_bed(n), sung_line(3.0, 9)] {
        assert!((rms(&x) - 0.1).abs() < 1e-9, "{}", rms(&x));
        assert!(x.iter().all(|v| v.is_finite()));
    }
    assert_eq!(sung_line(3.0, 9).len(), 3 * RATE as usize);
    // Babble is made of the other takes, not of this one.
    let takes = vec![tone(n, 200.0), tone(n, 330.0)];
    let b = babble(&takes, 0, n, 1);
    let corr = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>() / (rms(a) * rms(b) * a.len() as f64);
    assert!(corr(&b, &takes[0]).abs() < 0.05, "{}", corr(&b, &takes[0]));
    // One take alone: its reversed copies.
    assert!(rms(&babble(&takes[..1], 0, n, 1)) > 0.0);
}

/// Every take meets every bed at every ratio, plus the sung line over the music beds; the mixes
/// peak at most at −1 dBFS with the clean voice scaled alike.
#[test]
fn the_materials_cover_each_take_bed_and_ratio() {
    let n = RATE as usize;
    let takes = vec![("a".to_string(), tone(n, 220.0)), ("b".to_string(), tone(n, 330.0))];
    let music = vec![("beat".to_string(), pink(n, 11))];
    let m = materials(&takes, &music, &sung_line(1.0, 2));
    // Per take: 2 music beds × 3 + 3 noises × 3; the sung line: 2 beds × 3.
    assert_eq!(m.len(), 2 * (2 * 3 + 3 * 3) + 2 * 3);
    assert_eq!(m.iter().filter(|x| x.kind == "sung").count(), 6);
    assert!(m.iter().any(|x| x.name == "a-chord--12db" && x.snr_db == -12.0));
    assert!(m.iter().any(|x| x.name == "b-babble-6db" && x.kind == "noise"));
    for x in &m {
        assert!(x.mix.iter().all(|v| v.abs() <= 0.8914), "{}", x.name);
        assert_eq!(x.mix.len(), x.clean.len());
    }
    // A perfect separation scores the cap; the mix itself scores lower and leaks all of the voice.
    let x = &m[0];
    let perfect = score(&x.mix, &x.clean, &x.clean);
    assert!(perfect.si_sdr.unwrap() > 90.0 && perfect.leak_db.unwrap() < -30.0);
    let input = score(&x.mix, &x.mix, &x.clean);
    assert!(input.si_sdr.unwrap() < 5.0 && input.leak_db.unwrap() < -60.0, "the mix as the voice leaves nothing behind");
    let silent = score(&x.mix, &vec![0.0; x.mix.len()], &x.clean);
    assert!(silent.leak_db.unwrap().abs() < 0.5);
}

/// `music_cv` runs on this call's `music` stem only. A `music.wav` an earlier run
/// left in the mix's folder (another mix, another `--seconds`) was fed to ClearVoice when `music`
/// wasn't selected or failed; `--only music_cv` now runs `music` too, and its failure is named.
#[test]
fn music_cv_never_reads_an_earlier_runs_stem() {
    let dir = std::env::temp_dir().join(format!("ec-2324-bench-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    write_wav(&dir.join("music.wav"), &Wav { rate: RATE, channels: 1, samples: vec![0.25; 4_800] }).unwrap();
    let host = MlHost::new(effectcraft_aibridge::runtime::Runtime::default(), Err("no worker exe here".into()));
    let mix = tone(4_800, 220.0);
    let out = run_paths(&host, &dir, &mix, &["music_cv".to_string()]).unwrap();
    let at = |p: &str| PATHS.iter().position(|x| *x == p).unwrap();
    let music = out[at("music")].as_ref().expect("music runs for music_cv");
    assert!(music.0.as_ref().is_err_and(|e| e.contains("no worker exe here")), "{:?}", music.0.as_ref().err());
    let cv = out[at("music_cv")].as_ref().unwrap();
    assert!(cv.0.as_ref().is_err_and(|e| e.contains("music path")), "{:?}", cv.0.as_ref().err());
    assert!(out[at("fast")].is_none() && out[at("clearvoice")].is_none());
    let _ = std::fs::remove_dir_all(&dir);
}

/// The summary averages each path over the picked mixes; a path that didn't run reads n/a.
#[test]
fn the_summary_averages_per_path() {
    let n = RATE as usize / 2;
    let mk = |snr: f64| material(format!("t-{snr}"), "music", "chord", snr, &tone(n, 220.0), &pink(n, 1), 0);
    let s = |v: f64| Score { si_sdr: Some(v), leak_db: Some(-v), flatness: Some(0.1), hf_db: Some(0.0), ..Score::default() };
    let rows = vec![
        (mk(0.0), vec![s(0.0), s(4.0), s(8.0), Score::default(), s(2.0), s(2.0)]),
        (mk(-6.0), vec![s(-6.0), s(2.0), s(6.0), Score::default(), s(0.0), s(0.0)]),
        (material("n".into(), "noise", "pink", 0.0, &tone(n, 220.0), &pink(n, 1), 0), vec![s(50.0); 6]),
    ];
    let t = summary("Speech over music", &rows, &|m| m.kind == "music");
    assert!(t.contains("(2 mixes)"), "{t}");
    assert!(t.contains("| music | 7.00 | 10.00 | -7.0 |"), "{t}");
    assert!(t.contains("| best | n/a | n/a | n/a |"), "{t}");
    assert!(t.contains("| input | -3.00 | n/a | n/a |"), "{t}");
}

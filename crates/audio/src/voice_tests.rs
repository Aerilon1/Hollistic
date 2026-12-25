//! Hollistic: Clean Up Voice's stages on synthetic signals: the BS.1770 meter on reference tones,
//! the noise gate the recipe configures, the silence planning, the voice EQ's response and the
//! Limiter's ceiling at the recipe's gains; plus the parameter parsing.

use std::f64::consts::TAU;

use effectcraft_effects::audio_dyn::Limiter;
use effectcraft_effects::audio_eq;
use effectcraft_effects::audio_rack::cached::{AudioJob, CachedAudio};
use effectcraft_effects::audio_rack::{RackEffect, Step};
use effectcraft_effects::audio_restore::{NOISE_REDUCTION, PROFILE, noise_profile};
use effectcraft_effects::loudness::{LoudnessMeter, TruePeak};
use effectcraft_effects::{Params, default_value};

use super::*;

const SR: u32 = 48_000;

fn params_of(e: &dyn RackEffect, vals: &[(&str, KV)]) -> Params {
    let spec = e.spec();
    let mut p = Params::default();
    for ps in &spec.params {
        p.values.insert(ps.id.to_string(), default_value(ps, [64.0, 64.0]));
    }
    for (k, v) in vals {
        assert!(spec.params.iter().any(|ps| ps.id == *k), "{} has no parameter {k}", spec.id);
        p.values.insert(k.to_string(), v.clone());
    }
    p
}

fn stereo(frames: usize, f: impl Fn(usize) -> f64) -> Vec<f32> {
    (0..frames)
        .flat_map(|i| {
            let v = f(i) as f32;
            [v, v]
        })
        .collect()
}

/// Deterministic white noise in −1 … 1.
fn white(i: usize, seed: u64) -> f64 {
    let mut x = (i as u64).wrapping_add(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15)).wrapping_mul(0xBF58_476D_1CE4_E5B9) ^ 0x2545_F491_4F6C_DD1D;
    x ^= x >> 31;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 29;
    (x >> 11) as f64 / (1u64 << 52) as f64 - 1.0
}

fn rms(x: &[f32]) -> f64 {
    (x.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / x.len().max(1) as f64).sqrt()
}

fn db(v: f64) -> f64 {
    20.0 * v.max(1e-300).log10()
}

fn loudness(x: &[f32]) -> Option<f64> {
    let mut m = LoudnessMeter::new(SR, 2, false).unwrap();
    m.push(x);
    m.snapshot().integrated
}

// ---------------------------------------------------------------- 1. loudness (BS.1770-4)

/// EBU Tech 3341 case 1: a stereo 1 kHz sine at −23 dBFS reads −23.0 LUFS (±0.1); case 2 at
/// −33 dBFS reads −33.0.
#[test]
fn reference_tones_read_their_level() {
    for level in [-23.0, -33.0] {
        let a = 10f64.powf(level / 20.0);
        let x = stereo(20 * SR as usize, |i| a * (TAU * 1000.0 * i as f64 / f64::from(SR)).sin());
        let l = loudness(&x).unwrap();
        assert!((l - level).abs() <= 0.1, "{l} LUFS for a {level} dBFS tone");
    }
}

/// Gating: silence between two tone bursts is ignored (absolute gate at −70 LUFS), and a burst
/// 20 dB quieter than the rest falls under the relative gate (−10 LU).
#[test]
fn the_gates_ignore_pauses_and_far_quieter_parts() {
    let a = 10f64.powf(-23.0 / 20.0);
    let tone = |i: usize| a * (TAU * 1000.0 * i as f64 / f64::from(SR)).sin();
    let n = 10 * SR as usize;
    let x = stereo(3 * n, |i| if (n..2 * n).contains(&i) { 0.0 } else { tone(i) });
    let l = loudness(&x).unwrap();
    assert!((l + 23.0).abs() <= 0.1, "{l}");
    let x = stereo(3 * n, |i| if (n..2 * n).contains(&i) { tone(i) * 0.1 } else { tone(i) });
    let l = loudness(&x).unwrap();
    assert!((l + 23.0).abs() <= 0.15, "{l}");
    // Silence alone has no integrated loudness (the command then skips the gain).
    assert_eq!(loudness(&vec![0.0; 2 * n]), None);
}

/// The true peak sees between samples: a quarter-rate sine sampled at ±45° peaks 3 dB above its
/// samples.
#[test]
fn true_peak_sees_between_samples() {
    let x = stereo(SR as usize, |i| 0.5 * (TAU * 0.25 * i as f64 + TAU / 8.0).sin());
    let mut tp = TruePeak::new(SR, 2).unwrap();
    tp.push(&x);
    let (t, s) = (tp.max_dbtp().unwrap(), tp.sample_peak_dbfs().unwrap());
    assert!((s - db(0.5 * std::f64::consts::FRAC_1_SQRT_2)).abs() < 0.05, "sample peak {s}");
    assert!((t - db(0.5)).abs() < 0.3, "true peak {t}");
}

// ---------------------------------------------------------------- 2. noise

struct Job;
impl AudioJob for Job {
    fn progress(&self, _: f32) {}
    fn cancelled(&self) -> bool {
        false
    }
}

/// A voice-band stand-in: a 140 Hz buzz with harmonics to 3.5 kHz, falling 6 dB / octave.
fn buzz(i: usize) -> f64 {
    let t = i as f64 / f64::from(SR);
    (1..=25).map(|k| (TAU * 140.0 * k as f64 * t).sin() / k as f64).sum::<f64>() * 0.12
}

/// Syllables of 0.4 s with 0.3 s pauses after a 1 s room-tone lead-in, over −50 dBFS hiss.
fn speech_in_hiss(seconds: usize) -> (Vec<f32>, impl Fn(usize) -> bool) {
    let talking = |i: usize| i >= SR as usize && (i - SR as usize) % (SR as usize * 7 / 10) < SR as usize * 4 / 10;
    let hiss = 10f64.powf(-50.0 / 20.0) * 3f64.sqrt();
    let x = (0..seconds * SR as usize)
        .flat_map(|i| {
            let v = if talking(i) { buzz(i) } else { 0.0 };
            [(v + hiss * white(i, 1)) as f32, (v + hiss * white(i, 2)) as f32]
        })
        .collect();
    (x, talking)
}

/// The recipe's gate at its default strength lowers the hiss between words by at least 12 dB
/// and leaves the voice within 1 dB.
#[test]
fn noise_reduction_lowers_the_floor_and_keeps_the_voice() {
    let (x, talking) = speech_in_hiss(6);
    // The sample the command would take: the quietest half second (the lead-in).
    let prof = noise_profile(&x[..SR as usize], SR); // 0.5 s of interleaved stereo
    let mut vals = noise_values(DEFAULT_STRENGTH);
    vals.push((PROFILE, KV::Str(prof.to_json())));
    let steps = [Step { at: 0, params: params_of(&NOISE_REDUCTION, &vals) }];
    let y = NOISE_REDUCTION.render(&Job, &x, SR, &steps).unwrap();
    assert_eq!(y.len(), x.len());
    // Inside the pauses (away from the release tails) and inside the syllables (away from onsets).
    let (mut gap_x, mut gap_y, mut voice_x, mut voice_y) = (vec![], vec![], vec![], vec![]);
    let period = SR as usize * 7 / 10;
    for i in SR as usize..x.len() / 2 {
        let at = (i - SR as usize) % period;
        let (a, b) = (x[2 * i], y[2 * i]);
        if !talking(i) && at > SR as usize * 4 / 10 + SR as usize / 8 {
            gap_x.push(a);
            gap_y.push(b);
        } else if talking(i) && at > SR as usize / 20 && at < SR as usize * 7 / 20 {
            voice_x.push(a);
            voice_y.push(b);
        }
    }
    let floor_drop = db(rms(&gap_x)) - db(rms(&gap_y));
    let voice_change = db(rms(&voice_y)) - db(rms(&voice_x));
    assert!(floor_drop >= 12.0, "the floor dropped only {floor_drop:.1} dB");
    assert!(voice_change.abs() <= 1.0, "the voice changed by {voice_change:.2} dB");
}

#[test]
fn the_quietest_run_skips_digital_silence() {
    // Digital silence first (a recorder's lead-in), then room tone at −60, then speech at −20.
    let mut db_levels = vec![-120.0f32; 100];
    db_levels.extend(std::iter::repeat_n(-60.0, 80));
    db_levels.extend(std::iter::repeat_n(-20.0, 300));
    db_levels[150] = -61.0;
    let s = quietest_run(&db_levels, 50).unwrap();
    assert!((100..=130).contains(&s), "{s}");
    // Nothing usable: no run.
    assert_eq!(quietest_run(&[-120.0; 80], 50), None);
    assert_eq!(quietest_run(&[-40.0; 10], 50), None);
    assert_eq!(quietest_run(&[f32::NAN; 80], 50), None);
}

// ---------------------------------------------------------------- 3. silences

#[test]
fn the_threshold_follows_the_noise_floor() {
    // A quiet room: floor −62, speech −22 → 12 dB above the floor.
    let mut v: Vec<f32> = std::iter::repeat_n(-62.0, 400).collect();
    v.extend(std::iter::repeat_n(-22.0, 600));
    let l = levels(&v).unwrap();
    assert_eq!((l.floor, l.speech), (-62.0, -22.0));
    assert_eq!(suggested_threshold(Some(l)), -50.0);
    // A noisy room: floor −40, speech −20 → at least 6 dB above the floor.
    let mut v: Vec<f32> = std::iter::repeat_n(-40.0, 400).collect();
    v.extend(std::iter::repeat_n(-20.0, 600));
    assert_eq!(suggested_threshold(levels(&v)), -34.0);
    // Digital silence doesn't count as the floor; too little to measure: the fallback.
    let mut v: Vec<f32> = std::iter::repeat_n(-120.0, 4000).collect();
    v.extend(std::iter::repeat_n(-55.0, 100));
    v.extend(std::iter::repeat_n(-25.0, 300));
    assert_eq!(levels(&v).unwrap().floor, -55.0);
    assert_eq!(levels(&[-30.0; 5]), None);
    assert_eq!(suggested_threshold(None), -45.0);
    assert_eq!(levels(&[f32::NAN; 100]), None);
}

#[test]
fn the_kept_pause_is_split_around_it() {
    let (a, b) = keep_pads(0.3);
    assert!((a + b - 0.3).abs() < 1e-12 && b > a);
    assert_eq!(keep_pads(f64::NAN), keep_pads(DEFAULT_KEEP));
    assert_eq!(keep_pads(-1.0), (0.0, 0.0));
}

// ---------------------------------------------------------------- 4. EQ

fn eq_params(r: &Recipe) -> Params {
    params_of(&audio_eq::Eq, &eq_values(&eq_bands(r)))
}

fn only(rolloff: Option<f64>, bass: Option<f64>, treble: Option<f64>) -> Recipe {
    Recipe { rolloff, bass, treble, ..Recipe::recommended() }
}

/// The response of each band where it matters (the filters' exact magnitude).
#[test]
fn the_voice_eq_curves() {
    let at = |r: &Recipe, f: f64| audio_eq::response_db(&eq_params(r), &[f], SR)[0];
    // Low roll-off at 80 Hz, 18 dB/oct: −3 dB at 80 Hz, about −12.5 dB at 50 Hz, flat in the voice.
    let r = only(Some(80.0), None, None);
    assert!((at(&r, 80.0) + 3.01).abs() < 0.1, "{}", at(&r, 80.0));
    assert!((at(&r, 50.0) + 12.5).abs() < 0.5, "{}", at(&r, 50.0));
    assert!(at(&r, 20.0) < -30.0);
    for f in [300.0, 1000.0, 4000.0] {
        assert!(at(&r, f).abs() < 0.1, "{f} Hz: {}", at(&r, f));
    }
    // Bass boost +3 dB: the full gain far below 150 Hz, half at 150 Hz, nothing in the presence band.
    let r = only(None, Some(3.0), None);
    assert!((at(&r, 20.0) - 3.0).abs() < 0.1);
    assert!((at(&r, BASS_HZ) - 1.5).abs() < 0.15, "{}", at(&r, BASS_HZ));
    assert!(at(&r, 3000.0).abs() < 0.1);
    // Treble boost +3 dB: half at 5 kHz, the full gain at the top, nothing at 300 Hz.
    let r = only(None, None, Some(3.0));
    assert!((at(&r, TREBLE_HZ) - 1.5).abs() < 0.15, "{}", at(&r, TREBLE_HZ));
    assert!((at(&r, 18_000.0) - 3.0).abs() < 0.3, "{}", at(&r, 18_000.0));
    assert!(at(&r, 300.0).abs() < 0.1);
    // Studio voice: the three together (a zero boost adds no band).
    assert_eq!(eq_bands(&Recipe::recommended()).len(), 3);
    assert_eq!(eq_bands(&only(None, Some(0.0), None)).len(), 0);
}

/// The EQ, run on a 1 kHz tone through the same effect the clip gets, leaves it alone, and the
/// low roll-off takes a 30 Hz rumble down by more than 20 dB.
#[test]
fn the_voice_eq_on_signals() {
    let p = eq_params(&Recipe::recommended());
    let run = |hz: f64| {
        let mut x = stereo(SR as usize, |i| 0.1 * (TAU * hz * i as f64 / f64::from(SR)).sin());
        let before = rms(&x[SR as usize..]);
        audio_eq::Eq.process(&[Step { at: 0, params: p.clone() }], &mut x, SR, 0.0);
        db(rms(&x[SR as usize..])) - db(before)
    };
    assert!(run(1000.0).abs() < 0.3, "{}", run(1000.0));
    assert!(run(30.0) < -20.0, "{}", run(30.0));
}

// ---------------------------------------------------------------- 5. limiter

/// At any gain the recipe can set (up to +24 dB) on a clipped, square-ish input, the Limiter's
/// output never passes the −1 dBTP ceiling.
#[test]
fn the_limiter_never_passes_the_ceiling() {
    for gain in [0.0, 6.0, 14.0, MAX_GAIN_DB, 100.0] {
        // A clipped 200 Hz tone plus bursts of noise.
        let mut x: Vec<f32> = (0..SR as usize)
            .flat_map(|i| {
                let v = (1.5 * (TAU * 200.0 * i as f64 / f64::from(SR)).sin()).clamp(-1.0, 1.0) * 0.5 + 0.3 * white(i, 7);
                [v as f32, (-v) as f32]
            })
            .collect();
        let p = params_of(&Limiter, &limiter_values(gain, DEFAULT_CEILING));
        let lat = Limiter.latency(&p, SR);
        x.extend(std::iter::repeat_n(0.0, lat * 2));
        Limiter.process(&[Step { at: 0, params: p }], &mut x, SR, 0.0);
        let mut tp = TruePeak::new(SR, 2).unwrap();
        tp.push(&x);
        let peak = tp.max_dbtp().unwrap();
        assert!(peak <= DEFAULT_CEILING + 0.05, "gain {gain}: {peak} dBTP");
    }
    assert_eq!(clamp_gain(f64::NAN), 0.0);
    assert_eq!(clamp_gain(99.0), MAX_GAIN_DB);
}

// ---------------------------------------------------------------- the parameters

#[test]
fn the_parameters() {
    let r = Recipe::from_json(&json!({})).unwrap();
    assert_eq!(r, Recipe::recommended());
    assert!(r.any());
    // The echo reads back as the same recipe.
    assert_eq!(Recipe::from_json(&r.to_json()).unwrap(), r);
    let off = Recipe::from_json(&json!({"loudness": false, "noise": "off", "silence": false, "rolloff": false, "bass": false, "treble": false})).unwrap();
    assert!(!off.any());
    let r = Recipe::from_json(&json!({"target": -400, "ceiling": 5, "strength": 1e9, "keep": 0.5, "minSilence": 0.2, "noise": "ai"})).unwrap();
    assert_eq!(r.loudness, Some((-40.0, 0.0)));
    assert_eq!((r.strength, r.noise), (100.0, NoiseMode::Ai));
    assert!(r.min_silence > r.keep);
    for bad in [json!({"noise": "loud"}), json!({"loudness": 1}), json!({"target": "x"}), json!({"noiseStart": 3}), json!({"noiseStart": 3, "noiseEnd": 2})] {
        assert!(Recipe::from_json(&bad).is_err(), "{bad}");
    }
    assert_eq!(Recipe::from_json(&json!({"noiseStart": 1, "noiseEnd": 1.5})).unwrap().noise_sample, Some((1.0, 1.5)));
    // The noise values grow with the strength and never go wild.
    let red = |s: f64| noise_values(s).iter().find(|(k, _)| *k == "reduction").map(|(_, v)| v.clone());
    assert_eq!(red(0.0), Some(KV::Scalar(0.0)));
    assert_eq!(red(100.0), Some(KV::Scalar(30.0)));
    assert_eq!(red(f64::NAN), red(DEFAULT_STRENGTH));
}

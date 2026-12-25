//! The audio dynamics effects, run straight through `process` with one step. The
//! mixdown side (block splits, the Limiter's latency, automation) is tested in
//! `render/src/tests_audio_rack.rs`.

use std::f64::consts::{PI, TAU};

use effectcraft_keyframe::Value;
use effectcraft_project::ParamUi;

use super::*;
use crate::loudness::TruePeak;

const SR: u32 = 48_000;
const IDS: [&str; 5] = [LIMITER_ID, DEESSER_ID, EXPANDER_ID, MULTIBAND_ID, STEREO_WIDTH_ID];

fn s(v: f64) -> Value {
    Value::Scalar(v)
}

/// The effect's defaults with `vals` on top (every id in `vals` must be one of its parameters).
fn params_of(e: &dyn RackEffect, vals: &[(&str, Value)]) -> Params {
    let spec = e.spec();
    let mut p = Params::default();
    for ps in &spec.params {
        p.values.insert(ps.id.to_string(), crate::default_value(ps, [64.0, 64.0]));
    }
    for (k, v) in vals {
        assert!(spec.params.iter().any(|ps| ps.id == *k), "{} has no parameter {k}", spec.id);
        p.values.insert(k.to_string(), v.clone());
    }
    p
}

fn run(e: &dyn RackEffect, vals: &[(&str, Value)], buf: &mut [f32]) {
    let steps = [Step { at: 0, params: params_of(e, vals) }];
    e.process(&steps, buf, SR, 0.0);
}

/// `frames` interleaved stereo frames, (L, R) = `f(frame)`.
fn stereo(frames: usize, f: impl Fn(usize) -> (f64, f64)) -> Vec<f32> {
    (0..frames)
        .flat_map(|i| {
            let (l, r) = f(i);
            [l as f32, r as f32]
        })
        .collect()
}

fn sine(freq: f64, amp: f64, i: usize) -> f64 {
    amp * (TAU * freq * i as f64 / f64::from(SR)).sin()
}

/// Deterministic white noise in −1 … 1.
fn noise(i: usize) -> f64 {
    let mut x = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03;
    x ^= x >> 31;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 29;
    (x >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
}

/// RMS of channel `ch` over frames `from ..`.
fn rms(buf: &[f32], ch: usize, from: usize) -> f64 {
    let v: Vec<f64> = buf.as_chunks::<2>().0.iter().skip(from).map(|f| f64::from(f[ch])).collect();
    (v.iter().map(|x| x * x).sum::<f64>() / v.len().max(1) as f64).sqrt()
}

/// Amplitude of the `freq` component of channel `ch` over frames `from .. to` (a whole number of
/// cycles).
fn amp_at(buf: &[f32], ch: usize, freq: f64, from: usize, to: usize) -> f64 {
    let (mut re, mut im) = (0.0, 0.0);
    for i in from..to {
        let x = f64::from(buf[i * 2 + ch]);
        let w = TAU * freq * i as f64 / f64::from(SR);
        re += x * w.cos();
        im += x * w.sin();
    }
    2.0 * (re * re + im * im).sqrt() / (to - from) as f64
}

fn db(x: f64) -> f64 {
    20.0 * x.max(1e-30).log10()
}

// ---------------------------------------------------------------------------------------------
// Registration
// ---------------------------------------------------------------------------------------------

#[test]
fn the_five_are_rack_effects_under_audio() {
    let audio: Vec<&str> = crate::registry().iter().filter(|e| e.category == "Audio").map(|e| e.name).collect();
    for (id, name) in IDS.iter().zip(["Limiter", "De-esser", "Expander", "Multiband Compressor", "Stereo Width"]) {
        let spec = crate::find(id).unwrap_or_else(|| panic!("{id} is not in the registry"));
        assert_eq!(spec.category, "Audio", "{id}");
        assert_eq!(spec.name, name, "{id}");
        assert!(audio.contains(&name), "{name}");
        assert!(audio_fx::is_audio_effect(id), "{id}");
        let rack = crate::audio_rack::get(id).unwrap_or_else(|| panic!("{id} is not a rack effect"));
        assert_eq!(rack.spec().id, *id);
        // The mixdown reads an effect group's direct properties: no `group/param` ids.
        assert!(spec.params.iter().all(|p| !p.id.contains('/')), "{id}");
    }
}

// ---------------------------------------------------------------------------------------------
// Limiter
// ---------------------------------------------------------------------------------------------

#[test]
fn limiter_effect_holds_the_ceiling() {
    // A +6 dBFS 1 kHz sine at the defaults (ceiling −1 dBTP).
    let mut buf = stereo(SR as usize, |i| {
        let v = sine(1000.0, 2.0, i);
        (v, v)
    });
    run(&Limiter, &[], &mut buf);
    let mut tp = TruePeak::new(SR, 2).unwrap();
    tp.push(&buf);
    let peak = tp.max_dbtp().unwrap();
    assert!(peak <= -0.95, "true peak {peak} dBTP is over the ceiling");
    assert!(peak >= -1.5, "true peak {peak} dBTP: far more taken off than needed");
}

/// H1: Clean Up Voice's case. A quiet voice (−40 dBFS buzz) with sharp clicks and
/// inter-sample peaks (a near-Nyquist burst, −12 dBFS) pushed +20 dB into a −1.5 dBTP ceiling:
/// the output's true peak, 4× oversampled and measured independently of the limiter, never
/// passes the ceiling, and the voice between the clicks comes back up.
#[test]
fn limiter_holds_the_ceiling_at_20_db_input_gain() {
    let frames = SR as usize * 3;
    let input = stereo(frames, |i| {
        let t = i as f64 / f64::from(SR);
        let voice = (1..=8).map(|h| sine(130.0 * h as f64, 0.01 / h as f64, i)).sum::<f64>() * (TAU * 3.0 * t).sin().max(0.0);
        let since = i % 9_600;
        let click = if since < 200 { 0.25 * (-(since as f64) / 30.0).exp() * if since % 2 == 0 { 1.0 } else { -1.0 } } else { 0.0 };
        // A burst at 0.45 × the sample rate with its samples off the peaks: the true peak is
        // well above the sample peak.
        let isp = if (i % 24_000) < 480 { 0.25 * (PI * 0.9 * i as f64 + 0.25 * PI).sin() } else { 0.0 };
        (voice + click + isp, voice * 0.8 - click + isp)
    });
    for ceiling in [-1.5, -1.0, -6.0] {
        let mut buf = input.clone();
        run(&Limiter, &[("inputGain", s(20.0)), ("ceiling", s(ceiling))], &mut buf);
        let mut tp = TruePeak::new(SR, 2).unwrap();
        assert_eq!(tp.factor(), 4);
        tp.push(&buf);
        let peak = tp.max_dbtp().unwrap();
        assert!(peak <= ceiling + 0.01, "ceiling {ceiling}: true peak {peak:.3} dBTP");
        assert!(peak >= ceiling - 1.0, "ceiling {ceiling}: the peaks reach the ceiling ({peak:.3})");
        // Between two clicks (well after the release) the voice has its +20 dB.
        let lat = 88;
        let (a, b) = (6_000 + lat, 9_000 + lat);
        let gained = rms(&buf[a * 2..b * 2], 0, 0) / rms(&input[(a - lat) * 2..(b - lat) * 2], 0, 0);
        assert!((db(gained) - 20.0).abs() < 1.0, "ceiling {ceiling}: the voice gets {:.2} dB", db(gained));
    }
}

#[test]
fn limiter_latency_is_its_lookahead_and_input_gain_is_exact() {
    let p = params_of(&Limiter, &[]);
    // 1.5 ms at 48 kHz (72 frames) plus the 4× interpolator's 16.
    assert_eq!(Limiter.latency(&p, SR), 72 + 16);
    assert!((Limiter.preroll(&p, SR) - (1.5 + 9.0 * 50.0) / 1000.0).abs() < 1e-12);
    // Under the ceiling the output is the input times the input gain, delayed by the latency.
    let input = stereo(4800, |i| (sine(440.0, 0.1, i), sine(440.0, -0.05, i)));
    let mut buf = input.clone();
    run(&Limiter, &[("inputGain", s(12.0))], &mut buf);
    let lat = 72 + 16;
    let g = db_to_lin(12.0);
    for i in 0..4800 - lat {
        for c in 0..2 {
            assert_eq!(buf[(i + lat) * 2 + c], (f64::from(input[i * 2 + c]) * g) as f32, "frame {i}");
        }
    }
    assert!(buf[..lat * 2].iter().all(|v| *v == 0.0));
    // Below the limiter's lowest rate: no latency, the audio passes through.
    assert_eq!(Limiter.latency(&p, 4000), 0);
    let mut low = input.clone();
    Limiter.process(&[Step { at: 0, params: p }], &mut low, 4000, 0.0);
    assert_eq!(low, input);
}

// ---------------------------------------------------------------------------------------------
// De-esser
// ---------------------------------------------------------------------------------------------

fn mono_rms(a: &[f32]) -> f64 {
    if a.is_empty() {
        return 0.0;
    }
    (a.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>() / a.len() as f64).sqrt()
}

/// Speech Studio's `assembly_and_deess` numbers, unchanged by the move.
#[test]
fn deess_keeps_the_speech_studio_numbers() {
    let sr = 48_000;
    let tone = |f: f64| -> Vec<f32> { (0..sr).map(|i| (0.5 * (2.0 * PI * f * i as f64 / sr as f64).sin()) as f32).collect() };
    let level = |v: &[f32]| mono_rms(&v[sr as usize / 2..]);
    let hiss = tone(7000.0);
    let low = tone(300.0);
    let ratio = level(&deess(&hiss, sr)) / level(&hiss);
    assert!((ratio - 0.573_957).abs() < 1e-4, "{ratio}");
    assert!((level(&deess(&low, sr)) / level(&low) - 1.0).abs() < 0.02);
    assert!(deess(&[], sr).is_empty());
}

#[test]
fn deesser_effect_matches_speech_studio() {
    let half = SR as usize / 2;
    let speech = |f: f64| {
        let mono: Vec<f32> = (0..SR as usize).map(|i| sine(f, 0.5, i) as f32).collect();
        mono_rms(&deess(&mono, SR)[half..]) / mono_rms(&mono[half..])
    };
    for (f, tol) in [(7000.0, 0.02), (300.0, 0.02)] {
        let input = stereo(SR as usize, |i| (sine(f, 0.5, i), sine(f, 0.5, i)));
        let mut buf = input.clone();
        run(&Deesser, &[], &mut buf);
        for ch in 0..2 {
            let ratio = rms(&buf, ch, half) / rms(&input, ch, half);
            let want = speech(f);
            assert!((ratio - want).abs() < tol, "{f} Hz channel {ch}: {ratio} vs Speech Studio's {want}");
            if f == 300.0 {
                assert!((ratio - 1.0).abs() < 0.02, "300 Hz changed: {ratio}");
            } else {
                assert!((ratio - 0.574).abs() < 0.02, "7 kHz: {ratio}");
            }
        }
    }
}

#[test]
fn deesser_listen_plays_only_the_band() {
    // A quarter second of silence, then 300 Hz (outside the band) and 7 kHz (inside).
    let quiet = SR as usize / 4;
    let n = SR as usize;
    let input = stereo(n, |i| {
        if i < quiet {
            (0.0, 0.0)
        } else {
            let v = sine(300.0, 0.3, i) + sine(7000.0, 0.1, i);
            (v, v)
        }
    });
    let mut buf = input.clone();
    run(&Deesser, &[("listen", Value::Bool(true))], &mut buf);
    assert!(buf[..quiet * 2].iter().all(|v| *v == 0.0), "silence in, silence out");
    let from = n - SR as usize / 2;
    for ch in 0..2 {
        let hiss = amp_at(&buf, ch, 7000.0, from, n);
        let hum = amp_at(&buf, ch, 300.0, from, n);
        assert!((db(hiss) - db(0.1)).abs() < 0.5, "the band: {} dB", db(hiss / 0.1));
        assert!(hum < 0.3 * 0.01, "300 Hz leaks through Listen: {} dB", db(hum / 0.3));
    }
}

// ---------------------------------------------------------------------------------------------
// Expander
// ---------------------------------------------------------------------------------------------

#[test]
fn expander_expands_below_the_threshold() {
    // A 1 kHz tone 10 dB under a −30 dB threshold: min(range, 10 × (ratio − 1)) dB off.
    let n = 2 * SR as usize;
    let input = stereo(n, |i| {
        let v = sine(1000.0, db_to_lin(-40.0), i);
        (v, v)
    });
    for (ratio, want) in [(2.0, 10.0), (4.0, 30.0), (6.0, 40.0)] {
        let mut buf = input.clone();
        run(&Expander, &[("threshold", s(-30.0)), ("ratio", s(ratio))], &mut buf);
        let from = n - SR as usize / 2;
        let off = db(rms(&input, 0, from) / rms(&buf, 0, from));
        assert!((off - want).abs() < 0.5, "ratio {ratio}: {off:.2} dB off, want {want}");
    }
}

#[test]
fn expander_opens_to_unity() {
    // Half a second at −50 dB (closed, attenuated), then −20 dB over a −30 dB threshold.
    let n = SR as usize;
    let half = n / 2;
    let input = stereo(n, |i| {
        let a = if i < half { db_to_lin(-50.0) } else { db_to_lin(-20.0) };
        let v = sine(1000.0, a, i);
        (v, -v)
    });
    let mut buf = input.clone();
    run(&Expander, &[("threshold", s(-30.0))], &mut buf);
    assert!(rms(&buf, 0, 0) < rms(&input, 0, 0), "never attenuated");
    for i in half + SR as usize / 20..n {
        for c in 0..2 {
            let (x, y) = (f64::from(input[i * 2 + c]), f64::from(buf[i * 2 + c]));
            assert!((y - x).abs() <= 1e-6 * x.abs(), "frame {i}: {y} vs {x}");
        }
    }
}

/// Count the times a gain curve turns around (changes under 1e-12 are ignored).
fn turns(gains: &[f64]) -> usize {
    let mut last = 0.0f64;
    let mut n = 0;
    for w in gains.windows(2) {
        let d = w[1] - w[0];
        if d.abs() < 1e-12 {
            continue;
        }
        if last != 0.0 && d.signum() != last {
            n += 1;
        }
        last = d.signum();
    }
    n
}

#[test]
fn expander_hysteresis_stops_chatter() {
    // A level wobbling ±1 dB around the −30 dB threshold every 50 ms (starting under it), for 1 s.
    let sr = f64::from(SR);
    let level = |i: usize| if (i / 2400).is_multiple_of(2) { db_to_lin(-31.0) } else { db_to_lin(-29.0) };
    let gains = |hysteresis: f64| {
        let p = params_of(&Expander, &[("threshold", s(-30.0)), ("hold", s(0.0)), ("hysteresis", s(hysteresis))]);
        let pc = Piece { start: 0, end: 0, a: &p, b: &p, x: 0.0 };
        let set = ExpanderSettings::at(&pc, sr);
        let mut st = ExpanderState::default();
        st.set(sr, &set);
        (0..SR as usize)
            .map(|i| {
                let d = st.detect(&set, [level(i), level(i)]);
                st.gain(&set, d)
            })
            .collect::<Vec<f64>>()
    };
    let with = gains(3.0);
    assert!(turns(&with) <= 1, "hysteresis 3 dB: the gain turned {} times", turns(&with));
    assert_eq!(with.last().copied(), Some(1.0));
    // Without hysteresis (and no hold) the same signal makes it chatter.
    let without = gains(0.0);
    assert!(turns(&without) >= 5, "no hysteresis: only {} turns", turns(&without));
}

#[test]
fn expander_detector_low_cut_ignores_hum() {
    // 50 Hz hum at −20 dB against a −30 dB threshold: it opens the gate, unless the detector's
    // 200 Hz low cut takes it 24 dB down.
    let n = 2 * SR as usize;
    let input = stereo(n, |i| {
        let v = sine(50.0, db_to_lin(-20.0), i);
        (v, v)
    });
    let from = SR as usize;
    let mut open = input.clone();
    run(&Expander, &[("threshold", s(-30.0))], &mut open);
    assert!((db(rms(&open, 0, from) / rms(&input, 0, from))).abs() < 0.1, "the hum should open the gate");
    let mut cut = input.clone();
    run(&Expander, &[("threshold", s(-30.0)), ("detectorLowCut", s(200.0))], &mut cut);
    let off = db(rms(&input, 0, from) / rms(&cut, 0, from));
    assert!(off > 6.0, "with the low cut the gate stays closed: only {off:.2} dB off");
    // Listen plays the filtered detector signal.
    let mut listen = input.clone();
    run(&Expander, &[("threshold", s(-30.0)), ("detectorLowCut", s(200.0)), ("listen", Value::Bool(true))], &mut listen);
    let d = db(rms(&listen, 0, from) / rms(&input, 0, from));
    assert!((d + 24.1).abs() < 1.0, "detector at {d:.2} dB");
}

// ---------------------------------------------------------------------------------------------
// Multiband Compressor
// ---------------------------------------------------------------------------------------------

/// Every band at ratio 1, gain 0 dB.
fn unity_bands() -> Vec<(&'static str, Value)> {
    MB_BANDS.iter().flat_map(|[_, (ratio, _), _, _, (gain, _)]| [(*ratio, s(1.0)), (*gain, s(0.0))]).collect()
}

#[test]
fn multiband_is_flat_with_unity_bands() {
    for bands in [0u32, 1] {
        let n = SR as usize / 2;
        let mut buf = stereo(n, |i| if i == 0 { (1.0, 1.0) } else { (0.0, 0.0) });
        let mut vals = unity_bands();
        vals.push(("bands", Value::Enum(bands)));
        run(&Multiband, &vals, &mut buf);
        for f in [30.0, 60.0, 100.0, 200.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0, 12000.0, 18000.0] {
            let w = TAU * f / f64::from(SR);
            let (mut re, mut im) = (0.0, 0.0);
            for (k, fr) in buf.as_chunks::<2>().0.iter().enumerate() {
                re += f64::from(fr[0]) * (w * k as f64).cos();
                im -= f64::from(fr[0]) * (w * k as f64).sin();
            }
            let mag = db((re * re + im * im).sqrt());
            assert!(mag.abs() < 0.05, "{} bands at {f} Hz: {mag:.4} dB", bands + 3);
        }
    }
}

#[test]
fn multiband_compresses_only_its_band() {
    // 100 Hz (band 1, crossover at 400 Hz) over band 1's −30 dB threshold, 5 kHz in band 3 under
    // every other band's 0 dB threshold.
    let n = 2 * SR as usize;
    let input = stereo(n, |i| {
        let v = sine(100.0, 0.5, i) + sine(5000.0, 0.25, i);
        (v, v)
    });
    let mut vals = vec![("xover1", s(400.0)), ("band1Threshold", s(-30.0)), ("band1Ratio", s(4.0)), ("band1Attack", s(1.0)), ("band1Release", s(1000.0))];
    for k in 2..=4 {
        let [(th, _), (ratio, _), ..] = MB_BANDS[k - 1];
        vals.push((th, s(0.0)));
        vals.push((ratio, s(4.0)));
    }
    let mut buf = input.clone();
    run(&Multiband, &vals, &mut buf);
    let (from, to) = (n - SR as usize / 2, n);
    // Band 1 sees the tone through its LR4 low-pass (−0.034 dB two octaves under the crossover).
    let band_level = db(0.5 / (1.0 + 0.25f64.powi(4)));
    let want = audio_fx::compressor_gain_db(band_level, -30.0, 4.0, 0.0);
    let got = db(amp_at(&buf, 0, 100.0, from, to) / 0.5);
    assert!((got - want).abs() < 0.5, "100 Hz: {got:.2} dB, want {want:.2} dB");
    let hi = db(amp_at(&buf, 0, 5000.0, from, to) / 0.25);
    assert!(hi.abs() < 0.1, "5 kHz changed by {hi:.3} dB");
}

#[test]
fn multiband_popups_are_append_only() {
    let spec = Multiband.spec();
    let bands = spec.params.iter().find(|p| p.id == "bands").expect("a bands popup");
    match &bands.ui {
        ParamUi::Popup { options } => assert_eq!(options, &["3 Bands", "4 Bands"], "options only grow at the end"),
        other => panic!("bands is {other:?}"),
    }
    assert_eq!(bands.default, Value::Enum(1));
    assert_eq!(MULTIBAND_BANDS, ["3 Bands", "4 Bands"]);
}

#[test]
fn multiband_survives_dc_and_silence() {
    for v in [0.8f64, 0.0] {
        let mut buf = stereo(SR as usize, |_| (v, -v));
        run(&Multiband, &[], &mut buf);
        assert!(buf.iter().all(|x| x.is_finite()), "DC {v}");
        if v == 0.0 {
            assert!(buf.iter().all(|x| *x == 0.0));
        }
    }
}

#[test]
fn multiband_state_flushes_to_zero() {
    let mut vals: Vec<(&str, Value)> = MB_BANDS.iter().map(|[_, _, _, (rel, _), _]| (*rel, s(20.0))).collect();
    vals.push(("bands", Value::Enum(1)));
    let steps = [Step { at: 0, params: params_of(&Multiband, &vals) }];
    let mut st = MbState::default();
    let mut loud = stereo(SR as usize / 5, |i| (noise(i), noise(i + 7)));
    Multiband::run(&steps, &mut loud, SR, &mut st);
    assert!(!st.is_silent());
    let mut quiet = vec![0.0f32; 2 * 2 * SR as usize];
    Multiband::run(&steps, &mut quiet, SR, &mut st);
    assert!(st.is_silent(), "state after 2 s of silence: {st:?}");
}

// ---------------------------------------------------------------------------------------------
// Stereo Width
// ---------------------------------------------------------------------------------------------

#[test]
fn stereo_width_unity_is_bit_exact() {
    let input = stereo(4800, |i| (noise(i), noise(i + 99_999) * 1e-9));
    let mut buf = input.clone();
    run(&StereoWidth, &[], &mut buf);
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&buf), bits(&input));
}

#[test]
fn stereo_width_zero_is_mono() {
    let input = stereo(4800, |i| (noise(i), noise(i + 5)));
    let mut buf = input.clone();
    run(&StereoWidth, &[("width", s(0.0))], &mut buf);
    for (o, i) in buf.as_chunks::<2>().0.iter().zip(input.as_chunks::<2>().0.iter()) {
        let mid = ((f64::from(i[0]) + f64::from(i[1])) / 2.0) as f32;
        assert_eq!(o[0], o[1]);
        assert_eq!(o[0], mid);
    }
}

#[test]
fn stereo_width_mono_below_keeps_bass_centred() {
    let n = 2 * SR as usize;
    let (from, to) = (SR as usize, n);
    for (f, keep) in [(50.0, false), (1000.0, true)] {
        // A side-only tone (L = −R).
        let input = stereo(n, |i| (sine(f, 0.5, i), -sine(f, 0.5, i)));
        let mut buf = input.clone();
        run(&StereoWidth, &[("monoBelow", s(120.0))], &mut buf);
        let a = amp_at(&buf, 0, f, from, to);
        if keep {
            assert!(db(a / 0.5).abs() < 0.1, "{f} Hz side: {} dB", db(a / 0.5));
        } else {
            assert!(db(a / 0.5) < -40.0, "{f} Hz side: {} dB", db(a / 0.5));
        }
    }
    // Mid (L = R) passes untouched.
    let input = stereo(4800, |i| (sine(50.0, 0.5, i), sine(50.0, 0.5, i)));
    let mut buf = input.clone();
    run(&StereoWidth, &[("monoBelow", s(120.0))], &mut buf);
    assert_eq!(buf, input);
}

#[test]
fn stereo_width_polarity_and_swap() {
    let input = stereo(64, |i| (0.25 + i as f64 * 1e-3, -0.5));
    let mut inv = input.clone();
    run(&StereoWidth, &[("invertLeft", Value::Bool(true))], &mut inv);
    let mut sw = input.clone();
    run(&StereoWidth, &[("swap", Value::Bool(true))], &mut sw);
    for ((a, b), c) in input.as_chunks::<2>().0.iter().zip(inv.as_chunks::<2>().0.iter()).zip(sw.as_chunks::<2>().0.iter()) {
        assert_eq!((b[0], b[1]), (-a[0], a[1]));
        assert_eq!((c[0], c[1]), (a[1], a[0]));
    }
}

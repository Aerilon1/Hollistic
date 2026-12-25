//! The restoration effects and Convolution Reverb, run straight through `process` /
//! `render`. [`mixdown`] emulates the mixdown's blocks (pre-roll from a cleared state, the latency
//! rendered past the block's end and dropped at the head); the goldens pin each effect's output on
//! an impulse, a sine and noise.

use std::f64::consts::TAU;

use super::*;
use crate::audio_convreverb::{self as conv, CONV_REVERB};
use crate::audio_rack::{self, RackEffect};

const SR: u32 = 48_000;

fn s(v: f64) -> Value {
    Value::Scalar(v)
}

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

fn steps(e: &dyn RackEffect, vals: &[(&str, Value)]) -> Vec<Step> {
    vec![Step { at: 0, params: params_of(e, vals) }]
}

/// `input` mixed in `block`-frame blocks as the mixdown does: each block from a cleared state with
/// the effect's pre-roll in front (as far back as the input goes, from its grid) and its latency rendered past
/// the end (silence after the input), the pre-roll and the latency dropped.
fn mixdown(e: &dyn RackEffect, vals: &[(&str, Value)], input: &[f32], block: usize) -> Vec<f32> {
    let params = params_of(e, vals);
    let pre_all = (audio_rack::preroll_at(e.spec().id, &params, SR) * f64::from(SR)).ceil() as usize;
    let lat = e.latency(&params, SR);
    let grid = e.grid(&params, SR).max(1); // The host's buffer grid
    let st = [Step { at: 0, params }];
    let total = input.len() / 2;
    let mut out = Vec::with_capacity(input.len());
    let mut at = 0;
    while at < total {
        let n = block.min(total - at);
        let pre = at - at.saturating_sub(pre_all) / grid * grid;
        let from = (at - pre) * 2;
        let to = ((at + n + lat) * 2).min(input.len());
        let mut buf = input[from..to].to_vec();
        buf.resize((pre + n + lat) * 2, 0.0);
        e.process(&st, &mut buf, SR, (at - pre) as f64 / f64::from(SR));
        out.extend_from_slice(&buf[(pre + lat) * 2..(pre + lat + n) * 2]);
        at += n;
    }
    out
}

fn max_diff(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| f64::from((x - y).abs())).fold(0.0, f64::max)
}

fn stereo(frames: usize, f: impl Fn(usize) -> (f64, f64)) -> Vec<f32> {
    (0..frames)
        .flat_map(|i| {
            let (l, r) = f(i);
            [l as f32, r as f32]
        })
        .collect()
}

/// Deterministic white noise in −1 … 1 (uniform).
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

/// The amplitude of the `hz` component of the left channel (least-squares sine fit).
fn tone_amp(x: &[f32], hz: f64) -> f64 {
    let (mut a, mut b) = (0.0, 0.0);
    let n = x.len() / 2;
    for i in 0..n {
        let w = TAU * hz * i as f64 / f64::from(SR);
        a += f64::from(x[2 * i]) * w.sin();
        b += f64::from(x[2 * i]) * w.cos();
    }
    2.0 * (a * a + b * b).sqrt() / n as f64
}

struct Job;
impl AudioJob for Job {
    fn progress(&self, _: f32) {}
    fn cancelled(&self) -> bool {
        false
    }
}

fn frames_of(x: &[f32], a: usize, b: usize) -> &[f32] {
    &x[a * 2..b * 2]
}

// ---------------------------------------------------------------- noise reduction

/// −40 dBFS RMS white noise (uniform: amplitude √3 × RMS), independent sides.
fn hiss(frames: usize, rms_db: f64) -> Vec<f32> {
    let a = 10f64.powf(rms_db / 20.0) * 3f64.sqrt();
    stereo(frames, |i| (a * white(i, 1), a * white(i, 2)))
}

fn reduce(input: &[f32], profile: &Profile, vals: &[(&str, Value)]) -> Vec<f32> {
    let mut v = vec![(PROFILE, Value::Str(profile.to_json()))];
    v.extend(vals.iter().cloned());
    NOISE_REDUCTION.render(&Job, input, SR, &steps(&NOISE_REDUCTION, &v)).unwrap()
}

#[test]
fn noise_drops_by_the_reduction() {
    let x = hiss(3 * SR as usize, -40.0);
    let prof = noise_profile(&x, SR);
    let y = reduce(&x, &prof, &[]);
    let (a, b) = (SR as usize / 2, 5 * SR as usize / 2);
    let d = db(rms(frames_of(&y, a, b))) - db(rms(frames_of(&x, a, b)));
    assert!((d + 12.0).abs() <= 1.0, "{d} dB");
    // 24 dB of reduction pulls it down by 24.
    let y = reduce(&x, &prof, &[("reduction", s(24.0))]);
    let d = db(rms(frames_of(&y, a, b))) - db(rms(frames_of(&x, a, b)));
    assert!((d + 24.0).abs() <= 1.0, "{d} dB");
}

#[test]
fn tone_survives() {
    let noise = hiss(3 * SR as usize, -60.0);
    let prof = noise_profile(&noise, SR);
    // A 1 kHz tone 30 dB above the noise.
    let amp = 10f64.powf(-30.0 / 20.0) * 2f64.sqrt();
    let x: Vec<f32> = noise.iter().enumerate().map(|(k, v)| v + (amp * (TAU * 1000.0 * (k / 2) as f64 / f64::from(SR)).sin()) as f32).collect();
    let y = reduce(&x, &prof, &[]);
    let (a, b) = (SR as usize / 2, 5 * SR as usize / 2);
    let d = db(tone_amp(frames_of(&y, a, b), 1000.0)) - db(tone_amp(frames_of(&x, a, b), 1000.0));
    assert!(d.abs() <= 0.5, "{d} dB");
}

#[test]
fn residue_plus_reduced_is_dry() {
    let x = hiss(SR as usize, -30.0);
    let prof = noise_profile(&x, SR);
    let w = reduce(&x, &prof, &[]);
    let mut reduced = vec![0.0f32; x.len()];
    let mut residue = vec![0.0f32; x.len()];
    NOISE_REDUCTION.mix(&x, &w, &steps(&NOISE_REDUCTION, &[]), &mut reduced);
    NOISE_REDUCTION.mix(&x, &w, &steps(&NOISE_REDUCTION, &[("output", Value::Enum(1))]), &mut residue);
    assert_eq!(reduced, w, "Reduced is the rendered signal");
    for ((r, q), d) in reduced.iter().zip(&residue).zip(&x) {
        // One rounding of the f32 subtraction at most.
        assert!((r + q - d).abs() <= f32::EPSILON * d.abs().max(r.abs()), "{r} + {q} vs {d}");
    }
}

#[test]
fn no_profile_is_identity() {
    let x = hiss(SR as usize / 2, -20.0);
    let y = NOISE_REDUCTION.render(&Job, &x, SR, &steps(&NOISE_REDUCTION, &[])).unwrap();
    assert_eq!(y.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), x.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
    // A broken profile too.
    let y = NOISE_REDUCTION.render(&Job, &x, SR, &steps(&NOISE_REDUCTION, &[(PROFILE, Value::Str("{\"size\":3}".into()))])).unwrap();
    assert_eq!(y, x);
}

#[test]
fn the_profile_round_trips_and_follows_the_rate() {
    let x = hiss(SR as usize, -40.0);
    let p = noise_profile(&x, SR);
    assert_eq!(Profile::parse(&p.to_json()), Some(p.clone()));
    assert_eq!(p.size, 1920);
    // At 44.1 kHz the same noise level reads the same per-bin power.
    let at = p.power_at(1764, 44_100);
    let mean_db = at.iter().map(|v| 10.0 * v.log10()).sum::<f64>() / at.len() as f64;
    let own_db = p.db.iter().map(|v| f64::from(*v)).sum::<f64>() / p.db.len() as f64;
    assert!((mean_db - own_db).abs() < 0.5, "{mean_db} vs {own_db}");
}

#[test]
fn the_quietest_span_lands_in_the_room_tone() {
    // 2 s of room tone, then 3 s of "speech" (a loud modulated tone).
    let room = 10f64.powf(-55.0 / 20.0);
    let x = stereo(5 * SR as usize, |i| {
        let t = i as f64 / f64::from(SR);
        let v = room * white(i, 9) + if t >= 2.0 { 0.3 * (TAU * 220.0 * t).sin() * (0.6 + 0.4 * (TAU * 3.0 * t).sin()) } else { 0.0 };
        (v, v)
    });
    let (start, len) = quietest_span(&x, SR, 0.5).unwrap();
    assert_eq!(len, SR as usize / 2);
    assert!(start + len <= 2 * SR as usize, "{start}");
    assert_eq!(quietest_span(&[], SR, 0.5), None);
    assert_eq!(quietest_span(&x[..2000], SR, 0.5), Some((0, 1000)));
}

// ---------------------------------------------------------------- hum removal

fn hum(f0: f64) -> impl Fn(usize) -> f64 {
    move |i| {
        let t = i as f64 / f64::from(SR);
        (1..=5).map(|k| 0.2 / k as f64 * (TAU * f0 * k as f64 * t + k as f64).sin()).sum::<f64>()
    }
}

#[test]
fn hum_goes_and_the_tone_stays() {
    let h = hum(50.0);
    let tone = |i: usize| 0.3 * (TAU * 1000.0 * i as f64 / f64::from(SR)).sin();
    let x = stereo(6 * SR as usize, |i| (h(i) + tone(i), h(i) + tone(i)));
    let y = mixdown(&HumRemoval, &[], &x, 4096);
    let (a, b) = (3 * SR as usize, 6 * SR as usize);
    for k in 1..=5 {
        let f = 50.0 * k as f64;
        let d = db(tone_amp(frames_of(&y, a, b), f)) - db(tone_amp(frames_of(&x, a, b), f));
        assert!(d <= -40.0, "harmonic {k}: {d} dB");
    }
    let d = db(tone_amp(frames_of(&y, a, b), 1000.0)) - db(tone_amp(frames_of(&x, a, b), 1000.0));
    assert!(d.abs() <= 0.5, "tone {d} dB");
    // ≈ 2.6 s of pre-roll at 50 Hz, Q 30.
    let pre = HumRemoval.preroll(&params_of(&HumRemoval, &[]), SR);
    assert!((pre - 2.636).abs() < 0.01, "{pre}");
}

#[test]
fn hum_seams_are_inaudible() {
    let h = hum(60.0);
    let x = stereo(5 * SR as usize, |i| (h(i) + 0.1 * white(i, 3), h(i) - 0.1 * white(i, 4)));
    let vals = [("fundamental", Value::Enum(1))];
    let d = max_diff(&mixdown(&HumRemoval, &vals, &x, 1024), &mixdown(&HumRemoval, &vals, &x, 4096));
    assert!(d <= 1e-4, "{d}");
}

#[test]
fn detect_hum_picks_the_fundamental() {
    let x = stereo(10 * SR as usize, |i| {
        let v = hum(60.0)(i) + 0.05 * white(i, 5);
        (v, v)
    });
    assert_eq!(HUM_HZ[detect_hum(&x, SR)], 60.0);
    let x = stereo(10 * SR as usize, |i| {
        let v = hum(50.0)(i) + 0.05 * white(i, 5);
        (v, v)
    });
    assert_eq!(HUM_HZ[detect_hum(&x, SR)], 50.0);
}

// ---------------------------------------------------------------- click removal

/// A speech-like signal: a 120 Hz voice with a gliding pitch, its harmonics under two formants, a
/// slow syllable envelope and a little breath noise.
fn speechy(i: usize) -> f64 {
    let t = i as f64 / f64::from(SR);
    let f0 = 120.0 + 15.0 * (TAU * 0.7 * t).sin();
    let phase = TAU * (120.0 * t - 15.0 / (TAU * 0.7) * (TAU * 0.7 * t).cos());
    let mut v = 0.0;
    for k in 1..=24 {
        let f = f0 * k as f64;
        let formant = (-((f - 700.0) / 300.0).powi(2)).exp() + 0.6 * (-((f - 1800.0) / 500.0).powi(2)).exp() + 0.05;
        v += formant / k as f64 * (phase * k as f64).sin();
    }
    0.25 * v * (0.55 + 0.45 * (TAU * 4.0 * t).sin()) + 1e-6 * white(i, 7)
}

#[test]
fn clicks_are_found_and_rebuilt() {
    let frames = 3 * SR as usize;
    let clean = stereo(frames, |i| (speechy(i), speechy(i)));
    let mut x = clean.clone();
    // 20 clicks, 1-24 samples (0.5 ms) wide, every 120 ms from 0.2 s.
    let clicks: Vec<(usize, usize)> = (0..20).map(|k| (SR as usize / 5 + k * SR as usize * 120 / 1000 + k * 37, 1 + (k * 7) % 24)).collect();
    for (k, (at, w)) in clicks.iter().enumerate() {
        let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
        for j in 0..*w {
            // A crackle: a burst of noise under a decaying envelope.
            let v = sign * 0.5 * (0.3 + 0.7 * white(at + j, 13).abs()) * if white(at + j, 14) > -0.3 { 1.0 } else { -1.0 } * (1.0 - 0.5 * j as f64 / *w as f64);
            x[2 * (at + j)] += v as f32;
            x[2 * (at + j) + 1] += v as f32;
        }
    }
    let y = mixdown(&Declick, &[], &x, 4096);
    for (at, w) in &clicks {
        let (a, b) = (at - 32, at + w + 32);
        let err: Vec<f32> = frames_of(&y, a, b).iter().zip(frames_of(&clean, a, b)).map(|(p, q)| p - q).collect();
        let d = db(rms(&err)) - db(rms(frames_of(&clean, a, b)));
        assert!(d <= -30.0, "click at {at} ({w} wide): {d} dB");
    }
}

#[test]
fn declick_seams_are_inaudible() {
    let x = stereo(SR as usize * 2, |i| {
        let c = if i % 9001 == 4000 { 0.5 } else { 0.0 };
        (speechy(i) + c, speechy(i + 50) - c)
    });
    let d = max_diff(&mixdown(&Declick, &[], &x, 1024), &mixdown(&Declick, &[], &x, 4096));
    assert!(d <= 1e-4, "{d}");
}

#[test]
fn a_clean_sine_passes_click_removal() {
    let x = stereo(SR as usize, |i| {
        let v = 0.5 * (TAU * 440.0 * i as f64 / f64::from(SR)).sin();
        (v, -v)
    });
    let y = mixdown(&Declick, &[], &x, 4096);
    let d = max_diff(&y, &x);
    assert!(d <= 1e-6, "{d}");
}

// ---------------------------------------------------------------- clip fix

#[test]
fn clipped_peaks_are_rebuilt() {
    let orig = stereo(SR as usize, |i| {
        let v = (TAU * 150.0 * i as f64 / f64::from(SR)).sin();
        (v, v)
    });
    let clipped: Vec<f32> = orig.iter().map(|v| v.clamp(-0.7, 0.7)).collect();
    let vals = [("threshold", s(db(0.7) - 0.01)), ("outputGain", s(0.0))];
    let y = mixdown(&Declip, &vals, &clipped, 4096);
    // Over the clipped samples away from the edges.
    let (mut err, mut sig) = (0.0, 0.0);
    for i in 4800..SR as usize - 4800 {
        if clipped[2 * i].abs() >= 0.7 {
            err += f64::from(y[2 * i] - orig[2 * i]).powi(2);
            sig += f64::from(orig[2 * i]).powi(2);
        }
    }
    let d = 10.0 * (err / sig).log10();
    assert!(d <= -25.0, "{d} dB");
    // The clipped version itself is far off.
    assert!(max_diff(&clipped, &orig) > 0.25);
}

#[test]
fn an_unclipped_signal_is_only_scaled() {
    let x = stereo(SR as usize / 2, |i| {
        let v = 0.5 * (TAU * 300.0 * i as f64 / f64::from(SR)).sin() + 0.1 * white(i, 8);
        (v, -v)
    });
    let y = mixdown(&Declip, &[], &x, 4096);
    let g = 10f64.powf(-3.0 / 20.0);
    let want: Vec<f32> = x.iter().map(|v| (f64::from(*v) * g) as f32).collect();
    assert_eq!(y, want);
}

// ---------------------------------------------------------------- convolution reverb

#[test]
fn an_impulse_returns_the_impulse_response() {
    let vals = [("predelay", s(20.0)), ("ir", Value::Enum(0))];
    let p = params_of(&CONV_REVERB, &vals);
    let ir = conv::impulse_response(&p, SR, None).unwrap();
    let mut x = vec![0.0f32; 2 * 2 * SR as usize];
    x[2 * 1000] = 1.0;
    x[2 * 1000 + 1] = 1.0;
    let w = CONV_REVERB.render(&Job, &x, SR, &steps(&CONV_REVERB, &vals)).unwrap();
    let pre = (0.02 * f64::from(SR)) as usize;
    assert!(ir[0][..pre].iter().all(|v| *v == 0.0), "the pre-delay is silent");
    for c in 0..2 {
        let d = ir[c].iter().enumerate().map(|(i, v)| (f64::from(w[2 * (1000 + i) + c]) - v).abs()).fold(0.0, f64::max);
        assert!(d <= 1e-5, "{c}: {d}");
    }
    // Unit energy on the louder side.
    let e = ir.iter().map(|c| c.iter().map(|v| v * v).sum::<f64>()).fold(0.0, f64::max);
    assert!((e - 1.0).abs() < 1e-9, "{e}");
}

#[test]
fn partitioned_convolution_matches_direct_convolution() {
    let x: Vec<f64> = (0..SR as usize / 2).map(|i| white(i, 11) * 0.5).collect();
    let ir: Vec<f64> = (0..SR as usize / 5).map(|i| white(i, 12) * (-(i as f64) / 2000.0).exp() * 0.1).collect();
    let fast = conv::convolve(&x, &ir, &|| false).unwrap();
    let mut d = 0.0f64;
    for n in 0..x.len() {
        let direct: f64 = (0..=n.min(ir.len() - 1)).map(|k| ir[k] * x[n - k]).sum();
        d = d.max((direct - fast[n]).abs());
    }
    assert!(d <= 1e-4, "{d}");
}

/// RT60 from the Schroeder backward integral (T30: −5 → −35 dB, doubled).
fn rt60(h: &[f64]) -> f64 {
    let mut e: Vec<f64> = h.iter().map(|v| v * v).collect();
    for i in (0..e.len() - 1).rev() {
        e[i] += e[i + 1];
    }
    let t = |level: f64| e.iter().position(|v| 10.0 * (v / e[0]).log10() <= level).unwrap_or(e.len()) as f64 / f64::from(SR);
    2.0 * (t(-35.0) - t(-5.0))
}

#[test]
fn the_built_in_rooms_are_repeatable_and_decay_as_stated() {
    for (k, want) in conv::RT60.iter().enumerate() {
        let a = conv::builtin_ir(k, SR);
        let b = conv::builtin_ir(k, SR);
        assert!(a[0].iter().zip(&b[0]).all(|(x, y)| x.to_bits() == y.to_bits()), "{k} repeats");
        assert_ne!(a[0], a[1], "{k}: the sides differ");
        for c in 0..2 {
            let got = rt60(&a[c]);
            assert!((got - want).abs() <= 0.1 * want, "{}: RT60 {got} vs {want}", conv::IRS[k]);
        }
    }
}

#[test]
fn reverb_mix_zero_is_the_dry_input() {
    let x = hiss(SR as usize / 4, -20.0);
    let w = CONV_REVERB.render(&Job, &x, SR, &steps(&CONV_REVERB, &[])).unwrap();
    let mut out = vec![0.0f32; x.len()];
    CONV_REVERB.mix(&x, &w, &steps(&CONV_REVERB, &[("mix", s(0.0))]), &mut out);
    assert_eq!(out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), x.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
}

#[test]
fn a_layer_impulse_response_comes_from_the_aux_audio() {
    let vals = [("ir", Value::Enum(conv::IR_LAYER))];
    let p = params_of(&CONV_REVERB, &vals);
    assert_eq!(CONV_REVERB.aux_layer(&p), Some("irLayer"));
    assert_eq!(CONV_REVERB.aux_layer(&params_of(&CONV_REVERB, &[])), None);
    // A two-tap "room": the impulse comes back as those taps (normalised).
    let mut aux = vec![0.0f32; 2 * 400];
    aux[0] = 0.6;
    aux[1] = 0.6;
    aux[2 * 300] = 0.8;
    aux[2 * 300 + 1] = 0.8;
    let mut x = vec![0.0f32; 2 * 4000];
    x[2 * 10] = 1.0;
    let w = CONV_REVERB.render_aux(&Job, &x, SR, &steps(&CONV_REVERB, &vals), Some(&aux)).unwrap();
    assert!((w[2 * 10] - 0.6).abs() < 1e-5 && (w[2 * 310] - 0.8).abs() < 1e-5, "{} {}", w[20], w[620]);
    // No layer audio: the wet signal is the dry one.
    assert_eq!(CONV_REVERB.render_aux(&Job, &x, SR, &steps(&CONV_REVERB, &vals), None).unwrap(), x);
}

// ---------------------------------------------------------------- goldens and naming

/// An FNV-1a hash of `x` quantised to 1e-4 (robust to the last bits).
fn fingerprint(x: &[f32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for v in x {
        for b in ((f64::from(*v) * 1e4).round() as i64).to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

/// The three golden inputs: an impulse, a 440 Hz sine and noise (0.5 s each).
fn golden_inputs() -> [Vec<f32>; 3] {
    let n = SR as usize / 2;
    let mut imp = vec![0.0f32; 2 * n];
    imp[2 * 2400] = 0.9;
    imp[2 * 2400 + 1] = -0.9;
    [imp, stereo(n, |i| (0.5 * (TAU * 440.0 * i as f64 / f64::from(SR)).sin(), 0.25 * (TAU * 440.0 * i as f64 / f64::from(SR)).cos())), hiss(n, -20.0)]
}

fn golden_of(id: &str) -> [u64; 3] {
    let e = audio_rack::get(id).unwrap();
    golden_inputs().map(|x| match e.cached() {
        Some(c) => {
            let mut vals = vec![];
            if id == NOISE_ID {
                vals.push((PROFILE, Value::Str(noise_profile(&hiss(SR as usize / 2, -30.0), SR).to_json())));
            }
            fingerprint(&c.render(&Job, &x, SR, &steps(e, &vals)).unwrap())
        }
        None => fingerprint(&mixdown(e, &[], &x, 4096)),
    })
}

#[test]
fn golden_outputs() {
    // Regenerate only for an intended change (the failure prints the new rows).
    let want: [(&str, [u64; 3]); 5] = [
        (NOISE_ID, [13026175467448447468, 8388956097082242482, 11572185341206648510]),
        (HUM_ID, [12995845849760924147, 7150005085001452969, 11324660726236300486]),
        (DECLICK_ID, [15391485026921173797, 14572908991172058517, 3679448106118927433]),
        (DECLIP_ID, [4958227713501646410, 18165350011657838053, 11665884310566477217]),
        (conv::ID, [7874066812496365180, 13701006819647020492, 1732198665718280665]),
    ];
    let mut bad = vec![];
    for (id, w) in want {
        let got = golden_of(id);
        if got != w {
            bad.push(format!("({id:?}, {got:?})"));
        }
    }
    assert!(bad.is_empty(), "goldens moved: {}", bad.join(", "));
}

#[test]
fn restoration_names_are_plain() {
    let names = [NOISE_ID, HUM_ID, DECLICK_ID, DECLIP_ID, conv::ID].map(|id| audio_rack::get(id).unwrap().spec().name);
    assert_eq!(names, ["Noise Reduction", "Hum Removal", "Click Removal", "Clip Fix", "Convolution Reverb"]);
    for id in [NOISE_ID, HUM_ID, DECLICK_ID, DECLIP_ID, conv::ID] {
        assert!(crate::find(id).is_some(), "{id} is in the registry");
        assert_eq!(audio_rack::cached::is_cached(id), id == NOISE_ID || id == conv::ID, "{id}");
    }
}

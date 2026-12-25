//! The EQ (`ec.audio.eq`), run straight through `process` with one step. Block
//! splits are emulated by [`blocks`] (pre-roll from a cleared state, as the mixdown does).

use std::f64::consts::TAU;

use effectcraft_keyframe::Value;

use super::*;

const SR: u32 = 48_000;

fn s(v: f64) -> Value {
    Value::Scalar(v)
}

fn on(v: bool) -> Value {
    Value::Bool(v)
}

fn e(v: u32) -> Value {
    Value::Enum(v)
}

/// The EQ's defaults with `vals` on top (every id in `vals` must be one of its parameters).
fn params_of(vals: &[(&str, Value)]) -> Params {
    let spec = Eq.spec();
    let mut p = Params::default();
    for ps in &spec.params {
        p.values.insert(ps.id.to_string(), crate::default_value(ps, [64.0, 64.0]));
    }
    for (k, v) in vals {
        assert!(spec.params.iter().any(|ps| ps.id == *k), "EQ has no parameter {k}");
        p.values.insert(k.to_string(), v.clone());
    }
    p
}

/// Every band off.
fn all_off() -> Vec<(&'static str, Value)> {
    BAND_IDS.iter().map(|ids| (ids[ENABLE], on(false))).collect()
}

/// Band `k` (1-based) enabled as `kind` at `f` Hz, `gain` dB, `q`, slope popup index `slope`.
fn band_vals(k: usize, kind: BandType, f: f64, gain: f64, q: f64, slope: u32) -> Vec<(&'static str, Value)> {
    let ids = &BAND_IDS[k - 1];
    vec![(ids[ENABLE], on(true)), (ids[TYPE], e(kind.index())), (ids[FREQUENCY], s(f)), (ids[GAIN], s(gain)), (ids[Q], s(q)), (ids[SLOPE], e(slope))]
}

/// Only band 1, as given.
fn only(kind: BandType, f: f64, gain: f64, q: f64, slope: u32) -> Params {
    let mut v = all_off();
    v.extend(band_vals(1, kind, f, gain, q, slope));
    params_of(&v)
}

fn run(params: &Params, buf: &mut [f32]) {
    let steps = [Step { at: 0, params: params.clone() }];
    Eq.process(&steps, buf, SR, 0.0);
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

/// Deterministic white noise in −1 … 1.
fn noise(i: usize) -> f64 {
    let mut x = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03;
    x ^= x >> 31;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 29;
    (x >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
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

/// The measured gain (dB) of `params` for a 0.5-amplitude sine at `freq` (an integer number of
/// Hz): rendered for the pre-roll plus one second, measured over the last second.
fn tone_db(params: &Params, freq: f64) -> f64 {
    let pre = ((Eq.preroll(params, SR).max(0.25)) * f64::from(SR)).ceil() as usize;
    let n = pre + SR as usize;
    let mut buf = stereo(n, |i| {
        let v = 0.5 * (TAU * freq * i as f64 / f64::from(SR)).sin();
        (v, v)
    });
    run(params, &mut buf);
    let l = amp_at(&buf, 0, freq, pre, n);
    let r = amp_at(&buf, 1, freq, pre, n);
    assert!((l - r).abs() <= 1e-6 * l.max(1e-9), "channels differ at {freq}: {l} {r}");
    20.0 * (l / 0.5).max(1e-12).log10()
}

/// `input` rendered in `block`-frame blocks: each block from a cleared state with the effect's
/// pre-roll in front of it (as far back as the input goes), the pre-roll dropped.
fn blocks(params: &Params, input: &[f32], block: usize) -> Vec<f32> {
    let pre_all = (Eq.preroll(params, SR) * f64::from(SR)).ceil() as usize;
    let steps = [Step { at: 0, params: params.clone() }];
    let total = input.len() / 2;
    let mut out = Vec::with_capacity(input.len());
    let mut at = 0;
    while at < total {
        let n = block.min(total - at);
        let pre = pre_all.min(at);
        let mut buf = input[(at - pre) * 2..(at + n) * 2].to_vec();
        Eq.process(&steps, &mut buf, SR, (at - pre) as f64 / f64::from(SR));
        out.extend_from_slice(&buf[pre * 2..]);
        at += n;
    }
    out
}

fn max_diff(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| f64::from((x - y).abs())).fold(0.0, f64::max)
}

/// −3.0103 dB: a Butterworth cut at its cut-off frequency.
const CORNER: f64 = -3.010_299_956_639_812;

#[test]
fn eq_popups_are_append_only() {
    // The stored value is the index: these entries may never move. New entries go at the end.
    assert_eq!(TYPES[..8], ["Low Cut", "High Cut", "Low Shelf", "High Shelf", "Bell", "Notch", "Band Pass", "Tilt"]);
    assert_eq!(SLOPES[..6], ["6 dB/oct", "12 dB/oct", "18 dB/oct", "24 dB/oct", "36 dB/oct", "48 dB/oct"]);
    for (i, t) in BandType::ALL.iter().enumerate() {
        assert_eq!(t.index() as usize, i);
        assert_eq!(BandType::from_index(i as u32), *t);
    }
    assert_eq!([6, 12, 18, 24, 36, 48].map(slope_index), [0, 1, 2, 3, 4, 5]);
}

#[test]
fn ids_are_flat_and_the_spec_is_an_audio_effect() {
    let spec = Eq.spec();
    assert_eq!((spec.id, spec.name, spec.category), (ID, "EQ", "Audio"));
    assert_eq!(spec.params.len(), BANDS * 6 + 2);
    for ps in &spec.params {
        assert!(!ps.id.contains('/'), "{} must be flat (the mixdown reads only direct properties)", ps.id);
    }
    assert!(crate::audio_fx::is_audio_effect(ID));
    assert!(crate::audio_rack::get(ID).is_some());
    assert!(crate::find(ID).is_some());
    // Defaults: band 1 a Low Cut at 80 Hz (off), bands 2-4 Bells at 0 dB (on), the rest off.
    let p = params_of(&[]);
    assert_eq!(band(&p, 0), None);
    assert_eq!(band(&p, 1).map(|b| (b.kind, b.gain)), Some((BandType::Bell, 0.0)));
    assert!(band(&p, 3).is_some() && (4..BANDS).all(|k| band(&p, k).is_none()));
    assert_eq!(p.e(BAND_IDS[0][TYPE]), BandType::LowCut.index());
    assert_eq!(p.f(BAND_IDS[0][FREQUENCY]), 80.0);
    assert_eq!(free_slot(&p), Some(4), "a new band goes after the last enabled one");
    let mut full = p.clone();
    for k in 4..BANDS {
        full.values.insert(BAND_IDS[k][ENABLE].into(), on(true));
    }
    assert_eq!(free_slot(&full), Some(0), "then the first free slot");
    full.values.insert(BAND_IDS[0][ENABLE].into(), on(true));
    assert_eq!(free_slot(&full), None);
}

#[test]
fn band_types_match_the_analytic_values() {
    let bw = std::f64::consts::FRAC_1_SQRT_2;
    // (type, f0, gain, Q, slope, test frequency, analytic dB)
    let cases: &[(BandType, f64, f64, f64, u32, f64, f64)] = &[
        (BandType::Bell, 1000.0, 6.0, 1.0, 1, 1000.0, 6.0),
        (BandType::Bell, 1000.0, -9.0, 2.0, 1, 1000.0, -9.0),
        (BandType::LowShelf, 1000.0, 6.0, bw, 1, 20.0, 6.0),
        (BandType::LowShelf, 1000.0, 6.0, bw, 1, 1000.0, 3.0),
        (BandType::HighShelf, 1000.0, 6.0, bw, 1, 20_000.0, 6.0),
        (BandType::HighShelf, 1000.0, -6.0, bw, 1, 1000.0, -3.0),
        (BandType::BandPass, 1000.0, 0.0, 2.0, 1, 1000.0, 0.0),
        (BandType::BandPass, 1000.0, 4.0, 2.0, 1, 1000.0, 4.0),
        (BandType::LowCut, 1000.0, 0.0, bw, 1, 1000.0, CORNER),
        (BandType::LowCut, 1000.0, 0.0, bw, 2, 1000.0, CORNER),
        (BandType::HighCut, 1000.0, 0.0, bw, 3, 1000.0, CORNER),
        (BandType::HighCut, 1000.0, 0.0, bw, 0, 1000.0, CORNER),
        (BandType::Tilt, 1000.0, 6.0, bw, 1, 1000.0, 0.0),
        (BandType::Tilt, 1000.0, 6.0, bw, 1, 20.0, -3.0),
        (BandType::Tilt, 1000.0, 6.0, bw, 1, 20_000.0, 3.0),
        // Far from a band the response is flat.
        (BandType::Bell, 1000.0, 6.0, 4.0, 1, 50.0, 0.0),
    ];
    for &(kind, f0, gain, q, slope, f, want) in cases {
        let got = tone_db(&only(kind, f0, gain, q, slope), f);
        assert!((got - want).abs() < 0.1, "{kind:?} {f0} Hz {gain} dB Q {q} at {f} Hz: {got:.3} dB, want {want:.3}");
    }
    // A notch's centre is far down (analytically −∞).
    let notch = tone_db(&only(BandType::Notch, 1000.0, 0.0, 2.0, 1), 1000.0);
    assert!(notch < -40.0, "notch centre {notch}");
}

#[test]
fn low_cut_slopes_are_6_db_per_order_and_octave() {
    // Slope popup index, order (6 dB/oct each).
    for (slope, order) in [(0u32, 1.0), (1, 2.0), (3, 4.0), (5, 8.0)] {
        let p = only(BandType::LowCut, 1000.0, 0.0, 0.707, slope);
        let one = tone_db(&p, 500.0);
        let two = tone_db(&p, 250.0);
        let per_octave = one - two;
        assert!((per_octave - 6.0 * order).abs() < 1.0, "order {order}: {per_octave:.2} dB between 1 and 2 octaves below");
        assert!((two + 12.0 * order).abs() < 1.0, "order {order}: {two:.2} dB two octaves below");
        // The high cut two octaves above: the Butterworth magnitude at the bilinear-warped
        // frequency (the warp makes it a little steeper up there than −12 dB per order).
        let hc = only(BandType::HighCut, 1000.0, 0.0, 0.707, slope);
        let up = tone_db(&hc, 4000.0);
        let pi_sr = std::f64::consts::PI / f64::from(SR);
        let r = (pi_sr * 4000.0).tan() / (pi_sr * 1000.0).tan();
        let want = -10.0 * (1.0 + r.powf(2.0 * order)).log10();
        assert!((up - want).abs() < 0.1, "high cut order {order}: {up:.2} dB two octaves above, want {want:.2}");
    }
}

#[test]
fn disabled_bands_pass_through_bit_exact() {
    let input = stereo(9_600, |i| (noise(2 * i) * 0.8, noise(2 * i + 1) * 0.3));
    for auto in [false, true] {
        let mut v = all_off();
        v.push((AUTO_GAIN, on(auto)));
        let mut buf = input.clone();
        run(&params_of(&v), &mut buf);
        assert_eq!(buf, input, "auto gain {auto}");
    }
    // Output Gain alone is a plain gain.
    let mut v = all_off();
    v.push((OUTPUT_GAIN, s(-6.0)));
    let mut buf = input.clone();
    run(&params_of(&v), &mut buf);
    let g = 10f64.powf(-6.0 / 20.0);
    for (o, i) in buf.iter().zip(&input) {
        assert!((f64::from(*o) - f64::from(*i) * g).abs() < 1e-6);
    }
}

#[test]
fn silence_and_dc_stay_clean() {
    let mut v = Vec::new();
    v.extend(band_vals(1, BandType::LowCut, 30.0, 0.0, 0.707, 5));
    v.extend(band_vals(2, BandType::Notch, 50.0, 0.0, 30.0, 1));
    v.extend(band_vals(3, BandType::Bell, 200.0, 12.0, 8.0, 1));
    v.extend(band_vals(4, BandType::LowShelf, 100.0, -12.0, 0.707, 1));
    v.extend(band_vals(5, BandType::HighShelf, 8000.0, 9.0, 0.707, 1));
    v.extend(band_vals(6, BandType::BandPass, 1000.0, 3.0, 0.5, 1));
    v.extend(band_vals(7, BandType::Tilt, 2000.0, -6.0, 0.707, 1));
    v.extend(band_vals(8, BandType::HighCut, 15_000.0, 0.0, 0.707, 2));
    v.push((AUTO_GAIN, on(true)));
    let p = params_of(&v);
    // Silence in: exact silence out.
    let mut buf = vec![0.0f32; 2 * 48_000];
    run(&p, &mut buf);
    assert!(buf.iter().all(|x| *x == 0.0));
    // A DC step, then silence: finite, and never a subnormal sample.
    let mut buf = stereo(4 * 48_000, |i| if i < 48_000 { (0.5, -0.5) } else { (0.0, 0.0) });
    run(&p, &mut buf);
    for (i, x) in buf.iter().enumerate() {
        assert!(x.is_finite(), "sample {i} is {x}");
        assert!(*x == 0.0 || x.is_normal(), "sample {i} is subnormal: {x:e}");
    }
    // Every running state is zero again long after the input stopped: the last samples are quiet.
    let tail = &buf[buf.len() - 2_000..];
    assert!(tail.iter().all(|x| x.abs() < 1e-3), "tail {:?}", tail.iter().map(|x| x.abs()).fold(0.0f32, f32::max));
}

#[test]
fn blocks_of_1024_and_4096_agree() {
    let mut v = Vec::new();
    v.extend(band_vals(1, BandType::LowCut, 80.0, 0.0, 0.707, 3));
    v.extend(band_vals(2, BandType::Bell, 300.0, 6.0, 2.0, 1));
    v.extend(band_vals(5, BandType::Notch, 60.0, 0.0, 30.0, 1));
    v.extend(band_vals(6, BandType::HighShelf, 6000.0, -4.0, 0.707, 1));
    v.push((AUTO_GAIN, on(true)));
    let p = params_of(&v);
    let input = stereo(3 * 48_000, |i| (noise(2 * i) * 0.5, noise(2 * i + 1) * 0.5));
    let a = blocks(&p, &input, 1024);
    let b = blocks(&p, &input, 4096);
    let d = max_diff(&a, &b);
    assert!(d <= 1e-4, "1024 vs 4096 blocks differ by {d}");
}

#[test]
fn auto_gain_centres_a_high_shelf() {
    let mut v = band_vals(2, BandType::HighShelf, 2000.0, 6.0, 0.707, 1);
    v.push((AUTO_GAIN, on(true)));
    let p = params_of(&v);
    let grid = auto_grid(SR);
    let freqs: Vec<f64> = grid.iter().map(|(f, _)| *f).collect();
    let mean = k_weighted_mean(&grid, &response_db(&p, &freqs, SR));
    assert!(mean.abs() <= 0.2, "K-weighted mean with Auto Gain: {mean}");
    // It does compensate something: the boost alone raises the weighted mean by more than a dB.
    let auto = auto_gain_db(&p, SR);
    assert!(auto < -1.0 && auto > -6.0, "auto gain {auto}");
    // Off: no compensation.
    let mut off = p.clone();
    off.values.insert(AUTO_GAIN.into(), on(false));
    assert_eq!(auto_gain_db(&off, SR), 0.0);
}

#[test]
fn response_matches_the_filter() {
    let mut v = Vec::new();
    v.extend(band_vals(1, BandType::LowCut, 60.0, 0.0, 0.707, 2));
    v.extend(band_vals(2, BandType::Bell, 400.0, -4.0, 1.5, 1));
    v.extend(band_vals(5, BandType::Tilt, 2000.0, 2.0, 0.707, 1));
    v.extend(band_vals(6, BandType::HighShelf, 9000.0, 3.0, 0.707, 1));
    v.extend(band_vals(7, BandType::BandPass, 1500.0, 2.0, 0.3, 1));
    v.push((OUTPUT_GAIN, s(1.5)));
    v.push((AUTO_GAIN, on(true)));
    let p = params_of(&v);
    let freqs = [40.0, 100.0, 250.0, 400.0, 700.0, 1500.0, 3000.0, 6000.0, 10_000.0, 16_000.0];
    let curve = response_db(&p, &freqs, SR);
    for (f, want) in freqs.iter().zip(&curve) {
        let got = tone_db(&p, *f);
        assert!((got - want).abs() < 0.1, "at {f} Hz: rendered {got:.3} dB, response_db {want:.3}");
    }
}

#[test]
fn preroll_follows_the_slowest_band() {
    let p = params_of(&all_off());
    assert_eq!(Eq.preroll(&p, SR), 0.0);
    let notch = only(BandType::Notch, 50.0, 0.0, 30.0, 1);
    assert!((Eq.preroll(&notch, SR) - settle_seconds(50.0, 30.0)).abs() < 1e-12);
    let cut = only(BandType::LowCut, 20.0, 0.0, 0.707, 5);
    assert!((Eq.preroll(&cut, SR) - settle_seconds(20.0, butterworth_max_q(8))).abs() < 1e-12);
    // Capped at 10 s.
    let deep = only(BandType::Notch, 10.0, 0.0, 100.0, 1);
    assert_eq!(Eq.preroll(&deep, SR), MAX_PREROLL);
}

/// Each preset's designed curve, sampled: (frequency, dB) within ±0.5 dB. The numbers are the
/// analogue prototypes (Butterworth, the cookbook bell and shelves) at the bilinear-warped
/// frequency, worked out by hand.
#[test]
fn presets_match_their_designed_curves() {
    let table: &[(&str, &[(f64, f64)])] = &[
        ("voiceLowRolloff", &[(50.0, -24.17), (100.0, -3.38), (1000.0, -0.04)]),
        ("voicePresence", &[(250.0, 0.01), (1000.0, 0.19), (4000.0, 3.0)]),
        ("voiceDeMud", &[(100.0, -0.27), (300.0, -3.0), (3000.0, -0.02)]),
        ("voiceTelephone", &[(100.0, -38.17), (300.0, -3.01), (1000.0, 0.0), (3400.0, -3.01)]),
        ("humNotch50", &[(75.0, -0.02), (1000.0, 0.0)]),
        ("humNotch60", &[(90.0, -0.02), (1000.0, 0.0)]),
        ("bassBoost", &[(20.0, 5.99), (100.0, 3.0), (1000.0, 0.0)]),
        ("trebleBoost", &[(1000.0, 0.0), (8000.0, 3.0), (20_000.0, 6.0)]),
        ("rumbleCut", &[(20.0, -24.10), (40.0, -3.01), (200.0, 0.0)]),
    ];
    assert_eq!(table.len(), PRESETS.len(), "every preset has a designed curve here");
    for (id, points) in table {
        let pr = preset(id).unwrap_or_else(|| panic!("no preset {id}"));
        let p = preset_params(pr);
        let freqs: Vec<f64> = points.iter().map(|(f, _)| *f).collect();
        let got = response_db(&p, &freqs, SR);
        for ((f, want), g) in points.iter().zip(&got) {
            assert!((g - want).abs() <= 0.5, "{id} at {f} Hz: {g:.2} dB, designed {want:.2}");
        }
    }
    // The hum notches are deep at the mains frequency and its harmonics.
    for (id, f0) in [("humNotch50", 50.0), ("humNotch60", 60.0)] {
        let p = preset_params(preset(id).unwrap_or_else(|| panic!("{id}")));
        for v in response_db(&p, &[f0, 2.0 * f0, 3.0 * f0], SR) {
            assert!(v <= -30.0, "{id}: {v}");
        }
    }
}

#[test]
fn voice_low_rolloff_is_minus_3_at_100_hz_and_steep_below() {
    let p = preset_params(preset("voiceLowRolloff").unwrap_or_else(|| panic!("missing")));
    let r = response_db(&p, &[50.0, 100.0], SR);
    assert!((r[1] + 3.0).abs() <= 0.5, "100 Hz: {}", r[1]);
    assert!(r[0] <= -22.0, "50 Hz: {}", r[0]);
    // The rendered effect agrees with the curve.
    assert!((tone_db(&p, 100.0) - r[1]).abs() < 0.1);
    // (unverified) whether it matches the reference editor's curve within ±1 dB: no sampled points
    // of that curve are available yet; add them here as a second table when they are.
}

#[test]
fn presets_set_every_slot_and_reset_the_output() {
    for pr in PRESETS {
        let vals = preset_values(pr);
        for ids in &BAND_IDS {
            assert!(vals.iter().any(|(id, _)| *id == ids[ENABLE]), "{}: {} not set", pr.id, ids[ENABLE]);
        }
        assert!(vals.iter().any(|(id, v)| *id == OUTPUT_GAIN && *v == Value::Scalar(0.0)));
        assert!(vals.iter().any(|(id, v)| *id == AUTO_GAIN && *v == Value::Bool(false)));
        assert!(pr.bands.len() <= BANDS);
        let p = preset_params(pr);
        assert_eq!((0..BANDS).filter(|k| band(&p, *k).is_some()).count(), pr.bands.len(), "{}", pr.id);
    }
    // Ids are unique.
    let mut ids: Vec<&str> = PRESETS.iter().map(|p| p.id).collect();
    ids.sort_unstable();
    ids.dedup();
    assert_eq!(ids.len(), PRESETS.len());
}

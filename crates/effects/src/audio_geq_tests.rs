//! The Graphic EQ (`ec.audio.graphiceq`): the ISO tables, the slider → curve
//! contract (each centre reads its slider), that the exact response ([`response_db`]) is what the
//! mixdown does, the 10 ↔ 31 switch, bit-exact pass-through, block independence.

use std::f64::consts::TAU;

use effectcraft_keyframe::Value;

use super::*;

const SR: u32 = 48_000;

fn s(v: f64) -> Value {
    Value::Scalar(v)
}

/// The Graphic EQ's defaults with `vals` on top (every id in `vals` must be one of its parameters).
fn params_of(vals: &[(&str, Value)]) -> Params {
    let spec = GraphicEq.spec();
    let mut p = Params::default();
    for ps in &spec.params {
        p.values.insert(ps.id.to_string(), crate::default_value(ps, [64.0, 64.0]));
    }
    for (k, v) in vals {
        assert!(spec.params.iter().any(|ps| ps.id == *k), "Graphic EQ has no parameter {k}");
        p.values.insert(k.to_string(), v.clone());
    }
    p
}

/// `mode` (popup index) with sliders `at`: (index into [`CENTRES`], dB).
fn with(mode: u32, at: &[(usize, f64)]) -> Params {
    let mut v = vec![(BANDS_ID, Value::Enum(mode))];
    v.extend(at.iter().map(|(i, db)| (IDS[*i], s(*db))));
    params_of(&v)
}

fn run(params: &Params, buf: &mut [f32]) {
    let steps = [Step { at: 0, params: params.clone() }];
    GraphicEq.process(&steps, buf, SR, 0.0);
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
fn noise(i: usize) -> f64 {
    let mut x = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03;
    x ^= x >> 31;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 29;
    (x >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
}

/// Amplitude of the `freq` component of channel 0 over frames `from .. to` (a whole number of
/// cycles).
fn amp_at(buf: &[f32], freq: f64, from: usize, to: usize) -> f64 {
    let (mut re, mut im) = (0.0, 0.0);
    for i in from..to {
        let x = f64::from(buf[i * 2]);
        let w = TAU * freq * i as f64 / f64::from(SR);
        re += x * w.cos();
        im += x * w.sin();
    }
    2.0 * (re * re + im * im).sqrt() / (to - from) as f64
}

/// The measured gain (dB) of `params` for a 0.5-amplitude sine at `freq`: the pre-roll, then two
/// seconds (every centre has a whole number of cycles in two seconds), measured over the last two.
fn tone_db(params: &Params, freq: f64) -> f64 {
    let pre = (GraphicEq.preroll(params, SR).max(0.25) * f64::from(SR)).ceil() as usize;
    let n = pre + 2 * SR as usize;
    let mut buf = stereo(n, |i| 0.5 * (TAU * freq * i as f64 / f64::from(SR)).sin());
    run(params, &mut buf);
    20.0 * (amp_at(&buf, freq, pre, n) / 0.5).max(1e-12).log10()
}

/// The response (dB) of `params` at one frequency.
fn at(params: &Params, f: f64) -> f64 {
    response_db(params, &[f], SR)[0]
}

#[test]
fn the_tables_are_iso_and_the_popup_is_append_only() {
    assert_eq!(MODES, ["10 bands (octave)", "31 bands (1/3 octave)"]);
    assert_eq!(CENTRES.len(), 31);
    assert_eq!((CENTRES[0], CENTRES[30]), (20.0, 20_000.0));
    assert!(CENTRES.windows(2).all(|w| w[0] < w[1]));
    // The third-octave centres are 10^(n/10) rounded to the ISO preferred numbers.
    for (n, f) in CENTRES.iter().enumerate() {
        let exact = 10f64.powf((n as f64 + 13.0) / 10.0);
        assert!((f / exact - 1.0).abs() < 0.03, "{f} vs {exact}");
    }
    let octave: Vec<f64> = OCTAVE.iter().map(|i| CENTRES[*i]).collect();
    assert_eq!(octave, [31.5, 63.0, 125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0, 16_000.0]);
    assert_eq!(MODES.len(), 2);
    for (i, m) in [Mode::Octave, Mode::Third].iter().enumerate() {
        assert_eq!(m.index() as usize, i);
        assert_eq!(Mode::from_index(i as u32), *m);
    }
    assert_eq!(Mode::from_index(99), Mode::Octave);
    // The constant Qs are the ones for one octave and one third of an octave.
    let q = |n: f64| 2f64.powf(n / 2.0) / (2f64.powf(n) - 1.0);
    assert!((Mode::Octave.q() - q(1.0)).abs() < 1e-9);
    assert!((Mode::Third.q() - q(1.0 / 3.0)).abs() < 1e-6, "{} vs {}", Mode::Third.q(), q(1.0 / 3.0));
}

#[test]
fn ids_are_flat_and_the_spec_is_an_audio_effect() {
    let spec = GraphicEq.spec();
    assert_eq!((spec.id, spec.name, spec.category), (ID, "Graphic EQ", "Audio"));
    assert_eq!(spec.params.len(), SLIDERS + 2);
    for ps in &spec.params {
        assert!(!ps.id.contains('/'), "{} must be flat (the mixdown reads only direct properties)", ps.id);
    }
    assert!(crate::audio_fx::is_audio_effect(ID));
    assert!(crate::audio_rack::get(ID).is_some());
    assert!(crate::find(ID).is_some());
    assert_eq!(IDS[0], "g01");
    assert_eq!(IDS[30], "g31");
    // With 10 bands only the octave sliders are listed; with 31 all of them.
    let e = |mode: u32| move |_: &str| mode;
    let listed = |mode: u32| IDS.iter().filter(|id| shown(id, &e(mode))).count();
    assert_eq!((listed(0), listed(1)), (10, 31));
    assert!(shown(OUTPUT_GAIN, &e(0)) && shown(BANDS_ID, &e(0)));
    assert!(crate::catalog::param_shown(ID, "g01", &|_| Some(Value::Enum(1))));
    assert!(!crate::catalog::param_shown(ID, "g01", &|_| Some(Value::Enum(0))));
    assert!(crate::catalog::param_shown(ID, "g03", &|_| Some(Value::Enum(0))), "g03 is the 31.5 Hz octave centre");
}

#[test]
fn each_centre_reads_its_slider_with_the_neighbours_at_zero() {
    for mode in [0u32, 1] {
        let slots = Mode::from_index(mode).slots();
        for db in [6.0, -6.0] {
            for slot in slots {
                let p = with(mode, &[(*slot, db)]);
                let got = at(&p, CENTRES[*slot]);
                assert!((got - db).abs() <= 0.5, "mode {mode}, {} Hz at {db} dB reads {got} dB", CENTRES[*slot]);
                // The neighbouring centres stay at 0 (the compensation is what keeps them there).
                for other in slots.iter().filter(|o| **o != *slot) {
                    let near = at(&p, CENTRES[*other]);
                    assert!(near.abs() <= 0.6, "mode {mode}: {} Hz moved the {} Hz centre by {near} dB", CENTRES[*slot], CENTRES[*other]);
                }
            }
        }
    }
}

#[test]
fn all_sliders_at_plus_6_stay_within_1_5_db_of_6_between_the_centres() {
    for (mode, lo, hi) in [(0u32, 31.5f64, 16_000.0f64), (1, 20.0, 20_000.0)] {
        let slots = Mode::from_index(mode).slots();
        let p = with(mode, &slots.iter().map(|i| (*i, 6.0)).collect::<Vec<_>>());
        let freqs: Vec<f64> = (0..400).map(|i| lo * (hi / lo).powf(f64::from(i) / 399.0)).collect();
        for (f, db) in freqs.iter().zip(response_db(&p, &freqs, SR)) {
            assert!((db - 6.0).abs() <= 1.5, "mode {mode}: {db} dB at {f} Hz");
        }
        // A flat setting is flat everywhere.
        let flat = with(mode, &[]);
        assert!(response_db(&flat, &freqs, SR).iter().all(|v| v.abs() < 1e-9));
    }
}

#[test]
fn the_curve_is_what_the_mixdown_does() {
    // A made-up curve in 31-band mode: the rendered tone matches response_db at several centres
    // and between them.
    let at_slots: Vec<(usize, f64)> = (0..SLIDERS).map(|i| (i, [4.0, -3.0, 8.0, -6.0, 2.0][i % 5])).collect();
    let p = with(1, &at_slots);
    for f in [100.0, 1000.0, 3150.0, 5600.0, 12_500.0] {
        let want = at(&p, f);
        let got = tone_db(&p, f);
        assert!((got - want).abs() < 0.1, "{f} Hz: rendered {got} dB, curve {want} dB");
    }
    // Output Gain moves everything.
    let out = params_of(&[("outputGain", s(-6.0))]);
    assert!((tone_db(&out, 1000.0) + 6.0).abs() < 0.01);
    assert!((at(&out, 1000.0) + 6.0).abs() < 1e-9);
}

#[test]
fn switching_from_10_to_31_bands_keeps_the_octave_values() {
    let octave: Vec<(usize, f64)> = OCTAVE.iter().enumerate().map(|(k, i)| (*i, if k % 2 == 0 { 5.0 } else { -4.0 })).collect();
    let ten = with(0, &octave);
    let mut thirty_one = ten.clone();
    thirty_one.values.insert(BANDS_ID.into(), Value::Enum(1));
    for (i, db) in &octave {
        assert_eq!(thirty_one.f(IDS[*i]), *db, "the switch keeps g{:02}", i + 1);
        assert!((at(&ten, CENTRES[*i]) - db).abs() <= 0.5, "10 bands: {} Hz", CENTRES[*i]);
        assert!((at(&thirty_one, CENTRES[*i]) - db).abs() <= 0.5, "31 bands: {} Hz", CENTRES[*i]);
    }
    // With 10 bands the other 21 sliders are ignored (and keep their values for later).
    let mut hidden = ten.clone();
    hidden.values.insert(IDS[0].into(), s(9.0));
    hidden.values.insert(IDS[3].into(), s(-9.0));
    let freqs = [20.0, 40.0, 100.0, 1000.0];
    assert_eq!(response_db(&hidden, &freqs, SR), response_db(&ten, &freqs, SR));
    let mut buf = stereo(4800, |i| 0.3 * noise(i));
    let mut want = buf.clone();
    run(&hidden, &mut buf);
    run(&ten, &mut want);
    assert_eq!(buf, want);
}

#[test]
fn all_zero_is_a_bit_exact_pass_through_and_gain_only_is_a_gain() {
    for mode in [0, 1] {
        let p = with(mode, &[]);
        let input = stereo(20_000, |i| 0.8 * noise(i));
        let mut buf = input.clone();
        run(&p, &mut buf);
        assert_eq!(buf.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), input.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
        assert_eq!(GraphicEq.preroll(&p, SR), 0.0);
    }
    let g = params_of(&[("outputGain", s(6.0))]);
    let input = stereo(2000, |i| 0.1 * noise(i));
    let mut buf = input.clone();
    run(&g, &mut buf);
    let k = 10f64.powf(6.0 / 20.0);
    for (a, b) in buf.iter().zip(&input) {
        assert!((f64::from(*a) - f64::from(*b) * k).abs() < 1e-6);
    }
}

#[test]
fn bands_above_0_45_of_the_rate_are_skipped() {
    // At 44.1 kHz the 20 kHz centre is above 0.45 x the rate (19.8 kHz).
    let c = Compensator::new(Mode::Third, 44_100);
    assert_eq!(c.slots().len(), 30);
    assert!(!c.slots().contains(&30));
    assert_eq!(Compensator::new(Mode::Third, 48_000).slots().len(), 31);
    assert_eq!(Compensator::new(Mode::Octave, 22_050).slots().len(), 9, "only the octave centres up to 8 kHz fit below 9.9 kHz");
    // A slider on a skipped band does nothing, and everything stays finite.
    let p = with(1, &[(30, 12.0)]);
    let r = response_db(&p, &[20.0, 1000.0, 20_000.0], 44_100);
    assert!(r.iter().all(|v| v.is_finite() && v.abs() < 1e-9), "{r:?}");
}

#[test]
fn blocks_of_1024_and_4096_agree() {
    let at_slots: Vec<(usize, f64)> = (0..SLIDERS).map(|i| (i, [5.0, -5.0, 3.0][i % 3])).collect();
    let p = with(1, &at_slots);
    let input = stereo(30_000, |i| 0.5 * noise(i));
    let pre_all = (GraphicEq.preroll(&p, SR) * f64::from(SR)).ceil() as usize;
    let steps = [Step { at: 0, params: p.clone() }];
    let blocks = |block: usize| {
        let mut out = Vec::with_capacity(input.len());
        let total = input.len() / 2;
        let mut from = 0;
        while from < total {
            let n = block.min(total - from);
            let pre = pre_all.min(from);
            let mut buf = input[(from - pre) * 2..(from + n) * 2].to_vec();
            GraphicEq.process(&steps, &mut buf, SR, 0.0);
            out.extend_from_slice(&buf[pre * 2..]);
            from += n;
        }
        out
    };
    let (a, b) = (blocks(1024), blocks(4096));
    let worst = a.iter().zip(&b).map(|(x, y)| f64::from((x - y).abs())).fold(0.0, f64::max);
    assert!(worst < 1e-4, "{worst}");
}

#[test]
fn silence_and_dc_stay_clean() {
    let p = with(1, &[(0, 12.0), (30, -12.0), (17, 12.0)]);
    let mut buf = vec![0.0f32; 20_000];
    run(&p, &mut buf);
    assert!(buf.iter().all(|v| *v == 0.0));
    let mut nan = vec![f32::NAN; 400];
    run(&p, &mut nan);
    assert!(nan.iter().all(|v| v.is_finite()));
}

#[test]
fn the_inverse_matrix_undoes_the_interaction() {
    // The compensated gains of one lone slider are the interaction's inverse: the bell gains are
    // larger at the slider and slightly opposite beside it.
    let c = Compensator::new(Mode::Third, SR);
    let mut t = [0.0; SLIDERS];
    t[15] = 6.0;
    let g = c.gains(&t);
    assert!(g[15] > 6.0 && g[15] < 8.0, "{}", g[15]);
    assert!(g[14] < 0.0 && g[16] < 0.0, "{} {}", g[14], g[16]);
    assert_eq!(c.gains(&[0.0; SLIDERS]), [0.0; SLIDERS]);
    // A singular matrix falls back to the identity instead of failing.
    assert_eq!(invert(&[1.0, 2.0, 2.0, 4.0], 2), None);
    let id = invert(&[2.0, 0.0, 0.0, 4.0], 2).unwrap_or_default();
    assert_eq!(id, vec![0.5, 0.0, 0.0, 0.25]);
}

/// The bells keep their bandwidth in octaves up to the Nyquist frequency: a
/// low band runs the mode's Q, a high one a lower (wider) SVF Q, and the digital bell's half-gain
/// points sit that many octaves apart (a constant analogue Q gave the 16 kHz octave bell at 48 kHz
/// little more than half an octave, and the all-+6 dB curve sagged to +3 dB above 8 kHz).
#[test]
fn the_bells_keep_their_bandwidth_near_nyquist() {
    let sr = f64::from(SR);
    for mode in [Mode::Octave, Mode::Third] {
        assert!((bell_q(mode, 31.5, sr) / mode.q() - 1.0).abs() < 1e-4, "{mode:?}");
        assert!(bell_q(mode, 16_000.0, sr) < 0.8 * mode.q(), "{mode:?}");
        let octaves = if mode == Mode::Octave { 1.0 } else { 1.0 / 3.0 };
        for f0 in [1_000.0, 8_000.0, 16_000.0] {
            // A small bell's gain in dB is half its peak at the band edges (≈ for the bilinear bell).
            let bell = Svf::new(SvfMode::Bell(1.0), sr, f0, bell_q(mode, f0, sr));
            let half = |f: f64| lin_to_db(bell.magnitude(f, sr)) - 0.5;
            // Walk out from the centre to the half-gain points on either side.
            let edge = |up: bool| {
                let mut f = f0;
                while half(f) > 0.0 && f > 1.0 && f < sr * 0.4999 {
                    f *= if up { 1.0005 } else { 1.0 / 1.0005 };
                }
                f
            };
            let width = (edge(true) / edge(false)).log2();
            assert!((width / octaves - 1.0).abs() < 0.1, "{mode:?} at {f0} Hz: {width} octaves");
        }
    }
}

/// A flat stretch (every slider 0 dB) with Output Gain ≠ 0 clears the bells, so
/// what follows it doesn't depend on audio from before the stretch: a render that starts inside
/// the stretch (as a block with no pre-roll does: a flat start needs none) is bit-identical after it.
#[test]
fn a_flat_stretch_with_output_gain_clears_the_bells() {
    let boosted = |db: f64| with(0, &[(17, db)]);
    let mut flat = boosted(0.0);
    flat.values.insert(OUTPUT_GAIN.into(), s(3.0));
    let mut back = boosted(6.0);
    back.values.insert(OUTPUT_GAIN.into(), s(3.0));
    let src = stereo(20_000, noise);
    let mut whole = src.clone();
    let steps = [
        Step { at: 0, params: boosted(6.0) },
        Step { at: 4800, params: flat.clone() },
        Step { at: 9600, params: flat.clone() },
        Step { at: 9616, params: back.clone() },
    ];
    GraphicEq.process(&steps, &mut whole, SR, 0.0);
    let mut late = src[4800 * 2..].to_vec();
    let shifted = [Step { at: 0, params: flat.clone() }, Step { at: 4800, params: flat }, Step { at: 4816, params: back }];
    GraphicEq.process(&shifted, &mut late, SR, 0.1);
    assert_eq!(&whole[9600 * 2..], &late[4800 * 2..], "the output after a flat stretch depends only on the audio after it");
}

/// Switching the band layout clears the bells: back on 31 bands, a slider the
/// 10-band layout doesn't use no longer resumes the state it had before the switch.
#[test]
fn a_band_layout_switch_clears_the_bells() {
    let third = with(1, &[(1, 6.0), (17, 3.0)]);
    let octave = with(0, &[(1, 6.0), (17, 3.0)]);
    let src = stereo(20_000, noise);
    let mut whole = src.clone();
    let steps = [Step { at: 0, params: third.clone() }, Step { at: 4800, params: octave.clone() }, Step { at: 9600, params: third.clone() }];
    GraphicEq.process(&steps, &mut whole, SR, 0.0);
    let mut late = src[4800 * 2..].to_vec();
    let shifted = [Step { at: 0, params: octave }, Step { at: 4800, params: third }];
    GraphicEq.process(&shifted, &mut late, SR, 0.1);
    assert_eq!(&whole[9600 * 2..], &late[4800 * 2..], "after a layout switch the output depends only on the audio after it");
}

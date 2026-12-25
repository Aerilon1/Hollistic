//! Pitch Shift's render: the pitch moves by the ratio, the length stays, levels
//! hold, and no shift is the input bit for bit. The seams through the cache are tested in
//! `render/src/tests_processed_audio.rs`.

use std::f64::consts::TAU;

use super::*;

const SR: u32 = 48_000;

struct Job;
impl AudioJob for Job {
    fn progress(&self, _: f32) {}
    fn cancelled(&self) -> bool {
        false
    }
}

fn steps(semitones: f64, cents: f64) -> Vec<Step> {
    let mut p = Params::default();
    p.values.insert("semitones".into(), Value::Scalar(semitones));
    p.values.insert("cents".into(), Value::Scalar(cents));
    p.values.insert("quality".into(), Value::Enum(0));
    vec![Step { at: 0, params: p }]
}

fn tones(secs: f64, parts: &[(f64, f64)]) -> Vec<f32> {
    (0..(secs * f64::from(SR)) as usize)
        .flat_map(|i| {
            let t = i as f64 / f64::from(SR);
            let v = parts.iter().map(|(hz, a)| a * (TAU * hz * t).sin()).sum::<f64>() as f32;
            [v, v]
        })
        .collect()
}

/// The frequency of the left channel over frames `a .. b` by its upward zero crossings.
fn freq(x: &[f32], a: usize, b: usize) -> f64 {
    let v: Vec<f32> = x[a * 2..b * 2].iter().step_by(2).copied().collect();
    let ups: Vec<usize> = (1..v.len()).filter(|i| v[i - 1] < 0.0 && v[*i] >= 0.0).collect();
    (ups.len() - 1) as f64 / ((ups[ups.len() - 1] - ups[0]) as f64 / f64::from(SR))
}

/// The amplitude of the `hz` component of the left channel over frames `a .. b`.
fn amp(x: &[f32], hz: f64, a: usize, b: usize) -> f64 {
    let (mut s, mut c) = (0.0, 0.0);
    for i in a..b {
        let w = TAU * hz * i as f64 / f64::from(SR);
        s += f64::from(x[2 * i]) * w.sin();
        c += f64::from(x[2 * i]) * w.cos();
    }
    2.0 * (s * s + c * c).sqrt() / (b - a) as f64
}

#[test]
fn an_octave_up_doubles_the_frequency_and_keeps_the_length() {
    let x = tones(2.0, &[(440.0, 0.5)]);
    let y = PITCH_SHIFT.render(&Job, &x, SR, &steps(12.0, 0.0)).unwrap();
    assert_eq!(y.len(), x.len());
    let f = freq(&y, 9600, 86_400);
    assert!((f / 880.0 - 1.0).abs() <= 0.005, "{f} Hz");
    // The shifted channel before the trim is the input's length to within a sample.
    let mono: Vec<f64> = x.iter().step_by(2).map(|v| f64::from(*v)).collect();
    let raw = shift_channel(&mono, ratio_num(&steps(12.0, 0.0)[0].params), 2048, &|| false).unwrap();
    assert!(raw.len().abs_diff(mono.len()) <= 1, "{} vs {}", raw.len(), mono.len());
}

#[test]
fn seven_semitones_down_is_the_right_ratio() {
    let x = tones(2.0, &[(1000.0, 0.5)]);
    let y = PITCH_SHIFT.render(&Job, &x, SR, &steps(-7.0, 0.0)).unwrap();
    let want = 1000.0 * (-7.0f64 / 12.0).exp2();
    let f = freq(&y, 9600, 86_400);
    assert!((f / want - 1.0).abs() <= 0.005, "{f} Hz vs {want}");
    // Cents move it too: +50 cents over -7 semitones.
    let y = PITCH_SHIFT.render(&Job, &x, SR, &steps(-7.0, 50.0)).unwrap();
    let want = 1000.0 * (-6.5f64 / 12.0).exp2();
    let f = freq(&y, 9600, 86_400);
    assert!((f / want - 1.0).abs() <= 0.005, "{f} Hz vs {want}");
}

#[test]
fn a_two_tone_signal_keeps_its_levels() {
    let x = tones(2.0, &[(300.0, 0.3), (1200.0, 0.15)]);
    let y = PITCH_SHIFT.render(&Job, &x, SR, &steps(3.0, 0.0)).unwrap();
    // The effect's own ratio (F / 2000: within a cent of 2^(3/12)).
    let r = f64::from(ratio_num(&steps(3.0, 0.0)[0].params)) / f64::from(RATIO_DEN);
    assert!((r / (3.0f64 / 12.0).exp2() - 1.0).abs() < 6e-4);
    for (hz, a) in [(300.0, 0.3), (1200.0, 0.15)] {
        let got = amp(&y, hz * r, 9600, 86_400);
        let d = 20.0 * (got / a).log10();
        assert!(d.abs() <= 1.0, "{hz} Hz → {}: {d} dB", hz * r);
    }
}

#[test]
fn zero_shift_is_identity() {
    let x = tones(0.5, &[(440.0, 0.5), (3000.0, 0.1)]);
    let y = PITCH_SHIFT.render(&Job, &x, SR, &steps(0.0, 0.0)).unwrap();
    assert_eq!(y.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), x.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
    assert_eq!(ratio_num(&steps(0.0, 0.0)[0].params), RATIO_DEN);
    assert_eq!(PITCH_SHIFT.seam(), Seam::Crossfade(SEAM_MS));
}

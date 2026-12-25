//! The spectral dereverb (`effects/src/audio_dereverb.rs`) on synthetic speech and
//! Convolution Reverb's procedural Hall.

use effectcraft_effects::audio_convreverb::{RT60, builtin_ir, convolve};
use effectcraft_effects::audio_dereverb::{self as dr, Settings};

const RATE: u32 = 48_000;

/// A seeded xorshift in [0, 1).
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        (x >> 11) as f64 / (1u64 << 53) as f64
    }
    fn range(&mut self, a: f64, b: f64) -> f64 {
        a + (b - a) * self.next()
    }
}

/// Speech-like test audio: syllables of a harmonic voice (f0 90-220 Hz gliding, two formant
/// peaks) with 10 ms attacks and 25 ms releases, 40-120 ms apart, a 350-600 ms pause every four
/// to six syllables.
fn speech(seconds: f64, seed: u64) -> Vec<f64> {
    let n = (seconds * f64::from(RATE)) as usize;
    let mut out = vec![0.0f64; n];
    let mut r = Rng(seed | 1);
    let sr = f64::from(RATE);
    let mut t = 0.2;
    let mut in_phrase = 0;
    let phrase_len = |r: &mut Rng| 4 + (r.next() * 3.0) as usize;
    let mut until_pause = phrase_len(&mut r);
    while t < seconds - 0.4 {
        let dur = r.range(0.09, 0.22);
        let f0a = r.range(90.0, 220.0);
        let f0b = f0a * r.range(0.85, 1.15);
        let (fa, fb) = (r.range(350.0, 850.0), r.range(1000.0, 2600.0));
        let level = r.range(0.4, 1.0);
        let start = (t * sr) as usize;
        let len = (dur * sr) as usize;
        let mut phase = 0.0f64;
        for i in 0..len {
            let tt = i as f64 / sr;
            let env = (tt / 0.01).min(1.0) * ((dur - tt) / 0.025).clamp(0.0, 1.0);
            let f0 = f0a + (f0b - f0a) * tt / dur;
            phase += f0 / sr;
            let mut v = 0.0;
            for h in 1..=30 {
                let f = f0 * h as f64;
                if f > 7000.0 {
                    break;
                }
                let formant = (-((f - fa) / 180.0).powi(2)).exp() + 0.5 * (-((f - fb) / 300.0).powi(2)).exp() + 0.02;
                v += formant * (std::f64::consts::TAU * phase * h as f64).sin();
            }
            if let Some(o) = out.get_mut(start + i) {
                *o += 0.1 * level * env * v;
            }
        }
        t += dur;
        in_phrase += 1;
        if in_phrase >= until_pause {
            t += r.range(0.35, 0.6);
            in_phrase = 0;
            until_pause = phrase_len(&mut r);
        } else {
            t += r.range(0.04, 0.12);
        }
    }
    out
}

fn energy(x: &[f64]) -> f64 {
    x.iter().map(|v| v * v).sum()
}

fn db(x: f64) -> f64 {
    10.0 * x.log10()
}

/// The Hall (left side) split at T_d into its early part (direct + early reflections) and late part.
fn hall_split() -> (Vec<f64>, Vec<f64>) {
    let [ir, _] = builtin_ir(1, RATE);
    let e = energy(&ir).sqrt();
    let td = (dr::T_D_MS / 1000.0 * f64::from(RATE)) as usize;
    let early: Vec<f64> = ir.iter().enumerate().map(|(i, v)| if i < td { v / e } else { 0.0 }).collect();
    let late: Vec<f64> = ir.iter().enumerate().map(|(i, v)| if i >= td { v / e } else { 0.0 }).collect();
    (early, late)
}

#[test]
fn the_hall_t60_is_estimated_within_20_percent() {
    let [ir, right] = builtin_ir(1, RATE);
    // A second of silence after the IR (its free decay ends in it).
    let mut l = ir.clone();
    l.resize(ir.len() + RATE as usize, 0.0);
    let mut r = right.clone();
    r.resize(l.len(), 0.0);
    let g = dr::gains(&[&l, &r], RATE, 0, &Settings::default());
    let want = RT60[1];
    let mut checked = 0;
    for (b, t) in g.t60.iter().enumerate() {
        let t = t.unwrap_or_else(|| panic!("band {b}: no T60 ({:?})", g.t60));
        assert!((t - want).abs() <= 0.2 * want, "band {b}: {t:.2} s vs {want} s ({:?})", g.t60);
        checked += 1;
    }
    eprintln!("hall T60 per band: {:?}", g.t60);
    assert_eq!(checked, dr::BAND_EDGES.len());
}

#[test]
fn speech_in_the_hall_gains_6_db_direct_to_reverberant() {
    let s = speech(12.0, 7);
    let (early, late) = hall_split();
    let never = || false;
    let d = convolve(&s, &early, &never).unwrap();
    let rv = convolve(&s, &late, &never).unwrap();
    let x: Vec<f64> = d.iter().zip(&rv).map(|(a, b)| a + b).collect();
    let g = dr::gains(&[&x], RATE, 0, &Settings::default());
    // The gains act on each part alike (they are linear once computed).
    let (d2, r2) = (dr::apply(&g, &d, RATE, 0), dr::apply(&g, &rv, RATE, 0));
    let before = db(energy(&d) / energy(&rv));
    let after = db(energy(&d2) / energy(&r2));
    eprintln!("DRR {before:.2} dB -> {after:.2} dB (+{:.2} dB); T60 {:?}", after - before, g.t60);
    assert!(after - before >= 6.0, "DRR {before:.2} -> {after:.2} dB; T60 {:?}", g.t60);
    // The direct part keeps most of its level.
    assert!(db(energy(&d2) / energy(&d)) > -8.0, "direct {:.2} dB", db(energy(&d2) / energy(&d)));
}

#[test]
fn dry_speech_changes_by_less_than_half_a_db() {
    let s = speech(12.0, 11);
    let g = dr::gains(&[&s], RATE, 0, &Settings::default());
    let y = dr::apply(&g, &s, RATE, 0);
    // 20·log10 of the RMS ratio = 10·log10 of the energy ratio.
    let rms_db = db(energy(&y) / energy(&s));
    eprintln!("dry speech: {rms_db:.3} dB RMS; T60 {:?}", g.t60);
    assert!(rms_db.abs() < 0.5, "{rms_db:.3} dB RMS; T60 {:?}", g.t60);
    // And the difference signal is small too.
    let diff: Vec<f64> = s.iter().zip(&y).map(|(a, b)| a - b).collect();
    assert!(db(energy(&diff) / energy(&s)) < -15.0, "residual {:.1} dB", db(energy(&diff) / energy(&s)));
}

#[test]
fn the_output_is_deterministic_on_the_frame_grid() {
    let s = speech(3.0, 3);
    let x: Vec<f32> = s.iter().flat_map(|v| [*v as f32, (*v * 0.5) as f32]).collect();
    let a = dr::dereverb_interleaved(&x, 2, RATE, 1024);
    let b = dr::dereverb_interleaved(&x, 2, RATE, 1024);
    assert_eq!(a, b);
    assert_eq!(a.len(), x.len());
    assert!(a.iter().all(|v| v.is_finite()));
    // Silence stays silence; empty stays empty.
    assert!(dr::dereverb_interleaved(&[0.0; 4_000], 2, RATE, 0).iter().all(|v| *v == 0.0));
    assert!(dr::dereverb_interleaved(&[], 2, RATE, 0).is_empty());
}

//! Voice Isolation's Dereverb: two stems per entry, blended live.

use effectcraft_effects::Params;
use effectcraft_effects::audio_dereverb::dereverb_interleaved;
use effectcraft_effects::audio_rack::cached::{AudioJob, CachedAudio, SeparateReq};
use effectcraft_effects::audio_rack::{RackEffect, Step};
use effectcraft_effects::audio_voice::{OUTPUTS, VOICE_ISOLATION, side_by_side};
use effectcraft_project::Value;

/// A separator that keeps 60 % of the input as the "voice".
struct Job;
impl AudioJob for Job {
    fn progress(&self, _: f32) {}
    fn cancelled(&self) -> bool {
        false
    }
    fn separate(&self, req: &SeparateReq) -> Result<Vec<f32>, String> {
        Ok(req.audio.iter().map(|v| v * 0.6).collect())
    }
}

fn steps(values: &[(&str, Value)]) -> Vec<Step> {
    let mut p = Params::default();
    for s in VOICE_ISOLATION.spec().params {
        p.values.insert(s.id.into(), s.default);
    }
    for (k, v) in values {
        p.values.insert((*k).into(), v.clone());
    }
    vec![Step { at: 0, params: p }]
}

fn dry() -> Vec<f32> {
    (0..9_600).map(|i| (i as f32 * 0.023).sin() * 0.4 + ((i * 37 % 23) as f32 / 23.0 - 0.5) * 0.3).collect()
}

fn stem(entry: &[f32], s: usize) -> Vec<f32> {
    entry.chunks(4).flat_map(|f| f.iter().skip(2 * s).take(2).copied()).collect()
}

fn db(v: f64) -> f32 {
    10f64.powf(v / 20.0) as f32
}

/// The earlier mix of a stereo voice `v` (before the Dereverb existed), the reference.
fn mix_isolation(dry: &[f32], v: &[f32], amount: f64, output: u32, gv: f64, gb: f64) -> Vec<f32> {
    let a = (amount / 100.0).clamp(0.0, 1.0) as f32;
    let (gv, gb) = (db(gv), db(gb));
    dry.iter()
        .zip(v)
        .map(|(d, v)| {
            let b = d - v;
            match output {
                2 => v * gv + b * gb,
                _ if a == 0.0 => *d,
                1 => b + (1.0 - a) * v,
                _ => v + (1.0 - a) * b,
            }
        })
        .collect()
}

fn bits(x: &[f32]) -> Vec<u32> {
    x.iter().map(|v| v.to_bits()).collect()
}

#[test]
fn the_entry_holds_the_voice_and_its_dereverbed_twin() {
    assert_eq!(VOICE_ISOLATION.channels(&steps(&[])[0].params), 4);
    let e = VOICE_ISOLATION.render(&Job, &dry(), 48_000, &steps(&[("voiceHighPass", Value::Scalar(0.0))])).unwrap();
    assert_eq!(e.len(), dry().len() * 2);
    let voice: Vec<f32> = dry().iter().map(|v| v * 0.6).collect();
    assert_eq!(bits(&stem(&e, 0)), bits(&voice));
    assert_eq!(bits(&stem(&e, 1)), bits(&dereverb_interleaved(&voice, 2, 48_000, 0)));
    assert_eq!(side_by_side(&[1.0, 2.0, 5.0, 6.0], &[3.0, 4.0, 7.0, 8.0]), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
}

#[test]
fn dereverb_zero_is_the_isolation_output_bit_for_bit() {
    let e = VOICE_ISOLATION.render(&Job, &dry(), 48_000, &steps(&[])).unwrap();
    let v = stem(&e, 0);
    for output in 0..OUTPUTS.len() as u32 {
        for (amount, gv, gb) in [(100.0, 0.0, 0.0), (60.0, -3.0, 2.0), (0.0, 0.0, -12.0)] {
            let st = steps(&[
                ("output", Value::Enum(output)),
                ("amount", Value::Scalar(amount)),
                ("voiceGain", Value::Scalar(gv)),
                ("backgroundGain", Value::Scalar(gb)),
            ]);
            let mut out = vec![0.0; dry().len()];
            VOICE_ISOLATION.mix(&dry(), &e, &st, &mut out);
            assert_eq!(bits(&out), bits(&mix_isolation(&dry(), &v, amount, output, gv, gb)), "output {output} amount {amount}");
        }
    }
}

#[test]
fn dereverb_blends_live_and_keeps_the_cache_key() {
    assert!(!VOICE_ISOLATION.key_params().contains(&"dereverb"));
    let e = VOICE_ISOLATION.render(&Job, &dry(), 48_000, &steps(&[])).unwrap();
    let (v0, v1) = (stem(&e, 0), stem(&e, 1));
    let mut full = vec![0.0; dry().len()];
    VOICE_ISOLATION.mix(&dry(), &e, &steps(&[("dereverb", Value::Scalar(100.0))]), &mut full);
    // Voice at 100 %: the dereverbed voice exactly.
    assert_eq!(bits(&full), bits(&v1));
    let mut half = vec![0.0; dry().len()];
    VOICE_ISOLATION.mix(&dry(), &e, &steps(&[("dereverb", Value::Scalar(50.0))]), &mut half);
    let err = half.iter().zip(v0.iter().zip(&v1)).map(|(h, (a, b))| (h - (a + 0.5 * (b - a))).abs()).fold(0f32, f32::max);
    assert!(err <= 1e-6, "{err}");
    // Background ignores the Dereverb: dry − voice either way.
    let bg = |r: f64| {
        let mut o = vec![0.0; dry().len()];
        VOICE_ISOLATION.mix(&dry(), &e, &steps(&[("dereverb", Value::Scalar(r)), ("output", Value::Enum(1))]), &mut o);
        o
    };
    assert_eq!(bits(&bg(0.0)), bits(&bg(100.0)));
}

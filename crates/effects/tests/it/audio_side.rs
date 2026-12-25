//! Auto Duck's DSP with a synthetic key, run straight through `process_keyed` with one
//! step. Block splits are emulated as the mixdown makes them (pre-roll from a cleared state); the
//! mixdown side (layer and bus keys, order, cycles) is in `render/src/tests_audio_bus.rs`.

use effectcraft_effects::Params;
use effectcraft_effects::audio_rack::{self, RackEffect, Step};
use effectcraft_effects::audio_side::{AUTODUCK_ID, AutoDuck, SIDECHAIN};
use effectcraft_keyframe::Value;

const SR: u32 = 48_000;
const MUSIC: f32 = 0.25;

fn params(vals: &[(&str, f64)]) -> Params {
    let spec = AutoDuck.spec();
    let mut p = Params::default();
    for ps in &spec.params {
        p.values.insert(ps.id.to_string(), effectcraft_effects::default_value(ps, [64.0, 64.0]));
    }
    for (k, v) in vals {
        assert!(spec.params.iter().any(|ps| ps.id == *k), "no parameter {k}");
        p.values.insert(k.to_string(), Value::Scalar(*v));
    }
    p
}

/// A 1 kHz key at −6 dBFS from frame `on` to frame `off` (silence elsewhere), `frames` long.
fn key(frames: usize, on: usize, off: usize) -> Vec<f32> {
    (0..frames)
        .flat_map(|i| {
            let v = if (on..off).contains(&i) { 0.5 * (std::f64::consts::TAU * 1000.0 * i as f64 / f64::from(SR)).sin() as f32 } else { 0.0 };
            [v, v]
        })
        .collect()
}

fn run(p: &Params, k: Option<&[f32]>, frames: usize) -> Vec<f32> {
    let mut buf = vec![MUSIC; frames * 2];
    AutoDuck.process_keyed(&[Step { at: 0, params: p.clone() }], &mut buf, k, SR, 0.0);
    buf
}

fn gain_db(buf: &[f32], frame: usize) -> f64 {
    20.0 * (f64::from(buf[frame * 2]) / f64::from(MUSIC)).log10()
}

fn ms(x: f64) -> usize {
    (x / 1000.0 * f64::from(SR)) as usize
}

#[test]
fn audio_side_key_above_threshold_ducks_by_the_amount_after_the_attack() {
    let p = params(&[]);
    let n = ms(1500.0);
    let k = key(n, 0, n);
    let out = run(&p, Some(&k), n);
    // Ten attack time constants in.
    for at in [ms(400.0), ms(800.0), ms(1400.0)] {
        let g = gain_db(&out, at);
        assert!((g + 12.0).abs() <= 0.5, "{g:.2} dB at frame {at}");
    }
    // Still moving at the start (the attack is not instant).
    assert!(gain_db(&out, ms(5.0)) > -6.0, "{}", gain_db(&out, ms(5.0)));
    // A larger amount ducks further.
    let out = run(&params(&[("amount", -24.0)]), Some(&k), n);
    assert!((gain_db(&out, ms(1000.0)) + 24.0).abs() <= 0.5);
}

#[test]
fn audio_side_key_gone_comes_back_after_hold_and_release() {
    let p = params(&[]);
    let n = ms(4500.0);
    let k = key(n, 0, ms(1000.0));
    let out = run(&p, Some(&k), n);
    assert!((gain_db(&out, ms(990.0)) + 12.0).abs() <= 0.5);
    // In the hold (150 ms) the ducking stays.
    assert!((gain_db(&out, ms(1100.0)) + 12.0).abs() <= 0.5, "{}", gain_db(&out, ms(1100.0)));
    // After hold + five releases (and the follower's 20 ms): within half a dB of 0.
    let back = ms(1000.0 + 20.0 + 150.0 + 5.0 * 400.0);
    assert!(gain_db(&out, back) > -0.5, "{}", gain_db(&out, back));
    // A key below the threshold never ducks.
    let quiet: Vec<f32> = k.iter().map(|v| v * 0.001).collect(); // −66 dBFS
    assert!(run(&p, Some(&quiet), n).iter().all(|v| *v == MUSIC));
}

#[test]
fn audio_side_without_a_key_the_audio_passes_bit_exact() {
    let p = params(&[]);
    let orig: Vec<f32> = (0..4096).map(|i| ((i * 37 % 101) as f32 / 50.0) - 1.0).collect();
    let steps = [Step { at: 0, params: p.clone() }];
    let mut a = orig.clone();
    AutoDuck.process_keyed(&steps, &mut a, None, SR, 0.0);
    assert_eq!(a, orig);
    let mut b = orig.clone();
    AutoDuck.process(&steps, &mut b, SR, 0.0);
    assert_eq!(b, orig);
    // A silent key leaves every sample as it was too.
    let mut c = orig.clone();
    AutoDuck.process_keyed(&steps, &mut c, Some(&vec![0.0; orig.len()]), SR, 0.0);
    assert_eq!(c, orig);
}

/// The mixdown runs a block from a cleared state over the effect's pre-roll before it: any block
/// start gives the samples of one continuous run (within 1e-4), through attack, hold and release.
#[test]
fn audio_side_blocks_agree() {
    let p = params(&[]);
    let pre = (AutoDuck.preroll(&p, SR) * f64::from(SR)).ceil() as usize;
    let n = pre + ms(6000.0);
    let k = key(n, pre + ms(500.0), pre + ms(2500.0));
    let whole = run(&p, Some(&k), n);
    for (start, len) in [(pre + ms(600.0), 1024usize), (pre + ms(2550.0), 4096), (pre + ms(2900.0), 1024), (pre + ms(3300.0), 4096)] {
        let from = start - pre;
        let block = run(&p, Some(&k[from * 2..(start + len) * 2]), pre + len);
        let worst = whole[start * 2..(start + len) * 2].iter().zip(&block[pre * 2..]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(worst <= 1e-4, "block at {start}: {worst}");
    }
}

#[test]
fn audio_side_is_a_registered_sidechain_rack_effect() {
    assert_eq!(audio_rack::sidechain_param(AUTODUCK_ID), Some(SIDECHAIN));
    assert!(audio_rack::get(AUTODUCK_ID).is_some());
    assert!(effectcraft_effects::find(AUTODUCK_ID).is_some(), "in the registry");
    assert_eq!(audio_rack::sidechain_param("ec.audio.limiter"), None);
    assert!(!audio_rack::layers_only(AUTODUCK_ID), "it works on buses");
    // 9 × 400 + 9 × 40 + 150 + 9 × 20 ms and the detector filters' settle.
    let pre = audio_rack::preroll_at(AUTODUCK_ID, &params(&[]), SR);
    assert!((4.29..4.4).contains(&pre), "{pre}");
}

//! The audio utility effects (Multi-Tap Delay, Phaser, Wah-Wah), run straight
//! through `process` with one step. Block splits are emulated by [`blocks`] (pre-roll from a
//! cleared state, as the mixdown does); the mixdown side is tested in
//! `render/src/tests_audio_rack.rs`.

use std::f64::consts::{PI, TAU};

use effectcraft_keyframe::Value;
use effectcraft_project::ParamUi;

use super::*;
use crate::audio_fx;

const SR: u32 = 48_000;
const IDS: [&str; 3] = [MULTITAP_ID, PHASER_ID, WAH_ID];

fn s(v: f64) -> Value {
    Value::Scalar(v)
}

fn on(v: bool) -> Value {
    Value::Bool(v)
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

/// One block from a cleared state at layer time `start`.
fn run_at(e: &dyn RackEffect, vals: &[(&str, Value)], buf: &mut [f32], start: f64) {
    let steps = [Step { at: 0, params: params_of(e, vals) }];
    e.process(&steps, buf, SR, start);
}

fn run(e: &dyn RackEffect, vals: &[(&str, Value)], buf: &mut [f32]) {
    run_at(e, vals, buf, 0.0);
}

/// `input` rendered in `block`-frame blocks: each block is processed from a cleared state with the
/// effect's pre-roll in front of it (as far back as the input goes), the pre-roll dropped.
fn blocks(e: &dyn RackEffect, vals: &[(&str, Value)], input: &[f32], block: usize, start: f64) -> Vec<f32> {
    let params = params_of(e, vals);
    let pre_all = (e.preroll(&params, SR) * f64::from(SR)).ceil() as usize;
    let steps = [Step { at: 0, params }];
    let total = input.len() / 2;
    let mut out = Vec::with_capacity(input.len());
    let mut at = 0;
    while at < total {
        let n = block.min(total - at);
        let pre = pre_all.min(at);
        let mut buf = input[(at - pre) * 2..(at + n) * 2].to_vec();
        e.process(&steps, &mut buf, SR, start + (at - pre) as f64 / f64::from(SR));
        out.extend_from_slice(&buf[pre * 2..]);
        at += n;
    }
    out
}

fn max_diff(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| f64::from((x - y).abs())).fold(0.0, f64::max)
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

/// Noise whose level swells and fades twice a second (so the auto-wah has something to follow).
fn swelling_noise(frames: usize) -> Vec<f32> {
    stereo(frames, |i| {
        let env = 0.5 + 0.4 * (TAU * 2.0 * i as f64 / f64::from(SR)).sin();
        (noise(2 * i) * env, noise(2 * i + 1) * env)
    })
}

fn rms_from(buf: &[f32], ch: usize, from: usize) -> f64 {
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

/// Gain (linear) of channel `ch` for a 0.5-amplitude sine at `freq`: the output RMS over the last
/// 0.3 s against the input's.
fn tone_gain(e: &dyn RackEffect, vals: &[(&str, Value)], freq: f64, start: f64, ch: usize) -> f64 {
    let mut buf = stereo(24_000, |i| {
        let v = 0.5 * (TAU * freq * i as f64 / f64::from(SR)).sin();
        (v, v)
    });
    run_at(e, vals, &mut buf, start);
    rms_from(&buf, ch, 9_600) / (0.5 / std::f64::consts::SQRT_2)
}

/// The frequency near `around` (within ±`spread`, in 41 geometric steps) where `gain` is
/// smallest / largest.
fn extreme(around: f64, spread: f64, largest: bool, gain: impl Fn(f64) -> f64) -> (f64, f64) {
    let mut best: Option<(f64, f64)> = None;
    for k in 0..41 {
        let f = around * (1.0 - spread + 2.0 * spread * f64::from(k) / 40.0);
        let g = gain(f);
        if best.is_none_or(|(_, b)| if largest { g > b } else { g < b }) {
            best = Some((f, g));
        }
    }
    best.unwrap_or((around, 0.0))
}

// ---------------------------------------------------------------------------------------------
// Registration
// ---------------------------------------------------------------------------------------------

#[test]
fn the_three_are_rack_effects_under_audio() {
    let audio: Vec<&str> = crate::registry().iter().filter(|e| e.category == "Audio").map(|e| e.name).collect();
    for (id, name) in IDS.iter().zip(["Multi-Tap Delay", "Phaser", "Wah-Wah"]) {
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
// Multi-Tap Delay
// ---------------------------------------------------------------------------------------------

/// Tap 1 at 250 ms and tap 2 at 500 ms, dry out, wet only.
fn taps_only() -> Vec<(&'static str, Value)> {
    vec![("dryOut", s(0.0)), ("tap1Pan", s(-100.0)), ("tap2Pan", s(100.0))]
}

#[test]
fn multitap_taps_land_on_their_samples_with_their_levels_and_pans() {
    let mut buf = stereo(SR as usize, |i| if i == 0 { (1.0, 1.0) } else { (0.0, 0.0) });
    run(&MultiTap, &taps_only(), &mut buf);
    let want = [(12_000usize, 0usize, db_to_lin(-6.0)), (24_000, 1, db_to_lin(-9.0))];
    for (frame, ch, level) in want {
        assert!((f64::from(buf[frame * 2 + ch]) - level).abs() < 1e-6, "frame {frame}: {}", buf[frame * 2 + ch]);
        // The other side of the balance is off.
        assert_eq!(buf[frame * 2 + 1 - ch], 0.0, "frame {frame}");
    }
    // Nothing else: no tap 3 or 4, no feedback.
    for (i, v) in buf.iter().enumerate() {
        if i / 2 != 12_000 && i / 2 != 24_000 {
            assert_eq!(*v, 0.0, "sample {i}");
        }
    }
}

#[test]
fn multitap_reads_between_samples_by_linear_interpolation() {
    // A delay of 100.5 frames: the impulse lands half on frame 100, half on frame 101.
    let ms = 100.5 / 48.0;
    let mut buf = stereo(400, |i| if i == 0 { (1.0, 1.0) } else { (0.0, 0.0) });
    run(&MultiTap, &[("dryOut", s(0.0)), ("tap1Time", s(ms)), ("tap1Level", s(0.0)), ("tap1Pan", s(0.0)), ("tap2Enable", on(false))], &mut buf);
    assert!((buf[100 * 2] - 0.5).abs() < 1e-6 && (buf[101 * 2] - 0.5).abs() < 1e-6, "{} {}", buf[200], buf[202]);
    assert_eq!(buf[99 * 2], 0.0);
    assert_eq!(buf[102 * 2], 0.0);
}

#[test]
fn multitap_feedback_decays_six_db_per_repeat() {
    let mut buf = stereo(SR as usize, |i| if i == 0 { (1.0, 1.0) } else { (0.0, 0.0) });
    run(
        &MultiTap,
        &[("dryOut", s(0.0)), ("tap1Time", s(100.0)), ("tap1Level", s(0.0)), ("tap1Pan", s(0.0)), ("tap2Enable", on(false)), ("feedback", s(50.0))],
        &mut buf,
    );
    for k in 1..=5usize {
        let want = 0.5f64.powi(k as i32 - 1);
        for ch in 0..2 {
            let got = f64::from(buf[k * 4_800 * 2 + ch]);
            assert!((got - want).abs() < 1e-6, "repeat {k}: {got} against {want}");
        }
    }
    // The feedback comes from the longest enabled tap: nothing between the repeats.
    assert_eq!(buf[2_400 * 2], 0.0);
    assert_eq!(buf[7_000 * 2], 0.0);
}

#[test]
fn multitap_feedback_comes_from_the_longest_tap() {
    // Taps at 100 and 200 ms, feedback 50 %: the repeats of both recirculate every 200 ms.
    let mut buf = stereo(SR as usize, |i| if i == 0 { (1.0, 1.0) } else { (0.0, 0.0) });
    run(
        &MultiTap,
        &[
            ("dryOut", s(0.0)),
            ("tap1Time", s(100.0)),
            ("tap2Time", s(200.0)),
            ("tap1Level", s(0.0)),
            ("tap2Level", s(0.0)),
            ("tap1Pan", s(0.0)),
            ("tap2Pan", s(0.0)),
            ("feedback", s(50.0)),
        ],
        &mut buf,
    );
    let at = |ms: usize| f64::from(buf[ms * 48 * 2]);
    assert!((at(100) - 1.0).abs() < 1e-6 && (at(200) - 1.0).abs() < 1e-6);
    assert!((at(300) - 0.5).abs() < 1e-6 && (at(400) - 0.5).abs() < 1e-6);
    assert!((at(500) - 0.25).abs() < 1e-6 && (at(600) - 0.25).abs() < 1e-6);
}

#[test]
fn multitap_high_cut_darkens_the_repeats_but_not_the_first_tap() {
    let impulse = |cut: f64| {
        let mut buf = stereo(SR as usize, |i| if i == 0 { (1.0, 1.0) } else { (0.0, 0.0) });
        run(
            &MultiTap,
            &[
                ("dryOut", s(0.0)),
                ("tap1Time", s(100.0)),
                ("tap1Level", s(0.0)),
                ("tap1Pan", s(0.0)),
                ("tap2Enable", on(false)),
                ("feedback", s(50.0)),
                ("feedbackHighCut", s(cut)),
            ],
            &mut buf,
        );
        buf
    };
    let peak = |buf: &[f32], from: usize, to: usize| buf[from * 2..to * 2].iter().step_by(2).fold(0.0f32, |m, v| m.max(v.abs()));
    let (open, dark) = (impulse(0.0), impulse(500.0));
    assert_eq!(peak(&open, 4_700, 4_900), peak(&dark, 4_700, 4_900), "the first repeat is not filtered");
    assert!(peak(&open, 9_500, 9_700) > 0.49);
    assert!(peak(&dark, 9_000, 10_500) < 0.15, "the second repeat went through the low-pass: {}", peak(&dark, 9_000, 10_500));
}

#[test]
fn multitap_without_taps_or_wet_is_the_dry_signal() {
    let input = stereo(4_800, |i| (0.6 * (i as f64 * 0.01).sin(), noise(i) * 0.3));
    // Both taps off, wet at its default: dry × dryOut exactly.
    let mut a = input.clone();
    run(&MultiTap, &[("tap1Enable", on(false)), ("tap2Enable", on(false)), ("dryOut", s(50.0)), ("feedback", s(60.0))], &mut a);
    let want: Vec<f32> = input.iter().map(|v| (f64::from(*v) * 0.5) as f32).collect();
    assert_eq!(a, want);
    // Taps on, wet 0.
    let mut b = input.clone();
    run(&MultiTap, &[("wetOut", s(0.0)), ("dryOut", s(100.0))], &mut b);
    assert_eq!(b, input);
}

#[test]
fn multitap_blocks_agree() {
    let input = swelling_noise(4 * SR as usize);
    let vals = [("tap1Time", s(100.0)), ("tap2Time", s(200.0)), ("feedback", s(40.0)), ("feedbackHighCut", s(6_000.0))];
    // The pre-roll (13 trips of 200 ms) is shorter than the signal, so late blocks lose history.
    assert!(MultiTap.preroll(&params_of(&MultiTap, &vals), SR) < 3.0);
    let whole = blocks(&MultiTap, &vals, &input, input.len(), 0.0);
    for block in [1024, 4096] {
        let d = max_diff(&whole, &blocks(&MultiTap, &vals, &input, block, 0.0));
        assert!(d <= 1e-4, "{block}-frame blocks differ by {d}");
    }
    assert!(max_diff(&whole, &input) > 1e-2, "did nothing");
}

#[test]
fn multitap_preroll_follows_the_longest_tap_and_the_feedback() {
    let pre = |vals: &[(&str, Value)]| MultiTap.preroll(&params_of(&MultiTap, vals), SR);
    assert!((pre(&[]) - 0.5).abs() < 1e-12, "longest enabled tap, no feedback");
    assert_eq!(pre(&[("tap1Enable", on(false)), ("tap2Enable", on(false))]), 0.0);
    let fb50 = pre(&[("feedback", s(50.0))]);
    assert!((fb50 - 0.5 * ((REPEAT_FLOOR.ln() / 0.5f64.ln()).ceil() + 1.0)).abs() < 1e-9, "{fb50}");
    assert_eq!(pre(&[("tap3Enable", on(true)), ("tap3Time", s(4_000.0)), ("feedback", s(90.0))]), MAX_PREROLL);
    assert!(pre(&[("tap1Enable", on(false)), ("tap2Time", s(f64::NAN))]).is_finite());
}

#[test]
fn multitap_survives_non_finite_input() {
    let mut buf = stereo(2_000, |i| if i % 7 == 0 { (f64::NAN, f64::INFINITY) } else { (0.5, -0.5) });
    run(&MultiTap, &[("tap1Time", s(5.0)), ("feedback", s(90.0))], &mut buf);
    assert!(buf.iter().all(|v| v.is_finite()));
}

// ---------------------------------------------------------------------------------------------
// Phaser
// ---------------------------------------------------------------------------------------------

/// The m-th notch (m = 0, 1, …) of `n` first-order all-passes at break frequency `fc` mixed 50/50
/// with the dry signal: the chain's phase reaches −(2m + 1)·180°.
fn phaser_notch(fc: f64, n: usize, m: usize) -> f64 {
    let k = (PI * fc / f64::from(SR)).tan();
    f64::from(SR) / PI * (k * ((2 * m + 1) as f64 * PI / (2.0 * n as f64)).tan()).atan()
}

#[test]
fn phaser_notches_sit_at_the_analytic_frequencies() {
    // Depth 0: a static chain of 4 stages at 800 Hz, no feedback, 50 % mix.
    let vals = [("depth", s(0.0)), ("feedback", s(0.0)), ("mix", s(50.0))];
    for m in 0..2 {
        let want = phaser_notch(800.0, 4, m);
        let (f, g) = extreme(want, 0.06, false, |f| tone_gain(&Phaser, &vals, f, 0.0, 0));
        assert!((f / want - 1.0).abs() <= 0.02, "notch {m}: found {f:.1} Hz, analytic {want:.1} Hz");
        assert!(db(g) < -20.0, "notch {m} only {:.1} dB deep", db(g));
    }
    // Between the notches the sound passes.
    let between = (phaser_notch(800.0, 4, 0) * phaser_notch(800.0, 4, 1)).sqrt();
    assert!(db(tone_gain(&Phaser, &vals, between, 0.0, 0)) > -4.0);
    // Mix 0 is the dry signal.
    assert!((tone_gain(&Phaser, &[("mix", s(0.0))], 1_000.0, 0.0, 0) - 1.0).abs() < 1e-3);
}

#[test]
fn phaser_stage_counts_move_the_notches() {
    // 2 stages: one notch, at the break frequency; 6, 8 and 12 stages: the first and the last
    // analytic notch below the Nyquist side.
    for (index, n) in [(0u32, 2usize), (2, 6), (3, 8), (4, 12)] {
        let vals = [("depth", s(0.0)), ("feedback", s(0.0)), ("stages", Value::Enum(index))];
        for m in [0, (n - 2) / 2] {
            let want = phaser_notch(800.0, n, m);
            let (f, g) = extreme(want, 0.08, false, |f| tone_gain(&Phaser, &vals, f, 0.0, 0));
            assert!((f / want - 1.0).abs() <= 0.03, "{n} stages, notch {m}: found {f:.1} Hz, analytic {want:.1} Hz");
            assert!(db(g) < -15.0, "{n} stages, notch {m} only {:.1} dB deep", db(g));
        }
    }
}

#[test]
fn phaser_lfo_phase_is_the_same_whatever_the_block_start() {
    let input = swelling_noise(SR as usize);
    let vals = [("rate", s(2.0)), ("depth", s(100.0)), ("feedback", s(40.0))];
    let whole = blocks(&Phaser, &vals, &input, input.len(), 0.0);
    for block in [1024, 4096] {
        let d = max_diff(&whole, &blocks(&Phaser, &vals, &input, block, 0.0));
        assert!(d <= 1e-4, "{block}-frame blocks differ by {d}");
    }
    assert!(max_diff(&whole, &input) > 1e-2, "did nothing");
    // The sweep follows the layer time: half an LFO cycle later it is somewhere else.
    let mut a = input.clone();
    let mut b = input.clone();
    run_at(&Phaser, &vals, &mut a, 0.0);
    run_at(&Phaser, &vals, &mut b, 0.25);
    assert!(max_diff(&a, &b) > 1e-2);
}

#[test]
fn phaser_stereo_phase_180_puts_the_notches_at_opposite_extremes() {
    // At layer time 25 s a 0.01 Hz LFO is at its peak (phase 0.25): the left break frequency is
    // 800 × 2^1 = 1600 Hz and the right one, half a cycle behind, 400 Hz.
    let vals = [("rate", s(0.01)), ("depth", s(100.0)), ("range", s(2.0)), ("feedback", s(0.0)), ("stereoPhase", s(180.0))];
    let (left, right) = (phaser_notch(1_600.0, 4, 0), phaser_notch(400.0, 4, 0));
    let (fl, gl) = extreme(left, 0.08, false, |f| tone_gain(&Phaser, &vals, f, 25.0, 0));
    let (fr, gr) = extreme(right, 0.08, false, |f| tone_gain(&Phaser, &vals, f, 25.0, 1));
    assert!((fl / left - 1.0).abs() <= 0.03 && db(gl) < -15.0, "left notch {fl:.1} Hz ({:.1} dB), analytic {left:.1}", db(gl));
    assert!((fr / right - 1.0).abs() <= 0.03 && db(gr) < -15.0, "right notch {fr:.1} Hz ({:.1} dB), analytic {right:.1}", db(gr));
    assert!(fl > 3.0 * fr);
}

#[test]
fn phaser_popups_are_append_only() {
    let spec = Phaser.spec();
    let stages = spec.params.iter().find(|p| p.id == "stages").expect("a stages popup");
    match &stages.ui {
        ParamUi::Popup { options } => assert_eq!(options, &["2 Stages", "4 Stages", "6 Stages", "8 Stages", "12 Stages"], "options only grow at the end"),
        other => panic!("stages is {other:?}"),
    }
    assert_eq!(stages.default, Value::Enum(1));
    assert_eq!(PHASER_STAGES.len(), STAGE_COUNTS.len());
    assert_eq!(STAGE_COUNTS, [2, 4, 6, 8, 12]);
}

#[test]
fn phaser_stays_finite_at_its_extremes() {
    let input = swelling_noise(24_000);
    for fb in [-95.0, 95.0] {
        let mut buf = input.clone();
        run(
            &Phaser,
            &[("stages", Value::Enum(4)), ("feedback", s(fb)), ("depth", s(100.0)), ("range", s(6.0)), ("centre", s(50.0)), ("rate", s(10.0))],
            &mut buf,
        );
        assert!(buf.iter().all(|v| v.is_finite() && v.abs() < 100.0), "feedback {fb}");
    }
    let mut bad = stereo(1_000, |i| if i % 5 == 0 { (f64::NAN, f64::NEG_INFINITY) } else { (0.2, 0.2) });
    run(&Phaser, &[("rate", s(f64::NAN)), ("centre", s(f64::NAN))], &mut bad);
    assert!(bad.iter().all(|v| v.is_finite()));
}

#[test]
fn phaser_preroll_covers_the_loop() {
    let pre = |vals: &[(&str, Value)]| Phaser.preroll(&params_of(&Phaser, vals), SR);
    assert!(pre(&[("feedback", s(0.0))]) >= 0.1);
    assert!(pre(&[("feedback", s(90.0))]) > pre(&[("feedback", s(0.0))]));
    assert!(pre(&[("feedback", s(-90.0)), ("centre", s(50.0)), ("range", s(6.0)), ("depth", s(100.0)), ("stages", Value::Enum(4))]) <= MAX_PREROLL);
}

// ---------------------------------------------------------------------------------------------
// Wah-Wah
// ---------------------------------------------------------------------------------------------

#[test]
fn wah_response_peaks_at_the_ends_of_the_sweep() {
    // A 0.01 Hz LFO: at 25 s it is at its peak (the filter at `high`), at 75 s at its trough
    // (`low`); depth 100 % reaches both.
    let vals = [("rate", s(0.01)), ("depth", s(100.0)), ("mix", s(100.0))];
    let (f, g) = extreme(2_200.0, 0.25, true, |f| tone_gain(&Wah, &vals, f, 25.0, 0));
    assert!((f / 2_200.0 - 1.0).abs() <= 0.03, "peak at {f:.1} Hz, expected 2200");
    assert!((g - 1.0).abs() < 0.03, "0 dB at the centre: {g}");
    let (f, _) = extreme(350.0, 0.25, true, |f| tone_gain(&Wah, &vals, f, 75.0, 0));
    assert!((f / 350.0 - 1.0).abs() <= 0.03, "peak at {f:.1} Hz, expected 350");
    // Depth 0 holds the middle of the range (geometric mean) whatever the phase.
    let mid = (350.0f64 * 2_200.0).sqrt();
    let (f, _) = extreme(mid, 0.25, true, |f| tone_gain(&Wah, &[("rate", s(0.01)), ("depth", s(0.0))], f, 25.0, 0));
    assert!((f / mid - 1.0).abs() <= 0.03, "peak at {f:.1} Hz, expected {mid:.1}");
}

#[test]
fn wah_stereo_phase_offsets_the_right_channel() {
    // Left at its peak, right half a cycle behind at its trough.
    let vals = [("rate", s(0.01)), ("depth", s(100.0)), ("stereoPhase", s(180.0))];
    let l = tone_gain(&Wah, &vals, 2_200.0, 25.0, 0);
    let r = tone_gain(&Wah, &vals, 2_200.0, 25.0, 1);
    assert!(l > 0.9 && r < 0.3, "left {l}, right {r}");
}

#[test]
fn wah_envelope_mode_moves_up_during_a_burst_and_back_after_it() {
    // Two quiet pilot tones (400 Hz and 2 kHz, -66 dBFS each) all the time; a loud 1 kHz burst
    // from 0.5 s to 1.0 s. The pilot ratio shows where the band-pass sits.
    let n = 2 * SR as usize;
    let input = stereo(n, |i| {
        let t = i as f64 / f64::from(SR);
        let pilot = 0.0005 * ((TAU * 400.0 * t).sin() + (TAU * 2_000.0 * t).sin());
        let burst = if (0.5..1.0).contains(&t) { 0.5 * (TAU * 1_000.0 * t).sin() } else { 0.0 };
        (pilot + burst, pilot + burst)
    });
    let mut buf = input;
    run(&Wah, &[("mode", Value::Enum(1)), ("depth", s(100.0)), ("sensitivity", s(-12.0))], &mut buf);
    let ratio = |from: f64, to: f64| {
        let (a, b) = ((from * f64::from(SR)) as usize, (to * f64::from(SR)) as usize);
        amp_at(&buf, 0, 2_000.0, a, b) / amp_at(&buf, 0, 400.0, a, b)
    };
    let (before, during, after) = (ratio(0.2, 0.4), ratio(0.75, 0.95), ratio(1.6, 1.8));
    assert!(before < 0.15, "closed before the burst: {before}");
    assert!(during > 8.0, "open during it: {during}");
    assert!((after - before).abs() < 0.03, "closed again after it: {after} against {before}");
}

#[test]
fn wah_envelope_position_maps_the_level_range() {
    assert_eq!(wah_envelope_position(-12.0, -12.0), 1.0);
    assert_eq!(wah_envelope_position(0.0, -12.0), 1.0);
    assert!((wah_envelope_position(-27.0, -12.0) - 0.5).abs() < 1e-12);
    assert_eq!(wah_envelope_position(-42.0, -12.0), 0.0);
    assert_eq!(wah_envelope_position(-120.0, -12.0), 0.0);
}

#[test]
fn wah_blocks_agree_in_both_modes() {
    let input = swelling_noise(2 * SR as usize);
    for mode in [0, 1] {
        let vals = [("mode", Value::Enum(mode)), ("rate", s(3.0)), ("sensitivity", s(-20.0))];
        let whole = blocks(&Wah, &vals, &input, input.len(), 0.0);
        for block in [1024, 4096] {
            let d = max_diff(&whole, &blocks(&Wah, &vals, &input, block, 0.0));
            assert!(d <= 1e-4, "mode {mode}: {block}-frame blocks differ by {d}");
        }
        assert!(max_diff(&whole, &input) > 1e-2, "mode {mode} did nothing");
    }
}

#[test]
fn wah_survives_maximum_resonance_and_bad_input() {
    for mode in [0, 1] {
        let mut buf = swelling_noise(48_000);
        run(
            &Wah,
            &[("mode", Value::Enum(mode)), ("resonance", s(20.0)), ("rate", s(10.0)), ("depth", s(100.0)), ("low", s(100.0)), ("high", s(8_000.0))],
            &mut buf,
        );
        assert!(buf.iter().all(|v| v.is_finite() && v.abs() < 50.0), "mode {mode}");
        let mut bad = stereo(1_000, |i| if i % 3 == 0 { (f64::NAN, f64::INFINITY) } else { (0.3, -0.3) });
        run(&Wah, &[("mode", Value::Enum(mode)), ("resonance", s(f64::NAN)), ("low", s(f64::NAN)), ("sensitivity", s(f64::NAN))], &mut bad);
        assert!(bad.iter().all(|v| v.is_finite()), "mode {mode}");
    }
    // Low above high: swapped, not a panic or NaN.
    let mut buf = swelling_noise(4_800);
    run(&Wah, &[("low", s(3_000.0)), ("high", s(500.0))], &mut buf);
    assert!(buf.iter().all(|v| v.is_finite()));
}

#[test]
fn wah_preroll_adds_the_follower_in_envelope_mode() {
    let pre = |vals: &[(&str, Value)]| Wah.preroll(&params_of(&Wah, vals), SR);
    let lfo = pre(&[]);
    assert!((lfo - settle_seconds(350.0, 3.0)).abs() < 1e-12);
    assert!((pre(&[("mode", Value::Enum(1))]) - lfo - 0.9).abs() < 1e-12);
}

#[test]
fn wah_popups_are_append_only() {
    let spec = Wah.spec();
    let mode = spec.params.iter().find(|p| p.id == "mode").expect("a mode popup");
    match &mode.ui {
        ParamUi::Popup { options } => assert_eq!(options, &["LFO", "Envelope"], "options only grow at the end"),
        other => panic!("mode is {other:?}"),
    }
    assert_eq!(mode.default, Value::Enum(0));
    assert_eq!(WAH_MODES, ["LFO", "Envelope"]);
}

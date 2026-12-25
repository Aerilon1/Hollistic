//! Regression tests for fixes to the audio restore effects.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use effectcraft_effects::Params;
use effectcraft_effects::audio_pitch as ap;
use effectcraft_effects::audio_rack::Step;
use effectcraft_effects::audio_rack::cached::{AudioJob, CachedAudio};
use effectcraft_project::Value;

const SR: u32 = 48_000;

struct Job;
impl AudioJob for Job {
    fn progress(&self, _: f32) {}
    fn cancelled(&self) -> bool {
        false
    }
}

fn pitch_steps(semitones: f64, quality: u32) -> Vec<Step> {
    let mut p = Params::default();
    p.values.insert("semitones".into(), Value::Scalar(semitones));
    p.values.insert("cents".into(), Value::Scalar(0.0));
    p.values.insert("quality".into(), Value::Enum(quality));
    vec![Step { at: 0, params: p }]
}

/// The energy centroid (frames) of the left channel.
fn centroid(x: &[f32]) -> f64 {
    let (mut a, mut b) = (0.0f64, 0.0f64);
    for (i, fr) in x.as_chunks::<2>().0.iter().enumerate() {
        let e = f64::from(fr[0]).powi(2);
        a += e * i as f64;
        b += e;
    }
    a / b
}

/// Pitch Shift keeps the sound where it was in time: a 300 ms tone burst
/// shifted by −24 … +24 semitones (both qualities) keeps its energy centroid within 0.5 ms (it
/// moved by half a frame × (1 / r − 1): +21 ms at −12, −11 ms at +12, +64 ms at −24).
#[test]
fn pitch_shift_keeps_the_timing() {
    let n = SR as usize;
    let burst: Vec<f32> = (0..n)
        .flat_map(|i| {
            let t = (i as f64 - 24_000.0) / f64::from(SR);
            let env = if t.abs() < 0.15 { 0.5 + 0.5 * (std::f64::consts::PI * t / 0.15).cos() } else { 0.0 };
            let v = (0.5 * env * (std::f64::consts::TAU * 440.0 * t).sin()) as f32;
            [v, v]
        })
        .collect();
    let c0 = centroid(&burst);
    for q in [0u32, 1] {
        for st in [-24.0, -12.0, -7.0, 5.0, 12.0, 24.0] {
            let out = ap::PITCH_SHIFT.render(&Job, &burst, SR, &pitch_steps(st, q)).unwrap();
            let d = (centroid(&out) - c0) / f64::from(SR) * 1000.0;
            assert!(d.abs() <= 0.5, "quality {q}, {st} semitones: the burst moved {d:.2} ms");
        }
    }
}

use effectcraft_effects::audio_rack::{self, RackEffect};

fn rack_params(e: &dyn RackEffect, vals: &[(&str, Value)]) -> Params {
    let spec = e.spec();
    let mut p = Params::default();
    for ps in &spec.params {
        p.values.insert(ps.id.to_string(), effectcraft_effects::default_value(ps, [64.0, 64.0]));
    }
    for (k, v) in vals {
        p.values.insert(k.to_string(), v.clone());
    }
    p
}

/// `input` mixed in `block`-frame blocks as the mixdown does (pre-roll in front, latency past the
/// end, both dropped).
fn mixdown(e: &dyn RackEffect, vals: &[(&str, Value)], input: &[f32], block: usize) -> Vec<f32> {
    let params = rack_params(e, vals);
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

/// The realtime cost of Clip Fix on heavily clipped sines (1 s, stereo,
/// 1024-frame blocks). Measured 2026-10-30 under other builds, seconds per second of audio
/// for 100 Hz at 0.7 / 100 Hz at 0.3 (5 ms runs) / 25 Hz at 0.3 (20 ms runs): dense solve 0.63 /
/// 0.64 / 3.84, banded Toeplitz 0.44 / 0.24 / 0.48.
#[test]
#[ignore = "bench"]
fn declip_cost_bench() {
    let e = audio_rack::get("ec.audio.declip").unwrap();
    for (hz, clip, max_run) in [(100.0, 0.7f32, 5.0), (100.0, 0.3, 5.0), (25.0, 0.3, 20.0)] {
        let x: Vec<f32> = (0..SR as usize)
            .flat_map(|i| {
                let v = ((std::f64::consts::TAU * hz * i as f64 / f64::from(SR)).sin() as f32).clamp(-clip, clip);
                [v, v]
            })
            .collect();
        let thr = 20.0 * f64::from(clip).log10() - 0.01;
        let t = std::time::Instant::now();
        let _ = mixdown(e, &[("threshold", Value::Scalar(thr)), ("maxRun", Value::Scalar(max_run))], &x, 1024);
        eprintln!("{hz} Hz clip {clip} maxRun {max_run}: {:.3} s for 1 s", t.elapsed().as_secs_f64());
    }
}

/// The least-squares interpolation by the dense normal equations (Gaussian elimination), the
/// reference for the banded solve.
fn lsar_dense(x: &[f64], s: usize, e: usize, a: &[f64]) -> Vec<f64> {
    let (p, m) = (a.len(), e - s);
    let c: Vec<f64> = std::iter::once(1.0).chain(a.iter().map(|v| -v)).collect();
    let mut ata = vec![vec![0.0f64; m]; m];
    let mut atb = vec![0.0f64; m];
    for n in s..e + p {
        let mut row = vec![0.0f64; m];
        let mut known = 0.0;
        for (j, cj) in c.iter().enumerate() {
            let idx = n - j;
            if (s..e).contains(&idx) { row[idx - s] = *cj } else { known += cj * x[idx] }
        }
        for u in 0..m {
            atb[u] -= row[u] * known;
            for v in 0..m {
                ata[u][v] += row[u] * row[v];
            }
        }
    }
    let tr: f64 = (0..m).map(|i| ata[i][i]).sum::<f64>() / m as f64;
    for (i, r) in ata.iter_mut().enumerate() {
        r[i] += tr * 1e-10 + 1e-15;
    }
    for col in 0..m {
        let piv = (col..m).max_by(|i, j| ata[*i][col].abs().total_cmp(&ata[*j][col].abs())).unwrap();
        ata.swap(col, piv);
        atb.swap(col, piv);
        for r in col + 1..m {
            let f = ata[r][col] / ata[col][col];
            for k in col..m {
                ata[r][k] -= f * ata[col][k];
            }
            atb[r] -= f * atb[col];
        }
    }
    let mut v = vec![0.0f64; m];
    for r in (0..m).rev() {
        let s: f64 = (r + 1..m).map(|k| ata[r][k] * v[k]).sum();
        v[r] = (atb[r] - s) / ata[r][r];
    }
    v
}

/// Click Removal's and Clip Fix's interpolation solves its banded system
/// (O(m · p²), not the dense m³ that made Clip Fix cost most of a core): the same samples as the
/// dense normal equations, for a 30-sample click and a 240-sample (5 ms) clipped run.
#[test]
fn banded_interpolation_matches_the_dense_solve() {
    use effectcraft_effects::audio_restore::{AR_ORDER, lpc, lsar};
    let x: Vec<f64> = (0..4000)
        .map(|i| {
            let t = i as f64 / f64::from(SR);
            0.4 * (std::f64::consts::TAU * 220.0 * t).sin()
                + 0.2 * (std::f64::consts::TAU * 1370.0 * t + 0.3).sin()
                + 0.05 * (std::f64::consts::TAU * 3100.0 * t).sin()
        })
        .collect();
    let a = lpc(&x[500..1500], AR_ORDER);
    for (s, e) in [(2000usize, 2030usize), (1800, 2040)] {
        let got = lsar(&x, s, e, &a).expect("solved");
        let want = lsar_dense(&x, s, e, &a);
        let d = got.iter().zip(&want).map(|(g, w)| (g - w).abs()).fold(0.0, f64::max);
        assert!(d <= 1e-6, "run {s}..{e}: {d}");
        // And it rebuilds the short gap it hid (a 5 ms gap of three tones is ill-conditioned).
        if e - s > 30 {
            continue;
        }
        let err = got.iter().zip(&x[s..e]).map(|(g, o)| (g - o).abs()).fold(0.0, f64::max);
        assert!(err <= 1e-3, "run {s}..{e}: {err} from the original");
    }
}

/// Click Removal's realtime cost (1 s of noisy tones with a click every
/// 20 ms, stereo, 1024-frame blocks; measured 2026-10-30 under other builds: 0.49 s per
/// second, half a core per layer).
#[test]
#[ignore = "bench"]
fn declick_cost_bench() {
    let e = audio_rack::get("ec.audio.declick").unwrap();
    let mut seed = 0x1234_5678u64;
    let x: Vec<f32> = (0..SR as usize)
        .flat_map(|i| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let t = i as f64 / f64::from(SR);
            let click = if i % 960 == 100 { 0.6 } else { 0.0 };
            let v = (0.3 * (std::f64::consts::TAU * 220.0 * t).sin() + 0.02 * ((seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5) + click) as f32;
            [v, v]
        })
        .collect();
    let t = std::time::Instant::now();
    let _ = mixdown(e, &[], &x, 1024);
    eprintln!("declick: {:.3} s for 1 s", t.elapsed().as_secs_f64());
}

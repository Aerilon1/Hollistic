//! The true-peak limiter under signals that are hard on it: loud noise,
//! a burst after silence, clicks and a square wave, at the rates the exporter writes, and the
//! meter's EBU readings at the rates and layouts the exporter measures.

use effectcraft_effects::loudness::{LoudnessMeter, TruePeak, TruePeakLimiter};

fn noise(frames: usize, channels: usize, amp: f32, seed: u32) -> Vec<f32> {
    let mut state = seed;
    let mut out = Vec::with_capacity(frames * channels);
    for _ in 0..frames * channels {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        out.push(((state >> 8) as f32 / (1u32 << 23) as f32 - 1.0) * amp);
    }
    out
}

fn true_peak_db(rate: u32, channels: u16, samples: &[f32]) -> f64 {
    let mut tp = TruePeak::new(rate, channels).expect("detector");
    tp.push(samples);
    // A trailing stretch of silence lets the interpolator see the last samples too.
    tp.push(&vec![0.0; 64 * channels as usize]);
    tp.max_dbtp().unwrap_or(f64::NEG_INFINITY)
}

fn limited(rate: u32, channels: u16, ceiling: f64, input: &[f32], block: usize) -> Vec<f32> {
    let mut l = TruePeakLimiter::new(rate, channels, ceiling, 1.5, 100.0).expect("limiter");
    let mut data = input.to_vec();
    for b in data.chunks_mut(block * channels as usize) {
        l.process(b);
    }
    data.extend(l.flush());
    data
}

/// Signals that stress the gain computer, `(name, interleaved stereo)`.
fn hard_signals(rate: u32) -> Vec<(&'static str, Vec<f32>)> {
    let n = rate as usize;
    let mut burst = vec![0.0f32; n];
    burst.extend(noise(n / 2, 2, 3.0, 7));
    let mut clicks = vec![0.0f32; 2 * n];
    for k in (100..n).step_by(rate as usize / 37) {
        clicks[2 * k] = 4.0;
        clicks[2 * k + 1] = -3.0;
        if k + 1 < n {
            clicks[2 * k + 2] = -4.0;
        }
    }
    let period = (rate / 441).max(4) as usize;
    let square: Vec<f32> = (0..n).flat_map(|i| if (i / (period / 2)).is_multiple_of(2) { [2.5f32, 2.5] } else { [-2.5, -2.5] }).collect();
    let fs2: Vec<f32> = (0..n)
        .flat_map(|i| {
            let v = 2.0 * (std::f32::consts::PI * 0.49 * i as f32 + 0.7).sin();
            [v, -v]
        })
        .collect();
    vec![("noise", noise(n * 2, 2, 2.0, 1)), ("burst after silence", burst), ("clicks", clicks), ("square", square), ("near fs/2", fs2)]
}

#[test]
fn the_limiter_never_goes_over_its_ceiling() {
    for rate in [44_100u32, 48_000, 96_000] {
        for (name, input) in hard_signals(rate) {
            for ceiling in [-1.0, -2.0] {
                let out = limited(rate, 2, ceiling, &input, 480);
                let peak = true_peak_db(rate, 2, &out);
                assert!(peak <= ceiling + 0.01, "{rate} Hz, {name}, ceiling {ceiling}: true peak {peak:.3} dBTP");
            }
        }
    }
}

#[test]
fn the_meter_reads_minus_23_at_every_export_rate_and_layout() {
    for rate in [22_050u32, 32_000, 44_100, 48_000, 88_200, 96_000, 192_000] {
        let amp = 10f64.powf(-23.0 / 20.0);
        let frames = rate as usize * 12;
        let mono: Vec<f32> = (0..frames).map(|i| (amp * (2.0 * std::f64::consts::PI * 1000.0 * i as f64 / rate as f64).sin()) as f32).collect();
        let stereo: Vec<f32> = mono.iter().flat_map(|&v| [v, v]).collect();
        let mut m = LoudnessMeter::new(rate, 2, false).expect("meter");
        m.push(&stereo);
        let i = m.snapshot().integrated.expect("integrated");
        assert!((i + 23.0).abs() <= 0.1, "{rate} Hz stereo: {i}");
        let mut m = LoudnessMeter::new(rate, 1, true).expect("meter");
        m.push(&mono);
        let i = m.snapshot().integrated.expect("integrated");
        assert!((i + 23.0).abs() <= 0.1, "{rate} Hz dual mono: {i}");
    }
}

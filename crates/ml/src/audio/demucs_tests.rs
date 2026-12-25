//! The separation model's STFT, layout and branch sum on synthetic signals (the
//! reference dump and the live network are `--ignored`: they need the export, which waits for the
//! user's download OK).

use super::*;

/// Band-limited test signal (no energy near Nyquist, where the dropped bin would show).
fn tones(n: usize, phase: f32) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let t = i as f32 / SR as f32;
            0.4 * (std::f32::consts::TAU * 220.0 * t + phase).sin()
                + 0.2 * (std::f32::consts::TAU * 3_100.0 * t).sin()
                + 0.1 * (std::f32::consts::TAU * 9_000.0 * t).cos()
        })
        .collect()
}

#[test]
fn the_spectrogram_has_the_models_shape() {
    for len in [SEGMENT, 1_024, 5_000] {
        let z = stft(&tones(len, 0.0));
        assert_eq!(z.frames, len.div_ceil(HOP), "{len}");
        assert_eq!(z.data.len(), BINS * z.frames);
    }
    assert_eq!(frames(SEGMENT), 336);
}

#[test]
fn round_trip_is_identity_away_from_the_segment_edges() {
    for len in [SEGMENT / 8, 20_000 + 333] {
        let x = tones(len, 0.3);
        let y = istft(&stft(&x), len);
        assert_eq!(y.len(), len);
        // Past the first and last 1536 samples every frame covering a sample is kept.
        let err = (PAD..len - PAD - HOP).map(|i| (y[i] - x[i]).abs()).fold(0f32, f32::max);
        assert!(err <= 1e-5, "{len}: {err}");
    }
}

#[test]
fn a_tone_lands_in_its_bin_with_the_normalized_scale() {
    // 64 cycles per frame: bin 64, |X| = A · Σw / 2 / 64 for a periodic Hann (Σw = 2048).
    let hz = 64.0 * SR as f64 / NFFT as f64;
    let x: Vec<f32> = (0..20_000).map(|i| (std::f64::consts::TAU * hz * i as f64 / SR as f64).cos() as f32).collect();
    let z = stft(&x);
    let t = z.frames / 2;
    let mag = |k: usize| z.data[k * z.frames + t].norm();
    assert!((mag(64) - 16.0).abs() < 1e-3, "{}", mag(64));
    assert!(mag(70) < 1e-3, "{}", mag(70));
}

#[test]
fn reflection_padding_matches_the_reference() {
    assert_eq!(reflect_pad(&[1.0, 2.0, 3.0, 4.0], 2, 3), [3.0, 2.0, 1.0, 2.0, 3.0, 4.0, 3.0, 2.0, 1.0]);
    // An input no longer than the pad gets zeros on the right first (pad1d).
    assert_eq!(reflect_pad(&[1.0, 2.0], 1, 2), [2.0, 1.0, 2.0, 0.0, 2.0]);
}

#[test]
fn complex_as_channels_round_trips_per_stem() {
    let a = stft(&tones(5_000, 0.0));
    let b = stft(&tones(5_000, 1.0));
    let cac = to_cac(&[a.clone(), b.clone()]);
    assert_eq!(cac.len(), 4 * BINS * a.frames);
    // Channel 1 (audio 0, imaginary), bin 3, frame 2.
    assert_eq!(cac[(BINS + 3) * a.frames + 2], a.data[3 * a.frames + 2].im);
    // A two-stem output with the spectrogram as stem 1.
    let mut two = vec![0f32; cac.len()];
    two.extend_from_slice(&cac);
    assert_eq!(from_cac(&two, 1, 2, a.frames), vec![a, b]);
}

/// The time branch is the mix, the spectral branch silent: the voice is the input.
struct PassTime;
impl Network for PassTime {
    fn run(&self, mix: &[f32], z: &[f32], _: usize, _: usize, _: usize) -> Result<Branches, JobError> {
        let mut time = vec![0f32; 3 * mix.len()];
        time.extend_from_slice(mix);
        Ok(Branches { stems: 4, time, spec: vec![0.0; 4 * z.len()] })
    }
}

/// A vocals-only export whose spectral branch is the mix's own spectrogram: the voice is the
/// inverse STFT of it.
struct PassSpec;
impl Network for PassSpec {
    fn run(&self, mix: &[f32], z: &[f32], _: usize, _: usize, _: usize) -> Result<Branches, JobError> {
        Ok(Branches { stems: 1, time: vec![0.0; mix.len()], spec: z.to_vec() })
    }
}

#[test]
fn the_branch_sum_picks_the_vocals_stem() {
    let seg = vec![tones(SEGMENT, 0.0), tones(SEGMENT, 2.0)];
    let v = segment_voice(&seg, &PassTime).unwrap();
    assert_eq!(v, seg);
    let v = segment_voice(&seg, &PassSpec).unwrap();
    for (got, x) in v.iter().zip(&seg) {
        let err = (PAD..SEGMENT - PAD - HOP).map(|i| (got[i] - x[i]).abs()).fold(0f32, f32::max);
        assert!(err <= 1e-5, "{err}");
    }
    struct Wrong;
    impl Network for Wrong {
        fn run(&self, _: &[f32], _: &[f32], _: usize, _: usize, _: usize) -> Result<Branches, JobError> {
            Ok(Branches { stems: 4, time: vec![0.0; 3], spec: vec![] })
        }
    }
    assert!(segment_voice(&seg, &Wrong).is_err());
}

#[test]
fn a_request_runs_on_the_segment_grid_and_keeps_its_level() {
    // Longer than one segment, with a DC offset the normalisation takes out and puts back.
    let n = SEGMENT + SEGMENT / 3;
    let ch: Vec<Vec<f32>> = (0..2).map(|c| tones(n, c as f32).iter().map(|v| v + 0.05).collect()).collect();
    let mut seen = vec![];
    let v = voice(&ch, &PassTime, &mut |d, t| {
        seen.push((d, t));
        Ok(())
    })
    .unwrap();
    assert_eq!(seen, [(1, 2), (2, 2)]);
    for (got, x) in v.iter().zip(&ch) {
        let err = got.iter().zip(x).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(err <= 1e-5, "{err}");
    }
    let norm = Norm::of(&ch);
    assert!((norm.mean - 0.05).abs() < 1e-3, "{norm:?}");
}

/// The reference's spectrogram of a fixture (`..\model-export\htdemucs\fixtures\`, written by the
/// export script: `spec_input.f32` mono samples, `spec_ref.f32` re/im pairs `[2048, T]`): ours
/// equals it within 1e-4. Skips without the fixture.
#[test]
#[ignore = "needs the reference dump from the export (the user's download OK)"]
fn the_spectrogram_equals_the_references_dump() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../model-export/htdemucs/fixtures");
    let read = |name: &str| -> Option<Vec<f32>> {
        let b = std::fs::read(dir.join(name)).ok()?;
        Some(b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect())
    };
    let (Some(x), Some(want)) = (read("spec_input.f32"), read("spec_ref.f32")) else {
        eprintln!("skipped: no fixture in {}", dir.display());
        return;
    };
    let z = stft(&x);
    assert_eq!(want.len(), 2 * z.data.len());
    let err = z.data.iter().zip(want.as_chunks::<2>().0).map(|(v, w)| (v.re - w[0]).abs().max((v.im - w[1]).abs())).fold(0f32, f32::max);
    assert!(err <= 1e-4, "{err}");
}

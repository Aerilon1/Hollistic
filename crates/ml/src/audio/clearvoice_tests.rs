//! ClearVoice's signal path against the Python bridge.
//!
//! The plain tests use the committed front-end fixtures (`testdata/clearvoice`, 0.6 s, made by
//! `..\model-export\clearvoice\make_fixtures.py` from the bridge's own functions) and scipy's
//! numbers. The `--ignored` ones need the ONNX exports and the chain fixtures (outside git,
//! `..\model-export\clearvoice\{onnx,fixtures}`; `EFFECTCRAFT_CLEARVOICE_DIR` overrides the
//! folder) and ONNX Runtime (CUDA when built with `--features cuda`):
//! `cargo test -p effectcraft-ml --profile gate --features cuda --lib audio::clearvoice -- --ignored --nocapture --test-threads 1`

use std::path::{Path, PathBuf};
use std::time::Instant;

use super::*;
use crate::vision::onnx::{self, OnnxModel};

fn read_f32(p: &Path) -> Vec<f32> {
    std::fs::read(p).unwrap_or_else(|e| panic!("{}: {e}", p.display())).as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
}

fn read_i16(p: &Path) -> Vec<i16> {
    std::fs::read(p).unwrap_or_else(|e| panic!("{}: {e}", p.display())).as_chunks::<2>().0.iter().map(|b| i16::from_le_bytes(*b)).collect()
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max)
}

/// SI-SDR of `est` against `reference` (dB).
fn si_sdr(est: &[f32], reference: &[f32]) -> f64 {
    assert_eq!(est.len(), reference.len());
    let dot: f64 = est.iter().zip(reference).map(|(a, b)| f64::from(*a) * f64::from(*b)).sum();
    let energy: f64 = reference.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>().max(1e-12);
    let a = dot / energy;
    let (mut s, mut e) = (0.0, 0.0);
    for (x, r) in est.iter().zip(reference) {
        let t = a * f64::from(*r);
        s += t * t;
        e += (f64::from(*x) - t).powi(2);
    }
    10.0 * (s / e.max(1e-30)).log10()
}

#[test]
fn front_ends_match_the_bridge() {
    let dir = crate::testutil::testdata("clearvoice");
    for i in 0..3 {
        let q = read_i16(&dir.join(format!("fe{i}.i16")));
        let x: Vec<f64> = q.iter().map(|v| f64::from(*v) / WAV_SCALE).collect();
        let x16: Vec<f64> = x.iter().map(|v| v * WAV_SCALE).collect();
        let (frames, feats) = se_features(&x16, None);
        let want = read_f32(&dir.join(format!("fe{i}_fbank.f32")));
        assert_eq!(frames * SE_FEATS, want.len());
        let d = max_diff(&feats, &want);
        eprintln!("fixture {i}: fbank + deltas max abs {d:.2e}");
        assert!(d <= 1e-4, "fixture {i}: fbank + deltas {d}");
        let x32: Vec<f32> = x.iter().map(|v| *v as f32).collect();
        let (frames, mel) = sr_mel(&x32);
        // The bridge's torch runs in f32: near the 1e-5 clamp (bands ~100 dB down) its log is up
        // to ~3e-4 from the same lines in f64 (`fe<i>_mel64`), so the 1e-4 bound is against
        // that and the f32 output gets its own error's margin.
        let want = read_f32(&dir.join(format!("fe{i}_mel64.f32")));
        assert_eq!(frames * SR_MELS, want.len());
        let d = max_diff(&mel, &want);
        let d32 = max_diff(&mel, &read_f32(&dir.join(format!("fe{i}_mel.f32"))));
        eprintln!("fixture {i}: log mel max abs {d:.2e} (vs the bridge's f32 torch {d32:.2e})");
        assert!(d <= 1e-4 && d32 <= 1e-3, "fixture {i}: log mel {d} / {d32}");
    }
}

#[test]
fn deltas_of_a_ramp_are_its_slope() {
    let x: Vec<f32> = (0..20).map(|v| v as f32).collect();
    let d = deltas(&x, 1, 20);
    assert!(d[2..18].iter().all(|v| (v - 1.0).abs() < 1e-6), "{d:?}");
    // Edges repeat: the first frame sees 0, 0, 0, 1, 2.
    assert!((d[0] - 0.5).abs() < 1e-6, "{}", d[0]);
}

#[test]
fn butterworth_and_filtfilt_match_scipy() {
    let close = |a: &[f64], b: &[f64], tol: f64| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() <= tol * y.abs().max(1e-3));
    // scipy 1.17.1 `butter(4, wn, btype)`.
    let cases: [(f64, bool, [f64; 5], [f64; 5]); 4] = [
        (
            0.3,
            false,
            [0.018563010626897174, 0.0742520425075887, 0.11137806376138304, 0.0742520425075887, 0.018563010626897174],
            [1.0, -1.570398851228172, 1.27561332498328, -0.4844033683350857, 0.07619706461033242],
        ),
        (
            0.3,
            true,
            [0.27541328807230436, -1.1016531522892175, 1.6524797284338262, -1.1016531522892175, 0.27541328807230436],
            [1.0, -1.570398851228172, 1.2756133249832797, -0.4844033683350857, 0.07619706461033242],
        ),
        (
            0.02,
            false,
            [8.984861463970646e-07, 3.5939445855882583e-06, 5.390916878382387e-06, 3.5939445855882583e-06, 8.984861463970646e-07],
            [1.0, -3.835825540647348, 5.520819136622229, -3.5335352194630145, 0.848555999266477],
        ),
        (
            0.02,
            true,
            [0.9211709934999415, -3.684683973999766, 5.527025960999649, -3.684683973999766, 0.9211709934999415],
            [1.0, -3.835825540647348, 5.520819136622229, -3.5335352194630145, 0.848555999266477],
        ),
    ];
    for (wn, high, b, a) in cases {
        let (gb, ga) = butter4(wn, high);
        assert!(close(&gb, &b, 1e-9) && close(&ga, &a, 1e-9), "wn {wn} high {high}: {gb:?} {ga:?}");
    }
    // `filtfilt(b, a, sin(0.37 n) + 0.1 n / 100)` over 100 samples, at a few indices.
    let x: Vec<f64> = (0..100).map(|n| (n as f64 * 0.37).sin() + 0.1 * n as f64 / 100.0).collect();
    let at = [0usize, 1, 17, 50, 98, 99];
    let want_low = [-0.0005003302634104083, 0.3619745026860853, 0.023813696243483937, -0.2923672412445003, -0.8549813772825579, -0.7807781671425291];
    let want_high =
        [0.0005003302634102461, 0.0006409292788762803, 9.438312829224832e-07, -0.00011337766811297684, -0.039766267734258225, -1.591276486614425e-06];
    for (high, want) in [(false, want_low), (true, want_high)] {
        let (b, a) = butter4(0.3, high);
        let y = filtfilt(&b, &a, &x);
        for (i, w) in at.iter().zip(want) {
            assert!((y[*i] - w).abs() < 1e-9, "high {high} [{i}]: {} vs {w}", y[*i]);
        }
    }
}

/// An empty filter's state length was `0 − 1` (an overflow, or `usize::MAX` rows).
#[test]
fn degenerate_filters_do_not_panic() {
    assert!(lfilter_zi(&[], &[]).is_empty());
    let x: Vec<f64> = (0..10).map(|i| f64::from(i) * 0.25 - 1.0).collect();
    assert_eq!(filtfilt(&[], &[], &x).len(), x.len());
    assert_eq!(filtfilt(&[1.0], &[1.0], &x), x);
}

#[test]
fn windowed_decoding_is_seamless_and_covers_every_sample() {
    for n in [1000, WINDOW, WINDOW + 1, WINDOW + HOP, WINDOW + HOP + 7, 5 * WINDOW + 123] {
        let x: Vec<f64> = (0..n).map(|i| ((i * 7919) % 1000) as f64 / 500.0 - 1.0).collect();
        let y = windowed(&x, &mut |seg| Ok(seg.iter().map(|v| v * 2.0).collect())).unwrap();
        assert_eq!(y.len(), n);
        assert!(y.iter().zip(&x).all(|(a, b)| (a - 2.0 * b).abs() < 1e-9), "identity for {n} samples");
    }
    // Windows that disagree (a vocoder's phases) meet without a step.
    let mut level = 0.0;
    let y = windowed(&vec![0.0; 5 * WINDOW], &mut |seg| {
        let v = vec![level; seg.len()];
        level += 1.0;
        Ok(v)
    })
    .unwrap();
    let step = y.windows(2).map(|w| (w[1] - w[0]).abs()).fold(0.0, f64::max);
    assert!(step < 0.01 && y[0] == 0.0, "step {step}");
}

#[test]
fn a_unit_mask_gives_the_input_back() {
    let n = WINDOW / 4 + 77;
    let x: Vec<f64> = (0..n).map(|i| (i as f64 * 0.01).sin() * 1000.0).collect();
    let frames = 1 + (n - SE_WIN) / SE_SHIFT;
    let y = apply_mask(&x, &vec![1.0; frames * SE_BINS], frames);
    let covered = SE_WIN + SE_SHIFT * (frames - 1);
    assert_eq!(y.len(), n);
    let err = x.iter().zip(&y).take(covered).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
    assert!(err < 1e-3, "{err}");
    assert!(y[covered..].iter().all(|v| *v == 0.0));
}

#[test]
fn band_substitution_keeps_a_silent_inputs_restoration() {
    let y = keep_input_band(&vec![0.0; 4800], &vec![1.0; 4800]);
    assert!(y.iter().all(|v| (v - 1.0).abs() < 1e-12));
    let low: Vec<f64> = (0..48_000).map(|i| (i as f64 * 0.05).sin()).collect();
    let high: Vec<f64> = (0..48_000).map(|i| (i as f64 * 1.9).sin() * 0.1).collect();
    let y = keep_input_band(&low, &high);
    assert!(y.len() == 48_000 && y.iter().all(|v| v.is_finite()));
}

/// Stand-ins: a unit mask and a silent generator.
struct Unit;

impl Networks for Unit {
    fn mask(&self, _feats: &[f32], frames: usize) -> Result<Vec<f32>, JobError> {
        Ok(vec![1.0; frames * SE_BINS])
    }
    fn restore(&self, _mel: &[f32], frames: usize) -> Result<Vec<f32>, JobError> {
        Ok(vec![0.0; frames * SR_HOP])
    }
}

#[test]
fn the_chain_keeps_length_reports_progress_and_stops_on_cancel() {
    let n = WINDOW + HOP + 999;
    let x: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.003).sin() * 0.3).collect();
    let mut seen = vec![];
    let y = enhance(&x, &Unit, true, true, Some(1), &mut |f| {
        seen.push(f);
        Ok(())
    })
    .unwrap();
    assert_eq!(y.len(), n);
    assert!(y.iter().all(|v| v.is_finite()));
    assert!(seen.windows(2).all(|w| w[0] <= w[1]) && seen.last() == Some(&1.0), "{seen:?}");
    assert_eq!(seen.len(), 2 * 3 + 1);
    let r = enhance(&x, &Unit, true, false, None, &mut |_| Err(JobError::Cancelled));
    assert!(matches!(r, Err(JobError::Cancelled)));
    // Neither stage: the input back.
    assert_eq!(enhance(&x, &Unit, false, false, None, &mut |_| Ok(())).unwrap(), x);
}

// ---- live: the exports in ONNX Runtime against the bridge ------------------------------------------------------

fn spike_dir() -> PathBuf {
    std::env::var_os("EFFECTCRAFT_CLEARVOICE_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../model-export/clearvoice"))
}

struct Ort {
    se: OnnxModel,
    sr: OnnxModel,
}

fn first(outs: Vec<(String, Vec<usize>, Vec<f32>)>, id: &str) -> Result<Vec<f32>, JobError> {
    outs.into_iter().next().map(|o| o.2).ok_or_else(|| JobError::internal(format!("{id}: no output")))
}

impl Networks for Ort {
    fn mask(&self, feats: &[f32], frames: usize) -> Result<Vec<f32>, JobError> {
        first(self.se.run_outputs(&[("feats", feats, vec![1, frames, SE_FEATS])], &[])?, &self.se.id)
    }
    fn restore(&self, mel: &[f32], frames: usize) -> Result<Vec<f32>, JobError> {
        first(self.sr.run_outputs(&[("mel", mel, vec![1, SR_MELS, frames])], &[])?, &self.sr.id)
    }
}

/// The exports in ONNX Runtime (CUDA when the build and the machine have it), or None (skipped).
fn live() -> Option<Ort> {
    let e = crate::vision::tests::ort_engine()?;
    let cuda = e.device.vram().is_some();
    let dir = spike_dir().join("onnx");
    let (se, sr) = (dir.join("mossformer2_se_48k.onnx"), dir.join("mossformer2_sr_48k.onnx"));
    if !se.is_file() || !sr.is_file() || !spike_dir().join("fixtures").is_dir() {
        eprintln!("skipped: no exports / fixtures in {}", spike_dir().display());
        return None;
    }
    eprintln!("ONNX Runtime on {}", if cuda { "CUDA" } else { "the CPU" });
    // The worker's own session options (restore: TF32).
    let open = |id: &str, p: &Path| onnx::open_with(id, p, cuda, crate::audio::enhance::tuning(id)).unwrap();
    Some(Ort { se: open(crate::audio::enhance::CV_SE, &se), sr: open(crate::audio::enhance::CV_SR, &sr) })
}

fn fixture(name: &str) -> Vec<f32> {
    read_f32(&spike_dir().join("fixtures").join(name))
}

/// One window through each network with its intermediate tensors (the noisy clip's first).
#[test]
#[ignore = "needs the ClearVoice exports, their fixtures and ONNX Runtime"]
fn live_windows_match_the_bridge() {
    let Some(nets) = live() else { return };
    let x: Vec<f64> = fixture("noisy_in.f32").iter().take(WINDOW).map(|v| f64::from(*v)).collect();
    let x16: Vec<f64> = x.iter().map(|v| v * WAV_SCALE).collect();
    let (frames, feats) = se_features(&x16, None);
    let d = max_diff(&feats, &fixture("win_se_feats.f32"));
    eprintln!("SE features (4 s): max abs {d:.2e}");
    let mask = nets.mask(&fixture("win_se_feats.f32"), frames).unwrap();
    let want = fixture("win_se_mask.f32");
    eprintln!("SE mask (ORT vs torch, same features): max abs {:.2e}", max_diff(&mask, &want));
    let out: Vec<f32> = apply_mask(&x16, &want, frames).iter().map(|v| (v / WAV_SCALE) as f32).collect();
    let db = si_sdr(&out, &fixture("win_se_out.f32"));
    eprintln!("SE masked iSTFT (torch's mask): SI-SDR {db:.1} dB");
    assert!(db >= 80.0, "{db}");
    let xd: Vec<f32> = fixture("noisy_denoise.f32").into_iter().take(WINDOW).collect();
    let (frames, mel) = sr_mel(&xd);
    eprintln!("SR mel (4 s): max abs {:.2e}", max_diff(&mel, &fixture("win_sr_mel.f32")));
    let y = nets.restore(&fixture("win_sr_mel.f32"), frames).unwrap();
    let db = si_sdr(&y, &fixture("win_sr_y.f32"));
    eprintln!("SR network (ORT vs torch, same mel): SI-SDR {db:.1} dB");
    assert!(d <= 1e-3 && db >= 45.0);
}

/// The whole chain (dither off on both sides) on the three clips, each stage alone and both:
/// SI-SDR against the bridge. the sessions have the worker's options (restore: TF32), so
/// the bound is the bridge's own CUDA floor (≥ 45 dB; 47.6-88.1 measured), not the CPU fixtures' 80.
#[test]
#[ignore = "needs the ClearVoice exports, their fixtures and ONNX Runtime"]
fn live_chains_match_the_bridge() {
    let Some(nets) = live() else { return };
    let mut worst = f64::INFINITY;
    for name in ["noisy", "band", "clean"] {
        let x = fixture(&format!("{name}_in.f32"));
        for (stage, d, r) in [("denoise", true, false), ("restore", false, true), ("both", true, true)] {
            let y = enhance(&x, &nets, d, r, None, &mut |_| Ok(())).unwrap();
            let db = si_sdr(&y, &fixture(&format!("{name}_{stage}.f32")));
            eprintln!("{name:>5} {stage:>7}: SI-SDR {db:.1} dB");
            worst = worst.min(db);
        }
    }
    assert!(worst >= 45.0, "worst {worst:.1} dB");
}

/// With the training dither on, the bridge differs from itself; ours (dithered) should sit as
/// close to it as two bridge runs do (both in f32: with the sessions' TF32 on, ours is ~73 dB
/// from the CPU bridge, as the bridge's own CUDA run is: `bridge_cuda_floor.py`).
#[test]
#[ignore = "needs the ClearVoice exports, their fixtures and ONNX Runtime"]
fn live_dithered_denoise_is_as_close_as_the_bridge_to_itself() {
    let Some(nets) = live() else { return };
    let x = fixture("noisy_in.f32");
    let (b1, b2) = (fixture("noisy_denoise_dither1.f32"), fixture("noisy_denoise_dither2.f32"));
    let own = si_sdr(&b2, &b1);
    let ours = enhance(&x, &nets, true, false, Some(2710), &mut |_| Ok(())).unwrap();
    let vs = si_sdr(&ours, &b1);
    eprintln!(
        "bridge vs bridge {own:.1} dB; ours (dithered) vs bridge {vs:.1} dB; ours vs the undithered bridge {:.1} dB",
        si_sdr(&ours, &fixture("noisy_denoise.f32"))
    );
    assert!(vs >= own - 3.0, "{vs:.1} vs {own:.1}");
}

/// Plan item 4: one minute of speech (`bench_bridge.py`'s input), the models loaded once:
/// seconds per minute for each stage, first run and the median of three more. The sessions run
/// with the worker's own CUDA options ([`crate::audio::enhance::tuning`]: restore in TF32, as the
/// bridge's torch runs its cuDNN convolutions; 1.24-1.29x the bridge with it, 1.5x without).
#[test]
#[ignore = "needs the ClearVoice exports, their fixtures and ONNX Runtime"]
fn live_one_minute_time() {
    let t0 = Instant::now();
    let Some(nets) = live() else { return };
    eprintln!("load both: {:.2} s", t0.elapsed().as_secs_f64());
    let x = fixture("minute_in.f32");
    let secs = x.len() as f64 / f64::from(RATE);
    let mut last = vec![];
    for (stage, d, r) in [("denoise", true, false), ("restore", false, true), ("both", true, true)] {
        let mut runs = vec![];
        for _ in 0..4 {
            let t = Instant::now();
            last = enhance(&x, &nets, d, r, Some(1), &mut |_| Ok(())).unwrap();
            runs.push(t.elapsed().as_secs_f64());
        }
        let mut warm = runs[1..].to_vec();
        warm.sort_by(f64::total_cmp);
        eprintln!(
            "{stage:>7}: first {:.2} s, warm median {:.2} s ({:.2}-{:.2}) -> {:.2} s per minute",
            runs[0],
            warm[1],
            warm[0],
            warm[2],
            warm[1] * 60.0 / secs
        );
    }
    // Front ends alone (CPU), for the split.
    let t = Instant::now();
    for s in window_starts(x.len()).0 {
        let seg: Vec<f64> = x.iter().skip(s).take(WINDOW).map(|v| f64::from(*v) * WAV_SCALE).collect();
        let _ = se_features(&seg, None);
        let seg32: Vec<f32> = seg.iter().map(|v| (v / WAV_SCALE) as f32).collect();
        let _ = sr_mel(&seg32);
    }
    eprintln!("front ends alone: {:.2} s per minute", t.elapsed().as_secs_f64() * 60.0 / secs);
    let bridge = spike_dir().join("fixtures/minute_bridge_both.f32");
    if bridge.is_file() {
        eprintln!("both vs the bridge's (both dithered, CUDA): SI-SDR {:.1} dB", si_sdr(&last, &read_f32(&bridge)));
    }
}

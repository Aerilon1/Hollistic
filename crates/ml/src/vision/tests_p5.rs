//! Tests of the frame analysis commands (`cuts`, `dedup`) and the FlowNetS network.
//! The model tests (`#[ignore]`) need the downloaded weights (and ONNX Runtime for `cuts`):
//! `cargo test -p effectcraft-ml --lib tests_p5 -- --ignored --nocapture`, on the GPU with
//! `CUDA_COMPUTE_CAP=120 … --features cuda` and the runtime's `cuda\bin` on `PATH`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use candle_core::{DType, Device, Tensor};
use effectcraft_ml_protocol::{CutsParams, CutsReply, DedupParams, ErrorKind};

use super::analyse::{cuts, resize_planes};
use super::flownets::{FlowNetS, MEAN, MODEL_ID, dedup, frame_tensor, mean_abs, read_legacy};
use crate::config::Config;
use crate::engine::{Engine, JobError, Sink};
use crate::models::Registry;
use crate::testutil::{Buf, engine, temp, testdata};

static IDS: AtomicU64 = AtomicU64::new(5000);

fn fixture(name: &str) -> std::path::PathBuf {
    testdata("flownets").join(name)
}

fn pack(frames: &[Vec<f32>]) -> Vec<u8> {
    frames.iter().flat_map(|f| f.iter().flat_map(|v| half::f16::from_f32(*v).to_le_bytes())).collect()
}

// ---------------------------------------------------------------- FlowNetS and its weights

#[test]
fn reads_a_legacy_checkpoint() {
    let m = read_legacy(&fixture("tiny_legacy.pth")).unwrap();
    let mut names: Vec<&String> = m.keys().collect();
    names.sort();
    assert_eq!(names, ["conv.bias", "conv.weight", "slice", "view.t"]);
    let w = &m["conv.weight"];
    assert_eq!(w.dims(), [2, 3, 2, 2]);
    assert_eq!(w.flatten_all().unwrap().to_vec1::<f32>().unwrap(), (0..24).map(|i| i as f32 * 0.5).collect::<Vec<_>>());
    assert_eq!(m["conv.bias"].to_vec1::<f32>().unwrap(), [1.5, -2.0]);
    // A slice of a larger storage (offset 3).
    assert_eq!(m["slice"].to_vec1::<f32>().unwrap(), [3.0, 4.0, 5.0, 6.0]);
    assert_eq!(m["view.t"].dims(), [4, 3]);
    assert_eq!(m["view.t"].to_vec2::<f32>().unwrap()[1], [1.0, 5.0, 9.0]);
    // Not a legacy file, or no file: an error, no panic.
    assert!(read_legacy(&fixture("meta.json")).is_err());
    assert!(read_legacy(&fixture("missing.pth")).is_err());
}

/// A damaged checkpoint (it is a download) is an error: cut short anywhere,
/// or a storage claiming 2³¹ elements (read as far as the file goes, not allocated up front).
#[test]
fn a_damaged_legacy_checkpoint_is_an_error() {
    let good = std::fs::read(fixture("tiny_legacy.pth")).unwrap();
    let d = temp("legacy-damaged");
    let path = d.join("bad.pth");
    for len in (0..good.len()).step_by(3) {
        std::fs::write(&path, &good[..len]).unwrap();
        assert!(read_legacy(&path).is_err(), "cut at {len}");
    }
    // The first storage's element count follows the storage keys' list (`… e.`).
    let at = good.windows(2).rposition(|w| w == b"e.").unwrap() + 2;
    let mut big = good.clone();
    big[at..at + 8].copy_from_slice(&(1u64 << 31).to_le_bytes());
    std::fs::write(&path, &big).unwrap();
    let e = read_legacy(&path).unwrap_err().to_string();
    assert!(e.contains("ends early"), "{e}");
    let _ = std::fs::remove_dir_all(d);
}

#[test]
fn frames_are_padded_by_repeating_edges_and_centred_on_the_mean() {
    // A 2×1 frame: (1, 0.5, 0) and (0, 0, 1), padded to 3×2.
    let px: Vec<u8> = [1.0f32, 0.5, 0.0, 0.0, 0.0, 1.0].iter().flat_map(|v| half::f16::from_f32(*v).to_le_bytes()).collect();
    let v = frame_tensor(&px, (2, 1), (3, 2), &Device::Cpu).unwrap().to_vec3::<f32>().unwrap();
    assert!((v[0][0][0] - (1.0 - MEAN[0])).abs() < 1e-6);
    assert!((v[1][1][0] - (0.5 - MEAN[1])).abs() < 1e-6, "edge repeated down");
    assert!((v[2][1][2] - (1.0 - MEAN[2])).abs() < 1e-6, "edge repeated right and down");
}

#[test]
fn dedup_refuses_bad_requests() {
    let (e, _) = engine(Config::default(), vec![]);
    let run = |p: DedupParams| {
        let job = e.register(IDS.fetch_add(1, Ordering::SeqCst)).unwrap();
        dedup(&e, &job, &p)
    };
    let base = DedupParams { model: None, input: "nope.bin".into(), width: 64, height: 64, count: 2, threshold: 0.1 };
    for p in [
        DedupParams { model: Some("raft".into()), ..base.clone() },
        DedupParams { count: 1, ..base.clone() },
        DedupParams { width: 2, ..base.clone() },
        DedupParams { threshold: f64::NAN, ..base.clone() },
        base.clone(),
    ] {
        assert!(matches!(run(p), Err(JobError::Failed(ErrorKind::BadRequest, _))));
    }
}

fn rgb_f16(name: &str) -> Vec<u8> {
    std::fs::read(fixture(name)).unwrap().iter().flat_map(|b| half::f16::from_f32(f32::from(*b) / 255.0).to_le_bytes()).collect()
}

fn candle_device() -> Device {
    if cfg!(feature = "cuda") { Device::new_cuda(0).unwrap_or(Device::Cpu) } else { Device::Cpu }
}

/// The Candle network matches PyTorch's FlowNetS on the fixture pair.
#[test]
#[ignore = "needs the FlowNetS weights (Window > AI Engine > Download, or the frame weights folder)"]
fn flownets_matches_pytorch() {
    let Some(path) = crate::testutil::model_file(MODEL_ID) else { return };
    let dev = candle_device();
    let t0 = Instant::now();
    let net = FlowNetS::load(&path, &dev).unwrap();
    eprintln!("loaded in {} ms on {dev:?}", t0.elapsed().as_millis());
    let (w, h) = (160, 96);
    let a = frame_tensor(&rgb_f16("a.rgb"), (w, h), (w, h), &dev).unwrap();
    let b = frame_tensor(&rgb_f16("b.rgb"), (w, h), (w, h), &dev).unwrap();
    let flow = net.forward(&Tensor::cat(&[&a, &b], 0).unwrap().unsqueeze(0).unwrap()).unwrap();
    assert_eq!(flow.dims(), [1, 2, 24, 40]);
    let got = flow.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    let want: Vec<f32> = std::fs::read(fixture("flow2.f32")).unwrap().as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
    let max = got.iter().zip(&want).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
    let scale = want.iter().map(|x| x.abs()).fold(0f32, f32::max);
    eprintln!("max |difference| {max} (largest value {scale}); mean |flow| {}", mean_abs(&flow, (40, 24)).unwrap());
    assert!(max < 1e-3 * scale.max(1.0), "max difference {max}");
    // Speed at a dedup working size (512 × 288, padded to 512 × 320).
    let big = Tensor::zeros((1, 6, 320, 512), DType::F32, &dev).unwrap();
    net.forward(&big).unwrap();
    let t1 = Instant::now();
    for _ in 0..5 {
        mean_abs(&net.forward(&big).unwrap(), (128, 72)).unwrap();
    }
    eprintln!("512×288 pair: {:.1} ms", t1.elapsed().as_secs_f64() * 200.0);
}

/// `dedup` keeps the moved frames and drops the repeats.
#[test]
#[ignore = "needs the FlowNetS weights"]
fn dedup_keeps_the_moved_frames() {
    let Some(path) = crate::testutil::model_file(MODEL_ID) else { return };
    let dir = temp("flownets-dedup");
    // The weights' folder is `<frame weights>/flownets/<file>`.
    let fw = path.parent().and_then(|p| p.parent()).map(|p| p.to_path_buf());
    let config = Config { frame_weights_dir: fw, ..Config::default() };
    let mut device = crate::device::Device::cpu();
    device.candle = candle_device();
    let e = Arc::new(Engine::new(config, device, Registry::builtin(), Sink::new(Box::new(Buf::default()))));
    // The reference a, then a, b, b, a.
    let (a, b) = (rgb_f16("a.rgb"), rgb_f16("b.rgb"));
    let packed: Vec<u8> = [&a, &a, &b, &b, &a].iter().flat_map(|f| f.iter().copied()).collect();
    let input = dir.join("frames.bin");
    std::fs::write(&input, packed).unwrap();
    let job = e.register(IDS.fetch_add(1, Ordering::SeqCst)).unwrap();
    let p = DedupParams { model: None, input: input.display().to_string(), width: 160, height: 96, count: 5, threshold: 0.04 };
    let r = dedup(&e, &job, &p).unwrap();
    eprintln!("{r:?}");
    assert_eq!(r.kept, [2, 4], "{r:?}");
    assert_eq!(r.scores.len(), 4);
    assert!(r.scores[0] < 0.04 && r.scores[1] > 0.04 && r.scores[2] < 0.04, "{r:?}");
    crate::testutil::assert_no_lock_violations(&e);
    let _ = std::fs::remove_dir_all(dir);
}

// ---------------------------------------------------------------- cuts

#[test]
fn resizing_keeps_a_flat_colour_and_squashes() {
    let (w, h) = (8, 4);
    let px: Vec<f32> = (0..w * h).flat_map(|_| [0.25f32, 0.5, 1.0]).collect();
    let v = resize_planes(&pack(&[px]), (w, h), 6);
    assert_eq!(v.len(), 3 * 36);
    assert!(v[..36].iter().all(|x| (x - 0.25).abs() < 1e-3) && v[72..].iter().all(|x| (x - 1.0).abs() < 1e-3));
}

#[test]
fn cuts_refuses_bad_requests_before_any_model_loads() {
    let (e, _) = engine(Config::default(), vec![]);
    let dir = temp("cuts-bad");
    let f = dir.join("f.bin");
    std::fs::write(&f, pack(&[vec![0.5; 4 * 4 * 3], vec![0.5; 4 * 4 * 3]])).unwrap();
    let run = |p: CutsParams| {
        let job = e.register(IDS.fetch_add(1, Ordering::SeqCst)).unwrap();
        cuts(&e, &job, &p)
    };
    let base = CutsParams { model: None, input: f.display().to_string(), width: 4, height: 4, count: 2, half: true };
    let kind = |r: Result<CutsReply, JobError>| match r {
        Err(JobError::Failed(k, _)) => k,
        other => panic!("{other:?}"),
    };
    assert_eq!(kind(run(CutsParams { model: Some("nope".into()), ..base.clone() })), ErrorKind::BadRequest);
    assert_eq!(kind(run(CutsParams { count: 1, ..base.clone() })), ErrorKind::BadRequest);
    assert_eq!(kind(run(CutsParams { count: 3, ..base.clone() })), ErrorKind::BadRequest, "file too short");
    // Nothing registered: the model is missing.
    assert_eq!(kind(run(base.clone())), ErrorKind::MissingModel);
    let _ = std::fs::remove_dir_all(dir);
}

/// The classifier scores the cut between two different shots highest (ONNX Runtime from the AI
/// runtime, the downloaded `maxxvit-fp16`).
#[test]
#[ignore = "needs ONNX Runtime (AI runtime) and the maxxvit export"]
fn maxxvit_scores_the_cut_highest() {
    let Some(e) = super::tests::ort_engine() else { return };
    if crate::testutil::model_file("maxxvit-fp16").is_none() {
        return;
    }
    let (w, h) = (192usize, 108usize);
    let shot = |kind: u32, dx: f32| -> Vec<f32> {
        (0..w * h)
            .flat_map(|k| {
                let (x, y) = ((k % w) as f32 + dx, (k / w) as f32);
                match kind {
                    0 => [0.5 + 0.4 * (x * 0.1).sin(), 0.4 + 0.3 * (y * 0.08).cos(), 0.2],
                    _ => [0.1, 0.3 + 0.5 * (((x / 16.0).floor() + (y / 16.0).floor()) % 2.0), 0.8 - 0.3 * (x * 0.03).sin()],
                }
            })
            .collect()
    };
    let frames: Vec<Vec<f32>> = (0..4).map(|i| shot(0, i as f32 * 2.0)).chain((0..4).map(|i| shot(1, i as f32 * 3.0))).collect();
    let dir = temp("cuts-maxxvit");
    let f = dir.join("f.bin");
    std::fs::write(&f, pack(&frames)).unwrap();
    let job = e.register(IDS.fetch_add(1, Ordering::SeqCst)).unwrap();
    let p = CutsParams { model: None, input: f.display().to_string(), width: w as u32, height: h as u32, count: 8, half: true };
    let t0 = Instant::now();
    let r = cuts(&e, &job, &p).unwrap();
    eprintln!("{r:?} in {} ms (first run includes loading)", t0.elapsed().as_millis());
    let t1 = Instant::now();
    let job = e.register(IDS.fetch_add(1, Ordering::SeqCst)).unwrap();
    cuts(&e, &job, &p).unwrap();
    eprintln!("warm: {:.1} ms per pair", t1.elapsed().as_secs_f64() * 1000.0 / 7.0);
    let best = r.scores.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i).unwrap();
    assert_eq!(best, 3, "{r:?}");
    assert!(r.scores[3] > 0.5 && r.scores.iter().enumerate().all(|(i, s)| i == 3 || *s < 0.5), "{r:?}");
    crate::testutil::assert_no_lock_violations(&e);
    let _ = std::fs::remove_dir_all(dir);
}

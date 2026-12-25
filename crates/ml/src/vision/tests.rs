//! The frame engine's tests. The parity tests (`#[ignore]`: they need ONNX
//! Runtime from the AI runtime and the RIFE exports) compare `interp` with the old frames
//! bridge's output on the fixtures in `testdata/interp` (see `testdata/README.md`):
//! `cargo test -p effectcraft-ml --lib vision -- --ignored --nocapture` (CPU), and on the GPU
//! `CUDA_COMPUTE_CAP=120 cargo test -p effectcraft-ml --features cuda --lib vision -- --ignored
//! --nocapture` with the runtime's `cuda\bin` on `PATH`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use effectcraft_ml_protocol::{ErrorKind, InterpParams, InterpReply};
use half::f16;

use super::interp::{self, Step};
use super::onnx;
use crate::config::Config;
use crate::engine::{Engine, JobError, Sink};
use crate::models::{Base, ModelSpec, Registry};
use crate::testutil::{Buf, engine, temp};

static IDS: AtomicU64 = AtomicU64::new(1);

fn run(e: &Engine, p: &InterpParams) -> Result<InterpReply, JobError> {
    let job = e.register(IDS.fetch_add(1, Ordering::SeqCst)).unwrap();
    interp::interp(e, &job, p)
}

/// Pins RIFE 4.22 (what the parity fixtures and the timing tests were made with; the
/// default model is RIFE 4.25 since 2026-10-11).
fn params(w: u32, h: u32, c: u8, a: Option<&Path>, b: Option<&Path>, t: &[f64], out: &[PathBuf]) -> InterpParams {
    InterpParams {
        model: Some("rife4.22".into()),
        width: w,
        height: h,
        channels: c,
        a: a.map(|p| p.display().to_string()),
        b: b.map(|p| p.display().to_string()),
        a_key: Some(41),
        b_key: Some(42),
        t: t.to_vec(),
        out: out.iter().map(|p| p.display().to_string()).collect(),
        half: true,
        ensemble: false,
        scale: None,
        dynamic_scale: false,
        flow_file: None,
        flow_format: None,
        flow_replace: None,
    }
}

#[test]
fn variant_ids_name_scale_and_precision() {
    assert_eq!(interp::variant_id("rife4.22", 1.0, true, false), "rife4.22-fp16");
    assert_eq!(interp::variant_id("rife4.22", 0.5, false, false), "rife4.22-s0.5-fp32");
    assert_eq!(interp::variant_id("rife4.25", 2.0, true, true), "rife4.25-ens-s2-fp16"); // A kept model
}

#[test]
fn candidates_fall_back_from_ensemble_to_the_other_precision_and_scale_one() {
    let ids: Vec<String> = interp::candidates("rife4.22", 0.5, false, true).into_iter().map(|c| c.id).collect();
    assert_eq!(
        ids,
        [
            "rife4.22-ens-s0.5-fp32",
            "rife4.22-ens-s0.5-fp16",
            "rife4.22-ens-fp32",
            "rife4.22-ens-fp16",
            "rife4.22-s0.5-fp32",
            "rife4.22-s0.5-fp16",
            "rife4.22-fp32",
            "rife4.22-fp16"
        ]
    );
    let ids: Vec<String> = interp::candidates("rife4.22", 1.0, true, false).into_iter().map(|c| c.id).collect();
    assert_eq!(ids, ["rife4.22-fp16", "rife4.22-fp32"]);
}

#[test]
fn pad_multiples_follow_the_pyramid() {
    assert_eq!(interp::pad_multiple("rife4.22", 1.0), 64);
    assert_eq!(interp::pad_multiple("rife4.22", 0.5), 64);
    assert_eq!(interp::pad_multiple("rife4.22", 2.0), 64);
    assert_eq!(interp::pad_multiple("rife4.25", 1.0), 64);
    assert_eq!(interp::pad_multiple("rife4.25", 0.5), 128);
    assert_eq!(interp::pad_multiple("rife4.25", 2.0), 64); // The deleted lite / heavy rows gone
}

#[test]
fn scales_snap_in_octaves() {
    assert_eq!(interp::snap_scale(1.4), 1.0);
    assert_eq!(interp::snap_scale(1.5), 2.0);
    assert_eq!(interp::snap_scale(0.7), 0.5);
    assert_eq!(interp::snap_scale(9.0), 2.0);
    assert_eq!(interp::snap_scale(f64::NAN), 1.0);
    assert_eq!(interp::snap_scale(-1.0), 1.0);
}

/// Frames larger than 1920×1080 (both ways) run at scale 0.5 in float32
/// whatever was asked; others get the requested scale and precision.
#[test]
fn uhd_requests_run_at_half_scale_in_float32() {
    let p = |w: u32, h: u32, scale: Option<f64>, half: bool, dynamic: bool| InterpParams {
        scale,
        half,
        dynamic_scale: dynamic,
        ..params(w, h, 3, None, None, &[0.5], &[])
    };
    let never = || -> f64 { panic!("no dynamic pick") };
    assert_eq!(interp::requested(&p(3840, 2160, Some(2.0), true, true), never), (0.5, false));
    assert_eq!(interp::requested(&p(1922, 1082, None, true, false), never), (0.5, false));
    assert_eq!(interp::requested(&p(1920, 1080, None, true, false), never), (1.0, true));
    assert_eq!(interp::requested(&p(2560, 1080, Some(0.7), true, false), never), (0.5, true), "only one side above: as asked");
    assert_eq!(interp::requested(&p(1280, 720, None, false, true), || 2.0), (2.0, false));
}

#[test]
fn rate_change_plans_are_exact() {
    // 2×: one step at ½, and the source frame itself.
    assert_eq!(interp::plan(0, 1, 2, 1), [Step { index: 1, num: 1, den: 2 }, Step { index: 2, num: 2, den: 2 }]);
    // 24 → 60 (5/2): over three source intervals every output lands exactly; the timesteps
    // are multiples of 1/5 with no drift however far into the clip.
    let all: Vec<Step> = (0..3).flat_map(|i| interp::plan(i, i + 1, 5, 2)).collect();
    assert_eq!(all.iter().map(|s| s.index).collect::<Vec<_>>(), (1..=7).collect::<Vec<i64>>());
    assert_eq!(interp::plan(1_000_000, 1_000_001, 5, 2).iter().map(Step::t).collect::<Vec<_>>(), [0.4, 0.8]);
    assert_eq!(interp::plan(1_000_001, 1_000_002, 5, 2).iter().map(Step::t).collect::<Vec<_>>(), [0.2, 0.6, 1.0]);
    // 3×: thirds, exactly (the fraction stays integer).
    let s = interp::plan(7, 8, 3, 1);
    assert_eq!(s.iter().map(|s| (s.num, s.den)).collect::<Vec<_>>(), [(1, 3), (2, 3), (3, 3)]);
    // A gap widened by removed duplicates (frames 3 → 6) gets three times the steps.
    assert_eq!(interp::plan(3, 6, 2, 1).len(), 6);
    assert_eq!(interp::plan(3, 6, 2, 1)[0].t(), 1.0 / 6.0);
    // Slowing down (½×): only every other interval holds an output frame.
    assert_eq!(interp::plan(0, 1, 1, 2), []);
    assert_eq!(interp::plan(1, 2, 1, 2), [Step { index: 1, num: 1, den: 1 }]);
    // Nonsense in, nothing out.
    assert!(interp::plan(2, 2, 2, 1).is_empty() && interp::plan(0, 1, 0, 1).is_empty() && interp::plan(0, 1, 1, -1).is_empty());
}

#[test]
fn ssim_is_one_for_equal_planes_and_drops_with_change() {
    let (w, h) = (32, 24);
    let a: Vec<f32> = (0..w * h).map(|i| ((i % w) as f32 * 0.3).sin() * 0.4 + 0.5).collect();
    assert!((interp::ssim(&a, &a, w, h) - 1.0).abs() < 1e-9);
    let b: Vec<f32> = a.iter().map(|v| 1.0 - v).collect();
    assert!(interp::ssim(&a, &b, w, h) < 0.0);
    let c: Vec<f32> = a.iter().map(|v| v * 0.95).collect();
    let s = interp::ssim(&a, &c, w, h);
    assert!(s > 0.9 && s < 1.0, "{s}");
    // Tiny or empty planes don't panic.
    assert_eq!(interp::ssim(&[0.5], &[0.5], 1, 1), 1.0);
    assert_eq!(interp::ssim(&[], &[], 0, 0), 1.0);
}

fn frame_file(dir: &Path, name: &str, w: usize, h: usize, c: usize, f: impl Fn(usize, usize, usize) -> f32) -> PathBuf {
    let data: Vec<f16> = (0..w * h * c).map(|i| f16::from_f32(f((i / c) % w, (i / c) / w, i % c))).collect();
    let p = dir.join(name);
    onnx::write_frame(&p, &data).unwrap();
    p
}

#[test]
fn bad_requests_and_misses_are_answered_without_a_model() {
    let dir = temp("interp-bad");
    let (e, _) = engine(Config::default(), vec![]);
    let a = frame_file(&dir, "a.bin", 4, 2, 3, |_, _, _| 0.5);
    let out = [dir.join("o.bin")];
    let bad = |p: InterpParams| match run(&e, &p) {
        Err(JobError::Failed(ErrorKind::BadRequest, m)) => m,
        other => panic!("{other:?}"),
    };
    assert!(bad(InterpParams { model: Some("nope".into()), ..params(4, 2, 3, Some(&a), Some(&a), &[0.5], &out) }).contains("unknown"));
    // The ten deleted RIFE versions answer like any unknown model: a message, no panic.
    for old in ["rife4.22-lite", "rife4.25-lite", "rife4.25-heavy", "rife4.21", "rife4.20", "rife4.18", "rife4.17", "rife4.16-lite", "rife4.15-lite", "rife4.6"]
    {
        let m = bad(InterpParams { model: Some(old.into()), ..params(4, 2, 3, Some(&a), Some(&a), &[0.5], &out) });
        assert!(m.contains("unknown interpolation model") && m.contains(old), "{old}: {m}");
    }
    assert!(bad(params(0, 2, 3, Some(&a), Some(&a), &[0.5], &out)).contains("size"));
    assert!(bad(params(4, 2, 2, Some(&a), Some(&a), &[0.5], &out)).contains("channels"));
    assert!(bad(params(4, 2, 3, Some(&a), Some(&a), &[0.5, 0.6], &out)).contains("outputs"));
    assert!(bad(params(4, 2, 3, Some(&a), Some(&a), &[1.5], &out)).contains("0..1"));
    assert!(bad(InterpParams { b_key: None, ..params(4, 2, 3, Some(&a), None, &[0.5], &out) }).contains("key"));
    assert!(bad(params(4, 2, 4, Some(&a), Some(&a), &[0.5], &out)).contains("bytes"), "a 3-channel file sent as 4");
    // Frames by keys the worker doesn't keep: `miss`, so the host sends them.
    let r = run(&e, &params(4, 2, 3, None, None, &[0.5], &out)).unwrap();
    assert!(r.miss && r.outputs.is_empty());
    // Frames sent: kept by key even when the model is missing.
    match run(&e, &params(4, 2, 3, Some(&a), Some(&a), &[0.5], &out)) {
        Err(JobError::Failed(ErrorKind::MissingModel, m)) => assert!(m.contains("rife4.22"), "{m}"),
        other => panic!("{other:?}"),
    }
    assert_eq!(e.vision.frames.len(), 2);
    assert!(e.vision.frames.get(42, 4, 2, 3).is_some());
    assert!(e.vision.frames.get(42, 4, 2, 4).is_none(), "another channel count is another frame");
    // One frame kept, the other no longer: still a miss.
    let r = run(&e, &InterpParams { b_key: Some(99), ..params(4, 2, 3, None, None, &[0.5], &out) }).unwrap();
    assert!(r.miss);
    e.unload(None);
    assert!(e.vision.frames.is_empty(), "unloading everything drops the frames too");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_registered_but_absent_export_is_a_missing_model_and_present_ones_are_preferred() {
    let dir = temp("interp-choose");
    let spec = |id: &str| ModelSpec {
        id: id.into(),
        file: format!("rife4.22/{id}.onnx"),
        sha256: "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855".into(),
        size: 3,
        licence: "MIT".into(),
        kind: effectcraft_ml_protocol::ModelKind::Onnx,
        source: None,
        base: Base::FrameWeights,
        torch_hub: None,
    };
    let config = Config { frame_weights_dir: Some(dir.clone()), ..Config::default() };
    let (e, _) = engine(config, vec![spec("rife4.22-fp16"), spec("rife4.22-fp32"), spec("rife4.22-s0.5-fp32")]);
    match interp::choose(&e, "rife4.22", 0.5, false, false) {
        Err(JobError::Failed(ErrorKind::MissingModel, m)) => assert!(m.contains("rife4.22-s0.5-fp32"), "{m}"),
        other => panic!("{other:?}"),
    }
    std::fs::create_dir_all(dir.join("rife4.22")).unwrap();
    std::fs::write(dir.join("rife4.22").join("rife4.22-fp32.onnx"), b"abc").unwrap();
    assert_eq!(interp::choose(&e, "rife4.22", 0.5, false, false).unwrap().id, "rife4.22-fp32");
    std::fs::write(dir.join("rife4.22").join("rife4.22-s0.5-fp32.onnx"), b"abc").unwrap();
    assert_eq!(interp::choose(&e, "rife4.22", 0.5, false, false).unwrap().id, "rife4.22-s0.5-fp32");
    assert_eq!(interp::choose(&e, "rife4.22", 1.0, true, true).unwrap().id, "rife4.22-fp32", "no ensemble export, no fp16 file");
    match interp::choose(&e, "rife4.6", 1.0, true, false) {
        // A deleted version: no export
        Err(JobError::Failed(ErrorKind::MissingModel, m)) => assert!(m.contains("no ONNX export"), "{m}"),
        other => panic!("{other:?}"),
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_builtin_registry_has_the_rife_4_22_and_4_25_exports() {
    let r = Registry::builtin();
    for method in ["rife4.22", "rife4.25"] {
        for suffix in ["fp16", "fp32", "s0.5-fp16", "s0.5-fp32", "s2-fp16"] {
            let id = format!("{method}-{suffix}");
            let s = r.get(&id).unwrap_or_else(|| panic!("{id}"));
            assert_eq!((s.base, s.kind), (Base::FrameWeights, effectcraft_ml_protocol::ModelKind::Onnx));
            assert_eq!(s.file, format!("{method}/{id}.onnx"));
            assert_eq!(s.licence, "MIT");
            // The same files `candidates` names for the matching request.
            let (scale, half) = (
                if suffix.starts_with("s0.5") {
                    0.5
                } else if suffix.starts_with("s2") {
                    2.0
                } else {
                    1.0
                },
                suffix.ends_with("fp16"),
            );
            assert_eq!(interp::variant_id(method, scale, half, false), id);
        }
        assert!(effectcraft_ml_protocol::INTERP_MODELS.contains(&method));
    }
    assert_eq!(effectcraft_ml_protocol::DEFAULT_INTERP_MODEL, "rife4.25");
}

/// The default model (RIFE 4.25) with no export installed runs RIFE 4.22 when that is
/// installed; once a 4.25 export is there it runs; other models never change.
#[test]
fn the_default_model_falls_back_to_the_previous_default_only_when_it_has_no_export() {
    let dir = temp("interp-default-fallback");
    let spec = |method: &str, id: &str| ModelSpec {
        id: id.into(),
        file: format!("{method}/{id}.onnx"),
        sha256: "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855".into(),
        size: 3,
        licence: "MIT".into(),
        kind: effectcraft_ml_protocol::ModelKind::Onnx,
        source: None,
        base: Base::FrameWeights,
        torch_hub: None,
    };
    let config = Config { frame_weights_dir: Some(dir.clone()), ..Config::default() };
    let (e, _) = engine(config, vec![spec("rife4.22", "rife4.22-fp16"), spec("rife4.25", "rife4.25-s0.5-fp32"), spec("other-model", "other-model-fp16")]);
    let put = |method: &str, id: &str| {
        std::fs::create_dir_all(dir.join(method)).unwrap();
        std::fs::write(dir.join(method).join(format!("{id}.onnx")), b"abc").unwrap();
    };
    let default = effectcraft_ml_protocol::DEFAULT_INTERP_MODEL;
    assert_eq!(interp::available_method(&e, default), default, "nothing installed: the error names the default");
    put("other-model", "other-model-fp16");
    assert_eq!(interp::available_method(&e, default), default, "another model's export doesn't count");
    put("rife4.22", "rife4.22-fp16");
    assert_eq!(interp::available_method(&e, default), "rife4.22");
    assert_eq!(interp::available_method(&e, "other-model"), "other-model", "an explicit other model is never swapped");
    assert_eq!(interp::available_method(&e, "rife4.22"), "rife4.22");
    put("rife4.25", "rife4.25-s0.5-fp32");
    assert_eq!(interp::available_method(&e, default), default, "any scale or precision of the default is an export");
    let _ = std::fs::remove_dir_all(&dir);
}

/// The frames kept stay within a byte budget (their tensors count), but
/// the last pair always stays; unloading a frame model (as the host's idle unload does) drops
/// them, unloading another model doesn't.
#[test]
fn frames_stay_within_a_byte_budget_and_go_with_the_frame_models() {
    let frames = interp::Frames::default();
    let frame = |k: u64| Arc::new(interp::Frame::new(k, 10, 10, 3, vec![f16::ZERO; 300]));
    for k in 1..=4 {
        frames.put_within(frame(k), 1500);
    }
    assert_eq!(frames.len(), 2, "600 bytes each: two fit");
    assert!(frames.get(4, 10, 10, 3).is_some() && frames.get(3, 10, 10, 3).is_some());
    for k in 5..=7 {
        frames.put_within(frame(k), 100);
    }
    assert_eq!(frames.len(), 2, "over the budget, the last pair still stays");
    let spec = |id: &str, kind| ModelSpec {
        id: id.into(),
        file: format!("{id}.bin"),
        sha256: "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855".into(),
        size: 3,
        licence: "MIT".into(),
        kind,
        source: None,
        base: Base::Models,
        torch_hub: None,
    };
    let (e, _) = engine(
        Config::default(),
        vec![spec("rife-x", effectcraft_ml_protocol::ModelKind::Onnx), spec("speech-x", effectcraft_ml_protocol::ModelKind::Safetensors)],
    );
    e.vision.frames.put(frame(1));
    e.unload(Some(&["speech-x".to_string()]));
    assert_eq!(e.vision.frames.len(), 1);
    e.unload(Some(&["rife-x".to_string()]));
    assert!(e.vision.frames.is_empty());
}

#[test]
fn frames_keep_the_newest_few() {
    let frames = interp::Frames::default();
    for k in 0..(interp::KEPT as u64 + 2) {
        frames.put(Arc::new(interp::Frame::new(k, 1, 1, 3, vec![f16::ZERO; 3])));
    }
    assert_eq!(frames.len(), interp::KEPT);
    assert!(frames.get(0, 1, 1, 3).is_none() && frames.get(1, 1, 1, 3).is_none());
    assert!(frames.get(interp::KEPT as u64 + 1, 1, 1, 3).is_some());
    // Sending a key again replaces the frame (it moves to the newest place).
    frames.put(Arc::new(interp::Frame::new(2, 1, 1, 3, vec![f16::ONE; 3])));
    assert_eq!(frames.len(), interp::KEPT);
    assert_eq!(frames.get(2, 1, 1, 3).map(|f| f.data[0]), Some(f16::ONE));
}

// ---------------------------------------------------------------- parity (ONNX Runtime)

/// A setting of `%APPDATA%\Hollistic\runtime.json` as a path (relative ones against `root`).
pub(crate) fn runtime_path(key: &str) -> Option<PathBuf> {
    let base = std::env::var_os("APPDATA").map(PathBuf::from)?;
    let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(base.join("Hollistic").join("runtime.json")).ok()?).ok()?;
    let root = PathBuf::from(v.get("root")?.as_str()?);
    let p = PathBuf::from(v.get(key)?.as_str()?);
    Some(if p.is_absolute() { p } else { root.join(p) })
}

/// One engine with ONNX Runtime for the whole test process (ONNX Runtime loads once).
pub(crate) fn ort_engine() -> Option<Arc<Engine>> {
    static E: OnceLock<Option<Arc<Engine>>> = OnceLock::new();
    E.get_or_init(|| {
        let ort_dir = std::env::var_os("EFFECTCRAFT_ORT_DIR").map(PathBuf::from).or_else(|| runtime_path("ortDir"))?;
        let config = Config {
            ort_dir: Some(ort_dir),
            models_dir: crate::testutil::models_dir(),
            frame_weights_dir: std::env::var_os("EFFECTCRAFT_FRAME_WEIGHTS_DIR").map(PathBuf::from).or_else(|| runtime_path("frameWeightsDir")),
            ..Config::default()
        };
        let device = crate::device::init(&config);
        if !device.has_ort() {
            eprintln!("skipping: {:?}", device.ort.error);
            return None;
        }
        eprintln!("ONNX Runtime {:?}, CUDA: {} ({:?})", device.ort.version, device.ort.cuda, device.ort.error);
        Some(Arc::new(Engine::new(config, device, Registry::builtin(), Sink::new(Box::new(Buf::default())))))
    })
    .clone()
}

fn fixture(name: &str) -> PathBuf {
    crate::testutil::testdata("interp").join(name)
}

/// A fixture PNG as straight float values (`w`, `h`, channels).
fn png(name: &str) -> (Vec<f32>, usize, usize, usize) {
    let img = image::open(fixture(name)).unwrap();
    let (w, h) = (img.width() as usize, img.height() as usize);
    let c = if img.color().has_alpha() { 4 } else { 3 };
    let v: Vec<f32> = if c == 4 { img.to_rgba32f().into_raw() } else { img.to_rgb32f().into_raw() };
    (v, w, h, c)
}

fn psnr(a: &[f32], b: &[f32]) -> f64 {
    let mse = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum::<f64>() / a.len().max(1) as f64;
    10.0 * (1.0 / mse.max(1e-20)).log10()
}

/// `interp` on every fixture pair matches the old bridge's float16 RIFE 4.22 above 45 dB.
#[test]
#[ignore = "needs ONNX Runtime (AI runtime) and the RIFE 4.22 export"]
fn interp_matches_the_old_bridge() {
    let Some(e) = ort_engine() else { return };
    let manifest: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(fixture("manifest.json")).unwrap()).unwrap();
    let dir = temp("interp-parity");
    let mut worst = f64::INFINITY;
    for (k, pair) in manifest["pairs"].as_array().unwrap().iter().enumerate() {
        let name = pair["name"].as_str().unwrap();
        let (a, w, h, c) = png(&format!("{name}_a.png"));
        let (b, ..) = png(&format!("{name}_b.png"));
        let fa = frame_file(&dir, &format!("{name}_a.bin"), w, h, c, |x, y, ch| a[(y * w + x) * c + ch]);
        let fb = frame_file(&dir, &format!("{name}_b.bin"), w, h, c, |x, y, ch| b[(y * w + x) * c + ch]);
        let outs = pair["outputs"].as_array().unwrap();
        let ts: Vec<f64> = outs.iter().map(|o| o["t"].as_f64().unwrap()).collect();
        let files: Vec<PathBuf> = (0..ts.len()).map(|i| dir.join(format!("{name}_o{i}.bin"))).collect();
        let mut p = params(w as u32, h as u32, c as u8, Some(&fa), Some(&fb), &ts, &files);
        (p.a_key, p.b_key) = (Some(100 + 2 * k as u64), Some(101 + 2 * k as u64));
        let r = run(&e, &p).unwrap_or_else(|err| panic!("{name}: {err}"));
        assert_eq!((r.model.as_str(), r.half, r.scale), ("rife4.22-fp16", true, 1.0));
        for (o, file) in outs.iter().zip(&files) {
            let (want, ..) = png(o["file"].as_str().unwrap());
            let got: Vec<f32> = onnx::read_frame(file, w, h, c).unwrap().iter().map(|v| v.to_f32().clamp(0.0, 1.0)).collect();
            let db = psnr(&got, &want);
            eprintln!("{name} t={:.3}: {db:.2} dB ({}, {:.1} ms)", o["t"].as_f64().unwrap(), r.provider, r.ms);
            worst = worst.min(db);
            assert!(db > 45.0, "{name} t={}: {db:.2} dB", o["t"]);
        }
        // Another timestep of the same pair runs from the frames the worker kept.
        let again = run(&e, &InterpParams { a: None, b: None, t: vec![0.5], out: vec![files[0].display().to_string()], ..p.clone() }).unwrap();
        assert!(again.reused == 2 && !again.miss);
    }
    eprintln!("worst {worst:.2} dB");
    let _ = std::fs::remove_dir_all(&dir);
}

/// RIFE 4.25, the default model, on the fixture pairs: it runs from the default (no model
/// named, float16), float16 and float32 agree, and its in-between frames are closer to the
/// RIFE 4.22 references than a plain cross-fade is (for the moving pairs; the alpha pair is a fade).
#[test]
#[ignore = "needs ONNX Runtime (AI runtime) and the RIFE 4.25 exports"]
fn interp_rife425_is_the_default_and_makes_sane_frames() {
    let Some(e) = ort_engine() else { return };
    let manifest: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(fixture("manifest.json")).unwrap()).unwrap();
    let dir = temp("interp-425");
    for (k, pair) in manifest["pairs"].as_array().unwrap().iter().enumerate() {
        let name = pair["name"].as_str().unwrap();
        let (a, w, h, c) = png(&format!("{name}_a.png"));
        let (b, ..) = png(&format!("{name}_b.png"));
        let fa = frame_file(&dir, &format!("{name}_a.bin"), w, h, c, |x, y, ch| a[(y * w + x) * c + ch]);
        let fb = frame_file(&dir, &format!("{name}_b.bin"), w, h, c, |x, y, ch| b[(y * w + x) * c + ch]);
        let outs = pair["outputs"].as_array().unwrap();
        let ts: Vec<f64> = outs.iter().map(|o| o["t"].as_f64().unwrap()).collect();
        let files16: Vec<PathBuf> = (0..ts.len()).map(|i| dir.join(format!("{name}_h{i}.bin"))).collect();
        let files32: Vec<PathBuf> = (0..ts.len()).map(|i| dir.join(format!("{name}_f{i}.bin"))).collect();
        let mut p = InterpParams { model: None, ..params(w as u32, h as u32, c as u8, Some(&fa), Some(&fb), &ts, &files16) };
        (p.a_key, p.b_key) = (Some(300 + 2 * k as u64), Some(301 + 2 * k as u64));
        let r16 = run(&e, &p).unwrap_or_else(|err| panic!("{name}: {err}"));
        assert_eq!((r16.model.as_str(), r16.half, r16.scale), ("rife4.25-fp16", true, 1.0), "the default model");
        let p32 = InterpParams { model: Some("rife4.25".into()), half: false, out: files32.iter().map(|f| f.display().to_string()).collect(), ..p.clone() };
        let r32 = run(&e, &p32).unwrap_or_else(|err| panic!("{name}: {err}"));
        assert_eq!((r32.model.as_str(), r32.half), ("rife4.25-fp32", false));
        for (i, o) in outs.iter().enumerate() {
            let read = |f: &PathBuf| -> Vec<f32> { onnx::read_frame(f, w, h, c).unwrap().iter().map(|v| v.to_f32().clamp(0.0, 1.0)).collect() };
            let (h16, h32) = (read(&files16[i]), read(&files32[i]));
            assert!(h32.iter().all(|v| v.is_finite()));
            let t = ts[i] as f32;
            let (want, ..) = png(o["file"].as_str().unwrap());
            let fade: Vec<f32> = a.iter().zip(&b).map(|(x, y)| x + (y - x) * t).collect();
            let (agree, vs_ref, vs_fade) = (psnr(&h16, &h32), psnr(&h32, &want), psnr(&fade, &want));
            eprintln!(
                "{name} t={t:.3}: 4.25 fp16 vs fp32 {agree:.1} dB; 4.25 vs the 4.22 reference {vs_ref:.1} dB (cross-fade {vs_fade:.1} dB); {} {:.1} ms",
                r32.provider, r32.ms
            );
            assert!(agree > 35.0, "{name} t={t}: fp16 and fp32 differ ({agree:.1} dB)");
            if name != "alpha" {
                assert!(vs_ref > vs_fade, "{name} t={t}: no better than a cross-fade");
            }
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Speed at 1080p (warm): `interp` with both frames sent each time, as the renderer does for a
/// new pair. Prints the timings; on the GPU the plan's target is ≤ 35 ms.
#[test]
#[ignore = "needs ONNX Runtime (AI runtime), the RIFE 4.22 export and, for meaningful numbers, the GPU"]
fn interp_timing_1080p() {
    let Some(e) = ort_engine() else { return };
    let dir = temp("interp-timing");
    let (w, h) = (1920usize, 1080usize);
    let tex = |dx: f32| move |x: usize, y: usize, ch: usize| 0.5 + 0.4 * (((x as f32 - dx) * 0.031 + ch as f32) * (1.0 + y as f32 * 0.0007)).sin();
    let fa = frame_file(&dir, "a.bin", w, h, 3, tex(0.0));
    let fb = frame_file(&dir, "b.bin", w, h, 3, tex(9.0));
    let out = [dir.join("o.bin")];
    let mut ms = vec![];
    for i in 0..12u64 {
        let mut p = params(w as u32, h as u32, 3, Some(&fa), Some(&fb), &[0.5], &out);
        (p.a_key, p.b_key) = (Some(1000 + 2 * i), Some(1001 + 2 * i));
        let t0 = std::time::Instant::now();
        let r = run(&e, &p).unwrap();
        ms.push((r.ms, t0.elapsed().as_secs_f64() * 1000.0, r.provider.clone()));
    }
    // A sequence: each pair shares its first frame with the previous pair's second.
    let mut seq = vec![];
    for i in 0..8u64 {
        let p = InterpParams {
            a: None,
            a_key: Some(5000 + i),
            b_key: Some(5001 + i),
            ..params(w as u32, h as u32, 3, None, Some(if i % 2 == 0 { &fa } else { &fb }), &[0.5], &out)
        };
        let p = if i == 0 { InterpParams { a: Some(fb.display().to_string()), ..p } } else { p };
        let t0 = std::time::Instant::now();
        let r = run(&e, &p).unwrap();
        assert!(!r.miss && r.reused == u8::from(i > 0), "{r:?}");
        seq.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let resident = {
        let p =
            InterpParams { a: None, b: None, a_key: Some(5007), b_key: Some(5008), t: vec![0.25], ..params(w as u32, h as u32, 3, None, None, &[0.25], &out) };
        let t0 = std::time::Instant::now();
        let r = run(&e, &p).unwrap();
        assert_eq!(r.reused, 2);
        t0.elapsed().as_secs_f64() * 1000.0
    };
    eprintln!("sequence (one new frame per pair): {seq:.1?}");
    eprintln!("1080p interp (worker ms, call ms, provider): {ms:?}; resident pair: {resident:.1} ms");
    let warm: Vec<f64> = ms.iter().skip(2).map(|m| m.1).collect();
    let mean = warm.iter().sum::<f64>() / warm.len() as f64;
    eprintln!("warm mean {mean:.1} ms");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Where a 1080p request's time goes (warm): reading a frame file, making its tensor, the
/// network, the output frame, writing it. Prints the medians. `EC_ONNX=<file>` times another
/// export of the model instead of the registry's float16 one.
#[test]
#[ignore = "needs ONNX Runtime (AI runtime), the RIFE 4.22 export and, for meaningful numbers, the GPU"]
fn interp_stage_timing_1080p() {
    let Some(e) = ort_engine() else { return };
    let dir = temp("interp-stages");
    // `EC_UHD=1`: a 4K pair through the scale-0.5 float32 export (what such frames run).
    let uhd = std::env::var_os("EC_UHD").is_some();
    let (w, h) = if uhd { (3840usize, 2160usize) } else { (1920usize, 1080usize) };
    let tex = |dx: f32| move |x: usize, y: usize, ch: usize| 0.5 + 0.4 * (((x as f32 - dx) * 0.031 + ch as f32) * (1.0 + y as f32 * 0.0007)).sin();
    let fa = frame_file(&dir, "a.bin", w, h, 3, tex(0.0));
    let fb = frame_file(&dir, "b.bin", w, h, 3, tex(9.0));
    let model = match std::env::var_os("EC_ONNX") {
        Some(p) => Arc::new(onnx::open("x", Path::new(&p), e.device.ort.cuda).unwrap()),
        None => onnx::load(&e, if uhd { "rife4.22-s0.5-fp32" } else { "rife4.22-fp16" }).unwrap(),
    };
    eprintln!("{:?} {:?}", model.layout, model.inputs);
    let (pw, ph) = (onnx::pad_to(w, 64), onnx::pad_to(h, 64));
    let ms = |t0: std::time::Instant| t0.elapsed().as_secs_f64() * 1000.0;
    let mut st: [Vec<f64>; 5] = Default::default();
    let ts_scalar = model.inputs.iter().find(|i| i.name == "timestep").is_some_and(|i| i.dims.iter().all(|d| *d == 1));
    for _ in 0..10 {
        let t0 = std::time::Instant::now();
        let a = onnx::read_frame(&fa, w, h, 3).unwrap();
        st[0].push(ms(t0));
        let b = onnx::read_frame(&fb, w, h, 3).unwrap();
        let t0 = std::time::Instant::now();
        let ta = onnx::to_tensor(&a, (w, h, 3), &[0, 1, 2], (pw, ph), onnx::Pad::Zero, model.elem, model.layout);
        st[1].push(ms(t0));
        let tb = onnx::to_tensor(&b, (w, h, 3), &[0, 1, 2], (pw, ph), onnx::Pad::Zero, model.elem, model.layout);
        let ts = if ts_scalar { onnx::Planes::filled(model.elem, 1, 0.5) } else { onnx::Planes::filled(model.elem, pw * ph, 0.5) };
        let ts_shape = if ts_scalar { vec![1, 1, 1, 1] } else { vec![1, 1, ph, pw] };
        let shape = model.layout.shape(3, pw, ph);
        let t0 = std::time::Instant::now();
        let (_, out) = model.run(&[("img0", &ta, shape.clone()), ("img1", &tb, shape), ("timestep", &ts, ts_shape)]).unwrap();
        st[2].push(ms(t0));
        let t0 = std::time::Instant::now();
        let frame = onnx::into_frame(out, model.layout, 3, (pw, ph), (w, h));
        st[3].push(ms(t0));
        let t0 = std::time::Instant::now();
        onnx::write_frame(&dir.join("o.bin"), &frame).unwrap();
        st[4].push(ms(t0));
    }
    let med = |v: &mut Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    let names = ["read frame", "to tensor", "run", "into frame", "write frame"];
    for (n, v) in names.iter().zip(st.iter_mut()) {
        eprintln!("{n}: {:.2} ms", med(v));
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// A 4K pair runs the scale-0.5 float32 export (and how long it takes).
#[test]
#[ignore = "needs ONNX Runtime (AI runtime), the RIFE 4.22 exports and, for meaningful numbers, the GPU"]
fn interp_uhd_runs_the_half_scale_float32_export() {
    let Some(e) = ort_engine() else { return };
    let dir = temp("interp-uhd");
    let (w, h) = (3840usize, 2160usize);
    let tex = |dx: f32| move |x: usize, y: usize, ch: usize| 0.5 + 0.4 * (((x as f32 - dx) * 0.017 + ch as f32) * (1.0 + y as f32 * 0.0003)).sin();
    let fa = frame_file(&dir, "a.bin", w, h, 3, tex(0.0));
    let fb = frame_file(&dir, "b.bin", w, h, 3, tex(18.0));
    let out = [dir.join("o.bin")];
    let mut ms = vec![];
    for i in 0..4u64 {
        let mut p = params(w as u32, h as u32, 3, Some(&fa), Some(&fb), &[0.5], &out);
        (p.a_key, p.b_key) = (Some(7000 + 2 * i), Some(7001 + 2 * i));
        let r = run(&e, &p).unwrap();
        assert_eq!((r.model.as_str(), r.scale, r.half), ("rife4.22-s0.5-fp32", 0.5, false));
        ms.push(r.ms);
    }
    let got = onnx::read_frame(&out[0], w, h, 3).unwrap();
    let mid = tex(9.0);
    let err: f64 = got.iter().enumerate().map(|(i, v)| (v.to_f32() - mid((i / 3) % w, (i / 3) / w, i % 3)).abs() as f64).sum::<f64>() / got.len() as f64;
    eprintln!("4K interp (worker ms): {ms:.1?}; mean error against the true middle {err:.4}");
    assert!(err < 0.02, "{err}");
    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------- upscale

fn up(e: &Engine, p: &effectcraft_ml_protocol::UpscaleParams) -> Result<effectcraft_ml_protocol::UpscaleReply, JobError> {
    let job = e.register(IDS.fetch_add(1, Ordering::SeqCst)).unwrap();
    super::upscale::upscale(e, &job, p)
}

fn up_params(w: u32, h: u32, c: u8, input: &Path, out: &Path) -> effectcraft_ml_protocol::UpscaleParams {
    effectcraft_ml_protocol::UpscaleParams {
        model: None,
        factor: 2,
        width: w,
        height: h,
        channels: c,
        input: input.display().to_string(),
        out: out.display().to_string(),
        format: effectcraft_ml_protocol::FrameFormat::U16,
        half: true,
        sequence: None,
    }
}

/// A u16 frame file as values 0..1.
fn read_u16(path: &Path) -> Vec<f32> {
    let b = std::fs::read(path).unwrap();
    b.as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes(*c) as f32 / 65535.0).collect()
}

#[test]
fn upscale_bad_requests_and_missing_models_are_answered_without_a_model() {
    use effectcraft_ml_protocol::UpscaleParams;
    let dir = temp("upscale-bad");
    let (e, _) = engine(Config::default(), vec![]);
    let a = frame_file(&dir, "a.bin", 4, 2, 3, |_, _, _| 0.5);
    let o = dir.join("o.bin");
    let fail = |p: UpscaleParams| match up(&e, &p) {
        Err(JobError::Failed(k, m)) => (k, m),
        other => panic!("{other:?}"),
    };
    let bad = |p: UpscaleParams| {
        let (k, m) = fail(p);
        assert_eq!(k, ErrorKind::BadRequest, "{m}");
        m
    };
    assert!(bad(UpscaleParams { model: Some("nope".into()), ..up_params(4, 2, 3, &a, &o) }).contains("unknown"));
    assert!(bad(UpscaleParams { factor: 3, ..up_params(4, 2, 3, &a, &o) }).contains("factor"));
    assert!(bad(up_params(0, 2, 3, &a, &o)).contains("size"));
    assert!(bad(up_params(8193, 2, 3, &a, &o)).contains("size"), "16K is the limit of the output");
    assert!(bad(up_params(4, 2, 2, &a, &o)).contains("channels"));
    assert!(bad(UpscaleParams { input: String::new(), ..up_params(4, 2, 3, &a, &o) }).contains("input"));
    // No export of these: missing models, by name.
    for m in ["span", "cugan", "rtmosr", "animesr"] {
        let (k, msg) = fail(UpscaleParams { model: Some(m.into()), ..up_params(4, 2, 3, &a, &o) });
        assert_eq!(k, ErrorKind::MissingModel, "{m}: {msg}");
        assert!(msg.contains(m) && msg.contains("no ONNX export"), "{msg}");
    }
    // The default (Compact) is not in this engine's registry either.
    let (k, msg) = fail(up_params(4, 2, 3, &a, &o));
    assert_eq!(k, ErrorKind::MissingModel, "{msg}");
    assert!(msg.contains("compact"), "{msg}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn upscale_prefers_the_installed_precision_and_refuses_temporal_models() {
    let dir = temp("upscale-choose");
    let spec = |id: &str| ModelSpec {
        id: id.into(),
        file: format!("up/{id}.onnx"),
        sha256: "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855".into(),
        size: 3,
        licence: "MIT".into(),
        kind: effectcraft_ml_protocol::ModelKind::Onnx,
        source: None,
        base: Base::FrameWeights,
        torch_hub: None,
    };
    let config = Config { frame_weights_dir: Some(dir.clone()), ..Config::default() };
    let (e, _) = engine(config, vec![spec("span-fp16"), spec("span-fp32"), spec("animesr-fp16")]);
    match super::upscale::choose(&e, "span", true) {
        Err(JobError::Failed(ErrorKind::MissingModel, m)) => assert!(m.contains("span-fp16"), "{m}"),
        other => panic!("{other:?}"),
    }
    std::fs::create_dir_all(dir.join("up")).unwrap();
    std::fs::write(dir.join("up").join("span-fp32.onnx"), b"abc").unwrap();
    assert_eq!(super::upscale::choose(&e, "span", true).unwrap(), "span-fp32");
    std::fs::write(dir.join("up").join("animesr-fp16.onnx"), b"abc").unwrap();
    let a = frame_file(&dir, "a.bin", 4, 2, 3, |_, _, _| 0.5);
    match up(&e, &effectcraft_ml_protocol::UpscaleParams { model: Some("animesr".into()), ..up_params(4, 2, 3, &a, &dir.join("o.bin")) }) {
        Err(JobError::Failed(ErrorKind::BadRequest, m)) => assert!(m.contains("temporal"), "{m}"),
        other => panic!("{other:?}"),
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_builtin_registry_has_the_compact_upscaler() {
    let s = Registry::builtin().get("compact-fp16").cloned().unwrap();
    assert_eq!((s.base, s.kind, s.size), (Base::FrameWeights, effectcraft_ml_protocol::ModelKind::Onnx, 1_211_575));
    assert!(s.file.starts_with("compact-onnx/") && s.file.ends_with(".onnx"));
}

/// A fixture PNG (8- or 16-bit RGB) as float values.
fn upscale_png(name: &str) -> (Vec<f32>, usize, usize) {
    let img = image::open(crate::testutil::testdata("upscale").join(name)).unwrap();
    let (w, h) = (img.width() as usize, img.height() as usize);
    (img.to_rgb32f().into_raw(), w, h)
}

/// `upscale` (Compact, float16) matches onnxruntime-python running the same ONNX on the same
/// input (`testdata/upscale`, see its README) above 45 dB, for 2× and 4× (two passes), an odd
/// size, u16 and float16 outputs, and a 4-channel frame (colour as without alpha, alpha resized).
#[test]
#[ignore = "needs ONNX Runtime (AI runtime) and the Compact export"]
fn upscale_matches_onnxruntime_python() {
    use effectcraft_ml_protocol::{FrameFormat, UpscaleParams};
    let Some(e) = ort_engine() else { return };
    let dir = temp("upscale-parity");
    let manifest: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(crate::testutil::testdata("upscale").join("manifest.json")).unwrap()).unwrap();
    let mut worst = f64::INFINITY;
    for case in manifest["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let (inp, w, h) = upscale_png(&format!("in_{name}.png"));
        let fin = frame_file(&dir, &format!("{name}.bin"), w, h, 3, |x, y, c| inp[(y * w + x) * 3 + c]);
        for factor in [2u8, 4] {
            let refname = format!("ref{factor}_{name}.png");
            if !crate::testutil::testdata("upscale").join(&refname).exists() {
                continue;
            }
            let (want, rw, rh) = upscale_png(&refname);
            assert_eq!((rw, rh), (w * factor as usize, h * factor as usize));
            for format in [FrameFormat::U16, FrameFormat::F16] {
                let out = dir.join(format!("{name}-{factor}-{format:?}.bin"));
                let p = UpscaleParams { factor, format, ..up_params(w as u32, h as u32, 3, &fin, &out) };
                let r = up(&e, &p).unwrap_or_else(|err| panic!("{name} {factor}×: {err}"));
                assert_eq!((r.width as usize, r.height as usize, r.channels, r.passes, r.model.as_str()), (rw, rh, 3, factor / 2, "compact-fp16"));
                let got: Vec<f32> = match format {
                    FrameFormat::U16 => read_u16(&out),
                    FrameFormat::F16 => onnx::read_frame(&out, rw, rh, 3).unwrap().iter().map(|v| v.to_f32()).collect(),
                };
                let db = psnr(&got, &want);
                eprintln!(
                    "{name} {factor}× {format:?}: {db:.2} dB ({}, {:.1} ms: read {:.1}, run {:.1}, write {:.1})",
                    r.provider, r.ms, r.read_ms, r.run_ms, r.write_ms
                );
                worst = worst.min(db);
                assert!(db > 45.0, "{name} {factor}× {format:?}: {db:.2} dB");
            }
        }
        // With alpha: the colour is what the opaque frame gives, the alpha a bilinear resize.
        let fa =
            frame_file(&dir, &format!("{name}-a.bin"), w, h, 4, |x, y, c| if c == 3 { if x < w / 2 { 1.0 } else { 0.0 } } else { inp[(y * w + x) * 3 + c] });
        let (o3, o4) = (dir.join(format!("{name}-o3.bin")), dir.join(format!("{name}-o4.bin")));
        up(&e, &up_params(w as u32, h as u32, 3, &fin, &o3)).unwrap();
        let r = up(&e, &up_params(w as u32, h as u32, 4, &fa, &o4)).unwrap();
        assert_eq!(r.channels, 4);
        let (c3, c4) = (read_u16(&o3), read_u16(&o4));
        let rgb: Vec<f32> = c4.as_chunks::<4>().0.iter().flat_map(|p| [p[0], p[1], p[2]]).collect();
        assert_eq!(rgb, c3);
        let (ow, oh) = (w * 2, h * 2);
        assert_eq!(c4[3], 1.0);
        assert_eq!(c4[((oh - 1) * ow + ow - 1) * 4 + 3], 0.0);
    }
    eprintln!("worst {worst:.2} dB");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Speed of 1080p → 4K (2×, Compact float16, warm): the worker's time split into reading the
/// input, the network (with its tensor conversions) and writing the output, for u16 and
/// float16 outputs; and 4× (1080p → 8K, the second pass at 4K). `EC_UPSCALE_4K=1` also runs a
/// 4K frame 2× (→ 8K). Prints the medians.
#[test]
#[ignore = "needs ONNX Runtime (AI runtime), the Compact export and, for meaningful numbers, the GPU"]
fn upscale_timing_1080p() {
    use effectcraft_ml_protocol::{FrameFormat, UpscaleParams};
    let Some(e) = ort_engine() else { return };
    let dir = temp("upscale-timing");
    let tex = |x: usize, y: usize, ch: usize| 0.5 + 0.4 * (((x as f32) * 0.031 + ch as f32) * (1.0 + y as f32 * 0.0007)).sin();
    let median = |mut v: Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    let mut sizes = vec![(1920usize, 1080usize, 2u8, 10usize), (1920, 1080, 4, 4)];
    if std::env::var_os("EC_UPSCALE_4K").is_some() {
        sizes.push((3840, 2160, 2, 4));
    }
    for (w, h, factor, n) in sizes {
        let fin = frame_file(&dir, &format!("in-{w}.bin"), w, h, 3, tex);
        for format in [FrameFormat::U16, FrameFormat::F16] {
            let out = dir.join(format!("out-{w}-{factor}.bin"));
            let p = UpscaleParams { factor, format, ..up_params(w as u32, h as u32, 3, &fin, &out) };
            let first = std::time::Instant::now();
            up(&e, &p).unwrap();
            let first = first.elapsed().as_secs_f64() * 1000.0;
            let (mut total, mut read, mut run, mut write, mut call) = (vec![], vec![], vec![], vec![], vec![]);
            let mut provider = String::new();
            for _ in 0..n {
                let t0 = std::time::Instant::now();
                let r = up(&e, &p).unwrap();
                call.push(t0.elapsed().as_secs_f64() * 1000.0);
                total.push(r.ms);
                read.push(r.read_ms);
                run.push(r.run_ms);
                write.push(r.write_ms);
                provider = r.provider;
            }
            eprintln!(
                "{w}×{h} {factor}× {format:?} ({provider}): first {first:.0} ms; median worker {:.1} ms = read {:.1} + network {:.1} + write {:.1}; call {:.1}",
                median(total),
                median(read),
                median(run),
                median(write),
                median(call)
            );
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// `upscale` at retry level 2 (512 px tiles with 32 px of context) matches the whole
/// frame on 1080p frames, 2× and 4× (both passes tiled), and leaves no seam. the
/// differences are cuDNN's, not the margin's: the Compact export runs in float16, and the exhaustive
/// search picks other convolution algorithms for a 512 px tile than for a whole 1080p or 4K frame,
/// which round differently by a float16 step (1/2048 at 0.5..1). With one fixed algorithm for every
/// size (`ConvAlgorithmSearch::Default`) the tiles match the whole frame exactly at 2× and 4×, and a
/// margin of 64 for the second pass changes no sample (5060 Ti, other builds running). At 4× the
/// second pass carries the first pass's steps through a sharpening network: 2.25/1024 at most
/// (sine), 1.75/1024 (scene), spread as evenly over the seams as over the interior; at 2× 0.5/1024
/// (sine) and 1.00006/1024 (scene: two float16 steps and the u16 rounding, just over the old 1/1024).
/// So the bounds are 2/1024 at 2× and 4/1024 at 4×, both under 1/255 (an 8-bit step), and a seam is
/// checked as such: along the tile edges (8 px either side) the mean difference exceeds the
/// interior's by at most 0.01/1024, and the difference steps across an edge at most 1.5× as much
/// as 11 px off it (+ 0.01/1024). measured (other builds
/// building), each check alone catches a 12 px margin (under the network's reach) on all four
/// cases: edge excess 0.029..0.095/1024, steps 2.1..19.8× off them; at 32 px the excess is at most
/// 0.0008/1024 and the steps 1.06×, at 16 px 0.0027/1024 and 1.50×. (The writer's first checks, a
/// 2× ratio and the signed jump growth of the restore test, let the 12 px seam through on
/// the scene at 4×: a jump grows as often as it shrinks on a textured frame.)
#[test]
#[ignore = "needs ONNX Runtime (AI runtime) and the Compact export"]
fn upscale_tiles_match_the_whole_frame_at_1080p() {
    use effectcraft_ml_protocol::UpscaleParams;
    let Some(e) = ort_engine() else { return };
    let dir = temp("upscale-tiles");
    let (w, h) = (1920usize, 1080usize);
    let tex = |x: usize, y: usize, ch: usize| 0.5 + 0.4 * (((x as f32) * 0.031 + ch as f32) * (1.0 + y as f32 * 0.0007)).sin();
    // A real-looking frame: the parity scene mirrored across 1080p at its own scale
    // (edges, flat areas, texture) with a little noise.
    let (sc, sw, sh) = upscale_png("in_scene.png");
    let mirror = |v: usize, n: usize| if (v / n).is_multiple_of(2) { v % n } else { n - 1 - v % n };
    let scene = |x: usize, y: usize, ch: usize| {
        let n = ((x.wrapping_mul(73_856_093) ^ y.wrapping_mul(19_349_663) ^ ch.wrapping_mul(83_492_791)) % 1000) as f32 / 1000.0 - 0.5;
        (sc[(mirror(y, sh) * sw + mirror(x, sw)) * 3 + ch] + 0.02 * n).clamp(0.0, 1.0)
    };
    let frames = [("sine", frame_file(&dir, "sine.bin", w, h, 3, tex)), ("scene", frame_file(&dir, "scene.bin", w, h, 3, scene))];
    for (name, fin) in &frames {
        for factor in [2u8, 4] {
            let at = |level: u8| {
                let out = dir.join(format!("out-{name}-{factor}-{level}.bin"));
                let p = UpscaleParams { factor, half: false, ..up_params(w as u32, h as u32, 3, fin, &out) };
                let job = e.register(IDS.fetch_add(1, Ordering::SeqCst)).unwrap();
                job.set_level(level);
                let r = super::upscale::upscale(&e, &job, &p).unwrap();
                (r, read_u16(&out))
            };
            let (whole, a) = at(0);
            let (tiled, b) = at(2);
            assert_eq!(whole.tiles, 1);
            assert!(tiled.tiles > 1, "{tiled:?}");
            assert_eq!(a.len(), b.len());
            // The seams of the tiles level 2 really runs (not a literal 512:
            // a change to `TILES` would move them off the measured bands and the checks could
            // not fail).
            let t = super::upscale::method(effectcraft_ml_protocol::DEFAULT_UPSCALE_MODEL).and_then(|m| super::upscale::tile_of(2, m)).unwrap();
            let s = tile_seams((w, h), factor, t);
            let worst = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
            let (seam, inside) = (s.band_mean(&a, &b, true), s.band_mean(&a, &b, false));
            let (across, off) = (s.error_step(&a, &b, 0), s.error_step(&a, &b, 11));
            eprintln!(
                "{name} {factor}×: {} tiles, worst difference {worst:.6} ({:.2} of 1/1024); mean along the seams {:.4}/1024, inside {:.4}/1024; the difference steps {:.4}/1024 across the seams, {:.4}/1024 11 px off them",
                tiled.tiles,
                worst * 1024.0,
                seam * 1024.0,
                inside * 1024.0,
                across * 1024.0,
                off * 1024.0,
            );
            let bound = if factor == 2 { 2.0 / 1024.0 } else { 4.0 / 1024.0 };
            assert!(worst <= bound, "{name} {factor}×: tiles differ from the whole frame by {worst} (bound {bound})");
            assert!(seam <= inside + 0.01 / 1024.0, "{name} {factor}×: the tile edges differ more than the interior ({seam} vs {inside})");
            assert!(across <= 1.5 * off + 0.01 / 1024.0, "{name} {factor}×: a seam (the difference steps {across} across the tile edges, {off} off them)");
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// The tile edges of a `w × h` frame upscaled `factor`× in tiles of `tile` px (both
/// passes' core edges at 4×), in output pixels, and the output's size.
struct Seams {
    xs: Vec<usize>,
    ys: Vec<usize>,
    size: (usize, usize),
}

fn tile_seams((w, h): (usize, usize), factor: u8, tile: usize) -> Seams {
    use super::upscale::{TILE_MARGIN, tile_rects};
    let f = usize::from(factor);
    let mut edges: Vec<(usize, usize)> = tile_rects((w, h), tile, TILE_MARGIN).iter().map(|t| (t.core.x * f, t.core.y * f)).collect();
    if factor == 4 {
        edges.extend(tile_rects((w * 2, h * 2), tile, TILE_MARGIN).iter().map(|t| (t.core.x * 2, t.core.y * 2)));
    }
    let mut xs: Vec<usize> = edges.iter().map(|e| e.0).filter(|x| *x > 0).collect();
    let mut ys: Vec<usize> = edges.iter().map(|e| e.1).filter(|y| *y > 0).collect();
    xs.sort_unstable();
    xs.dedup();
    ys.sort_unstable();
    ys.dedup();
    Seams { xs, ys, size: (w * f, h * f) }
}

impl Seams {
    /// Whether output column / row `v` is within 8 px of an edge in `edges`.
    fn near(v: usize, edges: &[usize]) -> bool {
        edges.iter().any(|e| v + 8 >= *e && v < e + 8)
    }

    /// The mean per-sample difference of `a` and `b` (3 channels) within 8 px of an edge
    /// (`seam`), or away from every edge.
    fn band_mean(&self, a: &[f32], b: &[f32], seam: bool) -> f64 {
        let (ow, oh) = self.size;
        let (mut sum, mut n) = (0f64, 0usize);
        for y in 0..oh {
            let ny = Self::near(y, &self.ys);
            for x in 0..ow {
                if (ny || Self::near(x, &self.xs)) != seam {
                    continue;
                }
                for c in 0..3 {
                    let i = (y * ow + x) * 3 + c;
                    sum += f64::from((a[i] - b[i]).abs());
                    n += 1;
                }
            }
        }
        sum / n.max(1) as f64
    }

    /// The mean step of the difference `b − a` from one pixel to the next
    /// across the edges (moved `off` px). A seam is where the error jumps, whichever way: unlike the
    /// restore test's signed jump growth (which cancels on textured frames, where a jump grows
    /// as often as it shrinks), it needs no flat content to show one.
    fn error_step(&self, a: &[f32], b: &[f32], off: usize) -> f64 {
        let (ow, oh) = self.size;
        let e = |x: usize, y: usize, c: usize| {
            let i = (y * ow + x) * 3 + c;
            b[i] - a[i]
        };
        let (mut sum, mut n) = (0f64, 0usize);
        for x in self.xs.iter().map(|x| x + off).filter(|x| *x < ow) {
            for y in 0..oh {
                for c in 0..3 {
                    sum += f64::from((e(x, y, c) - e(x - 1, y, c)).abs());
                    n += 1;
                }
            }
        }
        for y in self.ys.iter().map(|y| y + off).filter(|y| *y < oh) {
            for x in 0..ow {
                for c in 0..3 {
                    sum += f64::from((e(x, y, c) - e(x, y - 1, c)).abs());
                    n += 1;
                }
            }
        }
        sum / n.max(1) as f64
    }
}

/// A 4K → 8K `upscale` through the engine's retry levels: when the whole frame
/// runs out of video memory on this card, it finishes at a tiled level and that level is kept
/// for the next 4K frame (which then needs no retry). Prints what happened when the card had room.
#[test]
#[ignore = "needs ONNX Runtime (AI runtime), the Compact export and the GPU (CUDA build); Hollistic closed"]
fn a_4k_upscale_that_runs_out_of_memory_finishes_tiled() {
    use effectcraft_ml_protocol::{Command, UpscaleParams};
    let Some(e) = ort_engine() else { return };
    let dir = temp("upscale-oom");
    let tex = |x: usize, y: usize, ch: usize| 0.5 + 0.4 * (((x as f32) * 0.013 + ch as f32) * (1.0 + y as f32 * 0.0003)).sin();
    let fin = frame_file(&dir, "in.bin", 3840, 2160, 3, tex);
    let out = dir.join("out.bin");
    let p = UpscaleParams { half: false, ..up_params(3840, 2160, 3, &fin, &out) };
    let cmd = Command::Upscale(p.clone());
    let levels = e.levels_for(&cmd, None).expect("upscale has retry levels");
    let run = || {
        let job = e.register(IDS.fetch_add(1, Ordering::SeqCst)).unwrap();
        let r = e.run_levels(&job, &levels, &mut None, || super::upscale::upscale(&e, &job, &p));
        (r, job.level())
    };
    let before = e.oom_retries();
    let (r, level) = run();
    let r = r.unwrap_or_else(|err| panic!("4K → 8K failed even tiled: {err}"));
    if e.oom_retries() == before {
        eprintln!("this card had room for 4K → 8K whole ({} tiles, level {level}): nothing to retry", r.tiles);
    } else {
        assert!(level >= 1 && r.tiles > 1, "{r:?} at level {level}");
        eprintln!("ran out of memory whole; finished at level {level} in {} tiles ({:.0} ms)", r.tiles, r.ms);
        let (again, next_level) = run();
        assert!(again.is_ok());
        assert_eq!(next_level, level, "the next frame starts at the recorded level");
        assert_eq!(e.oom_retries(), before + 1, "and needs no retry");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------- restoration

fn rs(e: &Engine, p: &effectcraft_ml_protocol::RestoreParams) -> Result<effectcraft_ml_protocol::RestoreReply, JobError> {
    let job = e.register(IDS.fetch_add(1, Ordering::SeqCst)).unwrap();
    super::restore::restore(e, &job, p)
}

fn rs_params(models: &[&str], w: u32, h: u32, c: u8, input: &Path, out: &Path) -> effectcraft_ml_protocol::RestoreParams {
    effectcraft_ml_protocol::RestoreParams {
        models: models.iter().map(|m| m.to_string()).collect(),
        width: w,
        height: h,
        channels: c,
        input: input.display().to_string(),
        out: out.display().to_string(),
        format: effectcraft_ml_protocol::FrameFormat::U16,
        half: true,
        strength: vec![],
    }
}

#[test]
fn restore_bad_requests_and_missing_models_are_answered_without_a_model() {
    let dir = temp("restore-bad");
    let (e, _) = engine(Config::default(), vec![]);
    let a = frame_file(&dir, "a.bin", 4, 2, 3, |_, _, _| 0.5);
    let o = dir.join("o.bin");
    let fail = |p| match rs(&e, &p) {
        Err(JobError::Failed(k, m)) => (k, m),
        other => panic!("{other:?}"),
    };
    let bad = |p| {
        let (k, m) = fail(p);
        assert_eq!(k, ErrorKind::BadRequest, "{m}");
        m
    };
    assert!(bad(rs_params(&[], 4, 2, 3, &a, &o)).contains("at least one"));
    assert!(bad(rs_params(&["nope"], 4, 2, 3, &a, &o)).contains("unknown"));
    assert!(bad(rs_params(&["dehalo"], 0, 2, 3, &a, &o)).contains("size"));
    assert!(bad(rs_params(&["dehalo"], 16_385, 2, 3, &a, &o)).contains("size"));
    assert!(bad(rs_params(&["dehalo"], 4, 2, 5, &a, &o)).contains("channels"));
    assert!(bad(rs_params(&["dehalo"], 4, 2, 3, Path::new(""), &o)).contains("input"));
    // Nothing installed: every method is a missing model whose message starts with its name
    // (the host marks that method) and names the weights to get.
    for m in effectcraft_ml_protocol::RESTORE_MODELS {
        let (k, msg) = fail(rs_params(&[m], 4, 2, 3, &a, &o));
        assert_eq!(k, ErrorKind::MissingModel, "{m}: {msg}");
        assert!(msg.starts_with(&format!("{m}: ")) && msg.contains("no ONNX export"), "{msg}");
    }
    // A chain fails at once on its first missing model (nothing runs).
    let (k, msg) = fail(rs_params(&["dehalo", "scunet"], 4, 2, 3, &a, &o));
    assert_eq!(k, ErrorKind::MissingModel);
    assert!(msg.starts_with("dehalo: "), "{msg}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn restore_prefers_the_installed_precision_and_float32_only_methods_ask_for_float32() {
    let dir = temp("restore-choose");
    let spec = |id: &str| ModelSpec {
        id: id.into(),
        file: format!("restore/{id}.onnx"),
        sha256: "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855".into(),
        size: 3,
        licence: "MIT".into(),
        kind: effectcraft_ml_protocol::ModelKind::Onnx,
        source: None,
        base: Base::FrameWeights,
        torch_hub: None,
    };
    let config = Config { frame_weights_dir: Some(dir.clone()), ..Config::default() };
    let (e, _) = engine(config, vec![spec("dehalo-fp16"), spec("dehalo-fp32"), spec("scunet-fp16"), spec("scunet-fp32")]);
    let m = |n: &str| super::restore::method(n).unwrap();
    match super::restore::choose(&e, m("dehalo"), true) {
        Err(JobError::Failed(ErrorKind::MissingModel, msg)) => assert!(msg.starts_with("dehalo: ") && msg.contains("dehalo-fp16"), "{msg}"),
        other => panic!("{other:?}"),
    }
    std::fs::create_dir_all(dir.join("restore")).unwrap();
    std::fs::write(dir.join("restore").join("dehalo-fp32.onnx"), b"abc").unwrap();
    assert_eq!(super::restore::choose(&e, m("dehalo"), true).unwrap(), "dehalo-fp32");
    std::fs::write(dir.join("restore").join("dehalo-fp16.onnx"), b"abc").unwrap();
    assert_eq!(super::restore::choose(&e, m("dehalo"), true).unwrap(), "dehalo-fp16");
    // SCUNet runs in float32 only: its float32 export first even when float16 is asked for.
    std::fs::write(dir.join("restore").join("scunet-fp16.onnx"), b"abc").unwrap();
    std::fs::write(dir.join("restore").join("scunet-fp32.onnx"), b"abc").unwrap();
    assert_eq!(super::restore::choose(&e, m("scunet"), true).unwrap(), "scunet-fp32");
    let _ = std::fs::remove_dir_all(&dir);
}

/// `restore` matches onnxruntime-python running the same ONNX files on the same inputs
/// (`testdata/restore`: synthetic stand-ins for `dpir` (float32, a strength plane, pad 8) and
/// `dehalo` (float16), see the README) above 45 dB: one model, the other, and the chain of both,
/// on an even and an odd size, u16 and float16 outputs; a 4-channel frame keeps its alpha.
#[test]
#[ignore = "needs ONNX Runtime (AI runtime)"]
fn restore_matches_onnxruntime_python() {
    use effectcraft_ml_protocol::FrameFormat;
    let Some(base) = ort_engine() else { return };
    let data = crate::testutil::testdata("restore");
    let mut registry = Registry::default();
    for id in ["dpir-fp32", "dehalo-fp16"] {
        let bytes = std::fs::read(data.join(format!("{id}.onnx"))).unwrap();
        let sha = {
            use sha2::Digest;
            sha2::Sha256::digest(&bytes).iter().map(|b| format!("{b:02x}")).collect::<String>()
        };
        registry
            .add(ModelSpec {
                id: id.into(),
                file: format!("{id}.onnx"),
                sha256: sha,
                size: bytes.len() as u64,
                licence: "MIT OR Apache-2.0".into(),
                kind: effectcraft_ml_protocol::ModelKind::Onnx,
                source: None,
                base: Base::FrameWeights,
                torch_hub: None,
            })
            .unwrap();
    }
    let config = Config { frame_weights_dir: Some(data.clone()), models_dir: None, ..base.config.clone() };
    let e = Engine::new(config, base.device.share(), registry, Sink::new(Box::new(Buf::default())));
    let manifest: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(data.join("manifest.json")).unwrap()).unwrap();
    let dir = temp("restore-parity");
    let mut worst = f64::INFINITY;
    for case in manifest["cases"].as_array().unwrap() {
        let (inp, w, h) = upscale_png(case["input"].as_str().unwrap());
        let chain: Vec<&str> = case["chain"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
        let strength: Vec<f64> = case["strength"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
        let reference = case["ref"].as_str().unwrap();
        let want = image::open(data.join(reference)).unwrap().to_rgb32f().into_raw();
        let fin = frame_file(&dir, &format!("{reference}-in.bin"), w, h, 3, |x, y, c| inp[(y * w + x) * 3 + c]);
        for format in [FrameFormat::U16, FrameFormat::F16] {
            let out = dir.join(format!("{reference}-{format:?}.bin"));
            let p = effectcraft_ml_protocol::RestoreParams { strength: strength.clone(), format, ..rs_params(&chain, w as u32, h as u32, 3, &fin, &out) };
            let r = rs(&e, &p).unwrap_or_else(|err| panic!("{chain:?}: {err}"));
            assert_eq!(r.models.len(), chain.len());
            let got: Vec<f32> = match format {
                FrameFormat::U16 => read_u16(&out),
                FrameFormat::F16 => onnx::read_frame(&out, w, h, 3).unwrap().iter().map(|v| v.to_f32()).collect(),
            };
            let db = psnr(&got, &want);
            eprintln!(
                "{chain:?} {w}×{h} {format:?}: {db:.2} dB ({:?}, {}, {:.1} ms: read {:.1}, run {:.1}, write {:.1})",
                r.models, r.provider, r.ms, r.read_ms, r.run_ms, r.write_ms
            );
            worst = worst.min(db);
            assert!(db > 45.0, "{chain:?} {w}×{h} {format:?}: {db:.2} dB");
        }
        // With alpha: the colour as without, the alpha copied.
        let fa = frame_file(&dir, "rgba.bin", w, h, 4, |x, y, c| if c == 3 { if x < w / 2 { 1.0 } else { 0.25 } } else { inp[(y * w + x) * 3 + c] });
        let (o3, o4) = (dir.join("o3.bin"), dir.join("o4.bin"));
        let p3 = effectcraft_ml_protocol::RestoreParams { strength: strength.clone(), ..rs_params(&chain, w as u32, h as u32, 3, &fin, &o3) };
        rs(&e, &p3).unwrap();
        let p4 = effectcraft_ml_protocol::RestoreParams { strength: strength.clone(), ..rs_params(&chain, w as u32, h as u32, 4, &fa, &o4) };
        assert_eq!(rs(&e, &p4).unwrap().channels, 4);
        let (c3, c4) = (read_u16(&o3), read_u16(&o4));
        let rgb: Vec<f32> = c4.as_chunks::<4>().0.iter().flat_map(|p| [p[0], p[1], p[2]]).collect();
        assert_eq!(rgb, c3);
        assert_eq!(c4[3], 1.0);
        assert!((c4[(w - 1) * 4 + 3] - 0.25).abs() < 1e-4);
    }
    eprintln!("worst {worst:.2} dB");
    let _ = std::fs::remove_dir_all(&dir);
}

/// A preloaded upscaler and interpolation model are the sessions their commands
/// open (upscale's tuned NHWC session, RIFE's shrinking arena), and their commands reuse them.
#[test]
#[ignore = "needs ONNX Runtime (AI runtime), the Compact and RIFE 4.25 exports"]
fn preloaded_models_have_their_commands_session_options() {
    let Some(e) = ort_engine() else { return };
    let job = e.register(IDS.fetch_add(1, Ordering::SeqCst)).unwrap();
    let up = super::upscale::choose(&e, "compact", true).unwrap();
    let rife = interp::choose(&e, "rife4.25", 1.0, true, false).unwrap().id;
    e.unload(Some(&[up.clone(), rife.clone()]));
    let p = effectcraft_ml_protocol::PreloadParams { models: vec![up.clone(), rife.clone()] };
    let r = crate::preload::preload(&e, &job, &p).unwrap();
    assert_eq!(r.loaded, [up.clone(), rife.clone()], "{r:?}");
    // Loaded already: these return the preloaded sessions (their own options are not used).
    let m = onnx::load(&e, &up).unwrap();
    assert_eq!(m.tuning, super::upscale::tuning(&e, &up));
    assert!(m.tuning.prefer_nhwc, "the tuned session");
    let m = onnx::load(&e, &rife).unwrap();
    assert_eq!(m.tuning, onnx::FRAME_ARENA);
}

// ---------------------------------------------------------------- the Best / Fast picks

/// `restore` at retry level 3 (256 px tiles with 32 px of context) matches the whole
/// frame within 1/1024 per channel (`testdata/restore`'s stand-ins: small convolutions, so a tile's
/// margin covers their reach), for one model and the chain; the reply counts the tiles.
#[test]
#[ignore = "needs ONNX Runtime (AI runtime)"]
fn restore_tiles_match_the_whole_frame() {
    let Some(base) = ort_engine() else { return };
    let data = crate::testutil::testdata("restore");
    let mut registry = Registry::default();
    for id in ["dpir-fp32", "dehalo-fp16"] {
        let bytes = std::fs::read(data.join(format!("{id}.onnx"))).unwrap();
        let sha = {
            use sha2::Digest;
            sha2::Sha256::digest(&bytes).iter().map(|b| format!("{b:02x}")).collect::<String>()
        };
        let kind = effectcraft_ml_protocol::ModelKind::Onnx;
        let spec = ModelSpec {
            id: id.into(),
            file: format!("{id}.onnx"),
            sha256: sha,
            size: bytes.len() as u64,
            licence: "MIT".into(),
            kind,
            source: None,
            base: Base::FrameWeights,
            torch_hub: None,
        };
        registry.add(spec).unwrap();
    }
    let config = Config { frame_weights_dir: Some(data.clone()), models_dir: None, ..base.config.clone() };
    let e = Engine::new(config, base.device.share(), registry, Sink::new(Box::new(Buf::default())));
    let dir = temp("restore-tiles");
    let (w, h) = (601usize, 333usize);
    let tex = |x: usize, y: usize, ch: usize| 0.5 + 0.4 * (((x as f32) * 0.043 + ch as f32) * (1.0 + y as f32 * 0.002)).sin();
    let fin = frame_file(&dir, "in.bin", w, h, 3, tex);
    for chain in [&["dehalo"][..], &["dpir", "dehalo"][..]] {
        let at = |level: u8| {
            let out = dir.join(format!("out-{}-{level}.bin", chain.len()));
            let job = e.register(IDS.fetch_add(1, Ordering::SeqCst)).unwrap();
            job.set_level(level);
            let r = super::restore::restore(&e, &job, &rs_params(chain, w as u32, h as u32, 3, &fin, &out)).unwrap();
            (r, read_u16(&out))
        };
        let (whole, a) = at(0);
        let (tiled, b) = at(3);
        assert_eq!(whole.tiles, 1);
        assert!(tiled.tiles > 1, "{tiled:?}");
        let worst = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        eprintln!("{chain:?}: {} tiles, worst difference {worst:.6}", tiled.tiles);
        assert!(worst <= 1.0 / 1024.0, "{chain:?}: tiles differ from the whole frame by {worst}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// A 256² texture with edges and fine detail (0..1).
fn pick_fixture(x: usize, y: usize, ch: usize) -> f32 {
    let wave = 0.5 + 0.35 * (((x as f32) * 0.21 + ch as f32) * (1.0 + y as f32 * 0.004)).sin();
    if (x / 32 + y / 32).is_multiple_of(2) { wave } else { 1.0 - wave * 0.8 }
}

/// live: restoration model `model` (installed in the models folder) runs on a 256²
/// fixture: float16 output of the input's size, finite, in 0..1 and not the input.
fn live_restore(model: &str) {
    let Some(e) = ort_engine() else { return };
    let dir = temp(&format!("live-restore-{model}"));
    let (w, h) = (256usize, 256usize);
    let fin = frame_file(&dir, "in.bin", w, h, 3, pick_fixture);
    let out = dir.join("out.bin");
    let p =
        effectcraft_ml_protocol::RestoreParams { format: effectcraft_ml_protocol::FrameFormat::F16, ..rs_params(&[model], w as u32, h as u32, 3, &fin, &out) };
    let r = rs(&e, &p).unwrap_or_else(|err| panic!("{model}: {err}"));
    assert_eq!((r.width, r.height, r.channels), (256, 256, 3));
    let got: Vec<f32> = onnx::read_frame(&out, w, h, 3).unwrap().iter().map(|v| v.to_f32()).collect();
    assert!(got.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)), "{model}: non-finite or out of range");
    let mean = got.iter().enumerate().map(|(i, v)| (v - pick_fixture((i / 3) % w, (i / 3) / w, i % 3)).abs()).sum::<f32>() / got.len() as f32;
    eprintln!("{model}: {:?} on {}, {:.0} ms (run {:.0}); mean change {mean:.4}", r.models, r.provider, r.ms, r.run_ms);
    assert!(mean > 1e-3, "{model}: the output is the input");
    let _ = std::fs::remove_dir_all(&dir);
}

/// live: upscaler `model` makes a 256² fixture `factor` × larger: float16 output of
/// that size, finite, in 0..1 and not the nearest-neighbour enlargement of the input.
fn live_upscale(model: &str, factor: u8) -> Vec<f32> {
    let Some(e) = ort_engine() else { return vec![] };
    let dir = temp(&format!("live-upscale-{model}-{factor}"));
    let (w, h) = (256usize, 256usize);
    let fin = frame_file(&dir, "in.bin", w, h, 3, pick_fixture);
    let out = dir.join("out.bin");
    let p = effectcraft_ml_protocol::UpscaleParams {
        model: Some(model.into()),
        factor,
        format: effectcraft_ml_protocol::FrameFormat::F16,
        ..up_params(w as u32, h as u32, 3, &fin, &out)
    };
    let r = up(&e, &p).unwrap_or_else(|err| panic!("{model}: {err}"));
    let f = usize::from(factor);
    let (ow, oh) = (w * f, h * f);
    assert_eq!((r.width as usize, r.height as usize, r.channels), (ow, oh, 3));
    let got: Vec<f32> = onnx::read_frame(&out, ow, oh, 3).unwrap().iter().map(|v| v.to_f32()).collect();
    assert!(got.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)), "{model}: non-finite or out of range");
    let near = |i: usize| pick_fixture((i / 3) % ow / f, (i / 3) / ow / f, i % 3);
    let mean = got.iter().enumerate().map(|(i, v)| (v - near(i)).abs()).sum::<f32>() / got.len() as f32;
    eprintln!("{model} {factor}×: {} ({} pass(es)) on {}, {:.0} ms (run {:.0}); mean change {mean:.4}", r.model, r.passes, r.provider, r.ms, r.run_ms);
    assert!(mean > 1e-3, "{model}: the output is the enlarged input");
    let _ = std::fs::remove_dir_all(&dir);
    got
}

macro_rules! live_pick {
    ($name:ident, restore, $model:literal) => {
        #[test]
        #[ignore = "live: ONNX Runtime (AI runtime) and the 2420 export installed in the models folder"]
        fn $name() {
            live_restore($model);
        }
    };
    ($name:ident, upscale, $model:literal, $factor:literal) => {
        #[test]
        #[ignore = "live: ONNX Runtime (AI runtime) and the 2420 export installed in the models folder"]
        fn $name() {
            live_upscale($model, $factor);
        }
    };
}

live_pick!(live_2420_scunet, restore, "scunet");
live_pick!(live_2420_deh264_real, restore, "deh264_real");
live_pick!(live_2420_deh264_span, restore, "deh264_span");
live_pick!(live_2420_dehalo, restore, "dehalo");
live_pick!(live_2420_restormer_defocus, restore, "restormer_defocus");
live_pick!(live_2420_public_realplksr, upscale, "public_realplksr", 2);
live_pick!(live_2420_bhi_realplksr, upscale, "bhi_realplksr", 4);
live_pick!(live_2420_animesharp4, upscale, "animesharp4", 2);
live_pick!(live_2420_anisd_realplksr, upscale, "anisd_realplksr", 2);
live_pick!(live_2420_vhs2hd, upscale, "vhs2hd", 2);
live_pick!(live_2420_liveaction_span, upscale, "liveaction_span", 2);
live_pick!(live_2420_anisd_span, upscale, "anisd_span", 2);

/// A native 4× model asked for 2× runs once and its result is averaged down to 2×
/// (before: the top-left quarter of the 4× result was cropped out). Checked against the same
/// model's 4× result averaged over 2 × 2 blocks.
#[test]
#[ignore = "live: ONNX Runtime (AI runtime) and the 4xBHI RealPLKSR export installed"]
fn a_native_4x_model_asked_for_2x_is_averaged_not_cropped() {
    let two = live_upscale("bhi_realplksr", 2);
    let four = live_upscale("bhi_realplksr", 4);
    if two.is_empty() || four.is_empty() {
        return;
    }
    let four: Vec<f16> = four.iter().map(|v| f16::from_f32(*v)).collect();
    let half = super::upscale::shrink_frame(&four, (1024, 1024), 2);
    let worst = two.iter().zip(&half).map(|(a, b)| (a - b.to_f32()).abs()).fold(0f32, f32::max);
    eprintln!("2× vs 4× averaged: worst difference {worst:.5}");
    assert!(worst < 4.0 / 1024.0, "2× is not the 4× result averaged down: {worst}");
}

/// live: whether the real restoration picks leave visible seams in tiles.
/// Each runs on a textured, noisy frame twice: in larger pieces (the whole frame; SCUNet and
/// Restormer start in 512 px tiles) and in 256 px tiles. A seam is a step along a tile edge: for
/// every core edge of the 256 px tiling, the mean jump across it (one pixel to the next) in the
/// tiled result, less the jump there in the other one; and the same 11 px further on, off the
/// edges. Prints both per model (and the largest per-sample difference); fails when the jump
/// across the edges grows by more than 1/255 beyond the jump off them.
#[test]
#[ignore = "live: ONNX Runtime (AI runtime) and the 2420 exports installed in the models folder"]
fn live_restore_tiles_leave_no_seams() {
    let Some(e) = ort_engine() else { return };
    let dir = temp("live-restore-seams");
    let (w, h) = (700usize, 420usize);
    let noisy = |x: usize, y: usize, ch: usize| {
        let n = ((x.wrapping_mul(73_856_093) ^ y.wrapping_mul(19_349_663) ^ ch.wrapping_mul(83_492_791)) % 1000) as f32 / 1000.0 - 0.5;
        (pick_fixture(x + 13, y + 7, ch) + 0.06 * n).clamp(0.0, 1.0)
    };
    let fin = frame_file(&dir, "in.bin", w, h, 3, noisy);
    let models = std::env::var("EFFECTCRAFT_PICKS").unwrap_or_else(|_| "deh264_span,deh264_real,dehalo,scunet,restormer_defocus".into());
    for model in models.split(',') {
        let m = super::restore::method(model).unwrap();
        let (wide, narrow) = if super::restore::tile_of(0, m).is_some() { (0u8, 1u8) } else { (0, 3) };
        let at = |level: u8| {
            let out = dir.join(format!("out-{model}-{level}.bin"));
            let job = e.register(IDS.fetch_add(1, Ordering::SeqCst)).unwrap();
            job.set_level(level);
            let r = super::restore::restore(&e, &job, &rs_params(&[model], w as u32, h as u32, 3, &fin, &out)).unwrap_or_else(|err| panic!("{model}: {err}"));
            (r.tiles, read_u16(&out))
        };
        let ((ta, a), (tb, b)) = (at(wide), at(narrow));
        assert_eq!(super::restore::tile_of(narrow, m), Some(256), "{model}");
        let rects = super::restore::aligned(super::upscale::tile_rects((w, h), 256, super::upscale::TILE_MARGIN), m.multiple);
        let mut xs: Vec<usize> = rects.iter().map(|t| t.core.x).filter(|x| *x > 0).collect();
        let mut ys: Vec<usize> = rects.iter().map(|t| t.core.y).filter(|y| *y > 0).collect();
        xs.sort_unstable();
        xs.dedup();
        ys.sort_unstable();
        ys.dedup();
        let px = |f: &[f32], x: usize, y: usize, c: usize| f[(y * w + x) * 3 + c];
        // The mean growth of the jump across columns `xs` and rows `ys` (offset by `off`).
        let growth = |off: usize| {
            let (mut sum, mut n) = (0f64, 0usize);
            for &x in xs.iter().map(|x| x + off).filter(|x| *x < w).collect::<Vec<_>>().iter() {
                for y in 0..h {
                    for c in 0..3 {
                        sum += f64::from((px(&b, x, y, c) - px(&b, x - 1, y, c)).abs() - (px(&a, x, y, c) - px(&a, x - 1, y, c)).abs());
                        n += 1;
                    }
                }
            }
            for &y in ys.iter().map(|y| y + off).filter(|y| *y < h).collect::<Vec<_>>().iter() {
                for x in 0..w {
                    for c in 0..3 {
                        sum += f64::from((px(&b, x, y, c) - px(&b, x, y - 1, c)).abs() - (px(&a, x, y, c) - px(&a, x, y - 1, c)).abs());
                        n += 1;
                    }
                }
            }
            sum / n.max(1) as f64
        };
        let (seam, off) = (growth(0), growth(11));
        let worst = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        eprintln!("{model}: {ta} vs {tb} tiles; jump across the 256 px edges grows {seam:.6}, 11 px off them {off:.6}; worst sample difference {worst:.5}");
        assert!(tb > ta, "{model}: {ta} vs {tb} tiles");
        assert!(seam <= off + 1.0 / 255.0, "{model}: a visible seam (the jump across the tile edges grows by {seam:.6}, off them {off:.6})");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// regression: the upscalers' tuned NHWC session fails its first run on
/// AnimeSharpV4 and both SPAN 2× exports (a `Clip` / `DepthToSpace` buffer reused at the input's
/// size, 5060 Ti, ONNX Runtime 1.28), which cost each worker a failed frame and a reload, and it
/// is slower on the RealPLKSR picks; the restoration SPAN / Compact nets never had it (1.4-1.8×
/// slower). Each export now opens with its measured layout, and a failed NHWC session still
/// falls back to NCHW for good.
#[test]
fn each_pick_opens_with_its_measured_convolution_layout() {
    let (e, _) = engine(Config::default(), vec![]);
    for id in ["compact-fp16", "span-fp32", "cugan-fp16"] {
        assert!(super::upscale::tuning(&e, id).prefer_nhwc, "{id}: NHWC as before");
    }
    for id in
        ["animesharp4-fp16", "liveaction_span-fp32", "anisd_span-fp32", "public_realplksr-fp32", "bhi_realplksr-fp16", "anisd_realplksr-fp16", "vhs2hd-fp16"]
    {
        assert!(!super::upscale::tuning(&e, id).prefer_nhwc, "{id}: NCHW");
    }
    for id in ["deh264_span-fp16", "dehalo-fp16"] {
        assert!(super::restore::tuning(&e, id).prefer_nhwc, "{id}: NHWC");
    }
    for id in ["scunet-fp32", "restormer_defocus-fp16", "deh264_real-fp16", "dpir-fp32"] {
        assert!(!super::restore::tuning(&e, id).prefer_nhwc, "{id}: NCHW as before");
    }
    super::upscale::untune(&e, "dehalo-fp16");
    super::upscale::untune(&e, "compact-fp16");
    assert!(!super::restore::tuning(&e, "dehalo-fp16").prefer_nhwc, "a failed tuned session runs untuned");
    assert!(!super::upscale::tuning(&e, "compact-fp16").prefer_nhwc);
}

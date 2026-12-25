//! `MlHost::cutout_propagate` against the proc tests' fake worker
//! (`EC_PROC_FAKE_CUTOUT`): a restart from the seed delivers every frame once, in order; each
//! call has its own worker bank; a stop is heard while the request waits in line; a damaged mask
//! fails the pass.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use effectcraft_raster::Image;
use effectcraft_render::cutout_model::{Decode, Point};
use effectcraft_render::cutout_prop::{PassClass, PassError, PassReq, PassSource};
use effectcraft_render::cutout_store::Embedding;

use crate::worker::MlHost;

fn fake(name: &'static str, how: &str) -> (MlHost, PathBuf, PathBuf) {
    let d = crate::worker::tests::scratch(name);
    let rec = d.join("lines.jsonl");
    let env = vec![("EC_PROC_FAKE_RECORD", rec.display().to_string()), ("EC_PROC_FAKE_CUTOUT", how.to_string())];
    (crate::worker::tests::fake_host_env("mlframes", name, &d, env), rec, d)
}

fn pass(frames: std::ops::RangeInclusive<i64>) -> PassReq {
    PassReq {
        model: "sam2.1-tiny",
        key: 0x1510,
        object: 1,
        stamp: 7,
        size: (8, 4),
        seed: 0,
        prompt: Decode { points: vec![Point { x: 1.0, y: 1.0, positive: true }], ..Default::default() },
        frames: frames.collect(),
        backward: false,
        class: PassClass::User,
    }
}

fn pixels(_: i64) -> Option<Arc<Image>> {
    Some(Arc::new(Image::new(8, 4)))
}

fn no_embedding(_: i64) -> Option<Arc<Embedding>> {
    None
}

fn never() -> bool {
    false
}

/// The worker lost the pass after its first chunk (`miss`): the pass starts again from its seed
/// and every frame reaches the caller once, in order; a second call uses a bank of its own.
#[test]
fn a_restarted_pass_delivers_every_frame_once_in_order() {
    let (host, rec, d) = fake("cutout-prop-miss", "miss1");
    let src = PassSource { pixels: &pixels, embedding: &no_embedding, cancel: &never };
    let mut got = vec![];
    host.cutout_propagate(&pass(1..=20), &src, &mut |f| {
        assert_eq!(f.mask.matte, vec![f.index as u8; 8]);
        got.push(f.index);
        true
    })
    .unwrap();
    assert_eq!(got, (1..=20).collect::<Vec<_>>());
    let sent = crate::worker::tests::recorded(&rec, "cutoutPropagate");
    let seeded: Vec<bool> = sent.iter().map(|l| l["seed"].is_object()).collect();
    assert_eq!(seeded, [true, false, true, false, false], "chunk 2 missed: from the seed again");
    let banks: std::collections::HashSet<u64> = sent.iter().map(|l| l["pass"].as_u64().unwrap()).collect();
    assert_eq!(banks.len(), 1, "one bank through the restart");
    host.cutout_propagate(&pass(1..=3), &src, &mut |_| true).unwrap();
    let again = crate::worker::tests::recorded(&rec, "cutoutPropagate");
    let last = again.last().unwrap()["pass"].as_u64().unwrap();
    assert!(!banks.contains(&last), "the same pass in another call never shares its bank");
    let _ = std::fs::remove_dir_all(&d);
}

/// A stop while the request waits in the worker's line ends the pass within a tick or two, not
/// when a frame arrives.
#[test]
fn a_stop_is_heard_while_the_pass_waits_in_line() {
    let (host, _rec, d) = fake("cutout-prop-queue", "queue");
    let t0 = Instant::now();
    let stop = move || t0.elapsed() > Duration::from_millis(300);
    let src = PassSource { pixels: &pixels, embedding: &no_embedding, cancel: &stop };
    let r = host.cutout_propagate(&pass(1..=4), &src, &mut |_| panic!("no frame was made"));
    assert_eq!(r, Err(PassError::Cancelled));
    assert!(t0.elapsed() < Duration::from_secs(10), "{:?}", t0.elapsed());
    let _ = std::fs::remove_dir_all(&d);
}

/// A damaged mask file fails the pass (a cancel would stop an export as stopped by the user).
#[test]
fn a_damaged_mask_fails_the_pass() {
    let (host, _rec, d) = fake("cutout-prop-damaged", "damaged");
    let src = PassSource { pixels: &pixels, embedding: &no_embedding, cancel: &never };
    let r = host.cutout_propagate(&pass(1..=2), &src, &mut |_| true);
    assert!(matches!(&r, Err(PassError::Failed(e)) if e.contains("mask")), "{r:?}");
    let _ = std::fs::remove_dir_all(&d);
}

/// The quick look whether a model's passes run on its memory graphs: both files in
/// a frame weights folder (the configured one or `<models>/frame-weights`), per model.
#[test]
fn cutout_memory_graphs_are_found_in_the_frame_weights_folders() {
    let d = std::env::temp_dir().join(format!("ec-2940-memory-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    let rt = crate::runtime::Runtime { frame_weights_dir: Some(d.join("fw")), models_dir: Some(d.join("models")), ..Default::default() };
    assert!(!crate::runtime::cutout_memory_installed(&rt, "sam2.1-tiny"));
    let put = |dir: &std::path::Path, file: &str| {
        let p = dir.join(file);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, b"x").unwrap();
    };
    put(&d.join("fw"), "sam2/tiny-memory_encoder.onnx");
    assert!(!crate::runtime::cutout_memory_installed(&rt, "sam2.1-tiny"), "the attention is missing");
    put(&d.join("models").join("frame-weights"), "sam2/tiny-memory_attention-fp16.onnx");
    assert!(crate::runtime::cutout_memory_installed(&rt, "sam2.1-tiny"));
    assert!(!crate::runtime::cutout_memory_installed(&rt, "sam2.1-base-plus"), "per model");
    assert!(!crate::runtime::cutout_memory_installed(&rt, "no-such-model"));
    let _ = std::fs::remove_dir_all(&d);
}

/// Roto Brush 4.0's look: encoder and decoder of that size, per model (no
/// file: `Processor::installed` says no, and Roto Brush 4.0 runs on the classic engine).
#[test]
fn cutout_encoder_and_decoder_are_found_per_model() {
    let d = std::env::temp_dir().join(format!("ec-1560-installed-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    let rt = crate::runtime::Runtime { frame_weights_dir: Some(d.join("fw")), ..Default::default() };
    assert!(!crate::runtime::cutout_installed(&rt, "sam2.1-tiny"));
    std::fs::create_dir_all(d.join("fw").join("sam2")).unwrap();
    std::fs::write(d.join("fw").join("sam2").join("tiny-encoder-fp16.onnx"), b"x").unwrap();
    assert!(!crate::runtime::cutout_installed(&rt, "sam2.1-tiny"), "the decoder is missing");
    std::fs::write(d.join("fw").join("sam2").join("tiny-decoder.onnx"), b"x").unwrap();
    assert!(crate::runtime::cutout_installed(&rt, "sam2.1-tiny"));
    assert!(!crate::runtime::cutout_installed(&rt, "sam2.1-base-plus"), "per model");
    let _ = std::fs::remove_dir_all(&d);
}

/// The matting model counts as installed only when `runtime.json`'s registry names
/// it and its file is there (it has no built-in row); the effect's model is the protocol's.
#[test]
fn the_matting_model_is_installed_through_the_registry() {
    assert_eq!(effectcraft_effects::autocutout::edges::MATTE_MODEL, effectcraft_ml_protocol::DEFAULT_MATTE_MODEL);
    let d = std::env::temp_dir().join(format!("ec-1550-matte-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(d.join("fw").join("matting")).unwrap();
    let reg = d.join("registry.json");
    let mut rt = crate::runtime::Runtime { frame_weights_dir: Some(d.join("fw")), ..Default::default() };
    assert!(!crate::runtime::matte_installed(&rt, "vitmatte-small"), "no registry");
    std::fs::write(d.join("fw").join("matting").join("vitmatte-small.onnx"), b"x").unwrap();
    assert!(!crate::runtime::matte_installed(&rt, "vitmatte-small"), "a file alone isn't run by the worker");
    std::fs::write(&reg, r#"[{"id": "vitmatte-small", "file": "matting/vitmatte-small.onnx", "base": "frameWeights", "kind": "onnx"}]"#).unwrap();
    rt.registry = Some(reg);
    assert!(crate::runtime::matte_installed(&rt, "vitmatte-small"));
    assert!(!crate::runtime::matte_installed(&rt, "birefnet"));
    let _ = std::fs::remove_dir_all(&d);
}

/// A refine pass's release unloads the matting network from a running worker and
/// starts none to unload from.
#[test]
fn matte_release_starts_no_worker() {
    let (host, rec, d) = fake("cutout-release", "");
    host.matte_release("vitmatte-small");
    assert_eq!(host.status().pid, None, "no worker was started");
    assert!(crate::worker::tests::recorded(&rec, "unload").is_empty());
    host.hello(Duration::from_secs(60)).unwrap();
    host.matte_release("vitmatte-small");
    let sent = crate::worker::tests::recorded(&rec, "unload");
    assert_eq!(sent.len(), 1, "{sent:?}");
    assert_eq!(sent[0]["models"], serde_json::json!(["vitmatte-small"]));
    assert!(sent[0].get("force").is_none(), "pinned networks stay");
    host.stop();
    let _ = std::fs::remove_dir_all(&d);
}

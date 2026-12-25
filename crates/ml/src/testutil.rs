//! Test helpers: an engine writing into memory.

#![allow(clippy::unwrap_used)]

use std::io::Write;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use effectcraft_ml_protocol::Event;
use sha2::Digest;

use crate::config::Config;
use crate::device::Device;
use crate::engine::{Engine, Sink};
use crate::models::{Base, ModelSpec, Registry};

/// A writer whose bytes the test can read.
#[derive(Clone, Default)]
pub struct Buf(pub Arc<Mutex<Vec<u8>>>);

impl Write for Buf {
    fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(b);
        Ok(b.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Buf {
    pub fn events(&self) -> Vec<Event> {
        let bytes = self.0.lock().unwrap().clone();
        String::from_utf8(bytes).unwrap().lines().map(Event::parse).collect()
    }
}

/// A fresh temp folder for one test.
pub fn temp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("ec-ml-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

pub fn spec(id: &str, content: &[u8]) -> ModelSpec {
    ModelSpec {
        id: id.into(),
        file: format!("t/{id}.bin"),
        sha256: crate::download::hex(&sha2::Sha256::digest(content)),
        size: content.len() as u64,
        licence: "MIT".into(),
        kind: effectcraft_ml_protocol::ModelKind::Onnx,
        source: Some(format!("{id}.bin")),
        base: Base::Models,
        torch_hub: None,
    }
}

pub fn engine(config: Config, specs: Vec<ModelSpec>) -> (Arc<Engine>, Buf) {
    let mut r = Registry::default();
    for s in specs {
        r.add(s).unwrap();
    }
    let buf = Buf::default();
    let e = Arc::new(Engine::new(config, Device::cpu(), r, Sink::new(Box::new(buf.clone()))));
    // As the worker does: checkpoints reach the engine.
    e.attach();
    (e, buf)
}

// The speech parity fixtures (`crates/ml/testdata`).

/// A file in `crates/ml/testdata`.
pub fn testdata(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("testdata").join(name)
}

/// `testdata/parity.json` (see `testdata/README.md`).
pub fn parity() -> &'static serde_json::Value {
    static P: std::sync::OnceLock<serde_json::Value> = std::sync::OnceLock::new();
    P.get_or_init(|| serde_json::from_str(&std::fs::read_to_string(testdata("parity.json")).unwrap()).unwrap())
}

/// A JSON array of numbers as `f32`s.
pub fn floats(v: &serde_json::Value) -> Vec<f32> {
    v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect()
}

/// The local models folder for tests that need real weights: `EFFECTCRAFT_MODELS_DIR`, else
/// `modelsDir` of `%APPDATA%\Hollistic\runtime.json` (`$XDG_CONFIG_HOME`/`~/.config` elsewhere),
/// else `AI_MODELS_DIR`. `None`: such tests skip.
pub fn models_dir() -> Option<PathBuf> {
    let var = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from);
    if let Some(d) = var("EFFECTCRAFT_MODELS_DIR") {
        return Some(d);
    }
    let config = var("APPDATA").or_else(|| var("XDG_CONFIG_HOME")).or_else(|| var("HOME").map(|h| h.join(".config")));
    let runtime = config.and_then(|c| std::fs::read_to_string(c.join("Hollistic").join("runtime.json")).ok());
    let v: serde_json::Value = runtime.and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default();
    if let Some(m) = v.get("modelsDir").and_then(|m| m.as_str()) {
        let m = PathBuf::from(m);
        let root = v.get("root").and_then(|r| r.as_str()).map(PathBuf::from);
        return Some(if m.is_absolute() { m } else { root.unwrap_or_default().join(m) });
    }
    var("AI_MODELS_DIR")
}

/// The local file of registry model `id`, when present (see [`models_dir`]).
pub fn model_file(id: &str) -> Option<PathBuf> {
    let dirs = crate::models::Dirs { models: models_dir(), frame_weights: None, torch_hub: crate::models::torch_hub_dir(&|k| std::env::var_os(k)) };
    let r = Registry::builtin();
    let found = r.get(id).and_then(|s| dirs.locate(s));
    if found.is_none() {
        eprintln!("skipping: model {id} not found under {:?} (set EFFECTCRAFT_MODELS_DIR)", dirs.models);
    }
    found
}

/// A live test that ran jobs checks that none took a checkpoint with a model lock
/// held (such a checkpoint nests nothing: a bug in the job; `Engine::lock_violations`).
pub fn assert_no_lock_violations(e: &Engine) {
    assert_eq!(e.lock_violations(), 0, "a job reached a checkpoint holding a model lock");
}

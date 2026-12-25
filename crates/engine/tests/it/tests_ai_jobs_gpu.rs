//! AI Engine ▸ System ▸ AI jobs GPU (`hardware.aiJobsGpu`, `…Name`, `…Bus`): set
//! through `prefs.set`, kept in the settings file, handed to the worker host, and reported by
//! `ai.gpus`.

use effectcraft_engine::Session;
use effectcraft_engine::hardware::ai_jobs_gpu_of;
use effectcraft_engine::prefs::Prefs;
use serde_json::json;

#[test]
fn ai_jobs_gpu_defaults_to_automatic_and_round_trips() {
    let mut s = Session::default();
    assert_eq!(s.execute("prefs.get", json!({"key": "hardware.aiJobsGpu"})).unwrap(), json!("auto"));
    s.execute(
        "prefs.set",
        json!({"values": {"hardware.aiJobsGpu": "card", "hardware.aiJobsGpuName": "NVIDIA GeForce RTX 2080 Ti", "hardware.aiJobsGpuBus": "00000000:05:00.0"}}),
    )
    .unwrap();
    let h = &s.prefs.hardware;
    assert_eq!((h.ai_jobs_gpu.as_str(), h.ai_jobs_gpu_name.as_str(), h.ai_jobs_gpu_bus.as_str()), ("card", "NVIDIA GeForce RTX 2080 Ti", "00000000:05:00.0"));
    let back = Prefs::from_json(&s.prefs.to_json());
    assert_eq!(back.hardware, s.prefs.hardware, "the settings file keeps it");
    // What the worker host is handed.
    let g = ai_jobs_gpu_of(&s.prefs.hardware);
    assert_eq!((g.mode.as_str(), g.name.as_str(), g.bus.as_str()), ("card", "NVIDIA GeForce RTX 2080 Ti", "00000000:05:00.0"));
    // An older settings file without the keys reads as Automatic.
    assert_eq!(Prefs::from_json(r#"{"hardware": {"preset": "medium"}}"#).hardware.ai_jobs_gpu, "auto");
}

#[test]
fn ai_jobs_gpu_takes_only_its_choices() {
    let mut s = Session::default();
    assert!(s.execute("prefs.set", json!({"key": "hardware.aiJobsGpu", "value": "fastest"})).is_err());
    assert_eq!(s.prefs.hardware.ai_jobs_gpu, "auto");
    s.execute("prefs.set", json!({"key": "hardware.aiJobsGpu", "value": "primary"})).unwrap();
    assert_eq!(s.prefs.hardware.ai_jobs_gpu, "primary");
}

/// Without a worker host (this test binary has none) `ai.gpus` still answers, with the setting.
#[test]
fn ai_gpus_answers_without_a_worker() {
    let mut s = Session::default();
    s.execute("prefs.set", json!({"key": "hardware.aiJobsGpu", "value": "primary"})).unwrap();
    let v = s.execute("ai.gpus", json!({})).unwrap();
    assert_eq!(v["available"], json!(false));
    assert_eq!(v["setting"]["mode"], json!("primary"));
    assert_eq!(v["cards"], json!([]));
    assert_eq!(v["second"], json!(null));
    // Review: `available: false` says why (the host and its card list come with the first AI job).
    assert!(v["state"].as_str().is_some_and(|s| s.contains("first AI job")), "{v}");
}

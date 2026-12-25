//! Settings ▸ Memory & CPU ▸ Hardware Allowance (egui_kittest): the load preset,
//! the detected hardware, the four limits with what each covers; a preset shows the values it
//! resolves to, and switching to Custom keeps them. AI Add-ons ▸ Details for experts names the allowance.
//!
//! `EC_HARDWARE_SNAPSHOT=<file.png>` also renders the Medium page to that file (wgpu).

use std::sync::PoisonError;

use effectcraft_engine::Session;
use effectcraft_engine::render::ai::{AiDevice, set_ai_device, set_editor_vram};
use effectcraft_engine::sysinfo::SysMemory;
use effectcraft_ui_egui::EffectcraftApp;
use egui::vec2;
use egui_kittest::Harness;
use serde_json::json;

/// The AI device and the editor's budgets are process-wide: the tests take turns.
static TURN: crate::common::Turn = crate::common::Turn;

/// A sample machine: 31.1 GiB of RAM, an RTX 5060 Ti 16 GB the ML worker measured.
const RAM: u64 = 33_409_265_664;
const VRAM: u64 = 17_074_421_760;

fn label(h: &Harness<'_, EffectcraftApp>, id: &str) -> String {
    h.state().auto.find(id).map(|e| e.label.clone()).unwrap_or_else(|| panic!("no {id}"))
}

/// The app on Settings ▸ Memory & CPU, on the sample machine's facts.
fn harness() -> Harness<'static, EffectcraftApp> {
    set_ai_device(Some(AiDevice { gpu: Some("NVIDIA GeForce RTX 5060 Ti".into()), cuda: true, vram_total: Some(VRAM) }));
    // The GPU compositor's budgets (uploads, texture pool, the viewer's GPU frames).
    set_editor_vram((1536 + 768 + 1024) << 20);
    let mut s = Session { sys_memory: Some(SysMemory { total: RAM, available: 20 << 30 }), ..Session::default() };
    s.execute("project.setup", json!({"name": "HW", "width": 320, "height": 180, "frameRate": 30, "duration": 10})).unwrap();
    s.prefs_changed();
    let mut h = Harness::builder().with_size(vec2(1400.0, 900.0)).with_pixels_per_point(2.0).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(4);
    h.state_mut().dialog = None;
    effectcraft_ui_egui::panels::settings::open(h.state_mut(), "memory");
    h.run_steps(4);
    h
}

fn set(h: &mut Harness<'_, EffectcraftApp>, key: &str, value: serde_json::Value) {
    h.state_mut().set_pref(key, value).unwrap();
    h.run_steps(4);
}

#[test]
fn the_page_shows_the_preset_the_machine_and_the_four_limits() {
    let _turn = TURN.lock().unwrap_or_else(PoisonError::into_inner);
    let mut h = harness();
    let cores = effectcraft_engine::sysinfo::cpu_cores();
    // Automatic: what Hollistic always did.
    assert_eq!(label(&h, "settings.hardware.preset"), "Load Preset");
    assert_eq!(label(&h, "settings.hardware.detected"), format!("Detected: 31 GB RAM · NVIDIA GeForce RTX 5060 Ti 16 GB (CUDA) · {cores} cores"));
    for id in ["ramGb", "vramGb", "gpuPercent", "cpuPercent"] {
        assert!(h.state().auto.find(&format!("settings.hardware.{id}")).is_some(), "{id}");
    }
    assert!(label(&h, "settings.hardware.vramGb.note").contains("the AI models size themselves"));
    assert!(label(&h, "settings.hardware.gpuPercent.note").starts_with("No limit"));
    assert_eq!(h.state().session.hardware.current().worker(cores, 0, 0), Default::default(), "Automatic sends nothing");

    // Medium: the shares of the sample machine, read-only, each with what it covers.
    set(&mut h, "hardware.preset", json!("medium"));
    let a = h.state().session.hardware.current();
    assert_eq!((a.gpu_percent, a.cpu_percent), (80, 75));
    assert_eq!(label(&h, "settings.hardware.vramGb.note"), "of 15.9 GB: AI models up to 8.9 GB, the editor's GPU caches 3 GB.");
    assert!(label(&h, "settings.hardware.ramGb.note").starts_with("of 31.1 GB: the RAM caches take at most 11.2 GB"));
    assert!(label(&h, "settings.hardware.gpuPercent.note").contains("a duty cycle, not a hardware limit"));
    let threads = (cores * 75).div_ceil(100).clamp(1, 16);
    assert!(label(&h, "settings.hardware.cpuPercent.note").starts_with(&format!("{threads} of {cores} preview render threads")));
    // 3090: what the session hands the ML worker host, not the process-wide copy it stores:
    // another test's session sets that on every prefs change.
    let sent = a.worker(cores, effectcraft_engine::render::ai::editor_vram(), 0);
    assert_eq!((sent.vram, sent.gpu_percent), (a.vram, Some(80)), "the ML worker host gets it");
    if let Ok(path) = std::env::var("EC_HARDWARE_SNAPSHOT") {
        h.render().expect("the Medium page").save(&path).expect("the snapshot file");
    }
    if let Ok(path) = std::env::var("EC_HARDWARE_SNAPSHOT_CUSTOM") {
        set(&mut h, "hardware.preset", json!("custom"));
        h.render().expect("the Custom page").save(&path).expect("the snapshot file");
        set(&mut h, "hardware.preset", json!("medium"));
    }

    // Custom keeps Medium's values and makes them editable.
    set(&mut h, "hardware.preset", json!("custom"));
    let p = h.state().session.prefs.hardware.clone();
    assert_eq!((p.ram_gb, p.vram_gb, p.gpu_percent, p.cpu_percent), (18.7, 11.9, 80, 75));
    let c = h.state().session.hardware.current();
    assert_eq!((c.gpu_percent, c.cpu_percent), (80, 75));
    set(&mut h, "hardware.gpuPercent", json!(40));
    assert_eq!(h.state().session.hardware.current().worker(cores, 0, 0).gpu_percent, Some(40));
    assert!(label(&h, "settings.hardware.gpuPercent.note").contains("pauses between AI steps"));

    // Back to Automatic: nothing limited.
    set(&mut h, "hardware.preset", json!("automatic"));
    assert_eq!(h.state().session.hardware.current().worker(cores, 0, 0), Default::default());
    set_ai_device(None);
    set_editor_vram(0);
}

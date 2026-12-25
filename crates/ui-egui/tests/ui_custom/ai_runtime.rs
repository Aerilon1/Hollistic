//! AI Add-ons ▸ Details for experts (it was Window ▸ AI Engine) has an "AI runtime" section: the shared ML worker's state, a
//! "Check runtime" button that runs the check on its own thread, and buttons for the log files
//! (egui_kittest).

#[allow(unused_imports)]
use crate::common::DockTest as _;
use effectcraft_aibridge::worker::MlHost;
use effectcraft_engine::Session;
use effectcraft_ui_egui::EffectcraftApp;
#[allow(unused_imports)]
use effectcraft_ui_egui::dock::WorkspaceExt as _;
use egui::{Event, Modifiers, Pos2, Rect, pos2, vec2};
use egui_kittest::Harness;
use serde_json::json;

fn rect(h: &Harness<'_, EffectcraftApp>, id: &str) -> Rect {
    let e = h.state().auto.find(id).unwrap_or_else(|| panic!("no {id}")).clone();
    Rect::from_min_size(pos2(e.rect[0], e.rect[1]), vec2(e.rect[2], e.rect[3]))
}

fn click(h: &mut Harness<'_, EffectcraftApp>, at: Pos2) {
    h.event(Event::PointerMoved(at));
    h.step();
    h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.step();
    h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(2);
}

#[test]
fn the_ai_panel_shows_the_runtime_and_checks_it() {
    let _turn = crate::common::turn();
    // A configuration folder whose runtime.json names a runtime folder with nothing set up in it.
    let dir = std::env::temp_dir().join(format!("effectcraft-ui-ai-runtime-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let (config, runtime) = (dir.join("config"), dir.join("runtime"));
    std::fs::create_dir_all(&config).unwrap();
    std::fs::create_dir_all(runtime.join("logs")).unwrap();
    std::fs::write(config.join("runtime.json"), json!({"root": runtime.to_string_lossy()}).to_string()).unwrap();
    std::fs::write(runtime.join("logs").join("setup.log"), "setup ran\n").unwrap();
    MlHost::reinstall(Some(&config));

    let mut s = Session::default();
    s.execute("project.setup", json!({"name": "AI", "width": 320, "height": 180, "frameRate": 30, "duration": 10})).unwrap();
    let mut h = Harness::builder().with_size(vec2(1600.0, 3600.0)).build_eframe(|_| EffectcraftApp::new(s));
    // (Effects & Presets heads the right column, open: collapse it so the AI panel has room.)
    h.state_mut().ui.dock.toggle_stacked(effectcraft_ui_egui::dock::PanelKind::EffectsPresets);
    h.run_steps(6);
    // The runtime is in AI Add-ons ▸ Details for experts.
    crate::common::open_ai_expert(&mut h);

    let status = h.state().auto.find("aiRuntime.status").map(|e| e.label.clone()).unwrap_or_default();
    assert!(status.starts_with("AI runtime"), "status `{status}`");
    // The setup log exists, so its button is there; the worker's own logs don't exist yet.
    assert!(h.state().auto.find("aiRuntime.openSetupLog").is_some());
    assert!(h.state().auto.find("aiRuntime.openLog").is_some());
    // And the two folder buttons.
    assert!(h.state().auto.find("aiRuntime.chooseRuntime").is_some() && h.state().auto.find("aiRuntime.chooseModels").is_some());
    assert!(h.state().auto.find("aiRuntime.result").is_none(), "no check has run yet");

    // Check runtime: runs off the UI thread, then the findings appear.
    let at = rect(&h, "aiRuntime.check").center();
    click(&mut h, at);
    let mut result = String::new();
    // The system check asks the worker too: up to two minutes.
    for _ in 0..6000 {
        h.step();
        result = h.state().auto.find("aiRuntime.result").map(|e| e.label.clone()).unwrap_or_default();
        if !result.is_empty() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    assert!(result.starts_with("ok") || result.starts_with("problems"), "result `{result}`");
    assert!(result.contains("Runtime folder:") && result.contains(&runtime.to_string_lossy().to_string()), "result `{result}`");
    // And the system check's rows and AI feature table.
    assert!(result.contains("AI runtime [") && result.contains("RAM [") && result.contains("Scene Cuts: "), "result `{result}`");
    if let Some(host) = MlHost::global() {
        host.stop();
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// `ai.chooseModelsFolder` / `ai.chooseRuntimeFolder` (System's two buttons) write
/// the configuration folder's runtime.json and replace the process-wide host; a settings-only file
/// stays settings-only after a models folder, and gets `root` from a runtime folder.
#[test]
fn the_folder_commands_write_runtime_json_and_restart_the_host() {
    let _turn = crate::common::turn();
    let dir = std::env::temp_dir().join(format!("effectcraft-ui-ai-folders-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let (config, pack, models) = (dir.join("config"), dir.join("pack"), dir.join("models"));
    for d in [config.clone(), pack.join("ort"), pack.join("cuda").join("bin"), models.clone()] {
        std::fs::create_dir_all(d).unwrap();
    }
    std::fs::write(pack.join("runtime.json"), json!({"ortDir": "ort", "cudaBin": "cuda/bin"}).to_string()).unwrap();
    std::fs::write(config.join("runtime.json"), json!({"idleSecs": 5}).to_string()).unwrap();
    let mut s = Session::default();
    MlHost::reinstall(Some(&config));
    s.config = Some(std::sync::Arc::new(effectcraft_engine::config::DirConfig::new(&config)));
    let read = || -> serde_json::Value { serde_json::from_str(&std::fs::read_to_string(config.join("runtime.json")).unwrap()).unwrap() };

    let before = MlHost::global().unwrap();
    // The worker loads DLLs from the runtime folder: a script chooses the
    // folders only with Allow Scripts to Write Files and Access Network on (off by default).
    let untouched = std::fs::read_to_string(config.join("runtime.json")).unwrap();
    for cmd in ["ai.chooseRuntimeFolder", "ai.chooseModelsFolder"] {
        let e = s.execute_for_script(cmd, json!({"folder": if cmd.contains("Runtime") { &pack } else { &models }})).unwrap_err().to_string();
        assert!(e.contains("scripts can't choose the AI folders"), "{cmd}: {e}");
    }
    assert_eq!(std::fs::read_to_string(config.join("runtime.json")).unwrap(), untouched);
    assert!(std::sync::Arc::ptr_eq(&before, &MlHost::global().unwrap()), "the host stays");
    let v = s.execute("ai.chooseModelsFolder", json!({"folder": models})).unwrap();
    assert_eq!(v["file"].as_str(), Some(config.join("runtime.json").to_string_lossy().as_ref()));
    let f = read();
    assert_eq!((f["modelsDir"].as_str(), f["idleSecs"].as_u64()), (Some(models.to_string_lossy().as_ref()), Some(5)));
    assert!(f.get("root").is_none() && f.get("ortDir").is_none() && f.get("cudaBin").is_none(), "settings-only: {f}");
    let after = MlHost::global().unwrap();
    assert!(!std::sync::Arc::ptr_eq(&before, &after), "the host was replaced");
    assert_eq!(after.runtime().models_dir.as_deref(), Some(models.as_path()));

    s.execute("ai.chooseRuntimeFolder", json!({"folder": pack})).unwrap();
    let f = read();
    assert_eq!(
        (f["root"].as_str(), f["ortDir"].as_str(), f["modelsDir"].as_str()),
        (Some(pack.to_string_lossy().as_ref()), Some("ort"), Some(models.to_string_lossy().as_ref()))
    );
    let rt = MlHost::global().unwrap().runtime().clone();
    assert_eq!((rt.root.as_deref(), rt.ort_dir), (Some(pack.as_path()), Some(pack.join("ort"))));
    assert_eq!(rt.models_dir.as_deref(), Some(models.as_path()));

    // Without a folder, with a folder that holds no runtime, or no such folder: errors, file kept.
    let kept = std::fs::read_to_string(config.join("runtime.json")).unwrap();
    assert!(s.execute("ai.chooseRuntimeFolder", json!({})).unwrap_err().to_string().contains("needs folder"));
    assert!(s.execute("ai.chooseRuntimeFolder", json!({"folder": models})).unwrap_err().to_string().contains("holds no AI runtime"));
    assert!(s.execute("ai.chooseModelsFolder", json!({"folder": dir.join("nope")})).unwrap_err().to_string().contains("is not a folder"));
    assert_eq!(std::fs::read_to_string(config.join("runtime.json")).unwrap(), kept);
    let _ = std::fs::remove_dir_all(&dir);
}

//! The AI Engine panel is gone; its expert parts are the folded **Details for
//! experts** section of AI Add-ons (`ai_panel::expert`). Every id the panel had resolves there,
//! folded (on the toggle, a click unfolds it) or not; Window ▸ AI Engine is gone and its old names
//! open AI Add-ons on the section; Apply (in Defaults) saves `ai.json` and clears the "unsaved
//! changes" mark; the folded section takes no clicks or keyboard focus (egui_kittest).

#[allow(unused_imports)]
use crate::common::DockTest as _;
#[allow(unused_imports)]
use effectcraft_ui_egui::dock::WorkspaceExt as _;
use std::sync::Arc;

use effectcraft_aibridge::worker::MlHost;
use effectcraft_engine::Session;
use effectcraft_engine::project::{DedupMap, Footage, FootageKind, ItemId, ItemKind, LayerId, LayerSource, build};
use effectcraft_engine::render::{FootageSource, Image};
use effectcraft_engine::time::{FrameRate, Tick};
use effectcraft_ui_egui::dock::PanelKind;
use effectcraft_ui_egui::{Dialog, EffectcraftApp};
use egui::{Event, Modifiers, Pos2, Rect, pos2, vec2};
use egui_kittest::Harness;
use serde_json::json;

const W: u32 = 32;
const H: u32 = 18;

/// The panel's tests share process-wide state (the ML worker host, the interpolator's settings,
/// the depth estimator): they take turns.
static TURN: crate::common::Turn = crate::common::Turn;

/// Red runs 0 → 1 from left to right.
struct Ramp;
impl FootageSource for Ramp {
    fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<Image>> {
        let mut img = Image::new(W, H);
        for y in 0..H {
            for x in 0..W {
                img.set(x, y, [x as f32 / (W - 1) as f32, 0.3, 0.3, 1.0]);
            }
        }
        Some(Arc::new(img))
    }
}

fn rect(h: &Harness<'_, EffectcraftApp>, id: &str) -> Rect {
    let e = h.state().auto.find(id).unwrap_or_else(|| panic!("no {id}")).clone();
    Rect::from_min_size(pos2(e.rect[0], e.rect[1]), vec2(e.rect[2], e.rect[3]))
}

fn label(h: &Harness<'_, EffectcraftApp>, id: &str) -> String {
    h.state().auto.find(id).map(|e| e.label.clone()).unwrap_or_default()
}

fn click_at(h: &mut Harness<'_, EffectcraftApp>, at: Pos2) {
    h.event(Event::PointerMoved(at));
    h.step();
    h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.step();
    h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(3);
}

fn click(h: &mut Harness<'_, EffectcraftApp>, id: &str) {
    crate::common::reveal_in_addons(h, id);
    let at = rect(h, id).center();
    click_at(h, at);
    settle(h);
}

/// Steps until the AI Add-ons dialog stops moving: folded or unfolded, it changes size and
/// centres itself again over a few frames.
fn settle(h: &mut Harness<'_, EffectcraftApp>) {
    let mut last = None;
    for _ in 0..30 {
        h.step();
        let now = h.state().auto.find("addons.dialog").map(|e| e.rect);
        if now.is_some() && now == last {
            return;
        }
        last = now;
    }
}

/// A composition holding a 2-second, 10 fps clip (a dead-frame map on twos), selected.
fn session(config: bool) -> (Session, ItemId, LayerId) {
    let mut s = Session { footage: Arc::new(Ramp), ..Default::default() };
    if config {
        s.config = Some(Arc::new(effectcraft_engine::config::MemoryConfig::default()));
    }
    s.execute("comp.new", json!({"name": "AI", "width": W, "height": H, "frameRate": 10, "duration": 2})).unwrap();
    let cid = s.active_comp_id().unwrap();
    let clip = s
        .edit("clip", None, |p, _| {
            let f = Footage {
                path: "clip.mov".into(),
                kind: FootageKind::Video,
                width: W,
                height: H,
                frame_rate: FrameRate::new(10, 1),
                duration: Tick::from_seconds_f64(2.0),
                has_video: true,
                dedup: Some(DedupMap {
                    kept: (0..20).step_by(2).collect(),
                    total: 20,
                    method: "cadence".into(),
                    sensitivity: 2.0,
                    timed: true,
                    packed_from: None,
                }),
                ..Default::default()
            };
            let item = p.add_item("clip", effectcraft_engine::color::Label::Aqua, None, ItemKind::Footage(f));
            let comp = p.comp(cid).unwrap().clone();
            let l = build::layer(p, &comp, "Clip", LayerSource::Footage { item }, (W, H), None);
            let id = l.id;
            p.comp_mut(cid).unwrap().layers.insert(0, l);
            Ok(id)
        })
        .unwrap();
    s.execute("layer.select", json!({"layers": [clip.0]})).unwrap();
    (s, cid, clip)
}

/// The app with AI Add-ons open on Details for experts, unfolded (the window tall enough that every
/// control is on screen).
fn harness(s: Session) -> Harness<'static, EffectcraftApp> {
    let mut h = Harness::builder().with_size(vec2(1200.0, 3200.0)).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(4);
    h.state_mut().dialog = None;
    h.run_steps(2);
    effectcraft_ui_egui::panels::addons::open_expert(h.state_mut());
    h.run_steps(4);
    h
}

/// The same, folded (AI Add-ons as Help ▸ AI Add-ons... opens it).
fn folded(s: Session) -> Harness<'static, EffectcraftApp> {
    let mut h = harness(s);
    let ctx = h.ctx.clone();
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "setup.addons", json!({})).unwrap();
    h.run_steps(4);
    assert!(!effectcraft_ui_egui::panels::addons::expert_open(h.state()));
    h
}

/// A runtime folder with nothing set up, so the AI runtime section has something to show.
fn runtime(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("effectcraft-ui-ai-tabs-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let (config, rt) = (dir.join("config"), dir.join("runtime"));
    std::fs::create_dir_all(&config).unwrap();
    std::fs::create_dir_all(rt.join("logs")).unwrap();
    // Integration 69 -- a models folder of its own: without one `AI_MODELS_DIR` (the user's real models) shows through.
    std::fs::write(config.join("runtime.json"), json!({"root": rt.to_string_lossy(), "modelsDir": dir.join("models").to_string_lossy()}).to_string()).unwrap();
    MlHost::reinstall(Some(&config));
    dir
}

/// The ids the AI Engine panel had (they resolve in Details for experts).
const IDS: &[&str] = &[
    "aiExpert.helper",
    "aiFrames.status",
    "aiFrames.restart",
    "aiFrames.openLog",
    "aiFrames.defaults.upscaler",
    "aiFrames.enabled",
    "aiFrames.model",
    "aiFrames.half",
    "aiFrames.ensemble",
    "aiFrames.cutThreshold",
    "aiFrames.scrub",
    "aiFrames.idleSecs",
    "aiFrames.apply",
    "aiFrames.revert",
    "aiModels.check",
    "aiModels.status",
    // Upscaling still folds models.
    "aiModels.more.upscaling",
    "aiModels.more.restoration",
    "aiMemory.meter",
    "aiMemory.loaded",
    "aiMemory.free",
    "aiRuntime.status",
    "aiRuntime.check",
    "aiRuntime.openLog",
    "aiRuntime.openStderrLog",
];

/// Every id of the old panel resolves in Details for experts, unfolded or not:
/// folded, on the `addons.expert` toggle (a click unfolds the section), and the next click reaches
/// the control (Check runtime runs).
#[test]
fn every_id_resolves_folded_or_not_and_a_click_unfolds() {
    let _turn = TURN.lock().unwrap_or_else(|p| p.into_inner());
    let dir = runtime("ids");
    let (s, ..) = session(false);
    let mut h = folded(s);
    let toggle = rect(&h, "addons.expert");
    for id in IDS {
        assert!(label(&h, id).ends_with("(hidden: click to show Details for experts)"), "{id} `{}`", label(&h, id));
        assert_eq!(rect(&h, id), toggle, "{id} isn't on the toggle");
    }
    click(&mut h, "aiRuntime.check");
    assert!(effectcraft_ui_egui::panels::addons::expert_open(h.state()), "the click unfolded the section");
    for id in IDS {
        assert!(h.state().auto.find(id).is_some() && !label(&h, id).contains("(hidden:"), "{id} `{}`", label(&h, id));
    }
    assert_eq!(label(&h, "aiRuntime.check"), "Check runtime");
    click(&mut h, "aiRuntime.check");
    let mut result = String::new();
    // The check spawns the worker probe, which takes seconds under gate load: wait
    // up to a minute, polling every 10 ms.
    for _ in 0..6000 {
        h.step();
        result = label(&h, "aiRuntime.result");
        if !result.is_empty() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert!(result.starts_with("ok") || result.starts_with("problems"), "result `{result}`");
    // The toggle folds it again.
    click(&mut h, "addons.expert");
    assert!(label(&h, "aiRuntime.status").contains("(hidden:"), "{}", label(&h, "aiRuntime.status"));
    drop(h);
    let _ = std::fs::remove_dir_all(&dir);
}

/// The AI Engine panel is gone. Window has no AI Engine entry; `window.panel`
/// with its old names (scripts, agents) opens AI Add-ons on Details for experts; no panel takes
/// the name; the old Retime tab's commands are still in the menus.
#[test]
fn the_ai_engine_names_open_ai_add_ons_details() {
    let _turn = TURN.lock().unwrap_or_else(|p| p.into_inner());
    let entries = effectcraft_engine::menus::entries();
    assert!(!entries.iter().any(|(p, e)| p.join(" > ").contains("AI Engine") || e.label == "AI Engine"), "no AI Engine menu entry");
    assert!(entries.iter().any(|(_, e)| e.command == "setup.addons"));
    for (command, path) in [
        ("layer.fillGaps", "AI > Smooth Motion"),
        ("footage.keptFramesComp", "Clip > Speed"),
        ("footage.removeDeadFrames", "File > Clip Properties"),
        ("footage.restoreDeadFrames", "File > Clip Properties"),
    ] {
        assert!(entries.iter().any(|(p, e)| e.command == command && p.join(" > ") == path), "{command} is not under {path}");
    }
    for name in ["aiEngine", "aiFrames", "AI Engine"] {
        assert_eq!(PanelKind::from_name(name), None, "{name}");
    }
    let (s, ..) = session(false);
    let mut h = harness(s);
    for name in ["aiEngine", "aiFrames", "AI Engine"] {
        h.state_mut().dialog = None;
        h.run_steps(2);
        let ctx = h.ctx.clone();
        effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "window.panel", json!({"panel": name})).unwrap();
        h.run_steps(4);
        assert_eq!(h.state().dialog, Some(Dialog::Addons), "{name}");
        assert!(effectcraft_ui_egui::panels::addons::expert_open(h.state()), "{name}: on Details for experts");
        assert!(!label(&h, "aiFrames.restart").contains("(hidden:"), "{name}");
    }
}

/// The helper's line says what the AI runs on in this session.
#[test]
fn the_helper_line_says_what_the_ai_runs_on() {
    let _turn = TURN.lock().unwrap_or_else(|p| p.into_inner());
    let dir = runtime("helper");
    let (s, ..) = session(false);
    let h = harness(s);
    let line = label(&h, "aiExpert.helper");
    assert!(line.starts_with("The AI helper"), "`{line}`");
    drop(h);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn apply_saves_the_settings_and_clears_the_unsaved_mark() {
    let _turn = TURN.lock().unwrap_or_else(|p| p.into_inner());
    let before = effectcraft_aibridge::settings().unwrap_or_default();
    let (s, ..) = session(true);
    let mut h = harness(s);
    assert!(h.state().auto.find("aiFrames.unsaved").is_none());
    assert!(label(&h, "aiFrames.apply").starts_with("Apply"));
    click(&mut h, "aiFrames.ensemble");
    assert!(h.state().auto.find("aiFrames.unsaved").is_some(), "a change is marked");
    // Folded, the change is kept (and its mark is on the toggle).
    click(&mut h, "addons.expert");
    assert!(label(&h, "aiFrames.unsaved").contains("(hidden: click to show Details for experts)"), "{}", label(&h, "aiFrames.unsaved"));
    click(&mut h, "addons.expert");
    click(&mut h, "aiFrames.apply");
    h.run_steps(2);
    assert!(h.state().auto.find("aiFrames.unsaved").is_none(), "applied");
    let saved = h.state().session.config.as_ref().and_then(|c| c.read("ai.json")).expect("ai.json");
    let saved: serde_json::Value = serde_json::from_str(&saved).unwrap();
    assert_eq!(saved["ensemble"], json!(!before.ensemble), "{saved}");
    // The Auto choices' defaults are saved with them.
    assert_eq!(saved["defaultUpscaler"], json!(before.default_upscaler), "{saved}");
    // Revert takes back a change that wasn't applied.
    click(&mut h, "aiFrames.half");
    assert!(h.state().auto.find("aiFrames.unsaved").is_some());
    click(&mut h, "aiFrames.revert");
    assert!(h.state().auto.find("aiFrames.unsaved").is_none());
    effectcraft_aibridge::install(before);
}

/// A picture of AI Add-ons with Details for experts unfolded:
/// `AI_TABS_SNAPSHOT_DIR=<dir> cargo test -p effectcraft-ui-egui --test ui_custom -- --ignored ai_tabs::snapshots`.
#[test]
#[ignore = "writes PNG snapshots for a visual check"]
fn snapshots() {
    let _turn = TURN.lock().unwrap_or_else(|p| p.into_inner());
    let dir = runtime("snap");
    let (s, ..) = session(true);
    let mut h = harness(s);
    let snap = std::env::var("AI_TABS_SNAPSHOT_DIR").unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/../../target/test-out").into());
    std::fs::create_dir_all(&snap).unwrap();
    for (name, size) in [("tall", vec2(1200.0, 3200.0)), ("laptop", vec2(1366.0, 768.0))] {
        h.set_size(size);
        h.run_steps(4);
        let d = rect(&h, "addons.dialog");
        let img = h.render().expect("render");
        let crop = image::imageops::crop_imm(&img, d.min.x.max(0.0) as u32, d.min.y.max(0.0) as u32, d.width() as u32, d.height() as u32).to_image();
        crop.save(format!("{snap}/ai_expert_{name}.png")).unwrap();
    }
    drop(h);
    let _ = std::fs::remove_dir_all(&dir);
}

/// D review — the folded section is laid out every frame, unseen: a click where one of its
/// controls would be never reaches it, and Tab never gives one the keyboard focus (so Enter /
/// Space, which press the focused control, can't either).
#[test]
fn the_folded_section_takes_no_clicks_and_no_keyboard_focus() {
    let _turn = TURN.lock().unwrap_or_else(|p| p.into_inner());
    let (s, ..) = session(false);
    let mut h = harness(s);
    let at: Vec<Pos2> =
        ["aiFrames.enabled", "aiFrames.half", "aiFrames.ensemble", "aiFrames.scrub", "aiFrames.restart"].iter().map(|id| rect(&h, id).center()).collect();
    click(&mut h, "addons.expert");
    assert!(!effectcraft_ui_egui::panels::addons::expert_open(h.state()));
    let steps = h.state().session.history.undo.len();
    for p in at {
        // (Not on the visible toggle: that click unfolds the section, which is not the point.)
        if rect(&h, "addons.expert").contains(p) {
            continue;
        }
        click_at(&mut h, p);
        // (A click outside the dialog may close it: open again, folded.)
        if h.state().dialog.is_none() {
            let ctx = h.ctx.clone();
            effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "setup.addons", json!({})).unwrap();
        }
        h.run_steps(2);
    }
    // The keyboard: the focus only ever lands on a control that is shown.
    for _ in 0..40 {
        h.key_press(egui::Key::Tab);
        h.run_steps(2);
        if let Some(id) = h.ctx.memory(|m| m.focused()) {
            let r = h.ctx.read_response(id);
            assert!(r.as_ref().is_some_and(|r| r.enabled() && r.interact_rect.is_positive()), "focus on a hidden widget: {r:?}");
        }
    }
    assert_eq!(h.state().session.history.undo.len(), steps);
    effectcraft_ui_egui::panels::addons::open_expert(h.state_mut());
    h.run_steps(3);
    assert!(h.state().auto.find("aiFrames.unsaved").is_none(), "a hidden setting changed");
}

/// D review — a scene-cut guard of 0 (off, as the user runs it) saves as 0 and loads
/// back as 0, and the section then has nothing unsaved.
#[test]
fn a_scene_cut_guard_of_zero_round_trips() {
    let _turn = TURN.lock().unwrap_or_else(|p| p.into_inner());
    let before = effectcraft_aibridge::settings().unwrap_or_default();
    effectcraft_aibridge::install(effectcraft_aibridge::AiSettings { cut_threshold: 0.35, ..before.clone() });
    let (s, ..) = session(true);
    let mut h = harness(s);
    // Drag the slider all the way to the left.
    let r = rect(&h, "aiFrames.cutThreshold");
    let (from, to) = (pos2(r.min.x + 40.0, r.center().y), pos2(r.min.x - 200.0, r.center().y));
    h.event(Event::PointerMoved(from));
    h.step();
    h.event(Event::PointerButton { pos: from, button: egui::PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.step();
    for k in 1..=8 {
        h.event(Event::PointerMoved(from + (to - from) * (k as f32 / 8.0)));
        h.step();
    }
    h.event(Event::PointerButton { pos: to, button: egui::PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(3);
    assert!(h.state().auto.find("aiFrames.unsaved").is_some(), "the guard moved");
    click(&mut h, "aiFrames.apply");
    let config = h.state().session.config.clone().expect("config");
    let saved: serde_json::Value = serde_json::from_str(&config.read("ai.json").expect("ai.json")).unwrap();
    assert_eq!(saved["cut_threshold"].as_f64().or(saved["cutThreshold"].as_f64()), Some(0.0), "{saved}");
    // Loaded again (the next start): still 0, nothing unsaved.
    effectcraft_aibridge::install(effectcraft_aibridge::AiSettings::default());
    effectcraft_ui_egui::panels::ai_panel::install_from_config(Some(&config));
    assert_eq!(effectcraft_aibridge::settings().map(|s| s.cut_threshold), Some(0.0));
    h.run_steps(3);
    assert!(h.state().auto.find("aiFrames.unsaved").is_none());
    effectcraft_aibridge::install(before);
}

/// Ensemble needs an ensemble export of the model (the frame engine runs the plain one
/// without it, the same pixels): turned on for a model without one, Defaults says so before any
/// frame is made; with one registered (`runtime.json`'s `registry`), it doesn't.
#[test]
fn ensemble_without_an_ensemble_export_says_it_runs_without() {
    let _turn = TURN.lock().unwrap_or_else(|p| p.into_inner());
    let before = effectcraft_aibridge::settings().unwrap_or_default();
    effectcraft_aibridge::install(effectcraft_aibridge::AiSettings { model: "rife4.22".into(), ensemble: false, ..before.clone() });
    let dir = runtime("ensemble");
    let (s, ..) = session(false);
    let mut h = harness(s);
    assert!(h.state().auto.find("aiFrames.ensembleMissing").is_none(), "off: nothing to say");
    click(&mut h, "aiFrames.ensemble");
    assert_eq!(label(&h, "aiFrames.ensembleMissing"), "Not installed for rife4.22: runs without (Models above)");
    drop(h);
    // An ensemble export registered and on disk: no hint.
    let (config, models) = (dir.join("config"), dir.join("models"));
    std::fs::create_dir_all(models.join("frame-weights").join("rife4.22")).unwrap();
    std::fs::write(models.join("frame-weights").join("rife4.22").join("rife4.22-ens-fp16.onnx"), b"x").unwrap();
    let registry = json!([{"id": "rife4.22-ens-fp16", "file": "rife4.22/rife4.22-ens-fp16.onnx", "base": "frameWeights"}]);
    std::fs::write(dir.join("registry.json"), registry.to_string()).unwrap();
    let rt =
        json!({"root": dir.join("runtime").to_string_lossy(), "modelsDir": models.to_string_lossy(), "registry": dir.join("registry.json").to_string_lossy()});
    std::fs::write(config.join("runtime.json"), rt.to_string()).unwrap();
    MlHost::reinstall(Some(&config));
    effectcraft_aibridge::install(effectcraft_aibridge::AiSettings { model: "rife4.22".into(), ensemble: true, ..before.clone() });
    let (s, ..) = session(false);
    let h = harness(s);
    assert!(h.state().auto.find("aiFrames.ensemble").is_some());
    assert!(h.state().auto.find("aiFrames.ensembleMissing").is_none(), "{}", label(&h, "aiFrames.ensembleMissing"));
    drop(h);
    // Another model has none.
    effectcraft_aibridge::install(effectcraft_aibridge::AiSettings { model: "rife4.25".into(), ensemble: true, ..before.clone() });
    let (s, ..) = session(false);
    let h = harness(s);
    assert_eq!(label(&h, "aiFrames.ensembleMissing"), "Not installed for rife4.25: runs without (Models above)");
    drop(h);
    effectcraft_aibridge::install(before);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Defaults shows the Auto upscaler default by name.
#[test]
fn defaults_show_the_auto_upscaler() {
    let _turn = TURN.lock().unwrap_or_else(|p| p.into_inner());
    let before = effectcraft_aibridge::settings().unwrap_or_default();
    effectcraft_aibridge::install(effectcraft_aibridge::AiSettings::default());
    let (s, ..) = session(false);
    let h = harness(s);
    assert_eq!(label(&h, "aiFrames.defaults.upscaler"), "Compact (fast, animation)");
    for id in ["aiFrames.status", "aiFrames.restart", "aiFrames.openLog"] {
        assert!(!label(&h, id).contains("(hidden:"), "{id} `{}`", label(&h, id));
    }
    effectcraft_aibridge::install(before);
}

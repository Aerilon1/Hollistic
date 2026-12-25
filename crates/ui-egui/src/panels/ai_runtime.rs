//! The "AI runtime" section of AI Add-ons ▸ Details for experts (it was Window ▸ AI Engine): the shared ML worker's state and device,
//! a runtime check that runs on its own thread, and the log files.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use effectcraft_aibridge::setup::system;
use effectcraft_aibridge::worker::{MlHost, WorkerState};
use egui::RichText;

use crate::EffectcraftApp;

/// The "Check runtime" button's state: the check reads files (and walks DLL import tables), so it
/// runs on its own thread and the panel shows the lines when they arrive.
#[derive(Clone, Default)]
struct RuntimeCheck {
    running: Arc<AtomicBool>,
    done: Arc<AtomicBool>,
    ok: Arc<AtomicBool>,
    lines: Arc<Mutex<Vec<String>>>,
}

fn check_id() -> egui::Id {
    egui::Id::unique("ai-panel-runtime-check")
}

/// The machine as this session measured it, for the system check's rows.
fn machine(app: &EffectcraftApp) -> system::Machine {
    let s = &app.session;
    system::Machine {
        cpu: effectcraft_engine::sysinfo::cpu_name(),
        cores: effectcraft_engine::sysinfo::cpu_cores(),
        ram_total: s.sys_memory.map(|m| m.total).filter(|t| *t > 0),
        adapter: s.window_adapter.clone(),
        emulation: system::emulation_line(),
    }
}

fn start_check(host: &Arc<MlHost>, check: &RuntimeCheck, ctx: &egui::Context, machine: system::Machine) {
    if check.running.swap(true, Ordering::SeqCst) {
        return;
    }
    check.done.store(false, Ordering::SeqCst);
    let (host, check, ctx) = (host.clone(), check.clone(), ctx.clone());
    let (h2, c2, x2) = (host.clone(), check.clone(), ctx.clone());
    let spawned = std::thread::Builder::new().name("ai-runtime-check".into()).spawn(move || {
        // The runtime's lines, then the system check's rows and AI feature table
        // (the same as `effectcraft-cli system-check`; it starts the worker for its hello).
        let report = h2.report();
        let sys = system::report(&system::gather(&h2, machine, std::time::Duration::from_secs(120)));
        let mut lines = report.lines();
        lines.extend(sys.lines());
        match c2.lines.lock() {
            Ok(mut l) => *l = lines,
            Err(p) => *p.into_inner() = lines,
        }
        c2.ok.store(report.ok() && sys.fails() == 0, Ordering::SeqCst);
        c2.done.store(true, Ordering::SeqCst);
        c2.running.store(false, Ordering::SeqCst);
        x2.request_repaint();
    });
    if spawned.is_err() {
        check.running.store(false, Ordering::SeqCst);
    }
    drop((host, ctx));
}

/// Open a file with the system's default program for its type.
fn open_file(path: &Path) {
    crate::open_path::open_path(path);
}

fn folder_note_id() -> egui::Id {
    egui::Id::unique("ai-panel-runtime-folder-note")
}

/// "Choose runtime folder…" and "Choose models folder…": the `ai.chooseRuntimeFolder`
/// / `ai.chooseModelsFolder` commands (the folder dialog asks for the folder), which write
/// `runtime.json` and start the ML worker host again; what they did shows below the buttons.
fn folder_buttons(app: &mut EffectcraftApp, ui: &mut egui::Ui) {
    let t = app.tokens;
    let mut note: Option<(String, bool)> = ui.data_mut(|d| d.get_temp(folder_note_id()));
    ui.horizontal_wrapped(|ui| {
        let buttons = [
            (
                "aiRuntime.chooseRuntime",
                "Choose runtime folder…",
                "ai.chooseRuntimeFolder",
                "An AI runtime folder (ort and cuda\\bin, such as a runtime pack): saved in runtime.json, then the ML worker starts again with it",
                "Runtime folder",
            ),
            (
                "aiRuntime.chooseModels",
                "Choose models folder…",
                "ai.chooseModelsFolder",
                "The folder the AI models are kept in: saved in runtime.json, then the ML worker starts again with it",
                "Models folder",
            ),
        ];
        for (id, label, cmd, hover, what) in buttons {
            let r = ui.button(label).on_hover_text(hover);
            app.auto.add(id, r.rect, label);
            if r.clicked() {
                match crate::menus::invoke(app, ui.ctx(), cmd, serde_json::json!({})) {
                    Ok(v) => {
                        if let Some(f) = v.get("folder").and_then(|f| f.as_str()) {
                            note = Some((format!("{what}: {f} (saved; the ML worker starts again with it)"), false));
                        }
                    }
                    Err(e) => note = Some((format!("Couldn't save the {}: {e}", what.to_lowercase()), true)),
                }
            }
        }
    });
    if let Some((msg, err)) = &note {
        let r = ui.label(RichText::new(msg).size(11.5).color(if *err { t.danger } else { t.text_dim }));
        app.auto.add("aiRuntime.folderNote", r.rect, msg);
    }
    if let Some(n) = note {
        ui.data_mut(|d| d.insert_temp(folder_note_id(), n));
    }
}

/// What AI jobs GPU's choice sets (`prefs.set`, the three keys at once): `card`
/// names the card by its name and PCI bus id.
pub(super) fn jobs_gpu_params(mode: &str, card: Option<&effectcraft_render::ai::GpuCard>) -> serde_json::Value {
    serde_json::json!({"values": {
        "hardware.aiJobsGpu": mode,
        "hardware.aiJobsGpuName": card.map_or("", |c| c.name.as_str()),
        "hardware.aiJobsGpuBus": card.map_or("", |c| c.bus.as_str()),
    }})
}

/// The combo's text for the setting `h`. Review: a stored card the listed cards no
/// longer have (moved, replaced) says that Automatic runs instead.
pub(super) fn jobs_gpu_shown(h: &effectcraft_engine::prefs::Hardware, view: &effectcraft_render::ai::GpusView) -> String {
    match h.ai_jobs_gpu.as_str() {
        "primary" => "Primary only".to_string(),
        "card" if !h.ai_jobs_gpu_name.is_empty() => {
            let found = view.cards.iter().any(|c| c.bus.eq_ignore_ascii_case(h.ai_jobs_gpu_bus.trim()) && c.name.trim() == h.ai_jobs_gpu_name.trim());
            if view.listed && !found { format!("{} (not found: Automatic)", h.ai_jobs_gpu_name) } else { h.ai_jobs_gpu_name.clone() }
        }
        _ => "Automatic".to_string(),
    }
}

/// AI jobs GPU (Automatic / Primary only / a listed card) and the card long AI jobs
/// run on now. The card list comes from the worker host (read once in the background).
fn jobs_gpu(app: &mut EffectcraftApp, ui: &mut egui::Ui, host: &Arc<MlHost>) {
    let t = app.tokens;
    let Some(view) = host.gpus() else { return };
    let h = app.session.prefs.hardware.clone();
    let shown = jobs_gpu_shown(&h, &view);
    let mut pick: Option<serde_json::Value> = None;
    ui.horizontal_wrapped(|ui| {
        ui.label("AI jobs GPU");
        let r = craft_ui::ComboBox::from_id_salt("ai-jobs-gpu").selected_text(&shown).show_ui(ui, |ui| {
            let mut item = |ui: &mut egui::Ui, id: String, label: &str, on: bool, params: serde_json::Value| {
                let r = ui.selectable_label(on, label);
                app.auto.add(&id, r.rect, label);
                if r.clicked() {
                    pick = Some(params);
                }
            };
            item(ui, "aiRuntime.jobsGpu.auto".into(), "Automatic", h.ai_jobs_gpu == "auto", jobs_gpu_params("auto", None));
            item(ui, "aiRuntime.jobsGpu.primary".into(), "Primary only", h.ai_jobs_gpu == "primary", jobs_gpu_params("primary", None));
            for (i, c) in view.cards.iter().enumerate().filter(|(_, c)| !c.primary) {
                let on = h.ai_jobs_gpu == "card" && h.ai_jobs_gpu_bus.eq_ignore_ascii_case(&c.bus);
                item(ui, format!("aiRuntime.jobsGpu.card{i}"), &c.name, on, jobs_gpu_params("card", Some(c)));
            }
        });
        app.auto.add("aiRuntime.jobsGpu", r.response.rect, &shown);
        r.response.on_hover_text("Where long AI jobs (captions, cutout tracking, audio cleanup) run when a second NVIDIA card is installed");
    });
    let line = match &view.second {
        Some(c) => format!("Jobs run on: {} · {}", c.name, view.state),
        None => format!("Jobs run on the primary card · {}", view.state),
    };
    let line = if view.running.is_empty() { line } else { format!("{line} · now: {}", view.running.join(", ")) };
    let r = ui.label(RichText::new(&line).size(11.5).color(t.text_dim));
    app.auto.add("aiRuntime.jobsGpuLine", r.rect, &line);
    if let Some(p) = pick
        && let Err(e) = crate::menus::invoke(app, ui.ctx(), "prefs.set", p)
    {
        app.ui.status = e;
    }
}

/// "AI runtime": the ML worker the speech and frame features share (device, state), a runtime check
/// and the log files.
pub(super) fn section(app: &mut EffectcraftApp, ui: &mut egui::Ui) {
    let t = app.tokens;
    let small = |s: &str| RichText::new(s).size(11.5).color(t.text_dim);
    // (D — the System tab heads it "AI runtime".)
    let Some(host) = MlHost::global() else {
        ui.label(small("The AI runtime is not initialised in this session."));
        return;
    };
    let st = host.status();
    let bad = matches!(st.state, WorkerState::Unavailable(_) | WorkerState::Failed(_));
    let r = ui.label(RichText::new(st.summary()).color(if bad { t.danger } else { t.text }));
    app.auto.add("aiRuntime.status", r.rect, &st.summary());
    let rt = host.runtime();
    ui.label(small(&format!("Runtime folder: {}", rt.source.describe())));
    if let Some(m) = rt.models_dir() {
        ui.label(small(&format!("Models folder: {}", m.display())));
    }
    if let Some(h) = &st.hello {
        let vram = h.vram.as_ref().map(|v| format!(" · {:.1} of {:.1} GB video memory free", v.free as f64 / 1e9, v.total as f64 / 1e9)).unwrap_or_default();
        let ort = if h.ort.available {
            format!(" · ONNX Runtime {}{}", h.ort.version.as_deref().unwrap_or("?"), if h.ort.cuda { " (CUDA)" } else { " (CPU)" })
        } else {
            " · ONNX Runtime not loaded".to_string()
        };
        ui.label(small(&format!("{}{vram}{ort}", h.device)));
    }
    jobs_gpu(app, ui, &host);
    let check: RuntimeCheck = ui.data_mut(|d| d.get_temp(check_id())).unwrap_or_default();
    // (D — wrapped: the buttons fit a narrow panel.)
    ui.horizontal_wrapped(|ui| {
        let running = check.running.load(Ordering::SeqCst);
        let r = ui
            .add_enabled(!running, egui::Button::new(if running { "Checking…" } else { "Check runtime" }))
            .on_hover_text("Looks for the worker, the CUDA and ONNX Runtime libraries and the model folders, then checks the GPU, its video codecs and what each AI feature runs on");
        app.auto.add("aiRuntime.check", r.rect, "Check runtime");
        if r.clicked() {
            start_check(&host, &check, ui.ctx(), machine(app));
        }
        let mut log_button = |ui: &mut egui::Ui, id: &str, label: &str, path: &Path| {
            let r = ui.add_enabled(path.is_file(), egui::Button::new(label)).on_hover_text(path.to_string_lossy());
            app.auto.add(id, r.rect, label);
            if r.clicked() {
                open_file(path);
            }
        };
        log_button(ui, "aiRuntime.openLog", "Open Worker Log", &st.log);
        log_button(ui, "aiRuntime.openStderrLog", "Open Worker Errors", &st.stderr_log);
        if let Some(root) = rt.root.as_ref() {
            log_button(ui, "aiRuntime.openSetupLog", "Open Setup Log", &root.join("logs").join("setup.log"));
        }
    });
    folder_buttons(app, ui);
    if check.running.load(Ordering::SeqCst) {
        ui.ctx().request_repaint_after(std::time::Duration::from_millis(200));
    }
    if check.done.load(Ordering::SeqCst) {
        let lines = match check.lines.lock() {
            Ok(l) => l.clone(),
            Err(p) => p.into_inner().clone(),
        };
        let ok = check.ok.load(Ordering::SeqCst);
        let r = ui.label(RichText::new(if ok { "Check: the worker can start" } else { "Check: problems found" }).color(if ok { t.text } else { t.danger }));
        app.auto.add("aiRuntime.result", r.rect, &format!("{}\n{}", if ok { "ok" } else { "problems" }, lines.join("\n")));
        for l in &lines {
            ui.label(small(l));
        }
    }
    ui.data_mut(|d| d.insert_temp(check_id(), check));
    if !matches!(st.state, WorkerState::Ready) {
        ui.add_space(2.0);
        ui.label(small("To set up a PC without the repo, copy an AI runtime folder to %LOCALAPPDATA%\\Hollistic\\runtime and restart Hollistic, or choose it with Choose runtime folder…"));
    }
}

#[cfg(test)]
mod tests {
    use effectcraft_render::ai::GpuCard;
    use serde_json::json;

    use super::jobs_gpu_params;
    use crate::EffectcraftApp;

    /// The AI jobs GPU choices run `prefs.set`: a card is named by name and bus id,
    /// Automatic and Primary only clear them.
    #[test]
    fn the_jobs_gpu_choices_run_prefs_set() {
        let mut app = EffectcraftApp::new(effectcraft_engine::Session::default());
        let ctx = egui::Context::default();
        let card = GpuCard { name: "NVIDIA GeForce RTX 2080 Ti".into(), bus: "00000000:05:00.0".into(), ..GpuCard::default() };
        crate::menus::invoke(&mut app, &ctx, "prefs.set", jobs_gpu_params("card", Some(&card))).unwrap();
        let h = &app.session.prefs.hardware;
        assert_eq!(
            (h.ai_jobs_gpu.as_str(), h.ai_jobs_gpu_name.as_str(), h.ai_jobs_gpu_bus.as_str()),
            ("card", "NVIDIA GeForce RTX 2080 Ti", "00000000:05:00.0")
        );
        crate::menus::invoke(&mut app, &ctx, "prefs.set", jobs_gpu_params("primary", None)).unwrap();
        let h = &app.session.prefs.hardware;
        assert_eq!((h.ai_jobs_gpu.as_str(), h.ai_jobs_gpu_name.as_str(), h.ai_jobs_gpu_bus.as_str()), ("primary", "", ""));
        assert_eq!(jobs_gpu_params("auto", None), json!({"values": {"hardware.aiJobsGpu": "auto", "hardware.aiJobsGpuName": "", "hardware.aiJobsGpuBus": ""}}));
    }

    /// The combo shows a stored card that is no longer listed as what runs
    /// (Automatic), not as if it were chosen.
    #[test]
    fn a_stale_jobs_gpu_card_shows_automatic() {
        let mut h = effectcraft_engine::prefs::Hardware::default();
        let card = GpuCard { name: "NVIDIA GeForce RTX 2080 Ti".into(), bus: "00000000:05:00.0".into(), ..GpuCard::default() };
        let listed = effectcraft_render::ai::GpusView { listed: true, cards: vec![card.clone()], ..Default::default() };
        assert_eq!(super::jobs_gpu_shown(&h, &listed), "Automatic");
        (h.ai_jobs_gpu, h.ai_jobs_gpu_name, h.ai_jobs_gpu_bus) = ("card".into(), card.name.clone(), card.bus.clone());
        assert_eq!(super::jobs_gpu_shown(&h, &listed), "NVIDIA GeForce RTX 2080 Ti");
        h.ai_jobs_gpu_bus = "00000000:09:00.0".into();
        assert_eq!(super::jobs_gpu_shown(&h, &listed), "NVIDIA GeForce RTX 2080 Ti (not found: Automatic)");
        let unlisted = effectcraft_render::ai::GpusView::default();
        assert_eq!(super::jobs_gpu_shown(&h, &unlisted), "NVIDIA GeForce RTX 2080 Ti", "not listed yet: as stored");
        h.ai_jobs_gpu = "primary".into();
        assert_eq!(super::jobs_gpu_shown(&h, &listed), "Primary only");
    }
}

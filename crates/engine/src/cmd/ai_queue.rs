//! The AI queue and Free GPU Memory as commands: `ai.queue` (what the ML worker is
//! doing and what waits for it), `ai.cancelJob` (stop one of those jobs) and `ai.freeGpuMemory`
//! (unload every model the worker holds). The AI Engine panel's Status ▸ Queue and System ▸
//! Free GPU Memory run them, so agents and the command palette get the same things.
//!
//! And the query `ai.memory`: the worker's video-memory plan (budget, reserve, free,
//! what each loaded model holds) and its measured cost table (weights, load times, activation
//! peaks per frame size).
//!
//! The engine doesn't depend on the AI bridge: the worker is reached through the
//! [`effectcraft_render::ai::WorkerInfo`] slot that `effectcraft-aibridge` installs. Without one
//! (unit tests, a build without the AI runtime) `ai.queue` says `available: false` and the other
//! two fail. None of them edits the project, so none makes an undo step.

use std::time::Duration;

use effectcraft_render::ai::{AiFolder, MemoryView, QueueRow, QueueView, worker_info};
use serde_json::{Value, json};

use super::{CommandSpec, always, b_p, bad};
use crate::{EngineError, Result, Session, cmd, query};

/// The longest `ai.queue` waits for the worker (it answers at once).
const QUEUE_TIMEOUT: Duration = Duration::from_secs(5);

const NO_RUNTIME: &str = "The AI runtime is not initialised in this session.";

/// One job as the commands report it (camelCase; the running job's fields only when it has them).
fn row(r: &QueueRow) -> Value {
    let mut v = json!({"id": r.id, "label": r.label, "command": r.command, "class": r.class, "rank": r.rank, "waitedMs": r.waited_ms});
    if let Some(o) = v.as_object_mut() {
        if let Some(e) = r.elapsed_ms {
            o.insert("elapsedMs".into(), json!(e));
        }
        if let Some(f) = r.fraction {
            o.insert("fraction".into(), json!(f));
        }
        if let Some(m) = &r.message {
            o.insert("message".into(), json!(m));
        }
    }
    v
}

/// `ai.queue`'s answer for `view` (`None`: no AI runtime in this session).
fn shape(view: Option<&QueueView>) -> Value {
    let Some(v) = view else {
        return json!({
            "available": false,
            "scheduler": false,
            "unsupported": false,
            "running": null,
            "waiting": [],
            "hostWaiting": {"aiFrames": 0, "otherSteps": 0},
            "keptBy": [],
            "outer": null,
        });
    };
    json!({
        "available": true,
        "scheduler": v.scheduler,
        "unsupported": v.unsupported,
        "running": v.running.as_ref().map(row),
        "waiting": v.waiting.iter().map(row).collect::<Vec<_>>(),
        "hostWaiting": {"aiFrames": v.interp_waiting, "otherSteps": v.gate_waiting},
        "keptBy": v.kept_by,
        "outer": v.outer.as_ref().map(row),
    })
}

/// `ai.memory`'s answer for `view` (`None`: no AI runtime in this session).
fn memory_shape(view: Option<&MemoryView>) -> Value {
    let Some(v) = view else {
        return json!({"available": false, "running": false, "unsupported": false, "budget": null, "reserve": null, "free": null, "total": null,
            "loaded": [], "costs": [], "costsFile": null, "reserveWhy": null, "spill": null, "othersPeak": null, "oomRetries": 0,
            "lastOomRetry": null, "pins": [], "profile": null, "aiMemory": null, "overBudget": null});
    };
    let costs: Vec<Value> = v
        .costs
        .iter()
        .map(|c| {
            let peaks: Vec<Value> =
                c.peaks.iter().map(|p| json!({"bucket": p.bucket, "bytes": p.bytes, "runMs": p.run_ms, "runs": p.runs, "level": p.level})).collect();
            json!({"id": c.id, "weights": c.weights, "loadMs": c.load_ms, "resident": c.resident, "peaks": peaks})
        })
        .collect();
    json!({
        "available": true,
        "running": v.running,
        "unsupported": v.unsupported,
        "budget": v.budget,
        "reserve": v.reserve,
        "free": v.free,
        "total": v.total,
        "loaded": v.loaded.iter().map(|m| json!({"id": m.id, "cost": m.cost})).collect::<Vec<_>>(),
        "costs": costs,
        "costsFile": v.costs_file,
        "reserveWhy": v.reserve_why,
        "spill": v.spill,
        "othersPeak": v.others_peak,
        "oomRetries": v.oom_retries,
        "lastOomRetry": v.last_oom_retry.as_ref().map(|r| json!({"cmd": r.cmd, "level": r.level, "detail": r.detail, "ok": r.ok, "agoSecs": r.ago_secs})),
        "pins": v.pins.iter().map(|p| json!({"model": p.model, "reasons": p.reasons})).collect::<Vec<_>>(),
        // The worker's memory profile and the AI memory setting it follows.
        "profile": v.profile,
        "aiMemory": v.ai_memory,
        // The last job that planned more than the whole AI budget.
        "overBudget": v.over_budget,
    })
}

/// The ML worker's video-memory plan and measured cost table.
fn memory(_: &mut Session, _: &Value) -> Result<Value> {
    memory_answer()
}

fn memory_answer() -> Result<Value> {
    let Some(info) = worker_info() else { return Ok(memory_shape(None)) };
    let view = info.memory(QUEUE_TIMEOUT).map_err(EngineError::Other)?;
    Ok(memory_shape(Some(&view)))
}

fn queue(_: &mut Session, _: &Value) -> Result<Value> {
    queue_answer()
}

fn queue_answer() -> Result<Value> {
    let Some(info) = worker_info() else { return Ok(shape(None)) };
    let view = info.queue(QUEUE_TIMEOUT).map_err(EngineError::Other)?;
    Ok(shape(Some(&view)))
}

/// The commands that only ask the ML worker and wait for its answer (up to
/// 5 s for `ai.queue` / `ai.memory`, 10 s for an `unload` that waits on the device): their whole
/// work, which needs no session. The desktop's control channel runs them on a background thread
/// and replies from there, so a wedged worker doesn't freeze the window
/// (`effectcraft_ui_egui::control`); headless callers (CLI, scripts) run the commands as usual.
pub fn worker_call(id: &str) -> Option<fn() -> Result<Value>> {
    match id {
        "ai.queue" => Some(queue_answer),
        "ai.memory" => Some(memory_answer),
        "ai.freeGpuMemory" => Some(free_answer),
        _ => None,
    }
}

fn cancel_job(_: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "ai.cancelJob";
    let id = p.get("id").and_then(Value::as_u64).ok_or_else(|| bad(CMD, "needs id (a job's id from ai.queue)"))?;
    let info = worker_info().ok_or_else(|| EngineError::Other(NO_RUNTIME.into()))?;
    let sent = info.cancel_job(id).map_err(EngineError::Other)?;
    Ok(json!({"id": id, "sent": sent}))
}

/// `wait: false` (System ▸ Free GPU Memory, the command palette) unloads in
/// a background task (`{job, started}`; the task's result is the waited answer, and its toast says
/// what was freed): the worker's `unload` can wait on the device for seconds, and the UI thread
/// must not.
fn free_gpu_memory(s: &mut Session, p: &Value) -> Result<Value> {
    // The flow estimator's buffers kept on the app's GPU go too.
    effectcraft_effects::flow_lib::release();
    if b_p(p, "wait").unwrap_or(true) {
        return free_answer();
    }
    // Fail at once without a runtime, as the waited call does.
    worker_info().ok_or_else(|| EngineError::Other(NO_RUNTIME.into()))?;
    s.spawn_task(FREE_JOB, "Free GPU Memory", false, |_| {
        let v = free_answer().map_err(|e| e.to_string())?;
        Ok(Box::new(move |_: &mut Session| {
            let mut v = v;
            v["toast"] = json!(free_note(&v));
            Ok(v)
        }))
    })
}

/// The task kind of a background Free GPU Memory.
pub const FREE_JOB: &str = "freeGpuMemory";

/// What Free GPU Memory's answer `v` (`{unloaded}`) says to the user.
pub fn free_note(v: &Value) -> String {
    let gone: Vec<&str> = v.get("unloaded").and_then(Value::as_array).map(|u| u.iter().filter_map(Value::as_str).collect()).unwrap_or_default();
    if gone.is_empty() { "No model was loaded.".to_string() } else { format!("Freed the video memory of {}.", gone.join(", ")) }
}

fn free_answer() -> Result<Value> {
    let info = worker_info().ok_or_else(|| EngineError::Other(NO_RUNTIME.into()))?;
    let unloaded = info.free_gpu_memory().map_err(EngineError::Other)?;
    Ok(json!({"unloaded": unloaded}))
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        query!(
            "ai.queue",
            "AI Queue",
            "{} → {available, scheduler, unsupported, running: {id, label, command, class, rank, waitedMs, elapsedMs?, fraction?, message?}|null, waiting: [same, the next to run first], hostWaiting: {aiFrames, otherSteps}, keptBy: [who keeps the worker loaded], outer: {same as running}|null (the job paused while running runs inside it)}",
            queue
        ),
        cmd!(
            "ai.cancelJob",
            "Cancel AI Job",
            [],
            None,
            "{id (a job's id from ai.queue)} → {id, sent} — asks the ML worker to stop that job (its owner then sees it cancelled; an export's AI step stops the export)",
            always,
            cancel_job
        ),
        // `wait: false`: in a background task (the UI's way).
        cmd!(
            "ai.freeGpuMemory",
            "Free GPU Memory",
            [],
            None,
            "{wait?: bool (default true; false unloads in a background task, the UI's way)}",
            always,
            free_gpu_memory
        ),
        // A query (control channel, CLI, MCP; no menu row). Answer: {available,
        // running, unsupported, budget, reserve, free, total (bytes or null), loaded: [{id, cost}],
        // costs: [{id, weights, loadMs, resident, peaks: [{bucket, bytes, runMs, runs}]}], costsFile}.
        query!("ai.memory", "AI Memory", "{}", memory),
        // The AI Engine panel's System buttons (no menu row).
        cmd!(
            "ai.chooseRuntimeFolder",
            "Choose Runtime Folder",
            [],
            None,
            "{folder (an AI runtime folder: ort, cuda/bin)} → {folder, file} — writes runtime.json's root (and the folder's own ortDir / cudaBin) in the configuration folder, then restarts the ML worker host with it; the UI asks for the folder when it is missing",
            always,
            |s, p| choose_folder(s, p, "ai.chooseRuntimeFolder", AiFolder::Runtime)
        ),
        cmd!(
            "ai.chooseModelsFolder",
            "Choose Models Folder",
            [],
            None,
            "{folder} → {folder, file} — writes runtime.json's modelsDir in the configuration folder (a file with only settings stays settings-only), then restarts the ML worker host with it; the UI asks for the folder when it is missing",
            always,
            |s, p| choose_folder(s, p, "ai.chooseModelsFolder", AiFolder::Models)
        ),
        // The cards long AI jobs can run on.
        query!(
            "ai.gpus",
            "AI GPUs",
            "{} → {available (false until the first AI job of the session), setting: {mode (auto|primary|card), name, bus}, listed, cards: [{name, bus, uuid, vramTotal, computeCap, primary}], second: {same}|null (where long AI jobs go), state (why they stay on the primary card, or the second worker's state), running: [features on the second card now], splits: [the kinds one job of which may run on both cards at once]} — change it with prefs.set hardware.aiJobsGpu / hardware.aiJobsGpuName / hardware.aiJobsGpuBus",
            gpus
        ),
        // The hardware allowance (set through `prefs.set`, `hardware.*`).
        query!(
            "hardware.info",
            "Hardware Allowance",
            "{} → {facts: {ramTotal, cores, gpu, vramTotal, cuda, integrated, line}, setting: {preset, ramGb, vramGb, gpuPercent, cpuPercent}, allowance: {preset, ramGb, vramGb, vramPercent, gpuPercent, cpuPercent, summary, renderThreads, aiThreads, aiVramGb, editorVramGb}, cacheCapGb} — what this machine has, the Hardware Allowance setting (Settings ▸ Memory & CPU; change it with prefs.set hardware.preset / hardware.ramGb / hardware.vramGb / hardware.gpuPercent / hardware.cpuPercent) and what it resolves to here",
            hardware_info
        ),
    ]
}

/// `ai.chooseRuntimeFolder` / `ai.chooseModelsFolder` (Window ▸ AI Engine ▸ System):
/// `<config>/runtime.json` gets the folder, and the AI bridge starts its worker host again with it.
/// The UI asks for the folder when `folder` is missing.
fn choose_folder(s: &Session, p: &Value, cmd: &str, which: AiFolder) -> Result<Value> {
    // The ML worker loads DLLs from the runtime folder: a script chooses the
    // folders only with file access allowed (as it starts effect helpers).
    if s.running_for_script() && !s.prefs.scripting.allow_scripts_write_files {
        return Err(bad(
            cmd,
            "scripts can't choose the AI folders unless the setting Allow Scripts to Write Files and Access Network (`scripting.allowScriptsWriteFiles`) is on",
        ));
    }
    let folder = p.get("folder").and_then(Value::as_str).map(str::trim).filter(|f| !f.is_empty()).ok_or_else(|| bad(cmd, "needs folder (a folder path)"))?;
    let config =
        s.config.as_ref().and_then(|c| c.dir()).ok_or_else(|| EngineError::Other("There is no configuration folder to keep the AI folders in.".into()))?;
    let info = worker_info().ok_or_else(|| EngineError::Other(NO_RUNTIME.into()))?;
    let file = info.set_folder(&config, which, std::path::Path::new(folder)).map_err(EngineError::Other)?;
    Ok(json!({"folder": folder, "file": file.to_string_lossy()}))
}

/// One card as `ai.gpus` reports it.
fn card_shape(c: &effectcraft_render::ai::GpuCard) -> Value {
    json!({"name": c.name, "bus": c.bus, "uuid": c.uuid, "vramTotal": c.vram_total, "computeCap": c.compute_cap, "primary": c.primary})
}

/// `ai.gpus`: the NVIDIA cards, AI jobs GPU and where long AI jobs run now. Never
/// waits and never starts a worker (the card list is read once in the background).
fn gpus(s: &mut Session, _: &Value) -> Result<Value> {
    let h = &s.prefs.hardware;
    let setting = json!({"mode": h.ai_jobs_gpu, "name": h.ai_jobs_gpu_name, "bus": h.ai_jobs_gpu_bus});
    let Some(v) = worker_info().and_then(|i| i.gpus()) else {
        // Say why: the worker host (and its card list) starts with the first AI job.
        let state = "the AI runtime starts with the first AI job of this session; the cards are listed then";
        return Ok(json!({"available": false, "setting": setting, "listed": false, "cards": [], "second": null, "state": state, "running": [], "splits": []}));
    };
    Ok(json!({
        "available": true,
        "setting": setting,
        "listed": v.listed,
        "cards": v.cards.iter().map(card_shape).collect::<Vec<_>>(),
        "second": v.second.as_ref().map(card_shape),
        "state": v.state,
        "running": v.running,
        "splits": v.splits,
    }))
}

/// `hardware.info`.
fn hardware_info(s: &mut Session, _: &Value) -> Result<Value> {
    Ok(crate::hardware::info(s))
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

    use effectcraft_effects::flow_lib;
    use effectcraft_render::ai::{WorkerInfo, set_worker_info};

    use super::*;

    /// The CPU estimator (so other tests running meanwhile see no difference), counting the
    /// releases made on the test's own thread (other tests' sessions release it too).
    struct Counting(std::sync::atomic::AtomicUsize, std::thread::ThreadId);

    impl Counting {
        fn new() -> Arc<Counting> {
            Arc::new(Counting(std::sync::atomic::AtomicUsize::new(0), std::thread::current().id()))
        }
        fn count(&self) -> usize {
            self.0.load(std::sync::atomic::Ordering::SeqCst)
        }
    }

    impl flow_lib::Estimator for Counting {
        fn backend(&self) -> flow_lib::Backend {
            flow_lib::Backend::Cpu
        }
        fn good(&self, a: &effectcraft_raster::Image, b: &effectcraft_raster::Image) -> Option<(flow_lib::Field, flow_lib::Backend)> {
            flow_lib::CpuEstimator.good(a, b)
        }
        fn release(&self) {
            if std::thread::current().id() == self.1 {
                self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            }
        }
    }

    /// Free GPU Memory (even without a runtime) and the memory purges release what
    /// the flow estimator keeps on the GPU.
    #[test]
    fn free_gpu_memory_and_purge_release_the_flow_estimator() {
        let _turn = turn();
        let c = Counting::new();
        flow_lib::set_estimator(Some(c.clone()));
        let mut s = Session::default();
        let _ = s.execute("ai.freeGpuMemory", json!({}));
        let _ = s.execute("edit.purge", json!({"what": "memory"}));
        let _ = s.execute("edit.purge", json!({"what": "disk"}));
        flow_lib::set_estimator(None);
        assert_eq!(c.count(), 2, "Free GPU Memory and the memory purge, not the disk purge");
    }

    /// A project closing (new / open replaces it) and a changed Hardware
    /// Allowance VRAM limit release what the flow estimator keeps on the GPU; the same limit again
    /// and other settings don't.
    #[test]
    fn closing_a_project_and_a_new_vram_limit_release_the_flow_estimator() {
        let _turn = turn();
        let c = Counting::new();
        flow_lib::set_estimator(Some(c.clone()));
        let mut s = Session::default();
        s.prefs.hardware.preset = "custom".into();
        s.prefs.hardware.vram_gb = 6.0;
        crate::hardware::apply(&mut s);
        let first = c.count();
        crate::hardware::apply(&mut s);
        assert_eq!(c.count(), first, "the same limit");
        s.prefs.hardware.cpu_percent = 50;
        crate::hardware::apply(&mut s);
        assert_eq!(c.count(), first, "another setting");
        s.prefs.hardware.vram_gb = 8.0;
        crate::hardware::apply(&mut s);
        assert_eq!(c.count(), first + 1, "a new VRAM limit");
        s.replace_project(effectcraft_project::Project::default(), None);
        flow_lib::set_estimator(None);
        assert_eq!(c.count(), first + 2, "a new project");
    }

    /// The slot is process-wide: the tests that fill it take turns, and leave it empty.
    static TURN: Mutex<()> = Mutex::new(());

    struct Slot<'a>(#[allow(dead_code)] MutexGuard<'a, ()>);

    impl Drop for Slot<'_> {
        fn drop(&mut self) {
            set_worker_info(None);
        }
    }

    fn turn() -> Slot<'static> {
        Slot(TURN.lock().unwrap_or_else(PoisonError::into_inner))
    }

    /// A worker that answers a fixed view and records what it was asked.
    #[derive(Default)]
    struct Fake {
        view: QueueView,
        memory: MemoryView,
        fail_free: bool,
        cancelled: Mutex<Vec<u64>>,
        freed: Mutex<u32>,
        // `free_gpu_memory` waits for a message on this (a slow unload).
        hold: Mutex<Option<std::sync::mpsc::Receiver<()>>>,
        gpus: Option<effectcraft_render::ai::GpusView>,
    }

    impl WorkerInfo for Fake {
        fn queue_view(&self) -> Option<QueueView> {
            Some(self.view.clone())
        }

        fn queue(&self, _: Duration) -> std::result::Result<QueueView, String> {
            Ok(self.view.clone())
        }

        fn free_gpu_memory(&self) -> std::result::Result<Vec<String>, String> {
            *self.freed.lock().unwrap_or_else(PoisonError::into_inner) += 1;
            if let Some(rx) = self.hold.lock().unwrap_or_else(PoisonError::into_inner).take() {
                let _ = rx.recv();
            }
            if self.fail_free { Err("the worker stopped".into()) } else { Ok(vec!["compact-fp16".into(), "whisper-large-v3-turbo".into()]) }
        }

        fn cancel_job(&self, id: u64) -> std::result::Result<bool, String> {
            self.cancelled.lock().unwrap_or_else(PoisonError::into_inner).push(id);
            Ok(true)
        }

        fn memory(&self, _: Duration) -> std::result::Result<MemoryView, String> {
            Ok(self.memory.clone())
        }

        fn gpus(&self) -> Option<effectcraft_render::ai::GpusView> {
            self.gpus.clone()
        }
    }

    fn job(id: u64, label: &str, command: &str, class: &str) -> QueueRow {
        QueueRow { id, label: label.into(), command: command.into(), class: class.into(), ..QueueRow::default() }
    }

    fn install(fake: Fake) -> Arc<Fake> {
        let fake = Arc::new(fake);
        set_worker_info(Some(fake.clone()));
        fake
    }

    #[test]
    fn ai_queue_shapes_the_json_and_keeps_the_waiting_order() {
        let _turn = turn();
        let view = QueueView {
            running: Some(QueueRow {
                elapsed_ms: Some(41_200),
                fraction: Some(0.62),
                message: Some("Transcribing".into()),
                ..job(3, "Auto Captions", "recognise", "user")
            }),
            waiting: vec![
                QueueRow { rank: 0, waited_ms: 310, ..job(9, "AI frames", "interp", "viewer") },
                QueueRow { rank: 4, waited_ms: 8_800, ..job(7, "AI frames", "interp", "prefetch") },
                QueueRow { waited_ms: 12_000, ..job(5, "Speech recognition", "recognise", "user") },
            ],
            interp_waiting: 6,
            gate_waiting: 2,
            kept_by: vec!["Speech Studio".into()],
            scheduler: true,
            unsupported: false,
            outer: Some(QueueRow { elapsed_ms: Some(9_000), ..job(1, "Speech Studio", "speak", "user") }),
        };
        install(Fake { view, ..Fake::default() });
        let mut s = Session::default();
        let v = s.execute("ai.queue", json!({})).unwrap();
        assert_eq!(v["available"], json!(true));
        assert_eq!((v["scheduler"].clone(), v["unsupported"].clone()), (json!(true), json!(false)));
        assert_eq!(
            v["running"],
            json!({"id": 3, "label": "Auto Captions", "command": "recognise", "class": "user", "rank": 0, "waitedMs": 0, "elapsedMs": 41_200, "fraction": 0.62, "message": "Transcribing"})
        );
        let ids: Vec<u64> = v["waiting"].as_array().unwrap().iter().filter_map(|w| w["id"].as_u64()).collect();
        assert_eq!(ids, [9, 7, 5], "the worker's order is kept");
        assert_eq!(v["waiting"][0], json!({"id": 9, "label": "AI frames", "command": "interp", "class": "viewer", "rank": 0, "waitedMs": 310}));
        assert_eq!(
            (v["waiting"][1]["class"].clone(), v["waiting"][1]["rank"].clone(), v["waiting"][1]["waitedMs"].clone()),
            (json!("prefetch"), json!(4), json!(8_800))
        );
        assert!(v["waiting"][0].get("elapsedMs").is_none() && v["waiting"][0].get("fraction").is_none(), "only the running job has them");
        assert_eq!(v["hostWaiting"], json!({"aiFrames": 6, "otherSteps": 2}));
        assert_eq!(v["keptBy"], json!(["Speech Studio"]));
        // The job paused for the running one.
        assert_eq!((v["outer"]["id"].clone(), v["outer"]["label"].clone(), v["outer"]["elapsedMs"].clone()), (json!(1), json!("Speech Studio"), json!(9_000)));
        // An idle line: no running job, nothing waiting.
        install(Fake::default());
        let v = s.execute("ai.queue", json!({})).unwrap();
        assert_eq!((v["available"].clone(), v["running"].clone(), v["waiting"].clone()), (json!(true), Value::Null, json!([])));
        assert_eq!(v["outer"], Value::Null);
    }

    /// `ai.gpus` shapes the worker host's card view and the setting.
    #[test]
    fn ai_gpus_shapes_the_cards_and_the_setting() {
        use effectcraft_render::ai::{GpuCard, GpusView};
        let _turn = turn();
        let main = GpuCard {
            name: "NVIDIA GeForce RTX 5060 Ti".into(),
            bus: "00000000:01:00.0".into(),
            uuid: "GPU-a".into(),
            vram_total: 16 << 30,
            compute_cap: Some("12.0".into()),
            primary: true,
        };
        let other = GpuCard {
            name: "NVIDIA GeForce RTX 2080 Ti".into(),
            bus: "00000000:05:00.0".into(),
            uuid: "GPU-b".into(),
            vram_total: 11 << 30,
            compute_cap: Some("7.5".into()),
            primary: false,
        };
        let gpus = GpusView {
            listed: true,
            cards: vec![main, other.clone()],
            second: Some(other),
            state: "idle".into(),
            running: vec!["Auto Captions".into()],
            ..GpusView::default()
        };
        install(Fake { gpus: Some(gpus), ..Fake::default() });
        let mut s = Session::default();
        let v = s.execute("ai.gpus", json!({})).unwrap();
        assert_eq!(v["available"], json!(true));
        assert_eq!(v["setting"], json!({"mode": "auto", "name": "", "bus": ""}));
        assert_eq!(v["listed"], json!(true));
        assert_eq!(v["cards"].as_array().map(Vec::len), Some(2));
        assert_eq!(
            v["second"],
            json!({"name": "NVIDIA GeForce RTX 2080 Ti", "bus": "00000000:05:00.0", "uuid": "GPU-b", "vramTotal": 11u64 << 30, "computeCap": "7.5", "primary": false})
        );
        assert_eq!(v["cards"][0]["primary"], json!(true));
        assert_eq!((v["state"].clone(), v["running"].clone()), (json!("idle"), json!(["Auto Captions"])));
        // A worker host with one worker (the default method).
        install(Fake::default());
        let v = s.execute("ai.gpus", json!({})).unwrap();
        assert_eq!((v["available"].clone(), v["second"].clone()), (json!(false), json!(null)));
    }

    #[test]
    fn ai_queue_without_a_slot_says_it_is_not_available() {
        let _turn = turn();
        set_worker_info(None);
        let mut s = Session::default();
        let v = s.execute("ai.queue", json!({})).unwrap();
        assert_eq!(v["available"], json!(false));
        assert_eq!((v["running"].clone(), v["waiting"].clone(), v["keptBy"].clone()), (Value::Null, json!([]), json!([])));
        assert_eq!(v["hostWaiting"], json!({"aiFrames": 0, "otherSteps": 0}));
        // The other two have nothing to reach.
        let e = s.execute("ai.cancelJob", json!({"id": 7})).unwrap_err().to_string();
        assert!(e.contains("AI runtime"), "{e}");
        let e = s.execute("ai.freeGpuMemory", json!({})).unwrap_err().to_string();
        assert!(e.contains("AI runtime"), "{e}");
    }

    /// `ai.memory` shapes the worker's view as camelCase JSON; without a slot it
    /// says it isn't available; it makes no undo step.
    #[test]
    fn ai_memory_shapes_the_json() {
        use effectcraft_render::ai::{MemoryCost, MemoryModel, MemoryPeak};
        let _turn = turn();
        set_worker_info(None);
        let mut s = Session::default();
        let v = s.execute("ai.memory", json!({})).unwrap();
        assert_eq!((v["available"].clone(), v["loaded"].clone(), v["free"].clone()), (json!(false), json!([]), Value::Null));
        let memory = MemoryView {
            budget: Some(13_600_000_000),
            reserve: Some(2_400_000_000),
            free: Some(9_000_000_000),
            total: Some(16_000_000_000),
            loaded: vec![MemoryModel { id: "rife4.25-fp16".into(), cost: 2_100_000_000 }],
            costs: vec![MemoryCost {
                id: "rife4.25-fp16".into(),
                weights: 40_000_000,
                load_ms: 700,
                resident: 0,
                peaks: vec![MemoryPeak { bucket: "1080p".into(), bytes: 2_000_000_000, run_ms: 30, runs: 5, level: 0 }],
            }],
            costs_file: Some("C:/x/ml-costs.json".into()),
            running: true,
            unsupported: false,
            reserve_why: Some("budget 85 %".into()),
            spill: None,
            others_peak: Some(900_000_000),
            oom_retries: 1,
            last_oom_retry: Some(effectcraft_render::ai::OomRetryView {
                cmd: "upscale".into(),
                level: 1,
                detail: "1024 px tiles".into(),
                ok: true,
                ago_secs: 5,
            }),
            pins: vec![effectcraft_render::ai::PinView { model: "qwen3-tts-1.7b-base".into(), reasons: vec!["Speech Studio".into()] }],
            profile: Some("16 GB dedicated (CUDA)".into()),
            ai_memory: Some("automatic".into()),
            over_budget: Some("upscale plans 5.2 GB but this machine's AI budget is 3.2 GB".into()),
        };
        install(Fake { memory, ..Fake::default() });
        let steps = s.history.undo.len();
        let v = s.execute("ai.memory", json!({})).unwrap();
        assert_eq!((v["available"].clone(), v["running"].clone(), v["unsupported"].clone()), (json!(true), json!(true), json!(false)));
        assert_eq!(
            (v["budget"].clone(), v["reserve"].clone(), v["free"].clone(), v["total"].clone()),
            (json!(13_600_000_000u64), json!(2_400_000_000u64), json!(9_000_000_000u64), json!(16_000_000_000u64))
        );
        assert_eq!(v["loaded"], json!([{"id": "rife4.25-fp16", "cost": 2_100_000_000u64}]));
        assert_eq!(
            v["costs"],
            json!([{"id": "rife4.25-fp16", "weights": 40_000_000, "loadMs": 700, "resident": 0, "peaks": [{"bucket": "1080p", "bytes": 2_000_000_000u64, "runMs": 30, "runs": 5, "level": 0}]}])
        );
        assert_eq!(v["costsFile"], json!("C:/x/ml-costs.json"));
        assert_eq!((v["reserveWhy"].clone(), v["spill"].clone(), v["othersPeak"].clone()), (json!("budget 85 %"), Value::Null, json!(900_000_000u64)));
        assert_eq!(v["oomRetries"], json!(1));
        assert_eq!(v["lastOomRetry"], json!({"cmd": "upscale", "level": 1, "detail": "1024 px tiles", "ok": true, "agoSecs": 5}));
        assert_eq!(v["pins"], json!([{"model": "qwen3-tts-1.7b-base", "reasons": ["Speech Studio"]}]));
        assert_eq!((v["profile"].clone(), v["aiMemory"].clone()), (json!("16 GB dedicated (CUDA)"), json!("automatic")));
        assert_eq!(v["overBudget"], json!("upscale plans 5.2 GB but this machine's AI budget is 3.2 GB"));
        assert_eq!(s.history.undo.len(), steps);
        let spec = crate::commands::command_specs().iter().find(|c| c.id == "ai.memory").expect("ai.memory");
        assert!(spec.menu.is_empty() && !spec.journal && spec.params == "{}");
    }

    #[test]
    fn ai_queue_says_when_the_worker_is_too_old() {
        let _turn = turn();
        install(Fake { view: QueueView { unsupported: true, ..QueueView::default() }, ..Fake::default() });
        let v = Session::default().execute("ai.queue", json!({})).unwrap();
        assert_eq!((v["available"].clone(), v["unsupported"].clone(), v["scheduler"].clone()), (json!(true), json!(true), json!(false)));
    }

    #[test]
    fn ai_cancel_job_reaches_the_worker() {
        let _turn = turn();
        let fake = install(Fake::default());
        let mut s = Session::default();
        let r = s.execute("ai.cancelJob", json!({"id": 7})).unwrap();
        assert_eq!(r, json!({"id": 7, "sent": true}));
        assert_eq!(*fake.cancelled.lock().unwrap(), [7]);
        // No id: nothing is sent.
        let e = s.execute("ai.cancelJob", json!({})).unwrap_err().to_string();
        assert!(e.contains("needs id"), "{e}");
        let e = s.execute("ai.cancelJob", json!({"id": "seven"})).unwrap_err().to_string();
        assert!(e.contains("needs id"), "{e}");
        assert_eq!(*fake.cancelled.lock().unwrap(), [7]);
    }

    #[test]
    fn ai_free_gpu_memory_returns_what_was_unloaded() {
        let _turn = turn();
        let fake = install(Fake::default());
        let mut s = Session::default();
        let r = s.execute("ai.freeGpuMemory", json!({})).unwrap();
        assert_eq!(r, json!({"unloaded": ["compact-fp16", "whisper-large-v3-turbo"]}));
        assert_eq!(*fake.freed.lock().unwrap(), 1);
        // A worker that fails says so.
        install(Fake { fail_free: true, ..Fake::default() });
        let e = s.execute("ai.freeGpuMemory", json!({})).unwrap_err().to_string();
        assert_eq!(e, "the worker stopped");
    }

    #[test]
    fn the_ai_queue_commands_are_registered_and_leave_the_project_alone() {
        let _turn = turn();
        let spec = |id: &str| crate::commands::command_specs().iter().find(|c| c.id == id).unwrap_or_else(|| panic!("no {id}"));
        let queue = spec("ai.queue");
        assert!(queue.menu.is_empty() && !queue.journal && queue.params.starts_with("{}"), "{}", queue.params);
        let cancel = spec("ai.cancelJob");
        assert_eq!(super::super::accepted_params(cancel.params), Some(vec!["id".to_string()]));
        assert!(cancel.menu.is_empty() && cancel.shortcut.is_none());
        // The command palette lists a menu-less command with exactly `{}` params.
        let free = spec("ai.freeGpuMemory");
        // And `wait` (the UI's background unload): the palette lists it too.
        assert_eq!((free.label, free.menu.is_empty(), free.journal), ("Free GPU Memory", true, true));
        assert_eq!(super::super::accepted_params(free.params), Some(vec!["wait".to_string()]));
        for c in [queue, cancel, free] {
            assert!(super::super::accepted_params(c.params).is_some(), "{}", c.id);
        }
        // None of them makes an undo step.
        install(Fake::default());
        let mut s = Session::default();
        let steps = s.history.undo.len();
        s.execute("ai.queue", json!({})).unwrap();
        s.execute("ai.cancelJob", json!({"id": 1})).unwrap();
        s.execute("ai.freeGpuMemory", json!({})).unwrap();
        assert_eq!(s.history.undo.len(), steps);
    }

    /// `wait: false` (the UI's Free GPU Memory) answers at once while the
    /// worker is still unloading; the background task's record carries the answer and the note,
    /// or the worker's error.
    #[test]
    fn free_gpu_memory_without_waiting_runs_in_a_background_task() {
        let _turn = turn();
        let (tx, rx) = std::sync::mpsc::channel();
        let fake = install(Fake { hold: Mutex::new(Some(rx)), ..Fake::default() });
        let mut s = Session::default();
        // The unload is held: the command must not wait for it.
        let r = s.execute("ai.freeGpuMemory", json!({"wait": false})).unwrap();
        let job = r["job"].as_str().expect("a task").to_string();
        assert_eq!(r["started"], json!(true));
        assert!(s.jobs().iter().any(|j| j.id == job && j.running), "{:?}", s.jobs());
        tx.send(()).unwrap();
        s.wait_jobs();
        let rec = s.job_log.iter().find(|r| r.id == job).expect("the task's record");
        assert_eq!((rec.kind.as_str(), rec.status.as_str()), (FREE_JOB, "done"));
        assert_eq!(rec.result["unloaded"], json!(["compact-fp16", "whisper-large-v3-turbo"]));
        assert_eq!(rec.message, "Freed the video memory of compact-fp16, whisper-large-v3-turbo.");
        assert_eq!(*fake.freed.lock().unwrap(), 1);
        // A failing worker: the task fails with its error.
        install(Fake { fail_free: true, ..Fake::default() });
        let job = s.execute("ai.freeGpuMemory", json!({"wait": false})).unwrap()["job"].as_str().unwrap_or_default().to_string();
        s.wait_jobs();
        let rec = s.job_log.iter().find(|r| r.id == job).expect("the task's record");
        // In plain words (the worker's own text goes to the log).
        assert_eq!(
            (rec.status.as_str(), rec.message.as_str()),
            ("failed", "The AI helper stopped unexpectedly. Try again; if it keeps happening, restart Hollistic.")
        );
        // Without a runtime it fails at once, as the waited call does.
        set_worker_info(None);
        let e = s.execute("ai.freeGpuMemory", json!({"wait": false})).unwrap_err().to_string();
        assert!(e.contains("AI runtime"), "{e}");
        assert_eq!(free_note(&json!({"unloaded": []})), "No model was loaded.");
    }

    /// The worker questions run without a session (the control channel's
    /// background thread) and answer what the commands answer.
    #[test]
    fn worker_calls_answer_what_the_commands_answer() {
        let _turn = turn();
        install(Fake { view: QueueView { waiting: vec![job(4, "AI frames", "interp", "viewer")], ..QueueView::default() }, ..Fake::default() });
        let mut s = Session::default();
        for id in ["ai.queue", "ai.memory", "ai.freeGpuMemory"] {
            let call = worker_call(id).unwrap_or_else(|| panic!("{id}"));
            assert_eq!(call().unwrap(), s.execute(id, json!({})).unwrap(), "{id}");
        }
        assert!(worker_call("ai.cancelJob").is_none() && worker_call("layer.select").is_none());
    }
}

//! AI Add-ons ▸ Details for experts ▸ Memory's queue (it was Window ▸ AI Engine ▸ Status ▸ Queue): the running job and the waiting jobs show
//! as rows with their labels (`aiFrames.queue.running`, `aiFrames.queue.row.<n>`), Cancel on a
//! row runs `ai.cancelJob` for that job's id (`aiFrames.queue.cancel.<n>`, the running job is 0),
//! the host's side (`aiFrames.queue.host`, `aiFrames.queue.keptBy`) and the state lines ("No AI
//! jobs", "Not available in this worker version", "This worker runs jobs in arrival order") show
//! (egui_kittest, over a fake `WorkerInfo`). a long job paused for the running one
//! shows above it (`aiFrames.queue.outer`).

use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use effectcraft_engine::Session;
use effectcraft_engine::render::ai::{QueueRow, QueueView, WorkerInfo, set_worker_info};
use effectcraft_ui_egui::EffectcraftApp;
use egui::{Event, Modifiers, Pos2, Rect, pos2, vec2};
use egui_kittest::Harness;
use serde_json::json;

/// The worker info slot is process-wide: the tests take turns.
static TURN: crate::common::Turn = crate::common::Turn;

/// A worker that shows the view the test sets and records the jobs it was asked to cancel.
#[derive(Default)]
struct Fake {
    view: Mutex<Option<QueueView>>,
    cancelled: Mutex<Vec<u64>>,
    /// `queue` and `free_gpu_memory` wait for a message on this (a slow worker).
    hold: Mutex<Option<std::sync::mpsc::Receiver<()>>>,
}

impl Fake {
    fn show(&self, view: Option<QueueView>) {
        *self.view.lock().unwrap_or_else(PoisonError::into_inner) = view;
    }

    fn cancelled(&self) -> Vec<u64> {
        self.cancelled.lock().unwrap_or_else(PoisonError::into_inner).clone()
    }

    /// The next question waits until the sender sends.
    fn hold(&self) -> std::sync::mpsc::Sender<()> {
        let (tx, rx) = std::sync::mpsc::channel();
        *self.hold.lock().unwrap_or_else(PoisonError::into_inner) = Some(rx);
        tx
    }

    fn wait_if_held(&self) {
        let held = self.hold.lock().unwrap_or_else(PoisonError::into_inner).take();
        if let Some(rx) = held {
            let _ = rx.recv();
        }
    }
}

impl WorkerInfo for Fake {
    fn queue_view(&self) -> Option<QueueView> {
        self.view.lock().unwrap_or_else(PoisonError::into_inner).clone()
    }

    fn queue(&self, _: Duration) -> Result<QueueView, String> {
        self.wait_if_held();
        Ok(self.queue_view().unwrap_or_default())
    }

    fn free_gpu_memory(&self) -> Result<Vec<String>, String> {
        self.wait_if_held();
        Ok(vec!["compact-fp16".into()])
    }

    fn cancel_job(&self, id: u64) -> Result<bool, String> {
        self.cancelled.lock().unwrap_or_else(PoisonError::into_inner).push(id);
        Ok(true)
    }
}

/// Installs the fake for the test and removes it afterwards.
struct Installed<'a> {
    fake: Arc<Fake>,
    _turn: std::sync::MutexGuard<'a, ()>,
}

impl Drop for Installed<'_> {
    fn drop(&mut self) {
        set_worker_info(None);
    }
}

fn install() -> Installed<'static> {
    let turn = TURN.lock().unwrap_or_else(PoisonError::into_inner);
    let fake = Arc::new(Fake::default());
    set_worker_info(Some(fake.clone()));
    Installed { fake, _turn: turn }
}

fn job(id: u64, label: &str, command: &str, class: &str) -> QueueRow {
    QueueRow { id, label: label.into(), command: command.into(), class: class.into(), ..QueueRow::default() }
}

fn rect(h: &Harness<'_, EffectcraftApp>, id: &str) -> Rect {
    let e = h.state().auto.find(id).unwrap_or_else(|| panic!("no {id}")).clone();
    Rect::from_min_size(pos2(e.rect[0], e.rect[1]), vec2(e.rect[2], e.rect[3]))
}

fn label(h: &Harness<'_, EffectcraftApp>, id: &str) -> String {
    h.state().auto.find(id).map(|e| e.label.clone()).unwrap_or_default()
}

fn has(h: &Harness<'_, EffectcraftApp>, id: &str) -> bool {
    h.state().auto.find(id).is_some()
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
    let at = rect(h, id).center();
    click_at(h, at);
}

/// The app with AI Add-ons open on Details for experts (the window tall enough for every control).
fn harness(w: &Installed<'_>) -> Harness<'static, EffectcraftApp> {
    let mut s = Session::default();
    s.execute("project.setup", json!({"name": "AI", "width": 320, "height": 180, "frameRate": 30, "duration": 10})).unwrap();
    let mut h = Harness::builder().with_size(vec2(1200.0, 3200.0)).build_eframe(|_| EffectcraftApp::new(s));
    // The fake goes in again once the app is built: the app's start-up installs the real worker
    // info (`ai::install`, which includes the queue's).
    set_worker_info(Some(w.fake.clone()));
    h.run_steps(4);
    crate::common::open_ai_expert(&mut h);
    h
}

/// One running and two waiting jobs: rows with their labels, the host's side, and Cancel per row
/// reaching that job's id (the running job is 0, the waiting ones count from 1 in the order shown).
#[test]
fn the_queue_lists_the_running_and_waiting_jobs_and_cancels_one() {
    let w = install();
    w.fake.show(Some(QueueView {
        running: Some(QueueRow {
            elapsed_ms: Some(41_200),
            fraction: Some(0.62),
            message: Some("Transcribing".into()),
            ..job(3, "Auto Captions", "recognise", "user")
        }),
        waiting: vec![
            QueueRow { waited_ms: 8_800, ..job(9, "AI frames", "interp", "viewer") },
            QueueRow { waited_ms: 125_000, ..job(5, "Speech recognition", "recognise", "user") },
        ],
        interp_waiting: 2,
        gate_waiting: 1,
        kept_by: vec!["Speech Studio".into()],
        scheduler: true,
        unsupported: false,
        outer: None,
    }));
    let mut h = harness(&w);
    h.run_steps(3);
    assert_eq!(label(&h, "aiFrames.queue.running"), "Auto Captions · recognise · user · 62 % · 41 s");
    assert_eq!(label(&h, "aiFrames.queue.row.1"), "AI frames · viewer · waited 8 s");
    assert_eq!(label(&h, "aiFrames.queue.row.2"), "Speech recognition · user · waited 2 min 05 s");
    assert!(!has(&h, "aiFrames.queue.row.3") && !has(&h, "aiFrames.queue.cancel.3"));
    assert_eq!(label(&h, "aiFrames.queue.host"), "In Hollistic: 2 AI frames, 1 other AI step waiting");
    assert_eq!(label(&h, "aiFrames.queue.keptBy"), "Kept loaded by: Speech Studio");
    assert!(!has(&h, "aiFrames.queue.state") && !has(&h, "aiFrames.queue.order"), "a busy, scheduling worker has no state line");
    assert!(!has(&h, "aiFrames.queue.outer"), "nothing paused");
    // Cancel on the second waiting row stops that job (id 5), not the first.
    let undo = h.state().session.history.undo.len();
    click(&mut h, "aiFrames.queue.cancel.2");
    assert_eq!(w.fake.cancelled(), [5]);
    click(&mut h, "aiFrames.queue.cancel.1");
    click(&mut h, "aiFrames.queue.cancel.0");
    assert_eq!(w.fake.cancelled(), [5, 9, 3]);
    // The command left no undo step in the project.
    assert_eq!(h.state().session.history.undo.len(), undo);
}

/// Nothing to show, a worker too old for `queue`, and a worker that doesn't schedule: each says so.
#[test]
fn the_queue_says_when_there_is_nothing_or_the_worker_is_old() {
    let w = install();
    let mut h = harness(&w);
    // No worker running: the poll has nothing.
    h.run_steps(3);
    assert_eq!(label(&h, "aiFrames.queue.state"), "No AI jobs");
    assert!(!has(&h, "aiFrames.queue.running") && !has(&h, "aiFrames.queue.host") && !has(&h, "aiFrames.queue.keptBy"));
    // A worker with an empty line.
    w.fake.show(Some(QueueView { scheduler: true, ..QueueView::default() }));
    h.run_steps(3);
    assert_eq!(label(&h, "aiFrames.queue.state"), "No AI jobs");
    assert!(!has(&h, "aiFrames.queue.order"));
    // An old worker: it can't tell, whatever the host knows.
    w.fake.show(Some(QueueView { unsupported: true, interp_waiting: 4, ..QueueView::default() }));
    h.run_steps(3);
    assert_eq!(label(&h, "aiFrames.queue.state"), "Not available in this worker version");
    assert!(!has(&h, "aiFrames.queue.running") && !has(&h, "aiFrames.queue.order"));
    assert_eq!(label(&h, "aiFrames.queue.host"), "In Hollistic: 4 AI frames, 0 other AI steps waiting");
    // A worker that runs jobs in arrival order lists them and says so.
    w.fake.show(Some(QueueView { running: Some(job(1, "AI frames", "interp", "user")), scheduler: false, ..QueueView::default() }));
    h.run_steps(3);
    assert_eq!(label(&h, "aiFrames.queue.order"), "This worker runs jobs in arrival order");
    assert!(has(&h, "aiFrames.queue.running") && !has(&h, "aiFrames.queue.state"));
}

/// A long job paused at a checkpoint shows above the job running inside it, which
/// keeps its own row and Cancel.
#[test]
fn the_queue_shows_a_long_job_paused_for_the_running_one() {
    let w = install();
    w.fake.show(Some(QueueView {
        running: Some(QueueRow { elapsed_ms: Some(300), ..job(9, "AI upscaling", "upscale", "viewer") }),
        outer: Some(QueueRow { elapsed_ms: Some(41_000), fraction: Some(0.4), ..job(3, "Speech Studio", "speak", "user") }),
        scheduler: true,
        ..QueueView::default()
    }));
    let mut h = harness(&w);
    h.run_steps(3);
    assert_eq!(label(&h, "aiFrames.queue.outer"), "Speech Studio paused for AI upscaling");
    assert_eq!(label(&h, "aiFrames.queue.running"), "AI upscaling · upscale · viewer · 0 s");
    assert!(rect(&h, "aiFrames.queue.outer").min.y < rect(&h, "aiFrames.queue.running").min.y, "above the running row");
    click(&mut h, "aiFrames.queue.cancel.0");
    assert_eq!(w.fake.cancelled(), [9]);
    // Nothing paused any more: the line goes.
    w.fake.show(Some(QueueView { running: Some(job(3, "Speech Studio", "speak", "user")), scheduler: true, ..QueueView::default() }));
    h.run_steps(3);
    assert!(!has(&h, "aiFrames.queue.outer"));
}

/// A worker slow to answer doesn't hold the UI thread: `ai.queue` over the
/// control channel returns at once and a background thread sends the reply when the worker
/// answers (bad parameters are still refused at once); Free GPU Memory from the UI (menu
/// dispatcher, as the palette and the System tab's button run it) is a background task whose
/// answer the session picks up on a later frame.
#[test]
fn a_slow_worker_does_not_hold_the_ui_thread() {
    use effectcraft_ui_egui::control::{self, ControlRequest, Outcome};
    let w = install();
    let mut h = harness(&w);
    w.fake.show(Some(QueueView { waiting: vec![job(4, "AI frames", "interp", "viewer")], scheduler: true, ..QueueView::default() }));
    let ctx = h.ctx.clone();
    let release = w.fake.hold();
    let (req, reply) = ControlRequest::new("engine.execute", json!({"command": "ai.queue"}));
    assert!(matches!(control::handle(h.state_mut(), &ctx, &req, 0.0), Outcome::Detached), "ai.queue waited on the UI thread");
    assert!(reply.try_recv().is_err(), "answered before the worker did");
    release.send(()).unwrap_or_default();
    let v = reply.recv_timeout(Duration::from_secs(10)).expect("the background reply");
    assert_eq!((v["ok"].clone(), v["result"]["waiting"][0]["id"].clone()), (json!(true), json!(4)), "{v}");
    let (req, _reply) = ControlRequest::new("engine.execute", json!({"command": "ai.queue", "params": {"bogus": 1}}));
    match control::handle(h.state_mut(), &ctx, &req, 0.0) {
        Outcome::Done(v) => assert!(v["error"].as_str().is_some_and(|e| e.contains("bogus")), "{v}"),
        _ => panic!("bad parameters weren't refused at once"),
    }
    // Free GPU Memory from the UI: a task, answered while the worker still unloads.
    let release = w.fake.hold();
    let (req, _reply) = ControlRequest::new("ui.menu.invoke", json!({"id": "ai.freeGpuMemory"}));
    let job = match control::handle(h.state_mut(), &ctx, &req, 0.0) {
        Outcome::Done(v) => v["result"]["job"].as_str().unwrap_or_else(|| panic!("no task: {v}")).to_string(),
        _ => panic!("no immediate reply"),
    };
    assert!(h.state().session.tasks.iter().any(|t| format!("task:{}", t.id) == job));
    release.send(()).unwrap_or_default();
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    while !h.state().session.job_log.iter().any(|r| r.id == job) {
        assert!(std::time::Instant::now() < deadline, "the task never finished");
        h.step();
    }
    let rec = h.state().session.job_log.iter().find(|r| r.id == job).cloned().expect("record");
    assert_eq!((rec.status.as_str(), rec.message.as_str()), ("done", "Freed the video memory of compact-fp16."));
}

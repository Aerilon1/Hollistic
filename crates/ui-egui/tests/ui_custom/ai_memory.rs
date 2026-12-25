//! AI Add-ons ▸ Details for experts ▸ Memory (it was Window ▸ AI Engine ▸ System ▸ Memory): under the meter, the worker's reserve and
//! why (`aiMemory.reserve`), the measured costs (collapsed, `aiMemory.costs`, rows
//! `aiMemory.costs.row.<n>`), the last out-of-memory retry (`aiMemory.oomRetry`) and the
//! overcommit warning (`aiMemory.spill`), read through the worker info's polled `memory_view`
//! (egui_kittest, over a fake `WorkerInfo`). Without a worker only today's meter shows.
//! And the pinned models with who pins them (`aiMemory.pins`).

use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use effectcraft_engine::Session;
use effectcraft_engine::render::ai::{MemoryCost, MemoryPeak, MemoryView, OomRetryView, PinView, QueueView, WorkerInfo, set_worker_info};
use effectcraft_ui_egui::EffectcraftApp;
use egui::{Event, Modifiers, Pos2, Rect, pos2, vec2};
use egui_kittest::Harness;
use serde_json::json;

/// The worker info slot is process-wide: the tests take turns.
static TURN: crate::common::Turn = crate::common::Turn;

/// A worker whose memory view is what the test sets.
#[derive(Default)]
struct Fake {
    memory: Mutex<Option<MemoryView>>,
}

impl Fake {
    fn show(&self, view: Option<MemoryView>) {
        *self.memory.lock().unwrap_or_else(PoisonError::into_inner) = view;
    }
}

impl WorkerInfo for Fake {
    fn queue_view(&self) -> Option<QueueView> {
        None
    }

    fn queue(&self, _: Duration) -> Result<QueueView, String> {
        Ok(QueueView::default())
    }

    fn free_gpu_memory(&self) -> Result<Vec<String>, String> {
        Ok(vec![])
    }

    fn cancel_job(&self, _: u64) -> Result<bool, String> {
        Ok(false)
    }

    fn memory(&self, _: Duration) -> Result<MemoryView, String> {
        Ok(self.memory_view().unwrap_or_default())
    }

    fn memory_view(&self) -> Option<MemoryView> {
        self.memory.lock().unwrap_or_else(PoisonError::into_inner).clone()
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
fn harness(info: Option<Arc<Fake>>) -> Harness<'static, EffectcraftApp> {
    let mut s = Session::default();
    s.execute("project.setup", json!({"name": "AI", "width": 320, "height": 180, "frameRate": 30, "duration": 10})).unwrap();
    let mut h = Harness::builder().with_size(vec2(1200.0, 3200.0)).build_eframe(|_| EffectcraftApp::new(s));
    // The test's worker info goes in again once the app is built: the app's start-up installs the
    // real one (`ai::install`, which includes the worker info).
    set_worker_info(info.map(|f| f as Arc<dyn WorkerInfo>));
    h.run_steps(4);
    crate::common::open_ai_expert(&mut h);
    h
}

/// A running worker that keeps 3.4 GB free for the editor, measured two sizes of one upscaler,
/// retried one frame in tiles two minutes ago and keeps Speech Studio's model pinned.
fn measured() -> MemoryView {
    MemoryView {
        budget: Some(13_600_000_000),
        reserve: Some(3_400_000_000),
        reserve_why: Some("editor peak 3.1 GB".into()),
        free: Some(9_000_000_000),
        total: Some(16_000_000_000),
        costs: vec![MemoryCost {
            id: "compact-fp16".into(),
            weights: 100_000_000,
            load_ms: 300,
            resident: 0,
            peaks: vec![
                MemoryPeak { bucket: "1080p".into(), bytes: 1_200_000_000, run_ms: 40, runs: 9, level: 0 },
                MemoryPeak { bucket: "2160p".into(), bytes: 2_100_000_000, run_ms: 412, runs: 3, level: 2 },
            ],
        }],
        running: true,
        others_peak: Some(3_100_000_000),
        oom_retries: 1,
        last_oom_retry: Some(OomRetryView { cmd: "upscale".into(), level: 2, detail: "512 px tiles".into(), ok: true, ago_secs: 125 }),
        pins: vec![PinView { model: "qwen3-tts-1.7b-base".into(), reasons: vec!["Speech Studio".into()] }],
        ..MemoryView::default()
    }
}

/// The reserve line and the last retry show under the meter; the measured costs are collapsed
/// and, opened, list one row per model and size.
#[test]
fn the_memory_section_shows_the_reserve_the_costs_and_the_last_retry() {
    let w = install();
    w.fake.show(Some(measured()));
    let mut h = harness(Some(w.fake.clone()));
    h.run_steps(3);
    assert!(has(&h, "aiMemory.meter"), "today's meter stays");
    assert_eq!(label(&h, "aiMemory.reserve"), "Reserve: 3.4 GB (editor peak 3.1 GB)");
    // The pinned model under the reserve line.
    assert_eq!(label(&h, "aiMemory.pins"), "Pinned: qwen3-tts-1.7b-base (Speech Studio)");
    assert!(rect(&h, "aiMemory.pins").top() >= rect(&h, "aiMemory.reserve").bottom(), "under the reserve line");
    assert_eq!(label(&h, "aiMemory.oomRetry"), "Last retry: upscale at 512 px tiles (2 min ago)");
    assert_eq!(label(&h, "aiMemory.costs"), "Measured costs (2)");
    assert!(!has(&h, "aiMemory.costs.row.1"), "collapsed at first");
    assert!(!has(&h, "aiMemory.spill"), "no spill, no warning");
    click(&mut h, "aiMemory.costs");
    assert_eq!(label(&h, "aiMemory.costs.row.1"), "compact-fp16 · 1080p · weights 0.1 GB · peak 1.2 GB · 40 ms");
    assert_eq!(label(&h, "aiMemory.costs.row.2"), "compact-fp16 · 2160p · weights 0.1 GB · peak 2.1 GB · 412 ms · retry level 2");
    assert!(!has(&h, "aiMemory.costs.row.3"));
}

/// While the worker reports a spill, its warning shows; once cleared, it goes.
#[test]
fn a_spill_shows_its_warning() {
    let w = install();
    let line = "GPU memory is overcommitted: depth-v2-small ran 7.2× slower";
    w.fake.show(Some(MemoryView { spill: Some(line.into()), ..measured() }));
    let mut h = harness(Some(w.fake.clone()));
    h.run_steps(3);
    assert_eq!(label(&h, "aiMemory.spill"), line);
    // Nothing pinned says so.
    w.fake.show(Some(MemoryView { pins: vec![], ..measured() }));
    h.run_steps(3);
    assert_eq!(label(&h, "aiMemory.pins"), "Nothing pinned");
    w.fake.show(Some(measured()));
    h.run_steps(3);
    assert!(!has(&h, "aiMemory.spill"));
}

/// No worker running (or one too old to answer `memory`): only today's meter, none of the new lines.
#[test]
fn without_a_worker_only_the_meter_shows() {
    let w = install();
    let mut h = harness(Some(w.fake.clone()));
    h.run_steps(3);
    let none = |h: &Harness<'_, EffectcraftApp>| {
        ["aiMemory.reserve", "aiMemory.costs", "aiMemory.oomRetry", "aiMemory.spill", "aiMemory.pins"].iter().all(|id| !has(h, id))
    };
    assert!(has(&h, "aiMemory.meter") && has(&h, "aiMemory.loaded") && has(&h, "aiMemory.free"));
    assert!(none(&h));
    w.fake.show(Some(MemoryView { running: false, ..measured() }));
    h.run_steps(3);
    assert!(none(&h), "a view of a worker that isn't running shows nothing");
    w.fake.show(Some(MemoryView { running: true, unsupported: true, ..MemoryView::default() }));
    h.run_steps(3);
    assert!(none(&h), "an old worker shows nothing");
    // No worker info at all (still holding the turn).
    set_worker_info(None);
    let mut h = harness(None);
    h.run_steps(3);
    assert!(has(&h, "aiMemory.meter") && none(&h), "no worker info at all");
    drop(w);
}

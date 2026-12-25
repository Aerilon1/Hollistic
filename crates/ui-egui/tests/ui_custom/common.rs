//! What the modules of this binary share. The modules used to be 45 test binaries
//! (one process each), so each file's own lock was enough; now they run in one process, and tests
//! of different modules run side by side unless they take the same turn. Several wgpu devices
//! rendering at once crashed a test process now and then (and deadlocked it under load), and the
//! process-wide state some tests set (the ML worker host, the depth estimator, the audio meter,
//! the interface language) can't be shared by two tests at once.
//!
//! A test that renders (`h.render()`, `.wgpu()`, the GPU compositor) or changes process-wide
//! state takes `let _turn = crate::common::turn();` as its first line. A module that already had
//! a lock of its own keeps its name for it (`TURN`, `HOST`, `render_turn()`, `serial()`), and that
//! name now resolves to this turn.

use std::sync::{LockResult, Mutex, MutexGuard, PoisonError};

static TURN: Mutex<()> = Mutex::new(());

/// Wait for the turn and hold it until the guard drops. A test that panicked while holding it
/// doesn't block the others (poison-tolerant).
pub fn turn() -> MutexGuard<'static, ()> {
    let turn = TURN.lock().unwrap_or_else(PoisonError::into_inner);
    fresh();
    turn
}

/// A test starts as the first test of a fresh process did when each file was its own binary: no
/// AI processor, depth estimator, matter, detector, interpolator, Auto-model snapshot or worker
/// info installed (`effectcraft_aibridge::install` by an earlier test in this process would
/// leave its Auto snapshot, "Mono Large isn't installed", in the depth tests' way).
fn fresh() {
    stop_propagations();
    wait_orphan_tasks();
    effectcraft_aibridge::uninstall();
    // And the worker allowance `two_render_threads` (`prefs_changed` ->
    // `hardware::apply`) sets: Automatic, as in a fresh process.
    effectcraft_engine::render::ai::set_worker_allowance(effectcraft_engine::render::ai::WorkerAllowance::default());
    // And the app's re-key watchers (process-wide) have seen what there is
    // now: an earlier test's last Remove Background mask (its pick decode ends just before this turn)
    // was re-keyed by this test's app up to 250 ms late, inside a depth test's window.
    effectcraft_ui_egui::panels::ai_panel::forget_seen();
}

/// No Remove Background propagation of an earlier test runs on into this one: a test that
/// ends (or fails) while its `cutout.pick` propagation runs drops its session, not the job (it
/// holds its own model), and every mask the job stores moves the process-wide cutout epoch, which
/// re-keys every app's frames (`custom_fx_ui::watch_cutout` bumps the revision). The depth tests'
/// "no render loop" windows then saw a re-render nobody asked for (integration 41's gate). Stops
/// every running propagation and waits for it to end (at most 60 s). and for
/// the background decodes of an earlier test's pick (`cutout.auto` once its detector answered, a
/// viewer click: `vapor_cutout::a_ui_main_subject_pick_…` left one that moved the epoch inside a
/// depth test's window). What doesn't end by then is named on stderr.
fn stop_propagations() {
    use effectcraft_engine::{commands::cutout::decoding, cutout_job::stop_layer};
    let t0 = std::time::Instant::now();
    while stop_layer(None) + decoding() > 0 {
        if t0.elapsed() >= std::time::Duration::from_secs(60) {
            eprintln!("ui_custom: an earlier test's Remove Background work didn't end within 60 s ({} propagations, {} decodes)", stop_layer(None), decoding());
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
}

/// No background task of an earlier test's session runs on into this one: its
/// session dropped it (the test ended) and cancelled it, but its work may not have seen the stop
/// yet (`cutout.refineEdges`, `layer.flowRetimeAnalyse`, `depth.scanShots` move process-wide epochs
/// the app's watchers re-key for). Waits for them (at most 60 s; what doesn't end is named).
fn wait_orphan_tasks() {
    use effectcraft_engine::test_support::orphan_tasks;
    let t0 = std::time::Instant::now();
    while orphan_tasks() > 0 {
        if t0.elapsed() >= std::time::Duration::from_secs(60) {
            eprintln!("ui_custom: {} background tasks of an earlier test didn't end within 60 s", orphan_tasks());
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
}

/// Two preview render threads (Hardware Allowance ▸ Custom, CPU 10 %) instead of
/// one per core, for a test that renders a comp 8K wide. An 8K blurred frame at Full takes several
/// 530 MB buffers; sixteen frame threads rendering ahead at once peaked at 9-15 GB of committed
/// memory in one test (measured), and under load the allocation failed and took the whole binary
/// down (`memory allocation of 530841600 bytes failed`, exit 0xc0000409). The Full frame still
/// takes seconds: it outlasts the click. Call it on the session before the app is built.
pub fn two_render_threads(s: &mut effectcraft_engine::Session) {
    s.prefs.set("hardware.preset", serde_json::json!("custom")).unwrap();
    s.prefs.set("hardware.cpuPercent", serde_json::json!(10)).unwrap();
    s.prefs_changed();
}

/// The turn under a `Mutex`-like name, for a module whose tests lock their own static
/// (`static TURN: Turn = Turn;` then `TURN.lock()...`): the bodies stay as they were.
pub struct Turn;

impl Turn {
    pub fn lock(&self) -> LockResult<MutexGuard<'static, ()>> {
        let turn = TURN.lock();
        fresh();
        turn
    }
}

/// The old `DockNode` queries the tests used, on upstream's craft-ui
/// workspace (`dock::WorkspaceExt` and `Action`s underneath).
pub trait DockTest {
    /// The panel is open, docked or floating.
    fn contains(&self, p: effectcraft_ui_egui::dock::PanelKind) -> bool;
    /// Bring the panel to the front of its tab group.
    fn activate(&mut self, p: effectcraft_ui_egui::dock::PanelKind) -> bool;
    /// The old fork layouts stacked Effects & Presets above the Properties frame and the tests
    /// collapsed it for room; it has a frame of its own now, so there is nothing to collapse.
    fn toggle_stacked(&mut self, p: effectcraft_ui_egui::dock::PanelKind) -> bool;
    /// Where the panel sits in the docked tree: `a` / `b` for each split's first / second side.
    fn path_of(&self, p: effectcraft_ui_egui::dock::PanelKind) -> Option<String>;
}

impl DockTest for effectcraft_ui_egui::dock::Workspace {
    fn contains(&self, p: effectcraft_ui_egui::dock::PanelKind) -> bool {
        effectcraft_ui_egui::dock::WorkspaceExt::is_open(self, p)
    }
    fn activate(&mut self, p: effectcraft_ui_egui::dock::PanelKind) -> bool {
        self.apply(craft_ui::docking::Action::Activate { panel: p }, effectcraft_ui_egui::dock::permissions).is_ok()
    }
    // The tests only ever collapse a frame the default layout shows open (Effects &
    // Presets), so "toggle" closes its accordion entry.
    fn toggle_stacked(&mut self, p: effectcraft_ui_egui::dock::PanelKind) -> bool {
        self.apply(craft_ui::docking::Action::SetStackOpen { panel: p, open: false }, effectcraft_ui_egui::dock::permissions).is_ok()
    }
    fn path_of(&self, p: effectcraft_ui_egui::dock::PanelKind) -> Option<String> {
        use craft_ui::docking::Node;
        fn rec(n: &Node<effectcraft_ui_egui::dock::PanelKind>, p: effectcraft_ui_egui::dock::PanelKind, path: &str) -> Option<String> {
            match n {
                Node::Split { first, second, .. } => rec(first, p, &format!("{path}a")).or_else(|| rec(second, p, &format!("{path}b"))),
                Node::Tabs { panels, .. } => panels.contains(&p).then(|| path.to_string()),
                Node::Stack { entries } => entries.iter().any(|e| e.panel == p).then(|| path.to_string()),
                Node::Dock { columns, .. } => {
                    columns.iter().enumerate().find_map(|(i, c)| format!("{c:?}").contains(&format!("{p:?}")).then(|| format!("{path}d{i}")))
                }
                _ => None,
            }
        }
        rec(self.layout.root.as_ref()?, p, "")
    }
}

/// AI Add-ons open on Details for experts, unfolded (where the AI Engine panel's
/// controls are now): any dialog the start-up opened is closed first.
pub fn open_ai_expert(h: &mut egui_kittest::Harness<'_, effectcraft_ui_egui::EffectcraftApp>) {
    h.state_mut().dialog = None;
    h.run_steps(2);
    effectcraft_ui_egui::panels::addons::open_expert(h.state_mut());
    h.run_steps(4);
}

/// Scroll the AI Add-ons dialog (its list) until automation id `id` is inside the dialog, so
/// a click reaches it (Details for experts is taller than most windows).
pub fn reveal_in_addons(h: &mut egui_kittest::Harness<'_, effectcraft_ui_egui::EffectcraftApp>, id: &str) {
    let rect_of = |h: &egui_kittest::Harness<'_, effectcraft_ui_egui::EffectcraftApp>, id: &str| {
        h.state().auto.find(id).map(|e| egui::Rect::from_min_size(egui::pos2(e.rect[0], e.rect[1]), egui::vec2(e.rect[2], e.rect[3])))
    };
    for _ in 0..80 {
        let (Some(dialog), Some(r)) = (rect_of(h, "addons.dialog"), rect_of(h, id)) else { return };
        // The list ends above the footer's buttons.
        let room = egui::Rect::from_min_max(dialog.min, egui::pos2(dialog.max.x, dialog.max.y - 60.0));
        if room.contains_rect(r) || r == rect_of(h, "addons.expert").unwrap_or(egui::Rect::NOTHING) {
            return;
        }
        let dy = if r.center().y > room.center().y { -200.0 } else { 200.0 };
        h.event(egui::Event::PointerMoved(room.center()));
        h.event(egui::Event::MouseWheel {
            unit: egui::MouseWheelUnit::Point,
            delta: egui::vec2(0.0, dy),
            modifiers: egui::Modifiers::NONE,
            phase: egui::TouchPhase::Move,
            source: egui::MouseWheelSource::Wheel,
        });
        h.run_steps(2);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Two threads never hold the turn at once, whichever way they take it.
    #[test]
    fn two_threads_never_hold_the_turn_at_once() {
        static HOLDERS: AtomicUsize = AtomicUsize::new(0);
        static MOST: AtomicUsize = AtomicUsize::new(0);
        let threads: Vec<_> = (0..6)
            .map(|i| {
                std::thread::spawn(move || {
                    for _ in 0..5 {
                        let _turn = if i % 2 == 0 { super::turn() } else { super::Turn.lock().unwrap_or_else(std::sync::PoisonError::into_inner) };
                        let now = HOLDERS.fetch_add(1, Ordering::SeqCst) + 1;
                        MOST.fetch_max(now, Ordering::SeqCst);
                        std::thread::sleep(std::time::Duration::from_millis(2));
                        HOLDERS.fetch_sub(1, Ordering::SeqCst);
                    }
                })
            })
            .collect();
        for t in threads {
            t.join().expect("a turn thread panicked");
        }
        assert_eq!(MOST.load(Ordering::SeqCst), 1, "at most one holder at a time");
    }

    /// `two_render_threads` sets the process-wide worker allowance (CPU 10 %: few
    /// worker threads); the next test's turn starts from the default again.
    #[test]
    fn a_turn_starts_with_the_default_worker_allowance() {
        use effectcraft_engine::render::ai::{WorkerAllowance, worker_allowance};
        {
            let _turn = super::turn();
            let mut s = effectcraft_engine::Session::default();
            super::two_render_threads(&mut s);
            assert_ne!(worker_allowance(), WorkerAllowance::default(), "the helper limits the worker");
        }
        let _turn = super::turn();
        assert_eq!(worker_allowance(), WorkerAllowance::default());
    }

    /// A Remove Background mask stored as a turn ends (a leftover pick decode
    /// landing, right after that test's app re-keyed for another mask) isn't re-keyed by the next
    /// turn's app: the cutout watcher's throttle (250 ms between re-keys, process-wide) deferred it
    /// into that app's first second, where the depth tests' "no render loop" windows saw it.
    #[test]
    fn a_mask_stored_as_a_turn_ends_is_not_re_keyed_by_the_next_app() {
        use effectcraft_engine::render::cutout_store::forget_masks;
        let app = || egui_kittest::Harness::builder().build_eframe(|_| effectcraft_ui_egui::EffectcraftApp::new(effectcraft_engine::Session::default()));
        {
            let _turn = super::turn();
            let mut h = app();
            h.step();
            forget_masks([]);
            let (before, t0) = (h.state().session.revision, std::time::Instant::now());
            while h.state().session.revision == before && t0.elapsed() < std::time::Duration::from_secs(2) {
                h.step();
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            assert!(h.state().session.revision > before, "a mask that landed re-keys the app");
            forget_masks([]); // the leftover decode's mask, as the test ends
        }
        let _turn = super::turn();
        let mut h = app();
        h.step();
        let revision = h.state().session.revision;
        let t0 = std::time::Instant::now();
        while t0.elapsed() < std::time::Duration::from_millis(400) {
            h.step();
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert_eq!(h.state().session.revision, revision, "nothing re-keyed the new app");
    }

    /// A test that panics while holding the turn doesn't stop the next one from taking it.
    #[test]
    fn a_panic_while_holding_the_turn_does_not_block_the_next_test() {
        let _ = std::thread::spawn(|| {
            let _turn = super::turn();
            panic!("a rendering test failed while holding the turn");
        })
        .join();
        drop(super::turn());
    }

    /// Every test of this binary that renders, installs a process-wide AI
    /// slot, uses an AI effect (which renders through those slots) or plays audio (the preview
    /// meter, `audio.meter`, is process-wide) takes a turn in its own body
    /// (directly, or through a module helper that returns one). A source scan: a call made only
    /// inside a helper isn't seen.
    #[test]
    fn every_test_that_renders_or_sets_process_wide_state_takes_the_turn() {
        const RISKY: &[&str] = &[
            ".render()",
            "set_estimator(Some",
            "set_detector(Some",
            "set_processor(Some",
            "set_worker_info(Some",
            "set_matter(Some",
            "set_restorer(Some",
            "set_interpolator(Some",
            "aibridge::install",
            "MlHost::reinstall",
            "set_ai_device(Some",
            "set_editor_vram(",
            "ai_depth_fx",
            "env::set_var",
            "set_current_dir",
            "AudioPlayback::start",
            "audio_device = Some",
        ];
        const TURNS: &[&str] = &["turn()", "TURN.lock()", "HOST.lock()", "serial()", "sequence_harness(", "job_harness(", "rec_harness(", "= install();"];
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/ui_custom");
        let mut missing = vec![];
        let mut scanned = 0;
        for entry in std::fs::read_dir(&dir).expect("tests/ui_custom") {
            let path = entry.expect("a file").path();
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or_default().to_string();
            if !name.ends_with(".rs") || name == "common.rs" || name == "main.rs" {
                continue;
            }
            let src = std::fs::read_to_string(&path).expect("a module").replace("\r\n", "\n");
            for (at, _) in src.match_indices("#[test]") {
                let rest = &src[at..];
                let body = &rest[..rest.find("\n}\n").unwrap_or(rest.len())];
                scanned += 1;
                let risky: Vec<&str> = RISKY.iter().copied().filter(|r| body.contains(r)).collect();
                if !risky.is_empty() && !TURNS.iter().any(|t| body.contains(t)) {
                    let test = body.split("fn ").nth(1).and_then(|f| f.split('(').next()).unwrap_or("?");
                    missing.push(format!("{name}: {test} {risky:?}"));
                }
            }
        }
        assert!(scanned > 300, "only {scanned} tests found under {}", dir.display());
        assert!(missing.is_empty(), "tests without the turn: {missing:#?}");
    }
}

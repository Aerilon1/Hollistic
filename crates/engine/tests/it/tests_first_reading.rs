//! The first memory reading starts at launch and applies the tick it lands: an
//! 8 GB machine stopped running on the 31 GB defaults (the configured cache budgets, an 8 GiB
//! frame budget) for the first minute. Before it lands the frame budget is the cautious one on a
//! machine known to be small (the last session's reading), today's default elsewhere.

use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use effectcraft_engine::Session;
use effectcraft_engine::config::{ConfigStore, MemoryConfig};
use effectcraft_engine::hardware::{CAUTIOUS_LIMIT, MACHINE_RAM_ENTRY, remembered_ram, starts_cautious};
use effectcraft_engine::render::frame_budget::{DEFAULT_LIMIT, global};
use effectcraft_engine::sysinfo::SysMemory;

const GIB: u64 = 1 << 30;
const MAIN_PC: u64 = 33_409_265_664; // 31.1 GiB

/// The tests here set the process's frame ledger: one at a time.
static TURN: Mutex<()> = Mutex::new(());

fn wait_for(what: &str, done: impl Fn() -> bool) {
    let t0 = Instant::now();
    while !done() {
        assert!(t0.elapsed() < Duration::from_secs(10), "{what}");
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// A session whose settings store remembers `ram` (none: the first launch).
fn session(ram: Option<u64>) -> (Session, Arc<MemoryConfig>) {
    let config = Arc::new(MemoryConfig::default());
    if let Some(t) = ram {
        config.write(MACHINE_RAM_ENTRY, &format!("{{\"ramTotal\": {t}}}")).expect("memory store");
    }
    let config_store: Arc<dyn ConfigStore> = config.clone();
    (Session { config: Some(config_store), ..Session::default() }, config)
}

#[test]
fn the_first_reading_applies_within_one_tick_and_the_limit_is_cautious_until_then() {
    let _turn = TURN.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let (mut s, config) = session(Some(8 * GIB));
    let eight = SysMemory { total: 8 * GIB, available: 3 * GIB };
    let (go, wait) = mpsc::channel::<()>();
    // The injected reader answers when told (the real one starts PowerShell: about a second).
    s.start_memory_reading_with(move || {
        let _ = wait.recv();
        Some(eight)
    });
    let configured = s.prefs.cache_budgets(None);
    assert_eq!(global().limit(), CAUTIOUS_LIMIT, "no reading yet: the cautious frame limit, not {DEFAULT_LIMIT}");
    assert!(!s.first_memory_reading_landed());
    assert_eq!(s.sys_memory, None);

    go.send(()).expect("the reader waits");
    wait_for("the injected reading lands", || s.first_memory_reading_landed());
    let b = s.memory_tick();
    assert_eq!(s.sys_memory, Some(eight), "taken the tick it landed");
    assert!(!s.first_memory_reading_landed(), "applied");
    assert_eq!(b, s.prefs.cache_budgets(Some(eight)));
    let (sum, was) = (b.layer + b.media + b.preview, configured.layer + configured.media + configured.preview);
    assert!(sum < was, "the caches follow the 8 GB machine: {sum} < {was}");
    let limit = global().limit();
    assert!(limit < CAUTIOUS_LIMIT, "the frame limit follows the reading: {limit}");
    assert_eq!(remembered_ram(Some(&*config)), Some(8 * GIB), "kept for the next launch");
    global().set_limit(DEFAULT_LIMIT);
    effectcraft_engine::hardware::apply_ram_budgets(None);
}

/// A first launch (before any reading was remembered) keeps
/// today's default limit until its reading: a 2 GiB limit there sized an export or a `--control`
/// script started in the launch's first seconds for 2 GiB (5 renders of a 4K frame, not 16).
/// Its first reading is remembered, so the next launch knows the machine.
#[test]
fn a_big_or_unknown_machine_keeps_the_default_limit_until_its_reading() {
    let _turn = TURN.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    for remembered in [Some(MAIN_PC), None] {
        global().set_limit(DEFAULT_LIMIT);
        let (mut s, config) = session(remembered);
        let main = SysMemory { total: MAIN_PC, available: 20 * GIB };
        let (go, wait) = mpsc::channel::<()>();
        s.start_memory_reading_with(move || {
            let _ = wait.recv();
            Some(main)
        });
        assert_eq!(global().limit(), DEFAULT_LIMIT, "{remembered:?}: today's limit before the reading");
        go.send(()).expect("the reader waits");
        wait_for("the injected reading lands", || s.first_memory_reading_landed());
        s.memory_tick();
        assert_eq!(remembered_ram(Some(&*config)), Some(MAIN_PC), "{remembered:?}: remembered");
    }
    global().set_limit(DEFAULT_LIMIT);
    effectcraft_engine::hardware::apply_ram_budgets(None);
    // The rule: below 24 GB, emulated or remembered (the emulation wins).
    assert!(starts_cautious(None, Some(16 * GIB)));
    assert!(starts_cautious(Some(8 * GIB), Some(MAIN_PC)));
    assert!(!starts_cautious(None, Some(24 * GIB)));
    assert!(!starts_cautious(None, Some(MAIN_PC)));
    assert!(!starts_cautious(None, None));
    assert!(!starts_cautious(None, Some(0)));
}

/// A session that never started a reading (tests, headless sessions) keeps today's numbers and
/// never reports one landing.
#[test]
fn a_session_without_a_reading_keeps_todays_numbers() {
    let s = Session::default();
    assert!(!s.first_memory_reading_landed());
    assert_eq!(s.sys_memory, None);
    assert_eq!(s.memory_watch.latest(), None);
}

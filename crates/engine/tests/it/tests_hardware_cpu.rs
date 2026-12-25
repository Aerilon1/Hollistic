//! On 12 logical threads or fewer the preview frame pool keeps a whole physical core
//! for the UI and the audio feeder; 16 threads keep today's pool.

use std::time::{Duration, Instant};

use effectcraft_engine::hardware::{automatic_threads, render_reserve, render_reserve_now, render_reserve_pending};

/// Automatic's frame pool keeps a whole physical core free on 12 threads or fewer.
#[test]
fn playback_keeps_a_whole_core_on_small_machines() {
    let threads = |logical: usize, physical: Option<usize>| automatic_threads(logical, render_reserve(logical, physical));
    assert_eq!(threads(16, Some(8)), 16, "16 threads: today's pool");
    assert_eq!(threads(12, Some(6)), 10, "6 cores / 12 threads");
    assert_eq!(threads(8, Some(4)), 6, "4 cores / 8 threads");
    assert_eq!(threads(6, Some(6)), 5, "no hyperthreading: one thread");
    assert_eq!(threads(12, None), 12, "physical cores unknown: today's");
    assert_eq!(threads(2, Some(1)), 2, "never below two");
    assert_eq!(threads(64, Some(32)), 16);
    assert_eq!(render_reserve_now(16), 0, "16 threads never ask the system");
    assert!(!render_reserve_pending(16), "16 threads never wait for the read");
}

/// The reserve never waits for the physical-core read (about a second of
/// PowerShell, on the UI thread at launch): at once today's pool, the reserve once the read lands.
#[test]
fn the_core_reserve_never_waits_for_the_physical_core_read() {
    let t = Instant::now();
    let first = render_reserve_now(12);
    assert!(t.elapsed() < Duration::from_millis(300), "waited {:?} (reserve {first})", t.elapsed());
    let deadline = Instant::now() + Duration::from_secs(60);
    while render_reserve_pending(12) {
        assert!(Instant::now() < deadline, "the physical-core read never landed");
        std::thread::sleep(Duration::from_millis(20));
    }
    assert_eq!(render_reserve_now(12), render_reserve(12, effectcraft_ml_protocol::emulate::physical_cores()));
}

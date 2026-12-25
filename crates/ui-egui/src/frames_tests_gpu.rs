//! One headless device for the frames tests that render on the GPU.
//!
//! Each of the five used to create a `Gpu::headless()` of its own (an instance, a device and the
//! compositor's 266 kernel pipelines: 1-3 s with the driver's shader cache warm, 14-30 s cold)
//! beside the rest of the lib, and drop it at its end; some full-lib runs never came back from
//! one. They now share one device, created once and never dropped, and take turns: a test holds
//! the turn for its whole body and starts from a reset device (no uploads, kept viewer textures
//! or staging buffers, no injected failures, no Auto history).

use std::io::Write as _;
use std::sync::mpsc::RecvTimeoutError;
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::Duration;

use effectcraft_engine::render::Accelerator;
use effectcraft_gpu::Gpu;

static SHARED: OnceLock<Result<Option<Gpu>, String>> = OnceLock::new();
static TURN: Mutex<()> = Mutex::new(());

/// Tooling — how long a GPU test waits for one device step (creating a device, a submit to
/// idle) before it fails: a contended GPU takes seconds (a cold kernel cache up to 30 s), a stuck
/// driver call forever (integration 65: the lib went silent for the gate's 10 minutes).
pub(crate) const GPU_WAIT: Duration = Duration::from_secs(120);

/// Tooling — fail a GPU test with `message`: on the real stderr at once (libtest prints
/// a test's captured output only once its thread ends, which a stuck driver can keep from
/// happening), then as the test's panic.
pub(crate) fn gpu_wait_failed(message: &str) -> ! {
    let _ = writeln!(std::io::stderr(), "GPU test failed: {message}");
    panic!("{message}");
}

/// Tooling — `f` (a driver call that may never return) on a thread of its own, waited
/// for at most `limit`; the error says what did not finish.
pub(crate) fn within<T: Send + 'static>(what: &str, limit: Duration, f: impl FnOnce() -> T + Send + 'static) -> Result<T, String> {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(f());
    });
    rx.recv_timeout(limit).map_err(|e| match e {
        RecvTimeoutError::Timeout => format!("{what} did not finish within {limit:?} (a contended or stuck GPU driver)"),
        RecvTimeoutError::Disconnected => format!("{what} panicked"),
    })
}

/// The shared device (a clone: one device for every clone) and the turn to hold while using it;
/// `None` without a usable adapter (the test skips).
pub(super) fn shared_gpu() -> Option<(Gpu, MutexGuard<'static, ()>)> {
    // A test that failed while holding the turn poisons it; the device is reset below anyway.
    let turn = TURN.lock().unwrap_or_else(PoisonError::into_inner);
    // Tooling — a bounded wait; a creation that timed out fails every later test at once.
    let g = match SHARED.get_or_init(|| within("creating the shared headless GPU device", GPU_WAIT, Gpu::headless)) {
        Ok(g) => g.clone()?,
        Err(e) => gpu_wait_failed(e),
    };
    assert!(g.context().check_health().is_ok(), "an earlier frames test lost the shared GPU device");
    g.context().clear_uploads();
    g.fail_next_scoped_calls(0);
    if let Some(auto) = g.auto_pick() {
        auto.reset();
    }
    Some((g, turn))
}

/// tooling (integration 65): a driver call that never returns fails after the limit with what
/// it was doing; one that returns, or panics, is told apart.
#[test]
fn a_gpu_step_that_never_returns_fails_after_the_limit() {
    let start = std::time::Instant::now();
    let stuck = within("creating a device", Duration::from_millis(200), || std::thread::sleep(Duration::from_secs(30)));
    assert_eq!(stuck, Err("creating a device did not finish within 200ms (a contended or stuck GPU driver)".to_string()));
    assert!(start.elapsed() < Duration::from_secs(5), "waited {:?}", start.elapsed());
    assert_eq!(within("a quick step", GPU_WAIT, || 7), Ok(7));
    assert_eq!(within("a failing step", GPU_WAIT, || -> u8 { panic!("driver error") }), Err("a failing step panicked".to_string()));
}

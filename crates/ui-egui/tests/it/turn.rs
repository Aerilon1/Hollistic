//! One turn for every test of this binary that creates a wgpu device (kittest's
//! `.wgpu()` / `h.render()` / `wgpu_setup`, or the app's GPU compositor / GPU storage). Several
//! devices rendering at once in one test process crashed it now and then and, under load,
//! deadlocked it (every rendering test parked, ~0 CPU, until killed). Such a test takes
//! `let _turn = crate::turn::turn();` as its first line; a new upstream rendering test gets the
//! line at the next merge.

//!
//! Upstream added its own device gate (`crate::gpu_test::lock`, re-entered by
//! `render_serialized`). Two locks let a test holding one wait for the other while another test
//! held the other and waited for the first: the turn is now that gate, one lock for both.

use std::sync::LockResult;

use crate::gpu_test::Guard;

/// Wait for the turn and hold it until the guard drops. A test that panicked while holding it
/// doesn't block the others (poison-tolerant); a thread that holds it already takes it again.
pub(crate) fn turn() -> Guard {
    crate::gpu_test::lock()
}

/// The turn under a `Mutex`-like name, for a module whose upstream code locks its own static
/// (`ui_web_job_gpu`'s `GPU_LOCK.lock()`): the static becomes a `Turn` and the bodies stay as
/// upstream wrote them.
pub(crate) struct Turn;

impl Turn {
    pub(crate) fn lock(&self) -> LockResult<Guard> {
        Ok(crate::gpu_test::lock())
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
}

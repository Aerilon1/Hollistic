//! Cancel stops a running model.
//!
//! A cancelled job used to stop only at its next checkpoint: an ONNX Runtime run in flight
//! finished first (minutes for a Large depth frame spilled out of video memory), holding the GPU.
//! Now every model run registers what can stop it ([`Stop`]: its `RunOptions`, whose `terminate`
//! makes ONNX Runtime return early) under the job it runs for, and [`Engine::cancel`] /
//! [`Engine::cancel_all`] (and so "input closed") stop the job's runs at once. The run then
//! returns [`super::JobError::Cancelled`] ([`Live::stopped`]), never a model error, and the
//! session stays usable (each run has options of its own, so nothing stays terminated).
//!
//! The job a thread works for is a thread-local set around [`super::Engine::run`] and
//! [`super::Engine::run_job`] (a nested job's run sets its own and gives the outer one back).
//! Runs are matched by the job's cancel flag (its address), not its id, so two engines (tests)
//! never stop each other's runs.

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use super::lock;

/// What stops one model run early.
pub trait Stop: Send + Sync {
    fn stop(&self);
}

impl Stop for ort::session::RunOptions {
    fn stop(&self) {
        if let Err(e) = self.terminate() {
            log::warn!("terminating a model run: {e}");
        }
    }
}

/// A registered run: its key, its job's cancel flag, what stops it, whether it was stopped.
type Entry = (u64, Arc<AtomicBool>, Arc<dyn Stop>, Arc<AtomicBool>);

static RUNS: Mutex<Vec<Entry>> = Mutex::new(Vec::new());
static NEXT: AtomicU64 = AtomicU64::new(1);

thread_local! {
    /// The cancel flag of the job this thread runs now.
    static JOB: RefCell<Option<Arc<AtomicBool>>> = const { RefCell::new(None) };
}

/// Run `f` as the work of the job whose cancel flag is `cancel` (the previous job back after).
pub(crate) fn scoped<R>(cancel: &Arc<AtomicBool>, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<Arc<AtomicBool>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            let prev = self.0.take();
            JOB.with(|j| *j.borrow_mut() = prev);
        }
    }
    let prev = JOB.with(|j| j.borrow_mut().replace(cancel.clone()));
    let _restore = Restore(prev);
    f()
}

/// A run registered by [`begin`]: unregistered when dropped.
pub(crate) struct Live {
    key: Option<u64>,
    stopped: Arc<AtomicBool>,
}

impl Live {
    /// The run was stopped because its job was cancelled (its error is a cancel, not the model's).
    pub(crate) fn stopped(&self) -> bool {
        self.stopped.load(Ordering::SeqCst)
    }
}

impl Drop for Live {
    fn drop(&mut self) {
        if let Some(k) = self.key {
            lock(&RUNS).retain(|e| e.0 != k);
        }
    }
}

/// Register a run that `stop` ends, under this thread's job (none outside a job: nothing can stop
/// it, as before). A job cancelled already stops it at once.
pub(crate) fn begin(stop: Arc<dyn Stop>) -> Live {
    let stopped = Arc::new(AtomicBool::new(false));
    let Some(cancel) = JOB.with(|j| j.borrow().clone()) else { return Live { key: None, stopped } };
    let key = NEXT.fetch_add(1, Ordering::SeqCst);
    lock(&RUNS).push((key, cancel.clone(), stop.clone(), stopped.clone()));
    if cancel.load(Ordering::SeqCst) {
        stopped.store(true, Ordering::SeqCst);
        stop.stop();
    }
    Live { key: Some(key), stopped }
}

/// Stop the runs of the job whose cancel flag is `cancel` (it is set already).
pub(crate) fn stop_job(cancel: &Arc<AtomicBool>) {
    let runs: Vec<(Arc<dyn Stop>, Arc<AtomicBool>)> = lock(&RUNS).iter().filter(|e| Arc::ptr_eq(&e.1, cancel)).map(|e| (e.2.clone(), e.3.clone())).collect();
    for (stop, stopped) in runs {
        if !stopped.swap(true, Ordering::SeqCst) {
            log::info!("stopping a running model (its job was cancelled)");
            stop.stop();
        }
    }
}

/// The runs registered now for the job whose cancel flag is `cancel` (tests).
#[cfg(test)]
pub(crate) fn live_runs_of(cancel: &Arc<AtomicBool>) -> usize {
    lock(&RUNS).iter().filter(|e| Arc::ptr_eq(&e.1, cancel)).count()
}

//! Preemption at checkpoints: a long model job pauses at a safe point between its
//! steps ([`super::Job::checkpoint`]) and the queued jobs of a strictly higher class run first,
//! nested inside it on the same (main) thread, before it carries on.
//!
//! - **Who nests:** a queued job whose **base** class (as sent; aging only orders the line) is
//!   strictly higher than the paused job's ([`crate::sched::Queue::take_higher`]), whose command
//!   has a [`crate::plan::Plan`] (the frame models: `interp`, `upscale`, `restore`, `depth`,
//!   `segment`, `detect`; also `flow`, the cutout commands, `matteRefine`,
//!   `separate` with `htdemucs`, `enhance`, `inpaint`) and that fits the memory guard below. One level: a nested job's own
//!   checkpoints only check cancel.
//! - **Memory guard:** the models a candidate would load that aren't loaded (its plan's `need`)
//!   must fit in the free video memory plus what idle models outside every job's frame give back,
//!   less the reserve. A paused job's models are never unloaded for a nested one: its frame stays
//!   on the stack ([`Engine::run`]), and [`Engine::model`] / the clean-up after each job protect
//!   every frame. A candidate that doesn't fit stays queued for the next checkpoint or the end.
//!   A job whose arena shrinks between its runs says what they take back
//!   ([`Engine::set_held_back`]): the free memory at a checkpoint isn't all free.
//! - **Fair share:** one checkpoint starts no new nested job once [`YIELD_BUDGET`] has passed,
//!   so the long job always takes at least one more step.
//! - **Model locks:** a checkpoint taken while this thread holds a model's lock
//!   ([`ModelGuard`]) nests nothing (a nested job wanting that model would deadlock): it logs an
//!   error once per job and counts it ([`Engine::lock_violations`]). The one exception is
//!   [`super::JobHandle::checkpoint_holding`], which nests only other families' jobs.
//! - **Cancel:** a paused job that is cancelled starts no further nested job and returns
//!   `Err(Cancelled)` as soon as the current nested one ends.
//! - While paused, the job gets a heartbeat every few seconds ([`crate::sched::PAUSED`]).

use std::cell::Cell;
use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use effectcraft_ml_protocol::{Command, Family, JobId};

use super::{Engine, Job, JobError, lock};

/// How long one checkpoint lets nested jobs start (decision D-S7): once spent, the long job takes
/// its next step before anything else nests.
pub const YIELD_BUDGET: Duration = Duration::from_millis(1500);

/// What runs a model job: [`Engine::run`], or a stand-in a test sets ([`Engine::set_runner`]).
pub type Runner = Arc<dyn Fn(&Engine, &Job, Command) + Send + Sync>;

thread_local! {
    /// Model locks this thread holds now.
    static HELD: Cell<usize> = const { Cell::new(0) };
}

/// The model locks this thread holds now ([`ModelGuard`]s alive).
pub(crate) fn held() -> usize {
    HELD.with(Cell::get)
}

/// A model's lock (an ONNX session, the Qwen3 model), counted while held: a checkpoint taken
/// while one is held nests nothing (see the module docs). A poisoned lock is taken anyway.
pub(crate) struct ModelGuard<'a, T> {
    guard: MutexGuard<'a, T>,
}

impl<'a, T> ModelGuard<'a, T> {
    pub(crate) fn lock(m: &'a Mutex<T>) -> ModelGuard<'a, T> {
        let guard = m.lock().unwrap_or_else(PoisonError::into_inner);
        HELD.with(|h| h.set(h.get().saturating_add(1)));
        ModelGuard { guard }
    }
}

impl<T> Deref for ModelGuard<'_, T> {
    type Target = T;

    fn deref(&self) -> &T {
        &self.guard
    }
}

impl<T> DerefMut for ModelGuard<'_, T> {
    fn deref_mut(&mut self) -> &mut T {
        &mut self.guard
    }
}

impl<T> Drop for ModelGuard<'_, T> {
    fn drop(&mut self) {
        HELD.with(|h| h.set(h.get().saturating_sub(1)));
    }
}

/// Ends a nested run however it ends: the paused job is the running one again.
struct Nested<'a>(&'a Engine);

impl Drop for Nested<'_> {
    fn drop(&mut self) {
        self.0.nesting.fetch_sub(1, Ordering::SeqCst);
        self.0.sched.end_nested();
    }
}

impl Engine {
    /// Give this engine's jobs a way back to it, so their checkpoints can run nested jobs. The
    /// worker calls it once before serving; without it a checkpoint is a plain cancel check.
    pub fn attach(self: &Arc<Self>) {
        let _ = self.me.set(Arc::downgrade(self));
    }

    /// Checkpoints taken while a model lock was held (a bug in the job: they nested nothing).
    pub fn lock_violations(&self) -> u64 {
        self.violations.load(Ordering::SeqCst)
    }

    /// Run model jobs with `runner` instead of [`Engine::run`] (the worker's tests).
    pub fn set_runner(&self, runner: Runner) {
        *lock(&self.runner) = Some(runner);
    }

    /// Run model job `job` (the queue's or a nested one) with the runner.
    pub fn run_job(&self, job: &Job, cmd: Command) {
        let runner = lock(&self.runner).clone();
        // The job's model runs register under it, so its cancel stops them.
        super::inflight::scoped(&job.cancel, || match runner {
            Some(r) => r(self, job, cmd),
            None => self.run(job, cmd),
        })
    }

    /// A checkpoint of job `id` (see the module docs); `holding`: the family whose model lock the
    /// caller holds on purpose ([`super::JobHandle::checkpoint_holding`]).
    pub(crate) fn yield_at(&self, id: JobId, cancel: &AtomicBool, holding: Option<Family>) -> Result<(), JobError> {
        let cancelled = || cancel.load(Ordering::SeqCst);
        if cancelled() {
            return Err(JobError::Cancelled);
        }
        // One level: a nested job's checkpoints only check cancel.
        if self.nesting.load(Ordering::SeqCst) > 0 {
            return Ok(());
        }
        if holding.is_none() && held() > 0 {
            self.violation(id);
            return Ok(());
        }
        if !self.sched.preempt_waiting() {
            return Ok(());
        }
        // Only the model lane's running job pauses (not a transfer, not a job run directly).
        let Some((running, class)) = self.sched.running_job() else { return Ok(()) };
        if running != id {
            return Ok(());
        }
        let start = Instant::now();
        let mut ran = 0usize;
        while !cancelled() && start.elapsed() < YIELD_BUDGET {
            let room = self.room_for_nested();
            let Some((job, cmd)) = self.sched.take_higher(class, Instant::now(), |c| self.admits(c, holding, room)) else { break };
            log::info!("job {id} pauses for job {} ({})", job.id, cmd.name());
            self.nesting.fetch_add(1, Ordering::SeqCst);
            let _nested = Nested(self);
            self.run_job(&job, cmd);
            ran += 1;
        }
        if ran > 0 {
            log::info!("job {id} carries on after {ran} nested job(s) ({} ms)", start.elapsed().as_millis());
        }
        if cancelled() { Err(JobError::Cancelled) } else { Ok(()) }
    }

    fn violation(&self, id: JobId) {
        let n = self.violations.fetch_add(1, Ordering::SeqCst).saturating_add(1);
        let mut last = lock(&self.last_violator);
        if *last != Some(id) {
            *last = Some(id);
            log::error!(
                "job {id} reached a checkpoint holding a model lock: nothing nests there ({n} such checkpoint(s) so far; a checkpoint belongs where no model lock is held)"
            );
        }
    }

    /// The video memory the running job's next runs will take back, beyond what it holds
    /// now: no nested job may count on it. (Its caller, Generative Fill's window, is gone: tests only.)
    #[cfg(test)]
    pub(crate) fn set_held_back(&self, bytes: u64) {
        self.held_back.store(bytes, Ordering::SeqCst);
    }

    /// Would a checkpoint of job `id` run a queued job now? (What [`Self::yield_at`] would
    /// take, not taken.)
    pub(crate) fn would_nest(&self, id: JobId, holding: Option<Family>) -> bool {
        if self.nesting.load(Ordering::SeqCst) > 0 || !self.sched.preempt_waiting() {
            return false;
        }
        let Some((running, class)) = self.sched.running_job() else { return false };
        if running != id {
            return false;
        }
        let room = self.room_for_nested();
        self.sched.has_higher(class, Instant::now(), |c| self.admits(c, holding, room))
    }

    /// Whether `cmd` may run nested now: a command with a plan, not of the family whose model
    /// lock is held, whose models not loaded yet fit in `room` (`None`: no GPU to watch).
    fn admits(&self, cmd: &Command, holding: Option<Family>, room: Option<u64>) -> bool {
        if holding.is_some_and(|f| cmd.family() == f) {
            return false;
        }
        let Some(plan) = crate::plan::plan(self, cmd) else { return false };
        room.is_none_or(|r| plan.need <= r)
    }

    /// The video memory a nested job may take: what is free, plus what the idle models outside
    /// every job's frame would give back, less the reserve. `None` without a GPU.
    /// Without CUDA, the RAM it may take ([`Engine::ram_room`]) instead of no guard.
    pub(crate) fn room_for_nested(&self) -> Option<u64> {
        let protect = self.framed_models();
        // A pinned model never goes for room either.
        let pinned = self.pinned();
        let reclaim: u64 = lock(&self.models)
            .iter()
            .filter(|(id, m)| !protect.contains(id) && !pinned.contains(id) && Arc::strong_count(&m.model) == 1)
            .map(|(_, m)| m.cost)
            .fold(0, u64::saturating_add);
        let Some(v) = (self.vram)() else { return self.ram_room(reclaim) };
        // The reserve with the editor's share.
        let reserve = self.reserve(v.total);
        Some(v.free.saturating_add(reclaim).saturating_sub(reserve).saturating_sub(self.held_back.load(Ordering::SeqCst)))
    }

    /// Every model a running or paused model job asked for (every frame).
    pub(crate) fn framed_models(&self) -> Vec<String> {
        lock(&self.job_models).iter().flatten().cloned().collect()
    }

    /// The models the paused jobs asked for (every frame but the top one: at the top level,
    /// none, so a job's own loads make room as before).
    pub(crate) fn paused_models(&self) -> Vec<String> {
        let frames = lock(&self.job_models);
        let below = frames.len().saturating_sub(1);
        frames.iter().take(below).flatten().cloned().collect()
    }

    /// The model job on top ended: drop its frame and restore the reserve, keeping what it used
    /// (unless it ran out of memory) and everything the frames below asked for. A job that used
    /// no model and didn't run out of memory unloads nothing (see [`Engine::after_job`]).
    pub(crate) fn end_frame(&self, oom: bool) -> Vec<String> {
        let (used, mut protect) = {
            let mut frames = lock(&self.job_models);
            let used = frames.pop().unwrap_or_default();
            (used, frames.iter().flatten().cloned().collect::<Vec<String>>())
        };
        if used.is_empty() && !oom {
            return Vec::new();
        }
        if !oom {
            protect.extend(used);
        }
        self.make_room(0, &protect, oom)
    }
}

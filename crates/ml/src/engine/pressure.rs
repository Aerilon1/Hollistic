//! Memory pressure beyond admission: what the engine does when video memory
//! runs out or is overcommitted anyway, and how much it keeps free for the editor.
//!
//! - **Retry levels** ([`Engine::run_levels`]): a command that can work in smaller pieces
//!   ([`crate::plan::levels`]: `upscale` in 1024, 512, 256 px tiles) starts at the level the cost
//!   table recorded for its models and size bucket. On `oom` with a smaller level left the engine
//!   unloads every idle model (never a paused job's, [`super::preempt`]), logs "out of video
//!   memory: retrying <cmd> at level <n>" and runs it **once** more one level smaller; when that
//!   finishes, the level is recorded so the next job of that size starts there. A second `oom`,
//!   or a command without levels, ends as before (the error with the feature's advice).
//! - **Spill detector** ([`crate::memory::SpillWatch`], fed by [`Engine::record`]): a run at least
//!   5× its (model, bucket)'s average while the free memory was under the reserve unloads the idle
//!   models and sets `hello.spill` until normal runs clear it.
//! - **The editor's share** ([`crate::memory::OthersTracker`]): what other programs use is
//!   sampled between jobs only ([`Engine::sample_others`], after each model job and at every idle
//!   tick); the reserve ([`Engine::reserve`]) covers their peak of the last 10 minutes.
//!   Hollistic: unless the editor yields to the job (`sched.editorCap`, [`Engine::note_editor_cap`]):
//!   it has shrunk its GPU caches and grows by at most that cap, so the reserve covers the cap.

use std::sync::atomic::Ordering;
use std::time::Instant;

use effectcraft_ml_protocol::{Command, ErrorKind, OomRetry};

use super::residency::Watch;
use super::{Engine, Job, JobError, ReserveWhy, lock};
use crate::costs;
use crate::memory;
use crate::plan::Levels;

/// Hollistic: how long an editor's cap holds after its request ([`Engine::editor_cap_at`]): twice
/// the host's linger before the editor takes its memory back.
pub(crate) const EDITOR_CAP_HOLD: std::time::Duration = std::time::Duration::from_secs(10);

/// The last retry ([`Engine::run_levels`]), for `memory`.
#[derive(Clone, Debug)]
pub(crate) struct Retried {
    cmd: &'static str,
    /// The job's models ([`Levels::key`]): the label names their tiles.
    key: String,
    level: u8,
    ok: bool,
    at: Instant,
}

impl Engine {
    /// The retry levels of model job `cmd` (`None`: it has none). The plan admission made
    /// (`watch`) is reused; without a GPU it is made here.
    pub(crate) fn levels_for(&self, cmd: &Command, watch: Option<&Watch>) -> Option<Levels> {
        // And on a card under 12 GiB the low-end levels (Sidon's chunk, `depth`'s
        // size); never on a 16 GB card, where an out-of-memory fails as before.
        let low_end = if self.low_end_levels() { crate::plan::low_end_levels(cmd) } else { 0 };
        let count = crate::plan::levels(cmd).max(low_end);
        if count == 0 {
            return None;
        }
        match watch.and_then(Watch::plan).cloned().or_else(|| crate::plan::plan(self, cmd)) {
            Some(plan) => Levels::with_count(cmd, &plan, count),
            // Speech has no plan (it never nests), only its model.
            None => crate::plan::speech_levels(cmd),
        }
    }

    /// Run `f` (one attempt of a job with retry `levels`) at the level the cost table recorded
    /// for its models and bucket (the job reads it with [`Job::level`]); on `oom` with a smaller
    /// level left, unload the idle models (protecting every paused job's frame), and run `f`
    /// once more one level smaller. A finished retry records its level. `watch` (the job's peak
    /// sampler) starts again for the retry, so the failed attempt's dip isn't taken for its peak.
    pub(crate) fn run_levels<T>(
        &self,
        job: &Job,
        levels: &Levels,
        watch: &mut Option<Watch>,
        mut f: impl FnMut() -> Result<T, JobError>,
    ) -> Result<T, JobError> {
        let start = self.start_level(levels.cmd, &levels.key, levels.bucket).min(levels.count);
        job.set_level(start);
        let first = f();
        let why = match &first {
            Err(JobError::Failed(ErrorKind::Oom, why)) if start < levels.count && !job.cancelled() => why.clone(),
            _ => return first,
        };
        drop(first);
        let next = start.saturating_add(1);
        // The tiles the job's models really run in.
        let detail = crate::plan::job_level_label(levels.cmd, &levels.key, next);
        let protect = self.paused_models();
        let gone = self.room(0, &protect, true, "to retry a job smaller after running out of video memory");
        log::warn!(
            "out of video memory: retrying {} at level {next} ({detail}; {why}; unloaded {})",
            levels.cmd,
            if gone.is_empty() { "nothing".to_string() } else { gone.join(", ") }
        );
        self.oom_retries.fetch_add(1, Ordering::SeqCst);
        *lock(&self.last_oom_retry) = Some(Retried { cmd: levels.cmd, key: levels.key.clone(), level: next, ok: false, at: Instant::now() });
        // The retry's own loads and peak: what the first attempt loaded is gone.
        if let Some(top) = lock(&self.job_loads).last_mut() {
            *top = 0;
        }
        if let Some(w) = watch.take() {
            *watch = self.rewatch(w);
        }
        job.set_level(next);
        let r = f();
        match &r {
            Ok(_) => {
                lock(&self.costs).note_level(&levels.key, levels.bucket, next, costs::now_secs());
                self.costs_changed();
                // Smaller pieces run slower: the old level's run time says nothing about a spill.
                lock(&self.spill).forget(&levels.key, levels.bucket);
                if let Some(last) = lock(&self.last_oom_retry).as_mut() {
                    last.ok = true;
                }
                log::info!("{} finished at level {next} ({detail}): later jobs of this size start there", levels.cmd);
            }
            Err(e) => log::warn!("{} failed again at level {next}: {e}", levels.cmd),
        }
        r
    }

    /// The retry level a job of `cmd` with models `key` at `bucket` starts at. a
    /// level the table recorded wins; else the profile's starting level (0 at 16 GB; the smallest
    /// tiles on a small card). `enhance` on a card under 12 GiB: the recorded level
    /// or the first whose chunk fits the room ([`crate::audio::enhance::budget_level`]), whichever
    /// is smaller pieces (a peak measured there is kept under this card's cost table); elsewhere 0.
    pub(crate) fn start_level(&self, cmd: &str, key: &str, bucket: memory::Bucket) -> u8 {
        let recorded = lock(&self.costs).level(key, bucket);
        let (low_end, profile_start) = {
            let p = lock(&self.profile);
            (p.low_end_levels, p.start_level(cmd))
        };
        match cmd {
            "enhance" if low_end => recorded.max(self.job_vram().map_or(0, crate::audio::enhance::budget_level)),
            "enhance" => 0,
            _ if recorded > 0 => recorded,
            // In the job's own levels (4xBHI's start in 1024 px tiles).
            _ => crate::plan::job_start_level(cmd, key, profile_start),
        }
    }

    /// The free video memory to keep on a GPU with `total` bytes: the budget's reserve, or more
    /// while other programs used more lately ([`memory::OthersTracker::reserve`]).
    pub(crate) fn reserve(&self, total: u64) -> u64 {
        self.reserve_why(total, Instant::now()).0
    }

    /// [`Self::reserve`] at `at`, and why.
    pub(crate) fn reserve_why(&self, total: u64, at: Instant) -> (u64, ReserveWhy) {
        // The profile's margin and cap on the editor's share (512 MiB and half the
        // card at 16 GB).
        let (margin, cap) = {
            let p = lock(&self.profile);
            (p.margin, p.others_cap_permille)
        };
        let editor = self.editor_cap_at(at);
        lock(&self.others).reserve_capped(self.budget(), total, at, margin, cap, editor)
    }

    /// Hollistic: a model request came with `sched.editorCap` (`cap`; `None`: without one) at `at`:
    /// the editor yields to it ([`memory::OthersTracker::reserve_capped`]).
    pub(crate) fn note_editor_cap(&self, cap: Option<u64>, at: Instant) {
        *lock(&self.editor_cap) = cap.map(|c| (c, at));
    }

    /// Hollistic: the editor's cap in force at `at`: while a model job runs, and for
    /// [`EDITOR_CAP_HOLD`] after the request that brought it (the editor stays small that long
    /// after its last job; then the reserve covers its peak again).
    pub(crate) fn editor_cap_at(&self, at: Instant) -> Option<u64> {
        let (cap, since) = (*lock(&self.editor_cap))?;
        (self.busy.load(Ordering::SeqCst) > 0 || at.saturating_duration_since(since) < EDITOR_CAP_HOLD).then_some(cap)
    }

    /// Between jobs (no model job running): note what other programs use now, total − free −
    /// what the loaded models are taken to hold. Ignored while a model job runs (its activations
    /// would count) and without a GPU.
    pub(crate) fn sample_others(&self, at: Instant) {
        if self.busy.load(Ordering::SeqCst) > 0 {
            return;
        }
        let Some(v) = (self.vram)() else { return };
        let held = lock(&self.models).values().map(|m| m.cost.saturating_add(m.grown)).fold(0, u64::saturating_add);
        let others = v.total.saturating_sub(v.free).saturating_sub(held);
        let mut o = lock(&self.others);
        o.expire(at);
        o.note(at, others);
    }

    /// A model job of `key` at `bucket` ran `run_ms` (`first`: the first run at its size, or an
    /// ONNX model ran at a new input size), with at least `low_free` bytes free: feed the spill
    /// detector; on a spill, unload every idle model outside the running jobs' frames.
    pub(crate) fn note_run(&self, key: &str, bucket: memory::Bucket, run_ms: u64, first: bool, low_free: u64, total: u64) {
        self.note_run_on(key, bucket, run_ms, first, low_free, self.reserve(total));
    }

    /// [`Self::note_run`] of a card with its own `reserve`: the warning line on a new spill.
    pub(crate) fn note_run_on(&self, key: &str, bucket: memory::Bucket, run_ms: u64, first: bool, low_free: u64, reserve: u64) -> Option<String> {
        let spill = lock(&self.spill).note(key, bucket, run_ms, first, low_free, reserve);
        if let Some(line) = &spill {
            log::warn!("{line} ({} MB free at the least, {} MB reserve): unloading idle models", memory::mb(low_free), memory::mb(reserve));
            let protect = self.framed_models();
            self.room(0, &protect, true, "GPU memory is overcommitted");
        }
        spill
    }

    /// The other programs' peak, the retries and the spill line, for `memory`.
    pub(crate) fn pressure_report(&self, at: Instant) -> (Option<u64>, u64, Option<OomRetry>, Option<String>) {
        let others_peak = lock(&self.others).peak(at);
        let last = lock(&self.last_oom_retry).clone().map(|r| OomRetry {
            cmd: r.cmd.to_string(),
            level: r.level,
            detail: crate::plan::job_level_label(r.cmd, &r.key, r.level),
            ok: r.ok,
            ago_secs: at.saturating_duration_since(r.at).as_secs(),
        });
        let spill = lock(&self.spill).spill().map(str::to_string);
        (others_peak, self.oom_retries.load(Ordering::SeqCst), last, spill)
    }

    /// tests: record `level` for the job `key` at `bucket` (as a finished retry does).
    #[cfg(test)]
    pub(crate) fn note_level_for_tests(&self, key: &str, bucket: memory::Bucket, level: u8) {
        lock(&self.costs).note_level(key, bucket, level, costs::now_secs());
    }

    /// The jobs retried smaller so far.
    pub fn oom_retries(&self) -> u64 {
        self.oom_retries.load(Ordering::SeqCst)
    }
}

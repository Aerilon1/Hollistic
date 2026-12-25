//! Background jobs: one list (Window ▸ Progress, `jobs.list`, `jobs.cancel`) over the render
//! queue, the analyses (tracker, mask tracker, Warp Stabilizer, 3D Camera Tracker, Roto Brush) and
//! the generic background tasks started here (Content-Aware Fill, Scene Edit Detection, footage
//! checks and imports).
//!
//! A generic task runs a closure on a background thread (inline on wasm32 or when the caller
//! waits). The closure reports progress through [`TaskCtl`] and returns an [`Apply`]: a function
//! the session runs on the UI thread when [`Session::poll_jobs`] sees the task finish (that is
//! where the project is edited, as one undo step). a task may also
//! [`TaskCtl::post`] applies while it runs (progressive results): [`Session::poll_jobs`] runs them
//! in order before the final one.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use serde::Serialize;
use serde_json::{Value, json};

use crate::Session;
use crate::tracking::lock;

/// Applied to the session when a task finishes successfully.
pub type Apply = Box<dyn FnOnce(&mut Session) -> crate::Result<Value> + Send>;

/// Progress reporting and cancellation for a running task.
#[derive(Default)]
pub struct TaskCtl {
    // Shared with [`TaskStop`] (an apply can stop its own task).
    cancel: Arc<AtomicBool>,
    state: Mutex<TaskState>,
    // The task's id and the applies it posted.
    id: u64,
    posted: Mutex<Posted>,
    // A quiet task ([`TaskCtl::quiet`]) finishes without a toast unless it fails.
    quiet: AtomicBool,
    // The AI step an analysis in this task read its frames without ([`TaskAnalysis`]).
    warning: Mutex<Option<String>>,
}

/// Applies a running task posted ([`TaskCtl::post`]), not run yet, and what the run
/// ones said: the last `toast` and the first error.
#[derive(Default)]
struct Posted {
    applies: std::collections::VecDeque<Apply>,
    toast: Option<String>,
    error: Option<String>,
}

/// Stops a task from outside its work (an apply that finds its task has nothing
/// left to do), as `jobs.cancel` does.
#[derive(Clone)]
pub struct TaskStop(Arc<AtomicBool>);

impl TaskStop {
    pub fn stop(&self) {
        self.0.store(true, Ordering::Relaxed);
    }
    /// The task was cancelled or stopped (a depth bake's AI ticket reads it).
    pub fn stopped(&self) -> bool {
        self.0.load(Ordering::Relaxed)
    }
}

#[derive(Clone, Debug, Default)]
struct TaskState {
    done: u64,
    total: u64,
    message: String,
    finished: bool,
}

impl TaskCtl {
    /// Report progress; returns `false` once the task was cancelled.
    pub fn progress(&self, done: u64, total: u64) -> bool {
        {
            let mut s = lock(&self.state);
            s.done = done;
            s.total = total;
        }
        crate::offload::report(done, total);
        !self.cancelled()
    }
    pub fn message(&self, m: impl Into<String>) {
        lock(&self.state).message = m.into();
    }
    pub fn cancelled(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
    }

    /// Apply `apply` to the session while the task runs (progressive results):
    /// [`Session::poll_jobs`] runs posted applies in order, before the final one, also when the
    /// task is cancelled. A posted apply's error fails the task with that message (the final
    /// apply still runs). A `toast` a posted apply returns is the task's message when it is
    /// cancelled ("Auto Captions cancelled: captioned 12:30 of 40:00").
    pub fn post(&self, apply: Apply) {
        lock(&self.posted).applies.push_back(apply);
    }

    /// This task's finish is not announced (no "finished" / "cancelled" toast; the
    /// job log still records it): for work nobody asked for by name, such as an analysis the
    /// renderer started. A failure still toasts.
    pub fn quiet(&self) {
        self.quiet.store(true, Ordering::Relaxed);
    }

    /// Announce this task's finish after all (a quiet task found something to say).
    pub fn loud(&self) {
        self.quiet.store(false, Ordering::Relaxed);
    }

    /// The task's id (`task:<id>` in `jobs.list`).
    pub fn id(&self) -> u64 {
        self.id
    }

    /// A handle that cancels this task (for its posted applies).
    pub fn stopper(&self) -> TaskStop {
        TaskStop(self.cancel.clone())
    }
}

type Work = Box<dyn FnOnce(&TaskCtl) -> Result<Apply, String> + Send>;

/// A generic background task.
pub struct Task {
    pub id: u64,
    pub kind: &'static str,
    pub label: String,
    pub ctl: Arc<TaskCtl>,
    started: web_time::Instant,
    result: Arc<Mutex<Option<Result<Apply, String>>>>,
    thread: Option<std::thread::JoinHandle<()>>,
    orphan: Orphan,
}

/// A finished job (kept for the Progress panel and agents).
#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct JobRecord {
    pub id: String,
    pub kind: String,
    pub label: String,
    /// `done`, `cancelled` or `failed`.
    pub status: String,
    pub message: String,
    pub result: Value,
    pub seconds: f64,
}

/// One row of the Progress panel.
#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct JobInfo {
    /// `render`, `track`, `maskTrack`, `warp`, `camera`, `roto`, or `task:<n>`.
    pub id: String,
    pub kind: String,
    pub label: String,
    pub done: u64,
    pub total: u64,
    /// 0…1 (`None` when the total is not known yet).
    pub fraction: Option<f64>,
    pub running: bool,
    pub message: String,
    pub cancellable: bool,
    /// Seconds since a background task started (for elapsed time and an ETA).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub started: Option<f64>,
}

fn info(id: &str, kind: &str, label: String, done: u64, total: u64, running: bool, message: String) -> JobInfo {
    JobInfo {
        id: id.into(),
        kind: kind.into(),
        label,
        done,
        total,
        fraction: (total > 0).then(|| (done as f64 / total as f64).clamp(0.0, 1.0)),
        running,
        message,
        cancellable: running,
        started: None,
    }
}

impl Session {
    /// Hollistic: run `f` with every `wait: true` background task it starts sent to its own
    /// thread ([`Session::deferred_tasks`]); returns `f`'s result and the started tasks' job ids
    /// (`task:N`), whose results land in [`Session::job_log`] once polled.
    pub fn with_deferred_tasks<T>(&mut self, f: impl FnOnce(&mut Session) -> T) -> (T, Vec<String>) {
        let outer = self.deferred_tasks.replace(vec![]);
        let r = f(self);
        let started = std::mem::replace(&mut self.deferred_tasks, outer).unwrap_or_default();
        (r, started)
    }

    /// Start a background task. `wait` (and wasm32) runs it to completion and applies it before
    /// returning; the result is then the apply's value.
    pub fn spawn_task(
        &mut self,
        kind: &'static str,
        label: impl Into<String>,
        wait: bool,
        work: impl FnOnce(&TaskCtl) -> Result<Apply, String> + Send + 'static,
    ) -> crate::Result<Value> {
        let id = self.next_task_id;
        self.next_task_id += 1;
        let ctl = Arc::new(TaskCtl { id, ..Default::default() });
        let result: Arc<Mutex<Option<Result<Apply, String>>>> = Arc::new(Mutex::new(None));
        let label = label.into();
        let wait = wait || cfg!(target_arch = "wasm32");
        // Hollistic: a caller that waits elsewhere (the control channel, `deferred_tasks`) gets the
        // task on its own thread even with `wait`: run here it held the UI thread for the whole job
        // (the window stopped responding and `jobs.cancel` could not get through).
        let wait = match self.deferred_tasks.as_mut() {
            Some(list) if wait && !cfg!(target_arch = "wasm32") => {
                list.push(format!("task:{id}"));
                false
            }
            _ => wait,
        };
        let work: Work = Box::new(work);
        let orphan = Orphan::default();
        let run = {
            let (ctl, result, name) = (ctl.clone(), result.clone(), label.clone());
            let orphan = orphan.clone();
            move || {
                // A panic in the work fails the task (it still finishes) instead of
                // Leaving it running for ever, or unwinding through a waiting caller.
                let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let _scope = TaskScope::enter(&ctl);
                    work(&ctl)
                }))
                .unwrap_or_else(|p| Err(crate::guard::panic_error(&format!("task `{kind}` ({name})"), "the task", &*p)));
                *lock(&result) = Some(r);
                orphan.ended();
                lock(&ctl.state).finished = true;
            }
        };
        let thread = if wait {
            run();
            None
        } else {
            Some(std::thread::Builder::new().name(format!("task-{kind}")).spawn(run).map_err(|e| crate::EngineError::Other(e.to_string()))?)
        };
        self.tasks.push(Task { id, kind, label, ctl, started: web_time::Instant::now(), result, thread, orphan });
        if wait {
            let rec = self.finish_task(self.tasks.len() - 1);
            return match rec.status.as_str() {
                "done" => Ok(rec.result),
                _ => Err(crate::EngineError::Other(if rec.message.is_empty() { rec.status } else { rec.message })),
            };
        }
        Ok(json!({"job": format!("task:{id}"), "started": true}))
    }

    fn finish_task(&mut self, i: usize) -> JobRecord {
        let mut t = self.tasks.remove(i);
        if let Some(th) = t.thread.take() {
            let _ = th.join();
        }
        // What the task posted runs first, in order (also when cancelled).
        self.run_posted(&t.ctl, t.kind, &t.label);
        let r = lock(&t.result).take();
        let cancelled = t.ctl.cancelled();
        let (status, message, result) = match r {
            Some(Ok(apply)) if !cancelled => match self.guarded_apply(t.kind, &t.label, apply) {
                // A task may say how it went (`toast`: "Imported 3 items").
                Ok(v) => ("done", v.get("toast").and_then(Value::as_str).unwrap_or_default().to_string(), v),
                Err(e) => ("failed", e.to_string(), Value::Null),
            },
            Some(Ok(_)) => ("cancelled", String::new(), Value::Null),
            Some(Err(e)) if cancelled || e == crate::render_queue::CANCELLED => ("cancelled", String::new(), Value::Null),
            Some(Err(e)) => ("failed", e, Value::Null),
            None => ("failed", "the task stopped".into(), Value::Null),
        };
        // A posted apply's error fails the task; a cancelled task says what its
        // posted applies told.
        let (status, message) = match std::mem::take(&mut *lock(&t.ctl.posted)) {
            Posted { error: Some(e), .. } => ("failed", e),
            Posted { toast: Some(m), .. } if status == "cancelled" => (status, m),
            _ => (status, message),
        };
        // A failure says what happened in plain words (the technical detail goes to the log).
        let message = if status == "failed" { plain_failure(&t.label, &message) } else { message };
        // A finished task whose analysis read its frames without a failed AI step
        // says so: in its row of the Progress panel, its toast and its result (`wait: true` reply).
        let warning = lock(&t.ctl.warning).take().filter(|_| status == "done");
        let (message, result) = match &warning {
            Some(w) => (if message.is_empty() { w.clone() } else { format!("{}. {w}", message.trim_end_matches('.')) }, with_warning(result, w)),
            None => (message, result),
        };
        let rec = JobRecord {
            id: format!("task:{}", t.id),
            kind: t.kind.into(),
            label: t.label.clone(),
            status: status.into(),
            message: message.clone(),
            result,
            seconds: t.started.elapsed().as_secs_f64(),
        };
        let toast = match status {
            "done" if warning.as_deref() == Some(message.as_str()) => format!("{} finished. {message}", t.label),
            "done" if !message.is_empty() => message.clone(),
            "done" => format!("{} finished", t.label),
            "cancelled" if !message.is_empty() => message.clone(),
            "cancelled" => format!("{} cancelled", t.label),
            _ => format!("{} failed: {message}", t.label),
        };
        // A quiet task only announces a failure.
        if status == "failed" || !t.ctl.quiet.load(Ordering::Relaxed) {
            self.events.push(crate::Event::Toast { message: toast, error: status == "failed" });
        }
        self.job_log.push(rec.clone());
        if self.job_log.len() > 50 {
            self.job_log.remove(0);
        }
        rec
    }

    /// Apply finished tasks. Frontends call this every frame while [`Session::tasks`] is not empty.
    pub fn poll_jobs(&mut self) -> bool {
        // The applies running tasks posted, before the finished tasks' own.
        let mut any = self.run_all_posted();
        while let Some(i) = self.tasks.iter().position(|t| lock(&t.ctl.state).finished) {
            self.finish_task(i);
            any = true;
        }
        any
    }

    /// Run every task's posted applies, in order; whether any ran.
    fn run_all_posted(&mut self) -> bool {
        let ctls: Vec<(Arc<TaskCtl>, &'static str, String)> = self.tasks.iter().map(|t| (t.ctl.clone(), t.kind, t.label.clone())).collect();
        ctls.iter().fold(false, |any, (c, kind, label)| self.run_posted(c, kind, label) | any)
    }

    /// Run `ctl`'s posted applies in order (one at a time: the lock isn't held while
    /// an apply runs, so the task may post more meanwhile); whether any ran.
    fn run_posted(&mut self, ctl: &TaskCtl, kind: &str, label: &str) -> bool {
        let mut any = false;
        loop {
            let Some(apply) = lock(&ctl.posted).applies.pop_front() else { return any };
            any = true;
            match self.guarded_apply(kind, label, apply) {
                Ok(v) => {
                    if let Some(m) = v.get("toast").and_then(Value::as_str) {
                        lock(&ctl.posted).toast = Some(m.to_string());
                    }
                }
                Err(e) => {
                    log::warn!("task {}: a posted apply failed: {e}", ctl.id);
                    lock(&ctl.posted).error.get_or_insert_with(|| e.to_string());
                }
            }
        }
    }

    /// Run a task's apply on the UI thread; a panic in it fails the task (an edit
    /// works on a clone, so the project is unchanged) instead of unwinding out of the frame.
    fn guarded_apply(&mut self, kind: &str, label: &str, apply: Apply) -> crate::Result<Value> {
        // An apply that writes the project directly (a footage check, a
        // non-undoable reload) and panics half-way is rolled back, unless an edit finished first
        // (a new revision: that undo step stands).
        let (before, revision) = (self.project.clone(), self.revision);
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| apply(self))).unwrap_or_else(|p| {
            if self.revision == revision {
                self.project = before;
            }
            Err(crate::EngineError::Other(crate::guard::panic_error(&format!("task `{kind}` ({label})"), "the task", &*p)))
        })
    }

    /// Wait for every running task (CLI, tests).
    pub fn wait_jobs(&mut self) {
        while !self.tasks.is_empty() {
            if let Some(th) = self.tasks.iter_mut().find_map(|t| t.thread.take()) {
                let _ = th.join();
            }
            self.poll_jobs();
            if self.tasks.iter().all(|t| t.thread.is_none() && !lock(&t.ctl.state).finished) {
                break;
            }
        }
    }

    /// Every running background job.
    pub fn jobs(&self) -> Vec<JobInfo> {
        let mut out = vec![];
        if let Some(st) = self.render_progress()
            && !st.finished
        {
            let name = st
                .current
                .and_then(|id| self.project.render_queue.iter().find(|i| i.id == id))
                .and_then(|i| self.project.comp(i.comp).map(|_| i.comp))
                .and_then(|c| self.project.item(c))
                .map(|i| i.name.clone());
            out.push(info(
                "render",
                "render",
                format!("Render Queue{}", name.map(|n| format!(": {n}")).unwrap_or_default()),
                st.done,
                st.total,
                true,
                format!("item {} of {}", (st.items_done + 1).min(st.items_total.max(1)), st.items_total),
            ));
        }
        if let Some(p) = self.track_progress()
            && !p.finished
        {
            let label = if self.follow.is_some() { "Follow an Object" } else { "Track Motion" }; // Hollistic
            out.push(info("track", "track", label.into(), p.done, p.total, true, String::new()));
        }
        if let Some(p) = self.mask_track_progress()
            && !p.finished
        {
            out.push(info("maskTrack", "maskTrack", "Track Mask".into(), p.done, p.total, true, String::new()));
        }
        if let Some(p) = self.warp_progress()
            && !p.finished
        {
            out.push(info("warp", "warp", "Warp Stabilizer analysis".into(), p.done, p.total, true, format!("step {}", p.step)));
        }
        if let Some(p) = self.camera_progress()
            && !p.finished
        {
            out.push(info("camera", "camera", "3D Camera Tracker analysis".into(), p.done, p.total, true, format!("step {}", p.step)));
        }
        if let Some(p) = self.roto_progress()
            && !p.finished
        {
            out.push(info("roto", "roto", "Roto Brush propagation".into(), p.done, p.total, true, String::new()));
        }
        if let Some(j) = self.offloaded(crate::offload::JobKind::WarpPlan) {
            out.push(info("warpPlan", "warp", "Warp Stabilizer: Stabilizing".into(), j.progress.done, j.progress.total, true, String::new()));
        }
        if let Some(j) = self.offloaded(crate::offload::JobKind::ContentFill) {
            out.push(info("contentFill", "contentFill", "Content-Aware Fill".into(), j.progress.done, j.progress.total, true, String::new()));
        }
        for t in &self.tasks {
            let s = lock(&t.ctl.state).clone();
            let mut j = info(&format!("task:{}", t.id), t.kind, t.label.clone(), s.done, s.total, !s.finished, s.message);
            j.started = Some(t.started.elapsed().as_secs_f64());
            out.push(j);
        }
        out
    }

    /// Cancel a job by id (`render`, `track`, …, `task:<n>`; `all` cancels everything).
    pub fn cancel_job(&mut self, id: &str) -> bool {
        match id {
            "render" => self.stop_render(),
            "track" => self.stop_track(),
            "maskTrack" => self.stop_mask_track(),
            "warp" => self.stop_warp(),
            "camera" => self.stop_camera(),
            "roto" => self.stop_roto(),
            "warpPlan" => self.cancel_offloaded(crate::offload::JobKind::WarpPlan),
            "contentFill" => self.cancel_offloaded(crate::offload::JobKind::ContentFill),
            "all" => {
                let ids: Vec<String> = self.jobs().into_iter().map(|j| j.id).collect();
                ids.iter().fold(false, |a, j| self.cancel_job(j) | a)
            }
            _ => {
                let Some(n) = id.strip_prefix("task:").and_then(|n| n.parse::<u64>().ok()) else { return false };
                match self.tasks.iter().find(|t| t.id == n) {
                    Some(t) => {
                        t.ctl.cancel.store(true, Ordering::Relaxed);
                        true
                    }
                    None => false,
                }
            }
        }
    }

    /// Fold the undo steps recorded since the project was `snap` into one step called `name`
    /// (commands built from several commands).
    pub fn collapse_undo(&mut self, name: &str, snap: &Arc<effectcraft_project::Project>) {
        let h = &mut self.history;
        let Some(start) = h.undo.iter().rposition(|(_, p)| Arc::ptr_eq(p, snap)) else { return };
        let first = h.undo[start].1.clone();
        h.undo.truncate(start);
        h.undo.push((name.to_string(), first));
        h.merge_key = None;
    }

    /// Cancel and drop every task (new/open project).
    pub(crate) fn drop_tasks(&mut self) {
        self.analysis_warnings.clear();
        for t in &self.tasks {
            t.ctl.cancel.store(true, Ordering::Relaxed);
        }
        for mut t in std::mem::take(&mut self.tasks) {
            if let Some(th) = t.thread.take() {
                let _ = th.join();
            }
        }
    }
}

/// Tasks dropped with their session (a test that ended) while their work ran,
/// until it ends ([`orphan_tasks`]).
static ORPHANS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Background tasks of dropped sessions whose work hasn't ended yet, in the whole
/// process (a test's turn waits for an earlier test's: `test_support::orphan_tasks`).
pub(crate) fn orphan_tasks() -> usize {
    ORPHANS.load(Ordering::SeqCst)
}

/// A task's (work ended, orphaned).
#[derive(Clone, Default)]
struct Orphan(Arc<Mutex<(bool, bool)>>);

impl Orphan {
    fn ended(&self) {
        let mut s = lock(&self.0);
        if s.1 && !s.0 {
            ORPHANS.fetch_sub(1, Ordering::SeqCst);
        }
        s.0 = true;
    }
}

/// A task its session drops while its work runs (the session was dropped; finished
/// and `drop_tasks`' tasks have ended) is cancelled, as `drop_tasks` does, and counted until its
/// work ends: its results can't be applied, and what it stores moves process-wide epochs.
impl Drop for Task {
    fn drop(&mut self) {
        let mut s = lock(&self.orphan.0);
        if !s.0 && !s.1 {
            s.1 = true;
            ORPHANS.fetch_add(1, Ordering::SeqCst);
            self.ctl.cancel.store(true, Ordering::Relaxed);
        }
    }
}

/// What an analysis says when an AI step of its frames' renders failed and it went
/// on without it (the ticket's first failure, [`effectcraft_render::ai::Ticket::first_failure`]):
/// "The frames were read without an AI step that failed (AI Depth Map: …)". File paths in the
/// failure's text are left out.
pub fn step_warning(t: &effectcraft_render::ai::Ticket) -> Option<String> {
    // A sentence that stands alone (status `warning`) and after a label.
    // In plain words when the AI helper itself failed.
    t.first_failure().map(|why| {
        let why = plain_failure("AI step", &why);
        format!("The frames were read without an AI step that failed ({})", without_paths(why.trim().trim_end_matches('.')))
    })
}

/// `text` with each file path replaced by "a file". A path is a word with a backslash, or one
/// that starts like a path (`/`, `~/`, `./`, `X:/`); a Windows path with spaces runs on through
/// the next words that hold a backslash (a forward-slash path through those with a slash), up to
/// a word that ends in `:` `,` `;` `)`. The punctuation around a path is kept.
fn without_paths(text: &str) -> String {
    let lead = |c: char| matches!(c, '"' | '\'' | '(' | '`' | '\u{201c}');
    let trail = |c: char| matches!(c, '"' | '\'' | ')' | ',' | ';' | ':' | '.' | '`' | '\u{201d}');
    let core = |w: &str| w.trim_start_matches(lead).trim_end_matches(trail).to_string();
    let is_path = |w: &str| {
        let w = core(w);
        w.contains('\\') || w.starts_with('/') || w.starts_with("~/") || w.starts_with("./") || w.starts_with("../") || w.contains(":/")
    };
    let ends_run = |w: &str| w.ends_with([':', ',', ';', ')']);
    let words: Vec<&str> = text.split(' ').collect();
    let mut out: Vec<String> = Vec::with_capacity(words.len());
    let mut i = 0;
    while let Some(&w) = words.get(i) {
        if !is_path(w) {
            out.push(w.to_string());
            i += 1;
            continue;
        }
        let sep = if core(w).contains('\\') { '\\' } else { '/' };
        let mut j = i;
        while let (Some(&cur), Some(&next)) = (words.get(j), words.get(j + 1)) {
            if ends_run(cur) || !core(next).contains(sep) {
                break;
            }
            j += 1;
        }
        let first = w;
        let last = words.get(j).copied().unwrap_or(w);
        let before = &first[..first.len() - first.trim_start_matches(lead).len()];
        let after = &last[last.trim_end_matches(trail).len()..];
        out.push(format!("{before}a file{after}"));
        i = j + 1;
    }
    out.join(" ")
}

/// Plain wording (and what to do) for the failures of the AI helper and its set-up, which
/// reached people as worker and engine jargon ("the ML worker stopped (exit code 0xffffffff)",
/// "--models-dir / EFFECTCRAFT_MODELS_DIR", "registry", "ONNX Runtime"). Each rule is (what the
/// text contains, ignoring case; what is said instead). The first that matches wins.
const PLAIN_FAILURES: &[(&[&str], &str)] = &[
    (
        &["worker stopped", "worker exited", "worker keeps losing", "worker crashed"],
        "The AI helper stopped unexpectedly. Try again; if it keeps happening, restart Hollistic.",
    ),
    (
        &["did not answer", "didn't answer", "busy with other work"],
        "The AI helper took too long to answer. Try again; if it keeps happening, restart Hollistic.",
    ),
    (&["speaks protocol", "unexpected hello"], "The AI helper doesn't match this version of Hollistic. Reinstall Hollistic."),
    (
        &["did not start", "isn't installed next to hollistic", "no ml worker", "worker host isn't installed", "worker exe"],
        "The AI helper couldn't start. Restart Hollistic; if it still doesn't start, reinstall it.",
    ),
    (
        &["unexpected answer from", "the ml worker answered", "the ml worker's", "the ml worker didn't"],
        "The AI helper gave an answer Hollistic couldn't use. Try again; if it keeps happening, restart Hollistic.",
    ),
    (
        &["no models folder is set", "--models-dir", "models_dir", "no frame weights folder", "--frame-weights-dir"],
        "No folder for AI models is chosen yet. Choose one in AI ▸ AI Add-ons… (Change folder…), then try again.",
    ),
    (&["onnx runtime", "ort unavailable", "--ort-dir", "ort_dir"], "{what} needs the AI add-on. Open AI ▸ AI Add-ons… to set it up."),
    (
        &["weights mirror", "registry", "runtime.json", "ml-protocol.md", "sha-256 differ"],
        "An AI model isn't installed or doesn't match. Open AI ▸ AI Add-ons… to get it.",
    ),
    (
        &["cuda_error_out_of_memory", "cuda out of memory", "out of video memory"],
        "The graphics card ran out of memory. Close other programs that use it and try again.",
    ),
];

/// The words a failed task `label` shows for `message`: [`PLAIN_FAILURES`]' plain sentence
/// (the original goes to the log), else the message as it is, without file paths when it would
/// otherwise name a model's install path.
pub fn plain_failure(label: &str, message: &str) -> String {
    match plain_ai_failure(None, message) {
        Some(plain) => {
            log::warn!("{label} failed: {message}");
            plain
        }
        None => message.to_string(),
    }
}

/// [`PLAIN_FAILURES`]' plain sentence for `message` (`None`: it isn't an AI helper or set-up
/// failure), without logging it; `what` names the feature that failed ("Remove Background needs
/// the AI add-on…"), else the sentence says "This". The UI uses it for the messages it shows.
pub fn plain_ai_failure(what: Option<&str>, message: &str) -> Option<String> {
    let lower = message.to_ascii_lowercase();
    let (_, plain) = PLAIN_FAILURES.iter().find(|(keys, _)| keys.iter().any(|k| lower.contains(k)))?;
    Some(plain.replace("{what}", what.map(str::trim).filter(|w| !w.is_empty()).unwrap_or("This")))
}

/// `result` (a task's value) with the warning beside it: an object gets a `warning` field, a null
/// becomes `{warning}`; any other value is kept as it is.
fn with_warning(result: Value, warning: &str) -> Value {
    match result {
        Value::Object(mut m) => {
            m.insert("warning".into(), json!(warning));
            Value::Object(m)
        }
        Value::Null => json!({"warning": warning}),
        v => v,
    }
}

thread_local! {
    /// The task whose work runs on this thread ([`TaskAnalysis`] reports to it).
    static TASK: std::cell::RefCell<Option<Arc<TaskCtl>>> = const { std::cell::RefCell::new(None) };
}

/// Marks a task as the one of this thread while its work runs.
struct TaskScope(Option<Arc<TaskCtl>>);

impl TaskScope {
    fn enter(ctl: &Arc<TaskCtl>) -> TaskScope {
        TaskScope(TASK.try_with(|t| t.replace(Some(ctl.clone()))).ok().flatten())
    }
}

impl Drop for TaskScope {
    fn drop(&mut self) {
        let prev = self.0.take();
        let _ = TASK.try_with(|t| *t.borrow_mut() = prev);
    }
}

/// An [`effectcraft_render::ai::Analysis`] inside a generic task (Scene Edit Detection, Auto Clip,
/// Content-Aware Fill, a depth bake's source frames): when it is dropped, the AI step its frames
/// were read without (if one failed) becomes the task's warning. The first one a task meets is kept.
pub(crate) struct TaskAnalysis(effectcraft_render::ai::Analysis);

impl TaskAnalysis {
    pub fn new(what: impl Into<String>) -> TaskAnalysis {
        TaskAnalysis(effectcraft_render::ai::Analysis::new(what))
    }
}

impl std::ops::Deref for TaskAnalysis {
    type Target = effectcraft_render::ai::Analysis;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl Drop for TaskAnalysis {
    fn drop(&mut self) {
        let Some(w) = step_warning(self.0.ticket()) else { return };
        let _ = TASK.try_with(|t| {
            if let Some(ctl) = t.borrow().as_ref() {
                lock(&ctl.warning).get_or_insert(w);
            }
        });
    }
}

/// The ticket of an analysis that runs on its own thread (Track Motion, Warp Stabilizer, mask
/// tracking, 3D Camera Tracker, Roto Brush), kept in the job's shared state so the session reads
/// the warning when the job finishes (or while it runs).
#[derive(Default)]
pub struct AiNote(Mutex<Option<Arc<effectcraft_render::ai::Ticket>>>, Mutex<Option<String>>);

impl AiNote {
    /// Remember `a`'s ticket.
    pub fn watch(&self, a: &effectcraft_render::ai::Analysis) {
        *lock(&self.0) = Some(a.ticket().clone());
    }
    /// The warning of the earlier analysis whose frames this run keeps (a
    /// Warp Stabilizer's seed): it holds even when the frames this run reads read fine.
    pub fn inherit(&self, warning: Option<String>) {
        *lock(&self.1) = warning;
    }
    /// The warning so far ([`step_warning`]; else the inherited one).
    pub fn warning(&self) -> Option<String> {
        lock(&self.0).as_ref().and_then(|t| step_warning(t)).or_else(|| lock(&self.1).clone())
    }
}

/// What an analysis ran on: (comp, layer, its tracker / effect / mask uid).
pub(crate) type AnalysisOn = (effectcraft_project::ItemId, effectcraft_project::LayerId, effectcraft_project::Uid);

/// What a status or reply asks about: (comp, layer, the tracker / effect / mask
/// uid, `None`: any of the layer's). `None` as a whole: only the running job's warning.
pub(crate) type AnalysisAt = Option<(effectcraft_project::ItemId, effectcraft_project::LayerId, Option<effectcraft_project::Uid>)>;

/// Whether `on` is what `at` asks about.
fn asks_about(at: AnalysisAt, on: AnalysisOn) -> bool {
    at.is_none_or(|(c, l, u)| c == on.0 && l == on.1 && u.is_none_or(|u| u == on.2))
}

impl Session {
    /// The AI step the running (or last finished) analysis `id` (`track`, `maskTrack`, `warp`,
    /// `camera`, `roto`) of `at` read its frames without: the `warning` of its status and replies.
    /// Per layer: another layer's run (running or finished) shows nothing here.
    pub(crate) fn analysis_warning(&self, id: &str, at: AnalysisAt, live: Option<(&AiNote, AnalysisOn)>) -> Option<String> {
        // A running (re-)run shows its own warning only, not the last run's.
        if let Some((note, on)) = live
            && asks_about(at, on)
        {
            return note.warning();
        }
        at?;
        self.analysis_warnings.iter().find(|((k, c, l, u), _)| *k == id && asks_about(at, (*c, *l, *u))).map(|(_, w)| w.clone())
    }

    /// An analysis of `on` finished: remember its warning for the status queries and, when it
    /// has one, log a finished row (Progress panel, `jobs.list`) and toast it. `state`: `done`,
    /// `cancelled` or `failed`.
    pub(crate) fn analysis_finished(&mut self, id: &'static str, on: AnalysisOn, label: &str, state: &str, seconds: f64, note: &AiNote) {
        let key = (id, on.0, on.1, on.2);
        let Some(w) = note.warning() else {
            self.analysis_warnings.remove(&key);
            return;
        };
        self.analysis_warnings.insert(key, w.clone());
        self.events.push(crate::Event::Toast { message: format!("{label}: {w}"), error: false });
        self.job_log.push(JobRecord {
            id: id.into(),
            kind: id.into(),
            label: label.into(),
            status: state.into(),
            message: w.clone(),
            result: json!({"warning": w}),
            seconds,
        });
        if self.job_log.len() > 50 {
            self.job_log.remove(0);
        }
    }
}

/// A finished analysis' state name for the job log.
pub(crate) fn state_of(error: bool, cancelled: bool) -> &'static str {
    if error {
        "failed"
    } else if cancelled {
        "cancelled"
    } else {
        "done"
    }
}

impl Session {
    /// [`Session::analysis_warning`] of the analysis `id`, with its running job's ticket if any.
    pub(crate) fn warning_of(&self, id: &str, at: AnalysisAt) -> Option<String> {
        // With what each job runs on.
        let live = match id {
            "track" => self.track_job.as_ref().map(|j| (&j.shared.ai, (j.comp, j.layer, j.tracker))),
            "maskTrack" => self.mask_job.as_ref().map(|j| (&j.shared.ai, (j.comp, j.layer, j.mask))),
            "warp" => self.warp_job.as_ref().map(|j| (&j.shared.ai, (j.comp, j.layer, j.effect))),
            "camera" => self.camera_job.as_ref().map(|j| (&j.shared.ai, (j.comp, j.layer, j.effect))),
            "roto" => self.roto_job.as_ref().map(|j| (&j.shared.ai, (j.comp, j.layer, j.effect))),
            _ => None,
        };
        self.analysis_warning(id, at, live)
    }

    /// `out` (a command's reply or status about `at`) with the `warning` of the analysis `id`
    /// (see [`Session::warning_of`]), when it has one.
    pub(crate) fn with_analysis_warning(&self, mut out: Value, id: &str, at: AnalysisAt) -> Value {
        if let (Some(w), Some(o)) = (self.warning_of(id, at), out.as_object_mut()) {
            o.insert("warning".into(), json!(w));
        }
        out
    }
}

#[cfg(test)]
mod plain_tests {
    use super::*;

    /// A task that fails because the AI helper stopped says so in plain words and what to
    /// do (the toast and the `wait: true` error), not "the ML worker stopped (exit code …)"; other
    /// failures keep their own words.
    #[test]
    fn ai_helper_failures_are_said_plainly() {
        let mut s = Session::default();
        let e = s
            .spawn_task("captions", "Auto Captions", true, |_| Err("the ML worker stopped (exit code 0xffffffff)".to_string()))
            .map(|_| ())
            .unwrap_err()
            .to_string();
        assert!(e.contains("The AI helper stopped unexpectedly. Try again"), "{e}");
        assert!(!e.contains("worker") && !e.contains("0xffffffff"), "{e}");
        for (raw, want) in [
            (
                "Voice isolation needs its models: dfn3-enc: install the model file at no models folder is set (--models-dir / EFFECTCRAFT_MODELS_DIR)",
                "No folder for AI models",
            ),
            (
                "frame models need ONNX Runtime: ort unavailable: no ONNX Runtime folder is set (--ort-dir / EFFECTCRAFT_ORT_DIR)",
                "This needs the AI add-on. Open AI ▸ AI Add-ons… to set it up.",
            ),
            ("the ML worker has no ONNX Runtime: ort unavailable", "needs the AI add-on"),
            ("the ML worker did not answer recognise within 600 s", "took too long"),
            ("unexpected answer from the ML worker: missing field", "couldn't use"),
            ("the ML worker speaks protocol 3 but Hollistic needs 4 (reinstall)", "Reinstall"),
        ] {
            let got = plain_failure("Job", raw);
            assert!(got.contains(want), "{raw} → {got}");
            for jargon in ["worker", "--", "EFFECTCRAFT", "registry", "ONNX"] {
                assert!(!got.contains(jargon), "{got}");
            }
        }
        assert_eq!(plain_failure("Job", "the clip is too short"), "the clip is too short");
        // Hollistic (12e): a missing AI add-on names the feature and where to set it up.
        assert_eq!(
            plain_ai_failure(Some("Remove Background"), "the ML worker has no ONNX Runtime: ort unavailable (--ort-dir / EFFECTCRAFT_ORT_DIR)").as_deref(),
            Some("Remove Background needs the AI add-on. Open AI ▸ AI Add-ons… to set it up.")
        );
        assert_eq!(plain_ai_failure(None, "the clip is too short"), None);
        assert!(crate::menus::entries().iter().any(|(p, e)| p == &["AI"] && e.label == "AI Add-ons..."), "AI ▸ AI Add-ons… is a menu row");
    }
}

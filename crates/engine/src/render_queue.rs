//! Render Queue runtime: the [`Exporter`] hook (implemented by `effectcraft-export`, wired by
//! `effectcraft-host`), output path resolution, and the render job that works through the queued
//! items, in the background (desktop UI) or blocking (CLI, agents, tests).
//!
//! The queue itself (items, Render Settings, Output Modules, status) lives in the project
//! (`project.render_queue`) so it is saved with it. A running job owns a snapshot of the project;
//! it reports progress through [`JobShared`], and [`Session::poll_render`] copies item status /
//! start time / render time back into the project.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use effectcraft_project::render_queue::{OutputFormat, OutputModule, PostRenderAction, RenderQueueItem, RenderStatus, TemplateVars, expand_template};
use effectcraft_project::{ItemId, ItemKind, LayerSource, Project};
use effectcraft_render::{ExprHost, FootageSource};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::{Event, Session};

// An item's Output Modules through one render.
#[path = "render_queue_many.rs"]
mod many;

/// Stack size of the render-queue worker. A template render that evaluates expressions looking up
/// compositions by name needs a little over the 2 MiB default in a debug build, which aborted the process.
const RENDER_THREAD_STACK: usize = 8 << 20;

/// The builder for the render-queue worker thread.
pub(crate) fn render_thread_builder() -> std::thread::Builder {
    std::thread::Builder::new().name("render-queue".into()).stack_size(RENDER_THREAD_STACK)
}

/// One export handed to the [`Exporter`].
pub struct ExportJob<'a> {
    pub project: &'a Project,
    pub footage: &'a dyn FootageSource,
    pub expr: Option<&'a dyn ExprHost>,
    pub item: &'a RenderQueueItem,
    /// GPU compositor to render with when the project's renderer is Mercury GPU Acceleration.
    pub accel: Option<&'a dyn effectcraft_render::Accelerator>,
    /// Resolved output path (templates expanded except the `#` frame-number run).
    pub path: &'a str,
    /// Free-space hook (Use Storage Overflow).
    pub storage: Option<&'a dyn effectcraft_project::render_queue::StorageQuota>,
    /// "#n Comp Name", for the render log.
    pub label: String,
    /// Settings ▸ General ▸ Switches Affect Nested Comps.
    pub nested_switches: bool,
    /// The session's disk cache: the export reads and writes its layer entries.
    pub disk: Option<Arc<effectcraft_render::disk_cache::DiskCache>>,
    /// The layer caches of the Render Queue run this job belongs to: consecutive jobs
    /// start warm, and the run trims the accelerator's pooled textures once at its end. `None`:
    /// a one-off export (its own caches, trimmed when it ends).
    pub caches: Option<&'a RunCaches>,
    /// The compositor the queue item's output modules render on: the first module
    /// chooses (measuring a GPU project's first frames) and stores it here, the others follow.
    pub renderer: Option<&'a Mutex<Option<effectcraft_render::Backend>>>,
    /// Settings ▸ Memory & CPU ▸ GPU Frames Rendered at Once: 1 to 3, `None` for Auto.
    pub gpu_frames: Option<usize>,
}

/// What the jobs of one Render Queue run keep between them: a layer cache per
/// compositor (a buffer an effect made on the GPU is not the CPU's), together at the budget
/// each job's single cache had before.
pub struct RunCaches {
    pub gpu: effectcraft_render::LayerCache,
    pub cpu: effectcraft_render::LayerCache,
}

impl Default for RunCaches {
    fn default() -> Self {
        // Half the export budget each (sized to the machine, see `cache::export_budget`).
        let half = effectcraft_render::cache::export_budget() / 2;
        RunCaches { gpu: effectcraft_render::LayerCache::new(half), cpu: effectcraft_render::LayerCache::new(half) }
    }
}

/// Calls [`effectcraft_render::Accelerator::render_end`] when a Render Queue run ends, however
/// it ends (done, failed, stopped, panicked): its jobs leave the pooled textures to each other.
struct RunEnd<'a>(Option<&'a dyn effectcraft_render::Accelerator>);

impl Drop for RunEnd<'_> {
    fn drop(&mut self) {
        if let Some(a) = self.0 {
            a.render_end();
        }
    }
}

/// What an export wrote.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct ExportResult {
    pub path: String,
    pub frames: u64,
    pub width: u32,
    pub height: u32,
    pub bytes: u64,
    pub seconds: f64,
    pub audio: bool,
    /// The render log written next to the output, if any.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub log: Option<String>,
    /// Files that went to storage overflow folders.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub overflow: Vec<String>,
    /// Where the export's time went (seconds per stage, decode counters and the
    /// bottleneck word, as the export layer reports them).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub timings: Option<serde_json::Value>,
    /// The export's notes (footage that failed to decode, an NVENC fallback,
    /// which compositor rendered it).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
    /// A note is a warning: footage failed to decode (the item still finished).
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub warning: bool,
}

/// A finished item's notes (`renderQueue.list`, the Render Queue panel), kept in
/// [`Session::render_notes`] until the item renders again.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ItemNotes {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
    /// A note is a warning (footage failed to decode).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub warning: bool,
}

/// Hollistic: how the note on a render that cut a frozen Remove Background again starts.
pub const CUT_AGAIN: &str = "Remove Background was made again";

/// Hollistic: the note for the clips `names` ([`Session::cut_again_in`]).
pub fn cut_again_note(names: &[String]) -> String {
    let quoted: Vec<String> = names.iter().map(|n| format!("“{n}”")).collect();
    // Also a clip lengthened past its frozen frames.
    format!(
        "{CUT_AGAIN} on {}: some of the frames it renders weren't frozen (its frozen frames are gone, or the clip shows frames Freeze didn't make), so check that it still looks right",
        quoted.join(", ")
    )
}

/// Hollistic: an item's Status as the panel, `renderQueue.list` / `render` and the completion
/// toast say it: "Done with warnings" when a finished render had a warning (missing footage
/// exported as black), else the status's own label.
pub fn status_label(status: &RenderStatus, notes: Option<&ItemNotes>) -> &'static str {
    match status {
        RenderStatus::Done if notes.is_some_and(|n| n.warning) => "Done with warnings",
        RenderStatus::Unqueued => "Unqueued",
        RenderStatus::Queued => "Queued",
        RenderStatus::NeedsOutput => "Needs Output",
        RenderStatus::Rendering => "Rendering",
        RenderStatus::Done => "Done",
        RenderStatus::UserStopped => "User Stopped",
        RenderStatus::Failed(_) => "Failed",
    }
}

impl ItemNotes {
    pub fn is_empty(&self) -> bool {
        self.notes.is_empty() && !self.warning
    }

    /// Add an output module's notes (a note two modules share is kept once).
    fn add(&mut self, r: &ExportResult) {
        for n in &r.notes {
            if !self.notes.contains(n) {
                self.notes.push(n.clone());
            }
        }
        self.warning |= r.warning;
    }
}

/// Encodes render queue items (implemented by the export layer).
pub trait Exporter: Send + Sync {
    /// Formats this build can write.
    fn formats(&self) -> Vec<OutputFormat>;
    /// Whether Skip Existing Files preserves sequence frames written by earlier items. Exporters
    /// without an existence check (such as memory sinks) must keep the conservative default.
    /// The check must cover the final destination for these settings, including any overflow.
    fn supports_skip_existing(&self, _settings: &effectcraft_project::render_queue::RenderSettings) -> bool {
        false
    }
    /// Render and write one item (blocking). `progress(done, total)` returns `false` to cancel;
    /// a cancelled export removes the files it opened for that output and returns `Err("cancelled")`.
    /// Completed earlier queue items and unrelated files must be preserved.
    fn export(&self, job: &ExportJob, progress: &mut dyn FnMut(u64, u64) -> bool) -> Result<ExportResult, String>;
    /// [`Exporter::export`] as a future: renders whose GPU readbacks are deferred (a browser
    /// job worker's WebGPU device) await the device between a frame's passes. The default runs
    /// the blocking export.
    fn export_async<'a>(&'a self, job: &'a ExportJob<'a>, progress: &'a mut dyn FnMut(u64, u64) -> bool) -> LocalFuture<'a, Result<ExportResult, String>> {
        Box::pin(async move { self.export(job, progress) })
    }
    /// [`Exporter::export_async`] whose progress also says what limits the export
    /// so far (`progress(done, total, stage)`: `decode-bound`, `render-bound`, `encode-bound`,
    /// `audio-bound`, or `None` early on). The default reports no stage.
    fn export_staged<'a>(
        &'a self,
        job: &'a ExportJob<'a>,
        progress: &'a mut dyn FnMut(u64, u64, Option<&'static str>) -> bool,
    ) -> LocalFuture<'a, Result<ExportResult, String>> {
        Box::pin(async move { self.export_async(job, &mut |done, total| progress(done, total, None)).await })
    }
    /// The Output Modules of one item (`jobs`, two or more) rendered once, every
    /// module's encoder fed from that render: one result per module, in order; a failing module
    /// stops only itself. `None` when they can't share a render (the caller exports them one by
    /// one, [`Exporter::export_staged`]); the default shares nothing.
    fn export_many_staged<'a>(
        &'a self,
        jobs: &'a [ExportJob<'a>],
        progress: &'a mut dyn FnMut(u64, u64, Option<&'static str>) -> bool,
    ) -> Option<LocalFuture<'a, Vec<Result<ExportResult, String>>>> {
        let _ = (jobs, progress);
        None
    }
    /// Idle pre-rendering for export (pass 3): output frames `frames` of `job`
    /// render as its export would, into the layer and disk caches only (no file). `go` is asked
    /// before each frame (`false` stops). How many rendered; the default renders none.
    fn prerender(&self, job: &ExportJob, frames: &[u64], go: &mut dyn FnMut() -> bool) -> usize {
        let _ = (job, frames, go);
        0
    }
    /// The bits per second of the sound track `job` writes beside its video, at
    /// its encoder's rate (0 for none, and for WAV / AIFF: [`bytes_per_frame`] counts their
    /// samples). Segment Movie Files adds it to the video's rate. The default writes none.
    fn audio_bitrate(&self, job: &ExportJob) -> f64 {
        let _ = job;
        0.0
    }
    /// `project` as an item's Render Settings `settings` render it (Effects, Solo
    /// Switches, Frame Blending and Motion Blur overrides, by the export's own rule), so the
    /// queue's processed-audio prepare builds the chunks the export hears. The default changes nothing.
    fn apply_render_settings(&self, project: &mut Project, settings: &effectcraft_project::render_queue::RenderSettings) {
        let _ = (project, settings);
    }
}

/// A boxed future that stays on its thread.
pub type LocalFuture<'a, T> = std::pin::Pin<Box<dyn std::future::Future<Output = T> + 'a>>;

/// The error string an [`Exporter`] returns when cancelled.
pub const CANCELLED: &str = "cancelled";

/// An export stops when one of its AI frames fails (Frame Blending > AI; nothing stands
/// in for it, `effectcraft_render::ai::note_failure`): [`Self::ok`] in the progress callback,
/// [`Self::result`] on what the export returned. also when another AI step of
/// one of its frames fails (`effectcraft_render::ai::note_step_failure`).
///
/// It counts an export's failures only (`effectcraft_render::ai::export_failures`:
/// a viewer frame's don't stop a concurrent export), and with [`Self::for_ticket`] the export's
/// ticket is cancelled once it hits, so every frame parked in an AI wait ends.
pub struct AiFailWatch {
    start: u64,
    hit: bool,
    ticket: Option<std::sync::Arc<effectcraft_render::ai::Ticket>>,
}

impl Default for AiFailWatch {
    fn default() -> Self {
        Self::new()
    }
}

impl AiFailWatch {
    pub fn new() -> AiFailWatch {
        AiFailWatch { start: effectcraft_render::ai::export_failures(), hit: false, ticket: None }
    }

    /// A watch that cancels the export's `ticket` when it hits.
    pub fn for_ticket(ticket: std::sync::Arc<effectcraft_render::ai::Ticket>) -> AiFailWatch {
        AiFailWatch { ticket: Some(ticket), ..AiFailWatch::new() }
    }

    /// `false` once an AI frame failed since [`Self::new`].
    pub fn ok(&mut self) -> bool {
        self.hit |= effectcraft_render::ai::export_failures() != self.start;
        if self.hit
            && let Some(t) = &self.ticket
        {
            t.cancel();
        }
        !self.hit
    }

    /// `r`, or the AI failure that stopped the export.
    pub fn result<T>(&mut self, r: Result<T, String>) -> Result<T, String> {
        if self.ok() {
            return r;
        }
        // Another AI step (an upscale, a depth map, a matte) names itself.
        if effectcraft_render::ai::last_failure_is_step() {
            return Err(format!("{}. The render stopped instead of writing the frame without it", plain_step(&effectcraft_render::ai::last_failure())));
        }
        let why = crate::jobs::plain_failure("AI frame blending", &effectcraft_render::ai::last_failure());
        Err(format!("AI frame blending failed: {}. The render stopped instead of making those frames another way", why.trim_end_matches('.')))
    }
}

/// An AI step's failure ("AI upscale failed: the ML worker did not answer within 30 s") with
/// its reason in plain words ("AI upscale failed: The AI helper took too long to answer…"); the
/// step's name stays.
fn plain_step(failure: &str) -> String {
    match failure.split_once(": ") {
        Some((head, why)) => format!("{head}: {}", crate::jobs::plain_failure(head, why).trim_end_matches('.')),
        None => crate::jobs::plain_failure("AI step", failure).trim_end_matches('.').to_string(),
    }
}

/// A blocking export outside the Render Queue (Save Current Preview, a layer
/// pre-render) under an export's AI ticket, stopped by a failed AI step ([`AiFailWatch`]): the
/// failure cancels the ticket, which ends the other frames' AI waits.
pub fn export_watched(exporter: &dyn Exporter, job: &ExportJob) -> Result<ExportResult, String> {
    export_watched_with(exporter, job, &mut |_, _| true)
}

/// [`export_watched`] reporting to `progress` (the exporter's: `false` cancels),
/// for a pre-render that runs as a job (upstream's #2269 Premiere export pre-renders).
pub fn export_watched_with(exporter: &dyn Exporter, job: &ExportJob, progress: &mut dyn FnMut(u64, u64) -> bool) -> Result<ExportResult, String> {
    let ticket = effectcraft_render::ai::Ticket::new(effectcraft_render::ai::RANK_UNTAGGED);
    let mut ai = AiFailWatch::for_ticket(ticket.clone());
    let r = effectcraft_render::ai::with_ticket(ticket, || exporter.export(job, &mut |d, t| ai.ok() && progress(d, t)));
    ai.result(r)
}

/// Hollistic: the current item's time left, from its frames' render rate. The rate was the
/// item's whole time over its frames, which counted what runs before or between frames (a Warp
/// Stabilizer analysis, Flow Retime's drawings): five minutes of analysis made a 40-minute export
/// say 19 hours. Now only the time between progress reports counts, and a report that took far
/// longer per frame than the usual ones (more than 4 × the median and over a second: a one-off
/// stall, such as an analysis mid-render) counts at the median instead. Steadily slow frames
/// stay slow. `None` until two reports with frames.
#[derive(Default)]
pub(crate) struct Eta {
    last: Option<(web_time::Instant, u64)>,
    /// Seconds of rendering counted, and the frames they made.
    active: f64,
    frames: u64,
    /// Recent seconds per frame of each report (the median's sample).
    per_frame: std::collections::VecDeque<f64>,
}

impl Eta {
    /// [`Eta::remaining_at`] with the time the render was `paused` so far
    /// left out: a pause is no slow frame.
    pub(crate) fn remaining_without(&mut self, paused: std::time::Duration, done: u64, total: u64) -> Option<f64> {
        let now = web_time::Instant::now();
        self.remaining_at(now.checked_sub(paused).unwrap_or(now), done, total)
    }

    fn remaining_at(&mut self, now: web_time::Instant, done: u64, total: u64) -> Option<f64> {
        if done == 0 {
            return None;
        }
        match self.last {
            None => self.last = Some((now, done)),
            Some((t, d)) if done > d => {
                let gap = now.duration_since(t).as_secs_f64();
                let n = (done - d) as f64;
                let per = gap / n;
                let mut sorted: Vec<f64> = self.per_frame.iter().copied().collect();
                sorted.sort_by(f64::total_cmp);
                let median = sorted.get(sorted.len() / 2).copied();
                let counted = match median {
                    Some(m) if sorted.len() >= 2 && gap > 1.0 && per > 4.0 * m => m,
                    _ => per,
                };
                self.active += counted * n;
                self.frames += done - d;
                self.per_frame.push_back(per);
                if self.per_frame.len() > 200 {
                    self.per_frame.pop_front();
                }
                self.last = Some((now, done));
            }
            Some(_) => {}
        }
        (self.frames > 0).then(|| self.active / self.frames as f64 * total.saturating_sub(done) as f64)
    }
}

#[cfg(test)]
mod eta_tests {
    use super::Eta;
    use std::time::Duration;

    /// Time before the first frame (an analysis) doesn't count: 100 frames in 10 s after it
    /// leave 899 frames, 89.9 s.
    #[test]
    fn eta_counts_from_the_first_frame() {
        let t0 = web_time::Instant::now();
        let mut e = Eta::default();
        assert_eq!(e.remaining_at(t0, 0, 1000), None);
        assert_eq!(e.remaining_at(t0 + Duration::from_secs(300), 1, 1000), None, "one report: no rate yet");
        let r = e.remaining_at(t0 + Duration::from_secs(310), 101, 1000).unwrap();
        assert!((r - 89.9).abs() < 0.01, "{r}");
    }

    /// A stall between frames (an analysis mid-render, seen in a 10 s export: a 10 s pause after
    /// frame 10 made the estimate four minutes) counts at the usual rate; steadily slow frames
    /// don't get faster.
    #[test]
    fn eta_skips_a_stall_but_not_slow_frames() {
        let ms = Duration::from_millis;
        let t0 = web_time::Instant::now();
        let mut e = Eta::default();
        e.remaining_at(t0, 1, 1000);
        e.remaining_at(t0 + ms(500), 6, 1000);
        e.remaining_at(t0 + ms(1000), 11, 1000);
        let r = e.remaining_at(t0 + ms(11_000), 16, 1000).unwrap();
        assert!((r - 98.4).abs() < 0.5, "the stall counts as 0.1 s a frame: {r}");
        let mut slow = Eta::default();
        for k in 0..5u64 {
            slow.remaining_at(t0 + Duration::from_secs(5 * k), k + 1, 100);
        }
        let r = slow.remaining_at(t0 + Duration::from_secs(25), 6, 100).unwrap();
        assert!((r - 470.0).abs() < 0.5, "5 s a frame stays 5 s a frame: {r}");
    }
}

/// Live progress of a render job (serde for agents / the control channel).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct JobState {
    /// Item being rendered.
    pub current: Option<u64>,
    /// Frames done / total of the current item.
    pub done: u64,
    pub total: u64,
    /// Seconds since the job started / since the current item started.
    pub elapsed: f64,
    pub item_elapsed: f64,
    /// Estimated seconds left for the current item.
    pub remaining: Option<f64>,
    /// Items rendered so far / items in this job.
    pub items_done: usize,
    pub items_total: usize,
    pub finished: bool,
    /// Pause: no frame renders until Continue (or Stop).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub paused: bool,
    /// What limits the current item's export so far (`decode-bound`,
    /// `render-bound`, `encode-bound`, `audio-bound`; after its first 2 s). Older render
    /// workers leave it out.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stage: Option<String>,
    /// The finished items' timings (`{item, …}` with the export's stage times).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub timings: Vec<serde_json::Value>,
}

/// Per-item status changes from the job thread, applied to the project by `poll_render`.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "camelCase")]
pub enum ItemUpdate {
    Started {
        id: u64,
        unix: u64,
    },
    Finished {
        id: u64,
        status: RenderStatus,
        seconds: f64,
        output: Option<String>,
        /// The item's export notes (absent from an older worker's JSON).
        #[serde(default, skip_serializing_if = "ItemNotes::is_empty")]
        notes: ItemNotes,
    },
}

#[derive(Default)]
pub struct JobShared {
    pub cancel: AtomicBool,
    pub state: Mutex<JobState>,
    pub updates: Mutex<Vec<ItemUpdate>>,
    /// The Warp Stabilizer analyses the pre-stage made, for the session.
    pub(crate) warp: crate::analysis::warp_keep::ExportAnalyses,
    /// The pre-stage and the session's background analyses take turns.
    pub(crate) warp_turn: Mutex<crate::analysis::warp::WarpTurn>,
    /// A waiting control request retains its own items across requeue/removal/project edits.
    reply: Mutex<Option<RenderReply>>,
    /// Pause ([`JobShared::set_paused`]).
    pause: Mutex<PauseState>,
    resumed: std::sync::Condvar,
}

/// Since when the render is paused, and for how long it was before.
#[derive(Default)]
struct PauseState {
    since: Option<web_time::Instant>,
    total: std::time::Duration,
}

/// A clock that stands still while the render is paused.
#[derive(Clone, Copy)]
pub(super) struct RunClock {
    start: web_time::Instant,
    paused: std::time::Duration,
}

impl RunClock {
    fn start(shared: &JobShared) -> RunClock {
        RunClock { start: web_time::Instant::now(), paused: shared.paused_for() }
    }

    pub(super) fn seconds(&self, shared: &JobShared) -> f64 {
        self.start.elapsed().saturating_sub(shared.paused_for().saturating_sub(self.paused)).as_secs_f64()
    }
}

#[derive(Default)]
struct RenderReply {
    items: Vec<Value>,
    finished: bool,
}

pub(crate) fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

impl JobShared {
    /// Pause or continue. The render thread holds at its next progress
    /// report ([`JobShared::go_on`]): the frames in flight finish, the output stays open and
    /// Continue goes on writing it.
    pub fn set_paused(&self, on: bool) {
        {
            let mut p = lock(&self.pause);
            match (on, p.since) {
                (true, None) => p.since = Some(web_time::Instant::now()),
                (false, Some(t)) => {
                    p.total += t.elapsed();
                    p.since = None;
                }
                _ => {}
            }
        }
        lock(&self.state).paused = on;
        self.resumed.notify_all();
    }

    /// How long the job has been paused in all.
    pub(super) fn paused_for(&self) -> std::time::Duration {
        let p = lock(&self.pause);
        p.total + p.since.map_or(std::time::Duration::ZERO, |t| t.elapsed())
    }

    /// Called between frames on the render thread: waits while the job is
    /// paused. `false` once it is cancelled (Stop ends a paused render too).
    pub(super) fn go_on(&self) -> bool {
        let mut p = lock(&self.pause);
        while p.since.is_some() && !self.cancel.load(Ordering::Relaxed) {
            // (The timeout: Cancel is a flag of its own.)
            p = self.resumed.wait_timeout(p, std::time::Duration::from_millis(100)).unwrap_or_else(std::sync::PoisonError::into_inner).0;
        }
        !self.cancel.load(Ordering::Relaxed)
    }

    /// Retain the requesting command's items before the UI can edit or replace the queue.
    pub fn retain_reply_items(&self, items: Vec<Value>) {
        *lock(&self.reply) = Some(RenderReply { items, finished: false });
    }

    /// Whether completion and post-render actions have been applied to this run.
    pub fn reply_finished(&self) -> bool {
        lock(&self.reply).as_ref().is_some_and(|reply| reply.finished)
    }

    /// Final items for this run, independent of the current project and any later render.
    pub fn completed_items(&self) -> Option<Vec<Value>> {
        lock(&self.reply).as_ref().filter(|reply| reply.finished).map(|reply| reply.items.clone())
    }

    fn update_reply(&self, updates: &[ItemUpdate]) {
        let mut reply = lock(&self.reply);
        let Some(reply) = reply.as_mut() else { return };
        for update in updates {
            let id = match update {
                ItemUpdate::Started { id, .. } | ItemUpdate::Finished { id, .. } => *id,
            };
            let Some(item) = reply.items.iter_mut().find(|item| item["id"].as_u64() == Some(id)).and_then(Value::as_object_mut) else { continue };
            match update {
                ItemUpdate::Started { unix, .. } => {
                    item.insert("status".into(), json!(RenderStatus::Rendering));
                    item.insert("statusLabel".into(), json!(RenderStatus::Rendering.label()));
                    item.insert("started".into(), json!(unix));
                    item.insert("render_time".into(), Value::Null);
                }
                ItemUpdate::Finished { status, seconds, output, notes, .. } => {
                    item.insert("status".into(), json!(status));
                    item.insert("statusLabel".into(), json!(status_label(status, Some(notes))));
                    // Hollistic: the notes (missing footage) as `renderQueue.list` gives them.
                    if !notes.is_empty() {
                        item.insert("notes".into(), json!(notes.notes));
                        item.insert("warning".into(), json!(notes.warning));
                    }
                    item.insert("render_time".into(), if *status == RenderStatus::Queued { Value::Null } else { json!(seconds) });
                    if let Some(output) = output {
                        item.insert("last_output".into(), json!(output));
                    }
                }
            }
        }
    }

    pub fn snapshot(&self) -> JobState {
        lock(&self.state).clone()
    }
}

/// A running (or finished, not yet polled) render job.
pub struct RenderJob {
    pub shared: Arc<JobShared>,
    thread: Option<std::thread::JoinHandle<()>>,
    /// Rendering in a worker ([`crate::offload`]).
    pub remote: Option<crate::offload::RemoteRender>,
    /// Hollistic: per item, the clips whose frozen Remove Background was gone when the render
    /// started ([`Session::cut_again_in`]): it is cut again, and the finished item says so.
    pub cut_again: Vec<(u64, Vec<String>)>,
}

impl RenderJob {
    pub fn is_finished(&self) -> bool {
        lock(&self.shared.state).finished
    }
    pub fn cancel(&self) {
        self.shared.cancel.store(true, Ordering::Relaxed);
    }
    /// Block until the worker thread ends.
    pub fn wait(&mut self) {
        self.shared.set_paused(false); // A paused thread never ends
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// Everything the worker needs, detached from the session.
struct Work {
    project: Arc<Project>,
    footage: Arc<dyn FootageSource>,
    expr: Option<Arc<dyn ExprHost>>,
    accel: Option<Arc<dyn effectcraft_render::Accelerator>>,
    exporter: Arc<dyn Exporter>,
    storage: Option<Arc<dyn effectcraft_project::render_queue::StorageQuota>>,
    /// Per queue item: one (item with that output module, resolved path) per output module
    /// (and per segment, see [`Session::segments`]).
    items: Vec<Vec<(RenderQueueItem, String)>>,
    /// Settings ▸ General ▸ Switches Affect Nested Comps.
    nested_switches: bool,
    disk: Option<Arc<effectcraft_render::disk_cache::DiskCache>>,
    /// Settings ▸ Memory & CPU ▸ GPU Frames Rendered at Once.
    gpu_frames: Option<usize>,
}

/// Where a relative render output goes when there is no default folder and the project is unsaved:
/// `~/Videos` when it exists, else `~/Movies`, else the home folder itself.
pub(crate) fn default_output_base(home: Option<std::path::PathBuf>) -> Option<std::path::PathBuf> {
    let home = home.filter(|h| !h.as_os_str().is_empty())?;
    // Windows has a Videos folder, not Movies, so an unsaved render was landing in the home folder.
    let videos = home.join("Videos");
    if videos.is_dir() {
        return Some(videos);
    }
    let movies = home.join("Movies");
    Some(if movies.is_dir() { movies } else { home })
}

/// Hollistic: an export error with the system's "… (os error 123)" text said plainly for the
/// common causes (a name Windows refuses, no permission, a full disk, a path too long, a
/// read-only drive, a missing folder, a file in use). Anything else is left as it was.
pub fn plain_os_error(msg: &str) -> String {
    plain_file_error(msg, true)
}

/// Hollistic: a file error with the system's "… (os error N)" text said plainly, for a file being
/// read (`writing` false: import, open, relink: "the file wasn't found") or written (save,
/// export, recordings: "the folder doesn't exist"). The path and the words before the system's
/// own sentence stay; codes without a plain wording are left as they were.
pub fn plain_file_error(msg: &str, writing: bool) -> String {
    let Some(at) = msg.find("(os error ") else { return msg.to_string() };
    let rest = &msg[at + "(os error ".len()..];
    let Some(close) = rest.find(')') else { return msg.to_string() };
    let Ok(code) = rest[..close].trim().parse::<i32>() else { return msg.to_string() };
    let denied = if writing { "Hollistic isn't allowed to write there: choose a folder you can save to" } else { "Hollistic isn't allowed to open it" };
    let plain = if cfg!(windows) {
        match code {
            123 | 161 => "the file name has characters that aren't allowed (such as ? * : \" < > |)",
            5 => denied,
            39 | 112 => "the disk is full: free some space or save to another drive",
            206 => "the path is too long: choose a shorter name or a folder nearer the top of the drive",
            19 => "the drive is read-only",
            2 if !writing => "the file wasn't found",
            2 | 3 => "the folder doesn't exist",
            21 => "the drive isn't ready",
            32 | 33 => "the file is open in another program: close it and try again",
            _ => return msg.to_string(),
        }
    } else {
        match code {
            13 | 1 => denied,
            28 | 122 => "the disk is full: free some space or save to another drive",
            36 | 63 => "the path is too long: choose a shorter name",
            30 => "the drive is read-only",
            2 if !writing => "the file wasn't found",
            2 | 20 => "the folder doesn't exist",
            _ => return msg.to_string(),
        }
    };
    // The system's own sentence sits after the last ": " before it.
    let start = msg[..at].rfind(": ").map_or(0, |i| i + 2);
    let end = at + "(os error ".len() + close + 1;
    let out = format!("{}{plain}{}", &msg[..start], &msg[end..]).replace("I/O error: ", "");
    // "x.mp4: x.mp4: the file wasn't found": the path once.
    let mut parts: Vec<&str> = Vec::new();
    for part in out.split(": ") {
        if parts.last() != Some(&part) {
            parts.push(part);
        }
    }
    parts.join(": ")
}

/// Hollistic: whether command `id` writes the file its error is about (a save, an export, a
/// recording), for [`plain_file_error`]'s wording.
pub fn writes_files(id: &str) -> bool {
    ["save", "export", "render", "record", "collect", "consolidate", "write", "reduce"].iter().any(|w| id.to_ascii_lowercase().contains(w))
}

/// Hollistic: an output naming a folder (ending in a separator, or an existing folder) is a file
/// named after the sequence in that folder: `D:\Videos` wrote `D:\Videos.mp4` or `\.mp4.mp4`.
pub(crate) fn folder_output(path: String, comp_name: &str) -> String {
    let ends_in_separator = path.ends_with('/') || path.ends_with('\\');
    let p = std::path::Path::new(&path);
    if !ends_in_separator && !(p.is_absolute() && p.is_dir()) {
        return path;
    }
    // The sequence's name as a file name (no separators or characters Windows refuses).
    let mut name: String = comp_name.chars().map(|c| if c.is_control() || r#"<>:"/\|?*"#.contains(c) { '_' } else { c }).collect();
    name = name.trim().trim_end_matches('.').to_string();
    if name.is_empty() {
        name = "Export".into();
    }
    p.join(name).to_string_lossy().into_owned()
}

/// Bits per channel an output format writes for a project bit depth (named in the file when
/// Settings ▸ Export ▸ Append Bit Depth to File Name is on).
pub fn output_bits(format: OutputFormat, depth: effectcraft_project::BitDepth) -> u32 {
    use effectcraft_project::BitDepth;
    let project = match depth {
        BitDepth::Bpc8 => 8,
        BitDepth::Bpc16 => 16,
        BitDepth::Bpc32 => 32,
    };
    match format {
        // The default; a module's half float ([`OutputModule::exr_bit_depth`]) is read where the
        // module is known.
        OutputFormat::ExrSequence => 32,
        OutputFormat::PngSequence | OutputFormat::TiffSequence => project.min(16),
        OutputFormat::ProRes => 10,
        OutputFormat::Wav | OutputFormat::Aiff => 16,
        _ => 8,
    }
}

/// The bytes an output writes per frame, estimated from its data rate (H.264 bitrate, Apple's
/// published ProRes target rates at 1080p29.97 scaled by frame size, typical rates otherwise).
pub fn bytes_per_frame(om: &OutputModule, w: u32, h: u32, fps: f64) -> f64 {
    use effectcraft_project::render_queue::ProResProfile::*;
    let fps = fps.max(1.0);
    let px = (w as f64 * h as f64) / (1920.0 * 1080.0);
    let mbps = |m: f64| m * 1_000_000.0 / 8.0;
    match om.format {
        OutputFormat::H264 | OutputFormat::Hevc | OutputFormat::Av1 => om.effective_bitrate_kbps(w, h, fps) as f64 * 1000.0 / 8.0 / fps,
        OutputFormat::ProRes => {
            let rate = match om.prores_profile {
                Proxy => 45.0,
                Lt => 102.0,
                Standard => 147.0,
                Hq => 220.0,
                P4444 => 330.0,
                P4444Xq => 500.0,
            };
            mbps(rate) * px / 29.97
        }
        // 24-bit RGB rows padded to even bytes, or 32-bit ARGB.
        OutputFormat::Uncompressed => {
            let bpp = if om.channels == effectcraft_project::render_queue::Channels::Rgba { 4 } else { 3 };
            ((w as u64 * bpp).next_multiple_of(2) * h as u64) as f64
        }
        // An 18-byte header and 24-bit BGR, 32-bit BGRA or 8-bit grey (Alpha) pixels, uncompressed.
        OutputFormat::TargaSequence => {
            use effectcraft_project::render_queue::Channels;
            let bpp = match om.channels {
                Channels::Rgb => 3,
                Channels::Rgba => 4,
                Channels::Alpha => 1,
            };
            (18 + w as u64 * h as u64 * bpp) as f64
        }
        // The bitrate the encoder targets when one is set (`webm_target_kbps`).
        OutputFormat::WebM => om.webm_target_kbps().map_or(mbps(8.0) * px, |k| f64::from(k) * 125.0) / fps,
        OutputFormat::Gif => w as f64 * h as f64 * 0.5,
        // The writer's layout (`export::webm::audio_file`): the clamped rate,
        // 1 or 2 channels, 2 / 3 / 4 bytes a sample.
        OutputFormat::Wav | OutputFormat::Aiff => {
            use effectcraft_project::render_queue::AudioFormat;
            let bytes = match om.audio_format {
                AudioFormat::S16 => 2.0,
                AudioFormat::S24 => 3.0,
                AudioFormat::F32 => 4.0,
            };
            f64::from(om.audio_sample_rate.clamp(8_000, 192_000)) * if om.audio_channels == 1 { 1.0 } else { 2.0 } * bytes / fps
        }
        _ => w as f64 * h as f64 * 3.0,
    }
}

fn unix_now() -> u64 {
    web_time::SystemTime::now().duration_since(web_time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

/// Render `items` with the session's footage, expressions and GPU (a worker's render). A
/// future: with deferred GPU readbacks (a browser job worker) each frame awaits the device
/// between its passes.
pub(crate) async fn run_items(
    s: &Session,
    exporter: Arc<dyn Exporter>,
    items: Vec<Vec<(RenderQueueItem, String)>>,
    shared: &Arc<JobShared>, // The export's ticket reads its Cancel
    notify: &mut dyn FnMut(&JobShared),
) {
    let work = Work {
        project: s.project.clone(),
        footage: s.footage.clone(),
        expr: s.expr.clone(),
        accel: s.accel.clone(),
        exporter,
        storage: s.storage_quota.clone(),
        items,
        nested_switches: s.prefs.general.switches_affect_nested_comps,
        disk: s.disk_cache.clone(),
        gpu_frames: s.prefs.memory.gpu_frames(),
    };
    run_work(work, shared, notify).await;
}

async fn run_work(w: Work, shared: &Arc<JobShared>, notify: &mut dyn FnMut(&JobShared)) {
    // A final render that refined soft edges inline doesn't know when its pass
    // ends: the matting network goes when the job does.
    let matted = effectcraft_render::cutout_model::matted();
    run_items_work(w, shared, notify).await;
    effectcraft_render::cutout_model::matte_release_since(matted, effectcraft_effects::autocutout::edges::MATTE_MODEL);
}

async fn run_items_work(mut w: Work, shared: &Arc<JobShared>, notify: &mut dyn FnMut(&JobShared)) {
    let t0 = RunClock::start(shared);
    let items = std::mem::take(&mut w.items); // The pre-stage writes into `w.project`
    {
        let mut s = lock(&shared.state);
        s.items_total = items.len();
    }
    let caches = RunCaches::default();
    // Its own handle: `prepare_drawings` borrows the work mutably.
    let run_accel = w.accel.clone();
    let _run_end = RunEnd(run_accel.as_deref());
    // Stop ends the item it interrupts; the ones after it stay queued,
    // as in After Effects, so the next Render goes on with them.
    let mut stopped = false;
    for (k, modules) in items.iter().enumerate() {
        let Some((item, _)) = modules.first() else { continue };
        if !shared.go_on() {
            let notes = ItemNotes::default();
            let status = if stopped { RenderStatus::Queued } else { RenderStatus::UserStopped };
            stopped = true;
            lock(&shared.updates).push(ItemUpdate::Finished { id: item.id, status, seconds: 0.0, output: None, notes });
            continue;
        }
        let t1 = RunClock::start(shared);
        lock(&shared.updates).push(ItemUpdate::Started { id: item.id, unix: unix_now() });
        {
            let mut s = lock(&shared.state);
            s.current = Some(item.id);
            s.done = 0;
            s.total = 0;
            s.items_done = k;
            s.remaining = None;
            s.stage = None;
        }
        notify(shared);
        if !prepare_drawings(&mut w, modules, item.id, shared, notify) {
            stopped |= was_stopped(shared, item.id);
            continue; // Flow Retime's pending drawings first (a failure stops the item)
        }
        // Every output module encodes the same frames (Composition ▸ Add Output Module); the
        // first module's file is the item's output.
        let mut r: Result<ExportResult, String> = Err("no output module".into());
        let renderer = Mutex::new(None);
        let mut notes = ItemNotes::default();
        // Two or more modules render once when they can; else one by one.
        let one_by_one: &[(RenderQueueItem, String)] = match many::export_shared(&w, modules, item.id, shared, notify, (t0, t1), (&caches, &renderer)).await {
            Some((rr, nn)) => {
                (r, notes) = (rr, nn);
                &[]
            }
            None => modules,
        };
        for (mi, (mitem, path)) in one_by_one.iter().enumerate() {
            let name = w.project.item(mitem.comp).map(|i| i.name.clone()).unwrap_or_default();
            let index = w.project.render_queue.iter().position(|i| i.id == mitem.id).map_or(0, |i| i + 1);
            let job = ExportJob {
                project: &w.project,
                footage: w.footage.as_ref(),
                expr: w.expr.as_deref(),
                accel: w.accel.as_deref(),
                item: mitem,
                path,
                storage: w.storage.as_deref(),
                label: format!("#{index} {name} (output module {})", mi + 1),
                nested_switches: w.nested_switches,
                disk: w.disk.clone(),
                caches: Some(&caches),
                renderer: Some(&renderer),
                gpu_frames: w.gpu_frames,
            };
            // The export's AI ticket, cancelled by the job's Cancel (read by every
            // AI wait) and by the watch; the exporter's threads take it from this one.
            let ticket = {
                let sh = shared.clone();
                effectcraft_render::ai::Ticket::linked(effectcraft_render::ai::RANK_UNTAGGED, move || sh.cancel.load(Ordering::Relaxed))
            };
            let mut ai = AiFailWatch::for_ticket(ticket.clone());
            let entered = effectcraft_render::ai::enter(Some(ticket));
            // `export_staged`: the progress carries the running bottleneck word.
            let mut eta = Eta::default();
            let rr = w
                .exporter
                .export_staged(&job, &mut |done, total, stage| {
                    {
                        let mut s = lock(&shared.state);
                        s.done = done;
                        s.total = total;
                        s.elapsed = t0.seconds(shared);
                        s.item_elapsed = t1.seconds(shared);
                        s.remaining = eta.remaining_without(shared.paused_for(), done, total);
                        s.stage = stage.map(str::to_string);
                    }
                    notify(shared);
                    ai.ok() && shared.go_on()
                })
                .await;
            drop(entered);
            let rr = ai.result(rr);
            // Each output module's timings, for `render --timings`.
            if let Ok(ExportResult { timings: Some(t), .. }) = &rr {
                let mut t = t.clone();
                if let Some(o) = t.as_object_mut() {
                    o.insert("item".into(), serde_json::json!(item.id));
                    o.insert("outputModule".into(), serde_json::json!(mi + 1));
                }
                lock(&shared.state).timings.push(t);
            }
            if let Ok(res) = &rr {
                notes.add(res);
            }
            match rr {
                Ok(res) if mi == 0 => r = Ok(res),
                Ok(_) => {}
                Err(e) => {
                    r = Err(e);
                    break;
                }
            }
        }
        let seconds = t1.seconds(shared);
        let up = match r {
            Ok(res) => ItemUpdate::Finished { id: item.id, status: RenderStatus::Done, seconds, output: Some(res.path), notes },
            Err(e) if e == CANCELLED => ItemUpdate::Finished { id: item.id, status: RenderStatus::UserStopped, seconds, output: None, notes },
            Err(e) => {
                log::warn!("render queue: item {} failed: {e}", item.id);
                ItemUpdate::Finished { id: item.id, status: RenderStatus::Failed(e), seconds, output: None, notes }
            }
        };
        stopped |= matches!(up, ItemUpdate::Finished { status: RenderStatus::UserStopped, .. });
        lock(&shared.updates).push(up);
        notify(shared);
    }
    let elapsed = t0.seconds(shared);
    let mut s = lock(&shared.state);
    s.items_done = items.len();
    s.current = None;
    s.elapsed = elapsed;
    s.finished = true;
    s.paused = false;
}

/// Whether item `id` just ended as stopped. (Its update can already have
/// been taken by the session, which only a stopped job's `cancel` still tells.)
fn was_stopped(shared: &JobShared, id: u64) -> bool {
    let last = lock(&shared.updates)
        .iter()
        .rev()
        .find_map(|u| if let ItemUpdate::Finished { id: i, status, .. } = u { (*i == id).then(|| *status == RenderStatus::UserStopped) } else { None });
    last.unwrap_or_else(|| shared.cancel.load(Ordering::Relaxed))
}

/// Before an item's first frame: Flow Retime's pending drawings analyses of its
/// comps (and the comps they nest), with "Analysing drawings for <layer>" as the progress note.
/// A failed analysis finishes the item as failed, naming the layer; a stop, as
/// stopped. `false`: the item is finished.
fn prepare_drawings(w: &mut Work, modules: &[(RenderQueueItem, String)], id: u64, shared: &JobShared, notify: &mut dyn FnMut(&JobShared)) -> bool {
    let comps: Vec<ItemId> = modules.iter().map(|(m, _)| m.comp).collect();
    let mut note = |n: &str| {
        lock(&shared.state).stage = Some(n.to_string());
        notify(shared);
    };
    // First the queued Warp Stabilizer analyses, into the project the item renders
    // (an export never renders a queued analysis as a pass-through: a failure stops the item).
    let stop = || !shared.go_on(); // Pause holds the pre-stages too
    let r = crate::analysis::warp_keep::prepare(&mut w.project, &w.footage, &w.expr, &comps, &shared.warp_turn, &mut note, &stop)
        .map(|made| lock(&shared.warp).extend(made));
    lock(&shared.warp_turn).claimed.clear(); // What it made is in `shared.warp` now
    // The stages below read the project as the item's Render Settings render it
    // (Effects ▸ All On renders a layer whose Effects switch is off), one copy per override set.
    let groups = crate::audio_cache::rendered_as(&w.project, w.exporter.as_ref(), modules.iter().map(|m| &m.0));
    let each = |f: &mut dyn FnMut(&Project) -> Result<usize, String>| groups.iter().try_for_each(|(copy, _)| f(copy.as_ref().unwrap_or(&w.project)).map(drop));
    // The drawings on copies keyed by every override (Frame Blending too).
    let r = r.and_then(|_| {
        let drawn = crate::audio_cache::rendered_as_drawn(&w.project, w.exporter.as_ref(), modules.iter().map(|m| &m.0));
        drawn.iter().try_for_each(|(copy, _)| {
            effectcraft_render::flow_drawings::prepare(copy.as_ref().unwrap_or(&w.project), w.footage.as_ref(), &comps, &mut note, &stop).map(drop)
        })
    });
    // Then the cached audio effects' missing chunks (an export never writes the dry sound).
    let r = r.and_then(|_| crate::audio_cache::prepare_render(&w.project, &groups, w.footage.as_ref(), w.expr.as_deref(), &mut note, &stop));
    // Then Remove Background's missing masks (a failure stops the item, naming the layer).
    // Only within the item's rendered time span (the union of its modules' spans).
    let within = modules.iter().filter_map(|(m, _)| w.project.comp(m.comp).map(|c| m.settings.span(c))).reduce(|(a1, b1), (a2, b2)| (a1.min(a2), b1.max(b2)));
    let r = r.and_then(|_| each(&mut |p| crate::cutout_job::prepare_within(p, w.footage.as_ref(), w.expr.as_deref(), &comps, within, &mut note, &stop)));
    lock(&shared.state).stage = None;
    let status = match r {
        Ok(_) => return true,
        Err(e) if e == effectcraft_render::flow_drawings::CANCELLED => RenderStatus::UserStopped,
        Err(e) => RenderStatus::Failed(e),
    };
    lock(&shared.updates).push(ItemUpdate::Finished { id, status, seconds: 0.0, output: None, notes: ItemNotes::default() });
    notify(shared);
    false
}

impl Session {
    /// The project's name for `[projectName]` (file stem, or "Untitled Project").
    pub fn project_name(&self) -> String {
        self.path
            .as_deref()
            .and_then(|p| std::path::Path::new(p).file_stem())
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "Untitled Project".into())
    }

    /// The output path of a queue item: template tokens expanded, ending in the format's
    /// extension exactly once ([`OutputFormat::with_extension`]), relative paths resolved against
    /// the project's folder (an unsaved project's against ~/Videos, ~/Movies, or home). `None` when the comp is gone or the
    /// output is empty ("Needs Output").
    pub fn resolve_output(&self, item: &RenderQueueItem) -> Option<String> {
        let comp = self.project.comp(item.comp)?;
        let name = self.project.item(item.comp).map(|i| i.name.clone()).unwrap_or_default();
        let tpl = item.output.output.trim();
        if tpl.is_empty() {
            return None;
        }
        let (w, h) = item.output.output_size(comp, &item.settings);
        let rate = item.settings.rate(comp);
        let n = item.settings.frame_count(comp) as i64;
        let f0 = item.settings.first_frame(comp);
        let pname = self.project_name();
        let vars =
            TemplateVars { comp_name: &name, project_name: &pname, width: w, height: h, frame_rate: rate.as_f64(), start_frame: f0, end_frame: f0 + n - 1 };
        // The format's extension exactly once, whatever the name or a save dialog added.
        let expanded = folder_output(expand_template(tpl, item.output.format, &vars), &name);
        let p = item.output.format.with_extension(&expanded);
        let path = std::path::Path::new(&p);
        if path.is_absolute() {
            return Some(p);
        }
        // Settings ▸ Export ▸ Default Output Folder, else the project's folder.
        let folder = self.prefs.export.default_output_folder.trim();
        let base = (!folder.is_empty()).then(|| std::path::PathBuf::from(folder));
        // A project saved under a bare filename has the empty path as its parent. It sits in the
        // working directory, so resolve against that rather than falling through to the
        // unsaved-project default below.
        let base = base.or_else(|| {
            self.path
                .as_deref()
                .and_then(|s| std::path::Path::new(s).parent())
                .map(|d| if d.as_os_str().is_empty() { std::path::PathBuf::from(".") } else { d.to_path_buf() })
        });
        // Unsaved project: ~/Videos when it exists, else ~/Movies, else the home folder (as FilmCraft's exports do).
        // The working directory is `/` for an app started from the macOS Finder, where nothing can be written.
        let home = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")).map(std::path::PathBuf::from);
        let base = base.or_else(|| default_output_base(home));
        // (the web has no working directory: relative outputs land in its virtual root)
        let base = base.or_else(|| std::env::current_dir().ok()).or_else(|| cfg!(target_arch = "wasm32").then(|| "/".into()))?;
        Some(base.join(path).to_string_lossy().to_string())
    }

    /// Settings ▸ Export ▸ Segment Sequences / Segment Movie Files: the (item, path) outputs one
    /// output module writes. Sequences go into numbered folders of Files per Segment frames each
    /// (`out/Comp 1_001/Comp 1_00000.png`…); movies into numbered files of about Segment Size MB
    /// each (`Comp 1_001.mp4`…), cut at the frame count the output's data rate gives.
    pub fn segments(&self, item: &RenderQueueItem, path: &str) -> Vec<(RenderQueueItem, String)> {
        let Some(comp) = self.project.comp(item.comp) else { return vec![(item.clone(), path.to_string())] };
        let fmt = item.output.format;
        let frames = item.settings.frame_count(comp);
        // The written size (Crop, Resize, codec rounding), whose data rate fills the file.
        let (w, h) = item.output.output_size(comp, &item.settings);
        let fps = item.settings.rate(comp).as_f64();
        let bpf = bytes_per_frame(&item.output, w, h, fps) + self.audio_bytes_per_frame(item, path, fps);
        let Some(per) = self.prefs.segment_frames(frames, fmt.is_sequence(), bpf) else { return vec![(item.clone(), path.to_string())] };
        let p = std::path::Path::new(path);
        let dir = p.parent().map(|d| d.to_path_buf()).unwrap_or_default();
        let stem = p.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
        let ext = p.extension().map(|s| s.to_string_lossy().to_string());
        let rate = item.settings.rate(comp);
        let f0 = item.settings.first_frame(comp);
        let mut out = vec![];
        let mut i = 0;
        let mut k = 1;
        while i < frames {
            let n = per.min(frames - i);
            let mut m = item.clone();
            let (start, end) = (rate.tick_of(f0 + i as i64), rate.tick_of(f0 + (i + n) as i64));
            m.settings.time_span = effectcraft_project::render_queue::TimeSpan::Custom { start, end };
            let seg = if fmt.is_sequence() {
                let base = stem.trim_end_matches(['#', '[', ']', '_']).to_string();
                let folder = dir.join(format!("{base}_{k:03}"));
                folder.join(p.file_name().map(|f| f.to_string_lossy().to_string()).unwrap_or_default())
            } else {
                dir.join(match &ext {
                    Some(e) => format!("{stem}_{k:03}.{e}"),
                    None => format!("{stem}_{k:03}"),
                })
            };
            out.push((m, seg.to_string_lossy().to_string()));
            i += n;
            k += 1;
        }
        out
    }

    /// The bytes per frame of the sound track a segmented movie writes beside its
    /// video: the exporter's rule (Audio Output, the comp's sound) and its encoder's rate, asked
    /// with the job `start_render` would build. 0 without an exporter, for sequences, or with
    /// Segment Movie Files off.
    fn audio_bytes_per_frame(&self, item: &RenderQueueItem, path: &str, fps: f64) -> f64 {
        let Some(exporter) = self.exporter.as_ref().filter(|_| self.prefs.export.segment_movies && !item.output.format.is_sequence()) else { return 0.0 };
        let job = ExportJob {
            project: &self.project,
            footage: self.footage.as_ref(),
            expr: self.expr.as_deref(),
            accel: self.accel.as_deref(),
            item,
            path,
            storage: self.storage_quota.as_deref(),
            label: String::new(),
            nested_switches: self.prefs.general.switches_affect_nested_comps,
            disk: None,
            caches: None,
            renderer: None,
            gpu_frames: None,
        };
        exporter.audio_bitrate(&job).max(0.0) / 8.0 / fps.max(1.0)
    }

    /// Whether a render job is running.
    pub fn is_rendering(&self) -> bool {
        self.render_job.as_ref().is_some_and(|j| !j.is_finished())
    }

    /// Live job progress.
    pub fn render_progress(&self) -> Option<JobState> {
        self.render_job.as_ref().map(|j| j.shared.snapshot())
    }

    /// The (item, resolved output path) of each output of `it`: one per output module and, with
    /// Segment Sequences / Segment Movie Files, per segment. `formats`: the ones that can be
    /// written (`None`: all). Fails with the status the item gets instead.
    pub(crate) fn outputs_of(&self, it: &RenderQueueItem, formats: Option<&[OutputFormat]>) -> Result<Vec<(RenderQueueItem, String)>, RenderStatus> {
        let mut modules = vec![];
        for om in it.output_modules() {
            let mut m = it.clone();
            m.output = om.clone();
            match self.resolve_output(&m) {
                Some(p) if formats.is_none_or(|f| f.contains(&om.format)) => {
                    // Settings ▸ Export: Append Bit Depth to File Name, Segment Sequences /
                    // Movie Files.
                    let bits =
                        if om.format == OutputFormat::ExrSequence { om.exr_bit_depth.bits() } else { output_bits(om.format, self.project.settings.bit_depth) };
                    let p = self.prefs.output_name(&p, bits);
                    modules.extend(self.segments(&m, &p));
                }
                Some(_) => return Err(RenderStatus::Failed(format!("{} export is not available", om.format.label()))),
                None if self.project.comp(it.comp).is_none() => return Err(RenderStatus::Failed("composition missing".into())),
                None => return Err(RenderStatus::NeedsOutput),
            }
        }
        Ok(modules)
    }

    /// Hollistic: the footage files composition `comp` shows between `from` and `to` (its
    /// precomps too) that are offline: missing, or flagged missing by the footage check. An
    /// export renders them black, so it says so first. File names, sorted, each once.
    pub fn missing_footage_in(&self, comp: ItemId, from: effectcraft_time::Tick, to: effectcraft_time::Tick) -> Vec<String> {
        self.offline_footage_in(comp, from, to).into_iter().map(|(file, _)| file).collect()
    }

    /// [`Session::missing_footage_in`] with each file's stored path: `(file name, path)`.
    fn offline_footage_in(&self, comp: ItemId, from: effectcraft_time::Tick, to: effectcraft_time::Tick) -> Vec<(String, String)> {
        use effectcraft_project::FootageKind;
        use effectcraft_time::Tick;
        let mut out: Vec<(String, String)> = vec![];
        let mut seen: Vec<ItemId> = vec![];
        let mut todo: Vec<(ItemId, Tick, Tick, u32)> = vec![(comp, from, to, 0)];
        while let Some((cid, a, b, depth)) = todo.pop() {
            let Some(c) = self.project.comp(cid) else { continue };
            for l in c.layers.iter().filter(|l| l.in_point < b && a < l.out_point && l.switches.video | l.switches.audio) {
                let Some(id) = l.source.item() else { continue };
                match self.project.item(id).map(|i| (&i.kind, &i.name)) {
                    Some((ItemKind::Footage(f), name)) if f.kind != FootageKind::Data && !f.path.is_empty() => {
                        let gone = f.missing || !self.stored_paths.exists(self.services.as_ref(), &f.path);
                        let file = std::path::Path::new(&f.path).file_name().map_or_else(|| name.clone(), |n| n.to_string_lossy().into_owned());
                        if gone && !out.iter().any(|(n, _)| *n == file) {
                            out.push((file, f.path.clone()));
                        }
                    }
                    // A precomp over the part of it the layer shows (whole when retimed).
                    Some((ItemKind::Comp(_), _)) if depth < 16 && !seen.contains(&id) => {
                        seen.push(id);
                        todo.push((id, Tick(i64::MIN), Tick(i64::MAX), depth + 1));
                    }
                    _ => {}
                }
            }
        }
        out.sort();
        out
    }

    /// [`Session::missing_footage_in`] over what render queue item `it` exports.
    pub fn missing_footage_for(&self, it: &RenderQueueItem) -> Vec<String> {
        self.offline_footage_for(it).into_iter().map(|(file, _)| file).collect()
    }

    /// [`Session::missing_footage_for`] with each file's stored path: `(file name, path)`.
    fn offline_footage_for(&self, it: &RenderQueueItem) -> Vec<(String, String)> {
        let Some(c) = self.project.comp(it.comp) else { return vec![] };
        let (a, b) = it.settings.span(c);
        self.offline_footage_in(it.comp, a, b)
    }

    /// Hollistic: the clips in `comp` between `from` and `to` (and in its precomps) whose Remove
    /// Background is frozen but whose frozen frames' index is gone or changed (an emptied cache
    /// folder, a deleted sidecar folder), or that show frames there that
    /// weren't frozen: a render cuts them with the model again.
    pub fn cut_again_in(&self, comp: ItemId, from: effectcraft_time::Tick, to: effectcraft_time::Tick) -> Vec<String> {
        use effectcraft_effects::autocutout::{self as ac, frozen};
        use effectcraft_time::Tick;
        let mut out: Vec<String> = vec![];
        let mut seen: Vec<ItemId> = vec![];
        let mut todo: Vec<(ItemId, Tick, Tick, u32)> = vec![(comp, from, to, 0)];
        while let Some((cid, a, b, depth)) = todo.pop() {
            let Some(c) = self.project.comp(cid) else { continue };
            for l in c.layers.iter().filter(|l| l.in_point < b && a < l.out_point && l.switches.video) {
                // A layer whose effects are switched off cuts nothing.
                // And one that shows frames in the range Freeze didn't make (a
                // clip lengthened past its frozen frames).
                let within = (a != Tick(i64::MIN) || b != Tick(i64::MAX)).then_some((a, b));
                let gone = l.switches.effects
                    && l.effects().is_some_and(|fx| {
                        fx.groups().filter(|g| g.match_id == ac::ID && g.enabled).any(|g| {
                            let params = crate::roto::params_static(g);
                            frozen::is_frozen(&params)
                                && (!frozen::intact(&params) || {
                                    let shown =
                                        crate::cutout_job::shown_in(&self.project, self.footage.as_ref(), self.expr.as_deref(), cid, l.id, &params, within);
                                    frozen::missing(&params, &shown).is_some_and(|m| !m.is_empty())
                                })
                        })
                    });
                if gone && !out.contains(&l.name) {
                    out.push(l.name.clone());
                }
                if let Some(id) = l.source.item()
                    && depth < 16
                    && !seen.contains(&id)
                    && matches!(self.project.item(id).map(|i| &i.kind), Some(ItemKind::Comp(_)))
                {
                    seen.push(id);
                    todo.push((id, Tick(i64::MIN), Tick(i64::MAX), depth + 1));
                }
            }
        }
        out.sort();
        out
    }

    /// What the next Render would write: for each queued item its [`Session::outputs_of`], and
    /// the status of each queued item that has none.
    pub(crate) fn queued_outputs(&self, formats: &[OutputFormat]) -> (Vec<Vec<(RenderQueueItem, String)>>, Vec<(u64, RenderStatus)>) {
        let (mut items, mut problems) = (Vec::new(), Vec::new());
        for it in self.project.render_queue.iter().filter(|i| i.is_queued()) {
            match self.outputs_of(it, Some(formats)) {
                Ok(modules) => items.push(modules),
                Err(status) => problems.push((it.id, status)),
            }
        }
        (items, problems)
    }

    /// Start rendering every queued item, refusing outputs that replace footage, proxies or
    /// the project file. Other existing outputs keep the exporter's usual replacement policy.
    /// `wait`: block until done, otherwise render in the background and poll regularly.
    pub fn start_render(&mut self, wait: bool) -> Result<Vec<u64>, String> {
        let offload = self.offload.clone().filter(|_| !wait);
        let wait = wait || (cfg!(target_arch = "wasm32") && offload.is_none());
        if self.is_rendering() {
            return Err("a render is already in progress".into());
        }
        self.poll_render();
        let exporter = self.exporter.clone().ok_or("export is not available in this build")?;
        let formats = exporter.formats();
        let (mut items, mut problems) = self.queued_outputs(&formats);
        let refused = self.check_outputs(&items);
        // Two outputs of this job on one file: the render would replace its own output, so it is
        // refused before anything is written (the items refused above take no part).
        if let Some(refusal) = crate::output_guard::duplicate_refusal(&self.duplicate_outputs(&items, &refused)?) {
            return Err(refusal);
        }
        items.retain(|modules| modules.first().is_none_or(|(it, _)| !refused.iter().any(|r| r.item == it.id)));
        problems.extend(refused.iter().map(|r| (r.item, RenderStatus::Failed(r.reason.clone()))));
        if !problems.is_empty() {
            self.edit_without_undo(|p| {
                for (id, st) in problems {
                    if let Some(i) = p.render_queue.iter_mut().find(|i| i.id == id) {
                        i.status = st;
                    }
                }
            });
            self.bump();
        }
        if let Some(first) = refused.first() {
            let message = if refused.len() == 1 {
                format!("Not rendered: {}", first.reason)
            } else {
                format!("{} items were not rendered; first: {}", refused.len(), first.reason)
            };
            self.events.push(Event::Toast { message, error: true });
        }
        if items.is_empty() {
            return Err(match refused.as_slice() {
                [] => "nothing is queued: add a composition (File ▸ Add to Render Queue) and tick Render".into(),
                [only] => only.reason.clone(),
                [first, ..] => format!("{} items would replace files the project reads; first: {}", refused.len(), first.reason),
            });
        }
        let ids: Vec<u64> = items.iter().filter_map(|m| m.first().map(|(i, _)| i.id)).collect();
        // Hollistic: before anything renders (an automatic Freeze may land meanwhile).
        let cut_again: Vec<(u64, Vec<String>)> = items
            .iter()
            .filter_map(|m| m.first().map(|(it, _)| it))
            .filter_map(|it| {
                let c = self.project.comp(it.comp)?;
                let (a, b) = it.settings.span(c);
                let names = self.cut_again_in(it.comp, a, b);
                (!names.is_empty()).then_some((it.id, names))
            })
            .collect();
        if let Some(off) = offload {
            let id = crate::offload::next_id();
            let inbox = Arc::new(crate::offload::Inbox::default());
            let req = crate::offload::WorkerRequest {
                id,
                project: self.project.to_json(),
                files: crate::offload::footage_files(&self.project),
                job: crate::offload::WorkerJob::Render { items },
            };
            off.start(req, inbox.clone())?;
            let shared = Arc::new(JobShared::default());
            lock(&shared.state).items_total = ids.len();
            self.render_job = Some(RenderJob { shared, thread: None, remote: Some(crate::offload::RemoteRender { id, inbox, ids: ids.clone() }), cut_again });
            self.park_caches(); // Hollistic
            self.poll_render();
            return Ok(ids);
        }
        let work = Work {
            project: self.project.clone(),
            footage: self.footage.clone(),
            expr: self.expr.clone(),
            accel: self.accel.clone(),
            exporter,
            storage: self.storage_quota.clone(),
            items,
            nested_switches: self.prefs.general.switches_affect_nested_comps,
            disk: self.disk_cache.clone(),
            gpu_frames: self.prefs.memory.gpu_frames(),
        };
        let shared = Arc::new(JobShared::default());
        lock(&shared.warp_turn).running = self.running_warp();
        lock(&shared.warp_turn).seeds = self.warp_seeds.clone(); // Hollistic (warp reuse)
        if wait {
            // Hollistic: the job first, so the caches are parked while it runs.
            self.render_job = Some(RenderJob { shared: shared.clone(), thread: None, remote: None, cut_again });
            self.park_caches();
            effectcraft_render::passes::block_on(run_work(work, &shared, &mut |_| {}));
        } else {
            let sh = shared.clone();
            let thread = render_thread_builder()
                .spawn(move || {
                    let pending: Vec<u64> = work.items.iter().filter_map(|modules| modules.first().map(|(item, _)| item.id)).collect();
                    if let Err(error) = crate::guard::guarded("render worker", || {
                        effectcraft_render::passes::block_on(run_work(work, &sh, &mut |_| {}));
                        Ok(())
                    }) {
                        let completed = lock(&sh.state).items_done;
                        let mut updates = lock(&sh.updates);
                        for id in pending.into_iter().skip(completed) {
                            if !updates.iter().any(|u| matches!(u, ItemUpdate::Finished { id: done, .. } if *done == id)) {
                                let (status, notes) = (RenderStatus::Failed(error.to_string()), ItemNotes::default());
                                updates.push(ItemUpdate::Finished { id, status, seconds: 0.0, output: None, notes });
                            }
                        }
                        lock(&sh.state).finished = true;
                    }
                })
                .map_err(|e| e.to_string())?;
            self.render_job = Some(RenderJob { shared, thread: Some(thread), remote: None, cut_again });
            self.park_caches(); // Hollistic
        }
        self.poll_render();
        Ok(ids)
    }

    /// Hollistic: park the editor's RAM caches for the render job just set (`Session::cache_budgets`):
    /// the layer cache shrinks now; the RAM preview follows at the frontend's next budget sync
    /// (once a second). The in-flight frame budget keeps its unparked size.
    fn park_caches(&mut self) {
        self.apply_cache_budgets();
        crate::hardware::apply_frame_budget(self);
        log::info!("export: the editor's caches are parked while it runs: {:?}", self.cache_budgets());
    }

    /// Hollistic: the render job was dropped: the budgets come back.
    pub(crate) fn unpark_caches(&mut self) {
        self.apply_cache_budgets();
        crate::hardware::apply_frame_budget(self);
    }

    /// Pause the running render, or continue it (`None`: the other one).
    /// Returns whether it is paused now. Refused in a worker (the browser build), which takes no
    /// messages between frames.
    pub fn pause_render(&mut self, on: Option<bool>) -> Result<bool, String> {
        let job = self.render_job.as_ref().filter(|j| !j.is_finished()).ok_or("nothing is rendering")?;
        if job.remote.is_some() {
            return Err("this build renders in a worker, which can't pause; Stop ends the render".into());
        }
        let on = on.unwrap_or(!job.shared.snapshot().paused);
        job.shared.set_paused(on);
        Ok(on)
    }

    /// Stop the running render (the current item becomes "User Stopped").
    pub fn stop_render(&mut self) -> bool {
        match &self.render_job {
            Some(j) if !j.is_finished() => {
                j.cancel();
                if let Some(r) = &j.remote {
                    // A worker can't be interrupted mid-frame: terminate it and stop what's left.
                    if let Some(off) = &self.offload {
                        off.cancel(r.id);
                    }
                    self.drain_remote_render();
                    let Some(j) = self.render_job.as_ref() else { return true };
                    let Some(r) = j.remote.as_ref() else { return true };
                    let finished: Vec<u64> =
                        lock(&j.shared.updates).iter().filter_map(|u| if let ItemUpdate::Finished { id, .. } = u { Some(*id) } else { None }).collect();
                    // The interrupted item is stopped, the rest stay queued.
                    let mut stopped = lock(&j.shared.updates).iter().any(|u| matches!(u, ItemUpdate::Finished { status: RenderStatus::UserStopped, .. }));
                    for id in &r.ids {
                        let done = finished.contains(id)
                            || self.project.render_queue.iter().any(|i| i.id == *id && matches!(i.status, RenderStatus::Done | RenderStatus::Failed(_)));
                        if !done {
                            let status = if stopped { RenderStatus::Queued } else { RenderStatus::UserStopped };
                            stopped = true;
                            let notes = ItemNotes::default();
                            lock(&j.shared.updates).push(ItemUpdate::Finished { id: *id, status, seconds: 0.0, output: None, notes });
                        }
                    }
                    lock(&j.shared.state).finished = true;
                }
                true
            }
            _ => false,
        }
    }

    /// Apply job updates to the queue items; drop the job once it finished. Returns whether
    /// anything changed. Frontends call this every frame while rendering.
    pub fn poll_render(&mut self) -> bool {
        self.drain_remote_render();
        let Some(job) = &self.render_job else { return false };
        // Observe completion before draining updates so a worker finishing between the two
        // reads cannot leave its final item statuses behind when this job is removed.
        let finished = job.is_finished();
        let mut updates = std::mem::take(&mut *lock(&job.shared.updates));
        // Hollistic: "access denied", not "os error 5".
        for u in &mut updates {
            if let ItemUpdate::Finished { status: RenderStatus::Failed(e), .. } = u {
                *e = plain_os_error(e);
            }
        }
        // Hollistic: an export that showed offline footage (black there) is done with warnings,
        // naming the files.
        for u in &mut updates {
            if let ItemUpdate::Finished { id, status: RenderStatus::Done, notes, .. } = u
                && let Some(it) = self.project.render_queue.iter().find(|i| i.id == *id)
            {
                let missing = self.offline_footage_for(it);
                if !missing.is_empty() {
                    // An offline file's reads fail too: it is named once, as missing, not also as
                    // footage that "failed to decode" (that note is for files that are there).
                    notes.notes.retain(|n| !missing.iter().any(|(_, path)| n.contains(&format!(" of {path} failed to decode"))));
                    let names: Vec<&str> = missing.iter().map(|(file, _)| file.as_str()).collect();
                    notes.notes.insert(0, format!("Missing footage exported as black: {}", names.join(", ")));
                    notes.warning = true;
                }
            }
        }
        // Hollistic: a frozen Remove Background whose frames were gone was cut again by the model:
        // the clip can look different from what was frozen (an older project, another model).
        for u in &mut updates {
            if let ItemUpdate::Finished { id, status: RenderStatus::Done, notes, .. } = u
                && let Some((_, names)) = job.cut_again.iter().find(|(i, _)| i == id)
            {
                notes.notes.push(cut_again_note(names));
                notes.warning = true;
            }
        }
        job.shared.update_reply(&updates);
        let made = std::mem::take(&mut *lock(&job.shared.warp));
        let changed = !updates.is_empty();
        let mut post: Vec<(u64, String)> = vec![];
        if changed {
            let fork = self.history.fork_at(&self.project);
            let p = Arc::make_mut(&mut self.project);
            for u in &updates {
                match u {
                    ItemUpdate::Started { id, unix } => {
                        self.render_notes.remove(id);
                        if let Some(i) = p.render_queue.iter_mut().find(|i| i.id == *id) {
                            i.status = RenderStatus::Rendering;
                            i.started = Some(*unix);
                            i.render_time = None;
                        }
                    }
                    ItemUpdate::Finished { id, status, seconds, output, notes } => {
                        // The item's notes, until it renders again.
                        if notes.is_empty() {
                            self.render_notes.remove(id);
                        } else {
                            self.render_notes.insert(*id, notes.clone());
                        }
                        if let Some(i) = p.render_queue.iter_mut().find(|i| i.id == *id) {
                            i.status = status.clone();
                            // (left queued by Stop: it never ran)
                            i.render_time = (*status != RenderStatus::Queued).then_some(*seconds);
                            if output.is_some() {
                                i.last_output = output.clone();
                            }
                            if let (RenderStatus::Done, Some(o)) = (status, output)
                                && !i.post_render.is_none()
                            {
                                post.push((*id, o.clone()));
                            }
                        }
                    }
                }
            }
            self.history.retarget_branches(fork, &self.project);
            self.bump();
        }
        self.land_export_analyses(made); // What the pre-stage analysed, no undo step
        let mut completed = None;
        if finished && let Some(mut job) = self.render_job.take() {
            if let Some(t) = job.thread.take() {
                let _ = t.join();
            }
            let st = job.shared.snapshot();
            self.last_render = Some(st.clone());
            let failures: Vec<&str> = updates
                .iter()
                .filter_map(|u| if let ItemUpdate::Finished { status: RenderStatus::Failed(e), .. } = u { Some(e.as_str()) } else { None })
                .collect();
            let failed = failures.len();
            let stopped = updates.iter().any(|u| matches!(u, ItemUpdate::Finished { status: RenderStatus::UserStopped, .. }));
            // The reason is otherwise only in the Status column's tooltip.
            let msg = if let [only] = failures.as_slice() {
                format!("Render finished with 1 failed item(s): {only}")
            } else if let Some(first) = failures.first() {
                format!("Render finished with {failed} failed item(s), first: {first}")
            } else if stopped {
                "Render stopped".to_string()
            } else if let Some(w) = updates.iter().find_map(|u| match u {
                ItemUpdate::Finished { notes, .. } if notes.warning => {
                    notes.notes.iter().find(|n| n.starts_with("Missing footage") || n.starts_with(CUT_AGAIN))
                }
                _ => None,
            }) {
                format!("Done with warnings: {w}")
            } else {
                format!("Rendered {} item(s) in {:.1} s", st.items_total, st.elapsed)
            };
            if self.project.render_prefs.notify {
                // Notify: the frontend plays a sound and shows a system notification.
                self.events.push(Event::Frontend { command: "renderQueue.notify".into(), params: serde_json::json!({"message": msg, "error": failed > 0}) });
            }
            self.events.push(Event::Toast { message: msg, error: failed > 0 });
            self.unpark_caches(); // Hollistic: the job is gone: the editor's caches come back
            completed = Some(job.shared);
        }
        for (id, path) in post {
            if let Err(e) = self.post_render_action(id, &path) {
                self.events.push(Event::Toast { message: format!("Post-render action: {e}"), error: true });
            }
        }
        if let Some(shared) = completed
            && let Some(reply) = lock(&shared.reply).as_mut()
        {
            reply.finished = true;
        }
        changed || finished
    }

    /// Run an item's Post-Render Action: import the rendered file, and for Import & Replace
    /// Usage swap every layer that used the rendered composition to the new footage (one undo
    /// step).
    pub fn post_render_action(&mut self, id: u64, path: &str) -> Result<Option<ItemId>, String> {
        let Some(item) = self.project.render_queue.iter().find(|i| i.id == id).cloned() else { return Ok(None) };
        if item.post_render.is_none() {
            return Ok(None);
        }
        // A rendered image sequence's first file brings the sequence.
        let footage = self.probe_footage(path)?;
        if item.post_render == PostRenderAction::SetProxy {
            crate::commands::proxy_set(self, item.comp, footage).map_err(|e| e.to_string())?;
            self.toast(format!("Proxy set from {path}"));
            return Ok(None);
        }
        let name = std::path::Path::new(path).file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_else(|| path.to_string());
        let replace = item.post_render == PostRenderAction::ImportAndReplace;
        let comp = item.comp;
        let label = if replace { "Pre-render: Import & Replace Usage" } else { "Post-Render: Import" };
        self.edit(label, None, |proj, st| {
            let fid = proj.add_item(&name, effectcraft_color::Label::Aqua, None, ItemKind::Footage(footage));
            if replace {
                let ids: Vec<ItemId> = proj.comps().map(|(i, _)| *i).filter(|i| *i != comp).collect();
                for cid in ids {
                    let uses = proj.comp(cid).is_some_and(|c| c.layers.iter().any(|l| matches!(l.source, LayerSource::Comp { item } if item == comp)));
                    if !uses {
                        continue;
                    }
                    if let Some(c) = proj.comp_mut(cid) {
                        for l in c.layers.iter_mut_where(|l| matches!(l.source, LayerSource::Comp { item } if item == comp)) {
                            l.source = LayerSource::Footage { item: fid };
                        }
                    }
                }
            }
            st.project_selection = vec![fid];
            Ok(Some(fid))
        })
        .map_err(|e| e.to_string())
    }

    /// The comp to add: `comp` param, the active comp, or the first comp selected in the Project panel.
    pub(crate) fn comp_for_queue(&self, p: &serde_json::Value) -> crate::Result<ItemId> {
        if p.get("comp").is_some() {
            return crate::commands::comp_id(self, p);
        }
        let sel = self.state.project_selection.iter().copied().find(|i| self.project.comp(*i).is_some());
        // With nothing active or selected, Export falls back to the master sequence.
        let master = self.project.settings.master.filter(|i| self.project.comp(*i).is_some());
        self.active_comp_id().or(sel).or(master).ok_or(crate::EngineError::NoComp)
    }
}

#[cfg(test)]
mod hollistic_tests {
    use super::*;

    #[test]
    fn system_errors_are_said_plainly() {
        let (code, words) = if cfg!(windows) { (123, "characters that aren't allowed") } else { (13, "isn't allowed to write there") };
        let raw = format!("cannot create D:/out/a?.mp4: The system says no. (os error {code})");
        let plain = plain_os_error(&raw);
        assert!(plain.starts_with("cannot create D:/out/a?.mp4: ") && plain.contains(words) && !plain.contains("os error"), "{plain}");
        // Others stay as they were.
        assert_eq!(plain_os_error("encoder failed"), "encoder failed");
        // Hollistic: reading and writing say it their own way, with the path, once.
        let (gone, denied, nofolder) = if cfg!(windows) { (2, 5, 3) } else { (2, 13, 20) };
        assert_eq!(
            plain_file_error(&format!("D:/v/a.mp4: I/O error: D:/v/a.mp4: The system cannot find the file specified. (os error {gone})"), false),
            "D:/v/a.mp4: the file wasn't found"
        );
        assert_eq!(
            plain_file_error(&format!("cannot write C:/W/x.ecproj: Access is denied. (os error {denied})"), true),
            "cannot write C:/W/x.ecproj: Hollistic isn't allowed to write there: choose a folder you can save to"
        );
        assert_eq!(
            plain_file_error(&format!("cannot write Q:/no/x.ecproj: The system cannot find the path specified. (os error {nofolder})"), true),
            "cannot write Q:/no/x.ecproj: the folder doesn't exist"
        );
        assert!(writes_files("file.saveAs") && writes_files("audio.record.start") && !writes_files("file.import") && !writes_files("footage.relink"));
        assert_eq!(plain_os_error("x (os error 99999)"), "x (os error 99999)");
    }

    #[test]
    fn a_folder_output_gets_the_sequences_name() {
        let dir = std::env::temp_dir().to_string_lossy().into_owned();
        assert_eq!(std::path::PathBuf::from(folder_output(dir.clone(), "Cut: 1")), std::path::Path::new(&dir).join("Cut_ 1"));
        assert_eq!(folder_output("out/".into(), ""), std::path::Path::new("out/").join("Export").to_string_lossy());
        assert_eq!(folder_output("out/Cut.mp4".into(), "Seq"), "out/Cut.mp4");
    }
}

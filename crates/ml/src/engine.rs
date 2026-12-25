//! The request engine: runs commands, tracks per-job cancel flags, holds the loaded models
//! (unloaded after `idle_secs` without work unless `keep` is on), turns failures into
//! [`ErrorKind`]s (out-of-memory detection included), and implements the basic commands:
//! `hello`, `unload`, `keep`, `check`, `download`; model commands dispatch to their modules
//! (`similarity` → [`crate::speech::ecapa`], `recognise` / `transcribe` → [`crate::speech::whisper`],
//! `align` → [`crate::speech::align`];
//! `interp` → [`crate::vision::interp`], `upscale` → [`crate::vision::upscale`]).
//!
//! Commands run in one of three [`Lane`]s (see [`lane`]): quick ones answer at once on the
//! reader thread, transfers and hashing get their own thread, and model work queues on the main
//! thread (one at a time: the models share the GPU).
//!
//! A long model job pauses at its checkpoints ([`Job::checkpoint`]) for queued jobs
//! of a higher class, which run nested inside it ([`preempt`]); each model job's models are a
//! frame on a stack, so a nested job's clean-up never unloads the paused job's models.
//!
//! Features pin the models they keep using (`pin` / `unpin`, [`pins`]): a pinned
//! model is never unloaded for room or when idle; `preload` loads models ahead of time
//! ([`crate::preload`]) without unloading recently used ones.

use std::any::Any;
use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError, Weak};
use std::time::{Duration, Instant};

use effectcraft_ml_protocol::{
    CheckParams, CheckReply, Command, DownloadParams, DownloadReply, ErrorKind, Event, HelloReply, JobId, KeepReply, ModelStatus, PROTOCOL, Progress,
    UnloadReply,
};
use serde_json::Value;

use crate::config::Config;
use crate::costs::{self, CostTable, Fresh};
use crate::device::{CUDA_BUILD, Device};
use crate::download::{self, Fail, Fetch, Stage};
use crate::memory::{self, Bucket, Candidate, OthersTracker, Probe, ReserveWhy, SpillWatch};
use crate::models::{Base, Dirs, ModelSpec, Registry, source_url};

// Checkpoints, nested jobs and the model-lock guard.
mod preempt;
pub(crate) use preempt::ModelGuard;
pub use preempt::{Runner, YIELD_BUDGET};
// Admission before each job, its measured peak, the `memory` reply.
mod residency;
// Retry smaller after `oom`, the spill detector, the editor's share.
mod pressure;
// Pins, and room for preloading.
mod pins;
pub use pins::{PIN_SHARE_PERMILLE, PRELOAD_RECENT};
// The memory profile of the machine, the RAM guard, the resident-model limit.
mod machine;
// A cancel stops the job's running model.
pub(crate) mod inflight;

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// How a job ended other than with a result.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum JobError {
    Cancelled,
    Failed(ErrorKind, String),
}

impl JobError {
    pub fn bad_request(m: impl Into<String>) -> JobError {
        JobError::Failed(ErrorKind::BadRequest, m.into())
    }

    pub fn missing_model(m: impl Into<String>) -> JobError {
        JobError::Failed(ErrorKind::MissingModel, m.into())
    }

    pub fn internal(m: impl Into<String>) -> JobError {
        JobError::Failed(ErrorKind::Internal, m.into())
    }

    /// A failure whose kind is read from its message (out-of-memory or internal).
    pub fn from_message(m: impl Into<String>) -> JobError {
        let m = m.into();
        JobError::Failed(classify(&m), m)
    }
}

impl std::fmt::Display for JobError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            JobError::Cancelled => f.write_str("cancelled"),
            JobError::Failed(k, m) => write!(f, "{m} ({k})"),
        }
    }
}

impl From<candle_core::Error> for JobError {
    fn from(e: candle_core::Error) -> JobError {
        JobError::from_message(e.to_string())
    }
}

impl From<ort::Error> for JobError {
    fn from(e: ort::Error) -> JobError {
        JobError::from_message(e.to_string())
    }
}

impl From<Fail> for JobError {
    fn from(f: Fail) -> JobError {
        match f {
            Fail::Cancelled => JobError::Cancelled,
            Fail::Error(m) => JobError::internal(m),
        }
    }
}

/// `oom` for the messages CUDA, cuBLAS, cuDNN, Candle and ONNX Runtime use when memory runs
/// out; `internal` otherwise.
pub fn classify(message: &str) -> ErrorKind {
    let m = message.to_ascii_lowercase();
    const OOM: &[&str] = &[
        "out of memory",
        "out_of_memory",
        "outofmemory",
        "failed to allocate",
        "alloc_failed",
        "memoryallocation",
        "memory allocation failed",
        // ONNX Runtime's arena at its limit (`gpu_mem_limit`): "Available memory of
        // … is smaller than requested bytes of …".
        "is smaller than requested bytes",
    ];
    if OOM.iter().any(|s| m.contains(s)) { ErrorKind::Oom } else { ErrorKind::Internal }
}

/// An `oom` error's message starts with what the user can do for command `cmd`
/// ([`effectcraft_ml_protocol::oom_hint`]); other errors are left as they are.
pub fn with_oom_hint(cmd: &str, kind: ErrorKind, message: String) -> String {
    if kind == ErrorKind::Oom { format!("{} ({message})", effectcraft_ml_protocol::oom_hint(cmd)) } else { message }
}

/// The one writer of the protocol channel: whole lines, flushed, one at a time.
#[derive(Clone)]
pub struct Sink {
    out: Arc<Mutex<Box<dyn Write + Send>>>,
}

impl Sink {
    pub fn new(out: Box<dyn Write + Send>) -> Sink {
        Sink { out: Arc::new(Mutex::new(out)) }
    }

    /// Send `event`; a host that is gone only gets a log line.
    ///
    /// The line and its newline go out in one write: native code (CUDA, ONNX
    /// Runtime) may print to the same stdout, and output landing between two writes of one
    /// line would split it. Output landing between lines is read as log by the host, also
    /// when it runs into the start of a line (`aibridge::proc`).
    pub fn send(&self, event: &Event) {
        let mut line = match event.to_line() {
            Ok(l) => l,
            Err(e) => {
                log::error!("could not encode an event: {e}");
                return;
            }
        };
        line.push('\n');
        let mut out = lock(&self.out);
        if let Err(e) = out.write_all(line.as_bytes()).and_then(|()| out.flush()) {
            log::warn!("the host stopped reading: {e}");
        }
    }
}

/// A running (or queued) request: its id, cancel flag and progress channel.
pub struct Job {
    pub id: JobId,
    cancel: Arc<AtomicBool>,
    sink: Sink,
    last_progress: Arc<Mutex<Option<Instant>>>,
    /// The last progress event sent (fraction, message), for `queue`.
    latest: Arc<Mutex<Option<(f64, String)>>>,
    /// The engine, for [`Self::checkpoint`] (empty until [`Engine::attach`]).
    engine: Weak<Engine>,
    /// The retry level this run of the job works at ([`Self::level`]).
    level: AtomicU8,
    /// The batch the job decodes at (0: none), the size bucket its peak is kept
    /// under ([`Self::set_batch`]).
    batch: AtomicU8,
}

impl Job {
    /// The retry level to work at (0: as asked; higher: in smaller pieces, see
    /// [`crate::plan::levels`]). Set by the engine ([`Engine::run_levels`]); no protocol field.
    pub fn level(&self) -> u8 {
        self.level.load(Ordering::SeqCst)
    }

    pub(crate) fn set_level(&self, level: u8) {
        self.level.store(level, Ordering::SeqCst);
    }

    /// The job decodes `n` pieces at a time: its measured peak goes under
    /// [`Bucket::Batch`]`(n)` instead of its command's bucket.
    pub(crate) fn set_batch(&self, n: u8) {
        self.batch.store(n, Ordering::SeqCst);
    }

    /// The bucket [`Self::set_batch`] chose, if any.
    pub(crate) fn batch_bucket(&self) -> Option<Bucket> {
        Bucket::batch(self.batch.load(Ordering::SeqCst))
    }

    pub fn cancelled(&self) -> bool {
        self.cancel.load(Ordering::SeqCst)
    }

    /// tests: the cancel flag ([`inflight::live_runs_of`]).
    #[cfg(test)]
    pub(crate) fn cancel_flag(&self) -> Arc<AtomicBool> {
        self.cancel.clone()
    }

    /// `Err(Cancelled)` once the host cancelled this job: call between stages.
    pub fn check(&self) -> Result<(), JobError> {
        if self.cancelled() { Err(JobError::Cancelled) } else { Ok(()) }
    }

    /// [`Self::check`], and a safe point to pause at: queued jobs of a strictly
    /// higher class run here first, nested (see [`preempt`]). Call it only where no model lock
    /// ([`ModelGuard`]) is held and only weights and small state are alive.
    pub fn checkpoint(&self) -> Result<(), JobError> {
        self.check()?;
        match self.engine.upgrade() {
            Some(e) => e.yield_at(self.id, &self.cancel, None),
            None => Ok(()),
        }
    }

    /// Report progress (at most ten events a second; the first and the last always go out).
    pub fn progress(&self, fraction: f64, message: &str) {
        self.emit(Progress { id: self.id, fraction, message: message.into(), bytes: None, total: None, queued: None, cutout: None });
    }

    /// Report a transfer's progress.
    pub fn progress_bytes(&self, done: u64, total: u64, message: &str) {
        let fraction = if total == 0 { -1.0 } else { (done as f64 / total as f64).clamp(0.0, 1.0) };
        self.emit(Progress { id: self.id, fraction, message: message.into(), bytes: Some(done), total: Some(total), queued: None, cutout: None });
    }

    /// A progress event carrying one propagated Remove Background frame: sent always
    /// (each one is a result the host stores, so the rate limit doesn't apply).
    pub fn progress_cutout(&self, fraction: f64, message: &str, frame: effectcraft_ml_protocol::CutoutFrameOut) {
        *lock(&self.latest) = Some((fraction, message.to_string()));
        self.sink.send(&Event::Progress(Progress {
            id: self.id,
            fraction,
            message: message.into(),
            bytes: None,
            total: None,
            queued: None,
            cutout: Some(frame),
        }));
    }

    fn emit(&self, p: Progress) {
        emit(&self.sink, &self.last_progress, &self.latest, p);
    }

    /// The last progress event this job sent (fraction, message).
    pub fn latest(&self) -> Option<(f64, String)> {
        lock(&self.latest).clone()
    }

    /// A `'static` handle on this job's cancel flag and progress, for callbacks a
    /// model library keeps (they share the job's rate limit).
    pub fn handle(&self) -> JobHandle {
        JobHandle {
            id: self.id,
            cancel: self.cancel.clone(),
            sink: self.sink.clone(),
            last_progress: self.last_progress.clone(),
            latest: self.latest.clone(),
            engine: self.engine.clone(),
        }
    }
}

fn emit(sink: &Sink, last: &Mutex<Option<Instant>>, latest: &Mutex<Option<(f64, String)>>, p: Progress) {
    let mut last = lock(last);
    let due = last.is_none_or(|t| t.elapsed() >= Duration::from_millis(100)) || p.fraction >= 1.0;
    if due {
        *last = Some(Instant::now());
        drop(last);
        *lock(latest) = Some((p.fraction, p.message.clone()));
        sink.send(&Event::Progress(p));
    }
}

/// See [`Job::handle`].
#[derive(Clone)]
pub struct JobHandle {
    id: JobId,
    cancel: Arc<AtomicBool>,
    sink: Sink,
    last_progress: Arc<Mutex<Option<Instant>>>,
    latest: Arc<Mutex<Option<(f64, String)>>>,
    engine: Weak<Engine>,
}

impl JobHandle {
    pub fn cancelled(&self) -> bool {
        self.cancel.load(Ordering::SeqCst)
    }

    /// Would a checkpoint with `family`'s models held run a queued job now? For a job
    /// that has to get its threads to a safe point first.
    pub fn would_nest(&self, family: effectcraft_ml_protocol::Family) -> bool {
        !self.cancelled() && self.engine.upgrade().is_some_and(|e| e.would_nest(self.id, Some(family)))
    }

    /// As [`Job::checkpoint`], for callbacks a model library keeps.
    pub fn checkpoint(&self) -> Result<(), JobError> {
        self.checkpoint_with(None)
    }

    /// [`Self::checkpoint`] for a callback that runs **with a model lock held**
    /// (Generative Fill's window): only jobs of another [`effectcraft_ml_protocol::Family`] than
    /// `family` nest, so none of them can want the locked model.
    pub fn checkpoint_holding(&self, family: effectcraft_ml_protocol::Family) -> Result<(), JobError> {
        self.checkpoint_with(Some(family))
    }

    fn checkpoint_with(&self, holding: Option<effectcraft_ml_protocol::Family>) -> Result<(), JobError> {
        if self.cancelled() {
            return Err(JobError::Cancelled);
        }
        match self.engine.upgrade() {
            Some(e) => e.yield_at(self.id, &self.cancel, holding),
            None => Ok(()),
        }
    }

    /// As [`Job::progress`].
    pub fn progress(&self, fraction: f64, message: &str) {
        emit(
            &self.sink,
            &self.last_progress,
            &self.latest,
            Progress { id: self.id, fraction, message: message.into(), bytes: None, total: None, queued: None, cutout: None },
        );
    }
}

/// Where a command runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lane {
    /// At once, on the reader thread (answers in milliseconds).
    Control,
    /// On a thread of its own (downloads, hashing).
    Io,
    /// Queued on the main thread, one at a time (model work).
    Gpu,
}

pub fn lane(cmd: &Command) -> Lane {
    match cmd {
        Command::Hello(_) | Command::Unload(_) | Command::Keep(_) | Command::Queue(_) | Command::Memory(_) => Lane::Control,
        // Pins answer at once (`preload` loads: the model lane).
        Command::Pin(_) | Command::Unpin(_) => Lane::Control,
        Command::Check(p) => {
            if p.verify {
                Lane::Io
            } else {
                Lane::Control
            }
        }
        Command::Download(_) => Lane::Io,
        _ => Lane::Gpu,
    }
}

/// A model in memory.
pub struct Loaded {
    pub model: Arc<dyn Any + Send + Sync>,
    /// Approximate memory it holds.
    pub bytes: u64,
    pub last_used: Instant,
    /// The video memory it is taken to hold (estimated, then measured; 0 off the GPU).
    pub cost: u64,
    /// The memory its jobs kept since it loaded (ONNX Runtime's arena, grown by a
    /// frame size and never shrunk): part of a job's activation peak it already holds.
    pub grown: u64,
    /// The frame-size buckets its jobs ran at since it loaded (the first run at a
    /// bucket is the one whose peak a fresh load needs).
    pub buckets: Vec<Bucket>,
}

/// The worker's state, shared by its threads.
pub struct Engine {
    pub config: Config,
    pub device: Device,
    pub registry: Registry,
    pub dirs: Dirs,
    sink: Sink,
    models: Mutex<HashMap<String, Loaded>>,
    keep: AtomicBool,
    jobs: Mutex<HashMap<JobId, Arc<AtomicBool>>>,
    downloads: Mutex<HashSet<String>>,
    /// When the last job ended (idle unloading counts from here).
    last_work: Mutex<Instant>,
    /// Model jobs running now.
    busy: AtomicUsize,
    /// What the frame commands keep between requests (`interp`'s frames).
    pub vision: crate::vision::State,
    /// video-memory pressure ([`crate::memory`]).
    vram: Probe,
    /// The sizes taken from the machine ([`crate::profile`]; the budget among
    /// them, unless `config.vram_budget` sets one), what they were computed from, and system RAM
    /// on a worker without CUDA (the preemption guard's probe there).
    profile: Mutex<crate::profile::MemoryProfile>,
    facts: Mutex<Option<crate::profile::DeviceFacts>>,
    ram: Option<Probe>,
    /// The jobs the early warning named (once per command), and the last.
    over_budget: Mutex<machine::OverBudget>,
    /// The hardware allowance (the profile is sized within it).
    allowance: Mutex<effectcraft_ml_protocol::Allowance>,
    /// Measured video memory per model id (kept after an unload, used for its next load).
    /// For this process only (an arena grown by an earlier session's largest frame
    /// isn't carried over); the measured numbers that are kept live in `costs`.
    resident: Mutex<HashMap<String, u64>>,
    /// The persisted cost table ([`crate::costs`]): weights, load times, peaks.
    costs: Mutex<CostTable>,
    /// The table's file (`None`: this process only), whether it changed since the
    /// last write, and when that was.
    costs_file: Option<PathBuf>,
    costs_dirty: AtomicBool,
    costs_saved: Mutex<Instant>,
    /// The folder of the optimised ONNX copies ([`crate::vision::ort_cache`];
    /// `None`: none are written).
    onnx_cache: Mutex<Option<PathBuf>>,
    /// Model jobs started so far (a job that sees it move by more than its own
    /// start had a nested job inside: its peak and time aren't its own).
    gpu_runs: AtomicU64,
    /// Per running model job (a stack, like `job_models`): the video memory its
    /// model loads took (weights, not part of its activation peak).
    job_loads: Mutex<Vec<u64>>,
    /// The models the model job running now asked for. one frame per model job
    /// running (a nested job's frame on top of the paused job's).
    job_models: Mutex<Vec<Vec<String>>>,
    evictions: AtomicU64,
    last_eviction: Mutex<Option<String>>,
    /// The model lane's line (queued jobs' heartbeats, cancelling them at once).
    /// A priority queue ([`crate::sched::pick`]).
    pub sched: Arc<crate::sched::Queue>,
    /// This engine, for its jobs' checkpoints ([`Self::attach`]).
    me: OnceLock<Weak<Engine>>,
    /// Nested jobs running now (0 or 1).
    nesting: AtomicUsize,
    /// Video memory a paused job's next runs take back, which it doesn't hold now (a
    /// shrunk arena), so a nested job can't count on it ([`Self::set_held_back`]).
    held_back: AtomicU64,
    /// Checkpoints taken with a model lock held ([`Self::lock_violations`]), and
    /// the last job that did (logged once per job).
    violations: AtomicU64,
    last_violator: Mutex<Option<JobId>>,
    /// What runs a model job ([`Self::run`] unless a test set its own).
    runner: Mutex<Option<Runner>>,
    /// Jobs retried smaller after running out of memory, and the last one.
    oom_retries: AtomicU64,
    last_oom_retry: Mutex<Option<pressure::Retried>>,
    /// The slowdown detector ([`SpillWatch`]).
    spill: Mutex<SpillWatch>,
    /// Other programs' use of the GPU between jobs ([`OthersTracker`]).
    others: Mutex<OthersTracker>,
    /// Hollistic: the editor's cap from the last model request (`sched.editorCap`) and when it
    /// came ([`Self::note_editor_cap`]).
    editor_cap: Mutex<Option<(u64, Instant)>>,
    /// The pinned models and who pins them ([`pins`]).
    pins: Mutex<pins::Pins>,
    /// A `preload` runs ([`Self::prefetching`]).
    preloading: AtomicBool,
}

impl Engine {
    pub fn new(config: Config, device: Device, registry: Registry, sink: Sink) -> Engine {
        let dirs = Dirs::from_config(&config);
        let dev = device.candle.clone();
        // A CUDA device sizes the profile from its memory; without CUDA the worker
        // reads RAM first ([`Self::with_ram_probe`]); until then (and in tests) today's values.
        let facts =
            device.vram().filter(|_| device.is_cuda()).map(|v| crate::profile::DeviceFacts { vram_free: v.free, ..crate::profile::DeviceFacts::cuda(v.total) });
        // Within the hardware allowance the worker was started with.
        let profile = machine::profile_of(facts.as_ref(), config.ai_memory).within(facts.as_ref(), &config.allowance);
        let allowance = Mutex::new(config.allowance);
        Engine {
            config,
            device,
            registry,
            dirs,
            sink,
            models: Mutex::new(HashMap::new()),
            keep: AtomicBool::new(false),
            jobs: Mutex::new(HashMap::new()),
            downloads: Mutex::new(HashSet::new()),
            last_work: Mutex::new(Instant::now()),
            busy: AtomicUsize::new(0),
            vision: crate::vision::State::default(),
            vram: Arc::new(move || crate::device::vram_of(&dev)),
            profile: Mutex::new(profile),
            facts: Mutex::new(facts),
            ram: None,
            resident: Mutex::new(HashMap::new()),
            costs: Mutex::new(CostTable::default()),
            costs_file: None,
            costs_dirty: AtomicBool::new(false),
            costs_saved: Mutex::new(Instant::now()),
            onnx_cache: Mutex::new(None),
            gpu_runs: AtomicU64::new(0),
            job_loads: Mutex::new(Vec::new()),
            job_models: Mutex::new(Vec::new()),
            evictions: AtomicU64::new(0),
            last_eviction: Mutex::new(None),
            over_budget: Mutex::default(),
            allowance,
            sched: Arc::default(),
            me: OnceLock::new(),
            nesting: AtomicUsize::new(0),
            held_back: AtomicU64::new(0),
            violations: AtomicU64::new(0),
            last_violator: Mutex::new(None),
            runner: Mutex::new(None),
            oom_retries: AtomicU64::new(0),
            last_oom_retry: Mutex::new(None),
            spill: Mutex::new(SpillWatch::default()),
            others: Mutex::new(OthersTracker::default()),
            editor_cap: Mutex::new(None),
            pins: Mutex::new(pins::Pins::new()),
            preloading: AtomicBool::new(false),
        }
    }

    /// Read free / total video memory with `probe` instead of the device (tests).
    pub fn with_vram_probe(mut self, probe: Probe) -> Engine {
        self.vram = probe;
        self
    }

    /// Where the optimised ONNX copies go ([`crate::vision::ort_cache`]):
    /// the worker's cache folder ([`crate::config::default_onnx_cache_dir`]), never the models
    /// folder; `None` (the default, and tests unless they set one): none are written.
    pub fn set_onnx_cache(&self, dir: Option<PathBuf>) {
        *lock(&self.onnx_cache) = dir;
    }

    /// [`Self::set_onnx_cache`]'s folder.
    pub fn onnx_cache(&self) -> Option<PathBuf> {
        lock(&self.onnx_cache).clone()
    }

    /// Keep the cost table in `path` ([`crate::costs`]): read now (for this GPU,
    /// build and registry; after [`Self::with_vram_probe`] in tests), written after changes and
    /// at shutdown ([`Self::save_costs`]). Without it measured numbers last for the process only.
    pub fn with_costs_file(mut self, path: PathBuf) -> Engine {
        let total = (self.vram)().map_or(0, |v| v.total);
        let v = self.device.versions();
        let key = costs::CostKey {
            gpu: self.device.label.clone(),
            vram_total: total,
            // And the speech models' precision when the kernels lack bf16.
            build: costs::build_label(&v.worker, CUDA_BUILD, v.onnxruntime.as_deref())
                + &effectcraft_ml_protocol::precision::cost_suffix(self.device.kernels.bf16),
            registry: costs::registry_hash(&self.registry),
        };
        let (table, how) = CostTable::load(&path, key, costs::now_secs());
        match how {
            Fresh::Read(n) => log::info!("cost table {}: {n} entries", path.display()),
            Fresh::Missing => log::info!("cost table {}: none yet", path.display()),
            Fresh::OtherKey(k) => {
                log::info!("cost table {}: measured on {} ({}), starting fresh", path.display(), k.gpu, k.build)
            }
            Fresh::Damaged(e) => log::warn!("cost table unreadable, starting fresh: {e}"),
        }
        *lock(&self.costs) = table;
        self.costs_file = Some(path);
        self
    }

    /// Write the cost table when it changed: at most every [`costs::SAVE_EVERY`],
    /// or now (`now`: shutdown). The file is written outside the table's lock and what it held
    /// (another worker's entries) merged back.
    pub fn save_costs(&self, now: bool) {
        let Some(path) = &self.costs_file else { return };
        if !self.costs_dirty.load(Ordering::SeqCst) {
            return;
        }
        {
            let mut saved = lock(&self.costs_saved);
            if !now && saved.elapsed() < costs::SAVE_EVERY {
                return;
            }
            *saved = Instant::now();
        }
        self.costs_dirty.store(false, Ordering::SeqCst);
        let mut table = lock(&self.costs).clone();
        match table.save(path, costs::now_secs()) {
            Ok(()) => lock(&self.costs).merge(&table),
            Err(e) => {
                self.costs_dirty.store(true, Ordering::SeqCst);
                log::warn!("could not write the cost table: {e}");
            }
        }
    }

    /// The cost table changed.
    fn costs_changed(&self) {
        self.costs_dirty.store(true, Ordering::SeqCst);
    }

    pub fn sink(&self) -> &Sink {
        &self.sink
    }

    // -- jobs ----------------------------------------------------------------------------------

    /// Start tracking request `id` (its cancel flag exists from now on, even while queued).
    pub fn register(&self, id: JobId) -> Result<Arc<Job>, JobError> {
        let mut jobs = lock(&self.jobs);
        if jobs.contains_key(&id) {
            return Err(JobError::bad_request(format!("job {id} is already running")));
        }
        let cancel = Arc::new(AtomicBool::new(false));
        jobs.insert(id, cancel.clone());
        let engine = self.me.get().cloned().unwrap_or_default();
        Ok(Arc::new(Job {
            id,
            cancel,
            sink: self.sink.clone(),
            last_progress: Arc::new(Mutex::new(None)),
            latest: Arc::new(Mutex::new(None)),
            engine,
            level: AtomicU8::new(0),
            batch: AtomicU8::new(0),
        }))
    }

    /// Ask job `id` to stop (ignored when it isn't running). a model job still
    /// queued ends at once with `cancelled` and never runs.
    pub fn cancel(&self, id: JobId) {
        let flag = lock(&self.jobs).get(&id).cloned();
        if let Some(flag) = flag {
            flag.store(true, Ordering::SeqCst);
            inflight::stop_job(&flag); // Its running model too.
        }
        if let Some(job) = self.sched.remove(id) {
            self.answer_cancelled(&job);
        }
    }

    /// End `job`, withdrawn from the line before it ran, with `cancelled`.
    pub(crate) fn answer_cancelled(&self, job: &Job) {
        log::info!("job {} cancelled while queued", job.id);
        lock(&self.jobs).remove(&job.id);
        self.sink.send(&Event::Cancelled(effectcraft_ml_protocol::Cancelled { id: job.id }));
    }

    /// End job `id`, which never ran (its thread couldn't start, the queue is gone), with an
    /// `internal` error, and free its id.
    pub fn fail_unstarted(&self, id: JobId, message: impl Into<String>) {
        lock(&self.jobs).remove(&id);
        self.sink.send(&Event::error(Some(id), ErrorKind::Internal, message.into()));
    }

    /// Cancel every job. the queued ones end at once (see [`Self::cancel`]).
    pub fn cancel_all(&self) {
        let flags: Vec<Arc<AtomicBool>> = lock(&self.jobs).values().cloned().collect();
        for flag in flags {
            flag.store(true, Ordering::SeqCst);
            inflight::stop_job(&flag); // Their running models too.
        }
        for job in self.sched.remove_all() {
            self.answer_cancelled(&job);
        }
    }

    /// Ids of the jobs not finished yet.
    pub fn running(&self) -> Vec<JobId> {
        lock(&self.jobs).keys().copied().collect()
    }

    /// Whether job `id` is registered (queued or running).
    pub fn is_running(&self, id: JobId) -> bool {
        lock(&self.jobs).contains_key(&id)
    }

    /// Run `cmd` for `job` and send its final event (`done`, `error` or `cancelled`). A panic
    /// becomes an `internal` error; the worker keeps serving.
    pub fn run(&self, job: &Job, cmd: Command) {
        let gpu = lane(&cmd) == Lane::Gpu;
        // A `preload` makes room without unloading recent or pinned models, to the
        // end of its clean-up, and has no peak of its own (its loads aren't a job's activations).
        let prefetch = matches!(cmd, Command::Preload(_)).then(|| self.prefetching());
        let mut watch = None;
        if gpu {
            self.busy.fetch_add(1, Ordering::SeqCst);
            // A frame of its own (a nested job's goes on top of the paused job's).
            lock(&self.job_models).push(Vec::new());
            // Room for the job's whole need, then its peak is watched.
            lock(&self.job_loads).push(0);
            self.gpu_runs.fetch_add(1, Ordering::SeqCst);
            if !job.cancelled() && prefetch.is_none() {
                watch = self.admit(&cmd);
            }
        }
        // A command that can work in smaller pieces retries once smaller after `oom`.
        let levels = if gpu { self.levels_for(&cmd, watch.as_ref()) } else { None };
        let name = cmd.name();
        let result = if job.cancelled() {
            Err(JobError::Cancelled)
        } else {
            let run = || match &levels {
                Some(l) => self.run_levels(job, l, &mut watch, || self.execute(job, cmd.clone())),
                None => self.execute(job, cmd),
            };
            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(run)) {
                Ok(r) => r,
                Err(p) => {
                    let what = p.downcast_ref::<&str>().map(|s| s.to_string()).or_else(|| p.downcast_ref::<String>().cloned()).unwrap_or_default();
                    Err(JobError::internal(format!("{name} hit an internal error: {what}")))
                }
            }
        };
        if gpu {
            // Only model work counts as activity: status queries (`hello`, `check`) polled by
            // the host must not keep idle models in memory.
            self.touch();
            // What the job took at its peak (before the clean-up unloads anything).
            if let Some(mut w) = watch {
                // A batched decode's peak goes under its batch size.
                if let Some(b) = job.batch_bucket() {
                    w.set_bucket(b);
                }
                self.record(w, result.is_ok());
            }
            // Restore the reserve: models other jobs used go first. After an
            // out-of-memory error every model no job holds goes (the next request starts clean).
            // Never one a paused job (a frame below) asked for.
            let oom = matches!(&result, Err(JobError::Failed(ErrorKind::Oom, _)));
            self.end_frame(oom);
            lock(&self.job_loads).pop();
            self.busy.fetch_sub(1, Ordering::SeqCst);
            self.save_costs(false);
            // Between jobs: what other programs use now.
            self.sample_others(Instant::now());
        }
        let event = match result {
            Ok(result) => Event::Done(effectcraft_ml_protocol::Done { id: job.id, result }),
            Err(JobError::Cancelled) => {
                log::info!("job {} ({name}) cancelled", job.id);
                Event::Cancelled(effectcraft_ml_protocol::Cancelled { id: job.id })
            }
            Err(JobError::Failed(kind, message)) => {
                // A kernel this build lacks (bf16 on Turing), said plainly.
                let message = effectcraft_ml_protocol::kernels::missing_kernel_hint(&message, &self.device.kernels).unwrap_or(message);
                log::warn!("job {} ({name}) failed [{kind}]: {message}", job.id);
                Event::error(Some(job.id), kind, with_oom_hint(name, kind, message))
            }
        };
        drop(prefetch);
        // Forget the id before the reply, so the host may reuse it at once.
        lock(&self.jobs).remove(&job.id);
        self.sink.send(&event);
    }

    fn execute(&self, job: &Job, cmd: Command) -> Result<Value, JobError> {
        let to_value = |r: Result<Value, serde_json::Error>| r.map_err(|e| JobError::internal(format!("could not encode the reply: {e}")));
        match cmd {
            // `aiMemory` changes the setting the profile follows.
            Command::Hello(p) => {
                if let Some(s) = p.ai_memory.as_deref() {
                    self.set_ai_memory_text(s);
                }
                // And `allowance` the hardware allowance.
                if let Some(a) = p.allowance {
                    self.set_allowance(a);
                }
                to_value(serde_json::to_value(self.hello()))
            }
            // Pinned models stay unless `force`.
            Command::Unload(p) => to_value(serde_json::to_value(UnloadReply { unloaded: self.unload_with(p.models.as_deref(), p.force) })),
            Command::Keep(p) => {
                self.keep.store(p.keep, Ordering::SeqCst);
                log::info!("keep models loaded: {}", p.keep);
                to_value(serde_json::to_value(KeepReply { keep: p.keep }))
            }
            // The model lane's line, answered at once on the reader thread.
            Command::Queue(_) => to_value(serde_json::to_value(self.sched.reply(Instant::now()))),
            // The video-memory plan, answered at once on the reader thread.
            Command::Memory(_) => to_value(serde_json::to_value(self.memory())),
            // Pins (answered at once) and loading ahead of time (the model lane).
            Command::Pin(p) => to_value(serde_json::to_value(self.pin(&p.models, &p.reason))),
            Command::Unpin(p) => to_value(serde_json::to_value(self.unpin(p.models.as_deref(), p.reason.as_deref()))),
            Command::Preload(p) => to_value(serde_json::to_value(crate::preload::preload(self, job, &p)?)),
            Command::Check(p) => to_value(serde_json::to_value(self.check(job, &p)?)),
            Command::Download(p) => to_value(serde_json::to_value(self.download(job, &p)?)),
            // Speech recognition.
            Command::Similarity(p) => to_value(serde_json::to_value(crate::speech::ecapa::similarity(self, job, &p)?)),
            // Speaker embeddings of spans (Auto Captions ▸ Find Speakers).
            Command::SpeakerEmbed(p) => to_value(serde_json::to_value(crate::speech::ecapa::speaker_embed(self, job, &p)?)),
            Command::Recognise(p) => to_value(serde_json::to_value(crate::speech::whisper::recognise(self, job, &p)?)),
            Command::Transcribe(p) => to_value(serde_json::to_value(crate::speech::whisper::transcribe(self, job, &p)?)),
            Command::Align(p) => to_value(serde_json::to_value(crate::speech::align::align(self, job, &p)?)),
            // Speech synthesis.
            // The frame engine.
            Command::Interp(p) => to_value(serde_json::to_value(crate::vision::interp::interp(self, job, &p)?)),
            Command::Upscale(p) => to_value(serde_json::to_value(crate::vision::upscale::upscale(self, job, &p)?)),
            Command::Restore(p) => to_value(serde_json::to_value(crate::vision::restore::restore(self, job, &p)?)),
            // Frame analysis.
            Command::Cuts(p) => to_value(serde_json::to_value(crate::vision::analyse::cuts(self, job, &p)?)),
            Command::Dedup(p) => to_value(serde_json::to_value(crate::vision::flownets::dedup(self, job, &p)?)),
            // Mattes and object boxes.
            Command::Segment(p) => to_value(serde_json::to_value(crate::vision::segment::segment(self, job, &p)?)),
            Command::Detect(p) => to_value(serde_json::to_value(crate::vision::detect::detect(self, job, &p)?)),
            // The flow graph was GMFSS union's, which is gone: no flow model to run.
            Command::Flow(_) => Err(JobError::bad_request("this AI helper has no optical flow model")),
            // Voice isolation (DeepFilterNet3).
            Command::Separate(p) => to_value(serde_json::to_value(crate::audio::separate::separate(self, job, &p)?)),
            // Speech enhancement (Sidon, ClearVoice).
            Command::Enhance(p) => to_value(serde_json::to_value(crate::audio::enhance::enhance(self, job, &p)?)),
            // Remove Background (SAM 2.1).
            Command::CutoutEmbed(p) => to_value(serde_json::to_value(crate::vision::cutout::embed(self, job, &p)?)),
            Command::CutoutDecode(p) => to_value(serde_json::to_value(crate::vision::cutout::decode(self, job, &p)?)),
            Command::CutoutPropagate(p) => to_value(serde_json::to_value(crate::vision::cutout_prop::propagate(self, job, &p)?)),
            // Remove Background's soft edges.
            Command::MatteRefine(p) => to_value(serde_json::to_value(crate::vision::matting::refine(self, job, &p)?)),
            // Kokoro English voices (Dub to English).
            Command::Synthesise(p) => to_value(serde_json::to_value(crate::tts::kokoro::synthesise(self, job, &p)?)),
            other => Err(JobError::bad_request(format!("\"{}\" is not available in this worker version", other.name()))),
        }
    }

    // -- models --------------------------------------------------------------------------------

    /// Model `id` from memory, else loaded by `load` (which returns it and the bytes it holds).
    /// Loading happens outside the table's lock, so `hello` and `unload` answer meanwhile.
    ///
    /// Before a load, least recently used models no job holds are unloaded until
    /// the free video memory covers the model's expected cost plus the reserve
    /// ([`crate::memory`]); what the load really took is measured.
    pub fn model<T: Any + Send + Sync>(&self, id: &str, load: impl FnOnce() -> Result<(T, u64), JobError>) -> Result<Arc<T>, JobError> {
        self.note_used(id);
        if let Some(m) = lock(&self.models).get_mut(id) {
            m.last_used = Instant::now();
            if let Ok(t) = m.model.clone().downcast::<T>() {
                return Ok(t);
            }
        }
        // And none a paused job (a frame below this job's) asked for.
        let mut protect = self.paused_models();
        protect.push(id.to_string());
        // A small machine keeps few models: unload before loading, not after
        // running out of memory.
        // By the size of the model about to load (its file; else its plan).
        let incoming = self.registry.get(id).map_or_else(|| self.expected_cost(id), |s| s.size);
        self.keep_resident_under(&protect, incoming);
        self.make_room(self.expected_cost(id), &protect, false);
        let before = (self.vram)();
        let t0 = Instant::now();
        let (model, bytes) = load()?;
        let load_ms = u64::try_from(t0.elapsed().as_millis()).unwrap_or(u64::MAX);
        let model = Arc::new(model);
        let measured = match (before, (self.vram)()) {
            (Some(b), Some(a)) => Some(b.free.saturating_sub(a.free)),
            _ => None,
        };
        self.insert_measured(id, model.clone(), bytes, measured, load_ms);
        Ok(model)
    }

    pub fn insert_model(&self, id: &str, model: Arc<dyn Any + Send + Sync>, bytes: u64) {
        self.insert_measured(id, model, bytes, None, 0);
    }

    fn insert_measured(&self, id: &str, model: Arc<dyn Any + Send + Sync>, bytes: u64, measured: Option<u64>, load_ms: u64) {
        // Off the GPU nothing is tracked. On it, the load's own measure is a floor: an ONNX
        // session's arena grows when it first runs, which the estimate (or what an earlier
        // unload gave back) covers.
        let cost = measured.map_or(0, |m| m.max(self.expected_cost(id)));
        // And it plans the next load (after an idle unload or Free GPU
        // Memory) until an unload for room measures it: a speech model without a registry entry
        // is otherwise planned at its ~1.25 GB guess every time.
        // And the cost table keeps the load's own numbers (weights, time); the job
        // loading it doesn't count them in its activation peak.
        if let Some(m) = measured.filter(|m| *m > 0) {
            lock(&self.resident).entry(id.to_string()).or_insert(cost);
            lock(&self.costs).note_load(id, m, load_ms, costs::now_secs());
            self.costs_changed();
            if let Some(top) = lock(&self.job_loads).last_mut() {
                *top = top.saturating_add(m);
            }
        }
        match measured {
            Some(m) => log::info!(
                "loaded {id} ({} MB of weights; took {} MB of video memory in {load_ms} ms, planned as {} MB)",
                bytes / 1_000_000,
                memory::mb(m),
                memory::mb(cost)
            ),
            None => log::info!("loaded {id} ({} MB)", bytes / 1_000_000),
        }
        lock(&self.models).insert(id.to_string(), Loaded { model, bytes, last_used: Instant::now(), cost, grown: 0, buckets: Vec::new() });
    }

    /// The video memory model `id` is expected to take: what its last unload for
    /// room gave back, else what its first load took (at least the estimate), else an estimate
    /// from its registry entry. a new session starts from the cost table: what a
    /// load took on this machine, at least the estimate.
    pub(crate) fn expected_cost(&self, id: &str) -> u64 {
        if let Some(&c) = lock(&self.resident).get(id) {
            return c;
        }
        let estimate = match self.registry.get(id) {
            Some(spec) => memory::estimate(spec.kind, spec.size),
            // Speech models load under their variant's id (several files): plan for about a gigabyte.
            None => memory::estimate(effectcraft_ml_protocol::ModelKind::Safetensors, 800_000_000),
        };
        lock(&self.costs).weights(id).map_or(estimate, |w| w.max(estimate))
    }

    /// Into the top frame (outside a model job: nowhere, as before, when the next
    /// job's start cleared the list).
    pub(crate) fn note_used(&self, id: &str) {
        let mut frames = lock(&self.job_models);
        if let Some(used) = frames.last_mut()
            && !used.iter().any(|u| u == id)
        {
            used.push(id.to_string());
        }
    }

    /// Unload the least recently used models that no job holds (and that aren't
    /// in `protect`) until `need` bytes plus the reserve are free; `all`: every such model,
    /// whatever is free. Does nothing without a GPU. Returns the ids unloaded.
    ///
    /// Models used in the last [`memory::RECENT`] go only while less than
    /// `need` plus [`memory::MARGIN`] is free, not for the rest of the reserve.
    /// After a job, the reserve comes back ([`Self::make_room`]) — unless the job ran no
    /// model (an `interp` that answered `miss`, a status query): it took no memory, and with a
    /// model whose memory pool fills the GPU (RIFE 4.25 at 1080p: ~15.8 GB after its first run),
    /// every such job unloaded the model the render was using, which then loaded and tuned again
    /// (a 122-frame render took 280 s instead of ~35 s).
    pub fn after_job(&self, used: &[String], oom: bool) -> Vec<String> {
        if used.is_empty() && !oom {
            return Vec::new();
        }
        self.make_room(0, used, oom)
    }

    pub fn make_room(&self, need: u64, protect: &[String], all: bool) -> Vec<String> {
        self.room(need, protect, all, "after running out of video memory")
    }

    /// [`Self::make_room`]; `all_why`: what the log says an `all` unload is for.
    /// the reserve kept is [`Self::reserve`] (the editor's share included).
    fn room(&self, need: u64, protect: &[String], all: bool, all_why: &str) -> Vec<String> {
        let mut gone = Vec::new();
        let Some(mut now) = (self.vram)() else { return gone };
        let reserve = self.reserve(now.total);
        let margin = self.margin();
        // Never a pinned model; while a `preload` runs, never a recently used one.
        let pinned = self.pinned();
        let protect = &self.with_prefetch_protect(protect);
        while all || now.free < need.saturating_add(reserve) {
            let short = all || now.free < need.saturating_add(margin);
            // What is missing, for the cost-aware choice (everything: `all`).
            let short_by = if all { u64::MAX } else { need.saturating_add(reserve).saturating_sub(now.free) };
            let ids = self.loaded();
            let reloads: HashMap<String, u64> = {
                let t = lock(&self.costs);
                ids.into_iter().filter_map(|id| t.load_ms(&id).map(|ms| (id, ms))).collect()
            };
            let picked = {
                let mut models = lock(&self.models);
                let t = Instant::now();
                let held = |m: &Loaded| Arc::strong_count(&m.model) > 1 || (!short && t.saturating_duration_since(m.last_used) < memory::RECENT);
                let candidates = models.iter().map(|(id, m)| Candidate {
                    id,
                    last_used: m.last_used,
                    in_use: held(m),
                    cost: m.cost,
                    load_ms: reloads.get(id).copied(),
                    pinned: pinned.contains(id),
                });
                let id = memory::victim(candidates, protect, short_by).map(str::to_string);
                id.and_then(|id| models.remove(&id).map(|m| (id, m)))
            };
            let Some((id, m)) = picked else {
                if short && !all && need > 0 {
                    log::warn!(
                        "video memory is short: {} MB free, {} MB wanted + {} MB reserve, and no idle model to unload",
                        memory::mb(now.free),
                        memory::mb(need),
                        memory::mb(reserve)
                    );
                }
                break;
            };
            let planned = m.cost;
            drop(m);
            // Candle frees on its stream: let that finish before measuring.
            let _ = self.device.candle.synchronize();
            let after = (self.vram)().unwrap_or(now);
            let freed = after.free.saturating_sub(now.free);
            if freed > 0 {
                lock(&self.resident).insert(id.clone(), freed);
            }
            let why = if all {
                all_why.to_string()
            } else {
                format!("{} MB free, {} MB wanted + {} MB reserve", memory::mb(now.free), memory::mb(need), memory::mb(reserve))
            };
            let line = format!("unloaded {id} for video memory ({why}; it gave back {} MB, planned {} MB)", memory::mb(freed), memory::mb(planned));
            log::info!("{line}");
            self.evictions.fetch_add(1, Ordering::SeqCst);
            *lock(&self.last_eviction) = Some(line);
            gone.push(id);
            now = after;
        }
        gone
    }

    /// Ids of the models in memory, sorted.
    pub fn loaded(&self) -> Vec<String> {
        let mut ids: Vec<String> = lock(&self.models).keys().cloned().collect();
        ids.sort();
        ids
    }

    /// Drop `ids` (all when `None`); returns the ones that were loaded. A model a running job
    /// still holds is freed when that job ends. pinned models too (see
    /// [`Self::unload_with`]).
    pub fn unload(&self, ids: Option<&[String]>) -> Vec<String> {
        self.unload_with(ids, true)
    }

    /// [`Self::unload`], keeping the pinned models unless `force` (their pins stay
    /// either way and hold again once they load).
    pub fn unload_with(&self, ids: Option<&[String]>, force: bool) -> Vec<String> {
        // A forced unload (Free GPU Memory, shutdown) lets the kept PCM go too.
        if force {
            crate::audio_cache::global().clear();
        }
        let kept = if force { Vec::new() } else { self.pinned() };
        // The frames `interp` keeps go with the models (all of them, or any frame
        // model: the host's idle unload names the interpolation exports it used; frames and
        // their tensors held up to half a gigabyte after it).
        let frame_model = |id: &String| self.registry.get(id).is_some_and(|s| s.kind == effectcraft_ml_protocol::ModelKind::Onnx);
        if kept.is_empty() && ids.is_none_or(|ids| ids.iter().any(frame_model)) {
            self.vision.frames.clear();
        }
        let mut models = lock(&self.models);
        let mut gone: Vec<String> = match ids {
            None if kept.is_empty() => models.drain().map(|(k, _)| k).collect(),
            None => {
                let ids: Vec<String> = models.keys().filter(|k| !kept.contains(k)).cloned().collect();
                ids.into_iter().filter(|id| models.remove(id).is_some()).collect()
            }
            Some(ids) => ids.iter().filter(|id| !kept.contains(id) && models.remove(id.as_str()).is_some()).cloned().collect(),
        };
        drop(models);
        // With pins kept, the frames go only with a frame model that went.
        if !kept.is_empty() && gone.iter().any(frame_model) {
            self.vision.frames.clear();
        }
        // RealViformer's carried states (~0.4 GB each at 1080p) go with its
        // export (named or gone, unless pinned), or with an unload of every model (they outlived Free
        // GPU Memory and idle unloads).
        let realviformer = |g: &String| crate::vision::realviformer::is_export(g) && !kept.contains(g);
        if (ids.is_none() && kept.is_empty()) || gone.iter().chain(ids.unwrap_or_default()).any(realviformer) {
            self.vision.realviformer.clear();
        }
        gone.sort();
        if !gone.is_empty() {
            log::info!("unloaded {}", gone.join(", "));
        }
        gone
    }

    pub fn keep(&self) -> bool {
        self.keep.load(Ordering::SeqCst)
    }

    /// Note that work just ended (idle time counts from now).
    pub fn touch(&self) {
        *lock(&self.last_work) = Instant::now();
    }

    /// Unload everything when the worker has been idle for `idle_secs` (unless `keep` is on or
    /// a model job is running). Returns what was unloaded.
    pub fn idle_tick(&self, now: Instant) -> Vec<String> {
        // Measured numbers reach the file between jobs too.
        self.save_costs(false);
        // And what other programs use, between jobs.
        self.sample_others(now);
        // The decoded PCM goes after two minutes unused.
        crate::audio_cache::global().expire(now);
        let limit = self.config.idle_secs;
        // Only unpinned models idle out.
        let pinned = self.pinned();
        if limit == 0 || self.keep() || self.busy.load(Ordering::SeqCst) > 0 || lock(&self.models).keys().all(|id| pinned.contains(id)) {
            return Vec::new();
        }
        let idle = now.saturating_duration_since(*lock(&self.last_work));
        if idle < Duration::from_secs(limit) {
            return Vec::new();
        }
        log::info!("idle for {} s: unloading models", idle.as_secs());
        self.unload_with(None, false)
    }

    /// Registry entry `id` and its file, or `missing_model` naming the file.
    pub fn require(&self, id: &str) -> Result<(&ModelSpec, PathBuf), JobError> {
        let spec = self.registry.get(id).ok_or_else(|| JobError::bad_request(format!("unknown model \"{id}\"")))?;
        match self.dirs.locate(spec) {
            Some(p) => Ok((spec, p)),
            None => {
                // A hand-installed row (no download source) says where the file goes.
                // Without a folder, say so (never "install it at <an error>").
                Err(JobError::missing_model(match (self.dirs.path(spec), spec.source.is_none()) {
                    (Ok(p), true) => format!("{id}: install the model file at {}", p.display()),
                    (Ok(p), false) => format!("{id} is not downloaded ({})", p.display()),
                    (Err(e), _) => format!("{id} is missing ({e})"),
                }))
            }
        }
    }

    // -- commands ------------------------------------------------------------------------------

    pub fn hello(&self) -> HelloReply {
        let reserve = (self.vram)().map(|v| self.reserve_why(v.total, Instant::now()));
        HelloReply {
            protocol: PROTOCOL,
            pid: std::process::id(),
            device: self.device.label.clone(),
            device_error: self.device.error.clone(),
            cuda_build: CUDA_BUILD,
            vram: self.device.vram(),
            ort: self.device.ort.clone(),
            versions: self.device.versions(),
            models_dir: self.dirs.models.as_deref().map(display),
            frame_weights_dir: self.dirs.frame_weights.as_deref().map(display),
            idle_secs: self.config.idle_secs,
            keep: self.keep(),
            loaded: self.loaded(),
            vram_budget: (self.vram)().map(|v| self.budget().bytes(v.total)),
            evictions: self.evictions.load(Ordering::SeqCst),
            last_eviction: lock(&self.last_eviction).clone(),
            scheduler: true,
            reserve: reserve.map(|(r, _)| r),
            reserve_why: reserve.map(|(_, why)| why.text()),
            spill: lock(&self.spill).spill().map(str::to_string),
            pins: self.pin_entries(),
            profile: Some(self.profile_summary()),
            over_budget: self.last_over_budget(),
            kernels: self.device.kernels.clone(),
        }
    }

    fn check(&self, job: &Job, p: &CheckParams) -> Result<CheckReply, JobError> {
        let specs: Vec<&ModelSpec> = match &p.models {
            None => self.registry.all().iter().collect(),
            Some(ids) => {
                ids.iter().map(|id| self.registry.get(id).ok_or_else(|| JobError::bad_request(format!("unknown model \"{id}\"")))).collect::<Result<_, _>>()?
            }
        };
        let loaded = self.loaded();
        let present: Vec<Option<PathBuf>> = specs.iter().map(|s| self.dirs.locate(s)).collect();
        let total: u64 = specs.iter().zip(&present).filter(|(_, p)| p.is_some()).map(|(s, _)| s.size).sum();
        let mut hashed = 0u64;
        let mut models = Vec::with_capacity(specs.len());
        for (spec, path) in specs.iter().zip(present) {
            let verified = match (&path, p.verify) {
                (Some(path), true) => {
                    let base = hashed;
                    let message = format!("Verifying {}", spec.id);
                    let sha = download::sha256_file(path, &|| job.cancelled(), &mut |done| job.progress_bytes(base + done, total, &message))?;
                    hashed = hashed.saturating_add(spec.size);
                    Some(sha.eq_ignore_ascii_case(&spec.sha256))
                }
                _ => None,
            };
            models.push(ModelStatus {
                id: spec.id.clone(),
                file: spec.file.clone(),
                kind: spec.kind,
                licence: spec.licence.clone(),
                size: spec.size,
                present: path.is_some(),
                path: path.as_deref().map(display),
                verified,
                downloadable: self.dirs.path(spec).is_ok() && source_url(spec, self.config.mirror.as_deref()).is_some(),
                loaded: loaded.contains(&spec.id),
                // No source at all: installed by hand.
                manual: spec.source.is_none(),
                sha256: spec.sha256.clone(),
                frame_weights: spec.base == Base::FrameWeights,
            });
        }
        Ok(CheckReply {
            device: self.device.label.clone(),
            ort: self.device.ort.clone(),
            models_dir: self.dirs.models.as_deref().map(display),
            frame_weights_dir: self.dirs.frame_weights.as_deref().map(display),
            mirror: self.config.mirror.is_some(),
            models,
        })
    }

    fn download(&self, job: &Job, p: &DownloadParams) -> Result<DownloadReply, JobError> {
        let spec = self.registry.get(&p.model).ok_or_else(|| JobError::bad_request(format!("unknown model \"{}\"", p.model)))?;
        let dest = self.dirs.path(spec).map_err(JobError::bad_request)?;
        if !lock(&self.downloads).insert(spec.id.clone()) {
            return Err(JobError::bad_request(format!("{} is already downloading", spec.id)));
        }
        let _claim = Claim { set: &self.downloads, id: &spec.id };
        let reply = |already: bool| DownloadReply { model: spec.id.clone(), path: display(&dest), bytes: spec.size, sha256: spec.sha256.clone(), already };
        // A verified copy in PyTorch's hub cache is used where it is.
        if std::fs::metadata(&dest).is_err()
            && let Some(found) = self.dirs.locate(spec)
        {
            let message = format!("Verifying {}", spec.id);
            let sha = download::sha256_file(&found, &|| job.cancelled(), &mut |done| job.progress_bytes(done, spec.size, &message))?;
            if sha.eq_ignore_ascii_case(&spec.sha256) {
                return Ok(DownloadReply { path: display(&found), ..reply(true) });
            }
        }
        // A file already there is never replaced: weights stay where the user put them.
        if let Ok(md) = std::fs::metadata(&dest) {
            if md.len() == spec.size {
                let message = format!("Verifying {}", spec.id);
                let sha = download::sha256_file(&dest, &|| job.cancelled(), &mut |done| job.progress_bytes(done, spec.size, &message))?;
                if sha.eq_ignore_ascii_case(&spec.sha256) {
                    return Ok(reply(true));
                }
            }
            return Err(JobError::internal(format!(
                "{} exists but is not {} (size or SHA-256 differ); move it away to download the registry's file",
                dest.display(),
                spec.id
            )));
        }
        let mirror = p.mirror.as_deref().or(self.config.mirror.as_deref());
        let url = source_url(spec, mirror).ok_or_else(|| match spec.source {
            None => JobError::bad_request(format!("{} has no download source: install the model file at {}", spec.id, dest.display())),
            Some(_) => JobError::bad_request(format!("{} needs a weights mirror (--weights-mirror)", spec.id)),
        })?;
        log::info!("downloading {} ({} bytes) from {url}", spec.id, spec.size);
        let (downloading, verifying) = (format!("Downloading {}", spec.id), format!("Verifying {}", spec.id));
        let fetch = Fetch { url: &url, dest: &dest, size: spec.size, sha256: &spec.sha256 };
        download::fetch(&fetch, &|| job.cancelled(), &mut |stage, done, total| {
            job.progress_bytes(
                done,
                total,
                match stage {
                    Stage::Downloading => &downloading,
                    Stage::Verifying => &verifying,
                },
            )
        })?;
        log::info!("downloaded {} to {}", spec.id, dest.display());
        Ok(reply(false))
    }
}

/// Releases a model id from the set of downloads in progress.
struct Claim<'a> {
    set: &'a Mutex<HashSet<String>>,
    id: &'a str,
}

impl Drop for Claim<'_> {
    fn drop(&mut self) {
        lock(self.set).remove(self.id);
    }
}

fn display(p: &Path) -> String {
    p.display().to_string()
}

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_profile;

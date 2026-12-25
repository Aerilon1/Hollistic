//! The footage processor renderers call for Interpret Footage ▸ AI Processing,
//! over the ML worker ([`effectcraft_render::ai::FrameProcessor`]).
//!
//! A render thread runs a frame's chain step by step: an `Upscale` step writes the frame as
//! float16 into the folder the app and the worker share ([`MlHost::scratch_dir`], large files in
//! parallel parts: [`effectcraft_ml_protocol::exchange`]), asks the worker's `upscale` for a u16
//! frame `factor ×` the size and reads it back. `Restore` steps: a run of
//! consecutive restoration models goes to the worker's `restore` in one request (one transfer for
//! the run); the weight-free methods (CAS, line darkening and thinning:
//! `effectcraft_effects::ai_filters::FILTERS`) run here, on the render thread; an unknown method
//! is skipped. At most [`SLOTS`] frames are in flight (the worker runs one at a time; a second
//! one is written meanwhile); each slot has its own pair of files. The same processor runs the
//! AI Restore effect ([`effectcraft_effects::ai_filters::Restorer`]).
//!
//! Every wait is bounded: the worker gets [`START_TIMEOUT`] to start and answer `hello`, the
//! first frame of a model and size [`FIRST_TIMEOUT`] (loading the model, picking the cuDNN
//! algorithms), later frames [`FRAME_TIMEOUT`] (more when frames queue: each waits its turn for
//! a slot, at most [`SLOT_WAIT`]). A frame that fails falls back to the frame as it is, which the
//! renderer doesn't cache, and (a timeout, the worker gone; not a frame the worker rejects) moves
//! the fingerprint (an epoch), so nothing cached with that fallback (a composited frame, a RAM
//! preview) stands in for a processed one. A worker that
//! can't run frame models (no exe, DLLs or ONNX Runtime) turns the state to Error until Restart;
//! a model that isn't installed fails only the chains that use it.
//!
//! Processed frames are cached by the processor's
//! [`identity`](FrameProcessor::identity) (what a success returns: the chain's behaviour), so a
//! fallback doesn't send every processed frame through the models again. The fingerprint is also
//! salted per process ([`session_salt`]): composites cached with a fallback (in the disk cache)
//! never pass as processed in a later session, whose fingerprint would otherwise start where
//! this one did.
//!
//! In a render without a frame job (an export, the CLI: no
//! [`effectcraft_render::ai::Ticket`]) a step that can't run (a timeout, an error, the worker or
//! the model missing) stops the render, naming the step
//! (`effectcraft_render::ai::note_step_failure`), instead of writing the frame without it; the
//! viewer's frames still fall back. A frame job cancelled while its request is in the worker
//! cancels it there.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use effectcraft_effects::ai_matte::Matte;
use effectcraft_ml_protocol::{
    Command, ErrorKind, FrameFormat, RESTORE_MODELS, RestoreParams, RestoreReply, UpscaleParams, UpscaleReply, UpscaleSequence, exchange,
};
// Mattes and object detection.
use effectcraft_effects::ai_detect::Obj;
use effectcraft_ml_protocol::{DetectParams, DetectReply, SegmentParams, SegmentReply};
use effectcraft_project::FrameProcess;
use effectcraft_raster::Image;
use effectcraft_render::ai::{FrameProcessor, set_processor};

use crate::worker::{MlError, MlHost};
use crate::{AiSettings, State, pixels};

/// Starting the worker and its `hello`.
pub const START_TIMEOUT: Duration = Duration::from_secs(120);
/// The first frame of a model at a size.
pub const FIRST_TIMEOUT: Duration = Duration::from_secs(120);
/// Any later frame (a 4× 4K frame takes about 3 s).
pub const FRAME_TIMEOUT: Duration = Duration::from_secs(30);
/// Frames in flight at once.
pub const SLOTS: usize = 2;
/// How long a render thread waits for a free slot before its frame falls back.
/// review — an export's render thread (no ticket): this long without word from the worker.
pub const SLOT_WAIT: Duration = Duration::from_secs(300);
/// An export's longest wait for a slot, and for one request, while the
/// worker keeps answering (queued heartbeats behind a long job): the speech requests' quiet
/// timeout, as the AI frames' wait.
pub const EXPORT_WAIT_CAP: Duration = Duration::from_secs(30 * 60);
/// Bumped when what the chain does changes (a `Restore` step implemented): cached frames of the
/// old behaviour are not reused. 2: restoration runs.
const CHAIN_VERSION: u64 = 2;

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    match m.lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    }
}

static CURRENT: Mutex<Option<Arc<Processor>>> = Mutex::new(None);
static INSTALLS: AtomicU64 = AtomicU64::new(0);

/// Install a processor (replacing the one before) for every renderer in the process.
pub fn install(settings: &AiSettings) {
    let p = Arc::new(Processor::new(settings, None));
    set_processor(Some(p.clone()));
    // The AI Restore effect runs through it too.
    effectcraft_effects::ai_filters::set_restorer(Some(p.clone()));
    // The matte (AI Matte, Roto Brush's Animation matte) and the detectors.
    effectcraft_effects::ai_matte::set_matter(Some(p.clone()));
    effectcraft_effects::ai_detect::set_detector(Some(p.clone()));
    // And Remove Background's SAM 2.1.
    effectcraft_render::cutout_model::set_model(Some(p.clone()));
    *lock(&CURRENT) = Some(p);
}

pub fn uninstall() {
    set_processor(None);
    effectcraft_effects::ai_filters::set_restorer(None);
    effectcraft_effects::ai_matte::set_matter(None);
    effectcraft_effects::ai_detect::set_detector(None);
    effectcraft_render::cutout_model::set_model(None);
    *lock(&CURRENT) = None;
}

/// Move the installed processor's epoch (its fingerprints, so the depth estimator's,
/// the restorer's and the matter's, change without a reinstall): an Auto model choice now
/// resolves to another model, so composites cached with the old one are keyed anew.
pub(crate) fn bump_epoch() {
    if let Some(p) = lock(&CURRENT).as_ref() {
        p.epoch.fetch_add(1, Ordering::SeqCst);
    }
}

/// Models were installed (a download in AI Engine ▸ Models finished): the installed
/// processor forgets the models it found missing (their steps fell back at once until a Restart,
/// and a download reinstalls only a stopped frame engine) and, when it had any, moves its epoch,
/// so the pictures drawn without them are drawn again (`ai_panel::watch_depth` /
/// `watch_processor` bump the revision).
pub fn models_installed() {
    if let Some(p) = lock(&CURRENT).as_ref() {
        p.forget_missing();
    }
}

/// AI Engine ▸ Models found `installed` (registry model ids) on disk or in the
/// worker's `check`, e.g. a file copied into the models folder by hand: the installed processor
/// forgets those of them it found missing and, when it had any, moves its epoch (as
/// [`models_installed`]); the others stay missing (the panel hands over only what appeared since
/// its last look).
pub fn models_found(installed: &[String]) {
    if let Some(p) = lock(&CURRENT).as_ref() {
        p.forget_found(installed);
    }
}

/// AI steps (upscaling, depth, mattes…) waiting for one of the installed processor's
/// slots, for the AI queue view.
pub(crate) fn waiting() -> usize {
    lock(&CURRENT).as_ref().map_or(0, |p| p.slots.waiting())
}

/// The installed processor's status.
pub fn status() -> ProcessStatus {
    match lock(&CURRENT).as_ref() {
        Some(p) => lock(&p.status).clone(),
        None => ProcessStatus::default(),
    }
}

/// Where a frame's time went (milliseconds), for the AI panel and the transport measurement.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Timing {
    /// The whole step as the render thread saw it.
    pub total: f64,
    /// Waiting for a slot.
    pub wait: f64,
    /// The app's side: converting the frame to float16, writing its file, reading the result's
    /// file, converting it to the renderer's image.
    pub encode: f64,
    pub write: f64,
    pub read: f64,
    pub decode: f64,
    /// The worker's side (`UpscaleReply`, `RestoreReply`): reading the input, the networks,
    /// writing the output.
    pub worker_read: f64,
    pub worker_run: f64,
    pub worker_write: f64,
    /// The request's round trip minus the worker's own time (messages, scheduling).
    pub overhead: f64,
}

impl Timing {
    /// Moving frames between the app and the worker: everything but the network and waiting.
    pub fn transport(&self) -> f64 {
        self.encode + self.write + self.read + self.decode + self.worker_read + self.worker_write + self.overhead
    }
}

#[derive(Clone, Debug, Default)]
pub struct ProcessStatus {
    pub state: State,
    /// Frames processed, frames that fell back to the frame as it is.
    pub frames: u64,
    pub fallbacks: u64,
    /// The last frame's steps (registry ids of what ran) and timing.
    pub last_model: String,
    pub last: Timing,
    pub last_error: String,
    /// Models (upscalers, restoration methods) the worker reported as not installed (their
    /// chains fall back until Restart).
    pub missing: Vec<String>,
}

pub struct Processor {
    host: Option<Arc<MlHost>>,
    /// [`FrameProcessor::identity`].
    identity: u64,
    salt: u64,
    install: u64,
    epoch: AtomicU64,
    scrub: bool,
    status: Mutex<ProcessStatus>,
    /// The slots. given out by the frame jobs' ranks (the viewer's frame, then the
    /// frames nearest the playhead), not to whichever waiting thread wakes first.
    slots: effectcraft_render::ai::Gate,
    /// Starting the worker happens once, under this lock.
    start: Mutex<bool>,
    /// (model, width, height, factor) already run: later frames get the shorter timeout
    /// (restoration runs: the models joined by `+`, factor 1). with the worker (pid)
    /// that ran it and when it last did ([`warm_on`]).
    warm: Mutex<HashMap<WarmKey, (u32, Instant)>>,
    /// Restore methods already logged as skipped (unknown ones).
    skipped: Mutex<HashSet<String>>,
    /// [`FIRST_TIMEOUT`] and [`FRAME_TIMEOUT`] (tests scale them down).
    timeouts: (Duration, Duration),
    /// [`SLOT_WAIT`] and [`EXPORT_WAIT_CAP`] (tests scale them down).
    waits: (Duration, Duration),
    /// The last word from the worker about a request of this processor.
    heard: Mutex<Option<Instant>>,
    /// [`store_identity_of`] the worker's `hello` (known once it started).
    store_id: Mutex<Option<u64>>,
    /// The process id of the worker that found `missing`'s models missing.
    missing_pid: Mutex<Option<u32>>,
    /// The look at the missing models' files ([`Processor::look_for_missing`]).
    look: Mutex<MissingLook>,
    /// Paces the epoch moves of exchange-file errors.
    file_retry: FileRetry,
    /// Per temporal-upscaler sequence key, the tag of the last frame the worker ran
    /// (it keeps that frame's state), as far as this processor knows.
    seq_tags: Mutex<HashMap<String, u64>>,
}

/// A temporal upscaler's frame: its sequence key, the chunk's frames through this
/// one (oldest first) and their tags ([`effectcraft_effects::ai_upscale_seq`]).
pub(crate) struct Seq<'a> {
    pub key: &'a str,
    pub frames: &'a [&'a Image],
    pub tags: &'a [u64],
}

/// History file numbers per slot (`uh-in-<pid>-<install>-<slot·this + j>.bin`).
const HISTORY_SLOT: usize = 1000;

/// (model, width, height, factor): what [`Processor::warm`] keeps.
type WarmKey = (String, u32, u32, u8);

/// Whether a run (`ran`: the worker's pid, when it last ran) is warm on worker `now`
/// (the running one's pid) with the runtime's idle limit `idle` (zero: none). A worker started since
/// (after the slot's idle stop, Free GPU Memory or a crash) loads the model again, and one may
/// unload a model idle past the limit: their next frame gets [`FIRST_TIMEOUT`], not
/// [`FRAME_TIMEOUT`] ("did not answer within 30 s" on an export after a long pause).
fn warm_on(ran: Option<&(u32, Instant)>, now: Option<u32>, idle: Duration) -> bool {
    ran.is_some_and(|(pid, at)| Some(*pid) == now && (idle.is_zero() || at.elapsed() < idle))
}

/// How often a step looks at the missing models' files at most.
const MISSING_LOOK: Duration = Duration::from_secs(2);

/// A model's files and their sizes at a look.
type Files = Vec<(PathBuf, u64)>;

/// `files` with their sizes now.
fn sized(files: Vec<PathBuf>) -> Files {
    files
        .into_iter()
        .map(|f| {
            let n = std::fs::metadata(&f).map_or(u64::MAX, |md| md.len());
            (f, n)
        })
        .collect()
}

/// What the looks at the missing models' files saw.
#[derive(Default)]
struct MissingLook {
    at: Option<Instant>,
    /// A look is on the disk: no second one beside it (a stalled models folder
    /// would take one render thread after the other).
    looking: bool,
    /// Each missing model's files at the last look (only the installed ones).
    last: std::collections::HashMap<String, Files>,
    /// The files a model was last asked of the worker again with: the same files found again
    /// don't ask again (a file the worker rejects isn't asked of it at every look).
    /// Also the files there when the worker said missing
    /// ([`Processor::note_rejected_files`]): it has seen those.
    handed: std::collections::HashMap<String, Files>,
}

/// A look's turn ends when this drops, also when the look panics (render
/// threads survive a panic: `looking` stuck would stop the looks for good, without a word).
struct LookTurn<'a>(&'a Mutex<MissingLook>);

impl Drop for LookTurn<'_> {
    fn drop(&mut self) {
        lock(self.0).looking = false;
    }
}

/// What the AI queue view calls a processor request.
fn step_label(command: &Command) -> &'static str {
    match command {
        Command::Upscale(_) => "AI upscale",
        Command::Restore(_) => "AI restore",
        Command::Segment(_) => "AI matte",
        Command::Detect(_) => "Object detection",
        _ => "AI processing",
    }
}

/// How often a lasting exchange-file error tries again ([`FileRetry`]).
pub(crate) const FILE_RETRY: Duration = Duration::from_secs(5);

/// Paces the epoch moves of exchange-file errors. A moved epoch re-keys the
/// viewer's frames (the AI panel's watch bumps the revision) and renders them again, so a lasting
/// error (a full `%TEMP%`) failed at once, moved the epoch again and looped: re-rendering (and
/// re-keying every depth map) and logging without end. The first error moves it; later ones
/// within `every` only owe a move, which the next fingerprint read after `every` makes ([`Self::due`]):
/// a passing error recovers by itself, a lasting one tries again once per `every`.
pub(crate) struct FileRetry {
    every: Duration,
    owed: std::sync::atomic::AtomicBool,
    last: Mutex<Option<Instant>>,
}

impl FileRetry {
    pub(crate) fn new(every: Duration) -> FileRetry {
        FileRetry { every, owed: std::sync::atomic::AtomicBool::new(false), last: Mutex::new(None) }
    }

    /// A file error: whether the epoch moves now (else a move is owed).
    pub(crate) fn failed(&self) -> bool {
        let mut last = lock(&self.last);
        if last.is_some_and(|t| t.elapsed() < self.every) {
            self.owed.store(true, Ordering::SeqCst);
            return false;
        }
        *last = Some(Instant::now());
        true
    }

    /// Whether an owed move is due now (true once; cheap while none is owed).
    pub(crate) fn due(&self) -> bool {
        if !self.owed.load(Ordering::SeqCst) {
            return false;
        }
        let mut last = lock(&self.last);
        if last.is_some_and(|t| t.elapsed() < self.every) || !self.owed.swap(false, Ordering::SeqCst) {
            return false;
        }
        *last = Some(Instant::now());
        true
    }
}

/// The tags of this processor's exchange files (`<tag>-in|out-<pid>-<install>-<slot>.bin`):
/// upscale, restore, depth, segment, detect.
const FILE_TAGS: [&str; 6] = ["up", "rs", "dp", "sg", "dt", "uh"]; // "uh": upscale history

/// Whether `name` is an exchange file of processor `install` of process `pid`.
fn exchange_file_of(name: &str, pid: u32, install: u64) -> bool {
    let parts: Vec<&str> = name.strip_suffix(".bin").unwrap_or_default().split('-').collect();
    matches!(parts.as_slice(), [tag, io, p, i, slot]
        if FILE_TAGS.contains(tag) && matches!(*io, "in" | "out") && *p == pid.to_string() && *i == install.to_string() && slot.parse::<usize>().is_ok())
}

/// A processor's exchange files go with it: every AI Engine Apply / Restart and every
/// model download installs a new one, and each left its slots' files (up to ~200 MB a slot for a 4×
/// upscale of 1080p) in `%TEMP%` until the app quit.
impl Drop for Processor {
    fn drop(&mut self) {
        let pid = std::process::id();
        let Ok(files) = std::fs::read_dir(crate::worker::scratch::path(&std::env::temp_dir(), pid)) else { return };
        for f in files.flatten() {
            if f.file_name().to_str().is_some_and(|n| exchange_file_of(n, pid, self.install)) {
                let _ = std::fs::remove_file(f.path());
            }
        }
    }
}

impl Processor {
    /// A processor over `host` (`None`: the process-wide worker host).
    pub(crate) fn new(settings: &AiSettings, host: Option<Arc<MlHost>>) -> Processor {
        use std::hash::{Hash, Hasher};
        let install = INSTALLS.fetch_add(1, Ordering::SeqCst);
        let mut h = std::collections::hash_map::DefaultHasher::new();
        (0x00a1_9f0c_u64, CHAIN_VERSION).hash(&mut h);
        let identity = h.finish();
        (session_salt(), install).hash(&mut h);
        Processor {
            host,
            identity,
            salt: h.finish(),
            install,
            epoch: AtomicU64::new(0),
            scrub: settings.scrub,
            status: Mutex::new(ProcessStatus { state: State::Idle, ..ProcessStatus::default() }),
            slots: effectcraft_render::ai::Gate::new(SLOTS),
            start: Mutex::new(false),
            warm: Mutex::new(HashMap::new()),
            skipped: Mutex::new(HashSet::new()),
            timeouts: (FIRST_TIMEOUT, FRAME_TIMEOUT),
            waits: (SLOT_WAIT, EXPORT_WAIT_CAP),
            heard: Mutex::new(None),
            store_id: Mutex::new(None),
            missing_pid: Mutex::new(None),
            look: Mutex::new(MissingLook::default()),
            file_retry: FileRetry::new(FILE_RETRY),
            seq_tags: Mutex::new(HashMap::new()),
        }
    }

    /// An exchange-file error: the frame fails; the epoch moves only as
    /// [`FileRetry`] paces it (else the frame falls back as a rejected one).
    fn file_error(&self, why: String) -> Outcome {
        if self.file_retry.failed() { Outcome::Fail(why) } else { Outcome::Rejected(why) }
    }

    /// The timeout of a request whose model and size ran already (`warm`) or not.
    fn timeout(&self, warm: bool) -> Duration {
        if warm { self.timeouts.1 } else { self.timeouts.0 }
    }

    /// Whether `key` ran on the running worker within its idle limit ([`warm_on`]).
    fn is_warm(&self, host: &MlHost, key: &WarmKey) -> bool {
        warm_on(lock(&self.warm).get(key), host.running_pid(), Duration::from_secs(host.runtime().idle_secs))
    }

    /// `key` ran on the running worker just now.
    fn note_warm(&self, host: &MlHost, key: WarmKey) {
        if let Some(pid) = host.running_pid() {
            lock(&self.warm).insert(key, (pid, Instant::now()));
        }
    }

    // pub(crate): `cutout`'s `can_propagate` reads the runtime.
    pub(crate) fn host(&self) -> Arc<MlHost> {
        match &self.host {
            Some(h) => h.clone(),
            None => MlHost::global().unwrap_or_else(|| MlHost::ensure_installed(None)),
        }
    }

    /// The worker, started (Remove Background's requests, `crate::cutout`).
    pub(crate) fn worker(&self) -> Result<Arc<MlHost>, String> {
        let host = self.host();
        self.ensure_started(&host)?;
        Ok(host)
    }

    fn state(&self) -> State {
        lock(&self.status).state.clone()
    }

    /// [`models_installed`] on this processor: whether a model was marked missing.
    fn forget_missing(&self) -> bool {
        let had = !std::mem::take(&mut lock(&self.status).missing).is_empty();
        if had {
            self.epoch.fetch_add(1, Ordering::SeqCst);
        }
        had
    }

    /// [`models_found`] on this processor: whether one of `installed` was missing.
    fn forget_found(&self, installed: &[String]) -> bool {
        let had = {
            let mut st = lock(&self.status);
            let n = st.missing.len();
            st.missing.retain(|m| !installed.contains(m));
            st.missing.len() != n
        };
        if had {
            self.epoch.fetch_add(1, Ordering::SeqCst);
        }
        had
    }

    /// A worker other than the one that found the models missing runs (`running`:
    /// its process id; it read the models folder anew): forget them, so the next step asks it.
    /// Nothing while no worker runs (it would start one just to ask).
    /// When it isn't known which worker found them missing (`fall_back`
    /// couldn't tell: its look at the worker never waits, so a moment's contention reads none),
    /// the one running now is taken as it: forgetting would move the epoch (every AI picture and
    /// cache keyed anew) and ask again for nothing.
    fn forget_if_other_worker(&self, running: Option<u32>) -> bool {
        if lock(&self.status).missing.is_empty() || running.is_none() {
            return false;
        }
        {
            let mut pid = lock(&self.missing_pid);
            if pid.is_none() {
                *pid = running;
            }
            if *pid == running {
                return false;
            }
        }
        self.forget_missing()
    }

    /// [`Self::forget_if_other_worker`] with the worker running now.
    fn forget_missing_of_other_worker(&self) {
        if !lock(&self.status).missing.is_empty() {
            self.forget_if_other_worker(self.host.clone().or_else(MlHost::global).and_then(|h| h.running_pid()));
            self.look_for_missing();
        }
    }

    /// At most every [`MISSING_LOOK`], [`Self::look_at_missing`] in the models
    /// folders of the worker host (never starts one): a model copied in by hand is found without
    /// AI Engine ▸ Models open.
    fn look_for_missing(&self) {
        self.take_look_turn(|| {
            if let Some(host) = self.host.clone().or_else(MlHost::global) {
                self.look_at_missing(host.runtime());
            }
        });
    }

    /// `look`, unless one is running or ran within [`MISSING_LOOK`].
    fn take_look_turn(&self, look: impl FnOnce()) {
        {
            // Never waits: render steps come through here.
            // poisoned counts as free, as in [`lock`]: `try_lock` would refuse it for good.
            let mut state = match self.look.try_lock() {
                Ok(g) => g,
                Err(std::sync::TryLockError::Poisoned(p)) => p.into_inner(),
                Err(std::sync::TryLockError::WouldBlock) => return,
            };
            if state.looking || state.at.is_some_and(|t| t.elapsed() < MISSING_LOOK) {
                return;
            }
            state.at = Some(Instant::now());
            state.looking = true;
        }
        let _ends = LookTurn(&self.look);
        look();
    }

    /// The worker said `model` is missing: the files there now are the ones it
    /// said that with, so the looks ask it again only for other ones (a copy that finishes has
    /// another size; none there: any that come).
    fn note_rejected_files(&self, model: &str) {
        let now = crate::runtime::installed_files(self.host().runtime(), model).map(sized);
        let mut look = lock(&self.look);
        match now {
            Some(files) => look.handed.insert(model.to_string(), files),
            None => look.handed.remove(model),
        };
    }

    /// One look at the files of the models found missing
    /// ([`crate::runtime::installed_files`]; only theirs): a model whose files are there with the
    /// same sizes as at the last look (a copy that finished) is forgotten as missing
    /// ([`Self::forget_found`]), so its next step asks the worker, unless it was asked with these
    /// very files already (the worker said missing again: the same files don't ask again, other
    /// ones do). Whether one was forgotten.
    fn look_at_missing(&self, rt: &crate::runtime::Runtime) -> bool {
        self.look_at_missing_with(|m| crate::runtime::installed_files(rt, m))
    }

    /// [`Self::look_at_missing`] with `files_of` finding a model's files. The disk
    /// is read before the lock is taken: a slow models folder holds up no one else.
    fn look_at_missing_with(&self, files_of: impl Fn(&str) -> Option<Vec<PathBuf>>) -> bool {
        let missing = lock(&self.status).missing.clone();
        let seen: Vec<Option<Files>> = missing.iter().map(|m| files_of(m).map(sized)).collect();
        let mut found: Vec<String> = vec![];
        {
            let mut look = lock(&self.look);
            look.last.retain(|m, _| missing.contains(m));
            for (m, now) in missing.iter().zip(seen) {
                let Some(now) = now else {
                    look.last.remove(m);
                    // gone: what comes next is a new copy, whatever its size.
                    look.handed.remove(m);
                    continue;
                };
                let settled = look.last.insert(m.clone(), now.clone()).as_ref() == Some(&now);
                if settled && look.handed.get(m) != Some(&now) {
                    look.handed.insert(m.clone(), now);
                    found.push(m.clone());
                }
            }
        }
        if !found.is_empty() {
            log::info!("AI models found in the models folder: {}", found.join(", "));
        }
        !found.is_empty() && self.forget_found(&found)
    }

    /// The worker that runs this processor's requests said `hello`.
    pub(crate) fn note_hello(&self, hello: &effectcraft_ml_protocol::HelloReply) {
        *lock(&self.store_id) = Some(store_identity_of(hello));
    }

    /// [`store_identity_of`] the worker's `hello`: this processor's (it started
    /// the worker), else the running worker's when another feature started it (never starts one
    /// or waits). `None` while no worker has answered.
    pub fn store_identity(&self) -> Option<u64> {
        if let Some(id) = *lock(&self.store_id) {
            return Some(id);
        }
        let host = self.host.clone().or_else(MlHost::global)?;
        host.status().hello.map(|h| store_identity_of(&h))
    }

    /// Fall back: count it and, when `moves` (the host's state changed what frames get: a
    /// timeout, the worker gone, an error state, a model found missing), move the epoch (see the
    /// module docs). a frame the worker rejects (out of memory, a bad
    /// request) or a bad step would fail the same way again: it doesn't move the epoch, as in
    /// the interpolator, so the viewer (which renders anew when the fingerprint moves) doesn't
    /// loop on it.
    fn fallback(&self, why: Option<String>, moves: bool) -> Option<Image> {
        if moves {
            self.epoch.fetch_add(1, Ordering::SeqCst);
        }
        let mut st = lock(&self.status);
        st.fallbacks += 1;
        if let Some(w) = why {
            log::warn!("AI processing: {w}");
            st.last_error = w;
        }
        None
    }

    /// The worker started and able to run frame models (once; an error sticks until Restart).
    fn ensure_started(&self, host: &MlHost) -> Result<(), String> {
        let mut started = lock(&self.start);
        if *started {
            return Ok(());
        }
        if let State::Error(e) = self.state() {
            return Err(e);
        }
        lock(&self.status).state = State::Starting;
        let r = (|| {
            if let Some(p) = host.problem() {
                return Err(p);
            }
            let hello = host.hello(START_TIMEOUT).map_err(|e| format!("the ML worker did not start: {e}"))?;
            if !hello.ort.available {
                return Err(format!("the ML worker has no ONNX Runtime: {}", hello.ort.error.unwrap_or_default()));
            }
            if !hello.ort.cuda {
                log::warn!("AI processing: ONNX Runtime without CUDA; models run on the CPU (slow)");
            }
            Ok(hello)
        })();
        // The disk caches' identity of this worker's results.
        if let Ok(hello) = &r {
            self.note_hello(hello);
        }
        let mut st = lock(&self.status);
        match r {
            Ok(_) => {
                *started = true;
                st.state = State::Ready;
                Ok(())
            }
            Err(e) => {
                st.state = State::Error(e.clone());
                Err(e)
            }
        }
    }

    /// A free slot (bounded wait). a frame job cancelled while it waits
    /// ([`effectcraft_render::ai::Ticket`]) leaves the line ([`Outcome::Cancelled`]). A frame job
    /// that waited too long (frames nearer the playhead kept going first) is cancelled too: its
    /// frame isn't finished or cached, and the viewer asks for it again when it is still wanted.
    /// The viewer's own frame is never cancelled (it would never show): it falls back.
    ///
    /// A render without a frame job (an export) waits on while the worker
    /// keeps answering about the frames in the slots (their requests queued behind a long job
    /// hear its heartbeats): `limit` counts silence, at most [`EXPORT_WAIT_CAP`] in total.
    fn take_slot(&self) -> Result<usize, Outcome> {
        self.take_slot_within(self.waits.0)
    }

    fn take_slot_within(&self, limit: Duration) -> Result<usize, Outcome> {
        use effectcraft_render::ai::{RANK_VIEWER, Refused};
        let (t0, cap) = (Instant::now(), self.waits.1);
        // An export's ticket waits as no ticket does.
        let export = effectcraft_render::ai::exporting();
        let mut wait = if export { limit.min(cap) } else { limit };
        loop {
            match self.slots.take(wait) {
                Ok(s) => return Ok(s),
                Err(Refused::Cancelled) => return Err(Outcome::Cancelled),
                Err(Refused::TimedOut) => match effectcraft_render::ai::ticket().filter(|_| !export) {
                    Some(t) if t.rank() != RANK_VIEWER => {
                        t.cancel();
                        return Err(Outcome::Cancelled);
                    }
                    Some(_) => return Err(Outcome::Fail("no free slot for the frame in time".into())),
                    // An export: until `limit` of silence or the cap.
                    None => {
                        let quiet = lock(&self.heard).map_or(t0, |h| h.max(t0)).elapsed();
                        wait = limit.saturating_sub(quiet).min(cap.saturating_sub(t0.elapsed()));
                        if wait.is_zero() {
                            return Err(Outcome::Fail("no free slot for the frame in time".into()));
                        }
                    }
                },
            }
        }
    }

    /// `command` to the worker. Every word about it counts as the worker
    /// answering (the export's slot wait); a frame job cancelled meanwhile cancels it there; a
    /// render without a frame job (an export) gives up after [`EXPORT_WAIT_CAP`] even while the
    /// worker keeps sending heartbeats (a job ahead of it that doesn't end).
    fn call(&self, host: &MlHost, command: &Command, timeout: Duration) -> Result<effectcraft_ml_protocol::Done, MlError> {
        let t0 = Instant::now();
        let ticket = effectcraft_render::ai::ticket();
        let cap = effectcraft_render::ai::is_export(ticket.as_deref()).then_some(self.waits.1);
        // The frame job's class in the worker's line (none: an export's).
        let sched = crate::sched::of(ticket.as_deref(), step_label(command));
        let over = || cap.is_some_and(|c| t0.elapsed() > c);
        let mut on = |p: Option<&effectcraft_ml_protocol::Progress>| {
            if p.is_some() {
                *lock(&self.heard) = Some(Instant::now());
            }
            !effectcraft_render::ai::cancelled() && !over()
        };
        let r = host.call_sched(command, &sched, &mut on, timeout);
        *lock(&self.heard) = Some(Instant::now());
        match r {
            Err(MlError::Cancelled) if over() => {
                let min = cap.unwrap_or_default().as_secs().div_ceil(60);
                Err(MlError::Timeout(format!("the ML worker was busy with other work for {min} min")))
            }
            r => r,
        }
    }

    fn give_slot(&self, s: usize) {
        self.slots.give(s);
    }

    /// One `Upscale` step on `img` (opaque frames travel as 3 channels).
    fn upscale(&self, host: &MlHost, img: &Image, model: &str, factor: u8, seq: Option<&Seq<'_>>, t: &mut Timing) -> Result<Image, Outcome> {
        let t0 = Instant::now();
        let slot = self.take_slot()?;
        t.wait += ms(t0);
        let r = match seq {
            None => self.upscale_in(host, img, model, factor, slot, None, t),
            Some(s) => self.upscale_seq_in(host, img, model, factor, slot, s, t),
        };
        self.give_slot(slot);
        r
    }

    /// A temporal upscaler's frame `img` of sequence `s`: the worker steps on from
    /// the state it kept when it last ran the frame before (as far as this processor knows); else,
    /// or when it answers that it no longer has it, the chunk's earlier frames go along to replay.
    #[allow(clippy::too_many_arguments)]
    fn upscale_seq_in(&self, host: &MlHost, img: &Image, model: &str, factor: u8, slot: usize, s: &Seq<'_>, t: &mut Timing) -> Result<Image, Outcome> {
        let n = s.tags.len();
        let tag = s.tags.last().copied().unwrap_or(1);
        let after = n.checked_sub(2).and_then(|i| s.tags.get(i)).copied().unwrap_or(0);
        let earlier = s.frames.get(..s.frames.len().saturating_sub(1)).unwrap_or(&[]);
        let mut req = UpscaleSequence { key: s.key.to_string(), after, tag, history: Vec::new() };
        let known = after != 0 && lock(&self.seq_tags).get(s.key) == Some(&after);
        let first = if after == 0 || known {
            match self.upscale_in(host, img, model, factor, slot, Some(&req), t) {
                Err(Outcome::Rejected(why)) if after != 0 => {
                    log::info!("{model}: {why}; resending with the {} earlier frames", earlier.len());
                    None
                }
                r => Some(r),
            }
        } else {
            None
        };
        let r = match first {
            Some(r) => r,
            None => {
                req.history = self.write_history(host, img, earlier, slot)?;
                self.upscale_in(host, img, model, factor, slot, Some(&req), t)
            }
        };
        let mut tags = lock(&self.seq_tags);
        match &r {
            Ok(_) => tags.insert(s.key.to_string(), tag),
            Err(_) => tags.remove(s.key),
        };
        r
    }

    /// `frames` (the size of `img`, as many channels as `img` travels with) written
    /// to slot `slot`'s history files; their paths, oldest first.
    fn write_history(&self, host: &MlHost, img: &Image, frames: &[&Image], slot: usize) -> Result<Vec<String>, Outcome> {
        let dir = host.scratch_dir().map_err(|e| self.file_error(format!("the frame exchange folder: {e}")))?;
        let c = if pixels::opaque(img) { 3 } else { 4 };
        let mut out = Vec::with_capacity(frames.len());
        for (j, f) in frames.iter().enumerate() {
            if (f.width, f.height) != (img.width, img.height) {
                return Err(Outcome::Rejected(format!("an earlier frame is {}×{}, the frame {}×{}", f.width, f.height, img.width, img.height)));
            }
            let p = dir.join(format!("uh-in-{}-{}-{}.bin", std::process::id(), self.install, slot.saturating_mul(HISTORY_SLOT).saturating_add(j)));
            exchange::write(&p, &pixels::encode(f, c)).map_err(|e| self.file_error(format!("{}: {e}", p.display())))?;
            out.push(p.display().to_string());
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn upscale_in(
        &self,
        host: &MlHost,
        img: &Image,
        model: &str,
        factor: u8,
        slot: usize,
        seq: Option<&UpscaleSequence>,
        t: &mut Timing,
    ) -> Result<Image, Outcome> {
        let key = (model.to_string(), img.width, img.height, factor);
        let out = (img.width.saturating_mul(u32::from(factor)), img.height.saturating_mul(u32::from(factor)));
        let cmd = |c: u8, input: String, out: String| {
            Command::Upscale(UpscaleParams {
                model: Some(model.into()),
                factor,
                width: img.width,
                height: img.height,
                channels: c,
                input,
                out,
                format: FrameFormat::U16,
                half: true,
                sequence: seq.cloned(),
            })
        };
        let info = |r: &UpscaleReply| FrameReply {
            size: (r.width, r.height, r.channels as usize, r.format),
            models: r.model.clone(),
            ms: r.ms,
            read_ms: r.read_ms,
            run_ms: r.run_ms,
            write_ms: r.write_ms,
        };
        // A replay runs the network once per earlier frame too.
        let runs = seq.map_or(1, |s| u32::try_from(s.history.len()).unwrap_or(u32::MAX).saturating_add(1));
        self.frame_call(host, img, "up", slot, key, out, runs, t, cmd, info).map_err(|o| match o {
            Outcome::Missing(_, m) => Outcome::Missing(model.into(), m),
            o => o,
        })
    }

    /// Restoration models `methods` (in order, one request) on `img`.
    fn restore(&self, host: &MlHost, img: &Image, methods: &[String], strength: &[f64], t: &mut Timing) -> Result<Image, Outcome> {
        let t0 = Instant::now();
        let slot = self.take_slot()?;
        t.wait += ms(t0);
        let key = (methods.join("+"), img.width, img.height, 1);
        let cmd = |c: u8, input: String, out: String| {
            Command::Restore(RestoreParams {
                models: methods.to_vec(),
                width: img.width,
                height: img.height,
                channels: c,
                input,
                out,
                format: FrameFormat::U16,
                half: true,
                strength: strength.to_vec(),
            })
        };
        let info = |r: &RestoreReply| FrameReply {
            size: (r.width, r.height, r.channels as usize, r.format),
            models: r.models.join(" → "),
            ms: r.ms,
            read_ms: r.read_ms,
            run_ms: r.run_ms,
            write_ms: r.write_ms,
        };
        let r = self.frame_call(host, img, "rs", slot, key, (img.width, img.height), 1, t, cmd, info).map_err(|o| match o {
            // The worker names the model it misses first in its message.
            Outcome::Missing(_, m) => {
                let which = methods.iter().find(|x| m.starts_with(&format!("{x}:"))).or(methods.first()).cloned().unwrap_or_default();
                Outcome::Missing(which, m)
            }
            o => o,
        });
        self.give_slot(slot);
        r
    }

    /// One frame through the worker in slot `slot`: `img` written (float16, 3 channels when
    /// opaque), `cmd(channels, input, output)` asked, the u16 answer of size `out` read back.
    #[allow(clippy::too_many_arguments)]
    fn frame_call<R: serde::de::DeserializeOwned>(
        &self,
        host: &MlHost,
        img: &Image,
        tag: &str,
        slot: usize,
        key: (String, u32, u32, u8),
        (w, h): (u32, u32),
        runs: u32,
        t: &mut Timing,
        cmd: impl FnOnce(u8, String, String) -> Command,
        info: impl FnOnce(&R) -> FrameReply,
    ) -> Result<Image, Outcome> {
        let dir = host.scratch_dir().map_err(|e| self.file_error(format!("the frame exchange folder: {e}")))?;
        let name = format!("{}-{}-{slot}", std::process::id(), self.install);
        let (fin, fout): (PathBuf, PathBuf) = (dir.join(format!("{tag}-in-{name}.bin")), dir.join(format!("{tag}-out-{name}.bin")));
        let te = Instant::now();
        let c = if pixels::opaque(img) { 3 } else { 4 };
        let bytes = pixels::encode(img, c);
        t.encode += ms(te);
        let tw = Instant::now();
        exchange::write(&fin, &bytes).map_err(|e| self.file_error(format!("{}: {e}", fin.display())))?;
        drop(bytes);
        t.write += ms(tw);
        let timeout = self.timeout(self.is_warm(host, &key)).saturating_mul(runs.max(1)); // `runs` network runs
        let command = cmd(c as u8, fin.display().to_string(), fout.display().to_string());
        let tc = Instant::now();
        let reply = self.call(host, &command, timeout).and_then(|d| {
            d.decode::<R>().map_err(|e| MlError::Failed { kind: ErrorKind::Internal, message: format!("unexpected answer from the ML worker: {e}") })
        });
        let call = ms(tc);
        let r = match reply {
            Ok(r) => info(&r),
            Err(MlError::Unavailable(m)) => return Err(Outcome::Fatal(m)),
            Err(MlError::Failed { kind: ErrorKind::MissingModel, message }) => return Err(Outcome::Missing(String::new(), message)),
            // The worker answered: the frame was rejected.
            Err(e @ MlError::Failed { .. }) => return Err(Outcome::Rejected(e.to_string())),
            Err(MlError::Cancelled) if effectcraft_render::ai::cancelled() => return Err(Outcome::Cancelled),
            Err(e) => return Err(Outcome::Fail(e.to_string())),
        };
        self.note_warm(host, key);
        (t.worker_read, t.worker_run, t.worker_write) = (t.worker_read + r.read_ms, t.worker_run + r.run_ms, t.worker_write + r.write_ms);
        t.overhead += (call - r.ms).max(0.0);
        lock(&self.status).last_model = r.models.clone();
        if r.size != (w, h, c, FrameFormat::U16) {
            let (rw, rh, rc, rf) = r.size;
            return Err(Outcome::Rejected(format!("the worker answered a {rw}×{rh}×{rc} {rf:?} frame for {w}×{h}×{c} u16")));
        }
        let tr = Instant::now();
        let mut out = vec![0u8; w as usize * h as usize * c * 2];
        exchange::read_into(&fout, &mut out).map_err(|e| self.file_error(format!("{}: {e}", fout.display())))?;
        t.read += ms(tr);
        let td = Instant::now();
        let img = pixels::decode_u16(&out, w, h, c).ok_or_else(|| Outcome::Fail("the processed frame has the wrong size".into()))?;
        t.decode += ms(td);
        Ok(img)
    }
}

/// What [`Processor::frame_call`] needs of a reply.
struct FrameReply {
    /// width, height, channels, format.
    size: (u32, u32, usize, FrameFormat),
    /// The exports that ran.
    models: String,
    ms: f64,
    read_ms: f64,
    run_ms: f64,
    write_ms: f64,
}

/// AI step `step` ("upscale") couldn't run because of `why`: in a render
/// without a frame job (an export, the CLI) that stops the render, naming the step; the
/// viewer's frames (a ticket) just fall back.
fn stop_export(step: &str, why: &str) {
    if effectcraft_render::ai::exporting() {
        // An export's ticket counts like no ticket.
        effectcraft_render::ai::note_step_failure(1, &format!("AI {step} failed: {why}"));
    }
}

/// What a chain's step is called in an export's error ("AI upscale failed: …").
fn step_name(step: &FrameProcess) -> &'static str {
    match step {
        FrameProcess::Upscale { .. } => "upscale",
        FrameProcess::Restore { .. } => "restoration",
        FrameProcess::Depth { .. } => "depth",
    }
}

impl Processor {
    /// A step that didn't succeed: the frame falls back (see [`Outcome`]). and
    /// an export stops ([`stop_export`]; not for a cancelled frame job).
    fn failed(&self, step: &str, o: Outcome) -> Option<Image> {
        if let Outcome::Fatal(e) | Outcome::Missing(_, e) | Outcome::Fail(e) | Outcome::Rejected(e) = &o {
            stop_export(step, e);
        }
        self.fall_back(o)
    }

    /// [`Self::failed`] without stopping an export (Detect Objects is a command of its own, not
    /// a frame of a render).
    fn fall_back(&self, o: Outcome) -> Option<Image> {
        match o {
            Outcome::Fatal(e) => {
                lock(&self.status).state = State::Error(e.clone());
                self.fallback(Some(e), true)
            }
            Outcome::Missing(m, e) => {
                *lock(&self.missing_pid) = self.host().running_pid();
                self.note_rejected_files(&m);
                // once: requests in flight are rejected together, and a look
                // would see a twice-listed model's new file twice, "settled" at its first sight.
                let mut st = lock(&self.status);
                if !st.missing.contains(&m) {
                    st.missing.push(m);
                }
                drop(st);
                self.fallback(Some(format!("{e} (Help > AI Add-ons > Details for experts)")), true)
            }
            Outcome::Fail(e) => self.fallback(Some(e), true),
            Outcome::Rejected(e) => self.fallback(Some(e), false),
            // Not a failure: nothing of the frame is kept.
            Outcome::Cancelled => None,
        }
    }
}

/// A weight-free restoration method (run in the app).
fn is_filter(method: &str) -> bool {
    effectcraft_effects::ai_filters::FILTERS.iter().any(|(m, _)| *m == method)
}

/// A Classic (no AI) upscale step (it runs here, not in the worker).
fn is_classic_step(step: &FrameProcess) -> bool {
    matches!(step, FrameProcess::Upscale { model, .. } if effectcraft_effects::ai_upscale::is_classic_id(model))
}

/// `img` upscaled `factor` × (2 or 4) by Classic (no AI) at its default controls,
/// within the worker's size limit (`effectcraft_effects::ai_upscale::MAX_SIDE`).
pub(crate) fn classic_upscale(img: &Image, factor: u8) -> Result<Image, String> {
    use effectcraft_effects::{ai_upscale::MAX_SIDE, upscale_classic};
    if !(factor == 2 || factor == 4) {
        return Err(format!("upscale factor {factor} (2 or 4)"));
    }
    let k = u32::from(factor);
    let (w, h) = (img.width.saturating_mul(k), img.height.saturating_mul(k));
    if w > MAX_SIDE || h > MAX_SIDE {
        return Err(format!("Classic {factor}× would make a {w}×{h} frame, larger than {MAX_SIDE} pixels"));
    }
    Ok(upscale_classic::upscale(img, w, h, f64::from(factor), &upscale_classic::Opts::default()))
}

/// A restoration model (run by the worker's `restore`).
fn is_model(method: &str) -> bool {
    RESTORE_MODELS.contains(&method)
}

/// A model's strength (0..1) from its step's `strength` parameter (a
/// percentage, as the AI Restore effect and the dialog show it); −1 = the model's default.
fn strength_of(_method: &str, params: &std::collections::BTreeMap<String, f64>) -> f64 {
    params.get("strength").copied().filter(|v| v.is_finite()).map_or(-1.0, |v| (v / 100.0).clamp(0.0, 1.0))
}

/// How a step ended, when it didn't succeed.
enum Outcome {
    /// The worker can't run frame models: Error until Restart.
    Fatal(String),
    /// The model isn't installed: its chains fall back until Restart.
    Missing(String, String),
    /// This frame failed (a timeout, the worker died, its file): it falls back.
    Fail(String),
    /// The worker rejected this frame (out of memory, a bad request): it
    /// falls back without moving the epoch (it would fail again).
    Rejected(String),
    /// The frame job was cancelled (or waited too long and was cancelled) before
    /// the step ran: nothing of its render is cached ([`effectcraft_render::ai::cancelled`]).
    Cancelled,
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.0
}

/// A random number per process (std's per-process random hash keys): the
/// fingerprint of one session never matches another's (see the module docs).
pub(crate) fn session_salt() -> u64 {
    use std::hash::BuildHasher;
    static SALT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *SALT.get_or_init(|| std::collections::hash_map::RandomState::new().hash_one(0x5e55_1011_u64))
}

impl FrameProcessor for Processor {
    fn fingerprint(&self) -> u64 {
        // A file error's owed move.
        if self.file_retry.due() {
            self.epoch.fetch_add(1, Ordering::SeqCst);
        }
        self.salt ^ self.epoch.load(Ordering::SeqCst).wrapping_mul(0x9e37_79b9_7f4a_7c15)
    }

    fn identity(&self) -> u64 {
        self.identity
    }

    fn on_draft(&self) -> bool {
        self.scrub
    }

    fn process(&self, _frame: u64, chain: &[FrameProcess], img: &Image) -> Option<Image> {
        self.run_chain(chain, img, None) // No sequence (Interpret Footage: frame by frame)
    }
}

impl Processor {
    /// [`FrameProcessor::process`]; `seq`: the sequence of a temporal upscaler's
    /// frame (its first `Upscale` step on `img` carries it to the worker).
    fn run_chain(&self, chain: &[FrameProcess], img: &Image, seq: Option<&Seq<'_>>) -> Option<Image> {
        // A chain of Classic (no AI) upscales needs no worker: it runs whatever its state.
        let worker_free = !chain.is_empty() && chain.iter().all(is_classic_step);
        if img.is_empty() || (!worker_free && matches!(self.state(), State::Error(_) | State::Off)) {
            // An export stops on a worker that can't run frame models.
            if let (State::Error(e), Some(step)) = (self.state(), chain.iter().find(|s| !matches!(s, FrameProcess::Depth { .. })))
                && !img.is_empty()
            {
                stop_export(step_name(step), &e);
            }
            lock(&self.status).fallbacks += 1;
            return None;
        }
        self.forget_missing_of_other_worker();
        let missing = lock(&self.status).missing.clone();
        let is_missing = |s: &FrameProcess| match s {
            FrameProcess::Upscale { model, .. } => missing.contains(model),
            FrameProcess::Restore { method, .. } => missing.contains(method),
            // Not a pixel step.
            FrameProcess::Depth { .. } => false,
        };
        if let Some(step) = chain.iter().find(|s| is_missing(s)) {
            let model = match step {
                FrameProcess::Upscale { model, .. } => model.as_str(),
                FrameProcess::Restore { method, .. } => method.as_str(),
                FrameProcess::Depth { .. } => "",
            };
            stop_export(step_name(step), &format!("{model} is not installed (Help ▸ AI Add-ons)"));
            lock(&self.status).fallbacks += 1;
            return None;
        }
        let t0 = Instant::now();
        let mut t = Timing::default();
        let mut cur: Option<Image> = None;
        let mut ran = false;
        let mut i = 0;
        while let Some(step) = chain.get(i) {
            i += 1;
            match step {
                // The weight-free methods, here.
                FrameProcess::Restore { method, params } if is_filter(method) => {
                    let src = cur.as_ref().unwrap_or(img);
                    if let Some(out) = effectcraft_effects::ai_filters::run_filter(method, params, src) {
                        cur = Some(out);
                        ran = true;
                    }
                }
                // A run of restoration models: one request.
                FrameProcess::Restore { method, params } if is_model(method) => {
                    let (mut methods, mut strength) = (vec![method.clone()], vec![strength_of(method, params)]);
                    while let Some(FrameProcess::Restore { method, params }) =
                        chain.get(i).filter(|s| matches!(s, FrameProcess::Restore { method, .. } if is_model(method)))
                    {
                        methods.push(method.clone());
                        strength.push(strength_of(method, params));
                        i += 1;
                    }
                    let host = self.host();
                    if let Err(e) = self.ensure_started(&host) {
                        stop_export("restoration", &e);
                        return self.fallback(Some(e), true);
                    }
                    let src = cur.as_ref().unwrap_or(img);
                    match self.restore(&host, src, &methods, &strength, &mut t) {
                        Ok(out) => {
                            cur = Some(out);
                            ran = true;
                        }
                        Err(o) => return self.failed("restoration", o),
                    }
                }
                FrameProcess::Restore { method, .. } => {
                    if lock(&self.skipped).insert(method.clone()) {
                        log::info!("AI processing: Restore ({method}) is not a method of this version; the step is skipped");
                    }
                }
                // Depth doesn't change the frame (`FxHost::aux` asks for it).
                FrameProcess::Depth { .. } => {}
                // Classic (no AI): here, on the render thread (no worker, no model).
                FrameProcess::Upscale { model, factor } if effectcraft_effects::ai_upscale::is_classic_id(model) => {
                    let src = cur.as_ref().unwrap_or(img);
                    match classic_upscale(src, *factor) {
                        Ok(out) => {
                            cur = Some(out);
                            ran = true;
                        }
                        Err(why) => return self.failed("upscale", Outcome::Rejected(why)),
                    }
                }
                FrameProcess::Upscale { model, factor } => {
                    if !(*factor == 2 || *factor == 4) {
                        return self.failed("upscale", Outcome::Rejected(format!("upscale factor {factor} (2 or 4)")));
                    }
                    let host = self.host();
                    if let Err(e) = self.ensure_started(&host) {
                        stop_export("upscale", &e);
                        return self.fallback(Some(e), true);
                    }
                    let src = cur.as_ref().unwrap_or(img);
                    match self.upscale(&host, src, model, *factor, seq.filter(|_| cur.is_none()), &mut t) {
                        Ok(out) => {
                            cur = Some(out);
                            ran = true;
                        }
                        Err(o) => return self.failed("upscale", o),
                    }
                }
            }
        }
        t.total = ms(t0);
        let mut st = lock(&self.status);
        st.last = t;
        if ran {
            st.frames += 1;
        }
        // Only skipped steps: the frame as it is (the chain is still "done": nothing to retry).
        Some(cur.unwrap_or_else(|| img.clone()))
    }
}

/// The AI Restore effect: one `Restore` step through the same chain.
impl effectcraft_effects::ai_filters::Restorer for Processor {
    fn fingerprint(&self) -> u64 {
        FrameProcessor::fingerprint(self)
    }

    // P8b
    fn on_draft(&self) -> bool {
        self.scrub
    }

    fn identity(&self) -> u64 {
        FrameProcessor::identity(self)
    }

    fn restore(&self, method: &str, params: &std::collections::BTreeMap<String, f64>, img: &Image) -> Option<Image> {
        self.process(0, &[FrameProcess::Restore { method: method.into(), params: params.clone() }], img)
    }

    /// The AI Upscale effect: one `Upscale` step through the same chain (its
    /// state, slots, fallbacks and export stop). Only an answer `factor ×` the input counts: the
    /// chain gives the frame as it is when the step was skipped.
    fn upscale(&self, model: &str, factor: u8, img: &Image) -> Option<Image> {
        let (w, h) = (img.width.checked_mul(u32::from(factor))?, img.height.checked_mul(u32::from(factor))?);
        self.process(0, &[FrameProcess::Upscale { model: model.into(), factor }], img).filter(|out| out.width == w && out.height == h)
    }

    /// A temporal upscaler's frame (the last of `frames`) with its chunk: the same
    /// `Upscale` step, carrying the sequence ([`Processor::upscale_seq_in`]).
    fn upscale_seq(&self, model: &str, factor: u8, key: &str, frames: &[&Image], tags: &[u64]) -> Option<Image> {
        let img = *frames.last()?;
        if frames.len() != tags.len() {
            return effectcraft_effects::ai_filters::Restorer::upscale(self, model, factor, img);
        }
        let (w, h) = (img.width.checked_mul(u32::from(factor))?, img.height.checked_mul(u32::from(factor))?);
        let seq = Seq { key, frames, tags };
        self.run_chain(&[FrameProcess::Upscale { model: model.into(), factor }], img, Some(&seq)).filter(|out| out.width == w && out.height == h)
    }

    /// AI Upscale's disk entries name the worker that made them (a CPU and a
    /// CUDA worker's results differ): `None` until its `hello` is known.
    fn store_identity(&self) -> Option<u64> {
        Processor::store_identity(self)
    }
}

/// The identity of a worker's results in the disk caches: the chain version, the
/// device, the build and the component versions of its `hello`, hashed with FNV-1a 64 (the same
/// in every process and build, unlike `DefaultHasher`).
pub(crate) fn store_identity_of(hello: &effectcraft_ml_protocol::HelloReply) -> u64 {
    fn put(h: &mut u64, bytes: &[u8]) {
        for &b in (bytes.len() as u64).to_le_bytes().iter().chain(bytes) {
            *h ^= u64::from(b);
            *h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    put(&mut h, b"ec.ai.store");
    put(&mut h, &CHAIN_VERSION.to_le_bytes());
    put(&mut h, hello.device.as_bytes());
    put(&mut h, &[u8::from(hello.cuda_build), u8::from(hello.ort.cuda)]);
    let v = &hello.versions;
    for s in [v.worker.as_str(), v.candle.as_str(), v.ort.as_str(), v.onnxruntime.as_deref().unwrap_or(""), hello.ort.version.as_deref().unwrap_or("")] {
        put(&mut h, s.as_bytes());
    }
    h
}

// ---------------------------------------------------------------- mattes, detection

/// Frames per `segment` / `detect` request.
pub const MATTE_CHUNK: usize = 4;
pub const DETECT_CHUNK: usize = 16;

impl Processor {
    /// The worker host when a request for `model` can go to it now (counts a fallback when not).
    /// `step`: what an export that can't run it stops with (`None`: not a frame
    /// of a render).
    fn ready_for(&self, model: &str, frames: &[&Image], step: Option<&str>) -> Option<Arc<MlHost>> {
        let stop = |why: &str| {
            if let Some(step) = step {
                stop_export(step, why);
            }
        };
        if frames.is_empty() || frames.iter().any(|f| f.is_empty()) || matches!(self.state(), State::Error(_) | State::Off) {
            if let State::Error(e) = self.state()
                && !frames.is_empty()
            {
                stop(&e);
            }
            lock(&self.status).fallbacks += 1;
            return None;
        }
        self.forget_missing_of_other_worker();
        if lock(&self.status).missing.iter().any(|m| m == model) {
            stop(&format!("{model} is not installed (Help ▸ AI Add-ons)"));
            lock(&self.status).fallbacks += 1;
            return None;
        }
        let host = self.host();
        if let Err(e) = self.ensure_started(&host) {
            stop(&e);
            self.fallback(Some(e), true);
            return None;
        }
        Some(host)
    }

    /// `frames` (all one size) packed as float16 RGB into this slot's input file; the input and
    /// output files and the frame size.
    fn write_packed(&self, host: &MlHost, tag: &str, frames: &[&Image], slot: usize, t: &mut Timing) -> Result<(PathBuf, PathBuf, u32, u32), Outcome> {
        let first = frames.first().ok_or_else(|| Outcome::Rejected("no frames".into()))?;
        let (w, h) = (first.width, first.height);
        if frames.iter().any(|f| f.width != w || f.height != h) {
            return Err(Outcome::Rejected("the frames differ in size".into()));
        }
        let dir = host.scratch_dir().map_err(|e| self.file_error(format!("the frame exchange folder: {e}")))?;
        let name = format!("{}-{}-{slot}", std::process::id(), self.install);
        let (fin, fout) = (dir.join(format!("{tag}-in-{name}.bin")), dir.join(format!("{tag}-out-{name}.bin")));
        let te = Instant::now();
        let mut bytes = Vec::with_capacity(frames.len() * w as usize * h as usize * 6);
        for f in frames {
            bytes.extend(pixels::encode(f, 3));
        }
        t.encode = ms(te);
        let tw = Instant::now();
        exchange::write(&fin, &bytes).map_err(|e| self.file_error(format!("{}: {e}", fin.display())))?;
        t.write = ms(tw);
        Ok((fin, fout, w, h))
    }

    /// A request's answer and the call's milliseconds, or how it failed (`model`: what a missing
    /// model is listed as).
    fn ask<R: serde::de::DeserializeOwned>(&self, host: &MlHost, command: &Command, key: (String, u32, u32, u8), model: &str) -> Result<(R, f64), Outcome> {
        let timeout = self.timeout(self.is_warm(host, &key));
        let tc = Instant::now();
        let reply = self.call(host, command, timeout).and_then(|d| {
            d.decode::<R>().map_err(|e| MlError::Failed { kind: ErrorKind::Internal, message: format!("unexpected answer from the ML worker: {e}") })
        });
        let call = ms(tc);
        match reply {
            Ok(r) => {
                self.note_warm(host, key);
                Ok((r, call))
            }
            Err(MlError::Unavailable(m)) => Err(Outcome::Fatal(m)),
            Err(MlError::Failed { kind: ErrorKind::MissingModel, message }) => Err(Outcome::Missing(model.into(), message)),
            Err(e @ MlError::Failed { .. }) => Err(Outcome::Rejected(e.to_string())),
            Err(MlError::Cancelled) if effectcraft_render::ai::cancelled() => Err(Outcome::Cancelled),
            Err(e) => Err(Outcome::Fail(e.to_string())),
        }
    }

    /// One `segment` request: the mattes of `frames`.
    fn matte_call(&self, host: &MlHost, model: &str, frames: &[&Image]) -> Result<Vec<Matte>, Outcome> {
        let t0 = Instant::now();
        let slot = self.take_slot()?;
        let mut t = Timing { wait: ms(t0), ..Timing::default() };
        let r = (|| {
            let (fin, fout, w, h) = self.write_packed(host, "sg", frames, slot, &mut t)?;
            let command = Command::Segment(SegmentParams {
                model: Some(model.into()),
                input: fin.display().to_string(),
                width: w,
                height: h,
                count: frames.len() as u32,
                out: fout.display().to_string(),
                ..SegmentParams::default()
            });
            let (r, call): (SegmentReply, f64) = self.ask(host, &command, (format!("segment:{model}"), w, h, frames.len().min(255) as u8), model)?;
            t.worker_run = r.run_ms;
            t.overhead = (call - r.ms).max(0.0);
            lock(&self.status).last_model = r.model.clone();
            if (r.width, r.height, r.count as usize, r.format) != (w, h, frames.len(), FrameFormat::U16) {
                return Err(Outcome::Rejected(format!(
                    "the worker answered {} {}×{} {:?} mattes for {} {w}×{h} u16",
                    r.count,
                    r.width,
                    r.height,
                    r.format,
                    frames.len()
                )));
            }
            let tr = Instant::now();
            let plane = w as usize * h as usize;
            let mut out = vec![0u8; plane * frames.len() * 2];
            exchange::read_into(&fout, &mut out).map_err(|e| self.file_error(format!("{}: {e}", fout.display())))?;
            t.read = ms(tr);
            Ok(out
                .chunks_exact((plane * 2).max(1))
                .map(|b| Matte { width: w, height: h, data: b.as_chunks::<2>().0.iter().map(|v| f32::from(u16::from_le_bytes(*v)) / 65535.0).collect() })
                .collect())
        })();
        self.give_slot(slot);
        t.total = ms(t0);
        lock(&self.status).last = t;
        r
    }

    /// One `detect` request: the objects of `frames`, boxes normalised to the frame size.
    fn detect_call(&self, host: &MlHost, model: &str, confidence: f32, frames: &[&Image]) -> Result<Vec<Vec<Obj>>, Outcome> {
        let t0 = Instant::now();
        let slot = self.take_slot()?;
        let mut t = Timing { wait: ms(t0), ..Timing::default() };
        let r = (|| {
            let (fin, _, w, h) = self.write_packed(host, "dt", frames, slot, &mut t)?;
            let command = Command::Detect(DetectParams {
                model: Some(model.into()),
                input: fin.display().to_string(),
                width: w,
                height: h,
                count: frames.len() as u32,
                confidence: if confidence.is_finite() { confidence.clamp(0.0, 1.0) } else { effectcraft_ml_protocol::DEFAULT_CONFIDENCE },
                ..DetectParams::default()
            });
            let (r, call): (DetectReply, f64) = self.ask(host, &command, (format!("detect:{model}"), w, h, frames.len().min(255) as u8), model)?;
            t.worker_run = r.run_ms;
            t.overhead = (call - r.ms).max(0.0);
            lock(&self.status).last_model = r.model.clone();
            if r.frames.len() != frames.len() {
                return Err(Outcome::Rejected(format!("the worker answered {} frames of boxes for {}", r.frames.len(), frames.len())));
            }
            Ok(r.frames.iter().map(|v| v.iter().map(|d| normalised(d, w, h)).collect()).collect())
        })();
        self.give_slot(slot);
        t.total = ms(t0);
        lock(&self.status).last = t;
        r
    }
}

/// A detection in frame pixels as an object normalised to the frame (`w × h`).
fn normalised(d: &effectcraft_ml_protocol::Detection, w: u32, h: u32) -> Obj {
    let (fw, fh) = (w.max(1) as f32, h.max(1) as f32);
    let n = |v: f32, k: f32| if v.is_finite() { (v / k).clamp(0.0, 1.0) } else { 0.0 };
    Obj {
        c: d.class,
        s: if d.score.is_finite() { d.score.clamp(0.0, 1.0) } else { 0.0 },
        b: [n(d.bbox[0], fw), n(d.bbox[1], fh), n(d.bbox[2], fw), n(d.bbox[3], fh)],
    }
}

/// The AI Matte effect and Roto Brush's Animation matte, over the worker's `segment`
/// (the same state, slots and fallbacks as the footage chain).
impl effectcraft_effects::ai_matte::Matter for Processor {
    fn fingerprint(&self) -> u64 {
        FrameProcessor::fingerprint(self)
    }

    fn installed(&self, model: &str) -> bool {
        // (The pinned file of the catalog's `matte` add-on; other models: the worker says.)
        model != effectcraft_effects::autocutout::animation::ANIMATION_MODEL
            || crate::runtime::weights_there(self.host().runtime(), "isnet-anime-fp32", "segment/isnetis.onnx")
    }

    // P8b
    fn on_draft(&self) -> bool {
        self.scrub
    }

    fn identity(&self) -> u64 {
        // The mattes' own identity (not the chain's version).
        FrameProcessor::identity(self) ^ 0x0a13_a77e_0000_0001
    }

    fn matte(&self, model: &str, frames: &[&Image]) -> Option<Vec<Matte>> {
        let host = self.ready_for(model, frames, Some("matte"))?;
        let mut out = Vec::with_capacity(frames.len());
        for part in frames.chunks(MATTE_CHUNK) {
            match self.matte_call(&host, model, part) {
                Ok(m) => out.extend(m),
                Err(o) => {
                    self.failed("matte", o);
                    return None;
                }
            }
        }
        lock(&self.status).frames += frames.len() as u64;
        Some(out)
    }
}

/// Layer ▸ Detect Objects, over the worker's `detect`.
impl effectcraft_effects::ai_detect::Detector for Processor {
    fn detect(&self, model: &str, confidence: f32, frames: &[&Image]) -> Option<Vec<Vec<Obj>>> {
        let host = self.ready_for(model, frames, None)?;
        let mut out = Vec::with_capacity(frames.len());
        for part in frames.chunks(DETECT_CHUNK) {
            match self.detect_call(&host, model, confidence, part) {
                Ok(m) => out.extend(m),
                Err(o) => {
                    self.fall_back(o);
                    return None;
                }
            }
        }
        lock(&self.status).frames += frames.len() as u64;
        Some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::Runtime;
    use std::path::Path;

    fn frame(w: u32, h: u32, alpha: f32) -> Image {
        let mut img = Image::new(w, h);
        for (i, p) in img.data.iter_mut().enumerate() {
            let v = (i % 17) as f32 / 17.0;
            *p = [v * alpha, 0.5 * alpha, (1.0 - v) * alpha, alpha];
        }
        img
    }

    fn no_worker() -> Arc<MlHost> {
        Arc::new(MlHost::new(Runtime::default(), Err("no ML worker here".into())))
    }

    fn up(model: &str, factor: u8) -> FrameProcess {
        FrameProcess::Upscale { model: model.into(), factor }
    }

    /// A model found missing falls back at once until it is installed: then the
    /// processor forgets it (the step asks the worker again) and its fingerprint moves, so the
    /// pictures drawn without it are drawn again; with nothing missing nothing moves.
    #[test]
    fn an_installed_model_is_no_longer_missing() {
        let p = Processor::new(&AiSettings::default(), Some(no_worker()));
        assert!(!p.forget_missing(), "nothing missing");
        lock(&p.status).missing.push("compact".into());
        let f0 = p.fingerprint();
        assert!(p.process(1, &[up("compact", 2)], &frame(8, 4, 1.0)).is_none());
        assert!(matches!(p.state(), State::Idle), "a missing model falls back without asking the worker: {:?}", p.state());
        assert_eq!(p.fingerprint(), f0);
        assert!(p.forget_missing());
        assert!(lock(&p.status).missing.is_empty());
        assert_ne!(p.fingerprint(), f0, "the pictures drawn without it are keyed anew");
        assert!(p.process(2, &[up("compact", 2)], &frame(8, 4, 1.0)).is_none());
        assert!(matches!(p.state(), State::Error(_)), "the step asks the worker again (none here): {:?}", p.state());
    }

    /// A worker that can't start: the frame falls back, the state turns to Error, the
    /// fingerprint moves once, and later frames fall back at once.
    #[test]
    fn a_missing_worker_falls_back_and_moves_the_fingerprint() {
        let p = Processor::new(&AiSettings::default(), Some(no_worker()));
        let f0 = p.fingerprint();
        assert!(p.process(1, &[up("compact", 2)], &frame(8, 4, 1.0)).is_none());
        assert!(matches!(p.state(), State::Error(ref m) if m.contains("no ML worker here")), "{:?}", p.state());
        let f1 = p.fingerprint();
        assert_ne!(f1, f0);
        let t0 = Instant::now();
        assert!(p.process(2, &[up("compact", 2)], &frame(8, 4, 1.0)).is_none());
        assert!(t0.elapsed() < Duration::from_secs(1));
        assert_eq!(p.fingerprint(), f1, "later fallbacks in the error state don't move it again");
        assert_eq!(lock(&p.status).fallbacks, 2);
    }

    /// The worker runs without ONNX Runtime: the frame falls back with a status
    /// that says so. Then (with this machine's ONNX Runtime, when installed) the upscaler's
    /// weights aren't installed: the frame falls back (never a processed frame), the status names
    /// the model and says it is missing, and its chains fall back at once from then on.
    #[test]
    fn missing_onnx_runtime_or_weights_fall_back_with_a_clear_status() {
        let d = crate::worker::tests::scratch("process-noweights");
        let host = Arc::new(MlHost::new(crate::worker::tests::runtime(&d, 30), Ok(crate::worker::tests::worker_exe())));
        let p = Processor::new(&AiSettings::default(), Some(host));
        assert!(p.process(1, &[up("compact", 2)], &frame(8, 4, 1.0)).is_none());
        assert!(matches!(p.state(), State::Error(ref m) if m.contains("no ONNX Runtime")), "{:?}", p.state());
        let Some(ort) = crate::worker::tests::user_ort_dir() else {
            eprintln!("skipping the missing-weights half: no ONNX Runtime installed here");
            return;
        };
        let rt = Runtime { ort_dir: Some(ort), ..crate::worker::tests::runtime(&d, 30) };
        let p = Processor::new(&AiSettings::default(), Some(Arc::new(MlHost::new(rt, Ok(crate::worker::tests::worker_exe())))));
        let f0 = p.fingerprint();
        assert!(p.process(1, &[up("compact", 2)], &frame(8, 4, 1.0)).is_none());
        let st = lock(&p.status).clone();
        assert!(st.missing.iter().any(|m| m.contains("compact")), "{st:?}");
        assert!(st.last_error.contains("not downloaded") || st.last_error.contains("not installed"), "{st:?}");
        assert_ne!(p.fingerprint(), f0, "a fallback cached under the old fingerprint can't pass as processed");
        let t0 = Instant::now();
        assert!(p.process(2, &[up("compact", 2)], &frame(8, 4, 1.0)).is_none());
        assert!(t0.elapsed() < Duration::from_secs(1), "later frames fall back at once");
        let _ = std::fs::remove_dir_all(&d);
    }

    /// Unknown restoration methods are skipped: a chain of only those gives the frame as it is,
    /// without starting the worker.
    #[test]
    fn unknown_restore_steps_are_skipped() {
        let p = Processor::new(&AiSettings::default(), Some(no_worker()));
        let img = frame(8, 4, 1.0);
        let out = p.process(1, &[FrameProcess::Restore { method: "denoise".into(), params: Default::default() }], &img).expect("the frame");
        assert_eq!(out.data, img.data);
        assert_eq!(p.state(), State::Idle, "the worker wasn't needed");
        // A bad factor falls back; without moving the fingerprint (it would
        // fail again: the viewer, which renders anew on a move, would loop).
        let f0 = p.fingerprint();
        assert!(p.process(1, &[up("compact", 3)], &img).is_none());
        assert_eq!(p.fingerprint(), f0);
    }

    /// A Classic (no AI) upscale step runs here, never in the worker: the frame is
    /// `factor ×` the input and is `upscale_classic`'s, with the worker unable to start (Error) and
    /// with AI frames off; a model step in those states still falls back, and so does a bad factor or a
    /// frame past the size limit. The AI Upscale effect's restorer call takes the same path.
    #[test]
    fn classic_steps_run_without_the_worker() {
        use effectcraft_effects::upscale_classic::{self, Opts};
        let img = frame(8, 4, 1.0);
        let want = upscale_classic::upscale(&img, 16, 8, 2.0, &Opts::default());
        let p = Processor::new(&AiSettings::default(), Some(no_worker()));
        let out = p.process(1, &[up("classic", 2)], &img).expect("Classic ran");
        assert_eq!((out.width, out.height, &out.data), (16, 8, &want.data));
        assert_eq!(p.state(), State::Idle, "the worker wasn't needed");
        assert!(p.process(2, &[up("compact", 2)], &img).is_none(), "no worker: a model falls back");
        assert!(matches!(p.state(), State::Error(_)), "{:?}", p.state());
        let out = p.process(3, &[up("classic", 4)], &img).map(|o| (o.width, o.height));
        assert_eq!(out, Some((32, 16)), "Classic runs in the Error state");
        assert!(p.process(4, &[up("classic", 2), up("compact", 2)], &img).is_none(), "a chain with a model needs the worker");
        lock(&p.status).state = State::Off;
        assert!(p.process(5, &[up("classic", 2)], &img).is_some(), "Classic runs with AI frames off");
        assert!(p.process(6, &[up("classic", 3)], &img).is_none(), "a bad factor falls back");
        let wide = frame(5000, 1, 1.0);
        assert!(p.process(7, &[up("classic", 4)], &wide).is_none(), "past MAX_SIDE");
        let q = Processor::new(&AiSettings::default(), Some(no_worker()));
        let out = effectcraft_effects::ai_filters::Restorer::upscale(&q, "classic", 2, &img).map(|o| (o.width, o.height));
        assert_eq!(out, Some((16, 8)));
    }

    /// Each install is another fingerprint (Restart reuses nothing cached with a fallback); the
    /// draft setting follows "AI while scrubbing".
    #[test]
    fn installs_differ_and_drafts_follow_the_scrub_setting() {
        let a = Processor::new(&AiSettings::default(), Some(no_worker()));
        let b = Processor::new(&AiSettings { scrub: false, ..AiSettings::default() }, Some(no_worker()));
        assert_ne!(a.fingerprint(), b.fingerprint());
        assert!(FrameProcessor::on_draft(&a) && !FrameProcessor::on_draft(&b));
        // The AI effects' models follow it too.
        {
            use effectcraft_effects::{ai_filters::Restorer, ai_matte::Matter};
            assert!(Restorer::on_draft(&a) && !Restorer::on_draft(&b));
            assert!(Matter::on_draft(&a) && !Matter::on_draft(&b));
        }
    }

    /// AI Upscale's call without a worker: no image (the effect passes the layer
    /// through), a fallback counted; its cache identity is the processor's.
    #[test]
    fn the_ai_upscale_call_falls_back_without_a_worker() {
        use effectcraft_effects::ai_filters::Restorer;
        let p = Processor::new(&AiSettings::default(), Some(no_worker()));
        assert_eq!(Restorer::identity(&p), FrameProcessor::identity(&p));
        assert!(Restorer::upscale(&p, "compact", 2, &frame(8, 4, 1.0)).is_none());
        assert_eq!(lock(&p.status).fallbacks, 1);
        assert!(matches!(p.state(), State::Error(_)), "{:?}", p.state());
    }

    /// The AI Upscale effect lists the worker's upscalers, in its order (its popup
    /// stores the index, so only appending is allowed).
    #[test]
    fn model_lists_match() {
        let effect: Vec<&str> = effectcraft_effects::ai_upscale::MODELS.iter().map(|m| m.0).collect();
        assert_eq!(effect, effectcraft_ml_protocol::OFFERED_UPSCALE_MODELS); // The retired ones are hidden
        let restore: Vec<&str> = effectcraft_effects::ai_filters::MODELS.iter().map(|m| m.0).collect();
        assert_eq!(restore, effectcraft_ml_protocol::OFFERED_RESTORE_MODELS);
        assert_eq!(effectcraft_effects::ai_upscale::FALLBACK_MODEL, effectcraft_ml_protocol::DEFAULT_UPSCALE_MODEL);
    }

    /// AI Upscale's disk identity: none before the worker's `hello`; then a value
    /// of the hello's device, build and versions (CUDA and CPU differ), the same for the same hello.
    #[test]
    fn store_identity_follows_the_workers_hello() {
        use effectcraft_effects::ai_filters::Restorer;
        use effectcraft_ml_protocol::HelloReply;
        let p = Processor::new(&AiSettings::default(), Some(no_worker()));
        assert_eq!(Restorer::store_identity(&p), None, "no hello yet");
        let mut cuda = HelloReply {
            protocol: effectcraft_ml_protocol::PROTOCOL,
            device: "cuda:NVIDIA GeForce RTX 5090".into(),
            cuda_build: true,
            ..HelloReply::default()
        };
        cuda.ort.cuda = true;
        cuda.versions.worker = "0.10.0".into();
        let cpu = HelloReply { device: "cpu".into(), cuda_build: false, ort: Default::default(), ..cuda.clone() };
        assert_ne!(store_identity_of(&cuda), store_identity_of(&cpu));
        assert_eq!(store_identity_of(&cuda), store_identity_of(&cuda.clone()));
        // Another worker version is another identity; the pid isn't part of it.
        let newer = HelloReply { versions: effectcraft_ml_protocol::Versions { worker: "0.11.0".into(), ..cuda.versions.clone() }, ..cuda.clone() };
        assert_ne!(store_identity_of(&cuda), store_identity_of(&newer));
        assert_eq!(store_identity_of(&cuda), store_identity_of(&HelloReply { pid: 4242, ..cuda.clone() }));
        p.note_hello(&cuda);
        assert_eq!(Restorer::store_identity(&p), Some(store_identity_of(&cuda)));
        // The value is pinned (stable across processes and builds: disk entries outlive both).
        assert_eq!(store_identity_of(&HelloReply::default()), PINNED_DEFAULT_HELLO);
    }

    // Computed independently (FNV-1a 64 of the same length-prefixed fields).
    const PINNED_DEFAULT_HELLO: u64 = 0x2903_e66b_f506_2a99;

    /// A processor over the fake frame worker (its `upscale` never answers, but a cancel), with
    /// the timeouts at `timeout`.
    fn hung_worker(name: &'static str, timeout: Duration) -> (Processor, PathBuf) {
        let d = crate::worker::tests::scratch(name);
        let host = crate::worker::tests::fake_host_env("mlframes", name, &d, vec![]);
        let mut p = Processor::new(&AiSettings::default(), Some(Arc::new(host)));
        p.timeouts = (timeout, timeout);
        (p, d)
    }

    /// A model marked missing when the processor couldn't tell which worker
    /// answered (its look never waits): the worker running at the next step is taken as that one,
    /// so the step neither moves the epoch (every AI picture keyed anew) nor asks again; a worker
    /// that starts later is still asked.
    #[test]
    fn a_missing_model_of_an_unknown_worker_is_not_asked_again_of_the_running_one() {
        let p = Processor::new(&AiSettings::default(), None);
        lock(&p.status).missing.push("compact".into());
        let e0 = p.epoch.load(Ordering::SeqCst);
        assert!(!p.forget_if_other_worker(Some(41)), "the running worker is taken as the one that answered");
        assert_eq!(*lock(&p.missing_pid), Some(41));
        assert!(!p.forget_if_other_worker(Some(41)), "and not asked again");
        assert_eq!((p.epoch.load(Ordering::SeqCst), lock(&p.status).missing.len()), (e0, 1), "nothing moved");
        assert!(p.forget_if_other_worker(Some(42)), "a worker started since is asked");
        assert!(lock(&p.status).missing.is_empty());
        assert_ne!(p.epoch.load(Ordering::SeqCst), e0);
    }

    /// A model found missing whose file is copied in by hand (AI Engine ▸ Models
    /// closed): the processor's own look asks the worker again once the file's size has settled
    /// across two looks, not while it grows; the worker saying missing again with the same file
    /// asks nothing more; another copy is asked again once it settles. A model of no file family
    /// stays missing.
    #[test]
    fn a_missing_model_copied_in_is_asked_again_once_its_file_settles() {
        let d = crate::worker::tests::scratch("missing-look");
        let rt = crate::runtime::Runtime { frame_weights_dir: Some(d.clone()), ..Default::default() };
        let p = Processor::new(&AiSettings::default(), None);
        let missing = |p: &Processor| lock(&p.status).missing.clone();
        lock(&p.status).missing.extend(["compact".to_string(), "sam2-tiny".to_string()]);
        let e0 = p.epoch.load(Ordering::SeqCst);
        assert!(!p.look_at_missing(&rt), "no file yet");
        let file = d.join("compact").join("compact-fp16.onnx");
        std::fs::create_dir_all(file.parent().unwrap()).unwrap();
        std::fs::write(&file, [0u8; 10]).unwrap();
        assert!(!p.look_at_missing(&rt), "first seen: maybe still copying");
        std::fs::write(&file, [0u8; 20]).unwrap();
        assert!(!p.look_at_missing(&rt), "it grew");
        assert_eq!(p.epoch.load(Ordering::SeqCst), e0, "nothing moved yet");
        assert!(p.look_at_missing(&rt), "settled: asked of the worker again");
        assert_eq!(missing(&p), vec!["sam2-tiny".to_string()]);
        assert_ne!(p.epoch.load(Ordering::SeqCst), e0, "the pictures drawn without it are drawn again");
        // The worker says it is missing again (it rejects the file): the same file asks nothing.
        lock(&p.status).missing.push("compact".into());
        assert!(!p.look_at_missing(&rt) && !p.look_at_missing(&rt), "the same file isn't asked again");
        // Another copy: asked again once it settles.
        std::fs::write(&file, [0u8; 30]).unwrap();
        assert!(!p.look_at_missing(&rt), "a new copy, first seen");
        assert!(p.look_at_missing(&rt), "settled: asked again");
        assert_eq!(missing(&p), vec!["sam2-tiny".to_string()], "a model without files to look at stays missing");
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A slow look at the models folder (a network folder) on one thread doesn't
    /// hold up a render step on another: `ready_for` of a missing model answers meanwhile. And
    /// `ready_for` never waits for whoever holds the look.
    #[test]
    fn a_slow_look_at_the_models_folder_does_not_hold_up_a_render_step() {
        use std::sync::mpsc::channel;
        let p = Arc::new(Processor::new(&AiSettings::default(), Some(no_worker())));
        lock(&p.status).missing.push("compact".into());
        lock(&p.look).at = Some(Instant::now());
        let step = |p: &Arc<Processor>| {
            let (p, (tx, rx)) = (p.clone(), channel());
            std::thread::spawn(move || {
                let none = p.ready_for("compact", &[&frame(2, 2, 1.0)], None).is_none();
                let _ = tx.send(none);
            });
            rx.recv_timeout(Duration::from_secs(5))
        };
        let (entered, on_disk) = channel();
        let (release, released) = channel::<()>();
        let looker = {
            let p = p.clone();
            std::thread::spawn(move || {
                p.look_at_missing_with(|_| {
                    let _ = entered.send(());
                    let _ = released.recv();
                    None
                })
            })
        };
        on_disk.recv_timeout(Duration::from_secs(10)).expect("the look is on the disk");
        let during_a_look = step(&p);
        let _ = release.send(());
        assert!(!looker.join().unwrap());
        assert_eq!(during_a_look, Ok(true), "the step answered while the look was on the disk");
        let held = lock(&p.look);
        assert_eq!(step(&p), Ok(true), "the step doesn't wait for the look's lock either");
        drop(held);
        // A look on the disk (its rate window over): the step starts no second one.
        *lock(&p.look) = MissingLook { looking: true, ..MissingLook::default() };
        assert_eq!(step(&p), Ok(true));
        assert!(lock(&p.look).at.is_none(), "no second look beside it");
        // And the look's end lets the next one start.
        lock(&p.look).looking = false;
        assert_eq!(step(&p), Ok(true));
        let look = lock(&p.look);
        assert!(look.at.is_some() && !look.looking, "the next look ran and ended");
    }

    /// A model the worker says is missing although its files are there isn't asked
    /// again for those files (no second epoch bump, no AI pictures drawn again for nothing);
    /// other files are asked as before, and so are files that were gone when it said so.
    #[test]
    fn a_model_rejected_with_its_files_present_gets_no_extra_ask() {
        let d = crate::worker::tests::scratch("missing-rejected");
        let rt = crate::runtime::Runtime { frame_weights_dir: Some(d.clone()), ..Default::default() };
        let p = Processor::new(&AiSettings::default(), Some(Arc::new(MlHost::new(rt.clone(), Err("no ML worker here".into())))));
        let reject = |p: &Processor| assert!(p.fall_back(Outcome::Missing("compact".into(), "not installed".into())).is_none());
        let file = d.join("compact").join("compact-fp16.onnx");
        std::fs::create_dir_all(file.parent().unwrap()).unwrap();
        std::fs::write(&file, [0u8; 10]).unwrap();
        let e0 = p.epoch.load(Ordering::SeqCst);
        reject(&p);
        for _ in 0..3 {
            assert!(!p.look_at_missing(&rt), "the files it was rejected with aren't asked again");
        }
        assert_eq!(p.epoch.load(Ordering::SeqCst), e0 + 1, "one epoch bump: the rejection");
        // Another copy is asked once it settles.
        std::fs::write(&file, [0u8; 20]).unwrap();
        assert!(!p.look_at_missing(&rt), "a new copy, first seen");
        assert!(p.look_at_missing(&rt), "settled: asked again");
        // Gone at the rejection (nothing to seed); the same file coming back is asked, even
        // before any look saw the gap.
        std::fs::remove_file(&file).unwrap();
        reject(&p);
        std::fs::write(&file, [0u8; 20]).unwrap();
        assert!(p.look_at_missing(&rt), "it wasn't there when the worker said missing");
        // There at the rejection, deleted, copied in anew at the same size
        // (a user replacing a bad file): a new copy, asked.
        reject(&p);
        assert!(!p.look_at_missing(&rt), "the files it was rejected with");
        std::fs::remove_file(&file).unwrap();
        assert!(!p.look_at_missing(&rt), "no file");
        std::fs::write(&file, [0u8; 20]).unwrap();
        assert!(!p.look_at_missing(&rt), "first seen");
        assert!(p.look_at_missing(&rt), "settled: asked again");
        let _ = std::fs::remove_dir_all(&d);
    }

    /// Requests in flight rejected together list the model once, so a file
    /// that appears still needs two looks to settle.
    #[test]
    fn a_model_rejected_twice_still_waits_for_its_file_to_settle() {
        let d = crate::worker::tests::scratch("missing-twice");
        let rt = crate::runtime::Runtime { frame_weights_dir: Some(d.clone()), ..Default::default() };
        let p = Processor::new(&AiSettings::default(), Some(Arc::new(MlHost::new(rt.clone(), Err("no ML worker here".into())))));
        for _ in 0..2 {
            let _ = p.fall_back(Outcome::Missing("compact".into(), "not installed".into()));
        }
        assert_eq!(lock(&p.status).missing, ["compact"]);
        let file = d.join("compact").join("compact-fp16.onnx");
        std::fs::create_dir_all(file.parent().unwrap()).unwrap();
        std::fs::write(&file, [0u8; 10]).unwrap();
        assert!(!p.look_at_missing(&rt), "first seen: maybe still copying");
        assert!(p.look_at_missing(&rt), "settled");
        let _ = std::fs::remove_dir_all(&d);
    }

    /// Neither a look that panics nor a poisoned lock stops the looks for
    /// good (a model copied in would never be found).
    #[test]
    fn a_panicking_look_does_not_stop_the_later_looks() {
        let p = Arc::new(Processor::new(&AiSettings::default(), Some(no_worker())));
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| p.take_look_turn(|| panic!("in the look"))));
        assert!(panicked.is_err());
        assert!(!lock(&p.look).looking, "the turn ended with the panic");
        lock(&p.look).at = None;
        let holder = p.clone();
        let _ = std::thread::spawn(move || {
            let _held = holder.look.lock();
            panic!("holding the look's lock");
        })
        .join();
        assert!(p.look.is_poisoned());
        let ran = std::cell::Cell::new(false);
        p.take_look_turn(|| ran.set(true));
        assert!(ran.get(), "a poisoned lock doesn't refuse the turn");
    }

    /// An export's upscale that times out stops the export (a failure the
    /// export's watch sees, naming the step) instead of writing the frame un-upscaled.
    #[test]
    fn an_export_upscale_that_times_out_stops_the_export() {
        let (p, d) = hung_worker("upscale-timeout-export", Duration::from_secs(1));
        let n0 = effectcraft_render::ai::failures();
        assert!(p.process(1, &[up("compact", 2)], &frame(8, 4, 1.0)).is_none());
        // (Another test's failure may land meanwhile: then it can be the last one.)
        let (why, step) = (effectcraft_render::ai::last_failure(), effectcraft_render::ai::last_failure_is_step());
        let n1 = effectcraft_render::ai::failures();
        assert!(n1 > n0, "the export sees a failure");
        assert!(n1 > n0 + 1 || (step && why.starts_with("AI upscale failed:") && why.contains("did not answer")), "{why}");
        assert_eq!(lock(&p.status).fallbacks, 1);
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A viewer frame cancelled while its upscale is in the worker cancels it
    /// there: no frame, no failure, and no wait for the timeout.
    #[test]
    fn a_cancelled_viewer_upscale_is_cancelled_in_the_worker() {
        use effectcraft_render::ai::{Ticket, rank_ahead, with_ticket};
        let (p, d) = hung_worker("upscale-cancel-viewer", Duration::from_secs(20));
        // Start the worker first (its hello), so the cancel lands on the upscale.
        assert!(p.ensure_started(&p.host()).is_ok(), "{:?}", lock(&p.status));
        let t = Ticket::new(rank_ahead(1));
        let cancel = {
            let t = t.clone();
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(500));
                t.cancel();
            })
        };
        let t0 = Instant::now();
        assert!(with_ticket(t, || p.process(1, &[up("compact", 2)], &frame(8, 4, 1.0))).is_none());
        cancel.join().unwrap();
        assert!(t0.elapsed() < Duration::from_secs(10), "{:?}", t0.elapsed());
        let st = lock(&p.status).clone();
        assert_eq!(st.fallbacks, 0, "{st:?}");
        assert!(matches!(st.state, State::Ready), "{st:?}");
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A processor over the fake frame worker whose model lane is busy for `queue_ms` before each
    /// `upscale` (queued heartbeats meanwhile), with 1 s timeouts and the slot wait and the
    /// export cap at `waits`.
    fn busy_worker(name: &'static str, queue_ms: u64, waits: (Duration, Duration)) -> (Arc<Processor>, PathBuf) {
        let d = crate::worker::tests::scratch(name);
        let host = crate::worker::tests::fake_host_env("mlframes", name, &d, vec![("EC_PROC_FAKE_QUEUE_MS", queue_ms.to_string())]);
        let mut p = Processor::new(&AiSettings::default(), Some(Arc::new(host)));
        (p.timeouts, p.waits) = ((Duration::from_secs(1), Duration::from_secs(1)), waits);
        (Arc::new(p), d)
    }

    /// An upscaled frame on each of `n` render threads at once (an export: no ticket).
    fn upscale_on_threads(p: &Arc<Processor>, n: usize) -> Vec<Option<Image>> {
        let threads: Vec<_> = (0..n)
            .map(|_| {
                let p = p.clone();
                std::thread::spawn(move || p.process(1, &[up("compact", 2)], &frame(8, 4, 1.0)))
            })
            .collect();
        threads.into_iter().map(|t| t.join().unwrap()).collect()
    }

    /// A temporal upscaler's frames: the first of a chunk goes alone (`after` 0);
    /// a frame whose earlier frame this processor saw the worker run steps on (no history);
    /// otherwise (a seek) the earlier frames go along as history files; a worker that refuses a
    /// step without history (`EC_PROC_FAKE_FORGETS`: it kept no state) gets it resent with them.
    #[test]
    fn a_temporal_upscale_sends_history_only_when_the_worker_lacks_the_state() {
        use effectcraft_effects::ai_filters::Restorer;
        let run = |name: &'static str, forgets: bool| {
            let d = crate::worker::tests::scratch(name);
            let rec = d.join("lines.jsonl");
            let mut env = vec![("EC_PROC_FAKE_RECORD", rec.display().to_string()), ("EC_PROC_FAKE_QUEUE_MS", "0".to_string())];
            if forgets {
                env.push(("EC_PROC_FAKE_FORGETS", "1".to_string()));
            }
            let p = Processor::new(&AiSettings::default(), Some(Arc::new(crate::worker::tests::fake_host_env("mlframes", name, &d, env))));
            let f: Vec<Image> = (0..4).map(|_| frame(8, 4, 1.0)).collect();
            let r: Vec<&Image> = f.iter().collect();
            let tags = [11u64, 12, 13, 14];
            // Frame 0 starts the chunk; frame 1 steps on; a seek to frame 3 (after 2, never run).
            for (n, last) in [(1, 0), (2, 1), (4, 3)] {
                let out =
                    Restorer::upscale_seq(&p, "realviformer", 4, "k", &r[..n], &tags[..n]).unwrap_or_else(|| panic!("frame {last}: {:?}", lock(&p.status)));
                assert_eq!((out.width, out.height), (32, 16));
            }
            let sent: Vec<serde_json::Value> = crate::worker::tests::recorded(&rec, "upscale").iter().map(|v| v["sequence"].clone()).collect();
            (sent, p, d)
        };
        let (sent, p, d) = run("upscale-seq", false);
        assert_eq!(sent.len(), 3, "{sent:?}");
        assert_eq!((sent[0]["after"].as_u64(), sent[0]["tag"].as_u64()), (Some(0), Some(11)), "a chunk start");
        assert_eq!((sent[1]["after"].as_u64(), sent[1]["history"].is_null()), (Some(11), true), "steps on: no history");
        assert_eq!((sent[2]["after"].as_u64(), sent[2]["tag"].as_u64()), (Some(13), Some(14)));
        let hist = sent[2]["history"].as_array().unwrap_or_else(|| panic!("a seek sends its history: {}", sent[2]));
        assert_eq!(hist.len(), 3);
        assert!(hist.iter().all(|h| std::path::Path::new(h.as_str().unwrap_or_default()).is_file()), "{hist:?}");
        assert_eq!(lock(&p.seq_tags).get("k"), Some(&14));
        // The history files go with the processor, like the slots' files.
        let names: Vec<String> =
            hist.iter().map(|h| std::path::Path::new(h.as_str().unwrap_or_default()).file_name().unwrap().to_string_lossy().into_owned()).collect();
        assert!(names.iter().all(|n| exchange_file_of(n, std::process::id(), p.install)), "{names:?}");
        drop(p);
        let _ = std::fs::remove_dir_all(&d);
        // A worker that forgot: frame 1's step is refused and resent with frame 0.
        let (sent, p, d) = run("upscale-seq-forgets", true);
        assert_eq!(sent.len(), 4, "{sent:?}");
        assert!(sent[1]["history"].is_null() && sent[2]["history"].as_array().map(Vec::len) == Some(1), "{sent:?}");
        assert_eq!(lock(&p.status).fallbacks, 0);
        let _ = std::fs::remove_dir_all(&d);
    }

    /// An export's third frame waits for a slot while the two frames in
    /// the slots wait in the worker behind a long job (heartbeats): past the scaled slot wait,
    /// all three arrive.
    #[test]
    fn an_export_waits_for_a_slot_while_the_worker_is_busy() {
        let (p, d) = busy_worker("upscale-slot-busy", 2000, (Duration::from_millis(800), Duration::from_secs(30)));
        let t0 = Instant::now();
        let out = upscale_on_threads(&p, 3);
        let st = lock(&p.status).clone();
        assert!(out.iter().all(Option::is_some), "{st:?}");
        assert!(t0.elapsed() >= Duration::from_millis(4000), "the third frame waited for a slot: {:?}", t0.elapsed());
        assert_eq!((st.frames, st.fallbacks), (3, 0), "{st:?}");
        let _ = std::fs::remove_dir_all(&d);
    }

    /// An export doesn't wait forever on a worker that keeps sending
    /// heartbeats (a job ahead of its frames that doesn't end): the frames in the slots and the
    /// one waiting for a slot give up at the (scaled) cap, and the export stops.
    #[test]
    fn an_export_gives_up_on_a_worker_busy_past_the_cap() {
        let (p, d) = busy_worker("upscale-busy-cap", 60_000, (Duration::from_millis(800), Duration::from_millis(1500)));
        let n0 = effectcraft_render::ai::failures();
        let t0 = Instant::now();
        let out = upscale_on_threads(&p, 3);
        let st = lock(&p.status).clone();
        assert!(out.iter().all(Option::is_none), "{st:?}");
        assert!(t0.elapsed() < Duration::from_secs(10), "{:?}", t0.elapsed());
        assert_eq!(st.fallbacks, 3, "{st:?}");
        assert!(st.last_error.contains("busy with other work") || st.last_error.contains("no free slot"), "{st:?}");
        assert!(effectcraft_render::ai::failures() >= n0 + 3, "the export sees the failures");
        let _ = std::fs::remove_dir_all(&d);
    }

    /// `n` export frames (one thread each, under the export's `ticket`) upscaled
    /// at once.
    fn upscale_under(p: &Arc<Processor>, ticket: &Arc<effectcraft_render::ai::Ticket>, n: usize) -> Vec<std::thread::JoinHandle<Option<Image>>> {
        (0..n)
            .map(|_| {
                let (p, t) = (p.clone(), ticket.clone());
                std::thread::spawn(move || effectcraft_render::ai::with_ticket(t, || p.process(1, &[up("compact", 2)], &frame(8, 4, 1.0))))
            })
            .collect()
    }

    /// An export's Cancel (its ticket's cancel source) reaches frames parked in
    /// the worker behind a long job and the one waiting for a slot: all end within 2 s, without
    /// a failure, though the worker still sends heartbeats and the export cap is 30 min.
    #[test]
    fn an_exports_cancel_ends_its_ai_waits() {
        use effectcraft_render::ai::{RANK_UNTAGGED, Ticket};
        let (p, d) = busy_worker("upscale-export-cancel", 60_000, (Duration::from_secs(300), EXPORT_WAIT_CAP));
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let ticket = {
            let stop = stop.clone();
            Ticket::linked(RANK_UNTAGGED, move || stop.load(Ordering::SeqCst))
        };
        let frames = upscale_under(&p, &ticket, 3);
        std::thread::sleep(Duration::from_millis(1500));
        let t0 = Instant::now();
        stop.store(true, Ordering::SeqCst);
        let out: Vec<Option<Image>> = frames.into_iter().map(|t| t.join().unwrap()).collect();
        assert!(t0.elapsed() < Duration::from_secs(2), "{:?}", t0.elapsed());
        assert!(out.iter().all(Option::is_none));
        let st = lock(&p.status).clone();
        assert_eq!(st.fallbacks, 0, "a cancel is no failure: {st:?}");
        assert_eq!(ticket.failures(), 0);
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A failed AI step of one export frame (the export stops) cancels the
    /// export's ticket: every other frame parked in an AI wait ends within 2 s.
    #[test]
    fn a_failed_step_releases_every_parked_export_frame() {
        use effectcraft_render::ai::{RANK_UNTAGGED, Ticket, with_ticket};
        let (p, d) = busy_worker("upscale-export-fail", 60_000, (Duration::from_secs(300), EXPORT_WAIT_CAP));
        let ticket = Ticket::new(RANK_UNTAGGED);
        let frames = upscale_under(&p, &ticket, 3);
        std::thread::sleep(Duration::from_millis(1500));
        let t0 = Instant::now();
        // Another frame of the export: its depth map failed.
        with_ticket(ticket.clone(), || stop_export("depth", "the model is missing"));
        assert!(ticket.cancelled());
        let out: Vec<Option<Image>> = frames.into_iter().map(|t| t.join().unwrap()).collect();
        assert!(t0.elapsed() < Duration::from_secs(2), "{:?}", t0.elapsed());
        assert!(out.iter().all(Option::is_none));
        assert_eq!(ticket.failures(), 1, "only the failed step counts");
        let _ = std::fs::remove_dir_all(&d);
    }

    /// An export's ticket waits for a slot as an export (no ticket) does: a
    /// timed-out slot wait fails the frame instead of cancelling it as a look-ahead frame's.
    #[test]
    fn an_exports_ticket_waits_like_an_export() {
        use effectcraft_render::ai::{RANK_UNTAGGED, Ticket, with_ticket};
        let p = Processor::new(&AiSettings::default(), Some(no_worker()));
        let held = [p.take_slot().ok(), p.take_slot().ok()];
        assert!(held.iter().all(Option::is_some));
        let t = Ticket::new(RANK_UNTAGGED);
        let r = with_ticket(t.clone(), || p.take_slot_within(Duration::from_millis(100)));
        assert!(matches!(r, Err(Outcome::Fail(_))), "an export's frame falls back (and stops the export)");
        assert!(!t.cancelled(), "an export's ticket isn't cancelled by its wait");
        for s in held.into_iter().flatten() {
            p.give_slot(s);
        }
    }

    /// A fallback moves the fingerprint, not the identity (processed frames
    /// stay cached); installs (Restart) share the identity.
    #[test]
    fn a_fallback_keeps_the_identity() {
        let p = Processor::new(&AiSettings::default(), Some(no_worker()));
        let q = Processor::new(&AiSettings::default(), Some(no_worker()));
        assert_eq!(p.identity(), q.identity());
        assert_ne!(p.fingerprint(), q.fingerprint());
        let (f0, id) = (p.fingerprint(), p.identity());
        assert!(p.process(1, &[up("compact", 2)], &frame(8, 4, 1.0)).is_none());
        assert_ne!(p.fingerprint(), f0);
        assert_eq!(p.identity(), id);
    }

    fn restore(method: &str, params: &[(&str, f64)]) -> FrameProcess {
        FrameProcess::Restore { method: method.into(), params: params.iter().map(|(k, v)| (k.to_string(), *v)).collect() }
    }

    /// The weight-free methods run in the app (no worker), in chain order,
    /// with their parameters; restoration models need the worker (a missing one fails the chain
    /// and moves the fingerprint); the chain version is part of the identity.
    #[test]
    fn filters_run_here_and_models_need_the_worker() {
        let p = Processor::new(&AiSettings::default(), Some(no_worker()));
        let img = frame(8, 4, 1.0);
        let chain = [restore("cas", &[("sharpness", 100.0)]), restore("linedarken", &[])];
        let out = p.process(1, &chain, &img).expect("the filters ran");
        let want = effectcraft_effects::ai_filters::line_darken(
            &effectcraft_effects::ai_filters::cas(&img, 1.0),
            &effectcraft_effects::ai_filters::LineDarken::default(),
        );
        assert_eq!(out.data, want.data);
        assert_eq!(p.state(), State::Idle, "the worker wasn't needed");
        assert_eq!(lock(&p.status).frames, 1);
        // A model: the worker (absent here) is needed.
        let f0 = p.fingerprint();
        assert!(p.process(2, &[restore("cas", &[]), restore("dehalo", &[])], &img).is_none());
        assert!(matches!(p.state(), State::Error(_)));
        assert_ne!(p.fingerprint(), f0);
        // The AI Restore effect goes through the same processor.
        assert!(effectcraft_effects::ai_filters::Restorer::restore(&p, "dehalo", &Default::default(), &img).is_none());
        assert_eq!(effectcraft_effects::ai_filters::Restorer::identity(&p), FrameProcessor::identity(&p));
        // Strengths: percent → 0..1, none → the model's default (−1).
        assert_eq!(strength_of("dpir", &[("strength".to_string(), 20.0)].into_iter().collect()), 0.2);
        assert_eq!(strength_of("dpir", &Default::default()), -1.0);
        assert!(is_model("scunet") && !is_model("cas") && is_filter("linethin") && !is_filter("dehalo"));
    }

    /// Prints this process's session salt (run by [`sessions_have_their_own_fingerprints`]).
    #[test]
    #[ignore = "helper run as a child process by another test"]
    fn print_session_salt() {
        println!("SESSION_SALT={}", session_salt());
    }

    /// Another process (another session of the app) salts its fingerprints
    /// differently: a composite cached on disk with a fallback in one session (under the
    /// fingerprint before the fallback moved it) is never read as processed in the next, whose
    /// first fingerprint would otherwise be the same.
    #[test]
    fn sessions_have_their_own_fingerprints() {
        let exe = std::env::current_exe().unwrap();
        let out = std::process::Command::new(exe)
            .args(["--exact", "process::tests::print_session_salt", "--ignored", "--nocapture", "--test-threads=1"])
            .output()
            .unwrap();
        let text = String::from_utf8_lossy(&out.stdout);
        let other: u64 = text.lines().find_map(|l| l.split_once("SESSION_SALT=")).and_then(|(_, v)| v.trim().parse().ok()).unwrap_or_else(|| panic!("{text}"));
        assert_ne!(other, session_salt());
    }

    #[test]
    fn slots_are_bounded_and_given_back() {
        let p = Processor::new(&AiSettings::default(), Some(no_worker()));
        let s: Vec<usize> = (0..SLOTS).filter_map(|_| p.take_slot().ok()).collect();
        assert_eq!(s.len(), SLOTS);
        let p = Arc::new(p);
        let q = p.clone();
        let waiter = std::thread::spawn(move || q.take_slot().ok());
        std::thread::sleep(Duration::from_millis(50));
        p.give_slot(s[0]);
        assert_eq!(waiter.join().ok().flatten(), Some(s[0]));
    }

    /// A freed slot goes to the waiting frame nearest the playhead (the viewer's
    /// first), not to whichever thread wakes first; a cancelled waiter leaves the line without
    /// a slot and without moving the fingerprint.
    #[test]
    fn slots_go_by_rank_and_cancelled_waiters_leave() {
        use effectcraft_render::ai::{RANK_VIEWER, Ticket, rank_ahead, with_ticket};
        let p = Arc::new(Processor::new(&AiSettings::default(), Some(no_worker())));
        let held: Vec<usize> = (0..SLOTS).filter_map(|_| p.take_slot().ok()).collect();
        let order = Arc::new(Mutex::new(vec![]));
        let f0 = FrameProcessor::fingerprint(&*p);
        let wait = |name: &'static str, ticket: Arc<Ticket>, n: usize| {
            let (q, order) = (p.clone(), order.clone());
            let t = std::thread::spawn(move || {
                with_ticket(ticket, || match q.take_slot() {
                    Ok(s) => {
                        lock(&order).push(name);
                        std::thread::sleep(Duration::from_millis(20));
                        q.give_slot(s);
                    }
                    Err(o) => {
                        assert!(matches!(o, Outcome::Cancelled));
                        assert!(q.failed("upscale", o).is_none());
                        lock(&order).push("cancelled");
                    }
                })
            });
            // In line before the next one comes (the arrival order below).
            let t0 = Instant::now();
            while p.slots.waiting() < n && t0.elapsed() < Duration::from_secs(20) {
                std::thread::sleep(Duration::from_millis(1));
            }
            t
        };
        // Arrival order: far, the doomed one, near, the viewer's frame.
        let doomed = Ticket::new(rank_ahead(1));
        let threads = [
            wait("far", Ticket::new(rank_ahead(50)), 1),
            wait("doomed", doomed.clone(), 2),
            wait("near", Ticket::new(rank_ahead(3)), 3),
            wait("viewer", Ticket::new(RANK_VIEWER), 4),
        ];
        doomed.cancel();
        let t0 = Instant::now();
        while (p.slots.waiting() > 3 || lock(&order).is_empty()) && t0.elapsed() < Duration::from_secs(20) {
            std::thread::sleep(Duration::from_millis(1));
        }
        // One slot, handed on from waiter to waiter.
        let mut held = held.into_iter();
        if let Some(s) = held.next() {
            p.give_slot(s);
        }
        for t in threads {
            t.join().unwrap();
        }
        for s in held {
            p.give_slot(s);
        }
        assert_eq!(*lock(&order), ["cancelled", "viewer", "near", "far"]);
        assert_eq!(FrameProcessor::fingerprint(&*p), f0, "a cancel isn't a fallback of the host");
        assert_eq!(lock(&p.status).fallbacks, 0);
    }

    /// A frame that waited too long for a slot: a background frame is
    /// cancelled (not cached, asked for again), the viewer's own frame falls back (it shows).
    #[test]
    fn a_timed_out_viewer_frame_falls_back_and_a_background_one_is_cancelled() {
        use effectcraft_render::ai::{RANK_VIEWER, Ticket, rank_ahead, with_ticket};
        let p = Processor::new(&AiSettings::default(), Some(no_worker()));
        let held: Vec<usize> = (0..SLOTS).filter_map(|_| p.take_slot().ok()).collect();
        let short = Duration::from_millis(30);
        let viewer = Ticket::new(RANK_VIEWER);
        let r = with_ticket(viewer.clone(), || p.take_slot_within(short));
        assert!(matches!(r, Err(Outcome::Fail(_))));
        assert!(!viewer.cancelled(), "the viewer's frame isn't cancelled");
        let background = Ticket::new(rank_ahead(4));
        let r = with_ticket(background.clone(), || p.take_slot_within(short));
        assert!(matches!(r, Err(Outcome::Cancelled)));
        assert!(background.cancelled());
        assert!(matches!(p.take_slot_within(short), Err(Outcome::Fail(_))), "a render without a ticket (an export) falls back");
        for s in held {
            p.give_slot(s);
        }
    }

    /// The real ML worker with the Compact upscaler (`cargo test -p effectcraft-aibridge --
    /// --ignored process::tests::live`): `EFFECTCRAFT_ML_WORKER` (a CUDA build) and the AI runtime
    /// from `%APPDATA%\Hollistic\runtime.json`. Checks a 2× and an RGBA frame, then times
    /// 1080p → 4K and prints where the time goes (the transport measurement).
    #[test]
    #[ignore = "live: needs the ML worker, the models and a GPU"]
    fn live_upscale_and_transport_timing() {
        let config = std::env::var_os("APPDATA").map(|a| PathBuf::from(a).join("Hollistic"));
        let exe = match std::env::var_os("EFFECTCRAFT_ML_WORKER") {
            Some(p) => Ok(PathBuf::from(p)),
            None => Ok(crate::worker::tests::worker_exe()),
        };
        let host = Arc::new(MlHost::new(Runtime::locate(config.as_deref()), exe));
        let p = Processor::new(&AiSettings::default(), Some(host));
        let small = frame(64, 36, 1.0);
        let out = p.process(1, &[up("compact", 2)], &small).unwrap_or_else(|| panic!("{:?}", lock(&p.status)));
        assert_eq!((out.width, out.height), (128, 72));
        let mean = |img: &Image, c: usize| img.data.iter().map(|q| q[c]).sum::<f32>() / img.data.len() as f32;
        assert!((mean(&out, 1) - mean(&small, 1)).abs() < 0.05, "the colour stays");
        let rgba = frame(64, 36, 0.5);
        let out = p.process(2, &[up("compact", 2)], &rgba).expect("an RGBA frame");
        assert!((out.data[0][3] - 0.5).abs() < 1e-3 && (mean(&out, 3) - 0.5).abs() < 1e-3, "alpha resized");
        // A model that isn't installed falls back, and only its chains do.
        assert!(p.process(3, &[up("span", 2)], &small).is_none());
        assert!(p.process(4, &[up("compact", 2)], &small).is_some());
        // 1080p → 4K.
        let hd = frame(1920, 1080, 1.0);
        let mut runs = vec![];
        for k in 0..8 {
            let t0 = Instant::now();
            let out = p.process(10 + k, &[up("compact", 2)], &hd).expect("a 4K frame");
            assert_eq!((out.width, out.height), (3840, 2160));
            runs.push((ms(t0), lock(&p.status).last.clone()));
        }
        for (total, t) in runs.iter().skip(2) {
            eprintln!(
                "1080p→4K {total:.1} ms: wait {:.1}, encode {:.1}, write {:.1}, worker read {:.1}, network {:.1}, worker write {:.1}, read {:.1}, decode {:.1}, messages {:.1}; transport {:.1} ({:.0} %)",
                t.wait,
                t.encode,
                t.write,
                t.worker_read,
                t.worker_run,
                t.worker_write,
                t.read,
                t.decode,
                t.overhead,
                t.transport(),
                100.0 * t.transport() / t.total.max(1e-9)
            );
        }
        let warm: Vec<f64> = runs.iter().skip(2).map(|r| r.0).collect();
        eprintln!("warm mean {:.1} ms; {:?}", warm.iter().sum::<f64>() / warm.len() as f64, lock(&p.status));
    }

    /// Restoration through the real ML worker (`cargo test --release -p
    /// effectcraft-aibridge --lib -- --ignored process::tests::live_restore --nocapture`, with
    /// `EFFECTCRAFT_ML_WORKER` a CUDA build): no restoration export is installed here, so the
    /// worker gets the synthetic stand-ins of `crates/ml/testdata/restore` (`dehalo-fp16`,
    /// `dpir-fp32`) through the runtime's `registry`. Checks a run of models in one request, a
    /// mixed chain, a missing model, the AI Restore effect's path, then times 1080p chains.
    #[test]
    #[ignore = "live: needs the ML worker, the models and a GPU"]
    fn live_restore_chain_and_timing() {
        let config = std::env::var_os("APPDATA").map(|a| PathBuf::from(a).join("Hollistic"));
        let exe = match std::env::var_os("EFFECTCRAFT_ML_WORKER") {
            Some(p) => Ok(PathBuf::from(p)),
            None => Ok(crate::worker::tests::worker_exe()),
        };
        let data = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("ml").join("testdata").join("restore");
        let dir = std::env::temp_dir().join(format!("ec-live-restore-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let reg = dir.join("registry.json");
        let entry = |id: &str, sha: &str, size: u64| serde_json::json!({"id": id, "file": format!("{id}.onnx"), "sha256": sha, "size": size, "licence": "MIT OR Apache-2.0", "kind": "onnx", "base": "frameWeights"});
        let entries = serde_json::json!([
            entry("dehalo-fp16", "c2fc85bcf465ba46fca5ada24a3bf7748f4a2f68ad90330ef4b6c85eae79d06a", 1860),
            entry("dpir-fp32", "085038531568622b1f75941600f12316f7176b995343859b52b2023b90212f39", 6312),
        ]);
        std::fs::write(&reg, entries.to_string()).unwrap();
        let mut rt = Runtime::locate(config.as_deref());
        rt.frame_weights_dir = Some(data);
        rt.registry = Some(reg);
        let host = Arc::new(MlHost::new(rt, exe));
        let p = Processor::new(&AiSettings::default(), Some(host));
        // A run of two models: one request, the frame's size kept, alpha kept.
        let small = frame(64, 36, 0.5);
        let out = p.process(1, &[restore("dehalo", &[]), restore("dpir", &[("strength", 10.0)])], &small).unwrap_or_else(|| panic!("{:?}", lock(&p.status)));
        assert_eq!((out.width, out.height), (64, 36));
        assert!((out.data[0][3] - 0.5).abs() < 1e-3);
        assert_eq!(lock(&p.status).last_model, "dehalo-fp16 → dpir-fp32");
        // Mixed: model, filter, model (two requests); then the effect's path.
        let mixed = p.process(2, &[restore("dehalo", &[]), restore("cas", &[]), restore("dpir", &[])], &small).expect("a mixed chain");
        assert_eq!((mixed.width, mixed.height), (64, 36));
        let fx = effectcraft_effects::ai_filters::Restorer::restore(&p, "dehalo", &Default::default(), &small).expect("AI Restore");
        assert_eq!(fx.width, 64);
        // A model that isn't installed: its chains fall back, the others still run.
        assert!(p.process(3, &[restore("scunet", &[])], &small).is_none());
        assert!(lock(&p.status).missing.contains(&"scunet".to_string()), "{:?}", lock(&p.status));
        assert!(p.process(4, &[restore("dehalo", &[])], &small).is_some());
        // 1080p timings.
        let hd = frame(1920, 1080, 1.0);
        let chains: [(&str, Vec<FrameProcess>); 4] = [
            ("filters cas+linedarken+linethin (in the app)", vec![restore("cas", &[]), restore("linedarken", &[]), restore("linethin", &[])]),
            ("one model (dehalo-fp16)", vec![restore("dehalo", &[])]),
            ("two models, one request (dehalo → dpir)", vec![restore("dehalo", &[]), restore("dpir", &[])]),
            ("model, filter, model (two requests)", vec![restore("dehalo", &[]), restore("cas", &[]), restore("dpir", &[])]),
        ];
        for (name, chain) in chains {
            let mut runs = vec![];
            for k in 0..6 {
                let t0 = Instant::now();
                let out = p.process(100 + k, &chain, &hd).expect("a 1080p frame");
                assert_eq!((out.width, out.height), (1920, 1080));
                runs.push((ms(t0), lock(&p.status).last.clone()));
            }
            let warm: Vec<&(f64, Timing)> = runs.iter().skip(2).collect();
            let n = warm.len() as f64;
            let mean = |f: &dyn Fn(&(f64, Timing)) -> f64| warm.iter().map(|r| f(r)).sum::<f64>() / n;
            eprintln!(
                "1080p {name}: {:.1} ms (worker networks {:.1}, transport {:.1}: encode {:.1}, write {:.1}, worker read {:.1}, worker write {:.1}, read {:.1}, decode {:.1}, messages {:.1})",
                mean(&|r| r.0),
                mean(&|r| r.1.worker_run),
                mean(&|r| r.1.transport()),
                mean(&|r| r.1.encode),
                mean(&|r| r.1.write),
                mean(&|r| r.1.worker_read),
                mean(&|r| r.1.worker_write),
                mean(&|r| r.1.read),
                mean(&|r| r.1.decode),
                mean(&|r| r.1.overhead),
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    // ------------------------------------------------------------ depth

    /// Mattes and boxes without a worker: none, the state turns to Error and the
    /// fingerprint moves once; the matte's identity is its own.
    #[test]
    fn mattes_and_boxes_without_a_worker() {
        use effectcraft_effects::ai_detect::Detector;
        use effectcraft_effects::ai_matte::Matter;
        let p = Processor::new(&AiSettings::default(), Some(no_worker()));
        let f0 = FrameProcessor::fingerprint(&p);
        let img = frame(8, 4, 1.0);
        assert!(p.matte("isnet-anime", &[&img]).is_none());
        assert!(matches!(p.state(), State::Error(_)));
        let f1 = FrameProcessor::fingerprint(&p);
        assert_ne!(f1, f0);
        assert!(p.detect("yolov9-s", 0.25, &[&img]).is_none());
        assert_eq!(FrameProcessor::fingerprint(&p), f1, "the error state doesn't move it again");
        assert!(p.matte("isnet-anime", &[]).is_none());
        assert_ne!(Matter::identity(&p), FrameProcessor::identity(&p));
        let d = effectcraft_ml_protocol::Detection { class: 2, score: 0.5, bbox: [-4.0, 2.0, 12.0, f32::NAN] };
        assert_eq!(normalised(&d, 8, 4), Obj { c: 2, s: 0.5, b: [0.0, 0.5, 1.0, 0.0] });
    }

    /// The worker's matte and detection through the processor on the fixtures
    /// (`--ignored`, the AI runtime and the models installed; `EFFECTCRAFT_ML_WORKER` for a CUDA
    /// worker): the character's mask, the street's people; 1080p timings through the app's path.
    #[test]
    #[ignore = "live: needs the ML worker, the models and a GPU"]
    fn live_matte_detect_and_timing() {
        use effectcraft_effects::ai_detect::Detector;
        use effectcraft_effects::ai_matte::Matter;
        let config = std::env::var_os("APPDATA").map(|a| PathBuf::from(a).join("Hollistic"));
        let exe = match std::env::var_os("EFFECTCRAFT_ML_WORKER") {
            Some(p) => Ok(PathBuf::from(p)),
            None => Ok(crate::worker::tests::worker_exe()),
        };
        let host = Arc::new(MlHost::new(Runtime::locate(config.as_deref()), exe));
        let p = Processor::new(&AiSettings::default(), Some(host));
        let fixture = |rel: &str| {
            let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../ml/testdata").join(rel);
            let px = image::open(path).unwrap().to_rgba32f();
            let mut img = Image::new(px.width(), px.height());
            for (d, s) in img.data.iter_mut().zip(px.pixels()) {
                *d = s.0;
            }
            img
        };
        let animation = fixture("segment/animation.png");
        let m = p.matte("isnet-anime", &[&animation]).unwrap_or_else(|| panic!("{:?}", lock(&p.status)));
        let truth = image::open(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../ml/testdata/segment/animation_mask.png")).unwrap().to_luma8();
        let (mut i, mut u) = (0usize, 0usize);
        for (v, t) in m[0].data.iter().zip(truth.as_raw()) {
            let (a, b) = (*v >= 0.5, *t >= 128);
            i += (a && b) as usize;
            u += (a || b) as usize;
        }
        let iou = i as f64 / u.max(1) as f64;
        eprintln!("matte IoU {iou:.4} ({})", lock(&p.status).last_model);
        assert!(iou >= 0.95, "{iou}");
        let street = fixture("detect/street.png");
        let boxes = p.detect("yolov9-s", 0.5, &[&street]).unwrap_or_else(|| panic!("{:?}", lock(&p.status)));
        let people = boxes[0].iter().filter(|o| o.c == 0).count();
        eprintln!("street: {} boxes, {people} people", boxes[0].len());
        assert!(people >= 3);
        let mut hd = Image::new(1920, 1080);
        for (k, px) in hd.data.iter_mut().enumerate() {
            let (x, y) = ((k % 1920) as f32 / 1920.0, (k / 1920) as f32 / 1080.0);
            *px = [x, y, 0.5, 1.0];
        }
        for k in 0..3 {
            let t0 = Instant::now();
            p.matte("isnet-anime", &[&hd]).unwrap();
            let t = lock(&p.status).last.clone();
            eprintln!("1080p matte {k}: {:.1} ms (worker {:.1}, transport {:.1})", t0.elapsed().as_secs_f64() * 1000.0, t.worker_run, t.transport());
        }
        for k in 0..3 {
            let t0 = Instant::now();
            p.detect("yolov9-s", 0.25, &[&hd]).unwrap();
            let t = lock(&p.status).last.clone();
            eprintln!("1080p detect {k}: {:.1} ms (worker {:.1}, transport {:.1})", t0.elapsed().as_secs_f64() * 1000.0, t.worker_run, t.transport());
        }
    }

    /// A processor step goes to the worker in its frame job's class: a
    /// background frame as `prefetch` with its rank, an export's (no ticket) as `export`.
    #[test]
    fn processor_steps_carry_their_frames_class() {
        use effectcraft_render::ai::{Ticket, rank_ahead, with_ticket};
        let name = "upscale-sched";
        let d = crate::worker::tests::scratch(name);
        let (host, rec) = crate::worker::tests::recording_host(name, &d, 0);
        let p = Processor::new(&AiSettings::default(), Some(Arc::new(host)));
        let ahead = with_ticket(Ticket::new(rank_ahead(3)), || p.process(1, &[up("compact", 2)], &frame(8, 4, 1.0)));
        assert!(ahead.is_some(), "{:?}", lock(&p.status));
        assert!(p.process(1, &[up("compact", 2)], &frame(8, 4, 0.5)).is_some(), "{:?}", lock(&p.status));
        let scheds: Vec<serde_json::Value> = crate::worker::tests::recorded(&rec, "upscale").iter().map(|l| l["sched"].clone()).collect();
        assert_eq!(scheds, [serde_json::json!({"class": "prefetch", "rank": 5}), serde_json::json!({"class": "export", "rank": 1})]);
        let _ = std::fs::remove_dir_all(&d);
    }

    /// This process's exchange files of processor `install` in `dir`.
    fn files_of(dir: &Path, install: u64) -> Vec<PathBuf> {
        let mine = format!("-{}-{install}-", std::process::id());
        std::fs::read_dir(dir)
            .map(|r| r.flatten().map(|e| e.path()).filter(|p| p.file_name().is_some_and(|n| n.to_string_lossy().contains(&mine))).collect())
            .unwrap_or_default()
    }

    /// An exchange file that can't be written (a full disk, a scanner holding it; here
    /// a folder in its place) fails that frame only: AI processing stays on, and the next frame,
    /// with the file writable again, is processed.
    #[test]
    fn an_exchange_file_that_cannot_be_written_fails_only_its_frame() {
        let name = "upscale-file-error";
        let d = crate::worker::tests::scratch(name);
        let (host, _rec) = crate::worker::tests::recording_host(name, &d, 0);
        let p = Processor::new(&AiSettings::default(), Some(Arc::new(host)));
        let dir = p.host().scratch_dir().unwrap();
        let blocked: Vec<PathBuf> = (0..SLOTS).map(|s| dir.join(format!("up-in-{}-{}-{s}.bin", std::process::id(), p.install))).collect();
        for b in &blocked {
            std::fs::create_dir_all(b).unwrap();
        }
        assert!(p.process(1, &[up("compact", 2)], &frame(8, 4, 1.0)).is_none());
        let st = lock(&p.status).clone();
        assert!(!matches!(st.state, State::Error(_)), "{st:?}");
        assert!(st.last_error.contains("up-in-"), "{st:?}");
        for b in &blocked {
            std::fs::remove_dir_all(b).unwrap();
        }
        assert!(p.process(2, &[up("compact", 2)], &frame(8, 4, 1.0)).is_some(), "{:?}", lock(&p.status));
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A model that ran on a worker that has stopped since (the slot's idle stop, Free
    /// GPU Memory, a crash) is cold again on the next one: its first request gets the first-call
    /// timeout (the fake's first `upscale` per process is silent for 500 ms; a frame gets 200 ms).
    #[test]
    fn a_model_is_cold_again_on_a_new_worker() {
        let name = "upscale-cold-again";
        let d = crate::worker::tests::scratch(name);
        let env = vec![("EC_PROC_FAKE_QUEUE_MS", "0".to_string()), ("EC_PROC_FAKE_FIRST_MS", "500".to_string())];
        let host = Arc::new(crate::worker::tests::fake_host_env("mlframes", name, &d, env));
        let mut p = Processor::new(&AiSettings::default(), Some(host.clone()));
        p.timeouts = (Duration::from_secs(5), Duration::from_millis(200)); // 5 s, room under a full gate
        assert!(p.process(1, &[up("compact", 2)], &frame(8, 4, 1.0)).is_some(), "{:?}", lock(&p.status));
        host.stop();
        assert!(p.process(2, &[up("compact", 2)], &frame(8, 4, 1.0)).is_some(), "{:?}", lock(&p.status));
        host.stop();
        let _ = std::fs::remove_dir_all(&d);
    }

    /// Whether a run counts as warm: on the worker that ran it, within the idle limit.
    #[test]
    fn warm_runs_belong_to_their_worker_and_lapse() {
        let now = Instant::now();
        let idle = Duration::from_secs(60);
        assert!(warm_on(Some(&(7, now)), Some(7), idle));
        assert!(!warm_on(Some(&(7, now)), Some(8), idle), "another worker");
        assert!(!warm_on(Some(&(7, now)), None, idle), "no worker running");
        assert!(!warm_on(None, Some(7), idle), "never ran");
        let old = now.checked_sub(Duration::from_secs(61)).unwrap_or(now);
        assert_eq!(warm_on(Some(&(7, old)), Some(7), idle), old == now, "past the idle limit");
        assert!(warm_on(Some(&(7, old)), Some(7), Duration::ZERO), "no idle limit");
    }

    /// Only the processor's own slot files are its exchange files (an interpolator
    /// numbers its installs on its own: its `ai-out-<pid>-<n>-<k>` and flow files aren't).
    #[test]
    fn exchange_files_are_named_by_tag_process_install_and_slot() {
        assert!(exchange_file_of("up-in-12-3-0.bin", 12, 3));
        assert!(exchange_file_of("dp-out-12-3-1.bin", 12, 3));
        assert!(!exchange_file_of("up-in-12-33-0.bin", 12, 3), "another install");
        assert!(!exchange_file_of("up-in-13-3-0.bin", 12, 3), "another process");
        assert!(!exchange_file_of("ai-out-12-3-0.bin", 12, 3), "the interpolator's");
        assert!(!exchange_file_of("flow-12-3-7.bin", 12, 3));
        assert!(!exchange_file_of("up-in-12-3-0.txt", 12, 3));
        assert!(!exchange_file_of("matte-in-12-3.bin", 12, 3));
    }

    /// A processor's exchange files go with it (every AI Engine Apply / Restart and
    /// model download installs a new one); another processor's stay.
    #[test]
    fn a_dropped_processor_leaves_no_exchange_files() {
        let name = "processor-files";
        let d = crate::worker::tests::scratch(name);
        let env = vec![("EC_PROC_FAKE_QUEUE_MS", "0".to_string())];
        let host = Arc::new(crate::worker::tests::fake_host_env("mlframes", name, &d, env));
        let p = Processor::new(&AiSettings::default(), Some(host.clone()));
        let other = Processor::new(&AiSettings::default(), Some(host.clone()));
        assert!(p.process(1, &[up("compact", 2)], &frame(8, 4, 1.0)).is_some(), "{:?}", lock(&p.status));
        assert!(p.process(1, &[up("compact", 4)], &frame(8, 4, 1.0)).is_some(), "{:?}", lock(&p.status));
        assert!(other.process(1, &[up("compact", 2)], &frame(8, 4, 1.0)).is_some());
        let dir = host.scratch_dir().unwrap();
        let (install, theirs) = (p.install, other.install);
        assert!(files_of(&dir, install).len() >= 2, "up, in and out: {:?}", files_of(&dir, install));
        drop(p);
        assert!(files_of(&dir, install).is_empty(), "{:?}", files_of(&dir, install));
        assert!(!files_of(&dir, theirs).is_empty(), "another processor's files stay");
        drop(other);
        host.stop();
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A lasting exchange-file error doesn't move the epoch on every frame
    /// (the viewer renders anew on each move, failed again at once and looped): the first error
    /// moves it, later ones within the retry period owe a move, which a fingerprint read after
    /// the period makes, once.
    #[test]
    fn a_lasting_file_error_moves_the_epoch_once_per_retry_period() {
        let name = "upscale-file-retry";
        let d = crate::worker::tests::scratch(name);
        let (host, _rec) = crate::worker::tests::recording_host(name, &d, 0);
        let mut p = Processor::new(&AiSettings::default(), Some(Arc::new(host)));
        p.file_retry = FileRetry::new(Duration::from_millis(300));
        let dir = p.host().scratch_dir().unwrap();
        let blocked: Vec<PathBuf> = (0..SLOTS).map(|s| dir.join(format!("up-in-{}-{}-{s}.bin", std::process::id(), p.install))).collect();
        for b in &blocked {
            std::fs::create_dir_all(b).unwrap();
        }
        let e0 = p.epoch.load(Ordering::SeqCst);
        assert!(p.process(1, &[up("compact", 2)], &frame(8, 4, 1.0)).is_none());
        assert_eq!(p.epoch.load(Ordering::SeqCst), e0 + 1, "the first error moves the epoch");
        let f1 = FrameProcessor::fingerprint(&p);
        for n in 2..5 {
            assert!(p.process(n, &[up("compact", 2)], &frame(8, 4, 1.0)).is_none());
        }
        assert_eq!(FrameProcessor::fingerprint(&p), f1, "errors within the period don't move it");
        std::thread::sleep(Duration::from_millis(400));
        let f2 = FrameProcessor::fingerprint(&p);
        assert_ne!(f2, f1, "the owed move comes after the period");
        assert_eq!(FrameProcessor::fingerprint(&p), f2, "once");
        for b in &blocked {
            std::fs::remove_dir_all(b).unwrap();
        }
        assert!(p.process(9, &[up("compact", 2)], &frame(8, 4, 1.0)).is_some(), "{:?}", lock(&p.status));
        let _ = std::fs::remove_dir_all(&d);
    }
}

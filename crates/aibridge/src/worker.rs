//! [`MlHost`], the process-wide handle to the ML worker (`effectcraft-ml-worker`).
//!
//! One worker per Hollistic process, shared by every AI feature. It starts with the first
//! request ([`MlHost::submit`] / [`MlHost::call`]) and stops after the runtime's `idleSecs`
//! without requests (unless [`MlHost::keep`] is on), which frees all of its video memory; the
//! next request starts it again. Before starting it the host reads the exe's import table and
//! refuses, with a clear status, when a DLL it needs is missing (Windows would answer with a modal
//! error box). a CUDA build delay-loads its CUDA DLLs: without them it still starts,
//! told to run on the CPU and why ([`missing_delay_dlls`], `EFFECTCRAFT_ML_CPU_REASON`), and a
//! worker that dies loading one ([`crate::proc::is_delay_load_failure`]) starts again on the CPU at
//! once instead of crashing on every request ([`CpuFallback`]). The worker's first message is
//! `ready {protocol}` (checked by [`crate::proc`]); the host then sends `hello` and keeps the
//! reply (device, versions) for [`MlHost::status`].
//!
//! Model requests can carry a priority class ([`MlHost::call_sched`],
//! [`MlHost::submit_sched`], [`crate::sched`]); the worker runs its model lane by class. Several
//! features can keep the worker loaded at once: each holds a [`KeepGuard`] ([`MlHost::keep_guard`]);
//! the worker is kept while any is held.
//!
//! A feature in use keeps its models loaded with a [`PinGuard`]
//! ([`MlHost::pin_guard`]): counted per model and reason, sent to the running worker as
//! `pin` / `unpin`, and to every worker started later. A pin doesn't keep the worker running (that
//! is [`KeepGuard`]'s job). [`MlHost::preload`] loads models ahead of time at the `prefetch` class.
//!
//! Threads: [`MlHost::call`] blocks (worker threads, the render thread with a bounded timeout);
//! the UI thread only uses [`MlHost::submit`] → [`MlJob::poll`] / [`MlJob::cancel`] and
//! [`MlHost::status`], none of which wait.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering}; // AtomicUsize
use std::sync::{Arc, Mutex, MutexGuard, RwLock, Weak};
use std::time::{Duration, Instant};

use effectcraft_ml_protocol::Allowance;
use effectcraft_ml_protocol::{
    Command, Done, ErrorKind, Event, HelloParams, HelloReply, JobId, KeepParams, Log, MemoryParams, MemoryReply, PROTOCOL, Progress, QueueParams, QueueReply,
    UnloadParams, UnloadReply,
};
use effectcraft_ml_protocol::{PinParams, PreloadParams, UnpinParams};
use serde::de::DeserializeOwned;
use serde_json::Value;

use crate::cards::Card;
use crate::proc::{JsonLinesProcess, ProcError, Slot};
use crate::route::{Failure, Router, Target, Ticket};
use crate::runtime::{Runtime, RuntimeReport, missing_message};
use crate::sched::Sched;
use crate::worker_pick::{Picker, READY_WAIT};

/// The worker's file name without the extension.
pub const EXE_NAME: &str = "effectcraft-ml-worker";

/// How long a cached DLL probe stays valid for [`MlHost::status`].
const PROBE_TTL: Duration = Duration::from_secs(3);
/// Dependency levels the DLL probe follows (exe → cublas → cublasLt).
const PROBE_DEPTH: usize = 4;

/// Both cards' answers to an unload joined: the models both unloaded, or the first
/// error once both were asked.
fn join_unloads(first: Result<Vec<String>, MlError>, second: Option<Result<Vec<String>, MlError>>) -> Result<Vec<String>, MlError> {
    let mut out = first?;
    out.extend(second.transpose()?.unwrap_or_default());
    Ok(out)
}

/// How long [`MlHost::unload_models`] (and the unload-all and
/// cancel paths) waits for a slot held for a moment.
const UNLOAD_SLOT_WAIT: Duration = Duration::from_secs(1);

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    match m.lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    }
}

fn non_empty(v: Option<OsString>) -> Option<OsString> {
    v.filter(|v| !v.is_empty())
}

/// `effectcraft-ml-worker.exe` (`effectcraft-ml-worker` off Windows).
pub fn exe_file_name() -> String {
    format!("{EXE_NAME}{}", std::env::consts::EXE_SUFFIX)
}

/// The worker exe: `EFFECTCRAFT_ML_WORKER`, else next to this program, else (development and
/// tests) the cargo target folder.
pub fn locate_exe() -> Result<PathBuf, String> {
    locate_exe_with(&|k| std::env::var_os(k), std::env::current_exe().ok().as_deref())
}

/// [`locate_exe`] with the environment and the running exe given (tests).
pub fn locate_exe_with(var: &dyn Fn(&str) -> Option<OsString>, current_exe: Option<&Path>) -> Result<PathBuf, String> {
    let name = exe_file_name();
    if let Some(p) = non_empty(var("EFFECTCRAFT_ML_WORKER")) {
        let p = PathBuf::from(p);
        return if p.is_file() { Ok(p) } else { Err(format!("EFFECTCRAFT_ML_WORKER points at {}, which doesn't exist", p.display())) };
    }
    let mut candidates = vec![];
    if let Some(dir) = current_exe.and_then(Path::parent) {
        candidates.push(dir.join(&name));
        // Test binaries live in <target>/<profile>/deps.
        if dir.file_name().is_some_and(|n| n == "deps")
            && let Some(profile) = dir.parent()
        {
            candidates.push(profile.join(&name));
        }
    }
    if let Some(t) = non_empty(var("CARGO_TARGET_DIR")).map(PathBuf::from) {
        let release_first = current_exe.is_some_and(|e| e.components().any(|c| c.as_os_str() == "release"));
        let profiles = if release_first { ["release", "debug"] } else { ["debug", "release"] };
        candidates.extend(profiles.iter().map(|p| t.join(p).join(&name)));
    }
    // The sm_75 build when the main one is missing (the host then runs only it).
    let sm75 = crate::worker_pick::sm75_file_name();
    let fallback: Vec<PathBuf> = candidates.iter().filter_map(|p| Some(p.parent()?.join(&sm75))).collect();
    candidates.into_iter().chain(fallback).find(|p| p.is_file()).ok_or_else(|| format!("the ML worker ({name}) isn't installed next to Hollistic"))
}

/// The DLLs `exe` imports (and, through DLLs found outside Windows' own folders, their imports)
/// that are on none of the folders the worker will search: its own folder, Windows' system
/// folders, the runtime's CUDA and ONNX Runtime folders, `PATH`. Empty off Windows.
///
/// The folders are searched in the loader's order (the exe's folder before the
/// system folders), and a DLL built for another machine (a 32-bit copy on `PATH`) is passed
/// over as the loader does: it doesn't count as found.
pub fn missing_dlls(exe: &Path, rt: &Runtime) -> Result<Vec<String>, String> {
    if !cfg!(windows) {
        return Ok(vec![]);
    }
    let search = DllSearch::new(exe, rt);
    let mut seen = std::collections::HashSet::new();
    let mut missing = vec![];
    walk_imports(exe, &search, &mut seen, &mut missing, 0)?;
    missing.sort_by_key(|m| m.to_ascii_lowercase());
    Ok(missing)
}

/// The DLLs `exe` delay-loads (the CUDA worker's cuBLAS and cuRAND), and their own
/// imports, that are on none of the folders the worker searches (loader order, other-machine builds
/// passed over, as [`missing_dlls`]). They don't stop the start: the worker runs its models on the
/// CPU. Empty off Windows.
pub fn missing_delay_dlls(exe: &Path, rt: &Runtime) -> Result<Vec<String>, String> {
    if !cfg!(windows) {
        return Ok(vec![]);
    }
    let search = DllSearch::new(exe, rt);
    missing_delay_dlls_in(exe, &search)
}

fn missing_delay_dlls_in(exe: &Path, search: &DllSearch) -> Result<Vec<String>, String> {
    // The load-time imports are [`missing_dlls`]'s: not reported twice.
    let mut seen: std::collections::HashSet<String> = crate::pe::imports(exe)?.into_iter().map(|i| i.name.to_ascii_lowercase()).collect();
    let mut missing = vec![];
    // Only CUDA's: those are what the worker needs before it opens the GPU (an API set or another
    // optional DLL is the loader's business).
    for imp in crate::pe::all_imports(exe)?.into_iter().filter(|i| i.delay && crate::runtime::is_cuda_name(&i.name)) {
        if !seen.insert(imp.name.to_ascii_lowercase()) {
            continue;
        }
        match search.find(&imp.name) {
            Some((_, true)) => {}
            // cuBLAS's own cublasLt: a DLL we can't read is the loader's problem.
            Some((found, false)) => {
                let _ = walk_imports(&found, search, &mut seen, &mut missing, 1);
            }
            None => missing.push(imp.name),
        }
    }
    missing.sort_by_key(|m| m.to_ascii_lowercase());
    Ok(missing)
}

/// What is wrong with a CUDA worker build's import tables (`None`: right): a CUDA or
/// NVIDIA DLL among its load-time imports (it couldn't start without the CUDA folder), or a
/// delay-load table that isn't [`effectcraft_ml_protocol::CUDA_DELAY_LOADED`]. `effectcraft-regress
/// install` checks the release workers with it before installing.
pub fn cuda_worker_import_problem(exe: &Path) -> Option<String> {
    match crate::pe::all_imports(exe) {
        Ok(imports) => import_problem(&imports),
        Err(e) => Some(format!("{}: {e}", exe.display())),
    }
}

fn import_problem(imports: &[crate::pe::Import]) -> Option<String> {
    let load: Vec<&str> = imports.iter().filter(|i| !i.delay && crate::runtime::is_cuda_name(&i.name)).map(|i| i.name.as_str()).collect();
    if !load.is_empty() {
        return Some(format!("imports {} at load time: it can't start without the CUDA folder (build.rs's /DELAYLOAD missing?)", load.join(", ")));
    }
    let mut delay: Vec<String> = imports.iter().filter(|i| i.delay).map(|i| i.name.to_ascii_lowercase()).collect();
    let mut want: Vec<String> = effectcraft_ml_protocol::CUDA_DELAY_LOADED.iter().map(|d| d.to_ascii_lowercase()).collect();
    delay.sort();
    want.sort();
    (delay != want).then(|| format!("delay-loads [{}], not [{}]", delay.join(", "), want.join(", ")))
}

/// Why a worker `exe` started from `rt` will run its models on the CPU because CUDA
/// DLLs it delay-loads are missing (`None`: they're there, or the exe can't be read: the start
/// check says so).
pub fn cpu_start_reason(exe: &Path, rt: &Runtime) -> Option<String> {
    match missing_delay_dlls(exe, rt) {
        Ok(m) if !m.is_empty() => Some(effectcraft_ml_protocol::cuda_dlls_missing_reason(&m)),
        _ => None,
    }
}

/// The reason after a worker died loading a CUDA DLL: the folder the loader takes
/// cuBLAS from (else the runtime's CUDA folder).
fn unloadable_reason(exe: &Path, rt: &Runtime) -> String {
    let dir = effectcraft_ml_protocol::CUDA_DELAY_LOADED
        .iter()
        .find_map(|d| resolve_dll(exe, rt, d).and_then(|p| p.parent().map(Path::to_path_buf)))
        .or_else(|| rt.cuda_bin().map(Path::to_path_buf));
    effectcraft_ml_protocol::cuda_dll_unloadable_reason(&dir.map_or_else(|| "the CUDA folder".to_string(), |d| d.display().to_string()))
}

/// `spec` told to run the models on the CPU, and why (`None`: unchanged).
fn with_cpu_env(spec: crate::proc::Spec, why: Option<&str>) -> crate::proc::Spec {
    match why {
        Some(w) => spec.env("EFFECTCRAFT_ML_CPU", "1").env("EFFECTCRAFT_ML_CPU_REASON", w),
        None => spec,
    }
}

/// The host's side of the CPU fallback: the reason the next start gets, kept once a
/// worker died loading a CUDA DLL (for the host's lifetime: a new runtime makes a new host), and the
/// last answer for the status (re-probed with [`MlHost::problem`]).
#[derive(Default)]
pub(crate) struct CpuFallback {
    /// A worker died with a delay-load exception: every later start is on the CPU.
    forced: Mutex<Option<String>>,
    /// The last worker started, to read its exit code at the next start.
    last: Mutex<Option<crate::proc::ExitWatch>>,
    /// The last reason found and when.
    probe: Mutex<Option<(Instant, Option<String>)>>,
}

impl CpuFallback {
    /// Whether the last worker started died loading a delay-loaded DLL (the reason is then kept).
    fn died_loading(&self, exe: &Path, rt: &Runtime) -> bool {
        let died = lock(&self.last).as_ref().is_some_and(|w| crate::proc::is_delay_load_failure(w.exit_code()));
        if died {
            *lock(&self.last) = None;
            let why = unloadable_reason(exe, rt);
            log::warn!("ML worker: it died loading a CUDA DLL; it runs on the CPU from now on: {why}");
            *lock(&self.forced) = Some(why);
        }
        died
    }

    /// The reason a worker `exe` starts on the CPU now (`None`: the GPU).
    fn reason(&self, exe: &Path, rt: &Runtime) -> Option<String> {
        let _ = self.died_loading(exe, rt);
        let r = lock(&self.forced).clone().or_else(|| cpu_start_reason(exe, rt));
        *lock(&self.probe) = Some((Instant::now(), r.clone()));
        r
    }

    fn started(&self, p: &JsonLinesProcess) {
        *lock(&self.last) = Some(p.exit_watch());
    }

    /// Refresh the status's answer.
    fn refresh(&self, exe: &Result<PathBuf, String>, rt: &Runtime) {
        let r = lock(&self.forced).clone().or_else(|| exe.as_ref().ok().and_then(|e| cpu_start_reason(e, rt)));
        *lock(&self.probe) = Some((Instant::now(), r));
    }

    fn known(&self) -> Option<Option<String>> {
        lock(&self.probe).as_ref().map(|(_, r)| r.clone())
    }
}

/// The ONNX Runtime DLLs whose imports are walked too: the worker loads them at run
/// time (`--ort-dir`), so its own import table never names them, and `onnxruntime.dll` imports the
/// Microsoft Visual C++ runtime (MSVCP140, VCRUNTIME140, VCRUNTIME140_1), which a fresh Windows lacks.
const ORT_WALKED: [&str; 2] = ["onnxruntime.dll", "onnxruntime_providers_cuda.dll"];

/// The DLLs the runtime's ONNX Runtime DLLs ([`ORT_WALKED`], those in its ONNX
/// Runtime folder) import, and theirs, that are on none of the folders the worker `exe` searches.
/// They don't keep the worker from starting (Candle's features need no ONNX Runtime): the report
/// names them ([`RuntimeReport::vcpp_line`]). Empty off Windows.
pub fn missing_ort_dlls(exe: &Path, rt: &Runtime) -> Vec<String> {
    if !cfg!(windows) {
        return vec![];
    }
    missing_ort_dlls_in(&DllSearch::new(exe, rt), rt)
}

fn missing_ort_dlls_in(search: &DllSearch, rt: &Runtime) -> Vec<String> {
    let Some(ort) = rt.ort_dir() else { return vec![] };
    let mut seen: std::collections::HashSet<String> = ORT_WALKED.iter().map(|n| n.to_string()).collect();
    let mut missing = vec![];
    for name in ORT_WALKED {
        let dll = ort.join(name);
        if dll.is_file() {
            // An unreadable ONNX Runtime DLL is the worker's `hello` to report (its `ort.error`).
            let _ = walk_imports(&dll, search, &mut seen, &mut missing, 0);
        }
    }
    missing.sort_by_key(|m| m.to_ascii_lowercase());
    missing
}

/// Whether `a` and `b` hold the same bytes (two links of one file, or a copy).
pub(crate) fn same_file(a: &Path, b: &Path) -> bool {
    use std::io::Read;
    let (Ok(a), Ok(b)) = (std::fs::File::open(a), std::fs::File::open(b)) else { return false };
    let (mut a, mut b) = (std::io::BufReader::with_capacity(1 << 20, a), std::io::BufReader::with_capacity(1 << 20, b));
    let (mut x, mut y) = (vec![0u8; 1 << 16], vec![0u8; 1 << 16]);
    loop {
        let Ok(n) = a.read(&mut x) else { return false };
        if n == 0 {
            return matches!(b.read(&mut y), Ok(0));
        }
        let (Some(p), Some(q)) = (x.get(..n), y.get_mut(..n)) else { return false };
        if b.read_exact(q).is_err() || p != &*q {
            return false;
        }
    }
}

/// Where the worker `exe` started from `rt` would load DLL `name` from (`None`:
/// nowhere; off Windows always `None`).
pub fn resolve_dll(exe: &Path, rt: &Runtime, name: &str) -> Option<PathBuf> {
    if !cfg!(windows) {
        return None;
    }
    DllSearch::new(exe, rt).find(name).map(|(p, _)| p)
}

/// The folders the loader searches for the worker's DLLs, in its order: the exe's
/// folder, the system folders, then `PATH` (which the host starts with the runtime's CUDA and
/// ONNX Runtime folders in front).
struct DllSearch {
    dirs: Vec<(PathBuf, bool)>,
    /// The exe's machine type: DLLs of another one are skipped.
    machine: Option<u16>,
}

impl DllSearch {
    fn new(exe: &Path, rt: &Runtime) -> DllSearch {
        let sysroot = non_empty(std::env::var_os("SystemRoot"))
            .or_else(|| non_empty(std::env::var_os("windir")))
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(r"C:\Windows"));
        DllSearch::with(exe, rt, &sysroot, std::env::var_os("PATH"))
    }

    /// [`DllSearch::new`] with Windows' folder and `PATH` given (tests: a fake
    /// `SystemRoot`; the real System32 is never touched).
    fn with(exe: &Path, rt: &Runtime, sysroot: &Path, path: Option<OsString>) -> DllSearch {
        let sysroot = sysroot.to_path_buf();
        let mut dirs: Vec<(PathBuf, bool)> = vec![];
        dirs.extend(exe.parent().map(|p| (p.to_path_buf(), false)));
        dirs.extend([sysroot.join("System32"), sysroot.join("System"), sysroot.clone()].into_iter().map(|d| (d, true)));
        dirs.extend(rt.cuda_bin().map(|p| (p.to_path_buf(), false)));
        dirs.extend(rt.ort_dir().map(|p| (p.to_path_buf(), false)));
        dirs.extend(path.map(|p| std::env::split_paths(&p).map(|d| (d, false)).collect::<Vec<_>>()).unwrap_or_default());
        DllSearch { dirs, machine: crate::pe::machine(exe).ok() }
    }

    /// The first file named `name` the loader would take, and whether it is in a system folder.
    fn find(&self, name: &str) -> Option<(PathBuf, bool)> {
        self.dirs.iter().map(|(d, sys)| (d.join(name), *sys)).find(|(p, _)| {
            // An unreadable header is the loader's problem, not a reason to look further.
            p.is_file() && self.machine.is_none_or(|m| crate::pe::machine(p).ok().is_none_or(|got| got == m))
        })
    }
}

fn walk_imports(file: &Path, search: &DllSearch, seen: &mut std::collections::HashSet<String>, missing: &mut Vec<String>, depth: usize) -> Result<(), String> {
    for imp in crate::pe::imports(file)? {
        let lower = imp.name.to_ascii_lowercase();
        // API sets are virtual: the loader maps them to system DLLs.
        if lower.starts_with("api-ms-") || lower.starts_with("ext-ms-") || !seen.insert(lower) {
            continue;
        }
        match search.find(&imp.name) {
            // Windows' own DLLs aren't followed.
            Some((_, true)) => {}
            Some((found, false)) if depth < PROBE_DEPTH => {
                // A dependency we can't read is the loader's problem, not a missing file.
                let _ = walk_imports(&found, search, seen, missing, depth + 1);
            }
            Some(_) => {}
            None => missing.push(imp.name),
        }
    }
    Ok(())
}

/// What the worker is doing.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum WorkerState {
    /// Not running; starts with the first request.
    #[default]
    Idle,
    /// Running, `hello` not answered yet.
    Starting,
    Ready,
    /// It can't start: no exe, a missing DLL (the message says what to do).
    Unavailable(String),
    /// The last start or the running worker failed; the next request tries again.
    Failed(String),
}

#[derive(Clone, Debug, Default)]
pub struct WorkerStatus {
    pub state: WorkerState,
    /// The running worker's `hello` (device, VRAM, versions).
    pub hello: Option<HelloReply>,
    pub pid: Option<u32>,
    pub exe: Option<PathBuf>,
    /// The worker's own log, and the file its stderr goes to.
    pub log: PathBuf,
    pub stderr_log: PathBuf,
}

impl WorkerStatus {
    /// One line for a status row.
    pub fn summary(&self) -> String {
        match &self.state {
            WorkerState::Idle => "AI runtime: idle (the ML worker starts with the first AI task)".into(),
            WorkerState::Starting => "AI runtime: starting the ML worker…".into(),
            WorkerState::Ready => {
                let Some(h) = &self.hello else { return "AI runtime: ready".into() };
                // A CUDA build whose GPU self-test failed runs the models on the CPU.
                if let Some(w) = cpu_fallback(h) {
                    return format!("AI runtime: ready · warning: {w}");
                }
                match &h.device_error {
                    Some(e) => format!("AI runtime: ready · {} ({e})", h.device),
                    None => format!("AI runtime: ready · {}", h.device),
                }
            }
            WorkerState::Unavailable(m) => m.clone(),
            WorkerState::Failed(m) => format!("AI runtime: the ML worker stopped: {m}"),
        }
    }
}

/// The warning for a CUDA build that runs Candle on the CPU because the kernel
/// self-test failed (`None`: it doesn't, or it was asked to with `--cpu`).
pub fn cpu_fallback(h: &HelloReply) -> Option<String> {
    let probe = h.kernels.kernel_probe.as_ref().filter(|p| !p.pass)?;
    (h.cuda_build && h.device == "cpu").then(|| {
        format!("the AI models run on the CPU (slow): {}", probe.reason.as_deref().or(h.device_error.as_deref()).unwrap_or("the GPU self-test failed"))
    })
}

/// Why a worker request failed.
#[derive(Clone, Debug, PartialEq)]
pub enum MlError {
    /// The worker can't run (not installed, DLLs missing, failed to start).
    Unavailable(String),
    /// The worker answered `error`.
    Failed {
        kind: ErrorKind,
        message: String,
    },
    Cancelled,
    /// No word about the request within the timeout (it was cancelled).
    Timeout(String),
    /// The worker died during the request.
    Stopped(String),
}

impl MlError {
    /// The protocol kind (anything but a worker `error` is `internal`).
    pub fn kind(&self) -> ErrorKind {
        match self {
            MlError::Failed { kind, .. } => *kind,
            _ => ErrorKind::Internal,
        }
    }
}

impl std::fmt::Display for MlError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            MlError::Unavailable(m) | MlError::Timeout(m) | MlError::Stopped(m) => f.write_str(m),
            MlError::Failed { message, .. } => f.write_str(message),
            MlError::Cancelled => f.write_str("cancelled"),
        }
    }
}

impl std::error::Error for MlError {}

impl From<ProcError> for MlError {
    fn from(e: ProcError) -> MlError {
        match e {
            ProcError::Stopped(m) => MlError::Stopped(m),
            ProcError::Timeout(m) => MlError::Timeout(m),
        }
    }
}

fn event(v: Value) -> Event {
    serde_json::from_value::<Event>(v.clone()).unwrap_or_else(|_| Event::Log(Log { text: v.to_string() }))
}

/// A worker starts with the AI memory setting and whether the editor's graphics
/// share system RAM (its memory profile; `hello` keeps the setting current afterwards).
fn with_memory_env(spec: crate::proc::Spec, seat: &Seat) -> crate::proc::Spec {
    let spec = spec.env("EFFECTCRAFT_AI_MEMORY", effectcraft_render::ai::ai_memory());
    let spec = if effectcraft_render::ai::gpu_shared() { spec.env("EFFECTCRAFT_GPU_SHARED", "1") } else { spec };
    let a = seat.allowance();
    let spec = with_allowance_env(spec, &a);
    // An emulated machine's worker sizes rayon / Candle to its cores.
    let rayon_set = std::env::var_os("RAYON_NUM_THREADS").is_some();
    let e = effectcraft_ml_protocol::emulate::Emulation::active();
    let spec = with_emulated_threads(spec, &a, &e, rayon_set);
    with_low_end_cpu(spec, &a, e.cores(std::thread::available_parallelism().map_or(1, std::num::NonZero::get)), rayon_set)
}

/// On a machine of 12 logical threads or fewer the worker's CPU work yields to
/// playback: Below Normal priority, and rayon / Candle two threads short of the machine (an allowance's
/// CPU threads or the user's own `RAYON_NUM_THREADS` win). 16 threads: `spec` unchanged.
fn with_low_end_cpu(spec: crate::proc::Spec, a: &Allowance, logical: usize, rayon_env_set: bool) -> crate::proc::Spec {
    if logical > 12 {
        return spec;
    }
    let spec = spec.below_normal();
    if a.cpu_threads.is_some() || rayon_env_set {
        return spec;
    }
    spec.env("RAYON_NUM_THREADS", logical.saturating_sub(2).max(1).to_string())
}

/// Under `EFFECTCRAFT_EMULATE` with `cores`, the worker's rayon and Candle
/// pools (`RAYON_NUM_THREADS`) take the emulated count, as their default would on that machine;
/// an allowance's CPU threads or the user's own `RAYON_NUM_THREADS` win. Unset: `spec` unchanged.
fn with_emulated_threads(spec: crate::proc::Spec, a: &Allowance, e: &effectcraft_ml_protocol::emulate::Emulation, rayon_env_set: bool) -> crate::proc::Spec {
    match e.rayon_threads(rayon_env_set) {
        Some(n) if a.cpu_threads.is_none() => spec.env("RAYON_NUM_THREADS", n.to_string()),
        _ => spec,
    }
}

/// A worker starts within the hardware allowance; its CPU threads also size
/// Candle's and rayon's pools (`RAYON_NUM_THREADS`, read once at the worker's start).
fn with_allowance_env(spec: crate::proc::Spec, a: &Allowance) -> crate::proc::Spec {
    if a.is_unlimited() {
        return spec;
    }
    let spec = spec.env("EFFECTCRAFT_ALLOWANCE", serde_json::to_string(a).unwrap_or_else(|_| "{}".into()));
    match a.cpu_threads {
        Some(n) => spec.env("RAYON_NUM_THREADS", n.to_string()),
        None => spec,
    }
}

/// The hardware allowance the engine resolved (Automatic: `{}`).
fn allowance() -> Allowance {
    let a = effectcraft_render::ai::worker_allowance();
    Allowance { vram: a.vram, vram_permille: a.vram_permille, editor_vram: a.editor_vram, ram: a.ram, gpu_percent: a.gpu_percent, cpu_threads: a.cpu_threads }
}

/// `hello` with the AI memory setting (Settings ▸ Memory & CPU ▸ AI Memory): every
/// `hello` carries it, so a worker follows a change within its next status poll.
/// And the hardware allowance.
#[cfg(test)]
fn hello_params() -> HelloParams {
    hello_params_for(&Seat::default())
}

/// `hello`'s parameters for the worker of `seat` (the second card's worker gets its
/// own allowance, [`second_allowance`]).
fn hello_params_for(seat: &Seat) -> HelloParams {
    HelloParams { ai_memory: Some(effectcraft_render::ai::ai_memory()), allowance: Some(seat.allowance()) }
}

/// What a worker must have been told: the AI memory setting and the allowance.
fn memory_key(seat: &Seat) -> String {
    format!("{} {}", effectcraft_render::ai::ai_memory(), serde_json::to_string(&seat.allowance()).unwrap_or_default())
}

/// The card a host's worker runs on: the primary (CUDA device 0, as before), or the
/// second card's host, pinned to the card the router chose ([`crate::route`]).
#[derive(Default)]
pub(crate) struct Seat {
    /// `Some`: the second card's host, with the card it is pinned to (`None` until chosen).
    second: Option<Mutex<Option<Card>>>,
    /// The primary's router, once installed (the second's running worker halves the allowances).
    router: std::sync::OnceLock<Weak<Router>>,
}

impl Seat {
    fn second() -> Seat {
        Seat { second: Some(Mutex::new(None)), router: std::sync::OnceLock::new() }
    }

    pub(crate) fn is_second(&self) -> bool {
        self.second.is_some()
    }

    fn card(&self) -> Option<Card> {
        self.second.as_ref().and_then(|c| lock(c).clone())
    }

    /// The primary's router's second worker is running.
    fn second_running(&self) -> bool {
        self.router.get().and_then(Weak::upgrade).is_some_and(|r| r.second.running_pid().is_some())
    }

    /// The allowance this host's worker gets: the engine's for the primary (halved while a second
    /// worker runs); [`second_allowance`] for the second.
    fn allowance(&self) -> Allowance {
        let a = allowance();
        if self.is_second() {
            second_allowance(&a, effectcraft_render::ai::ai_device().and_then(|d| d.vram_total))
        } else if self.second_running() {
            split_allowance(&a)
        } else {
            a
        }
    }

    /// The second card's worker spec from `spec` (the primary's: unchanged): pinned to the card,
    /// its own logs and cost table.
    fn spec(&self, spec: crate::proc::Spec, logs: &Path) -> Result<crate::proc::Spec, String> {
        if !self.is_second() {
            return Ok(spec);
        }
        let card = self.card().ok_or_else(|| "no second AI card has been chosen".to_string())?;
        let emulated = !effectcraft_ml_protocol::emulate::Emulation::active().is_off();
        let costs = costs_table(std::env::var_os("EFFECTCRAFT_ML_COSTS"), &spec);
        Ok(second_spec(spec, logs, &card, costs, std::env::var_os("LOCALAPPDATA"), emulated))
    }
}

/// Hollistic: the primary worker's cost table, `set` (`EFFECTCRAFT_ML_COSTS` in this process) or
/// what its spec sets (a portable copy's `HollisticData\ml-costs.json`), for the second card's
/// `-2` sibling; `None`: the worker's default.
pub(crate) fn costs_table(set: Option<OsString>, primary: &crate::proc::Spec) -> Option<OsString> {
    non_empty(set).or_else(|| primary.env.iter().find(|(k, _)| k.eq_ignore_ascii_case("EFFECTCRAFT_ML_COSTS")).map(|(_, v)| v.clone()))
}

/// The second card's worker: `CUDA_VISIBLE_DEVICES` = its UUID (`CUDA_DEVICE_ORDER`
/// is set for every child), `ml-worker-2.log` / `ml-worker-2.stderr.log`, and a cost table of
/// its own (`ml-costs-2.json` beside the default or a set `EFFECTCRAFT_ML_COSTS`; `-` stays off), so
/// the editor's remembered card (the table's top level) never becomes this card.
pub(crate) fn second_spec(
    mut spec: crate::proc::Spec,
    logs: &Path,
    card: &Card,
    costs: Option<OsString>,
    local: Option<OsString>,
    emulated: bool,
) -> crate::proc::Spec {
    spec.log = logs.join("ml-worker-2.stderr.log");
    spec.name = format!("the ML worker on {}", card.short_name());
    let costs = match non_empty(costs) {
        Some(v) if v == "-" => v,
        Some(v) => {
            let p = PathBuf::from(v);
            let stem = p.file_stem().map_or_else(|| "ml-costs".to_string(), |s| s.to_string_lossy().into_owned());
            let ext = p.extension().map(|e| format!(".{}", e.to_string_lossy())).unwrap_or_default();
            p.with_file_name(format!("{stem}-2{ext}")).into_os_string()
        }
        None => match non_empty(local) {
            Some(l) => PathBuf::from(l).join("Hollistic").join(if emulated { "ml-costs-emulated-2.json" } else { "ml-costs-2.json" }).into_os_string(),
            None => OsString::from("-"),
        },
    };
    spec.env("CUDA_VISIBLE_DEVICES", &card.uuid).env("EFFECTCRAFT_ML_LOG", logs.join("ml-worker-2.log")).env("EFFECTCRAFT_ML_COSTS", costs)
}

/// The second card's allowance from the engine's `a` (Automatic `{}` stays as is): a
/// video-memory limit as a per-mille of its own card (`a.vram` is bytes of the primary card,
/// `primary_total`), no editor share (the editor isn't on it), and RAM and CPU threads halved
/// with the primary ([`split_allowance`]).
pub(crate) fn second_allowance(a: &Allowance, primary_total: Option<u64>) -> Allowance {
    if a.is_unlimited() {
        return *a;
    }
    let mut s = split_allowance(a);
    if let (Some(v), Some(t)) = (a.vram, primary_total.filter(|t| *t > 0)) {
        s.vram_permille = Some(u32::try_from(u128::from(v) * 1000 / u128::from(t)).unwrap_or(1000).min(1000));
    }
    s.vram = None;
    s.editor_vram = None;
    s
}

/// `a` with its RAM and CPU threads halved (two workers share them); Automatic
/// `{}` and the other fields as they are.
pub(crate) fn split_allowance(a: &Allowance) -> Allowance {
    Allowance { ram: a.ram.map(|r| r / 2), cpu_threads: a.cpu_threads.map(|n| n.div_ceil(2).max(1)), ..*a }
}

/// The kernel facts a worker on a card of compute capability `cc` would report: the
/// sm75 build (`sm75`) or the main one, its bf16 from the fit, its self-test passing where the
/// kernels fit (the precision guess before that worker ever ran).
fn listed_kernels(cc: (u32, u32), sm75: bool) -> effectcraft_ml_protocol::GpuKernels {
    let arch = if sm75 { crate::worker_pick::SM75_ARCH } else { crate::route::MAIN_ARCH };
    let fits = effectcraft_ml_protocol::kernels::kernel_arch_fits(cc, arch);
    effectcraft_ml_protocol::GpuKernels {
        compute_cap: Some(format!("{}.{}", cc.0, cc.1)),
        kernel_arch: Some(arch.to_string()),
        bf16: Some(effectcraft_ml_protocol::precision::bf16_fits(cc, arch)),
        kernel_probe: fits.then(effectcraft_ml_protocol::KernelProbe::pass),
        ..effectcraft_ml_protocol::GpuKernels::default()
    }
}

/// The host's view of the worker's device, from its `hello`.
fn device_of(r: &HelloReply) -> effectcraft_render::ai::AiDevice {
    let gpu = r.device.strip_prefix("cuda:").map(str::to_string);
    effectcraft_render::ai::AiDevice { cuda: gpu.is_some(), gpu, vram_total: r.vram.as_ref().map(|v| v.total).filter(|t| *t > 0) }
}

fn message(command: &Command) -> Result<Value, MlError> {
    serde_json::to_value(command).map_err(|e| MlError::Failed { kind: ErrorKind::BadRequest, message: e.to_string() })
}

/// Send `command` to `p` without waiting for it or counting it as activity; its
/// answer is dropped.
fn fire_quiet(p: &JsonLinesProcess, command: &Command) -> Result<(), MlError> {
    let id = p.submit_quiet(message(command)?)?;
    p.forget(id);
    Ok(())
}

/// `command`'s line with `sched` (class and rank; the label stays here).
fn sched_message(command: &Command, sched: &Sched) -> Result<Value, MlError> {
    let mut m = message(command)?;
    let v = serde_json::to_value(sched.wire()).map_err(|e| MlError::Failed { kind: ErrorKind::BadRequest, message: e.to_string() })?;
    if let Some(o) = m.as_object_mut() {
        o.insert("sched".into(), v);
    }
    Ok(m)
}

/// The labels of the requests in flight, by worker pid and request id.
type Labels = Mutex<HashMap<(u32, JobId), Cow<'static, str>>>;

/// The final event of a request as a result.
fn finish(v: Value) -> Result<Done, MlError> {
    match event(v) {
        Event::Done(d) => Ok(d),
        Event::Error(f) => Err(MlError::Failed { kind: f.kind, message: f.error }),
        Event::Cancelled(_) => Err(MlError::Cancelled),
        other => Err(MlError::Failed { kind: ErrorKind::Internal, message: format!("unexpected answer from the ML worker: {other:?}") }),
    }
}

/// An async request ([`MlHost::submit`]). Dropping it before it finished cancels it. It keeps
/// the worker alive only until it finished.
pub struct MlJob {
    proc: Option<Arc<JsonLinesProcess>>,
    id: JobId,
    /// Its entry in the host's labels, removed when it ends.
    label: Option<(Arc<Labels>, (u32, JobId))>,
    /// Said by the first poll: the models run on the CPU ([`Picker::notice`]).
    notice: Option<String>,
    /// Sent from a thread of its own while the worker build is chosen
    /// ([`MlHost::submit`]); taken over by the first poll after it was sent.
    waiting: Option<Arc<Mutex<Waiting>>>,
    /// Its place in the router (in flight until it ends) and, while it runs on the
    /// second card, how to send it again to the primary when it fails there.
    ticket: Option<Ticket>,
    reroute: Option<Box<Reroute>>,
    /// The caller cancelled it (no re-send); the worker died with it; the start failed.
    cancelled: AtomicBool,
    died: bool,
    start_failed: bool,
    /// A viewer / export request counted in [`frames_in_flight`] until it ends.
    frame: Option<FrameGuard>,
    /// Hollistic: the editor yields video memory to it until it ends ([`yield_for`]).
    gpu_job: Option<effectcraft_render::ai::AiGpuJob>,
}

/// Hollistic: a model job (it carries a `sched`) on the editor's card (not the second card's
/// host): the editor shrinks its GPU caches ([`effectcraft_render::ai::ai_gpu_job`]) and the line
/// tells the worker how much the editor keeps (`sched.editorCap`), so both plan with one budget.
/// `None` (the line unchanged) when the editor doesn't yield.
fn yield_for(second: bool, m: &mut Value) -> Option<effectcraft_render::ai::AiGpuJob> {
    if second || !m.get("sched").is_some_and(Value::is_object) {
        return None;
    }
    let job = effectcraft_render::ai::ai_gpu_job()?;
    with_editor_cap(m, job.editor_cap());
    Some(job)
}

/// Hollistic: put `cap` in request line `m`'s `sched` (`false`: it has none).
fn with_editor_cap(m: &mut Value, cap: u64) -> bool {
    let Some(sched) = m.get_mut("sched").and_then(Value::as_object_mut) else { return false };
    sched.insert("editorCap".into(), Value::from(cap));
    true
}

/// viewer- and export-class requests in flight in this process (on either card):
/// no job splits across both cards meanwhile ([`crate::split`]).
static FRAMES_IN_FLIGHT: AtomicUsize = AtomicUsize::new(0);

/// See [`FRAMES_IN_FLIGHT`].
pub fn frames_in_flight() -> usize {
    FRAMES_IN_FLIGHT.load(Ordering::SeqCst)
}

/// One request of [`FRAMES_IN_FLIGHT`].
pub(crate) struct FrameGuard;

impl FrameGuard {
    /// A guard when `m` is a viewer- or export-class request.
    pub(crate) fn of(m: &Value) -> Option<FrameGuard> {
        matches!(m.pointer("/sched/class").and_then(Value::as_str), Some("viewer" | "export")).then(|| {
            FRAMES_IN_FLIGHT.fetch_add(1, Ordering::SeqCst);
            FrameGuard
        })
    }
}

impl Drop for FrameGuard {
    fn drop(&mut self) {
        let _ = FRAMES_IN_FLIGHT.fetch_update(Ordering::SeqCst, Ordering::SeqCst, |n| Some(n.saturating_sub(1)));
    }
}

/// A request sent to the second card, to send again to `primary`.
struct Reroute {
    primary: Arc<MlHost>,
    router: Arc<Router>,
    m: Value,
    label: Option<Cow<'static, str>>,
}

/// The failures of a request on the second card that send it to the primary.
fn failure_of(e: &MlError) -> Option<Failure> {
    match e {
        MlError::Failed { kind: ErrorKind::Oom, .. } => Some(Failure::Oom),
        MlError::Stopped(_) => Some(Failure::Crash),
        MlError::Timeout(_) => Some(Failure::Timeout),
        MlError::Unavailable(why) => Some(Failure::Missing(why.clone())),
        _ => None,
    }
}

/// A request waiting for the worker build to be chosen: what sending it gave, and
/// what its [`MlJob`] asked for meanwhile.
#[derive(Default)]
struct Waiting {
    sent: Option<Result<MlJob, MlError>>,
    cancelled: bool,
    dropped: bool,
}

impl MlJob {
    /// The worker's id for the job (0 while it waits for the worker build to be chosen).
    pub fn id(&self) -> JobId {
        self.id
    }

    /// A job with nothing sent yet.
    fn empty() -> MlJob {
        MlJob {
            proc: None,
            id: 0,
            label: None,
            notice: None,
            waiting: None,
            ticket: None,
            reroute: None,
            cancelled: AtomicBool::new(false),
            died: false,
            start_failed: false,
            frame: None,
            gpu_job: None,
        }
    }

    /// Go on as `job` (the same request sent again elsewhere).
    fn adopt(&mut self, mut job: MlJob) {
        self.drop_label();
        self.proc = job.proc.take();
        self.id = job.id;
        self.label = job.label.take();
        self.notice = job.notice.take();
        self.waiting = job.waiting.take();
        self.died = false;
        self.start_failed = false;
    }

    /// Take over the request a waiting job's thread sent; its error (the worker
    /// couldn't start) as the job's final event.
    fn take_sent(&mut self) -> Option<Vec<Event>> {
        let w = self.waiting.as_ref()?;
        let sent = lock(w).sent.take()?;
        self.waiting = None;
        match sent {
            Ok(mut job) => {
                self.proc = job.proc.take();
                self.id = job.id;
                self.label = job.label.take();
                self.notice = job.notice.take();
                None
            }
            Err(e) => {
                self.start_failed = true;
                Some(vec![Event::error(None, e.kind(), e.to_string())])
            }
        }
    }

    /// Events since the last poll; the last one of a finished job is `done`, `error` or
    /// `cancelled` (an `error` of kind `internal` when the worker died).
    /// A job that failed on the second card (out of memory, the worker died, it
    /// couldn't start) is sent again to the primary and goes on there, unless it was cancelled.
    pub fn poll(&mut self) -> Vec<Event> {
        let mut out = self.poll_here();
        if self.reroute.is_some() && !self.cancelled.load(Ordering::SeqCst) {
            let fail = out.iter().find(|e| e.is_final()).and_then(|e| match e {
                Event::Error(f) if f.kind == ErrorKind::Oom => Some(Failure::Oom),
                Event::Error(f) if self.start_failed => Some(Failure::Missing(f.error.clone())),
                Event::Error(_) if self.died => Some(Failure::Crash),
                _ => None,
            });
            if let Some(f) = fail
                && let Some(rr) = self.reroute.take()
                && let Some(t) = self.ticket.as_mut()
            {
                rr.router.failed(t, &f);
                t.to_primary();
                if let Ok(job) = rr.primary.send_here(rr.m, rr.label) {
                    self.adopt(job);
                    out.retain(|e| !e.is_final());
                }
            }
        }
        if self.is_finished() {
            self.reroute = None;
            self.ticket = None;
            self.frame = None;
        }
        out
    }

    fn poll_here(&mut self) -> Vec<Event> {
        // Nothing yet while the worker build is chosen.
        if let Some(failed) = self.take_sent() {
            return failed;
        }
        if self.waiting.is_some() {
            return vec![];
        }
        let Some(p) = self.proc.as_ref() else { return vec![] };
        let mut out: Vec<Event> = p.poll(self.id).into_iter().map(event).collect();
        if let Some(message) = self.notice.take() {
            out.insert(0, Event::Progress(Progress { id: self.id, fraction: -1.0, message, ..Progress::default() }));
        }
        let mut done = out.iter().any(Event::is_final);
        if !done
            && !p.is_pending(self.id)
            && let Some(why) = p.exited()
        {
            // A final event may have arrived just before the process ended.
            out.extend(p.poll(self.id).into_iter().map(event));
            if !out.iter().any(Event::is_final) {
                out.push(Event::error(Some(self.id), ErrorKind::Internal, why));
                self.died = true;
            }
            done = true;
        }
        if done && let Some(p) = self.proc.take() {
            p.forget(self.id);
            self.drop_label();
        }
        out
    }

    /// Forget its label.
    fn drop_label(&mut self) {
        if let Some((labels, key)) = self.label.take() {
            lock(&labels).remove(&key);
        }
    }

    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
        if let Some(p) = &self.proc {
            p.cancel(self.id);
        }
        // A waiting job is cancelled once sent.
        if let Some(w) = &self.waiting {
            let mut w = lock(w);
            w.cancelled = true;
            if let Some(Ok(job)) = &w.sent {
                job.cancel();
            }
        }
    }

    pub fn is_finished(&self) -> bool {
        self.proc.is_none() && self.waiting.is_none()
    }
}

impl Drop for MlJob {
    fn drop(&mut self) {
        // A waiting job's request is cancelled (dropped) when it is sent, or now.
        if let Some(w) = self.waiting.take() {
            let late = {
                let mut w = lock(&w);
                w.dropped = true;
                w.sent.take()
            };
            drop(late);
        }
        if let Some(p) = self.proc.take() {
            p.cancel(self.id);
            p.forget(self.id);
        }
        self.drop_label();
    }
}

/// Who keeps the worker loaded: a reason per held [`KeepGuard`] (token 0 is
/// [`MlHost::keep`]'s).
#[derive(Default)]
struct Keepers {
    last: u64,
    held: BTreeMap<u64, Cow<'static, str>>,
    /// A keep change couldn't reach the running worker (its slot was busy): the
    /// next request or status poll sends it ([`MlHost::sync_keep`]).
    dirty: bool,
}

#[cfg(test)]
thread_local! {
    /// Runs where [`MlHost::ensure_hello`] has decided a new worker is kept and is
    /// about to tell it (the window of the old race).
    pub(crate) static KEEP_HOOK: std::cell::RefCell<Option<Box<dyn FnOnce()>>> = const { std::cell::RefCell::new(None) };
}

/// [`MlHost::keep`]'s token and reason.
const LEGACY_KEEP: u64 = 0;
const LEGACY_REASON: &str = "Speech Studio";

/// While held, the worker and its loaded models stay (no idle stop, no idle
/// unload), whoever else lets go ([`MlHost::keep_guard`]). Dropping it lets go.
#[must_use = "the worker is kept only while the guard is held"]
pub struct KeepGuard {
    host: Weak<MlHost>,
    token: u64,
    /// The same keep on the second card's host.
    #[allow(dead_code)]
    mirror: Option<Box<KeepGuard>>,
}

impl Drop for KeepGuard {
    fn drop(&mut self) {
        if let Some(host) = self.host.upgrade() {
            let token = self.token;
            host.change_keepers(|k| {
                k.held.remove(&token);
            });
        }
    }
}

/// The pins features hold ([`MlHost::pin_guard`]).
#[derive(Default)]
struct Pins {
    /// (model, reason) → guards holding it.
    held: BTreeMap<(String, String), usize>,
    /// The worker (pid) that was sent every live pin (0: none yet).
    synced: u32,
    /// A change couldn't be sent to the running worker: it gets every pin again.
    dirty: bool,
}

impl Pins {
    /// The live pins by reason.
    fn by_reason(&self) -> BTreeMap<String, Vec<String>> {
        let mut out: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for (model, reason) in self.held.keys() {
            out.entry(reason.clone()).or_default().push(model.clone());
        }
        out
    }
}

/// While held, the worker keeps `models` loaded for `reason` (no unload for
/// another job's room, no idle unload; Free GPU Memory still unloads them, and they stay pinned
/// for their next load). Counted per model and reason: the worker hears `pin` when the first
/// guard on a pair is taken and `unpin` when the last one drops. It doesn't keep the worker
/// itself running ([`KeepGuard`]).
#[must_use = "the models are pinned only while the guard is held"]
pub struct PinGuard {
    host: Weak<MlHost>,
    models: Vec<String>,
    reason: String,
    /// The same pin on the second card's host.
    #[allow(dead_code)]
    mirror: Option<Box<PinGuard>>,
}

impl PinGuard {
    /// The models it pins.
    pub fn models(&self) -> &[String] {
        &self.models
    }
}

impl Drop for PinGuard {
    fn drop(&mut self) {
        if let Some(host) = self.host.upgrade() {
            host.release_pins(&self.models, &self.reason);
        }
    }
}

/// Keep `r`'s profile as the running worker's (its AI memory setting
/// changed); whether it did.
fn adopt_profile(h: &mut Hello, r: HelloReply) -> bool {
    match (h.reply.as_mut(), r.profile) {
        (Some(mine), Some(profile)) if mine.profile.as_ref() != Some(&profile) => {
            mine.profile = Some(profile);
            true
        }
        _ => false,
    }
}

/// The `hello` of the running worker.
#[derive(Default)]
struct Hello {
    pid: u32,
    job: Option<JobId>,
    reply: Option<HelloReply>,
    error: Option<String>,
    /// The quiet `hello` that told the worker a new AI memory setting;
    /// its reply carries the profile (and so the AI budget) the setting gives.
    profile_job: Option<JobId>,
}

/// The ML worker host. See the module docs.
pub struct MlHost {
    runtime: Runtime,
    exe: Result<PathBuf, String>,
    slot: Slot,
    hello: Mutex<Hello>,
    /// Why the last start failed.
    start_error: Arc<Mutex<Option<String>>>,
    probe: Arc<Mutex<Option<(Instant, Option<String>)>>>,
    /// A probe refresh is running on its own thread ([`MlHost::problem_nowait`]).
    probing: Arc<AtomicBool>,
    /// The polled `hello` ([`MlHost::vitals`]).
    vitals: Mutex<Vitals>,
    /// The counted keep ([`KeepGuard`]); replaces the single `keep` flag.
    keepers: Mutex<Keepers>,
    /// Labels of the requests sent with a [`Sched`] ([`MlHost::labels`]).
    labels: Arc<Labels>,
    /// The polled `queue` ([`MlHost::queue_view`]).
    queue_poll: Mutex<QueuePoll>,
    /// The polled `memory` ([`MlHost::memory_view`]).
    memory_poll: Mutex<MemoryPoll>,
    /// The pins features hold ([`PinGuard`]).
    pins: Mutex<Pins>,
    /// The worker (pid) and the AI memory setting last sent to it.
    /// With the hardware allowance ([`memory_key`]).
    ai_memory_sent: Mutex<(u32, String)>,
    /// The choice between the sm_120a and sm_75 builds ([`crate::worker_pick`]).
    pick: Arc<Picker>,
    /// The shared host itself ([`MlHost::shared`]): a request that would wait for
    /// the choice is sent from a thread holding it.
    me: std::sync::OnceLock<Weak<MlHost>>,
    /// The card this host's worker runs on ([`Seat`]).
    seat: Arc<Seat>,
    /// The primary's router to the second card ([`crate::route`]); none in a host
    /// that tests build, on one card, or with a pinned worker.
    router: std::sync::OnceLock<Arc<Router>>,
    /// The kernel facts of the last worker that said `ready` (pid, facts).
    last_kernels: Mutex<Option<(u32, effectcraft_ml_protocol::GpuKernels)>>,
    /// Why the worker runs (or will run) its models on the CPU ([`CpuFallback`]).
    cpu: Arc<CpuFallback>,
}

/// The running worker's `memory`, asked again every so often without counting as
/// activity ([`MlHost::memory_view`]).
#[derive(Default)]
struct MemoryPoll {
    pid: u32,
    job: Option<(std::sync::Weak<JsonLinesProcess>, JobId)>,
    asked: Option<Instant>,
    reply: Option<MemoryReply>,
    /// The worker answered `memory` with `bad_request`: it is from before the command.
    unsupported: bool,
}

/// The running worker's `hello`, asked again every few seconds without
/// counting as activity ([`MlHost::vitals`]).
#[derive(Default)]
struct Vitals {
    pid: u32,
    job: Option<(std::sync::Weak<JsonLinesProcess>, JobId)>,
    asked: Option<Instant>,
    reply: Option<HelloReply>,
}

/// The running worker's `queue`, asked again every so often without counting as
/// activity ([`MlHost::queue_view`]).
#[derive(Default)]
struct QueuePoll {
    pid: u32,
    job: Option<(std::sync::Weak<JsonLinesProcess>, JobId)>,
    asked: Option<Instant>,
    reply: Option<QueueReply>,
    /// The worker answered `queue` with `bad_request`: it is from before the command.
    unsupported: bool,
}

static GLOBAL: RwLock<Option<Arc<MlHost>>> = RwLock::new(None);

/// Give the process-wide host `host` its router to the second AI card and start
/// listing the cards, unless routing is off in this process ([`crate::route::disabled_by`]).
pub(crate) fn install_router(host: &Arc<MlHost>) {
    if let Some(why) = crate::route::disabled_by(&|k| std::env::var_os(k)) {
        log::info!("AI jobs GPU: every AI job runs on the primary card ({why} is set)");
        // The card list still tells the editor which card the worker will use.
        crate::route::predict_device_in_background(Arc::downgrade(host));
        return;
    }
    let second = MlHost::shared(MlHost::new_second(host.runtime.clone(), host.exe.clone()).choosing());
    let router = Router::new(host, second, host.exe.as_ref().ok().cloned());
    let _ = host.seat.router.set(Arc::downgrade(&router));
    let _ = host.router.set(router.clone());
    router.list_in_background();
}

/// Why `exe` can't start with `rt` (`None`: it can).
fn start_problem(rt: &Runtime, exe: &Result<PathBuf, String>) -> Option<String> {
    let exe = match exe {
        Ok(e) => e,
        Err(e) => return Some(format!("AI runtime: {e}")),
    };
    match missing_dlls(exe, rt) {
        Ok(m) if m.is_empty() => None,
        // Plain words for the user (the add-on that brings them is named); which
        // files are missing goes to the log and the system check.
        Ok(m) => {
            log::warn!("{}", missing_message(&m));
            Some(RUNTIME_MISSING.to_string())
        }
        Err(e) => Some(format!("AI runtime: {e}")),
    }
}

/// What a command says when the AI libraries' files are missing
/// (`effectcraft_components::component_in_message` maps it to the `runtime` add-on).
pub const RUNTIME_MISSING: &str = "The AI libraries are missing or incomplete. Get them in Help ▸ AI Add-ons.";

impl MlHost {
    /// A host for the worker `exe` with `runtime`'s folders. Nothing starts yet.
    pub fn new(runtime: Runtime, exe: Result<PathBuf, String>) -> MlHost {
        MlHost::new_on(runtime, exe, Seat::default())
    }

    /// A host for the second AI card (its card is set by the router, [`MlHost::set_card`]).
    pub(crate) fn new_second(runtime: Runtime, exe: Result<PathBuf, String>) -> MlHost {
        MlHost::new_on(runtime, exe, Seat::second())
    }

    fn new_on(runtime: Runtime, exe: Result<PathBuf, String>, seat: Seat) -> MlHost {
        let seat = Arc::new(seat);
        let start_error: Arc<Mutex<Option<String>>> = Arc::default();
        let pick: Arc<Picker> = Arc::default();
        let cpu: Arc<CpuFallback> = Arc::default();
        let (rt, ex, err, pk, st, cf) = (runtime.clone(), exe.clone(), start_error.clone(), pick.clone(), seat.clone(), cpu.clone());
        let slot = Slot::new(Duration::from_secs(runtime.idle_secs), move || {
            let r = match (start_problem(&rt, &ex), &ex) {
                (Some(p), _) => Err(p),
                // The build that suits the card (each one's DLLs checked first).
                (None, Ok(exe)) => {
                    let spawn = |path: &Path| match start_problem(&rt, &Ok(path.to_path_buf())) {
                        Some(p) => Err(p),
                        // The second card's worker: pinned, its own logs and costs.
                        // On the CPU, and why, when its CUDA DLLs are missing or one didn't load.
                        None => {
                            let why = cf.reason(path, &rt);
                            let p = st
                                .spec(rt.worker_command(path), &rt.logs_dir)
                                .and_then(|s| JsonLinesProcess::spawn(with_cpu_env(with_memory_env(s, &st), why.as_deref())));
                            if let Ok(p) = &p {
                                cf.started(p);
                            }
                            p
                        }
                    };
                    match pk.start(exe, &spawn, READY_WAIT) {
                        // It died loading a CUDA DLL: again at once, on the CPU.
                        Err(e) if cf.died_loading(exe, &rt) => {
                            log::warn!("ML worker: {e}; starting it again on the CPU");
                            pk.start(exe, &spawn, READY_WAIT)
                        }
                        r => r,
                    }
                }
                (None, Err(e)) => Err(e.clone()),
            };
            *lock(&err) = r.as_ref().err().cloned();
            r
        });
        MlHost {
            runtime,
            exe,
            slot,
            hello: Mutex::new(Hello::default()),
            start_error,
            probe: Arc::default(),
            probing: Arc::default(),
            vitals: Mutex::default(),
            keepers: Mutex::default(),
            labels: Arc::default(),
            queue_poll: Mutex::default(),
            memory_poll: Mutex::default(),
            pins: Mutex::default(),
            ai_memory_sent: Mutex::default(),
            pick,
            me: std::sync::OnceLock::new(),
            seat,
            router: std::sync::OnceLock::new(),
            last_kernels: Mutex::default(),
            cpu,
        }
    }

    /// `host`, shared: [`submit`](Self::submit) can then leave the wait for the
    /// worker build's choice to a thread of its own.
    pub fn shared(host: MlHost) -> Arc<MlHost> {
        let host = Arc::new(host);
        let _ = host.me.set(Arc::downgrade(&host));
        host
    }

    /// Choose between the worker builds for the card ([`crate::worker_pick`]),
    /// unless `EFFECTCRAFT_ML_WORKER` names the exe to run.
    pub fn choosing(self) -> MlHost {
        self.pick.enable(non_empty(std::env::var_os("EFFECTCRAFT_ML_WORKER")).is_none());
        self
    }

    /// The process-wide host (located from `config_dir`'s `runtime.json` and the usual places the
    /// first time). The app and the CLI call this at start-up.
    pub fn ensure_installed(config_dir: Option<&Path>) -> Arc<MlHost> {
        if let Some(h) = MlHost::global() {
            return h;
        }
        let mut g = match GLOBAL.write() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        if let Some(h) = g.as_ref() {
            return h.clone();
        }
        let host = MlHost::shared(MlHost::new(Runtime::locate(config_dir), locate_exe()).choosing());
        install_router(&host);
        match host.problem() {
            Some(p) => log::info!("{p}"),
            None => log::info!("AI runtime: {}", host.runtime.source.describe()),
        }
        *g = Some(host.clone());
        // Auto Captions and Remove Filler Words recognise through the worker (the
        // recogniser follows the process-wide host, so `reinstall` needs nothing more).
        crate::speech::install();
        // And the worker info (`ai.queue`, `ai.cancelJob`, `ai.freeGpuMemory`), which reads this host.
        crate::queue::install();
        drop(g);
        // The Auto model choice looks at this runtime's models.
        crate::defaults::refresh_with(Some(host.runtime()));
        host
    }

    /// Replace the process-wide host (after the runtime was set up or moved). Running requests
    /// finish on the old worker.
    /// Keep guards ([`KeepGuard`]) and pins taken on the old host stay with it
    /// (each holds its own host): the new worker is kept only once a feature takes a new guard.
    /// Not moved over: a guard dropped later would then leave the new host kept for good.
    pub fn reinstall(config_dir: Option<&Path>) -> Arc<MlHost> {
        let host = MlHost::shared(MlHost::new(Runtime::locate(config_dir), locate_exe()).choosing());
        install_router(&host);
        match GLOBAL.write() {
            Ok(mut g) => *g = Some(host.clone()),
            Err(p) => *p.into_inner() = Some(host.clone()),
        }
        crate::queue::install();
        // The Auto model choice looks at the new runtime's models.
        crate::defaults::refresh_with(Some(host.runtime()));
        host
    }

    /// The process-wide host, once installed.
    pub fn global() -> Option<Arc<MlHost>> {
        match GLOBAL.read() {
            Ok(g) => g.clone(),
            Err(p) => p.into_inner().clone(),
        }
    }

    pub fn runtime(&self) -> &Runtime {
        &self.runtime
    }

    pub fn exe(&self) -> Result<&Path, &str> {
        self.exe.as_deref().map_err(String::as_str)
    }

    /// Why the worker can't start (no exe, missing DLLs), re-probed every few seconds.
    pub fn problem(&self) -> Option<String> {
        if let Some((at, p)) = lock(&self.probe).as_ref()
            && at.elapsed() < PROBE_TTL
        {
            return p.clone();
        }
        // Probed without the lock: the UI thread reads the last answer
        // ([`problem_nowait`](Self::problem_nowait)) and must not wait for a render thread's probe.
        let p = start_problem(&self.runtime, &self.exe);
        *lock(&self.probe) = Some((Instant::now(), p.clone()));
        self.cpu.refresh(&self.exe, &self.runtime);
        p
    }

    /// [`problem`](Self::problem) for the UI thread, which calls
    /// [`status`](Self::status) every frame: reading the exe's import table and resolving its DLLs
    /// took the UI thread every [`PROBE_TTL`]. The first call (no answer yet) probes in place; later
    /// ones return the last answer and refresh it on a thread of its own once it is stale.
    fn problem_nowait(&self) -> Option<String> {
        let known = lock(&self.probe).clone();
        let Some((at, answer)) = known else { return self.problem() };
        if at.elapsed() >= PROBE_TTL && !self.probing.swap(true, Ordering::SeqCst) {
            let (rt, exe, probe, probing, cpu) = (self.runtime.clone(), self.exe.clone(), self.probe.clone(), self.probing.clone(), self.cpu.clone());
            let flag = probing.clone();
            let spawned = std::thread::Builder::new().name("ai-runtime-probe".into()).spawn(move || {
                let p = start_problem(&rt, &exe);
                cpu.refresh(&exe, &rt);
                *lock(&probe) = Some((Instant::now(), p));
                probing.store(false, Ordering::SeqCst);
            });
            if spawned.is_err() {
                flag.store(false, Ordering::SeqCst);
            }
        }
        answer
    }

    /// The running worker, started if needed (spawning doesn't wait for it to be ready).
    fn process(&self) -> Result<Arc<JsonLinesProcess>, MlError> {
        let p = self.slot.get().map_err(MlError::Unavailable)?;
        self.ensure_hello(&p);
        self.sync_keep(&p);
        // A worker started now (or one that missed a change) gets every live pin.
        self.sync_pins(&p);
        // And the AI memory setting, when it changed since.
        self.sync_ai_memory(&p);
        Ok(p)
    }

    /// Tell worker `p` the AI memory setting (a quiet `hello`) unless it has it.
    /// And the hardware allowance.
    fn sync_ai_memory(&self, p: &JsonLinesProcess) {
        let now = memory_key(&self.seat);
        let mut sent = lock(&self.ai_memory_sent);
        if sent.0 == p.pid() && sent.1 == now {
            return;
        }
        // A worker just started got it with its first `hello` (`ensure_hello`).
        if sent.0 != p.pid() {
            *sent = (p.pid(), now);
            return;
        }
        // The reply is kept (`pump_hello`): it names the new profile.
        let asked = message(&Command::Hello(hello_params_for(&self.seat))).and_then(|m| p.submit_quiet(m).map_err(MlError::from));
        if let Ok(id) = asked {
            let mut h = lock(&self.hello);
            if h.pid == p.pid() {
                if let Some(old) = h.profile_job.replace(id) {
                    p.forget(old);
                }
            } else {
                p.forget(id);
            }
            *sent = (p.pid(), now);
        }
    }

    fn ensure_hello(&self, p: &JsonLinesProcess) {
        let mut h = lock(&self.hello);
        if h.pid == p.pid() {
            return;
        }
        *h = Hello { pid: p.pid(), ..Hello::default() };
        match message(&Command::Hello(hello_params_for(&self.seat))).and_then(|m| p.submit(m).map_err(MlError::from)) {
            Ok(id) => h.job = Some(id),
            Err(e) => h.error = Some(e.to_string()),
        }
        // Decided and sent under the keepers' lock: a guard dropped meanwhile
        // sends its `keep: false` after this (`change_keepers` holds the same lock), so the new
        // worker can't stay kept with no keeper left.
        let k = lock(&self.keepers);
        if !k.held.is_empty()
            && let Ok(m) = message(&Command::Keep(KeepParams { keep: true }))
        {
            #[cfg(test)]
            if let Some(hook) = KEEP_HOOK.with(|h| h.borrow_mut().take()) {
                hook();
            }
            if let Ok(id) = p.submit(m) {
                p.forget(id);
            }
        }
    }

    /// Send `p` the keep state when a change couldn't reach it
    /// ([`Keepers::dirty`]).
    fn sync_keep(&self, p: &JsonLinesProcess) {
        let mut k = lock(&self.keepers);
        if !k.dirty {
            return;
        }
        k.dirty = false;
        if let Ok(m) = message(&Command::Keep(KeepParams { keep: !k.held.is_empty() }))
            && let Ok(id) = p.submit(m)
        {
            p.forget(id);
        }
    }

    /// Read the `hello` reply of `p` if it came.
    fn pump_hello(&self, p: &JsonLinesProcess) {
        let mut stop: Option<String> = None;
        let mut profiled = false;
        {
            let mut h = lock(&self.hello);
            // The answer to a changed AI memory setting.
            if h.pid == p.pid()
                && h.reply.is_some()
                && let Some(job) = h.profile_job
            {
                let events = p.poll(job);
                if !events.is_empty() {
                    h.profile_job = None;
                }
                for v in events {
                    if let Ok(d) = finish(v)
                        && let Ok(r) = d.decode::<HelloReply>()
                    {
                        profiled |= adopt_profile(&mut h, r);
                    }
                }
            }
            if h.pid != p.pid() || h.reply.is_some() || h.error.is_some() {
                drop(h);
                // The second card's worker sets no process-wide state.
                if profiled && !self.seat.is_second() {
                    crate::defaults::refresh();
                }
                return;
            }
            let Some(job) = h.job else { return };
            for v in p.poll(job) {
                match finish(v) {
                    Ok(d) => match d.decode::<HelloReply>() {
                        Ok(r) if r.protocol == PROTOCOL => {
                            profiled = r.profile.is_some();
                            // The hardware allowance's facts: the card it measured.
                            // The primary's only: the editor's facts are its card.
                            if !self.seat.is_second() {
                                effectcraft_render::ai::set_ai_device(Some(device_of(&r)));
                            }
                            // Another card than the session's choice: choose again.
                            self.pick.recheck(&r.kernels);
                            h.reply = Some(r);
                        }
                        Ok(r) => {
                            let why = format!("the ML worker speaks protocol {} but Hollistic needs {PROTOCOL} (reinstall)", r.protocol);
                            h.error = Some(why.clone());
                            stop = Some(why);
                        }
                        Err(e) => h.error = Some(format!("unexpected hello from the ML worker: {e}")),
                    },
                    Err(e) => h.error = Some(e.to_string()),
                }
            }
        }
        if let Some(why) = stop {
            // Stopped for a reason the status must show (not "idle").
            self.slot.fail(why);
        }
        // The Auto model choice now knows this machine's AI budget.
        if profiled && !self.seat.is_second() {
            crate::defaults::refresh();
        }
    }

    /// The AI budget (bytes) the worker's memory profile reported in its first
    /// `hello` (`None`: none yet, or an older worker).
    pub fn profile_budget(&self) -> Option<u64> {
        lock(&self.hello).reply.as_ref().and_then(|r| r.profile.as_ref()).map(|p| p.budget).filter(|b| *b > 0)
    }

    /// Whether the worker's memory profile keeps more than one model loaded (`None`: no
    /// `hello` yet). On a small card it keeps one, and a pinned model would stay beside the next.
    pub fn keeps_several_models(&self) -> Option<bool> {
        // A running worker's `hello` may have come without anyone reading it yet (no status poll).
        if let Some(p) = self.slot.current() {
            self.pump_hello(&p);
        }
        lock(&self.hello).reply.as_ref().and_then(|r| r.profile.as_ref()).map(|p| p.max_resident.is_none_or(|m| m > 1))
    }

    /// The running worker's process id (`None`: none runs, or one is starting). Never
    /// waits, never starts one.
    pub(crate) fn running_pid(&self) -> Option<u32> {
        self.slot.current().map(|p| p.pid())
    }

    /// The precision word the running worker's Whisper names its transcripts with,
    /// from its `ready` (`""`: bf16, the CPU, an older worker, or none running). Never waits.
    pub fn whisper_precision(&self) -> String {
        let ready = self.slot.current().and_then(|p| p.ready());
        ready.map(|r| effectcraft_ml_protocol::precision::whisper_tag(&crate::worker_pick::ready_kernels(r)).to_string()).unwrap_or_default()
    }

    /// The precision word a transcript recognised now would
    /// carry: asked of the worker Auto Captions would run on ([`crate::route`]): its running
    /// worker's `ready`, else the last one this session, else the listed card's compute
    /// capability, else `""`. Never waits, never starts a worker.
    pub fn whisper_precision_guess(&self, label: &str) -> String {
        let host = match self.router.get() {
            Some(r) if r.predict("recognise", label) == Target::Second => r.second.clone(),
            _ => return self.precision_here(self.router.get().and_then(|r| r.primary_card())),
        };
        let card = self.router.get().and_then(|r| r.second_card());
        host.precision_here(card)
    }

    /// [`MlHost::whisper_precision_guess`] for this host, `card` the card it runs on
    /// as listed.
    fn precision_here(&self, card: Option<Card>) -> String {
        if let Some(k) = self.kernels() {
            return effectcraft_ml_protocol::precision::whisper_tag(&k).to_string();
        }
        match card.and_then(|c| c.compute_cap) {
            Some(cc) => effectcraft_ml_protocol::precision::whisper_tag(&listed_kernels(cc, self.sm75_for(cc))).to_string(),
            None => String::new(),
        }
    }

    /// Whether this host would run the sm75 build on a card of `cc` (the main
    /// build's kernels don't fit it and the sm75 exe is there).
    fn sm75_for(&self, cc: (u32, u32)) -> bool {
        !effectcraft_ml_protocol::kernels::kernel_arch_fits(cc, crate::route::MAIN_ARCH)
            && self.exe.as_deref().ok().and_then(crate::worker_pick::sm75_beside).is_some()
    }

    /// The kernel facts of the running worker's `ready`, else of the last worker
    /// this session. Never waits.
    pub(crate) fn kernels(&self) -> Option<effectcraft_ml_protocol::GpuKernels> {
        if let Some(p) = self.slot.current() {
            let mut last = lock(&self.last_kernels);
            if last.as_ref().is_none_or(|(pid, _)| *pid != p.pid())
                && let Some(r) = p.ready()
            {
                *last = Some((p.pid(), crate::worker_pick::ready_kernels(r)));
            }
        }
        lock(&self.last_kernels).as_ref().map(|(_, k)| k.clone())
    }

    /// Why this host's worker runs (or will run) its models on the CPU: its CUDA DLLs
    /// are missing, or one didn't load (`None`: the GPU, as far as the host can tell before a start).
    /// Never waits once the first probe ran.
    pub fn cpu_reason(&self) -> Option<String> {
        match self.cpu.known() {
            Some(r) => {
                let _ = self.problem_nowait();
                r
            }
            None => {
                self.cpu.refresh(&self.exe, &self.runtime);
                self.cpu.known().flatten()
            }
        }
    }

    /// Whether this host's worker runs Candle on the CPU: [`cpu_reason`](Self::cpu_reason),
    /// or the running (last) worker's kernel self-test failed.
    pub fn on_cpu(&self) -> bool {
        self.cpu_reason().is_some() || self.kernels().and_then(|k| k.kernel_probe).is_some_and(|p| !p.pass)
    }

    /// The UUID of the card this host's worker runs on, as it said.
    pub(crate) fn card_uuid(&self) -> Option<String> {
        self.kernels().and_then(|k| k.gpu_uuid)
    }

    /// A keep or a pin is held under `reason` (a feature in use keeps its card).
    pub(crate) fn holds(&self, reason: &str) -> bool {
        lock(&self.keepers).held.values().any(|r| r == reason) || lock(&self.pins).held.keys().any(|(_, r)| r == reason)
    }

    /// The second card's host: pin its worker to `card` (a worker running on another
    /// card stops; the next request starts it on this one), its build chosen from the card's
    /// compute capability so no start waits for `ready` to decide.
    pub(crate) fn set_card(&self, card: Card) {
        let Some(slot) = self.seat.second.as_ref() else { return };
        let moved = {
            let mut c = lock(slot);
            let moved = c.as_ref().is_some_and(|old| !old.uuid.eq_ignore_ascii_case(&card.uuid));
            if c.as_ref() != Some(&card) {
                *c = Some(card.clone());
            }
            moved
        };
        if let Some(cc) = card.compute_cap {
            let worker = if self.sm75_for(cc) { crate::worker_pick::Worker::Sm75 } else { crate::worker_pick::Worker::Main };
            self.pick.seed(crate::worker_pick::Chosen { uuid: Some(card.uuid.clone()), worker });
        }
        if moved {
            log::info!("AI jobs GPU: the second card is now {}; its worker restarts there", card.name);
            self.slot.stop();
        }
    }

    #[cfg(test)]
    /// The card the second card's host is pinned to (`None`: the primary, or none yet).
    pub(crate) fn pinned_card(&self) -> Option<Card> {
        self.seat.card()
    }

    /// The primary's router, when it has one.
    pub(crate) fn router(&self) -> Option<Arc<Router>> {
        self.router.get().cloned()
    }

    /// tests: route this host through `r` (what [`install_router`] does).
    #[cfg(test)]
    pub(crate) fn attach_router(&self, r: &Arc<Router>) {
        let _ = self.seat.router.set(Arc::downgrade(r));
        let _ = self.router.set(r.clone());
    }

    /// The cards and where long AI jobs run (`None`: no router in this process).
    pub fn gpus(&self) -> Option<effectcraft_render::ai::GpusView> {
        self.router.get().map(|r| r.view())
    }

    /// The second card's host, when this host routes to one.
    fn second_host(&self) -> Option<Arc<MlHost>> {
        self.router.get().map(|r| r.second.clone())
    }

    /// The second card's worker ran a request whose kernels fell back to the CPU (a
    /// self-test that failed there): it counts as missing for the session.
    fn check_kernels(&self, router: &Router) {
        if let Some(probe) = self.kernels().and_then(|k| k.kernel_probe).filter(|p| !p.pass) {
            router.mark_missing(format!("the second AI card's kernels don't run there ({})", probe.reason.unwrap_or_default()));
        }
    }

    /// The AI queue view: the running worker's line (`queue`) and what waits in
    /// Hollistic, asked again at most every `every`. Never waits, never starts a worker, and
    /// neither the question nor its answer counts as activity ([`vitals`](Self::vitals)'s way).
    /// `None` while no worker runs or its first `hello` is pending; a worker from before the
    /// command gives `unsupported`.
    /// With the second card's worker's rows (its card in the label, its ids offset).
    pub fn queue_view(&self, every: Duration) -> Option<effectcraft_render::ai::QueueView> {
        let mine = self.queue_view_here(every);
        let second = self.second_host().and_then(|s| s.queue_view_here(every).map(|v| (s, v)));
        match second {
            Some((s, v)) => Some(crate::queue::merge_second(mine.unwrap_or_else(|| self.merged_queue(None, false, false)), v, &s.card_label())),
            None => mine,
        }
    }

    /// [`queue_view`](Self::queue_view) asked now and waited for (at most
    /// `timeout`). with the second card's worker's rows.
    pub fn queue_now(&self, timeout: Duration) -> Result<effectcraft_render::ai::QueueView, MlError> {
        let mine = self.queue_now_here(timeout)?;
        match self.second_host().filter(|s| s.running_pid().is_some()) {
            Some(s) => {
                let v = s.queue_now_here(timeout)?;
                Ok(crate::queue::merge_second(mine, v, &s.card_label()))
            }
            None => Ok(mine),
        }
    }

    /// The second card's short name for the queue (`RTX 2080 Ti`).
    fn card_label(&self) -> String {
        self.seat.card().map_or_else(|| "second card".to_string(), |c| c.short_name())
    }

    /// Unload every model the running worker holds, pinned ones too, and say which
    /// were loaded (a worker that isn't running isn't started). both cards' workers.
    /// Both cards' workers are asked before an error is reported (the first one).
    pub fn unload_all(&self, timeout: Duration) -> Result<Vec<String>, MlError> {
        let here = self.unload_all_here(timeout);
        let second = self.second_host().map(|s| s.unload_all_here(timeout));
        join_unloads(here, second)
    }

    /// Unload `models` from the running worker unless pinned. from
    /// both cards' workers.
    /// The second card is asked first and an error there no longer skips the
    /// primary: both are asked, then the first error is reported.
    pub fn unload_models(&self, models: Vec<String>, timeout: Duration) -> Result<Vec<String>, MlError> {
        let second = self.second_host().map(|s| s.unload_models_here(models.clone(), timeout));
        let here = self.unload_models_here(models, timeout);
        join_unloads(second.unwrap_or_else(|| Ok(vec![])), Some(here))
    }

    /// Ask the running worker to stop job `id`. an id of the merged
    /// queue view's second-card rows (`id >> OFFSET_SHIFT` = [`crate::route::SECOND_HOST`]) goes to
    /// that worker.
    pub fn cancel_job(&self, id: JobId) -> bool {
        let host = id >> crate::route::OFFSET_SHIFT;
        let local = id & ((1u64 << crate::route::OFFSET_SHIFT) - 1);
        match (host, self.second_host()) {
            (0, _) => self.cancel_job_here(id),
            (crate::route::SECOND_HOST, Some(s)) => s.cancel_job_here(local),
            _ => false,
        }
    }

    /// What the worker is doing. Never waits.
    pub fn status(&self) -> WorkerStatus {
        // The second card's worker has logs of its own.
        let (log, stderr_log) = if self.seat.is_second() { ("ml-worker-2.log", "ml-worker-2.stderr.log") } else { ("ml-worker.log", "ml-worker.stderr.log") };
        let mut st = WorkerStatus {
            // The build that runs (or ran last), else the located one.
            exe: self.pick.running().or_else(|| self.exe.as_ref().ok().cloned()),
            log: self.runtime.logs_dir.join(log),
            stderr_log: self.runtime.logs_dir.join(stderr_log),
            ..WorkerStatus::default()
        };
        if let Some(p) = self.problem_nowait() {
            st.state = WorkerState::Unavailable(p);
            return st;
        }
        match self.slot.current() {
            Some(p) => {
                self.pump_hello(&p);
                // A changed AI memory setting reaches an idle worker too
                // (the status is polled every frame; `process` only runs for a request).
                if lock(&self.hello).pid == p.pid() {
                    self.sync_ai_memory(&p);
                    self.sync_keep(&p);
                }
                st.pid = Some(p.pid());
                let h = lock(&self.hello);
                st.hello = h.reply.clone().filter(|_| h.pid == p.pid());
                st.state = match (&st.hello, &h.error) {
                    (Some(_), _) => WorkerState::Ready,
                    (None, Some(e)) => WorkerState::Failed(e.clone()),
                    (None, None) => WorkerState::Starting,
                };
            }
            None => {
                // A start that failed, else a worker that died or was refused (a `ready` with the
                // wrong protocol): not "idle", which would hide the mismatch.
                st.state = match lock(&self.start_error).clone().or_else(|| self.slot.died()) {
                    // A start waiting for `ready` holds the slot: "starting".
                    _ if self.pick.is_starting() => WorkerState::Starting,
                    Some(e) => WorkerState::Failed(e),
                    None => WorkerState::Idle,
                };
            }
        }
        st
    }

    /// Send `command` without waiting (starting the worker if needed). For the UI thread.
    pub fn submit(&self, command: &Command) -> Result<MlJob, MlError> {
        self.send(message(command)?, None)
    }

    /// [`submit`](Self::submit) with a priority class for the worker's model lane;
    /// `sched.label` names it in [`labels`](Self::labels) until it ends.
    pub fn submit_sched(&self, command: &Command, sched: &Sched) -> Result<MlJob, MlError> {
        self.send(sched_message(command, sched)?, Some(sched.label.clone()))
    }

    /// [`submit`](Self::submit)'s body. A start that chooses the worker build waits
    /// for `ready` (and a start in progress holds the slot): then the request is sent from a
    /// thread of its own and the job waits ("starting" meanwhile), so the UI thread never does.
    fn send(&self, m: Value, label: Option<Cow<'static, str>>) -> Result<MlJob, MlError> {
        // A long job may go to the second card ([`crate::route`]); its job re-sends
        // the request here when it fails there ([`MlJob::poll`]).
        let Some((router, mut ticket)) = self.route(&m, label.as_deref()) else { return self.send_here(m, label) };
        // A split's share goes where its lane says; a failure is the split's to handle.
        if ticket.lane {
            let host = if ticket.target() == Target::Second {
                router.second.clone()
            } else {
                self.me.get().and_then(Weak::upgrade).ok_or(MlError::Unavailable("the AI worker host is gone".into()))?
            };
            let mut job = host.send_here(m, label)?;
            job.ticket = Some(ticket);
            return Ok(job);
        }
        if ticket.target() == Target::Second {
            match router.second.send_here(m.clone(), label.clone()) {
                Ok(mut job) => {
                    job.reroute = self.me.get().and_then(Weak::upgrade).map(|primary| Box::new(Reroute { primary, router: router.clone(), m, label }));
                    job.ticket = Some(ticket);
                    return Ok(job);
                }
                Err(e) => {
                    router.failed(&ticket, &failure_of(&e).unwrap_or(Failure::Missing(e.to_string())));
                    ticket.to_primary();
                }
            }
        }
        let mut job = self.send_here(m, label)?;
        job.ticket = Some(ticket);
        Ok(job)
    }

    /// The router's place for request `m` under `label` (`None`: it isn't routed,
    /// as on a host without a router).
    fn route(&self, m: &Value, label: Option<&str>) -> Option<(Arc<Router>, Ticket)> {
        let router = self.router.get()?.clone();
        let cmd = m.get("cmd").and_then(Value::as_str)?;
        let viewer = m.pointer("/sched/class").and_then(Value::as_str) == Some("viewer");
        // A share of the split holding the lease runs on its lane.
        if let Some(lane) = effectcraft_render::ai::lane()
            && let Some(t) = router.begin_lane(cmd, label?, lane)
        {
            return Some((router, t));
        }
        let ticket = router.begin(cmd, label?, viewer)?;
        Some((router, ticket))
    }

    /// [`send`](Self::send) on this host's own worker.
    fn send_here(&self, m: Value, label: Option<Cow<'static, str>>) -> Result<MlJob, MlError> {
        if let Some(host) = self.wait_elsewhere() {
            let waiting: Arc<Mutex<Waiting>> = Arc::default();
            let (w, m2, l2) = (waiting.clone(), m.clone(), label.clone());
            let spawned = std::thread::Builder::new().name("ml-worker-choose".into()).spawn(move || {
                let sent = host.send_now(m2, l2);
                let mut g = lock(&w);
                if g.dropped {
                    drop(g);
                    drop(sent); // its job cancels the request
                    return;
                }
                if g.cancelled
                    && let Ok(job) = &sent
                {
                    job.cancel();
                }
                g.sent = Some(sent);
            });
            if spawned.is_ok() {
                let mut job = MlJob::empty();
                job.waiting = Some(waiting);
                return Ok(job);
            }
        }
        self.send_now(m, label)
    }

    /// The shared host when sending now would wait for the worker build's choice.
    fn wait_elsewhere(&self) -> Option<Arc<MlHost>> {
        if matches!(self.slot.try_current(), Ok(Some(_))) {
            return None;
        }
        let exe = self.exe.as_ref().ok()?;
        if !self.pick.would_wait(exe) {
            return None;
        }
        self.me.get().and_then(Weak::upgrade)
    }

    fn send_now(&self, mut m: Value, label: Option<Cow<'static, str>>) -> Result<MlJob, MlError> {
        let p = self.process()?;
        let frame = FrameGuard::of(&m);
        let gpu_job = yield_for(self.seat.is_second(), &mut m); // Hollistic
        let id = p.submit(m)?;
        let label = label.map(|l| {
            let key = (p.pid(), id);
            lock(&self.labels).insert(key, l);
            (self.labels.clone(), key)
        });
        let notice = self.pick.notice(&p);
        let mut job = MlJob::empty();
        job.frame = frame;
        job.gpu_job = gpu_job; // Hollistic
        (job.proc, job.id, job.label, job.notice) = (Some(p), id, label, notice);
        Ok(job)
    }

    /// Run `command` and wait for its result. `progress` gets each progress event and `None`
    /// every 250 ms of silence; false cancels. `timeout` is the longest silence accepted (the
    /// render thread passes its per-frame budget). Never call this on the UI thread.
    pub fn call(&self, command: &Command, progress: &mut dyn FnMut(Option<&Progress>) -> bool, timeout: Duration) -> Result<Done, MlError> {
        self.call_line(message(command)?, None, progress, timeout)
    }

    /// [`call`](Self::call) with a priority class for the worker's model lane;
    /// `sched.label` names it in [`labels`](Self::labels) while it runs.
    pub fn call_sched(
        &self,
        command: &Command,
        sched: &Sched,
        progress: &mut dyn FnMut(Option<&Progress>) -> bool,
        timeout: Duration,
    ) -> Result<Done, MlError> {
        self.call_line(sched_message(command, sched)?, Some(&sched.label), progress, timeout)
    }

    fn call_line(
        &self,
        m: Value,
        label: Option<&Cow<'static, str>>,
        progress: &mut dyn FnMut(Option<&Progress>) -> bool,
        timeout: Duration,
    ) -> Result<Done, MlError> {
        // A long job may run on the second card ([`crate::route`]): there first, and
        // here again when it fails there (out of memory, a crash, silence, no start) unless the
        // caller cancelled it.
        let Some((router, mut ticket)) = self.route(&m, label.map(|l| l.as_ref())) else { return self.call_here(m, label, progress, timeout) };
        if ticket.target() == Target::Primary {
            return self.call_here(m, label, progress, timeout);
        }
        // A split's share on the second: its failure goes back to the split.
        if ticket.lane {
            let r = router.second.call_here(m, label, progress, timeout);
            match r.as_ref().err().and_then(failure_of) {
                Some(f) => router.failed(&ticket, &f),
                None => router.second.check_kernels(&router),
            }
            return r;
        }
        let mut cancelled = false;
        let r = router.second.call_here(
            m.clone(),
            label,
            &mut |p| {
                let go = progress(p);
                cancelled |= !go;
                go
            },
            timeout,
        );
        match r.as_ref().err().and_then(failure_of).filter(|_| !cancelled) {
            Some(f) => {
                router.failed(&ticket, &f);
                ticket.to_primary();
                self.call_here(m, label, progress, timeout)
            }
            None => {
                router.second.check_kernels(&router);
                r
            }
        }
    }

    /// [`call_line`](Self::call_line) on this host's own worker.
    fn call_here(
        &self,
        mut m: Value,
        label: Option<&Cow<'static, str>>,
        progress: &mut dyn FnMut(Option<&Progress>) -> bool,
        timeout: Duration,
    ) -> Result<Done, MlError> {
        let p = self.process()?;
        // A model job (it has a label) hears once that the models run on the CPU.
        if label.is_some()
            && let Some(n) = self.pick.notice(&p)
        {
            progress(Some(&Progress { fraction: -1.0, message: n, ..Progress::default() }));
        }
        let mut on = |v: Option<&Value>| match v {
            Some(v) => match event(v.clone()) {
                Event::Progress(pr) => progress(Some(&pr)),
                _ => true,
            },
            None => progress(None),
        };
        let mut key = None;
        let mut opened = |id: JobId| {
            if let Some(l) = label {
                key = Some((p.pid(), id));
                lock(&self.labels).insert((p.pid(), id), l.clone());
            }
        };
        let _frame = FrameGuard::of(&m);
        let _gpu_job = yield_for(self.seat.is_second(), &mut m); // Hollistic
        let r = p.call_opened(m, &mut opened, &mut on, timeout);
        if let Some(k) = key {
            lock(&self.labels).remove(&k);
        }
        finish(r?)
    }

    /// The labels of the running worker's requests sent with a [`Sched`] that
    /// haven't ended (id order). For the AI queue view.
    pub fn labels(&self) -> Vec<(JobId, String)> {
        let Some(pid) = self.slot.current().map(|p| p.pid()) else { return vec![] };
        let mut v: Vec<(JobId, String)> = lock(&self.labels).iter().filter(|((p, _), _)| *p == pid).map(|((_, id), l)| (*id, l.to_string())).collect();
        v.sort_by_key(|(id, _)| *id);
        v
    }

    /// [`call`](Self::call) without progress, the result decoded as `T`.
    pub fn call_as<T: DeserializeOwned>(&self, command: &Command, timeout: Duration) -> Result<T, MlError> {
        self.call(command, &mut |_| true, timeout)?
            .decode()
            .map_err(|e| MlError::Failed { kind: ErrorKind::Internal, message: format!("unexpected answer from the ML worker: {e}") })
    }

    /// `hello`, waited for (also refreshes [`status`](Self::status)).
    pub fn hello(&self, timeout: Duration) -> Result<HelloReply, MlError> {
        let r: HelloReply = self.call_as(&Command::Hello(hello_params_for(&self.seat)), timeout)?;
        if r.protocol != PROTOCOL {
            let why = format!("the ML worker speaks protocol {} but Hollistic needs {PROTOCOL} (reinstall)", r.protocol);
            // Stopped for a reason the status must show (not "idle"), like a mismatch `status` finds.
            self.slot.fail(why.clone());
            return Err(MlError::Unavailable(why));
        }
        if let Some(p) = self.slot.current() {
            let mut h = lock(&self.hello);
            if h.pid == p.pid() {
                h.reply = Some(r.clone());
                h.error = None;
            }
        }
        Ok(r)
    }

    /// The running worker's `hello` (video memory, loaded models), asked again
    /// at most every `every`, for the AI panel's meter. Never waits, never starts a worker, and
    /// neither the question nor its answer counts as activity (a worker that would stop for
    /// idleness still does). `None` while no worker runs or its first `hello` is pending.
    pub fn vitals(&self, every: Duration) -> Option<HelloReply> {
        let Some(p) = self.slot.current() else {
            // Nothing running (never started, idled out, died): forget the last numbers.
            *lock(&self.vitals) = Vitals::default();
            return None;
        };
        let first = {
            let h = lock(&self.hello);
            h.reply.clone().filter(|_| h.pid == p.pid())?
        };
        let mut v = lock(&self.vitals);
        if v.pid != p.pid() {
            *v = Vitals { pid: p.pid(), reply: Some(first), ..Vitals::default() };
        }
        if let Some((weak, id)) = v.job.clone() {
            // The question holds no strong reference: a worker nobody else uses must still stop.
            let mut finished = true;
            if let Some(jp) = weak.upgrade().filter(|jp| Arc::ptr_eq(jp, &p)) {
                for e in jp.poll(id).into_iter().map(event) {
                    if let Event::Done(d) = e
                        && let Ok(r) = d.decode::<HelloReply>()
                        && r.protocol == PROTOCOL
                    {
                        v.reply = Some(r);
                    }
                }
                finished = !jp.is_pending(id);
                if finished {
                    jp.forget(id);
                }
            }
            if finished {
                v.job = None;
            }
        }
        if v.job.is_none()
            && v.asked.is_none_or(|t| t.elapsed() >= every)
            && let Ok(m) = message(&Command::Hello(hello_params_for(&self.seat)))
        {
            v.asked = Some(Instant::now());
            if let Ok(id) = p.submit_quiet(m) {
                v.job = Some((Arc::downgrade(&p), id));
            }
        }
        v.reply.clone()
    }

    /// Whether worker `p` orders its line by priority class (its `hello` said so).
    fn scheduler_of(&self, p: &JsonLinesProcess) -> Option<bool> {
        self.pump_hello(p);
        let h = lock(&self.hello);
        h.reply.as_ref().filter(|_| h.pid == p.pid()).map(|r| r.scheduler)
    }

    /// The worker's `queue` answer (`None`: none yet) with the host's side: the
    /// labels of the requests in flight, who keeps the worker, and what waits inside Hollistic.
    fn merged_queue(&self, reply: Option<&QueueReply>, unsupported: bool, scheduler: bool) -> effectcraft_render::ai::QueueView {
        crate::queue::view(reply, &self.labels(), unsupported, scheduler, self.keepers(), crate::host::waiting(), crate::process::waiting())
    }

    /// The AI queue view: the running worker's line (`queue`) and what waits in
    /// Hollistic, asked again at most every `every`. Never waits, never starts a worker, and
    /// neither the question nor its answer counts as activity ([`vitals`](Self::vitals)'s way).
    /// `None` while no worker runs or its first `hello` is pending; a worker from before the
    /// command gives `unsupported`.
    fn queue_view_here(&self, every: Duration) -> Option<effectcraft_render::ai::QueueView> {
        let Some(p) = self.slot.current() else {
            // Nothing running (never started, idled out, died): forget the last answer.
            *lock(&self.queue_poll) = QueuePoll::default();
            return None;
        };
        let scheduler = self.scheduler_of(&p)?;
        let mut q = lock(&self.queue_poll);
        if q.pid != p.pid() {
            *q = QueuePoll { pid: p.pid(), ..QueuePoll::default() };
        }
        if let Some((weak, id)) = q.job.clone() {
            // The question holds no strong reference: a worker nobody else uses must still stop.
            let mut finished = true;
            if let Some(jp) = weak.upgrade().filter(|jp| Arc::ptr_eq(jp, &p)) {
                for e in jp.poll(id).into_iter().map(event) {
                    match e {
                        Event::Done(d) => {
                            if let Ok(r) = d.decode::<QueueReply>() {
                                q.reply = Some(r);
                                q.unsupported = false;
                            }
                        }
                        Event::Error(f) if f.kind == ErrorKind::BadRequest => {
                            q.reply = None;
                            q.unsupported = true;
                        }
                        _ => {}
                    }
                }
                finished = !jp.is_pending(id);
                if finished {
                    jp.forget(id);
                }
            }
            if finished {
                q.job = None;
            }
        }
        // (An old worker is not asked again: it keeps answering the same.)
        if q.job.is_none()
            && !q.unsupported
            && q.asked.is_none_or(|t| t.elapsed() >= every)
            && let Ok(m) = message(&Command::Queue(QueueParams {}))
        {
            q.asked = Some(Instant::now());
            if let Ok(id) = p.submit_quiet(m) {
                q.job = Some((Arc::downgrade(&p), id));
            }
        }
        let (reply, unsupported) = (q.reply.clone(), q.unsupported);
        drop(q);
        Some(self.merged_queue(reply.as_ref(), unsupported, scheduler))
    }

    /// [`queue_view`](Self::queue_view) asked now and waited for (at most
    /// `timeout`; the worker answers at once), for the `ai.queue` command. Quiet too, and a
    /// worker that isn't running isn't started: its view is empty (the host's side only).
    fn queue_now_here(&self, timeout: Duration) -> Result<effectcraft_render::ai::QueueView, MlError> {
        let Some(p) = self.slot.current() else { return Ok(self.merged_queue(None, false, false)) };
        let scheduler = self.scheduler_of(&p).unwrap_or(false);
        match self.ask_quiet(&p, &Command::Queue(QueueParams {}), timeout) {
            Ok(done) => {
                let r: QueueReply =
                    done.decode().map_err(|e| MlError::Failed { kind: ErrorKind::Internal, message: format!("unexpected answer from the ML worker: {e}") })?;
                Ok(self.merged_queue(Some(&r), false, scheduler))
            }
            // A worker from before the command: say so instead of failing.
            Err(MlError::Failed { kind: ErrorKind::BadRequest, .. }) => Ok(self.merged_queue(None, true, scheduler)),
            Err(e) => Err(e),
        }
    }

    /// The running worker's video-memory plan and measured cost table (`memory`),
    /// asked again at most every `every`. Never waits, never starts a worker, and neither the
    /// question nor its answer counts as activity ([`vitals`](Self::vitals)'s way). `None` while
    /// no worker runs; a worker from before the command gives `unsupported` (and isn't asked again).
    pub fn memory_view(&self, every: Duration) -> Option<effectcraft_render::ai::MemoryView> {
        let Some(p) = self.slot.current() else {
            *lock(&self.memory_poll) = MemoryPoll::default();
            return None;
        };
        let mut m = lock(&self.memory_poll);
        if m.pid != p.pid() {
            *m = MemoryPoll { pid: p.pid(), ..MemoryPoll::default() };
        }
        if let Some((weak, id)) = m.job.clone() {
            // The question holds no strong reference: a worker nobody else uses must still stop.
            let mut finished = true;
            if let Some(jp) = weak.upgrade().filter(|jp| Arc::ptr_eq(jp, &p)) {
                for e in jp.poll(id).into_iter().map(event) {
                    match e {
                        Event::Done(d) => {
                            if let Ok(r) = d.decode::<MemoryReply>() {
                                m.reply = Some(r);
                                m.unsupported = false;
                            }
                        }
                        Event::Error(f) if f.kind == ErrorKind::BadRequest => {
                            m.reply = None;
                            m.unsupported = true;
                        }
                        _ => {}
                    }
                }
                finished = !jp.is_pending(id);
                if finished {
                    jp.forget(id);
                }
            }
            if finished {
                m.job = None;
            }
        }
        if m.job.is_none()
            && !m.unsupported
            && m.asked.is_none_or(|t| t.elapsed() >= every)
            && let Ok(msg) = message(&Command::Memory(MemoryParams {}))
        {
            m.asked = Some(Instant::now());
            if let Ok(id) = p.submit_quiet(msg) {
                m.job = Some((Arc::downgrade(&p), id));
            }
        }
        Some(crate::queue::memory_view(m.reply.as_ref(), true, m.unsupported))
    }

    /// [`memory_view`](Self::memory_view) asked now and waited for (at most
    /// `timeout`; the worker answers at once), for the `ai.memory` command. Quiet too, and a
    /// worker that isn't running isn't started: its view is empty.
    pub fn memory_now(&self, timeout: Duration) -> Result<effectcraft_render::ai::MemoryView, MlError> {
        let Some(p) = self.slot.current() else { return Ok(crate::queue::memory_view(None, false, false)) };
        match self.ask_quiet(&p, &Command::Memory(MemoryParams {}), timeout) {
            Ok(done) => {
                let r: MemoryReply =
                    done.decode().map_err(|e| MlError::Failed { kind: ErrorKind::Internal, message: format!("unexpected answer from the ML worker: {e}") })?;
                Ok(crate::queue::memory_view(Some(&r), true, false))
            }
            // A worker from before the command: say so instead of failing.
            Err(MlError::Failed { kind: ErrorKind::BadRequest, .. }) => Ok(crate::queue::memory_view(None, true, true)),
            Err(e) => Err(e),
        }
    }

    /// Send `command` to `p` and wait for its answer without counting as activity
    /// (a question about the worker, not work for it). The request is forgotten at the end.
    fn ask_quiet(&self, p: &JsonLinesProcess, command: &Command, timeout: Duration) -> Result<Done, MlError> {
        let id = p.submit_quiet(message(command)?)?;
        let deadline = Instant::now() + timeout;
        loop {
            // Read whether it is still open before polling: an answer that arrives later closes it
            // after queuing its event, so a closed request with nothing polled never answered.
            let open = p.is_pending(id);
            for v in p.poll(id) {
                if event(v.clone()).is_final() {
                    p.forget(id);
                    return finish(v);
                }
            }
            if !open {
                p.forget(id);
                return Err(MlError::Stopped(p.exited().unwrap_or_else(|| "the ML worker stopped".to_string())));
            }
            if Instant::now() >= deadline {
                p.forget(id);
                return Err(MlError::Timeout(format!("the ML worker did not answer {} within {} s", command.name(), timeout.as_secs_f64().round())));
            }
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    /// Unload every model the running worker holds (`unload` without models) and
    /// say which were loaded. A worker that isn't running isn't started: nothing was loaded.
    /// Neither the question nor its answer counts as activity.
    /// Pinned models too (`force`): the user asked for everything to go; the pins
    /// stay recorded and hold again once their models load.
    fn unload_all_here(&self, timeout: Duration) -> Result<Vec<String>, MlError> {
        let Some(p) = self.running_process() else { return Ok(vec![]) };
        let done = self.ask_quiet(&p, &Command::Unload(UnloadParams { models: None, force: true }), timeout)?;
        done.decode::<UnloadReply>()
            .map(|r| r.unloaded)
            .map_err(|e| MlError::Failed { kind: ErrorKind::Internal, message: format!("unexpected answer from the ML worker: {e}") })
    }

    /// The running worker, waiting up to [`UNLOAD_SLOT_WAIT`] for a slot another
    /// caller holds for a moment (a status poll, a request taking the process); `None`: no worker
    /// runs, or one is still starting (it holds nothing yet). `Slot::current` (a `try_lock`) took
    /// a briefly held slot for "no worker": Free GPU Memory then said "No model was loaded" and
    /// a Cancel was dropped.
    fn running_process(&self) -> Option<Arc<JsonLinesProcess>> {
        let t0 = Instant::now();
        loop {
            match self.slot.try_current() {
                Ok(p) => return p,
                Err(()) if t0.elapsed() >= UNLOAD_SLOT_WAIT => return None,
                Err(()) => std::thread::sleep(Duration::from_millis(10)),
            }
        }
    }

    /// Unload `models` from the running worker unless pinned (not forced), and say which
    /// went. A worker that isn't running isn't started (nothing is loaded there), and the question
    /// is no activity: an idle unload no longer starts a worker, with its CUDA context, just to
    /// unload from it and keep it for another idle period.
    /// A slot held for a moment (a status poll, a request taking the process)
    /// is waited for briefly ([`UNLOAD_SLOT_WAIT`]): a skipped unload left the models in a worker
    /// kept loaded for the session. Past that a worker is starting, which holds none of them.
    fn unload_models_here(&self, models: Vec<String>, timeout: Duration) -> Result<Vec<String>, MlError> {
        let Some(p) = self.running_process() else { return Ok(vec![]) };
        let done = self.ask_quiet(&p, &Command::Unload(UnloadParams { models: Some(models), force: false }), timeout)?;
        done.decode::<UnloadReply>()
            .map(|r| r.unloaded)
            .map_err(|e| MlError::Failed { kind: ErrorKind::Internal, message: format!("unexpected answer from the ML worker: {e}") })
    }

    /// Ask the running worker to stop job `id` (the job's owner then sees
    /// `cancelled`, or its result if it finished first). `false`: no worker runs.
    fn cancel_job_here(&self, id: JobId) -> bool {
        match self.running_process() {
            Some(p) => {
                p.cancel(id);
                true
            }
            None => false,
        }
    }

    /// Keep the worker (and its loaded models) while `keep` is on (Speech Studio's preload).
    /// One [`KeepGuard`]-like token of its own: a guard someone else holds keeps
    /// the worker after `keep(false)`.
    pub fn keep(&self, keep: bool) {
        self.change_keepers(|k| {
            if keep {
                k.held.insert(LEGACY_KEEP, LEGACY_REASON.into());
            } else {
                k.held.remove(&LEGACY_KEEP);
            }
        });
        // And the second card's worker (a feature's requests may run there).
        if let Some(s) = self.second_host() {
            s.keep(keep);
        }
    }

    /// Keep the worker and its models loaded until the guard drops (`reason`
    /// shows in [`keepers`](Self::keepers)).
    pub fn keep_guard(self: &Arc<Self>, reason: impl Into<Cow<'static, str>>) -> KeepGuard {
        let reason = reason.into();
        let reason_copy = reason.clone();
        let mut token = LEGACY_KEEP;
        self.change_keepers(|k| {
            k.last += 1;
            token = k.last;
            k.held.insert(token, reason);
        });
        // Mirrored on the second card's host.
        let mirror = self.second_host().map(|s| Box::new(s.keep_guard(reason_copy)));
        KeepGuard { host: Arc::downgrade(self), token, mirror }
    }

    /// Keep `models` loaded in the worker while the guard is held (`reason` names
    /// the feature: "Speech Studio", "Auto Captions", "AI frames"). See [`PinGuard`]. The worker
    /// refuses pins that would pass half its budget (it logs them; [`Self::memory_view`] lists
    /// what it pinned). An older worker ignores pins.
    pub fn pin_guard(self: &Arc<Self>, models: impl IntoIterator<Item = impl Into<String>>, reason: impl Into<String>) -> PinGuard {
        let reason: String = reason.into();
        let mut list: Vec<String> = Vec::new();
        for m in models.into_iter().map(Into::into) {
            let m = m.trim().to_string();
            if !m.is_empty() && !list.contains(&m) {
                list.push(m);
            }
        }
        let mut pins = lock(&self.pins);
        let mut fresh = Vec::new();
        for m in &list {
            let n = pins.held.entry((m.clone(), reason.clone())).or_insert(0);
            *n = n.saturating_add(1);
            if *n == 1 {
                fresh.push(m.clone());
            }
        }
        if !fresh.is_empty() {
            self.send_pins(&mut pins, &Command::Pin(PinParams { models: fresh, reason: reason.clone() }));
        }
        drop(pins);
        // Mirrored on the second card's host (a pinned voice is kept where it loads).
        let mirror = self.second_host().map(|s| Box::new(s.pin_guard(list.clone(), reason.clone())));
        PinGuard { host: Arc::downgrade(self), models: list, reason, mirror }
    }

    /// A [`PinGuard`] dropped: the pairs no other guard holds are unpinned.
    fn release_pins(&self, models: &[String], reason: &str) {
        let mut pins = lock(&self.pins);
        let mut gone = Vec::new();
        for m in models {
            let key = (m.clone(), reason.to_string());
            if let Some(n) = pins.held.get_mut(&key) {
                *n = n.saturating_sub(1);
                if *n == 0 {
                    pins.held.remove(&key);
                    gone.push(m.clone());
                }
            }
        }
        if !gone.is_empty() {
            self.send_pins(&mut pins, &Command::Unpin(UnpinParams { models: Some(gone), reason: Some(reason.to_string()) }));
        }
    }

    /// Tell the running worker about a pin change, quietly (pins are no
    /// activity) and without waiting. A worker not reached (none runs, or its slot was busy)
    /// gets every pin from [`Self::sync_pins`] the next time a request needs it.
    fn send_pins(&self, pins: &mut Pins, cmd: &Command) {
        match self.slot.current() {
            Some(p) if pins.synced == p.pid() => {
                if fire_quiet(&p, cmd).is_err() {
                    pins.dirty = true;
                }
            }
            // Started, but not synced yet: the sync sends this change with the rest.
            Some(_) => {}
            None => pins.dirty = true,
        }
    }

    /// Send worker `p` every live pin when it hasn't had them (a new worker), or
    /// when a change didn't reach it (it drops its pins first).
    fn sync_pins(&self, p: &JsonLinesProcess) {
        let mut pins = lock(&self.pins);
        if pins.synced == p.pid() && !pins.dirty {
            return;
        }
        let mut ok = true;
        if pins.synced == p.pid() {
            ok &= fire_quiet(p, &Command::Unpin(UnpinParams::default())).is_ok();
        }
        for (reason, models) in pins.by_reason() {
            ok &= fire_quiet(p, &Command::Pin(PinParams { models, reason })).is_ok();
        }
        pins.synced = p.pid();
        pins.dirty = !ok;
    }

    /// The pins features hold now, by model: (model, the reasons pinning it).
    /// What the worker accepted is in [`Self::memory_view`].
    pub fn pins(&self) -> Vec<(String, Vec<String>)> {
        let pins = lock(&self.pins);
        let mut out: Vec<(String, Vec<String>)> = Vec::new();
        for (model, reason) in pins.held.keys() {
            match out.last_mut() {
                Some((m, reasons)) if m == model => reasons.push(reason.clone()),
                _ => out.push((model.clone(), vec![reason.clone()])),
            }
        }
        out
    }

    /// Load `models` in the worker ahead of time, at the `prefetch` class (after
    /// every viewer, export and user job queued), each as its own command would load it; nothing
    /// used in the last minute or pinned is unloaded for it. `label` names it in the AI queue.
    /// The reply ([`effectcraft_ml_protocol::PreloadReply`]) says what loaded, what already was and
    /// what failed (an older worker answers `bad_request`).
    pub fn preload(&self, models: Vec<String>, label: impl Into<Cow<'static, str>>) -> Result<MlJob, MlError> {
        self.submit_sched(&Command::Preload(PreloadParams { models }), &Sched::prefetch(label))
    }

    /// Why the worker is kept loaded (one reason per holder; empty: it isn't).
    pub fn keepers(&self) -> Vec<String> {
        lock(&self.keepers).held.values().map(|r| r.to_string()).collect()
    }

    /// Change who keeps the worker; when that turns the keep on or off, the slot's
    /// idle stop and the running worker's idle unload follow (a worker started later gets
    /// `keep` from [`Self::ensure_hello`]).
    fn change_keepers(&self, change: impl FnOnce(&mut Keepers)) {
        let mut k = lock(&self.keepers);
        let before = !k.held.is_empty();
        change(&mut k);
        let keep = !k.held.is_empty();
        if keep == before {
            return;
        }
        self.slot.set_keep(keep);
        // A slot busy for a moment (another caller in `Slot::get`, or a start)
        // doesn't lose the change: the next request or status poll sends it (`sync_keep`).
        match self.slot.try_current() {
            Ok(Some(p)) => {
                if let Ok(m) = message(&Command::Keep(KeepParams { keep }))
                    && let Ok(id) = p.submit(m)
                {
                    p.forget(id);
                }
            }
            Ok(None) => {}
            Err(()) => k.dirty = true,
        }
    }

    /// Stop the worker now (frees its video memory; the next request starts it again).
    pub fn stop(&self) {
        self.slot.stop();
        // And the second card's worker.
        if let Some(s) = self.second_host() {
            s.stop();
        }
    }

    /// The runtime check plus the running worker's device and versions.
    pub fn report(&self) -> RuntimeReport {
        let mut r = self.runtime.check();
        // The build that runs (the sm_75 one on a Turing card), as `status`
        // names it; the DLL walks below stay on the located exe (both builds import the same).
        r.worker = self.pick.running().map(Ok).unwrap_or_else(|| self.exe.clone());
        r.missing_dlls = match &self.exe {
            Ok(exe) => missing_dlls(exe, &self.runtime).unwrap_or_else(|e| vec![format!("(unreadable: {e})")]),
            Err(_) => vec![],
        };
        // And what the ONNX Runtime DLLs lack (the VC++ runtime).
        r.ort_missing = match &self.exe {
            Ok(exe) => missing_ort_dlls(exe, &self.runtime),
            Err(_) => vec![],
        };
        // The delay-loaded CUDA DLLs that are missing (the models run on the CPU).
        r.cpu_only = match &self.exe {
            Ok(exe) => missing_delay_dlls(exe, &self.runtime).unwrap_or_default(),
            Err(_) => vec![],
        };
        if let Some(h) = self.status().hello {
            r.device = Some(h.device.clone());
            r.versions = Some(h.versions.clone());
        }
        r
    }

    /// The folder this app and the worker exchange files in (`%TEMP%\effectcraft-frames-<pid>`),
    /// created on first use. nothing removed these folders (a process that
    /// exits or crashes leaves its frame files: tens of megabytes at 1080p, over a hundred at
    /// 4K), so the first use also removes the folders of processes that are gone
    /// ([`scratch::sweep`]).
    pub fn scratch_dir(&self) -> Result<PathBuf, String> {
        scratch::dir(&std::env::temp_dir(), std::process::id())
    }
}

/// The exchange folders (`effectcraft-frames-<pid>`) and their cleanup: each
/// process holds a lock file open in its own folder while it runs, and its first use removes
/// the folders whose lock nobody holds (their process exited or crashed).
pub(crate) mod scratch {
    use std::fs::File;
    use std::path::{Path, PathBuf};
    use std::sync::Mutex;
    use std::time::{Duration, SystemTime};

    use super::lock;

    const PREFIX: &str = "effectcraft-frames-";
    const LOCK: &str = ".alive";
    /// A folder without a lock file (made by a build before it) is removed when none of its files
    /// was written for this long.
    pub(crate) const UNLOCKED_AGE: Duration = Duration::from_secs(24 * 3600);

    /// This process's folder and its lock file, held open while the process runs.
    static HELD: Mutex<Option<(PathBuf, File)>> = Mutex::new(None);

    /// `<temp>/effectcraft-frames-<pid>`, not created.
    pub(crate) fn path(temp: &Path, pid: u32) -> PathBuf {
        temp.join(format!("{PREFIX}{pid}"))
    }

    /// `<temp>/effectcraft-frames-<pid>`, created; the first call also locks it and sweeps the
    /// others (on a thread of its own).
    pub(crate) fn dir(temp: &Path, pid: u32) -> Result<PathBuf, String> {
        let d = temp.join(format!("{PREFIX}{pid}"));
        std::fs::create_dir_all(&d).map_err(|e| format!("{}: {e}", d.display()))?;
        let mut held = lock(&HELD);
        if held.as_ref().is_none_or(|(p, _)| *p != d) {
            match hold(&d) {
                Ok(f) => {
                    *held = Some((d.clone(), f));
                    let (temp, keep) = (temp.to_path_buf(), d.clone());
                    let spawned = std::thread::Builder::new().name("scratch-sweep".into()).spawn(move || {
                        for gone in sweep(&temp, &keep) {
                            log::info!("removed the exchange folder of a process that is gone: {}", gone.display());
                        }
                    });
                    if let Err(e) = spawned {
                        log::warn!("could not start the exchange folder sweep: {e}");
                    }
                }
                Err(e) => log::warn!("{}: {e} (the folder is not locked; another process may remove it)", d.join(LOCK).display()),
            }
        }
        Ok(d)
    }

    /// Open `dir`'s lock file so that no other process can delete it while this one runs.
    pub(crate) fn hold(dir: &Path) -> std::io::Result<File> {
        let mut o = std::fs::OpenOptions::new();
        o.write(true).create(true);
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            /// `FILE_SHARE_READ`: others may read it but not delete it.
            const SHARE_READ: u32 = 1;
            o.share_mode(SHARE_READ);
        }
        o.open(dir.join(LOCK))
    }

    /// Remove the exchange folders in `temp` (except `keep`) whose process is gone: their lock
    /// file can be deleted (a running process holds it open without delete sharing), or they have
    /// none and no file in them was written for [`UNLOCKED_AGE`]. Returns the folders removed.
    /// Windows only: elsewhere an open file can be deleted, so the lock proves nothing.
    pub(crate) fn sweep(temp: &Path, keep: &Path) -> Vec<PathBuf> {
        if !cfg!(windows) {
            return vec![];
        }
        let Ok(entries) = std::fs::read_dir(temp) else { return vec![] };
        let mut removed = vec![];
        for e in entries.flatten() {
            let p = e.path();
            let ours =
                e.file_name().to_str().and_then(|n| n.strip_prefix(PREFIX)).is_some_and(|pid| !pid.is_empty() && pid.bytes().all(|b| b.is_ascii_digit()));
            if !ours || p == keep || !p.is_dir() {
                continue;
            }
            let gone = match std::fs::remove_file(p.join(LOCK)) {
                Ok(()) => true,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => idle_for(&p).is_some_and(|age| age >= UNLOCKED_AGE),
                Err(_) => false,
            };
            if gone && std::fs::remove_dir_all(&p).is_ok() {
                removed.push(p);
            }
        }
        removed
    }

    /// How long since a file in `dir` was last written (the folder's own time when it is empty).
    fn idle_for(dir: &Path) -> Option<Duration> {
        let newest = std::fs::read_dir(dir).ok()?.flatten().filter_map(|e| e.metadata().ok()?.modified().ok()).max();
        let t = match newest {
            Some(t) => t,
            None => std::fs::metadata(dir).ok()?.modified().ok()?,
        };
        SystemTime::now().duration_since(t).ok()
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use effectcraft_ml_protocol::{CheckParams, CheckReply, Params};
    use std::sync::OnceLock;

    use crate::proc::tests::{alive, wait_dead};
    use crate::runtime::Source;

    const T: Duration = Duration::from_secs(60);

    /// The worker's pools follow the emulated cores (unset: no variable).
    #[test]
    fn an_emulated_machine_sizes_the_workers_pools() {
        use effectcraft_ml_protocol::emulate::Emulation;
        let spec = || crate::proc::Spec::new("w", "w.exe", "w.log");
        let rayon = |s: &crate::proc::Spec| s.env.iter().find(|(k, _)| k == "RAYON_NUM_THREADS").map(|(_, v)| v.to_string_lossy().into_owned());
        let twelve = Emulation::parse("cores=12").unwrap();
        let auto = Allowance::default();
        assert_eq!(rayon(&with_emulated_threads(spec(), &auto, &Emulation::default(), false)), None, "unset: nothing added");
        assert_eq!(rayon(&with_emulated_threads(spec(), &auto, &twelve, false)), Some("12".into()));
        assert_eq!(rayon(&with_emulated_threads(spec(), &auto, &twelve, true)), None, "the user's RAYON_NUM_THREADS wins");
        let limited = Allowance { cpu_threads: Some(6), ..Allowance::default() };
        assert_eq!(rayon(&with_emulated_threads(with_allowance_env(spec(), &limited), &limited, &twelve, false)), Some("6".into()), "the allowance wins");
    }

    /// 12 threads or fewer: Below Normal and rayon two short; 16: untouched.
    #[test]
    fn a_small_machines_worker_yields_to_playback() {
        let spec = || crate::proc::Spec::new("w", "w.exe", "w.log");
        let rayon = |s: &crate::proc::Spec| s.env.iter().find(|(k, _)| k == "RAYON_NUM_THREADS").map(|(_, v)| v.to_string_lossy().into_owned());
        let auto = Allowance::default();
        let big = with_low_end_cpu(spec(), &auto, 16, false);
        assert!(!big.below_normal && rayon(&big).is_none(), "16 threads: today's");
        let twelve = with_low_end_cpu(spec(), &auto, 12, false);
        assert!(twelve.below_normal);
        assert_eq!(rayon(&twelve), Some("10".into()));
        assert_eq!(rayon(&with_low_end_cpu(spec(), &auto, 8, false)), Some("6".into()));
        let user = with_low_end_cpu(spec(), &auto, 12, true);
        assert!(user.below_normal && rayon(&user).is_none(), "the user's RAYON_NUM_THREADS wins");
        let limited = Allowance { cpu_threads: Some(4), ..Allowance::default() };
        assert_eq!(rayon(&with_low_end_cpu(with_allowance_env(spec(), &limited), &limited, 12, false)), Some("4".into()), "the allowance wins");
        assert_eq!(crate::proc::creation_flags(false), 0x0800_0000);
        assert_eq!(crate::proc::creation_flags(true), 0x0800_4000);
    }

    /// The CPU worker, built on demand (a no-op when fresh), or `EFFECTCRAFT_ML_WORKER`.
    pub(crate) fn worker_exe() -> PathBuf {
        static EXE: OnceLock<PathBuf> = OnceLock::new();
        EXE.get_or_init(|| {
            if let Some(p) = non_empty(std::env::var_os("EFFECTCRAFT_ML_WORKER")) {
                return PathBuf::from(p);
            }
            let me = std::env::current_exe().unwrap();
            let mut cmd = std::process::Command::new(env!("CARGO"));
            cmd.args(["build", "-p", "effectcraft-ml-worker"]);
            // In this test's profile (`<target>/<profile>/deps/<test>.exe`: release, the
            // regress gate's `gate`…), so `locate_exe` finds it beside the test.
            if let Some(profile) = me.parent().and_then(Path::parent).and_then(Path::file_name).and_then(|n| n.to_str()).filter(|n| *n != "debug") {
                cmd.args(["--profile", profile]);
            }
            assert!(cmd.current_dir(env!("CARGO_MANIFEST_DIR")).status().unwrap().success(), "building the worker failed");
            locate_exe().unwrap()
        })
        .clone()
    }

    pub(crate) fn scratch(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("effectcraft-worker-test-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(d.join("models")).unwrap();
        d
    }

    /// This machine's ONNX Runtime folder (`%APPDATA%\Hollistic\runtime.json`), when installed.
    pub(crate) fn user_ort_dir() -> Option<PathBuf> {
        let config = std::env::var_os("APPDATA").map(|a| PathBuf::from(a).join("Hollistic"))?;
        Runtime::locate(Some(&config)).ort_dir.filter(|d| d.join("onnxruntime.dll").is_file())
    }

    pub(crate) fn runtime(dir: &Path, idle: u64) -> Runtime {
        Runtime { source: Source::None, models_dir: Some(dir.join("models")), idle_secs: idle, logs_dir: dir.join("logs"), ..Runtime::default() }
    }

    fn wait_for(what: &str, mut f: impl FnMut() -> bool) {
        let deadline = Instant::now() + T;
        while !f() {
            assert!(Instant::now() < deadline, "timed out waiting for {what}");
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    #[test]
    fn the_cpu_worker_starts_answers_idles_out_and_restarts() {
        let d = scratch("cycle");
        let host = MlHost::new(runtime(&d, 1), Ok(worker_exe()));
        assert_eq!(host.status().state, WorkerState::Idle);
        let hello = host.hello(T).unwrap();
        assert_eq!(hello.protocol, PROTOCOL);
        assert_eq!(hello.device, "cpu");
        assert!(!hello.cuda_build);
        let st = host.status();
        assert_eq!(st.state, WorkerState::Ready, "{st:?}");
        assert!(st.summary().contains("ready · cpu"), "{}", st.summary());
        let pid = st.pid.unwrap();
        // Async from the "UI": submit, poll, done.
        let mut job = host.submit(&Command::Check(CheckParams::default())).unwrap();
        let mut events = vec![];
        wait_for("check", || {
            events.extend(job.poll());
            job.is_finished()
        });
        let Some(Event::Done(done)) = events.last() else { panic!("{events:?}") };
        let check: CheckReply = done.decode().unwrap();
        assert_eq!(check.device, "cpu");
        // A command this worker doesn't implement yet: bad_request, through both paths.
        let e = host.call(&Command::Moblur(Params::default()), &mut |_| true, T).unwrap_err();
        assert_eq!(e.kind(), ErrorKind::BadRequest, "{e}");
        // Keep holds the worker past the idle time.
        host.keep(true);
        std::thread::sleep(Duration::from_millis(2500));
        assert_eq!(host.status().pid, Some(pid));
        host.keep(false);
        // Idle: the worker stops (the slot's check runs every 250 ms)...
        wait_for("the idle stop", || host.status().pid.is_none());
        assert!(wait_dead(pid));
        assert_eq!(host.status().state, WorkerState::Idle);
        // ...and the next request starts a new one. kept while `alive` looks (a
        // `tasklist` takes seconds on a loaded machine, past the 1 s idle: the new worker had
        // idled out before it was seen).
        host.keep(true);
        let again = host.hello(T).unwrap();
        assert_ne!(again.pid, pid);
        assert!(alive(again.pid));
        host.keep(false);
        host.stop();
        assert!(wait_dead(again.pid));
        assert!(d.join("logs").join("ml-worker.log").is_file(), "the worker writes its log next to the stderr log");
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A keep guard dropped while a new worker is told it is kept (after its
    /// `hello`, before the `keep`) leaves the worker unkept: the drop's `keep: false` follows.
    #[test]
    fn a_guard_dropped_between_hello_and_keep_leaves_the_worker_unkept() {
        let d = scratch("keep-race");
        let host = Arc::new(MlHost::new(runtime(&d, 60), Ok(worker_exe())));
        let guard = Arc::new(Mutex::new(Some(host.keep_guard("test"))));
        let dropper: Arc<Mutex<Option<std::thread::JoinHandle<()>>>> = Arc::default();
        {
            let (guard, dropper) = (guard.clone(), dropper.clone());
            KEEP_HOOK.with(|h| {
                *h.borrow_mut() = Some(Box::new(move || {
                    // The last keeper lets go on another thread right in the window.
                    let t = std::thread::spawn(move || drop(guard.lock().unwrap().take()));
                    std::thread::sleep(Duration::from_millis(300));
                    *dropper.lock().unwrap() = Some(t);
                }))
            });
        }
        let first = host.hello(T).unwrap();
        assert!(KEEP_HOOK.with(|h| h.borrow().is_none()), "the hook ran");
        dropper.lock().unwrap().take().unwrap().join().unwrap();
        assert!(host.keepers().is_empty());
        let again = host.hello(T).unwrap();
        assert_eq!(again.pid, first.pid, "the same worker");
        assert!(!again.keep, "no keeper left: the worker isn't kept");
        host.stop();
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A keep change made while the slot is busy for a moment reaches the running
    /// worker with the next status poll.
    #[test]
    fn a_keep_change_while_the_slot_is_busy_is_sent_later() {
        let d = scratch("keep-busy");
        let host = Arc::new(MlHost::new(runtime(&d, 60), Ok(worker_exe())));
        let first = host.hello(T).unwrap();
        assert!(!first.keep);
        let guard = {
            // Another caller holds the slot (as `Slot::get` does while it checks the process).
            let _busy = lock(&host.slot.inner_for_tests().cur);
            host.keep_guard("test")
        };
        assert!(lock(&host.keepers).dirty, "the change waits");
        let _ = host.status();
        assert!(!lock(&host.keepers).dirty);
        assert!(host.hello(T).unwrap().keep, "the worker is kept");
        drop(guard);
        assert!(!host.hello(T).unwrap().keep);
        host.stop();
        let _ = std::fs::remove_dir_all(&d);
    }

    /// The panel's meter asks the running worker for its `hello` without
    /// starting one, and the questions are not activity: a worker that would idle out still does.
    #[test]
    fn vitals_poll_a_running_worker_without_keeping_it_alive() {
        let d = scratch("vitals");
        let host = MlHost::new(runtime(&d, 1), Ok(worker_exe()));
        assert!(host.vitals(Duration::ZERO).is_none(), "no worker running: nothing asked, none started");
        assert_eq!(host.status().state, WorkerState::Idle, "asking must not start the worker");
        let hello = host.hello(T).unwrap();
        host.status();
        let first = host.vitals(Duration::ZERO).expect("a running worker answers from its first hello");
        assert_eq!(first.pid, hello.pid);
        // Poll for longer than the idle time: the worker stops all the same.
        let deadline = Instant::now() + T;
        while host.status().pid.is_some() {
            assert!(Instant::now() < deadline, "polling kept the worker from idling out");
            host.vitals(Duration::from_millis(20));
            std::thread::sleep(Duration::from_millis(30));
        }
        assert!(wait_dead(hello.pid));
        assert!(host.vitals(Duration::ZERO).is_none());
        // While it is alive the numbers move: a loaded-models change shows up in a later answer.
        let again = host.hello(T).unwrap();
        host.status();
        let mut seen = None;
        let deadline = Instant::now() + Duration::from_secs(20);
        while seen.is_none() && Instant::now() < deadline {
            seen = host.vitals(Duration::ZERO).filter(|v| v.pid == again.pid);
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(seen.is_some());
        host.stop();
        let _ = std::fs::remove_dir_all(&d);
    }

    /// `status` (every UI frame) reads the DLL probe's last answer and
    /// refreshes a stale one on a thread of its own.
    #[test]
    fn status_refreshes_a_stale_probe_off_the_calling_thread() {
        let d = scratch("probe");
        let host = MlHost::new(runtime(&d, 0), Ok(worker_exe()));
        host.status();
        let old = Instant::now().checked_sub(PROBE_TTL * 4).unwrap_or_else(Instant::now);
        *lock(&host.probe) = Some((old, Some("AI runtime: stale answer".into())));
        let st = host.status();
        assert!(matches!(&st.state, WorkerState::Unavailable(m) if m == "AI runtime: stale answer"), "the stale answer is returned at once: {st:?}");
        wait_for("the refresh", || lock(&host.probe).as_ref().is_some_and(|(at, _)| *at > old) && !host.probing.load(Ordering::SeqCst));
        assert_eq!(host.status().state, WorkerState::Idle, "the refreshed probe finds the worker startable");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_worker_refused_for_its_protocol_shows_the_mismatch_not_idle() {
        let d = scratch("mismatch");
        let rt = runtime(&d, 0);
        // A host whose "worker" says `ready` with protocol 99 (the proc tests' fake child).
        let slot = Slot::new(Duration::ZERO, || JsonLinesProcess::spawn(crate::proc::tests::fake("badproto", "mlhost-mismatch").protocol(PROTOCOL)));
        let host = MlHost {
            runtime: rt,
            exe: Ok(worker_exe()),
            slot,
            hello: Mutex::new(Hello::default()),
            start_error: Arc::default(),
            probe: Arc::default(),
            probing: Arc::default(),
            vitals: Mutex::default(),
            keepers: Mutex::default(),
            labels: Arc::default(),
            queue_poll: Mutex::default(),
            memory_poll: Mutex::default(),
            pins: Mutex::default(),
            ai_memory_sent: Mutex::default(),
            pick: Arc::default(),
            me: OnceLock::new(),
            seat: Arc::default(),
            router: OnceLock::new(),
            last_kernels: Mutex::default(),
            cpu: Arc::default(),
        };
        assert_eq!(host.status().state, WorkerState::Idle);
        let p = host.slot.get().unwrap();
        wait_for("the mismatch", || p.exited().is_some());
        let st = host.status();
        let WorkerState::Failed(why) = &st.state else { panic!("{st:?}") };
        assert!(why.contains("protocol 99") && why.contains(&format!("protocol {PROTOCOL}")), "{why}");
        assert!(st.summary().contains("protocol 99"), "{}", st.summary());
        // Stopping on purpose forgets it.
        host.stop();
        assert_eq!(host.status().state, WorkerState::Idle);
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A host whose "worker" is the proc tests' fake child in `mode`.
    fn fake_host(mode: &'static str, name: &'static str, d: &Path) -> MlHost {
        fake_host_env(mode, name, d, vec![])
    }

    /// [`fake_host`] with environment variables for the fake child.
    pub(crate) fn fake_host_env(mode: &'static str, name: &'static str, d: &Path, env: Vec<(&'static str, String)>) -> MlHost {
        let slot = Slot::new(Duration::ZERO, move || {
            let spec = env.iter().fold(crate::proc::tests::fake(mode, name), |s, (k, v)| s.env(*k, v.clone()));
            JsonLinesProcess::spawn(spec.protocol(PROTOCOL))
        });
        MlHost {
            runtime: runtime(d, 0),
            exe: Ok(worker_exe()),
            slot,
            hello: Mutex::new(Hello::default()),
            start_error: Arc::default(),
            probe: Arc::default(),
            probing: Arc::default(),
            vitals: Mutex::default(),
            keepers: Mutex::default(),
            labels: Arc::default(),
            queue_poll: Mutex::default(),
            memory_poll: Mutex::default(),
            pins: Mutex::default(),
            ai_memory_sent: Mutex::default(),
            pick: Arc::default(),
            me: OnceLock::new(),
            seat: Arc::default(),
            router: OnceLock::new(),
            last_kernels: Mutex::default(),
            cpu: Arc::default(),
        }
    }

    /// A shared host whose worker starts through `pick` with `start` (the
    /// worker_pick tests' rigs).
    pub(crate) fn picking_host(
        d: &Path,
        exe: PathBuf,
        pick: Arc<Picker>,
        start: impl Fn() -> Result<JsonLinesProcess, String> + Send + Sync + 'static,
    ) -> Arc<MlHost> {
        MlHost::shared(MlHost { exe: Ok(exe), slot: Slot::new(Duration::ZERO, start), pick, ..fake_host("plain", "mlhost-picking", d) })
    }

    /// The Auto model choice's budget follows the AI Memory setting
    /// without restarting the worker.
    #[test]
    fn the_ai_budget_follows_a_changed_ai_memory_setting() {
        let d = scratch("ai-memory-budget");
        let host = fake_host("mlprofile", "mlhost-ai-memory-budget", &d);
        effectcraft_render::ai::set_ai_memory("automatic");
        host.process().unwrap();
        wait_for("the first profile", || {
            host.status();
            host.profile_budget().is_some()
        });
        assert_eq!(host.profile_budget(), Some(9_000_000_000));
        effectcraft_render::ai::set_ai_memory("conservative");
        wait_for("the new budget", || {
            host.status();
            host.profile_budget() == Some(6_000_000_000)
        });
        assert_eq!(host.status().hello.and_then(|h| h.profile).map(|p| p.setting).as_deref(), Some("conservative"));
        effectcraft_render::ai::set_ai_memory("automatic");
        // The hardware allowance reaches the running worker the same way.
        use effectcraft_render::ai::{WorkerAllowance, set_worker_allowance};
        set_worker_allowance(WorkerAllowance {
            vram: Some(7_000_000_000),
            editor_vram: Some(2_000_000_000),
            gpu_percent: Some(50),
            ..WorkerAllowance::default()
        });
        let hello = hello_params().allowance.unwrap_or_default();
        assert_eq!((hello.vram, hello.editor_vram, hello.gpu_percent, hello.cpu_threads), (Some(7_000_000_000), Some(2_000_000_000), Some(50), None));
        wait_for("the allowance's budget", || {
            host.status();
            host.profile_budget() == Some(5_000_000_000)
        });
        set_worker_allowance(WorkerAllowance::default());
        wait_for("Automatic again", || {
            host.status();
            host.profile_budget() == Some(9_000_000_000)
        });
        assert_eq!(hello_params().allowance, Some(Allowance::default()), "Automatic: an empty allowance");
        host.stop();
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_worker_whose_hello_speaks_another_protocol_shows_the_mismatch_not_idle() {
        // Polled by `status` (the UI's path).
        let d = scratch("hello-mismatch-status");
        let host = fake_host("hello99", "mlhost-hello99-status", &d);
        host.process().unwrap();
        wait_for("the mismatch", || matches!(host.status().state, WorkerState::Failed(_)));
        let st = host.status();
        let WorkerState::Failed(why) = &st.state else { panic!("{st:?}") };
        assert!(why.contains("protocol 99") && why.contains(&format!("needs {PROTOCOL}")), "{why}");
        assert_eq!(st.pid, None, "the refused worker is stopped");
        host.stop();
        assert_eq!(host.status().state, WorkerState::Idle);
        // Waited for by `hello` (what a caller on a worker thread does): the same answer.
        let host = fake_host("hello99", "mlhost-hello99-call", &d);
        let e = host.hello(T).unwrap_err();
        assert!(e.to_string().contains("protocol 99"), "{e}");
        let st = host.status();
        let WorkerState::Failed(why) = &st.state else { panic!("a refused worker must not read as idle: {st:?}") };
        assert!(why.contains("protocol 99"), "{why}");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_dropped_job_is_cancelled_and_a_dead_worker_ends_open_jobs() {
        let d = scratch("dead");
        let host = MlHost::new(runtime(&d, 0), Ok(worker_exe()));
        let h = host.hello(T).unwrap();
        let job = host.submit(&Command::Check(CheckParams::default())).unwrap();
        drop(job);
        let mut job = host.submit(&Command::Check(CheckParams { verify: true, ..CheckParams::default() })).unwrap();
        // Kill the worker under the job: it ends with an internal error, not silence.
        host.slot.current().unwrap().kill();
        let mut events = vec![];
        wait_for("the job's end", || {
            events.extend(job.poll());
            job.is_finished()
        });
        assert!(events.last().is_some_and(Event::is_final), "{events:?}");
        assert!(wait_dead(h.pid));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_missing_worker_is_unavailable() {
        let d = scratch("noexe");
        let host = MlHost::new(runtime(&d, 1), Err("the ML worker (effectcraft-ml-worker.exe) isn't installed next to Hollistic".into()));
        let st = host.status();
        assert!(matches!(&st.state, WorkerState::Unavailable(m) if m.starts_with("AI runtime:") && m.contains("isn't installed")), "{st:?}");
        assert!(matches!(host.submit(&Command::Hello(HelloParams::default())), Err(MlError::Unavailable(_))));
        assert!(matches!(host.call(&Command::Hello(HelloParams::default()), &mut |_| true, T), Err(MlError::Unavailable(_))));
        let missing = locate_exe_with(&|k| (k == "EFFECTCRAFT_ML_WORKER").then(|| d.join("nope.exe").into_os_string()), None);
        assert!(missing.is_err_and(|e| e.contains("nope.exe")));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn the_test_build_finds_the_worker_in_the_target_folder() {
        let exe = worker_exe();
        let me = std::env::current_exe().unwrap();
        assert_eq!(locate_exe_with(&|_| None, Some(&me)).unwrap(), exe);
        // The CPU build imports only system DLLs.
        assert_eq!(missing_dlls(&exe, &Runtime::default()).unwrap(), Vec::<String>::new());
    }

    /// A delay-loaded DLL that is missing doesn't stop the start (it isn't in
    /// [`missing_dlls`]): the worker starts on the CPU and the host says why before it runs. The
    /// exe is a copy of shell32 (it delay-loads DLLs) with one delay-load entry renamed.
    #[cfg(windows)]
    #[test]
    fn a_missing_delay_loaded_dll_means_the_cpu_not_unavailable() {
        let d = scratch("delay");
        let exe = d.join("bin").join(exe_file_name());
        crate::pe::tests_support::delay_import_renamed(&exe, b"cuzzmiss.dll");
        let rt = Runtime { root: Some(d.clone()), ..runtime(&d, 1) };
        assert_eq!(missing_dlls(&exe, &rt).unwrap(), Vec::<String>::new(), "the start check passes");
        assert_eq!(missing_delay_dlls(&exe, &rt).unwrap(), ["cuzzmiss.dll"]);
        let why = cpu_start_reason(&exe, &rt).unwrap();
        assert_eq!(why, "the graphics card's AI files are missing (cuzzmiss.dll): get the AI libraries again in Help ▸ AI Add-ons");
        let host = MlHost::new(rt, Ok(exe.clone()));
        assert_eq!(host.status().state, WorkerState::Idle, "not Unavailable");
        assert_eq!(host.cpu_reason().as_deref(), Some(why.as_str()));
        assert!(host.on_cpu());
        let report = host.report();
        assert!(report.ok(), "the worker can start");
        assert_eq!(report.cpu_only, ["cuzzmiss.dll"]);
        assert_eq!(report.summary(), format!("AI runtime: the AI models run on the CPU (slow): {why}"));
        // The start is told: EFFECTCRAFT_ML_CPU and the reason.
        let env = |s: &crate::proc::Spec, k: &str| s.env.iter().find(|(x, _)| x == k).map(|(_, v)| v.to_string_lossy().into_owned());
        let spec = with_cpu_env(host.runtime.worker_command(&exe), Some(&why));
        assert_eq!(env(&spec, "EFFECTCRAFT_ML_CPU").as_deref(), Some("1"));
        assert_eq!(env(&spec, "EFFECTCRAFT_ML_CPU_REASON"), Some(why.clone()));
        assert_eq!(env(&with_cpu_env(host.runtime.worker_command(&exe), None), "EFFECTCRAFT_ML_CPU"), None);
        // The real CPU worker delay-loads nothing.
        assert_eq!(missing_delay_dlls(&worker_exe(), &Runtime::default()).unwrap(), Vec::<String>::new());
        let _ = std::fs::remove_dir_all(&d);
    }

    /// The release check of a CUDA worker's tables: no CUDA DLL at load time,
    /// and exactly the delay-loaded list.
    #[test]
    fn a_cuda_worker_build_delay_loads_exactly_its_list() {
        let imp = |name: &str, delay: bool| crate::pe::Import { name: name.into(), offset: 0, delay };
        let good = [imp("KERNEL32.dll", false), imp("curand64_10.dll", true), imp("cublas64_13.dll", true)];
        assert_eq!(import_problem(&good), None);
        let load = [imp("KERNEL32.dll", false), imp("cublas64_13.dll", false), imp("curand64_10.dll", true)];
        assert!(import_problem(&load).is_some_and(|p| p.contains("cublas64_13.dll at load time")), "{:?}", import_problem(&load));
        let short = [imp("KERNEL32.dll", false), imp("cublas64_13.dll", true)];
        assert!(import_problem(&short).is_some_and(|p| p.contains("delay-loads [cublas64_13.dll]")));
        assert!(import_problem(&[imp("nvcuda.dll", false)]).is_some(), "the driver isn't imported either");
        // The test build (CPU) delay-loads nothing: not a CUDA worker.
        assert!(cuda_worker_import_problem(&worker_exe()).is_some_and(|p| p.starts_with("delay-loads []")));
        // A real CUDA worker (EFFECTCRAFT_CUDA_WORKER, e.g. the release build) passes.
        if let Some(exe) = non_empty(std::env::var_os("EFFECTCRAFT_CUDA_WORKER")).map(PathBuf::from) {
            assert_eq!(cuda_worker_import_problem(&exe), None, "{}", exe.display());
        }
    }

    /// A worker that died with a delay-load exception (a CUDA DLL there but
    /// damaged or the wrong version) makes every later start a CPU one, with the folder named,
    /// instead of a crash on every request.
    #[test]
    fn a_worker_that_died_loading_a_cuda_dll_starts_on_the_cpu_next() {
        let d = scratch("delaydied");
        let cuda = d.join("cuda");
        let rt = Runtime { cuda_bin: Some(cuda.clone()), ..runtime(&d, 1) };
        let exe = worker_exe();
        let cf = CpuFallback::default();
        assert_eq!(cf.reason(&exe, &rt), None, "the CPU build delay-loads nothing");
        let p = JsonLinesProcess::spawn(crate::proc::tests::fake("delayload", "mlhost-delayload")).unwrap();
        cf.started(&p);
        wait_for("the exit", || p.exited().is_some());
        assert!(p.exited().is_some_and(|w| w.contains("didn't load")), "{:?}", p.exited());
        assert!(cf.died_loading(&exe, &rt));
        let why = cf.reason(&exe, &rt).unwrap();
        // Where the loader takes cuBLAS from (a CUDA toolkit on this machine's PATH), else the runtime's CUDA folder.
        let dir = resolve_dll(&exe, &rt, "cublas64_13.dll").and_then(|p| p.parent().map(Path::to_path_buf)).unwrap_or(cuda);
        assert!(why.starts_with(&format!("an AI file for the graphics card in {} won't load (damaged or the wrong version)", dir.display())), "{why}");
        assert_eq!(cf.reason(&exe, &rt).as_deref(), Some(why.as_str()), "it stays");
        // A worker that exits normally changes nothing.
        let cf = CpuFallback::default();
        let p = JsonLinesProcess::spawn(crate::proc::tests::fake("badproto", "mlhost-delayload2")).unwrap();
        cf.started(&p);
        wait_for("the exit", || p.exited().is_some());
        assert!(!cf.died_loading(&exe, &rt));
        let _ = std::fs::remove_dir_all(&d);
    }

    /// Live, with a CUDA-built worker (`EFFECTCRAFT_CUDA_WORKER`) and the CUDA DLL folder
    /// (`EFFECTCRAFT_TEST_CUDA_BIN`). the worker delay-loads its CUDA DLLs: without
    /// them on `PATH` the host still starts it, on the CPU, and says why (the status warns); with
    /// the folder as the runtime's `cudaBin` (prepended to the worker's `PATH`) it starts on the
    /// GPU. Run the test binary with `PATH` stripped of the CUDA folders to see both halves.
    #[test]
    #[ignore = "needs a CUDA-built worker and the GPU"]
    fn live_cuda_worker() {
        let Some(exe) = non_empty(std::env::var_os("EFFECTCRAFT_CUDA_WORKER")).map(PathBuf::from) else { return };
        let d = scratch("cuda");
        assert_eq!(missing_dlls(&exe, &Runtime::default()).unwrap(), Vec::<String>::new(), "the CUDA DLLs are delay-loaded");
        if !missing_delay_dlls(&exe, &Runtime::default()).unwrap().is_empty() {
            let host = MlHost::new(runtime(&d, 5), Ok(exe.clone()));
            assert!(host.cpu_reason().is_some_and(|r| r.starts_with("the graphics card's AI files are missing (cublas64_13.dll")), "{:?}", host.cpu_reason());
            let h = host.hello(T).unwrap();
            assert!(h.cuda_build && h.device == "cpu", "{h:?}");
            assert!(h.device_error.as_deref().is_some_and(|e| e.starts_with(effectcraft_ml_protocol::CUDA_FILES_MISSING)), "{h:?}");
            let st = host.status();
            assert!(st.summary().contains("warning: the AI models run on the CPU (slow): the graphics card's AI files are missing"), "{}", st.summary());
            eprintln!("without the CUDA folder: {}", st.summary());
            host.stop();
        }
        let Some(bin) = non_empty(std::env::var_os("EFFECTCRAFT_TEST_CUDA_BIN")).map(PathBuf::from) else { return };
        let rt = Runtime { cuda_bin: Some(bin), ..runtime(&d, 5) };
        let host = MlHost::new(rt, Ok(exe));
        assert_eq!(host.cpu_reason(), None);
        let h = host.hello(T).unwrap();
        assert!(h.cuda_build);
        assert!(h.device.starts_with("cuda:"), "{h:?}");
        eprintln!("with the CUDA folder: {}", host.status().summary());
        host.stop();
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A copy of the worker whose import table names a DLL that doesn't exist: the host reports
    /// it and never starts the exe (Windows would show a modal error).
    #[cfg(windows)]
    #[test]
    fn a_missing_dll_is_reported_without_starting_the_worker() {
        let d = scratch("dll");
        let copy = d.join("bin").join(exe_file_name());
        std::fs::create_dir_all(copy.parent().unwrap()).unwrap();
        std::fs::copy(worker_exe(), &copy).unwrap();
        let fake = b"cuzzmiss.dll";
        let target =
            crate::pe::imports(&copy).unwrap().into_iter().find(|i| i.name.len() >= fake.len() && !i.name.to_ascii_lowercase().starts_with("api-ms-")).unwrap();
        let mut bytes = std::fs::read(&copy).unwrap();
        let at = target.offset as usize;
        for (i, b) in bytes[at..at + target.name.len()].iter_mut().enumerate() {
            *b = fake.get(i).copied().unwrap_or(0);
        }
        std::fs::write(&copy, bytes).unwrap();
        let host = MlHost::new(runtime(&d, 1), Ok(copy.clone()));
        let st = host.status();
        // Plain words naming the add-on (the file names go to the log).
        assert_eq!(st.state, WorkerState::Unavailable(RUNTIME_MISSING.into()));
        let e = host.call(&Command::Hello(HelloParams::default()), &mut |_| true, T).unwrap_err();
        assert!(matches!(&e, MlError::Unavailable(m) if m == RUNTIME_MISSING), "{e:?}");
        assert_eq!(effectcraft_components::component_in_message(RUNTIME_MISSING).map(|c| c.id), Some(effectcraft_components::catalog::RUNTIME_ID));
        assert!(host.slot.current().is_none());
        let report = host.report();
        assert!(!report.ok());
        assert_eq!(report.missing_dlls, ["cuzzmiss.dll"]);
        // A 32-bit DLL of that name next to the exe is passed over (the loader
        // would too); a 64-bit one in the runtime's CUDA folder is found.
        let mut x86 = std::fs::read(worker_exe()).unwrap();
        let pe = u32::from_le_bytes(x86[0x3c..0x40].try_into().unwrap()) as usize;
        x86[pe + 4..pe + 6].copy_from_slice(&0x014cu16.to_le_bytes());
        std::fs::write(copy.parent().unwrap().join("cuzzmiss.dll"), x86).unwrap();
        assert_eq!(missing_dlls(&copy, &runtime(&d, 1)).unwrap(), ["cuzzmiss.dll"]);
        assert_eq!(resolve_dll(&copy, &runtime(&d, 1), "cuzzmiss.dll"), None);
        let cuda = d.join("cuda");
        std::fs::create_dir_all(&cuda).unwrap();
        std::fs::copy(worker_exe(), cuda.join("cuzzmiss.dll")).unwrap();
        let rt = Runtime { cuda_bin: Some(cuda.clone()), ..runtime(&d, 1) };
        assert_eq!(missing_dlls(&copy, &rt).unwrap(), Vec::<String>::new());
        assert_eq!(resolve_dll(&copy, &rt, "cuzzmiss.dll"), Some(cuda.join("cuzzmiss.dll")));
        let _ = std::fs::remove_dir_all(&d);
    }

    /// ONNX Runtime's DLLs are walked too: an `onnxruntime.dll` that imports
    /// `msvcp140.dll`, on a Windows (a fake `SystemRoot`, never the real System32) without it, is
    /// reported; the worker itself still starts. The pack's app-local copy in `ort` is found.
    #[cfg(windows)]
    #[test]
    fn a_missing_vcpp_runtime_behind_onnx_runtime_is_found() {
        let d = scratch("vcpp");
        let exe = d.join("bin").join(exe_file_name());
        let ort = d.join("ort");
        for dir in [exe.parent().unwrap(), ort.as_path()] {
            std::fs::create_dir_all(dir).unwrap();
        }
        std::fs::copy(worker_exe(), &exe).unwrap();
        // A real PE as onnxruntime.dll, one of its imports renamed to msvcp140.dll.
        let fake = b"msvcp140.dll";
        let imports = crate::pe::imports(&exe).unwrap();
        let target = imports.iter().find(|i| i.name.len() >= fake.len() && !i.name.to_ascii_lowercase().starts_with("api-ms-")).unwrap();
        let mut bytes = std::fs::read(&exe).unwrap();
        let at = target.offset as usize;
        for (i, b) in bytes[at..at + target.name.len()].iter_mut().enumerate() {
            *b = fake.get(i).copied().unwrap_or(0);
        }
        std::fs::write(ort.join("onnxruntime.dll"), &bytes).unwrap();
        // The fake Windows has every other import (placeholders: system DLLs aren't followed).
        let sys = d.join("windows");
        std::fs::create_dir_all(sys.join("System32")).unwrap();
        for i in &imports {
            std::fs::write(sys.join("System32").join(&i.name), b"placeholder").unwrap();
        }
        let rt = Runtime { ort_dir: Some(ort.clone()), ..runtime(&d, 1) };
        let search = DllSearch::with(&exe, &rt, &sys, None);
        assert_eq!(missing_ort_dlls_in(&search, &rt), ["msvcp140.dll"]);
        let mut seen = std::collections::HashSet::new();
        let mut worker_missing = vec![];
        walk_imports(&exe, &search, &mut seen, &mut worker_missing, 0).unwrap();
        assert!(worker_missing.is_empty(), "the worker's own imports resolve: {worker_missing:?}");
        // No ONNX Runtime folder: nothing to walk.
        assert!(missing_ort_dlls_in(&search, &runtime(&d, 1)).is_empty());
        // The pack's app-local copy next to onnxruntime.dll (the host puts ort on the worker's PATH).
        std::fs::write(ort.join("msvcp140.dll"), b"placeholder").unwrap();
        assert!(missing_ort_dlls_in(&DllSearch::with(&exe, &rt, &sys, None), &rt).is_empty());
        let _ = std::fs::remove_dir_all(&d);
    }
    // `similarity` through the host, against the CPU worker and the ECAPA weights
    // of this machine's models folder (`EFFECTCRAFT_MODELS_DIR`, else the user's runtime.json);
    // skipped when they aren't there.
    #[test]
    fn similarity_round_trip_through_the_cpu_worker() {
        use effectcraft_ml_protocol::{AudioRef, SimilarityParams, SimilarityReply};
        let models = non_empty(std::env::var_os("EFFECTCRAFT_MODELS_DIR")).map(PathBuf::from).or_else(|| {
            let config = non_empty(std::env::var_os("APPDATA")).map(|a| PathBuf::from(a).join("Hollistic"));
            Runtime::locate(config.as_deref()).models_dir
        });
        let Some(models) = models.filter(|m| m.join("quality_gate").join("ecapa").join("embedding_model.ckpt").is_file()) else {
            eprintln!("skipping: no ECAPA checkpoint (set EFFECTCRAFT_MODELS_DIR)");
            return;
        };
        let d = scratch("similarity");
        let host = MlHost::new(Runtime { models_dir: Some(models), ..runtime(&d, 0) }, Ok(worker_exe()));
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("ml").join("testdata");
        let a = fixtures.join("speech_a.wav").display().to_string();
        let b = fixtures.join("speech_b.wav").display().to_string();
        let p = SimilarityParams {
            reference: AudioRef::Span { path: a.clone(), start: None, end: Some(16.0) },
            inputs: vec![AudioRef::Span { path: a, start: Some(16.0), end: None }, AudioRef::Path(b)],
        };
        let mut progress = 0;
        let done = host
            .call(
                &Command::Similarity(p.clone()),
                &mut |e| {
                    progress += usize::from(e.is_some());
                    true
                },
                T,
            )
            .unwrap();
        let r: SimilarityReply = done.decode().unwrap();
        assert_eq!(r.scores.len(), 2);
        assert!(r.scores[0] > 0.8 && r.scores[1] < 0.3, "same voice, other voice: {:?}", r.scores);
        assert!(!r.cached && progress > 0);
        // The UI path: submitted, polled, the reference now cached.
        let mut job = host.submit(&Command::Similarity(p)).unwrap();
        let mut events = vec![];
        wait_for("similarity", || {
            events.extend(job.poll());
            job.is_finished()
        });
        let Some(Event::Done(done)) = events.last() else { panic!("{events:?}") };
        let again: SimilarityReply = done.decode().unwrap();
        assert!(again.cached);
        assert_eq!(again.scores, r.scores);
        assert_eq!(host.hello(T).unwrap().loaded, vec!["ecapa-voxceleb".to_string()]);
        host.stop();
        let _ = std::fs::remove_dir_all(&d);
    }

    // `MlHost::speaker_embed` against the CPU worker and the ECAPA weights of this
    // machine (skipped without them); a model that isn't there is told where to get it.
    #[test]
    fn speaker_embed_round_trip_through_the_cpu_worker() {
        let models = non_empty(std::env::var_os("EFFECTCRAFT_MODELS_DIR")).map(PathBuf::from).or_else(|| {
            let config = non_empty(std::env::var_os("APPDATA")).map(|a| PathBuf::from(a).join("Hollistic"));
            Runtime::locate(config.as_deref()).models_dir
        });
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("ml").join("testdata");
        let a = fixtures.join("speech_a.wav");
        let b = fixtures.join("speech_b.wav");
        // No model: the empty models folder.
        let d = scratch("speaker-embed");
        let empty = d.join("empty-models");
        std::fs::create_dir_all(&empty).unwrap();
        let host = MlHost::new(Runtime { models_dir: Some(empty), ..runtime(&d, 0) }, Ok(worker_exe()));
        let e = host.speaker_embed(&a, &[[0.0, 2.0]], &|_, _| true).unwrap_err();
        assert!(e.contains("ecapa-voxceleb") && e.contains("download"), "{e}");
        assert_eq!(host.speaker_embed(&a, &[], &|_, _| true).unwrap(), Vec::<Vec<f32>>::new());
        host.stop();
        let Some(models) = models.filter(|m| m.join("quality_gate").join("ecapa").join("embedding_model.ckpt").is_file()) else {
            eprintln!("skipping: no ECAPA checkpoint (set EFFECTCRAFT_MODELS_DIR)");
            let _ = std::fs::remove_dir_all(&d);
            return;
        };
        let host = MlHost::new(Runtime { models_dir: Some(models), ..runtime(&d, 0) }, Ok(worker_exe()));
        let seen = std::cell::Cell::new(0);
        let ea = host
            .speaker_embed(&a, &[[0.0, 8.0], [16.0, 24.0]], &|_, _| {
                seen.set(seen.get() + 1);
                true
            })
            .unwrap();
        let eb = host.speaker_embed(&b, &[[0.0, 8.0]], &|_, _| true).unwrap();
        let dot = |x: &[f32], y: &[f32]| x.iter().zip(y).map(|(p, q)| p * q).sum::<f32>();
        assert_eq!((ea.len(), ea[0].len()), (2, 192));
        assert!((dot(&ea[0], &ea[0]) - 1.0).abs() < 1e-3, "unit length");
        assert!(dot(&ea[0], &ea[1]) > 0.6 && dot(&ea[0], &eb[0]) < 0.4, "{} {}", dot(&ea[0], &ea[1]), dot(&ea[0], &eb[0]));
        assert!(seen.get() > 0);
        // The clustering Find Speakers does on the real embeddings: 3 s turns of the two readers
        // (11 of speech_a, 3 of speech_b) come out as exactly two speakers, none misplaced.
        let spans = |n: usize| -> Vec<[f64; 2]> { (0..n).map(|k| [k as f64 * 3.0, k as f64 * 3.0 + 3.0]).collect() };
        let (turns_a, turns_b) = (host.speaker_embed(&a, &spans(11), &|_, _| true).unwrap(), host.speaker_embed(&b, &spans(3), &|_, _| true).unwrap());
        let all: Vec<&[f32]> = turns_a.iter().chain(&turns_b).map(Vec::as_slice).collect();
        let voices: Vec<effectcraft_captions::speakers::Voice> =
            all.iter().map(|e| effectcraft_captions::speakers::Voice { embedding: e, seconds: 3.0 }).collect();
        let labels = effectcraft_captions::speakers::cluster(&voices, effectcraft_captions::speakers::MAX_SPEAKERS);
        let (first, second) = labels.split_at(turns_a.len());
        let right = first.iter().filter(|l| **l == first[0]).count() + second.iter().filter(|l| **l != first[0]).count();
        let sims = |x: &[Vec<f32>], y: &[Vec<f32>]| -> (f32, f32) {
            let d: Vec<f32> = x.iter().flat_map(|p| y.iter().map(move |q| p.iter().zip(q).map(|(u, v)| u * v).sum::<f32>())).collect();
            (d.iter().copied().fold(f32::MAX, f32::min), d.iter().copied().fold(f32::MIN, f32::max))
        };
        eprintln!(
            "1830 clustering on the fixtures: {right} of {} turns placed right ({} speakers); same-reader cosine (lowest, highest) {:?} {:?}, across readers {:?}",
            labels.len(),
            labels.iter().max().map_or(0, |m| m + 1),
            sims(&turns_a, &turns_a),
            sims(&turns_b, &turns_b),
            sims(&turns_a, &turns_b)
        );
        assert_eq!(right, labels.len(), "every turn with its reader: {labels:?}");
        assert_eq!(labels.iter().max(), Some(&1), "two speakers: {labels:?}");
        // A cancel from the caller's progress stops it.
        let many: Vec<[f64; 2]> = (0..17).map(|i| [f64::from(i) * 1.5, f64::from(i) * 1.5 + 1.5]).collect();
        let e = host.speaker_embed(&a, &many, &|f, _| f < 0.0).unwrap_err();
        assert!(e.contains("cancel"), "{e}");
        host.stop();
        let _ = std::fs::remove_dir_all(&d);
    }

    /// Exchange folders of processes that are gone are removed (their lock
    /// file isn't held, or they have none and nothing in them was written for a day); a running
    /// process's folder, the caller's own and other folders stay.
    #[cfg(windows)]
    #[test]
    fn exchange_folders_of_gone_processes_are_swept() {
        let root = scratch("sweep");
        let folder = |name: &str| {
            let p = root.join(name);
            std::fs::create_dir_all(&p).unwrap();
            std::fs::write(p.join("ai-a.bin"), b"frame").unwrap();
            p
        };
        let live = folder("effectcraft-frames-11");
        let _held = scratch::hold(&live).unwrap();
        let dead = folder("effectcraft-frames-12");
        drop(scratch::hold(&dead).unwrap());
        let old = folder("effectcraft-frames-13");
        let two_days = std::time::SystemTime::now() - scratch::UNLOCKED_AGE * 2;
        std::fs::File::options().write(true).open(old.join("ai-a.bin")).unwrap().set_modified(two_days).unwrap();
        let fresh = folder("effectcraft-frames-14");
        let mine = folder("effectcraft-frames-15");
        drop(scratch::hold(&mine).unwrap());
        let other = folder("effectcraft-frames-x1");
        drop(scratch::hold(&other).unwrap());
        let mut removed = scratch::sweep(&root, &mine);
        removed.sort();
        assert_eq!(removed, [dead.clone(), old.clone()]);
        for (p, there) in [(&live, true), (&dead, false), (&old, false), (&fresh, true), (&mine, true), (&other, true)] {
            assert_eq!(p.exists(), there, "{}", p.display());
        }
        assert!(live.join("ai-a.bin").exists(), "a running process's files stay");
        // The first use of a folder locks it and sweeps the others in the background: the
        // folder whose process just ended (15) goes, the running ones stay.
        let d = scratch::dir(&root, 16).unwrap();
        assert!(d.join(".alive").exists());
        wait_for("the background sweep", || !mine.exists());
        assert!(d.exists() && live.exists() && fresh.exists());
        // `d`'s lock lives in the process-wide slot, which another test using the
        // real exchange folder may take over meanwhile: keep `d` out of this check (`live` is
        // held by this test's own handle).
        assert!(scratch::sweep(&root, &d).is_empty(), "the held folders stay");
        drop(_held);
        let _ = std::fs::remove_dir_all(&root);
    }

    /// The lines the fake child read (`EC_PROC_FAKE_RECORD` = `file`) whose `cmd` is `cmd`.
    pub(crate) fn recorded(file: &Path, cmd: &str) -> Vec<Value> {
        std::fs::read_to_string(file).unwrap_or_default().lines().filter_map(|l| serde_json::from_str::<Value>(l).ok()).filter(|v| v["cmd"] == cmd).collect()
    }

    /// A host over the fake frame worker that records every line it reads into the returned
    /// file; its model lane is busy `queue_ms` before each `interp` / `upscale`.
    pub(crate) fn recording_host(name: &'static str, d: &Path, queue_ms: u64) -> (MlHost, PathBuf) {
        let rec = d.join("lines.jsonl");
        let env = vec![("EC_PROC_FAKE_RECORD", rec.display().to_string()), ("EC_PROC_FAKE_QUEUE_MS", queue_ms.to_string())];
        (fake_host_env("mlframes", name, d, env), rec)
    }

    fn interp() -> Command {
        Command::Interp(effectcraft_ml_protocol::InterpParams { width: 4, height: 4, channels: 3, t: vec![0.5], ..Default::default() })
    }

    /// A ranked request goes out with its class and rank but not its label, the
    /// label is listed while the request runs and gone once it ended; a plain one has no `sched`.
    #[test]
    fn a_ranked_call_sends_its_class_and_keeps_its_label_at_home() {
        let d = scratch("sched-call");
        let (host, rec) = recording_host("mlhost-sched-call", &d, 600);
        let sched = crate::sched::Sched { class: crate::sched::Class::Viewer, rank: 0, label: "AI frames".into() };
        let mut seen = vec![];
        host.call_sched(
            &interp(),
            &sched,
            &mut |p| {
                if p.is_some() {
                    seen.extend(host.labels());
                }
                true
            },
            T,
        )
        .unwrap();
        assert!(seen.iter().any(|(_, l)| l == "AI frames"), "listed while it waited: {seen:?}");
        assert!(lock(&host.labels).is_empty(), "gone after the call");
        host.call(&interp(), &mut |_| true, T).unwrap();
        let lines = recorded(&rec, "interp");
        assert_eq!(lines.len(), 2, "{lines:?}");
        assert_eq!(lines[0]["sched"], serde_json::json!({"class": "viewer", "rank": 0}), "{:?}", lines[0]);
        assert!(!lines[0].to_string().contains("AI frames"), "the label stays in the host: {}", lines[0]);
        assert!(lines[1].get("sched").is_none(), "{}", lines[1]);
        host.stop();
        let _ = std::fs::remove_dir_all(&d);
    }

    /// Hollistic: a yielding editor's cap goes in a model job's `sched` (the worker reads it as
    /// `Sched::editor_cap`); a line without `sched`, and the second card's host, are left alone.
    /// (The global yield itself is tested in `effectcraft_render::ai`; flipping it here would race
    /// the tests above that compare `sched` exactly.)
    #[test]
    fn the_editor_cap_rides_in_the_sched() {
        let mut m = sched_message(&interp(), &crate::sched::Sched::user("AI frames")).unwrap();
        assert!(with_editor_cap(&mut m, 300 << 20));
        assert_eq!(m["sched"], serde_json::json!({"class": "user", "rank": 0, "editorCap": 300u64 << 20}));
        m["id"] = serde_json::json!(7);
        match effectcraft_ml_protocol::Message::parse(&m.to_string()) {
            Ok(effectcraft_ml_protocol::Message::Request(r)) => assert_eq!(r.sched.and_then(|s| s.editor_cap), Some(300 << 20)),
            other => panic!("{other:?}"),
        }
        let mut bare = message(&interp()).unwrap();
        assert!(!with_editor_cap(&mut bare, 1));
        assert!(bare.get("sched").is_none());
        assert!(yield_for(true, &mut m).is_none(), "the second card's host never yields the editor's memory");
        assert!(yield_for(false, &mut bare).is_none(), "a line without sched is no model job");
    }

    /// An async ranked request lists its label until it ended (or was dropped).
    #[test]
    fn a_submitted_ranked_job_lists_its_label_until_it_ends() {
        let d = scratch("sched-submit");
        let (host, rec) = recording_host("mlhost-sched-submit", &d, 300);
        let mut job = host.submit_sched(&interp(), &crate::sched::Sched::user("Speech Studio")).unwrap();
        assert_eq!(lock(&host.labels).values().map(|l| l.to_string()).collect::<Vec<_>>(), ["Speech Studio"]);
        wait_for("the job", || {
            job.poll();
            job.is_finished()
        });
        assert!(lock(&host.labels).is_empty());
        let dropped = host.submit_sched(&interp(), &crate::sched::Sched::prefetch("Speech Studio")).unwrap();
        assert_eq!(lock(&host.labels).len(), 1);
        drop(dropped);
        assert!(lock(&host.labels).is_empty());
        let lines = recorded(&rec, "interp");
        assert_eq!(lines.first().map(|l| l["sched"].clone()), Some(serde_json::json!({"class": "user", "rank": 0})), "{lines:?}");
        host.stop();
        let _ = std::fs::remove_dir_all(&d);
    }

    /// The counted keep (the CPU worker, 1 s idle time): the worker stays while any
    /// guard or `keep(true)` holds it, and idles out once the last lets go.
    #[test]
    fn keep_guards_are_counted() {
        let d = scratch("keepers");
        let host = Arc::new(MlHost::new(runtime(&d, 1), Ok(worker_exe())));
        let pid = host.hello(T).unwrap().pid;
        let a = host.keep_guard("Generative Fill");
        let b = host.keep_guard("Remove Background");
        let mut reasons = host.keepers();
        reasons.sort();
        assert_eq!(reasons, ["Generative Fill", "Remove Background"]);
        drop(a);
        std::thread::sleep(Duration::from_millis(2500));
        assert_eq!(host.status().pid, Some(pid), "one guard still holds it");
        assert!(host.hello(T).unwrap().keep, "the worker keeps its models too");
        // `keep(true)` and a guard, then `keep(false)`: still kept until the guard drops.
        host.keep(true);
        assert_eq!(host.keepers().len(), 2);
        host.keep(false);
        assert_eq!(host.keepers(), ["Remove Background"]);
        std::thread::sleep(Duration::from_millis(2500));
        assert_eq!(host.status().pid, Some(pid), "the guard outlives keep(false)");
        drop(b);
        assert!(host.keepers().is_empty());
        wait_for("the idle stop", || host.status().pid.is_none());
        assert!(wait_dead(pid));
        // A worker started while a guard is held gets `keep` again.
        let c = host.keep_guard("Generative Fill");
        let again = host.hello(T).unwrap();
        assert_ne!(again.pid, pid);
        wait_for("the restarted worker's keep", || host.hello(T).is_ok_and(|h| h.keep));
        drop(c);
        wait_for("the worker's keep off", || host.hello(T).is_ok_and(|h| !h.keep));
        host.stop();
        let _ = std::fs::remove_dir_all(&d);
    }

    /// The quiet poll, the blocking question and `unload_all` never start a worker:
    /// with none running the poll has nothing, the command's view holds only the host's side,
    /// and there is nothing to unload.
    #[test]
    fn the_queue_questions_never_start_a_worker() {
        let d = scratch("queue-nostart");
        let (host, rec) = recording_host("mlhost-queue-nostart", &d, 0);
        assert!(host.queue_view(Duration::ZERO).is_none());
        let v = host.queue_now(T).unwrap();
        assert!(v.running.is_none() && v.waiting.is_empty() && !v.unsupported && !v.scheduler, "{v:?}");
        assert_eq!(host.unload_all(T).unwrap(), Vec::<String>::new());
        assert!(!host.cancel_job(1), "no worker to ask");
        assert!(host.slot.current().is_none(), "still not started");
        assert!(recorded(&rec, "queue").is_empty() && recorded(&rec, "unload").is_empty());
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A request in flight shows with the label the host gave it, next to the
    /// worker's own running job (which the host has no label for: named by its command); the poll
    /// and the blocking question agree, who keeps the worker is listed, and the poll is quiet (it
    /// asks again only after `every`).
    #[test]
    fn the_queue_view_carries_the_labels_of_requests_in_flight() {
        let d = scratch("queue-labels");
        let rec = d.join("lines.jsonl");
        let env = vec![("EC_PROC_FAKE_RECORD", rec.display().to_string()), ("EC_PROC_FAKE_QUEUE_MS", "2500".to_string())];
        let host = Arc::new(fake_host_env("mlframes", "mlhost-queue-labels", &d, env));
        host.hello(T).unwrap();
        let _keep = host.keep_guard("Speech Studio");
        let job = host.submit_sched(&interp(), &crate::sched::Sched::prefetch("AI frames")).unwrap();
        wait_for("the request to be in line", || host.queue_now(T).is_ok_and(|v| !v.waiting.is_empty()));
        let v = host.queue_now(T).unwrap();
        let running = v.running.clone().expect("the worker's own job");
        assert_eq!((running.id, running.label.as_str(), running.class.as_str()), (9000, "Speech recognition", "user"));
        assert_eq!((running.elapsed_ms, running.fraction, running.message.as_deref()), (Some(5000), Some(0.5), Some("Transcribing")));
        assert_eq!(v.waiting.len(), 1, "{v:?}");
        assert_eq!((v.waiting[0].id, v.waiting[0].label.as_str(), v.waiting[0].command.as_str()), (job.id(), "AI frames", "interp"));
        assert!(v.scheduler && !v.unsupported, "{v:?}");
        assert_eq!(v.kept_by, ["Speech Studio"]);
        // The poll: nothing at first (not asked yet), then the last answer; the quiet question went out once.
        let before = recorded(&rec, "queue").len();
        let mut polled = None;
        wait_for("the polled view", || {
            polled = host.queue_view(Duration::from_secs(3600));
            polled.as_ref().is_some_and(|p| !p.waiting.is_empty())
        });
        let polled = polled.unwrap();
        assert_eq!(polled.waiting.iter().map(|w| (w.id, w.label.as_str())).collect::<Vec<_>>(), [(job.id(), "AI frames")]);
        assert_eq!(polled.running.as_ref().map(|r| r.id), Some(9000));
        assert_eq!(recorded(&rec, "queue").len(), before + 1, "asked once, then the last answer is reused");
        assert!(lock(&host.queue_poll).job.is_none(), "the question ended");
        drop(job);
        host.stop();
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A worker from before `queue` answers `bad_request`: the view says
    /// `unsupported` (the poll and the question alike) and the poll doesn't ask that worker again.
    #[test]
    fn an_old_worker_gives_unsupported_and_is_not_asked_again() {
        let d = scratch("queue-old");
        let rec = d.join("lines.jsonl");
        let host = fake_host_env("mlold", "mlhost-queue-old", &d, vec![("EC_PROC_FAKE_RECORD", rec.display().to_string())]);
        host.hello(T).unwrap();
        let v = host.queue_now(T).unwrap();
        assert!(v.unsupported && v.running.is_none() && v.waiting.is_empty() && !v.scheduler, "{v:?}");
        wait_for("the polled answer", || host.queue_view(Duration::ZERO).is_some_and(|v| v.unsupported));
        for _ in 0..3 {
            assert!(host.queue_view(Duration::ZERO).is_some_and(|v| v.unsupported));
            std::thread::sleep(Duration::from_millis(30));
        }
        // One question from `queue_now`, one from the first poll.
        assert_eq!(recorded(&rec, "queue").len(), 2, "{:?}", recorded(&rec, "queue"));
        host.stop();
        let _ = std::fs::remove_dir_all(&d);
    }

    /// `unload_all` sends `unload` with no model list to the running worker and
    /// returns what was loaded; `cancel_job` stops a request in line, whose owner sees `cancelled`.
    #[test]
    fn unload_all_and_cancel_job_reach_the_running_worker() {
        let d = scratch("queue-unload");
        let rec = d.join("lines.jsonl");
        let env = vec![
            ("EC_PROC_FAKE_RECORD", rec.display().to_string()),
            ("EC_PROC_FAKE_QUEUE_MS", "20000".to_string()),
            ("EC_PROC_FAKE_UNLOADS", "compact-fp16,rife4.22-fp16".to_string()),
        ];
        let host = fake_host_env("mlframes", "mlhost-queue-unload", &d, env);
        host.hello(T).unwrap();
        assert_eq!(host.unload_all(T).unwrap(), ["compact-fp16", "rife4.22-fp16"]);
        let lines = recorded(&rec, "unload");
        assert_eq!(lines.len(), 1, "{lines:?}");
        assert!(lines[0].get("models").is_none(), "all of them: {}", lines[0]);
        let mut job = host.submit_sched(&interp(), &crate::sched::Sched::user("Auto Captions")).unwrap();
        wait_for("the request to be in line", || host.queue_now(T).is_ok_and(|v| v.waiting.iter().any(|w| w.id == job.id())));
        assert!(host.cancel_job(job.id()));
        let mut events = vec![];
        wait_for("the cancel", || {
            events.extend(job.poll());
            job.is_finished()
        });
        assert!(matches!(events.last(), Some(Event::Cancelled(_))), "{events:?}");
        assert!(recorded(&rec, "cancel").iter().any(|c| c["job"] == job.id()), "the cancel went out");
        host.stop();
        let _ = std::fs::remove_dir_all(&d);
    }

    /// The quiet `memory` poll and the blocking question never start a worker:
    /// with none running the poll has nothing and the question an empty view.
    #[test]
    fn the_memory_questions_never_start_a_worker() {
        let d = scratch("memory-nostart");
        let (host, rec) = recording_host("mlhost-memory-nostart", &d, 0);
        assert!(host.memory_view(Duration::ZERO).is_none());
        let v = host.memory_now(T).unwrap();
        assert!(!v.running && !v.unsupported && v.loaded.is_empty() && v.free.is_none(), "{v:?}");
        assert!(host.slot.current().is_none(), "still not started");
        assert!(recorded(&rec, "memory").is_empty());
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A running worker's `memory` comes through (the question and the quiet poll,
    /// which asks once per `every`); one from before the command gives `unsupported` and the poll
    /// doesn't ask it again.
    #[test]
    fn the_memory_view_reads_the_running_worker() {
        let d = scratch("memory-view");
        let (host, rec) = recording_host("mlhost-memory-view", &d, 0);
        host.hello(T).unwrap();
        let v = host.memory_now(T).unwrap();
        assert!(v.running && !v.unsupported, "{v:?}");
        assert_eq!((v.free, v.total), (Some(9_000_000_000), Some(16_000_000_000)));
        assert_eq!(v.loaded.iter().map(|m| (m.id.as_str(), m.cost)).collect::<Vec<_>>(), [("rife4.25-fp16", 2_100_000_000)]);
        assert_eq!(v.costs[0].peaks[0].bucket, "1080p");
        let before = recorded(&rec, "memory").len();
        let mut polled = None;
        wait_for("the polled view", || {
            polled = host.memory_view(Duration::from_secs(3600));
            polled.as_ref().is_some_and(|p| !p.loaded.is_empty())
        });
        assert_eq!(recorded(&rec, "memory").len(), before + 1, "asked once, then the last answer is reused");
        assert!(lock(&host.memory_poll).job.is_none(), "the question ended");
        host.stop();
        let _ = std::fs::remove_dir_all(&d);

        let d = scratch("memory-old");
        let rec = d.join("lines.jsonl");
        let host = fake_host_env("mlold", "mlhost-memory-old", &d, vec![("EC_PROC_FAKE_RECORD", rec.display().to_string())]);
        host.hello(T).unwrap();
        let v = host.memory_now(T).unwrap();
        assert!(v.running && v.unsupported && v.loaded.is_empty(), "{v:?}");
        wait_for("the polled answer", || host.memory_view(Duration::ZERO).is_some_and(|v| v.unsupported));
        for _ in 0..3 {
            assert!(host.memory_view(Duration::ZERO).is_some_and(|v| v.unsupported));
            std::thread::sleep(Duration::from_millis(30));
        }
        assert_eq!(recorded(&rec, "memory").len(), 2, "{:?}", recorded(&rec, "memory"));
        host.stop();
        let _ = std::fs::remove_dir_all(&d);
    }

    /// Pin guards are counted per model and reason: two guards on one model send
    /// one `pin`, the first drop nothing, the second drop one `unpin` (quietly, without waiting);
    /// `pins` lists who pins what meanwhile.
    #[test]
    fn pin_guards_are_counted_and_reach_the_worker() {
        let d = scratch("pins-counted");
        let (host, rec) = recording_host("mlhost-pins-counted", &d, 0);
        let host = Arc::new(host);
        host.hello(T).unwrap();
        let a = host.pin_guard(["qwen3-tts-1.7b-base"], "Speech Studio");
        let b = host.pin_guard(["qwen3-tts-1.7b-base", " "], "Speech Studio");
        let c = host.pin_guard(["mms-fa"], "Auto Captions");
        assert_eq!(b.models(), ["qwen3-tts-1.7b-base"], "blank names are dropped");
        assert_eq!(
            host.pins(),
            [("mms-fa".to_string(), vec!["Auto Captions".to_string()]), ("qwen3-tts-1.7b-base".to_string(), vec!["Speech Studio".to_string()])]
        );
        wait_for("the pins", || recorded(&rec, "pin").len() == 2);
        let pins = recorded(&rec, "pin");
        assert_eq!(pins[0]["models"], serde_json::json!(["qwen3-tts-1.7b-base"]));
        assert_eq!(pins[0]["reason"], "Speech Studio");
        assert!(pins[0].get("sched").is_none(), "a control command: no class");
        drop(a);
        std::thread::sleep(Duration::from_millis(300));
        assert!(recorded(&rec, "unpin").is_empty(), "the second guard still holds it");
        drop(b);
        wait_for("the unpin", || recorded(&rec, "unpin").len() == 1);
        let unpin = &recorded(&rec, "unpin")[0];
        assert_eq!((unpin["models"].clone(), unpin["reason"].clone()), (serde_json::json!(["qwen3-tts-1.7b-base"]), serde_json::json!("Speech Studio")));
        assert_eq!(host.pins().len(), 1);
        drop(c);
        wait_for("the last unpin", || recorded(&rec, "unpin").len() == 2);
        assert!(host.pins().is_empty());
        host.stop();
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A pin taken while no worker runs reaches the worker started later, and a
    /// restarted worker gets the live pins again (after its `hello`); a released pin isn't sent.
    #[test]
    fn a_restarted_worker_receives_the_live_pins() {
        let d = scratch("pins-restart");
        let (host, rec) = recording_host("mlhost-pins-restart", &d, 0);
        let host = Arc::new(host);
        let g = host.pin_guard(["rife4.25-fp16"], "AI frames");
        let gone = host.pin_guard(["compact-fp16"], "AI upscale");
        drop(gone);
        assert!(host.slot.current().is_none(), "a pin doesn't start the worker");
        let first = host.hello(T).unwrap().pid;
        wait_for("the pin", || recorded(&rec, "pin").len() == 1);
        host.stop();
        assert!(wait_dead(first));
        let second = host.hello(T).unwrap().pid;
        assert_ne!(first, second);
        wait_for("the pin again", || recorded(&rec, "pin").len() == 2);
        let pins = recorded(&rec, "pin");
        for p in &pins {
            assert_eq!((p["models"].clone(), p["reason"].clone()), (serde_json::json!(["rife4.25-fp16"]), serde_json::json!("AI frames")));
        }
        let lines = std::fs::read_to_string(&rec).unwrap_or_default();
        let cmds: Vec<String> =
            lines.lines().filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok()).map(|v| v["cmd"].as_str().unwrap_or("").to_string()).collect();
        let pin = cmds.iter().rposition(|c| c == "pin").unwrap();
        assert_eq!(cmds[pin - 1], "hello", "right after the restarted worker's hello: {cmds:?}");
        drop(g);
        wait_for("the unpin", || recorded(&rec, "unpin").len() == 1);
        host.stop();
        let _ = std::fs::remove_dir_all(&d);
    }

    /// `preload` goes out at the prefetch class with its label kept at home, and
    /// `unload_all` (Free GPU Memory) forces pinned models out too.
    #[test]
    fn preload_is_prefetch_work_and_free_gpu_memory_forces() {
        let d = scratch("preload");
        let (host, rec) = recording_host("mlhost-preload", &d, 0);
        host.hello(T).unwrap();
        let mut job = host.preload(vec!["whisper-large-v3-turbo".into(), "mms-fa".into()], "Auto Captions").unwrap();
        let mut events = vec![];
        wait_for("the preload", || {
            events.extend(job.poll());
            job.is_finished()
        });
        let Some(Event::Done(done)) = events.last() else { panic!("{events:?}") };
        let r: effectcraft_ml_protocol::PreloadReply = done.decode().unwrap();
        assert_eq!(r.loaded, ["whisper-large-v3-turbo", "mms-fa"]);
        let line = &recorded(&rec, "preload")[0];
        assert_eq!(line["sched"]["class"], "prefetch");
        assert_eq!(line["models"], serde_json::json!(["whisper-large-v3-turbo", "mms-fa"]));
        assert!(!line.to_string().contains("Auto Captions"), "the label stays in the host");
        host.unload_all(T).unwrap();
        assert_eq!(recorded(&rec, "unload")[0]["force"], true);
        host.stop();
        let _ = std::fs::remove_dir_all(&d);
    }

    /// An idle unload waits a moment for a slot another caller holds (a status
    /// poll, a request taking the process) instead of skipping it: a skipped one left the models
    /// in a worker kept loaded for the session.
    #[test]
    fn unload_models_waits_for_a_busy_slot() {
        let d = scratch("unload-busy");
        let (host, rec) = recording_host("mlhost-unload-busy", &d, 0);
        host.hello(T).unwrap();
        let (held_tx, held_rx) = std::sync::mpsc::channel();
        std::thread::scope(|s| {
            let holder = s.spawn(|| {
                let _busy = lock(&host.slot.inner_for_tests().cur);
                let _ = held_tx.send(());
                std::thread::sleep(Duration::from_millis(200));
            });
            held_rx.recv().unwrap();
            let r = host.unload_models(vec!["rife".into()], T);
            holder.join().unwrap();
            assert!(r.is_ok(), "{r:?}");
        });
        let sent = recorded(&rec, "unload");
        assert_eq!(sent.len(), 1, "the unload reached the running worker: {sent:?}");
        assert_eq!(sent[0]["models"], serde_json::json!(["rife"]));
        host.stop();
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A primary over a recording fake worker and a second host over a worker that
    /// refuses `unload` (`mlold`: "unknown"), both running.
    fn unload_pair(name: &'static str) -> (Arc<MlHost>, Arc<crate::route::Router>, std::path::PathBuf, std::path::PathBuf) {
        let d = scratch(name);
        let rec = d.join("lines.jsonl");
        let env =
            vec![("EC_PROC_FAKE_RECORD", rec.display().to_string()), ("EC_PROC_FAKE_QUEUE_MS", "0".to_string()), ("EC_PROC_FAKE_UNLOADS", "rife".to_string())];
        let primary = MlHost::shared(fake_host_env("mlframes", name, &d, env));
        let second = MlHost::shared(fake_host_env("mlold", name, &d, vec![]));
        let main = d.join(exe_file_name());
        let _ = std::fs::write(&main, b"x");
        let r = crate::route::Router::new(&primary, second, Some(main));
        primary.attach_router(&r);
        primary.hello(T).unwrap();
        r.second.hello(T).unwrap();
        (primary, r, d, rec)
    }

    /// Holds the primary's slot for 200 ms from a scoped thread while `f` runs.
    fn with_busy_slot<R>(host: &MlHost, f: impl FnOnce() -> R) -> R {
        let (held_tx, held_rx) = std::sync::mpsc::channel();
        std::thread::scope(|s| {
            let holder = s.spawn(|| {
                let _busy = lock(&host.slot.inner_for_tests().cur);
                let _ = held_tx.send(());
                std::thread::sleep(Duration::from_millis(200));
            });
            held_rx.recv().unwrap();
            let r = f();
            holder.join().unwrap();
            r
        })
    }

    /// Free GPU Memory and Cancel wait a moment for a slot another caller
    /// holds, like the idle unload does, instead of answering "nothing loaded" / "no such job"; the
    /// second card's error doesn't stop the primary's unload, and is reported after both were asked.
    #[test]
    fn unload_all_and_cancel_wait_for_a_busy_slot_and_ask_both_cards() {
        let (primary, _r, d, rec) = unload_pair("route-unload-busy");
        // The second card's worker answers the unload with an error: it is reported, but only after the primary was asked.
        let r = with_busy_slot(&primary, || primary.unload_all(T));
        assert!(r.is_err(), "the second card's error is reported: {r:?}");
        let sent = recorded(&rec, "unload");
        assert_eq!(sent.len(), 1, "the primary was asked although the second failed (and although its slot was held): {sent:?}");
        assert_eq!(sent[0]["force"], serde_json::json!(true));
        // The model unload asks the second card first: its error doesn't return before the primary.
        let r = with_busy_slot(&primary, || primary.unload_models(vec!["rife".into()], T));
        assert!(r.is_err(), "{r:?}");
        assert_eq!(recorded(&rec, "unload").len(), 2, "the primary was asked after the second card's error");
        // Cancel reaches the worker of a briefly held slot.
        assert!(with_busy_slot(&primary, || primary.cancel_job(5)), "a held slot is not a missing worker");
        // And the cancel line reaches the worker (not only `true`).
        wait_for("the cancel", || recorded(&rec, "cancel").iter().any(|c| c["job"] == 5));
        primary.stop();
        let _ = std::fs::remove_dir_all(&d);
    }
}

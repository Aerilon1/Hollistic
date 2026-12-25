//! Which worker exe runs on this machine's card.
//!
//! The package ships two builds of the ML worker: `effectcraft-ml-worker.exe`, whose Candle kernels
//! are PTX for `sm_120a` (the RTX 50 series only, with its bf16 paths), and
//! `effectcraft-ml-worker-sm75.exe`, plain `sm_75` PTX that the driver JIT-compiles onto any
//! Turing-or-newer card. The host can't tell which fits before a worker has opened the card (no
//! `unsafe`, no NVML probe), so it starts the main exe, reads the card and the kernel target from
//! its `ready` ([`GpuKernels`]) and, when they don't fit, starts the other exe instead — before any
//! request reaches the worker. The choice is kept for the session ([`Chosen`]): later starts use it
//! without waiting, so a Turing card pays one extra start per session and a newer card none.
//!
//! Hollistic: a third build, `effectcraft-ml-worker-cpu.exe`, has no CUDA at all. A PC without
//! NVIDIA's driver starts it instead of the other two ([`cpu_instead`]), without waiting.
//!
//! [`pick`] is the whole decision, a pure function of the running exe, its `ready`, the exes there
//! are and the ones already rejected in this start.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::time::Duration;

use effectcraft_ml_protocol::kernels::{kernel_arch_fits, parse_compute_cap};
use effectcraft_ml_protocol::{Event, GpuKernels};

use crate::proc::JsonLinesProcess;

/// The sm_75 build's file name without the extension.
pub const SM75_EXE_NAME: &str = "effectcraft-ml-worker-sm75";
/// The build without CUDA: its file name without the extension.
pub const CPU_EXE_NAME: &str = "effectcraft-ml-worker-cpu";
/// The sm_75 build's PTX target.
pub const SM75_ARCH: &str = "sm_75";
/// The most worker starts one slot start makes (a moved card: main, sm75, main).
pub const MAX_STARTS: usize = 3;

/// One of the two worker builds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Worker {
    /// `effectcraft-ml-worker.exe` (sm_120a, bf16).
    Main,
    /// `effectcraft-ml-worker-sm75.exe`.
    Sm75,
}

/// Which exes are there.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Exes {
    pub main: bool,
    pub sm75: bool,
}

impl Exes {
    fn has(&self, w: Worker) -> bool {
        match w {
            Worker::Main => self.main,
            Worker::Sm75 => self.sm75,
        }
    }
}

/// What to do with the worker that just said `ready`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    Keep,
    /// Stop it and start this one; `reject`: the stopped one can't run on this card.
    Switch {
        to: Worker,
        reject: bool,
    },
}

/// The choice kept for the session: the card (its UUID) and the worker that runs on it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Chosen {
    pub uuid: Option<String>,
    pub worker: Worker,
}

/// Decide about `running`, which reported `ready`. The kernels' fit decides (never the self-test's
/// error kind: a transient load failure on a card the kernels fit moves nothing):
/// - no compute capability or kernel target (a CPU build, no CUDA, an older worker): keep;
/// - kernels that don't fit the card: switch to the other exe when it is there, not rejected yet
///   and (for sm75) fits the card; else keep (it runs Candle on the CPU and says why);
/// - sm75 on a card of compute 8.0 or newer while the main exe is there and not rejected: try the
///   main exe (it has the bf16 paths; this happens only when sm75 was started first);
/// - else keep.
pub fn pick(running: Worker, ready: &GpuKernels, exes: Exes, rejected: &[Worker]) -> Verdict {
    let (Some(cc), Some(arch)) = (ready.compute_cap.as_deref().and_then(parse_compute_cap), ready.kernel_arch.as_deref()) else {
        return Verdict::Keep;
    };
    let other = match running {
        Worker::Main => Worker::Sm75,
        Worker::Sm75 => Worker::Main,
    };
    let open = exes.has(other) && !rejected.contains(&other);
    if !kernel_arch_fits(cc, arch) {
        let other_fits = other != Worker::Sm75 || kernel_arch_fits(cc, SM75_ARCH);
        return if open && other_fits { Verdict::Switch { to: other, reject: true } } else { Verdict::Keep };
    }
    if running == Worker::Sm75 && open && cc.0 >= 8 {
        return Verdict::Switch { to: Worker::Main, reject: false };
    }
    Verdict::Keep
}

/// The exe a slot start begins with: the session's choice when its exe is there, else the main
/// exe, else the sm75 one.
pub fn first(chosen: Option<&Chosen>, exes: Exes) -> Option<Worker> {
    match chosen {
        Some(c) if exes.has(c.worker) => Some(c.worker),
        _ if exes.main => Some(Worker::Main),
        _ if exes.sm75 => Some(Worker::Sm75),
        _ => None,
    }
}

/// Whether a start must wait for `ready` to decide: only when there is a choice to make (both exes)
/// and the session hasn't made it yet.
pub fn must_decide(chosen: Option<&Chosen>, exes: Exes) -> bool {
    exes.main && exes.sm75 && chosen.is_none()
}

/// Whether the session's choice still holds for the card a running worker reports: `false` when
/// the worker names another card (the choice is then made again at the next start).
pub fn still_holds(chosen: &Chosen, hello: &GpuKernels) -> bool {
    match (&chosen.uuid, &hello.gpu_uuid) {
        (Some(a), Some(b)) => a.eq_ignore_ascii_case(b),
        _ => true,
    }
}

/// `effectcraft-ml-worker-sm75.exe` (no extension off Windows).
pub fn sm75_file_name() -> String {
    format!("{SM75_EXE_NAME}{}", std::env::consts::EXE_SUFFIX)
}

/// The sm75 build next to the main exe `main`, when it is there.
pub fn sm75_beside(main: &Path) -> Option<PathBuf> {
    let p = main.parent()?.join(sm75_file_name());
    p.is_file().then_some(p)
}

/// The build without CUDA next to the located worker `exe`, when it is there and this PC has no
/// NVIDIA driver (`driver`): the CUDA builds would only run on the processor there too.
pub fn cpu_instead(exe: &Path, driver: bool) -> Option<PathBuf> {
    let p = exe.parent()?.join(format!("{CPU_EXE_NAME}{}", std::env::consts::EXE_SUFFIX));
    (!driver && p.is_file()).then_some(p)
}

// ---------------------------------------------------------------------------------------------
// the host's side: starting the chosen worker
// ---------------------------------------------------------------------------------------------

/// How long a start that must decide waits for `ready`: a Turing card's first start JIT-compiles
/// Candle's kernels (the driver caches them after) and loads ONNX Runtime's CUDA provider.
pub const READY_WAIT: Duration = Duration::from_secs(240);
/// How long a rejected worker gets to quit before it is killed.
pub const SWITCH_WAIT: Duration = Duration::from_secs(10);

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    match m.lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    }
}

/// The host's state for the choice ([`crate::worker::MlHost`] holds one).
#[derive(Default)]
pub struct Picker {
    /// Choose at all (off for `EFFECTCRAFT_ML_WORKER` and hosts made by tests).
    enabled: AtomicBool,
    chosen: Mutex<Option<Chosen>>,
    /// The exe of the worker started last.
    running: Mutex<Option<PathBuf>>,
    /// A start is waiting for `ready` (the status shows "starting").
    starting: AtomicBool,
    /// The worker (pid) whose CPU fallback was last told to a job.
    noticed: Mutex<u32>,
}

/// Clears [`Picker::starting`] however the start ends.
struct Starting<'a>(&'a AtomicBool);

impl Drop for Starting<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::SeqCst);
    }
}

/// The kernel facts of a `ready` event (`None` fields: an older worker).
pub fn ready_kernels(ready: serde_json::Value) -> GpuKernels {
    match serde_json::from_value::<Event>(ready) {
        Ok(Event::Ready(r)) => r.kernels,
        _ => GpuKernels::default(),
    }
}

/// The two exes for `exe` (the located worker): `(main, sm75)`. A located sm75 build (the main one
/// is missing) is the only one.
pub fn exes_for(exe: &Path, choose: bool) -> (Option<PathBuf>, Option<PathBuf>) {
    let is_sm75 = exe.file_name().is_some_and(|n| n.to_string_lossy().eq_ignore_ascii_case(&sm75_file_name()));
    if is_sm75 {
        return (None, Some(exe.to_path_buf()));
    }
    (Some(exe.to_path_buf()), if choose { sm75_beside(exe) } else { None })
}

impl Picker {
    /// Choose between the two builds from now on (the app's and the CLI's host).
    pub fn enable(&self, on: bool) {
        self.enabled.store(on, Ordering::SeqCst);
    }

    pub fn is_starting(&self) -> bool {
        self.starting.load(Ordering::SeqCst)
    }

    /// The exe of the worker started last.
    pub fn running(&self) -> Option<PathBuf> {
        lock(&self.running).clone()
    }

    /// The build without CUDA, when this start should use it ([`cpu_instead`]).
    fn cpu_exe(&self, exe: &Path) -> Option<PathBuf> {
        self.enabled.load(Ordering::SeqCst).then(|| cpu_instead(exe, crate::runtime::nvidia_driver())).flatten()
    }

    /// Whether starting the worker for `exe` now would wait for `ready` (the choice isn't made
    /// yet), or a start waits already.
    pub fn would_wait(&self, exe: &Path) -> bool {
        if self.is_starting() {
            return true;
        }
        if self.cpu_exe(exe).is_some() {
            return false;
        }
        let (main, sm75) = exes_for(exe, self.enabled.load(Ordering::SeqCst));
        must_decide(self.chosen().as_ref(), Exes { main: main.is_some(), sm75: sm75.is_some() })
    }

    /// The session's choice.
    pub fn chosen(&self) -> Option<Chosen> {
        lock(&self.chosen).clone()
    }

    /// The choice made ahead (the second card's host knows its card's compute
    /// capability from the card list), so its starts don't wait for `ready` to decide.
    pub fn seed(&self, c: Chosen) {
        let mut chosen = lock(&self.chosen);
        if chosen.as_ref() != Some(&c) {
            *chosen = Some(c);
        }
    }

    /// A running worker's `hello`: forget the choice when it names another card than the one it
    /// was made for (the next start decides again).
    pub fn recheck(&self, hello: &GpuKernels) {
        let mut c = lock(&self.chosen);
        if c.as_ref().is_some_and(|c| !still_holds(c, hello)) {
            log::info!("ML worker: device 0 is now {}; the worker is chosen again at the next start", hello.gpu_name.as_deref().unwrap_or("another card"));
            *c = None;
        }
    }

    /// Start the worker for `exe` (located: [`exes_for`]) with `spawn`, choosing the build as the
    /// module docs say. `wait` bounds the wait for each `ready`.
    pub fn start(&self, exe: &Path, spawn: &dyn Fn(&Path) -> Result<JsonLinesProcess, String>, wait: Duration) -> Result<JsonLinesProcess, String> {
        if let Some(path) = self.cpu_exe(exe) {
            let p = spawn(&path)?;
            *lock(&self.running) = Some(path);
            return Ok(p);
        }
        let (main, sm75) = exes_for(exe, self.enabled.load(Ordering::SeqCst));
        let exes = Exes { main: main.is_some(), sm75: sm75.is_some() };
        let path_of = |w: Worker| match w {
            Worker::Main => main.clone(),
            Worker::Sm75 => sm75.clone(),
        };
        let chosen = self.chosen();
        let mut w = first(chosen.as_ref(), exes).ok_or_else(|| format!("no ML worker exe at {}", exe.display()))?;
        if !must_decide(chosen.as_ref(), exes) {
            let path = path_of(w).ok_or_else(|| format!("no ML worker exe at {}", exe.display()))?;
            let p = spawn(&path)?;
            *lock(&self.running) = Some(path);
            return Ok(p);
        }
        self.starting.store(true, Ordering::SeqCst);
        let _starting = Starting(&self.starting);
        let mut rejected: Vec<Worker> = Vec::new();
        for n in 1..=MAX_STARTS {
            let path = path_of(w).ok_or_else(|| format!("no ML worker exe at {}", exe.display()))?;
            let p = spawn(&path)?;
            // A worker that doesn't get ready is killed when `p` goes.
            let k = ready_kernels(p.wait_ready(wait)?);
            let verdict = if n == MAX_STARTS { Verdict::Keep } else { pick(w, &k, exes, &rejected) };
            let card = format!(
                "{} (compute {}, kernels {})",
                k.gpu_name.as_deref().unwrap_or("no CUDA card"),
                k.compute_cap.as_deref().unwrap_or("?"),
                k.kernel_arch.as_deref().unwrap_or("?")
            );
            match verdict {
                Verdict::Keep => {
                    log::info!("ML worker: {} on {card}", path.display());
                    *lock(&self.chosen) = Some(Chosen { uuid: k.gpu_uuid.clone(), worker: w });
                    *lock(&self.running) = Some(path);
                    return Ok(p);
                }
                Verdict::Switch { to, reject } => {
                    log::info!("ML worker: {} doesn't suit {card}; starting the {:?} build instead", path.display(), to);
                    if reject {
                        rejected.push(w);
                    }
                    // Both on one card at once would share its memory: the old one goes first.
                    p.quit_and_wait(SWITCH_WAIT);
                    w = to;
                }
            }
        }
        Err("the ML worker could not be chosen".into())
    }

    /// The warning a job gets once per worker when Candle fell back to the CPU in a CUDA build
    /// (the kernels failed their self-test): `None` before `ready` came, after the first job, or
    /// when the GPU works.
    pub fn notice(&self, p: &JsonLinesProcess) -> Option<String> {
        let mut noticed = lock(&self.noticed);
        if *noticed == p.pid() {
            return None;
        }
        let k = ready_kernels(p.ready()?);
        let probe = k.kernel_probe.filter(|probe| !probe.pass)?;
        *noticed = p.pid();
        Some(format!("The AI models run on the CPU (slow): {}", probe.reason.as_deref().unwrap_or("the GPU self-test failed")))
    }
}

#[cfg(test)]
#[path = "worker_pick_tests.rs"]
mod tests;

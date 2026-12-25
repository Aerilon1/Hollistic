//! Every child process Hollistic talks to in JSON lines: the ML worker
//! (`effectcraft-ml-worker`; an earlier version removed the Python model bridges it once shared this with).
//!
//! [`JsonLinesProcess`] starts the program with piped stdin/stdout (no console window), sends
//! its stderr to a log file, and runs one reader thread that parses each stdout line (a line that
//! isn't a JSON object becomes a `log` event, written to Hollistic's log) and routes it by `id`:
//!
//! - a **blocking** [`JsonLinesProcess::call`] waits for its own request's final event
//!   (`done`, `error` or `cancelled`), passing `progress` events to a callback that can cancel.
//!   It always has a timeout: the longest silence it accepts about its request. The render
//!   thread may only call this way; the UI thread never does.
//! - an **async** [`JsonLinesProcess::submit`] returns the id at once; its events queue up for
//!   [`JsonLinesProcess::poll`] (that id) or [`JsonLinesProcess::poll_all`] (everything, in
//!   arrival order, for a process with a single owner such as Speech Studio's bridge).
//!
//! Peers that answer strictly one request at a time without ids (the old frames bridge) use
//! [`Spec::sequential`]: an event without an id belongs to the oldest open request and ends it.
//! [`Spec::protocol`] makes the `ready` line's `protocol` field mandatory (the ML worker), and
//! [`Spec::ready`] makes [`JsonLinesProcess::spawn`] wait for `ready`.
//!
//! Dropping the process sends `quit`, closes stdin and kills it after [`Spec::grace`] (on a
//! helper thread, so a drop never blocks) — on every path, including a start that fails half way.
//!
//! Requests are written by a writer thread from a bounded queue, so a child that
//! stops reading its input can't block the caller (the UI thread submits, `Drop` sends `quit`):
//! [`JsonLinesProcess::send`] fails at once when the queue is full. A kill takes the child's
//! whole process tree on Windows (`taskkill /T`), so what it started (the worker's `curl`
//! downloads) doesn't outlive it. A stdout line where native code's output ran into a protocol
//! line (`noise{"event": …}`) still yields the event; an event about a request that is already
//! closed (a duplicate final) is dropped, never queued as a second ending.
//! [`Slot`] keeps one lazily started process per host, restarts it after it died and stops it
//! after an idle period.

use std::collections::{HashMap, HashSet, VecDeque};
use std::ffi::OsString;
use std::fs::File;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{RecvTimeoutError, Sender, SyncSender, TrySendError, channel, sync_channel};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use serde_json::{Value, json};

pub use effectcraft_ml_protocol::JobId;

/// How often a blocking call with no news asks its progress callback whether to go on.
const TICK: Duration = Duration::from_millis(250);
/// Events kept for `poll_all` / `poll` (the oldest are dropped beyond this).
const INBOX_CAP: usize = 4096;
/// Size at which a rotated log moves to `<name>.1`.
pub const ROTATE_BYTES: u64 = 5 * 1024 * 1024;
/// Lines waiting for the writer thread; past this the child isn't reading.
const WRITE_QUEUE: usize = 256;

/// `STATUS_DLL_NOT_FOUND` / `STATUS_ENTRYPOINT_NOT_FOUND`: Windows couldn't load the program.
const DLL_NOT_FOUND: i32 = 0xC000_0135_u32 as i32;
const ENTRYPOINT_NOT_FOUND: i32 = 0xC000_0139_u32 as i32;
/// The delay-load helper's exceptions (`VcppException(ERROR_SEVERITY_ERROR,
/// ERROR_MOD_NOT_FOUND / ERROR_PROC_NOT_FOUND)`): a delay-loaded DLL (the CUDA worker's cuBLAS,
/// cuRAND) didn't load or lacks a function, and the process died at the call.
pub const DELAY_LOAD_MODULE: i32 = 0xC06D_007E_u32 as i32;
pub const DELAY_LOAD_PROC: i32 = 0xC06D_007F_u32 as i32;

/// Whether exit code `code` is a delay-loaded DLL that didn't load.
pub fn is_delay_load_failure(code: Option<i32>) -> bool {
    matches!(code, Some(DELAY_LOAD_MODULE | DELAY_LOAD_PROC))
}

/// Why a process named `name` that exited with `code` stopped (`None`: killed).
pub fn exit_text(name: &str, code: Option<i32>) -> String {
    match code {
        Some(0) => format!("{name} exited"),
        Some(DLL_NOT_FOUND) | Some(ENTRYPOINT_NOT_FOUND) => format!("{name} could not start: a DLL it needs is missing or the wrong version"),
        Some(DELAY_LOAD_MODULE) | Some(DELAY_LOAD_PROC) => {
            format!("{name} stopped: a DLL it loads on first use didn't load (damaged or the wrong version)")
        }
        Some(c) if c < 0 => format!("{name} stopped (exit code {:#010x})", c as u32),
        Some(c) => format!("{name} stopped (exit code {c})"),
        None => format!("{name} was killed"),
    }
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    match m.lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    }
}

/// Called after every event (Speech Studio wakes the UI with it).
pub type Notify = Arc<dyn Fn() + Send + Sync>;

/// How to start a process and how to talk to it.
#[derive(Clone)]
pub struct Spec {
    /// For messages: "the ML worker", "the speech engine".
    pub name: String,
    pub program: PathBuf,
    pub args: Vec<OsString>,
    pub cwd: Option<PathBuf>,
    /// Added to (or replacing in) the inherited environment.
    pub env: Vec<(OsString, OsString)>,
    /// Where stderr goes.
    pub log: PathBuf,
    /// `None`: the log starts empty with every start; `Some(n)`: appended, moved to `<log>.1`
    /// once it is larger than `n` bytes.
    pub rotate: Option<u64>,
    /// [`JsonLinesProcess::spawn`] waits this long for `{"event": "ready"}`.
    pub ready: Option<Duration>,
    /// `ready` must carry `"protocol": <this>`; otherwise the process is stopped.
    pub protocol: Option<u32>,
    /// The peer answers one request at a time, without ids (see the module docs).
    pub sequential: bool,
    /// Keep events that belong to no request (`ready`, `exit`, unknown ids) for
    /// [`JsonLinesProcess::poll_all`].
    pub inbox: bool,
    /// After `quit` and closing stdin, how long the process may take to exit before it is killed.
    pub grace: Duration,
    /// Start the process at Below Normal priority (Windows `BELOW_NORMAL_PRIORITY_CLASS`).
    pub below_normal: bool,
    pub notify: Option<Notify>,
}

impl std::fmt::Debug for Spec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Spec")
            .field("name", &self.name)
            .field("program", &self.program)
            .field("args", &self.args)
            .field("cwd", &self.cwd)
            .field("env", &self.env)
            .field("log", &self.log)
            .field("rotate", &self.rotate)
            .field("ready", &self.ready)
            .field("protocol", &self.protocol)
            .field("sequential", &self.sequential)
            .field("inbox", &self.inbox)
            .field("grace", &self.grace)
            .finish_non_exhaustive()
    }
}

impl Spec {
    pub fn new(name: impl Into<String>, program: impl Into<PathBuf>, log: impl Into<PathBuf>) -> Spec {
        Spec {
            name: name.into(),
            program: program.into(),
            args: vec![],
            cwd: None,
            env: vec![],
            log: log.into(),
            rotate: None,
            ready: None,
            protocol: None,
            sequential: false,
            inbox: false,
            grace: Duration::from_secs(2),
            below_normal: false,
            notify: None,
        }
    }

    pub fn arg(mut self, a: impl Into<OsString>) -> Spec {
        self.args.push(a.into());
        self
    }

    pub fn args<I: IntoIterator<Item = A>, A: Into<OsString>>(mut self, args: I) -> Spec {
        self.args.extend(args.into_iter().map(Into::into));
        self
    }

    pub fn cwd(mut self, dir: impl Into<PathBuf>) -> Spec {
        self.cwd = Some(dir.into());
        self
    }

    pub fn env(mut self, k: impl Into<OsString>, v: impl Into<OsString>) -> Spec {
        let k = k.into();
        self.env.retain(|(x, _)| !x.eq_ignore_ascii_case(&k));
        self.env.push((k, v.into()));
        self
    }

    /// `PATH` = `dirs` (those that exist) followed by the inherited `PATH`.
    pub fn prepend_path(self, dirs: &[&Path]) -> Spec {
        let mut all: Vec<PathBuf> = dirs.iter().filter(|d| d.is_dir()).map(|d| d.to_path_buf()).collect();
        if all.is_empty() {
            return self;
        }
        all.extend(std::env::var_os("PATH").map(|p| std::env::split_paths(&p).collect::<Vec<_>>()).unwrap_or_default());
        match std::env::join_paths(all) {
            Ok(p) => self.env("PATH", p),
            Err(_) => self,
        }
    }

    pub fn rotate(mut self, bytes: u64) -> Spec {
        self.rotate = Some(bytes);
        self
    }

    pub fn ready(mut self, timeout: Duration) -> Spec {
        self.ready = Some(timeout);
        self
    }

    pub fn protocol(mut self, version: u32) -> Spec {
        self.protocol = Some(version);
        self
    }

    pub fn sequential(mut self) -> Spec {
        self.sequential = true;
        self
    }

    pub fn inbox(mut self) -> Spec {
        self.inbox = true;
        self
    }

    /// The process yields its CPU to the editor (a machine of 12 threads or fewer).
    pub fn below_normal(mut self) -> Spec {
        self.below_normal = true;
        self
    }

    pub fn grace(mut self, d: Duration) -> Spec {
        self.grace = d;
        self
    }

    pub fn notify(mut self, f: impl Fn() + Send + Sync + 'static) -> Spec {
        self.notify = Some(Arc::new(f));
        self
    }
}

/// Why a request got no answer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProcError {
    /// The process is gone (exited, killed, couldn't be written to). The message says why.
    Stopped(String),
    /// Nothing about the request within the timeout; it was cancelled.
    Timeout(String),
}

impl std::fmt::Display for ProcError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ProcError::Stopped(m) | ProcError::Timeout(m) => f.write_str(m),
        }
    }
}

impl std::error::Error for ProcError {}

#[derive(Default)]
struct State {
    /// Blocking calls waiting for their events.
    blocking: HashMap<JobId, Sender<Value>>,
    /// Submitted requests whose final event hasn't arrived.
    asyncs: HashSet<JobId>,
    /// Open requests (both kinds), oldest first.
    order: VecDeque<JobId>,
    /// Async events, and unrouted ones when the spec asks for them, in arrival order.
    inbox: VecDeque<Value>,
    ready: Option<Value>,
    exited: Option<String>,
    /// The exit code, once the process is gone and it had one.
    exit_code: Option<i32>,
    /// Last submit or final event.
    last: Option<Instant>,
    /// Open requests that don't count as activity ([`JsonLinesProcess::submit_quiet`]).
    quiet: HashSet<JobId>,
    /// The highest id opened so far: an event for a lower id that isn't open is
    /// about a closed request.
    max_id: JobId,
}

impl State {
    fn close(&mut self, id: JobId) {
        self.blocking.remove(&id);
        self.asyncs.remove(&id);
        self.order.retain(|&x| x != id);
        if !self.quiet.remove(&id) {
            self.last = Some(Instant::now());
        }
    }

    fn queue(&mut self, v: Value) {
        if self.inbox.len() >= INBOX_CAP {
            // Shed the oldest event nobody depends on (progress, log). A final event ends a job
            // and `exit` ends the process: dropping one would leave its job open forever, so those
            // are kept even past the cap (there is at most one per open request).
            match self.inbox.iter().position(|e| !is_essential(e)) {
                Some(i) => {
                    self.inbox.remove(i);
                }
                None if !is_essential(&v) => return,
                None => {}
            }
        }
        self.inbox.push_back(v);
    }
}

/// Events that must reach the owner: they end a job (`done`, `error`, `cancelled`), start the
/// process (`ready`) or end it (`exit`).
fn is_essential(v: &Value) -> bool {
    matches!(v.get("event").and_then(Value::as_str), Some("done" | "error" | "cancelled" | "ready" | "exit"))
}

struct Shared {
    name: String,
    sequential: bool,
    inbox: bool,
    protocol: Option<u32>,
    notify: Option<Notify>,
    state: Mutex<State>,
    changed: Condvar,
    child: Mutex<Option<Child>>,
}

impl Shared {
    fn ping(&self) {
        if let Some(n) = &self.notify {
            n();
        }
    }

    fn kill(&self) {
        // The child leaves the lock before the tree kill (which runs `taskkill` and may
        // take seconds): a `Drop` or `exit_reason` meanwhile finds it gone instead of waiting for it.
        let child = lock(&self.child).take();
        if let Some(mut c) = child {
            kill_tree(&mut c);
        }
    }

    /// Route one stdout line's event.
    fn route(&self, v: Value) {
        let event = v.get("event").and_then(Value::as_str).unwrap_or_default().to_string();
        match event.as_str() {
            "log" => {
                log::info!("{}: {}", self.name, v.get("text").and_then(Value::as_str).unwrap_or_default());
                return;
            }
            "ready" => {
                if let Some(want) = self.protocol {
                    let got = v.get("protocol").and_then(Value::as_u64);
                    if got != Some(u64::from(want)) {
                        let got = got.map_or_else(|| "no protocol".to_string(), |g| format!("protocol {g}"));
                        let why = format!("{} speaks {got} but Hollistic needs protocol {want} (an old program next to a new app: reinstall)", self.name);
                        log::warn!("{why}");
                        lock(&self.state).exited.get_or_insert(why);
                        self.kill();
                        self.changed.notify_all();
                        return;
                    }
                }
                let mut st = lock(&self.state);
                st.ready = Some(v.clone());
                if self.inbox {
                    st.queue(v);
                }
                drop(st);
                self.changed.notify_all();
                return;
            }
            _ => {}
        }
        let mut st = lock(&self.state);
        let explicit = v.get("id").and_then(Value::as_u64);
        let id = explicit.or_else(|| if self.sequential { st.order.front().copied() } else { None });
        let fin = self.sequential || matches!(event.as_str(), "done" | "error" | "cancelled");
        let Some(id) = id else {
            if self.inbox {
                st.queue(v);
            } else {
                log::debug!("{}: unrouted {v}", self.name);
            }
            return;
        };
        if let Some(tx) = st.blocking.get(&id) {
            let _ = tx.send(v);
            if fin {
                st.close(id);
            }
        } else if st.asyncs.contains(&id) {
            let mut v = v;
            if explicit.is_none()
                && let Some(o) = v.as_object_mut()
            {
                o.insert("id".into(), json!(id));
            }
            st.queue(v);
            if fin {
                st.close(id);
            }
        } else if self.inbox && id > st.max_id {
            st.queue(v);
        } else {
            log::debug!("{}: event for a closed request {v}", self.name);
        }
    }

    /// stdout closed: the process is gone (or going).
    fn finish(&self) {
        let (why, code) = self.exit_reason();
        let mut st = lock(&self.state);
        st.exit_code = st.exit_code.or(code);
        let why = st.exited.get_or_insert(why).clone();
        // Blocking calls see their channel close; nothing is open any more.
        st.blocking.clear();
        st.asyncs.clear();
        st.order.clear();
        st.quiet.clear();
        if self.inbox {
            st.queue(json!({"event": "exit", "message": why}));
        }
        drop(st);
        self.changed.notify_all();
        self.ping();
    }

    /// Why the process is gone, and its exit code.
    fn exit_reason(&self) -> (String, Option<i32>) {
        let deadline = Instant::now() + Duration::from_secs(1);
        loop {
            let status = match lock(&self.child).as_mut() {
                Some(c) => c.try_wait(),
                None => return (format!("{} stopped", self.name), None),
            };
            match status {
                Ok(Some(s)) => return (exit_text(&self.name, s.code()), s.code()),
                Ok(None) if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(20)),
                _ => return (format!("{} stopped", self.name), None),
            }
        }
    }
}

/// [`JsonLinesProcess::exit_watch`].
#[derive(Clone)]
pub struct ExitWatch(Arc<Shared>);

impl ExitWatch {
    /// The exit code once the process is gone (`None`: running, killed, or no code).
    pub fn exit_code(&self) -> Option<i32> {
        lock(&self.0.state).exit_code
    }
}

fn read_loop(sh: Arc<Shared>, stdout: ChildStdout) {
    let mut reader = BufReader::new(stdout);
    let mut buf = Vec::new();
    loop {
        buf.clear();
        // Bytes, not `lines()`: a line that isn't UTF-8 (a native library writing to stdout)
        // must become a log line, not end the reader while the process still runs.
        match reader.read_until(b'\n', &mut buf) {
            Ok(0) | Err(_) => break,
            Ok(_) => {}
        }
        let text = String::from_utf8_lossy(&buf);
        let line = text.trim();
        if line.is_empty() {
            continue;
        }
        let v = match serde_json::from_str::<Value>(line) {
            Ok(v) if v.is_object() => v,
            _ => match embedded_event(line) {
                // Native output ran into a protocol line: keep both.
                Some((noise, v)) => {
                    sh.route(json!({"event": "log", "text": noise}));
                    v
                }
                None => json!({"event": "log", "text": line}),
            },
        };
        sh.route(v);
        sh.ping();
    }
    sh.finish();
}

/// A protocol event inside a line that also holds other output (`noise{"event":
/// "done", …}`, a native library's text without its newline in front of it): the text before
/// it and the event. Only objects with an `event` field count, tried at each `{"` (a few).
fn embedded_event(line: &str) -> Option<(&str, Value)> {
    let mut from = 0;
    for _ in 0..8 {
        let at = from + line.get(from..)?.find("{\"")?;
        let rest = line.get(at..)?;
        if let Some(Ok(v)) = serde_json::Deserializer::from_str(rest).into_iter::<Value>().next()
            && v.get("event").is_some_and(Value::is_string)
        {
            return Some((line.get(..at)?.trim_end(), v));
        }
        from = at + 1;
    }
    None
}

/// Kill `child` and everything it started (Windows: `taskkill /F /T` while the
/// child still runs, so its children can be found; then the child itself), and reap it.
fn kill_tree(child: &mut Child) {
    #[cfg(test)]
    std::thread::sleep(Duration::from_millis(tests::KILL_PAUSE.with(std::cell::Cell::get)));
    #[cfg(windows)]
    if matches!(child.try_wait(), Ok(None)) {
        use std::os::windows::process::CommandExt;
        let sysroot = std::env::var_os("SystemRoot").filter(|v| !v.is_empty()).map_or_else(|| PathBuf::from(r"C:\Windows"), PathBuf::from);
        let mut tk = Command::new(sysroot.join("System32").join("taskkill.exe"));
        tk.args(["/F", "/T", "/PID", &child.id().to_string()]).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
        // CREATE_NO_WINDOW
        tk.creation_flags(0x0800_0000);
        if let Ok(mut t) = tk.spawn() {
            // fix-flaky 17 — 30 s, not 5: on a loaded machine `taskkill` itself takes seconds,
            // and cutting it off left the grandchildren alive (only the child died below). A hung
            // `taskkill` is still bounded.
            let deadline = Instant::now() + Duration::from_secs(30);
            while matches!(t.try_wait(), Ok(None)) && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(10));
            }
            let _ = t.kill();
            let _ = t.wait();
        }
    }
    let _ = child.kill();
    let _ = child.wait();
}

/// Open (create, or append to and rotate) a log file.
pub fn open_log(path: &Path, rotate: Option<u64>) -> Result<File, String> {
    let fail = |e: std::io::Error| format!("{}: {e}", path.display());
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(fail)?;
    }
    match rotate {
        None => File::create(path).map_err(fail),
        Some(max) => {
            if std::fs::metadata(path).is_ok_and(|m| m.len() > max) {
                let mut old = path.as_os_str().to_owned();
                old.push(".1");
                // Rename over `.1` (it replaces it in one step): deleting `.1` first
                // lost the old log whenever the rename then failed (another instance has the file
                // open without delete sharing).
                let _ = std::fs::rename(path, &old);
            }
            std::fs::OpenOptions::new().create(true).append(true).open(path).map_err(fail)
        }
    }
}

/// The variable a CUDA child (the ML worker's Candle and ONNX Runtime) gets so that
/// its device 0 is the NVIDIA GPU in the lowest PCI slot, the rule
/// `effectcraft_gpu` and `effectcraft-nvcodec` use for the window and NVENC. CUDA's default
/// (`FASTEST_FIRST`) order put the 2080 Ti first on some boots. `inherited`: this process's own
/// `CUDA_DEVICE_ORDER`; a value the user set stays (an empty one counts as unset).
fn cuda_device_order(inherited: Option<&std::ffi::OsStr>) -> Option<(&'static str, &'static str)> {
    inherited.is_none_or(|v| v.is_empty()).then_some(("CUDA_DEVICE_ORDER", "PCI_BUS_ID"))
}

/// The last `n` lines of a log file (empty when unreadable).
pub fn log_tail(path: &Path, n: usize) -> String {
    std::fs::read_to_string(path).map(|s| s.lines().rev().take(n).collect::<Vec<_>>().into_iter().rev().collect::<Vec<_>>().join("\n")).unwrap_or_default()
}

/// A running JSON-lines process. See the module docs.
pub struct JsonLinesProcess {
    shared: Arc<Shared>,
    /// The writer thread's queue (`None` once closed); see the module docs.
    stdin: Mutex<Option<SyncSender<String>>>,
    /// Why the writer thread stopped writing (the pipe broke).
    broken: Arc<Mutex<Option<String>>>,
    next: AtomicU64,
    pid: u32,
    log: PathBuf,
    grace: Duration,
}

/// The Windows creation flags: no console window, and Below Normal priority when asked.
pub(crate) fn creation_flags(below_normal: bool) -> u32 {
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    const BELOW_NORMAL_PRIORITY_CLASS: u32 = 0x0000_4000;
    if below_normal { CREATE_NO_WINDOW | BELOW_NORMAL_PRIORITY_CLASS } else { CREATE_NO_WINDOW }
}

impl JsonLinesProcess {
    /// Start `spec`'s program (and wait for `ready` when [`Spec::ready`] is set).
    pub fn spawn(spec: Spec) -> Result<JsonLinesProcess, String> {
        let err = open_log(&spec.log, spec.rotate)?;
        let mut cmd = Command::new(&spec.program);
        cmd.args(&spec.args).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::from(err));
        if let Some(d) = &spec.cwd {
            cmd.current_dir(d);
        }
        // Device 0 of the child's CUDA is the lowest PCI slot (the RTX 5060 Ti), not
        // whichever card the driver lists first on this boot. `spec.env` below can override.
        if let Some((k, v)) = cuda_device_order(std::env::var_os("CUDA_DEVICE_ORDER").as_deref()) {
            cmd.env(k, v);
        }
        for (k, v) in &spec.env {
            cmd.env(k, v);
        }
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            // CREATE_NO_WINDOW: no console window flashing up.
            cmd.creation_flags(creation_flags(spec.below_normal));
        }
        let child = cmd.spawn().map_err(|e| format!("could not start {} ({}): {e}", spec.name, spec.program.display()))?;
        Self::adopt(child, spec)
    }

    /// Take over a started child. From here on every failure kills it.
    fn adopt(mut child: Child, spec: Spec) -> Result<JsonLinesProcess, String> {
        let pid = child.id();
        let stdin = child.stdin.take();
        let stdout = child.stdout.take();
        let shared = Arc::new(Shared {
            name: spec.name.clone(),
            sequential: spec.sequential,
            inbox: spec.inbox,
            protocol: spec.protocol,
            notify: spec.notify.clone(),
            state: Mutex::new(State::default()),
            changed: Condvar::new(),
            child: Mutex::new(Some(child)),
        });
        let broken: Arc<Mutex<Option<String>>> = Arc::default();
        let (tx, rx) = sync_channel::<String>(WRITE_QUEUE);
        let p = JsonLinesProcess {
            shared,
            stdin: Mutex::new(Some(tx)),
            broken: broken.clone(),
            next: AtomicU64::new(1),
            pid,
            log: spec.log.clone(),
            grace: spec.grace,
        };
        let (Some(stdout), Some(stdin)) = (stdout, stdin) else {
            p.kill();
            return Err(format!("{} has no pipes", spec.name));
        };
        let name = spec.name.clone();
        if let Err(e) = std::thread::Builder::new().name("jsonl-writer".into()).spawn(move || write_loop(&name, stdin, &rx, &broken)) {
            p.kill();
            return Err(format!("could not start the writer thread for {}: {e}", spec.name));
        }
        let sh = p.shared.clone();
        if let Err(e) = std::thread::Builder::new().name("jsonl-reader".into()).spawn(move || read_loop(sh, stdout)) {
            p.kill();
            return Err(format!("could not start the reader thread for {}: {e}", spec.name));
        }
        if let Some(t) = spec.ready
            && let Err(e) = p.wait_ready(t)
        {
            p.kill();
            return Err(e);
        }
        // Idle from now on, not since forever: a slot mustn't stop a process that was just
        // started before its first request arrives.
        lock(&p.shared.state).last.get_or_insert_with(Instant::now);
        Ok(p)
    }

    /// Wait until the process said `ready` (its `ready` event), it exited, or `timeout` passed.
    pub fn wait_ready(&self, timeout: Duration) -> Result<Value, String> {
        let deadline = Instant::now() + timeout;
        let mut st = lock(&self.shared.state);
        loop {
            if let Some(r) = &st.ready {
                return Ok(r.clone());
            }
            if let Some(why) = &st.exited {
                return Err(format!("{} (while starting)", why));
            }
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Err(format!("{} did not start within {} s", self.shared.name, timeout.as_secs()));
            }
            st = match self.shared.changed.wait_timeout(st, left) {
                Ok((g, _)) => g,
                Err(p) => p.into_inner().0,
            };
        }
    }

    pub fn pid(&self) -> u32 {
        self.pid
    }

    pub fn name(&self) -> &str {
        &self.shared.name
    }

    /// The stderr log.
    pub fn log(&self) -> &Path {
        &self.log
    }

    /// The `ready` event, once it came.
    pub fn ready(&self) -> Option<Value> {
        lock(&self.shared.state).ready.clone()
    }

    /// Why the process is gone (`None`: it is running).
    pub fn exited(&self) -> Option<String> {
        lock(&self.shared.state).exited.clone()
    }

    /// A handle that tells the exit code after this process (and its handle) is gone.
    pub fn exit_watch(&self) -> ExitWatch {
        ExitWatch(self.shared.clone())
    }

    /// Open requests.
    pub fn pending(&self) -> usize {
        lock(&self.shared.state).order.len()
    }

    pub fn is_pending(&self, id: JobId) -> bool {
        lock(&self.shared.state).order.contains(&id)
    }

    /// How long nothing has been asked or answered (`None` while a request is open).
    pub fn idle_for(&self) -> Option<Duration> {
        let st = lock(&self.shared.state);
        if !st.order.is_empty() {
            return None;
        }
        Some(st.last.map_or(Duration::MAX, |t| t.elapsed()))
    }

    /// Queue one line for the writer thread. Never waits: a child whose input is full (it
    /// stopped reading) is an error, like one that is gone.
    pub fn send(&self, msg: &Value) -> Result<(), ProcError> {
        if let Some(why) = lock(&self.broken).clone() {
            return Err(ProcError::Stopped(why));
        }
        let g = lock(&self.stdin);
        let Some(tx) = g.as_ref() else {
            return Err(ProcError::Stopped(format!("{} is not running", self.shared.name)));
        };
        match tx.try_send(msg.to_string()) {
            Ok(()) => Ok(()),
            Err(TrySendError::Full(_)) => Err(ProcError::Stopped(format!("{} is not reading its requests", self.shared.name))),
            Err(TrySendError::Disconnected(_)) => {
                Err(ProcError::Stopped(lock(&self.broken).clone().unwrap_or_else(|| format!("{} stopped", self.shared.name))))
            }
        }
    }

    /// Register a request and write it with a fresh id.
    fn open(&self, msg: Value, tx: Option<Sender<Value>>) -> Result<JobId, ProcError> {
        self.open_as(msg, tx, false)
    }

    fn open_as(&self, msg: Value, tx: Option<Sender<Value>>, quiet: bool) -> Result<JobId, ProcError> {
        let id = self.next.fetch_add(1, Ordering::SeqCst);
        {
            let mut st = lock(&self.shared.state);
            if let Some(why) = &st.exited {
                return Err(ProcError::Stopped(why.clone()));
            }
            match tx {
                Some(tx) => {
                    st.blocking.insert(id, tx);
                }
                None => {
                    st.asyncs.insert(id);
                }
            }
            st.order.push_back(id);
            st.max_id = st.max_id.max(id);
            if quiet {
                st.quiet.insert(id);
            } else {
                st.last = Some(Instant::now());
            }
        }
        let mut msg = if msg.is_object() { msg } else { json!({}) };
        msg["id"] = json!(id);
        if let Err(e) = self.send(&msg) {
            lock(&self.shared.state).close(id);
            return Err(e);
        }
        Ok(id)
    }

    /// Send `msg` (an object with `cmd`; the id is added) and wait for its final event, which is
    /// returned whatever it is (`done`, `error`, `cancelled`, or for a sequential peer its
    /// reply). `progress` gets each progress event, and `None` every 250 ms of silence; returning
    /// false cancels the request (the call then still waits for its final event). `timeout` is
    /// the longest silence about this request: then it is cancelled and the call fails (a
    /// sequential peer is stopped, since its next reply would be this one's).
    pub fn call(&self, msg: Value, progress: &mut dyn FnMut(Option<&Value>) -> bool, timeout: Duration) -> Result<Value, ProcError> {
        self.call_opened(msg, &mut |_| {}, progress, timeout)
    }

    /// [`call`](Self::call), telling `opened` the request's id once it was sent.
    pub fn call_opened(
        &self,
        msg: Value,
        opened: &mut dyn FnMut(JobId),
        progress: &mut dyn FnMut(Option<&Value>) -> bool,
        timeout: Duration,
    ) -> Result<Value, ProcError> {
        let (tx, rx) = channel();
        let id = self.open(msg, Some(tx))?;
        opened(id);
        let mut heard = Instant::now();
        let mut cancelled = false;
        loop {
            let left = timeout.saturating_sub(heard.elapsed());
            match rx.recv_timeout(left.min(TICK)) {
                Ok(v) => {
                    let event = v.get("event").and_then(Value::as_str).unwrap_or_default();
                    if self.shared.sequential || matches!(event, "done" | "error" | "cancelled") {
                        return Ok(v);
                    }
                    heard = Instant::now();
                    if !cancelled && !progress(Some(&v)) {
                        cancelled = true;
                        self.cancel(id);
                    }
                }
                Err(RecvTimeoutError::Timeout) => {
                    if heard.elapsed() >= timeout {
                        self.cancel(id);
                        lock(&self.shared.state).close(id);
                        let why = format!("{} did not answer within {} s", self.shared.name, timeout.as_secs_f64().round());
                        if self.shared.sequential {
                            lock(&self.shared.state).exited.get_or_insert(why.clone());
                            self.shared.kill();
                        }
                        return Err(ProcError::Timeout(why));
                    }
                    if !cancelled && !progress(None) {
                        cancelled = true;
                        self.cancel(id);
                    }
                }
                Err(RecvTimeoutError::Disconnected) => {
                    return Err(ProcError::Stopped(self.exited().unwrap_or_else(|| format!("{} stopped", self.shared.name))));
                }
            }
        }
    }

    /// Send `msg` without waiting: its events queue for [`poll`](Self::poll).
    pub fn submit(&self, msg: Value) -> Result<JobId, ProcError> {
        self.open(msg, None)
    }

    /// [`submit`](Self::submit) for a status query: neither sending it nor its
    /// answer counts as activity, so polling a worker (the AI panel's video-memory meter) doesn't
    /// keep an idle one from stopping.
    pub fn submit_quiet(&self, msg: Value) -> Result<JobId, ProcError> {
        self.open_as(msg, None, true)
    }

    /// Ask the process to stop request `id` at its next checkpoint (`{"cmd": "cancel", "job": id}`).
    pub fn cancel(&self, id: JobId) {
        let _ = self.send(&json!({"cmd": "cancel", "job": id}));
    }

    /// Stop routing request `id`: later events about it are dropped (a dropped async handle).
    pub fn forget(&self, id: JobId) {
        let mut st = lock(&self.shared.state);
        if st.order.contains(&id) {
            st.close(id);
        }
        st.inbox.retain(|v| v.get("id").and_then(Value::as_u64) != Some(id));
    }

    /// The queued events of async request `id`.
    pub fn poll(&self, id: JobId) -> Vec<Value> {
        let mut st = lock(&self.shared.state);
        let mut out = vec![];
        st.inbox.retain(|v| {
            if v.get("id").and_then(Value::as_u64) == Some(id) {
                out.push(v.clone());
                false
            } else {
                true
            }
        });
        out
    }

    /// Every queued event, oldest first: async requests' events, and with [`Spec::inbox`]
    /// `ready`, events for unknown ids and a final `{"event": "exit", "message": …}`.
    pub fn poll_all(&self) -> Vec<Value> {
        lock(&self.shared.state).inbox.drain(..).collect()
    }

    /// Kill it (and what it started) now, and reap it.
    /// End a process with a stuck request now, not when its last caller lets go
    /// (a caller queued behind the stuck request hears heartbeats for ever): every caller still in it
    /// gets `why`.
    pub fn end_stuck(&self, why: String) {
        lock(&self.shared.state).exited.get_or_insert(why);
        self.kill();
    }

    pub fn kill(&self) {
        lock(&self.stdin).take();
        if let Some(mut c) = lock(&self.shared.child).take() {
            kill_tree(&mut c);
        }
    }

    /// Ask it to quit and wait until it is gone (its stdout closed), killing it
    /// when `grace` passes first. Whether it ended.
    pub fn quit_and_wait(&self, grace: Duration) -> bool {
        let _ = self.send(&json!({"cmd": "quit"}));
        lock(&self.stdin).take();
        if self.wait_exit(grace) {
            return true;
        }
        self.kill();
        self.wait_exit(grace)
    }

    /// Wait until the process is gone or `timeout` passed; whether it is gone.
    fn wait_exit(&self, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        let mut st = lock(&self.shared.state);
        loop {
            if st.exited.is_some() {
                return true;
            }
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return false;
            }
            st = match self.shared.changed.wait_timeout(st, left) {
                Ok((g, _)) => g,
                Err(p) => p.into_inner().0,
            };
        }
    }
}

/// The writer thread: lines from `rx` to the child's stdin, until the queue closes
/// (then stdin closes, which also ends the child) or a write fails (`broken` says why).
fn write_loop(name: &str, mut stdin: ChildStdin, rx: &std::sync::mpsc::Receiver<String>, broken: &Mutex<Option<String>>) {
    for line in rx {
        if let Err(e) = writeln!(stdin, "{line}").and_then(|()| stdin.flush()) {
            lock(broken).get_or_insert_with(|| format!("{name} stopped: {e}"));
            return;
        }
    }
}

impl Drop for JsonLinesProcess {
    fn drop(&mut self) {
        let _ = self.send(&json!({"cmd": "quit"}));
        // Closing stdin also ends the process.
        lock(&self.stdin).take();
        let Some(mut child) = lock(&self.shared.child).take() else { return };
        if matches!(child.try_wait(), Ok(Some(_))) {
            return;
        }
        // A zero grace kills at once, but on the helper thread too: the tree kill
        // runs `taskkill`, which a drop on the UI thread mustn't wait for.
        let grace = self.grace;
        let reaped = Arc::new(Mutex::new(Some(child)));
        let r2 = reaped.clone();
        let spawned = std::thread::Builder::new().name("jsonl-reaper".into()).spawn(move || {
            let deadline = Instant::now() + grace;
            while Instant::now() < deadline {
                let done = lock(&r2).as_mut().is_none_or(|c| matches!(c.try_wait(), Ok(Some(_))));
                if done {
                    return;
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            if let Some(mut c) = lock(&r2).take() {
                kill_tree(&mut c);
            }
        });
        if spawned.is_err()
            && let Some(mut c) = lock(&reaped).take()
        {
            kill_tree(&mut c);
        }
    }
}

type Starter = Box<dyn Fn() -> Result<JsonLinesProcess, String> + Send + Sync>;

pub(crate) struct SlotInner {
    start: Starter,
    /// Zero: never stop for idleness.
    idle: Duration,
    keep: AtomicBool,
    pub(crate) cur: Mutex<Option<Arc<JsonLinesProcess>>>,
    /// Why the last process ended by itself (died, was refused for its protocol) rather than being
    /// stopped for idleness or on purpose; cleared by the next successful start.
    died: Mutex<Option<String>>,
}

impl SlotInner {
    fn reap(&self) -> bool {
        if self.idle.is_zero() || self.keep.load(Ordering::SeqCst) {
            return false;
        }
        // Never wait here: a start in progress holds the lock.
        let Ok(mut g) = self.cur.try_lock() else { return false };
        let stop = g.as_ref().is_some_and(|p| p.exited().is_some() || p.idle_for().is_some_and(|d| d > self.idle));
        if stop {
            if let Some(why) = g.as_ref().and_then(|p| p.exited()) {
                *lock(&self.died) = Some(why);
            }
            *g = None;
        }
        stop
    }
}

/// One lazily started process: [`Slot::get`] starts it (again, after it died or idled out), and
/// a background thread stops it after `idle` without requests (frees the models' memory).
#[derive(Clone)]
pub struct Slot {
    inner: Arc<SlotInner>,
}

impl Slot {
    pub fn new(idle: Duration, start: impl Fn() -> Result<JsonLinesProcess, String> + Send + Sync + 'static) -> Slot {
        let inner = Arc::new(SlotInner { start: Box::new(start), idle, keep: AtomicBool::new(false), cur: Mutex::new(None), died: Mutex::new(None) });
        if !idle.is_zero() {
            let weak = Arc::downgrade(&inner);
            let period = (idle / 4).clamp(Duration::from_millis(50), Duration::from_secs(5));
            let _ = std::thread::Builder::new().name("jsonl-idle".into()).spawn(move || {
                loop {
                    std::thread::sleep(period);
                    let Some(inner) = weak.upgrade() else { return };
                    inner.reap();
                }
            });
        }
        Slot { inner }
    }

    /// The running process, started if needed. Blocks while it starts.
    pub fn get(&self) -> Result<Arc<JsonLinesProcess>, String> {
        let mut g = lock(&self.inner.cur);
        if let Some(p) = g.as_ref()
            && p.exited().is_none()
        {
            return Ok(p.clone());
        }
        if let Some(why) = g.as_ref().and_then(|p| p.exited()) {
            *lock(&self.inner.died) = Some(why);
        }
        *g = None;
        let p = Arc::new((self.inner.start)()?);
        *lock(&self.inner.died) = None;
        *g = Some(p.clone());
        Ok(p)
    }

    /// Why the process ended by itself (it crashed, or its `ready` showed the wrong protocol),
    /// until a new one starts. `None` after an idle stop or [`Slot::stop`], and while one runs.
    /// Never waits.
    pub fn died(&self) -> Option<String> {
        if let Ok(g) = self.inner.cur.try_lock()
            && let Some(why) = g.as_ref().and_then(|p| p.exited())
        {
            return Some(why);
        }
        lock(&self.inner.died).clone()
    }

    /// The running process, without starting one (`None` also while one is starting).
    pub fn current(&self) -> Option<Arc<JsonLinesProcess>> {
        self.inner.cur.try_lock().ok().and_then(|g| g.as_ref().filter(|p| p.exited().is_none()).cloned())
    }

    /// [`Slot::current`] that tells "none running" (`Ok(None)`) from "can't tell
    /// now" (`Err(())`: a start in progress or another caller holds the slot for a moment).
    #[allow(clippy::result_unit_err)]
    pub fn try_current(&self) -> Result<Option<Arc<JsonLinesProcess>>, ()> {
        match self.inner.cur.try_lock() {
            Ok(g) => Ok(g.as_ref().filter(|p| p.exited().is_none()).cloned()),
            Err(std::sync::TryLockError::Poisoned(p)) => Ok(p.into_inner().as_ref().filter(|p| p.exited().is_none()).cloned()),
            Err(std::sync::TryLockError::WouldBlock) => Err(()),
        }
    }

    /// Stop the process because it is unusable (`why` is what [`Slot::died`] reports).
    pub fn fail(&self, why: String) {
        *lock(&self.inner.cur) = None;
        *lock(&self.inner.died) = Some(why);
    }

    /// Stop the process (it ends once the last caller holding it lets go).
    pub fn stop(&self) {
        *lock(&self.inner.cur) = None;
        *lock(&self.inner.died) = None;
    }

    /// Take the process out of the slot (as [`Slot::stop`]) and hand it to the caller,
    /// waiting for the slot when another caller holds it for a moment. `None`: none was there.
    pub fn take_current(&self) -> Option<Arc<JsonLinesProcess>> {
        let p = lock(&self.inner.cur).take();
        *lock(&self.inner.died) = None;
        p
    }

    /// While set, idleness doesn't stop the process.
    pub fn set_keep(&self, keep: bool) {
        self.inner.keep.store(keep, Ordering::SeqCst);
    }

    /// The slot's state, for tests that hold its lock.
    #[cfg(test)]
    pub(crate) fn inner_for_tests(&self) -> &SlotInner {
        &self.inner
    }

    /// Stop the process now if it has been idle too long (what the background thread does).
    pub fn reap_idle(&self) -> bool {
        self.inner.reap()
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    thread_local! {
        /// Milliseconds the calling thread's tree kills pause (to catch locks held across them).
        pub(crate) static KILL_PAUSE: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    }

    /// Whether process `pid` is still running.
    pub(crate) fn alive(pid: u32) -> bool {
        #[cfg(windows)]
        {
            // fix-flaky 17 — `tasklist` failing to start (a loaded machine) is retried, not
            // read as "not running".
            for _ in 0..20 {
                if let Ok(o) = Command::new("tasklist").args(["/FI", &format!("PID eq {pid}"), "/NH", "/FO", "CSV"]).output() {
                    return String::from_utf8_lossy(&o.stdout).contains(&format!("\"{pid}\""));
                }
                std::thread::sleep(Duration::from_millis(250));
            }
            false
        }
        #[cfg(not(windows))]
        {
            Command::new("kill").args(["-0", &pid.to_string()]).status().is_ok_and(|s| s.success())
        }
    }

    pub(crate) fn wait_dead(pid: u32) -> bool {
        // fix-flaky 17 — 60 s: every `tasklist` takes seconds on a loaded machine.
        let deadline = Instant::now() + Duration::from_secs(60);
        while Instant::now() < deadline {
            if !alive(pid) {
                return true;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        false
    }

    fn scratch(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("effectcraft-proc-test-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// The fake frame worker's memory: the frame keys it holds and the pairs whose flow it kept.
    type Kept = Mutex<(HashSet<u64>, HashSet<(u64, u64)>)>;

    /// This test binary, re-run as [`fake_child`] in `mode`.
    pub(crate) fn fake(mode: &str, name: &str) -> Spec {
        let exe = std::env::current_exe().unwrap();
        Spec::new(format!("the fake {mode} child"), exe, scratch(name).join("stderr.log"))
            .args(["--exact", "proc::tests::fake_child", "--ignored", "--nocapture", "--test-threads=1", "-q"])
            .env("EC_PROC_FAKE", mode)
            .env("EC_PROC_FAKE_PIDFILE", scratch(name).join("pid"))
    }

    /// The other tests' child process (does nothing in a normal test run).
    #[test]
    #[ignore = "a child process for the proc tests"]
    fn fake_child() {
        let Some(mode) = std::env::var_os("EC_PROC_FAKE").map(|m| m.to_string_lossy().into_owned()) else { return };
        if let Some(f) = std::env::var_os("EC_PROC_FAKE_PIDFILE") {
            std::fs::write(f, std::process::id().to_string()).unwrap();
        }
        let say = |v: Value| {
            let mut o = std::io::stdout().lock();
            let _ = writeln!(o, "{v}");
            let _ = o.flush();
        };
        let pid = std::process::id();
        match mode.as_str() {
            "silent" => loop {
                std::thread::sleep(Duration::from_secs(1));
            },
            // Never says `ready`, but ends when its stdin closes (a test that
            // drops it leaves no process behind).
            "mute" => for _ in std::io::stdin().lock().lines() {},
            "stubborn" => {
                say(json!({"event": "ready", "pid": pid, "protocol": 1}));
                loop {
                    std::thread::sleep(Duration::from_secs(1));
                }
            }
            "badproto" => say(json!({"event": "ready", "pid": pid, "protocol": 99})),
            // Dies as a delay-loaded DLL that didn't load does.
            "delayload" => std::process::exit(DELAY_LOAD_MODULE),
            // Reports the CUDA device order it was started with.
            "cudaorder" => {
                say(json!({"event": "ready", "pid": pid, "protocol": 1, "cudaDeviceOrder": std::env::var("CUDA_DEVICE_ORDER").ok()}));
                loop {
                    std::thread::sleep(Duration::from_secs(1));
                }
            }
            // A child that started a child of its own (the worker's curl).
            "grandparent" => {
                let mut pidfile = std::env::var_os("EC_PROC_FAKE_PIDFILE").unwrap();
                pidfile.push(".grand");
                #[allow(clippy::zombie_processes)] // killed with this process tree by the test
                let _grandchild = Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", "proc::tests::fake_child", "--ignored", "--nocapture", "--test-threads=1", "-q"])
                    .env("EC_PROC_FAKE", "silent")
                    .env("EC_PROC_FAKE_PIDFILE", pidfile)
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .spawn()
                    .unwrap();
                say(json!({"event": "ready", "pid": pid, "protocol": 1}));
                loop {
                    std::thread::sleep(Duration::from_secs(1));
                }
            }
            "die" => {
                say(json!({"event": "ready", "pid": pid, "protocol": 1}));
                std::process::exit(3);
            }
            _ => {
                eprintln!("fake child {mode} started");
                let mut ready = json!({"event": "ready", "pid": pid, "protocol": 1});
                // `EC_PROC_FAKE_READY`: more fields for `ready` (a worker's kernel facts).
                if let Some(Value::Object(more)) = std::env::var("EC_PROC_FAKE_READY").ok().and_then(|s| serde_json::from_str::<Value>(&s).ok())
                    && let Some(o) = ready.as_object_mut()
                {
                    o.extend(more);
                }
                say(ready);
                println!("a line that is not JSON");
                if mode == "binary" {
                    // Not UTF-8 (cp1252 text from a native library).
                    let mut o = std::io::stdout().lock();
                    let _ = o.write_all(b"caf\xe9 \xff\xfe\n");
                    let _ = o.flush();
                }
                let noid = mode == "noid";
                let cancelled: Arc<Mutex<HashSet<u64>>> = Arc::default();
                // Request `id` waits `ms` in the model lane with queued heartbeats
                // every 200 ms; `false`: it was cancelled meanwhile (answered).
                // And it is listed in `waiting` meanwhile (the fake `queue` shows it).
                let waiting: Arc<Mutex<Vec<(u64, &'static str)>>> = Arc::default();
                let in_line = move |id: u64, cmd: &'static str, c: &Mutex<HashSet<u64>>, w: &Mutex<Vec<(u64, &'static str)>>, ms: u64| -> bool {
                    lock(w).push((id, cmd));
                    let t0 = Instant::now();
                    let mut beat: Option<Instant> = None;
                    let leave = |ok: bool| {
                        lock(w).retain(|(i, _)| *i != id);
                        ok
                    };
                    while t0.elapsed() < Duration::from_millis(ms) {
                        if lock(c).contains(&id) {
                            say(json!({"id": id, "event": "cancelled"}));
                            return leave(false);
                        }
                        if beat.is_none_or(|b| b.elapsed() >= Duration::from_millis(200)) {
                            beat = Some(Instant::now());
                            let queued = json!({"position": 1, "ahead": 1});
                            say(json!({"id": id, "event": "progress", "fraction": -1.0, "message": "Waiting for speech recognition", "queued": queued}));
                        }
                        std::thread::sleep(Duration::from_millis(20));
                    }
                    leave(true)
                };
                let queue_ms = std::env::var("EC_PROC_FAKE_QUEUE_MS").ok().and_then(|v| v.parse::<u64>().ok());
                // `EC_PROC_FAKE_RECORD`: every line read is appended to that file.
                let record = std::env::var_os("EC_PROC_FAKE_RECORD").map(PathBuf::from);
                // `EC_PROC_FAKE_FLOW_PAD` (a pad multiple): `interp` rejects a
                // `flowFile` that isn't on the grid of frames padded to it, as the worker does.
                // `EC_PROC_FAKE_FRAMES=track`: a worker that keeps frames by key and their pair's
                // flow; it counts its flow-graph runs as `{"cmd":"graph-run"}` lines in the record.
                let flow_pad = std::env::var("EC_PROC_FAKE_FLOW_PAD").ok().and_then(|v| v.parse::<u64>().ok());
                let track = std::env::var("EC_PROC_FAKE_FRAMES").is_ok_and(|v| v == "track");
                let kept: Arc<Kept> = Arc::default();
                // The keys of a request's frames, keeping those it sends; `None`: one is neither sent nor kept.
                let frames_of = |msg: &Value, kept: &Kept| -> Option<(u64, u64)> {
                    let key = |k: &str| msg[k].as_u64().unwrap_or(0);
                    let (ka, kb) = (key("aKey"), key("bKey"));
                    let mut held = lock(kept);
                    for (file, k) in [("a", ka), ("b", kb)] {
                        if msg[file].as_str().is_some() {
                            if k != 0 {
                                held.0.insert(k);
                            }
                        } else if !held.0.contains(&k) {
                            return None;
                        }
                    }
                    Some((ka, kb))
                };
                // One flow-graph run for the pair, unless its flow is kept.
                let graph = |keys: (u64, u64), kept: &Kept, record: &Option<PathBuf>| {
                    let mut held = lock(kept);
                    if keys.0 != 0 && keys.1 != 0 && held.1.contains(&keys) {
                        return;
                    }
                    held.1.insert(keys);
                    if let Some(f) = record
                        && let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(f)
                    {
                        let _ = writeln!(f, "{}", json!({"cmd": "graph-run"}));
                    }
                };
                // The passes the fake `cutoutPropagate` holds; whether it lost one.
                let (mut cut_banks, mut cut_missed) = (HashSet::<u64>::new(), false);
                let first_upscale = AtomicBool::new(false);
                for line in std::io::stdin().lock().lines() {
                    let Ok(line) = line else { break };
                    if let Some(f) = &record
                        && let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(f)
                    {
                        let _ = writeln!(f, "{line}");
                    }
                    let msg: Value = serde_json::from_str(&line).unwrap();
                    let id = msg["id"].as_u64().unwrap_or(0);
                    match msg["cmd"].as_str().unwrap_or("") {
                        "quit" => {
                            // `EC_PROC_FAKE_QUIT_MS`: a worker that takes that long to quit.
                            if let Some(ms) = std::env::var("EC_PROC_FAKE_QUIT_MS").ok().and_then(|v| v.parse::<u64>().ok()) {
                                std::thread::sleep(Duration::from_millis(ms));
                            }
                            std::process::exit(0)
                        }
                        "cancel" => {
                            lock(&cancelled).insert(msg["job"].as_u64().unwrap_or(0));
                        }
                        "hello" if mode == "hello99" => say(json!({"id": id, "event": "done", "result": {"protocol": 99, "pid": pid, "device": "cpu"}})),
                        // A frame worker whose model lane is busy: each `interp`
                        // waits `EC_PROC_FAKE_QUEUE_MS` behind another job with queued heartbeats
                        // every 200 ms (cancel ends it), then writes blank frames; `upscale`
                        // never answers (but a cancel) unless `EC_PROC_FAKE_QUEUE_MS` is set.
                        // A worker whose profile budget follows `aiMemory`.
                        "hello" if mode == "mlprofile" => {
                            let setting = msg["aiMemory"].as_str().unwrap_or("automatic");
                            let budget: u64 = match setting {
                                "conservative" => 6_000_000_000,
                                "generous" => 12_000_000_000,
                                _ => 9_000_000_000,
                            };
                            // And the hardware allowance's video memory caps it.
                            let budget = match msg["allowance"]["vram"].as_u64() {
                                Some(v) => budget.min(v.saturating_sub(msg["allowance"]["editorVram"].as_u64().unwrap_or(0))),
                                None => budget,
                            };
                            let profile = json!({"label": "fake", "setting": setting, "device": "cuda", "budget": budget});
                            say(json!({"id": id, "event": "done", "result": {"protocol": 1, "pid": pid, "device": "cpu", "profile": profile}}));
                        }
                        "hello" if mode == "mlframes" || mode == "mlold" => say(
                            json!({"id": id, "event": "done", "result": {"protocol": 1, "pid": pid, "device": "cpu", "ort": {"available": true, "cuda": false}, "scheduler": mode == "mlframes", "profile": std::env::var("EC_PROC_FAKE_MAX_RESIDENT").ok().and_then(|v| v.parse::<u32>().ok()).map(|m| json!({"label": "fake", "setting": "automatic", "device": "cuda", "budget": 5_476_000_000u64, "maxResident": m}))}}),
                        ),
                        // `EC_PROC_FAKE_UNLOADS` (comma separated) are the models it had loaded.
                        "unload" if mode == "mlframes" => {
                            let loaded: Vec<String> =
                                std::env::var("EC_PROC_FAKE_UNLOADS").unwrap_or_default().split(',').filter(|m| !m.is_empty()).map(str::to_string).collect();
                            say(json!({"id": id, "event": "done", "result": {"unloaded": loaded}}));
                        }
                        // `queue`: a long job of its own runs, the requests waiting in line behind it.
                        "queue" if mode == "mlframes" => {
                            let waits: Vec<Value> =
                                lock(&waiting).iter().map(|(i, c)| json!({"id": i, "cmd": c, "class": "viewer", "rank": 0, "waitedMs": 120})).collect();
                            let running = json!({"id": 9000, "cmd": "recognise", "class": "user", "rank": 0, "waitedMs": 0, "elapsedMs": 5000, "fraction": 0.5, "message": "Transcribing"});
                            say(json!({"id": id, "event": "done", "result": {"running": running, "waiting": waits}}));
                        }
                        // A worker from before `queue`.
                        "queue" if mode == "mlold" => say(json!({"id": id, "event": "error", "error": "unknown command \"queue\"", "kind": "bad_request"})),
                        // `memory`: one loaded model and its measured costs.
                        "memory" if mode == "mlframes" => {
                            let peaks = json!([{"bucket": "1080p", "bytes": 2_000_000_000u64, "runMs": 30, "runs": 5}]);
                            let costs = json!([{"id": "rife4.25-fp16", "weights": 40_000_000, "loadMs": 700, "peaks": peaks}]);
                            let r = json!({"budget": 13_600_000_000u64, "reserve": 2_400_000_000u64, "free": 9_000_000_000u64, "total": 16_000_000_000u64,
                                "loaded": [{"id": "rife4.25-fp16", "cost": 2_100_000_000u64}], "costs": costs});
                            say(json!({"id": id, "event": "done", "result": r}));
                        }
                        // A worker from before `memory`.
                        "memory" if mode == "mlold" => say(json!({"id": id, "event": "error", "error": "unknown command \"memory\"", "kind": "bad_request"})),
                        // Pins are taken as asked; `preload` loads every model.
                        "pin" if mode == "mlframes" => say(json!({"id": id, "event": "done", "result": {"pinned": msg["models"].clone(), "refused": []}})),
                        "unpin" if mode == "mlframes" => say(json!({"id": id, "event": "done", "result": {"unpinned": msg["models"].clone()}})),
                        "preload" if mode == "mlframes" => say(json!({"id": id, "event": "done", "result": {"loaded": msg["models"].clone()}})),
                        // Seed 13 is refused; else the frames come back as they went.
                        "inpaint" if mode == "mlframes" && msg["seed"] == 13 => {
                            say(json!({"id": id, "event": "error", "error": "Generative Fill needs the CUDA worker", "kind": "bad_request"}));
                        }
                        // Width 32 fits nothing; width 48 is a worker from before the
                        // command; else up to 21 frames fit.
                        "inpaintFit" if mode == "mlframes" && msg["width"] == 32 => {
                            say(json!({"id": id, "event": "done", "result": {"frames": 0, "plan": "fake refusal"}}));
                        }
                        "inpaintFit" if mode == "mlframes" && msg["width"] == 48 => {
                            say(json!({"id": id, "event": "error", "error": "unknown command \"inpaintFit\"", "kind": "bad_request"}));
                        }
                        "inpaintFit" if mode == "mlframes" => {
                            let frames = msg["count"].as_u64().unwrap_or(0).min(21);
                            say(json!({"id": id, "event": "done", "result": {"frames": frames, "plan": "fake fit"}}));
                        }
                        // Seed 15 is a run stuck for good: no event, not even for a cancel.
                        "inpaint" if mode == "mlframes" && msg["seed"] == 15 => {}
                        // Seed 14 runs until it is cancelled, then says so once.
                        "inpaint" if mode == "mlframes" && msg["seed"] == 14 => {
                            let c = cancelled.clone();
                            std::thread::spawn(move || {
                                for step in 0..4000u32 {
                                    if lock(&c).contains(&id) {
                                        say(json!({"id": id, "event": "cancelled"}));
                                        return;
                                    }
                                    let message = format!("Generative Fill: denoising step {} / 12", step / 100 + 1);
                                    say(json!({"id": id, "event": "progress", "fraction": 0.25, "message": message}));
                                    std::thread::sleep(Duration::from_millis(5));
                                }
                                say(json!({"id": id, "event": "error", "error": "never cancelled", "kind": "internal"}));
                            });
                        }
                        "inpaint" if mode == "mlframes" => {
                            let out = msg["out"].as_str().unwrap_or_default();
                            let _ = std::fs::create_dir_all(out);
                            let mut frames = Vec::new();
                            for (i, f) in msg["frames"].as_array().cloned().unwrap_or_default().iter().enumerate() {
                                let to = format!("{out}/{i}.f16");
                                let _ = std::fs::copy(f.as_str().unwrap_or_default(), &to);
                                frames.push(to);
                            }
                            say(
                                json!({"id": id, "event": "done", "result": {"frames": frames, "timings": {"loadMs": 1, "encodeMs": 1, "stepsMs": [1], "decodeMs": 1}, "provider": "cpu", "plan": "fake plan"}}),
                            );
                        }
                        // `EC_PROC_FAKE_SPEECH=oom`: `recognise` runs out of video memory.
                        "recognise" if mode == "mlframes" && std::env::var("EC_PROC_FAKE_SPEECH").is_ok_and(|v| v == "oom") => {
                            say(json!({"id": id, "event": "error", "error": "out of video memory", "kind": "oom"}));
                        }
                        // With `EC_PROC_FAKE_SPEECH`, `recognise` hears one word and
                        // `align` places it.
                        "recognise" if mode == "mlframes" && std::env::var_os("EC_PROC_FAKE_SPEECH").is_some() => {
                            let words = json!([{"text": "hello", "start": 0.1, "end": 0.5, "conf": 0.9, "seg": 0}]);
                            let segments = json!([{"start": 0.0, "end": 1.0, "text": "hello"}]);
                            say(json!({"id": id, "event": "done", "result": {"language": "en", "engine": "fake", "words": words, "segments": segments}}));
                        }
                        // `EC_PROC_FAKE_SPEECH=align-fails`: the aligner fails.
                        "align" if mode == "mlframes" && std::env::var("EC_PROC_FAKE_SPEECH").is_ok_and(|v| v == "align-fails") => {
                            say(json!({"id": id, "event": "error", "error": "the aligner failed", "kind": "internal"}));
                        }
                        "align" if mode == "mlframes" && std::env::var_os("EC_PROC_FAKE_SPEECH").is_some() => {
                            say(json!({"id": id, "event": "done", "result": {"words": [{"start": 0.12, "end": 0.48, "conf": 0.8}], "model": "mms-fa"}}));
                        }
                        // With `EC_PROC_FAKE_QUEUE_MS`, an `upscale` waits in
                        // line like an `interp`, then writes a blank frame and answers.
                        "upscale" if mode == "mlframes" && queue_ms.is_some() => {
                            let (c, msg, wait, w) = (cancelled.clone(), msg.clone(), queue_ms.unwrap_or(0), waiting.clone());
                            // `EC_PROC_FAKE_FIRST_MS`: this process's first `upscale`
                            // says nothing that long first (a new worker loading the model).
                            let silent = std::env::var("EC_PROC_FAKE_FIRST_MS")
                                .ok()
                                .and_then(|v| v.parse::<u64>().ok())
                                .filter(|_| !first_upscale.swap(true, Ordering::SeqCst));
                            std::thread::spawn(move || {
                                if let Some(ms) = silent {
                                    std::thread::sleep(Duration::from_millis(ms));
                                }
                                if !in_line(id, "upscale", &c, &w, wait) {
                                    return;
                                }
                                // `EC_PROC_FAKE_FORGETS`: a sequence step without its
                                // history is refused (a new worker that kept no state).
                                let seq = &msg["sequence"];
                                if std::env::var_os("EC_PROC_FAKE_FORGETS").is_some() && seq["after"].as_u64().unwrap_or(0) != 0 && seq["history"].is_null() {
                                    say(
                                        json!({"id": id, "event": "error", "error": "realviformer: the carried state is not kept here; resend with its history", "kind": "bad_request"}),
                                    );
                                    return;
                                }
                                let n = |k: &str, or: u64| msg[k].as_u64().unwrap_or(or);
                                let (w, h, ch) = (n("width", 0) * n("factor", 2), n("height", 0) * n("factor", 2), n("channels", 3));
                                let out = msg["out"].as_str().unwrap_or_default().to_string();
                                std::fs::write(&out, vec![0u8; (w * h * ch * 2) as usize]).unwrap();
                                let reply = json!({"output": out, "width": w, "height": h, "channels": ch, "format": "u16", "model": "fake", "passes": 1, "tiles": 1, "provider": "cpu", "ms": 1.0});
                                say(json!({"id": id, "event": "done", "result": reply}));
                            });
                        }
                        "upscale" if mode == "mlframes" => {
                            let c = cancelled.clone();
                            std::thread::spawn(move || {
                                let t0 = Instant::now();
                                while t0.elapsed() < Duration::from_secs(60) {
                                    if lock(&c).contains(&id) {
                                        say(json!({"id": id, "event": "cancelled"}));
                                        return;
                                    }
                                    std::thread::sleep(Duration::from_millis(20));
                                }
                            });
                        }
                        // `depth` as `EC_PROC_FAKE_DEPTH` says: `stall` never
                        // answers (but a cancel), `alive:<ms>` sends progress every 100 ms for
                        // that long and then writes mid-grey maps, `missing` has no model.
                        "depth" if mode == "mlframes" && std::env::var_os("EC_PROC_FAKE_DEPTH").is_some() => {
                            let (c, msg) = (cancelled.clone(), msg.clone());
                            let how = std::env::var("EC_PROC_FAKE_DEPTH").unwrap_or_default();
                            std::thread::spawn(move || {
                                if how == "missing" {
                                    say(
                                        json!({"id": id, "event": "error", "error": "depth-v3-large-fp32 is not in the models folder", "kind": "missing_model"}),
                                    );
                                    return;
                                }
                                let alive = how.strip_prefix("alive:").and_then(|v| v.parse::<u64>().ok());
                                let t0 = Instant::now();
                                loop {
                                    if lock(&c).contains(&id) {
                                        say(json!({"id": id, "event": "cancelled"}));
                                        return;
                                    }
                                    match alive {
                                        Some(ms) if t0.elapsed() >= Duration::from_millis(ms) => break,
                                        Some(_) => say(json!({"id": id, "event": "progress", "fraction": -1.0, "message": "window"})),
                                        None if t0.elapsed() > Duration::from_secs(60) => return,
                                        None => {}
                                    }
                                    std::thread::sleep(Duration::from_millis(100));
                                }
                                let n = |k: &str| msg[k].as_u64().unwrap_or(0);
                                let (w, h, count) = (n("width"), n("height"), n("count"));
                                let out = msg["out"].as_str().unwrap_or_default().to_string();
                                std::fs::write(&out, [0x00u8, 0x80].repeat((w * h * count) as usize)).unwrap();
                                let reply = json!({"output": out, "width": w, "height": h, "count": count, "format": "u16", "model": "fake", "provider": "cpu", "ms": 1.0, "runMs": 1.0});
                                say(json!({"id": id, "event": "done", "result": reply}));
                            });
                        }
                        // `cutoutPropagate` as `EC_PROC_FAKE_CUTOUT` says: `queue` waits
                        // in line until cancelled; else each frame's 4 × 2 mask (every byte the frame's
                        // index; `damaged`: 3 bytes) is written and streamed, a continuation of a pass it
                        // doesn't hold is a `miss`, and with `miss1` the first continuation is one (a
                        // restarted worker).
                        "cutoutPropagate" if mode == "mlframes" => {
                            let how = std::env::var("EC_PROC_FAKE_CUTOUT").unwrap_or_default();
                            if how == "queue" {
                                let (c, w) = (cancelled.clone(), waiting.clone());
                                std::thread::spawn(move || {
                                    if in_line(id, "cutoutPropagate", &c, &w, 60_000) {
                                        say(json!({"id": id, "event": "error", "error": "still queued", "kind": "internal"}));
                                    }
                                });
                                continue;
                            }
                            let pass = msg["pass"].as_u64().unwrap_or(0);
                            if !msg["seed"].is_object() && (!cut_banks.contains(&pass) || (how == "miss1" && !cut_missed)) {
                                cut_missed = true;
                                cut_banks.remove(&pass);
                                say(json!({"id": id, "event": "done", "result": {"frames": [], "miss": true, "model": "fake", "provider": "cpu", "ms": 0.0}}));
                                continue;
                            }
                            cut_banks.insert(pass);
                            let mut outs = vec![];
                            for f in msg["frames"].as_array().cloned().unwrap_or_default() {
                                let index = f["index"].as_i64().unwrap_or(0);
                                let path = f["mask"].as_str().unwrap_or("").to_string();
                                let n = if how == "damaged" { 3 } else { 8 };
                                std::fs::write(&path, vec![index as u8; n]).unwrap();
                                let o = json!({"index": index, "mask": path, "maskWidth": 4, "maskHeight": 2, "iou": 0.9});
                                say(json!({"id": id, "event": "progress", "fraction": 0.5, "message": "Propagating", "cutout": o}));
                                outs.push(o);
                            }
                            say(json!({"id": id, "event": "done", "result": {"frames": outs, "model": "fake", "provider": "cpu", "ms": 0.0}}));
                        }
                        "interp" if mode == "mlframes" => {
                            let (c, msg, wait, w) = (cancelled.clone(), msg.clone(), queue_ms.unwrap_or(0), waiting.clone());
                            let (kept, record) = (kept.clone(), record.clone());
                            std::thread::spawn(move || {
                                if !in_line(id, "interp", &c, &w, wait) {
                                    return;
                                }
                                // The flow file's grid, and the kept frames and flows.
                                if let (Some(pad), Some(file)) = (flow_pad, msg["flowFile"].as_str()) {
                                    let up = |k: &str| msg[k].as_u64().unwrap_or(0).div_ceil(pad) * pad;
                                    let (pw, ph) = (up("width"), up("height"));
                                    let per = if msg["flowFormat"] == "i16" { 2 } else { 4 };
                                    let got = std::fs::metadata(file).map_or(0, |m| m.len());
                                    if got != 6 * (pw / 2) * (ph / 2) * per {
                                        let error = format!(
                                            "flow file {file}: {got} bytes; this request needs 6 × {} × {} values (frames padded to {pw}×{ph})",
                                            ph / 2,
                                            pw / 2
                                        );
                                        say(json!({"id": id, "event": "error", "error": error, "kind": "bad_request"}));
                                        return;
                                    }
                                }
                                if track {
                                    let Some(keys) = frames_of(&msg, &kept) else {
                                        say(json!({"id": id, "event": "done", "result": {"outputs": [], "miss": true, "model": "fake"}}));
                                        return;
                                    };
                                    if msg["flowFile"].as_str().is_none() || msg["flowReplace"] == "flowOnly" {
                                        graph(keys, &kept, &record);
                                    }
                                }
                                let size = |k: &str, or: u64| msg[k].as_u64().unwrap_or(or) as usize;
                                let outs: Vec<String> = match &msg["out"] {
                                    Value::String(s) => vec![s.clone()],
                                    v => v.as_array().into_iter().flatten().filter_map(|o| o.as_str().map(str::to_string)).collect(),
                                };
                                for o in &outs {
                                    std::fs::write(o, vec![0u8; size("width", 0) * size("height", 0) * size("channels", 3) * 2]).unwrap();
                                }
                                // `EC_PROC_FAKE_ECHO_MODEL` set: the request's own model comes back.
                                let model = if std::env::var_os("EC_PROC_FAKE_ECHO_MODEL").is_some() {
                                    msg["model"].as_str().unwrap_or("fake").to_string()
                                } else {
                                    "fake".to_string()
                                };
                                let reply = json!({"outputs": outs, "model": model, "scale": 1.0, "half": true, "ensemble": false, "provider": "cpu", "ms": 1.0, "reused": 0});
                                say(json!({"id": id, "event": "done", "result": reply}));
                            });
                        }
                        // `flow`: zeros on the grid of frames padded to `EC_PROC_FAKE_FLOW_PAD`
                        // (64), after the same frame keeping and graph counting as `interp`'s.
                        "flow" if mode == "mlframes" => {
                            let Some(keys) = frames_of(&msg, &kept) else {
                                say(json!({"id": id, "event": "done", "result": {"output": "", "miss": true, "units": "halfPadded", "model": "fake"}}));
                                continue;
                            };
                            graph(keys, &kept, &record);
                            let pad = flow_pad.unwrap_or(64);
                            let up = |k: &str| msg[k].as_u64().unwrap_or(0).div_ceil(pad) * pad;
                            let (pw, ph) = (up("width"), up("height"));
                            let out = msg["out"].as_str().unwrap_or_default().to_string();
                            std::fs::write(&out, vec![0u8; (6 * (pw / 2) * (ph / 2) * 4) as usize]).unwrap();
                            let reply = json!({
                                "output": out, "miss": false, "gridW": pw / 2, "gridH": ph / 2, "padW": pw, "padH": ph, "scale": 1.0,
                                "units": "halfPadded", "model": "fake", "provider": "cpu", "ms": 1.0, "reused": 0, "kept": false
                            });
                            say(json!({"id": id, "event": "done", "result": reply}));
                        }
                        // `depth`: `count` u16 planes of 0.5 at
                        // `EC_PROC_FAKE_DEPTH_MAP` (`924x518`; with `mapWidth` / `mapHeight` in
                        // the reply) or at the frame's size (an older worker: no `mapWidth`).
                        "depth" if mode == "mlframes" => {
                            let n = |k: &str, or: u64| msg[k].as_u64().unwrap_or(or);
                            let (fw, fh, count) = (n("width", 0), n("height", 0), n("count", 1));
                            let map = std::env::var("EC_PROC_FAKE_DEPTH_MAP")
                                .ok()
                                .and_then(|v| v.split_once('x').and_then(|(a, b)| Some((a.parse::<u64>().ok()?, b.parse::<u64>().ok()?))));
                            let (mw, mh) = map.unwrap_or((fw, fh));
                            let out = msg["out"].as_str().unwrap_or_default().to_string();
                            std::fs::write(&out, 0x8000u16.to_le_bytes().repeat((mw * mh * count) as usize)).unwrap();
                            let mut reply = json!({"output": out, "width": fw, "height": fh, "count": count, "format": "u16", "model": "fake", "inputWidth": mw, "inputHeight": mh, "provider": "cpu", "ms": 1.0, "runMs": 1.0});
                            if map.is_some() {
                                reply["mapWidth"] = json!(mw);
                                reply["mapHeight"] = json!(mh);
                            }
                            say(json!({"id": id, "event": "done", "result": reply}));
                        }
                        "echo" if noid => say(json!({"event": "done", "result": msg})),
                        // A library's output without a newline in front of the reply.
                        "echo" if mode == "noisy" => {
                            let mut o = std::io::stdout().lock();
                            let _ = write!(o, "cudnn: {{\"half\": a line, no newline ");
                            let _ = o.flush();
                            drop(o);
                            say(json!({"id": id, "event": "done", "result": msg}));
                        }
                        // A worker that answered one request twice.
                        "echo" if mode == "dupfinal" => {
                            say(json!({"id": id, "event": "done", "result": msg}));
                            say(json!({"id": id, "event": "error", "error": "again", "kind": "bad_request"}));
                        }
                        "echo" => say(json!({"id": id, "event": "done", "result": msg})),
                        // A second card's worker: answers with its pid, runs out of
                        // video memory, or dies with the request (`EC_PROC_FAKE_ROUTE`).
                        "enhance" if mode == "route" || mode == "mlframes" => match std::env::var("EC_PROC_FAKE_ROUTE").as_deref() {
                            Ok("oom") => say(json!({"id": id, "event": "error", "error": "out of video memory", "kind": "oom"})),
                            Ok("die") => std::process::exit(3),
                            // Runs 3 s (a cancel ends it), then dies.
                            Ok("slow-die") => {
                                let c = cancelled.clone();
                                std::thread::spawn(move || {
                                    for _ in 0..150 {
                                        if lock(&c).contains(&id) {
                                            say(json!({"id": id, "event": "cancelled"}));
                                            return;
                                        }
                                        std::thread::sleep(Duration::from_millis(20));
                                    }
                                    std::process::exit(3);
                                });
                            }
                            // Deaf to a cancel: dies after 1 s.
                            Ok("deaf-die") => {
                                std::thread::spawn(|| {
                                    std::thread::sleep(Duration::from_secs(1));
                                    std::process::exit(3);
                                });
                            }
                            _ => say(json!({"id": id, "event": "done", "result": {"pid": pid}})),
                        },
                        "fail" => say(json!({"id": id, "event": "error", "error": "no", "kind": "bad_request"})),
                        "hang" => {}
                        "slow" => {
                            let steps = msg["steps"].as_u64().unwrap_or(10);
                            let c = cancelled.clone();
                            std::thread::spawn(move || {
                                for i in 0..steps {
                                    if lock(&c).contains(&id) {
                                        say(json!({"id": id, "event": "cancelled"}));
                                        return;
                                    }
                                    say(json!({"id": id, "event": "progress", "fraction": i as f64 / steps as f64, "message": "working"}));
                                    std::thread::sleep(Duration::from_millis(40));
                                }
                                say(json!({"id": id, "event": "done", "result": {"steps": steps}}));
                            });
                        }
                        _ => say(json!({"id": id, "event": "error", "error": "unknown"})),
                    }
                }
            }
        }
        std::process::exit(0);
    }

    fn pid_of(name: &str) -> u32 {
        let f = scratch(name).join("pid");
        let deadline = Instant::now() + Duration::from_secs(20);
        loop {
            if let Ok(s) = std::fs::read_to_string(&f)
                && let Ok(p) = s.trim().parse()
            {
                return p;
            }
            assert!(Instant::now() < deadline, "the fake child never wrote its pid");
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    const T: Duration = Duration::from_secs(20);

    fn yes(_: Option<&Value>) -> bool {
        true
    }

    #[test]
    fn calls_are_routed_by_id_and_async_events_queue_per_job() {
        let p = Arc::new(JsonLinesProcess::spawn(fake("echo", "route").ready(T).protocol(1)).unwrap());
        assert_eq!(p.ready().unwrap()["protocol"], 1);
        // A slow request and quick ones in parallel: each call gets its own answer.
        let slow = {
            let p = p.clone();
            std::thread::spawn(move || {
                let mut seen = 0;
                let v = p.call(
                    json!({"cmd": "slow", "steps": 8}),
                    &mut |e| {
                        seen += usize::from(e.is_some());
                        true
                    },
                    T,
                );
                (v.unwrap(), seen)
            })
        };
        for i in 0..5 {
            let v = p.call(json!({"cmd": "echo", "n": i}), &mut yes, T).unwrap();
            assert_eq!(v["event"], "done");
            assert_eq!(v["result"]["n"], i);
        }
        let (v, seen) = slow.join().unwrap();
        assert_eq!(v["result"]["steps"], 8);
        assert!(seen >= 8, "{seen} progress events");
        // Async: two jobs, each polled on its own.
        let a = p.submit(json!({"cmd": "slow", "steps": 3})).unwrap();
        let b = p.submit(json!({"cmd": "echo", "x": 1})).unwrap();
        let deadline = Instant::now() + T;
        let (mut ea, mut eb) = (vec![], vec![]);
        while (ea.last().is_none_or(|v: &Value| v["event"] != "done") || eb.is_empty()) && Instant::now() < deadline {
            ea.extend(p.poll(a));
            eb.extend(p.poll(b));
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(ea.iter().all(|v| v["id"] == a) && ea.iter().filter(|v| v["event"] == "progress").count() == 3, "{ea:?}");
        assert_eq!(eb.len(), 1);
        assert_eq!(eb[0]["result"]["x"], 1);
        assert_eq!(p.pending(), 0);
        // An error reply is a final event, not a transport failure.
        assert_eq!(p.call(json!({"cmd": "fail"}), &mut yes, T).unwrap()["kind"], "bad_request");
        assert!(p.exited().is_none());
    }

    #[test]
    fn a_silent_request_times_out_and_the_process_keeps_serving() {
        let p = JsonLinesProcess::spawn(fake("echo", "timeout").ready(T)).unwrap();
        let t0 = Instant::now();
        let r = p.call(json!({"cmd": "hang"}), &mut yes, Duration::from_millis(400));
        assert!(matches!(r, Err(ProcError::Timeout(_))), "{r:?}");
        assert!(t0.elapsed() < Duration::from_secs(5));
        assert_eq!(p.pending(), 0);
        assert_eq!(p.call(json!({"cmd": "echo"}), &mut yes, T).unwrap()["event"], "done");
    }

    #[test]
    fn a_sequential_peer_is_stopped_after_a_timeout() {
        let p = JsonLinesProcess::spawn(fake("noid", "seqtimeout").ready(T).sequential()).unwrap();
        // Replies without ids belong to the oldest request.
        assert_eq!(p.call(json!({"cmd": "echo", "k": 7}), &mut yes, T).unwrap()["result"]["k"], 7);
        assert!(matches!(p.call(json!({"cmd": "hang"}), &mut yes, Duration::from_millis(300)), Err(ProcError::Timeout(_))));
        assert!(p.exited().is_some());
        assert!(matches!(p.call(json!({"cmd": "echo"}), &mut yes, T), Err(ProcError::Stopped(_))));
    }

    #[test]
    fn cancel_from_the_progress_callback_and_from_an_async_handle() {
        let p = JsonLinesProcess::spawn(fake("echo", "cancel").ready(T)).unwrap();
        let v = p.call(json!({"cmd": "slow", "steps": 500}), &mut |e| e.is_none(), T).unwrap();
        assert_eq!(v["event"], "cancelled");
        let id = p.submit(json!({"cmd": "slow", "steps": 500})).unwrap();
        std::thread::sleep(Duration::from_millis(100));
        p.cancel(id);
        let deadline = Instant::now() + T;
        let mut last = Value::Null;
        while p.is_pending(id) && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(20));
        }
        for v in p.poll(id) {
            last = v;
        }
        assert_eq!(last["event"], "cancelled");
    }

    #[test]
    fn dropping_kills_a_child_that_ignores_quit() {
        let p = JsonLinesProcess::spawn(fake("stubborn", "drop").ready(T).grace(Duration::from_millis(200))).unwrap();
        let pid = p.pid();
        assert!(alive(pid));
        drop(p);
        assert!(wait_dead(pid), "pid {pid} survived the drop");
    }

    #[test]
    fn a_child_without_stdout_is_killed() {
        let spec = fake("stubborn", "nostdout");
        let child = Command::new(&spec.program)
            .args(&spec.args)
            .envs(spec.env.iter().map(|(k, v)| (k, v)))
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .spawn()
            .unwrap();
        let pid = child.id();
        let r = JsonLinesProcess::adopt(child, spec);
        assert!(r.is_err());
        assert!(wait_dead(pid), "pid {pid} survived the failed start");
    }

    #[test]
    fn a_child_that_never_gets_ready_is_killed() {
        let r = JsonLinesProcess::spawn(fake("silent", "silent").ready(Duration::from_millis(1500)));
        assert!(r.as_ref().is_err_and(|e| e.contains("did not start")), "{:?}", r.as_ref().err());
        let pid = pid_of("silent");
        assert!(wait_dead(pid), "pid {pid} survived the failed start");
    }

    /// A child gets `CUDA_DEVICE_ORDER=PCI_BUS_ID` (device 0 = the lowest PCI slot, the
    /// RTX 5060 Ti), unless the user's own environment or the spec says otherwise.
    #[test]
    fn a_child_numbers_its_cuda_devices_by_pci_slot() {
        use std::ffi::OsStr;
        let want = Some(("CUDA_DEVICE_ORDER", "PCI_BUS_ID"));
        assert_eq!(cuda_device_order(None), want);
        assert_eq!(cuda_device_order(Some(OsStr::new(""))), want);
        assert_eq!(cuda_device_order(Some(OsStr::new("FASTEST_FIRST"))), None);
        let ready = |spec: Spec| JsonLinesProcess::spawn(spec.ready(T)).unwrap().ready().unwrap()["cudaDeviceOrder"].clone();
        // The default (this test run's own variable stays when it has one).
        let inherited = std::env::var("CUDA_DEVICE_ORDER").ok().filter(|v| !v.is_empty());
        assert_eq!(ready(fake("cudaorder", "cuda-order")), json!(inherited.unwrap_or_else(|| "PCI_BUS_ID".into())));
        // A spec's own value wins.
        assert_eq!(ready(fake("cudaorder", "cuda-order2").env("CUDA_DEVICE_ORDER", "FASTEST_FIRST")), json!("FASTEST_FIRST"));
    }

    #[test]
    fn a_protocol_mismatch_stops_the_child() {
        let r = JsonLinesProcess::spawn(fake("badproto", "proto").ready(T).protocol(1));
        let e = r.err().unwrap();
        assert!(e.contains("protocol 99") && e.contains("protocol 1"), "{e}");
    }

    #[test]
    fn a_dead_child_fails_calls_and_says_why() {
        let p = JsonLinesProcess::spawn(fake("die", "die").ready(T).inbox()).unwrap();
        let deadline = Instant::now() + T;
        while p.exited().is_none() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(p.exited().unwrap().contains("exit code 3"), "{:?}", p.exited());
        assert!(matches!(p.call(json!({"cmd": "echo"}), &mut yes, T), Err(ProcError::Stopped(_))));
        // The inbox holds `ready` and then `exit`.
        let events: Vec<String> = p.poll_all().iter().map(|v| v["event"].as_str().unwrap_or("").to_string()).collect();
        assert_eq!(events, ["ready", "exit"]);
    }

    #[test]
    fn a_slot_stops_an_idle_process_and_starts_a_new_one() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let spawns = Arc::new(AtomicUsize::new(0));
        let spawns_slot = Arc::clone(&spawns);
        let slot = Slot::new(Duration::from_millis(300), move || {
            spawns_slot.fetch_add(1, Ordering::SeqCst);
            JsonLinesProcess::spawn(fake("echo", "slot").ready(T).grace(Duration::from_millis(200)))
        });
        let p = slot.get().unwrap();
        let pid = p.pid();
        assert_eq!(spawns.load(Ordering::SeqCst), 1);
        assert_eq!(p.call(json!({"cmd": "echo"}), &mut yes, T).unwrap()["event"], "done");
        drop(p);
        // Keep holds it.
        slot.set_keep(true);
        std::thread::sleep(Duration::from_millis(800));
        assert!(slot.current().is_some());
        slot.set_keep(false);
        let deadline = Instant::now() + T;
        while slot.current().is_some() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(50));
        }
        assert!(slot.current().is_none(), "the idle process was not stopped");
        assert!(wait_dead(pid));
        let q = slot.get().unwrap();
        assert_eq!(spawns.load(Ordering::SeqCst), 2);
        assert_eq!(q.call(json!({"cmd": "echo"}), &mut yes, T).unwrap()["event"], "done");
    }

    #[test]
    fn a_full_inbox_sheds_progress_but_never_a_final_event() {
        let mut st = State::default();
        // The first thing queued is a final event; then far more progress than the cap holds.
        st.queue(json!({"event": "done", "id": 1, "result": {}}));
        for i in 0..INBOX_CAP * 2 {
            st.queue(json!({"event": "progress", "id": 2, "fraction": i as f64 / 1e6}));
        }
        st.queue(json!({"event": "error", "id": 2, "error": "x"}));
        assert_eq!(st.inbox.len(), INBOX_CAP);
        assert_eq!(st.inbox.front().and_then(|e| e.get("event")).and_then(Value::as_str), Some("done"), "the oldest final event survived");
        assert_eq!(st.inbox.back().and_then(|e| e.get("event")).and_then(Value::as_str), Some("error"));
        // The newest progress is kept, the oldest was shed.
        let first_progress = st.inbox.iter().find(|e| e["event"] == "progress").and_then(|e| e["fraction"].as_f64());
        assert!(first_progress.is_some_and(|f| f > 0.0), "{first_progress:?}");
        // Nothing but final events: they all stay, even beyond the cap.
        let mut st = State::default();
        for i in 0..INBOX_CAP + 10 {
            st.queue(json!({"event": "done", "id": i as u64}));
        }
        assert_eq!(st.inbox.len(), INBOX_CAP + 10);
    }

    #[test]
    fn a_line_that_is_not_utf8_is_logged_and_the_process_keeps_serving() {
        let p = JsonLinesProcess::spawn(fake("binary", "binary").ready(T)).unwrap();
        // The bad line comes right after `ready`; the reader must survive it.
        assert_eq!(p.call(json!({"cmd": "echo", "k": 1}), &mut yes, T).unwrap()["result"]["k"], 1);
        assert!(p.exited().is_none(), "{:?}", p.exited());
    }

    /// The UI thread submits and drops processes: a child that stops reading its
    /// input must not block either.
    #[test]
    fn a_child_that_stops_reading_never_blocks_the_sender_or_the_drop() {
        let p = JsonLinesProcess::spawn(fake("stubborn", "noread").ready(T).grace(Duration::from_millis(300))).unwrap();
        let pad = "x".repeat(64 * 1024);
        let t0 = Instant::now();
        let mut failed = None;
        for i in 0..4 * WRITE_QUEUE {
            if let Err(e) = p.send(&json!({"cmd": "echo", "n": i, "pad": pad})) {
                failed = Some((i, e));
                break;
            }
        }
        let (n, e) = failed.expect("the queue fills up");
        assert!(n >= WRITE_QUEUE, "{n}");
        assert!(matches!(&e, ProcError::Stopped(m) if m.contains("not reading")), "{e:?}");
        assert!(matches!(p.submit(json!({"cmd": "echo"})), Err(ProcError::Stopped(_))));
        assert!(t0.elapsed() < Duration::from_secs(5), "{:?}", t0.elapsed());
        let pid = p.pid();
        let t1 = Instant::now();
        drop(p);
        assert!(t1.elapsed() < Duration::from_millis(500), "drop waited {:?}", t1.elapsed());
        assert!(wait_dead(pid));
    }

    /// Native output in front of a protocol line on the same line.
    #[test]
    fn an_event_after_native_output_on_its_line_is_still_read() {
        let p = JsonLinesProcess::spawn(fake("noisy", "noisy").ready(T)).unwrap();
        for k in 0..3 {
            assert_eq!(p.call(json!({"cmd": "echo", "k": k}), &mut yes, T).unwrap()["result"]["k"], k);
        }
        assert_eq!(
            embedded_event(r#"noise {"a": 1} {"event":"done","id":3}"#).map(|(n, v)| (n.to_string(), v["id"].clone())),
            Some((r#"noise {"a": 1}"#.to_string(), json!(3)))
        );
        assert_eq!(embedded_event(r#"{"event": "done", "id": 1}tail"#).map(|(n, _)| n.to_string()), Some(String::new()));
        assert!(embedded_event("plain text").is_none());
        assert!(embedded_event(r#"{"not": "an event"}"#).is_none());
        assert!(embedded_event(r#"{"event": 7}"#).is_none());
    }

    /// A second final event for a request (a confused peer) is not queued as
    /// another ending.
    #[test]
    fn a_second_final_event_for_a_request_is_dropped() {
        let p = JsonLinesProcess::spawn(fake("dupfinal", "dupfinal").ready(T).inbox()).unwrap();
        let id = p.submit(json!({"cmd": "echo", "k": 1})).unwrap();
        let deadline = Instant::now() + T;
        let mut events = vec![];
        while events.is_empty() && Instant::now() < deadline {
            events = p.poll(id);
            std::thread::sleep(Duration::from_millis(20));
        }
        assert_eq!(events.len(), 1);
        assert_eq!(events[0]["event"], "done");
        // Anything after it has arrived once a later request is answered.
        assert_eq!(p.call(json!({"cmd": "fail"}), &mut yes, T).unwrap()["event"], "error");
        let rest: Vec<Value> = p.poll_all().into_iter().filter(|v| v["event"] != "ready").collect();
        assert!(rest.is_empty(), "{rest:?}");
    }

    /// Killing the child kills what it started (the worker's downloads).
    #[cfg(windows)]
    #[test]
    fn a_kill_takes_the_childs_own_children() {
        let mut f = scratch("grand").join("pid").into_os_string();
        f.push(".grand");
        // Flaky — the scratch folder is named by this process's pid, which Windows reuses:
        // an earlier run's `pid.grand` (gone, or now another process) was read before the new grandchild wrote its own.
        let _ = std::fs::remove_file(&f);
        let p = JsonLinesProcess::spawn(fake("grandparent", "grand").ready(T)).unwrap();
        let deadline = Instant::now() + T;
        let grand: u32 = loop {
            if let Some(g) = std::fs::read_to_string(&f).ok().and_then(|s| s.trim().parse().ok()) {
                break g;
            }
            assert!(Instant::now() < deadline, "no grandchild");
            std::thread::sleep(Duration::from_millis(50));
        };
        assert!(alive(grand));
        let pid = p.pid();
        p.kill();
        assert!(wait_dead(pid));
        assert!(wait_dead(grand), "the grandchild outlived the kill");
    }

    /// `Shared::kill` (a sequential call timing out, a protocol mismatch) ran the tree
    /// kill with the child lock held: a `Drop` on the UI thread waited for it (up to 5 s of
    /// `taskkill`). The lock is free while the kill runs.
    #[test]
    fn a_tree_kill_does_not_hold_the_child_lock() {
        let p = JsonLinesProcess::spawn(fake("killlock", "echo").ready(T)).unwrap();
        let pid = p.pid();
        let shared = p.shared.clone();
        let killer = std::thread::spawn(move || {
            KILL_PAUSE.with(|k| k.set(1500));
            shared.kill();
        });
        std::thread::sleep(Duration::from_millis(300));
        let t0 = Instant::now();
        drop(lock(&p.shared.child));
        assert!(t0.elapsed() < Duration::from_millis(250), "the child lock was held for {:?}", t0.elapsed());
        let t1 = Instant::now();
        drop(p);
        assert!(t1.elapsed() < Duration::from_millis(500), "the drop waited {:?}", t1.elapsed());
        killer.join().unwrap();
        assert!(wait_dead(pid));
    }

    #[test]
    fn a_slot_does_not_stop_a_process_started_just_now() {
        let slot = Slot::new(Duration::from_secs(30), || JsonLinesProcess::spawn(fake("echo", "fresh").ready(T).grace(Duration::from_millis(200))));
        let p = slot.get().unwrap();
        // No request yet: it has been idle for a moment, not for ever.
        assert!(!slot.reap_idle());
        assert!(slot.current().is_some_and(|c| c.pid() == p.pid()));
        assert_eq!(p.call(json!({"cmd": "echo"}), &mut yes, T).unwrap()["event"], "done");
    }

    #[test]
    fn rotated_logs_move_aside() {
        let d = scratch("rotate");
        let log = d.join("x.log");
        std::fs::write(&log, vec![b'x'; 100]).unwrap();
        drop(open_log(&log, Some(50)).unwrap());
        assert!(d.join("x.log.1").is_file());
        assert_eq!(std::fs::metadata(&log).unwrap().len(), 0);
        let mut f = open_log(&log, Some(50)).unwrap();
        writeln!(f, "kept").unwrap();
        drop(f);
        drop(open_log(&log, Some(50)).unwrap());
        assert_eq!(log_tail(&log, 1), "kept");
    }
}

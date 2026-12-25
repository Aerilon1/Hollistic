//! Running cargo and git as child processes.

use std::ffi::OsString;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc::RecvTimeoutError;
use std::time::{Duration, Instant};

/// The workspace root (two levels above this crate).
pub fn root() -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    dir.parent().and_then(Path::parent).map(Path::to_path_buf).unwrap_or_else(|| dir.to_path_buf())
}

/// The cargo that started this process (`CARGO` is set by `cargo run`), else the one on `PATH`.
pub fn cargo() -> OsString {
    std::env::var_os("CARGO").unwrap_or_else(|| OsString::from("cargo"))
}

/// The cargo profile the gate's child builds use (`--profile gate`; `[profile.gate]` in the
/// untracked `..\.cargo\config.toml`: release without its LTO and single codegen unit, which made
/// a cold gate take an hour). Its cache, `target\gate`, is one the installer's prune keeps.
pub const PROFILE: &str = "gate";

/// A `cargo` command that runs in the workspace root.
pub fn cargo_cmd(args: &[&str]) -> Command {
    let mut c = Command::new(cargo());
    c.args(args).current_dir(root());
    // An absolute target dir for the child and everything it starts.
    if let Some(t) = crate::prune::absolute_target_env(std::env::var_os("CARGO_TARGET_DIR"), &std::env::current_dir().unwrap_or_default()) {
        c.env("CARGO_TARGET_DIR", t);
    }
    c
}

/// Run `cmd` with stdout and stderr merged into one pipe (so a cargo `Running …` header on stderr
/// stays in order with the test output on stdout), calling `on_line` for each line. Returns the
/// exit code (`None` if killed by a signal).
pub fn run_merged(mut cmd: Command, mut on_line: impl FnMut(&str)) -> Result<Option<i32>, String> {
    let (reader, writer) = std::io::pipe().map_err(|e| format!("pipe: {e}"))?;
    let writer2 = writer.try_clone().map_err(|e| format!("pipe: {e}"))?;
    cmd.stdin(Stdio::null()).stdout(Stdio::from(writer)).stderr(Stdio::from(writer2));
    let spawned = cmd.spawn();
    // The command holds the write ends: drop it so the reader sees EOF when the child exits.
    drop(cmd);
    let mut child = spawned.map_err(|e| format!("spawn: {e}"))?;
    let mut reader = BufReader::new(reader);
    let mut buf = Vec::new();
    loop {
        buf.clear();
        match reader.read_until(b'\n', &mut buf) {
            Ok(0) | Err(_) => break,
            Ok(_) => {
                let line = String::from_utf8_lossy(&buf);
                on_line(line.trim_end_matches(['\r', '\n']));
            }
        }
    }
    let status = child.wait().map_err(|e| format!("wait: {e}"))?;
    Ok(status.code())
}

/// Run `cmd` to completion, inheriting stdio; `true` when it exits with 0.
pub fn run_inherit(mut cmd: Command) -> Result<bool, String> {
    let status = cmd.stdin(Stdio::null()).status().map_err(|e| format!("spawn {cmd:?}: {e}"))?;
    Ok(status.success())
}

/// Run `cmd` and return its stdout as text (stderr is dropped); `None` when it fails to start or
/// exits non-zero.
pub fn capture(mut cmd: Command) -> Option<String> {
    let out = cmd.stdin(Stdio::null()).stderr(Stdio::null()).output().ok()?;
    out.status.success().then(|| String::from_utf8_lossy(&out.stdout).into_owned())
}

// ---------------------------------------------------------------------------------------------
// The idle watchdog of a test run
// ---------------------------------------------------------------------------------------------

/// The arm / disarm rule of the idle watchdog. The clock runs only while a test binary runs:
/// from a cargo `Running …` (or `Doc-tests …`) header until cargo's `process didn't exit
/// successfully` line or the next header (after `test result:` too: a binary can hang at exit;
/// cargo prints the next header as soon as it exits, and ends the output after the last one). A silent compile or link
/// before the first header never trips it. Every line resets the clock.
#[derive(Clone, Debug)]
pub struct IdleWatch {
    limit: Duration,
    /// The running binary's file name (`rustdoc.exe` for doc tests) while armed.
    running: Option<String>,
    last: Instant,
}

impl IdleWatch {
    pub fn new(limit: Duration, now: Instant) -> Self {
        IdleWatch { limit, running: None, last: now }
    }

    /// Account for one output line seen at `now`.
    pub fn line(&mut self, line: &str, now: Instant) {
        self.last = now;
        if line.starts_with('{') {
            return;
        }
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("Running ") {
            self.running = Some(header_exe(rest));
        } else if t.starts_with("Doc-tests ") {
            self.running = Some("rustdoc.exe".to_string());
        } else if t.starts_with("process didn't exit successfully") {
            // Not at `test result:`: the binary still runs until cargo's
            // next header (or its own exit), and a hang at exit must be caught too.
            self.running = None;
        }
    }

    /// The silent binary's file name when the limit has passed while one runs.
    pub fn expired(&self, now: Instant) -> Option<&str> {
        let silent = now.saturating_duration_since(self.last);
        self.running.as_deref().filter(|_| silent >= self.limit)
    }

    /// After a kill: wait for the next header.
    pub fn disarm(&mut self) {
        self.running = None;
    }
}

/// The executable's file name (lowercase) in a `Running <src> (<path>)` header.
pub fn header_exe(rest: &str) -> String {
    let path = rest.rsplit_once('(').map(|(_, p)| p.trim_end_matches(')')).unwrap_or(rest);
    path.rsplit(['\\', '/']).next().unwrap_or(path).trim().to_ascii_lowercase()
}

/// One process of the machine's process table.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProcRow {
    pub pid: u32,
    pub parent: u32,
    /// The image path (empty when Windows doesn't say).
    pub path: String,
    /// The image file name (`Name`), set even when the path is empty: a
    /// non-elevated query reads an elevated process's `ExecutablePath` as empty.
    pub name: String,
}

/// Parse `pid<TAB>parent<TAB>path[<TAB>name]` lines (what [`process_table`] asks PowerShell for).
pub fn parse_process_table(text: &str) -> Vec<ProcRow> {
    text.lines()
        .filter_map(|l| {
            let mut f = l.trim_end_matches('\r').splitn(4, '\t');
            let pid = f.next()?.trim().parse().ok()?;
            let parent = f.next()?.trim().parse().ok()?;
            let path = f.next().unwrap_or("").trim().to_string();
            Some(ProcRow { pid, parent, path, name: f.next().unwrap_or("").trim().to_string() })
        })
        .collect()
}

/// The descendants of `root` (its children, their children, …) whose image file name is `exe`
/// (case-insensitive). Only `root`'s own tree is searched, never a process found by image name
/// alone: another lane runs the same crate's tests under the same hashed file name.
pub fn descendants_named(rows: &[ProcRow], root: u32, exe: &str) -> Vec<u32> {
    let mut tree = vec![root];
    let mut i = 0;
    while let Some(&p) = tree.get(i) {
        let children: Vec<u32> = rows.iter().filter(|r| r.parent == p && r.pid != p && !tree.contains(&r.pid)).map(|r| r.pid).collect();
        tree.extend(children);
        i += 1;
    }
    let named = |r: &ProcRow| r.path.rsplit(['\\', '/']).next().unwrap_or("").eq_ignore_ascii_case(exe);
    rows.iter().filter(|r| r.pid != root && tree.contains(&r.pid) && named(r)).map(|r| r.pid).collect()
}

/// The process table (pid, parent, image path, image name) from `Get-CimInstance Win32_Process`.
pub fn process_table() -> Option<Vec<ProcRow>> {
    let mut c = Command::new("powershell.exe");
    c.args([
        "-NoProfile",
        "-NonInteractive",
        "-Command",
        "Get-CimInstance Win32_Process | ForEach-Object { \"$($_.ProcessId)`t$($_.ParentProcessId)`t$($_.ExecutablePath)`t$($_.Name)\" }",
    ]);
    capture(c).map(|t| parse_process_table(&t))
}

/// `taskkill /F /T /PID <pid>` (the process and its own children); `true` when it succeeded.
pub fn kill_tree(pid: u32) -> bool {
    let mut c = Command::new("taskkill");
    c.args(["/F", "/T", "/PID", &pid.to_string()]);
    capture(c).is_some()
}

/// What the watchdog did to one silent binary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Kill {
    /// The binary's file name from its header (lowercase).
    pub exe: String,
    /// The killed process; `None` when it couldn't be found in the run's process tree and the
    /// whole run (the command's own child, by PID) was killed instead.
    pub pid: Option<u32>,
    pub idle: Duration,
}

/// What a watched run reports, in order.
pub enum Event<'a> {
    Line(&'a str),
    Killed(&'a Kill),
}

/// The result of [`run_merged_watched`].
#[derive(Debug)]
pub struct Watched {
    pub code: Option<i32>,
    pub kills: Vec<Kill>,
}

/// [`run_merged`] under the idle watchdog ([`IdleWatch`]): when a test binary prints nothing for
/// `idle`, that binary only (a descendant of this command's child with the header's file name,
/// found by PID) is killed, and cargo goes on with the next one (`--no-fail-fast`). Prints
/// nothing itself: a kill comes to `on_event` between the lines, as it happens.
pub fn run_merged_watched(mut cmd: Command, idle: Duration, mut on_event: impl FnMut(Event<'_>)) -> Result<Watched, String> {
    let (reader, writer) = std::io::pipe().map_err(|e| format!("pipe: {e}"))?;
    let writer2 = writer.try_clone().map_err(|e| format!("pipe: {e}"))?;
    cmd.stdin(Stdio::null()).stdout(Stdio::from(writer)).stderr(Stdio::from(writer2));
    let spawned = cmd.spawn();
    // The command holds the write ends: drop it so the reader sees EOF when the child exits.
    drop(cmd);
    let mut child = spawned.map_err(|e| format!("spawn: {e}"))?;
    let (tx, rx) = std::sync::mpsc::channel::<String>();
    let pump = std::thread::spawn(move || {
        let mut reader = BufReader::new(reader);
        let mut buf = Vec::new();
        loop {
            buf.clear();
            match reader.read_until(b'\n', &mut buf) {
                Ok(0) | Err(_) => break,
                Ok(_) => {
                    if tx.send(String::from_utf8_lossy(&buf).trim_end_matches(['\r', '\n']).to_string()).is_err() {
                        break;
                    }
                }
            }
        }
    });
    let mut watch = IdleWatch::new(idle, Instant::now());
    let mut kills = Vec::new();
    // Look at the clock at least this often (a short `idle`, in the tests, looks more often).
    let tick = (idle / 4).clamp(Duration::from_millis(50), Duration::from_secs(5));
    loop {
        match rx.recv_timeout(tick) {
            Ok(line) => {
                watch.line(&line, Instant::now());
                on_event(Event::Line(&line));
            }
            Err(RecvTimeoutError::Disconnected) => break,
            Err(RecvTimeoutError::Timeout) => {
                let Some(exe) = watch.expired(Instant::now()).map(str::to_string) else { continue };
                let found = process_table().map(|rows| descendants_named(&rows, child.id(), &exe)).unwrap_or_default();
                let killed: Vec<u32> = found.into_iter().filter(|&p| kill_tree(p)).collect();
                let pid = killed.first().copied();
                if pid.is_none() {
                    // The silent binary isn't in the tree (or won't die): end the whole run, ours by PID.
                    let _ = kill_tree(child.id());
                    let _ = child.kill();
                }
                let k = Kill { exe, pid, idle };
                on_event(Event::Killed(&k));
                kills.push(k);
                watch.disarm();
            }
        }
    }
    let _ = pump.join();
    let status = child.wait().map_err(|e| format!("wait: {e}"))?;
    Ok(Watched { code: status.code(), kills })
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIN: Duration = Duration::from_secs(60);

    /// A silent stretch while cargo builds never fires; one inside a running binary does,
    /// and the next header (or cargo's "didn't exit successfully") moves or ends it.
    #[test]
    fn the_watchdog_runs_only_while_a_test_binary_runs() {
        let t0 = Instant::now();
        let mut w = IdleWatch::new(10 * MIN, t0);
        w.line(r#"{"reason":"compiler-artifact"}"#, t0);
        w.line("   Compiling effectcraft-ui-egui v0.16.0", t0);
        assert_eq!(w.expired(t0 + 30 * MIN), None, "a 30-minute link before the first header");
        let t1 = t0 + 30 * MIN;
        w.line(r"     Running tests\it\main.rs (C:\x y\target\gate\deps\it-0109.exe)", t1);
        assert_eq!(w.expired(t1 + 9 * MIN), None, "under the limit");
        assert_eq!(w.expired(t1 + 10 * MIN), Some("it-0109.exe"), "silent for the limit inside a binary");
        w.line("test a ... ok", t1 + 9 * MIN);
        assert_eq!(w.expired(t1 + 10 * MIN), None, "every line resets the clock");
        w.line("test result: ok. 1 passed; 0 failed", t1 + 9 * MIN);
        // The binary still runs after its result line (a hang at exit).
        assert_eq!(w.expired(t1 + 60 * MIN), Some("it-0109.exe"), "still armed after the result line");
        w.line("   Doc-tests effectcraft_render", t1 + 60 * MIN);
        assert_eq!(w.expired(t1 + 70 * MIN), Some("rustdoc.exe"));
        w.line(r"     Running unittests src\lib.rs (target\gate\deps\effectcraft_gpu-ff.exe)", t1 + 70 * MIN);
        assert_eq!(w.expired(t1 + 80 * MIN), Some("effectcraft_gpu-ff.exe"), "the next header re-arms for its own binary");
        w.line("  process didn't exit successfully: `x.exe` (exit code: 1)", t1 + 80 * MIN);
        assert_eq!(w.expired(t1 + 99 * MIN), None);
        w.line(r"     Running unittests src\lib.rs (target\gate\deps\a-1.exe)", t1 + 99 * MIN);
        w.disarm();
        assert_eq!(w.expired(t1 + 200 * MIN), None, "a kill disarms until the next header");
    }

    /// The binary to kill is found in the run's own process tree only, never by image name.
    #[test]
    fn the_silent_binary_is_found_by_pid_in_the_runs_own_tree() {
        let table = [
            "10\t1\tC:\\rust\\cargo.exe",
            "11\t10\tC:\\rust\\cargo.exe",
            "12\t11\tC:\\lane-b\\gate\\deps\\IT-0109.exe",
            "13\t12\tC:\\runtime\\worker.exe",
            "20\t1\tC:\\rust\\cargo.exe",
            "21\t20\tC:\\lane-c\\gate\\deps\\it-0109.exe",
            "4\t0\t",
            "bad line",
        ]
        .join("\r\n");
        let rows = parse_process_table(&table);
        assert_eq!(rows.len(), 7);
        assert_eq!(rows[6], ProcRow { pid: 4, parent: 0, path: String::new(), name: String::new() });
        assert_eq!(descendants_named(&rows, 10, "it-0109.exe"), [12], "a grandchild through a rustup proxy; not the other lane's copy");
        assert_eq!(descendants_named(&rows, 20, "it-0109.exe"), [21]);
        assert!(descendants_named(&rows, 10, "absent.exe").is_empty());
        assert!(descendants_named(&rows, 12, "it-0109.exe").is_empty(), "never the root itself");
        assert_eq!(header_exe(r"tests\it\main.rs (C:\x y\gate\deps\IT-0109.exe)"), "it-0109.exe");
    }

    /// A fake test binary that hangs (a `ping` that would wait 30 s, under a `cmd` that
    /// printed its header) is killed by PID after the idle limit, and the run then goes on.
    #[test]
    fn a_hanging_child_is_killed_by_pid_and_the_run_goes_on() {
        let mut cmd = Command::new("cmd.exe");
        cmd.args(["/D", "/C", "echo      Running tests\\fake.rs (C:\\w\\deps\\PING.EXE)& ping -n 31 127.0.0.1 >nul& echo after"]);
        let start = Instant::now();
        let mut lines = Vec::new();
        let mut killed = Vec::new();
        let w = run_merged_watched(cmd, Duration::from_secs(2), |e| match e {
            Event::Line(l) => lines.push(l.to_string()),
            Event::Killed(k) => killed.push(k.clone()),
        });
        let w = w.expect("cmd runs");
        assert!(start.elapsed() < Duration::from_secs(25), "the ping was killed, not waited for: {:?}", start.elapsed());
        assert_eq!(w.kills.len(), 1, "{lines:?}");
        assert_eq!(w.kills, killed, "reported as it happened");
        assert_eq!(w.kills[0].exe, "ping.exe");
        assert!(w.kills[0].pid.is_some(), "found in the run's tree, not the whole-run fallback");
        assert!(lines.iter().any(|l| l == "after"), "the run went on after the kill: {lines:?}");
    }

    /// A binary that printed its `test result:` line but never exits (a hang at
    /// exit) is killed too, instead of the gate waiting for it forever.
    #[test]
    fn a_binary_that_hangs_after_its_result_line_is_killed() {
        let mut cmd = Command::new("cmd.exe");
        cmd.args([
            "/D",
            "/C",
            r"echo      Running tests\fake.rs (C:\w\deps\PING.EXE)& echo test result: ok. 1 passed; 0 failed& ping -n 31 127.0.0.1 >nul& echo after",
        ]);
        let start = Instant::now();
        let mut lines = Vec::new();
        let w = run_merged_watched(cmd, Duration::from_secs(2), |e| {
            if let Event::Line(l) = e {
                lines.push(l.to_string());
            }
        })
        .expect("cmd runs");
        assert!(start.elapsed() < Duration::from_secs(25), "the ping was killed, not waited for: {:?}", start.elapsed());
        assert_eq!(w.kills.len(), 1, "{lines:?}");
        assert!(w.kills[0].pid.is_some(), "found in the run's tree");
    }
}

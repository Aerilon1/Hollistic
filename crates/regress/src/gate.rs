//! `effectcraft-regress gate`: pass or fail for an install checkpoint.
//!
//! The steps are the parts of `cargo xtask ci` that can pass on this machine, with its known
//! failures handled by `known-failures.json`: fmt, clippy on the lines this fork changed, the
//! workspace tests against the known-failures list, the Direct3D 12 kernel check, and the xtask
//! `nvcodec`, `layers`, `assets` and `wasm` steps. A summary table closes the run; the exit code
//! is 0 only if every step passed or was skipped for a stated reason.

use std::collections::HashSet;
use std::fmt::Write as _;
use std::process::{Command, ExitCode};
use std::time::{Duration, Instant, SystemTime};

use crate::clippy;
use crate::known::{self, Entry, Kind, Verdict};
use crate::proc;
use crate::testrun::{self, Parsed, TestId};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Pass,
    Fail,
    Skipped,
}

impl Status {
    fn label(self) -> &'static str {
        match self {
            Status::Pass => "ok",
            Status::Fail => "FAIL",
            Status::Skipped => "SKIPPED",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Step {
    pub name: &'static str,
    pub status: Status,
    pub secs: f64,
    pub notes: String,
}

fn done(status: Status, notes: impl Into<String>) -> (Status, String) {
    (status, notes.into())
}

/// Every step, in the order they run.
/// `cpu` (the golden workflows' CPU tier, in this process) after `tests`.
const STEPS: &[&str] = &["fmt", "clippy", "tests", "cpu", "dx12", "nvcodec", "layers", "assets", "wasm"];

/// The gate's command line.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GateArgs {
    /// `--only a,b` (the steps to run, default all).
    pub only: Option<Vec<String>>,
    /// `--allow-no-gpu`: a machine without a GPU adapter may skip the dx12 step.
    pub allow_no_gpu: bool,
    /// `--no-prune`: a passing full gate keeps its target's stale units.
    pub no_prune: bool,
    /// `--idle-minutes N`: the watchdog kills a test binary silent this long
    /// (default [`IDLE_MINUTES`]).
    pub idle_minutes: Option<u64>,
    /// `--changed <rev>`: the per-package check (`crate::changed`): the tests of
    /// the crates the diff against `rev` touches and their dependents, the other steps by input.
    pub changed: Option<String>,
}

/// The watchdog's default limit (a judgment call: the slowest test binary here
/// prints a line well within it; libtest's own "running for over 60 seconds" notices count).
pub const IDLE_MINUTES: u64 = 10;

impl GateArgs {
    /// The watchdog's limit.
    pub fn idle(&self) -> Duration {
        Duration::from_secs(60 * self.idle_minutes.unwrap_or(IDLE_MINUTES))
    }

    /// Only a full gate (every step, not `--changed`) writes the run record
    /// (`live-units.json`) and prunes: a partial run's units are not all the gate's units.
    pub fn writes_record(&self) -> bool {
        self.only.is_none() && self.changed.is_none()
    }
}

/// The gate's cargo builds (`crate::prune` records the units they report; its
/// `record-units` replays them with `--no-run`).
pub const CLIPPY_ARGS: &[&str] = &["clippy", "--workspace", "--all-targets", "--profile", proc::PROFILE, "--message-format=json", "--", "--cap-lints", "warn"];
pub const TESTS_WS_ARGS: &[&str] =
    &["test", "--workspace", "--profile", proc::PROFILE, "--no-fail-fast", "--exclude", "effectcraft-regress", "--message-format=json"];
pub const TESTS_OWN_ARGS: &[&str] = &["test", "-p", "effectcraft-regress", "--profile", proc::PROFILE, "--lib", "--message-format=json"];
pub const DX12_ARGS: &[&str] = &[
    "test",
    "--workspace",
    "--profile",
    proc::PROFILE,
    "--exclude",
    "effectcraft-regress",
    "--lib",
    "--message-format=json",
    "--",
    "tests_custom_kernels",
    "--nocapture",
];
/// The build of this exe (`cargo run -p effectcraft-regress --profile gate`): its units are live too.
pub const SELF_BUILD_ARGS: &[&str] = &["build", "-p", "effectcraft-regress", "--profile", proc::PROFILE, "--message-format=json"];
/// The CPU ML worker the aibridge, ml and cli tests build in the gate profile (`cargo build -p
/// effectcraft-ml-worker --profile gate`): replayed after the steps (a no-op) so its units count.
pub const WORKER_BUILD_ARGS: &[&str] = &["build", "-p", "effectcraft-ml-worker", "--profile", proc::PROFILE, "--message-format=json"];
/// The builds a full gate records after its steps.
pub const RECORD_EXTRA_ARGS: &[&[&str]] = &[SELF_BUILD_ARGS, WORKER_BUILD_ARGS];
/// The builds a full gate's record must contain (the dx12 build is a
/// subset of the tests step's, and may be skipped without a GPU).
pub const RECORD_REQUIRED_ARGS: &[&[&str]] = &[CLIPPY_ARGS, TESTS_WS_ARGS, TESTS_OWN_ARGS];
pub const BUILD_ARGS: &[&[&str]] = &[CLIPPY_ARGS, TESTS_WS_ARGS, TESTS_OWN_ARGS, DX12_ARGS, SELF_BUILD_ARGS, WORKER_BUILD_ARGS];

/// The gate's usage line.
pub fn usage() -> String {
    format!("usage: effectcraft-regress gate [--only {}] [--changed <rev>] [--allow-no-gpu] [--no-prune] [--idle-minutes N]", STEPS.join(","))
}

/// `[--only a,b] [--changed <rev>] [--allow-no-gpu] [--no-prune] [--idle-minutes N]`.
pub fn parse_args(args: &[String]) -> Result<GateArgs, String> {
    let mut parsed = GateArgs::default();
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--only" => match it.next() {
                Some(list) => parsed.only = Some(list.split(',').map(str::to_string).collect()),
                None => return Err(usage()),
            },
            // Any git rev (`git merge-base custom HEAD`, `custom`); not an option.
            "--changed" => match it.next().filter(|r| !r.is_empty() && !r.starts_with('-')) {
                Some(rev) => parsed.changed = Some(rev.clone()),
                None => return Err(usage()),
            },
            "--allow-no-gpu" => parsed.allow_no_gpu = true,
            "--no-prune" => parsed.no_prune = true,
            "--idle-minutes" => match it.next().and_then(|n| n.parse::<u64>().ok()).filter(|&n| n > 0) {
                Some(n) => parsed.idle_minutes = Some(n),
                None => return Err(usage()),
            },
            _ => return Err(usage()),
        }
    }
    if let Some(bad) = parsed.only.iter().flatten().find(|s| !STEPS.contains(&s.as_str())) {
        return Err(format!("unknown step `{bad}` (steps: {})", STEPS.join(", ")));
    }
    Ok(parsed)
}

/// `gate [--only a,b]`.
pub fn run(args: &[String]) -> ExitCode {
    let parsed = match parse_args(args) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    // Changed mode: what the diff selects, before any step runs.
    let plan = match parsed.changed.as_deref().map(crate::changed::plan).transpose() {
        Ok(p) => p,
        Err(e) => {
            eprintln!("gate --changed: {e}");
            return ExitCode::from(2);
        }
    };
    if let Some(p) = &plan {
        println!("{}", p.headline());
        println!("{} changed files; steps: {}", p.files.len(), STEPS.iter().filter(|s| p.steps.runs(s)).copied().collect::<Vec<_>>().join(", "));
    }
    let start = SystemTime::now();
    let mut col = crate::prune::Collector::default();
    let steps = run_steps(parsed.only.as_deref(), parsed.allow_no_gpu, parsed.idle(), &mut col, plan.as_ref());
    let mut table = summary(&steps);
    if let Some(p) = &plan {
        table = format!("{}\n{table}", p.headline());
    }
    println!("\n{table}");
    // A copy in the regression store's `out\` (kept with the last
    // `report::KEEP_RUNS` runs).
    if let Some(p) = crate::report::save_gate_summary(&table) {
        println!("summary: {}", p.display());
        // And the step logs of this run beside it (the next gate overwrites them).
        if let Some(dir) = p.parent() {
            let kept = crate::report::save_gate_logs(dir, &log_dir(), start);
            if !kept.is_empty() {
                println!("logs: {} (in {})", kept.join(", "), dir.display());
            }
        }
    }
    let passed = steps.iter().all(|s| s.status != Status::Fail);
    // A full gate writes its record, prunes after a pass and ends with the size table.
    // Never a `--changed` run (which prunes the incremental dirs below).
    if parsed.writes_record() {
        crate::prune::after_full_gate(&mut col, start, passed, parsed.no_prune);
    }
    // A `--changed` run prunes the incremental cache only (no record, no units).
    if parsed.changed.is_some() {
        crate::prune::after_changed_gate(passed, parsed.no_prune);
    }
    if passed { ExitCode::SUCCESS } else { ExitCode::FAILURE }
}

fn run_steps(
    only: Option<&[String]>,
    allow_no_gpu: bool,
    idle: Duration,
    col: &mut crate::prune::Collector,
    changed: Option<&crate::changed::Plan>,
) -> Vec<Step> {
    let log_dir = log_dir();
    let _ = std::fs::create_dir_all(&log_dir);
    let known = std::fs::read_to_string(proc::root().join("crates").join("regress").join("known-failures.json"))
        .map_err(|e| format!("known-failures.json: {e}"))
        .and_then(|t| known::load(&t));
    let mut out = Vec::new();
    for &name in STEPS {
        if only.is_some_and(|o| !o.iter().any(|s| s == name)) {
            continue;
        }
        // A step whose inputs the diff didn't touch: SKIPPED, never PASS.
        if changed.is_some_and(|p| !p.steps.runs(name)) {
            println!("\n--- {name}: {}", crate::changed::SKIP_NOTE);
            out.push(Step { name, status: Status::Skipped, secs: 0.0, notes: crate::changed::SKIP_NOTE.to_string() });
            continue;
        }
        println!("\n=== gate: {name} ===");
        let start = Instant::now();
        let (status, notes) = match name {
            "fmt" => fmt(),
            "clippy" => clippy_step(&log_dir, col),
            "tests" => tests(&known, &log_dir, idle, col, changed),
            // The integration test `tests/cpu_tier.rs` is left out of the tests step (this exe
            // can't be relinked while it runs): this step covers it.
            "cpu" => match crate::report::gate_cpu() {
                Ok((true, note)) => done(Status::Pass, note),
                Ok((false, note)) => done(Status::Fail, note),
                Err(e) => done(Status::Fail, e),
            },
            "dx12" => dx12(&known, &log_dir, allow_no_gpu, idle, col),
            "nvcodec" | "layers" | "assets" => xtask(name),
            "wasm" => wasm(),
            _ => done(Status::Fail, "unknown step"),
        };
        let secs = start.elapsed().as_secs_f64();
        println!("--- {name}: {} ({}) {notes}", status.label(), fmt_secs(secs));
        out.push(Step { name, status, secs, notes });
    }
    out
}

fn log_dir() -> std::path::PathBuf {
    crate::prune::default_target_dir().join("regress-gate")
}

fn fmt_secs(s: f64) -> String {
    let s = s.round() as u64;
    if s >= 60 { format!("{}m{:02}s", s / 60, s % 60) } else { format!("{s}s") }
}

/// The closing table: step, result, time, notes.
pub fn summary(steps: &[Step]) -> String {
    let w = steps.iter().map(|s| s.name.len()).max().unwrap_or(4).max(4);
    let mut t = String::new();
    let _ = writeln!(t, "{:<w$}  {:<7}  {:>6}  notes", "step", "result", "time");
    for s in steps {
        let _ = writeln!(t, "{:<w$}  {:<7}  {:>6}  {}", s.name, s.status.label(), fmt_secs(s.secs), s.notes);
    }
    let failed: Vec<&str> = steps.iter().filter(|s| s.status == Status::Fail).map(|s| s.name).collect();
    if failed.is_empty() {
        let _ = write!(t, "gate: PASS");
    } else {
        let _ = write!(t, "gate: FAIL ({})", failed.join(", "));
    }
    t
}

// ---------------------------------------------------------------------------------------------
// fmt
// ---------------------------------------------------------------------------------------------

/// Plain `cargo fmt --check`: `--all` also walks `vendor/` and fails there.
fn fmt() -> (Status, String) {
    match proc::run_inherit(proc::cargo_cmd(&["fmt", "--check"])) {
        Ok(true) => done(Status::Pass, ""),
        Ok(false) => done(Status::Fail, "cargo fmt --check reports differences"),
        Err(e) => done(Status::Fail, e),
    }
}

// ---------------------------------------------------------------------------------------------
// clippy
// ---------------------------------------------------------------------------------------------

fn clippy_step(log_dir: &std::path::Path, col: &mut crate::prune::Collector) -> (Status, String) {
    let root = proc::root();
    let git = |args: &[&str]| {
        let mut g = Command::new("git");
        g.arg("-C").arg(&root).args(args);
        proc::capture(g)
    };
    // `main...HEAD` would be the committed changes only, numbered as in HEAD; clippy reads the
    // working tree. So: the merge base against the working tree, plus the untracked files.
    let Some(base) = git(&["merge-base", "main", "HEAD"]).map(|s| s.trim().to_string()).filter(|s| !s.is_empty()) else {
        return done(Status::Fail, "`git merge-base main HEAD` failed (is there a local `main` branch?)");
    };
    let Some(diff) = git(&["diff", "-U0", "--no-color", "--no-ext-diff", "--no-textconv", "--src-prefix=a/", "--dst-prefix=b/", &base]) else {
        return done(Status::Fail, format!("`git diff -U0 {base}` failed"));
    };
    let mut hunks = clippy::parse_hunks(&diff);
    let Some(untracked) = git(&["ls-files", "--others", "--exclude-standard", "-z"]) else {
        return done(Status::Fail, "`git ls-files --others` failed");
    };
    clippy::add_untracked(&mut hunks, &untracked);

    // `--cap-lints warn`: a deny-by-default lint on upstream code must not stop the crates above it.
    let cmd = proc::cargo_cmd(CLIPPY_ARGS);
    let mut log = String::new();
    let mut diags: Vec<clippy::Diag> = Vec::new();
    let mut seen = HashSet::new();
    col.begin_args(CLIPPY_ARGS);
    let code = proc::run_merged(cmd, |line| {
        col.line(line);
        log.push_str(line);
        log.push('\n');
        if let Some(d) = clippy::parse_diag(line) {
            // The same lint shows once per target (lib, lib test, ...).
            if seen.insert((d.file.clone(), d.line_start, d.code.clone(), d.message.clone())) {
                diags.push(d);
            }
        } else if line.starts_with("error") {
            println!("{line}");
        }
    });
    let _ = std::fs::write(log_dir.join("clippy.log"), &log);
    let code = match code {
        Ok(c) => c,
        Err(e) => return done(Status::Fail, e),
    };
    let report = clippy::classify(diags, &hunks);
    for d in report.compile_errors.iter().chain(&report.ours) {
        print!("{}", d.rendered);
    }
    if !report.others.is_empty() {
        println!("lints on lines we did not change ({} in {} files; not failures):", report.others_total(), report.others.len());
        let mut files: Vec<(&String, &usize)> = report.others.iter().collect();
        files.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
        for (f, n) in files.iter().take(25) {
            println!("  {n:>4}  {f}");
        }
        if files.len() > 25 {
            println!("  ... and {} more files", files.len() - 25);
        }
    }
    let counts = format!("{} on our lines, {} compile errors, {} elsewhere", report.ours.len(), report.compile_errors.len(), report.others_total());
    if report.failed() {
        return done(Status::Fail, counts);
    }
    if code != Some(0) {
        return done(
            Status::Fail,
            format!("cargo clippy exited with {code:?} and no diagnostic explains it (a killed rustc?); see {}", log_dir.join("clippy.log").display()),
        );
    }
    done(Status::Pass, counts)
}

// ---------------------------------------------------------------------------------------------
// tests
// ---------------------------------------------------------------------------------------------

/// Echo only the lines that tell progress: headers, results, failures, errors.
fn echo_test_line(line: &str) {
    if echoes(line) {
        println!("{line}");
    }
}

/// [`echo_test_line`]'s filter. libtest's `test X has been running for over 60
/// seconds` notices too, so a slow or stuck test shows on the console before the watchdog acts.
pub fn echoes(line: &str) -> bool {
    let t = line.trim_start();
    if line.starts_with('{') {
        return false;
    }
    t.starts_with("Running ")
        || t.starts_with("Doc-tests ")
        || t.starts_with("test result:")
        || t.contains(" ... FAILED")
        || t.starts_with("error")
        || (t.starts_with("test ") && t.contains(" has been running for over "))
}

/// The console line for a watchdog kill.
pub fn watchdog_note(what: &str, k: &proc::Kill) -> String {
    let silent = if k.idle.as_secs() >= 60 { format!("{} min", k.idle.as_secs() / 60) } else { format!("{} s", k.idle.as_secs()) };
    match k.pid {
        Some(pid) => format!("watchdog: {what} silent for {silent}, killed (pid {pid})"),
        None => format!("watchdog: {what} silent for {silent}; not found in the run's process tree, killed the whole run"),
    }
}

/// `<package> <target>` of the binary `k` killed, from the run's lines so far.
fn killed_label(lines: &[String], k: &proc::Kill) -> String {
    testrun::target_of_exe(&testrun::parse(lines), &k.exe).map_or_else(|| k.exe.clone(), |t| format!("{} {}", t.package, t.target))
}

/// After a kill, the killed binary's tests that never reported become named
/// failures: its tests are listed (`<exe> <filters> --list --format terse`, and the ignored ones
/// with `--ignored`, in the package directory as cargo runs it).
fn record_kills(parsed: &mut Parsed, kills: &[proc::Kill], args: &[&str]) {
    let filters = test_filters(args);
    for k in kills {
        let Some(target) = testrun::target_of_exe(parsed, &k.exe) else { continue };
        let Some((exe, dir)) = parsed.exes.get(&target).cloned() else { continue };
        let Some(listed) = list_tests(&exe, &dir, &filters, &[]) else {
            println!("watchdog: could not list the tests of {exe}; only the aborted target is recorded");
            continue;
        };
        let ignored = list_tests(&exe, &dir, &filters, &["--ignored"]).unwrap_or_default();
        for id in testrun::record_kill(parsed, &target, &listed, &ignored) {
            println!("no result (watchdog): {} {} {}", id.package, id.target, id.test);
        }
    }
}

/// The libtest arguments of a cargo test command (after its `--`).
fn test_filters<'a>(args: &[&'a str]) -> Vec<&'a str> {
    args.iter().skip_while(|a| **a != "--").skip(1).copied().collect()
}

/// `<exe> <filters> --list --format terse <extra>` in `dir` (as cargo runs it): the test names,
/// in libtest's order.
fn list_tests(exe: &str, dir: &str, filters: &[&str], extra: &[&str]) -> Option<Vec<String>> {
    let mut c = Command::new(exe);
    c.args(filters).args(["--list", "--format", "terse"]).args(extra);
    if !dir.is_empty() {
        c.current_dir(dir);
    }
    proc::capture(c).map(|t| testrun::parse_list(&t))
}

/// Tooling — libtest's thread count for a run with these arguments: `--test-threads`,
/// else `RUST_TEST_THREADS`, else the machine's parallelism (libtest's own rule).
pub fn test_threads(filters: &[&str]) -> usize {
    let arg = filters.windows(2).find(|w| w[0] == "--test-threads").and_then(|w| w[1].parse().ok());
    let eq = || filters.iter().find_map(|f| f.strip_prefix("--test-threads=")?.parse().ok());
    let env = || std::env::var("RUST_TEST_THREADS").ok()?.parse().ok();
    arg.or_else(eq).or_else(env).filter(|&n: &usize| n > 0).unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get()))
}

/// Tooling — the console line naming the tests the killed binary was still running
/// ([`testrun::still_running`]); `None` when its tests can't be listed.
pub fn still_running_note(lines: &[String], k: &proc::Kill, filters: &[&str]) -> Option<String> {
    let parsed = testrun::parse(lines);
    let target = testrun::target_of_exe(&parsed, &k.exe)?;
    let (exe, dir) = parsed.exes.get(&target)?;
    let listed = list_tests(exe, dir, filters, &[])?;
    let s = testrun::still_running(lines, &k.exe, &listed, test_threads(filters));
    let what = format!("{} {}", target.package, target.target);
    Some(if s.all_reported {
        format!("watchdog: every test of {what} had reported: it hung at exit")
    } else if s.started.is_empty() && s.maybe.is_empty() {
        format!("watchdog: {what}: no test was running when killed")
    } else {
        let started = if s.started.is_empty() { "?".to_string() } else { s.started.join(", ") };
        let mut n = format!("watchdog: {what} was still running: {started}");
        if !s.maybe.is_empty() {
            n.push_str(&format!("; maybe started: {}", s.maybe.join(", ")));
        }
        n
    })
}

/// Run one cargo command, parse it, and apply the known-failures rules.
struct TestRun {
    parsed: Parsed,
    lines: Vec<String>,
    code: Option<i32>,
}

fn run_cargo_test(args: &[&str], envs: &[(&str, &str)], idle: Duration, col: &mut crate::prune::Collector) -> Result<TestRun, String> {
    let mut cmd = proc::cargo_cmd(args);
    cmd.envs(envs.iter().copied());
    let mut lines: Vec<String> = Vec::new();
    col.begin_args(args);
    // Under the idle watchdog.
    let watched = proc::run_merged_watched(cmd, idle, |e| match e {
        proc::Event::Line(l) => {
            col.line(l);
            echo_test_line(l);
            lines.push(l.to_string());
        }
        proc::Event::Killed(k) => {
            let note = watchdog_note(&killed_label(&lines, k), k);
            println!("{note}");
            lines.push(note);
            // Tooling — which tests hung (libtest names a test only when it ends).
            if let Some(running) = still_running_note(&lines, k, &test_filters(args)) {
                println!("{running}");
                lines.push(running);
            }
        }
    })?;
    let mut parsed = testrun::parse(&lines);
    record_kills(&mut parsed, &watched.kills, args);
    Ok(TestRun { parsed, lines, code: watched.code })
}

/// A rerun under the watchdog: the code, and whether `ok` held for a line.
fn watched_rerun(cmd: Command, idle: Duration, col: &mut crate::prune::Collector, ok: impl Fn(&str) -> bool) -> (Result<Option<i32>, String>, bool) {
    let mut seen = false;
    let mut lines: Vec<String> = Vec::new();
    let r = proc::run_merged_watched(cmd, idle, |e| match e {
        proc::Event::Line(l) => {
            col.line(l);
            seen |= ok(l);
            lines.push(l.to_string());
        }
        proc::Event::Killed(k) => println!("  {}", watchdog_note(&killed_label(&lines, k), k)),
    });
    // A kill is never a pass, whatever printed before it.
    let killed = r.as_ref().is_ok_and(|w| !w.kills.is_empty());
    (r.map(|w| w.code), seen && !killed)
}

/// Rerun one test alone; `true` when it passed.
fn rerun_alone(parsed: &Parsed, id: &TestId, envs: &[(&str, &str)], idle: Duration, col: &mut crate::prune::Collector) -> bool {
    let Some(target) = parsed.targets.iter().find(|t| t.package == id.package && t.target == id.target) else {
        return false;
    };
    let args = with_json(testrun::rerun_args(target, &id.test));
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let mut cmd = proc::cargo_cmd(&args);
    cmd.envs(envs.iter().copied());
    col.begin();
    let (code, ok) = watched_rerun(cmd, idle, col, |l| l.trim_start().starts_with("test result: ok. 1 passed"));
    let passed = ok && code == Ok(Some(0));
    println!("  rerun {} {} {}: {}", id.package, id.target, id.test, if passed { "passed" } else { "failed" });
    passed
}

/// Rerun the target of `id` without the `skip` tests; `true` when it finished and passed.
fn rerun_without(parsed: &Parsed, id: &TestId, skip: &[String], envs: &[(&str, &str)], idle: Duration, col: &mut crate::prune::Collector) -> bool {
    let Some(target) = parsed.targets.iter().find(|t| t.package == id.package && t.target == id.target) else {
        return false;
    };
    let args = with_json(testrun::rerun_without_args(target, skip));
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let mut cmd = proc::cargo_cmd(&args);
    cmd.envs(envs.iter().copied());
    col.begin();
    let (code, ok) = watched_rerun(cmd, idle, col, |l| l.trim_start().starts_with("test result: ok."));
    let passed = ok && code == Ok(Some(0));
    println!("  rerun {} {} without {}: {}", id.package, id.target, skip.join(", "), if passed { "passed" } else { "failed" });
    passed
}

/// A rerun's cargo arguments with JSON messages (before the `--`), so the record
/// gets the units it builds: `-p <pkg>` unifies features differently from `--workspace`, and an
/// unrecorded rerun build was pruned and rebuilt at every rerun.
pub fn with_json(mut args: Vec<String>) -> Vec<String> {
    let at = args.iter().position(|a| a == "--").unwrap_or(args.len());
    args.insert(at, "--message-format=json".to_string());
    args
}

/// Whether `tasklist /FO CSV /NH` output lists `EffectCraft.exe` (an exact image
/// name: `effectcraft-regress.exe` and the CLI don't count).
/// Or [`process_list`]'s lines (image name, then the command line): upstream's
/// crash reporter is a second `EffectCraft.exe` started with [`CRASH_REPORTER_FLAG`], and
/// it stays open with its dialog after the app it watched went away; it isn't the app.
pub fn effectcraft_running(process_list: &str) -> bool {
    process_list.lines().any(|l| {
        let first = l.trim().trim_start_matches('"').split('"').next().unwrap_or("");
        first.eq_ignore_ascii_case("EffectCraft.exe") && !l.contains(CRASH_REPORTER_FLAG)
    })
}

/// The flag upstream's crash reporter process is started with
/// (`apps/effectcraft/src/crash_report.rs`).
pub const CRASH_REPORTER_FLAG: &str = "--internal-crash-reporter";

/// What [`wait_for_effectcraft_to_close`] found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CloseWait {
    NotRunning,
    /// It was running and closed within the wait.
    Closed,
    TimedOut,
}

/// Poll `list` (the process list; `None` when it can't be read, counted as not running) until
/// Hollistic is gone, at most `polls` times, calling `pause` between polls. Never kills it.
pub fn wait_for_effectcraft_to_close(list: &mut dyn FnMut() -> Option<String>, pause: &mut dyn FnMut(), polls: u32) -> CloseWait {
    let running = |list: &mut dyn FnMut() -> Option<String>| list().is_some_and(|l| effectcraft_running(&l));
    if !running(list) {
        return CloseWait::NotRunning;
    }
    println!("  close Hollistic for the GPU rerun (waiting up to {} s)", u64::from(polls) * GPU_WAIT_POLL.as_secs());
    for _ in 0..polls {
        pause();
        if !running(list) {
            return CloseWait::Closed;
        }
    }
    CloseWait::TimedOut
}

const GPU_WAIT_POLL: std::time::Duration = std::time::Duration::from_secs(2);
const GPU_WAIT_POLLS: u32 = 30;

fn tasklist() -> Option<String> {
    let mut c = Command::new("tasklist");
    c.args(["/FI", "IMAGENAME eq EffectCraft.exe", "/FO", "CSV", "/NH"]);
    proc::capture(c)
}

/// The running `EffectCraft.exe` processes with their command lines (`tasklist`
/// shows none), one `"EffectCraft.exe","<command line>"` line each, for [`effectcraft_running`];
/// `tasklist`'s list when the query can't run.
fn process_list() -> Option<String> {
    let mut c = Command::new("powershell.exe");
    c.args([
        "-NoProfile",
        "-NonInteractive",
        "-Command",
        "Get-CimInstance Win32_Process -Filter \"Name='EffectCraft.exe'\" | ForEach-Object { '\"EffectCraft.exe\",\"' + $_.CommandLine + '\"' }",
    ]);
    proc::capture(c).or_else(tasklist)
}

/// Before a `needs-gpu` rerun: ask for EffectCraft to be closed and wait up to 60 s; then run
/// anyway with a warning.
fn ask_to_close_effectcraft() {
    if wait_for_effectcraft_to_close(&mut process_list, &mut || std::thread::sleep(GPU_WAIT_POLL), GPU_WAIT_POLLS) == CloseWait::TimedOut {
        println!("  warning: EffectCraft is still running; rerunning the GPU test anyway");
    }
}

fn judge(run: &TestRun, entries: &[Entry], envs: &[(&str, &str)], idle: Duration, col: &mut crate::prune::Collector) -> Verdict {
    let col = std::cell::RefCell::new(col);
    known::evaluate_with(
        &run.parsed,
        entries,
        &mut |id| {
            if entries.iter().find(|e| e.matches(id)).is_some_and(|e| e.kind == Kind::NeedsGpu) {
                ask_to_close_effectcraft();
            }
            rerun_alone(&run.parsed, id, envs, idle, &mut col.borrow_mut())
        },
        &mut |id, skip| rerun_without(&run.parsed, id, skip, envs, idle, &mut col.borrow_mut()),
    )
}

fn describe(v: &Verdict, parsed: &Parsed) -> String {
    let mut s =
        format!("{} known failures unchanged, {} now passing, {} new", v.unchanged.len() + v.recovered.len(), v.now_passing.len(), v.new_failures.len());
    // A binary that died says how, in the summary table too.
    for id in v.new_failures.iter().filter(|id| id.test == testrun::ABORTED) {
        if let Some(c) = abort_cause_of(parsed, id) {
            s.push_str(&format!("; {} {} aborted: {}", id.package, id.target, c.describe()));
        }
    }
    s
}

/// How the target named by an `ABORTED` pseudo-test died.
fn abort_cause_of<'a>(parsed: &'a Parsed, id: &TestId) -> Option<&'a testrun::AbortCause> {
    parsed.causes.iter().find(|(t, _)| t.package == id.package && t.target == id.target).map(|(_, c)| c)
}

fn print_verdict(v: &Verdict, parsed: &Parsed) {
    for id in &v.new_failures {
        // A test that never reported before a watchdog kill says so.
        let note = if parsed.no_result.contains(id) { " (no result: watchdog)" } else { "" };
        // An aborted binary: the exit status and its last words.
        let cause =
            if id.test == testrun::ABORTED { abort_cause_of(parsed, id).map(|c| format!(" [{}]", c.describe())).unwrap_or_default() } else { String::new() };
        println!("NEW FAILURE: {} {} {}{note}{cause}", id.package, id.target, id.test);
    }
    for id in &v.unchanged {
        println!("known failure (unchanged): {} {} {}", id.package, id.target, id.test);
    }
    for id in &v.recovered {
        println!("known flaky / needs-gpu test failed, then passed alone: {} {} {}", id.package, id.target, id.test);
    }
    for e in &v.now_passing {
        println!("remove from known-failures.json (now passing): {} {} {}  [remove when: {}]", e.package, e.target, e.test, e.remove_when);
    }
}

/// The exit code cargo test uses for failing tests.
const TESTS_FAILED: i32 = 101;

/// The tests step's cargo runs: the full gate's two, or in changed mode the
/// workspace run with this exe as cargo's test runner (only the selected packages' binaries run;
/// the build is the full gate's, unit for unit) and regress's own run when it is selected.
fn test_commands(changed: Option<&crate::changed::Plan>) -> Result<Vec<(Vec<String>, Vec<(String, String)>)>, String> {
    let owned = |a: &[&str]| a.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    let Some(p) = changed else {
        return Ok(vec![(owned(TESTS_WS_ARGS), vec![]), (owned(TESTS_OWN_ARGS), vec![])]);
    };
    let mut out = Vec::new();
    if p.steps.tests {
        let exe = std::env::current_exe().map_err(|e| format!("this exe's path: {e}"))?;
        let mut args = owned(TESTS_WS_ARGS);
        args.extend(["--config".to_string(), crate::changed::runner_config(&exe)?]);
        let selected: Vec<String> = p.selected().into_iter().collect();
        out.push((args, vec![(crate::changed::SELECT_ENV.to_string(), selected.join(","))]));
    }
    if p.steps.own_tests {
        out.push((owned(TESTS_OWN_ARGS), vec![]));
    }
    Ok(out)
}

fn tests(
    known: &Result<Vec<Entry>, String>,
    log_dir: &std::path::Path,
    idle: Duration,
    col: &mut crate::prune::Collector,
    changed: Option<&crate::changed::Plan>,
) -> (Status, String) {
    let entries = match known {
        Ok(e) => e,
        Err(e) => return done(Status::Fail, e.clone()),
    };
    let commands = match test_commands(changed) {
        Ok(c) => c,
        Err(e) => return done(Status::Fail, e),
    };
    // A nearly full drive fails the Generative Fill tests with no hint.
    let target = crate::prune::default_target_dir();
    if let Some(w) = crate::prune::disk_floor_warning(crate::prune::free_space(&target), &target) {
        println!("{w}");
    }
    // The gate runs as `target\gate\effectcraft-regress.exe`, and Windows can't overwrite a
    // running exe: the regress crate's own tests run separately, lib only.
    let mut runs = Vec::new();
    for (args, envs) in &commands {
        let args: Vec<&str> = args.iter().map(String::as_str).collect();
        let envs: Vec<(&str, &str)> = envs.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
        match run_cargo_test(&args, &envs, idle, col) {
            Ok(r) => runs.push(r),
            Err(e) => return done(Status::Fail, e),
        }
    }
    let mut lines = Vec::new();
    let mut problems = Vec::new();
    for r in &runs {
        lines.extend(r.lines.iter().cloned());
        if !r.parsed.build_errors.is_empty() {
            problems.push(format!("build errors: {}", r.parsed.build_errors.join("; ")));
        }
        if !matches!(r.code, Some(0) | Some(TESTS_FAILED)) {
            problems.push(format!("cargo test exited with {:?}", r.code));
        } else if r.code == Some(TESTS_FAILED) && r.parsed.failed.is_empty() {
            problems.push("cargo test reported failures but none could be read from its output".to_string());
        }
    }
    let _ = std::fs::write(log_dir.join("tests.log"), lines.join("\n"));
    if !problems.is_empty() {
        return done(Status::Fail, problems.join("; "));
    }
    // One verdict over both runs: merge the parsed results.
    let mut merged = Parsed::default();
    for r in &mut runs {
        let p = std::mem::take(&mut r.parsed);
        merged.failed.extend(p.failed);
        merged.passed.extend(p.passed);
        merged.targets.extend(p.targets);
        merged.aborted.extend(p.aborted);
        merged.results_passed += p.results_passed;
        merged.full_names.extend(p.full_names);
        merged.exes.extend(p.exes);
        merged.no_result.extend(p.no_result);
        merged.causes.extend(p.causes);
    }
    // Changed mode: the skipped binaries and the other crates' doc tests drop out.
    if let Some(p) = changed {
        crate::changed::retain_selected(&mut merged, &p.selected());
    }
    let combined = TestRun { parsed: merged, lines: Vec::new(), code: Some(0) };
    let v = judge(&combined, entries, &[], idle, col);
    print_verdict(&v, &combined.parsed);
    // Rows that matched no test: a notice, not a failure.
    let unused = match changed {
        // Only the selected crates' rows.
        Some(p) => known::unused_rows_selected(&combined.parsed, entries, &p.selected().iter().map(|s| testrun::short_package(s)).collect()),
        None => known::unused_rows(&combined.parsed, entries),
    };
    for n in &unused {
        println!("{n}");
    }
    let mut notes = format!("{} passed; {}", combined.parsed.results_passed, describe(&v, &combined.parsed));
    if !unused.is_empty() {
        notes.push_str(&format!("; {} unused rows (notice)", unused.len()));
    }
    if v.failed() { done(Status::Fail, notes) } else { done(Status::Pass, notes) }
}

// ---------------------------------------------------------------------------------------------
// the Direct3D 12 kernel check
// ---------------------------------------------------------------------------------------------

/// `tests_custom_kernels` under `WGPU_BACKEND=dx12`: FXC must accept every kernel family.
fn dx12(
    known: &Result<Vec<Entry>, String>,
    log_dir: &std::path::Path,
    allow_no_gpu: bool,
    idle: Duration,
    col: &mut crate::prune::Collector,
) -> (Status, String) {
    let entries = match known {
        Ok(e) => e,
        Err(e) => return done(Status::Fail, e.clone()),
    };
    // On the primary GPU unless WGPU_ADAPTER_NAME says otherwise.
    let pin = crate::machine::adapter_pin();
    let mut envs = vec![("WGPU_BACKEND", "dx12")];
    envs.extend(pin.as_deref().map(|p| ("WGPU_ADAPTER_NAME", p)));
    // `--workspace --lib`, as in the tests step, keeps the feature set (and the build) the same.
    let run = match run_cargo_test(DX12_ARGS, &envs, idle, col) {
        Ok(r) => r,
        Err(e) => return done(Status::Fail, e),
    };
    let _ = std::fs::write(log_dir.join("dx12.log"), run.lines.join("\n"));
    if !run.parsed.build_errors.is_empty() {
        return done(Status::Fail, format!("build errors: {}", run.parsed.build_errors.join("; ")));
    }
    let v = judge(&run, entries, &envs, idle, col);
    print_verdict(&v, &run.parsed);
    if v.failed() {
        return done(Status::Fail, describe(&v, &run.parsed));
    }
    if !matches!(run.code, Some(0) | Some(TESTS_FAILED)) {
        return done(Status::Fail, format!("cargo test exited with {:?}", run.code));
    }
    if run.code == Some(TESTS_FAILED) && run.parsed.failed.is_empty() {
        return done(Status::Fail, "cargo test reported failures but none could be read from its output");
    }
    kernel_check_result(&run.lines, &describe(&v, &run.parsed), allow_no_gpu)
}

/// Read the markers the kernel test prints: a skip, a count on an adapter, or neither (the test
/// did not run, which must not pass silently). "no adapter" is a failure on a
/// machine with a GPU (a broken Direct3D 12 device would otherwise pass the gate); only
/// `--allow-no-gpu` makes it a skip.
pub fn kernel_check_result(lines: &[String], extra: &str, allow_no_gpu: bool) -> (Status, String) {
    if lines.iter().any(|l| l.contains("dx12 kernels: SKIPPED (no adapter)")) {
        return if allow_no_gpu {
            done(Status::Skipped, "dx12 kernels: SKIPPED (no adapter; --allow-no-gpu)")
        } else {
            done(Status::Fail, "dx12 kernels: no Direct3D 12 adapter (is the GPU driver working? pass --allow-no-gpu on a machine without a GPU)")
        };
    }
    let checked = lines.iter().find_map(|l| l.split_once("dx12 kernels: ").map(|(_, r)| r.trim().to_string()).filter(|r| r.contains("kernels checked")));
    match checked {
        // The adapter name ends with its backend: a Vulkan device (`WGPU_BACKEND` ignored) proves
        // nothing about FXC.
        Some(c) if c.ends_with("(Dx12)") => done(Status::Pass, format!("{c}; {extra}")),
        Some(c) => done(Status::Fail, format!("the kernels were checked on another backend, not Direct3D 12: {c}")),
        None => done(Status::Fail, "the kernel test did not report a result (did `tests_custom_kernels` run?)"),
    }
}

// ---------------------------------------------------------------------------------------------
// xtask steps and wasm
// ---------------------------------------------------------------------------------------------

/// `nvcodec`, `layers` and `assets` as they are (`cargo xtask <name>`).
fn xtask(name: &str) -> (Status, String) {
    match proc::run_inherit(proc::cargo_cmd(&["run", "--quiet", "--package", "xtask", "--", name])) {
        Ok(true) => done(Status::Pass, ""),
        Ok(false) => done(Status::Fail, format!("cargo xtask {name} failed")),
        Err(e) => done(Status::Fail, e),
    }
}

/// The web build isn't used in this fork (the user's decision, 2026-10-15): the wasm step is
/// always skipped, and says so.
fn wasm() -> (Status, String) {
    println!("{WASM_SKIPPED}");
    done(Status::Skipped, WASM_SKIPPED)
}

/// What the wasm step reports.
const WASM_SKIPPED: &str = "wasm: SKIPPED (the web build isn't used in this fork)";

#[cfg(test)]
mod tests {
    use super::*;

    fn step(name: &'static str, status: Status, notes: &str) -> Step {
        Step { name, status, secs: 75.0, notes: notes.into() }
    }

    #[test]
    fn the_summary_lists_every_step_and_says_pass_only_without_a_failure() {
        let t = summary(&[step("fmt", Status::Pass, ""), step("wasm", Status::Skipped, "target not installed")]);
        assert!(t.contains("fmt"), "{t}");
        assert!(t.contains("SKIPPED"), "{t}");
        assert!(t.contains("1m15s"), "{t}");
        assert!(t.ends_with("gate: PASS"), "{t}");
        let t = summary(&[step("fmt", Status::Pass, ""), step("tests", Status::Fail, "1 new")]);
        assert!(t.ends_with("gate: FAIL (tests)"), "{t}");
    }

    #[test]
    fn the_kernel_check_reports_skipped_rather_than_passing_silently() {
        let lines = |s: &[&str]| -> Vec<String> { s.iter().map(|l| l.to_string()).collect() };
        let (s, n) =
            kernel_check_result(&lines(&["effectcraft-gpu tests: no GPU adapter, skipping GPU comparisons", "dx12 kernels: SKIPPED (no adapter)"]), "", true);
        assert_eq!(s, Status::Skipped, "--allow-no-gpu makes no adapter a skip");
        assert!(n.contains("SKIPPED (no adapter"));
        let (s, n) = kernel_check_result(&lines(&["dx12 kernels: SKIPPED (no adapter)"]), "", false);
        assert_eq!(s, Status::Fail, "no adapter on a machine with a GPU is a failure");
        assert!(n.contains("--allow-no-gpu"), "{n}");
        let (s, n) = kernel_check_result(&lines(&["dx12 kernels: 209 kernels checked on NVIDIA GeForce (Dx12)"]), "0 known failures unchanged", false);
        assert_eq!(s, Status::Pass);
        assert!(n.contains("209 kernels checked"));
        let (s, _) = kernel_check_result(&lines(&["running 0 tests"]), "", true);
        assert_eq!(s, Status::Fail, "a test that never ran is not a pass");
        let (s, n) = kernel_check_result(&lines(&["dx12 kernels: 209 kernels checked on NVIDIA GeForce (Vulkan)"]), "", true);
        assert_eq!(s, Status::Fail, "{n}: the check is about FXC, so it must run on Direct3D 12");
    }

    #[test]
    fn unknown_or_malformed_options_are_rejected() {
        let a = |s: &[&str]| -> Vec<String> { s.iter().map(|x| x.to_string()).collect() };
        assert!(parse_args(&a(&["--nope"])).is_err());
        assert!(parse_args(&a(&["--only"])).is_err());
        assert!(parse_args(&a(&["--only", "fmt,bogus"])).is_err());
        assert_eq!(
            parse_args(&a(&["--only", "fmt,clippy"])),
            Ok(GateArgs { only: Some(vec!["fmt".to_string(), "clippy".to_string()]), allow_no_gpu: false, ..GateArgs::default() })
        );
        assert_eq!(parse_args(&[]), Ok(GateArgs::default()));
        assert_eq!(
            parse_args(&a(&["--allow-no-gpu", "--only", "dx12"])),
            Ok(GateArgs { only: Some(vec!["dx12".to_string()]), allow_no_gpu: true, ..GateArgs::default() })
        );
        assert_eq!(parse_args(&a(&["--no-prune"])), Ok(GateArgs { no_prune: true, ..GateArgs::default() }));
        // The watchdog's limit.
        assert_eq!(GateArgs::default().idle(), Duration::from_secs(600), "10 minutes by default");
        let one = parse_args(&a(&["--idle-minutes", "1"]));
        assert_eq!(one.as_ref().map(GateArgs::idle), Ok(Duration::from_secs(60)));
        for bad in [&["--idle-minutes"][..], &["--idle-minutes", "0"], &["--idle-minutes", "x"]] {
            assert!(parse_args(&a(bad)).is_err(), "{bad:?}");
        }
    }

    /// `--changed <rev>` takes a value (never the next option) and combines with `--only`.
    #[test]
    fn changed_takes_a_rev_and_combines_with_only() {
        let a = |s: &[&str]| -> Vec<String> { s.iter().map(|x| x.to_string()).collect() };
        assert_eq!(parse_args(&a(&["--changed", "88761258"])), Ok(GateArgs { changed: Some("88761258".into()), ..GateArgs::default() }));
        assert_eq!(
            parse_args(&a(&["--changed", "custom", "--only", "tests"])),
            Ok(GateArgs { changed: Some("custom".into()), only: Some(vec!["tests".into()]), ..GateArgs::default() })
        );
        for bad in [&["--changed"][..], &["--changed", "--only", "fmt"], &["--changed", ""]] {
            assert!(parse_args(&a(bad)).is_err(), "{bad:?}");
        }
        assert!(usage().contains("--changed <rev>"));
    }

    /// A `--changed` run never writes (or replaces) the full gate's `live-units.json` and
    /// never prunes; neither does `--only`. Only the full gate does.
    #[test]
    fn only_a_full_gate_writes_the_record_and_prunes() {
        assert!(GateArgs::default().writes_record());
        assert!(!GateArgs { changed: Some("custom".into()), ..GateArgs::default() }.writes_record());
        assert!(!GateArgs { changed: Some("custom".into()), no_prune: false, ..GateArgs::default() }.writes_record());
        assert!(!GateArgs { only: Some(vec!["tests".into()]), ..GateArgs::default() }.writes_record());
    }

    /// The changed-mode test commands keep the full gate's workspace command (same units)
    /// with this exe as the runner and the selection in the environment; regress's own run only
    /// when it is selected; nothing when no crate changed.
    #[test]
    fn changed_mode_runs_the_full_gates_test_command_through_the_runner() {
        let full = test_commands(None).expect("full");
        assert_eq!(full.len(), 2);
        assert!(full.iter().all(|(_, env)| env.is_empty()));
        let md = serde_json::json!({
            "workspace_root": r"C:\w",
            "workspace_members": ["t", "r"],
            "packages": [
                {"name": "effectcraft-time", "id": "t", "manifest_path": r"C:\w\crates\time\Cargo.toml", "dependencies": []},
                {"name": "effectcraft-regress", "id": "r", "manifest_path": r"C:\w\crates\regress\Cargo.toml",
                 "dependencies": [{"name": "effectcraft-time", "path": r"C:\w\crates\time", "kind": null}]},
            ],
        });
        let g = crate::changed::parse_metadata(&md.to_string()).expect("fixture");
        let plan = crate::changed::Plan::new("base", vec!["crates/time/src/lib.rs".into()], &g);
        let cmds = test_commands(Some(&plan)).expect("changed");
        assert_eq!(cmds.len(), 2, "the workspace run and regress's own");
        let (args, env) = &cmds[0];
        assert_eq!(&args[..TESTS_WS_ARGS.len()], TESTS_WS_ARGS, "the full gate's command, so the same units");
        assert_eq!(args[TESTS_WS_ARGS.len()], "--config");
        assert!(args[TESTS_WS_ARGS.len() + 1].contains("__test-runner"), "{args:?}");
        assert_eq!(env, &[(crate::changed::SELECT_ENV.to_string(), "effectcraft-regress,effectcraft-time".to_string())]);
        assert_eq!(cmds[1].0, TESTS_OWN_ARGS);
        let docs = crate::changed::Plan::new("base", vec!["docs/a.md".into()], &g);
        assert!(test_commands(Some(&docs)).expect("none").is_empty());
    }

    /// Libtest's slow-test notices reach the console with the headers and results.
    #[test]
    fn the_console_shows_slow_test_notices() {
        assert!(echoes("test ui_gpu::viewer_draws_gpu_frames_that_match_the_cpu has been running for over 60 seconds"));
        assert!(echoes(r"     Running tests\it\main.rs (C:\w\it-1.exe)"));
        assert!(echoes("test result: ok. 3 passed; 0 failed"));
        assert!(echoes("test a ... FAILED"));
        assert!(!echoes("test a ... ok"));
        assert!(!echoes(r#"{"reason":"compiler-artifact","x":"test a has been running for over 60 seconds"}"#));
        assert!(!echoes("thread 'a' panicked: has been running for over budget"), "only libtest's own line");
    }

    /// The kill line names the target, the time and the pid (or the whole-run fallback).
    #[test]
    fn the_watchdog_line_names_the_target_and_the_pid() {
        let k = proc::Kill { exe: "it-1.exe".into(), pid: Some(4242), idle: Duration::from_secs(600) };
        assert_eq!(watchdog_note("ui-egui test:it", &k), "watchdog: ui-egui test:it silent for 10 min, killed (pid 4242)");
        let k = proc::Kill { pid: None, idle: Duration::from_secs(2), ..k };
        assert!(watchdog_note("x", &k).contains("silent for 2 s; not found"));
    }

    #[test]
    fn the_process_check_reads_the_task_list() {
        let running = "\"EffectCraft.exe\",\"1234\",\"Console\",\"1\",\"150,000 K\"\r\n";
        assert!(effectcraft_running(running));
        assert!(!effectcraft_running("INFO: No tasks are running which match the specified criteria.\r\n"));
        assert!(!effectcraft_running("\"effectcraft-regress.exe\",\"99\",\"Console\",\"1\",\"10 K\"\r\n"), "only the app's own image name counts");
        assert!(!effectcraft_running(""));
    }

    /// upstream's crash reporter (a second `EffectCraft.exe`) isn't the app:
    /// after the app went away its dialog doesn't hold the GPU rerun.
    #[test]
    fn the_crash_reporter_is_not_effectcraft_running() {
        let app = r#""EffectCraft.exe",""C:\Program Files\EffectCraft\EffectCraft.exe" project.ecproj""#.to_owned() + "\r\n";
        let helper = r#""EffectCraft.exe",""C:\Program Files\EffectCraft\EffectCraft.exe" --internal-crash-reporter 4242""#.to_owned() + "\r\n";
        assert!(effectcraft_running(&app));
        assert!(!effectcraft_running(&helper), "the crash reporter alone");
        assert!(effectcraft_running(&format!("{app}{helper}")), "the app with its reporter");
    }

    #[test]
    fn the_gpu_rerun_waits_for_effectcraft_and_never_kills_it() {
        // Not running: no wait at all.
        let mut pauses = 0;
        let r = wait_for_effectcraft_to_close(&mut || Some(String::new()), &mut || pauses += 1, 30);
        assert_eq!((r, pauses), (CloseWait::NotRunning, 0));
        // Unreadable process list: counted as not running.
        assert_eq!(wait_for_effectcraft_to_close(&mut || None, &mut || (), 30), CloseWait::NotRunning);
        // Running, then closed on the third look.
        let mut looks = 0;
        let mut pauses = 0;
        let r = wait_for_effectcraft_to_close(
            &mut || {
                looks += 1;
                Some(if looks < 3 { "\"EffectCraft.exe\",\"1\"".to_string() } else { String::new() })
            },
            &mut || pauses += 1,
            30,
        );
        assert_eq!((r, pauses), (CloseWait::Closed, 2));
        // Still running at the end of the wait: it times out (the caller reruns with a warning).
        let mut pauses = 0;
        let r = wait_for_effectcraft_to_close(&mut || Some("\"EffectCraft.exe\",\"1\"".to_string()), &mut || pauses += 1, 5);
        assert_eq!((r, pauses), (CloseWait::TimedOut, 5));
    }

    #[test]
    fn gate_reruns_report_json_before_the_test_args() {
        let a = |s: &[&str]| -> Vec<String> { s.iter().map(|x| x.to_string()).collect() };
        assert_eq!(
            with_json(a(&["test", "-p", "x", "--lib", "--", "--exact", "t"])),
            a(&["test", "-p", "x", "--lib", "--message-format=json", "--", "--exact", "t"])
        );
        assert_eq!(with_json(a(&["test", "--doc"])), a(&["test", "--doc", "--message-format=json"]));
    }

    #[test]
    fn the_wasm_step_is_always_skipped() {
        let (status, notes) = wasm();
        assert!(matches!(status, Status::Skipped));
        assert_eq!(notes, "wasm: SKIPPED (the web build isn't used in this fork)");
    }

    /// The step's summary note names an aborted binary's exit status and last words (the
    /// shape of integration 25's lost `ui_custom`), and says nothing more for an ordinary failure.
    #[test]
    fn the_summary_note_names_how_an_aborted_binary_died() {
        let target = testrun::Target { package: "ui-egui".into(), full: "effectcraft-ui-egui".into(), target: "test:ui_custom".into() };
        let aborted = TestId { package: "ui-egui".into(), target: "test:ui_custom".into(), test: testrun::ABORTED.into() };
        let plain = TestId { package: "ui-egui".into(), target: "test:ui_custom".into(), test: "a::b".into() };
        let mut parsed = Parsed::default();
        parsed.causes.insert(
            target,
            testrun::AbortCause {
                status: "0xc0000409, STATUS_STACK_BUFFER_OVERRUN".into(),
                last_lines: vec!["memory allocation of 530841600 bytes failed".into()],
            },
        );
        let verdict =
            |ids: &[&TestId]| Verdict { new_failures: ids.iter().map(|i| (*i).clone()).collect(), unchanged: vec![], recovered: vec![], now_passing: vec![] };
        let note = describe(&verdict(&[&aborted]), &parsed);
        assert_eq!(
            note,
            "0 known failures unchanged, 0 now passing, 1 new; ui-egui test:ui_custom aborted: exit 0xc0000409 (abort: out of memory (an allocation failed)); last output: memory allocation of 530841600 bytes failed"
        );
        assert_eq!(describe(&verdict(&[&plain]), &parsed), "0 known failures unchanged, 0 now passing, 1 new", "a failing test needs no cause");
        assert_eq!(describe(&verdict(&[&aborted]), &Parsed::default()), "0 known failures unchanged, 0 now passing, 1 new", "no cause known, none invented");
    }

    /// tooling (integration 65): fixtures of `the_watchdog_names_a_test_that_hangs_at_thread_exit`.
    /// Ignored, and they hang only under [`hang_fixture::ENV`]: a plain `--ignored` run passes them.
    mod hang_fixture {
        use std::cell::RefCell;
        use std::time::Duration;

        pub const ENV: &str = "EFFECTCRAFT_REGRESS_HANG_FIXTURE";

        /// Dropped at its thread's exit: libtest has the result by then, and its main thread waits
        /// in the thread's join, so it prints nothing more (no 60 s notice either).
        struct HangAtExit;
        impl Drop for HangAtExit {
            fn drop(&mut self) {
                std::thread::sleep(Duration::from_secs(120));
            }
        }
        thread_local! { static AT_EXIT: RefCell<Option<HangAtExit>> = const { RefCell::new(None) }; }

        #[test]
        #[ignore = "a fixture of the watchdog test"]
        fn a_quick() {}

        #[test]
        #[ignore = "a fixture of the watchdog test"]
        fn b_hangs_at_thread_exit() {
            if std::env::var_os(ENV).is_some() {
                AT_EXIT.with(|h| *h.borrow_mut() = Some(HangAtExit));
                // a and c report first.
                std::thread::sleep(Duration::from_secs(1));
            }
        }

        #[test]
        #[ignore = "a fixture of the watchdog test"]
        fn c_quick() {}
    }

    /// tooling (integration 65): a real libtest binary (this one, running the fixtures on two
    /// threads) whose test thread never exits goes silent; the watchdog kills it and names that
    /// test, which libtest itself never printed.
    #[cfg(windows)]
    #[test]
    fn the_watchdog_names_a_test_that_hangs_at_thread_exit() {
        use std::os::windows::process::CommandExt;
        let exe = std::env::current_exe().expect("the test exe").display().to_string();
        let filters = ["--ignored", "--test-threads", "2", "gate::tests::hang_fixture::"];
        let mut cmd = Command::new("cmd.exe");
        cmd.raw_arg(format!("/D /C \"echo      Running unittests src\\lib.rs ({exe})& \"{exe}\" {}\"", filters.join(" ")));
        cmd.env(hang_fixture::ENV, "1");
        let mut lines = vec![
            serde_json::json!({
                "reason": "compiler-artifact", "package_id": "path+file:///w/crates/regress#effectcraft-regress@0.21.0",
                "manifest_path": concat!(env!("CARGO_MANIFEST_DIR"), "\\Cargo.toml"),
                "target": { "kind": ["lib"], "name": "effectcraft_regress" }, "profile": { "test": true },
                "executable": exe
            })
            .to_string(),
        ];
        let mut notes = Vec::new();
        let start = Instant::now();
        let w = proc::run_merged_watched(cmd, Duration::from_secs(3), |e| match e {
            proc::Event::Line(l) => lines.push(l.to_string()),
            proc::Event::Killed(k) => notes.push(still_running_note(&lines, k, &filters)),
        })
        .expect("cmd runs");
        assert!(start.elapsed() < Duration::from_secs(60), "killed, not waited for: {:?}", start.elapsed());
        assert_eq!(w.kills.len(), 1, "{lines:?}");
        assert!(w.kills[0].pid.is_some(), "found in the run's tree");
        assert!(lines.iter().any(|l| l.contains("test gate::tests::hang_fixture::c_quick ... ok")), "{lines:?}");
        assert!(!lines.iter().any(|l| l.contains("b_hangs_at_thread_exit")), "libtest never names it: {lines:?}");
        assert_eq!(notes, [Some("watchdog: regress lib was still running: gate::tests::hang_fixture::b_hangs_at_thread_exit".to_string())]);
    }

    /// tooling: libtest's thread count, as the run's arguments set it.
    #[test]
    fn the_thread_count_follows_the_test_arguments() {
        assert_eq!(test_threads(&["--test-threads", "3", "x::"]), 3);
        assert_eq!(test_threads(&["--test-threads=5"]), 5);
        assert!(test_threads(&["--test-threads=0"]) >= 1, "0 is no count");
    }
}

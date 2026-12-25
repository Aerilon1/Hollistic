//! Parsing the output of `cargo test --message-format=json` (stdout and stderr merged in order).
//!
//! The JSON `compiler-artifact` lines say which package and target each test executable belongs
//! to; the human `Running …` header (stderr) says which executable runs next; libtest's
//! `test … FAILED` lines and `failures:` lists name the failures. A test is identified by
//! `{package, target, test}` where `package` is the crate name without its `effectcraft-` prefix
//! and `target` is `lib`, `bin:<name>`, `test:<name>` or `doc`.

use std::collections::{BTreeSet, HashMap, HashSet};

use serde_json::Value;

/// A test executable that ran (or should have run).
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Target {
    /// Short package name (`render`, `ui-egui`, `cli`, `effectcraft` for the app).
    pub package: String,
    /// The full cargo package name (`effectcraft-render`), for rerunning.
    pub full: String,
    /// `lib`, `bin:<name>`, `test:<name>` or `doc`.
    pub target: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TestId {
    pub package: String,
    pub target: String,
    pub test: String,
}

/// The name used for a target that started and never printed its `test result:` line (a crash or
/// an abort in the middle of the run).
pub const ABORTED: &str = "(target aborted)";

#[derive(Debug, Default)]
pub struct Parsed {
    pub failed: BTreeSet<TestId>,
    pub passed: HashSet<TestId>,
    /// Every target that ran, in order.
    pub targets: Vec<Target>,
    /// Targets that started and never finished (their `ABORTED` pseudo-test is also in `failed`).
    pub aborted: Vec<Target>,
    /// Compile / link errors: the run is not trustworthy.
    pub build_errors: Vec<String>,
    /// The sum of the `N passed` counts of every `test result:` line.
    pub results_passed: usize,
    /// Full cargo package name for each failing or passing short name seen.
    pub full_names: HashMap<String, String>,
    /// Each test executable's path and its package directory (where cargo runs
    /// it), to list a killed binary's tests.
    pub exes: HashMap<Target, (String, String)>,
    /// The tests in `failed` only because they never reported before a watchdog
    /// kill (`(no result: watchdog)`).
    pub no_result: BTreeSet<TestId>,
    /// How each aborted target died: cargo's exit status and the last lines it
    /// printed that aren't libtest's.
    pub causes: HashMap<Target, AbortCause>,
}

/// Why a test binary died without its `test result:` line (an abort, a crash).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AbortCause {
    /// cargo's status text without the `exit code: ` label (`0xc0000409, STATUS_STACK_BUFFER_OVERRUN`);
    /// empty when cargo printed no `process didn't exit successfully` line.
    pub status: String,
    /// The last few lines the binary printed that aren't libtest's (`test … ok`, `running N tests`,
    /// slow-test notices) or cargo's own error trailer, oldest first.
    pub last_lines: Vec<String>,
}

/// How many of the binary's last words an [`AbortCause`] keeps.
const CAUSE_LINES: usize = 3;

impl AbortCause {
    /// The exit code (`0xc0000409`, `101`), lowercase, when cargo gave one.
    pub fn code(&self) -> Option<String> {
        let c = self.status.split([',', ' ']).find(|w| !w.is_empty())?;
        Some(c.to_ascii_lowercase())
    }

    /// A plain name for the common Windows codes.
    pub fn name(&self) -> Option<&'static str> {
        match self.code()?.as_str() {
            // Rust's allocation-failure handler aborts: fail-fast 0xC0000409 (not a stack overflow).
            "0xc0000409" if self.last_lines.iter().any(|l| l.contains("memory allocation of")) => Some("abort: out of memory (an allocation failed)"),
            "0xc0000409" => Some("abort: a panic while panicking, or a stack buffer overrun"),
            "0xc00000fd" => Some("stack overflow"),
            "0xc0000005" => Some("access violation"),
            _ => None,
        }
    }

    /// `exit 0xc0000409 (abort: out of memory (an allocation failed)); last output: … | …`.
    pub fn describe(&self) -> String {
        let mut s = match (self.code(), self.name()) {
            (Some(c), Some(n)) => format!("exit {c} ({n})"),
            (Some(c), None) => format!("exit {c}"),
            (None, _) => "no exit status".to_string(),
        };
        if !self.last_lines.is_empty() {
            let lines: Vec<String> = self.last_lines.iter().map(|l| l.chars().take(160).collect()).collect();
            s.push_str(&format!("; last output: {}", lines.join(" | ")));
        }
        s
    }
}

/// A line of a binary's output that says something about its death: not libtest's
/// own progress (`test … ok`, `running N tests`, a slow-test notice) and not cargo's trailer.
fn is_cause_line(t: &str) -> bool {
    const NOT: [&str; 12] = [
        "test ",
        "running ",
        "failures:",
        "---- ",
        "error: test failed",
        "Caused by:",
        "note: ",
        "process didn't exit",
        "Running ",
        "Doc-tests ",
        "warning: ",
        "error: could not compile",
    ];
    !t.is_empty() && !NOT.iter().any(|p| t.starts_with(p))
}

/// The test executable a cargo `process didn't exit` command line runs: the first
/// `….exe` in it that is one of ours (the changed-mode runner's own exe comes first on that line).
fn exe_of_cmdline<'a>(cmdline_lower: &str, exes: &'a HashMap<String, Target>) -> Option<&'a Target> {
    let mut from = 0;
    while let Some(i) = cmdline_lower[from..].find(".exe") {
        let end = from + i + 4;
        if let Some(t) = exes.get(file_name(&cmdline_lower[..end])) {
            return Some(t);
        }
        from = end;
    }
    None
}

/// The short package name: `effectcraft-render` -> `render`; the app (`effectcraft`) stays.
pub fn short_package(full: &str) -> String {
    full.strip_prefix("effectcraft-").unwrap_or(full).to_string()
}

/// The package name out of a cargo `package_id` (`path+file:///x/crates/render#effectcraft-render@0.7.0`,
/// `path+file:///x/crates/render#0.7.0` or the old `effectcraft-render 0.7.0 (path+file:///x)`).
pub fn package_name_from_id(id: &str) -> Option<String> {
    if let Some((url, frag)) = id.split_once('#') {
        return match frag.split_once('@') {
            Some((name, _)) => Some(name.to_string()),
            None => url.trim_end_matches('/').rsplit('/').next().map(str::to_string),
        };
    }
    id.split_whitespace().next().map(str::to_string)
}

fn file_name(path: &str) -> &str {
    path.rsplit(['\\', '/']).next().unwrap_or(path)
}

/// `test:cli` for an integration test, `lib`, `bin:x` for a unit-test executable.
fn target_label(kinds: &[&str], name: &str) -> String {
    if kinds.contains(&"test") {
        format!("test:{name}")
    } else if kinds.contains(&"bin") {
        format!("bin:{name}")
    } else {
        "lib".to_string()
    }
}

/// Parse a whole run. See the module docs for the expected shape.
pub fn parse(lines: &[String]) -> Parsed {
    let mut out = Parsed::default();
    // executable file name (lowercase) -> target
    let mut exes: HashMap<String, Target> = HashMap::new();
    let mut current: Option<Target> = None;
    let mut saw_result = true;
    let mut in_failures = false;
    let mut listed_any = false;

    // The lines since the current binary started that say something (`is_cause_line`).
    let mut recent: Vec<String> = Vec::new();

    let close = |out: &mut Parsed, current: &mut Option<Target>, saw_result: bool, recent: &[String]| {
        if let Some(t) = current.take()
            && !saw_result
            && !no_libtest(&t)
        {
            mark_aborted(out, &t);
            set_cause(out, &t, "", recent);
        }
    };

    for raw in lines {
        let line = raw.as_str();
        if line.starts_with('{') {
            let Ok(v) = serde_json::from_str::<Value>(line) else { continue };
            match v["reason"].as_str() {
                Some("compiler-artifact") => {
                    let (Some(exe), Some(id)) = (v["executable"].as_str(), v["package_id"].as_str()) else { continue };
                    let Some(full) = package_name_from_id(id) else { continue };
                    let kinds: Vec<&str> = v["target"]["kind"].as_array().map(|a| a.iter().filter_map(Value::as_str).collect()).unwrap_or_default();
                    let name = v["target"]["name"].as_str().unwrap_or_default();
                    let label = target_label(&kinds, name);
                    let short = short_package(&full);
                    out.full_names.insert(short.clone(), full.clone());
                    let target = Target { package: short, full, target: label };
                    // The executable and the package directory cargo runs it in.
                    let dir = v["manifest_path"].as_str().and_then(|m| std::path::Path::new(m).parent()).map(|d| d.display().to_string()).unwrap_or_default();
                    out.exes.insert(target.clone(), (exe.to_string(), dir));
                    exes.insert(file_name(exe).to_ascii_lowercase(), target);
                }
                Some("compiler-message") if v["message"]["level"] == "error" => {
                    let m = v["message"]["message"].as_str().unwrap_or_default();
                    if !m.starts_with("aborting due to") {
                        out.build_errors.push(m.to_string());
                    }
                }
                _ => {}
            }
            continue;
        }
        let t = line.trim();

        if let Some(rest) = t.strip_prefix("Running ") {
            close(&mut out, &mut current, saw_result, &recent);
            recent.clear();
            in_failures = false;
            let exe = rest.rsplit_once('(').map(|(_, p)| p.trim_end_matches(')')).map(file_name).unwrap_or_default().to_ascii_lowercase();
            let target = exes.get(&exe).cloned().unwrap_or_else(|| fallback_target(rest, &exe));
            out.targets.push(target.clone());
            current = Some(target);
            saw_result = false;
        } else if let Some(rest) = t.strip_prefix("Doc-tests ") {
            close(&mut out, &mut current, saw_result, &recent);
            recent.clear();
            in_failures = false;
            let short = short_package(&rest.trim().replace('_', "-"));
            let full =
                out.full_names.get(&short).cloned().unwrap_or_else(|| if short == "effectcraft" { short.clone() } else { format!("effectcraft-{short}") });
            let target = Target { package: short, full, target: "doc".to_string() };
            out.targets.push(target.clone());
            current = Some(target);
            saw_result = false;
        } else if t.starts_with("test result:") {
            out.results_passed += passed_count(t);
            saw_result = true;
            in_failures = false;
        } else if let Some(rest) = t.strip_prefix("test ") {
            if let Some(name) = rest.strip_suffix(" ... FAILED") {
                out.failed.insert(id_in(&current, name));
            } else if let Some(name) = rest.strip_suffix(" ... ok") {
                out.passed.insert(id_in(&current, name));
            }
        } else if t == "failures:" {
            in_failures = true;
            listed_any = false;
        } else if in_failures {
            if let Some(name) = line.strip_prefix("    ").filter(|n| !n.trim().is_empty() && !n.starts_with(' ')) {
                out.failed.insert(id_in(&current, name.trim()));
                listed_any = true;
            } else if t.is_empty() && !listed_any {
                // The blank line right after `failures:`.
            } else {
                in_failures = false;
            }
        }
        // cargo's `process didn't exit successfully: `<exe> [args]` (exit code: X)`: a binary that
        // crashed (any code but libtest's 101), even after its `test result:` line (a crash at
        // exit), or that exited with 101 without a failing test, did not pass.
        if let Some(rest) = t.strip_prefix("process didn't exit successfully: `")
            && let Some((cmdline, status)) = rest.split_once('`')
        {
            let lower = cmdline.to_ascii_lowercase();
            if let Some(target) = exe_of_cmdline(&lower, &exes).cloned() {
                let failed_test = out.failed.iter().any(|f| f.package == target.package && f.target == target.target);
                if !status.contains("(exit code: 101)") || !failed_test {
                    mark_aborted(&mut out, &target);
                    // cargo's status and the binary's last words.
                    let status = status.trim().trim_start_matches('(').trim_end_matches(')');
                    set_cause(&mut out, &target, status.strip_prefix("exit code: ").unwrap_or(status), &recent);
                }
            }
        }
        // Remember what the binary said, for the cause of an abort.
        if current.is_some() && is_cause_line(t) {
            recent.push(t.to_string());
            if recent.len() > 8 {
                recent.remove(0);
            }
        }
        // Text errors count only outside a test binary: a test may print a failing inner cargo run
        // (`posterize-bands` builds a crate for wasm32). A real build error comes before any test runs.
        let running = current.is_some() && !saw_result;
        if !running
            && (t.starts_with("error: could not compile")
                || t.starts_with("error[E")
                || t.starts_with("error: failed to")
                || t.starts_with("error: linking with"))
        {
            out.build_errors.push(t.to_string());
        }
    }
    close(&mut out, &mut current, saw_result, &recent);
    out
}

/// Test binaries with `harness = false` (upstream's helper-host protocol check,
/// #889): they print no `test result:` line, so a missing one is no abort; a failure exits
/// non-zero, which cargo's `process didn't exit successfully` line reports.
const NO_LIBTEST: &[(&str, &str)] = &[("helper-host", "test:it")];

fn no_libtest(t: &Target) -> bool {
    NO_LIBTEST.iter().any(|(p, k)| t.package == *p && t.target == *k)
}

/// Note how `t` died (the first note wins: the `process didn't exit` line's status
/// comes before the binary is closed without a result).
fn set_cause(out: &mut Parsed, t: &Target, status: &str, recent: &[String]) {
    let from = recent.len().saturating_sub(CAUSE_LINES);
    out.causes.entry(t.clone()).or_insert_with(|| AbortCause { status: status.to_string(), last_lines: recent.get(from..).unwrap_or_default().to_vec() });
}

/// Record that `t` died without a clean result (its `ABORTED` pseudo-test fails).
fn mark_aborted(out: &mut Parsed, t: &Target) {
    out.failed.insert(TestId { package: t.package.clone(), target: t.target.clone(), test: ABORTED.to_string() });
    if !out.aborted.contains(t) {
        out.aborted.push(t.clone());
    }
}

/// `N` of `test result: ok. N passed; …`.
fn passed_count(result_line: &str) -> usize {
    let Some((head, _)) = result_line.split_once(" passed") else { return 0 };
    head.rsplit(' ').next().and_then(|n| n.parse().ok()).unwrap_or(0)
}

/// A target for a `Running` header whose executable has no artifact line (a sample without JSON).
fn fallback_target(rest: &str, exe: &str) -> Target {
    let stem = exe.rsplit_once('-').map(|(s, _)| s).unwrap_or(exe).trim_end_matches(".exe");
    if rest.starts_with("unittests") {
        let short = short_package(&stem.replace('_', "-"));
        let target = if rest.contains("main.rs") || rest.contains("\\bin\\") || rest.contains("/bin/") { format!("bin:{short}") } else { "lib".to_string() };
        let full = if short == "effectcraft" { short.clone() } else { format!("effectcraft-{short}") };
        Target { package: short, full, target }
    } else {
        Target { package: "?".to_string(), full: "?".to_string(), target: format!("test:{stem}") }
    }
}

fn id_in(current: &Option<Target>, test: &str) -> TestId {
    let (package, target) = match current {
        Some(t) => (t.package.clone(), t.target.clone()),
        None => ("?".to_string(), "?".to_string()),
    };
    // `name - should panic` is run as `name`.
    let test = test.strip_suffix(" - should panic").unwrap_or(test).to_string();
    TestId { package, target, test }
}

/// The cargo arguments that run exactly one test again, alone.
pub fn rerun_args(t: &Target, test: &str) -> Vec<String> {
    let mut a = target_args(t);
    a.push(test.to_string());
    a
}

/// The cargo arguments that run the whole target again except the `skip` tests.
pub fn rerun_without_args(t: &Target, skip: &[String]) -> Vec<String> {
    let mut a = target_args(t);
    for s in skip {
        a.extend(["--skip".to_string(), s.clone()]);
    }
    a
}

/// The target whose executable has this file name (lowercase, as
/// [`crate::proc::header_exe`] gives it).
pub fn target_of_exe(parsed: &Parsed, exe: &str) -> Option<Target> {
    parsed.exes.iter().find(|(_, (path, _))| file_name(path).eq_ignore_ascii_case(exe)).map(|(t, _)| t.clone())
}

/// The test names of libtest's `--list --format terse` output (`name: test`).
pub fn parse_list(text: &str) -> Vec<String> {
    text.lines().filter_map(|l| l.trim_end().strip_suffix(": test")).map(str::to_string).collect()
}

/// Record a binary the watchdog killed: each of its `listed` tests (minus the
/// `ignored` ones) that printed no result is a failure, noted in `no_result`, and the target is
/// aborted. Returns the tests it added. Never a pass.
pub fn record_kill(parsed: &mut Parsed, target: &Target, listed: &[String], ignored: &[String]) -> Vec<TestId> {
    let mut added = Vec::new();
    for name in listed.iter().filter(|n| !ignored.contains(n)) {
        let id = TestId { package: target.package.clone(), target: target.target.clone(), test: name.clone() };
        if !parsed.passed.contains(&id) && !parsed.failed.contains(&id) {
            parsed.failed.insert(id.clone());
            parsed.no_result.insert(id.clone());
            added.push(id);
        }
    }
    mark_aborted(parsed, target);
    added
}

/// Tooling — the tests a binary the watchdog killed was still running, as far as its
/// output tells. libtest starts its tests in `--list` order, at most `threads` at a time, and
/// prints a test's line only when it ends; its main thread prints a "has been running for over 60
/// seconds" notice for a stuck test, unless it is itself stuck (joining a test thread that never
/// exits: integration 65's ui-egui lib printed none in 10 min).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StillRunning {
    /// Started for sure and never reported: a test listed after them reported, or libtest said so.
    pub started: Vec<String>,
    /// Maybe started: the next unreported ones in `--list` order, as many as had a thread free.
    pub maybe: Vec<String>,
    /// Every listed test reported (the binary hung after its tests, at exit).
    pub all_reported: bool,
}

/// Tooling — [`StillRunning`] of the binary `exe` (the header's lowercase file name) from
/// the run's `lines` (its last `Running` section), its `listed` tests (`--list` order) and
/// libtest's thread count.
pub fn still_running(lines: &[String], exe: &str, listed: &[String], threads: usize) -> StillRunning {
    let from = lines.iter().rposition(|l| l.trim().strip_prefix("Running ").is_some_and(|r| crate::proc::header_exe(r) == exe)).map_or(0, |i| i + 1);
    let mut reported: HashSet<&str> = HashSet::new();
    let mut slow: HashSet<&str> = HashSet::new();
    for l in lines.get(from..).unwrap_or_default() {
        let Some(rest) = l.trim().strip_prefix("test ") else { continue };
        if let Some((name, _)) = rest.split_once(" ... ") {
            reported.insert(name.strip_suffix(" - should panic").unwrap_or(name));
        } else if let Some((name, _)) = rest.split_once(" has been running for over ") {
            slow.insert(name);
        }
    }
    let unreported = |n: &str| !reported.contains(n);
    // The last test known to have started: every test listed before it started too.
    let last = listed.iter().rposition(|n| reported.contains(n.as_str()) || slow.contains(n.as_str()));
    let started: Vec<String> = listed.iter().enumerate().filter(|(i, n)| unreported(n) && last.is_some_and(|l| *i <= l)).map(|(_, n)| n.clone()).collect();
    // Started ≤ reported + threads (each unreported started test held a thread).
    let reported_listed = listed.iter().filter(|n| !unreported(n)).count();
    let end = (reported_listed + threads).min(listed.len());
    let maybe = listed
        .get(last.map_or(0, |l| l + 1)..end)
        .unwrap_or_default()
        .iter()
        .filter(|n| unreported(n) && !started.contains(n))
        .take(threads.saturating_sub(started.len()))
        .cloned()
        .collect();
    StillRunning { started, maybe, all_reported: reported_listed == listed.len() }
}

/// `test -p <pkg> --profile gate <target> -- [--exact]` ([`crate::proc::PROFILE`]).
fn target_args(t: &Target) -> Vec<String> {
    let mut a = vec!["test".to_string(), "-p".to_string(), t.full.clone(), "--profile".to_string(), crate::proc::PROFILE.to_string()];
    match t.target.split_once(':') {
        Some(("test", n)) => a.extend(["--test".to_string(), n.to_string()]),
        Some(("bin", n)) => a.extend(["--bin".to_string(), n.to_string()]),
        _ if t.target == "doc" => a.push("--doc".to_string()),
        _ => a.push("--lib".to_string()),
    }
    a.push("--".to_string());
    if t.target != "doc" {
        a.push("--exact".to_string());
    }
    a
}

#[cfg(test)]
mod tests {
    use super::*;

    fn artifact(id: &str, kind: &str, name: &str, exe: &str, test: bool) -> String {
        serde_json::json!({
            "reason": "compiler-artifact", "package_id": id,
            "target": { "kind": [kind], "name": name },
            "profile": { "test": test }, "executable": exe
        })
        .to_string()
    }

    /// A captured-shape sample: a lib, an integration test, a binary and a doc test, one lib test
    /// failing, one integration test binary crashing.
    fn sample() -> Vec<String> {
        let mut l = vec![
            artifact(
                "path+file:///w/crates/render#effectcraft-render@0.7.0",
                "lib",
                "effectcraft_render",
                "C:\\w\\target\\release\\deps\\effectcraft_render-aa11.exe",
                true,
            ),
            artifact("path+file:///w/apps/effectcraft-cli#0.7.0", "test", "cli", "C:\\w\\target\\release\\deps\\cli-bb22.exe", true),
            artifact("path+file:///w/apps/effectcraft-cli#0.7.0", "bin", "effectcraft-cli", "C:\\w\\target\\release\\deps\\effectcraft_cli-cc33.exe", true),
            artifact("effectcraft-text 0.7.0 (path+file:///w/crates/text)", "test", "crash", "C:\\w\\target\\release\\deps\\crash-dd44.exe", true),
            // Build output for a non-test unit: no `executable`.
            r#"{"reason":"compiler-artifact","package_id":"x","target":{"kind":["lib"],"name":"x"},"profile":{"test":false},"executable":null}"#.to_string(),
        ];
        for s in [
            "     Running unittests src\\lib.rs (target\\release\\deps\\effectcraft_render-aa11.exe)",
            "",
            "running 3 tests",
            "test tests_auto::auto_backend_keeps_fast_accelerators ... FAILED",
            "test tests::fine ... ok",
            "test tests::other ... ok",
            "",
            "failures:",
            "",
            "---- tests_auto::auto_backend_keeps_fast_accelerators stdout ----",
            "thread 'x' panicked at crates\\render\\src\\x.rs:1:1:",
            "boom",
            "",
            "failures:",
            "    tests_auto::auto_backend_keeps_fast_accelerators",
            "",
            "test result: FAILED. 2 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out; finished in 1.00s",
            "",
            "error: test failed, to rerun pass `-p effectcraft-render --lib`",
            "     Running tests\\cli.rs (target\\release\\deps\\cli-bb22.exe)",
            "running 1 test",
            "test mcp_autosave_survives_kill_and_restart_without_touching_desktop_settings ... FAILED",
            "",
            "failures:",
            "    mcp_autosave_survives_kill_and_restart_without_touching_desktop_settings",
            "",
            "test result: FAILED. 0 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out; finished in 1.00s",
            "     Running unittests src\\main.rs (target\\release\\deps\\effectcraft_cli-cc33.exe)",
            "running 1 test",
            "test t ... ok",
            "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s",
            "     Running tests\\crash.rs (target\\release\\deps\\crash-dd44.exe)",
            "running 2 tests",
            "error: test failed, to rerun pass `-p effectcraft-text --test crash`",
            "Caused by:",
            "  process didn't exit successfully: `target\\release\\deps\\crash-dd44.exe` (exit code: 0xc0000005, STATUS_ACCESS_VIOLATION)",
            "   Doc-tests effectcraft_render",
            "running 1 test",
            "test src\\lib.rs - doc_one (line 12) ... FAILED",
            "test result: FAILED. 0 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.10s",
        ] {
            l.push(s.to_string());
        }
        l
    }

    fn id(p: &str, t: &str, n: &str) -> TestId {
        TestId { package: p.into(), target: t.into(), test: n.into() }
    }

    #[test]
    fn parses_lib_integration_bin_and_doc_headers() {
        let p = parse(&sample());
        let targets: Vec<String> = p.targets.iter().map(|t| format!("{}/{}", t.package, t.target)).collect();
        assert_eq!(targets, ["render/lib", "cli/test:cli", "cli/bin:effectcraft-cli", "text/test:crash", "render/doc"]);
        assert_eq!(p.targets[1].full, "effectcraft-cli", "the package id without a name falls back to the directory");
        assert_eq!(p.targets[3].full, "effectcraft-text", "the old package id format works too");
        assert!(p.build_errors.is_empty());
    }

    #[test]
    fn failures_come_from_test_lines_and_the_failures_list_once_each() {
        let p = parse(&sample());
        assert!(p.failed.contains(&id("render", "lib", "tests_auto::auto_backend_keeps_fast_accelerators")));
        assert!(p.failed.contains(&id("cli", "test:cli", "mcp_autosave_survives_kill_and_restart_without_touching_desktop_settings")));
        assert!(p.failed.contains(&id("render", "doc", "src\\lib.rs - doc_one (line 12)")));
        assert_eq!(p.failed.iter().filter(|f| f.package == "render" && f.target == "lib").count(), 1, "listed twice in the output, one failure");
        assert!(p.passed.contains(&id("render", "lib", "tests::fine")));
        assert!(p.passed.contains(&id("cli", "bin:effectcraft-cli", "t")));
    }

    #[test]
    fn a_target_without_a_result_line_is_an_aborted_failure() {
        let p = parse(&sample());
        assert_eq!(p.aborted.len(), 1);
        assert_eq!(p.aborted[0].package, "text");
        assert!(p.failed.contains(&id("text", "test:crash", ABORTED)));
    }

    #[test]
    fn headers_without_json_fall_back_to_the_executable_name() {
        let lines: Vec<String> = [
            "     Running unittests src\\lib.rs (target\\release\\deps\\effectcraft_ui_egui-aa.exe)",
            "test a::b ... FAILED",
            "test result: FAILED. 0 passed; 1 failed;",
            "     Running tests\\ui_gpu.rs (target\\release\\deps\\ui_gpu-bb.exe)",
            "test result: ok. 1 passed;",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let p = parse(&lines);
        assert!(p.failed.contains(&id("ui-egui", "lib", "a::b")));
        assert_eq!(p.targets[1].target, "test:ui_gpu");
    }

    #[test]
    fn compile_and_link_errors_are_collected() {
        let lines: Vec<String> = [
            r#"{"reason":"compiler-message","message":{"message":"unresolved import `x`","code":{"code":"E0432"},"level":"error","spans":[],"rendered":""}}"#,
            "error[E0432]: unresolved import `x`",
            "error: could not compile `effectcraft-gpu` (lib test) due to 1 previous error",
            "error: test failed, to rerun pass `-p a --lib`",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        assert_eq!(parse(&lines).build_errors.len(), 3);
    }

    #[test]
    fn package_ids_in_both_formats() {
        assert_eq!(package_name_from_id("path+file:///w/crates/render#effectcraft-render@0.7.0").as_deref(), Some("effectcraft-render"));
        assert_eq!(package_name_from_id("path+file:///w/apps/effectcraft-cli#0.7.0").as_deref(), Some("effectcraft-cli"));
        assert_eq!(package_name_from_id("effectcraft-text 0.7.0 (path+file:///w)").as_deref(), Some("effectcraft-text"));
        assert_eq!(short_package("effectcraft"), "effectcraft");
    }

    #[test]
    fn rerun_commands_select_one_test_alone() {
        let lib = Target { package: "render".into(), full: "effectcraft-render".into(), target: "lib".into() };
        assert_eq!(rerun_args(&lib, "a::b"), ["test", "-p", "effectcraft-render", "--profile", "gate", "--lib", "--", "--exact", "a::b"]);
        let it = Target { package: "cli".into(), full: "effectcraft-cli".into(), target: "test:cli".into() };
        assert_eq!(rerun_args(&it, "t"), ["test", "-p", "effectcraft-cli", "--profile", "gate", "--test", "cli", "--", "--exact", "t"]);
        let doc = Target { package: "render".into(), full: "effectcraft-render".into(), target: "doc".into() };
        assert_eq!(rerun_args(&doc, "src\\lib.rs - x (line 1)").iter().filter(|a| *a == "--doc").count(), 1);
    }

    #[test]
    fn a_binary_that_crashes_after_its_result_line_did_not_pass() {
        // A crash at exit (a GPU driver's teardown, say) comes after `test result: ok`; cargo
        // reports it and exits 101. Next to a known failure it would otherwise go unnoticed.
        let mut l = vec![
            artifact(
                "path+file:///w/crates/render#effectcraft-render@0.7.0",
                "lib",
                "effectcraft_render",
                r"C:\w x\target\release\deps\effectcraft_render-aa11.exe",
                true,
            ),
            artifact("path+file:///w/crates/aep#effectcraft-aep@0.7.0", "lib", "effectcraft_aep", r"C:\w x\target\release\deps\effectcraft_aep-ee55.exe", true),
            artifact("path+file:///w/crates/gpu#effectcraft-gpu@0.7.0", "lib", "effectcraft_gpu", r"C:\w x\target\release\deps\effectcraft_gpu-ff66.exe", true),
        ];
        for s in [
            r"     Running unittests src\lib.rs (target\release\deps\effectcraft_render-aa11.exe)",
            "test a ... ok",
            "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.10s",
            "error: test failed, to rerun pass `-p effectcraft-render --lib`",
            "Caused by:",
            r"  process didn't exit successfully: `C:\w x\target\release\deps\effectcraft_render-aa11.exe tests_x --nocapture` (exit code: 0xc0000005, STATUS_ACCESS_VIOLATION)",
            r"     Running unittests src\lib.rs (target\release\deps\effectcraft_aep-ee55.exe)",
            "test b ... FAILED",
            "test result: FAILED. 0 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.10s",
            r"  process didn't exit successfully: `C:\w x\target\release\deps\effectcraft_aep-ee55.exe` (exit code: 101)",
            r"     Running unittests src\lib.rs (target\release\deps\effectcraft_gpu-ff66.exe)",
            "test c ... ok",
            "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.10s",
            r"  process didn't exit successfully: `C:\w x\target\release\deps\effectcraft_gpu-ff66.exe` (exit code: 101)",
            r"  process didn't exit successfully: `C:\rust\bin\rustdoc.exe --edition=2024` (exit code: 101)",
        ] {
            l.push(s.to_string());
        }
        let p = parse(&l);
        assert!(p.failed.contains(&id("render", "lib", ABORTED)), "a crash after the result line");
        assert!(p.passed.contains(&id("render", "lib", "a")));
        assert!(!p.failed.contains(&id("aep", "lib", ABORTED)), "exit code 101 with a failing test is that test's failure");
        assert!(p.failed.contains(&id("aep", "lib", "b")));
        assert!(p.failed.contains(&id("gpu", "lib", ABORTED)), "101 with no failing test is unexplained");
        assert_eq!(p.aborted.len(), 2);
        assert_eq!(p.failed.len(), 3, "an unknown executable (rustdoc) adds nothing: {:?}", p.failed);
    }

    /// A binary the watchdog killed (3 tests listed, 1 `ok`, 1 ignored listed apart) gives
    /// its 2 silent tests as named failures plus the aborted target, and the gate fails for them.
    #[test]
    fn a_killed_binary_names_its_tests_without_a_result_as_failures() {
        let mut l = vec![
            serde_json::json!({
                "reason": "compiler-artifact", "package_id": "path+file:///w/crates/ui-egui#effectcraft-ui-egui@0.16.0",
                "manifest_path": r"C:\w\crates\ui-egui\Cargo.toml",
                "target": { "kind": ["test"], "name": "it" }, "profile": { "test": true },
                "executable": r"C:\w\target\gate\deps\it-0109.exe"
            })
            .to_string(),
        ];
        for s in [r"     Running tests\it\main.rs (C:\w\target\gate\deps\it-0109.exe)", "running 4 tests", "test ui_3d::fine ... ok"] {
            l.push(s.to_string());
        }
        let mut p = parse(&l);
        let it = target_of_exe(&p, "it-0109.exe").expect("the header's executable");
        assert_eq!((it.package.as_str(), it.target.as_str()), ("ui-egui", "test:it"));
        assert_eq!(p.exes[&it].1, r"C:\w\crates\ui-egui", "cargo runs the binary in its package directory");
        let listed = parse_list("ui_3d::fine: test\nui_gpu::viewer: test\nui_viewer::drag: test\nui_gpu::bench: test\nbench_x: bench\n");
        assert_eq!(listed.len(), 4);
        let added = record_kill(&mut p, &it, &listed, &["ui_gpu::bench".to_string()]);
        assert_eq!(added, [id("ui-egui", "test:it", "ui_gpu::viewer"), id("ui-egui", "test:it", "ui_viewer::drag")]);
        assert_eq!(p.no_result.len(), 2);
        assert!(p.failed.contains(&id("ui-egui", "test:it", ABORTED)), "the target aborted too");
        assert_eq!(p.failed.len(), 3);
        assert!(!p.failed.contains(&id("ui-egui", "test:it", "ui_3d::fine")), "the test that reported stays a pass");
        let v = crate::known::evaluate(&p, &[], &mut |_| panic!("no rerun without a row"));
        assert!(v.failed());
        assert_eq!(v.new_failures.len(), 3);
    }

    #[test]
    fn rerun_without_skips_exactly_the_named_tests() {
        let lib = Target { package: "aep".into(), full: "effectcraft-aep".into(), target: "lib".into() };
        assert_eq!(
            rerun_without_args(&lib, &["a::b".to_string()]),
            ["test", "-p", "effectcraft-aep", "--profile", "gate", "--lib", "--", "--exact", "--skip", "a::b"]
        );
    }

    #[test]
    fn an_error_printed_by_a_running_test_is_not_a_build_error() {
        // `posterize-bands` builds a crate for wasm32 inside its test and the inner cargo's
        // errors land in the output; the run itself is fine.
        let lines: Vec<String> = [
            r"     Running unittests src\lib.rs (target\release\deps\effectcraft_effects-aa.exe)",
            "running 1 test",
            "error[E0463]: can't find crate for `std`",
            "error: could not compile `posterize-bands` (lib) due to 1 previous error",
            "test posterize::tests::bands ... ok",
            "test result: ok. 1 passed; 0 failed;",
            "error: could not compile `effectcraft-gpu` (lib test) due to 1 previous error",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let p = parse(&lines);
        assert_eq!(p.build_errors, ["error: could not compile `effectcraft-gpu` (lib test) due to 1 previous error"], "only the one outside a test binary");
    }

    /// A run as the changed-mode gate makes it (cargo's runner is this exe), in the shape of
    /// integration 25's lost `ui_custom`: tests passing, then the allocation-failure line, cargo's
    /// trailer with the runner's command line, and the next binary's header.
    fn lost_binary(last_words: &[&str], status: &str) -> Vec<String> {
        let mut l = vec![
            artifact(
                "path+file:///w/crates/ui-egui#effectcraft-ui-egui@0.16.0",
                "test",
                "ui_custom",
                r"C:\w x\target\gate\deps\ui_custom-879adfbaf6b2be3c.exe",
                true,
            ),
            artifact(
                "path+file:///w/crates/vp9enc#effectcraft-vp9enc@0.16.0",
                "lib",
                "effectcraft_vp9enc",
                r"C:\w x\target\gate\deps\effectcraft_vp9enc-82.exe",
                true,
            ),
        ];
        for s in [
            r"     Running tests\ui_custom\main.rs (target\gate\deps\ui_custom-879adfbaf6b2be3c.exe)",
            "",
            "running 542 tests",
            "test react::react_multiply_and_replace_points_drag_without_drift ... ok",
            "test stale_memos::the_histogram_of_a_freed_frame_is_not_given_for_the_next_one ... ok",
            "test stand_ins::plain_playback has been running for over 60 seconds",
        ] {
            l.push(s.to_string());
        }
        l.extend(last_words.iter().map(|s| s.to_string()));
        for s in [
            "note: run with `RUST_BACKTRACE=1` environment variable to display a backtrace",
            "error: test failed, to rerun pass `-p effectcraft-ui-egui --test ui_custom`",
            "",
            "Caused by:",
        ] {
            l.push(s.to_string());
        }
        l.push(format!(
            r"  process didn't exit successfully: `C:\w x\target\gate\effectcraft-regress.exe __test-runner 'C:\w x\target\gate\deps\ui_custom-879adfbaf6b2be3c.exe'` (exit code: {status})"
        ));
        l.push("note: test exited abnormally; to see the full output pass --no-capture to the harness.".to_string());
        l.push(r"     Running unittests src\lib.rs (target\gate\deps\effectcraft_vp9enc-82.exe)".to_string());
        l.push("test result: ok. 3 passed; 0 failed;".to_string());
        l
    }

    fn ui_custom() -> Target {
        Target { package: "ui-egui".into(), full: "effectcraft-ui-egui".into(), target: "test:ui_custom".into() }
    }

    /// An out-of-memory abort (exit 0xc0000409) keeps its code and the allocation line, not
    /// libtest's `ok` lines or cargo's trailer, and names itself.
    #[test]
    fn an_allocation_failure_abort_keeps_its_code_and_last_words() {
        let p = parse(&lost_binary(&["memory allocation of 530841600 bytes failed"], "0xc0000409, STATUS_STACK_BUFFER_OVERRUN"));
        assert!(p.failed.contains(&id("ui-egui", "test:ui_custom", ABORTED)));
        assert_eq!(p.aborted, [ui_custom()], "the runner's own exe on the command line is not the target");
        let c = &p.causes[&ui_custom()];
        assert_eq!(c.status, "0xc0000409, STATUS_STACK_BUFFER_OVERRUN");
        assert_eq!(c.code().as_deref(), Some("0xc0000409"));
        assert_eq!(c.last_lines, ["memory allocation of 530841600 bytes failed"]);
        assert_eq!(c.name(), Some("abort: out of memory (an allocation failed)"));
        assert_eq!(c.describe(), "exit 0xc0000409 (abort: out of memory (an allocation failed)); last output: memory allocation of 530841600 bytes failed");
        assert!(
            !p.causes.contains_key(&Target { package: "vp9enc".into(), full: "effectcraft-vp9enc".into(), target: "lib".into() }),
            "the next binary passed"
        );
    }

    /// The same code without an allocation line is a panic while panicking (or a buffer
    /// overrun), a stack overflow and an access violation have their own names.
    #[test]
    fn the_common_exit_codes_have_plain_names() {
        let p = parse(&lost_binary(
            &["thread 'x' panicked at src/a.rs:1:1:", "thread panicked while processing panic. aborting."],
            "0xc0000409, STATUS_STACK_BUFFER_OVERRUN",
        ));
        let c = &p.causes[&ui_custom()];
        assert_eq!(c.name(), Some("abort: a panic while panicking, or a stack buffer overrun"));
        assert_eq!(c.last_lines.len(), 2);

        let p = parse(&lost_binary(&["thread 'main' has overflowed its stack", "fatal runtime error: stack overflow"], "0xc00000fd, STATUS_STACK_OVERFLOW"));
        let c = &p.causes[&ui_custom()];
        assert_eq!(c.name(), Some("stack overflow"));
        assert!(
            c.describe().starts_with("exit 0xc00000fd (stack overflow); last output: thread 'main' has overflowed its stack | fatal runtime error"),
            "{}",
            c.describe()
        );

        let p = parse(&lost_binary(&[], "0xc0000005, STATUS_ACCESS_VIOLATION"));
        let c = &p.causes[&ui_custom()];
        assert_eq!(c.name(), Some("access violation"));
        assert_eq!(c.describe(), "exit 0xc0000005 (access violation)", "no last words, none invented");

        let p = parse(&lost_binary(&[], "0xc0000142, STATUS_DLL_INIT_FAILED"));
        assert_eq!(p.causes[&ui_custom()].describe(), "exit 0xc0000142", "an unnamed code is still given");
    }

    /// Only the last three lines are kept, longest ones cut.
    #[test]
    fn the_last_words_are_the_last_three_lines_and_cut_short() {
        let long = "x".repeat(400);
        let p = parse(&lost_binary(&["one", "two", "three", &long], "0xc0000409"));
        let c = &p.causes[&ui_custom()];
        assert_eq!(c.last_lines.len(), 3);
        assert_eq!(c.last_lines[0], "two");
        assert!(c.describe().ends_with(&format!("two | three | {}", "x".repeat(160))), "{}", c.describe());
    }

    /// A clean exit 101 with a failing test is that test's failure: no cause is recorded.
    #[test]
    fn a_failing_test_with_exit_101_records_no_abort_cause() {
        let l = vec![
            artifact("path+file:///w/crates/aep#effectcraft-aep@0.7.0", "lib", "effectcraft_aep", r"C:\w x\target\release\deps\effectcraft_aep-ee55.exe", true),
            r"     Running unittests src\lib.rs (target\release\deps\effectcraft_aep-ee55.exe)".to_string(),
            "test b ... FAILED".to_string(),
            "some stray output".to_string(),
            "test result: FAILED. 0 passed; 1 failed;".to_string(),
            r"  process didn't exit successfully: `C:\w x\target\release\deps\effectcraft_aep-ee55.exe` (exit code: 101)".to_string(),
        ];
        let p = parse(&l);
        assert!(p.causes.is_empty() && p.aborted.is_empty(), "{:?}", p.causes);
        assert!(p.failed.contains(&id("aep", "lib", "b")));
    }

    /// A binary that went silent without cargo's trailer (a kill) is aborted with no status,
    /// its last words kept.
    #[test]
    fn a_binary_with_no_exit_line_is_aborted_with_no_status() {
        let l = vec![
            r"     Running unittests src\lib.rs (target\release\deps\effectcraft_aep-ee55.exe)".to_string(),
            "test a ... ok".to_string(),
            "fatal runtime error: something".to_string(),
        ];
        let p = parse(&l);
        let c = p.causes.values().next().expect("a cause");
        assert_eq!((c.status.as_str(), c.last_lines.as_slice()), ("", &["fatal runtime error: something".to_string()][..]));
        assert_eq!(c.describe(), "no exit status; last output: fatal runtime error: something");
    }

    /// upstream's `harness = false` helper-host check prints no `test result:`
    /// line: it passes when it exits cleanly and is aborted when cargo reports its exit status.
    #[test]
    fn a_binary_without_libtest_passes_unless_it_exits_with_an_error() {
        let run = |fail: bool| {
            let exe = r"C:\w\target\gate\deps\it-ab12.exe";
            let mut l = vec![
                artifact("effectcraft-helper-host 0.21.0 (path+file:///w/crates/helper-host)", "test", "it", exe, true),
                r"     Running tests\it\main.rs (target\gate\deps\it-ab12.exe)".to_string(),
                "ok   a hanging helper times out".to_string(),
            ];
            if fail {
                l.push("Caused by:".to_string());
                l.push(format!("  process didn't exit successfully: `{exe}` (exit code: 1)"));
            }
            l.push("   Doc-tests effectcraft_helper_host".to_string());
            l.push("test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s".to_string());
            parse(&l).aborted.iter().map(|t| t.package.clone()).collect::<Vec<_>>()
        };
        assert!(run(false).is_empty());
        assert_eq!(run(true), vec!["helper-host".to_string()]);
    }

    fn names(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    /// tooling (integration 65): a killed binary's tests that started (one listed after them
    /// reported, or libtest's 60 s notice) are named apart from the ones that may have started (the
    /// next in `--list` order, one per thread left); an earlier binary's lines don't count.
    #[test]
    fn a_killed_binary_names_the_tests_it_was_still_running() {
        let listed = names(&["a", "b", "c", "d", "e", "f", "g", "h"]);
        let lines = names(&[
            r"     Running unittests src\lib.rs (C:\w\deps\other-1.exe)",
            "test b ... ok",
            "test d ... ok",
            r"     Running unittests src\lib.rs (C:\w\deps\ui-0109.exe)",
            "running 8 tests",
            "test a ... ok",
            "test c ... ignored, a reason",
            "test d - should panic ... ok",
            "test f has been running for over 60 seconds",
        ]);
        let s = still_running(&lines, "ui-0109.exe", &listed, 4);
        assert_eq!(s.started, names(&["b", "e", "f"]), "libtest named f, so b and e (listed before it) started too");
        assert_eq!(s.maybe, names(&["g"]), "3 reported + 4 threads: up to g started");
        assert!(!s.all_reported);
        // One thread: the next test in order is the one that hangs.
        let s = still_running(&lines[3..6], "ui-0109.exe", &listed, 1);
        assert_eq!((s.started, s.maybe), (vec![], names(&["b"])));
        // Nothing reported yet: the first `threads` tests.
        let s = still_running(&lines[3..5], "ui-0109.exe", &listed, 2);
        assert_eq!((s.started, s.maybe), (vec![], names(&["a", "b"])));
        // Every test reported: a hang at exit.
        let done: Vec<String> = listed.iter().map(|n| format!("test {n} ... ok")).collect();
        assert!(still_running(&done, "ui-0109.exe", &listed, 4).all_reported);
    }
}

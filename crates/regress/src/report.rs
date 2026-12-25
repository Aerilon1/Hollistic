//! What a run prints: a header line, one row per workflow with
//! its worst check, also written to `out\<run-id>\summary.md`; the `cpu` subcommand; the timing
//! history of bin runs (`history.jsonl`; the "vs last 5" column is [`crate::timing`]).
//!
//! ```text
//! regress cpu  @ 5341dc5 (clean)  Intel64 Family 6 … / RTX 5060 Ti 581.xx  2026-10-14 15:02 UTC
//! workflow          tier result     worst check                                    time  vs last 5
//! sequence-edit     cpu  PASS       exact (all checkpoints bit-identical)         5.8 s  ok
//! animation-pipeline    cpu  FAIL       upscale f0037: PSNR 41.0 (>= 45) (reference…  9.1 s  ▲ upscale steady +38%
//! ```
//!
//! A failing frame leaves `fail-fNNNN.png` (reference | new | heat map, [`crate::triptych`]) in its
//! checkpoint's output folder.

use std::path::Path;
use std::process::{Command, ExitCode};

use serde_json::{Value, json};

use crate::proc;
use crate::refs::{self, Dirs, Store};
use crate::workflow::{self, Outcome, WorkflowResult};

/// Seconds since 1970 as (year, month, day, hour, minute, second), UTC.
pub fn civil(secs: u64) -> (i64, u32, u32, u32, u32, u32) {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    // Howard Hinnant's days-to-civil.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let y = yoe + era * 400 + i64::from(m <= 2);
    (y, m, d, (rem / 3600) as u32, (rem % 3600 / 60) as u32, (rem % 60) as u32)
}

fn now_secs() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

/// `2026-10-14 15:02 UTC`.
pub fn date_string() -> String {
    let (y, mo, d, h, mi, _) = civil(now_secs());
    format!("{y:04}-{mo:02}-{d:02} {h:02}:{mi:02} UTC")
}

/// A run id that sorts by time: `20261014-150203-<pid>`.
pub fn run_id() -> String {
    let (y, mo, d, h, mi, s) = civil(now_secs());
    format!("{y:04}{mo:02}{d:02}-{h:02}{mi:02}{s:02}-{}", std::process::id())
}

/// The effectcraft commit (short) and whether the tree has changes.
pub fn git_head() -> (String, bool) {
    let git = |args: &[&str]| {
        let mut c = Command::new("git");
        c.args(args).current_dir(proc::root());
        proc::capture(c)
    };
    let sha = git(&["rev-parse", "--short", "HEAD"]).map(|s| s.trim().to_string()).unwrap_or_else(|| "unknown".into());
    let dirty = git(&["status", "--porcelain"]).is_some_and(|s| !s.trim().is_empty());
    (sha, dirty)
}

/// This machine: CPU, cores and (when `nvidia-smi` answers) GPU and driver.
pub fn machine() -> Value {
    let var = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
    let mut c = Command::new("nvidia-smi");
    c.args(["--query-gpu=name,driver_version", "--format=csv,noheader"]);
    let gpu = proc::capture(c).and_then(|o| o.lines().next().map(str::to_string));
    let (name, driver) = match gpu.as_deref().and_then(|g| g.split_once(',')) {
        Some((n, d)) => (Some(n.trim().to_string()), Some(d.trim().to_string())),
        None => (None, None),
    };
    json!({"cpu": var("PROCESSOR_IDENTIFIER"), "cores": var("NUMBER_OF_PROCESSORS"), "gpu": name, "driver": driver})
}

/// `regress cpu  @ 5341dc5 (clean)  <machine>  <date>`.
pub fn header(tier: &str) -> String {
    let (sha, dirty) = git_head();
    let m = machine();
    let mut who = m["cpu"].as_str().unwrap_or("unknown CPU").to_string();
    if let (Some(g), Some(d)) = (m["gpu"].as_str(), m["driver"].as_str()) {
        who.push_str(&format!(" / {g} {d}"));
    }
    format!("regress {tier}  @ {sha} ({})  {who}  {}", if dirty { "dirty" } else { "clean" }, date_string())
}

fn clip(s: &str, n: usize) -> String {
    if s.chars().count() <= n { s.to_string() } else { format!("{}…", s.chars().take(n.saturating_sub(1)).collect::<String>()) }
}

/// The worst check of a run, in a few words.
pub fn worst_check(r: &WorkflowResult) -> String {
    if let Some(s) = &r.skipped {
        return s.clone();
    }
    match r.outcome() {
        Outcome::Pass => {
            let worst = r.checkpoints.iter().filter_map(|c| c.worst.clone()).min_by(|a, b| a.0.total_cmp(&b.0));
            let base = match worst {
                Some((_, w)) => w,
                None if r.checkpoints.iter().all(|c| c.exact) => "exact (all checkpoints bit-identical)".into(),
                None => "pass".into(),
            };
            // Known failures are named first, so a PASS with one isn't read as clean.
            let known = r.known_failures();
            if known.is_empty() {
                return base;
            }
            let names: Vec<&str> = known.iter().map(|k| k.split(':').next().unwrap_or(k)).collect();
            let base = if base.starts_with("exact") { "exact".to_string() } else { base };
            format!("known failure: {}; {base}", names.join(", "))
        }
        Outcome::Skip => {
            let missing: Vec<&str> = r.checkpoints.iter().filter(|c| c.outcome == Outcome::Unblessed).map(|c| c.name.as_str()).collect();
            format!("no reference for {} (bless it)", missing.join(", "))
        }
        Outcome::Unblessed => {
            let missing: Vec<&str> = r.checkpoints.iter().filter(|c| c.outcome == Outcome::Unblessed).map(|c| c.name.as_str()).collect();
            format!("unblessed: {} (bless it)", missing.join(", "))
        }
        Outcome::Stale => {
            let stale: Vec<&str> = r.checkpoints.iter().filter(|c| c.outcome == Outcome::Stale).map(|c| c.name.as_str()).collect();
            format!("STALE: {} (steps or media changed since the bless)", stale.join(", "))
        }
        // The machine changed since the bless; the first failing frame follows.
        Outcome::Drift => {
            let why = r.notices.iter().find(|n| n.starts_with("DRIFT")).cloned().unwrap_or_else(|| "DRIFT".into());
            match r.failures().into_iter().next() {
                Some(f) => format!("{why}: {f}"),
                None => why,
            }
        }
        Outcome::Fail => r.failures().into_iter().next().unwrap_or_else(|| "failed".into()),
    }
}

/// The summary table (one row per workflow).
pub fn table(rows: &[WorkflowResult]) -> String {
    table_with(rows, &[])
}

/// [`table`] with a "vs last 5" column: `vs[i]` is row `i`'s cell
/// ([`crate::timing::columns`]); no cells, no column.
pub fn table_with(rows: &[WorkflowResult], vs: &[String]) -> String {
    // The tier column fits its longest tier ("lowend": the row read "lowendFAIL").
    let w = rows.iter().map(|r| r.tier.chars().count() + 1).max().unwrap_or(0).max(5);
    let mut s = format!("{:<18}{:<w$}{:<11}{:<46}{:>8}", "workflow", "tier", "result", "worst check", "time");
    if !vs.is_empty() {
        s.push_str("  vs last 5");
    }
    s.push('\n');
    for (i, r) in rows.iter().enumerate() {
        s.push_str(&format!("{:<18}{:<w$}{:<11}{:<46}{:>6.1} s", clip(&r.name, 17), r.tier, r.outcome().label(), clip(&worst_check(r), 45), r.secs));
        if let Some(cell) = vs.get(i) {
            s.push_str(&format!("  {cell}"));
        }
        s.push('\n');
    }
    s
}

/// Write `text` to `<dir>\summary.md` (best effort: a report must not fail the run).
pub fn write_summary(dir: &Path, text: &str) {
    if std::fs::create_dir_all(dir).is_ok() {
        let _ = std::fs::write(dir.join("summary.md"), format!("```text\n{text}```\n"));
    }
}

/// How many runs `out\` keeps (was 10): enough for `diff` and a before / after;
/// references live in `refs\`, never in `out\`.
pub const KEEP_RUNS: usize = 3;

/// The file a run keeps locked in its folder for the life of its process
/// ([`claim_run`]), so no other process prunes the folder while the run still writes to it.
const RUN_LOCK: &str = "run.lock";

/// How long a folder without a [`RUN_LOCK`] counts as a run that hasn't created
/// its lock yet.
pub const YOUNG_RUN: std::time::Duration = std::time::Duration::from_secs(600);

/// The run locks this process holds (until it exits).
static CLAIMED: std::sync::Mutex<Vec<std::fs::File>> = std::sync::Mutex::new(Vec::new());

/// Mark `dir` (created if needed) as a run in progress: its `run.lock` stays
/// locked until this process exits, and [`prune`] leaves such a folder alone. Best effort: a run
/// whose lock can't be taken is still protected by [`YOUNG_RUN`] while it is new.
pub fn claim_run(dir: &Path) {
    if std::fs::create_dir_all(dir).is_err() {
        return;
    }
    let lock = std::fs::File::options().read(true).write(true).create(true).truncate(false).open(dir.join(RUN_LOCK));
    if let Ok(f) = lock
        && f.try_lock().is_ok()
    {
        CLAIMED.lock().unwrap_or_else(std::sync::PoisonError::into_inner).push(f);
    }
}

/// Whether `dir` is a run still in progress: its lock is held (by this process or
/// another), or it has no lock and is younger than `young` (a run that hasn't created its lock
/// yet, or one from before the locks).
pub fn run_in_use(dir: &Path, young: std::time::Duration) -> bool {
    match std::fs::File::options().read(true).write(true).open(dir.join(RUN_LOCK)) {
        Ok(f) => matches!(f.try_lock(), Err(std::fs::TryLockError::WouldBlock)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            dir.metadata().and_then(|m| m.modified()).ok().and_then(|t| t.elapsed().ok()).is_some_and(|age| age < young)
        }
        // Can't tell: leave it.
        Err(_) => true,
    }
}

/// Keep the newest `keep` run folders in `out` (run ids sort by time). a run in
/// progress ([`run_in_use`]) is never removed and counts as one of the kept runs.
pub fn prune(out: &Path, keep: usize) {
    prune_with(out, keep, YOUNG_RUN);
}

/// [`prune`] with the age under which a folder without a lock counts as in progress given.
pub fn prune_with(out: &Path, keep: usize, young: std::time::Duration) {
    let Ok(rd) = std::fs::read_dir(out) else { return };
    let mut runs: Vec<_> =
        rd.flatten().filter(|e| e.path().is_dir() && e.file_name().to_string_lossy().chars().take(8).all(|c| c.is_ascii_digit())).map(|e| e.path()).collect();
    runs.sort();
    let mut kept = 0;
    for run in runs.into_iter().rev() {
        if run_in_use(&run, young) || kept < keep {
            kept += 1;
        } else {
            let _ = std::fs::remove_dir_all(run);
        }
    }
}

/// Append one line per stage of each run to `history.jsonl` (bin runs only, never `cargo test`).
pub fn append_history(path: &Path, rows: &[WorkflowResult]) {
    append_history_on(path, rows, &machine());
}

/// [`append_history`] with the machine given (the GPU tier's [`crate::machine`]).
pub fn append_history_on(path: &Path, rows: &[WorkflowResult], m: &Value) {
    // One line per stage and kind (load / steady / step) with the run id, so the
    // next runs can compare with it ([`crate::timing`]).
    let (sha, dirty) = git_head();
    crate::timing::append(path, &crate::timing::lines(crate::timing::process_run(), rows, m, &sha, dirty, &date_string()));
}

/// A run's failed checks, known failures and rows to remove, one per line.
pub fn print_findings(r: &WorkflowResult) {
    for f in r.failures() {
        println!("  {f}");
    }
    for k in r.known_failures() {
        println!("  known failure (unchanged): {k}");
    }
    for k in r.now_passing() {
        println!("  remove from known-failures.json (now passing): regress workflow:{} {k}", r.name);
    }
    for n in &r.notices {
        println!("  {n}");
    }
}

/// `effectcraft-regress cpu [WORKFLOW…]`: run the CPU tier against the shared references, one
/// workflow at a time.
pub fn cpu_cmd(args: &[String]) -> ExitCode {
    if let Some(bad) = args.iter().find(|a| a.starts_with("--")) {
        eprintln!("unknown option {bad}\nusage: effectcraft-regress cpu [WORKFLOW…]");
        return ExitCode::from(2);
    }
    match cpu_run(args) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(e) => {
            eprintln!("cpu: {e}");
            ExitCode::FAILURE
        }
    }
}

/// The work of [`cpu_cmd`]: whether every chosen workflow passed. An error (a filter that matches
/// no workflow, say) is a failure too.
fn cpu_run(args: &[String]) -> Result<bool, String> {
    let all = workflow::load_dir(&workflow::workflows_dir())?;
    let chosen = refs::select(&all, args)?;
    let store = Store::locate()?;
    store.ensure()?;
    let id = run_id();
    let dirs = Dirs::bin(&store, "cpu", &id);
    let runner = crate::hooks::runner()?;
    let mut rows = vec![];
    for wf in chosen {
        println!("running {} …", wf.name);
        let r = runner.run(wf, &dirs);
        print_findings(&r);
        rows.push(r);
    }
    // Rows that matched nothing (workflows that weren't chosen say nothing).
    for n in runner.unused_rows(&all, &rows) {
        println!("{n}");
    }
    // Each stage against the median of the last five passing runs on this machine
    // (read before this run is appended); a doubled steady frame time twice in a row fails.
    let m = machine();
    let timings = crate::timing::judge(&crate::timing::load(&store.history()), &mut rows, &m);
    let mut text = format!("{}\n{}", header("cpu"), table_with(&rows, &crate::timing::columns(&rows, &timings)));
    if rows.is_empty() {
        text.push_str(&format!("(no workflows in {})\n", workflow::workflows_dir().display()));
    }
    text.push_str(&crate::timing::details(&timings));
    println!("\n{text}");
    write_summary(&dirs.out, &text);
    println!("outputs: {}", dirs.out.display());
    append_history_on(&store.history(), &rows, &m);
    prune(&store.out(), KEEP_RUNS);
    Ok(rows.iter().all(|r| matches!(r.outcome(), Outcome::Pass | Outcome::Skip)))
}

/// The gate's `cpu` step: every CPU-tier workflow, in this process, against the
/// shared references; a missing reference fails ("unblessed") as in `cpu`. Returns whether every
/// workflow passed, and the step's note.
pub fn gate_cpu() -> Result<(bool, String), String> {
    let all = workflow::load_dir(&workflow::workflows_dir())?;
    let chosen = refs::bless_selection(&all, &[], "cpu")?;
    if chosen.is_empty() {
        return Ok((false, format!("no cpu workflows in {}", workflow::workflows_dir().display())));
    }
    let store = Store::locate()?;
    store.ensure()?;
    let dirs = Dirs::bin(&store, "cpu", &format!("{}-gate-cpu", run_id()));
    let runner = crate::hooks::runner()?;
    let mut rows = vec![];
    for wf in chosen {
        println!("running {} …", wf.name);
        let r = runner.run(wf, &dirs);
        print_findings(&r);
        rows.push(r);
    }
    // Rows that matched nothing: a notice, not a failure.
    let unused = runner.unused_rows(&all, &rows);
    for n in &unused {
        println!("{n}");
    }
    let text = format!("{}\n{}", header("cpu"), table(&rows));
    println!("{text}");
    write_summary(&dirs.out, &text);
    prune(&store.out(), KEEP_RUNS);
    let passed = rows.iter().filter(|r| r.outcome() == Outcome::Pass).count();
    let bad: Vec<String> = rows.iter().filter(|r| r.outcome() != Outcome::Pass).map(|r| format!("{} {}", r.name, r.outcome().label())).collect();
    let known: usize = rows.iter().map(|r| r.known_failures().len()).sum();
    let now: usize = rows.iter().map(|r| r.now_passing().len()).sum();
    let mut note = format!("{passed} of {} workflows PASS; {known} known failures unchanged, {now} now passing", rows.len());
    let changed: usize = rows.iter().map(|r| r.notices.len()).sum();
    if changed + unused.len() > 0 {
        note.push_str(&format!("; {changed} changed, {} unused rows (notices)", unused.len()));
    }
    if !bad.is_empty() {
        note.push_str(&format!("; {}", bad.join(", ")));
    }
    Ok((bad.is_empty(), note))
}

/// The gate's summary, copied to `regression\out\<run-id>-gate\summary.md` (best effort).
pub fn save_gate_summary(table: &str) -> Option<std::path::PathBuf> {
    let store = Store::locate().ok()?;
    store.ensure().ok()?;
    let dir = store.out().join(format!("{}-gate", run_id()));
    write_summary(&dir, &format!("{}\n{table}", header("gate")));
    prune(&store.out(), KEEP_RUNS);
    Some(dir.join("summary.md"))
}

/// Copy the gate's step logs written since `since` (`tests.log`, `clippy.log`,
/// `dx12.log` of `from`, the shared target's `regress-gate\`) into the run folder `to` next to
/// its `summary.md`. The next gate overwrites them, and a lost binary's cause lines are only
/// there. Best effort, like the summary; returns the names copied.
pub fn save_gate_logs(to: &Path, from: &Path, since: std::time::SystemTime) -> Vec<String> {
    let mut kept = Vec::new();
    for name in GATE_LOGS {
        let src = from.join(name);
        let fresh = std::fs::metadata(&src).and_then(|m| m.modified()).is_ok_and(|t| t >= since);
        if fresh && std::fs::copy(&src, to.join(name)).is_ok() {
            kept.push((*name).to_string());
        }
    }
    kept
}

/// The logs a gate keeps per run.
const GATE_LOGS: &[&str] = &["tests.log", "clippy.log", "dx12.log"];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::workflow::Runner;

    #[test]
    fn a_filter_that_matches_no_workflow_is_an_error_not_a_pass() {
        // Fails before the store is touched, so it needs no references.
        let e = cpu_run(&["no-such-workflow".to_string()]).unwrap_err();
        assert!(e.contains("no workflow matches `no-such-workflow`"), "{e}");
        assert!(e.contains("have:"), "{e}");
        // No workflows at all is an error as well.
        assert!(refs::select(&[], &[]).unwrap_err().contains("no workflow matches"));
    }

    /// The "vs last 5" column appears only when cells are given, one per row.
    #[test]
    fn the_table_gets_a_vs_last_5_column_when_cells_are_given() {
        let r = crate::gpu::empty_result("tiny", "cpu", std::path::PathBuf::new());
        let plain = table(std::slice::from_ref(&r));
        assert!(!plain.contains("vs last 5"), "{plain}");
        let with = table_with(std::slice::from_ref(&r), &["▲ up steady +38%".to_string()]);
        let mut lines = with.lines();
        assert!(lines.next().is_some_and(|h| h.ends_with("time  vs last 5")), "{with}");
        assert!(lines.next().is_some_and(|row| row.ends_with("  ▲ up steady +38%")), "{with}");
    }

    /// A `lowend` row keeps a space between its tier and its result; the
    /// cpu / gpu table is as before.
    #[test]
    fn the_tier_column_fits_the_lowend_tier() {
        let cpu = crate::gpu::empty_result("tiny", "cpu", std::path::PathBuf::new());
        let low = crate::gpu::empty_result("tiny", "lowend", std::path::PathBuf::new());
        let plain = table(std::slice::from_ref(&cpu));
        assert!(plain.starts_with("workflow          tier result"), "{plain}");
        assert!(plain.lines().nth(1).is_some_and(|l| l.starts_with("tiny              cpu  ")), "{plain}");
        let t = table(&[cpu, low]);
        let rows: Vec<&str> = t.lines().collect();
        assert!(rows[0].starts_with("workflow          tier   result"), "{t}");
        assert!(rows[2].starts_with("tiny              lowend "), "{t}");
        let at = |l: &str| l.find(|c: char| c.is_ascii_uppercase()).unwrap_or(0);
        assert_eq!(
            at(rows[1]),
            at(rows[2]),
            "the results line up:
{t}"
        );
    }

    #[test]
    fn civil_dates() {
        assert_eq!(civil(0), (1970, 1, 1, 0, 0, 0));
        // 2026-10-14 15:02:03 UTC.
        assert_eq!(civil(1_791_990_123), (2026, 10, 14, 15, 2, 3));
        assert_eq!(civil(951_782_400), (2000, 2, 29, 0, 0, 0));
    }

    #[test]
    fn prune_keeps_the_newest_runs() {
        let d = refs::test_root().join(format!("prune-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        for i in 0..5 {
            std::fs::create_dir_all(d.join(format!("2026101{i}-000000-1"))).unwrap();
        }
        std::fs::create_dir_all(d.join("keep-me")).unwrap();
        // At the keep count every caller uses.
        assert_eq!(KEEP_RUNS, 3);
        // 3090: these folders are new and have no lock, which would count as runs in progress.
        prune_with(&d, KEEP_RUNS, std::time::Duration::ZERO);
        let mut left: Vec<String> = std::fs::read_dir(&d).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
        left.sort();
        assert_eq!(left, ["20261012-000000-1", "20261013-000000-1", "20261014-000000-1", "keep-me"]);
        let _ = std::fs::remove_dir_all(&d);
    }

    /// 3090: a run that holds its lock survives a prune that would remove it; a folder whose lock
    /// nobody holds, and one without a lock but old, go; one without a lock and new stays.
    #[test]
    fn prune_leaves_a_run_in_progress_alone() {
        let d = refs::test_root().join(format!("prune-live-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        let run = |i: u32| d.join(format!("2026101{i}-000000-1"));
        for i in 0..5 {
            std::fs::create_dir_all(run(i)).unwrap();
        }
        // The oldest is still running: this process holds its lock. The next oldest has a lock
        // file nobody holds (a finished run).
        claim_run(&run(0));
        std::fs::write(run(1).join("run.lock"), "").unwrap();
        assert!(run_in_use(&run(0), std::time::Duration::ZERO));
        assert!(!run_in_use(&run(1), YOUNG_RUN), "a lock nobody holds");
        prune_with(&d, 3, std::time::Duration::ZERO);
        let left = |d: &Path| {
            let mut v: Vec<String> = std::fs::read_dir(d).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
            v.sort();
            v
        };
        assert_eq!(left(&d), ["20261010-000000-1", "20261012-000000-1", "20261013-000000-1", "20261014-000000-1"]);
        // Folders younger than the grace period, without a lock, are not pruned at all.
        let _ = std::fs::remove_file(run(2).join("run.lock"));
        prune(&d, 1);
        assert_eq!(left(&d).len(), 4, "new folders without a lock count as in progress");
        let _ = std::fs::remove_dir_all(&d);
    }

    /// The gate's step logs of this run are copied next to the summary; a log an earlier
    /// run left (older than the start) and a missing one are not.
    #[test]
    fn the_gate_copies_this_runs_logs_next_to_its_summary() {
        let d = refs::test_root().join(format!("gate-logs-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        let (from, to) = (d.join("regress-gate"), d.join("out").join("run-gate"));
        std::fs::create_dir_all(&from).unwrap();
        std::fs::create_dir_all(&to).unwrap();
        std::fs::write(from.join("dx12.log"), "an earlier gate's").unwrap();
        std::thread::sleep(std::time::Duration::from_millis(50));
        let start = std::time::SystemTime::now();
        std::thread::sleep(std::time::Duration::from_millis(50));
        std::fs::write(from.join("tests.log"), "memory allocation of 530841600 bytes failed\n").unwrap();
        std::fs::write(from.join("clippy.log"), "clippy").unwrap();
        write_summary(&to, "table");
        let kept = save_gate_logs(&to, &from, start);
        assert_eq!(kept, ["tests.log", "clippy.log"]);
        assert_eq!(std::fs::read_to_string(to.join("tests.log")).unwrap(), "memory allocation of 530841600 bytes failed\n");
        assert!(to.join("summary.md").is_file() && !to.join("dx12.log").exists(), "the stale log is not copied as this run's");
        // No logs at all (a gate of steps that write none, an unreadable folder): nothing, no panic.
        assert!(save_gate_logs(&to, &d.join("nowhere"), start).is_empty());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn table_rows_name_the_worst_check() {
        let wf = workflow::Workflow::parse(
            "tiny",
            r##"{"steps": [{"cmd": "comp.new", "params": {"width": 16, "height": 16, "duration": 0.1}}, {"checkpoint": "a", "checks": [{"size": [8, 8]}]}]}"##,
        )
        .unwrap();
        let r = Runner::new().run(&wf, &Dirs::scratch("table"));
        let t = table(std::slice::from_ref(&r));
        assert!(t.contains("tiny") && t.contains("FAIL") && t.contains("a size: 16×16"), "{t}");
    }
}

//! `effectcraft-regress perf --ab OLD.exe NEW.exe [--pairs N]`: a perf package's
//! before / after numbers from one command.
//!
//! The two regress builds run alternately, one `perf --runs 1 --no-history` each per pair, the
//! order flipped every pair (old→new for odd pairs, new→old for even ones) so a drift in the
//! machine's load hits both sides alike. Before each pair the machine's state is read
//! ([`machine_state`]): while it is busy the driver waits (at most `--wait-idle` minutes in all).
//! A pair is **busy** when the reading before it, the reading after it or either child's own
//! "machine before" says so; busy pairs are left out of the verdict and, while the wait budget
//! lasts, replaced (at most `2 × --pairs` pairs in all). With fewer than [`MIN_IDLE_PAIRS`] idle
//! pairs the summary shows every pair and gives no verdict.
//!
//! The children's results come from `--json-out` when the child's `perf --help` lists it, else from
//! its stdout tables. No pass / fail on numbers: the exit code says
//! only whether every child ran.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Duration;

use serde_json::{Value, json};

use super::metrics::{METRICS, Stat, delta};
use super::{Args, app_running, fmt, machine_state, state_line};

pub const DEFAULT_PAIRS: usize = 5;
pub const DEFAULT_WAIT_IDLE_MIN: u32 = 30;
/// A verdict needs at least this many idle pairs.
pub const MIN_IDLE_PAIRS: usize = 3;
/// Below this many idle pairs no difference can pass [`ALPHA`] (at least 5 pairs):
/// with 5 and 5 runs the smallest two-sided p is 2 / C(10, 5) = 0.008, with 4 and 4 it is 0.029.
const FEW_PAIRS: usize = 5;
/// A delta is beyond the noise when the rank test's two-sided p is at most
/// this: about 1 metric in 100 of a build against itself (a run has ~33), whatever the pairs.
pub const ALPHA: f64 = 0.01;
/// How often a busy machine is looked at again.
const POLL: Duration = Duration::from_secs(30);

pub const HELP: &str = "\nA/B (two builds of effectcraft-regress, alternately; the order flips every pair):\n\
         --ab OLD.exe NEW.exe  run OLD and NEW once per pair (with --runs 1 and the options above)\n\
         --pairs N           pairs, default 5 (2 to 20); busy pairs are replaced while --wait-idle lasts\n\
         --wait-idle MIN     wait at most MIN minutes in all for an idle machine, default 30\n\
         A pair taken while the machine was busy is left out; fewer than 3 idle pairs: no verdict.\n\
         A delta is beyond the noise at a rank-test p of 0.01 or less, which needs 5 idle pairs or more.\n\
         Perf packages: copy target\\gate\\effectcraft-regress.exe to <lane target>\\ab\\old.exe before the\n\
         first commit and the new build to new.exe, then `perf --ab ...\\old.exe ...\\new.exe --pairs 5\n\
         --only <workloads>` (add --gpu with Hollistic closed); paste the verdict lines into Written.\n";

/// One build's results of one run: workload → metric → value (`None`: it never happened).
pub type Results = BTreeMap<String, BTreeMap<String, Option<f64>>>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    Old,
    New,
}

impl Side {
    pub fn name(self) -> &'static str {
        match self {
            Side::Old => "old",
            Side::New => "new",
        }
    }
}

/// The order of pair `i` (from 1): old first for odd pairs, new first for even ones.
pub fn order(i: usize) -> [Side; 2] {
    if i % 2 == 1 { [Side::Old, Side::New] } else { [Side::New, Side::Old] }
}

/// A [`machine_state`] reading that counts as busy: its own `busy` flag, or cargo running (a test
/// run's binaries have names the state doesn't watch, and their CPU load comes and goes).
pub fn state_busy(v: &Value) -> bool {
    let cargo = v.get("processes").and_then(|p| p.get("cargo.exe")).and_then(Value::as_u64).unwrap_or(0);
    v.get("busy").and_then(Value::as_bool).unwrap_or(true) || cargo > 0
}

/// [`state_line`], saying BUSY when only the cargo rule of [`state_busy`] makes it busy.
pub fn label(v: &Value) -> String {
    let line = state_line(v);
    match line.strip_prefix("idle") {
        Some(rest) if state_busy(v) => format!("BUSY (cargo){rest}"),
        _ => line,
    }
}

/// How many processes called `name` are among `pid`'s ancestors in `rows` (pid, parent pid,
/// name): the driver's own `cargo run` (and rustup's cargo proxy above it) isn't a load.
pub fn ancestors_named(rows: &[(u32, u32, String)], pid: u32, name: &str) -> u64 {
    let mut n = 0;
    let mut cur = pid;
    for _ in 0..64 {
        let Some((_, parent, _)) = rows.iter().find(|(p, _, _)| *p == cur) else { break };
        if *parent == cur || *parent == 0 {
            break;
        }
        let Some((_, _, pname)) = rows.iter().find(|(p, _, _)| p == parent) else { break };
        if pname.eq_ignore_ascii_case(name) {
            n += 1;
        }
        cur = *parent;
    }
    n
}

/// `pid, parent pid, name` rows (one per line) of the CIM process list.
pub fn parse_process_rows(text: &str) -> Vec<(u32, u32, String)> {
    text.lines()
        .filter_map(|l| {
            let mut f = l.trim().splitn(3, ',');
            Some((f.next()?.trim().parse().ok()?, f.next()?.trim().parse().ok()?, f.next()?.trim().to_string()))
        })
        .collect()
}

/// The cargo processes this driver runs under (`cargo run -p effectcraft-regress -- perf --ab`).
fn own_cargo() -> u64 {
    let mut c = Command::new("powershell.exe");
    c.args(["-NoProfile", "-Command", "Get-CimInstance Win32_Process | ForEach-Object { \"$($_.ProcessId),$($_.ParentProcessId),$($_.Name)\" }"]);
    crate::proc::capture(c).map_or(0, |t| ancestors_named(&parse_process_rows(&t), std::process::id(), "cargo.exe"))
}

/// `state` with the driver's own cargo processes taken off its `cargo.exe` count.
pub fn without_own_cargo(mut state: Value, own: u64) -> Value {
    if let Some(n) = state.get_mut("processes").and_then(|p| p.get_mut("cargo.exe")) {
        let left = n.as_u64().unwrap_or(0).saturating_sub(own);
        *n = json!(left);
    }
    state
}

/// The children's log folders (`out\perf-ab-<run id>`) older than the newest `keep` (as
/// [`crate::report::prune`] keeps the other runs).
pub fn prune_ab_runs(out: &Path, keep: usize) {
    prune_ab_runs_with(out, keep, crate::report::YOUNG_RUN);
}

/// [`prune_ab_runs`] with the age under which a folder without a run lock counts as in progress
/// given (a run in progress is kept, as [`crate::report::prune`] does).
pub fn prune_ab_runs_with(out: &Path, keep: usize, young: Duration) {
    let Ok(rd) = std::fs::read_dir(out) else { return };
    let mut runs: Vec<PathBuf> =
        rd.flatten().filter(|e| e.path().is_dir() && e.file_name().to_string_lossy().starts_with("perf-ab-")).map(|e| e.path()).collect();
    runs.sort();
    let mut kept = 0;
    for run in runs.into_iter().rev() {
        if crate::report::run_in_use(&run, young) || kept < keep {
            kept += 1;
        } else {
            let _ = std::fs::remove_dir_all(run);
        }
    }
}

/// One child's run.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ChildRun {
    pub results: Results,
    /// Its own "machine before" line said BUSY.
    pub busy: bool,
    /// The commit its header names.
    pub commit: String,
    pub error: Option<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Pair {
    pub index: usize,
    pub order: [Side; 2],
    pub old: ChildRun,
    pub new: ChildRun,
    pub before: Value,
    pub after: Value,
    pub waited: Duration,
}

impl Pair {
    pub fn busy(&self) -> bool {
        state_busy(&self.before) || state_busy(&self.after) || self.old.busy || self.new.busy
    }

    pub fn failed(&self) -> bool {
        self.old.error.is_some() || self.new.error.is_some()
    }

    fn side(&self, s: Side) -> &ChildRun {
        match s {
            Side::Old => &self.old,
            Side::New => &self.new,
        }
    }
}

/// What the driver needs from the machine (a fake one in the tests).
pub trait Machine {
    fn state(&mut self) -> Value;
    fn sleep(&mut self, d: Duration);
    fn run(&mut self, side: Side, pair: usize) -> ChildRun;
}

/// Reads the state until it is idle or `budget` is used up (each wait takes it down); returns the
/// last reading and the time waited.
pub fn wait_for_idle(m: &mut impl Machine, budget: &mut Duration) -> (Value, Duration) {
    let mut waited = Duration::ZERO;
    loop {
        let s = m.state();
        if !state_busy(&s) || budget.is_zero() {
            return (s, waited);
        }
        let step = POLL.min(*budget);
        eprintln!("perf --ab: {}; waiting ({} s of waiting left)", label(&s), budget.as_secs());
        m.sleep(step);
        *budget = budget.saturating_sub(step);
        waited += step;
    }
}

/// Runs the pairs: `pairs` of them, plus a replacement for each busy one while the wait budget
/// lasts (at most `2 × pairs` in all). Stops at the first pair whose child failed.
pub fn drive(m: &mut impl Machine, pairs: usize, wait: Duration) -> Vec<Pair> {
    let mut out: Vec<Pair> = vec![];
    let mut budget = wait;
    loop {
        let idle = out.iter().filter(|p| !p.busy() && !p.failed()).count();
        let more = out.len() < pairs || (idle < pairs && out.len() < 2 * pairs && !budget.is_zero());
        if !more || out.last().is_some_and(Pair::failed) {
            return out;
        }
        let index = out.len() + 1;
        let (before, waited) = wait_for_idle(m, &mut budget);
        let ord = order(index);
        let (mut old, mut new) = (ChildRun::default(), ChildRun::default());
        for s in ord {
            eprintln!("perf --ab: pair {index}: {} …", s.name());
            let r = m.run(s, index);
            let failed = r.error.is_some();
            match s {
                Side::Old => old = r,
                Side::New => new = r,
            }
            // The run stops at the first failed child: its partner isn't run either.
            if failed {
                break;
            }
        }
        let after = m.state();
        let p = Pair { index, order: ord, old, new, before, after, waited };
        eprintln!(
            "perf --ab: pair {index} ({}→{}): {}",
            ord[0].name(),
            ord[1].name(),
            if p.failed() {
                "a child failed"
            } else if p.busy() {
                "BUSY (left out)"
            } else {
                "idle"
            }
        );
        out.push(p);
    }
}

// ---------------------------------------------------------------- reading the children

/// The results in a child's stdout tables (`perf::table`: a `<workload> (perf-…` header, then
/// `  <metric> <median> …` rows; `-` is a metric that never happened).
pub fn parse_table(text: &str) -> Results {
    let mut out = Results::new();
    let mut cur: Option<String> = None;
    for line in text.lines() {
        if !line.starts_with(' ') {
            cur = line.split_once(" (perf-").map(|(w, _)| w.trim()).filter(|w| !w.is_empty() && !w.contains(' ')).map(str::to_string);
            continue;
        }
        let Some(w) = &cur else { continue };
        let mut parts = line.split_whitespace();
        let (Some(name), Some(v)) = (parts.next(), parts.next()) else { continue };
        if !name.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_') {
            continue;
        }
        let value = if v == "-" {
            None
        } else {
            match v.parse::<f64>() {
                Ok(x) => Some(x),
                Err(_) => continue,
            }
        };
        out.entry(w.clone()).or_default().insert(name.to_string(), value);
    }
    out
}

/// The results in a child's `--json-out` file (one `perf::history_line` per workload).
pub fn parse_json(text: &str) -> Results {
    let mut out = Results::new();
    for v in text.lines().filter_map(|l| serde_json::from_str::<Value>(l).ok()) {
        let Some(w) = v.get("workflow").and_then(Value::as_str) else { continue };
        let Some(metrics) = v.get("metrics").and_then(Value::as_object) else { continue };
        let row = out.entry(w.to_string()).or_default();
        for (k, m) in metrics {
            let values = m.get("values").and_then(Value::as_array).map(|a| a.iter().map(Value::as_f64).collect()).unwrap_or_default();
            row.insert(k.clone(), Stat { values }.median());
        }
    }
    out
}

/// The child's own "machine before" line said BUSY.
pub fn child_busy(stdout: &str) -> bool {
    stdout.lines().any(|l| l.trim_start().strip_prefix("machine before:").is_some_and(|r| r.trim_start().starts_with("BUSY")))
}

/// The commit in the child's header (`regress perf (perf-cpu)  @ d8b37ca9 (clean) …`).
pub fn child_commit(stdout: &str) -> String {
    stdout
        .lines()
        .find(|l| l.starts_with("regress perf"))
        .and_then(|l| l.split_once(" @ "))
        .and_then(|(_, r)| r.split_whitespace().next())
        .unwrap_or("")
        .to_string()
}

/// The options both children get (every one of `a` except the A/B ones, plus `--runs 1
/// --no-history`).
pub fn child_args(a: &Args) -> Vec<String> {
    let mut v: Vec<String> = vec!["--runs".into(), "1".into(), "--no-history".into(), "--seconds".into(), a.seconds.to_string()];
    if !a.only.is_empty() {
        v.push("--only".into());
        v.push(a.only.join(","));
    }
    if a.export {
        v.push("--export-seconds".into());
        v.push(a.export_seconds.to_string());
    } else {
        v.push("--no-export".into());
    }
    if !a.prefill {
        v.push("--no-prefill".into());
    }
    if a.gpu {
        v.push("--gpu".into());
    }
    // Only when set (an earlier build refuses them).
    if !a.submit {
        v.push("--no-submit".into());
    }
    if !a.warm {
        v.push("--no-warm".into());
    }
    if (a.display_hz - 1.0 / super::sim::VSYNC).abs() > 1e-9 {
        v.push("--display-hz".into());
        v.push(a.display_hz.to_string());
    }
    // Only when set (an earlier build refuses it).
    if a.default_limits {
        v.push("--default-limits".into());
    }
    // Only when set (an earlier build refuses it).
    if a.export_nvenc {
        v.push("--export-nvenc".into());
    }
    v
}

// ---------------------------------------------------------------- the summary

pub struct Summary {
    pub text: String,
    /// Enough idle pairs for a verdict.
    pub verdict: bool,
    pub busy: usize,
    pub failed: usize,
}

fn unit(metric: &str) -> &'static str {
    METRICS.iter().find(|(n, _, _)| *n == metric).map_or("", |(_, u, _)| *u)
}

fn range(s: &Stat, u: &str) -> String {
    match (s.min(), s.max()) {
        (Some(lo), Some(hi)) => format!("({}..{})", fmt(Some(lo), u), fmt(Some(hi), u)),
        _ => String::new(),
    }
}

/// The two-sided p of the Mann-Whitney rank test of `a` against `b` (the
/// runs' order doesn't matter, an outlier counts as one rank, ties count half). The null
/// distribution is the exact one without ties (the count of every split's `U`, at most 40 values
/// a side); `None` when either side is empty or larger.
pub fn rank_p(a: &[f64], b: &[f64]) -> Option<f64> {
    let (n, m) = (a.len(), b.len());
    if n == 0 || m == 0 || n > 40 || m > 40 {
        return None;
    }
    // U: the (a, b) pairs where a's value is below b's, a tie counting half.
    let below = |x: f64, y: f64| match x.partial_cmp(&y) {
        Some(std::cmp::Ordering::Less) => 1.0,
        Some(std::cmp::Ordering::Equal) => 0.5,
        _ => 0.0,
    };
    let u: f64 = a.iter().flat_map(|x| b.iter().map(move |y| below(*x, *y))).sum();
    // counts[i][j][k]: the orderings of i a-values and j b-values with U = k. The largest value
    // is either an a (above every b: U unchanged) or a b (above all i a's: U + i).
    let mut counts: Vec<Vec<Vec<f64>>> = vec![vec![vec![]; m + 1]; n + 1];
    for i in 0..=n {
        for j in 0..=m {
            let c = if i == 0 || j == 0 {
                vec![1.0]
            } else {
                let mut c = vec![0.0; i * j + 1];
                let from_a = counts.get(i - 1).and_then(|r| r.get(j)).cloned().unwrap_or_default();
                let from_b = counts.get(i).and_then(|r| r.get(j - 1)).cloned().unwrap_or_default();
                for (k, v) in from_a.iter().enumerate() {
                    if let Some(x) = c.get_mut(k) {
                        *x += v;
                    }
                }
                for (k, v) in from_b.iter().enumerate() {
                    if let Some(x) = c.get_mut(k + i) {
                        *x += v;
                    }
                }
                c
            };
            if let Some(slot) = counts.get_mut(i).and_then(|r| r.get_mut(j)) {
                *slot = c;
            }
        }
    }
    let dist = counts.get(n).and_then(|r| r.get(m))?;
    let total: f64 = dist.iter().sum();
    let tail = u.min((n * m) as f64 - u).floor().max(0.0) as usize;
    let p = dist.iter().take(tail + 1).sum::<f64>() * 2.0 / total;
    Some(p.min(1.0))
}

/// Per workload and metric: old and new median (min..max) and the delta, over the idle pairs
/// (every pair that ran when fewer than [`MIN_IDLE_PAIRS`] are idle), then the verdict lines. A
/// delta is `~noise` unless the rank test ([`rank_p`]) puts it at p ≤ [`ALPHA`]. (
/// review — the first rule, min..max ranges apart and the delta beyond the larger spread, lost
/// power as pairs were added: the ranges widen with every run.)
pub fn summarize(pairs: &[Pair]) -> Summary {
    let ran: Vec<&Pair> = pairs.iter().filter(|p| !p.failed()).collect();
    let failed = pairs.len() - ran.len();
    let idle: Vec<&Pair> = ran.iter().copied().filter(|p| !p.busy()).collect();
    let busy = ran.len() - idle.len();
    let verdict = idle.len() >= MIN_IDLE_PAIRS;
    let used = if verdict { idle } else { ran };
    let mut text =
        if verdict { format!("pairs: {}, busy: {busy} (excluded)", pairs.len()) } else { format!("pairs: {}, busy: {busy} (all pairs shown)", pairs.len()) };
    if failed > 0 {
        text.push_str(&format!(", failed: {failed} (excluded)"));
    }
    text.push('\n');
    // Workloads and metrics in either build (the table's metric order, then any others).
    let mut workloads: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for p in &used {
        for r in [&p.old.results, &p.new.results] {
            for (w, m) in r {
                let names = workloads.entry(w.as_str()).or_default();
                for k in m.keys() {
                    if !names.contains(&k.as_str()) {
                        names.push(k.as_str());
                    }
                }
            }
        }
    }
    let mut moved = vec![];
    for (w, mut names) in workloads {
        names.sort_by_key(|n| (METRICS.iter().position(|(m, _, _)| m == n).unwrap_or(usize::MAX), n.to_string()));
        text.push_str(&format!(
            "\n{w} ({} pair(s))\n  {:<30} {:>10} {:<24} {:>10} {:<24} {:>10} {:>6}\n",
            used.len(),
            "metric",
            "old",
            "(min..max)",
            "new",
            "(min..max)",
            "delta",
            "p"
        ));
        for name in names {
            let stat = |s: Side| Stat { values: used.iter().map(|p| p.side(s).results.get(w).and_then(|m| m.get(name)).copied().flatten()).collect() };
            let (o, n) = (stat(Side::Old), stat(Side::New));
            let u = unit(name);
            let d = delta(&o, &n);
            let dd = d.delta.map_or_else(|| "-".into(), |x| format!("{}{}", if x >= 0.0 { "+" } else { "" }, fmt(Some(x), u)));
            let present = |s: &Stat| s.values.iter().flatten().copied().collect::<Vec<f64>>();
            let p = rank_p(&present(&o), &present(&n));
            let pp = p.map_or_else(|| "-".into(), |p| format!("{p:.3}"));
            let noise = d.delta.is_some() && !p.is_some_and(|p| p <= ALPHA);
            text.push_str(&format!(
                "  {name:<30} {:>10} {:<24} {:>10} {:<24} {dd:>10} {pp:>6}{}\n",
                fmt(o.median(), u),
                range(&o, u),
                fmt(n.median(), u),
                range(&n, u),
                if noise { " ~noise" } else { "" }
            ));
            if d.delta.is_some() && !noise {
                moved.push(format!("  {w} {name}: {} → {} ({dd}, p {pp})", fmt(d.base, u), fmt(d.new, u)));
            }
        }
    }
    text.push('\n');
    if !verdict {
        text.push_str("UNDER LOAD: no verdict, rerun on an idle machine\n");
    } else if used.len() < FEW_PAIRS {
        text.push_str(&format!("verdict ({} idle pairs): too few to tell any delta from the noise ({FEW_PAIRS} idle pairs needed)\n", used.len()));
    } else if moved.is_empty() {
        text.push_str(&format!("verdict ({} idle pairs): every delta is within the noise (rank test, p > {ALPHA})\n", used.len()));
    } else {
        text.push_str(&format!("verdict ({} idle pairs), beyond the noise (rank test, p ≤ {ALPHA}; ~1 metric in 100 by chance):\n", used.len()));
        for l in moved {
            text.push_str(&l);
            text.push('\n');
        }
    }
    Summary { text, verdict, busy, failed }
}

/// The `kind: "perf-ab"` history line.
pub fn history_line(run: &str, date: &str, tier: &str, exes: &[PathBuf; 2], args: &[String], pairs: &[Pair], s: &Summary) -> Value {
    let commit = |side: Side| pairs.iter().map(|p| p.side(side).commit.clone()).find(|c| !c.is_empty()).unwrap_or_default();
    let pairs: Vec<Value> = pairs
        .iter()
        .map(|p| {
            json!({
                "index": p.index, "order": [p.order[0].name(), p.order[1].name()], "busy": p.busy(), "failed": p.failed(),
                "oldBusy": p.old.busy, "newBusy": p.new.busy, "waitedS": p.waited.as_secs(), "before": p.before, "after": p.after,
                "old": p.old.results, "new": p.new.results, "errors": [p.old.error, p.new.error],
            })
        })
        .collect();
    json!({
        "kind": "perf-ab", "run": run, "date": date, "tier": tier,
        "old": {"exe": exes[0].display().to_string(), "commit": commit(Side::Old)},
        "new": {"exe": exes[1].display().to_string(), "commit": commit(Side::New)},
        "args": args, "pairs": pairs, "busyPairs": s.busy, "failedPairs": s.failed, "verdict": s.verdict,
    })
}

// ---------------------------------------------------------------- the real machine

/// The child lists `--json-out` in its `perf --help`.
fn supports_json_out(exe: &Path) -> bool {
    let mut c = Command::new(exe);
    c.args(["perf", "--help"]);
    crate::proc::capture(c).is_some_and(|h| h.contains("--json-out"))
}

struct Real {
    /// The cargo processes the driver itself runs under.
    own_cargo: u64,
    exes: [PathBuf; 2],
    json: [bool; 2],
    args: Vec<String>,
    dir: PathBuf,
}

impl Machine for Real {
    fn state(&mut self) -> Value {
        without_own_cargo(machine_state(), self.own_cargo)
    }

    fn sleep(&mut self, d: Duration) {
        std::thread::sleep(d);
    }

    fn run(&mut self, side: Side, pair: usize) -> ChildRun {
        let k = usize::from(side == Side::New);
        let (Some(exe), Some(json)) = (self.exes.get(k), self.json.get(k).copied()) else {
            return ChildRun { error: Some("no such build".into()), ..Default::default() };
        };
        let json_path = self.dir.join(format!("{}-{pair}.json", side.name()));
        let mut c = Command::new(exe);
        c.arg("perf").args(&self.args);
        if json {
            c.arg("--json-out").arg(&json_path);
        }
        let out = match c.stdin(Stdio::null()).output() {
            Ok(o) => o,
            Err(e) => return ChildRun { error: Some(format!("{}: {e}", exe.display())), ..Default::default() },
        };
        let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        let _ = std::fs::write(self.dir.join(format!("{}-{pair}.log", side.name())), format!("{stdout}\n--- stderr\n{stderr}"));
        let results = if json { std::fs::read_to_string(&json_path).map(|t| parse_json(&t)).unwrap_or_default() } else { parse_table(&stdout) };
        let error = if !out.status.success() {
            Some(stderr.lines().rev().find(|l| !l.trim().is_empty()).map_or_else(|| format!("exit {}", out.status), str::to_string))
        } else if results.is_empty() {
            Some("no results in its output".into())
        } else {
            None
        };
        if let Some(e) = &error {
            eprintln!("perf --ab: pair {pair} {}: {e}", side.name());
        }
        ChildRun { results, busy: child_busy(&stdout), commit: child_commit(&stdout), error }
    }
}

/// `perf --ab`: the pairs, the summary and the history line.
pub fn run(a: &Args) -> Result<bool, String> {
    let (old, new) = a.ab.as_ref().ok_or("--ab: no builds given")?;
    let exes = [PathBuf::from(old), PathBuf::from(new)];
    for e in &exes {
        if !e.is_file() {
            return Err(format!("--ab: no file {}", e.display()));
        }
    }
    // Under a hand-set EFFECTCRAFT_EMULATE (both builds inherit it) the
    // history line has its own tier.
    let tier = crate::perf::lowend::run_tier(if a.gpu { "perf-gpu" } else { "perf-cpu" }, None, &effectcraft_ml_protocol::emulate::Emulation::active());
    let tier = tier.as_str();
    if a.gpu && app_running() {
        return Err("--gpu: close Hollistic first (it shares the GPU)".into());
    }
    let store = crate::refs::Store::locate()?;
    store.ensure()?;
    let run_id = crate::report::run_id();
    let date = crate::report::date_string();
    let dir = store.out().join(format!("perf-ab-{run_id}"));
    crate::report::claim_run(&dir);
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    prune_ab_runs(&store.out(), crate::report::KEEP_RUNS);
    let json = [supports_json_out(&exes[0]), supports_json_out(&exes[1])];
    let args = child_args(a);
    println!("regress perf --ab ({tier})  run {run_id}  {date}");
    for (s, (e, j)) in ["old", "new"].iter().zip(exes.iter().zip(json)) {
        println!("  {s}: {} (results from {})", e.display(), if j { "--json-out" } else { "its tables" });
    }
    println!("  each: perf {}", args.join(" "));
    let mut m = Real { own_cargo: own_cargo(), exes: exes.clone(), json, args: args.clone(), dir: dir.clone() };
    let pairs = drive(&mut m, a.pairs, Duration::from_secs(u64::from(a.wait_idle_min) * 60));
    for p in &pairs {
        println!(
            "  pair {} ({}→{}): before {}; after {}{}{}",
            p.index,
            p.order[0].name(),
            p.order[1].name(),
            label(&p.before),
            label(&p.after),
            if p.old.busy || p.new.busy { "; a child's own reading: BUSY" } else { "" },
            if p.waited.is_zero() { String::new() } else { format!("; waited {} s", p.waited.as_secs()) }
        );
    }
    let s = summarize(&pairs);
    println!("\n{}", s.text);
    if a.history {
        crate::timing::append(&store.history(), &[history_line(&run_id, &date, tier, &exes, &args, &pairs, &s)]);
        println!("  history: {} (run {run_id})", store.history().display());
    } else {
        println!("  not recorded (--no-history)");
    }
    println!("  children's logs: {}", dir.display());
    Ok(!pairs.is_empty() && pairs.iter().all(|p| !p.failed()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;

    fn idle() -> Value {
        json!({"busy": false, "processes": {"cargo.exe": 0}})
    }

    fn busy() -> Value {
        json!({"busy": true, "processes": {}})
    }

    /// A machine whose readings come from a script (idle once it runs out); each child reports
    /// `m` = 10 + pair (old) or 5 + pair (new).
    #[derive(Default)]
    struct Fake {
        states: VecDeque<Value>,
        slept: Duration,
        runs: Vec<(Side, usize)>,
        child_busy: Vec<(Side, usize)>,
        fail: Option<(Side, usize)>,
    }

    impl Machine for Fake {
        fn state(&mut self) -> Value {
            self.states.pop_front().unwrap_or_else(idle)
        }
        fn sleep(&mut self, d: Duration) {
            self.slept += d;
        }
        fn run(&mut self, side: Side, pair: usize) -> ChildRun {
            self.runs.push((side, pair));
            let base = if side == Side::Old { 10.0 } else { 5.0 };
            let results = Results::from([("w".to_string(), BTreeMap::from([("m".to_string(), Some(base + pair as f64))]))]);
            let error = (self.fail == Some((side, pair))).then(|| "boom".to_string());
            ChildRun { results, busy: self.child_busy.contains(&(side, pair)), commit: side.name().into(), error }
        }
    }

    #[test]
    fn pairs_alternate_and_flip_their_order() {
        assert_eq!(order(1), [Side::Old, Side::New]);
        assert_eq!(order(2), [Side::New, Side::Old]);
        assert_eq!(order(5), [Side::Old, Side::New]);
        let mut f = Fake::default();
        let pairs = drive(&mut f, 4, Duration::ZERO);
        assert_eq!(pairs.len(), 4);
        use Side::*;
        assert_eq!(f.runs, vec![(Old, 1), (New, 1), (New, 2), (Old, 2), (Old, 3), (New, 3), (New, 4), (Old, 4)]);
        assert!(pairs.iter().all(|p| !p.busy() && !p.failed()));
    }

    #[test]
    fn a_busy_machine_is_waited_for_until_idle_or_the_budget_is_used_up() {
        // Busy twice before the first pair: two waits, then the pair runs idle.
        let mut f = Fake { states: VecDeque::from([busy(), busy(), idle()]), ..Default::default() };
        let pairs = drive(&mut f, 2, Duration::from_secs(600));
        assert_eq!(f.slept, 2 * POLL);
        assert_eq!(pairs[0].waited, 2 * POLL);
        assert!(!pairs[0].busy());
        // A budget smaller than the busy spell: the pair runs anyway and counts as busy.
        let mut f = Fake { states: VecDeque::from([busy(), busy(), busy(), busy()]), ..Default::default() };
        let pairs = drive(&mut f, 2, Duration::from_secs(45));
        assert_eq!(f.slept, Duration::from_secs(45), "30 s, then the last 15 s");
        assert!(pairs[0].busy());
        assert_eq!(pairs.len(), 2, "no replacement once the budget is gone");
        // No budget: no waiting at all.
        let mut f = Fake { states: VecDeque::from([busy()]), ..Default::default() };
        drive(&mut f, 2, Duration::ZERO);
        assert_eq!(f.slept, Duration::ZERO);
    }

    #[test]
    fn a_pair_is_busy_when_either_reading_or_either_child_says_so_and_is_replaced() {
        assert!(state_busy(&busy()) && !state_busy(&idle()));
        assert!(state_busy(&json!({"busy": false, "processes": {"cargo.exe": 1}})), "a cargo run counts");
        assert!(state_busy(&json!({})), "an unreadable state counts as busy");
        // Readings: pair 1 before (idle), after (busy); pair 2 before, after; pair 3 …
        let mut f = Fake { states: VecDeque::from([idle(), busy()]), child_busy: vec![(Side::New, 2)], ..Default::default() };
        let pairs = drive(&mut f, 3, Duration::from_secs(600));
        let flags: Vec<bool> = pairs.iter().map(Pair::busy).collect();
        assert_eq!(flags, vec![true, true, false, false, false], "two busy pairs, each replaced");
        // The replacements stop at twice the pairs asked for.
        let mut f = Fake { child_busy: (1..=10).map(|i| (Side::Old, i)).collect(), ..Default::default() };
        assert_eq!(drive(&mut f, 3, Duration::from_secs(600)).len(), 6);
        // A failed child stops the run.
        let mut f = Fake { fail: Some((Side::New, 2)), ..Default::default() };
        let pairs = drive(&mut f, 5, Duration::ZERO);
        assert_eq!(pairs.len(), 2);
        assert!(pairs[1].failed());
    }

    #[test]
    fn a_failed_first_child_stops_the_run_without_its_partner() {
        let mut f = Fake { fail: Some((Side::Old, 1)), ..Default::default() };
        let pairs = drive(&mut f, 5, Duration::ZERO);
        assert_eq!(f.runs, vec![(Side::Old, 1)], "new isn't run after old failed");
        assert_eq!(pairs.len(), 1);
        assert!(pairs[0].failed() && pairs[0].new.results.is_empty());
    }

    // `cargo run … perf --ab` made every reading busy (its own cargo).
    #[test]
    fn the_driver_s_own_cargo_is_no_load_but_another_cargo_is() {
        let rows = parse_process_rows(
            "100,50,effectcraft-regress.exe\r\n50,40,cargo.exe\r\n40,30,cargo.exe\r\n30,1,bash.exe\r\n1,0,System\r\n70,30,cargo.exe\r\nnot a row\r\n",
        );
        assert_eq!(rows.len(), 6);
        assert_eq!(ancestors_named(&rows, 100, "cargo.exe"), 2, "rustup's proxy and the real cargo");
        assert_eq!(ancestors_named(&rows, 70, "cargo.exe"), 0);
        assert_eq!(ancestors_named(&rows, 999, "cargo.exe"), 0, "not in the list");
        assert!(ancestors_named(&[(5, 6, "cargo.exe".into()), (6, 5, "cargo.exe".into())], 5, "cargo.exe") <= 64, "a cycle ends");
        let state = json!({"busy": false, "processes": {"cargo.exe": 3}});
        let ours = without_own_cargo(state.clone(), 2);
        assert_eq!(ours["processes"]["cargo.exe"], json!(1));
        assert!(state_busy(&ours), "lane B's cargo still counts");
        assert!(label(&ours).starts_with("BUSY (cargo): CPU"), "{}", label(&ours));
        let alone = without_own_cargo(state, 3);
        assert!(!state_busy(&alone) && label(&alone).starts_with("idle"));
        assert_eq!(without_own_cargo(json!({}), 2), json!({}), "an unreadable state stays busy");
    }

    // The children's log folders were never pruned.
    #[test]
    fn only_the_newest_ab_log_folders_are_kept() {
        let out = std::env::temp_dir().join(format!("ec-3020-prune-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&out);
        let names = [
            "perf-ab-20261024-100000-1",
            "perf-ab-20261024-110000-2",
            "perf-ab-20261024-120000-3",
            "perf-ab-20261024-130000-4",
            "20261020-000000-9-gate",
            "perf-20261020-000000-8",
        ];
        for n in names {
            std::fs::create_dir_all(out.join(n).join("x")).unwrap_or_else(|e| panic!("{e}"));
        }
        prune_ab_runs_with(&out, 3, Duration::ZERO);
        let mut left: Vec<String> =
            std::fs::read_dir(&out).map(|rd| rd.flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect()).unwrap_or_default();
        left.sort();
        let _ = std::fs::remove_dir_all(&out);
        assert_eq!(
            left,
            ["20261020-000000-9-gate", "perf-20261020-000000-8", "perf-ab-20261024-110000-2", "perf-ab-20261024-120000-3", "perf-ab-20261024-130000-4"]
        );
    }

    fn pair(index: usize, old: f64, new: f64, busy_pair: bool) -> Pair {
        let r = |v: f64| Results::from([("seq-4k".to_string(), BTreeMap::from([("ui_hitches".to_string(), Some(v)), ("holds".to_string(), Some(3.0))]))]);
        Pair {
            index,
            order: order(index),
            old: ChildRun { results: r(old), commit: "aaa".into(), ..Default::default() },
            new: ChildRun { results: r(new), busy: busy_pair, commit: "bbb".into(), ..Default::default() },
            before: idle(),
            after: idle(),
            waited: Duration::ZERO,
        }
    }

    #[test]
    fn the_summary_leaves_busy_pairs_out_and_needs_three_idle_ones() {
        // One busy pair (its huge numbers must not count).
        let pairs = vec![
            pair(1, 30.0, 14.0, false),
            pair(2, 31.0, 13.0, false),
            pair(3, 500.0, 900.0, true),
            pair(4, 33.0, 15.0, false),
            pair(5, 29.0, 14.0, false),
            pair(6, 32.0, 16.0, false),
        ];
        let s = summarize(&pairs);
        assert!(s.verdict && s.busy == 1 && s.failed == 0);
        assert!(s.text.starts_with("pairs: 6, busy: 1 (excluded)"), "{}", s.text);
        // Old 29..33 → median 31; new 13, 14, 14, 15, 16 → 14 (13..16); delta -17, p 2/252.
        let row = s.text.lines().find(|l| l.trim_start().starts_with("ui_hitches")).unwrap_or_default();
        assert!(
            row.contains("31")
                && row.contains("(29..33)")
                && row.contains("(13..16)")
                && row.contains("-17")
                && row.contains("0.008")
                && !row.contains("noise"),
            "{row}"
        );
        let holds = s.text.lines().find(|l| l.trim_start().starts_with("holds")).unwrap_or_default();
        assert!(holds.contains("+0") && holds.contains("1.000") && holds.contains("~noise"), "{holds}");
        assert!(
            s.text.contains(
                "verdict (5 idle pairs), beyond the noise (rank test, p ≤ 0.01; ~1 metric in 100 by chance):\n  seq-4k ui_hitches: 31 → 14 (-17, p 0.008)"
            ),
            "{}",
            s.text
        );
        // The table's metric order (holds before ui_hitches).
        assert!(s.text.find("  holds").unwrap_or(0) < s.text.find("  ui_hitches").unwrap_or(0));
        // 4 of 5 busy: every pair shown, no verdict.
        let pairs: Vec<Pair> = (1..=5).map(|i| pair(i, 30.0, 14.0, i != 3)).collect();
        let s = summarize(&pairs);
        assert!(!s.verdict && s.busy == 4);
        assert!(s.text.starts_with("pairs: 5, busy: 4 (all pairs shown)") && s.text.contains("seq-4k (5 pair(s))"), "{}", s.text);
        assert!(s.text.contains("UNDER LOAD: no verdict, rerun on an idle machine") && !s.text.contains("verdict ("), "{}", s.text);
        // A failed pair is left out and counted.
        let mut pairs: Vec<Pair> = (1..=6).map(|i| pair(i, 30.0, 30.0, false)).collect();
        pairs[5].old.error = Some("boom".into());
        let s = summarize(&pairs);
        assert!(s.verdict && s.failed == 1 && s.text.contains("failed: 1 (excluded)") && s.text.contains("every delta is within the noise"), "{}", s.text);
        // The history line names both commits and every pair's busy flag.
        let h = history_line("r", "d", "perf-cpu", &[PathBuf::from("o.exe"), PathBuf::from("n.exe")], &[], &pairs, &s);
        assert_eq!((h["kind"].as_str(), h["old"]["commit"].as_str(), h["new"]["commit"].as_str()), (Some("perf-ab"), Some("aaa"), Some("bbb")));
        assert_eq!(h["pairs"].as_array().map(Vec::len), Some(6));
        assert_eq!(h["pairs"][5]["failed"], json!(true));
        assert!(crate::timing::parse_history(&h.to_string()).is_empty() && crate::perf::parse_runs(&h.to_string()).is_empty(), "other readers skip it");
    }

    #[test]
    fn the_rank_test_gives_the_exact_p() {
        let close = |p: Option<f64>, want: f64| p.is_some_and(|p| (p - want).abs() < 1e-9);
        let (lo, hi) = ([1.0, 2.0, 3.0, 4.0, 5.0], [6.0, 7.0, 8.0, 9.0, 10.0]);
        assert!(close(rank_p(&lo, &hi), 2.0 / 252.0) && close(rank_p(&hi, &lo), 2.0 / 252.0), "apart: 2 of C(10, 5) splits");
        assert!(close(rank_p(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]), 0.1), "3 and 3 apart: p 2/20, never ≤ 1 %");
        assert!(rank_p(&[1.0, 3.0, 5.0, 7.0], &[2.0, 4.0, 6.0, 8.0]).is_some_and(|p| p > 0.5));
        assert!(close(rank_p(&[0.0; 5], &[0.0; 5]), 1.0), "all tied");
        assert!(close(rank_p(&[1.0, 2.0], &[3.0]), 2.0 / 3.0), "uneven sides (a metric missing in a run)");
        assert_eq!(rank_p(&[], &[1.0]), None);
        assert_eq!(rank_p(&[1.0; 41], &[1.0]), None);
        assert!(rank_p(&[1.0; 40], &[2.0; 40]).is_some_and(|p| p < 1e-20), "the largest table");
    }

    fn one_metric(i: usize, o: f64, n: f64) -> Pair {
        let mut p = pair(i, 0.0, 0.0, false);
        p.old.results = Results::from([("seq-4k".to_string(), BTreeMap::from([("silent_ms".to_string(), Some(o))]))]);
        p.new.results = Results::from([("seq-4k".to_string(), BTreeMap::from([("silent_ms".to_string(), Some(n))]))]);
        p
    }

    // The first rule (ranges apart and the delta beyond the larger spread)
    // called this noise: one outlier in 8 pairs widened the old range past the new one.
    #[test]
    fn more_pairs_find_a_change_that_one_outlier_hid_from_the_range_rule() {
        let old = [20.0, 22.0, 24.0, 26.0, 28.0, 30.0, 32.0, 60.0];
        let new = [10.0, 12.0, 14.0, 16.0, 18.0, 21.0, 23.0, 25.0];
        let pairs: Vec<Pair> = old.iter().zip(new).enumerate().map(|(i, (o, n))| one_metric(i + 1, *o, n)).collect();
        let (so, sn) = (Stat { values: old.iter().copied().map(Some).collect() }, Stat { values: new.iter().copied().map(Some).collect() });
        assert!(delta(&so, &sn).noise, "the old rule: noise");
        let s = summarize(&pairs);
        assert!(s.text.contains("beyond the noise") && s.text.contains("seq-4k silent_ms: 27.0 → 17.0 (-10.0, p 0.00"), "{}", s.text);
    }

    #[test]
    fn a_build_against_itself_and_too_few_pairs_give_no_verdict_on_a_delta() {
        // A build against itself, 3 pairs (2026-10-24): silent_ms old 50, 50, 116.7; new 133.3,
        // 133.3, 83.3: the medians differ by more than either spread.
        let pairs = vec![one_metric(1, 50.0, 133.3), one_metric(2, 50.0, 133.3), one_metric(3, 116.7, 83.3)];
        let s = summarize(&pairs);
        assert!(s.verdict && s.text.contains("too few to tell any delta from the noise (5 idle pairs needed)"), "{}", s.text);
        // Even ranges far apart: 3 or 4 pairs can't get below p 0.029.
        let pairs: Vec<Pair> = (1..=4).map(|i| one_metric(i, 50.0 + i as f64, 133.3 + i as f64)).collect();
        let s = summarize(&pairs);
        assert!(s.text.contains("too few") && !s.text.contains("beyond the noise"), "{}", s.text);
        // 6 pairs of interleaved values: noise.
        let pairs: Vec<Pair> = (1..=6).map(|i| one_metric(i, 50.0 + 10.0 * i as f64, 55.0 + 10.0 * i as f64)).collect();
        let s = summarize(&pairs);
        assert!(s.text.contains("every delta is within the noise"), "{}", s.text);
    }

    /// A 1930-era child's stdout (cut short).
    const TABLES: &str = "regress perf (perf-cpu)  @ d8b37ca9 (clean)  run 20261024-105831-24464  2026-10-24 10:58 UTC
  machine before: idle: CPU 5%, GPU max 0% (568 MiB VRAM used), running: -
perf: audio-dyn run 1/1 …

audio-dyn (perf-cpu, 1 run(s) × 10 s)
  metric                       median        min..max (spread)
  first_frame_ms                 50.0         50.0..50.0 (0.0)
  underruns                         0                 0..0 (0)
  av_mean_ms                     -0.2         -0.2..-0.2 (0.0)
  prefill_device_missed_periods          0                 0..0 (0)
  edit_fresh_ms                     -                        - [1 run(s): never]
  note: run 1: edit_fresh_ms: never happened in its window

seq-4k (perf-cpu, 1 run(s) × 10 s)
  metric                       median        min..max (spread)
  ui_hitches                       40               40..40 (0)
  shown_fps                     27.29      27.29..27.29 (0.00)

  machine after: BUSY: CPU 30%, GPU max 0% (568 MiB VRAM used), running: rustc.exe×2
  not recorded (--no-history)
";

    #[test]
    fn the_children_s_tables_and_json_are_read() {
        let r = parse_table(TABLES);
        assert_eq!(r.len(), 2);
        let a = &r["audio-dyn"];
        assert_eq!(a.len(), 5, "{a:?}");
        assert_eq!((a["first_frame_ms"], a["underruns"], a["av_mean_ms"]), (Some(50.0), Some(0.0), Some(-0.2)));
        assert_eq!((a["prefill_device_missed_periods"], a["edit_fresh_ms"]), (Some(0.0), None));
        assert_eq!(r["seq-4k"]["ui_hitches"], Some(40.0));
        assert_eq!(r["seq-4k"].len(), 2, "the machine-after line is no metric");
        assert!(!child_busy(TABLES), "only the before line counts");
        assert!(child_busy("  machine before: BUSY: CPU 50%"));
        assert_eq!(child_commit(TABLES), "d8b37ca9");
        // `--json-out`: perf's own history lines.
        let a = crate::perf::parse_args(&[]).unwrap_or_else(|e| panic!("{e}"));
        let stats = BTreeMap::from([("ui_hitches".to_string(), Stat { values: vec![Some(14.0)] }), ("edit_fresh_ms".to_string(), Stat { values: vec![None] })]);
        let line = crate::perf::history_line("r", "d", "c", false, "perf-cpu", "seq-4k", &a, &stats, &[], &json!({}), &json!({}));
        let r = parse_json(&format!("{line}\nnot json\n"));
        assert_eq!(r["seq-4k"]["ui_hitches"], Some(14.0));
        assert_eq!(r["seq-4k"]["edit_fresh_ms"], None);
    }

    #[test]
    fn the_children_get_every_option_but_the_ab_ones() {
        let p = |s: &[&str]| crate::perf::parse_args(&s.iter().map(|x| x.to_string()).collect::<Vec<_>>());
        let a = p(&["--ab", "o.exe", "n.exe", "--pairs", "3", "--only", "seq-4k", "--gpu", "--no-export", "--no-prefill", "--seconds", "4"])
            .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(a.ab, Some(("o.exe".to_string(), "n.exe".to_string())));
        assert_eq!(child_args(&a), ["--runs", "1", "--no-history", "--seconds", "4", "--only", "seq-4k", "--no-export", "--no-prefill", "--gpu"]);
        let d = p(&["--ab", "o.exe", "n.exe"]).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!((d.pairs, d.wait_idle_min), (DEFAULT_PAIRS, DEFAULT_WAIT_IDLE_MIN));
        assert_eq!(child_args(&d), ["--runs", "1", "--no-history", "--seconds", "10", "--export-seconds", "3"]);
        // The harness switches pass on, only when set.
        let s = p(&["--ab", "o.exe", "n.exe", "--no-export", "--no-submit", "--no-warm", "--display-hz", "144"]).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(child_args(&s)[5..], ["--no-export", "--no-submit", "--no-warm", "--display-hz", "144"]);
    }
}

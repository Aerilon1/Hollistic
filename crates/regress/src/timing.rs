//! Timings and their history.
//!
//! Every bin run (`cpu`, `gpu`; never plain `cargo test`) appends one JSON line per stage to
//! `regression\history.jsonl`: a checkpoint render gives a `load` line (wall time to its first
//! frame: a cold model start lands here) and a `steady` line (ms per frame over the rest), a
//! command step or media generation a `step` line. Each line carries the run id, the commit, the
//! tier, the workflow, the run's result, the machine ([`crate::machine`] for the GPU tier,
//! [`crate::report::machine`] for the CPU one) and `value`, the figure that is compared.
//!
//! The summary's "vs last 5" column compares a stage with the **median of the last five passing
//! runs** of the same tier, workflow, stage, kind and machine, counting only runs after the
//! latest `bless-timing` marker for that workflow and tier. Warn only: a stage is marked `▲`
//! when it is at least 25 % slower and the difference is over 50 ms (for `steady`, over the
//! frames it covers). The one hard stop: a `steady` that is at least twice the median, and over
//! the same 50 ms, in two consecutive runs fails its checkpoint (DR-2). `load` never fails.
//!
//! `bless-timing <workflow> --tier … --reason "…"` appends a marker (use it after a deliberate
//! speed change or a hardware change); `log [WORKFLOW] [--tier] [--last N]` prints the history.

use std::collections::BTreeMap;
use std::io::Write as _;
use std::path::Path;
use std::process::ExitCode;
use std::sync::OnceLock;

use serde_json::{Value, json};

use crate::refs::{self, Store};
use crate::report;
use crate::workflow::{self, Check, Outcome, WorkflowResult};

pub const BLESS_TIMING_USAGE: &str = "usage: effectcraft-regress bless-timing <workflow> --tier cpu|gpu --reason \"…\"";
pub const LOG_USAGE: &str = "usage: effectcraft-regress log [WORKFLOW] [--tier cpu|gpu|dx12] [--last N]";
/// The runs a stage is compared with.
pub const WINDOW: usize = 5;
/// A stage this much slower than its median is marked.
pub const WARN_RATIO: f64 = 1.25;
/// … if the difference is also over this many ms.
pub const WARN_MIN_MS: f64 = 50.0;
/// A `steady` this much slower than its median, twice in a row, fails.
pub const FAIL_RATIO: f64 = 2.0;

/// What a history line measures.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Wall time to the first frame of a checkpoint render, in ms.
    Load,
    /// Ms per frame over the frames after the first.
    Steady,
    /// A command step or media generation, in ms.
    Step,
}

impl Kind {
    pub fn label(self) -> &'static str {
        match self {
            Kind::Load => "load",
            Kind::Steady => "steady",
            Kind::Step => "step",
        }
    }

    fn parse(s: &str) -> Option<Kind> {
        [Kind::Load, Kind::Steady, Kind::Step].into_iter().find(|k| k.label() == s)
    }
}

/// One stage of a run as a history line records it.
#[derive(Clone, Debug, PartialEq)]
pub struct Stage {
    pub name: String,
    pub kind: Kind,
    /// The compared figure (ms, or ms per frame for `steady`).
    pub value: f64,
    /// The stage's whole wall time in ms.
    pub ms: f64,
    pub frames: usize,
}

/// The stages of a run, in order: a checkpoint's `load` then `steady`, or a `step`.
pub fn stages(r: &WorkflowResult) -> Vec<Stage> {
    let mut out = vec![];
    for t in &r.timings {
        let stage = |kind, value| Stage { name: t.stage.clone(), kind, value, ms: t.ms, frames: t.frames };
        if t.load_ms.is_none() && t.steady_ms.is_none() {
            out.push(stage(Kind::Step, t.ms));
            continue;
        }
        if let Some(l) = t.load_ms {
            out.push(stage(Kind::Load, l));
        }
        if let Some(s) = t.steady_ms {
            out.push(stage(Kind::Steady, s));
        }
    }
    out
}

fn round(v: f64, places: i32) -> f64 {
    let k = 10f64.powi(places);
    (v * k).round() / k
}

/// The id of this process's run: every line it writes shares it.
pub fn process_run() -> &'static str {
    static RUN: OnceLock<String> = OnceLock::new();
    RUN.get_or_init(report::run_id)
}

/// The history lines of `rows` (a run `run` on machine `m`), one per stage; skipped workflows
/// leave none.
pub fn lines(run: &str, rows: &[WorkflowResult], m: &Value, commit: &str, dirty: bool, date: &str) -> Vec<Value> {
    let mut out = vec![];
    for r in rows.iter().filter(|r| r.skipped.is_none()) {
        for s in stages(r) {
            out.push(json!({
                "run": run, "date": date, "commit": commit, "dirty": dirty, "tier": r.tier, "workflow": r.name,
                "result": r.outcome().label(), "stage": s.name, "kind": s.kind.label(),
                "value": round(s.value, 2), "ms": round(s.ms, 1), "frames": s.frames,
                "msPerFrame": if s.frames > 0 { Value::from(round(s.ms / s.frames as f64, 2)) } else { Value::Null },
                "machine": m,
            }));
        }
    }
    out
}

/// One stage of one past run.
#[derive(Clone, Debug, PartialEq)]
pub struct Sample {
    pub run: String,
    pub date: String,
    pub commit: String,
    pub dirty: bool,
    pub tier: String,
    pub workflow: String,
    pub stage: String,
    pub kind: Kind,
    pub value: f64,
    pub frames: usize,
    /// The run's result was PASS (known failures included).
    pub pass: bool,
    pub machine: Value,
}

/// A `bless-timing` line: runs of this workflow and tier before it no longer count.
#[derive(Clone, Debug, PartialEq)]
pub struct Marker {
    pub tier: String,
    pub workflow: String,
    pub reason: String,
    pub date: String,
}

impl Marker {
    /// The GPU tier's marker also covers its dx12 parity rows.
    fn covers(&self, tier: &str, workflow: &str) -> bool {
        self.workflow == workflow && (self.tier == tier || (self.tier == "gpu" && tier == "dx12"))
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Entry {
    Sample(Sample),
    Marker(Marker),
}

fn parse_line(v: &Value) -> Option<Entry> {
    let s = |k: &str| v.get(k).and_then(Value::as_str).map(str::to_string);
    if v.get("marker").and_then(Value::as_str) == Some("bless-timing") {
        return Some(Entry::Marker(Marker {
            tier: s("tier")?,
            workflow: s("workflow")?,
            reason: s("reason").unwrap_or_default(),
            date: s("date").unwrap_or_default(),
        }));
    }
    Some(Entry::Sample(Sample {
        run: s("run").unwrap_or_default(),
        date: s("date").unwrap_or_default(),
        commit: s("commit").unwrap_or_default(),
        dirty: v.get("dirty").and_then(Value::as_bool).unwrap_or(false),
        tier: s("tier")?,
        workflow: s("workflow")?,
        stage: s("stage")?,
        kind: Kind::parse(&s("kind")?)?,
        value: v.get("value").and_then(Value::as_f64)?,
        frames: v.get("frames").and_then(Value::as_u64).unwrap_or(0) as usize,
        pass: v.get("result").and_then(Value::as_str) == Some("PASS"),
        machine: v.get("machine").cloned().unwrap_or(Value::Null),
    }))
}

/// The entries of a history file, oldest first; lines that aren't ours (older formats, damage)
/// are skipped.
pub fn parse_history(text: &str) -> Vec<Entry> {
    text.lines().filter_map(|l| serde_json::from_str::<Value>(l).ok()).filter_map(|v| parse_line(&v)).collect()
}

/// [`parse_history`] of the file at `path` (empty when there is none).
pub fn load(path: &Path) -> Vec<Entry> {
    std::fs::read_to_string(path).map(|t| parse_history(&t)).unwrap_or_default()
}

/// Append `lines` to the history file (best effort: a report must not fail the run).
pub fn append(path: &Path, lines: &[Value]) {
    let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) else { return };
    for l in lines {
        let _ = writeln!(f, "{l}");
    }
}

// ---------------------------------------------------------------- comparing

/// The earlier samples of one stage on one machine, oldest first, after the latest timing bless.
fn series<'a>(history: &'a [Entry], tier: &str, workflow: &str, stage: &str, kind: Kind, machine: &Value) -> Vec<&'a Sample> {
    let start = history.iter().rposition(|e| matches!(e, Entry::Marker(m) if m.covers(tier, workflow))).map_or(0, |i| i + 1);
    history[start..]
        .iter()
        .filter_map(|e| match e {
            Entry::Sample(s) if s.tier == tier && s.workflow == workflow && s.stage == stage && s.kind == kind && &s.machine == machine => Some(s),
            _ => None,
        })
        .collect()
}

/// The median of `v` (the mean of the middle two when even).
pub fn median(v: &[f64]) -> Option<f64> {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    let n = s.len();
    match n {
        0 => None,
        _ if n % 2 == 1 => s.get(n / 2).copied(),
        _ => Some((s.get(n / 2 - 1)? + s.get(n / 2)?) / 2.0),
    }
}

/// The median of the last [`WINDOW`] passing samples of `samples`, and how many it used.
fn baseline(samples: &[&Sample]) -> (Option<f64>, usize) {
    let passing: Vec<f64> = samples.iter().filter(|s| s.pass).map(|s| s.value).collect();
    let last = &passing[passing.len().saturating_sub(WINDOW)..];
    (median(last), last.len())
}

/// How a stage compares with its baseline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mark {
    /// No earlier passing run on this machine (or all before a timing bless).
    NoBaseline,
    Ok,
    /// `▲`: at least 25 % and 50 ms slower.
    Slower,
    /// A `steady` at least twice the median, two runs in a row.
    Fail,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Verdict {
    pub stage: String,
    pub kind: Kind,
    pub value: f64,
    pub frames: usize,
    pub median: Option<f64>,
    /// Passing runs the median is of.
    pub runs: usize,
    pub mark: Mark,
}

impl Verdict {
    pub fn ratio(&self) -> Option<f64> {
        self.median.filter(|m| *m > 0.0).map(|m| self.value / m)
    }
}

/// The ms a `value` per unit adds over `median`: a `steady` value is per frame, over `frames - 1`.
fn added_ms(kind: Kind, frames: usize, value: f64, median: f64) -> f64 {
    let scale = if kind == Kind::Steady { frames.saturating_sub(1).max(1) as f64 } else { 1.0 };
    (value - median) * scale
}

/// Whether `value` is at least `ratio` times `median` and over [`WARN_MIN_MS`] slower.
fn exceeds(kind: Kind, frames: usize, value: f64, median: f64, ratio: f64) -> bool {
    median > 0.0 && value >= median * ratio && added_ms(kind, frames, value, median) > WARN_MIN_MS
}

/// Judge one stage of the current run against `history`.
pub fn judge_stage(history: &[Entry], tier: &str, workflow: &str, s: &Stage, machine: &Value) -> Verdict {
    let earlier = series(history, tier, workflow, &s.name, s.kind, machine);
    let (median, runs) = baseline(&earlier);
    let mut v = Verdict { stage: s.name.clone(), kind: s.kind, value: s.value, frames: s.frames, median, runs, mark: Mark::NoBaseline };
    let Some(med) = median else { return v };
    v.mark = Mark::Ok;
    if exceeds(s.kind, s.frames, s.value, med, WARN_RATIO) {
        v.mark = Mark::Slower;
    }
    if s.kind == Kind::Steady && exceeds(s.kind, s.frames, s.value, med, FAIL_RATIO) {
        // Consecutive: the run before this one was just as slow against its own baseline.
        if let Some((prev, before)) = earlier.split_last() {
            let (prev_median, _) = baseline(before);
            if prev_median.is_some_and(|m| exceeds(Kind::Steady, prev.frames, prev.value, m, FAIL_RATIO)) {
                v.mark = Mark::Fail;
            }
        }
    }
    v
}

/// One workflow row's stages against the history.
#[derive(Clone, Debug, PartialEq)]
pub struct RowTiming {
    pub workflow: String,
    pub tier: String,
    pub verdicts: Vec<Verdict>,
}

/// Judge every stage of `rows` against `history` (read **before** this run is appended), on
/// `machine`. A `Fail` verdict fails its checkpoint with a `timing` check. Skipped and errored
/// rows are not judged: their stages are incomplete.
pub fn judge(history: &[Entry], rows: &mut [WorkflowResult], machine: &Value) -> Vec<RowTiming> {
    let mut out = vec![];
    for r in rows.iter_mut() {
        let mut verdicts = vec![];
        if r.skipped.is_none() && r.error.is_none() {
            for s in stages(r) {
                verdicts.push(judge_stage(history, &r.tier, &r.name, &s, machine));
            }
        }
        for v in verdicts.iter().filter(|v| v.mark == Mark::Fail) {
            if let Some(c) = r.checkpoints.iter_mut().find(|c| c.name == v.stage) {
                let (value, median) = (v.value, v.median.unwrap_or(0.0));
                c.checks.push(Check::pixels(
                    "timing",
                    false,
                    format!(
                        "steady {value:.1} ms/frame is {:.1}× the last-{} median {median:.1}, and so was the run before",
                        value / median.max(f64::MIN_POSITIVE),
                        v.runs
                    ),
                ));
                if c.outcome == Outcome::Pass {
                    c.outcome = Outcome::Fail;
                }
            }
        }
        out.push(RowTiming { workflow: r.name.clone(), tier: r.tier.clone(), verdicts });
    }
    out
}

fn percent(ratio: f64) -> String {
    format!("{:+.0}%", (ratio - 1.0) * 100.0)
}

/// The "vs last 5" cell of a row: `-` without a baseline, `ok`, `▲ <stage> +38%` (and how many
/// more), or `FAIL <stage> 2.1×`.
pub fn column(rt: &RowTiming) -> String {
    let judged: Vec<&Verdict> = rt.verdicts.iter().filter(|v| v.mark != Mark::NoBaseline).collect();
    if judged.is_empty() {
        return "-".into();
    }
    let worst = |mark: Mark| judged.iter().filter(|v| v.mark == mark).max_by(|a, b| a.ratio().unwrap_or(0.0).total_cmp(&b.ratio().unwrap_or(0.0))).copied();
    if let Some(v) = worst(Mark::Fail) {
        return format!("FAIL {} {} {:.1}×", v.stage, v.kind.label(), v.ratio().unwrap_or(0.0));
    }
    match worst(Mark::Slower) {
        Some(v) => {
            let more = judged.iter().filter(|x| x.mark == Mark::Slower).count() - 1;
            let more = if more > 0 { format!(" (+{more} more)") } else { String::new() };
            format!("▲ {} {} {}{more}", v.stage, v.kind.label(), percent(v.ratio().unwrap_or(1.0)))
        }
        None => "ok".into(),
    }
}

/// One cell per row, in the order of `rows` ([`crate::report::table_with`]'s second argument).
pub fn columns(rows: &[WorkflowResult], timings: &[RowTiming]) -> Vec<String> {
    rows.iter().map(|r| timings.iter().find(|t| t.workflow == r.name && t.tier == r.tier).map_or_else(|| "-".to_string(), column)).collect()
}

fn fmt_value(kind: Kind, v: f64) -> String {
    match kind {
        Kind::Steady => format!("{v:.1} ms/frame"),
        _ if v >= 1000.0 => format!("{:.2} s", v / 1000.0),
        _ => format!("{v:.1} ms"),
    }
}

/// The stages that moved, one line each, for the summary under the table. Empty when none did.
pub fn details(timings: &[RowTiming]) -> String {
    let mut s = String::new();
    for rt in timings {
        for v in rt.verdicts.iter().filter(|v| matches!(v.mark, Mark::Slower | Mark::Fail)) {
            let (Some(med), Some(ratio)) = (v.median, v.ratio()) else { continue };
            let tag = if v.mark == Mark::Fail { "FAIL" } else { "▲" };
            s.push_str(&format!(
                "  {tag} {} {} {} {}: {} vs median {} of {} runs ({})\n",
                rt.tier,
                rt.workflow,
                v.stage,
                v.kind.label(),
                fmt_value(v.kind, v.value),
                fmt_value(v.kind, med),
                v.runs,
                percent(ratio)
            ));
        }
    }
    if s.is_empty() {
        return s;
    }
    format!("timings vs the last {WINDOW} passing runs on this machine (a doubled steady frame time twice in a row fails; the rest warns):\n{s}")
}

// ---------------------------------------------------------------- bless-timing and log

/// `bless-timing <workflow> --tier … --reason "…"`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlessTiming {
    pub workflow: String,
    pub tier: String,
    pub reason: String,
}

pub fn parse_bless_timing(args: &[String]) -> Result<BlessTiming, String> {
    let (mut workflow, mut tier, mut reason) = (None, None, None);
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--tier" => tier = Some(it.next().ok_or("--tier needs a tier")?.clone()),
            "--reason" => reason = Some(it.next().ok_or("--reason needs a reason")?.clone()),
            x if x.starts_with("--") => return Err(format!("unknown option {x}\n{BLESS_TIMING_USAGE}")),
            w if workflow.is_none() => workflow = Some(w.to_string()),
            w => return Err(format!("one workflow at a time, not `{w}` as well\n{BLESS_TIMING_USAGE}")),
        }
    }
    let reason = reason
        .map(|r| r.trim().to_string())
        .filter(|r| !r.is_empty())
        .ok_or_else(|| format!("bless-timing needs --reason \"why the timings move\"\n{BLESS_TIMING_USAGE}"))?;
    let tier = tier.ok_or_else(|| format!("bless-timing needs --tier\n{BLESS_TIMING_USAGE}"))?;
    if !workflow::TIERS.contains(&tier.as_str()) {
        return Err(format!("tier `{tier}`: the tiers are {}", workflow::TIERS.join(" and ")));
    }
    let workflow = workflow.ok_or_else(|| format!("name the workflow\n{BLESS_TIMING_USAGE}"))?;
    Ok(BlessTiming { workflow, tier, reason })
}

/// The marker line `bless-timing` appends.
pub fn marker_line(b: &BlessTiming, date: &str) -> Value {
    json!({"marker": "bless-timing", "run": process_run(), "date": date, "tier": b.tier, "workflow": b.workflow, "reason": b.reason})
}

/// `effectcraft-regress bless-timing …`.
pub fn bless_timing_cmd(args: &[String]) -> ExitCode {
    match bless_timing_run(args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("bless-timing: {e}");
            ExitCode::from(2)
        }
    }
}

fn bless_timing_run(args: &[String]) -> Result<(), String> {
    let b = parse_bless_timing(args)?;
    let all = workflow::load_dir(&workflow::workflows_dir())?;
    // A typo must not write a marker that matches nothing.
    refs::select(&all, std::slice::from_ref(&b.workflow))?;
    let store = Store::locate()?;
    store.ensure()?;
    append(&store.history(), &[marker_line(&b, &report::date_string())]);
    println!("{} ({}): only runs from now on count for \"vs last 5\" ({})", b.workflow, b.tier, b.reason);
    Ok(())
}

/// `log [WORKFLOW] [--tier T] [--last N]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LogArgs {
    pub workflow: Option<String>,
    pub tier: Option<String>,
    pub last: usize,
}

pub fn parse_log(args: &[String]) -> Result<LogArgs, String> {
    let (mut workflow, mut tier, mut last) = (None, None, 5usize);
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--tier" => tier = Some(it.next().ok_or("--tier needs a tier")?.clone()),
            "--last" => {
                last = it.next().ok_or("--last needs a number")?.parse().map_err(|_| format!("--last needs a number\n{LOG_USAGE}"))?;
                if last == 0 {
                    return Err(format!("--last needs a number above 0\n{LOG_USAGE}"));
                }
            }
            x if x.starts_with("--") => return Err(format!("unknown option {x}\n{LOG_USAGE}")),
            w if workflow.is_none() => workflow = Some(w.to_string()),
            w => return Err(format!("one workflow at a time, not `{w}` as well\n{LOG_USAGE}")),
        }
    }
    if let Some(t) = &tier
        && !(workflow::TIERS.contains(&t.as_str()) || t == "dx12")
    {
        return Err(format!("tier `{t}`: the tiers are {} (and dx12 for the parity rows)", workflow::TIERS.join(", ")));
    }
    Ok(LogArgs { workflow, tier, last })
}

/// One run of one workflow and tier in the log.
struct LogRun<'a> {
    first: &'a Sample,
    stages: Vec<&'a Sample>,
}

enum LogItem<'a> {
    Run(LogRun<'a>),
    Marker(&'a Marker),
}

fn machine_name(m: &Value) -> String {
    ["gpu", "cpu"].iter().find_map(|k| m.get(k).and_then(Value::as_str)).unwrap_or("unknown machine").to_string()
}

/// The log text: for each workflow and tier, its last `a.last` runs (oldest first) with their
/// stages, and the timing blesses in between.
pub fn render_log(history: &[Entry], a: &LogArgs) -> String {
    let mut groups: BTreeMap<(String, String), Vec<LogItem>> = BTreeMap::new();
    for e in history {
        match e {
            Entry::Sample(s) => {
                if a.workflow.as_ref().is_some_and(|w| *w != s.workflow) || a.tier.as_ref().is_some_and(|t| *t != s.tier) {
                    continue;
                }
                let items = groups.entry((s.workflow.clone(), s.tier.clone())).or_default();
                match items.last_mut() {
                    Some(LogItem::Run(r)) if r.first.run == s.run => r.stages.push(s),
                    _ => items.push(LogItem::Run(LogRun { first: s, stages: vec![s] })),
                }
            }
            Entry::Marker(m) => {
                if a.workflow.as_ref().is_some_and(|w| *w != m.workflow) {
                    continue;
                }
                for ((w, t), items) in groups.iter_mut() {
                    if m.covers(t, w) && a.tier.as_ref().is_none_or(|x| x == t) {
                        items.push(LogItem::Marker(m));
                    }
                }
            }
        }
    }
    let mut out = String::new();
    for ((w, t), items) in &groups {
        let runs = items.iter().filter(|i| matches!(i, LogItem::Run(_))).count();
        let skip = runs.saturating_sub(a.last);
        out.push_str(&format!("{w} ({t}), {} of {runs} runs, newest last\n", runs.min(a.last)));
        let mut seen = 0;
        for item in items {
            match item {
                LogItem::Run(r) => {
                    seen += 1;
                    if seen <= skip {
                        continue;
                    }
                    let f = r.first;
                    let result = if f.pass { "PASS" } else { "not PASS" };
                    out.push_str(&format!("  {}  {}{}  {result}  [{}]\n", f.date, f.commit, if f.dirty { "*" } else { "" }, machine_name(&f.machine)));
                    for s in &r.stages {
                        out.push_str(&format!("      {:<28} {:<8}{}\n", s.stage, s.kind.label(), fmt_value(s.kind, s.value)));
                    }
                }
                LogItem::Marker(m) if seen >= skip => out.push_str(&format!("  -- timing bless {}: {}\n", m.date, m.reason)),
                LogItem::Marker(_) => {}
            }
        }
    }
    if out.is_empty() {
        out.push_str("no history yet (cpu and gpu runs record their timings)\n");
    }
    out
}

/// `effectcraft-regress log …`.
pub fn log_cmd(args: &[String]) -> ExitCode {
    let a = match parse_log(args) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    match Store::locate() {
        Ok(store) => {
            print!("{}", render_log(&load(&store.history()), &a));
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("log: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::workflow::{CheckpointResult, RenderTime, Timing};

    fn machine(gpu: &str) -> Value {
        json!({"gpu": gpu, "driver": "1"})
    }

    /// A run's lines as they would be in the file.
    fn run_lines(run: &str, tier: &str, result: Outcome, steady: f64, load: f64, m: &Value) -> Vec<Value> {
        let mut r = result_with(tier, result, steady, load);
        r.timings.push(Timing::whole("step 1 comp.new", 3.0, 0));
        lines(run, std::slice::from_ref(&r), m, "abc1234", false, "2026-10-15 10:00 UTC")
    }

    /// A workflow `w` with one 21-frame checkpoint `up` of the given steady and load figures.
    fn result_with(tier: &str, result: Outcome, steady: f64, load: f64) -> WorkflowResult {
        let mut r = crate::gpu::empty_result("w", tier, std::path::PathBuf::new());
        r.checkpoints.push(CheckpointResult {
            name: "up".into(),
            hash: String::new(),
            outcome: result,
            checks: vec![],
            exact: false,
            worst: None,
            frames: 21,
            ms: load + steady * 20.0,
            now_passing: vec![],
            render_time: Some(RenderTime { first_ms: load, loop_ms: load + steady * 20.0, rendered: 21 }),
        });
        r.timings.push(Timing::render("up", load + steady * 20.0, 21, r.checkpoints[0].render_time));
        r
    }

    fn history(runs: &[(&str, Outcome, f64, f64, &Value)]) -> Vec<Entry> {
        let mut text = String::new();
        for (id, result, steady, load, m) in runs {
            for l in run_lines(id, "gpu", *result, *steady, *load, m) {
                text.push_str(&format!("{l}\n"));
            }
        }
        parse_history(&text)
    }

    fn steady_of(h: &[Entry], steady: f64, m: &Value) -> Verdict {
        let r = result_with("gpu", Outcome::Pass, steady, 1000.0);
        let s = stages(&r).into_iter().find(|s| s.kind == Kind::Steady).unwrap();
        judge_stage(h, "gpu", "w", &s, m)
    }

    #[test]
    fn a_checkpoint_gives_a_load_and_a_steady_line_and_a_step_one_line() {
        let r = result_with("gpu", Outcome::Pass, 100.0, 1500.0);
        let s = stages(&r);
        assert_eq!(s.iter().map(|s| (s.kind, s.value)).collect::<Vec<_>>(), [(Kind::Load, 1500.0), (Kind::Steady, 100.0)]);
        let m = machine("G");
        let ls = run_lines("r1", "gpu", Outcome::Pass, 100.0, 1500.0, &m);
        assert_eq!(ls.len(), 3);
        let back = parse_history(&ls.iter().map(|l| format!("{l}\n")).collect::<String>());
        assert_eq!(back.len(), 3);
        let Entry::Sample(steady) = &back[1] else { panic!("{:?}", back[1]) };
        assert_eq!((steady.kind, steady.value, steady.frames, steady.pass), (Kind::Steady, 100.0, 21, true));
        assert_eq!((steady.tier.as_str(), steady.workflow.as_str(), steady.stage.as_str(), &steady.machine), ("gpu", "w", "up", &m));
        let Entry::Sample(step) = &back[2] else { panic!() };
        assert_eq!((step.kind, step.value), (Kind::Step, 3.0));
        // A single-frame render has no steady line.
        let mut one = result_with("gpu", Outcome::Pass, 0.0, 40.0);
        one.timings = vec![Timing::render("up", 40.0, 1, Some(RenderTime { first_ms: 40.0, loop_ms: 40.0, rendered: 1 }))];
        assert_eq!(stages(&one).len(), 1);
        // Skipped workflows write nothing; lines from older formats (no `kind`) are ignored.
        let mut skipped = one.clone();
        skipped.skipped = Some("no runtime".into());
        assert!(lines("r", &[skipped], &m, "c", false, "d").is_empty());
        assert!(parse_history("{\"tier\":\"cpu\",\"workflow\":\"w\",\"stage\":\"up\",\"ms\":1.0}\nnot json\n").is_empty());
    }

    /// Item 1: the median is of the last five passing runs; failed runs don't count.
    #[test]
    fn the_median_ignores_failed_runs_and_uses_the_last_five() {
        let m = machine("G");
        // Six passing runs at 100, 100, 100, 100, 100 ... then a failed slow one and a fast one.
        let mut runs: Vec<(&str, Outcome, f64, f64, &Value)> = vec![("r0", Outcome::Pass, 900.0, 1000.0, &m)];
        for id in ["r1", "r2", "r3", "r4", "r5"] {
            runs.push((id, Outcome::Pass, 100.0, 1000.0, &m));
        }
        runs.push(("r6", Outcome::Fail, 5000.0, 1000.0, &m));
        let h = history(&runs);
        let v = steady_of(&h, 100.0, &m);
        assert_eq!((v.median, v.runs, v.mark), (Some(100.0), 5, Mark::Ok), "r0 is outside the window, r6 failed");
        assert_eq!(median(&[3.0, 1.0, 2.0]), Some(2.0));
        assert_eq!(median(&[1.0, 2.0, 3.0, 10.0]), Some(2.5));
        assert_eq!(median(&[]), None);
    }

    /// Item 1: only runs after a timing bless count, and it covers the dx12 rows of a GPU bless
    /// but not another workflow.
    #[test]
    fn a_timing_bless_drops_the_runs_before_it() {
        let m = machine("G");
        let mut h = history(&[("r1", Outcome::Pass, 100.0, 1000.0, &m), ("r2", Outcome::Pass, 100.0, 1000.0, &m)]);
        h.extend(parse_history(&format!("{}\n", marker_line(&BlessTiming { workflow: "w".into(), tier: "gpu".into(), reason: "driver".into() }, "d"))));
        let v = steady_of(&h, 400.0, &m);
        assert_eq!((v.mark, v.median), (Mark::NoBaseline, None), "a bless starts the history again");
        h.extend(history(&[("r3", Outcome::Pass, 200.0, 1000.0, &m)]));
        let v = steady_of(&h, 200.0, &m);
        assert_eq!((v.median, v.runs, v.mark), (Some(200.0), 1, Mark::Ok), "only r3 counts");
        // Another workflow's marker changes nothing; the gpu marker covers dx12.
        let other = Marker { tier: "gpu".into(), workflow: "other".into(), reason: String::new(), date: String::new() };
        assert!(!other.covers("gpu", "w"));
        let gpu = Marker { workflow: "w".into(), ..other };
        assert!(gpu.covers("dx12", "w") && gpu.covers("gpu", "w") && !gpu.covers("cpu", "w"));
    }

    /// Item 1: one 2× run warns, two consecutive ones fail; `load` never fails.
    #[test]
    fn one_doubled_run_warns_and_two_in_a_row_fail_and_load_never_fails() {
        let m = machine("G");
        let mut runs: Vec<(&str, Outcome, f64, f64, &Value)> =
            ["r1", "r2", "r3", "r4", "r5"].into_iter().map(|id| (id, Outcome::Pass, 100.0, 1000.0, &m)).collect();
        let h = history(&runs);
        // 125 ms/frame over 20 frames adds 500 ms and is +25 %: marked, not failed.
        assert_eq!(steady_of(&h, 125.0, &m).mark, Mark::Slower);
        assert_eq!(steady_of(&h, 110.0, &m).mark, Mark::Ok, "+10 % is noise");
        // 2× once: a warning (the run before was normal).
        let v = steady_of(&h, 200.0, &m);
        assert_eq!((v.mark, v.ratio()), (Mark::Slower, Some(2.0)));
        // The doubled run passed and is in the history; another doubled run is the second in a row.
        runs.push(("r6", Outcome::Pass, 200.0, 1000.0, &m));
        let h2 = history(&runs);
        assert_eq!(steady_of(&h2, 200.0, &m).mark, Mark::Fail);
        // A normal run after the doubled one is fine again.
        assert_eq!(steady_of(&h2, 100.0, &m).mark, Mark::Ok);
        // `load` 3× slower twice in a row still only warns.
        runs.push(("r7", Outcome::Pass, 100.0, 3000.0, &m));
        let h3 = history(&runs);
        let r = result_with("gpu", Outcome::Pass, 100.0, 3000.0);
        let load = stages(&r).into_iter().find(|s| s.kind == Kind::Load).unwrap();
        assert_eq!(judge_stage(&h3, "gpu", "w", &load, &m).mark, Mark::Slower);
        // A doubled steady that adds less than 50 ms in total is jitter, not a failure.
        let tiny: Vec<(&str, Outcome, f64, f64, &Value)> = ["a", "b", "c"].into_iter().map(|id| (id, Outcome::Pass, 0.5, 10.0, &m)).collect();
        let ht = history(&tiny);
        assert_eq!(steady_of(&ht, 1.0, &m).mark, Mark::Ok);
    }

    /// Item 1: the failing verdict fails its checkpoint; a warning doesn't.
    #[test]
    fn a_failing_verdict_fails_the_checkpoint_with_a_timing_check() {
        let m = machine("G");
        let mut runs: Vec<(&str, Outcome, f64, f64, &Value)> =
            ["r1", "r2", "r3", "r4", "r5"].into_iter().map(|id| (id, Outcome::Pass, 100.0, 1000.0, &m)).collect();
        runs.push(("r6", Outcome::Pass, 210.0, 1000.0, &m));
        let h = history(&runs);
        let mut rows = vec![result_with("gpu", Outcome::Pass, 220.0, 1000.0)];
        let t = judge(&h, &mut rows, &m);
        assert_eq!(rows[0].outcome(), Outcome::Fail);
        assert!(rows[0].failures().iter().any(|f| f.starts_with("up timing: steady 220.0 ms/frame is 2.2×")), "{:?}", rows[0].failures());
        assert!(column(&t[0]).starts_with("FAIL up steady 2.2"), "{}", column(&t[0]));
        assert!(details(&t).contains("FAIL gpu w up steady"), "{}", details(&t));
        // A warning leaves the run PASS and shows in the column.
        let mut warn = vec![result_with("gpu", Outcome::Pass, 150.0, 1000.0)];
        let h1 = history(&runs[..5]);
        let t = judge(&h1, &mut warn, &m);
        assert_eq!(warn[0].outcome(), Outcome::Pass);
        assert_eq!(column(&t[0]), "▲ up steady +50%");
        assert!(details(&t).contains("▲ gpu w up steady: 150.0 ms/frame vs median 100.0 ms/frame of 5 runs (+50%)"), "{}", details(&t));
        // No history: a dash, no details.
        let mut first = vec![result_with("gpu", Outcome::Pass, 150.0, 1000.0)];
        let t = judge(&[], &mut first, &m);
        assert_eq!((column(&t[0]).as_str(), details(&t).as_str()), ("-", ""));
        assert_eq!(columns(&first, &t), ["-"]);
        // Within the noise: ok.
        let mut same = vec![result_with("gpu", Outcome::Pass, 101.0, 1000.0)];
        let t = judge(&h1, &mut same, &m);
        assert_eq!(column(&t[0]), "ok");
    }

    /// Item 1: a run on another machine never enters the median (and is judged against its own).
    #[test]
    fn another_machine_never_enters_the_median() {
        let (a, b) = (machine("RTX A"), machine("RTX B"));
        let mut runs: Vec<(&str, Outcome, f64, f64, &Value)> = ["r1", "r2", "r3"].into_iter().map(|id| (id, Outcome::Pass, 100.0, 1000.0, &a)).collect();
        runs.extend(["r4", "r5", "r6"].into_iter().map(|id| (id, Outcome::Pass, 400.0, 1000.0, &b)));
        let h = history(&runs);
        let on_a = steady_of(&h, 100.0, &a);
        assert_eq!((on_a.median, on_a.runs, on_a.mark), (Some(100.0), 3, Mark::Ok));
        let on_b = steady_of(&h, 400.0, &b);
        assert_eq!((on_b.median, on_b.mark), (Some(400.0), Mark::Ok));
        let on_c = steady_of(&h, 400.0, &machine("RTX C"));
        assert_eq!(on_c.mark, Mark::NoBaseline, "a new machine has no history yet");
        // Another tier or workflow doesn't mix in either.
        let r = result_with("cpu", Outcome::Pass, 100.0, 1000.0);
        let s = stages(&r).into_iter().find(|s| s.kind == Kind::Steady).unwrap();
        assert_eq!(judge_stage(&h, "cpu", "w", &s, &a).mark, Mark::NoBaseline);
        assert_eq!(judge_stage(&h, "gpu", "other", &s, &a).mark, Mark::NoBaseline);
    }

    #[test]
    fn bless_timing_and_log_arguments_parse() {
        let a = |s: &[&str]| s.iter().map(|x| x.to_string()).collect::<Vec<_>>();
        assert_eq!(
            parse_bless_timing(&a(&["w", "--tier", "gpu", "--reason", " new driver "])).unwrap(),
            BlessTiming { workflow: "w".into(), tier: "gpu".into(), reason: "new driver".into() }
        );
        assert!(parse_bless_timing(&a(&["w", "--tier", "gpu"])).unwrap_err().contains("--reason"));
        assert!(parse_bless_timing(&a(&["--tier", "gpu", "--reason", "x"])).unwrap_err().contains("name the workflow"));
        assert!(parse_bless_timing(&a(&["w", "--tier", "dx12", "--reason", "x"])).unwrap_err().contains("the tiers are"));
        assert_eq!(parse_log(&a(&[])).unwrap(), LogArgs { workflow: None, tier: None, last: 5 });
        assert_eq!(
            parse_log(&a(&["animation-pipeline", "--last", "3", "--tier", "dx12"])).unwrap(),
            LogArgs { workflow: Some("animation-pipeline".into()), tier: Some("dx12".into()), last: 3 }
        );
        assert!(parse_log(&a(&["--last", "0"])).is_err() && parse_log(&a(&["--last", "x"])).is_err() && parse_log(&a(&["--tier", "tpu"])).is_err());
    }

    /// `log` lists the last N runs of a workflow oldest first, with its timing blesses.
    #[test]
    fn the_log_lists_the_last_runs_and_the_blesses() {
        let m = machine("RTX A");
        let mut h = history(&[("r1", Outcome::Pass, 100.0, 1500.0, &m), ("r2", Outcome::Fail, 120.0, 1500.0, &m)]);
        h.extend(parse_history(&format!(
            "{}\n",
            marker_line(&BlessTiming { workflow: "w".into(), tier: "gpu".into(), reason: "faster driver".into() }, "2026-10-15")
        )));
        h.extend(history(&[("r3", Outcome::Pass, 80.0, 900.0, &m)]));
        let all = render_log(&h, &LogArgs { workflow: Some("w".into()), tier: None, last: 5 });
        assert!(all.starts_with("w (gpu), 3 of 3 runs, newest last\n"), "{all}");
        assert!(all.contains("-- timing bless 2026-10-15: faster driver"), "{all}");
        assert!(all.contains(&format!("{:<28} {:<8}80.0 ms/frame", "up", "steady")), "{all}");
        assert!(all.contains("load    1.50 s") && all.contains("not PASS") && all.contains("[RTX A]"), "{all}");
        let last = render_log(&h, &LogArgs { workflow: Some("w".into()), tier: Some("gpu".into()), last: 1 });
        assert!(last.starts_with("w (gpu), 1 of 3 runs"), "{last}");
        assert!(last.contains("80.0 ms/frame") && !last.contains("120.0 ms/frame"), "{last}");
        assert!(render_log(&h, &LogArgs { workflow: Some("nope".into()), tier: None, last: 5 }).starts_with("no history yet"));
    }

    #[test]
    fn a_render_time_splits_load_from_steady() {
        let t = RenderTime { first_ms: 1500.0, loop_ms: 1500.0 + 20.0 * 80.0, rendered: 21 };
        assert_eq!((t.load_ms(), t.steady_ms()), (1500.0, Some(80.0)));
        assert_eq!(RenderTime { first_ms: 5.0, loop_ms: 5.0, rendered: 1 }.steady_ms(), None);
        assert_eq!(RenderTime::default().steady_ms(), None);
    }
}

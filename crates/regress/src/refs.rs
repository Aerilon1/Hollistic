//! The reference store and blessing.
//!
//! The store is `..\regression\` beside `effectcraft\` (or `EFFECTCRAFT_REGRESS_DIR`, read only:
//! nothing here sets it), found through `git rev-parse --git-common-dir`, so a worktree such as
//! `..\ec-update` finds the same store. It is a local git repo (no remote, no LFS):
//!
//! ```text
//! regression\
//!   refs\<tier>\<workflow>\manifest.json                 workflow file hash, GEN_VERSION, effectcraft commit
//!                                                        (+ dirty), date, machine, reason
//!   refs\<tier>\<workflow>\<checkpoint>\f0012.png …      sampled frames (8-bit PNG; png16 / f32 for HDR)
//!   refs\<tier>\<workflow>\<checkpoint>\signatures.json, audio.json, structure.json, checkpoint.json (STALE hash)
//!   media\…        generated test media (a cache: safe to delete)        } in .gitignore
//!   out\<run-id>\  the last 3 runs' outputs (KEEP_RUNS), summaries, failing frames  }
//!   history.jsonl  one line per bin run and stage                        }
//! ```
//!
//! `bless <workflow>|all --tier cpu --reason "…"` writes only that workflow and tier, refuses a
//! run with a structure failure unless `--force-structure` (the failures and the reason go into
//! the manifest), and commits in the store's repo. Plain `cargo test` reads references but writes
//! its outputs and media only under `target\regress\` ([`Dirs::test`]), and a missing reference
//! there skips loudly instead of failing.

use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::time::SystemTime;

use serde_json::json;

use crate::media::GEN_VERSION;
use crate::proc;
use crate::report;
use crate::workflow::{self, Runner, Workflow, WorkflowResult};

/// `target\regress\` of the cargo target folder running this code (the folder holding cargo's
/// `CACHEDIR.TAG` above the running exe), else `<workspace>\target\regress\`.
pub fn test_root() -> PathBuf {
    let target = std::env::current_exe()
        .ok()
        .and_then(|exe| exe.ancestors().find(|d| d.join("CACHEDIR.TAG").is_file()).map(Path::to_path_buf))
        .unwrap_or_else(|| proc::root().join("target"));
    target.join("regress")
}

/// A unit test's per-process scratch folder `<root>\<name>-<pid>`: made empty on
/// creation, removed again on drop unless the test is panicking (a failure keeps its files).
/// Derefs to the path, so `d.join(..)` and `&d` work as before; [`Scratch::keep`] disarms it.
/// The first [`Scratch::new`] of a process also sweeps what dead processes left behind
/// ([`sweep_dead`]).
#[derive(Debug)]
pub struct Scratch {
    path: PathBuf,
}

impl Scratch {
    /// `target\regress\<name>-<pid>`, after the process's one-time sweep.
    pub fn new(name: &str) -> Scratch {
        static SWEPT: std::sync::Once = std::sync::Once::new();
        SWEPT.call_once(|| {
            if let Some(alive) = running_pids() {
                sweep_dead(&test_root(), SystemTime::now(), SWEEP_AGE, &|pid| alive.contains(&pid));
            }
        });
        Scratch::in_root(&test_root(), name)
    }

    /// [`Scratch::new`] under `root` and without the sweep.
    pub fn in_root(root: &Path, name: &str) -> Scratch {
        let path = root.join(format!("{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        // A test that cannot make its folder fails on its first use of the path.
        let _ = std::fs::create_dir_all(&path);
        Scratch { path }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The folder stays after the drop.
    pub fn keep(self) -> PathBuf {
        let p = self.path.clone();
        std::mem::forget(self);
        p
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }
}

impl std::ops::Deref for Scratch {
    type Target = Path;
    fn deref(&self) -> &Path {
        &self.path
    }
}

impl AsRef<Path> for Scratch {
    fn as_ref(&self) -> &Path {
        &self.path
    }
}

/// How old a dead process's scratch folder must be before the sweep deletes it.
pub const SWEEP_AGE: std::time::Duration = std::time::Duration::from_secs(3600);

/// The process ids `tasklist` lists (`None` when it can't run: then nothing is swept).
fn running_pids() -> Option<std::collections::BTreeSet<u32>> {
    let mut c = Command::new("tasklist");
    c.args(["/FO", "CSV", "/NH"]);
    Some(parse_pids(&proc::capture(c)?))
}

/// The second CSV column of `tasklist /FO CSV /NH` lines.
fn parse_pids(text: &str) -> std::collections::BTreeSet<u32> {
    text.lines().filter_map(|l| l.split("\",\"").nth(1)?.trim_matches('"').parse().ok()).collect()
}

/// Delete the `<name>-<pid>` folders under `root` (and under its `scratch\` and `stores\`) whose
/// pid is not running and that were last changed more than `min_age` before `now`; the count
/// deleted. Folders without a pid suffix (`out`, `media`) and this process's own stay.
pub fn sweep_dead(root: &Path, now: SystemTime, min_age: std::time::Duration, alive: &dyn Fn(u32) -> bool) -> usize {
    let mut n = 0;
    for dir in [root.to_path_buf(), root.join("scratch"), root.join("stores")] {
        let Ok(rd) = std::fs::read_dir(&dir) else { continue };
        for e in rd.flatten() {
            let name = e.file_name().to_string_lossy().into_owned();
            let Some(pid) = name.rsplit_once('-').and_then(|(stem, p)| (!stem.is_empty()).then_some(p)).and_then(|p| p.parse::<u32>().ok()) else {
                continue;
            };
            let old =
                e.metadata().ok().filter(|m| m.is_dir()).and_then(|m| m.modified().ok()).is_some_and(|t| now.duration_since(t).is_ok_and(|d| d > min_age));
            if old && pid != std::process::id() && !alive(pid) && std::fs::remove_dir_all(e.path()).is_ok() {
                n += 1;
            }
        }
    }
    n
}

/// The shared reference store (`regression\`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Store {
    pub root: PathBuf,
}

/// `regression\` from git's common folder (`<folder>\effectcraft\.git` →
/// `<folder>\regression`).
pub fn root_from_common_dir(common: &Path) -> Option<PathBuf> {
    Some(common.parent()?.parent()?.join("regression"))
}

impl Store {
    /// `EFFECTCRAFT_REGRESS_DIR`, else `regression\` beside the repo's main checkout.
    pub fn locate() -> Result<Store, String> {
        if let Some(d) = std::env::var_os("EFFECTCRAFT_REGRESS_DIR").filter(|d| !d.is_empty()) {
            return Ok(Store { root: PathBuf::from(d) });
        }
        let mut c = Command::new("git");
        c.args(["rev-parse", "--path-format=absolute", "--git-common-dir"]).current_dir(proc::root());
        let out = proc::capture(c).ok_or("can't find the regression store: `git rev-parse --git-common-dir` failed (set EFFECTCRAFT_REGRESS_DIR)")?;
        let common = PathBuf::from(out.trim());
        root_from_common_dir(&common).map(|root| Store { root }).ok_or_else(|| format!("can't find the regression store above {}", common.display()))
    }

    pub fn refs(&self, tier: &str) -> PathBuf {
        self.root.join("refs").join(tier)
    }
    pub fn media(&self) -> PathBuf {
        self.root.join("media")
    }
    pub fn out(&self) -> PathBuf {
        self.root.join("out")
    }
    pub fn history(&self) -> PathBuf {
        self.root.join("history.jsonl")
    }

    /// Create the store (a local git repo with `history.jsonl`, `out\` and `media\` ignored).
    pub fn ensure(&self) -> Result<(), String> {
        std::fs::create_dir_all(self.root.join("refs")).map_err(|e| format!("{}: {e}", self.root.display()))?;
        let ignore = self.root.join(".gitignore");
        if !ignore.exists() {
            std::fs::write(&ignore, "history.jsonl\nout/\nmedia/\n").map_err(|e| format!("{}: {e}", ignore.display()))?;
        }
        if !self.root.join(".git").exists() {
            self.git(&["init", "-q"])?;
        }
        Ok(())
    }

    fn git(&self, args: &[&str]) -> Result<String, String> {
        let mut c = Command::new("git");
        c.arg("-C").arg(&self.root);
        // A commit needs an identity; the user's when git has one.
        if args.first() == Some(&"commit") && proc::capture(git_in(&self.root, &["config", "user.email"])).is_none() {
            c.args(["-c", "user.name=effectcraft-regress", "-c", "user.email=regress@localhost"]);
        }
        c.args(args);
        let out = c.output().map_err(|e| format!("git: {e}"))?;
        if out.status.success() {
            Ok(String::from_utf8_lossy(&out.stdout).into_owned())
        } else {
            Err(format!("git {}: {}", args.join(" "), String::from_utf8_lossy(&out.stderr).trim()))
        }
    }

    /// Commit everything under `refs\<tier>\<workflow>` for `workflows` with `message`.
    pub fn commit(&self, tier: &str, workflows: &[&str], message: &str) -> Result<(), String> {
        let mut add = vec!["add", "-A", "--", ".gitignore"];
        let paths: Vec<String> = workflows.iter().map(|w| format!("refs/{tier}/{w}")).collect();
        add.extend(paths.iter().map(String::as_str));
        self.git(&add)?;
        self.git(&["commit", "-q", "-m", message])?;
        Ok(())
    }
}

fn git_in(dir: &Path, args: &[&str]) -> Command {
    let mut c = Command::new("git");
    c.arg("-C").arg(dir).args(args);
    c
}

/// Where a run reads references and writes outputs.
#[derive(Clone, Debug)]
pub struct Dirs {
    pub tier: String,
    /// `refs\<tier>\` to compare with (`None`: no comparison).
    pub refs: Option<PathBuf>,
    pub media: PathBuf,
    /// This run's folder (`…\out\<run-id>\`).
    pub out: PathBuf,
    /// A missing reference skips (`cargo test`) instead of failing (bin runs).
    pub missing_is_skip: bool,
    /// A folder below the workflow's (`<out>\<workflow>\<sub>\`: the GPU tier's
    /// `gpu` and `dx12` runs).
    pub sub: Option<String>,
}

impl Dirs {
    /// A bin run: everything in the shared store.
    pub fn bin(store: &Store, tier: &str, run_id: &str) -> Dirs {
        // The run folder is marked in progress for as long as this process lives.
        report::claim_run(&store.out().join(run_id));
        Dirs { tier: tier.into(), refs: Some(store.refs(tier)), media: store.media(), out: store.out().join(run_id), missing_is_skip: false, sub: None }
    }

    /// Inside `cargo test`: references from the shared store (read only, when it can be found),
    /// outputs and media under `target\regress\`.
    pub fn test(tier: &str) -> Dirs {
        Dirs::test_with(tier, Store::locate())
    }

    /// [`Dirs::test`] with the store found (or not) by the caller. Without a store every
    /// reference is missing (so each checkpoint skips loudly): comparing with nothing would
    /// report PASS on the structure checks alone.
    pub fn test_with(tier: &str, store: Result<Store, String>) -> Dirs {
        let root = test_root();
        let out = root.join("out");
        report::prune(&out, report::KEEP_RUNS);
        let refs = match store {
            Ok(s) => s.refs(tier),
            Err(e) => {
                eprintln!("regress: {e}; every reference counts as missing");
                root.join("no-store").join("refs").join(tier)
            }
        };
        let run = out.join(report::run_id());
        report::claim_run(&run);
        Dirs { tier: tier.into(), refs: Some(refs), media: root.join("media"), out: run, missing_is_skip: true, sub: None }
    }

    /// A unit test's own folder under `target\regress\scratch\`, comparing with nothing.
    pub fn scratch(name: &str) -> Dirs {
        let root = test_root();
        Dirs {
            tier: "cpu".into(),
            refs: None,
            media: root.join("media"),
            out: root.join("scratch").join(format!("{name}-{}", std::process::id())),
            missing_is_skip: true,
            sub: None,
        }
    }
}

/// `bless <workflow…>|all --tier cpu --reason "…" [--force-structure]`.
#[derive(Clone, Debug, PartialEq)]
pub struct BlessArgs {
    /// Empty: all.
    pub workflows: Vec<String>,
    pub tier: String,
    pub reason: String,
    pub force_structure: bool,
}

pub const BLESS_USAGE: &str = "usage: effectcraft-regress bless <workflow…>|all --tier cpu|gpu --reason \"…\" [--force-structure]";

pub fn parse_bless(args: &[String]) -> Result<BlessArgs, String> {
    let (mut workflows, mut tier, mut reason, mut force, mut all) = (vec![], None, None, false, false);
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--tier" => tier = Some(it.next().ok_or("--tier needs a tier")?.clone()),
            "--reason" => reason = Some(it.next().ok_or("--reason needs a reason")?.clone()),
            "--force-structure" => force = true,
            "all" => all = true,
            x if x.starts_with("--") => return Err(format!("unknown option {x}\n{BLESS_USAGE}")),
            w => workflows.push(w.to_string()),
        }
    }
    let reason = reason
        .map(|r| r.trim().to_string())
        .filter(|r| !r.is_empty())
        .ok_or_else(|| format!("bless needs --reason \"why the references move\"\n{BLESS_USAGE}"))?;
    let tier = tier.ok_or_else(|| format!("bless needs --tier\n{BLESS_USAGE}"))?;
    // The GPU tier blesses through its child processes (`gpu::bless_cmd`).
    if !crate::workflow::TIERS.contains(&tier.as_str()) {
        return Err(format!("tier `{tier}`: the tiers are {}", crate::workflow::TIERS.join(" and ")));
    }
    if all == !workflows.is_empty() {
        return Err(format!("name the workflows, or `all`\n{BLESS_USAGE}"));
    }
    Ok(BlessArgs { workflows, tier, reason, force_structure: force })
}

/// Files of a checkpoint folder that are references (not failure pairs or debug audio).
fn is_ref_file(name: &str) -> bool {
    !name.starts_with("fail-") && [".png", ".f32", ".json"].iter().any(|x| name.ends_with(x))
}

/// Why `res` (a run of `wf`) can't be blessed, if it can't: no reason, not run in this tier, or a
/// structure failure without `force`.
pub(crate) fn blessable(wf: &Workflow, res: &WorkflowResult, reason: &str, force: bool) -> Result<(), String> {
    if reason.trim().is_empty() {
        return Err("a bless needs a reason".into());
    }
    if let Some(why) = &res.skipped {
        return Err(format!("{}: {why}", wf.name));
    }
    let failures = res.structure_failures();
    if !failures.is_empty() && !force {
        return Err(format!("{}: refusing to bless a run with structure failures (fix them, or --force-structure):\n  {}", wf.name, failures.join("\n  ")));
    }
    Ok(())
}

/// The workflows a bless of `names` covers in `tier`: the named ones, or (`all`, `names` empty)
/// every workflow that runs in `tier` (a GPU-only workflow doesn't stop `bless all --tier cpu`).
pub fn bless_selection<'a>(all: &'a [Workflow], names: &[String], tier: &str) -> Result<Vec<&'a Workflow>, String> {
    let chosen = select(all, names)?;
    Ok(if names.is_empty() { chosen.into_iter().filter(|w| w.tiers.iter().any(|t| t == tier)).collect() } else { chosen })
}

/// Run `chosen` in `dirs` and make the runs their references, all or nothing: when any run can't
/// be blessed ([`blessable`]), no reference is written. Commits in the store's repo. Returns the
/// runs and one summary line per workflow.
pub fn bless_runs(
    store: &Store,
    chosen: &[&Workflow],
    dirs: &Dirs,
    runner: &Runner,
    reason: &str,
    force: bool,
) -> Result<(Vec<WorkflowResult>, Vec<String>), String> {
    let results: Vec<WorkflowResult> = chosen.iter().map(|wf| runner.run(wf, dirs)).collect();
    let refused: Vec<String> = chosen.iter().zip(&results).filter_map(|(wf, res)| blessable(wf, res, reason, force).err()).collect();
    if !refused.is_empty() {
        return Err(format!("nothing blessed:\n{}", refused.join("\n")));
    }
    let mut lines = vec![];
    for (wf, res) in chosen.iter().zip(&results) {
        lines.push(bless(store, wf, res, reason, force)?);
    }
    let names: Vec<&str> = chosen.iter().map(|w| w.name.as_str()).collect();
    let flag = if force { " [--force-structure]" } else { "" };
    store.commit(&dirs.tier, &names, &format!("bless {} ({}): {reason}{flag}", names.join(", "), dirs.tier))?;
    Ok((results, lines))
}

/// Make `res` (a run of `wf`) the reference of its workflow and tier: refuses structure failures
/// unless `force`. Returns a one-line summary. Doesn't commit ([`Store::commit`]).
pub fn bless(store: &Store, wf: &Workflow, res: &WorkflowResult, reason: &str, force: bool) -> Result<String, String> {
    blessable(wf, res, reason, force)?;
    let failures = res.structure_failures();
    let dest = store.refs(&res.tier).join(&wf.name);
    let _ = std::fs::remove_dir_all(&dest);
    std::fs::create_dir_all(&dest).map_err(|e| format!("{}: {e}", dest.display()))?;
    let mut cps = vec![];
    for cp in &res.checkpoints {
        let src = res.dir.join(&cp.name);
        let Ok(rd) = std::fs::read_dir(&src) else { continue };
        let to = dest.join(&cp.name);
        std::fs::create_dir_all(&to).map_err(|e| format!("{}: {e}", to.display()))?;
        for e in rd.flatten() {
            let name = e.file_name().to_string_lossy().into_owned();
            if is_ref_file(&name) {
                std::fs::copy(e.path(), to.join(&name)).map_err(|err| format!("{name}: {err}"))?;
            }
        }
        cps.push(json!({"name": cp.name, "hash": cp.hash, "frames": cp.frames}));
    }
    let (commit, dirty) = report::git_head();
    let manifest = json!({
        "workflow": wf.name,
        "tier": res.tier,
        "reason": reason,
        "forceStructure": force,
        "structureFailures": failures,
        // Structure checks that failed as `known-failures.json` lists them.
        "knownFailures": res.known_failures(),
        "workflowFileHash": wf.file_hash,
        "genVersion": GEN_VERSION,
        "effectcraft": {"commit": commit, "dirty": dirty},
        "date": report::date_string(),
        // A GPU run carries its machine (GPU, backend, driver, worker device).
        "machine": res.machine.clone().unwrap_or_else(report::machine),
        "checkpoints": cps,
    });
    let text = serde_json::to_string_pretty(&manifest).map_err(|e| e.to_string())?;
    std::fs::write(dest.join("manifest.json"), text).map_err(|e| format!("manifest.json: {e}"))?;
    Ok(format!("{}: blessed {} checkpoint(s) in {}", wf.name, res.checkpoints.len(), dest.display()))
}

/// Pick `names` (all when empty) from `all`. a name that matches nothing, or no
/// workflow at all, is an error (a typo must not pass a checkpoint).
pub fn select<'a>(all: &'a [Workflow], names: &[String]) -> Result<Vec<&'a Workflow>, String> {
    if names.is_empty() {
        return if all.is_empty() {
            Err(format!("no workflow matches: {} has none", crate::workflow::workflows_dir().display()))
        } else {
            Ok(all.iter().collect())
        };
    }
    names
        .iter()
        .map(|n| {
            all.iter()
                .find(|w| &w.name == n)
                .ok_or_else(|| format!("no workflow matches `{n}` (have: {})", all.iter().map(|w| w.name.as_str()).collect::<Vec<_>>().join(", ")))
        })
        .collect()
}

/// `effectcraft-regress bless …`.
pub fn bless_cmd(args: &[String]) -> ExitCode {
    let a = match parse_bless(args) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    let run = || -> Result<(), String> {
        if a.tier == "gpu" {
            return crate::gpu::bless_cmd(&a);
        }
        let all = workflow::load_dir(&workflow::workflows_dir())?;
        let chosen = bless_selection(&all, &a.workflows, &a.tier)?;
        if chosen.is_empty() {
            return Err(format!("no {} workflows in {}", a.tier, workflow::workflows_dir().display()));
        }
        let store = Store::locate()?;
        store.ensure()?;
        let run_id = report::run_id();
        let dirs = Dirs::bin(&store, &a.tier, &run_id);
        let (results, lines) = bless_runs(&store, &chosen, &dirs, &crate::hooks::runner()?, &a.reason, a.force_structure)?;
        for line in lines {
            println!("{line}");
        }
        for r in &results {
            report::print_findings(r);
        }
        let text = format!(
            "{}\nbless: {}\n\n(the table shows each run against the references it replaced)\n{}",
            report::header(&a.tier),
            a.reason,
            report::table(&results)
        );
        report::write_summary(&dirs.out, &text);
        report::prune(&store.out(), report::KEEP_RUNS);
        println!("committed in {}", store.root.display());
        Ok(())
    };
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("bless: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::workflow::Outcome;
    use serde_json::Value;

    fn args(s: &[&str]) -> Vec<String> {
        s.iter().map(|x| x.to_string()).collect()
    }

    #[test]
    fn bless_needs_a_reason_and_a_tier() {
        assert!(parse_bless(&args(&["all", "--tier", "cpu"])).unwrap_err().contains("--reason"));
        assert!(parse_bless(&args(&["all", "--tier", "cpu", "--reason", "  "])).unwrap_err().contains("--reason"));
        assert!(parse_bless(&args(&["all", "--reason", "x"])).unwrap_err().contains("--tier"));
        // The GPU tier blesses too; other tiers don't exist.
        assert_eq!(parse_bless(&args(&["all", "--tier", "gpu", "--reason", "x"])).unwrap().tier, "gpu");
        assert!(parse_bless(&args(&["all", "--tier", "dx12", "--reason", "x"])).unwrap_err().contains("cpu and gpu"));
        assert!(parse_bless(&args(&["--tier", "cpu", "--reason", "x"])).is_err());
        let a = parse_bless(&args(&["w1", "w2", "--tier", "cpu", "--reason", "0030: first", "--force-structure"])).unwrap();
        assert_eq!(a, BlessArgs { workflows: args(&["w1", "w2"]), tier: "cpu".into(), reason: "0030: first".into(), force_structure: true });
    }

    /// A scratch folder made and dropped is gone; one dropped while the test is
    /// panicking stays (a failure keeps its files); `keep` disarms the guard.
    #[test]
    fn a_scratch_folder_is_removed_on_drop_and_kept_when_the_test_panics() {
        let root = Scratch::new("scratch-guard-root");
        let made = {
            let s = Scratch::in_root(&root, "a");
            std::fs::write(s.join("f.txt"), "x").unwrap();
            assert!(s.join("f.txt").is_file());
            s.path().to_path_buf()
        };
        assert!(!made.exists(), "dropped: gone");
        let kept_path = root.join(format!("b-{}", std::process::id()));
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let s = Scratch::in_root(&root, "b");
            std::fs::write(s.join("f.txt"), "x").unwrap();
            panic!("a failing test");
        }));
        assert!(r.is_err());
        assert!(kept_path.join("f.txt").is_file(), "dropped while panicking: stays");
        let k = Scratch::in_root(&root, "c").keep();
        assert!(k.is_dir(), "keep: stays after the drop");
        // A new scratch of the same name starts empty.
        assert!(!Scratch::in_root(&root, "b").join("f.txt").exists());
    }

    /// The sweep deletes the old folders of dead pids (also under `scratch\` and
    /// `stores\`) and keeps live pids', its own, young ones and anything without a pid suffix.
    #[test]
    fn the_sweep_deletes_a_dead_pids_folder_and_keeps_a_live_one() {
        let root = Scratch::new("sweep-root");
        let own = std::process::id();
        let dirs = [
            "wheel-x-4000000001".to_string(),
            "wheel-y-4000000002".to_string(),
            format!("wheel-own-{own}"),
            "out".to_string(),
            "media".to_string(),
            "notapid-abc".to_string(),
            "scratch/table-4000000003".to_string(),
            "stores/bless-4000000004".to_string(),
        ];
        for d in &dirs {
            std::fs::create_dir_all(root.join(d)).unwrap();
        }
        let alive = |pid: u32| pid == 4_000_000_002;
        let now = SystemTime::now();
        assert_eq!(sweep_dead(&root, now, SWEEP_AGE, &alive), 0, "all are young");
        let later = now + SWEEP_AGE + std::time::Duration::from_secs(60);
        assert_eq!(sweep_dead(&root, later, SWEEP_AGE, &alive), 3);
        let left: Vec<bool> = dirs.iter().map(|d| root.join(d).is_dir()).collect();
        assert_eq!(left, [false, true, true, true, true, true, false, false]);
    }

    #[test]
    fn running_pids_are_read_from_the_tasklist_csv() {
        let text = "\"System Idle Process\",\"0\",\"Services\",\"0\",\"8 K\"\r\n\"effectcraft.exe\",\"4242\",\"Console\",\"1\",\"1 K\"\r\nnot a row\r\n";
        assert_eq!(parse_pids(text), [0, 4242].into_iter().collect());
    }

    #[test]
    fn the_store_is_beside_the_main_checkout() {
        let common = Path::new("C:/x/work/effectcraft/.git");
        assert_eq!(root_from_common_dir(common), Some(PathBuf::from("C:/x/work/regression")));
        assert!(test_root().ends_with("regress"));
    }

    const WF: &str = r##"{
      "steps": [
        {"cmd": "comp.new", "params": {"name": "C", "width": 64, "height": 36, "frameRate": 30, "duration": 0.2}},
        {"cmd": "layer.newSolid", "params": {"name": "Red", "color": "#ff0000"}},
        {"checkpoint": "red", "render": {"frames": [0, 3]}},
        {"cmd": "layer.newSolid", "params": {"name": "Blue", "color": "#0000ff", "width": 32, "height": 18}, "as": "blue"},
        {"cmd": "prop.set", "params": {"layer": "$blue.layer", "path": "transform/opacity", "value": 50}},
        {"checkpoint": "both", "render": {"frames": [2]}, "checks": [{"size": [64, 36]}]}
      ]
    }"##;

    fn scratch_store(name: &str) -> Store {
        let root = test_root().join("stores").join(format!("{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let s = Store { root };
        s.ensure().unwrap();
        s
    }

    fn dirs(store: &Store, run: &str) -> Dirs {
        Dirs { missing_is_skip: false, ..Dirs::bin(store, "cpu", run) }
    }

    #[test]
    fn bless_then_rerun_passes_and_an_edit_marks_later_checkpoints_stale() {
        let store = scratch_store("bless");
        let wf = Workflow::parse("solids", WF).unwrap();
        let runner = Runner::new();
        // Before a bless: unblessed (a failure in bin runs).
        let r0 = runner.run(&wf, &dirs(&store, "r0"));
        assert_eq!(r0.outcome(), Outcome::Unblessed, "{:?}", r0.failures());
        // A missing reason is refused.
        assert!(bless(&store, &wf, &r0, " ", false).is_err());
        bless(&store, &wf, &r0, "first references", false).unwrap();
        store.commit("cpu", &["solids"], "bless solids (cpu): first references").unwrap();
        let m: Value = serde_json::from_str(&std::fs::read_to_string(store.refs("cpu").join("solids").join("manifest.json")).unwrap()).unwrap();
        assert_eq!(m["reason"], "first references");
        assert_eq!(m["genVersion"], GEN_VERSION);
        assert!(store.refs("cpu").join("solids").join("red").join("f0003.png").is_file());
        // The rerun passes bit-exactly.
        let r1 = runner.run(&wf, &dirs(&store, "r1"));
        assert_eq!(r1.outcome(), Outcome::Pass, "{:?}", r1.failures());
        assert!(r1.checkpoints.iter().all(|c| c.exact));
        // Editing the third step (after the first checkpoint) marks only `both` STALE.
        let edited = Workflow::parse("solids", &WF.replace("#0000ff", "#00ff00")).unwrap();
        let r2 = runner.run(&edited, &dirs(&store, "r2"));
        assert_eq!(r2.checkpoints[0].outcome, Outcome::Pass);
        assert_eq!(r2.checkpoints[1].outcome, Outcome::Stale);
        assert_eq!(r2.outcome(), Outcome::Stale);
        // A pixel change without a step change fails with the frame pair written out.
        let text = std::fs::read_to_string(store.refs("cpu").join("solids").join("both").join("checkpoint.json")).unwrap();
        let mut cp: Value = serde_json::from_str(&text).unwrap();
        cp["hash"] = json!(r2.checkpoints[1].hash);
        std::fs::write(store.refs("cpu").join("solids").join("both").join("checkpoint.json"), cp.to_string()).unwrap();
        let r3 = runner.run(&edited, &dirs(&store, "r3"));
        assert_eq!(r3.checkpoints[1].outcome, Outcome::Fail, "{:?}", r3.checkpoints[1]);
        assert!(r3.dir.join("both").join("fail-f0002.png").is_file());
        // A structure failure is refused unless forced.
        let broken = Workflow::parse("solids", &WF.replace("[64, 36]", "[1, 1]")).unwrap();
        let r4 = runner.run(&broken, &dirs(&store, "r4"));
        assert!(bless(&store, &broken, &r4, "x", false).unwrap_err().contains("structure failures"));
        bless(&store, &broken, &r4, "forced on purpose", true).unwrap();
        let m: Value = serde_json::from_str(&std::fs::read_to_string(store.refs("cpu").join("solids").join("manifest.json")).unwrap()).unwrap();
        assert_eq!(m["forceStructure"], true);
        assert!(m["structureFailures"][0].as_str().is_some_and(|s| s.contains("size")));
        store.commit("cpu", &["solids"], "bless solids (cpu): forced on purpose [--force-structure]").unwrap();
        let log = store.git(&["log", "--format=%s"]).unwrap();
        assert!(log.contains("forced on purpose") && log.contains("first references"));
        // Inside cargo test a missing reference is a skip.
        let other = Workflow::parse("never-blessed", WF).unwrap();
        let r5 = runner.run(&other, &Dirs { missing_is_skip: true, ..dirs(&store, "r5") });
        assert_eq!(r5.outcome(), Outcome::Skip);
        let _ = std::fs::remove_dir_all(&store.root);
    }

    /// Review: `bless a b` where `b` has a structure failure used to rewrite `a`'s references
    /// (uncommitted) before refusing; and `bless all` stopped at a workflow outside the tier.
    #[test]
    fn a_refused_bless_writes_nothing_and_all_skips_other_tiers() {
        let store = scratch_store("bless-all");
        let good = Workflow::parse("good", WF).unwrap();
        let broken = Workflow::parse("broken", &WF.replace("[64, 36]", "[1, 1]")).unwrap();
        let runner = Runner::new();
        let e = bless_runs(&store, &[&good, &broken], &dirs(&store, "b0"), &runner, "first", false).unwrap_err();
        assert!(e.contains("broken") && e.contains("structure failures"), "{e}");
        assert!(!store.refs("cpu").join("good").exists(), "a refused bless wrote references");
        assert!(store.git(&["log", "--oneline"]).is_err(), "a refused bless committed");
        // Forced, both are written and committed together.
        let (res, lines) = bless_runs(&store, &[&good, &broken], &dirs(&store, "b1"), &runner, "forced", true).unwrap();
        assert_eq!((res.len(), lines.len()), (2, 2));
        assert!(store.refs("cpu").join("good").join("manifest.json").is_file() && store.refs("cpu").join("broken").join("manifest.json").is_file());
        assert!(store.git(&["log", "--format=%s"]).unwrap().contains("bless good, broken (cpu): forced [--force-structure]"));
        // `all` covers only the tier's workflows; a named one outside it is refused.
        let gpu = Workflow::parse("gpu-only", &WF.replacen("{\n", "{\"tiers\": [\"gpu\"],\n", 1)).unwrap();
        let all = [good.clone(), gpu];
        let names = |v: Vec<&Workflow>| v.iter().map(|w| w.name.clone()).collect::<Vec<_>>();
        assert_eq!(names(bless_selection(&all, &[], "cpu").unwrap()), ["good"]);
        let named = bless_selection(&all, &["gpu-only".to_string()], "cpu").unwrap();
        assert!(bless_runs(&store, &named, &dirs(&store, "b2"), &runner, "x", false).unwrap_err().contains("not a cpu workflow"));
        let _ = std::fs::remove_dir_all(&store.root);
    }

    /// A structure check listed in `known-failures.json` is reported, but it fails neither
    /// the run nor a bless; once it passes, it asks to be removed. Only `fails` rows of that
    /// workflow and check apply.
    #[test]
    fn a_known_structure_failure_is_reported_and_can_be_blessed() {
        let store = scratch_store("known");
        let row = |target: &str, test: &str, kind: &str| {
            format!(
                r#"{{"package":"regress","target":"{target}","test":"{test}","kind":"{kind}","reason":"on purpose","since":"2026-10-14","remove_when":"never"}}"#
            )
        };
        let known = |rows: &[String]| crate::known::load(&format!(r#"{{"entries":[{}]}}"#, rows.join(","))).unwrap();
        let broken = Workflow::parse("known-wf", &WF.replace("[64, 36]", "[1, 1]")).unwrap();
        let mut runner = Runner::new();
        // Rows of another workflow, another check, or another kind don't apply.
        runner.set_known(known(&[
            row("workflow:other", "both size", "fails"),
            row("workflow:known-wf", "red size", "fails"),
            row("workflow:known-wf", "both size", "flaky"),
        ]));
        let r = runner.run(&broken, &dirs(&store, "k0"));
        assert_eq!(r.outcome(), Outcome::Fail);
        assert!(bless(&store, &broken, &r, "x", false).is_err());
        runner.set_known(known(&[row("workflow:known-wf", "both size", "fails")]));
        let r = runner.run(&broken, &dirs(&store, "k1"));
        assert_eq!(r.outcome(), Outcome::Unblessed, "{:?}", r.failures());
        assert!(r.structure_failures().is_empty() && r.failures().is_empty());
        assert_eq!(r.known_failures().len(), 1);
        assert!(r.known_failures()[0].starts_with("both size: "), "{:?}", r.known_failures());
        let (_, lines) = bless_runs(&store, &[&broken], &dirs(&store, "k2"), &runner, "known failure blessed", false).unwrap();
        assert_eq!(lines.len(), 1);
        let m: Value = serde_json::from_str(&std::fs::read_to_string(store.refs("cpu").join("known-wf").join("manifest.json")).unwrap()).unwrap();
        assert_eq!(m["forceStructure"], false);
        assert_eq!(m["knownFailures"].as_array().map(Vec::len), Some(1));
        let r = runner.run(&broken, &dirs(&store, "k3"));
        assert_eq!(r.outcome(), Outcome::Pass, "{:?}", r.failures());
        assert!(crate::report::worst_check(&r).contains("known failure: both size"), "{}", crate::report::worst_check(&r));
        // Fixed: the row asks to be removed (the edited step makes `both` STALE, as a fix would).
        let fixed = Workflow::parse("known-wf", WF).unwrap();
        let r = runner.run(&fixed, &dirs(&store, "k4"));
        assert_eq!(r.now_passing(), ["both size"]);
        assert!(r.known_failures().is_empty());
        let _ = std::fs::remove_dir_all(&store.root);
    }

    /// Review: inside `cargo test`, a store that can't be found compared with nothing, so every
    /// checkpoint passed on its structure checks alone.
    #[test]
    fn no_store_in_cargo_test_skips_instead_of_passing() {
        let wf = Workflow::parse("no-store", WF).unwrap();
        let r = Runner::new().run(&wf, &Dirs::test_with("cpu", Err("no store here".into())));
        assert!(r.checkpoints.iter().all(|c| c.outcome == Outcome::Unblessed), "{:?}", r.checkpoints);
        assert_eq!(r.outcome(), Outcome::Skip);
        let _ = std::fs::remove_dir_all(&r.dir);
    }

    /// A `fails` row that matches no check of a workflow that ran is a notice (one for the
    /// typo, none for the row that matched), and so is a row of a workflow that doesn't exist.
    #[test]
    fn a_workflow_row_that_matches_no_check_is_a_notice() {
        let row = |target: &str, test: &str| {
            format!(r#"{{"package":"regress","target":"{target}","test":"{test}","kind":"fails","reason":"r","since":"2026-10-14","remove_when":"never"}}"#)
        };
        let known = |rows: &[String]| crate::known::load(&format!(r#"{{"entries":[{}]}}"#, rows.join(","))).unwrap();
        let broken = Workflow::parse("known-wf", &WF.replace("[64, 36]", "[1, 1]")).unwrap();
        let other = Workflow::parse("other-wf", WF).unwrap();
        let mut runner = Runner::new();
        runner.set_known(known(&[row("workflow:known-wf", "both size"), row("workflow:known-wf", "both sizee")]));
        let r = runner.run(&broken, &Dirs::scratch("unused-rows"));
        assert_eq!(r.known_failures().len(), 1, "the matching row applies");
        let all = [broken.clone(), other.clone()];
        let notices = runner.unused_rows(&all, std::slice::from_ref(&r));
        assert_eq!(notices, ["unused row (remove or fix): regress workflow:known-wf both sizee"]);
        // A workflow that wasn't run (not chosen) says nothing about its rows; one that doesn't exist does.
        runner.set_known(known(&[row("workflow:other-wf", "red size"), row("workflow:gone", "a b")]));
        assert_eq!(runner.unused_rows(&all, std::slice::from_ref(&r)), ["unused row (remove or fix): regress workflow:gone a b"]);
        // A workflow that stopped on an error didn't reach its checks: its rows aren't judged.
        let mut errored = r.clone();
        errored.name = "other-wf".into();
        errored.error = Some("step 1 failed".into());
        errored.checkpoints.clear();
        assert!(runner.unused_rows(&all, &[errored]).iter().all(|n| !n.contains("other-wf")));
    }

    /// A known failure whose detail differs from the bless manifest's is a notice
    /// (`known failure changed: <old> -> <new>`); the same detail gives none, and neither fails.
    #[test]
    fn a_known_failure_whose_detail_changed_since_the_bless_is_a_notice() {
        let store = scratch_store("known-changed");
        let row = r#"{"package":"regress","target":"workflow:known-wf","test":"both size","kind":"fails","reason":"on purpose","since":"2026-10-14","remove_when":"never"}"#;
        let mut runner = Runner::new();
        runner.set_known(crate::known::load(&format!(r#"{{"entries":[{row}]}}"#)).unwrap());
        let broken = Workflow::parse("known-wf", &WF.replace("[64, 36]", "[1, 1]")).unwrap();
        let first = runner.run(&broken, &dirs(&store, "c0"));
        assert!(first.notices.is_empty(), "no manifest yet: {:?}", first.notices);
        bless_runs(&store, &[&broken], &dirs(&store, "c1"), &runner, "blessed", false).unwrap();
        let same = runner.run(&broken, &dirs(&store, "c2"));
        assert!(same.notices.is_empty(), "same detail: {:?}", same.notices);
        assert_eq!(same.outcome(), Outcome::Pass);
        let grown = Workflow::parse("known-wf", &WF.replace("[64, 36]", "[2, 2]")).unwrap();
        let r = runner.run(&grown, &dirs(&store, "c3"));
        assert_eq!(r.notices.len(), 1, "{:?}", r.notices);
        let (old, new) = (&same.known_failures()[0], &r.known_failures()[0]);
        let (old, new) = (old.strip_prefix("both size: ").unwrap(), new.strip_prefix("both size: ").unwrap());
        assert_ne!(old, new);
        assert_eq!(r.notices[0], format!("known failure changed: both size: {old} \u{2192} {new}"));
        assert!(r.failures().is_empty(), "a changed detail is a notice, not a failure");
        let _ = std::fs::remove_dir_all(&store.root);
    }
}

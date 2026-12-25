//! `gate --changed <rev>`: the per-package check.
//!
//! The changed files (`git diff --name-only <rev>` against the working tree, plus the untracked
//! files) map to the local packages whose manifest directory is their longest prefix; the selected
//! crates are those plus every workspace member that depends on them, through normal, build and
//! dev edges (`cargo metadata --no-deps`: the local path edges are all this needs, and it reads no
//! registry crate). A change to the workspace's build inputs (root `Cargo.toml`, `Cargo.lock`,
//! `.cargo/`, `rust-toolchain*`, `xtask/`) selects the whole workspace.
//!
//! The build cache stays the full gate's: `cargo test -p A -p B` unifies features differently and
//! rebuilt 24 units (registry crates too) under new hashes for one leaf crate (measured, the
//! Written section). So the tests step runs the full gate's own `cargo test --workspace` command
//! with this exe as cargo's test `runner` ([`runner_config`]), which runs only the selected
//! packages' test binaries ([`runner_main`]), with cargo's own working directory, environment and
//! dylib `PATH`. The other steps run when their inputs changed ([`steps`]).

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::process::{Command, ExitCode};

use serde_json::Value;

use crate::proc;
use crate::testrun::{Parsed, short_package};

/// The environment variable that carries the selected packages (full names, comma-separated) to
/// [`runner_main`]. Unset: the runner runs every binary.
pub const SELECT_ENV: &str = "EFFECTCRAFT_REGRESS_SELECTED";
/// This exe's hidden subcommand cargo calls as the test runner.
pub const RUNNER_ARG: &str = "__test-runner";
/// What a step whose inputs the diff didn't touch reports.
pub const SKIP_NOTE: &str = "SKIPPED (changed mode: inputs untouched)";
const REGRESS: &str = "effectcraft-regress";

/// One local package: a workspace member, or a path dependency outside the workspace
/// (`native/nvcodec`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Local {
    pub name: String,
    /// The manifest directory relative to the workspace root, `/`-separated, lowercase.
    pub dir: String,
    pub member: bool,
}

/// The local packages and the dependency edges between them.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Graph {
    pub packages: Vec<Local>,
    /// dependency name -> the local packages that depend on it (any kind).
    pub dependents: BTreeMap<String, BTreeSet<String>>,
}

/// `path` relative to `root` (both absolute), `/`-separated and lowercase (Windows paths are
/// case-insensitive); `None` outside `root`.
fn relative(root: &str, path: &str) -> Option<String> {
    let norm = |s: &str| s.replace('\\', "/").trim_end_matches('/').to_ascii_lowercase();
    let (root, path) = (norm(root), norm(path));
    if path == root {
        return Some(String::new());
    }
    path.strip_prefix(&format!("{root}/")).map(str::to_string)
}

/// Parse `cargo metadata --format-version 1 --no-deps`.
pub fn parse_metadata(text: &str) -> Result<Graph, String> {
    let v: Value = serde_json::from_str(text).map_err(|e| format!("cargo metadata: {e}"))?;
    let root = v["workspace_root"].as_str().ok_or("cargo metadata: no `workspace_root`")?;
    let members: BTreeSet<&str> = v["workspace_members"].as_array().into_iter().flatten().filter_map(Value::as_str).collect();
    let mut g = Graph::default();
    let add = |g: &mut Graph, name: &str, dir: Option<String>, member: bool| {
        if let Some(dir) = dir
            && !g.packages.iter().any(|p| p.name == name)
        {
            g.packages.push(Local { name: name.to_string(), dir, member });
        }
    };
    let packages = v["packages"].as_array().ok_or("cargo metadata: no `packages`")?;
    for p in packages {
        let (Some(name), Some(manifest)) = (p["name"].as_str(), p["manifest_path"].as_str()) else { continue };
        let member = p["id"].as_str().is_some_and(|id| members.contains(id));
        let dir = Path::new(manifest).parent().and_then(|d| relative(root, &d.to_string_lossy()));
        add(&mut g, name, dir, member);
    }
    for p in packages {
        let Some(name) = p["name"].as_str() else { continue };
        for d in p["dependencies"].as_array().into_iter().flatten() {
            // Only path dependencies are local; a registry or git crate never changes in a diff.
            let (Some(dep), Some(path)) = (d["name"].as_str(), d["path"].as_str()) else { continue };
            add(&mut g, dep, relative(root, path), false);
            g.dependents.entry(dep.to_string()).or_default().insert(name.to_string());
        }
    }
    Ok(g)
}

/// Why a changed file selects the whole workspace (it changes how everything builds), if it does.
pub fn whole_reason(file: &str) -> Option<String> {
    let f = file.replace('\\', "/").to_ascii_lowercase();
    // `known-failures.json` judges every crate's tests: a row change for one
    // crate (ui-egui's, say) must run that crate, and the file alone would select only regress.
    let hit = f == "cargo.toml"
        || f == "cargo.lock"
        || f.starts_with(".cargo/")
        || f.starts_with("rust-toolchain")
        || f.starts_with("xtask/")
        || f == "crates/regress/known-failures.json";
    hit.then(|| format!("{file} changed"))
}

/// Directory names too common to stand alone as a reference (lottie's `"assets"` and `"fonts"`
/// JSON keys, glTF's `"extensions"`).
const GENERIC_DIRS: &[&str] = &["assets", "docs", "fonts", "extensions"];

/// The source text that would name `file` in a crate that reads or embeds
/// it from outside its own directory, so that crate is touched too:
/// - a data file inside a package `…/x/…`: `../x/` (gpu's `../../engine/tests/data/sig_looks/…`, host's
///   `../../../svg/tests/fixtures/…`, engine's `../aep/tests/fixtures`) or `.join("x")`
///   (aibridge's `.join("ml").join("testdata")`). A Rust source there is a module of its own crate;
/// - a file in a directory outside every package (`assets/`, `docs/`, `python/`, …): `parent/name"`
///   (`include_bytes!(".../assets/fonts/Inter-Regular.ttf")`, `include_str!("…/docs/agents.md")`)
///   and every ancestor directory path closing a literal (`"…/contributors"`, `.join("bridges")`);
/// - a root-level file: `../../name"` (a crate's own `"../README.md"` is not it).
///
/// A `Cargo.toml` is a manifest (the dependency edges cover it): none.
pub fn needles(g: &Graph, file: &str) -> Vec<String> {
    let f = file.replace('\\', "/");
    let lower = f.to_ascii_lowercase();
    if lower == "cargo.toml" || lower.ends_with("/cargo.toml") {
        return Vec::new();
    }
    if let Some(owner) = package_of(g, &f) {
        if lower.ends_with(".rs") {
            return Vec::new();
        }
        let name = owner.dir.rsplit('/').next().unwrap_or(&owner.dir);
        return vec![format!("../{name}/"), format!(".join(\"{name}\")")];
    }
    let comps: Vec<&str> = f.split('/').filter(|c| !c.is_empty() && *c != ".").collect();
    let Some((base, dirs)) = comps.split_last() else { return Vec::new() };
    let Some(parent) = dirs.last() else { return vec![format!("../../{base}\"")] };
    let mut out = vec![format!("{parent}/{base}\"")];
    for i in 0..dirs.len() {
        for j in 0..=i {
            let first = dirs.get(j).map(|c| c.to_ascii_lowercase()).unwrap_or_default();
            if GENERIC_DIRS.contains(&first.as_str()) {
                continue;
            }
            let s = dirs.get(j..=i).unwrap_or_default().join("/");
            out.push(format!("\"{s}\""));
            out.push(format!("/{s}\""));
        }
    }
    out
}

/// The members whose sources (`(member, text)`) contain a needle of a changed
/// file: they read or embed it, so they are touched like its owner.
pub fn referrers(g: &Graph, files: &[String], sources: &[(String, String)]) -> BTreeSet<String> {
    let needles: Vec<String> = files.iter().flat_map(|f| needles(g, f)).collect();
    if needles.is_empty() {
        return BTreeSet::new();
    }
    sources.iter().filter(|(_, text)| needles.iter().any(|n| text.contains(n.as_str()))).map(|(m, _)| m.clone()).collect()
}

/// This file: its doc comments and tests spell out needles, so it never counts as a referrer.
const SELF_SOURCE: &str = "changed.rs";

/// Every member's Rust sources (build scripts too), skipping `target`
/// directories and regress's [`SELF_SOURCE`]: what [`referrers`] searches. Read only when a
/// changed file has needles.
fn member_sources(root: &Path, g: &Graph) -> Vec<(String, String)> {
    fn walk(dir: &Path, out: &mut String, depth: u32) {
        let Ok(rd) = std::fs::read_dir(dir) else { return };
        for e in rd.flatten() {
            let p = e.path();
            let Ok(t) = e.file_type() else { continue };
            if t.is_dir() {
                if depth < 32 && e.file_name() != "target" && e.file_name() != ".git" {
                    walk(&p, out, depth + 1);
                }
            } else if p.extension().is_some_and(|x| x == "rs")
                && !(e.file_name() == SELF_SOURCE && p.parent().is_some_and(|d| d.ends_with(Path::new("regress").join("src"))))
                && let Ok(bytes) = std::fs::read(&p)
            {
                out.push_str(&String::from_utf8_lossy(&bytes));
                out.push('\n');
            }
        }
    }
    g.packages
        .iter()
        .filter(|p| p.member && !p.dir.is_empty())
        .map(|p| {
            let mut text = String::new();
            walk(&root.join(&p.dir), &mut text, 0);
            (p.name.clone(), text)
        })
        .collect()
}

/// The local package whose manifest directory is the longest prefix of `file`.
pub fn package_of<'a>(g: &'a Graph, file: &str) -> Option<&'a Local> {
    let f = file.replace('\\', "/").to_ascii_lowercase();
    g.packages.iter().filter(|p| !p.dir.is_empty() && f.starts_with(&format!("{}/", p.dir))).max_by_key(|p| p.dir.len())
}

/// What a diff selects.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Selection {
    /// Every member, and why.
    Whole(String),
    /// The selected members (full names) and the packages the diff touched directly.
    Crates { selected: BTreeSet<String>, touched: BTreeSet<String> },
}

/// The selection for `files`: the touched packages and every package that depends on them, kept
/// to the workspace members (the tests run for those).
pub fn select(g: &Graph, files: &[String]) -> Selection {
    select_with(g, files, &BTreeSet::new())
}

/// [`select`] with the [`referrers`] of the changed data files counted as touched.
pub fn select_with(g: &Graph, files: &[String], referrers: &BTreeSet<String>) -> Selection {
    if let Some(why) = files.iter().find_map(|f| whole_reason(f)) {
        return Selection::Whole(why);
    }
    let mut touched: BTreeSet<String> = files.iter().filter_map(|f| package_of(g, f)).map(|p| p.name.clone()).collect();
    touched.extend(referrers.iter().cloned());
    let mut all = touched.clone();
    let mut queue: Vec<String> = touched.iter().cloned().collect();
    while let Some(p) = queue.pop() {
        for d in g.dependents.get(&p).into_iter().flatten() {
            if all.insert(d.clone()) {
                queue.push(d.clone());
            }
        }
    }
    let selected = all.into_iter().filter(|n| g.packages.iter().any(|p| p.member && p.name == *n)).collect();
    Selection::Crates { selected, touched }
}

/// Which input-driven steps a changed run takes (`fmt` and `clippy` always run; `wasm` reports
/// its own skip).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Steps {
    /// The workspace tests for the selected crates (other than regress).
    pub tests: bool,
    /// regress's own lib tests (it is selected).
    pub own_tests: bool,
    pub cpu: bool,
    pub dx12: bool,
    pub nvcodec: bool,
    pub layers: bool,
    pub assets: bool,
}

/// The file extensions `cargo xtask assets` checks (its `ASSET_EXT`).
const ASSET_EXT: &[&str] = &[
    "png", "jpg", "jpeg", "gif", "webp", "svg", "ico", "icns", "bmp", "tif", "tiff", "heic", "avif", "exr", "ttf", "otf", "ttc", "woff", "woff2", "cube",
    "3dl", "lut", "look", "wav", "mp3", "aac", "flac", "ogg", "opus", "m4a", "aif", "aiff", "mp4", "mov", "m4v", "mkv", "webm", "avi", "mxf", "psd", "ai",
    "eps", "pdf", "prproj", "ffx", "prfpset", "mogrt", "aep",
];

/// The steps for `files` under `sel`.
/// - `dx12`: a `.wgsl` file, anything in `crates/gpu/` (every `KERNELS` family the kernel test
///   lists is in `crates/gpu/src`), or the whole workspace (a `wgpu` bump is a `Cargo.lock` change);
/// - `cpu`: `effectcraft-render`, `-effects` or `-regress` selected (regress depends on what the
///   workflows run, so a change to any of those selects it);
/// - `nvcodec`: `native/nvcodec/`; `layers`: any `Cargo.toml` (the dependency edges it checks) or
///   `xtask/` (its layer table); `assets`: an asset file, an `.attribution` sidecar,
///   `ATTRIBUTION.md` or `xtask/`.
pub fn steps(files: &[String], sel: &Selection) -> Steps {
    let lower: Vec<String> = files.iter().map(|f| f.replace('\\', "/").to_ascii_lowercase()).collect();
    let any = |p: &dyn Fn(&str) -> bool| lower.iter().any(|f| p(f));
    let (whole, selected) = match sel {
        Selection::Whole(_) => (true, BTreeSet::new()),
        Selection::Crates { selected, .. } => (false, selected.clone()),
    };
    let has = |n: &str| whole || selected.contains(n);
    let ext = |f: &str| f.rsplit_once('.').map(|(_, e)| e.to_string()).unwrap_or_default();
    Steps {
        tests: whole || selected.iter().any(|n| n != REGRESS),
        own_tests: has(REGRESS),
        cpu: has("effectcraft-render") || has("effectcraft-effects") || has(REGRESS),
        dx12: whole || any(&|f| f.ends_with(".wgsl") || f.starts_with("crates/gpu/")),
        nvcodec: any(&|f| f.starts_with("native/nvcodec/")),
        layers: any(&|f| f == "cargo.toml" || f.ends_with("/cargo.toml") || f.starts_with("xtask/")),
        assets: any(&|f| ASSET_EXT.contains(&ext(f).as_str()) || f.ends_with(".attribution") || f == "attribution.md" || f.starts_with("xtask/")),
    }
}

impl Steps {
    /// Whether the gate step `name` runs.
    pub fn runs(&self, name: &str) -> bool {
        match name {
            "tests" => self.tests || self.own_tests,
            "cpu" => self.cpu,
            "dx12" => self.dx12,
            "nvcodec" => self.nvcodec,
            "layers" => self.layers,
            "assets" => self.assets,
            _ => true,
        }
    }
}

/// A changed-mode run: the base, the files, the selection and the steps.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    pub rev: String,
    pub files: Vec<String>,
    pub selection: Selection,
    /// The workspace members (M of "N of M crates").
    pub members: BTreeSet<String>,
    pub steps: Steps,
}

impl Plan {
    pub fn new(rev: &str, files: Vec<String>, g: &Graph) -> Plan {
        Plan::with_referrers(rev, files, g, &BTreeSet::new())
    }

    /// [`Plan::new`] with the members that read or embed a changed data file ([`referrers`]).
    pub fn with_referrers(rev: &str, files: Vec<String>, g: &Graph, referrers: &BTreeSet<String>) -> Plan {
        let selection = select_with(g, &files, referrers);
        let steps = steps(&files, &selection);
        let members = g.packages.iter().filter(|p| p.member).map(|p| p.name.clone()).collect();
        Plan { rev: rev.to_string(), files, selection, members, steps }
    }

    /// The selected members (all of them for a whole-workspace change).
    pub fn selected(&self) -> BTreeSet<String> {
        match &self.selection {
            Selection::Whole(_) => self.members.clone(),
            Selection::Crates { selected, .. } => selected.clone(),
        }
    }

    /// The summary's first line: `changed mode vs <rev>: N of M crates (list)`, so a changed run's
    /// summary can never pass for a full gate's.
    pub fn headline(&self) -> String {
        let n = self.selected().len();
        let m = self.members.len();
        let list = match &self.selection {
            Selection::Whole(why) => format!("whole workspace: {why}"),
            Selection::Crates { selected, .. } if selected.is_empty() => "no crate changed".to_string(),
            Selection::Crates { selected, .. } => selected.iter().map(|s| short_package(s)).collect::<Vec<_>>().join(", "),
        };
        format!("changed mode vs {}: {n} of {m} crates ({list})", self.rev)
    }
}

/// `git diff --name-only --no-renames <rev>` (the working tree against `rev`, both sides of a
/// rename) plus the untracked files, as the clippy step collects them.
pub fn changed_files(root: &Path, rev: &str) -> Result<Vec<String>, String> {
    let git = |args: &[&str]| {
        let mut g = Command::new("git");
        g.arg("-C").arg(root).args(args);
        proc::capture(g)
    };
    git(&["rev-parse", "--verify", "--quiet", &format!("{rev}^{{commit}}")]).ok_or_else(|| format!("`{rev}` is not a commit"))?;
    let diff = git(&["diff", "--name-only", "--no-renames", "--no-ext-diff", rev]).ok_or_else(|| format!("`git diff --name-only {rev}` failed"))?;
    let untracked = git(&["ls-files", "--others", "--exclude-standard"]).ok_or("`git ls-files --others` failed")?;
    let mut files: Vec<String> = diff.lines().chain(untracked.lines()).map(str::trim).filter(|l| !l.is_empty()).map(str::to_string).collect();
    files.sort();
    files.dedup();
    Ok(files)
}

/// The plan for `rev` in this workspace.
pub fn plan(rev: &str) -> Result<Plan, String> {
    let root = proc::root();
    let files = changed_files(&root, rev)?;
    // `--offline`: the members' manifests are all this reads; it never fetches a crate.
    let md = proc::capture(proc::cargo_cmd(&["metadata", "--format-version", "1", "--no-deps", "--offline"]))
        .ok_or("`cargo metadata --no-deps --offline` failed")?;
    let g = parse_metadata(&md)?;
    let refs = if files.iter().any(|f| !needles(&g, f).is_empty()) { referrers(&g, &files, &member_sources(&root, &g)) } else { BTreeSet::new() };
    if !refs.is_empty() {
        println!("changed data files are named in the sources of: {}", refs.iter().map(|s| short_package(s)).collect::<Vec<_>>().join(", "));
    }
    Ok(Plan::with_referrers(rev, files, &g, &refs))
}

// ---------------------------------------------------------------------------------------------
// the test runner
// ---------------------------------------------------------------------------------------------

/// The `--config` value that makes `exe` cargo's test runner on this (Windows) host: cargo then
/// calls `exe __test-runner <test binary> <args>` in the package directory with its own
/// environment. A runner is not part of any unit's fingerprint (measured: the full gate's
/// `--no-run` stays fresh with it).
pub fn runner_config(exe: &Path) -> Result<String, String> {
    let s = exe.to_string_lossy();
    if s.contains('\'') {
        return Err(format!("the regress exe's path contains a quote: {s}"));
    }
    Ok(format!("target.'cfg(windows)'.runner=['{s}','{RUNNER_ARG}']"))
}

/// Whether the runner runs a binary of `package` (cargo's `CARGO_PKG_NAME`) under `selected`
/// (the [`SELECT_ENV`] value). Anything unknown runs.
pub fn runner_runs(selected: Option<&str>, package: Option<&str>) -> bool {
    match (selected, package) {
        (Some(list), Some(p)) => list.split(',').any(|s| s == p),
        _ => true,
    }
}

/// `__test-runner <exe> [args…]`: run the test binary with cargo's environment and stdio, and exit
/// with its code; a binary of a package that isn't selected only prints a line and exits 0
/// (changed mode drops those targets from the run's results).
pub fn runner_main(args: &[String]) -> ExitCode {
    let Some((exe, rest)) = args.split_first() else {
        eprintln!("usage: effectcraft-regress {RUNNER_ARG} <test binary> [args…]");
        return ExitCode::from(2);
    };
    let selected = std::env::var(SELECT_ENV).ok();
    let package = std::env::var("CARGO_PKG_NAME").ok();
    if !runner_runs(selected.as_deref(), package.as_deref()) {
        println!("changed mode: {} not selected, not run", package.unwrap_or_default());
        return ExitCode::SUCCESS;
    }
    match Command::new(exe).args(rest).status() {
        // The code as it is (libtest's 101, a crash's NTSTATUS), so cargo reports what it would.
        Ok(s) => std::process::exit(s.code().unwrap_or(1)),
        Err(e) => {
            eprintln!("{RUNNER_ARG}: could not start {exe}: {e}");
            ExitCode::from(1)
        }
    }
}

/// Keep only the selected packages' (full names) targets and tests in `p`: the binaries the runner
/// skipped (and the doc tests, which cargo runs for the whole workspace) are dropped. The passed
/// count becomes the selected tests' count.
pub fn retain_selected(p: &mut Parsed, selected: &BTreeSet<String>) {
    let short: BTreeSet<String> = selected.iter().map(|s| short_package(s)).collect();
    p.targets.retain(|t| short.contains(&t.package));
    p.aborted.retain(|t| short.contains(&t.package));
    p.causes.retain(|t, _| short.contains(&t.package));
    p.failed.retain(|id| short.contains(&id.package));
    p.passed.retain(|id| short.contains(&id.package));
    p.no_result.retain(|id| short.contains(&id.package));
    p.exes.retain(|t, _| short.contains(&t.package));
    p.results_passed = p.passed.len();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testrun::{Target, TestId};

    /// Four members and a path dependency outside the workspace: `time` (leaf), `project`
    /// (depends on time), `ui` (depends on project), `bench` (time only as a dev-dependency), and
    /// `codec` (native/codec, a dependency of ui).
    fn fixture() -> Graph {
        let pkg = |name: &str, dir: &str, deps: &[(&str, &str, Option<&str>)]| {
            let deps: Vec<Value> = deps
                .iter()
                .map(|(n, path, kind)| serde_json::json!({"name": n, "path": format!(r"C:\w s\{path}"), "kind": kind}))
                .chain([serde_json::json!({"name": "serde", "kind": null, "source": "registry+https://github.com/rust-lang/crates.io-index"})])
                .collect();
            serde_json::json!({
                "name": name,
                "id": format!("path+file:///C:/w%20s/{dir}#{name}@0.1.0"),
                "manifest_path": format!(r"C:\w s\{}\Cargo.toml", dir.replace('/', "\\")),
                "dependencies": deps,
            })
        };
        let packages = vec![
            pkg("effectcraft-time", "crates/time", &[]),
            pkg("effectcraft-project", "crates/project", &[("effectcraft-time", r"crates\time", None)]),
            pkg("effectcraft-ui", "crates/ui", &[("effectcraft-project", r"crates\project", None), ("effectcraft-codec", r"native\codec", None)]),
            pkg("effectcraft-bench", "crates/bench", &[("effectcraft-time", r"crates\time", Some("dev"))]),
        ];
        let members: Vec<Value> = packages.iter().map(|p| p["id"].clone()).collect();
        let md = serde_json::json!({"packages": packages, "workspace_members": members, "workspace_root": r"C:\w s"});
        parse_metadata(&md.to_string()).expect("fixture parses")
    }

    fn files(f: &[&str]) -> Vec<String> {
        f.iter().map(|s| s.to_string()).collect()
    }

    fn crates(s: &Selection) -> Vec<&str> {
        match s {
            Selection::Crates { selected, .. } => selected.iter().map(String::as_str).collect(),
            Selection::Whole(w) => panic!("whole workspace: {w}"),
        }
    }

    #[test]
    fn metadata_gives_the_local_packages_and_their_dependents() {
        let g = fixture();
        let dirs: Vec<(&str, &str, bool)> = g.packages.iter().map(|p| (p.name.as_str(), p.dir.as_str(), p.member)).collect();
        assert!(dirs.contains(&("effectcraft-time", "crates/time", true)), "{dirs:?}");
        assert!(dirs.contains(&("effectcraft-codec", "native/codec", false)), "a path dependency outside the workspace: {dirs:?}");
        assert_eq!(g.dependents["effectcraft-time"], BTreeSet::from(["effectcraft-bench".to_string(), "effectcraft-project".to_string()]));
        assert!(!g.dependents.contains_key("serde"), "registry crates are not local");
        assert_eq!(package_of(&g, "crates/time/src/lib.rs").map(|p| p.name.as_str()), Some("effectcraft-time"));
        assert_eq!(package_of(&g, r"Crates\Time\Cargo.toml").map(|p| p.name.as_str()), Some("effectcraft-time"), "case and separators");
        assert_eq!(package_of(&g, "crates/timeline/src/lib.rs"), None, "a prefix only at a directory boundary");
    }

    #[test]
    fn a_leaf_change_selects_one_crate() {
        let g = fixture();
        assert_eq!(crates(&select(&g, &files(&["crates/ui/src/panel.rs"]))), ["effectcraft-ui"]);
    }

    #[test]
    fn a_core_change_selects_its_dependents_through_dev_edges_too() {
        let g = fixture();
        let s = select(&g, &files(&["crates/time/src/tick.rs"]));
        assert_eq!(crates(&s), ["effectcraft-bench", "effectcraft-project", "effectcraft-time", "effectcraft-ui"]);
        let s = select(&g, &files(&["crates/project/src/lib.rs"]));
        assert_eq!(crates(&s), ["effectcraft-project", "effectcraft-ui"], "not the dependency, not the dev-dependent of time");
    }

    #[test]
    fn a_path_dependency_outside_the_workspace_selects_its_dependents_only() {
        let g = fixture();
        let s = select(&g, &files(&["native/codec/src/lib.rs"]));
        assert_eq!(crates(&s), ["effectcraft-ui"], "codec itself is not a member");
        assert!(matches!(&s, Selection::Crates { touched, .. } if touched.contains("effectcraft-codec")));
    }

    #[test]
    fn build_inputs_select_the_whole_workspace() {
        let g = fixture();
        for f in ["Cargo.lock", "Cargo.toml", ".cargo/config.toml", "rust-toolchain.toml", "xtask/src/main.rs"] {
            match select(&g, &files(&["crates/ui/src/a.rs", f])) {
                Selection::Whole(why) => assert!(why.contains(f), "{why}"),
                s => panic!("{f}: {s:?}"),
            }
        }
        let p = Plan::new("abc", files(&["Cargo.lock"]), &g);
        assert_eq!(p.selected().len(), 4);
        assert_eq!(p.headline(), "changed mode vs abc: 4 of 4 crates (whole workspace: Cargo.lock changed)");
        assert!(p.steps.tests && p.steps.dx12, "{:?}", p.steps);
    }

    #[test]
    fn a_change_in_no_crate_selects_nothing_and_says_so() {
        let g = fixture();
        let p = Plan::new("custom", files(&["docs/effects-notes.md", "README.md", "crates/time-notes.txt"]), &g);
        assert!(crates(&p.selection).is_empty());
        assert_eq!(p.headline(), "changed mode vs custom: 0 of 4 crates (no crate changed)");
        assert!(!p.steps.runs("tests") && !p.steps.runs("cpu") && !p.steps.runs("dx12"));
        assert!(p.steps.runs("fmt") && p.steps.runs("clippy") && p.steps.runs("wasm"), "fmt and clippy always; wasm skips itself");
    }

    #[test]
    fn the_headline_lists_the_selected_crates() {
        let g = fixture();
        let p = Plan::new("88761258", files(&["crates/project/src/lib.rs"]), &g);
        assert_eq!(p.headline(), "changed mode vs 88761258: 2 of 4 crates (project, ui)");
    }

    #[test]
    fn steps_run_only_when_their_inputs_changed() {
        let crates = |names: &[&str]| Selection::Crates { selected: names.iter().map(|s| s.to_string()).collect(), touched: BTreeSet::new() };
        let s = steps(&files(&["crates/time/src/a.rs"]), &crates(&["effectcraft-time"]));
        assert_eq!(s, Steps { tests: true, ..Steps::default() });
        let s = steps(&files(&["crates/gpu/src/fx_color.rs"]), &crates(&["effectcraft-gpu", "effectcraft-render", "effectcraft-regress"]));
        assert!(s.tests && s.own_tests && s.cpu && s.dx12 && !s.nvcodec && !s.layers && !s.assets, "{s:?}");
        let s = steps(&files(&["crates/effects/shaders/blur.wgsl"]), &crates(&["effectcraft-effects"]));
        assert!(s.dx12 && s.cpu && !s.own_tests, "{s:?}");
        let s = steps(&files(&["crates/regress/src/gate.rs"]), &crates(&["effectcraft-regress"]));
        assert_eq!(s, Steps { own_tests: true, cpu: true, ..Steps::default() }, "regress alone: its own tests, not the workspace's");
        assert!(s.runs("tests"));
        let s = steps(&files(&["native/nvcodec/src/lib.rs"]), &crates(&[]));
        assert!(s.nvcodec && !s.tests, "{s:?}");
        let s = steps(&files(&["crates/time/Cargo.toml"]), &crates(&["effectcraft-time"]));
        assert!(s.layers && !s.assets, "{s:?}");
        for f in ["assets/fonts/Inter.ttf", "assets/luts/a.cube.attribution", "ATTRIBUTION.md"] {
            assert!(steps(&files(&[f]), &crates(&[])).assets, "{f}");
        }
        assert!(steps(&files(&["xtask/src/main.rs"]), &Selection::Whole("x".into())).layers);
    }

    #[test]
    fn the_runner_runs_only_the_selected_packages() {
        assert!(runner_runs(Some("effectcraft-time,effectcraft-ui"), Some("effectcraft-ui")));
        assert!(!runner_runs(Some("effectcraft-time,effectcraft-ui"), Some("effectcraft-u")), "whole names only");
        assert!(!runner_runs(Some(""), Some("effectcraft-time")), "nothing selected");
        assert!(runner_runs(None, Some("effectcraft-time")), "outside changed mode everything runs");
        assert!(runner_runs(Some("effectcraft-time"), None), "an unknown package runs");
        let c = runner_config(Path::new(r"C:\a b\gate\effectcraft-regress.exe"));
        assert_eq!(c.as_deref(), Ok(r"target.'cfg(windows)'.runner=['C:\a b\gate\effectcraft-regress.exe','__test-runner']"));
        assert!(runner_config(Path::new(r"C:\it's\x.exe")).is_err());
    }

    #[test]
    fn the_results_keep_only_the_selected_packages() {
        let t = |p: &str, target: &str| Target { package: p.into(), full: format!("effectcraft-{p}"), target: target.into() };
        let id = |p: &str, n: &str| TestId { package: p.into(), target: "lib".into(), test: n.into() };
        let mut p =
            Parsed { targets: vec![t("time", "lib"), t("ui", "lib"), t("ui", "doc")], aborted: vec![t("ui", "lib")], results_passed: 9, ..Parsed::default() };
        p.passed.extend([id("time", "a"), id("time", "b"), id("ui", "c")]);
        p.failed.extend([id("ui", "(target aborted)")]);
        p.exes.insert(t("ui", "lib"), ("ui.exe".into(), String::new()));
        retain_selected(&mut p, &BTreeSet::from(["effectcraft-time".to_string()]));
        assert_eq!(p.targets, [t("time", "lib")]);
        assert!(p.aborted.is_empty() && p.failed.is_empty() && p.exes.is_empty(), "the skipped binary is not an abort");
        assert_eq!(p.results_passed, 2);
    }

    /// `known-failures.json` judges every crate's tests, so changing it runs them all
    /// (it used to select only regress, whose rows are a handful).
    #[test]
    fn the_known_failures_list_selects_the_whole_workspace() {
        let g = fixture();
        match select(&g, &files(&[r"crates\regress\known-failures.json"])) {
            Selection::Whole(why) => assert!(why.contains("known-failures.json"), "{why}"),
            s => panic!("{s:?}"),
        }
    }

    /// A data file another crate embeds or reads from outside its own directory
    /// touches that crate: `assets/fonts/…` (time's `include_bytes!` here), `docs/x.md`, a
    /// directory read (`.join("bridges")`), a fixture in another crate (`../time/…`). It used to
    /// select nothing (outside every crate) or only the owner and its dependents, so a font or doc
    /// change passed `--changed` without the crate whose test reads it.
    #[test]
    fn a_data_file_selects_the_crates_that_embed_or_read_it() {
        let g = fixture();
        let sources = vec![
            ("effectcraft-time".to_string(), r#"static F: &[u8] = include_bytes!("../../../assets/fonts/Inter-Regular.ttf");"#.to_string()),
            ("effectcraft-bench".to_string(), r#"let d = include_str!("../../../docs/agents.md"); let p = root.join("python").join("bridges");"#.to_string()),
            (
                "effectcraft-ui".to_string(),
                r#"let f = Path::new(env!("CARGO_MANIFEST_DIR")).join("../time/tests/fixtures/a.json"); let r = include_str!("../README.md");"#.to_string(),
            ),
            ("effectcraft-project".to_string(), r#"json["assets"]; json["fonts"]; // see docs/agents.md and README.md"#.to_string()),
        ];
        let refs = |f: &[&str]| referrers(&g, &files(f), &sources).into_iter().collect::<Vec<_>>();
        assert_eq!(refs(&["assets/fonts/Inter-Regular.ttf"]), ["effectcraft-time"], "not project's JSON keys");
        assert_eq!(refs(&["docs/agents.md"]), ["effectcraft-bench"], "not a comment");
        assert_eq!(refs(&["python/bridges/new.py"]), ["effectcraft-bench"], "a directory read");
        assert_eq!(refs(&["crates/time/tests/fixtures/a.json"]), ["effectcraft-ui"]);
        assert!(
            refs(&["README.md", "NOTES.md", "docs/other.md", "crates/time/src/tick.rs", "crates/ui/Cargo.toml"]).is_empty(),
            "a crate's own README, a module, a manifest"
        );
        let p =
            Plan::with_referrers("x", files(&["assets/fonts/Inter-Regular.ttf"]), &g, &referrers(&g, &files(&["assets/fonts/Inter-Regular.ttf"]), &sources));
        assert_eq!(p.headline(), "changed mode vs x: 4 of 4 crates (bench, project, time, ui)", "the referrer and its dependents");
        assert!(p.steps.assets, "and the assets step");
    }
}

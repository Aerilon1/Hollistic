//! `effectcraft-regress prune-build [--keep MSI] [--debug-cap-gb N] [--target T] [--target-dir D]`:
//! the rules of the old `prune-build-cache.ps1` (it is now a launcher for this).
//!
//! Cargo never deletes old artifacts, so `effectcraft\target` grows with every rebuild. After the
//! packaged build this command asks cargo which artifacts that build uses (a no-op build with JSON
//! output, the same flags as `packaging\windows\package.ps1`) and deletes every other hashed unit
//! from the two release caches (`target\<triple>\release` and the host's `target\release`), plus:
//! their `.fingerprint` twins, `incremental` and `examples`; `target\debug` past a cap; older MSIs,
//! the portable zip and the staging folder (`dist\release`, `target\windows-package`); and the
//! benchmark / test leftovers `target\bench`, `target\tmp`, `target\test-*`.
//!
//! The sm_75 build of the ML worker has its own target dir, `target\sm75`
//! ([`SM75_DIR`]): a second no-op build (that build's flags, [`sm75_cargo_args`] / [`sm75_env`])
//! names its units, and only its two release profile dirs are swept the same way.
//!
//! It never opens `target\gate` (the gate cache, pruned by `prune-cache`), the runtime folder or
//! the reference store: every path it deletes is built from the two release profile dirs, the
//! named leftovers and `dist\release`, and [`Sweep::remove`] refuses anything outside the target
//! dir and `dist\release`. The built programs (`effectcraft*.exe`) have no hash in their name and
//! stay. The hashed-unit rule is `prune::hashes_in` / `prune::Collector`, shared with the gate's
//! record.

use std::collections::BTreeSet;
use std::ffi::OsString;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};
use std::time::SystemTime;

use crate::proc;
use crate::prune::{self, Allowed, Collector};

pub const USAGE: &str = "usage: effectcraft-regress prune-build [--keep MSI] [--debug-cap-gb N] [--target TRIPLE] [--target-dir D]";

/// The default `target\debug` cap (`-DebugCapGB 60` of the old script).
pub const DEBUG_CAP_GB: u64 = 60;
/// The default cargo target.
pub const DEFAULT_TRIPLE: &str = "x86_64-pc-windows-msvc";
/// Fewer reported units (or hashes) than this mean cargo's output was cut short: nothing is pruned.
pub const MIN_UNITS: usize = 50;

const GB: u64 = 1 << 30;

/// The command line of `prune-build`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Args {
    pub keep: Option<PathBuf>,
    pub debug_cap_gb: u64,
    pub triple: String,
    pub target_dir: Option<PathBuf>,
    /// Set over the no-op build's defaults: `install` passes the exact values
    /// its packaged build got (the old script's prune inherited them from package.ps1's scope), so
    /// the no-op build stays a no-op across UTC midnight or with a variable package.ps1 overrides.
    pub env: Vec<(String, String)>,
}

pub fn parse(args: &[String]) -> Result<Args, String> {
    let mut a = Args { keep: None, debug_cap_gb: DEBUG_CAP_GB, triple: DEFAULT_TRIPLE.to_string(), target_dir: None, env: Vec::new() };
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        // An empty value is an error: `--keep ""` made the current dir the
        // MSI to keep, so every MSI went (the old script read an empty -Keep as "the newest").
        let mut value = |what: &str| it.next().filter(|v| !v.trim().is_empty()).cloned().ok_or_else(|| format!("{arg} needs {what}"));
        match arg.as_str() {
            "--keep" => a.keep = Some(absolute(&value("an MSI path")?)),
            "--debug-cap-gb" => {
                let v = value("a number")?;
                a.debug_cap_gb = v.parse().map_err(|_| format!("--debug-cap-gb: `{v}` is not a whole number"))?;
            }
            "--target" => a.triple = value("a target triple")?,
            "--target-dir" => a.target_dir = Some(absolute(&value("a folder")?)),
            other => return Err(format!("unknown argument `{other}`")),
        }
    }
    check_triple(&a.triple)?;
    Ok(a)
}

fn absolute(p: &str) -> PathBuf {
    let p = PathBuf::from(p);
    if p.is_absolute() { p } else { std::env::current_dir().map(|c| c.join(&p)).unwrap_or(p) }
}

/// A target triple is one folder name: letters, digits, `-`, `_` and `.` (never a path).
pub fn check_triple(t: &str) -> Result<(), String> {
    if !t.is_empty() && t != "." && t != ".." && t.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.')) {
        Ok(())
    } else {
        Err(format!("`{t}` is not a target triple"))
    }
}

// ---------------------------------------------------------------------------------------------
// the environment of the no-op build
// ---------------------------------------------------------------------------------------------

/// The static-CRT flags package.ps1 builds the target with.
pub const CRT_STATIC: &str = "-C target-feature=+crt-static";

/// `CARGO_TARGET_<TRIPLE>_RUSTFLAGS` for `triple` (`x86_64-pc-windows-msvc` → `CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_RUSTFLAGS`).
pub fn rustflags_var(triple: &str) -> String {
    format!("CARGO_TARGET_{}_RUSTFLAGS", triple.to_ascii_uppercase().replace('-', "_"))
}

/// The variables the packaged build sets, so the no-op build is really a no-op: each only when
/// `get` finds it unset or empty (the old script's rule). `sha` / `date` are `git rev-parse HEAD`
/// and today's UTC date.
pub fn build_env(get: &dyn Fn(&str) -> Option<String>, triple: &str, sha: &str, date: &str) -> Vec<(String, String)> {
    let set = |k: &str| get(k).is_some_and(|v| !v.is_empty());
    let mut out = Vec::new();
    let flags = rustflags_var(triple);
    if !set(&flags) {
        out.push((flags, CRT_STATIC.to_string()));
    }
    if !set("EFFECTCRAFT_REQUIRE_WINRES") {
        out.push(("EFFECTCRAFT_REQUIRE_WINRES".into(), "1".into()));
    }
    if !set("EFFECTCRAFT_BUILD_SHA") && !sha.is_empty() {
        out.push(("EFFECTCRAFT_BUILD_SHA".into(), sha.to_string()));
    }
    if !set("EFFECTCRAFT_BUILD_DATE") {
        out.push(("EFFECTCRAFT_BUILD_DATE".into(), date.to_string()));
    }
    // The ML worker's CUDA kernels are compiled for this compute capability (120 = RTX 50 series).
    if !set("CUDA_COMPUTE_CAP") {
        out.push(("CUDA_COMPUTE_CAP".into(), "120".into()));
    }
    out
}

/// [`build_env`] with `pinned` set over it (a pinned key replaces the default,
/// without case, as Windows reads variable names).
pub fn no_op_env(get: &dyn Fn(&str) -> Option<String>, triple: &str, sha: &str, date: &str, pinned: &[(String, String)]) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> =
        build_env(get, triple, sha, date).into_iter().filter(|(k, _)| !pinned.iter().any(|(p, _)| p.eq_ignore_ascii_case(k))).collect();
    out.extend(pinned.iter().cloned());
    out
}

/// The cargo arguments of the packaged build (`package.ps1`'s x64 invocation) with JSON messages.
pub fn cargo_args(triple: &str, json: bool) -> Vec<String> {
    let mut v: Vec<String> = [
        "build",
        "--release",
        "--locked",
        "-p",
        "effectcraft",
        "-p",
        "effectcraft-cli",
        "-p",
        "effectcraft-ml-worker",
        "--features",
        "effectcraft-ml-worker/cuda",
        "--target",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    v.push(triple.to_string());
    if json {
        v.push("--message-format=json".into());
    }
    v
}

/// The sm_75 worker build's own folder under the target dir. cudaforge (candle's
/// kernel builder) reruns candle-kernels' build script whenever `CUDA_COMPUTE_CAP` changes, and
/// everything above it rebuilds: the two builds never share a cache.
pub const SM75_DIR: &str = "sm75";
/// Its compute capability: plain `compute_75` PTX, JIT-compiled forward onto any
/// Turing-or-newer card (`120` becomes the arch-specific `compute_120a`, cc 12.0 only).
pub const SM75_CAP: &str = "75";

/// The cargo arguments of the sm_75 worker build (`install` runs it before
/// package.ps1; the prune's no-op build adds `--message-format=json`).
pub fn sm75_cargo_args(triple: &str, json: bool) -> Vec<String> {
    let mut v: Vec<String> = ["build", "--release", "--locked", "-p", "effectcraft-ml-worker", "--features", "effectcraft-ml-worker/cuda", "--target"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    v.push(triple.to_string());
    if json {
        v.push("--message-format=json".into());
    }
    v
}

/// The sm_75 build's environment: the packaged build's ([`no_op_env`] with `pinned`)
/// with `CUDA_COMPUTE_CAP=75` and `CARGO_TARGET_DIR=<target_dir>\sm75` pinned over any value the
/// environment or `pinned` holds (an inherited or stamped 120 must not reach it).
pub fn sm75_env(
    get: &dyn Fn(&str) -> Option<String>,
    triple: &str,
    sha: &str,
    date: &str,
    pinned: &[(String, String)],
    target_dir: &Path,
) -> Vec<(String, String)> {
    let mut pins: Vec<(String, String)> =
        pinned.iter().filter(|(k, _)| !k.eq_ignore_ascii_case("CUDA_COMPUTE_CAP") && !k.eq_ignore_ascii_case("CARGO_TARGET_DIR")).cloned().collect();
    pins.push(("CUDA_COMPUTE_CAP".into(), SM75_CAP.into()));
    pins.push(("CARGO_TARGET_DIR".into(), target_dir.join(SM75_DIR).to_string_lossy().into_owned()));
    no_op_env(get, triple, sha, date, &pins)
}

/// `nvcc.exe` on `path` (a `;` list), else `<cuda_path>\bin\nvcc.exe`. File lookups only.
pub fn find_nvcc(path: &str, cuda_path: Option<&str>, is_file: &dyn Fn(&Path) -> bool) -> Option<PathBuf> {
    for dir in path.split(';').filter(|d| !d.is_empty()) {
        let p = Path::new(dir.trim_matches('"')).join("nvcc.exe");
        if is_file(&p) {
            return Some(p);
        }
    }
    let p = Path::new(cuda_path.filter(|c| !c.is_empty())?).join("bin").join("nvcc.exe");
    is_file(&p).then_some(p)
}

/// `PATH` with the directory of `nvcc` first when `nvcc` came from `CUDA_PATH` (not already on it).
pub fn path_with(dir: Option<&Path>, path: &str) -> String {
    match dir {
        Some(d) if !path.split(';').any(|p| Path::new(p.trim_matches('"')) == d) => format!("{};{path}", d.display()),
        _ => path.to_string(),
    }
}

/// The `PATH` for cargo children: nvcc's directory first, found the way [`find_nvcc`] does.
fn cargo_path() -> OsString {
    let path = std::env::var("PATH").unwrap_or_default();
    let cuda = std::env::var("CUDA_PATH").ok();
    let nvcc = find_nvcc(&path, cuda.as_deref(), &|p| p.is_file());
    OsString::from(path_with(nvcc.as_deref().and_then(Path::parent), &path))
}

// ---------------------------------------------------------------------------------------------
// the sweep
// ---------------------------------------------------------------------------------------------

/// What a prune did.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Outcome {
    pub freed: u64,
    pub kept_units: usize,
    pub stale_units: usize,
    /// The lines the old script printed, in order.
    pub lines: Vec<String>,
    /// Paths that could not be deleted.
    pub errors: Vec<String>,
}

/// A directory itself, not a symlink or junction (Rust counts both as links).
fn real_dir(p: &Path) -> bool {
    std::fs::symlink_metadata(p).is_ok_and(|m| m.is_dir())
}

/// The first folder from `dir` up to (not including) `anchor` that is a link
/// (junction) or no folder: a path that reads `target\release\deps\x` through a junction can be
/// `target\gate\deps\x`, and the lexical root check alone would let it go.
fn link_on_way(anchor: &Path, dir: &Path) -> Option<PathBuf> {
    dir.ancestors().take_while(|a| a.starts_with(anchor) && *a != anchor).find(|a| !real_dir(a)).map(Path::to_path_buf)
}

/// The deleter: only paths under one of `roots` go, and only through real folders.
struct Sweep<'a> {
    /// `(root, anchor)`: a path strictly under `root` may go when every folder between `anchor`
    /// and it is a real folder. The target dir is its own anchor (`guard_target` resolved it);
    /// `dist\release`'s is the repo, so `dist` and `dist\release` must be real folders too.
    roots: [(&'a Path, &'a Path); 2],
    freed: u64,
    errors: Vec<String>,
}

impl Sweep<'_> {
    fn root_of(&self, p: &Path) -> Option<(&Path, &Path)> {
        self.roots.iter().find(|(r, _)| p.starts_with(r)).map(|(r, a)| (*r, *a))
    }

    /// Whether the entries of `dir` may be listed for deleting: it exists, lies in a root and is
    /// reached through real folders only (a link on the way is an error, the folder is skipped).
    fn walkable(&mut self, dir: &Path) -> bool {
        if !exists(dir) {
            return false;
        }
        let Some((_, anchor)) = self.root_of(dir) else {
            self.errors.push(format!("{}: outside the target and dist folders, not walked", dir.display()));
            return false;
        };
        if let Some(l) = link_on_way(anchor, dir) {
            self.errors.push(format!("{}: {} is a link (junction) or no folder, not walked", dir.display(), l.display()));
            return false;
        }
        true
    }

    /// Delete a file or a directory tree (a link only, never what it points to); its bytes count as freed.
    fn remove(&mut self, p: &Path) {
        let Ok(md) = std::fs::symlink_metadata(p) else { return };
        let Some((_, anchor)) = self.root_of(p).filter(|(r, _)| p != *r) else {
            self.errors.push(format!("{}: outside the target and dist folders, left alone", p.display()));
            return;
        };
        if let Some(l) = p.parent().and_then(|d| link_on_way(anchor, d)) {
            self.errors.push(format!("{}: {} is a link (junction) or no folder, left alone", p.display(), l.display()));
            return;
        }
        let bytes = prune::path_size(p);
        let result = if md.file_type().is_symlink() {
            std::fs::remove_dir(p).or_else(|_| std::fs::remove_file(p))
        } else if md.is_dir() {
            std::fs::remove_dir_all(p)
        } else {
            std::fs::remove_file(p).or_else(|e| {
                // A read-only file (Remove-Item -Force removed those too).
                let mut perm = md.permissions();
                #[allow(clippy::permissions_set_readonly_false)]
                perm.set_readonly(false);
                std::fs::set_permissions(p, perm).and_then(|()| std::fs::remove_file(p)).map_err(|_| e)
            })
        };
        match result {
            Ok(()) => self.freed += bytes,
            Err(e) => self.errors.push(format!("{}: {e}", p.display())),
        }
    }
}

fn entries(dir: &Path) -> Vec<(String, PathBuf)> {
    let Ok(rd) = std::fs::read_dir(dir) else { return Vec::new() };
    let mut v: Vec<(String, PathBuf)> = rd.flatten().map(|e| (e.file_name().to_string_lossy().into_owned(), e.path())).collect();
    v.sort();
    v
}

fn exists(p: &Path) -> bool {
    std::fs::symlink_metadata(p).is_ok()
}

fn first_hash(name: &str) -> Option<String> {
    prune::hashes_in(name).into_iter().next()
}

/// A path as a lowercase string, resolved when it exists (Windows compares paths without case).
fn norm(p: &Path) -> String {
    std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf()).to_string_lossy().to_lowercase()
}

/// The newest `*.msi` in `dir` (by modification time).
fn newest_msi(dir: &Path) -> Option<PathBuf> {
    entries(dir)
        .into_iter()
        .filter(|(n, p)| n.to_ascii_lowercase().ends_with(".msi") && p.is_file())
        .filter_map(|(_, p)| Some((std::fs::metadata(&p).ok()?.modified().ok()?, p)))
        .max()
        .map(|(_, p)| p)
}

/// The MSI to keep: `keep` (which must exist), else the newest in `dist`. `None` keeps no MSI.
fn keep_path(keep: Option<&Path>, dist: &Path) -> Result<Option<String>, String> {
    match keep {
        // A file: a folder (the current dir of an empty `--keep`) kept no MSI.
        Some(k) if k.is_file() => Ok(Some(norm(k))),
        Some(k) => Err(format!("--keep {} is not a file; nothing was pruned", k.display())),
        None => Ok(newest_msi(dist).map(|p| norm(&p))),
    }
}

/// Stale release artifacts under `root`: its own cache (`<triple>\release`) and the host's
/// (`release`: build scripts, proc-macros). Returns the stale hashes.
fn sweep_release(sweep: &mut Sweep, root: &Path, triple: &str, live: &BTreeSet<String>) -> BTreeSet<String> {
    let mut stale: BTreeSet<String> = BTreeSet::new();
    for profile in [root.join(triple).join("release"), root.join("release")] {
        for sub in ["deps", "build"] {
            let dir = profile.join(sub);
            if !sweep.walkable(&dir) {
                continue;
            }
            for (name, path) in entries(&dir) {
                if let Some(h) = first_hash(&name).filter(|h| !live.contains(h)) {
                    stale.insert(h);
                    sweep.remove(&path);
                }
            }
        }
        // A fingerprint can use a different hash than its outputs, so only the ones whose outputs
        // were just deleted go; the rest is left for cargo (a few KB each).
        let fp = profile.join(".fingerprint");
        let fp_entries = if sweep.walkable(&fp) { entries(&fp) } else { Vec::new() };
        for (name, path) in fp_entries {
            if first_hash(&name).is_some_and(|h| stale.contains(&h)) {
                sweep.remove(&path);
            }
        }
        for sub in ["incremental", "examples"] {
            let p = profile.join(sub);
            if exists(&p) {
                sweep.remove(&p);
            }
        }
    }
    stale
}

/// The sm_75 worker build's cache, `<target_dir>\sm75`: only its two release
/// profile dirs, by `live` (that build's units), the same rules as the main cache. A missing
/// `sm75` folder is nothing to do.
pub fn prune_sm75_tree(target_dir: &Path, triple: &str, live: &BTreeSet<String>) -> Result<Outcome, String> {
    check_triple(triple)?;
    let root = target_dir.join(SM75_DIR);
    let mut out = Outcome { kept_units: live.len(), ..Outcome::default() };
    if !exists(&root) {
        return Ok(out);
    }
    let mut sweep = Sweep { roots: [(target_dir, target_dir), (target_dir, target_dir)], freed: 0, errors: Vec::new() };
    let stale = sweep_release(&mut sweep, &root, triple, live);
    out.stale_units = stale.len();
    out.freed = sweep.freed;
    out.errors = sweep.errors;
    out.lines.push(format!("sm75: kept {} current release units, removed {} stale ones", live.len(), stale.len()));
    out.lines.push(format!("sm75: pruned {:.2} GB", out.freed as f64 / GB as f64));
    Ok(out)
}

/// Run the rules on the trees: `live` is the hashes the current packaged build uses. Pure file
/// work, no cargo: the tests drive it on temp trees.
pub fn prune_tree(repo: &Path, target_dir: &Path, triple: &str, live: &BTreeSet<String>, keep: Option<&Path>, debug_cap_bytes: u64) -> Result<Outcome, String> {
    check_triple(triple)?;
    let dist = repo.join("dist").join("release");
    let keep = keep_path(keep, &dist)?;
    let mut sweep = Sweep { roots: [(target_dir, target_dir), (&dist, repo)], freed: 0, errors: Vec::new() };
    let mut out = Outcome { kept_units: live.len(), ..Outcome::default() };

    // Stale release artifacts: the target's own cache and the host's (build scripts, proc-macros).
    let stale = sweep_release(&mut sweep, target_dir, triple, live);
    out.stale_units = stale.len();
    out.lines.push(format!("kept {} current release units, removed {} stale ones", live.len(), stale.len()));

    // The debug / test cache, past its cap.
    let debug = target_dir.join("debug");
    if exists(&debug) {
        let size = prune::path_size(&debug);
        let (gb, cap) = (size as f64 / GB as f64, debug_cap_bytes as f64 / GB as f64);
        if size > debug_cap_bytes {
            out.lines.push(format!("debug cache is {gb:.1} GB (cap {cap} GB); clearing it"));
            sweep.remove(&debug);
        } else {
            out.lines.push(format!("debug cache is {gb:.1} GB (cap {cap} GB); kept"));
        }
    }

    // Packaging leftovers: everything in dist\release but the kept MSI and install.log, the staging folder.
    let dist_entries = if sweep.walkable(&dist) { entries(&dist) } else { Vec::new() };
    for (name, path) in dist_entries {
        if keep.as_deref() != Some(norm(&path).as_str()) && !name.eq_ignore_ascii_case("install.log") {
            sweep.remove(&path);
        }
    }
    let staging = target_dir.join("windows-package");
    if exists(&staging) {
        sweep.remove(&staging);
    }

    // Test and benchmark leftovers: upstream's `cargo xtask bench` cache, the tests' scratch dirs
    // and the test-* output dirs. The gate cache (target\gate) is not among them.
    for name in ["bench", "tmp"] {
        let p = target_dir.join(name);
        if exists(&p) {
            sweep.remove(&p);
        }
    }
    for (name, path) in entries(target_dir) {
        if name.to_ascii_lowercase().starts_with("test-") && std::fs::symlink_metadata(&path).is_ok_and(|m| m.is_dir()) {
            sweep.remove(&path);
        }
    }

    out.freed = sweep.freed;
    out.errors = sweep.errors;
    out.lines.push(format!("pruned {:.2} GB", out.freed as f64 / GB as f64));
    Ok(out)
}

// ---------------------------------------------------------------------------------------------
// the no-op build and the entry points
// ---------------------------------------------------------------------------------------------

/// `Err` when cargo's reported units can't be trusted (a short or failed build).
pub fn check_reported(units: usize, col: &Collector) -> Result<(), String> {
    if let Some(why) = col.incomplete() {
        return Err(format!("{why}; refusing to prune"));
    }
    if units < MIN_UNITS {
        return Err(format!("cargo reported only {units} units ({} hashes); refusing to prune", col.hashes.len()));
    }
    Ok(())
}

/// How many `compiler-artifact` / `build-script-executed` lines `lines` hold.
pub fn count_units<'a>(lines: impl IntoIterator<Item = &'a str>) -> usize {
    lines.into_iter().filter(|l| l.starts_with(r#"{"reason":"compiler-artifact""#) || l.starts_with(r#"{"reason":"build-script-executed""#)).count()
}

/// The target dirs `prune-build` works in: `<repo>\target` and the lane targets, as `prune-cache`.
pub fn guard_target(target: &Path, allowed: &Allowed) -> Result<(), String> {
    // The sweep's root check is lexical, so the path itself must be plain.
    if target.as_os_str().is_empty() || target.components().any(|c| matches!(c, std::path::Component::ParentDir | std::path::Component::CurDir)) {
        return Err(format!("refusing `{}`: the target dir must be a plain absolute path", target.display()));
    }
    if prune::allowed_target(target, allowed) {
        Ok(())
    } else {
        Err(format!(
            "refusing {}: prune-build only works in {} or a lane target ({}\\ec-lane-*-target)",
            target.display(),
            allowed.main.display(),
            allowed.lanes_parent.display()
        ))
    }
}

fn git_head(repo: &Path) -> String {
    let mut c = Command::new("git");
    c.arg("-C").arg(repo).args(["rev-parse", "HEAD"]);
    proc::capture(c).map(|s| s.trim().to_string()).unwrap_or_default()
}

/// `yyyy-MM-dd` of `secs` seconds since 1970 (UTC), through chrono.
pub fn date_of(secs: i64) -> String {
    chrono::DateTime::from_timestamp(secs, 0).map(|t| t.format("%Y-%m-%d").to_string()).unwrap_or_default()
}

/// Today's UTC date, `yyyy-MM-dd`.
pub fn today_utc() -> String {
    date_of(SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).map_or(0, |d| d.as_secs() as i64))
}

/// Ask cargo which artifacts the packaged build uses (a no-op build) and return their hashes.
fn live_units(repo: &Path, target_dir: &Path, triple: &str, pinned: &[(String, String)]) -> Result<BTreeSet<String>, String> {
    println!("==> finding the artifacts the current build uses");
    let sha = git_head(repo);
    let env = no_op_env(&|k| std::env::var(k).ok(), triple, &sha, &today_utc(), pinned);
    live_units_of(repo, target_dir, cargo_args(triple, true), env)
}

/// The same for the sm_75 worker build (its own target dir, `CUDA_COMPUTE_CAP=75`).
fn live_sm75_units(repo: &Path, target_dir: &Path, triple: &str, pinned: &[(String, String)]) -> Result<BTreeSet<String>, String> {
    println!("==> finding the artifacts the current sm_75 worker build uses");
    let sha = git_head(repo);
    let env = sm75_env(&|k| std::env::var(k).ok(), triple, &sha, &today_utc(), pinned, target_dir);
    live_units_of(repo, &target_dir.join(SM75_DIR), sm75_cargo_args(triple, true), env)
}

/// The hashes a no-op `cargo <args>` in `target_dir` with `env` reports.
fn live_units_of(repo: &Path, target_dir: &Path, args: Vec<String>, env: Vec<(String, String)>) -> Result<BTreeSet<String>, String> {
    let mut cmd = Command::new(proc::cargo());
    cmd.args(args).current_dir(repo).env("CARGO_TARGET_DIR", target_dir).env("PATH", cargo_path());
    for (k, v) in env {
        cmd.env(k, v);
    }
    cmd.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::inherit());
    let mut child = cmd.spawn().map_err(|e| format!("cargo: {e}"))?;
    let mut col = Collector::default();
    col.begin();
    let mut units = 0;
    if let Some(out) = child.stdout.take() {
        let mut reader = BufReader::new(out);
        let mut buf = Vec::new();
        loop {
            buf.clear();
            match reader.read_until(b'\n', &mut buf) {
                Ok(0) | Err(_) => break,
                Ok(_) => {
                    let line = String::from_utf8_lossy(&buf);
                    let line = line.trim_end_matches(['\r', '\n']);
                    units += count_units([line]);
                    col.line(line);
                }
            }
        }
    }
    let status = child.wait().map_err(|e| format!("cargo: {e}"))?;
    if !status.success() {
        return Err(format!("cargo build failed with exit code {}; nothing was pruned", status.code().map_or("?".to_string(), |c| c.to_string())));
    }
    check_reported(units, &col)?;
    Ok(col.hashes)
}

/// The whole command on the real trees: refuse a foreign target dir, run the no-op build, prune.
pub fn prune_build(a: &Args) -> Result<Outcome, String> {
    let repo = proc::root();
    let target = a.target_dir.clone().unwrap_or_else(prune::default_target_dir);
    guard_target(&target, &Allowed::here())?;
    let live = live_units(&repo, &target, &a.triple, &a.env)?;
    let mut out = prune_tree(&repo, &target, &a.triple, &live, a.keep.as_deref(), a.debug_cap_gb.saturating_mul(GB))?;
    // The sm_75 worker build's cache, when there is one.
    if real_dir(&target.join(SM75_DIR)) {
        let live = live_sm75_units(&repo, &target, &a.triple, &a.env)?;
        let sm75 = prune_sm75_tree(&target, &a.triple, &live)?;
        out.freed += sm75.freed;
        out.lines.extend(sm75.lines);
        out.errors.extend(sm75.errors);
    }
    for l in &out.lines {
        println!("{l}");
    }
    for e in &out.errors {
        eprintln!("could not delete {e}");
    }
    if out.errors.is_empty() { Ok(out) } else { Err(format!("{} entries could not be deleted", out.errors.len())) }
}

/// `prune-build …`.
pub fn prune_build_cmd(args: &[String]) -> ExitCode {
    let a = match parse(args) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("prune-build: {e}");
            eprintln!("{USAGE}");
            return ExitCode::from(2);
        }
    };
    match prune_build(&a) {
        Ok(_) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("prune-build: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    const LIVE1: &str = "0123456789abcdef";
    const STALE1: &str = "fedcba9876543210";
    const STALE2: &str = "00000000000000aa";
    const FP_ONLY: &str = "1111111111111111";

    fn tmp(name: &str) -> crate::refs::Scratch {
        crate::refs::Scratch::new(&format!("prune-build-{name}"))
    }

    fn put(p: &Path, bytes: usize) {
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, vec![1u8; bytes]).unwrap();
    }

    fn live() -> BTreeSet<String> {
        let mut s: BTreeSet<String> = (0..MIN_UNITS as u64).map(|i| format!("{:016x}", 0xa000_0000_0000_0000u64 + i)).collect();
        s.insert(LIVE1.to_string());
        s
    }

    /// A project folder: `effectcraft\{target,dist}`, with sibling folders the prune must never touch.
    struct Tree {
        project: PathBuf,
        // Removes the folder when the test ends.
        _guard: crate::refs::Scratch,
        repo: PathBuf,
        target: PathBuf,
    }

    fn tree(name: &str) -> Tree {
        let guard = tmp(name);
        let project = guard.to_path_buf();
        let repo = project.join("effectcraft");
        let target = repo.join("target");
        let t = DEFAULT_TRIPLE;
        for profile in [target.join(t).join("release"), target.join("release")] {
            put(&profile.join("deps").join(format!("libfoo-{LIVE1}.rlib")), 10);
            put(&profile.join("deps").join(format!("libfoo-{STALE1}.rlib")), 100);
            put(&profile.join("deps").join(format!("foo-{STALE2}.exe")), 100);
            put(&profile.join("deps").join("notahash.txt"), 5);
            put(&profile.join("build").join(format!("bar-{LIVE1}")).join("out").join("x.bin"), 10);
            put(&profile.join("build").join(format!("bar-{STALE1}")).join("out").join("x.bin"), 50);
            put(&profile.join(".fingerprint").join(format!("foo-{STALE1}")).join("lib-foo"), 3);
            put(&profile.join(".fingerprint").join(format!("foo-{LIVE1}")).join("lib-foo"), 3);
            put(&profile.join(".fingerprint").join(format!("foo-{FP_ONLY}")).join("lib-foo"), 3);
            put(&profile.join("incremental").join("foo-xyz").join("s-1").join("dep-graph.bin"), 200);
            put(&profile.join("examples").join("e.txt"), 1);
        }
        put(&target.join(t).join("release").join("effectcraft.exe"), 1000);
        put(&target.join(t).join("release").join("effectcraft-ml-worker.exe"), 1000);
        // Folders the prune must not touch.
        put(&target.join("gate").join("deps").join(format!("libfoo-{STALE1}.rlib")), 100);
        put(&target.join("gate").join("incremental").join("a").join("b"), 100);
        put(&target.join("regress").join("note.txt"), 1);
        put(&project.join("runtime").join("python").join("python.exe"), 10);
        put(&project.join("regression").join("refs").join("cpu").join("w").join("manifest.json"), 10);
        Tree { project, repo, target, _guard: guard }
    }

    fn dist(t: &Tree) -> PathBuf {
        t.repo.join("dist").join("release")
    }

    fn age(p: &Path, secs_ago: u64) {
        let f = std::fs::File::options().write(true).open(p).unwrap();
        f.set_modified(SystemTime::now() - Duration::from_secs(secs_ago)).unwrap();
    }

    #[test]
    fn stale_units_go_and_the_current_builds_stay() {
        let t = tree("stale");
        let out = prune_tree(&t.repo, &t.target, DEFAULT_TRIPLE, &live(), None, 60 * GB).unwrap();
        for profile in [t.target.join(DEFAULT_TRIPLE).join("release"), t.target.join("release")] {
            assert!(profile.join("deps").join(format!("libfoo-{LIVE1}.rlib")).exists());
            assert!(!profile.join("deps").join(format!("libfoo-{STALE1}.rlib")).exists());
            assert!(!profile.join("deps").join(format!("foo-{STALE2}.exe")).exists());
            assert!(profile.join("deps").join("notahash.txt").exists(), "an unhashed name is never pruned");
            assert!(profile.join("build").join(format!("bar-{LIVE1}")).exists());
            assert!(!profile.join("build").join(format!("bar-{STALE1}")).exists(), "a stale build dir goes whole");
            assert!(!profile.join(".fingerprint").join(format!("foo-{STALE1}")).exists(), "the twin of a deleted unit goes");
            assert!(profile.join(".fingerprint").join(format!("foo-{LIVE1}")).exists());
            assert!(profile.join(".fingerprint").join(format!("foo-{FP_ONLY}")).exists(), "a fingerprint whose outputs weren't deleted stays");
            assert!(!profile.join("incremental").exists() && !profile.join("examples").exists());
        }
        // The built programs have no hash in their name.
        assert!(t.target.join(DEFAULT_TRIPLE).join("release").join("effectcraft.exe").exists());
        assert!(t.target.join(DEFAULT_TRIPLE).join("release").join("effectcraft-ml-worker.exe").exists());
        assert_eq!(out.stale_units, 2);
        assert_eq!(out.lines[0], format!("kept {} current release units, removed 2 stale ones", live().len()));
        assert!(out.errors.is_empty());
        // 2 caches x (100 + 100 + 50 + 3 + 200 + 1) bytes.
        assert_eq!(out.freed, 2 * 454);
    }

    #[test]
    fn the_gate_cache_the_runtime_and_the_references_are_never_touched() {
        let t = tree("protected");
        let before = |p: &Path| prune::path_size(p);
        let sizes =
            [before(&t.target.join("gate")), before(&t.target.join("regress")), before(&t.project.join("runtime")), before(&t.project.join("regression"))];
        // Even a debug cap of 0 and a stale unit with the gate's hash name leave them alone.
        prune_tree(&t.repo, &t.target, DEFAULT_TRIPLE, &live(), None, 0).unwrap();
        let after =
            [before(&t.target.join("gate")), before(&t.target.join("regress")), before(&t.project.join("runtime")), before(&t.project.join("regression"))];
        assert_eq!(sizes, after);
        assert!(t.target.join("gate").join("deps").join(format!("libfoo-{STALE1}.rlib")).exists());
        assert!(t.project.join("regression").join("refs").join("cpu").join("w").join("manifest.json").exists());
        assert!(t.project.join("runtime").join("python").join("python.exe").exists());
    }

    #[test]
    fn the_debug_cache_goes_only_past_its_cap() {
        let t = tree("debug");
        put(&t.target.join("debug").join("deps").join("x.bin"), 4096);
        let out = prune_tree(&t.repo, &t.target, DEFAULT_TRIPLE, &live(), None, 4096).unwrap();
        assert!(t.target.join("debug").exists(), "at the cap is not past it");
        assert!(out.lines[1].starts_with("debug cache is 0.0 GB (cap ") && out.lines[1].ends_with("; kept"), "{:?}", out.lines);
        let out = prune_tree(&t.repo, &t.target, DEFAULT_TRIPLE, &live(), None, 4095).unwrap();
        assert!(!t.target.join("debug").exists());
        assert!(out.lines[1].ends_with("clearing it"), "{:?}", out.lines);
        // No debug folder: no line at all.
        let out = prune_tree(&t.repo, &t.target, DEFAULT_TRIPLE, &live(), None, 0).unwrap();
        assert_eq!(out.lines.len(), 2);
    }

    #[test]
    fn packaging_and_test_leftovers_go_the_newest_msi_and_the_log_stay() {
        let t = tree("leftovers");
        let d = dist(&t);
        put(&d.join("effectcraft-0.16.0-windows-x64.msi"), 30);
        put(&d.join("effectcraft-0.15.0-windows-x64.msi"), 30);
        put(&d.join("effectcraft-0.16.0-windows-x64-portable.zip"), 30);
        put(&d.join("install.log"), 5);
        put(&d.join("last-build.json"), 5);
        age(&d.join("effectcraft-0.15.0-windows-x64.msi"), 3600);
        put(&t.target.join("windows-package").join("x64").join("effectcraft.exe"), 30);
        for n in ["bench", "tmp", "test-out", "TEST-two"] {
            put(&t.target.join(n).join("f"), 7);
        }
        put(&t.target.join("test-notes.txt"), 7);
        prune_tree(&t.repo, &t.target, DEFAULT_TRIPLE, &live(), None, 60 * GB).unwrap();
        assert!(d.join("effectcraft-0.16.0-windows-x64.msi").exists(), "the newest MSI is kept");
        assert!(d.join("install.log").exists());
        for gone in ["effectcraft-0.15.0-windows-x64.msi", "effectcraft-0.16.0-windows-x64-portable.zip", "last-build.json"] {
            assert!(!d.join(gone).exists(), "{gone}");
        }
        assert!(!t.target.join("windows-package").exists());
        for n in ["bench", "tmp", "test-out", "TEST-two"] {
            assert!(!t.target.join(n).exists(), "{n}");
        }
        assert!(t.target.join("test-notes.txt").exists(), "only test-* folders go");
    }

    #[test]
    fn keep_names_the_msi_to_keep_and_a_missing_one_prunes_nothing() {
        let t = tree("keep");
        let d = dist(&t);
        put(&d.join("effectcraft-0.16.0-windows-x64.msi"), 30);
        put(&d.join("effectcraft-0.15.0-windows-x64.msi"), 30);
        age(&d.join("effectcraft-0.15.0-windows-x64.msi"), 3600);
        let before = prune::path_size(&t.target);
        let err = prune_tree(&t.repo, &t.target, DEFAULT_TRIPLE, &live(), Some(&d.join("nope.msi")), 60 * GB).unwrap_err();
        assert!(err.contains("nothing was pruned"), "{err}");
        assert_eq!(prune::path_size(&t.target), before);
        assert!(d.join("effectcraft-0.15.0-windows-x64.msi").exists());
        prune_tree(&t.repo, &t.target, DEFAULT_TRIPLE, &live(), Some(&d.join("effectcraft-0.15.0-windows-x64.msi")), 60 * GB).unwrap();
        assert!(d.join("effectcraft-0.15.0-windows-x64.msi").exists());
        assert!(!d.join("effectcraft-0.16.0-windows-x64.msi").exists());
    }

    #[test]
    fn a_folder_that_is_not_there_is_not_an_error() {
        let project = tmp("empty");
        let repo = project.join("effectcraft");
        std::fs::create_dir_all(repo.join("target")).unwrap();
        let out = prune_tree(&repo, &repo.join("target"), DEFAULT_TRIPLE, &live(), None, 60 * GB).unwrap();
        assert_eq!(out.freed, 0);
        assert_eq!(out.lines.len(), 2);
        assert!(out.lines[1].starts_with("pruned 0.00 GB"));
    }

    #[test]
    fn the_sweep_refuses_a_path_outside_its_roots() {
        let t = tree("outside");
        let d = dist(&t);
        let mut s = Sweep { roots: [(&t.target, &t.target), (&d, &t.repo)], freed: 0, errors: Vec::new() };
        s.remove(&t.project.join("runtime").join("python").join("python.exe"));
        s.remove(&t.target);
        // `..` in a path built from a root: refused by the target guard
        // before any sweep; here the lexical check alone, which must not be the only line.
        assert!(guard_target(&t.target.join("gate").join(".."), &Allowed { main: t.target.clone(), lanes_parent: t.project.clone() }).is_err());
        assert_eq!(s.errors.len(), 2, "{:?}", s.errors);
        assert_eq!(s.freed, 0);
        assert!(t.project.join("runtime").join("python").join("python.exe").exists());
        assert!(t.target.exists());
    }

    /// An empty `--keep` / `--target-dir` is an error (an empty `--keep` was
    /// the current dir, which kept no MSI and so deleted all of them), a `--keep` folder prunes
    /// nothing, and a target dir with `..` or `.` is refused even when it resolves to the main one.
    #[test]
    fn empty_values_a_folder_keep_and_dotted_target_dirs_are_refused() {
        let s = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        for bad in [&["--keep", ""][..], &["--keep", " "], &["--target-dir", ""], &["--debug-cap-gb", ""]] {
            assert!(parse(&s(bad)).is_err(), "{bad:?}");
        }
        assert!(parse(&[]).unwrap().env.is_empty());
        let t = tree("keep-dir");
        let d = dist(&t);
        put(&d.join("effectcraft-0.16.0-windows-x64.msi"), 30);
        let before = prune::path_size(&t.target);
        let err = prune_tree(&t.repo, &t.target, DEFAULT_TRIPLE, &live(), Some(&d), 60 * GB).unwrap_err();
        assert!(err.contains("not a file") && err.contains("nothing was pruned"), "{err}");
        assert!(d.join("effectcraft-0.16.0-windows-x64.msi").exists());
        assert_eq!(prune::path_size(&t.target), before);
        let allowed = Allowed { main: t.target.clone(), lanes_parent: t.project.clone() };
        assert!(guard_target(&t.target, &allowed).is_ok());
        for bad in [t.target.join("gate").join(".."), t.repo.join("..").join("effectcraft").join("target"), PathBuf::new()] {
            assert!(guard_target(&bad, &allowed).unwrap_err().contains("plain absolute path"), "{}", bad.display());
        }
    }

    /// A directory junction `link` → `to` (no admin rights needed); `false` when `mklink` fails.
    #[cfg(windows)]
    fn junction(link: &Path, to: &Path) -> bool {
        let ok = Command::new("cmd").arg("/C").arg("mklink").arg("/J").arg(link).arg(to).output().is_ok_and(|o| o.status.success());
        ok && std::fs::symlink_metadata(link).is_ok_and(|m| m.file_type().is_symlink())
    }

    /// A junction anywhere in the target tree never lets the prune reach what
    /// it points at: `target\release` → `target\gate` and the triple's `deps` → a sibling folder are
    /// not walked (an error each), `target\tmp`, a `dist\release` entry and the whole `target\debug`
    /// lose only the link, and a junction named like a lane target that points at `runtime\` is
    /// refused by the target guard.
    #[cfg(windows)]
    #[test]
    fn no_junction_lets_the_prune_reach_the_gate_cache_the_runtime_or_a_sibling() {
        let t = tree("junction");
        let victim = t.project.join("victim-deps");
        put(&victim.join(format!("libbar-{STALE2}.rlib")), 9);
        // `target\release` is a junction to the gate cache.
        std::fs::remove_dir_all(t.target.join("release")).unwrap();
        if !junction(&t.target.join("release"), &t.target.join("gate")) {
            eprintln!("skipped: mklink /J failed");
            return;
        }
        let triple_deps = t.target.join(DEFAULT_TRIPLE).join("release").join("deps");
        std::fs::remove_dir_all(&triple_deps).unwrap();
        assert!(junction(&triple_deps, &victim));
        assert!(junction(&t.target.join("tmp"), &t.project.join("runtime")));
        put(&t.target.join("debug").join("x.bin"), 10);
        assert!(junction(&t.target.join("debug").join("into-runtime"), &t.project.join("runtime")));
        std::fs::create_dir_all(dist(&t)).unwrap();
        assert!(junction(&dist(&t).join("into-runtime"), &t.project.join("runtime")));
        let gate_before = prune::path_size(&t.target.join("gate"));

        let out = prune_tree(&t.repo, &t.target, DEFAULT_TRIPLE, &live(), None, 0).unwrap();

        assert!(out.errors.iter().any(|e| e.contains("link")), "{:?}", out.errors);
        assert_eq!(prune::path_size(&t.target.join("gate")), gate_before, "the gate cache, through target\\release");
        assert!(t.target.join("gate").join("deps").join(format!("libfoo-{STALE1}.rlib")).is_file());
        assert!(t.target.join("gate").join("incremental").join("a").join("b").is_file());
        assert!(victim.join(format!("libbar-{STALE2}.rlib")).is_file(), "the sibling, through the triple's deps");
        assert!(t.project.join("runtime").join("python").join("python.exe").is_file());
        assert!(!exists(&t.target.join("tmp")) && !exists(&t.target.join("debug")) && !exists(&dist(&t).join("into-runtime")), "only the links went");
        // The triple's own build dir (a real folder) was still pruned.
        assert!(!t.target.join(DEFAULT_TRIPLE).join("release").join("build").join(format!("bar-{STALE1}")).exists());
        std::fs::remove_dir(t.target.join("release")).unwrap();
        std::fs::remove_dir(&triple_deps).unwrap();

        // A lane-named junction to the runtime folder is no lane target.
        let lane = t.project.join("ec-lane-j-target");
        assert!(junction(&lane, &t.project.join("runtime")));
        let allowed = Allowed { main: t.target.clone(), lanes_parent: t.project.clone() };
        assert!(guard_target(&lane, &allowed).is_err());
        std::fs::remove_dir(&lane).unwrap();
        let real_lane = t.project.join("ec-lane-k-target");
        std::fs::create_dir_all(&real_lane).unwrap();
        assert!(guard_target(&real_lane, &allowed).is_ok());
        let _ = std::fs::remove_dir_all(&t.project);
    }

    /// The values `install` pins (its packaged build's) win over the no-op
    /// build's own defaults and over the environment, without case.
    #[test]
    fn the_no_op_build_gets_the_pinned_values_of_the_packaged_build() {
        let env_has = |k: &str| match k {
            "EFFECTCRAFT_REQUIRE_WINRES" => Some("0".to_string()),
            _ => None,
        };
        let pinned = [("effectcraft_build_date".to_string(), "2026-10-31".to_string()), ("EFFECTCRAFT_REQUIRE_WINRES".to_string(), "1".to_string())];
        let env = no_op_env(&env_has, DEFAULT_TRIPLE, "abc", "2026-11-01", &pinned);
        let get = |k: &str| env.iter().filter(|(n, _)| n.eq_ignore_ascii_case(k)).map(|(_, v)| v.as_str()).collect::<Vec<_>>();
        assert_eq!(get("EFFECTCRAFT_BUILD_DATE"), ["2026-10-31"], "one value, the pinned one");
        assert_eq!(get("EFFECTCRAFT_REQUIRE_WINRES"), ["1"]);
        assert_eq!(get("EFFECTCRAFT_BUILD_SHA"), ["abc"]);
        assert_eq!(get(&rustflags_var(DEFAULT_TRIPLE)), [CRT_STATIC]);
        assert_eq!(no_op_env(&|_| None, DEFAULT_TRIPLE, "abc", "d", &[]), build_env(&|_| None, DEFAULT_TRIPLE, "abc", "d"));
    }

    #[test]
    fn a_target_dir_other_than_the_main_one_or_a_lane_s_is_refused() {
        let project = tmp("guard");
        let repo = project.join("effectcraft");
        let allowed = Allowed { main: repo.join("target"), lanes_parent: project.to_path_buf() };
        for d in [repo.join("target"), project.join("ec-lane-f-target")] {
            std::fs::create_dir_all(&d).unwrap();
            assert!(guard_target(&d, &allowed).is_ok(), "{}", d.display());
        }
        for d in [project.join("regression"), project.join("runtime"), project.join("somewhere"), repo.join("target").join("gate")] {
            std::fs::create_dir_all(&d).unwrap();
            assert!(guard_target(&d, &allowed).is_err(), "{}", d.display());
        }
        assert!(guard_target(&project.join("missing"), &allowed).is_err());
    }

    #[test]
    fn a_short_cargo_report_refuses_to_prune() {
        let mut col = Collector::default();
        col.begin();
        assert!(check_reported(0, &col).is_err());
        let line =
            |i: u64| format!(r#"{{"reason":"compiler-artifact","filenames":["C:\\t\\release\\deps\\libfoo-{:016x}.rlib"],"executable":null}}"#, 0xb000 + i);
        let lines: Vec<String> = (0..60).map(line).collect();
        for l in &lines {
            col.line(l);
        }
        assert_eq!(count_units(lines.iter().map(String::as_str)), 60);
        assert!(check_reported(60, &col).unwrap_err().contains("did not finish"), "no build-finished line yet");
        col.line(r#"{"reason":"build-finished","success":true}"#);
        assert!(check_reported(60, &col).is_ok());
        assert!(check_reported(10, &col).unwrap_err().contains("only 10 units"));
        assert_eq!(count_units(["   Compiling x", r#"{"reason":"compiler-message"}"#, r#"{"reason":"build-script-executed","out_dir":"x"}"#]), 1);
    }

    #[test]
    fn the_no_op_build_runs_with_the_packaged_builds_flags() {
        let none = |_: &str| None;
        let env = build_env(&none, DEFAULT_TRIPLE, "abc123", "2026-10-31");
        let get = |k: &str| env.iter().find(|(n, _)| n == k).map(|(_, v)| v.as_str());
        assert_eq!(get("CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_RUSTFLAGS"), Some("-C target-feature=+crt-static"));
        assert_eq!(get("EFFECTCRAFT_REQUIRE_WINRES"), Some("1"));
        assert_eq!(get("EFFECTCRAFT_BUILD_SHA"), Some("abc123"));
        assert_eq!(get("EFFECTCRAFT_BUILD_DATE"), Some("2026-10-31"));
        assert_eq!(get("CUDA_COMPUTE_CAP"), Some("120"));
        // A value the caller already set (or an empty one: unset, as in the script) is respected.
        let set = |k: &str| match k {
            "CUDA_COMPUTE_CAP" => Some("89".to_string()),
            "EFFECTCRAFT_BUILD_DATE" => Some(String::new()),
            "EFFECTCRAFT_BUILD_SHA" => Some("fff".to_string()),
            _ => None,
        };
        let env = build_env(&set, DEFAULT_TRIPLE, "abc123", "2026-10-31");
        let get = |k: &str| env.iter().find(|(n, _)| n == k).map(|(_, v)| v.as_str());
        assert_eq!(get("CUDA_COMPUTE_CAP"), None);
        assert_eq!(get("EFFECTCRAFT_BUILD_SHA"), None);
        assert_eq!(get("EFFECTCRAFT_BUILD_DATE"), Some("2026-10-31"));
        assert_eq!(
            cargo_args(DEFAULT_TRIPLE, true).join(" "),
            "build --release --locked -p effectcraft -p effectcraft-cli -p effectcraft-ml-worker --features effectcraft-ml-worker/cuda --target x86_64-pc-windows-msvc --message-format=json"
        );
        assert!(!cargo_args(DEFAULT_TRIPLE, false).contains(&"--message-format=json".to_string()));
    }

    #[test]
    fn the_build_date_is_the_utc_day() {
        assert_eq!(date_of(0), "1970-01-01");
        assert_eq!(date_of(1_793_491_199), "2026-10-31");
        assert_eq!(date_of(1_793_491_200), "2026-11-01");
    }

    #[test]
    fn arguments_are_parsed_and_a_triple_is_one_folder_name() {
        let s = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let a = parse(&[]).unwrap();
        assert_eq!((a.debug_cap_gb, a.triple.as_str(), a.keep.is_none(), a.target_dir.is_none()), (60, DEFAULT_TRIPLE, true, true));
        let a = parse(&s(&["--keep", r"C:\x\a.msi", "--debug-cap-gb", "5", "--target", "aarch64-pc-windows-msvc", "--target-dir", r"C:\t"])).unwrap();
        assert_eq!(
            (a.keep, a.debug_cap_gb, a.triple, a.target_dir),
            (Some(PathBuf::from(r"C:\x\a.msi")), 5, "aarch64-pc-windows-msvc".to_string(), Some(PathBuf::from(r"C:\t")))
        );
        assert!(parse(&s(&["--bogus"])).is_err());
        assert!(parse(&s(&["--keep"])).is_err());
        assert!(parse(&s(&["--debug-cap-gb", "many"])).is_err());
        for bad in ["..", ".", "", r"..\gate", "a/b", "a b"] {
            assert!(parse(&s(&["--target", bad])).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn nvcc_is_found_on_path_or_under_cuda_path() {
        let on = |files: &'static [&'static str]| move |p: &Path| files.iter().any(|f| Path::new(f) == p);
        let found = find_nvcc(r"C:\a;C:\cuda\bin;C:\b", Some(r"C:\other"), &on(&[r"C:\cuda\bin\nvcc.exe"]));
        assert_eq!(found, Some(PathBuf::from(r"C:\cuda\bin\nvcc.exe")));
        let found = find_nvcc(r"C:\a;;C:\b", Some(r"C:\cuda"), &on(&[r"C:\cuda\bin\nvcc.exe"]));
        assert_eq!(found, Some(PathBuf::from(r"C:\cuda\bin\nvcc.exe")), "CUDA_PATH is the fallback");
        assert_eq!(find_nvcc(r"C:\a", None, &on(&[])), None);
        assert_eq!(find_nvcc(r"C:\a", Some(""), &on(&[r"\bin\nvcc.exe"])), None);
        assert_eq!(path_with(Some(Path::new(r"C:\cuda\bin")), r"C:\a"), r"C:\cuda\bin;C:\a");
        assert_eq!(path_with(Some(Path::new(r"C:\cuda\bin")), r"C:\a;C:\cuda\bin"), r"C:\a;C:\cuda\bin", "already on PATH");
        assert_eq!(path_with(None, r"C:\a"), r"C:\a");
    }

    /// The sm_75 worker build's cache: its stale units go by its own live set, the
    /// rest of `sm75` and the main caches stay; the main prune never enters `sm75`.
    #[test]
    fn the_sm75_cache_is_pruned_by_its_own_build_and_nothing_else() {
        let t = tree("sm75");
        let sm75 = t.target.join(SM75_DIR);
        let t3 = DEFAULT_TRIPLE;
        const SM_LIVE: &str = "5555555555555555";
        for profile in [sm75.join(t3).join("release"), sm75.join("release")] {
            put(&profile.join("deps").join(format!("libcandle-{SM_LIVE}.rlib")), 10);
            put(&profile.join("deps").join(format!("libcandle-{STALE1}.rlib")), 100);
            put(&profile.join("build").join(format!("candle-kernels-{STALE2}")).join("out").join("affine.ptx"), 50);
            put(&profile.join(".fingerprint").join(format!("candle-{STALE1}")).join("lib"), 3);
            put(&profile.join("incremental").join("x").join("y"), 7);
        }
        put(&sm75.join(t3).join("release").join("effectcraft-ml-worker.exe"), 1000);
        put(&sm75.join("debug").join("deps").join(format!("libz-{STALE1}.rlib")), 100);
        // The main prune leaves sm75 alone (even its stale-looking units).
        let main = prune_tree(&t.repo, &t.target, DEFAULT_TRIPLE, &live(), None, 0).unwrap();
        assert!(main.errors.is_empty());
        assert!(sm75.join(t3).join("release").join("deps").join(format!("libcandle-{STALE1}.rlib")).exists());
        // The sm75 prune: by its own live set.
        let sm_live: BTreeSet<String> = [SM_LIVE.to_string()].into();
        let out = prune_sm75_tree(&t.target, DEFAULT_TRIPLE, &sm_live).unwrap();
        for profile in [sm75.join(t3).join("release"), sm75.join("release")] {
            assert!(profile.join("deps").join(format!("libcandle-{SM_LIVE}.rlib")).exists());
            assert!(!profile.join("deps").join(format!("libcandle-{STALE1}.rlib")).exists());
            assert!(!profile.join("build").join(format!("candle-kernels-{STALE2}")).exists());
            assert!(!profile.join(".fingerprint").join(format!("candle-{STALE1}")).exists());
            assert!(!profile.join("incremental").exists());
        }
        assert!(sm75.join(t3).join("release").join("effectcraft-ml-worker.exe").exists(), "the built worker stays");
        assert!(sm75.join("debug").join("deps").join(format!("libz-{STALE1}.rlib")).exists(), "only the release dirs are swept");
        // The main caches' live units are untouched by the sm75 prune.
        assert!(t.target.join(t3).join("release").join("deps").join(format!("libfoo-{LIVE1}.rlib")).exists());
        assert_eq!(out.stale_units, 2);
        assert_eq!(out.lines[0], "sm75: kept 1 current release units, removed 2 stale ones");
        assert_eq!(out.freed, 2 * (100 + 50 + 3 + 7));
        assert!(out.errors.is_empty());
        // No sm75 folder: nothing to do.
        let bare = tree("sm75-none");
        let none = prune_sm75_tree(&bare.target, DEFAULT_TRIPLE, &sm_live).unwrap();
        assert_eq!((none.freed, none.stale_units, none.lines.len()), (0, 0, 0));
        assert!(prune_sm75_tree(&bare.target, "../x", &sm_live).is_err());
    }

    /// The sm_75 build: the worker alone, its own target dir and compute capability
    /// 75 whatever the environment or the packaged build's stamp says; the rest as packaged.
    #[test]
    fn the_sm75_build_gets_its_own_target_and_compute_capability() {
        assert_eq!(
            sm75_cargo_args(DEFAULT_TRIPLE, true).join(" "),
            "build --release --locked -p effectcraft-ml-worker --features effectcraft-ml-worker/cuda --target x86_64-pc-windows-msvc --message-format=json"
        );
        assert!(!sm75_cargo_args(DEFAULT_TRIPLE, false).contains(&"--message-format=json".to_string()));
        let inherited = |k: &str| match k {
            "CUDA_COMPUTE_CAP" => Some("120".to_string()),
            "CARGO_TARGET_DIR" => Some(r"C:\elsewhere".to_string()),
            _ => None,
        };
        let stamp = [("CUDA_COMPUTE_CAP".to_string(), "120".to_string()), ("EFFECTCRAFT_BUILD_DATE".to_string(), "2026-11-08".to_string())];
        let target = Path::new(r"C:\p\effectcraft\target");
        let env = sm75_env(&inherited, DEFAULT_TRIPLE, "abc", "2026-11-09", &stamp, target);
        let get = |k: &str| env.iter().filter(|(n, _)| n.eq_ignore_ascii_case(k)).map(|(_, v)| v.as_str()).collect::<Vec<_>>();
        assert_eq!(get("CUDA_COMPUTE_CAP"), ["75"], "pinned over the inherited and the stamped 120");
        assert_eq!(get("CARGO_TARGET_DIR"), [r"C:\p\effectcraft\target\sm75"]);
        assert_eq!(get("EFFECTCRAFT_BUILD_DATE"), ["2026-11-08"], "the packaged build's stamp");
        assert_eq!(get("EFFECTCRAFT_BUILD_SHA"), ["abc"]);
        assert_eq!(get(&rustflags_var(DEFAULT_TRIPLE)), [CRT_STATIC]);
        assert_eq!(get("EFFECTCRAFT_REQUIRE_WINRES"), ["1"]);
    }
}

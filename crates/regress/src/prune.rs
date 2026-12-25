//! Keeping the gate cache small: the full gate's record of the units it used,
//! `effectcraft-regress prune-cache [--target-dir D] [--delete]`, `effectcraft-regress size`,
//! and `effectcraft-regress record-units --workspace W [--target-dir D]` (the record for a
//! worktree whose own gate predates this module).
//!
//! Cargo never deletes old units: every rebuild of a crate writes a new `<name>-<16 hex>` copy
//! beside the old ones. A full gate collects the hashes its cargo invocations reported (the same
//! rule as `..\prune-build-cache.ps1`) into `<target>\regress-gate\live-units.json`; `prune-cache`
//! deletes the hashed `deps` / `build` entries of the `gate` profile that the record doesn't name
//! and that are older than the record, their `.fingerprint` twins, superseded incremental
//! sessions, and incremental dirs that are idle or belong to no recorded crate. rustc names an
//! incremental dir `<crate>-<base36 of its stable crate id>`, which no cargo output maps to a
//! unit, so a dir whose crate name has a live unit is kept unless it is idle for 3 days.
//!
//! A passing `gate --changed` runs [`after_changed_gate`]: the incremental dirs
//! of the `gate` profile only (idle dirs, superseded sessions), no record, nothing else.

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::fs::File;
use std::path::{Component, Path, PathBuf};
use std::process::Command;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};

use crate::proc;

/// A target dir past this size gets a warning line in [`size`] (a constant, not a setting).
pub const CAP_BYTES: u64 = 80 * GB;
/// A record with fewer live hashes is broken (a cold build of the workspace reports thousands).
pub const MIN_LIVE_HASHES: usize = 50;
/// `prune-cache` refuses an older record: the units it names may no longer be what the tree builds.
pub const MAX_RECORD_AGE: Duration = Duration::from_secs(14 * 24 * 3600);
/// An incremental dir untouched for this long goes whole (14 days before).
pub const INCREMENTAL_IDLE: Duration = Duration::from_secs(3 * 24 * 3600);
/// Profiles `prune-cache` never touches: the installer's caches and the dev cache.
pub const PROTECTED: &[&str] = &["release", "debug", "x86_64-pc-windows-msvc"];
/// The locks cargo holds in a profile dir while it builds there.
const CARGO_LOCKS: &[&str] = &[".cargo-lock", ".cargo-build-lock", ".cargo-artifact-lock"];

const GB: u64 = 1 << 30;

// ---------------------------------------------------------------------------------------------
// hashes and the collector
// ---------------------------------------------------------------------------------------------

/// Every `-<16 lowercase hex>` in `s` that ends at a path separator, a dot or the end (the
/// `-([0-9a-f]{16})(?=[\\/.]|$)` of `prune-build-cache.ps1`).
pub fn hashes_in(s: &str) -> Vec<String> {
    let b = s.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i + 17 <= b.len() {
        let end = i + 17;
        if b[i] == b'-'
            && b[i + 1..end].iter().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(c))
            && (end == b.len() || matches!(b[end], b'\\' | b'/' | b'.'))
        {
            out.push(s[i + 1..end].to_string());
            i = end;
        } else {
            i += 1;
        }
    }
    out
}

/// The part of a cached unit's name before its hash (`libfoo-<hash>.rlib` → `libfoo`).
fn stem_before_hash(name: &str) -> Option<&str> {
    let h = hashes_in(name).into_iter().next()?;
    name.find(&format!("-{h}")).map(|i| &name[..i])
}

/// The unit hashes and crate names cargo's JSON messages report, over one or more invocations.
#[derive(Clone, Debug, Default)]
pub struct Collector {
    pub hashes: BTreeSet<String>,
    pub names: BTreeSet<String>,
    builds: usize,
    finished_ok: usize,
    /// The argument lists of the builds begun with [`Collector::begin_args`].
    ran: BTreeSet<String>,
}

impl Collector {
    /// Before each cargo invocation whose lines follow.
    pub fn begin(&mut self) {
        self.builds += 1;
    }

    /// [`Collector::begin`] for the build `args` (so [`Collector::missing`] can tell it ran).
    pub fn begin_args(&mut self, args: &[&str]) {
        self.begin();
        self.ran.insert(args.join(" "));
    }

    /// The first of `required` that was never begun: a red gate whose step
    /// stopped before its build (a bad `known-failures.json`, a failed `git`) collected only the
    /// other steps' units, and a record of those would let `prune-cache --delete` drop the rest.
    pub fn missing(&self, required: &[&[&str]]) -> Option<String> {
        required.iter().map(|a| a.join(" ")).find(|a| !self.ran.contains(a)).map(|a| format!("`cargo {a}` did not run"))
    }

    /// One line of cargo's `--message-format=json` output (other lines are ignored).
    pub fn line(&mut self, line: &str) {
        if !line.starts_with('{') {
            return;
        }
        let Ok(v) = serde_json::from_str::<Value>(line) else { return };
        match v["reason"].as_str() {
            Some("compiler-artifact") => {
                let files: Vec<String> =
                    v["filenames"].as_array().into_iter().flatten().filter_map(Value::as_str).chain(v["executable"].as_str()).map(str::to_string).collect();
                for f in files {
                    self.path(&f);
                }
            }
            Some("build-script-executed") => {
                if let Some(p) = v["out_dir"].as_str().map(str::to_string) {
                    self.path(&p);
                }
            }
            Some("build-finished") if v["success"].as_bool() == Some(true) => self.finished_ok += 1,
            _ => {}
        }
    }

    fn path(&mut self, p: &str) {
        let found = hashes_in(p);
        if found.is_empty() {
            self.uplifted_twin(Path::new(p));
        }
        self.hashes.extend(found);
        for c in Path::new(p).components() {
            if let Some(stem) = stem_before_hash(&c.as_os_str().to_string_lossy()) {
                self.names.insert(stem.replace('-', "_"));
                if let Some(s) = stem.strip_prefix("lib") {
                    self.names.insert(s.replace('-', "_"));
                }
            }
        }
    }

    /// A final binary is copied out of `deps\` without its hash: find its twin there (same
    /// extension, size and mtime, as `prune-build-cache.ps1` does).
    fn uplifted_twin(&mut self, file: &Path) {
        let Ok(md) = std::fs::metadata(file) else { return };
        if !md.is_file() {
            return;
        }
        let (Some(dir), Ok(mtime)) = (file.parent(), md.modified()) else { return };
        let ext = file.extension().map(|e| e.to_ascii_lowercase());
        let Ok(rd) = std::fs::read_dir(dir.join("deps")) else { return };
        for e in rd.flatten() {
            let p = e.path();
            if p.extension().map(|x| x.to_ascii_lowercase()) != ext {
                continue;
            }
            let Ok(m) = e.metadata() else { continue };
            if m.len() == md.len() && m.modified().ok() == Some(mtime) {
                let name = e.file_name().to_string_lossy().into_owned();
                if let Some(h) = hashes_in(&name).into_iter().next() {
                    self.hashes.insert(h);
                }
            }
        }
    }

    /// Why these hashes can't be a record (`None` when they can): a build that didn't finish
    /// leaves units unreported.
    pub fn incomplete(&self) -> Option<String> {
        if self.builds == 0 {
            return Some("no cargo build was collected".into());
        }
        if self.finished_ok != self.builds {
            return Some(format!("{} of {} cargo builds did not finish successfully", self.builds - self.finished_ok, self.builds));
        }
        if self.hashes.len() < MIN_LIVE_HASHES {
            return Some(format!("only {} live hashes (at least {MIN_LIVE_HASHES} expected)", self.hashes.len()));
        }
        None
    }
}

// ---------------------------------------------------------------------------------------------
// the record
// ---------------------------------------------------------------------------------------------

/// `<target>\regress-gate\live-units.json`: what a full gate used.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Record {
    pub hashes: BTreeSet<String>,
    pub names: BTreeSet<String>,
    pub commit: String,
    /// When the gate started (seconds since 1970).
    pub start: u64,
    pub target_dir: PathBuf,
    /// `gate` or `record-units`.
    pub source: String,
}

pub fn record_path(target: &Path) -> PathBuf {
    target.join("regress-gate").join("live-units.json")
}

pub fn secs(t: SystemTime) -> u64 {
    t.duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

impl Record {
    pub fn to_json(&self) -> String {
        let v = json!({
            "source": self.source,
            "commit": self.commit,
            "start": self.start,
            "target_dir": self.target_dir.to_string_lossy(),
            "hashes": self.hashes,
            "names": self.names,
        });
        serde_json::to_string_pretty(&v).unwrap_or_default()
    }

    pub fn parse(text: &str) -> Result<Record, String> {
        let v: Value = serde_json::from_str(text).map_err(|e| format!("live-units.json: {e}"))?;
        let set = |k: &str| -> BTreeSet<String> { v[k].as_array().into_iter().flatten().filter_map(Value::as_str).map(str::to_string).collect() };
        Ok(Record {
            hashes: set("hashes"),
            names: set("names"),
            commit: v["commit"].as_str().unwrap_or("").to_string(),
            start: v["start"].as_u64().ok_or("live-units.json: no `start`")?,
            target_dir: PathBuf::from(v["target_dir"].as_str().ok_or("live-units.json: no `target_dir`")?),
            source: v["source"].as_str().unwrap_or("").to_string(),
        })
    }
}

/// `CARGO_TARGET_DIR` (relative to the current dir, as cargo reads it) or `<repo>\target`.
pub fn default_target_dir() -> PathBuf {
    let cwd = std::env::current_dir().unwrap_or_default();
    absolute_target_env(std::env::var_os("CARGO_TARGET_DIR"), &cwd).unwrap_or_else(|| proc::root().join("target"))
}

/// A set `CARGO_TARGET_DIR`, made absolute against `cwd`. The gate's children get it absolute
/// (`proc::cargo_cmd`): cargo runs test binaries in their crate's dir, and a test that starts
/// cargo there with a relative one made `crates\<name>-target`, which the `crates/*` workspace glob
/// then read as a member (every later build failed).
pub fn absolute_target_env(var: Option<std::ffi::OsString>, cwd: &Path) -> Option<PathBuf> {
    let d = PathBuf::from(var.filter(|d| !d.is_empty())?);
    Some(if d.is_absolute() { d } else { cwd.join(d) })
}

fn git_commit(workspace: &Path) -> String {
    let mut c = Command::new("git");
    c.arg("-C").arg(workspace).args(["rev-parse", "HEAD"]);
    proc::capture(c).map(|s| s.trim().to_string()).unwrap_or_default()
}

/// Write the record when the collected builds were complete; the reason when not.
pub fn write_record(col: &Collector, target: &Path, workspace: &Path, start: SystemTime, source: &str) -> Result<PathBuf, String> {
    if let Some(why) = col.incomplete() {
        return Err(why);
    }
    let rec = Record {
        hashes: col.hashes.clone(),
        names: col.names.clone(),
        commit: git_commit(workspace),
        start: secs(start),
        target_dir: std::fs::canonicalize(target).unwrap_or_else(|_| target.to_path_buf()),
        source: source.to_string(),
    };
    let path = record_path(target);
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    std::fs::write(&path, rec.to_json()).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(path)
}

// ---------------------------------------------------------------------------------------------
// refusals
// ---------------------------------------------------------------------------------------------

/// The target dirs `prune-cache` may work in: `<repo>\target` and `<repo>\..\ec-lane-*-target`.
#[derive(Clone, Debug)]
pub struct Allowed {
    pub main: PathBuf,
    pub lanes_parent: PathBuf,
}

impl Allowed {
    pub fn here() -> Allowed {
        let root = proc::root();
        let parent = root.parent().map(Path::to_path_buf).unwrap_or_else(|| root.clone());
        Allowed { main: root.join("target"), lanes_parent: parent }
    }
}

/// A canonical path as a lowercase string (Windows paths compare without case).
fn canon(p: &Path) -> Option<String> {
    std::fs::canonicalize(p).ok().map(|c| c.to_string_lossy().to_lowercase())
}

fn is_lane_target_name(name: &str) -> bool {
    name.strip_prefix("ec-lane-").and_then(|r| r.strip_suffix("-target")).is_some_and(|mid| !mid.is_empty())
}

pub(crate) fn allowed_target(target: &Path, allowed: &Allowed) -> bool {
    let Some(t) = canon(target) else { return false };
    if canon(&allowed.main).is_some_and(|m| m == t) {
        return true;
    }
    // The name of the resolved folder, not of the path given: a junction
    // named `ec-lane-x-target` that points at `runtime\` (or any sibling) is not a lane target.
    let Ok(c) = target.canonicalize() else { return false };
    let (Some(parent), Some(name)) = (c.parent().map(Path::to_path_buf), c.file_name()) else { return false };
    canon(&parent) == canon(&allowed.lanes_parent) && is_lane_target_name(&name.to_string_lossy().to_lowercase())
}

/// The refusals that need no record: a protected profile, a target dir other than
/// the main one or a lane's.
fn target_refusal(target: &Path, profile: &str, allowed: &Allowed) -> Option<String> {
    if PROTECTED.iter().any(|p| p.eq_ignore_ascii_case(profile)) {
        return Some(format!("refusing the `{profile}` profile: prune-cache only prunes the gate cache"));
    }
    if !allowed_target(target, allowed) {
        return Some(format!(
            "refusing {}: prune-cache only works in {} or a lane target ({}\\ec-lane-*-target)",
            target.display(),
            allowed.main.display(),
            allowed.lanes_parent.display()
        ));
    }
    None
}

/// Every reason `prune-cache` must not run on `target` / `profile` with `rec` at `now`.
pub fn refusal(target: &Path, profile: &str, rec: &Record, now: SystemTime, allowed: &Allowed) -> Option<String> {
    if let Some(why) = target_refusal(target, profile, allowed) {
        return Some(why);
    }
    if canon(&rec.target_dir) != canon(target) {
        return Some(format!("the record is for {}, not {}", rec.target_dir.display(), target.display()));
    }
    if rec.hashes.len() < MIN_LIVE_HASHES {
        return Some(format!("the record names only {} live hashes (at least {MIN_LIVE_HASHES})", rec.hashes.len()));
    }
    let age = now.duration_since(UNIX_EPOCH + Duration::from_secs(rec.start)).unwrap_or_default();
    if age > MAX_RECORD_AGE {
        return Some(format!("the record is {} days old (at most {}): run a full gate first", age.as_secs() / 86400, MAX_RECORD_AGE.as_secs() / 86400));
    }
    None
}

// ---------------------------------------------------------------------------------------------
// the plan
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Group {
    Deps,
    Build,
    Fingerprint,
    IncrementalSession,
    IncrementalDir,
}

impl Group {
    pub fn label(self) -> &'static str {
        match self {
            Group::Deps => "stale deps entries",
            Group::Build => "stale build entries",
            Group::Fingerprint => "their .fingerprint twins",
            Group::IncrementalSession => "superseded incremental sessions",
            Group::IncrementalDir => "incremental dirs (no live crate, or idle 3 days)",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Item {
    pub group: Group,
    pub path: PathBuf,
    pub bytes: u64,
}

#[derive(Clone, Debug, Default)]
pub struct Plan {
    pub profile_dir: PathBuf,
    pub items: Vec<Item>,
}

impl Plan {
    pub fn total(&self) -> u64 {
        self.items.iter().map(|i| i.bytes).sum()
    }
}

fn mtime(p: &Path) -> Option<SystemTime> {
    std::fs::symlink_metadata(p).ok()?.modified().ok()
}

/// The size of a file, or of everything under a dir (links are not followed).
pub fn path_size(p: &Path) -> u64 {
    let Ok(md) = std::fs::symlink_metadata(p) else { return 0 };
    if !md.is_dir() {
        return md.len();
    }
    let mut total = 0;
    let mut stack = vec![p.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&d) else { continue };
        for e in rd.flatten() {
            let Ok(ft) = e.file_type() else { continue };
            if ft.is_symlink() {
                continue;
            }
            if ft.is_dir() {
                stack.push(e.path());
            } else if let Ok(m) = e.metadata() {
                total += m.len();
            }
        }
    }
    total
}

fn entries(dir: &Path) -> Vec<(String, PathBuf)> {
    let Ok(rd) = std::fs::read_dir(dir) else { return Vec::new() };
    let mut v: Vec<(String, PathBuf)> = rd.flatten().map(|e| (e.file_name().to_string_lossy().into_owned(), e.path())).collect();
    v.sort();
    v
}

/// The incremental dirs of `pdir` to delete: a dir idle for [`INCREMENTAL_IDLE`], with
/// `orphan` (the record and its start) one that belongs to no recorded crate, else every
/// session but the newest. Without a record only idleness and superseded sessions apply.
fn incremental_items(pdir: &Path, now: SystemTime, orphan: Option<(&Record, SystemTime)>) -> Vec<Item> {
    let mut items = Vec::new();
    for (name, dir) in entries(&pdir.join("incremental")) {
        // A link (junction) is never walked: its sessions are elsewhere.
        if !real_dir(&dir) {
            continue;
        }
        let children = entries(&dir);
        let newest = children.iter().filter_map(|(_, p)| mtime(p)).chain(mtime(&dir)).max().unwrap_or(UNIX_EPOCH);
        let idle = now.duration_since(newest).unwrap_or_default() > INCREMENTAL_IDLE;
        let krate = name.rsplit_once('-').map_or(name.as_str(), |(k, _)| k);
        let orphan = orphan.is_some_and(|(rec, start)| !rec.names.is_empty() && !rec.names.contains(krate) && newest < start);
        if idle || orphan {
            items.push(Item { group: Group::IncrementalDir, bytes: path_size(&dir), path: dir });
            continue;
        }
        // Every session but the newest, with its lock.
        let sessions: Vec<&(String, PathBuf)> = children.iter().filter(|(n, p)| n.starts_with("s-") && real_dir(p)).collect();
        let Some(keep) = sessions.iter().max_by_key(|(n, p)| (mtime(p), n.clone())).map(|(n, _)| n.clone()) else { continue };
        let keep_lock = format!("{}.lock", keep.splitn(4, '-').take(3).collect::<Vec<_>>().join("-"));
        for (n, p) in &children {
            let is_session = n.starts_with("s-") && real_dir(p);
            let is_lock = n.starts_with("s-") && n.ends_with(".lock");
            if (is_session && *n != keep) || (is_lock && *n != keep_lock) {
                items.push(Item { group: Group::IncrementalSession, bytes: path_size(p), path: p.clone() });
            }
        }
    }
    items
}

/// A directory itself, not a symlink or junction (Rust counts both as links).
fn real_dir(p: &Path) -> bool {
    std::fs::symlink_metadata(p).is_ok_and(|m| m.is_dir())
}

/// Defence in depth: nothing outside the profile dir, nothing in a protected profile, and no
/// link (junction) between the profile dir and an item, the profile dir included: a path that
/// reads `...\gate\incremental\x` through a junction can be `...\release\incremental\x`.
fn guard(items: &[Item], pdir: &Path) -> Result<(), String> {
    if let Some(bad) = items.iter().find(|i| {
        !i.path.starts_with(pdir) || i.path.components().any(|c| matches!(c, Component::Normal(n) if PROTECTED.iter().any(|p| n.eq_ignore_ascii_case(p))))
    }) {
        return Err(format!("refusing: the plan names {} (outside {})", bad.path.display(), pdir.display()));
    }
    let mut checked = BTreeSet::new();
    for i in items {
        for d in i.path.ancestors().skip(1).take_while(|d| d.starts_with(pdir)) {
            if checked.insert(d.to_path_buf()) && !real_dir(d) {
                return Err(format!("refusing: {} is a link (junction) or no directory", d.display()));
            }
        }
    }
    Ok(())
}

/// What a passing `gate --changed` may delete in `<target>\<profile>`: the
/// incremental dirs only (idle ones, and every session but the newest), never `deps` / `build` /
/// `.fingerprint`. It needs no record: finding orphans stays a full gate's job.
pub fn plan_incremental(target: &Path, profile: &str, now: SystemTime, allowed: &Allowed) -> Result<Plan, String> {
    if let Some(why) = target_refusal(target, profile, allowed) {
        return Err(why);
    }
    let pdir = target.join(profile);
    let items = incremental_items(&pdir, now, None);
    guard(&items, &pdir)?;
    Ok(Plan { profile_dir: pdir, items })
}

/// What `prune-cache` would delete in `<target>\<profile>` (nothing is deleted here).
pub fn plan(target: &Path, profile: &str, rec: &Record, now: SystemTime, allowed: &Allowed) -> Result<Plan, String> {
    if let Some(why) = refusal(target, profile, rec, now, allowed) {
        return Err(why);
    }
    let pdir = target.join(profile);
    let start = UNIX_EPOCH + Duration::from_secs(rec.start);
    let mut items = Vec::new();
    let mut stale = BTreeSet::new();
    for (sub, group) in [("deps", Group::Deps), ("build", Group::Build)] {
        for (name, path) in entries(&pdir.join(sub)) {
            let Some(h) = hashes_in(&name).into_iter().next() else { continue };
            // Newer entries came from a later build than the record's: they stay.
            if rec.hashes.contains(&h) || mtime(&path).is_none_or(|m| m >= start) {
                continue;
            }
            stale.insert(h);
            items.push(Item { group, bytes: path_size(&path), path });
        }
    }
    // A fingerprint can use another hash than its outputs: only those whose outputs go.
    for (name, path) in entries(&pdir.join(".fingerprint")) {
        if hashes_in(&name).into_iter().next().is_some_and(|h| stale.contains(&h)) {
            items.push(Item { group: Group::Fingerprint, bytes: path_size(&path), path });
        }
    }
    items.extend(incremental_items(&pdir, now, Some((rec, start))));
    guard(&items, &pdir)?;
    Ok(Plan { profile_dir: pdir, items })
}

/// Hold cargo's locks of `profile_dir` (fails when a build is running there).
fn lock_profile(profile_dir: &Path) -> Result<Vec<File>, String> {
    let mut held = Vec::new();
    for name in CARGO_LOCKS {
        let p = profile_dir.join(name);
        if !p.is_file() {
            continue;
        }
        let f = File::options().read(true).write(true).open(&p).map_err(|e| format!("{}: {e}", p.display()))?;
        match f.try_lock() {
            Ok(()) => held.push(f),
            Err(std::fs::TryLockError::WouldBlock) => return Err(format!("a cargo build holds {}: run prune-cache when it has finished", p.display())),
            Err(std::fs::TryLockError::Error(e)) => return Err(format!("{}: {e}", p.display())),
        }
    }
    Ok(held)
}

/// Delete the plan's items; the bytes freed and the paths that failed.
pub fn execute(plan: &Plan) -> Result<(u64, Vec<String>), String> {
    let _locks = lock_profile(&plan.profile_dir)?;
    let mut freed = 0;
    let mut errors = Vec::new();
    for i in &plan.items {
        let r = match std::fs::symlink_metadata(&i.path) {
            Ok(m) if m.is_dir() => std::fs::remove_dir_all(&i.path),
            Ok(_) => std::fs::remove_file(&i.path),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => Err(e),
        };
        match r {
            Ok(()) => freed += i.bytes,
            Err(e) => errors.push(format!("{}: {e}", i.path.display())),
        }
    }
    Ok((freed, errors))
}

pub fn gb(bytes: u64) -> String {
    format!("{:.1}", bytes as f64 / GB as f64)
}

/// The dry-run listing: per group the count and size, the first entries, and the total.
pub fn describe(plan: &Plan, shown: usize) -> String {
    let mut t = String::new();
    let mut groups: Vec<Group> = plan.items.iter().map(|i| i.group).collect();
    groups.dedup();
    groups.sort();
    groups.dedup();
    for g in groups {
        let of: Vec<&Item> = plan.items.iter().filter(|i| i.group == g).collect();
        let _ = writeln!(t, "{}: {} entries, {} GB", g.label(), of.len(), gb(of.iter().map(|i| i.bytes).sum()));
        for i in of.iter().take(shown) {
            let rel = i.path.strip_prefix(&plan.profile_dir).unwrap_or(&i.path);
            let _ = writeln!(t, "  {:>8.1} MB  {}", i.bytes as f64 / (1 << 20) as f64, rel.display());
        }
        if of.len() > shown {
            let _ = writeln!(t, "  ... and {} more", of.len() - shown);
        }
    }
    let _ = write!(t, "total: {} entries, {} GB in {}", plan.items.len(), gb(plan.total()), plan.profile_dir.display());
    t
}

fn read_record(target: &Path) -> Result<Record, String> {
    let p = record_path(target);
    let text = std::fs::read_to_string(&p).map_err(|e| format!("no record at {} ({e}): run a full gate first", p.display()))?;
    Record::parse(&text)
}

/// `prune-cache`'s plan: the full one from the record, or, when the target has no
/// record file at all, the incremental items only ([`plan_incremental`], which needs none); the
/// bool is true for the incremental-only case. An unreadable or too-old record still refuses.
pub fn prune_plan(target: &Path, now: SystemTime, allowed: &Allowed) -> Result<(Plan, bool), String> {
    if !record_path(target).exists() {
        return plan_incremental(target, proc::PROFILE, now, allowed).map(|p| (p, true));
    }
    let rec = read_record(target)?;
    plan(target, proc::PROFILE, &rec, now, allowed).map(|p| (p, false))
}

/// Plan, list, and with `delete` delete; the bytes freed.
pub fn prune(target: &Path, delete: bool, shown: usize) -> Result<u64, String> {
    let (plan, incremental_only) = prune_plan(target, SystemTime::now(), &Allowed::here())?;
    if incremental_only {
        println!("no record at {}: planning the incremental cache only (a full gate writes the record)", record_path(target).display());
    }
    let listing = describe(&plan, shown);
    println!("{listing}");
    let full = target.join("regress-gate").join("prune-plan.txt");
    let _ = std::fs::write(&full, describe(&plan, usize::MAX));
    println!("full list: {}", full.display());
    if !delete {
        println!("dry run: nothing deleted (pass --delete)");
        return Ok(0);
    }
    let (freed, errors) = execute(&plan)?;
    for e in &errors {
        println!("could not delete {e}");
    }
    println!("pruned {} GB ({} entries could not be deleted)", gb(freed), errors.len());
    Ok(freed)
}

pub const PRUNE_USAGE: &str = "usage: effectcraft-regress prune-cache [--target-dir D] [--delete]";
pub const SIZE_USAGE: &str = "usage: effectcraft-regress size";
pub const RECORD_USAGE: &str = "usage: effectcraft-regress record-units --workspace W [--target-dir D]";

fn absolute(p: &str) -> PathBuf {
    let p = PathBuf::from(p);
    if p.is_absolute() { p } else { std::env::current_dir().map(|c| c.join(&p)).unwrap_or(p) }
}

/// `prune-cache [--target-dir D] [--delete]`.
pub fn prune_cmd(args: &[String]) -> std::process::ExitCode {
    let mut target = None;
    let mut delete = false;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--delete" => delete = true,
            "--target-dir" => match it.next() {
                Some(d) => target = Some(absolute(d)),
                None => return usage(PRUNE_USAGE),
            },
            _ => return usage(PRUNE_USAGE),
        }
    }
    match prune(&target.unwrap_or_else(default_target_dir), delete, 20) {
        Ok(_) => std::process::ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("prune-cache: {e}");
            std::process::ExitCode::FAILURE
        }
    }
}

fn usage(u: &str) -> std::process::ExitCode {
    eprintln!("{u}");
    std::process::ExitCode::from(2)
}

/// What a passing full gate does when it ends: prune or not.
pub fn should_prune(passed: bool, full: bool, no_prune: bool) -> bool {
    passed && full && !no_prune
}

/// A `--changed` run prunes the incremental cache after a pass (`--no-prune` skips).
pub fn should_prune_incremental(passed: bool, changed: bool, no_prune: bool) -> bool {
    passed && changed && !no_prune
}

/// Delete [`plan_incremental`]'s items and say so in one line: what was freed, or
/// why nothing was (a cargo build holding the profile's lock is not an error: the gate's result
/// stands).
pub fn incremental_prune_line(target: &Path, profile: &str, now: SystemTime, allowed: &Allowed) -> String {
    let done = plan_incremental(target, profile, now, allowed).and_then(|p| execute(&p).map(|(freed, errors)| (freed, p.items.len(), errors)));
    match done {
        Ok((freed, n, errors)) => {
            let mut line = format!("prune: incremental cache: {n} entries, {} GB freed", gb(freed));
            if !errors.is_empty() {
                let _ = write!(line, " ({} could not be deleted: {})", errors.len(), errors.join("; "));
            }
            line
        }
        Err(e) => format!("prune: skipped ({e})"),
    }
}

/// After a `--changed` gate: [`should_prune_incremental`], then the one-line
/// incremental prune of this checkout's target.
pub fn after_changed_gate(passed: bool, no_prune: bool) {
    println!("\n=== gate: incremental prune ===");
    if !should_prune_incremental(passed, true, no_prune) {
        println!("prune: skipped ({})", if no_prune { "--no-prune" } else { "the gate failed" });
        return;
    }
    println!("{}", incremental_prune_line(&default_target_dir(), proc::PROFILE, SystemTime::now(), &Allowed::here()));
}

/// After a full gate: the units of `gate::RECORD_EXTRA_ARGS`, the record, the prune (when [`should_prune`]) and
/// the size table.
pub fn after_full_gate(col: &mut Collector, start: SystemTime, passed: bool, no_prune: bool) {
    let target = default_target_dir();
    println!("\n=== gate: record and prune ===");
    for args in crate::gate::RECORD_EXTRA_ARGS {
        collect_run(col, &proc::root(), Some(&target), args);
    }
    let written = match col.missing(crate::gate::RECORD_REQUIRED_ARGS).map_or_else(|| write_record(col, &target, &proc::root(), start, "gate"), Err) {
        Ok(p) => {
            println!("record: {} ({} live units)", p.display(), col.hashes.len());
            true
        }
        Err(e) => {
            println!("record not written: {e}");
            false
        }
    };
    if !should_prune(passed, true, no_prune) {
        println!("prune: skipped ({})", if no_prune { "--no-prune" } else { "the gate failed" });
    } else if !written {
        println!("prune: skipped (no record)");
    } else if let Err(e) = prune(&target, true, 0) {
        println!("prune: {e}");
    }
    println!("\n{}", size_table(&measure(&project_dir()), free_space(&proc::root()), CAP_BYTES));
}

// ---------------------------------------------------------------------------------------------
// record-units: the record for another worktree
// ---------------------------------------------------------------------------------------------

/// Run one cargo build in `workspace` (with `target` as `CARGO_TARGET_DIR` when given), feeding
/// the collector.
fn collect_run(col: &mut Collector, workspace: &Path, target: Option<&Path>, args: &[&str]) -> Option<i32> {
    let mut cmd = Command::new(proc::cargo());
    cmd.args(args).current_dir(workspace);
    if let Some(t) = target {
        cmd.env("CARGO_TARGET_DIR", t);
    }
    col.begin_args(args);
    proc::run_merged(cmd, |l| col.line(l)).ok().flatten()
}

/// The gate's cargo builds, without running anything (`cargo test --no-run`): a no-op after
/// that worktree's own full gate, so they report exactly the units it used.
pub fn record_units(workspace: &Path, target: &Path) -> Result<PathBuf, String> {
    let start = SystemTime::now();
    let mut col = Collector::default();
    for args in crate::gate::BUILD_ARGS {
        let mut a: Vec<&str> = args.iter().copied().take_while(|s| *s != "--" || args[0] == "clippy").collect();
        if a.first() == Some(&"test") {
            a.insert(1, "--no-run");
        }
        println!("cargo {}", a.join(" "));
        let code = collect_run(&mut col, workspace, Some(target), &a);
        if code != Some(0) {
            return Err(format!("`cargo {}` exited with {code:?}", a.join(" ")));
        }
    }
    write_record(&col, target, workspace, start, "record-units")
}

/// `record-units --workspace W [--target-dir D]`.
pub fn record_cmd(args: &[String]) -> std::process::ExitCode {
    let (mut ws, mut target) = (None, None);
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match (a.as_str(), it.next()) {
            ("--workspace", Some(d)) => ws = Some(absolute(d)),
            ("--target-dir", Some(d)) => target = Some(absolute(d)),
            _ => return usage(RECORD_USAGE),
        }
    }
    let Some(ws) = ws else { return usage(RECORD_USAGE) };
    let target = target.unwrap_or_else(|| ws.join("target"));
    match record_units(&ws, &target) {
        Ok(p) => {
            println!("record: {}", p.display());
            std::process::ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("record-units: {e}");
            std::process::ExitCode::FAILURE
        }
    }
}

// ---------------------------------------------------------------------------------------------
// size
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Row {
    pub label: String,
    pub bytes: u64,
    /// A whole target dir (the cap applies).
    pub target: bool,
}

/// The project folder (beside the repo).
pub fn project_dir() -> PathBuf {
    let root = proc::root();
    root.parent().map(Path::to_path_buf).unwrap_or(root)
}

/// A target dir's total and one row per child dir (`<label>\<child>`).
fn target_rows(rows: &mut Vec<Row>, label: &str, dir: &Path) {
    let mut total = 0;
    let mut children = Vec::new();
    for (name, p) in entries(dir) {
        let b = path_size(&p);
        total += b;
        if p.is_dir() {
            children.push(Row { label: format!("{label}\\{name}"), bytes: b, target: false });
        }
    }
    rows.push(Row { label: label.to_string(), bytes: total, target: true });
    rows.extend(children);
}

/// Every row of the size table, measured under `project`.
pub fn measure(project: &Path) -> Vec<Row> {
    let mut rows = Vec::new();
    target_rows(&mut rows, "effectcraft\\target", &project.join("effectcraft").join("target"));
    let dirs = entries(project);
    for (name, p) in &dirs {
        if name.starts_with("ec-") && name.ends_with("-target") && p.is_dir() {
            target_rows(&mut rows, name, p);
        }
    }
    let regression = std::env::var_os("EFFECTCRAFT_REGRESS_DIR").filter(|d| !d.is_empty()).map(PathBuf::from).unwrap_or_else(|| project.join("regression"));
    for sub in ["out", "media"] {
        rows.push(Row { label: format!("regression\\{sub}"), bytes: path_size(&regression.join(sub)), target: false });
    }
    rows.push(Row { label: "runtime".into(), bytes: path_size(&project.join("runtime")), target: false });
    for (name, p) in &dirs {
        if name.starts_with("ec-") && !name.ends_with("-target") && p.is_dir() {
            rows.push(Row { label: format!("{name} (worktree)"), bytes: path_size(p), target: false });
        }
    }
    rows
}

/// The gate warns before the workspace tests when the drive has less than this
/// free: the Generative Fill tests need 50 GB to stay free (`cachestore`'s `check_room`).
pub const DISK_WARN_BYTES: u64 = 60 * 1024 * 1024 * 1024;

/// The warning line for `free` bytes on the target's drive (`None`: unknown, no
/// warning, and none at or above [`DISK_WARN_BYTES`]).
pub fn disk_floor_warning(free: Option<u64>, target: &Path) -> Option<String> {
    let f = free.filter(|&f| f < DISK_WARN_BYTES)?;
    Some(format!(
        "WARNING: only {} GB free on the drive (the Generative Fill tests need 50 GB to stay free and fail below it): \
         free space with `effectcraft-regress prune-cache --delete` (also works without a record) and by deleting old \
         <name>-<pid> folders in {}",
        gb(f),
        target.join("regress").display()
    ))
}

/// The free space on the drive holding `path` (`None` when it can't be read).
pub fn free_space(path: &Path) -> Option<u64> {
    let drive = match path.components().next()? {
        Component::Prefix(p) => p.as_os_str().to_string_lossy().trim_start_matches(r"\\?\").to_string(),
        _ => return None,
    };
    let mut c = Command::new("powershell.exe");
    c.args(["-NoProfile", "-NonInteractive", "-Command", &format!("[System.IO.DriveInfo]::new('{drive}\\').AvailableFreeSpace")]);
    proc::capture(c)?.trim().parse().ok()
}

/// The table: path and GB per row, the free space, and a warning per target dir over `cap`.
pub fn size_table(rows: &[Row], free: Option<u64>, cap: u64) -> String {
    let w = rows.iter().map(|r| r.label.len()).max().unwrap_or(4).max(10);
    let mut t = String::new();
    let _ = writeln!(t, "{:<w$}  {:>8}", "path", "GB");
    for r in rows {
        let _ = writeln!(t, "{:<w$}  {:>8}", r.label, gb(r.bytes));
    }
    match free {
        Some(f) => {
            let _ = write!(t, "{:<w$}  {:>8}", "drive free", gb(f));
        }
        None => {
            let _ = write!(t, "{:<w$}  {:>8}", "drive free", "?");
        }
    }
    for r in rows.iter().filter(|r| r.target && r.bytes > cap) {
        let _ = write!(t, "\nwarning: {} is {} GB, over the {} GB cap: run `effectcraft-regress prune-cache --delete` there", r.label, gb(r.bytes), cap / GB);
    }
    t
}

/// `size`.
pub fn size_cmd(args: &[String]) -> std::process::ExitCode {
    if !args.is_empty() {
        return usage(SIZE_USAGE);
    }
    println!("{}", size_table(&measure(&project_dir()), free_space(&proc::root()), CAP_BYTES));
    std::process::ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    const H1: &str = "0123456789abcdef";
    const H2: &str = "fedcba9876543210";
    const H3: &str = "00000000000000aa";

    fn tmp(name: &str) -> crate::refs::Scratch {
        crate::refs::Scratch::new(&format!("prune-{name}"))
    }

    fn put(p: &Path, bytes: usize) {
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, vec![0u8; bytes]).unwrap();
    }

    /// Many live hashes (the record's minimum), with `extra` among them.
    fn live(extra: &[&str]) -> BTreeSet<String> {
        let mut s: BTreeSet<String> = (0..MIN_LIVE_HASHES as u64).map(|i| format!("{:016x}", 0xa000_0000_0000_0000u64 + i)).collect();
        s.extend(extra.iter().map(|h| h.to_string()));
        s
    }

    fn record(target: &Path, hashes: BTreeSet<String>, names: &[&str], start: SystemTime) -> Record {
        Record {
            hashes,
            names: names.iter().map(|s| s.to_string()).collect(),
            commit: "c".into(),
            start: secs(start),
            target_dir: target.to_path_buf(),
            source: "gate".into(),
        }
    }

    fn allowed(target: &Path) -> Allowed {
        Allowed { main: target.to_path_buf(), lanes_parent: target.parent().unwrap().to_path_buf() }
    }

    fn rels(plan: &Plan, g: Group) -> Vec<String> {
        let mut v: Vec<String> =
            plan.items.iter().filter(|i| i.group == g).map(|i| i.path.strip_prefix(&plan.profile_dir).unwrap().to_string_lossy().replace('\\', "/")).collect();
        v.sort();
        v
    }

    #[test]
    fn prune_hashes_follow_the_release_script_rule() {
        assert_eq!(hashes_in(&format!(r"C:\t\gate\deps\libfoo-{H1}.rlib")), [H1]);
        assert_eq!(hashes_in(&format!(r"C:\t\gate\build\foo-{H1}\out")), [H1]);
        assert_eq!(hashes_in(&format!("x-{H1}")), [H1], "at the end");
        assert!(hashes_in(&format!("x-{H1}0.rlib")).is_empty(), "17 hex digits are not a hash");
        assert!(hashes_in("x-0123456789ABCDEF.rlib").is_empty(), "uppercase is not cargo's");
        assert!(hashes_in(r"C:\t\gate\effectcraft-regress.exe").is_empty());
        assert_eq!(stem_before_hash(&format!("libfoo_bar-{H1}.rlib")), Some("libfoo_bar"));
    }

    #[test]
    fn prune_collector_reads_tests_build_scripts_and_libraries() {
        let mut c = Collector::default();
        c.begin();
        let lines = [
            format!(r#"{{"reason":"compiler-artifact","package_id":"p","target":{{"kind":["test"]}},"filenames":["C:\\t\\gate\\deps\\ui_custom_trim-{H1}.exe","C:\\t\\gate\\deps\\ui_custom_trim-{H1}.pdb"],"executable":"C:\\t\\gate\\deps\\ui_custom_trim-{H1}.exe","fresh":true}}"#),
            format!(r#"{{"reason":"compiler-artifact","package_id":"q","filenames":["C:\\t\\gate\\build\\foo-{H2}\\build_script_build-{H2}.exe"],"executable":null}}"#),
            format!(r#"{{"reason":"build-script-executed","package_id":"q","out_dir":"C:\\t\\gate\\build\\foo-{H3}\\out"}}"#),
            r#"{"reason":"compiler-artifact","package_id":"r","filenames":["C:\\t\\gate\\deps\\libbar_baz-1111111111111111.rlib","C:\\t\\gate\\deps\\libbar_baz-1111111111111111.rmeta"],"executable":null}"#.to_string(),
            "   Compiling foo v0.1.0".to_string(),
            r#"{"reason":"compiler-message","message":{}}"#.to_string(),
        ];
        for l in &lines {
            c.line(l);
        }
        let want: BTreeSet<String> = [H1, H2, H3, "1111111111111111"].iter().map(|s| s.to_string()).collect();
        assert_eq!(c.hashes, want);
        for n in ["ui_custom_trim", "build_script_build", "bar_baz", "libbar_baz", "foo"] {
            assert!(c.names.contains(n), "{n} in {:?}", c.names);
        }
        // No `build-finished`: the build did not finish, so this is no record.
        assert!(c.incomplete().is_some());
        c.line(r#"{"reason":"build-finished","success":true}"#);
        assert!(c.incomplete().unwrap().contains("live hashes"), "four hashes are too few");
        let mut c2 = Collector::default();
        c2.begin();
        c2.line(r#"{"reason":"build-finished","success":false}"#);
        assert!(c2.incomplete().unwrap().contains("did not finish"));
    }

    #[test]
    fn prune_record_needs_every_required_build() {
        let (a, b): (&[&str], &[&str]) = (&["clippy", "--workspace"], &["test", "--workspace"]);
        let mut c = Collector::default();
        assert!(c.missing(&[a, b]).unwrap().contains("cargo clippy --workspace"));
        c.begin_args(a);
        assert_eq!(c.missing(&[a, b]).as_deref(), Some("`cargo test --workspace` did not run"), "a step that stopped before its build");
        c.begin_args(b);
        assert_eq!(c.missing(&[a, b]), None);
        // The gate's own list: the three builds every full gate makes.
        let mut g = Collector::default();
        for args in crate::gate::RECORD_REQUIRED_ARGS {
            g.begin_args(args);
        }
        assert_eq!(g.missing(crate::gate::RECORD_REQUIRED_ARGS), None);
        assert!(Collector::default().missing(crate::gate::RECORD_REQUIRED_ARGS).is_some());
    }

    #[test]
    fn prune_collector_finds_the_hash_of_an_uplifted_binary() {
        let t = tmp("uplift");
        let deps = t.join("gate").join("deps");
        put(&deps.join(format!("effectcraft_regress-{H1}.exe")), 10);
        put(&deps.join(format!("effectcraft_regress-{H2}.exe")), 11);
        std::fs::copy(deps.join(format!("effectcraft_regress-{H1}.exe")), t.join("gate").join("effectcraft-regress.exe")).unwrap();
        let mtime = std::fs::metadata(deps.join(format!("effectcraft_regress-{H1}.exe"))).unwrap().modified().unwrap();
        File::options().write(true).open(t.join("gate").join("effectcraft-regress.exe")).unwrap().set_modified(mtime).unwrap();
        let mut c = Collector::default();
        c.line(&json!({"reason": "compiler-artifact", "filenames": [t.join("gate").join("effectcraft-regress.exe")]}).to_string());
        assert_eq!(c.hashes.iter().cloned().collect::<Vec<_>>(), [H1]);
        let _ = std::fs::remove_dir_all(&t);
    }

    #[test]
    fn prune_record_round_trips() {
        let t = tmp("rec");
        let r = record(&t, live(&[H1]), &["foo"], SystemTime::now());
        assert_eq!(Record::parse(&r.to_json()).unwrap(), r);
        assert!(Record::parse("{}").is_err());
        let _ = std::fs::remove_dir_all(&t);
    }

    /// A fake gate profile: entries before the record (stale unless live) and after it.
    #[test]
    fn prune_plan_keeps_live_and_newer_units_and_deletes_the_rest() {
        let t = tmp("plan");
        let g = t.join("gate");
        let old = SystemTime::now() - Duration::from_secs(3600);
        let set_old = |p: &Path| {
            let f = File::options().write(true).open(p).or_else(|_| File::open(p)).unwrap();
            f.set_modified(old - Duration::from_secs(60)).unwrap();
        };
        // live (in the record), stale (old, not in it), newer (not in it, but after the start)
        for (name, h) in [("live", H1), ("stale", H2)] {
            for ext in ["rlib", "rmeta", "d"] {
                let p = g.join("deps").join(format!("lib{name}-{h}.{ext}"));
                put(&p, 100);
                set_old(&p);
            }
            put(&g.join("build").join(format!("{name}-{h}")).join("out").join("x"), 50);
            put(&g.join(".fingerprint").join(format!("{name}-{h}")).join("lib-x.json"), 5);
        }
        put(&g.join("deps").join(format!("libnewer-{H3}.rlib")), 7);
        put(&g.join(".fingerprint").join(format!("other-{H3}")).join("lib-x.json"), 5);
        put(&g.join("deps").join("nohash.pdb"), 3);
        // incremental: a live crate with two sessions; a crate no unit names (orphan)
        let inc = g.join("incremental");
        put(&inc.join("live-0abc").join("s-old-aaa-svh").join("q.bin"), 30);
        put(&inc.join("live-0abc").join("s-old-aaa.lock"), 0);
        std::thread::sleep(Duration::from_millis(20));
        put(&inc.join("live-0abc").join("s-new-bbb-svh").join("q.bin"), 40);
        put(&inc.join("live-0abc").join("s-new-bbb.lock"), 0);
        put(&inc.join("gone-0def").join("s-x-ccc-svh").join("q.bin"), 20);
        // Everything above was written before the record's start (whole seconds, so a little
        // ahead); the newer unit is written after it.
        let start = SystemTime::now() + Duration::from_secs(2);
        let newer = g.join("deps").join(format!("libnewer-{H3}.rlib"));
        File::options().write(true).open(&newer).unwrap().set_modified(start + Duration::from_secs(1)).unwrap();
        let rec = record(&t, live(&[H1]), &["live", "liblive"], start);
        let p = plan(&t, "gate", &rec, SystemTime::now(), &allowed(&t)).unwrap();
        assert_eq!(rels(&p, Group::Deps), [format!("deps/libstale-{H2}.d"), format!("deps/libstale-{H2}.rlib"), format!("deps/libstale-{H2}.rmeta")]);
        assert_eq!(rels(&p, Group::Build), [format!("build/stale-{H2}")]);
        assert_eq!(rels(&p, Group::Fingerprint), [format!(".fingerprint/stale-{H2}")], "only the fingerprints of deleted outputs");
        assert_eq!(rels(&p, Group::IncrementalSession), ["incremental/live-0abc/s-old-aaa-svh", "incremental/live-0abc/s-old-aaa.lock"]);
        assert_eq!(rels(&p, Group::IncrementalDir), ["incremental/gone-0def"]);
        assert_eq!(p.total(), 300 + 50 + 5 + 30 + 20);
        assert!(describe(&p, 1).contains("... and 2 more"));
        let (freed, errors) = execute(&p).unwrap();
        assert!(errors.is_empty(), "{errors:?}");
        assert_eq!(freed, p.total());
        assert!(g.join("deps").join(format!("liblive-{H1}.rlib")).is_file());
        assert!(g.join("deps").join(format!("libnewer-{H3}.rlib")).is_file());
        assert!(g.join("deps").join("nohash.pdb").is_file());
        assert!(g.join(".fingerprint").join(format!("other-{H3}")).is_dir());
        assert!(inc.join("live-0abc").join("s-new-bbb-svh").is_dir() && inc.join("live-0abc").join("s-new-bbb.lock").is_file());
        assert!(!g.join("deps").join(format!("libstale-{H2}.rlib")).exists());
        // A second run finds nothing.
        assert!(plan(&t, "gate", &rec, SystemTime::now(), &allowed(&t)).unwrap().items.is_empty());
        let _ = std::fs::remove_dir_all(&t);
    }

    #[test]
    fn prune_drops_incremental_dirs_idle_for_3_days() {
        let t = tmp("idle");
        let dir = t.join("gate").join("incremental").join("live-0abc");
        put(&dir.join("s-a-b-c").join("q.bin"), 9);
        let rec = record(&t, live(&[]), &["live"], SystemTime::now());
        let p = plan(&t, "gate", &rec, SystemTime::now(), &allowed(&t)).unwrap();
        assert!(p.items.is_empty(), "a live crate's fresh dir stays");
        let later = SystemTime::now() + INCREMENTAL_IDLE + Duration::from_secs(60);
        let rec = record(&t, live(&[]), &["live"], later - Duration::from_secs(60));
        let p = plan(&t, "gate", &rec, later, &allowed(&t)).unwrap();
        assert_eq!(rels(&p, Group::IncrementalDir), ["incremental/live-0abc"]);
        let _ = std::fs::remove_dir_all(&t);
    }

    fn set_mtime(p: &Path, t: SystemTime) {
        File::options().write(true).open(p).unwrap().set_modified(t).unwrap();
    }

    const DAY: Duration = Duration::from_secs(24 * 3600);

    /// The idle limit is 3 days, measured from the newest thing in the dir (a
    /// session's lock counts), not from the top level's own age.
    #[test]
    fn prune_incremental_idle_limit_is_three_days() {
        assert_eq!(INCREMENTAL_IDLE, 3 * DAY);
        let t = tmp("idle3");
        let inc = t.join("gate").join("incremental");
        for krate in ["idle-0a", "twodays-0b", "yesterday-0c"] {
            put(&inc.join(krate).join("s-a-b-c").join("q.bin"), 9);
            put(&inc.join(krate).join("s-a-b.lock"), 0);
        }
        // Everything on disk was written just now (an old top level); judge it 4 days later.
        let now = SystemTime::now() + 4 * DAY;
        set_mtime(&inc.join("twodays-0b").join("s-a-b.lock"), now - 2 * DAY);
        set_mtime(&inc.join("yesterday-0c").join("s-a-b.lock"), now - DAY);
        let rec = record(&t, live(&[]), &["idle", "twodays", "yesterday"], now);
        let p = plan(&t, "gate", &rec, now, &allowed(&t)).unwrap();
        assert_eq!(rels(&p, Group::IncrementalDir), ["incremental/idle-0a"], "idle 4 days goes; touched 2 days ago and yesterday stay");
        assert!(rels(&p, Group::IncrementalSession).is_empty());
        // Two days on, the dir touched 2 days before `now` is idle 4 days: it goes too.
        let later = now + 2 * DAY;
        let p = plan(&t, "gate", &rec, later, &allowed(&t)).unwrap();
        assert_eq!(rels(&p, Group::IncrementalDir), ["incremental/idle-0a", "incremental/twodays-0b"]);
        let _ = std::fs::remove_dir_all(&t);
    }

    /// A target with a record-less gate profile: cached units, incremental dirs, other profiles.
    fn changed_fixture(name: &str) -> crate::refs::Scratch {
        let t = tmp(name);
        let g = t.join("gate");
        put(&g.join("deps").join(format!("libstale-{H2}.rlib")), 100);
        put(&g.join("build").join(format!("stale-{H2}")).join("out").join("x"), 50);
        put(&g.join(".fingerprint").join(format!("stale-{H2}")).join("lib-x.json"), 5);
        put(&g.join("incremental").join("old-0abc").join("s-x-y-z").join("q.bin"), 30);
        put(&g.join("incremental").join("old-0abc").join("s-x-y.lock"), 0);
        // A crate no record names, but fresh: only a full gate's record may call it an orphan.
        put(&g.join("incremental").join("fresh-0def").join("s-a-b-c").join("q.bin"), 20);
        put(&g.join("incremental").join("fresh-0def").join("s-a-b.lock"), 0);
        put(&t.join("other").join("incremental").join("old-0abc").join("s-x-y-z").join("q.bin"), 11);
        put(&t.join("release").join("incremental").join("old-0abc").join("s-x-y-z").join("q.bin"), 12);
        t
    }

    /// The disk warning from a given free size: below 60 GB it names the fixes.
    #[test]
    fn the_disk_floor_warning_comes_from_the_free_size_alone() {
        const G: u64 = 1024 * 1024 * 1024;
        let t = Path::new(r"C:\x\target");
        assert_eq!(disk_floor_warning(None, t), None);
        assert_eq!(disk_floor_warning(Some(60 * G), t), None, "60 GB is enough");
        assert_eq!(disk_floor_warning(Some(500 * G), t), None);
        let w = disk_floor_warning(Some(42 * G), t).unwrap();
        assert!(w.contains("42") && w.contains("50 GB") && w.contains("prune-cache --delete") && w.contains("regress"), "{w}");
    }

    /// A target without a record file gets the incremental-only plan; with one,
    /// today's full plan (which also names the stale units); an unreadable record still refuses.
    #[test]
    fn prune_cache_without_a_record_plans_the_incremental_items_only() {
        let t = changed_fixture("no-record");
        let now = SystemTime::now() + 4 * DAY;
        let (p, incremental_only) = prune_plan(&t, now, &allowed(&t)).unwrap();
        assert!(incremental_only);
        assert!(p.items.iter().all(|i| matches!(i.group, Group::IncrementalDir | Group::IncrementalSession)));
        assert_eq!(rels(&p, Group::IncrementalDir), ["incremental/fresh-0def", "incremental/old-0abc"]);
        // With a record the plan is the full one: the stale units go too.
        let rec = record(&t, live(&[]), &[], now);
        std::fs::create_dir_all(t.join("regress-gate")).unwrap();
        std::fs::write(record_path(&t), rec.to_json()).unwrap();
        let (p, incremental_only) = prune_plan(&t, now, &allowed(&t)).unwrap();
        assert!(!incremental_only);
        assert!(!rels(&p, Group::Deps).is_empty(), "the full plan names the stale unit");
        // A record that cannot be read is not "no record".
        std::fs::write(record_path(&t), "not json").unwrap();
        assert!(prune_plan(&t, now, &allowed(&t)).is_err());
        let _ = std::fs::remove_dir_all(&t);
    }

    /// The `--changed` prune names incremental entries of the gate profile only.
    #[test]
    fn prune_incremental_plan_never_names_units_or_other_profiles() {
        let t = changed_fixture("changed-plan");
        let now = SystemTime::now() + 4 * DAY;
        let p = plan_incremental(&t, "gate", now, &allowed(&t)).unwrap();
        assert_eq!(p.profile_dir, t.join("gate"));
        assert_eq!(rels(&p, Group::IncrementalDir), ["incremental/fresh-0def", "incremental/old-0abc"], "both idle at `now`");
        for i in &p.items {
            assert!(matches!(i.group, Group::IncrementalDir | Group::IncrementalSession), "{:?}", i.group);
            let rel = i.path.strip_prefix(&p.profile_dir).unwrap();
            assert!(rel.starts_with("incremental"), "{}", rel.display());
        }
        let (freed, errors) = execute(&p).unwrap();
        assert!(errors.is_empty(), "{errors:?}");
        assert_eq!(freed, 30 + 20);
        let g = t.join("gate");
        assert!(g.join("deps").join(format!("libstale-{H2}.rlib")).is_file(), "units stay");
        assert!(g.join("build").join(format!("stale-{H2}")).is_dir() && g.join(".fingerprint").join(format!("stale-{H2}")).is_dir());
        assert!(t.join("other").join("incremental").join("old-0abc").is_dir() && t.join("release").join("incremental").join("old-0abc").is_dir());
        // Today nothing is idle and each dir has one session: nothing to do.
        let t2 = changed_fixture("changed-plan-fresh");
        assert!(plan_incremental(&t2, "gate", SystemTime::now(), &allowed(&t2)).unwrap().items.is_empty());
        for d in [t, t2] {
            let _ = std::fs::remove_dir_all(d);
        }
    }

    /// A directory junction `link` → `to` (no admin rights needed); `false` when `mklink` fails.
    #[cfg(windows)]
    fn junction(link: &Path, to: &Path) -> bool {
        let ok = Command::new("cmd").arg("/C").arg("mklink").arg("/J").arg(link).arg(to).output().is_ok_and(|o| o.status.success());
        ok && std::fs::symlink_metadata(link).is_ok_and(|m| m.file_type().is_symlink())
    }

    /// A junction in the gate profile (`gate` itself, `gate\incremental`,
    /// `gate\deps` or one crate dir) never lets a prune reach what it points at (here `release`,
    /// which must never be deleted): the lexical guard alone saw only `...\gate\...` paths.
    #[cfg(windows)]
    #[test]
    fn prune_never_follows_a_junction_out_of_the_profile() {
        let t = tmp("junction");
        let victim = t.join("release");
        let sessions = |d: &Path| {
            put(&d.join("s-a-b-c").join("q.bin"), 7);
            put(&d.join("s-d-e-f").join("q.bin"), 8);
        };
        sessions(&victim.join("incremental").join("victim-0aa"));
        put(&victim.join("deps").join(format!("libstale-{H2}.rlib")), 9);
        let now = SystemTime::now() + 4 * DAY;
        let rec = |t: &Path| record(t, live(&[]), &["victim"], SystemTime::now() + 4 * DAY);
        let g = t.join("gate");
        // 1. One crate dir of `gate\incremental` is a junction: it is skipped, not walked.
        std::fs::create_dir_all(g.join("incremental")).unwrap();
        if !junction(&g.join("incremental").join("victim-0aa"), &victim.join("incremental").join("victim-0aa")) {
            eprintln!("skipped: mklink /J failed");
            let _ = std::fs::remove_dir_all(&t);
            return;
        }
        for p in [plan_incremental(&t, "gate", SystemTime::now(), &allowed(&t)).unwrap(), plan_incremental(&t, "gate", now, &allowed(&t)).unwrap()] {
            assert!(p.items.is_empty(), "{:?}", p.items);
        }
        assert!(plan(&t, "gate", &rec(&t), now, &allowed(&t)).unwrap().items.is_empty());
        std::fs::remove_dir(g.join("incremental").join("victim-0aa")).unwrap();
        std::fs::remove_dir(g.join("incremental")).unwrap();
        // 2. `gate\incremental` and `gate\deps` are junctions: the plans refuse.
        assert!(junction(&g.join("incremental"), &victim.join("incremental")) && junction(&g.join("deps"), &victim.join("deps")));
        assert!(plan_incremental(&t, "gate", now, &allowed(&t)).unwrap_err().contains("link"));
        assert!(plan(&t, "gate", &rec(&t), now, &allowed(&t)).unwrap_err().contains("link"));
        std::fs::remove_dir(g.join("incremental")).unwrap();
        std::fs::remove_dir(g.join("deps")).unwrap();
        std::fs::remove_dir(&g).unwrap();
        // 3. `gate` itself is a junction to `release`.
        assert!(junction(&g, &victim));
        assert!(plan_incremental(&t, "gate", now, &allowed(&t)).unwrap_err().contains("link"));
        assert!(plan(&t, "gate", &rec(&t), now, &allowed(&t)).unwrap_err().contains("link"));
        std::fs::remove_dir(&g).unwrap();
        for s in ["s-a-b-c", "s-d-e-f"] {
            assert!(victim.join("incremental").join("victim-0aa").join(s).join("q.bin").is_file(), "{s}");
        }
        assert!(victim.join("deps").join(format!("libstale-{H2}.rlib")).is_file());
        let _ = std::fs::remove_dir_all(&t);
    }

    /// Every safety of `prune-cache` holds without a record.
    #[test]
    fn prune_incremental_plan_keeps_the_refusals() {
        let t = changed_fixture("changed-refuse");
        let now = SystemTime::now();
        for p in ["release", "debug", "x86_64-pc-windows-msvc", "Release"] {
            assert!(plan_incremental(&t, p, now, &allowed(&t)).unwrap_err().contains("profile"), "{p}");
        }
        let other = tmp("changed-refuse-other");
        let elsewhere = Allowed { main: other.to_path_buf(), lanes_parent: other.to_path_buf() };
        assert!(plan_incremental(&t, "gate", now, &elsewhere).unwrap_err().contains("only works in"));
        // The line a gate prints says why, and nothing is deleted.
        let line = incremental_prune_line(&t, "gate", now + 4 * DAY, &elsewhere);
        assert!(line.starts_with("prune: skipped (refusing"), "{line}");
        assert!(t.join("gate").join("incremental").join("old-0abc").is_dir());
        for d in [t.to_path_buf(), other.to_path_buf()] {
            let _ = std::fs::remove_dir_all(d);
        }
    }

    /// A cargo build holding the profile's lock: one "skipped" line, nothing deleted.
    #[test]
    fn prune_incremental_skips_while_a_build_holds_the_lock() {
        let t = changed_fixture("changed-lock");
        let g = t.join("gate");
        put(&g.join(".cargo-lock"), 0);
        let holder = File::options().read(true).write(true).open(g.join(".cargo-lock")).unwrap();
        holder.lock().unwrap();
        let now = SystemTime::now() + 4 * DAY;
        let line = incremental_prune_line(&t, "gate", now, &allowed(&t));
        assert!(line.starts_with("prune: skipped (a cargo build holds"), "{line}");
        assert!(!line.contains('\n'), "one line: {line}");
        assert!(g.join("incremental").join("old-0abc").is_dir(), "nothing deleted");
        holder.unlock().unwrap();
        drop(holder);
        let line = incremental_prune_line(&t, "gate", now, &allowed(&t));
        assert!(line.starts_with("prune: incremental cache: 2 entries, "), "{line}");
        assert!(!g.join("incremental").join("old-0abc").exists());
        let _ = std::fs::remove_dir_all(&t);
    }

    /// A failing run, a run without `--changed` and `--no-prune` prune nothing here.
    #[test]
    fn prune_incremental_only_after_a_passing_changed_run() {
        assert!(should_prune_incremental(true, true, false));
        assert!(!should_prune_incremental(false, true, false), "a failing run never prunes");
        assert!(!should_prune_incremental(true, false, false), "only `--changed` (a full gate has its own prune)");
        assert!(!should_prune_incremental(true, true, true), "--no-prune");
    }

    #[test]
    fn prune_refusals() {
        let t = tmp("refuse");
        let now = SystemTime::now();
        let ok = record(&t, live(&[]), &[], now);
        assert!(refusal(&t, "gate", &ok, now, &allowed(&t)).is_none());
        for p in ["release", "debug", "x86_64-pc-windows-msvc", "Release"] {
            assert!(refusal(&t, p, &ok, now, &allowed(&t)).unwrap().contains("profile"), "{p}");
        }
        // Too few hashes.
        let few = record(&t, (0..10).map(|i| format!("{i:016x}")).collect(), &[], now);
        assert!(refusal(&t, "gate", &few, now, &allowed(&t)).unwrap().contains("live hashes"));
        // Too old.
        let old = record(&t, live(&[]), &[], now - MAX_RECORD_AGE - Duration::from_secs(3600));
        assert!(refusal(&t, "gate", &old, now, &allowed(&t)).unwrap().contains("days old"));
        // A record for another dir.
        let other = tmp("refuse-other");
        let wrong = record(&other, live(&[]), &[], now);
        assert!(refusal(&t, "gate", &wrong, now, &allowed(&t)).unwrap().contains("the record is for"));
        // Not the main target nor a lane target.
        let elsewhere = Allowed { main: other.to_path_buf(), lanes_parent: other.to_path_buf() };
        assert!(refusal(&t, "gate", &ok, now, &elsewhere).unwrap().contains("only works in"));
        // A lane target beside the repo is allowed; another name there is not.
        let parent = t.parent().unwrap().to_path_buf();
        let lane = parent.join(format!("ec-lane-z{}-target", std::process::id()));
        std::fs::create_dir_all(&lane).unwrap();
        let lanes = Allowed { main: other.to_path_buf(), lanes_parent: parent.clone() };
        assert!(refusal(&lane, "gate", &record(&lane, live(&[]), &[], now), now, &lanes).is_none());
        assert!(refusal(&t, "gate", &ok, now, &lanes).unwrap().contains("only works in"));
        assert!(!is_lane_target_name("ec-lane--target") && !is_lane_target_name("ec-edge-fill") && is_lane_target_name("ec-lane-b-target"));
        // No record at all.
        assert!(read_record(&t).unwrap_err().contains("no record"));
        // plan() refuses too, before looking at anything.
        assert!(plan(&t, "release", &ok, now, &allowed(&t)).is_err());
        for d in [t.to_path_buf(), other.to_path_buf(), lane] {
            let _ = std::fs::remove_dir_all(d);
        }
    }

    #[test]
    fn prune_waits_for_a_running_build() {
        let t = tmp("lock");
        let g = t.join("gate");
        put(&g.join(".cargo-lock"), 0);
        let holder = File::options().read(true).write(true).open(g.join(".cargo-lock")).unwrap();
        holder.lock().unwrap();
        let p = Plan { profile_dir: g.clone(), items: Vec::new() };
        assert!(execute(&p).unwrap_err().contains("a cargo build holds"));
        holder.unlock().unwrap();
        assert_eq!(execute(&p).unwrap(), (0, Vec::new()));
        drop(holder);
        let _ = std::fs::remove_dir_all(&t);
    }

    #[test]
    fn prune_target_env_is_made_absolute_for_the_children() {
        let cwd = Path::new(r"C:\p\ec-lane-b");
        assert_eq!(absolute_target_env(Some(r"..\ec-lane-b-target".into()), cwd), Some(cwd.join(r"..\ec-lane-b-target")));
        assert_eq!(absolute_target_env(Some(r"D:\t".into()), cwd), Some(PathBuf::from(r"D:\t")));
        assert_eq!(absolute_target_env(Some("".into()), cwd), None, "an empty value is unset, as for cargo");
        assert_eq!(absolute_target_env(None, cwd), None);
    }

    #[test]
    fn prune_after_a_gate_only_when_it_passed_in_full() {
        assert!(should_prune(true, true, false));
        assert!(!should_prune(false, true, false), "a failing gate never prunes");
        assert!(!should_prune(true, false, false), "an --only run never prunes");
        assert!(!should_prune(true, true, true), "--no-prune");
    }

    #[test]
    fn size_table_adds_up_and_warns_past_the_cap() {
        let t = tmp("size");
        put(&t.join("effectcraft").join("target").join("gate").join("deps").join("a"), 1000);
        put(&t.join("effectcraft").join("target").join("debug").join("b"), 500);
        put(&t.join("effectcraft").join("target").join("CACHEDIR.TAG"), 10);
        put(&t.join("ec-lane-b-target").join("gate").join("c"), 300);
        put(&t.join("ec-lane-b").join("Cargo.toml"), 20);
        put(&t.join("runtime").join("x"), 40);
        let rows = measure(&t);
        let get = |l: &str| rows.iter().find(|r| r.label == l).map(|r| r.bytes);
        assert_eq!(get("effectcraft\\target"), Some(1510), "children and loose files add up");
        assert_eq!(get("effectcraft\\target\\gate"), Some(1000));
        assert_eq!(get("effectcraft\\target\\debug"), Some(500));
        assert_eq!(get("ec-lane-b-target"), Some(300));
        assert_eq!(get("ec-lane-b (worktree)"), Some(20));
        assert_eq!(get("runtime"), Some(40));
        let table = size_table(&rows, Some(5 * GB), 400);
        assert!(table.contains("drive free") && table.contains("5.0"), "{table}");
        assert!(table.contains("warning: effectcraft\\target is"), "{table}");
        assert!(!table.contains("warning: ec-lane-b-target"), "300 bytes is under the cap: {table}");
        assert!(!size_table(&rows, None, CAP_BYTES).contains("warning"));
        let _ = std::fs::remove_dir_all(&t);
    }
}

//! The persisted cost table: what each model takes in video memory on this
//! machine, kept across sessions so a new worker plans with measured numbers.
//!
//! Per model: `weights` (what its last load took), `loadMs` and, per [`Bucket`] of frame size, the
//! activation `peak` of a job (the deepest dip of free memory while it ran, less the weights it
//! loaded; [`crate::memory::PeakSampler`]). A job that runs several models (GMFSS's two graphs,
//! a restoration chain) keeps its peak under their ids joined by `+` ([`job_key`]). What an
//! unload for room gives back (ONNX Runtime's arena as grown by the largest frame of a session)
//! stays in the worker's process ([`crate::engine::Engine::expected_cost`]): carried into a new
//! session it would plan every first load at the old session's largest arena.
//!
//! - **Key** ([`CostKey`]): the GPU (`cuda:<name>`), its total memory, the build (worker version,
//!   CUDA build, ONNX Runtime version) and the registry (FNV-1a 64 over the sorted id, SHA-256 and
//!   size of every entry, [`registry_hash`]). A file with another key is ignored and replaced on
//!   the next write. The driver version can't be part of the key (no safe API for it), so
//!   entries older than [`MAX_AGE_SECS`] are dropped when the file is read. a worker
//!   whose kernels lack bf16 adds its speech models' precision to the build
//!   ([`effectcraft_ml_protocol::precision::cost_suffix`]; none with bf16, the key of before), and
//!   the file keeps one table per card: the last writer's at the top level (the form of before),
//!   up to [`MAX_OTHERS`] other cards' in `others`; another build or registry on the same card
//!   (`gpu` and `vramTotal`) still replaces that card's table, so the main and the sm75 worker on
//!   one card replace each other's.
//! - **File**: `%LOCALAPPDATA%\Hollistic\ml-costs.json` (`--costs` / `EFFECTCRAFT_ML_COSTS`,
//!   [`crate::config::default_costs_path`]). A missing file is an empty table; a damaged one is
//!   an empty table and one warning.
//! - **Writes** ([`CostTable::save`]): at most every [`SAVE_EVERY`] after a change and at
//!   shutdown. Each write takes a lock file, re-reads the file, merges (per model, and per model
//!   and bucket, the newer `updated` wins), writes `ml-costs.json.tmp-<pid>` and renames it over
//!   the file: two workers never tear it or lose each other's entries.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Deserializer, Serialize};

use crate::memory::Bucket;
use crate::models::Registry;

/// Entries not updated for this long are dropped when the table is read (30 days).
pub const MAX_AGE_SECS: u64 = 30 * 24 * 3600;
/// The least time between two writes after changes.
pub const SAVE_EVERY: Duration = Duration::from_secs(30);
/// The table's format.
pub const VERSION: u32 = 1;
/// The most other cards' tables a file keeps besides the top one.
pub const MAX_OTHERS: usize = 4;
/// How long a write waits for another worker's lock file.
const LOCK_WAIT: Duration = Duration::from_secs(2);
/// A lock file older than this was left by a worker that died while writing.
const LOCK_STALE: Duration = Duration::from_secs(10);

/// Seconds since the Unix epoch now (0 when the clock is before it).
pub fn now_secs() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

/// What the measured numbers are valid for (see the module docs).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct CostKey {
    /// The device label: `cuda:<GPU name>` (or `cpu`).
    pub gpu: String,
    pub vram_total: u64,
    /// `<worker version>+cuda:<bool>+ort:<ONNX Runtime version>`.
    pub build: String,
    /// [`registry_hash`] as 16 hex digits.
    pub registry: String,
}

/// A job's activation peak at one size bucket.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct Peak {
    pub bytes: u64,
    /// A moving average of the job's run time.
    pub run_ms: u64,
    /// Runs measured.
    pub runs: u64,
    /// When last measured (Unix seconds).
    pub updated: u64,
    /// The retry level jobs of this size start at ([`crate::plan::levels`]):
    /// raised when a job ran out of memory and finished one level smaller. Absent: 0.
    #[serde(skip_serializing_if = "is_zero")]
    pub level: u8,
}

fn is_zero(n: &u8) -> bool {
    *n == 0
}

/// What one model (or one multi-model job, [`job_key`]) costs.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct ModelCost {
    /// What its last load took (0: not measured).
    pub weights: u64,
    pub load_ms: u64,
    #[serde(deserialize_with = "known_buckets")]
    pub peaks: BTreeMap<Bucket, Peak>,
    /// When `weights` and `loadMs` last changed (Unix seconds).
    pub updated: u64,
}

impl ModelCost {
    fn is_empty(&self) -> bool {
        self.weights == 0 && self.peaks.is_empty()
    }
}

/// Peaks of buckets this build knows (a newer worker's `batch-8` is skipped, not an error).
fn known_buckets<'de, D: Deserializer<'de>>(d: D) -> Result<BTreeMap<Bucket, Peak>, D::Error> {
    let raw = BTreeMap::<String, Peak>::deserialize(d)?;
    Ok(raw.into_iter().filter_map(|(k, p)| Bucket::parse(&k).map(|b| (b, p))).collect())
}

/// The table (see the module docs).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CostTable {
    #[serde(default)]
    pub version: u32,
    #[serde(default)]
    pub key: CostKey,
    #[serde(default)]
    pub models: BTreeMap<String, ModelCost>,
}

/// The id a job's peak is kept under: its models' ids, sorted, joined by `+`.
pub fn job_key(models: &[String]) -> String {
    let mut ids: Vec<&str> = models.iter().map(String::as_str).collect();
    ids.sort_unstable();
    ids.dedup();
    ids.join("+")
}

/// FNV-1a 64 over `bytes`, continuing from `h`.
fn fnv1a(mut h: u64, bytes: &[u8]) -> u64 {
    for b in bytes {
        h ^= u64::from(*b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// FNV-1a 64 over the sorted (id, SHA-256, size) of `registry`'s entries, as 16 hex digits: a
/// changed export (another file under the same id) starts its numbers fresh.
pub fn registry_hash(registry: &Registry) -> String {
    let mut entries: Vec<(&str, &str, u64)> = registry.all().iter().map(|s| (s.id.as_str(), s.sha256.as_str(), s.size)).collect();
    entries.sort_unstable();
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for (id, sha, size) in entries {
        h = fnv1a(h, id.as_bytes());
        h = fnv1a(h, &[0]);
        h = fnv1a(h, sha.to_ascii_lowercase().as_bytes());
        h = fnv1a(h, &[0]);
        h = fnv1a(h, &size.to_le_bytes());
    }
    format!("{h:016x}")
}

/// The build part of the key: `hello`'s worker version, CUDA build and ONNX Runtime version.
pub fn build_label(worker: &str, cuda_build: bool, onnxruntime: Option<&str>) -> String {
    format!("{worker}+cuda:{cuda_build}+ort:{}", onnxruntime.unwrap_or("none"))
}

/// Why a read gave an empty table (logged by the caller).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Fresh {
    /// Read: the file's entries for this key (`n` models).
    Read(usize),
    /// No file yet.
    Missing,
    /// The file is for another GPU, build or registry (replaced on the next write).
    OtherKey(CostKey),
    /// The file couldn't be read or parsed.
    Damaged(String),
}

/// Another card's table in the file ([`CostFile::others`]).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct Keyed {
    #[serde(default)]
    key: CostKey,
    #[serde(default)]
    models: BTreeMap<String, ModelCost>,
}

/// The file: the last writer's table at the top level (the form of earlier versions,
/// which older workers and the host's `remembered_card` read) and the other cards' tables in
/// `others` (absent when there are none, so a one-card file is written as before).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct CostFile {
    #[serde(default)]
    version: u32,
    #[serde(default)]
    key: CostKey,
    #[serde(default)]
    models: BTreeMap<String, ModelCost>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    others: Vec<Keyed>,
}

impl CostFile {
    /// The file's table for `key` (the top one or one of `others`).
    fn table(&self, key: &CostKey) -> Option<CostTable> {
        if self.key == *key {
            return Some(CostTable { version: VERSION, key: self.key.clone(), models: self.models.clone() });
        }
        self.others.iter().find(|o| o.key == *key).map(|o| CostTable { version: VERSION, key: o.key.clone(), models: o.models.clone() })
    }
}

/// The same card (another build or registry on it replaces its table, as before).
fn same_card(a: &CostKey, b: &CostKey) -> bool {
    a.gpu == b.gpu && a.vram_total == b.vram_total
}

/// When `models` was last measured (the newest `updated` in it).
fn newest(models: &BTreeMap<String, ModelCost>) -> u64 {
    models.values().flat_map(|m| std::iter::once(m.updated).chain(m.peaks.values().map(|p| p.updated))).max().unwrap_or(0)
}

/// The file at `path`: `Ok(None)` when there is none.
fn read(path: &Path) -> Result<Option<CostFile>, String> {
    let text = match std::fs::read_to_string(path) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(format!("{}: {e}", path.display())),
    };
    serde_json::from_str::<CostFile>(&text).map(Some).map_err(|e| format!("{}: {e}", path.display()))
}

impl CostTable {
    /// An empty table for `key`.
    pub fn new(key: CostKey) -> CostTable {
        CostTable { version: VERSION, key, models: BTreeMap::new() }
    }

    /// The table in `path` for `key`, its entries older than [`MAX_AGE_SECS`] at `now` dropped;
    /// an empty one (and why) when there is no file, it is for another key, or it is damaged.
    pub fn load(path: &Path, key: CostKey, now: u64) -> (CostTable, Fresh) {
        match read(path) {
            // The top table or another card's in `others`.
            Ok(Some(f)) => match f.table(&key) {
                Some(mut t) => {
                    t.age(now);
                    let n = t.models.len();
                    (t, Fresh::Read(n))
                }
                None => (CostTable::new(key), Fresh::OtherKey(f.key)),
            },
            Ok(None) => (CostTable::new(key), Fresh::Missing),
            Err(e) => (CostTable::new(key), Fresh::Damaged(e)),
        }
    }

    /// Drop what wasn't updated within [`MAX_AGE_SECS`] before `now`.
    pub fn age(&mut self, now: u64) {
        let cutoff = now.saturating_sub(MAX_AGE_SECS);
        self.models.retain(|_, m| {
            m.peaks.retain(|_, p| p.updated >= cutoff);
            if m.updated < cutoff {
                (m.weights, m.load_ms, m.updated) = (0, 0, 0);
            }
            !m.is_empty()
        });
    }

    /// Take `other`'s entries where they are newer than this table's (per model for the load
    /// numbers, per model and bucket for the peaks; a tie keeps this table's).
    pub fn merge(&mut self, other: &CostTable) {
        for (id, theirs) in &other.models {
            let mine = self.models.entry(id.clone()).or_default();
            if theirs.updated > mine.updated {
                (mine.weights, mine.load_ms, mine.updated) = (theirs.weights, theirs.load_ms, theirs.updated);
            }
            for (b, p) in &theirs.peaks {
                match mine.peaks.get(b) {
                    Some(m) if m.updated >= p.updated => {}
                    _ => {
                        mine.peaks.insert(*b, *p);
                    }
                }
            }
        }
    }

    /// Write the table to `path` (see the module docs): under the lock file, merged with what
    /// the file holds for the same key, through a temporary file renamed over it. This table then
    /// holds the merged entries too.
    pub fn save(&mut self, path: &Path, now: u64) -> Result<(), String> {
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        }
        let _lock = FileLock::take(path);
        let mut merged = self.clone();
        merged.version = VERSION;
        let file = match read(path) {
            Ok(f) => f.unwrap_or_default(),
            // A damaged file is replaced.
            Err(e) => {
                log::warn!("cost table: replacing {e}");
                CostFile::default()
            }
        };
        if let Some(theirs) = file.table(&self.key) {
            merged.merge(&theirs);
        }
        merged.age(now);
        // This table on top; the other cards' (the old top among them) kept in
        // `others`, aged, the newest first; the same card's other builds replaced, as before.
        let mut others: Vec<Keyed> = std::iter::once(Keyed { key: file.key.clone(), models: file.models.clone() })
            .chain(file.others.iter().cloned())
            .filter(|o| !same_card(&o.key, &self.key) && o.key != CostKey::default())
            .filter_map(|o| {
                let mut t = CostTable { version: VERSION, key: o.key, models: o.models };
                t.age(now);
                (!t.models.is_empty()).then_some(Keyed { key: t.key, models: t.models })
            })
            .collect();
        others.sort_by_key(|o| std::cmp::Reverse(newest(&o.models)));
        others.truncate(MAX_OTHERS);
        let out = CostFile { version: VERSION, key: merged.key.clone(), models: merged.models.clone(), others };
        let text = serde_json::to_string_pretty(&out).map_err(|e| format!("could not encode the cost table: {e}"))?;
        write_atomic(path, text.as_bytes())?;
        *self = merged;
        Ok(())
    }

    /// The model's measured load (`weights`), when there is one.
    pub fn weights(&self, id: &str) -> Option<u64> {
        self.models.get(id).map(|m| m.weights).filter(|w| *w > 0)
    }

    /// How long the model's last load took, when measured.
    pub fn load_ms(&self, id: &str) -> Option<u64> {
        self.models.get(id).filter(|m| m.weights > 0).map(|m| m.load_ms)
    }

    /// The peak of the job `key` ([`job_key`]) at `bucket`.
    pub fn peak(&self, key: &str, bucket: Bucket) -> Option<Peak> {
        self.models.get(key).and_then(|m| m.peaks.get(&bucket)).copied()
    }

    /// The retry level the job `key` starts at for `bucket` (0: none recorded).
    pub fn level(&self, key: &str, bucket: Bucket) -> u8 {
        self.peak(key, bucket).map_or(0, |p| p.level)
    }

    /// A job of `key` at `bucket` finished at retry `level`: later jobs start
    /// there. A new level forgets the peak measured at the old one (the next run measures it
    /// afresh, [`Self::note_peak`] with no runs replaces).
    pub fn note_level(&mut self, key: &str, bucket: Bucket, level: u8, now: u64) {
        let m = self.models.entry(key.to_string()).or_default();
        let p = m.peaks.entry(bucket).or_default();
        if p.level != level {
            *p = Peak { level, ..Peak::default() };
        }
        p.updated = now;
    }

    /// A load of `id` took `weights` bytes and `load_ms`.
    pub fn note_load(&mut self, id: &str, weights: u64, load_ms: u64, now: u64) {
        let m = self.models.entry(id.to_string()).or_default();
        (m.weights, m.load_ms, m.updated) = (weights, load_ms, now);
    }

    /// A job of `key` at `bucket` peaked at `bytes` and ran `run_ms`. The first run at a bucket
    /// since its models loaded (`cold`) replaces the peak (it grows ONNX Runtime's arena: what a
    /// fresh load needs); a later run only raises it (a later run of a model whose arena kept that
    /// memory dips less).
    pub fn note_peak(&mut self, key: &str, bucket: Bucket, bytes: u64, run_ms: u64, cold: bool, now: u64) {
        let m = self.models.entry(key.to_string()).or_default();
        let p = m.peaks.entry(bucket).or_default();
        if cold || p.runs == 0 || bytes > p.bytes {
            p.bytes = bytes;
        }
        p.run_ms = if p.runs == 0 { run_ms } else { (p.run_ms.saturating_mul(3).saturating_add(run_ms)) / 4 };
        p.runs = p.runs.saturating_add(1);
        p.updated = now;
    }
}

/// Write `bytes` to `path` through `<path>.tmp-<pid>` renamed over it (a reader sees the old file
/// or the new one, never a part).
fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let tmp = sibling(path, &format!(".tmp-{}", std::process::id()));
    let res = (|| -> std::io::Result<()> {
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
        drop(f);
        // A virus scanner may hold the old file a moment: try again briefly.
        let mut tries = 0;
        loop {
            match std::fs::rename(&tmp, path) {
                Ok(()) => return Ok(()),
                Err(e) if tries < 5 => {
                    tries += 1;
                    log::debug!("cost table: rename failed ({e}), retrying");
                    std::thread::sleep(Duration::from_millis(20));
                }
                Err(e) => return Err(e),
            }
        }
    })();
    res.map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        format!("{}: {e}", path.display())
    })
}

/// `path` with `suffix` added to its file name.
fn sibling(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path.file_name().map(|n| n.to_os_string()).unwrap_or_default();
    name.push(suffix);
    path.with_file_name(name)
}

/// `<path>.lock`, held while one worker writes (removed when dropped). Not getting it within
/// [`LOCK_WAIT`] writes anyway: the rename still keeps the file whole.
struct FileLock(Option<PathBuf>);

impl FileLock {
    fn take(path: &Path) -> FileLock {
        let lock = sibling(path, ".lock");
        let start = Instant::now();
        loop {
            match std::fs::OpenOptions::new().write(true).create_new(true).open(&lock) {
                Ok(mut f) => {
                    let _ = writeln!(f, "{}", std::process::id());
                    return FileLock(Some(lock));
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    let stale = std::fs::metadata(&lock).and_then(|m| m.modified()).ok().and_then(|t| t.elapsed().ok()).is_some_and(|age| age > LOCK_STALE);
                    if stale {
                        let _ = std::fs::remove_file(&lock);
                        continue;
                    }
                    if start.elapsed() >= LOCK_WAIT {
                        log::warn!("cost table: {} is still held; writing without it", lock.display());
                        return FileLock(None);
                    }
                    std::thread::sleep(Duration::from_millis(10));
                }
                Err(e) => {
                    log::debug!("cost table: no lock file ({e})");
                    return FileLock(None);
                }
            }
        }
    }
}

impl Drop for FileLock {
    fn drop(&mut self) {
        if let Some(p) = self.0.take() {
            let _ = std::fs::remove_file(p);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{spec, temp};

    const GB: u64 = 1_000_000_000;
    const DAY: u64 = 24 * 3600;

    fn key(gpu: &str) -> CostKey {
        CostKey { gpu: gpu.into(), vram_total: 16 * GB, build: build_label("0.10.0", true, Some("1.24")), registry: "00ff".into() }
    }

    #[test]
    fn job_keys_sort_and_join() {
        assert_eq!(job_key(&["b".into(), "a".into(), "b".into()]), "a+b");
        assert_eq!(job_key(&["rife".into()]), "rife");
        assert_eq!(job_key(&[]), "");
    }

    #[test]
    fn the_registry_hash_changes_with_any_file() {
        let mut a = Registry::default();
        a.add(spec("x", b"one")).unwrap();
        a.add(spec("y", b"two")).unwrap();
        let mut b = Registry::default();
        b.add(spec("y", b"two")).unwrap();
        b.add(spec("x", b"one")).unwrap();
        assert_eq!(registry_hash(&a), registry_hash(&b), "order doesn't matter");
        assert_eq!(registry_hash(&a).len(), 16);
        let mut c = Registry::default();
        c.add(spec("x", b"one!")).unwrap();
        c.add(spec("y", b"two")).unwrap();
        assert_ne!(registry_hash(&a), registry_hash(&c), "another export under the same id");
    }

    /// A cold run replaces the peak, a warm one only raises it; run times average.
    #[test]
    fn peaks_follow_cold_runs_and_only_rise_when_warm() {
        let mut t = CostTable::new(key("cuda:x"));
        t.note_peak("rife", Bucket::P1080, 6 * GB, 100, true, 10);
        t.note_peak("rife", Bucket::P1080, GB, 20, false, 11);
        assert_eq!(t.peak("rife", Bucket::P1080).map(|p| (p.bytes, p.runs, p.updated)), Some((6 * GB, 2, 11)));
        assert_eq!(t.peak("rife", Bucket::P1080).map(|p| p.run_ms), Some(80));
        t.note_peak("rife", Bucket::P1080, 7 * GB, 20, false, 12);
        assert_eq!(t.peak("rife", Bucket::P1080).map(|p| p.bytes), Some(7 * GB));
        t.note_peak("rife", Bucket::P1080, 5 * GB, 20, true, 13);
        assert_eq!(t.peak("rife", Bucket::P1080).map(|p| p.bytes), Some(5 * GB));
        assert_eq!(t.peak("rife", Bucket::P2160), None);
        assert_eq!(t.weights("rife"), None, "a peak alone measures no load");
        t.note_load("rife", GB / 10, 900, 14);
        assert_eq!((t.weights("rife"), t.load_ms("rife")), (Some(GB / 10), Some(900)));
        assert_eq!(t.load_ms("depth"), None);
    }

    /// Two tables saved in turn to one file keep both models (and the newer peak of one both have).
    #[test]
    fn two_writers_merge() {
        let d = temp("costs-merge");
        let path = d.join("ml-costs.json");
        let mut a = CostTable::new(key("cuda:x"));
        let mut b = CostTable::new(key("cuda:x"));
        a.note_load("rife", GB, 500, 100);
        a.note_peak("shared", Bucket::P1080, GB, 10, true, 100);
        b.note_load("depth", 2 * GB, 900, 101);
        b.note_peak("shared", Bucket::P1080, 3 * GB, 10, true, 105);
        a.save(&path, 200).unwrap();
        b.save(&path, 200).unwrap();
        a.note_load("rife", GB + 1, 600, 110);
        a.save(&path, 200).unwrap();
        let (t, how) = CostTable::load(&path, key("cuda:x"), 200);
        assert_eq!(how, Fresh::Read(3));
        assert_eq!(t.weights("rife"), Some(GB + 1));
        assert_eq!(t.weights("depth"), Some(2 * GB));
        assert_eq!(t.peak("shared", Bucket::P1080).map(|p| p.bytes), Some(3 * GB), "the newer peak");
        // The writer learns the other's entries too.
        assert_eq!(a.weights("depth"), Some(2 * GB));
        // No temporary or lock file is left behind.
        let left: Vec<String> = std::fs::read_dir(&d).unwrap().filter_map(|e| e.ok()).map(|e| e.file_name().to_string_lossy().into_owned()).collect();
        assert_eq!(left, ["ml-costs.json"]);
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A file for another GPU (or build, or registry) is ignored, then replaced on the next write
    /// (another card's table moves into `others`).
    #[test]
    fn another_gpu_starts_fresh() {
        let d = temp("costs-key");
        let path = d.join("ml-costs.json");
        let mut a = CostTable::new(key("cuda:old card"));
        a.note_load("rife", GB, 500, 100);
        a.save(&path, 100).unwrap();
        let (mut t, how) = CostTable::load(&path, key("cuda:new card"), 100);
        assert!(matches!(&how, Fresh::OtherKey(k) if k.gpu == "cuda:old card"), "{how:?}");
        assert!(t.models.is_empty());
        t.note_load("depth", GB, 500, 101);
        t.save(&path, 101).unwrap();
        let (t, _) = CostTable::load(&path, key("cuda:new card"), 101);
        assert_eq!((t.weights("depth"), t.weights("rife")), (Some(GB), None));
        let _ = std::fs::remove_dir_all(&d);
    }

    /// Two workers on two cards (two keys) saving into one file keep both tables:
    /// the last writer's on top (what older readers see), the other's in `others`.
    #[test]
    fn two_cards_keep_their_own_tables_in_one_file() {
        let d = temp("costs-two-cards");
        let path = d.join("ml-costs.json");
        let mut a = CostTable::new(key("cuda:RTX 5060 Ti"));
        let mut b = CostTable::new(CostKey { vram_total: 11 * GB, ..key("cuda:RTX 2080 Ti") });
        a.note_load("rife", GB, 500, 100);
        b.note_load("fill", 3 * GB, 900, 101);
        a.save(&path, 200).unwrap();
        b.save(&path, 200).unwrap();
        a.note_load("depth", 2 * GB, 700, 102);
        a.save(&path, 200).unwrap();
        let (ta, how) = CostTable::load(&path, a.key.clone(), 200);
        assert_eq!((how, ta.weights("rife"), ta.weights("depth"), ta.weights("fill")), (Fresh::Read(2), Some(GB), Some(2 * GB), None));
        let (tb, how) = CostTable::load(&path, b.key.clone(), 200);
        assert_eq!((how, tb.weights("fill"), tb.weights("rife")), (Fresh::Read(1), Some(3 * GB), None));
        let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(v["key"]["gpu"], "cuda:RTX 5060 Ti", "the last writer is on top");
        assert_eq!(v["others"][0]["key"]["gpu"], "cuda:RTX 2080 Ti");
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A file with one card's table is written as in earlier versions (no `others`), and a
    /// file of earlier versions reads; another build on the same card replaces its table, as before.
    #[test]
    fn one_card_writes_the_file_of_before() {
        let d = temp("costs-one-card");
        let path = d.join("ml-costs.json");
        let mut a = CostTable::new(key("cuda:x"));
        a.note_load("rife", GB, 500, 100);
        a.save(&path, 200).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        assert_eq!(text, serde_json::to_string_pretty(&a).unwrap(), "byte-for-byte the table's own form");
        assert!(!text.contains("others"));
        let newer = CostKey { build: build_label("0.11.0", true, Some("1.24")), ..key("cuda:x") };
        let mut b = CostTable::new(newer.clone());
        b.note_load("depth", GB, 500, 101);
        b.save(&path, 200).unwrap();
        assert!(!std::fs::read_to_string(&path).unwrap().contains("others"), "the same card's older build is replaced");
        assert!(matches!(CostTable::load(&path, key("cuda:x"), 200).1, Fresh::OtherKey(_)));
        let _ = std::fs::remove_dir_all(&d);
    }

    /// At most [`MAX_OTHERS`] other cards are kept, the most recently measured.
    #[test]
    fn other_cards_are_bounded() {
        let d = temp("costs-bounded");
        let path = d.join("ml-costs.json");
        for i in 0..7u64 {
            let mut t = CostTable::new(key(&format!("cuda:card {i}")));
            t.note_load("rife", GB, 500, 100 + i);
            t.save(&path, 200).unwrap();
        }
        let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(v["key"]["gpu"], "cuda:card 6");
        let others: Vec<&str> = v["others"].as_array().unwrap().iter().filter_map(|o| o["key"]["gpu"].as_str()).collect();
        assert_eq!(others, ["cuda:card 5", "cuda:card 4", "cuda:card 3", "cuda:card 2"]);
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A damaged file reads as an empty table with a reason (logged once by the engine), and the
    /// next write replaces it; a missing one is empty without a reason to warn about.
    #[test]
    fn a_corrupt_file_reads_empty() {
        let d = temp("costs-corrupt");
        let path = d.join("ml-costs.json");
        assert_eq!(CostTable::load(&path, key("cuda:x"), 0).1, Fresh::Missing);
        std::fs::write(&path, b"{\"key\": {\"gpu\": 7").unwrap();
        let (mut t, how) = CostTable::load(&path, key("cuda:x"), 0);
        assert!(matches!(how, Fresh::Damaged(_)), "{how:?}");
        assert!(t.models.is_empty());
        t.note_load("rife", GB, 1, 5);
        t.save(&path, 5).unwrap();
        assert_eq!(CostTable::load(&path, key("cuda:x"), 5).1, Fresh::Read(1));
        // Unknown buckets (a newer worker's) are skipped, not an error.
        let text = r#"{"version":1,"key":{"gpu":"cuda:x","vramTotal":16000000000,"build":"0.10.0+cuda:true+ort:1.24","registry":"00ff"},
            "models":{"w":{"weights":5,"peaks":{"batch-8":{"bytes":9},"1080p":{"bytes":7,"updated":5}},"updated":5}}}"#;
        std::fs::write(&path, text).unwrap();
        let (t, how) = CostTable::load(&path, key("cuda:x"), 5);
        assert_eq!(how, Fresh::Read(1));
        assert_eq!(t.peak("w", Bucket::P1080).map(|p| p.bytes), Some(7));
        let _ = std::fs::remove_dir_all(&d);
    }

    /// Entries older than 30 days are dropped when read (per peak and per load record).
    #[test]
    fn old_entries_age_out() {
        let d = temp("costs-age");
        let path = d.join("ml-costs.json");
        let now = 100 * DAY;
        let mut t = CostTable::new(key("cuda:x"));
        t.note_load("stale", GB, 1, now - 31 * DAY);
        t.note_load("fresh", GB, 1, now - 29 * DAY);
        t.note_peak("fresh", Bucket::P720, GB, 1, true, now - 40 * DAY);
        t.note_peak("fresh", Bucket::P1080, GB, 1, true, now - DAY);
        t.note_peak("peaks-only", Bucket::P2160, GB, 1, true, now - 31 * DAY);
        t.save(&path, now - 29 * DAY).unwrap();
        let (t, _) = CostTable::load(&path, key("cuda:x"), now);
        assert_eq!(t.models.keys().collect::<Vec<_>>(), ["fresh"]);
        assert_eq!(t.peak("fresh", Bucket::P720), None);
        assert!(t.peak("fresh", Bucket::P1080).is_some());
        assert_eq!(t.weights("fresh"), Some(GB));
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A lock file left by a worker that died is taken over; a live one makes the write wait.
    #[test]
    fn a_stale_lock_file_doesnt_block_writes() {
        let d = temp("costs-lock");
        let path = d.join("ml-costs.json");
        let lock = sibling(&path, ".lock");
        std::fs::write(&lock, b"1").unwrap();
        let old = SystemTime::now() - Duration::from_secs(60);
        std::fs::File::options().write(true).open(&lock).unwrap().set_modified(old).unwrap();
        let mut t = CostTable::new(key("cuda:x"));
        t.note_load("rife", GB, 1, 1);
        t.save(&path, 1).unwrap();
        assert!(!lock.exists());
        assert_eq!(CostTable::load(&path, key("cuda:x"), 1).1, Fresh::Read(1));
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A retry level is kept per job and bucket: a new level forgets the old
    /// level's peak, the same level keeps it; it survives a save and a read, and a file from
    /// before levels reads as level 0.
    #[test]
    fn retry_levels_are_kept_per_bucket_and_reset_the_peak() {
        let d = temp("costs-level");
        let path = d.join("ml-costs.json");
        let mut t = CostTable::new(key("cuda:x"));
        t.note_peak("compact-fp16", Bucket::P2160, 9 * GB, 400, true, 10);
        assert_eq!(t.level("compact-fp16", Bucket::P2160), 0);
        t.note_level("compact-fp16", Bucket::P2160, 2, 11);
        assert_eq!(t.level("compact-fp16", Bucket::P2160), 2);
        assert_eq!(t.peak("compact-fp16", Bucket::P2160).map(|p| (p.bytes, p.runs)), Some((0, 0)), "the level-0 peak is gone");
        t.note_peak("compact-fp16", Bucket::P2160, 2 * GB, 900, false, 12);
        assert_eq!(t.peak("compact-fp16", Bucket::P2160).map(|p| (p.bytes, p.runs, p.level)), Some((2 * GB, 1, 2)), "measured afresh at the new level");
        t.note_level("compact-fp16", Bucket::P2160, 2, 13);
        assert_eq!(t.peak("compact-fp16", Bucket::P2160).map(|p| p.bytes), Some(2 * GB), "the same level keeps its peak");
        assert_eq!(t.level("compact-fp16", Bucket::P1080), 0, "other sizes are unaffected");
        assert_eq!(t.level("nope", Bucket::P2160), 0);
        t.save(&path, 13).unwrap();
        let (back, _) = CostTable::load(&path, key("cuda:x"), 13);
        assert_eq!(back.level("compact-fp16", Bucket::P2160), 2);
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.contains("\"level\": 2"), "{text}");
        let old: Peak = serde_json::from_str(r#"{"bytes": 5, "runMs": 1, "runs": 1, "updated": 1}"#).unwrap();
        assert_eq!(old.level, 0);
        assert!(!serde_json::to_string(&old).unwrap().contains("level"), "level 0 is left out");
        let _ = std::fs::remove_dir_all(&d);
    }
}

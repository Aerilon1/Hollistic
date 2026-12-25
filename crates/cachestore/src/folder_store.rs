//! A scanning [`Store`] for cache files this crate doesn't write: the conformed audio
//! (`*.ecaf`), the waveform peaks (`Peaks\*.ecpk`) and the transcripts (`*.json`).
//!
//! - One folder, one extension, files directly in that folder only (subfolders are never
//!   entered, other extensions never touched).
//! - Last use = the file's modified time (LRU by mtime).
//! - Pinned prefixes (set by the engine: the open project's footage) are never evicted or purged.
//! - It only reads and deletes: no data is ever written into the folder.

use std::path::{Path, PathBuf};
use std::sync::{PoisonError, RwLock};
use std::time::SystemTime;

use crate::kind::Kind;
use crate::store::{Store, Usage};

/// See the module docs.
pub struct FolderStore {
    kind: Kind,
    dir: PathBuf,
    /// Lower case, without the dot.
    ext: String,
    pins: RwLock<Vec<String>>,
}

/// One cache file.
struct Entry {
    path: PathBuf,
    bytes: u64,
    time: SystemTime,
    pinned: bool,
}

impl FolderStore {
    /// The `ext` files (case-insensitive, with or without the dot) directly in `dir`, as `kind`.
    pub fn new(kind: Kind, dir: impl Into<PathBuf>, ext: &str) -> FolderStore {
        FolderStore { kind, dir: dir.into(), ext: ext.trim_start_matches('.').to_ascii_lowercase(), pins: RwLock::new(vec![]) }
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Files whose name starts with one of `prefixes` are never evicted or purged (empty
    /// prefixes are ignored). Replaces the earlier pins.
    pub fn set_pinned_prefixes(&self, prefixes: Vec<String>) {
        let p: Vec<String> = prefixes.into_iter().filter(|p| !p.is_empty()).collect();
        *self.pins.write().unwrap_or_else(PoisonError::into_inner) = p;
    }

    pub fn pinned_prefixes(&self) -> Vec<String> {
        self.pins.read().unwrap_or_else(PoisonError::into_inner).clone()
    }

    /// The store's files, oldest first.
    fn scan(&self) -> Vec<Entry> {
        let pins = self.pinned_prefixes();
        let mut out = vec![];
        let Ok(rd) = std::fs::read_dir(&self.dir) else { return out };
        for f in rd.flatten() {
            let path = f.path();
            let ext_ok = path.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case(&self.ext));
            if !ext_ok {
                continue;
            }
            // `file_type` doesn't follow links: a link or a folder named `*.ecaf` is left alone.
            if !f.file_type().is_ok_and(|t| t.is_file()) {
                continue;
            }
            let Ok(md) = f.metadata() else { continue };
            let name = f.file_name();
            let name = name.to_string_lossy();
            let pinned = pins.iter().any(|p| name.starts_with(p.as_str()));
            out.push(Entry { path, bytes: md.len(), time: md.modified().unwrap_or(SystemTime::UNIX_EPOCH), pinned });
        }
        out.sort_by(|a, b| a.time.cmp(&b.time).then_with(|| a.path.cmp(&b.path)));
        out
    }

    /// Delete `e` (inside the folder only). Returns the bytes freed.
    fn delete(&self, e: &Entry) -> u64 {
        if e.path.parent() != Some(self.dir.as_path()) {
            return 0;
        }
        match std::fs::remove_file(&e.path) {
            Ok(()) => e.bytes,
            Err(err) => {
                log::debug!("{} cache file {} not deleted: {err}", self.kind.id(), e.path.display());
                0
            }
        }
    }
}

impl Store for FolderStore {
    fn kind(&self) -> Kind {
        self.kind
    }

    fn usage(&self) -> Usage {
        let mut u = Usage::default();
        for e in self.scan() {
            u.bytes = u.bytes.saturating_add(e.bytes);
            u.entries += 1;
            if e.pinned {
                u.in_use = u.in_use.saturating_add(e.bytes);
            }
        }
        u
    }

    fn oldest_use(&self) -> Option<SystemTime> {
        self.scan().into_iter().find(|e| !e.pinned).map(|e| e.time)
    }

    fn evict_oldest(&self, bytes: u64) -> u64 {
        let mut freed = 0u64;
        if bytes == 0 {
            return 0;
        }
        for e in self.scan().iter().filter(|e| !e.pinned) {
            if freed >= bytes {
                break;
            }
            freed = freed.saturating_add(self.delete(e));
        }
        freed
    }

    fn purge(&self) -> u64 {
        self.scan().iter().filter(|e| !e.pinned).map(|e| self.delete(e)).fold(0, u64::saturating_add)
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
    use super::*;
    use crate::testutil::TempDir;
    use std::time::{Duration, UNIX_EPOCH};

    /// A file of `bytes` bytes last modified `secs` after the epoch.
    fn file(dir: &Path, name: &str, bytes: usize, secs: u64) -> PathBuf {
        let p = dir.join(name);
        std::fs::write(&p, vec![7u8; bytes]).unwrap();
        let f = std::fs::File::options().write(true).open(&p).unwrap();
        f.set_modified(UNIX_EPOCH + Duration::from_secs(secs)).unwrap();
        p
    }

    #[test]
    fn lru_order_by_mtime() {
        let t = TempDir::new("folder-lru");
        let a = file(t.path(), "aaaa_48000.ecaf", 100, 1_000_000);
        let b = file(t.path(), "bbbb_48000.ecaf", 200, 3_000_000);
        let c = file(t.path(), "cccc_44100.t1.ecaf", 300, 2_000_000);
        let s = FolderStore::new(Kind::ConformedAudio, t.path(), "ecaf");
        let u = s.usage();
        assert_eq!((u.bytes, u.entries, u.in_use, u.indexing), (600, 3, 0, false));
        assert_eq!(s.oldest_use(), Some(UNIX_EPOCH + Duration::from_secs(1_000_000)));
        // The oldest goes first, then the next oldest (c, not the bigger b).
        assert_eq!(s.evict_oldest(1), 100);
        assert!(!a.exists() && b.exists() && c.exists());
        assert_eq!(s.oldest_use(), Some(UNIX_EPOCH + Duration::from_secs(2_000_000)));
        assert_eq!(s.evict_oldest(301), 500, "at least the bytes asked for");
        assert!(!c.exists() && !b.exists());
        assert_eq!(s.usage().bytes, 0);
        assert_eq!(s.oldest_use(), None);
        assert_eq!(s.evict_oldest(1), 0);
        assert_eq!(s.evict_oldest(0), 0);
    }

    #[test]
    fn a_pinned_prefix_is_never_deleted() {
        let t = TempDir::new("folder-pins");
        let keep = [file(t.path(), "0123456789abcdef_48000.ecaf", 50, 10), file(t.path(), "0123456789abcdef_44100.t2.ecaf", 50, 20)];
        let old = file(t.path(), "fedcba9876543210_48000.ecaf", 70, 30);
        let s = FolderStore::new(Kind::ConformedAudio, t.path(), ".ECAF");
        s.set_pinned_prefixes(vec!["0123456789abcdef".into(), String::new()]);
        assert_eq!(s.pinned_prefixes(), vec!["0123456789abcdef".to_string()]);
        let u = s.usage();
        assert_eq!((u.bytes, u.in_use), (170, 100));
        // The pinned files are older but never the oldest evictable.
        assert_eq!(s.oldest_use(), Some(UNIX_EPOCH + Duration::from_secs(30)));
        assert_eq!(s.evict_oldest(u64::MAX), 70);
        assert!(!old.exists());
        assert!(keep.iter().all(|k| k.exists()));
        assert_eq!(s.purge(), 0);
        assert!(keep.iter().all(|k| k.exists()));
        // Unpinned, purge takes them.
        s.set_pinned_prefixes(vec![]);
        assert_eq!(s.purge(), 100);
        assert!(keep.iter().all(|k| !k.exists()));
    }

    #[test]
    fn other_extensions_and_subfolders_are_left_alone() {
        let t = TempDir::new("folder-scope");
        let ours = file(t.path(), "x.json", 10, 10);
        let other = file(t.path(), "x.ecaf", 20, 5);
        let no_ext = file(t.path(), "json", 30, 5);
        let sub = t.path().join("old.json");
        std::fs::create_dir_all(&sub).unwrap();
        let nested = file(&sub, "deep.json", 40, 1);
        let s = FolderStore::new(Kind::Transcripts, t.path(), "json");
        let u = s.usage();
        assert_eq!((u.bytes, u.entries), (10, 1));
        assert_eq!(s.evict_oldest(u64::MAX), 10);
        assert_eq!(s.purge(), 0);
        assert!(!ours.exists());
        assert!(other.exists() && no_ext.exists() && sub.is_dir() && nested.exists());
        // A folder that doesn't exist is an empty store.
        let gone = FolderStore::new(Kind::Peaks, t.path().join("missing"), "ecpk");
        assert_eq!(gone.usage(), Usage::default());
        assert_eq!(gone.purge(), 0);
    }
}

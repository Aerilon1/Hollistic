//! The generic content-keyed file store: `<root>\ai\<id>\<2 hex>\<32 hex>.ecs`.
//!
//! - Writes go to a unique temporary file (`<32 hex>.tmp-<pid>-<n>`) that is renamed into place,
//!   so readers in this or another process never see a partial entry.
//! - Every entry ends in a checksum ([`crate::codec`]); a damaged file reads as a miss and is
//!   deleted.
//! - Last use = the file's modification time, set to now on every read (NTFS last-access times
//!   are often disabled or delayed).
//! - The index (size and last use per key) is rebuilt from the folder on a background thread at
//!   open; [`Usage::indexing`] is true until it finishes. Reads and `contains` always look at the
//!   folder, so another store (or process) on the same folder sees every write.
//! - I/O errors are logged and reported as [`Stored::Skipped`], never as errors the caller must
//!   handle: a cache write that fails just leaves the cache colder.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::SystemTime;

use crate::codec::{self, Codec};
use crate::key::Key;
use crate::kind::Kind;
use crate::store::{Store, Usage};

const EXT: &str = "ecs";
/// Temporaries older than this are left over from a writer that died mid-write.
const STALE_TMP_SECS: u64 = 600;

/// The result of [`FileStore::put`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stored {
    /// The entry is on disk (file size in bytes).
    Written(u64),
    Skipped(SkipReason),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SkipReason {
    /// The store doesn't accept writes ([`FileStore::set_accepting`]): the disk is low on space.
    LowSpace,
    /// Writing failed (logged).
    Io,
    /// The store was detached by [`crate::set_root`] (another root, or none).
    Closed,
}

#[derive(Clone, Copy)]
struct Entry {
    bytes: u64,
    stamp: (SystemTime, u64),
}

#[derive(Default)]
struct State {
    entries: HashMap<Key, Entry>,
    /// Last use (time, insertion sequence) → key, oldest first.
    order: BTreeMap<(SystemTime, u64), Key>,
    total: u64,
    seq: u64,
    pins: HashMap<Key, u32>,
    /// Keys removed while the folder scan runs (the scan must not bring them back).
    removed_while_indexing: HashSet<Key>,
}

impl State {
    fn insert(&mut self, key: Key, bytes: u64, time: SystemTime) {
        self.remove(key);
        self.seq += 1;
        let stamp = (time, self.seq);
        self.entries.insert(key, Entry { bytes, stamp });
        self.order.insert(stamp, key);
        self.total = self.total.saturating_add(bytes);
    }

    fn remove(&mut self, key: Key) -> Option<Entry> {
        let e = self.entries.remove(&key)?;
        self.order.remove(&e.stamp);
        self.total = self.total.saturating_sub(e.bytes);
        Some(e)
    }

    fn pinned(&self, key: Key) -> bool {
        self.pins.get(&key).is_some_and(|n| *n > 0)
    }

    fn in_use(&self) -> u64 {
        self.pins.keys().filter_map(|k| self.entries.get(k)).map(|e| e.bytes).sum()
    }
}

struct Shared {
    kind: Kind,
    dir: PathBuf,
    state: Mutex<State>,
    indexing: AtomicBool,
    accepting: AtomicBool,
    closed: AtomicBool,
    tmp_counter: AtomicU64,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn path(&self, key: Key) -> PathBuf {
        let hex = key.hex();
        self.dir.join(hex.get(..2).unwrap_or("00")).join(format!("{hex}.{EXT}"))
    }

    /// Index `key` as used `time` after a write or read, unless its file is gone by now: an
    /// eviction or purge (which delete under the same lock) between the file operation and this
    /// call would otherwise leave an entry with no file, counted in the usage until restart.
    fn index_if_present(&self, key: Key, bytes: u64, time: SystemTime) -> bool {
        let mut st = self.lock();
        if !self.path(key).is_file() {
            st.remove(key);
            return false;
        }
        st.insert(key, bytes, time);
        true
    }

    /// Drop `key` from the index (its file is gone).
    fn forget(&self, key: Key) {
        let mut st = self.lock();
        st.remove(key);
        if self.indexing.load(Ordering::Acquire) {
            st.removed_while_indexing.insert(key);
        }
    }
}

/// A store for one generic [`Kind`] (see the module docs).
pub struct FileStore {
    shared: Arc<Shared>,
    indexer: Mutex<Option<JoinHandle<()>>>,
}

/// Keeps an entry from being evicted or purged while it lives (counted: several guards may pin
/// one key).
pub struct PinGuard {
    shared: Arc<Shared>,
    key: Key,
}

impl Drop for PinGuard {
    fn drop(&mut self) {
        let mut st = self.shared.lock();
        if let Some(n) = st.pins.get_mut(&self.key) {
            *n = n.saturating_sub(1);
            if *n == 0 {
                st.pins.remove(&self.key);
            }
        }
    }
}

impl PinGuard {
    pub fn key(&self) -> Key {
        self.key
    }
}

/// Every entry file under `dir`: (key, size, modification time). Removes old temporaries.
fn scan(dir: &Path) -> Vec<(Key, u64, SystemTime)> {
    let mut found = vec![];
    let Ok(shards) = std::fs::read_dir(dir) else { return found };
    for shard in shards.flatten() {
        let Ok(files) = std::fs::read_dir(shard.path()) else { continue };
        for f in files.flatten() {
            let name = f.file_name();
            let Some(name) = name.to_str() else { continue };
            let Ok(md) = f.metadata() else { continue };
            if name.contains(".tmp-") {
                if md.modified().is_ok_and(|t| t.elapsed().is_ok_and(|e| e.as_secs() > STALE_TMP_SECS)) {
                    let _ = std::fs::remove_file(f.path());
                }
                continue;
            }
            let Some(key) = name.strip_suffix(EXT).and_then(|n| n.strip_suffix('.')).and_then(Key::from_hex) else { continue };
            if md.is_file() {
                found.push((key, md.len(), md.modified().unwrap_or(SystemTime::UNIX_EPOCH)));
            }
        }
    }
    found
}

fn index_folder(shared: &Shared) {
    let mut found = scan(&shared.dir);
    found.sort_by_key(|e| e.2);
    let mut st = shared.lock();
    for (key, bytes, time) in found {
        // Live writes and reads during the scan know better.
        if !st.entries.contains_key(&key) && !st.removed_while_indexing.contains(&key) {
            st.insert(key, bytes, time);
        }
    }
    st.removed_while_indexing.clear();
    // Cleared under the lock, so `forget` never records into a set nobody reads.
    shared.indexing.store(false, Ordering::Release);
}

impl FileStore {
    /// Open (or create) the store of a generic `kind` under `<root>\ai\<id>\`. The index is
    /// rebuilt on a background thread.
    pub fn open(root: &Path, kind: Kind) -> std::io::Result<FileStore> {
        let Some(folder) = kind.folder().filter(|_| kind != Kind::Jobs) else {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, format!("{} isn't a file-store kind", kind.id())));
        };
        let dir = root.join(folder);
        std::fs::create_dir_all(&dir)?;
        let shared = Arc::new(Shared {
            kind,
            dir,
            state: Mutex::new(State::default()),
            indexing: AtomicBool::new(true),
            accepting: AtomicBool::new(true),
            closed: AtomicBool::new(false),
            tmp_counter: AtomicU64::new(0),
        });
        let worker = shared.clone();
        let indexer = match std::thread::Builder::new().name("ec-cachestore-index".into()).spawn(move || index_folder(&worker)) {
            Ok(h) => Some(h),
            Err(e) => {
                log::warn!("cache store {}: no index thread ({e}); indexing now", kind.id());
                index_folder(&shared);
                None
            }
        };
        Ok(FileStore { shared, indexer: Mutex::new(indexer) })
    }

    pub fn dir(&self) -> &Path {
        &self.shared.dir
    }

    /// The file an entry lives in.
    pub fn path(&self, key: Key) -> PathBuf {
        self.shared.path(key)
    }

    /// Block until the background index is complete.
    pub fn wait_indexed(&self) {
        let h = self.indexer.lock().unwrap_or_else(PoisonError::into_inner).take();
        if let Some(h) = h {
            let _ = h.join();
        }
    }

    /// Write an entry (replacing one with the same key).
    pub fn put(&self, key: Key, codec: Codec, raw: &[u8]) -> Stored {
        let s = &*self.shared;
        if s.closed.load(Ordering::Acquire) {
            return Stored::Skipped(SkipReason::Closed);
        }
        if !s.accepting.load(Ordering::Acquire) {
            return Stored::Skipped(SkipReason::LowSpace);
        }
        let data = codec::encode(s.kind, key, codec, raw);
        let path = s.path(key);
        let Some(parent) = path.parent() else { return Stored::Skipped(SkipReason::Io) };
        if let Err(e) = std::fs::create_dir_all(parent) {
            log::warn!("cache store {}: can't create {}: {e}", s.kind.id(), parent.display());
            return Stored::Skipped(SkipReason::Io);
        }
        let n = s.tmp_counter.fetch_add(1, Ordering::Relaxed);
        let tmp = parent.join(format!("{}.tmp-{}-{n}", key.hex(), std::process::id()));
        if let Err(e) = std::fs::write(&tmp, &data) {
            log::warn!("cache store {}: write failed ({e}): {}", s.kind.id(), tmp.display());
            let _ = std::fs::remove_file(&tmp);
            return Stored::Skipped(SkipReason::Io);
        }
        if let Err(e) = std::fs::rename(&tmp, &path) {
            log::warn!("cache store {}: rename failed ({e}): {}", s.kind.id(), path.display());
            let _ = std::fs::remove_file(&tmp);
            return Stored::Skipped(SkipReason::Io);
        }
        let bytes = data.len() as u64;
        s.index_if_present(key, bytes, SystemTime::now());
        crate::notify_write(s.kind);
        Stored::Written(bytes)
    }

    /// An entry's raw bytes (`None` when missing or damaged; a damaged file is deleted). A hit
    /// becomes the newest entry, on disk too (its modification time is set to now).
    pub fn get(&self, key: Key) -> Option<Vec<u8>> {
        let s = &*self.shared;
        let path = s.path(key);
        let data = match std::fs::read(&path) {
            Ok(d) => d,
            Err(e) => {
                if e.kind() == std::io::ErrorKind::NotFound {
                    s.forget(key);
                }
                return None;
            }
        };
        let Some(raw) = codec::decode(s.kind, key, &data) else {
            log::warn!("cache store {}: damaged entry removed: {}", s.kind.id(), path.display());
            let _ = std::fs::remove_file(&path);
            s.forget(key);
            return None;
        };
        let now = SystemTime::now();
        // Persist the recency for the next session (best effort).
        if let Ok(f) = std::fs::File::options().append(true).open(&path) {
            let _ = f.set_modified(now);
        }
        s.index_if_present(key, data.len() as u64, now);
        Some(raw)
    }

    /// The entry's file exists (another store's writes included).
    pub fn contains(&self, key: Key) -> bool {
        self.shared.path(key).is_file()
    }

    /// Delete an entry (pinned or not: this is the caller's own decision). True when a file was
    /// deleted.
    pub fn remove(&self, key: Key) -> bool {
        let s = &*self.shared;
        let removed = std::fs::remove_file(s.path(key)).is_ok();
        s.forget(key);
        removed
    }

    /// Keep `key` from eviction and purge while the guard lives.
    pub fn pin(&self, key: Key) -> PinGuard {
        let mut st = self.shared.lock();
        *st.pins.entry(key).or_insert(0) += 1;
        PinGuard { shared: self.shared.clone(), key }
    }

    /// `false`: every [`FileStore::put`] is skipped with [`SkipReason::LowSpace`] (pass-through
    /// while the disk is low on space). Reads keep working.
    pub fn set_accepting(&self, accepting: bool) {
        self.shared.accepting.store(accepting, Ordering::Release);
    }

    pub fn accepting(&self) -> bool {
        self.shared.accepting.load(Ordering::Acquire)
    }

    /// Detach the store: later puts are skipped with [`SkipReason::Closed`].
    pub(crate) fn close(&self) {
        self.shared.closed.store(true, Ordering::Release);
    }

    /// Delete `keys` from disk and the index, under the lock (so nobody pins one meanwhile).
    /// Returns the bytes freed; a file that can't be deleted stays indexed.
    fn delete_locked(&self, st: &mut State, keys: &[Key]) -> u64 {
        let s = &*self.shared;
        let indexing = s.indexing.load(Ordering::Acquire);
        let mut freed = 0u64;
        for &key in keys {
            let Some(e) = st.entries.get(&key).copied() else { continue };
            match std::fs::remove_file(s.path(key)) {
                Ok(()) => {}
                // Already gone (another process evicted it): the index was wrong, fix it.
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                Err(err) => {
                    log::warn!("cache store {}: can't delete {}: {err}", s.kind.id(), key.hex());
                    continue;
                }
            }
            st.remove(key);
            if indexing {
                st.removed_while_indexing.insert(key);
            }
            freed = freed.saturating_add(e.bytes);
        }
        freed
    }
}

impl Store for FileStore {
    fn kind(&self) -> Kind {
        self.shared.kind
    }

    fn usage(&self) -> Usage {
        let st = self.shared.lock();
        Usage { bytes: st.total, entries: st.entries.len() as u64, in_use: st.in_use(), indexing: self.shared.indexing.load(Ordering::Acquire) }
    }

    fn oldest_use(&self) -> Option<SystemTime> {
        let st = self.shared.lock();
        st.order.iter().find(|(_, k)| !st.pinned(**k)).map(|((t, _), _)| *t)
    }

    fn evict_oldest(&self, bytes: u64) -> u64 {
        if bytes == 0 {
            return 0;
        }
        let mut st = self.shared.lock();
        let mut victims = vec![];
        let mut planned = 0u64;
        for &key in st.order.values() {
            if planned >= bytes {
                break;
            }
            if st.pinned(key) {
                continue;
            }
            if let Some(e) = st.entries.get(&key) {
                planned = planned.saturating_add(e.bytes);
                victims.push(key);
            }
        }
        self.delete_locked(&mut st, &victims)
    }

    fn purge(&self) -> u64 {
        // The folder, not just the index: the background scan may not have finished.
        let on_disk = scan(&self.shared.dir);
        let mut st = self.shared.lock();
        for (key, bytes, time) in on_disk {
            if !st.entries.contains_key(&key) {
                st.insert(key, bytes, time);
            }
        }
        let victims: Vec<Key> = st.entries.keys().copied().filter(|k| !st.pinned(*k)).collect();
        self.delete_locked(&mut st, &victims)
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
    use super::*;
    use crate::testutil::TempDir;

    fn raw(seed: u8, len: usize) -> Vec<u8> {
        (0..len).map(|i| (i as u8).wrapping_mul(seed).wrapping_add(seed)).collect()
    }

    fn open(dir: &TempDir) -> FileStore {
        let s = FileStore::open(dir.path(), Kind::Depth).unwrap();
        s.wait_indexed();
        s
    }

    fn written(r: Stored) -> u64 {
        match r {
            Stored::Written(n) => n,
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn put_get_round_trip() {
        let dir = TempDir::new("fs-roundtrip");
        let s = open(&dir);
        let data = raw(3, 10_000);
        let n = written(s.put(Key(1), Codec::LZ4, &data));
        assert!(s.contains(Key(1)));
        assert!(!s.contains(Key(2)));
        assert_eq!(s.get(Key(1)), Some(data.clone()));
        assert_eq!(s.get(Key(2)), None);
        assert_eq!(s.usage(), Usage { bytes: n, entries: 1, in_use: 0, indexing: false });
        assert_eq!(std::fs::metadata(s.path(Key(1))).unwrap().len(), n);
        assert!(s.path(Key(1)).starts_with(dir.path().join("ai").join("depth")));
        assert!(s.path(Key(1)).to_string_lossy().ends_with(".ecs"));
        // Replacing an entry doesn't count it twice.
        let n2 = written(s.put(Key(1), Codec::RAW, &data));
        assert_eq!(s.usage().bytes, n2);
        assert_eq!(s.usage().entries, 1);
        assert!(s.remove(Key(1)));
        assert!(!s.remove(Key(1)));
        assert_eq!(s.usage(), Usage::default());
        assert!(FileStore::open(dir.path(), Kind::Render).is_err());
        assert!(FileStore::open(dir.path(), Kind::Jobs).is_err());
    }

    #[test]
    fn reopen_rebuilds_the_index_with_the_same_usage() {
        let dir = TempDir::new("fs-reopen");
        let before = {
            let s = open(&dir);
            for i in 0..20u8 {
                written(s.put(Key(i as u128), Codec::LZ4, &raw(i + 1, 1000 + i as usize * 37)));
            }
            s.usage()
        };
        let s = FileStore::open(dir.path(), Kind::Depth).unwrap();
        s.wait_indexed();
        assert_eq!(s.usage(), before);
        assert_eq!(s.usage().entries, 20);
        assert_eq!(s.get(Key(5)), Some(raw(6, 1000 + 5 * 37)));
    }

    #[test]
    fn a_read_moves_the_entry_to_the_newest() {
        let dir = TempDir::new("fs-lru");
        let s = open(&dir);
        for i in 0..3u128 {
            written(s.put(Key(i), Codec::RAW, &raw(9, 100)));
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        assert!(s.get(Key(0)).is_some());
        // Key 1 is now the oldest: evicting one entry's worth removes it.
        let one = s.usage().bytes / 3;
        assert_eq!(s.evict_oldest(1), one);
        assert!(s.contains(Key(0)));
        assert!(!s.contains(Key(1)));
        assert!(s.contains(Key(2)));
        // The recency is on disk too: a reopened store still evicts key 2 before key 0.
        drop(s);
        let s = open(&dir);
        assert_eq!(s.evict_oldest(1), one);
        assert!(s.contains(Key(0)));
        assert!(!s.contains(Key(2)));
    }

    #[test]
    fn evict_oldest_frees_oldest_first_and_skips_pinned() {
        let dir = TempDir::new("fs-evict");
        let s = open(&dir);
        let mut sizes = vec![];
        for i in 0..5u128 {
            sizes.push(written(s.put(Key(i), Codec::RAW, &raw(5, 1000))));
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        let pin = s.pin(Key(0));
        assert_eq!(s.usage().in_use, sizes[0]);
        assert!(s.oldest_use().is_some());
        // Two entries' worth: keys 1 and 2 go (key 0 is pinned).
        let freed = s.evict_oldest(sizes[1] + 1);
        assert_eq!(freed, sizes[1] + sizes[2]);
        assert!(s.contains(Key(0)) && !s.contains(Key(1)) && !s.contains(Key(2)) && s.contains(Key(3)));
        // Everything evictable: only the pinned entry stays.
        assert_eq!(s.evict_oldest(u64::MAX), sizes[3] + sizes[4]);
        assert_eq!(s.usage().entries, 1);
        assert_eq!(s.oldest_use(), None);
        assert_eq!(s.evict_oldest(u64::MAX), 0);
        drop(pin);
        assert_eq!(s.usage().in_use, 0);
        assert!(s.oldest_use().is_some());
        assert_eq!(s.evict_oldest(1), sizes[0]);
    }

    #[test]
    fn purge_keeps_pinned_entries() {
        let dir = TempDir::new("fs-purge");
        let s = open(&dir);
        let a = written(s.put(Key(1), Codec::RAW, &raw(1, 500)));
        let b = written(s.put(Key(2), Codec::RAW, &raw(2, 700)));
        let pin1 = s.pin(Key(1));
        let pin2 = s.pin(Key(1));
        assert_eq!(s.purge(), b);
        assert!(s.contains(Key(1)) && !s.contains(Key(2)));
        drop(pin1);
        assert_eq!(s.purge(), 0, "still pinned by the second guard");
        drop(pin2);
        assert_eq!(s.purge(), a);
        assert_eq!(s.usage(), Usage::default());
        // A purge also finds files the index doesn't know yet (another store's writes).
        let other = open(&dir);
        written(other.put(Key(3), Codec::RAW, &raw(3, 100)));
        assert!(s.purge() > 0);
        assert!(!other.contains(Key(3)));
    }

    #[test]
    fn a_corrupt_file_reads_none_and_is_gone() {
        let dir = TempDir::new("fs-corrupt");
        let s = open(&dir);
        written(s.put(Key(9), Codec::LZ4, &raw(4, 4000)));
        let path = s.path(Key(9));
        let mut bytes = std::fs::read(&path).unwrap();
        let mid = bytes.len() / 2;
        bytes[mid] ^= 0xff;
        std::fs::write(&path, &bytes).unwrap();
        assert_eq!(s.get(Key(9)), None);
        assert!(!path.exists());
        assert_eq!(s.usage().entries, 0);
        // A file of another key under this key's name is a miss too.
        written(s.put(Key(10), Codec::RAW, &raw(4, 100)));
        std::fs::create_dir_all(s.path(Key(11)).parent().unwrap()).unwrap();
        std::fs::copy(s.path(Key(10)), s.path(Key(11))).unwrap();
        assert_eq!(s.get(Key(11)), None);
        assert!(!s.path(Key(11)).exists());
    }

    #[test]
    fn two_stores_on_one_folder_see_each_others_writes() {
        let dir = TempDir::new("fs-shared");
        let a = Arc::new(open(&dir));
        let b = Arc::new(open(&dir));
        let data = raw(7, 300_000);
        written(a.put(Key(1), Codec::RAW, &data));
        assert!(b.contains(Key(1)));
        assert_eq!(b.get(Key(1)), Some(data.clone()));
        written(b.put(Key(2), Codec::LZ4, &data));
        assert_eq!(a.get(Key(2)), Some(data.clone()));
        // Rewrites racing reads: a reader sees the whole entry or nothing, never a partial one.
        let writer = {
            let (a, data) = (a.clone(), data.clone());
            std::thread::spawn(move || {
                for _ in 0..40 {
                    let _ = a.put(Key(3), Codec::RAW, &data);
                }
            })
        };
        while !writer.is_finished() {
            if let Some(got) = b.get(Key(3)) {
                assert!(got == data, "partial or wrong read");
            }
        }
        writer.join().unwrap();
        assert_eq!(b.get(Key(3)), Some(data));
    }

    /// A read (or write) whose entry is evicted between the file operation and the
    /// index update doesn't bring the entry back into the index (its bytes were counted in the
    /// usage until restart, and as the newest entry it was the last to be evicted).
    #[test]
    fn an_entry_evicted_during_a_read_stays_out_of_the_index() {
        let dir = TempDir::new("fs-read-race");
        let s = open(&dir);
        let n = written(s.put(Key(1), Codec::RAW, &raw(2, 1000)));
        // `get` has read the file; the eviction thread deletes the entry before `get` indexes it.
        assert_eq!(s.evict_oldest(1), n);
        assert!(!s.shared.index_if_present(Key(1), n, SystemTime::now()));
        assert_eq!(s.usage(), Usage::default());
        assert_eq!(s.oldest_use(), None);
        // With its file there, it is indexed as usual.
        let n = written(s.put(Key(1), Codec::RAW, &raw(2, 1000)));
        assert!(s.shared.index_if_present(Key(1), n, SystemTime::now()));
        assert_eq!(s.usage().bytes, n);
        assert_eq!(s.usage().entries, 1);
    }

    #[test]
    fn not_accepting_writes_nothing() {
        let dir = TempDir::new("fs-lowspace");
        let s = open(&dir);
        s.set_accepting(false);
        assert!(!s.accepting());
        assert_eq!(s.put(Key(1), Codec::RAW, b"abc"), Stored::Skipped(SkipReason::LowSpace));
        assert!(!s.contains(Key(1)));
        assert_eq!(s.usage(), Usage::default());
        assert!(scan(s.dir()).is_empty());
        assert_eq!(std::fs::read_dir(s.dir()).unwrap().count(), 0, "no shard folders, no temporaries");
        s.set_accepting(true);
        written(s.put(Key(1), Codec::RAW, b"abc"));
        assert_eq!(s.get(Key(1)).as_deref(), Some(&b"abc"[..]));
    }

    #[test]
    fn closed_store_skips_writes() {
        let dir = TempDir::new("fs-closed");
        let s = open(&dir);
        s.close();
        assert_eq!(s.put(Key(1), Codec::RAW, b"abc"), Stored::Skipped(SkipReason::Closed));
        assert!(!s.contains(Key(1)));
    }
}

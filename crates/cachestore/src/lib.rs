//! One disk budget for every regenerable AI and audio cache.
//!
//! - [`Kind`]: the named caches, with their ids (`cache.json` keys and folder names), labels and
//!   default floors. The first four (render, conformed audio, peaks, transcripts) are adapter
//!   kinds whose files stay where upstream puts them; the others live under
//!   `<root>\ai\<id>\`.
//! - [`FileStore`]: the content-keyed file store of the generic kinds ([`Key`], [`codec`]:
//!   atomic writes, checksum, LZ4, last use by file time, pins).
//! - [`quant`]: f16 / u16 / u8 sample helpers.
//! - [`jobs`]: job scratch folders that a crash never leaves behind.
//! - [`space`]: the free-space probe and the "needs 12.4 GB on C:" check for long jobs.
//! - [`config`]: `cache.json` (the floors; the total stays an upstream preference).
//! - [`budget`]: the cross-kind eviction rule over every [`Store`].
//! - [`FolderStore`]: the scanning store of the adapter kinds' folders, and [`Manager`]: the
//!   background thread that enforces the budget and the free-space minimum.
//! - The process-wide registry below ([`set_root`], [`store`], [`on_write`]), like the AI
//!   provider slots.
//!
//! Nothing here deletes outside `<root>\ai\`.

#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]

pub mod budget;
pub mod codec;
pub mod config;
pub mod file_store;
pub mod folder_store;
pub mod jobs;
pub mod key;
pub mod kind;
pub mod manager;
pub mod quant;
pub mod space;
pub mod store;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

pub use budget::{Budget, Enforced, enforce};
pub use codec::Codec;
pub use config::{CONFIG_FILE, CacheConfig};
pub use file_store::{FileStore, PinGuard, SkipReason, Stored};
pub use folder_store::FolderStore;
pub use jobs::{JobScratch, JobsStore};
pub use key::{Key, KeyHasher};
pub use kind::{Kind, KindInfo, Precision};
pub use manager::{LowSpace, Managed, Manager, Setup, Status, StoreSnapshot, VolumeStatus};
pub use store::{Store, Usage};

struct Registry {
    root: Option<PathBuf>,
    stores: BTreeMap<Kind, Arc<FileStore>>,
}

static REGISTRY: Mutex<Registry> = Mutex::new(Registry { root: None, stores: BTreeMap::new() });

type WriteHook = Arc<dyn Fn(Kind) + Send + Sync>;
static ON_WRITE: Mutex<Option<WriteHook>> = Mutex::new(None);

fn registry() -> MutexGuard<'static, Registry> {
    REGISTRY.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Set the cache root (a folder; generic kinds live in `<root>\ai\`), or none. Stores opened
/// under another root are detached: their later puts are skipped ([`SkipReason::Closed`]).
pub fn set_root(root: Option<&Path>) {
    let mut r = registry();
    if r.root.as_deref() == root {
        return;
    }
    for s in r.stores.values() {
        s.close();
    }
    r.stores.clear();
    r.root = root.map(Path::to_path_buf);
}

pub fn root() -> Option<PathBuf> {
    registry().root.clone()
}

/// The store of a generic kind under the root, opened on first use. `None` without a root, for
/// the four adapter kinds and for [`Kind::Jobs`] (see [`jobs_store`]).
pub fn store(kind: Kind) -> Option<Arc<FileStore>> {
    if kind.folder().is_none() || kind == Kind::Jobs {
        return None;
    }
    let mut r = registry();
    let root = r.root.clone()?;
    if let Some(s) = r.stores.get(&kind) {
        return Some(s.clone());
    }
    match FileStore::open(&root, kind) {
        Ok(s) => {
            let s = Arc::new(s);
            r.stores.insert(kind, s.clone());
            Some(s)
        }
        Err(e) => {
            log::warn!("cache store {} unavailable under {}: {e}", kind.id(), root.display());
            None
        }
    }
}

/// The job scratch folders under the root, as a [`Store`].
pub fn jobs_store() -> Option<JobsStore> {
    root().map(|r| JobsStore::open(&r))
}

/// Call `f` after every successful write to a file store (the eviction thread is woken by
/// it). Replaces an earlier hook. `f` runs on the writing thread: keep it short.
pub fn on_write(f: Box<dyn Fn(Kind) + Send + Sync>) {
    *ON_WRITE.lock().unwrap_or_else(PoisonError::into_inner) = Some(Arc::from(f));
}

pub(crate) fn notify_write(kind: Kind) {
    let hook = ON_WRITE.lock().unwrap_or_else(PoisonError::into_inner).clone();
    if let Some(f) = hook {
        f(kind);
    }
}

#[cfg(test)]
pub(crate) mod testutil {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    /// A fresh folder under the temp dir, removed on drop.
    pub struct TempDir(PathBuf);

    impl TempDir {
        pub fn new(name: &str) -> TempDir {
            static N: AtomicU64 = AtomicU64::new(0);
            let n = N.fetch_add(1, Ordering::Relaxed);
            let p = std::env::temp_dir().join(format!("ec-cachestore-{}-{n}-{name}", std::process::id()));
            let _ = std::fs::remove_dir_all(&p);
            std::fs::create_dir_all(&p).unwrap();
            TempDir(p)
        }

        pub fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use testutil::TempDir;

    // The only test that touches the process-wide registry (tests run in parallel). The write
    // hook sees every `FileStore` put in the process, so it counts a kind no other test writes
    // (the manager tests write thumbs and depth).
    #[test]
    fn registry_follows_the_root() {
        let (a, b) = (TempDir::new("reg-a"), TempDir::new("reg-b"));
        let writes = Arc::new(AtomicUsize::new(0));
        let w = writes.clone();
        on_write(Box::new(move |k| {
            if k == Kind::Drawings {
                w.fetch_add(1, Ordering::Relaxed);
            }
        }));

        set_root(None);
        assert_eq!(root(), None);
        assert!(store(Kind::Drawings).is_none());
        assert!(jobs_store().is_none());
        assert!(JobScratch::create("x").is_err());

        set_root(Some(a.path()));
        assert_eq!(root().as_deref(), Some(a.path()));
        for k in [Kind::Render, Kind::ConformedAudio, Kind::Peaks, Kind::Transcripts, Kind::Jobs] {
            assert!(store(k).is_none(), "{k:?}");
        }
        let s = store(Kind::Drawings).unwrap();
        assert!(Arc::ptr_eq(&s, &store(Kind::Drawings).unwrap()), "opened once");
        assert!(matches!(s.put(Key(1), Codec::RAW, b"one"), Stored::Written(_)));
        assert_eq!(writes.load(Ordering::Relaxed), 1);
        assert!(s.dir().starts_with(a.path()));
        assert!(jobs_store().is_some_and(|j| j.dir().starts_with(a.path())));
        // Setting the same root again keeps the stores.
        set_root(Some(a.path()));
        assert!(Arc::ptr_eq(&s, &store(Kind::Drawings).unwrap()));

        // Another root reopens the stores there; the old handle no longer writes.
        set_root(Some(b.path()));
        let t = store(Kind::Drawings).unwrap();
        assert!(t.dir().starts_with(b.path()));
        assert!(!t.contains(Key(1)));
        assert_eq!(s.put(Key(2), Codec::RAW, b"two"), Stored::Skipped(SkipReason::Closed));
        assert!(matches!(t.put(Key(2), Codec::RAW, b"two"), Stored::Written(_)));
        assert_eq!(writes.load(Ordering::Relaxed), 2);

        // No root: no stores, and a held store can't write either.
        set_root(None);
        assert!(store(Kind::Drawings).is_none());
        assert_eq!(t.put(Key(3), Codec::RAW, b"three"), Stored::Skipped(SkipReason::Closed));
        assert!(!t.contains(Key(3)));
        on_write(Box::new(|_| {}));
        // Let the background indexers finish before the folders go.
        s.wait_indexed();
        t.wait_indexed();
    }
}

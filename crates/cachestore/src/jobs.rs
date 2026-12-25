//! Job scratch folders: `<root>\ai\jobs\<job id>\`, each holding a `.lock` file locked for the
//! job's life (`File::try_lock`). Dropping the scratch removes its folder; [`sweep_stale`]
//! removes every folder whose lock can be taken (its process is gone), so a crash or a kill
//! leaves nothing behind after the next start. Generative Fill is the first user.

use std::fs::{File, TryLockError};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use crate::kind::Kind;
use crate::store::{Store, Usage};

const LOCK: &str = ".lock";
/// A folder without a `.lock` this old is left over (younger: being created right now).
const UNLOCKED_GRACE: Duration = Duration::from_secs(60);

/// `<root>\ai\jobs`.
pub fn jobs_dir(root: &Path) -> PathBuf {
    root.join("ai").join(Kind::Jobs.id())
}

fn valid_id(id: &str) -> bool {
    !id.is_empty() && id.len() <= 64 && id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

/// A running job's scratch folder (see the module docs).
pub struct JobScratch {
    dir: PathBuf,
    lock: Option<File>,
}

impl JobScratch {
    /// The scratch folder of `job_id` (ASCII letters, digits, `-` and `_`, at most 64) under the
    /// registry's root ([`crate::set_root`]).
    pub fn create(job_id: &str) -> Result<JobScratch, String> {
        let root = crate::root().ok_or_else(|| "no cache folder is set".to_string())?;
        JobScratch::create_in(&root, job_id)
    }

    /// The scratch folder of `job_id` under `root`. Fails when the id is invalid, the folder can't
    /// be created, or a live job holds it.
    pub fn create_in(root: &Path, job_id: &str) -> Result<JobScratch, String> {
        if !valid_id(job_id) {
            return Err(format!("invalid job id {job_id:?}"));
        }
        let dir = jobs_dir(root).join(job_id);
        std::fs::create_dir_all(&dir).map_err(|e| format!("can't create {}: {e}", dir.display()))?;
        let lock_path = dir.join(LOCK);
        let file = File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&lock_path)
            .map_err(|e| format!("can't open {}: {e}", lock_path.display()))?;
        match file.try_lock() {
            Ok(()) => Ok(JobScratch { dir, lock: Some(file) }),
            Err(TryLockError::WouldBlock) => Err(format!("job {job_id} is already running")),
            Err(TryLockError::Error(e)) => Err(format!("can't lock {}: {e}", lock_path.display())),
        }
    }

    pub fn path(&self) -> &Path {
        &self.dir
    }
}

impl Drop for JobScratch {
    fn drop(&mut self) {
        // Close (and so unlock) first: Windows can't delete an open file's folder.
        drop(self.lock.take());
        if let Err(e) = std::fs::remove_dir_all(&self.dir) {
            log::warn!("job scratch {} not removed: {e}", self.dir.display());
        }
    }
}

/// A job folder's state.
enum Liveness {
    Live,
    Stale,
    /// Can't tell (an I/O error, or a folder still being created): leave it.
    Unknown,
}

fn liveness(dir: &Path) -> Liveness {
    let lock_path = dir.join(LOCK);
    match File::options().read(true).write(true).open(&lock_path) {
        Ok(f) => match f.try_lock() {
            // Unlocked when `f` closes at the end of this scope.
            Ok(()) => Liveness::Stale,
            Err(TryLockError::WouldBlock) => Liveness::Live,
            Err(TryLockError::Error(_)) => Liveness::Unknown,
        },
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            let old = std::fs::metadata(dir).and_then(|m| m.modified()).ok().and_then(|t| t.elapsed().ok()).is_some_and(|age| age > UNLOCKED_GRACE);
            if old { Liveness::Stale } else { Liveness::Unknown }
        }
        Err(_) => Liveness::Unknown,
    }
}

/// Total size of the files under `dir` (depth-limited).
fn folder_bytes(dir: &Path, depth: u32) -> u64 {
    if depth > 32 {
        return 0;
    }
    let Ok(rd) = std::fs::read_dir(dir) else { return 0 };
    let mut n = 0u64;
    for e in rd.flatten() {
        let Ok(ft) = e.file_type() else { continue };
        if ft.is_dir() {
            n = n.saturating_add(folder_bytes(&e.path(), depth + 1));
        } else if let Ok(md) = e.metadata() {
            n = n.saturating_add(md.len());
        }
    }
    n
}

struct JobFolder {
    dir: PathBuf,
    bytes: u64,
    modified: SystemTime,
    liveness: Liveness,
}

fn job_folders(root: &Path) -> Vec<JobFolder> {
    let Ok(rd) = std::fs::read_dir(jobs_dir(root)) else { return vec![] };
    let mut out = vec![];
    for e in rd.flatten() {
        if !e.file_type().is_ok_and(|t| t.is_dir()) {
            continue;
        }
        let dir = e.path();
        let modified = e.metadata().and_then(|m| m.modified()).unwrap_or(SystemTime::UNIX_EPOCH);
        out.push(JobFolder { bytes: folder_bytes(&dir, 0), modified, liveness: liveness(&dir), dir });
    }
    out
}

/// Remove the stale job folders under `root`, oldest first, until `limit` bytes are freed.
fn sweep(root: &Path, limit: u64) -> u64 {
    let mut stale: Vec<JobFolder> = job_folders(root).into_iter().filter(|f| matches!(f.liveness, Liveness::Stale)).collect();
    stale.sort_by_key(|f| f.modified);
    let mut freed = 0u64;
    for f in stale {
        if freed >= limit {
            break;
        }
        // Checked again right before deleting: a job may have started there meanwhile.
        if !matches!(liveness(&f.dir), Liveness::Stale) {
            continue;
        }
        match std::fs::remove_dir_all(&f.dir) {
            Ok(()) => freed = freed.saturating_add(f.bytes),
            Err(e) => log::warn!("stale job scratch {} not removed: {e}", f.dir.display()),
        }
    }
    freed
}

/// Remove every stale job folder under `root`. Returns the bytes freed.
pub fn sweep_stale_in(root: &Path) -> u64 {
    sweep(root, u64::MAX)
}

/// Remove every stale job folder under the registry's root (at startup). Returns the bytes freed.
pub fn sweep_stale() -> u64 {
    crate::root().map(|r| sweep_stale_in(&r)).unwrap_or(0)
}

/// The job scratch folders as a [`Store`]: their size counts toward the total, but eviction and
/// purge only sweep stale folders (live jobs are never touched).
pub struct JobsStore {
    root: PathBuf,
}

impl JobsStore {
    pub fn open(root: &Path) -> JobsStore {
        JobsStore { root: root.to_path_buf() }
    }

    pub fn dir(&self) -> PathBuf {
        jobs_dir(&self.root)
    }
}

impl Store for JobsStore {
    fn kind(&self) -> Kind {
        Kind::Jobs
    }

    fn usage(&self) -> Usage {
        let mut u = Usage::default();
        for f in job_folders(&self.root) {
            u.bytes = u.bytes.saturating_add(f.bytes);
            u.entries += 1;
            if !matches!(f.liveness, Liveness::Stale) {
                u.in_use = u.in_use.saturating_add(f.bytes);
            }
        }
        u
    }

    fn oldest_use(&self) -> Option<SystemTime> {
        job_folders(&self.root).into_iter().filter(|f| matches!(f.liveness, Liveness::Stale)).map(|f| f.modified).min()
    }

    fn evict_oldest(&self, bytes: u64) -> u64 {
        if bytes == 0 {
            return 0;
        }
        sweep(&self.root, bytes)
    }

    fn purge(&self) -> u64 {
        sweep_stale_in(&self.root)
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
    use super::*;
    use crate::testutil::TempDir;

    /// What a crashed job leaves: a folder with an unlocked `.lock` and some files.
    fn dead_job(root: &Path, id: &str, bytes: usize) -> PathBuf {
        let dir = jobs_dir(root).join(id);
        std::fs::create_dir_all(dir.join("sub")).unwrap();
        std::fs::write(dir.join(LOCK), b"").unwrap();
        std::fs::write(dir.join("sub").join("frame.bin"), vec![1u8; bytes]).unwrap();
        dir
    }

    #[test]
    fn a_live_scratch_survives_the_sweep() {
        let root = TempDir::new("jobs-live");
        let job = JobScratch::create_in(root.path(), "fill-1").unwrap();
        std::fs::write(job.path().join("a.bin"), vec![0u8; 1000]).unwrap();
        assert_eq!(sweep_stale_in(root.path()), 0);
        assert!(job.path().join("a.bin").exists());
        // The same id can't be taken twice while it runs.
        assert!(JobScratch::create_in(root.path(), "fill-1").is_err());
        assert!(JobScratch::create_in(root.path(), "../x").is_err());
        assert!(JobScratch::create_in(root.path(), "").is_err());
        let store = JobsStore::open(root.path());
        assert_eq!(store.evict_oldest(u64::MAX), 0);
        assert_eq!(store.purge(), 0);
        assert!(job.path().exists());
    }

    #[test]
    fn dropped_or_dead_scratch_is_swept() {
        let root = TempDir::new("jobs-dead");
        let job = JobScratch::create_in(root.path(), "fill-2").unwrap();
        let dir = job.path().to_path_buf();
        std::fs::write(dir.join("a.bin"), b"x").unwrap();
        drop(job);
        assert!(!dir.exists(), "dropping the scratch removes its folder");
        let dead = dead_job(root.path(), "crashed", 500);
        let live = JobScratch::create_in(root.path(), "running").unwrap();
        assert_eq!(sweep_stale_in(root.path()), 500);
        assert!(!dead.exists());
        assert!(live.path().exists());
        // A folder without a lock file that's still young may be being created: left alone.
        let young = jobs_dir(root.path()).join("young");
        std::fs::create_dir_all(&young).unwrap();
        assert_eq!(sweep_stale_in(root.path()), 0);
        assert!(young.exists());
    }

    #[test]
    fn usage_counts_job_files() {
        let root = TempDir::new("jobs-usage");
        let store = JobsStore::open(root.path());
        assert_eq!(store.usage(), Usage::default());
        assert_eq!(store.oldest_use(), None);
        let job = JobScratch::create_in(root.path(), "a").unwrap();
        std::fs::write(job.path().join("big.bin"), vec![0u8; 4096]).unwrap();
        dead_job(root.path(), "b", 1000);
        let u = store.usage();
        assert_eq!(u, Usage { bytes: 5096, entries: 2, in_use: 4096, indexing: false });
        assert!(store.oldest_use().is_some());
        assert_eq!(store.evict_oldest(1), 1000);
        assert_eq!(store.usage(), Usage { bytes: 4096, entries: 1, in_use: 4096, indexing: false });
        assert_eq!(store.kind(), Kind::Jobs);
    }
}

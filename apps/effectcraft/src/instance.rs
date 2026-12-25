//! One running Hollistic per settings folder owns the session log and crash
//! recovery.
//!
//! The first copy holds an exclusive lock on `Logs/instance.lock` for as long as it runs. A copy
//! started meanwhile can't take it: it doesn't rotate the session logs (which renamed the first
//! copy's live `effectcraft.log` away, and a few launches later deleted it), it logs to
//! `effectcraft-<pid>.log` (the newest [`KEEP_NAMED`] such files kept), and it skips crash
//! recovery, so it neither offers the first copy's sentinel as a crash nor removes it on its own
//! clean exit. Opening two windows stays allowed.

use std::fs::File;
use std::path::{Path, PathBuf};

use effectcraft_engine::Session;
use effectcraft_engine::autosave::Recovery;
use effectcraft_engine::logging;

/// Held by the first running copy, inside the `Logs` folder.
pub const LOCK_FILE: &str = "instance.lock";
/// How many `effectcraft-<pid>.log` files of second copies are kept (this one's included).
pub const KEEP_NAMED: usize = 3;

/// This copy's claim on the settings folder: keep it alive for the whole run.
#[derive(Debug, Default)]
pub struct Instance {
    pub role: Role,
    /// The held lock (the first copy), released when the process ends.
    _lock: Option<File>,
}

/// What the claim decided (a copy for the window's start-up code).
#[derive(Debug, Default, Clone, Copy)]
pub struct Role {
    /// Another copy holds the lock: this one is a second instance.
    pub second: bool,
}

impl Instance {
    /// Take the lock in `logs` (the `Logs` folder, created if missing). Where locks can't be
    /// taken at all, the copy runs as the first one, as before.
    pub fn claim(logs: &Path) -> Instance {
        let opened =
            std::fs::create_dir_all(logs).and_then(|()| File::options().read(true).write(true).create(true).truncate(false).open(logs.join(LOCK_FILE)));
        let file = match opened {
            Ok(f) => f,
            Err(e) => {
                log::warn!("instance lock {}: {e}", logs.join(LOCK_FILE).display());
                return Instance::default();
            }
        };
        match file.try_lock() {
            Ok(()) => Instance { role: Role { second: false }, _lock: Some(file) },
            Err(std::fs::TryLockError::WouldBlock) => Instance { role: Role { second: true }, _lock: None },
            Err(std::fs::TryLockError::Error(e)) => {
                log::warn!("instance lock {}: {e}", logs.join(LOCK_FILE).display());
                Instance::default()
            }
        }
    }
}

impl Role {
    /// The session log's file name: the shared rotated one, or this process's own.
    pub fn log_name(&self) -> String {
        if self.second { named_log(std::process::id()) } else { logging::SESSION_LOG.to_string() }
    }

    /// Attach the session log in `logs`: the first copy rotates `effectcraft.log` as before; a
    /// second copy writes its own file (older ones pruned) and says so in its first line.
    /// `header` (upstream's crash-report session marker) opens either log.
    pub fn attach_log(&self, logs: &Path, header: &str) -> Result<PathBuf, String> {
        if !self.second {
            return logging::attach_session_log_with_header(logs, header);
        }
        prune_named(logs, KEEP_NAMED.saturating_sub(1));
        let path = logging::attach_named_session_log_with_header(logs, &self.log_name(), header)?;
        log::warn!("{} The other window's log is {}.", self.notice().unwrap_or_default(), logs.join(logging::SESSION_LOG).display());
        Ok(path)
    }

    /// Crash recovery at launch: only the first copy, and not for an agent (`control`).
    pub fn begin_recovery(&self, session: &mut Session, control: bool) -> Option<Recovery> {
        (!control && !self.second).then(|| session.begin_recovery()).flatten()
    }

    /// The lost-graphics-device dialog's last sentence after an auto-save: a second copy keeps no
    /// crash-recovery sentinel, so the next launch doesn't offer its auto-save.
    pub fn recover_hint(&self) -> &'static str {
        if self.second { "Open that file with File > Open to recover them." } else { "Reopen Hollistic to recover them." }
    }

    /// The status bar line of a second copy.
    pub fn notice(&self) -> Option<String> {
        self.second.then(|| format!("Another Hollistic is running: this window has its own log ({}) and no crash recovery.", self.log_name()))
    }
}

/// A second copy's session log name.
pub fn named_log(pid: u32) -> String {
    format!("effectcraft-{pid}.log")
}

/// Whether `name` is a second copy's session log (`effectcraft-<digits>.log`).
fn is_named_log(name: &str) -> bool {
    name.strip_prefix("effectcraft-").and_then(|r| r.strip_suffix(".log")).is_some_and(|d| !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()))
}

/// Whether a handle (a running copy's session sink) has `path` open: an open without sharing
/// fails then. Where that can't be told, the file counts as unused.
fn in_use(path: &Path) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        File::options().read(true).share_mode(0).open(path).is_err()
    }
    #[cfg(not(windows))]
    {
        let _ = path;
        false
    }
}

/// Delete all but the newest `keep` second-copy logs in `dir` (by modification time); a log a
/// running copy still writes is kept (review: a 5th copy deleted an idle running copy's log).
pub fn prune_named(dir: &Path, keep: usize) {
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    let mut logs: Vec<(std::time::SystemTime, PathBuf)> = entries
        .flatten()
        .filter(|e| e.file_name().to_str().is_some_and(is_named_log))
        .filter_map(|e| Some((e.metadata().ok()?.modified().ok()?, e.path())))
        .collect();
    logs.sort_by_key(|l| std::cmp::Reverse(l.0));
    for (_, path) in logs.into_iter().skip(keep) {
        if in_use(&path) {
            continue;
        }
        if let Err(e) = std::fs::remove_file(&path) {
            log::warn!("{}: {e}", path.display());
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

    use super::*;
    use effectcraft_engine::autosave::SENTINEL;
    use std::sync::Arc;

    /// A session whose settings folder is `dir`, offering crash recovery.
    fn in_settings(dir: &Path) -> Session {
        let mut session = Session { config: Some(Arc::new(effectcraft_engine::config::DirConfig::new(dir.to_path_buf()))), ..Session::default() };
        session.prefs.startup.offer_crash_recovery = true;
        session
    }

    fn temp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("effectcraft-2614-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn a_second_claim_while_the_lock_is_held_is_a_second_instance() {
        let logs = temp("claim").join("Logs");
        let first = Instance::claim(&logs);
        assert!(!first.role.second);
        assert_eq!(first.role.log_name(), "effectcraft.log");
        assert!(first.role.notice().is_none());
        let second = Instance::claim(&logs);
        assert!(second.role.second);
        assert_eq!(second.role.log_name(), named_log(std::process::id()));
        assert!(second.role.notice().unwrap().contains(&named_log(std::process::id())));
        // Review: a second copy's lost-device auto-save isn't offered at the next launch.
        assert!(second.role.recover_hint().contains("File > Open"));
        assert!(first.role.recover_hint().contains("Reopen Hollistic"));
        drop(first);
        // The first copy quit: the next launch owns the log again.
        assert!(!Instance::claim(&logs).role.second);
    }

    #[test]
    fn only_the_newest_second_copy_logs_are_kept() {
        let dir = temp("prune");
        let old = std::time::SystemTime::now() - std::time::Duration::from_secs(3600);
        for (i, pid) in [11, 22, 33, 44].into_iter().enumerate() {
            let p = dir.join(named_log(pid));
            std::fs::write(&p, "x").unwrap();
            let f = File::options().write(true).open(&p).unwrap();
            f.set_modified(old + std::time::Duration::from_secs(60 * i as u64)).unwrap();
        }
        for other in ["effectcraft.log", "effectcraft.1.log", "effectcraft-x.log", "effectcraft-.log"] {
            std::fs::write(dir.join(other), "keep").unwrap();
        }
        prune_named(&dir, KEEP_NAMED - 1);
        let mut left: Vec<String> = std::fs::read_dir(&dir).unwrap().flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect();
        left.sort();
        assert_eq!(left, ["effectcraft-.log", "effectcraft-33.log", "effectcraft-44.log", "effectcraft-x.log", "effectcraft.1.log", "effectcraft.log"]);
    }

    /// Review: a 5th copy's prune deleted a running second copy's idle (oldest) log.
    #[test]
    fn a_running_second_copys_log_is_never_pruned() {
        let dir = temp("prune-live");
        let old = std::time::SystemTime::now() - std::time::Duration::from_secs(3600);
        for (i, pid) in [11, 22, 33].into_iter().enumerate() {
            let p = dir.join(named_log(pid));
            std::fs::write(&p, "x").unwrap();
            File::options().write(true).open(&p).unwrap().set_modified(old + std::time::Duration::from_secs(60 * i as u64)).unwrap();
        }
        // pid 11's copy still runs and writes its (oldest) log, as the session sink does.
        let live = File::options().append(true).open(dir.join(named_log(11))).unwrap();
        prune_named(&dir, 1);
        assert!(dir.join(named_log(11)).exists(), "the live log stays");
        assert!(!dir.join(named_log(22)).exists());
        assert!(dir.join(named_log(33)).exists());
        drop(live);
        prune_named(&dir, 1);
        assert!(!dir.join(named_log(11)).exists(), "pruned once its copy quit");
    }

    /// A second copy offers no recovery from the first copy's live sentinel and leaves it
    /// byte for byte, also through its own clean exit.
    #[test]
    fn a_second_instance_leaves_the_first_ones_recovery_sentinel_alone() {
        let dir = temp("recovery");
        let first = Instance::claim(&dir.join("Logs"));
        let sentinel = r#"{"pid":1,"project":"C:/work/a.ecproj","autosave":null,"dirty":true}"#;
        std::fs::write(dir.join(SENTINEL), sentinel).unwrap();
        let second = Instance::claim(&dir.join("Logs"));
        assert!(second.role.second);
        let mut session = in_settings(&dir);
        assert!(second.role.begin_recovery(&mut session, false).is_none());
        session.update_sentinel();
        session.end_recovery();
        assert_eq!(std::fs::read_to_string(dir.join(SENTINEL)).unwrap(), sentinel);
        // The first copy (here: after the lock is free) still reads it as a crash, as before.
        drop(first);
        let again = Instance::claim(&dir.join("Logs"));
        assert!(!again.role.second);
        let mut session = in_settings(&dir);
        assert!(again.role.begin_recovery(&mut session, false).is_some());
        // Agents skip recovery: no offer, and the sentinel this launch just wrote stays.
        let mine = std::fs::read_to_string(dir.join(SENTINEL)).unwrap();
        assert!(again.role.begin_recovery(&mut in_settings(&dir), true).is_none(), "agents skip recovery");
        assert_eq!(std::fs::read_to_string(dir.join(SENTINEL)).unwrap(), mine);
    }
}

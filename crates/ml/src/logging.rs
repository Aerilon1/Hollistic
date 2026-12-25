//! The worker's log: one line per `log` record, appended to a file that is rotated at 5 MB
//! (`ml-worker.log` → `ml-worker.log.1`, one old file kept), or stderr. Panics are logged too.
//! Stdout is the protocol channel, so nothing else may print there.

use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

/// Rotate when the file reaches this size.
pub const ROTATE_BYTES: u64 = 5 * 1024 * 1024;

enum Sink {
    /// `next`: the size at which to try rotating (pushed back after a failed
    /// try); `tries`: rotations tried.
    File {
        path: PathBuf,
        file: File,
        written: u64,
        limit: u64,
        next: u64,
        tries: u32,
    },
    Stderr,
}

pub struct Logger {
    sink: Mutex<Sink>,
    level: log::LevelFilter,
}

impl Logger {
    /// A logger appending to `path` (created with its folder), rotated at `limit` bytes.
    pub fn file(path: &Path, limit: u64, level: log::LevelFilter) -> std::io::Result<Logger> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        if std::fs::metadata(path).is_ok_and(|m| m.len() >= limit) {
            rotate(path)?;
        }
        let file = OpenOptions::new().create(true).append(true).open(path)?;
        let written = file.metadata().map(|m| m.len()).unwrap_or(0);
        Ok(Logger { sink: Mutex::new(Sink::File { path: path.to_path_buf(), file, written, limit, next: limit, tries: 0 }), level })
    }

    pub fn stderr(level: log::LevelFilter) -> Logger {
        Logger { sink: Mutex::new(Sink::Stderr), level }
    }

    fn write_line(&self, line: &str) {
        let mut sink = self.sink.lock().unwrap_or_else(PoisonError::into_inner);
        match &mut *sink {
            Sink::Stderr => {
                let _ = writeln!(std::io::stderr(), "{line}");
            }
            Sink::File { path, file, written, limit, next, tries } => {
                if *written >= *next {
                    // Reopen after the rename; keep writing to the old handle if that fails.
                    *tries = tries.saturating_add(1);
                    match rotate(path).and_then(|()| OpenOptions::new().create(true).append(true).open(&*path)) {
                        Ok(f) => {
                            *file = f;
                            *written = 0;
                            *next = *limit;
                        }
                        // Try again after another quarter of the limit, not on
                        // every line (another instance holding the old file, a folder in the way).
                        Err(_) => *next = written.saturating_add((*limit / 4).max(1)),
                    }
                }
                if writeln!(file, "{line}").is_ok() {
                    *written = written.saturating_add(line.len() as u64 + 1);
                }
                let _ = file.flush();
            }
        }
    }
}

/// Renames over `.1` (one step: the old file is replaced, never deleted first, so a
/// failed rename loses nothing).
fn rotate(path: &Path) -> std::io::Result<()> {
    let mut old = path.as_os_str().to_owned();
    old.push(".1");
    std::fs::rename(path, &old)
}

impl log::Log for Logger {
    fn enabled(&self, metadata: &log::Metadata) -> bool {
        metadata.level() <= self.level
    }

    fn log(&self, record: &log::Record) {
        if self.enabled(record.metadata()) {
            self.write_line(&format!("{} {:<5} {}: {}", timestamp(SystemTime::now()), record.level(), record.target(), record.args()));
        }
    }

    fn flush(&self) {}
}

/// Install `logger` as the process logger and log panics through it. Fails if a logger is
/// already installed (tests).
pub fn install(logger: Logger) -> Result<(), String> {
    let level = logger.level;
    // Lives as long as the process.
    log::set_logger(Box::leak(Box::new(logger))).map_err(|e| e.to_string())?;
    log::set_max_level(level);
    std::panic::set_hook(Box::new(|info| {
        let thread = std::thread::current().name().unwrap_or("?").to_string();
        log::error!("panic on thread {thread}: {info}");
    }));
    Ok(())
}

/// `2026-10-10T12:34:56.789Z` (UTC).
pub fn timestamp(t: SystemTime) -> String {
    let d = t.duration_since(UNIX_EPOCH).unwrap_or_default();
    let secs = d.as_secs();
    let (days, rem) = (secs / 86_400, secs % 86_400);
    let (y, m, day) = civil_from_days(days as i64);
    format!("{y:04}-{m:02}-{day:02}T{:02}:{:02}:{:02}.{:03}Z", rem / 3600, rem % 3600 / 60, rem % 60, d.subsec_millis())
}

/// Days since 1970-01-01 → (year, month, day) in the proleptic Gregorian calendar.
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn timestamps_are_utc_iso() {
        assert_eq!(timestamp(UNIX_EPOCH), "1970-01-01T00:00:00.000Z");
        // 2026-10-10T12:34:56.789Z
        let t = UNIX_EPOCH + Duration::from_millis(1_791_635_696_789);
        assert_eq!(timestamp(t), "2026-10-10T12:34:56.789Z");
        assert_eq!(timestamp(UNIX_EPOCH + Duration::from_secs(951_782_400)), "2000-02-29T00:00:00.000Z");
    }

    #[test]
    fn the_file_rotates_at_the_limit() {
        let dir = std::env::temp_dir().join(format!("ec-ml-log-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("logs").join("w.log");
        let logger = Logger::file(&path, 100, log::LevelFilter::Info).unwrap();
        for i in 0..10 {
            logger.write_line(&format!("line {i} {}", "x".repeat(20)));
        }
        let old = std::fs::read_to_string(dir.join("logs").join("w.log.1")).unwrap();
        let new = std::fs::read_to_string(&path).unwrap();
        assert!(old.contains("line 0") || old.contains("line 4"), "{old}");
        assert!(new.contains("line 9"), "{new}");
        assert!(new.len() < 200, "{new}");
        // A big file left from before is rotated when the logger opens.
        drop(logger);
        std::fs::write(&path, "y".repeat(150)).unwrap();
        let logger = Logger::file(&path, 100, log::LevelFilter::Info).unwrap();
        logger.write_line("fresh");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "fresh\n");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A rotation that can't happen (here a folder named like the old log) keeps
    /// every line and is tried again only every quarter of the limit, not on every line.
    #[test]
    fn a_failed_rotation_keeps_the_log_and_backs_off() {
        let dir = std::env::temp_dir().join(format!("ec-ml-log-stuck-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("w.log");
        let logger = Logger::file(&path, 1000, log::LevelFilter::Info).unwrap();
        std::fs::create_dir_all(dir.join("w.log.1")).unwrap();
        std::fs::write(dir.join("w.log.1").join("keep"), "old").unwrap();
        for i in 0..200 {
            logger.write_line(&format!("line {i:03} {}", "x".repeat(40)));
        }
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.contains("line 000") && text.contains("line 199"), "lines were lost");
        let tries = match &*logger.sink.lock().unwrap() {
            Sink::File { tries, .. } => *tries,
            Sink::Stderr => 0,
        };
        // ~10 KB written past a 1000-byte limit: one try per 250 bytes at most, not per line.
        assert!((1..=45).contains(&tries), "{tries}");
        assert_eq!(std::fs::read_to_string(dir.join("w.log.1").join("keep")).unwrap(), "old");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

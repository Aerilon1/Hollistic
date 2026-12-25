//! Free disk space (decision D-S5: keep max(10 GB, 5 % of the volume) free on each cache's
//! volume; D-S5b: read through `fs2`).

use std::collections::HashMap;
use std::ffi::OsString;
use std::path::{Component, Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use crate::kind::GIB;

/// How long a volume's answer is reused.
const TTL: Duration = Duration::from_secs(30);

/// A volume's space in bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Space {
    /// Available to this user.
    pub free: u64,
    pub total: u64,
}

static CACHE: Mutex<Option<HashMap<OsString, (Instant, Space)>>> = Mutex::new(None);

/// The volume part of a path (`C:` or `\\server\share` on Windows, `/` elsewhere).
fn volume_key(path: &Path) -> OsString {
    match path.components().next() {
        Some(Component::Prefix(p)) => p.as_os_str().to_os_string(),
        _ => OsString::from("/"),
    }
}

/// The volume's name for messages (`C:`).
pub fn volume_label(path: &Path) -> String {
    let abs = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    volume_key(&abs).to_string_lossy().into_owned()
}

/// The nearest existing folder of `path` (the space probe needs one).
fn existing_ancestor(path: &Path) -> Option<PathBuf> {
    let abs = std::path::absolute(path).ok()?;
    abs.ancestors().find(|p| p.exists()).map(Path::to_path_buf)
}

#[cfg(not(target_arch = "wasm32"))]
fn probe(path: &Path) -> Option<Space> {
    let dir = existing_ancestor(path)?;
    let free = fs2::available_space(&dir).ok()?;
    let total = fs2::total_space(&dir).ok()?;
    Some(Space { free, total })
}

/// The browser has no volumes to read.
#[cfg(target_arch = "wasm32")]
fn probe(path: &Path) -> Option<Space> {
    existing_ancestor(path).and(None)
}

/// The space of `path`'s volume (`path` need not exist yet), cached for 30 s per volume. `None`
/// when it can't be read.
pub fn volume_space(path: &Path) -> Option<Space> {
    let key = std::path::absolute(path).map(|p| volume_key(&p)).unwrap_or_else(|_| volume_key(path));
    let now = Instant::now();
    if let Ok(g) = CACHE.lock()
        && let Some((at, s)) = g.as_ref().and_then(|m| m.get(&key))
        && now.duration_since(*at) < TTL
    {
        return Some(*s);
    }
    let s = probe(path)?;
    if let Ok(mut g) = CACHE.lock() {
        g.get_or_insert_with(HashMap::new).insert(key, (now, s));
    }
    Some(s)
}

/// Forget the cached answers (after a big write or delete, or on demand).
pub fn refresh() {
    if let Ok(mut g) = CACHE.lock() {
        *g = None;
    }
}

/// Bytes that stay free on a volume of `total` bytes: max(10 GB, 5 %).
///
/// And at most 50 GB: clamp(5 %, 10 GB, 50 GB) (a 4 TB disk kept 200 GB free).
pub fn min_free(total: u64) -> u64 {
    (total / 20).clamp(10 * GIB, MAX_MIN_FREE)
}

/// The most [`min_free`] keeps free.
pub const MAX_MIN_FREE: u64 = 50 * GIB;

/// `12.4 GB`, `10 GB` (GiB, one decimal unless whole).
pub fn format_gb(bytes: u64) -> String {
    let s = format!("{:.1}", bytes as f64 / GIB as f64);
    let s = s.strip_suffix(".0").map(str::to_string).unwrap_or(s);
    format!("{s} GB")
}

/// Whether `need` more bytes fit on a volume with `space` while keeping [`min_free`] free.
pub fn check_room(space: Space, volume: &str, need: u64) -> Result<(), String> {
    let keep = min_free(space.total);
    if space.free.saturating_sub(keep) >= need {
        return Ok(());
    }
    Err(format!("needs {} on {volume}, {} free ({} stay free)", format_gb(need), format_gb(space.free), format_gb(keep)))
}

/// For long jobs (Generative Fill, Isolate Voice Best, cutout propagation, Prepare depth): refuse
/// up front, with the size they need, when `need` bytes would eat into the volume's free
/// minimum. A volume whose space can't be read doesn't block the job.
pub fn ensure_room(path: &Path, need: u64) -> Result<(), String> {
    let Some(space) = volume_space(path) else {
        log::warn!("free space of {} unknown; not checked", path.display());
        return Ok(());
    };
    check_room(space, &volume_label(path), need)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
    use super::*;

    #[test]
    fn min_free_is_10_gb_or_5_percent() {
        assert_eq!(min_free(100 * GIB), 10 * GIB);
        assert_eq!(min_free(0), 10 * GIB);
        // clamp(5 %, 10 GB, 50 GB): a 256 GB disk keeps 12.8 GB, a 1 TB disk 50 GB,
        // a 4 TB disk 50 GB (not 200 GB).
        assert_eq!(min_free(256 * GIB), 256 * GIB / 20);
        assert_eq!(min_free(1000 * GIB), 50 * GIB);
        assert_eq!(min_free(4 * 1024 * GIB), 50 * GIB);
        assert_eq!(min_free(u64::MAX), MAX_MIN_FREE);
    }

    #[test]
    fn ensure_room_wording() {
        let gb = |v: f64| (v * GIB as f64) as u64;
        let space = Space { free: gb(8.1), total: 100 * GIB };
        assert_eq!(check_room(space, "C:", gb(12.4)), Err("needs 12.4 GB on C:, 8.1 GB free (10 GB stay free)".to_string()));
        let space = Space { free: 50 * GIB, total: 100 * GIB };
        assert_eq!(check_room(space, "C:", 40 * GIB), Ok(()));
        assert!(check_room(space, "C:", 40 * GIB + 1).is_err(), "only 40 GB above the minimum");
        assert_eq!(format_gb(10 * GIB), "10 GB");
        assert_eq!(format_gb(0), "0 GB");
    }

    #[test]
    fn the_probe_answers_for_the_temp_dir() {
        let tmp = std::env::temp_dir();
        let s = volume_space(&tmp).unwrap();
        assert!(s.total > 0);
        assert!(s.free <= s.total);
        // Cached, and a path that doesn't exist yet on the same volume answers too.
        assert_eq!(volume_space(&tmp), Some(s));
        assert!(probe(&tmp.join("ec-cachestore-missing").join("deeper")).is_some());
        assert!(!volume_label(&tmp).is_empty());
        assert!(ensure_room(&tmp, 0).is_ok(), "nothing needed always fits");
        assert!(ensure_room(&tmp, u64::MAX).unwrap_err().starts_with("needs "));
    }
}

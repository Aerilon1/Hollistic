//! Will a download fit? Needed = the bytes still to download + room to unpack archives + a
//! margin, per drive (the models folder and the runtime folder may be on different drives).
//!
//! The margin is 1 % of the drive, at least 500 MB and at most 2 GB: enough that a finished
//! download doesn't leave Windows without room, without refusing a 1.6 GB download on a big
//! drive with plenty free (the cache rule's 10 GB minimum is for caches that grow on their own).

use std::path::{Path, PathBuf};
use std::sync::Arc;

pub use effectcraft_cachestore::space::Space;

/// Reads a drive's free space (`None`: unknown, which never blocks a download).
pub type SpaceFn = Arc<dyn Fn(&Path) -> Option<Space> + Send + Sync>;

/// Pretend a drive has only this many bytes free (testing the refusal for real, e.g. with the
/// CLI's `setup download`); ignored unless it is a number.
pub const FAKE_FREE_VAR: &str = "EFFECTCRAFT_SETUP_FREE_BYTES";

/// The real reader (fresh, not cached: a download changes it).
pub fn system() -> SpaceFn {
    let fake = std::env::var(FAKE_FREE_VAR).ok().and_then(|v| v.trim().parse::<u64>().ok());
    Arc::new(move |p: &Path| {
        effectcraft_cachestore::space::refresh();
        let s = effectcraft_cachestore::space::volume_space(p)?;
        Some(match fake {
            Some(free) => Space { free: free.min(s.free), total: s.total },
            None => s,
        })
    })
}

pub const MIN_MARGIN: u64 = 500_000_000;
pub const MAX_MARGIN: u64 = 2_000_000_000;

/// The bytes kept free on a drive of `total` bytes. 2 % of it, at least 500 MB and at
/// most 2 GB.
pub fn margin(total: u64) -> u64 {
    (total / 50).clamp(MIN_MARGIN, MAX_MARGIN)
}

/// The drive of `path` in words: `drive D:` (`the disk` where drives have no letters).
pub fn drive_name(path: &Path) -> String {
    let v = effectcraft_cachestore::space::volume_label(path);
    if v.ends_with(':') {
        format!("drive {v}")
    } else if v.starts_with("\\\\") {
        v
    } else {
        "the disk".into()
    }
}

/// One drive's verdict.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Verdict {
    /// The drive in words (`drive D:`).
    pub drive: String,
    /// A folder on it.
    pub path: PathBuf,
    /// What's needed there, the margin included.
    pub needed: u64,
    /// Free now (`None`: unknown).
    pub free: Option<u64>,
    pub fits: bool,
    /// The margin inside `needed` (kept free after the download).
    pub kept_free: u64,
}

/// The verdict for `needs` ((a path on the drive, bytes) pairs, any number per drive): one per
/// drive, the tightest first.
pub fn verdicts(needs: &[(PathBuf, u64)], space: &SpaceFn) -> Vec<Verdict> {
    let mut by_drive: Vec<(String, PathBuf, u64)> = vec![];
    for (p, n) in needs {
        let key = effectcraft_cachestore::space::volume_label(p);
        match by_drive.iter_mut().find(|(k, ..)| *k == key) {
            Some(e) => e.2 = e.2.saturating_add(*n),
            None => by_drive.push((key, p.clone(), *n)),
        }
    }
    let mut out: Vec<Verdict> = by_drive
        .into_iter()
        .map(|(_, path, n)| match space(&path) {
            Some(s) => {
                let kept_free = margin(s.total);
                let needed = n.saturating_add(kept_free);
                Verdict { drive: drive_name(&path), needed, free: Some(s.free), fits: s.free >= needed, path, kept_free }
            }
            None => Verdict { drive: drive_name(&path), needed: n, free: None, fits: true, path, kept_free: 0 },
        })
        .collect();
    // The tightest drive first: one that doesn't fit, then the least room to spare.
    out.sort_by_key(|v| (v.fits, v.free.map_or(i128::MAX, |f| i128::from(f) - i128::from(v.needed))));
    out
}

/// "Auto captions needs 1.6 GB plus 0.5 GB kept free, but drive D: has 0.9 GB free. Free up space or
/// choose another folder in Preferences."
pub fn refusal(what: &str, v: &Verdict) -> String {
    let files = v.needed.saturating_sub(v.kept_free);
    let free = v.free.unwrap_or(0);
    let verb = if what.ends_with('s') && what.starts_with("These") { "need" } else { "needs" };
    // The space kept free is named only when it is what makes it not fit.
    if free >= files {
        format!(
            "{what} {verb} {}, and {} stays free so Windows keeps working, but {} has {} free. Free up space or choose another folder in Preferences.",
            crate::size_text(files),
            crate::size_text(v.kept_free),
            v.drive,
            crate::size_text(free)
        )
    } else {
        format!(
            "{what} {verb} {}, but {} has {} free. Free up space or choose another folder in Preferences.",
            crate::size_text(files),
            v.drive,
            crate::size_text(free)
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GB: u64 = 1_000_000_000;

    fn fixed(free: u64, total: u64) -> SpaceFn {
        Arc::new(move |_| Some(Space { free, total }))
    }

    #[test]
    fn the_margin_is_two_percent_between_half_a_gb_and_two() {
        assert_eq!(margin(0), MIN_MARGIN);
        assert_eq!(margin(50 * GB), 1_000_000_000);
        assert_eq!(margin(100 * GB), MAX_MARGIN);
        assert_eq!(margin(4_000 * GB), MAX_MARGIN);
    }

    #[test]
    fn a_download_fits_only_with_its_margin() {
        let dir = std::env::temp_dir();
        let needs = vec![(dir.join("a"), GB), (dir.join("b"), 600_000_000)];
        // Same drive: the needs add up (1.6 GB + 0.5 GB margin on a 20 GB drive).
        let v = verdicts(&needs, &fixed(2_100_000_000, 20 * GB));
        assert_eq!(v.len(), 1);
        assert_eq!((v[0].needed, v[0].fits), (2_100_000_000, true));
        let v = verdicts(&needs, &fixed(2_099_999_999, 20 * GB));
        assert!(!v[0].fits);
        let msg = refusal("Auto captions", &v[0]);
        assert!(
            msg.starts_with("Auto captions needs 1.6 GB, and 500 MB stays free so Windows keeps working, but ")
                && msg.contains("has 2.1 GB free. Free up space"),
            "{msg}"
        );
        // The files alone don't fit: no arithmetic about the space kept free.
        let v = verdicts(&needs, &fixed(1_000_000_000, 20 * GB));
        assert_eq!(refusal("Auto captions", &v[0]).split(", but ").next(), Some("Auto captions needs 1.6 GB"));
        // Unknown space never blocks.
        let none: SpaceFn = Arc::new(|_: &Path| None);
        let v = verdicts(&needs, &none);
        assert!(v[0].fits && v[0].free.is_none());
        assert!(refusal("These downloads", &verdicts(&needs, &fixed(0, GB))[0]).starts_with("These downloads need "));
    }
}

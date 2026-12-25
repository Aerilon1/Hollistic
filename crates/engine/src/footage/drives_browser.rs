//! The desktop Media Browser with every drive. Installed through
//! [`crate::Session::browser`] (the host does it), so upstream's `media_browser.rs` stays as it is.
//!
//! * `places()` lists Home, "This PC" and every drive root that exists (C: to Z:, probed with std).
//! * the parent of a drive root is the virtual [`THIS_PC`] folder, whose listing is the drives.
//! * `list()` skips entries with the Windows hidden or system attribute (`$RECYCLE.BIN`,
//!   System Volume Information), on top of upstream's dot-names.

use std::path::{Component, Path, Prefix};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::{Duration, Instant};

use super::media_browser::{self as mb, Browser, Entry};

/// The virtual folder that lists the drives (what a drive root's parent is).
pub const THIS_PC: &str = "This PC";

/// How long a probed drive list is reused before a background probe refreshes it.
const DRIVES_TTL: Duration = Duration::from_secs(5);

/// The drive roots (`C:\` … `Z:\`) for which `exists` says true; empty off Windows. A: and B: are
/// not probed (floppy letters).
pub fn drive_roots_with(exists: impl Fn(&str) -> bool) -> Vec<String> {
    if !cfg!(windows) {
        return Vec::new();
    }
    ('C'..='Z').map(|l| format!("{l}:\\")).filter(|r| exists(r)).collect()
}

/// The drive roots that exist now.
pub fn drive_roots() -> Vec<String> {
    drive_roots_with(|r| Path::new(r).exists())
}

/// Whether `dir` is nothing but a drive (`C:`, the same with a slash, or its verbatim form).
pub fn is_drive_root(dir: &str) -> bool {
    let mut c = Path::new(dir).components();
    let disk = matches!(c.next(), Some(Component::Prefix(p)) if matches!(p.kind(), Prefix::Disk(_) | Prefix::VerbatimDisk(_)));
    disk && matches!(c.next(), None | Some(Component::RootDir)) && c.next().is_none()
}

/// Windows FILE_ATTRIBUTE_HIDDEN | FILE_ATTRIBUTE_SYSTEM.
const HIDDEN_OR_SYSTEM: u32 = 0x2 | 0x4;

/// Whether an entry with these attributes stays out of the listing.
pub fn attributes_hide(attributes: u32) -> bool {
    attributes & HIDDEN_OR_SYSTEM != 0
}

#[cfg(windows)]
fn hidden(md: &std::fs::Metadata) -> bool {
    use std::os::windows::fs::MetadataExt;
    attributes_hide(md.file_attributes())
}

#[cfg(not(windows))]
fn hidden(_: &std::fs::Metadata) -> bool {
    false
}

fn unix(t: std::io::Result<std::time::SystemTime>) -> Option<u64> {
    t.ok()?.duration_since(std::time::UNIX_EPOCH).ok().map(|d| d.as_secs())
}

/// The drives as folder entries.
fn drive_entries(roots: &[String]) -> Vec<Entry> {
    roots.iter().map(|r| Entry { name: r.clone(), path: r.clone(), is_dir: true, size: 0, modified: None, kind: None }).collect()
}

/// A folder's entries like [`mb::list`] (folders first, by name), without hidden or system ones.
pub fn list_visible(dir: &str, importable_only: bool) -> Result<Vec<Entry>, String> {
    let rd = std::fs::read_dir(dir).map_err(|e| format!("{dir}: {e}"))?;
    let mut out: Vec<Entry> = rd
        .filter_map(|e| e.ok())
        .filter_map(|e| {
            let name = e.file_name().to_string_lossy().to_string();
            if name.starts_with('.') {
                return None;
            }
            let md = e.metadata().ok()?;
            if hidden(&md) {
                return None;
            }
            let path = e.path().to_string_lossy().to_string();
            let kind = if md.is_dir() { None } else { mb::kind_of(&path) };
            if importable_only && !md.is_dir() && kind.is_none() {
                return None;
            }
            Some(Entry { name, path, is_dir: md.is_dir(), size: if md.is_dir() { 0 } else { md.len() }, modified: unix(md.modified()), kind })
        })
        .collect();
    out.sort_by_cached_key(|e| (!e.is_dir, e.name.to_lowercase()));
    Ok(out)
}

/// The drives last probed and when. Every probe (the first one too) runs on a thread, so a dead
/// network drive can't stall the panel's frame; the first call waits for it at most
/// [`FIRST_WAIT`], once.
#[derive(Default)]
struct Probe {
    roots: Option<(Instant, Vec<String>)>,
    refreshing: bool,
    waited: bool,
}

#[derive(Default)]
struct Shared {
    state: Mutex<Probe>,
    done: Condvar,
}

/// How long the first call waits for the first probe (local drives answer in microseconds; a
/// dead network drive can take tens of seconds, and then the drives show once it ends).
const FIRST_WAIT: Duration = Duration::from_millis(250);

/// The local file system with a "This PC" folder of drives and no hidden or system entries.
pub struct DrivesBrowser {
    probe: Arc<Shared>,
    probe_fn: fn() -> Vec<String>,
}

impl Default for DrivesBrowser {
    fn default() -> Self {
        Self::with_probe(drive_roots)
    }
}

impl DrivesBrowser {
    /// A browser whose drive list comes from `probe` (tests stand in a slow or fixed one).
    pub fn with_probe(probe: fn() -> Vec<String>) -> Self {
        Self { probe: Arc::new(Shared::default()), probe_fn: probe }
    }

    /// Start a background probe (the caller holds the lock and saw no probe running).
    fn spawn(&self, p: &mut Probe) {
        p.refreshing = true;
        let shared = self.probe.clone();
        let probe = self.probe_fn;
        // (A failed spawn just keeps the old list until the next call.)
        let spawned = std::thread::Builder::new().name("drives-probe".into()).spawn(move || {
            let roots = probe();
            let mut p = shared.state.lock().unwrap_or_else(PoisonError::into_inner);
            p.roots = Some((Instant::now(), roots));
            p.refreshing = false;
            drop(p);
            shared.done.notify_all();
        });
        if spawned.is_err() {
            p.refreshing = false;
        }
    }

    /// The drive roots: the last probe, refreshed in the background once it is older than
    /// [`DRIVES_TTL`]. Before the first probe ends: empty (the first call waits up to
    /// [`FIRST_WAIT`] for it).
    fn roots(&self) -> Vec<String> {
        let mut p = self.probe.state.lock().unwrap_or_else(PoisonError::into_inner);
        let stale = p.roots.as_ref().is_none_or(|(at, _)| at.elapsed() > DRIVES_TTL);
        if stale && !p.refreshing {
            self.spawn(&mut p);
        }
        if p.roots.is_none() && !p.waited {
            p.waited = true;
            p = match self.probe.done.wait_timeout_while(p, FIRST_WAIT, |p| p.roots.is_none()) {
                Ok((g, _)) => g,
                Err(e) => e.into_inner().0,
            };
        }
        p.roots.as_ref().map(|(_, r)| r.clone()).unwrap_or_default()
    }
}

impl Browser for DrivesBrowser {
    fn home(&self) -> String {
        mb::home()
    }
    fn places(&self) -> Vec<(String, String)> {
        let mut v = vec![("Home".to_string(), self.home())];
        if cfg!(windows) {
            v.push((THIS_PC.to_string(), THIS_PC.to_string()));
            v.extend(self.roots().into_iter().map(|r| (r.clone(), r)));
        }
        v
    }
    fn list(&self, dir: &str, importable_only: bool) -> Result<Vec<Entry>, String> {
        if dir == THIS_PC {
            return Ok(drive_entries(&self.roots()));
        }
        list_visible(dir, importable_only)
    }
    fn parent(&self, dir: &str) -> Option<String> {
        if dir == THIS_PC {
            None
        } else if is_drive_root(dir) {
            Some(THIS_PC.to_string())
        } else {
            mb::parent(dir)
        }
    }
}

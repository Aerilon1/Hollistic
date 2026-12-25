//! Hollistic: the desktop host's side of the memory-pressure watcher
//! (`effectcraft_engine::pressure`): a cheap reading through `sysinfo` (Windows:
//! `GlobalMemoryStatusEx` and the performance counters, no PowerShell), and the crash reporter
//! told about every change to Low or Critical, so an out-of-memory abort leaves its cause in the
//! diagnostic report. Portable copies also keep their caches beside their settings here.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, PoisonError};

use effectcraft_engine::pressure::{Level, Reading};
use sysinfo::{MemoryRefreshKind, Pid, ProcessRefreshKind, ProcessesToUpdate, System};

use crate::crash_report::{PRESSURE_CRITICAL_EVENT, Shutdown};

/// Lifecycle events a run sends the crash reporter at most (its ring keeps 32).
const MAX_EVENTS: u32 = 12;

/// Install the reader and the observer; in portable mode, root the caches in the portable data
/// folder (the documented promise: a portable copy leaves nothing in the user's profile; two
/// copies then never trim or purge each other's caches).
pub fn install(reporter: &Shutdown) {
    let data = effectcraft_host::app_dirs::current();
    if data.mode == effectcraft_host::app_dirs::Mode::Portable
        && let Some(dir) = &data.dir
    {
        let root = dir.join("Cache");
        if effectcraft_engine::render::disk_cache::set_cache_root(root.clone()) {
            log::info!("portable mode: caches in {}", root.display());
        }
    }
    let pid = Pid::from_u32(std::process::id());
    let system = Mutex::new(System::new());
    let reader = move || {
        let mut s = system.lock().unwrap_or_else(PoisonError::into_inner);
        s.refresh_memory_specifics(MemoryRefreshKind::nothing().with_ram().with_swap());
        s.refresh_processes_specifics(ProcessesToUpdate::Some(&[pid]), false, ProcessRefreshKind::nothing().with_memory());
        let total = s.total_memory();
        // Windows: sysinfo's swap is the commit above physical RAM, so its free part is the free
        // commit, and a process's virtual memory is its private bytes.
        let windows = cfg!(windows);
        (total > 0).then(|| Reading {
            total,
            available: s.available_memory(),
            commit_free: (windows && s.total_swap() > 0).then(|| s.free_swap()),
            own_private: s.process(pid).filter(|_| windows).map(|p| p.virtual_memory()),
        })
    };
    let reporter = reporter.clone();
    let sent = AtomicU32::new(0);
    let observer = move |level: Level| {
        let event = match level {
            Level::Critical => PRESSURE_CRITICAL_EVENT,
            Level::Low => "memory pressure: low",
            Level::Normal => "memory pressure: normal",
        };
        if sent.fetch_add(1, Ordering::Relaxed) < MAX_EVENTS {
            crate::diagnostic_state::record(&reporter, event);
        }
    };
    effectcraft_engine::pressure::set_hooks(reader, Some(Box::new(observer)));
}

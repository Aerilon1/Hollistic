//! Hollistic's optional AI parts ("components"): what each is for, where its files go,
//! whether they fit on the disk, and one download manager that gets them.
//!
//! - [`catalog`]: the components in plain words, with their files and tiers.
//! - [`folders`]: the default models / runtime folders and the read-only `models` folder shipped
//!   beside the app ([`Folders`]).
//! - [`space`]: the free-space rule for downloads (room for the files, the unpacking and a
//!   margin), with the free-space reader injected for tests.
//! - [`fetch`]: one verified download with the system's curl; [`archive`]: zip and tar.gz.
//! - [`manager`]: the queue (one transfer at a time, on its own thread), per-component state,
//!   cancel, retry, remove, and change notifications.
//!
//! Nothing here needs the AI worker or the AI libraries: downloads run in the app's process.

#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]

pub mod archive;
pub mod catalog;
pub mod fetch;
pub mod folders;
pub mod manager;
pub mod space;

pub use catalog::{CATALOG, Component, RUNTIME_ID, Tier, component};
pub use folders::{Folders, Machine};
pub use manager::{Change, Imported, Manager, Removed, State, Status, View};

static AUTO_DOWNLOAD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether a feature may download a missing component on its own (off: nothing downloads without
/// being asked; `setup.autoDownload` turns it on for agents and scripts).
pub fn auto_download() -> bool {
    AUTO_DOWNLOAD.load(std::sync::atomic::Ordering::Relaxed)
}

pub fn set_auto_download(on: bool) {
    AUTO_DOWNLOAD.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// The component a registry file id belongs to (the first that lists it).
pub fn component_of_file(file_id: &str) -> Option<&'static Component> {
    CATALOG.iter().find(|c| c.all_files().iter().any(|f| f.id == file_id))
}

/// "Auto captions needs a 1.6 GB download first." — what a feature says instead of downloading.
pub fn needs_download_text(c: &Component) -> String {
    let bytes: u64 = c.items.iter().map(catalog::Item::download_bytes).sum();
    format!("{} needs a {} download first.", c.name, size_text(bytes))
}

/// The component a [`needs_download_text`] message names (for a UI that offers the download).
pub fn component_in_message(message: &str) -> Option<&'static Component> {
    // Or "The AI libraries are missing or incomplete" (an add-on whose files are gone).
    CATALOG.iter().find(|c| message.contains(&format!("{} needs a ", c.name)) || message.contains(&format!("The {} are missing", c.name)))
}

/// The error text of a cancelled step.
pub const CANCELLED: &str = "cancelled";

/// The start of an error when a write found the disk full (followed by the path).
pub const DISK_FULL: &str = "the disk is full: ";

/// `1.6 GB`, `336 MB`, `8.6 MB`, `512 KB` (decimal units, as download sizes are quoted).
pub fn size_text(bytes: u64) -> String {
    let b = bytes as f64;
    if bytes >= 1_000_000_000 {
        format!("{:.1} GB", b / 1e9)
    } else if bytes >= 10_000_000 {
        format!("{:.0} MB", b / 1e6)
    } else if bytes >= 1_000_000 {
        format!("{:.1} MB", b / 1e6)
    } else {
        format!("{} KB", bytes.div_ceil(1000))
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn sizes_read_plainly() {
        assert_eq!(super::size_text(1_620_535_201), "1.6 GB");
        assert_eq!(super::size_text(336_000_000), "336 MB");
        assert_eq!(super::size_text(8_589_309), "8.6 MB");
        assert_eq!(super::size_text(2067), "3 KB");
        assert_eq!(super::size_text(0), "0 KB");
    }
}

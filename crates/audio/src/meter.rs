//! The preview loudness meter's snapshot slot (`audio.meter`).

use std::sync::{Mutex, PoisonError};

use effectcraft_effects::loudness::Snapshot;

/// The preview's newest snapshot (written by the UI each frame while audio plays; headless
/// sessions never write it). `audio.meter` reads it.
static PREVIEW: Mutex<Option<Snapshot>> = Mutex::new(None);

/// The UI publishes what the preview meter measured (`None`: nothing yet, or just reset).
pub fn set_preview_meter(snapshot: Option<Snapshot>) {
    *PREVIEW.lock().unwrap_or_else(PoisonError::into_inner) = snapshot;
}

/// The preview's newest snapshot, `None` when nothing was published.
pub fn preview_meter() -> Option<Snapshot> {
    *PREVIEW.lock().unwrap_or_else(PoisonError::into_inner)
}

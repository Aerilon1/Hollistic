//! The seam to the English voice on the graphics card (Dub to English). The AI helper's host
//! installs a [`RemoteVoice`] (`effectcraft-aibridge`); the engine's dub speaks through it and
//! falls back to the voice on the processor when there is none or it fails.

use std::path::Path;
use std::sync::{Arc, OnceLock, PoisonError, RwLock};

/// A part of a line: Kokoro phonemes, or a pause.
#[derive(Clone, Debug, PartialEq)]
pub enum Part {
    Phonemes(String),
    Pause { millis: u32 },
}

/// One line to speak.
#[derive(Clone, Debug, PartialEq)]
pub struct RemoteLine {
    pub parts: Vec<Part>,
    pub speed: f64,
    /// The seconds it has; longer, it is spoken faster, up to `max_speedup` times.
    pub room: Option<f64>,
    pub max_speedup: f64,
}

/// What came back: each line's samples (mono, 24 kHz) and pace, and where it ran (`cuda`, `cpu`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Spoken {
    pub lines: Vec<(Vec<f32>, f64)>,
    pub device: String,
}

/// The voice in the AI helper.
pub trait RemoteVoice: Send + Sync {
    /// Speak `lines` with the Kokoro model in `dir` and the voice's `styles` (`[510 × 256]`).
    /// `cancelled` is asked while it runs.
    fn speak(&self, dir: &Path, styles: &[f32], lines: &[RemoteLine], cancelled: &dyn Fn() -> bool) -> Result<Spoken, String>;
}

fn slot() -> &'static RwLock<Option<Arc<dyn RemoteVoice>>> {
    static S: OnceLock<RwLock<Option<Arc<dyn RemoteVoice>>>> = OnceLock::new();
    S.get_or_init(Default::default)
}

/// Install (or remove) the voice in the AI helper.
pub fn set_remote_voice(v: Option<Arc<dyn RemoteVoice>>) {
    *slot().write().unwrap_or_else(PoisonError::into_inner) = v;
}

/// The installed voice in the AI helper.
pub fn remote_voice() -> Option<Arc<dyn RemoteVoice>> {
    slot().read().unwrap_or_else(PoisonError::into_inner).clone()
}

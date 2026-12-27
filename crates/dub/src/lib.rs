//! Dub to English: speak the English lines of a translated interview with a preset voice, each
//! line at its own time, so the dub replaces the original voice.
//!
//! - [`plan`]: the lines a dub speaks (cleaned up, short caption pages joined into sentences),
//!   the room each line has before the next one starts, how much a long line is sped up and
//!   where each line goes. Every line is anchored to its own start: a line never starts more
//!   than [`MAX_DELAY`] late, so a long dub never drifts later and later.
//! - [`render`]: the [`Synth`] trait (a voice that speaks a line), a stand-in beep voice for
//!   tests, the dub's audio made from the lines, and the WAV it is saved as.
//! - [`kokoro`] (native builds): the Kokoro-82M voices through FilmCraft's pure-Rust inference on
//!   the CPU, and where the model is looked for in the models folder.
//!
//! Nothing here needs a `Session`; the engine's `captions.dubToEnglish` uses it.

#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]

#[cfg(not(target_arch = "wasm32"))]
pub mod kept;
#[cfg(not(target_arch = "wasm32"))]
pub mod kokoro;
pub mod plan;
pub mod render;

pub use plan::Line;
pub use render::{Beep, LineReq, Placed, Rendered, Synth, render, speak_fitted, wav_bytes, write_wav};

/// Sample rate of the dub's audio (Kokoro's).
pub const RATE: u32 = 24_000;
/// The most a line is sped up to fit before the next one (beyond that it overlaps a little).
pub const MAX_SPEEDUP: f64 = 1.35;
/// The longest a line may start after its own time, to keep clear of the line before.
pub const MAX_DELAY: f64 = 0.4;
/// Speaking speed the dialog offers (1 = the voice's normal pace).
pub const MIN_SPEED: f64 = 0.8;
pub const MAX_SPEED: f64 = 1.25;
/// The longest dub made at once (the audio is held in memory while it is made).
pub const MAX_SECONDS: f64 = 90.0 * 60.0;

/// A preset voice.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Voice {
    pub id: &'static str,
    /// What the dialog shows.
    pub name: &'static str,
    /// The Kokoro voice pack.
    pub file: &'static str,
}

/// The voices offered, best first (the Kokoro model card's best-graded US English voices).
pub static VOICES: &[Voice] = &[
    Voice { id: "heart", name: "Heart (woman, warm)", file: "af_heart.pt" },
    Voice { id: "bella", name: "Bella (woman, bright)", file: "af_bella.pt" },
    Voice { id: "nicole", name: "Nicole (woman, soft)", file: "af_nicole.pt" },
    Voice { id: "michael", name: "Michael (man)", file: "am_michael.pt" },
    Voice { id: "fenrir", name: "Fenrir (man, deep)", file: "am_fenrir.pt" },
    Voice { id: "puck", name: "Puck (man, lively)", file: "am_puck.pt" },
];

/// The voice used when none is chosen.
pub const DEFAULT_VOICE: &str = "heart";

/// The voice `id`.
pub fn voice(id: &str) -> Option<&'static Voice> {
    VOICES.iter().find(|v| v.id == id.trim())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn voices_are_unique_and_found() {
        for (i, v) in VOICES.iter().enumerate() {
            assert!(VOICES.iter().skip(i + 1).all(|w| w.id != v.id && w.file != v.file), "{v:?}");
            assert_eq!(voice(v.id), Some(v));
        }
        assert!(voice(DEFAULT_VOICE).is_some());
        assert_eq!(voice("nobody"), None);
    }
}

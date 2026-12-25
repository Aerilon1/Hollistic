//! auto-captions and clean-up.
//!
//! - [`silence`]: the RMS envelope of a clip's audio and the silent ranges Remove Silence cuts.
//! - [`segment`]: word stream → caption pages and lines (Long / Short / Single word).
//! - [`stream`]: the comp-time word streams of a caption track (clips discovered every time).
//! - [`place`]: style → Source Text, measuring, placement inside margins and safe zones.
//! - [`quotes`]: which words are a quote (quote captions get their own look and reveal).
//! - [`speakers`]: speech turns and clustering of their voice embeddings.
//! - [`speech`]: the recogniser seam the ML worker host installs (app and CLI); [`clean`]: its output →
//!   transcript words (hallucination filter, loops, fillers) and 16 kHz audio.
//! - [`fillers`]: what Remove Filler Words cuts (held sounds between words, kept fillers,
//!   stutters, discourse words).
//! - [`export`]: SRT / WebVTT / text files and SRT / VTT import.
//! - [`script`]: a pasted or `.txt` script's lines, timed evenly or by the aligner.
//! - [`find`]: where a search string matches in caption text, and the text with it replaced.
//! - [`highlights`]: the strongest 15-60 s stretches of a transcript, on sentence boundaries.
//! - [`anim`]: how pages come in and go, past words and the idle loop.
//! - [`sync`]: keeps caption layers consistent after every edit (identity, tombstones,
//!   linked style editing, text write-back, timing offsets).
//!
//! Thin commands — logic the engine's `captions.*` commands used to hold, moved down so the
//! engine crate stays smaller and compiles faster (none of it needs a `Session`):
//! - [`plan`]: what an Auto Captions run recognises (needs, stale recognitions) and its small helpers.
//! - [`cache`]: the transcript cache and speech-piece file names.
//! - [`edit_keep`]: hand edits kept through a new recognition or a length change.
//! - [`blocks`]: a block of `captions.info` and its change signature.
//! - [`theme_edit`]: theme keys, merge patches and the patch schema.
//! - [`speaker_sources`]: the sources Find Speakers listens to.

#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]

// Page In / Out, past words, the idle loop.
pub mod anim;
// Thin commands — the engine's pure caption logic.
pub mod blocks;
pub mod cache;
pub mod clean;
pub mod edit_keep;
pub mod export;
pub mod fillers;
// Find and replace in caption text.
pub mod find;
// Automatic emphasis.
pub mod emphasis;
// Find highlights: the strongest 15-60 s stretches of a transcript.
pub mod highlights;
// Numbers, swearing and punctuation as the track shows them.
pub mod format;
pub mod place;
pub mod plan;
pub mod quotes;
// A known script as captions (lines, even spread, whole-span alignment).
pub mod script;
pub mod segment;
pub mod silence;
// Whisper's word times moved onto the speech (no aligner).
pub mod snap;
// Speech turns and speaker clustering.
pub mod speaker_sources;
pub mod speakers;
pub mod speech;
pub mod stream;
pub mod sync;
pub mod theme_edit;
// Translate to English.
pub mod translate;
// The caption tracks of a version in another shape.
pub mod version;
// The English voice on the graphics card (Dub to English).
pub mod voice;

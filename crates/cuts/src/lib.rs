//! The pure parts of the engine's `cuts`, `auto_clip` and `detect` command modules
//! (the specs, parsers, jobs and `Session` code stay in `effectcraft-engine`, which re-exports
//! what callers name).
//!
//! - [`cuts`]: the cut options and report, the clips Remove Silence / Remove Filler Words measure
//!   ([`cuts::Source`]), the per-file silence envelope store and the filler hits of a comp.
//! - [`auto_clip`]: Auto Clip's analysis (a score per frame), the process-wide store of the last
//!   analyses and the picks of the clips a cut splits.
//! - [`detect`]: Detect Objects' plan, its sampling and the helpers that read the boxes stored
//!   on a layer.
//! - [`beats`]: Detect Beats' markers from a beat grid, and which a re-run replaces.
//! - [`speaker_cut`]: Cut to Active Speaker's speech activity and shot list.
//! - [`text_cut`]: the clips and comp ranges of words selected in the Transcript.
//! - [`transcript_view`]: Hollistic — the Transcript panel's words in paragraphs, from the clips'
//!   own transcripts, and the clips not transcribed yet.
//! - [`reframe`]: Auto Reframe's analysis key, times and analysis, which layers it skips and the
//!   bake's keyframes.
//!
//! Pure Rust, no `unsafe`, no `unwrap` / `panic` outside tests.

pub mod auto_clip;
pub mod beats; // Detect Beats' markers.
pub mod cuts;
pub mod detect;
pub mod faceblur; // Blur Faces — the face analysis of `layer.autoFaceBlur`.
pub mod reframe;
pub mod speaker_cut; // Cut to Active Speaker's turn planner.
pub mod text_cut; // Cut / Keep only from the Transcript.
pub mod transcript_view; // Hollistic — the Transcript panel's paragraphs.

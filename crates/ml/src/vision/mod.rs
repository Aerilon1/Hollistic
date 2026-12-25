//! The frame engine: vision models through ONNX Runtime.
//!
//! The same shape as [`crate::speech`]: registry entries in [`crate::models::BUILTIN`] (ONNX
//! files under the frame weights folder, found there or in `<models>/frame-weights`), models
//! loaded once through [`crate::engine::Engine::model`] (so `unload` and idle unloading cover
//! them), and one function per worker command that `Engine::execute` dispatches to.
//!
//! - [`onnx`]: sessions (CUDA execution provider, CPU fallback), the float16 frame files the
//!   host and the worker exchange, padding and planar tensors.
//! - [`interp`]: frame interpolation (`interp`): RIFE.
//! - [`upscale`]: 2×/4× super-resolution (`upscale`): Compact, SPAN, CUGAN, RTMoSR.
//! - [`restore`]: same-size restoration models in order (`restore`): denoise, deblock, deblur,
//!   compression artefacts, deband, dehalo.
//!
//! - [`analyse`]: scene-change probabilities (`cuts`, Auto Clip); [`flownets`]:
//!   FlowNetS optical flow in Candle (`dedup`, Remove Dead Frames); [`depth`]: monocular depth
//!   (`depth`).
//! - [`segment`]: foreground mattes (`segment`, ISNet for animation); [`detect`]:
//!   object boxes (`detect`, YOLOv9).
//!
//! Later steps of the frame engine (upscaling, restoration, motion blur, analysis) add their
//! modules here and reuse [`onnx`].

// Scene cuts (`cuts`) and FlowNetS duplicates (`dedup`).
pub mod analyse;
// Object boxes (`detect`).
pub mod detect;
pub mod flownets;
pub mod interp;
pub mod onnx;
mod onnx_f32;
pub mod resize; // The plane helpers of the cutout and matte models
// The optimised copies' cache folder.
pub mod ort_cache;
// restoration.
pub mod restore;
mod sam2; // SAM 2.1 (the spike's graphs; a later step runs the encoder and decoder)
// Remove Background's `cutoutEmbed` / `cutoutDecode`.
pub mod cutout;
// Remove Background propagation (`cutoutPropagate`).
pub mod cutout_prop;
// Remove Background's soft edges (`matteRefine`).
pub mod matting;
// Mattes (`segment`).
pub mod segment;
pub mod upscale;
// RealViformer ×4, a temporal upscaler (a carried state per sequence).
pub mod realviformer;
#[cfg(test)]
mod tests_realviformer;

#[cfg(test)]
pub(crate) mod tests; // Its `ort_engine` serves the audio live tests too
#[cfg(test)]
mod tests_p5;
// depth.
// Mattes and object boxes.
#[cfg(test)]
mod tests_segment;
// Live video-memory measurements.
#[cfg(test)]
mod tests_memory;
// YuNet face detector evaluation (Blur Faces' detector choice).
#[cfg(test)]
mod tests_yunet;

/// What the vision commands keep between requests (besides the models in the engine's table).
#[derive(Default)]
pub struct State {
    /// `interp`: the last few frames sent, by the host's frame key.
    pub frames: interp::Frames,
    /// `upscale`: models whose tuned session failed to run (they load untuned).
    pub untuned: std::sync::Mutex<std::collections::HashSet<String>>,
    /// Remove Background's last few embeddings, by the host's key.
    pub cutout: cutout::Kept,
    /// Remove Background's memory banks of the passes in progress, by the host's key.
    pub cutout_banks: cutout_prop::Banks,
    /// RealViformer's carried states, by the host's sequence key.
    pub realviformer: realviformer::Kept,
}

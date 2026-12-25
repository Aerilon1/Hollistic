//! The ML worker library behind `effectcraft-ml-worker.exe`.
//!
//! The worker hosts every neural model Hollistic runs, out of the editor's process (a CUDA
//! fault or an out-of-memory can't take the editor down, and exiting frees the video memory).
//! It speaks the JSON-lines protocol of `effectcraft-ml-protocol` (`docs/ml-protocol.md`).
//!
//! - [`config`]: command-line arguments and environment variables.
//! - [`device`]: the Candle device (CUDA with the `cuda` feature, verified by a tiny matmul,
//!   else the CPU) and the ONNX Runtime environment (loaded from `--ort-dir` at run time).
//! - [`models`]: the model registry (file, SHA-256, size, licence, kind) and where files live.
//! - [`download`]: verified downloads (`.part` file, SHA-256, progress, cancel).
//! - [`engine`]: loaded models, idle unloading, the keep flag, per-job cancel flags, error
//!   classification, and the basic commands (`hello`, `unload`, `keep`, `check`, `download`).
//! - [`worker`]: the request loop (stdin reader thread, one writer, lanes).
//! - [`logging`]: the worker's log file, rotated at 5 MB.
//! - [`audio`]: WAV decoding, mixing to mono and resampling to 16 kHz (speech input).
//! - [`speech`]: the speech models (ECAPA speaker embedding → `similarity`; Whisper →
//!   `recognise`, `transcribe`; the MMS aligner → `align`).
//! - [`weights`]: a safetensors reader that loads one tensor at a time.
//! - [`vision`]: the frame engine's models through ONNX Runtime (RIFE →
//!   `interp`).
//!
//! Native only: on wasm32 the crate is empty (it is not part of `cargo xtask wasm`).

#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]

pub use effectcraft_ml_protocol as protocol;

#[cfg(not(target_arch = "wasm32"))]
pub mod config;
// The persisted cost table (weights, load times, activation peaks).
#[cfg(not(target_arch = "wasm32"))]
pub mod costs;
#[cfg(not(target_arch = "wasm32"))]
pub mod device;
#[cfg(not(target_arch = "wasm32"))]
pub mod download;
#[cfg(not(target_arch = "wasm32"))]
pub mod engine;
#[cfg(not(target_arch = "wasm32"))]
pub mod logging;
// video-memory pressure.
#[cfg(not(target_arch = "wasm32"))]
pub mod memory;
#[cfg(not(target_arch = "wasm32"))]
pub mod models;
// What a request will load (admission of nested jobs).
#[cfg(not(target_arch = "wasm32"))]
pub mod plan;
// `preload`: each module loads its own models ahead of time.
#[cfg(not(target_arch = "wasm32"))]
pub mod preload;
// The memory profile (every size taken from the machine) and system RAM.
#[cfg(not(target_arch = "wasm32"))]
pub mod profile;
#[cfg(not(target_arch = "wasm32"))]
pub mod ram;
// The model lane's line and its heartbeats.
#[cfg(not(target_arch = "wasm32"))]
pub mod audio;
#[cfg(not(target_arch = "wasm32"))]
pub mod sched;
#[cfg(not(target_arch = "wasm32"))]
pub mod worker;
// The decoded PCM kept between `recognise` and `align`.
#[cfg(not(target_arch = "wasm32"))]
pub mod audio_cache;
#[cfg(not(target_arch = "wasm32"))]
pub mod speech;
#[cfg(not(target_arch = "wasm32"))]
pub mod weights;
// The frame engine.
#[cfg(not(target_arch = "wasm32"))]
pub mod vision;
// Kokoro English voices (Dub to English on the graphics card).
#[cfg(not(target_arch = "wasm32"))]
pub mod tts;

#[cfg(all(test, not(target_arch = "wasm32")))]
mod testutil;

// The ONNX index-tensor audit (`--ignored`, the runtime and models folders).
#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests_ort_index;

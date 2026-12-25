//! The speech models, each in its own module with the same shape:
//!
//! - a registry id constant (`MODEL_ID`) and a [`crate::models::BUILTIN`] entry (file under the
//!   models folder, SHA-256, size, licence, kind, download source);
//! - a model type with `load(path, &candle_core::Device) -> Result<Self, JobError>` (weights read
//!   once, BatchNorm and similar folded at load) and pure inference methods on 16 kHz mono
//!   `f32` audio ([`crate::audio::load`]);
//! - one function per worker command, `fn <command>(engine, job, params) -> Result<Reply,
//!   JobError>`, which locates the weights (`Engine::require`: `missing_model` when absent),
//!   gets the model through `Engine::model` (loaded once, kept until `unload` or idle unload),
//!   checks `job.check()` between stages and reports `job.progress`; `Engine::execute`
//!   dispatches to it.
//!
//! Modules: [`ecapa`] (speaker embedding → `similarity`), [`whisper`] (speech recognition →
//! `recognise`, `transcribe`), [`align`] (forced alignment → `align`). [`dsp`] holds the short-time Fourier front end the
//! models share (speechbrain filterbanks, the Whisper log-mel).

pub mod align;
pub mod dsp;
pub mod ecapa;
pub mod whisper;
pub mod timing;
pub mod precision;

//! The built-in Library's content, all made by the project: the sound effects
//! ([`sfx`], deterministic synthesis written out as WAV bytes) and the vector stickers
//! ([`stickers`], plain data the engine turns into a shape layer with animation). No assets, no
//! third-party files; nothing here touches a project or a file.
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]

pub mod sfx;
pub mod stickers;

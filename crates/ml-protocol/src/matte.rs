//! Remove Background's soft edges: `matteRefine`,
//! a trimap-based matting network (ViTMatte small, MIT) on one frame.
//!
//! The host sends the source frame at full resolution (packed float16 RGB, as `cutoutEmbed`) and a
//! trimap of the same size (u8: 0 background, 128 unknown, 255 foreground); the worker writes the
//! alpha (u8, 0-255, the same size; the known pixels keep the trimap's value). Above 1080p the
//! network runs on [`MATTE_TILE`]-pixel tiles overlapping by [`MATTE_OVERLAP`] (B36), blended
//! linearly across the overlap; tiles with no unknown pixel are skipped.

use serde::{Deserialize, Serialize};

/// The matting models `matteRefine` runs.
pub const MATTE_MODELS: &[&str] = &["vitmatte-small"];
/// The model `matteRefine` runs when none is named.
pub const DEFAULT_MATTE_MODEL: &str = "vitmatte-small";
/// Each model's ONNX file (frame-weights relative; no public download: exported by
/// `model-export\vitmatte`), for the host's quick look whether it is installed.
pub const MATTE_FILES: &[(&str, &str)] = &[("vitmatte-small", "matting/vitmatte-small.onnx")];
/// The tile side above [`MATTE_TILE_ABOVE`] pixels.
pub const MATTE_TILE: u32 = 1024;
/// The tiles' overlap.
pub const MATTE_OVERLAP: u32 = 64;
/// Frames with more pixels than this (1080p) are tiled.
pub const MATTE_TILE_ABOVE: u64 = 1920 * 1080;
/// The trimap's unknown value.
pub const MATTE_UNKNOWN: u8 = 128;

/// `matteRefine`: see the module docs.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct MatteRefineParams {
    /// One of [`MATTE_MODELS`] (absent: [`DEFAULT_MATTE_MODEL`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    pub width: u32,
    pub height: u32,
    /// The frame file (`width × height × 3` float16, straight RGB 0-1).
    pub frame: String,
    /// The trimap file (`width × height` u8).
    pub trimap: String,
    /// The alpha file to write (`width × height` u8).
    pub alpha: String,
    /// The tile side (absent: [`MATTE_TILE`] above 1080p, untiled below; 0: never tile).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tile: Option<u32>,
}

/// `matteRefine`'s result.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct MatteRefineReply {
    pub alpha: String,
    pub width: u32,
    pub height: u32,
    /// The tiles the network ran on (1 untiled; 0: the trimap had no unknown pixel).
    pub tiles: u32,
    pub model: String,
    pub provider: String,
    pub ms: f64,
}

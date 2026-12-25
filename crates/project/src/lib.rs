//! The Hollistic document model.
//!
//! `Project` → items (folders, compositions, footage, solids) → `Comp` → `Layer` → property tree
//! ([`props`]). Compositions, and each layer within them ([`Layers`]), sit behind `Arc` so undo
//! snapshots share everything that did not change.

#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]

pub mod ae_order;
pub mod matchnames;
// Output Module ▸ Loudness.
pub mod audio_mix;
// Audio ▸ Preserve Pitch (per-layer checkbox).
pub mod audio_pitch;
pub mod audio_tracks;
pub mod build;
// auto-captions (transcripts on footage, caption tracks on comps).
pub mod captions;
// Caption themes (a caption track's looks) and the migration to them.
pub mod caption_theme;
// The caption box (a fork-only Layer Styles subgroup).
pub mod caption_box;
pub mod comp_ai; // Composition Settings ▸ AI
pub mod edit_info; // the facts agents read about sequence clips
pub mod essential;
// Saved footage In / Out marks.
mod file_check;
pub mod footage_marks;
// Hollistic's own project format version, inside upstream's schema.
pub mod hollistic_format;
pub mod limits;
// One material model (Metallic / Roughness over the classic Material Options).
pub mod material_map;
pub mod props;
pub mod rename_follow; // a renamed Project item renames its layers
pub mod render_queue;
pub mod render_templates;
pub mod track_screen;
// Edit mode (track timeline) metadata (renamed from `sequence`, which is now
// upstream's image sequences).
pub mod edit_sequence;
pub mod sequence;
pub mod styles;
pub mod tracking;
// Visualisers that hear their comp's whole sound (Audio Source).
pub mod mix_heard;

use std::collections::BTreeMap;
use std::sync::Arc;

pub use effectcraft_color::ColorSpace;
use effectcraft_color::{BlendMode, Label};
use effectcraft_time::{FrameRate, Tick};
pub use props::{Expression, FeatherFalloff, GroupKind, MaskMode, MaskMotionBlur, Node, ParamUi, PropGroup, Property, Uid, parse_path};
use serde::{Deserialize, Serialize};

pub use effectcraft_keyframe as keyframe;
pub use effectcraft_keyframe::{Keyframe, Value};

mod comp;
mod dirty;
mod footage;
mod item;
mod layer;
mod layers;
mod reach;
mod settings;

pub use comp::{Comp, Guide, Renderer, Resolution};
pub use footage::{AlphaMode, CineonSettings, CineonUnits, FieldOrder, Footage, FootageKind, Proxy, Solid, SourceLayer, VIDEO_EXTENSIONS, cineon_log_to_lin};
pub use item::{Heard, Item, ItemId, ItemKind, LayerId};
pub use item::{MAX_NEXT_ID, NO_LAYER};
pub use layer::{
    AutoOrient, FORK_READS_OTHER_TIMES, FrameBlend, Layer, LayerSource, LightKind, MatteKind, PrimitiveKind, Quality, Sampling, Switches, TrackMatte,
    is_audio_effect, reads_other_frames, text_layer_name,
};
// The fork's footage types (`footage.rs`).
pub use footage::{DedupMap, DepthBake, FrameProcess};
pub use hollistic_format::HOLLISTIC_FORMAT;
pub use layers::Layers;
pub use reach::{ExprReach, PixelReach, expression_reach};
pub use settings::{
    APP_VERSION, BitDepth, ColorEngine, CuePoint, HdrMode, Marker, ProjectError, ProjectSettings, SCHEMA_EFFECT_SPACE, SCHEMA_VERSION, SavedView,
    TimeDisplayStyle, is_newer_version, saved_by, saved_view,
};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Project {
    pub schema: u32,
    /// Hollistic's own format version ([`hollistic_format`]); 0 in files from before
    /// it and in files upstream EffectCraft saved, which ignores it.
    #[serde(default)]
    pub hollistic_format: u32,
    pub settings: ProjectSettings,
    pub items: BTreeMap<ItemId, Item>,
    pub next_id: u64,
    /// The Render Queue (Composition ▸ Add to Render Queue).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub render_queue: Vec<render_queue::RenderQueueItem>,
    /// Render Settings / Output Module templates and their defaults.
    #[serde(default, skip_serializing_if = "render_templates::RenderTemplates::is_default")]
    pub render_templates: render_templates::RenderTemplates,
    /// Render Queue preferences (Notify, storage overflow folders).
    #[serde(default, skip_serializing_if = "render_queue::RenderQueuePrefs::is_default")]
    pub render_prefs: render_queue::RenderQueuePrefs,
}

/// `name` ends in a file extension: a `.` then 1–5 alphanumerics with at least one
/// letter (`.mp4`, `.m4a`, `.h264`; not `Version 1.1`), after a non-empty stem.
fn has_file_extension(name: &str) -> bool {
    name.rsplit_once('.').is_some_and(|(stem, ext)| {
        !stem.is_empty() && (1..=5).contains(&ext.len()) && ext.chars().all(|c| c.is_ascii_alphanumeric()) && ext.chars().any(|c| c.is_ascii_alphabetic())
    })
}

#[cfg(test)]
mod tests;
// Caption themes and their migration.
#[cfg(test)]
mod tests_caption_theme;

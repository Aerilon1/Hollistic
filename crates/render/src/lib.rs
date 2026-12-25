//! The Hollistic compositor (CPU reference path).
//!
//! `Renderer::comp_frame` renders a composition at a time:
//! bottom-to-top over visible layers → **source** (solid, footage, text, shapes, precomp) →
//! **masks** → **effects** → **transform** (2D affine or 3D projective through the active camera,
//! with motion blur sub-samples) → **track matte** → **blend** with the layer's mode and opacity.
//! Adjustment layers run their effects on everything below, limited by their own bounds/masks.

#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]

// AI frame interpolation hook (Frame Blending ▸ AI).
pub mod ai;
// Frame Blending ▸ AI Protected Regions.
pub mod ai_protect;
// The effect host's side of the AI effects (failed steps stop an export).
mod ai_fx_host;
mod ai_single_flight; // One render processes a frame at a time
// Flow Retime's host frame access and the shared AI in-between.
pub mod audio;
pub mod audio_feat_host; // The audio feature cache's audio sources (pub)
pub mod auto;
pub mod cache;
pub mod canvas_pool; // Recycled top-level canvases
pub mod caption_box; // The caption box style
pub mod color;
pub mod comp_ai; // Composition Settings ▸ AI
pub mod cutout_fallback; // The prompt-carried fallback (Roto Brush's chain)
pub mod cutout_model; // What makes Remove Background's masks (the model slot)
pub mod cutout_prop; // Remove Background propagation (passes, the job's runner)
pub mod cutout_store; // Remove Background's masks and embeddings
pub mod disk_cache;
mod flow_host;
pub mod frame_budget; // The ledger of in-flight frame memory
// Flow Retime's drawings analysis (derived data, its caches).
pub mod flow_drawings;
pub mod key_memo; // Flow Retime's key inputs, once per project revision
use color::Region;
pub mod eval;
// The fork's own render modules.
mod beat_host; // Flicker / Jolt: the span's markers and their layer-cache term
pub mod decode_plan; // The footage frames a render reads, for decode-ahead
mod emit_mesh; // CC Particle World emitted from a 3D layer
pub mod footage_forward; // Wrappers forward every footage method (tests)
pub mod masks;
pub mod occlusion; // Occlusion culling
pub mod passes;
pub mod plain_footage; // Plain footage composites from the decoded frame
pub mod react; // React to: the spec, its canonical expression, shaping, raw signals
// The 3D layers particles hide behind.
pub mod reads;
mod scene_depth;
pub mod shapes;
pub mod styles;
pub mod text;
pub mod three_d;
pub mod thumbnail; // Filmstrip thumbnails
mod vapor_host; // A stateful effect's input keys (Facet Trace)
// The visualisers' Audio Source: the comp's sound, its cache term, Fit to Frame Width.
pub mod visualiser;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

pub use auto::{AutoKey, AutoPick, AutoTicket};
pub use cache::{CacheStats, LayerCache, LayerStore, PrefetchStore};
use effectcraft_color::BlendMode;
use effectcraft_effects::{Buf, EffectCtx, EffectEnv, EffectHost, LayerPixels, Params};
use effectcraft_geom::{Mat3, Mat4, vec2};
use effectcraft_project::{Comp, Footage, FootageKind, FrameBlend, GroupKind, ItemId, ItemKind, Layer, LayerSource, MatteKind, Project, Quality, Sampling};
pub use effectcraft_raster::Image;
use effectcraft_raster::{WarpOpts, composite_warp_changed};
use effectcraft_time::{FrameRate, TICKS_PER_SECOND, Tick};
pub use eval::{EvalCtx, ExprHost, effect_bounds, source_size};
// The depth library's view of a layer outside a render (Prepare, the Depth library tab).
pub use ai_fx_host::LayerDepthHost;
pub use ai_fx_host::footage_stats_here;
use rayon::prelude::*;

mod accel;
mod footage;
mod frames;
mod fx_host;
mod layers;
mod opts;
mod pipeline;

mod fork_renderer; // The fork's own Renderer methods (AI processing, reduced decode, frame blending ▸ AI)

pub use accel::{Accelerator, Backend, FrameMemory, FxStep, FxTarget};
pub use footage::AHEAD_LEVELS8; // Hollistic: decode ahead as 8-bit levels
pub use footage::HardwareDecode; // Hollistic: Settings ▸ Import ▸ Hardware Decoding
pub use footage::{CancellableFootage, DecodeCounters, FloatCurve, FootageSource, NoFootage, is_vector_footage, missing_item_problem, vector_fit};
pub use footage::{FootageMemory, footage_memory, set_memory_reporter}; // Hollistic: the memory report
pub(crate) use fork_renderer::{AI_WEIGHT_TAG, AiPlan, ai_frame_id, ai_pair_id, blend_key, raw_id};
pub use fork_renderer::{ai_footage_position, ai_weight, footage_position}; // F3
pub(crate) use frames::frame_blend_mode;
pub use frames::{
    adaptive_samples, blend_frames, cineon_frame, content_bounds, extended_region, field_frame, frame_position, frame_size, interpret_pixels, kurbo_path,
    render_frame, roi_inside,
}; // The fork's modules read it at the crate root
// The fork's hosts (`flow_host`, `comp_ai`, `audio_feat_host`) build FxHosts.
use fx_host::FxHost;
use fx_host::MAX_FX_DEPTH;
pub(crate) use fx_host::comp_scene;
pub use fx_host::essential_overrides;
pub use layers::{Placement, StyledLayer};
pub(crate) use opts::Collapse3d;
pub use opts::{LayerTiming, RenderOpts};
use opts::{MAX_THROUGH, Through};
pub use pipeline::{Collapsed, FootagePicture, MediaOverride, PropertyOverride};

pub struct Renderer<'a> {
    pub project: &'a Project,
    pub footage: &'a dyn FootageSource,
    pub expr: Option<&'a dyn ExprHost>,
    pub opts: RenderOpts,
    /// Processed-layer cache shared across frames (see [`cache`]). `None` renders everything.
    pub cache: Option<&'a LayerCache>,
    /// Where the source files this render reads are noted (see [`reads`]): the frame's own,
    /// from the footage source and from the buffers the layer cache serves. `None` records
    /// nothing for the frame (buffers kept in the layer cache still record theirs).
    pub reads: Option<&'a reads::ReadLog>,
    /// Optional per-layer timing sink (`frame --bench` / perf readouts).
    pub profile: Option<&'a std::sync::Mutex<Vec<LayerTiming>>>,
    /// GPU backend used when [`RenderOpts::backend`] asks for it.
    pub accel: Option<&'a dyn Accelerator>,
    /// Current nesting depth (precomp recursion guard).
    depth: usize,
    /// The project's colour pipeline (bit depth, working space, linear blending).
    pub(crate) pipe: color::Pipe,
    /// Collapsed precomp being drawn into its parent: nested comp pixels → parent comp pixels
    /// (before the output scale).
    outer: Option<Mat3>,
    /// Opacity of the collapsed precomp layers this comp is drawn through.
    opacity_mul: f32,
    /// Collapsed precomp: nested 3D layers join the parent's 3D space.
    pub(crate) collapse3d: Option<Collapse3d<'a>>,
    /// Switches inherited from the precomp layers this comp is rendered through (see
    /// [`RenderOpts::nested_switches`]): the worst quality and whether motion blur is allowed.
    pub(crate) inherited: Option<(Quality, bool)>,
    /// Classic 3D depth of field is left to an accelerator ([`three_d::Plane3d::dof`]).
    pub(crate) defer_dof: bool,
    /// This renderer draws into the top-level frame's canvas (the top comp, or a collapsed
    /// precomp drawn straight into it): the region of interest's offset applies.
    top: bool,
    /// The collapsed precomp layers this comp is drawn through, outermost first: motion blur
    /// re-evaluates their transforms at each sub-sample (see [`Renderer::buf_matrix_at`]).
    through: [Option<Through<'a>>; MAX_THROUGH],
    /// More collapsed levels than [`MAX_THROUGH`]: their motion is not blurred.
    through_lost: bool,
    /// The AI in-betweens an effect's fetch prefetched ([`FxHost::prefetch_at`]), read
    /// before the layer cache: a small or busy cache may evict them before the samples are read.
    ai_stash: Option<&'a AiStash>,
    /// A source position forced on one layer for this render (Flow Retime's
    /// [`EffectHost::self_frame`] / [`EffectHost::ai_inbetween`], `flow_host`).
    source_at: Option<&'a flow_host::Forced>,
    /// The collapsed precomps a renderer for nested work on the same layers
    /// ([`Self::nested`]: an effect's `self_at` and layer reads) came from: [`Self::nested`]
    /// clears `outer` and `through` (their placement), but AI Upscale's Auto plans the drawn
    /// size through them (`ai_fx_host::drawn_scale`). Not passed into a nested comp.
    drawn_through: Option<DrawnThrough<'a>>,
    /// Layer-space consumers must not use the viewport raster optimization.
    pub(crate) whole_raster: bool,
}

/// See [`Renderer::drawn_through`]: the collapsed precomp chain a layer is drawn
/// through (`through`, `lost`) and its matrix at the current frame (`outer`).
#[derive(Clone, Copy)]
pub(crate) struct DrawnThrough<'a> {
    pub(crate) outer: Option<Mat3>,
    pub(crate) through: [Option<Through<'a>>; MAX_THROUGH],
    pub(crate) lost: bool,
}

/// Prefetched AI in-betweens by frame-blend key ([`Renderer::prefetch_ai`]).
pub(crate) type AiStash = std::sync::Mutex<AiMade>;

/// in-betweens by cache key, with the source files each was made of
/// ([`crate::reads`]).
pub(crate) type AiMade = std::collections::HashMap<u64, (Arc<Buf>, Arc<reads::ReadFiles>)>;

#[cfg(test)]
mod tests;
// Bokeh Blur's copy of the 3D span gather equals the original.
#[cfg(test)]
mod tests_bokeh_core;
#[cfg(test)]
mod tests_caption_box;
// Effects measure a centred shape layer's bounds like a solid's.
#[cfg(test)]
mod tests_shape_bounds;
// Effects re-render when a layer they read (an Audio Layer) moves.
#[cfg(test)]
mod tests_audio_refs;
// Frame Blending ▸ AI.
#[cfg(test)]
mod tests_ai;
// Flow Retime's host frame access.
#[cfg(test)]
mod tests_flow_host;
// The Flow Retime effect rendered.
#[cfg(test)]
mod tests_comp_ai;
#[cfg(test)]
mod tests_flow_retime;
// The AI Matte effect's alpha and keys.
#[cfg(test)]
mod tests_matte;
// Pin Field's Use Comp Camera and its cache key.
#[cfg(test)]
mod tests_pinfield;
// Audio sources follow what the mixer plays.
#[cfg(test)]
mod tests_audio_follow;

//! Flow Retime (1170+) — dense optical flow for retiming, the CPU reference of every
//! stage. Pure Rust, no `unsafe`, no `unwrap` / `panic` outside tests; every public function
//! returns a `Result` or a value with a defined meaning for degenerate input.
//!
//! ```text
//!  frame A ─┐                                 ┌─ fw (A → B) ─┐
//!           ├─ structure ─ pyramid ─┬─ DIS ───┤              ├─ refinement per level,
//!  frame B ─┘   (luma, …)           │         └─ bw (B → A) ─┘   consistency, occlusion
//!                     global motion ┘ (seed)
//! ```
//!
//! - [`structure`]: the image flow is computed on (luma; gradient, lines and segments optional:
//!   Tracking Prep, [`Prep`]).
//! - [`lines`]: the line map (black-hat ∧ XDoG, hysteresis); [`quantize`]: the cel's
//!   palette; [`segments`]: the flat-colour regions the lines enclose ([`cel`] does all three).
//!   The line map is **not** the retime bench's frozen `LINES_V1` extractor (that one never moves
//!   with tuning here).
//! - [`pyramid`]: Gaussian + 2× reduction levels with gradients (`track::plane::Plane`).
//! - [`global`]: the camera's homography from KLT features + RANSAC (the DIS seed).
//! - [`dis`]: Dense Inverse Search, coarse to fine, both directions.
//! - [`field`]: [`FlowField`] (f32) and its packed cache form [`Packed`] (1/16 px i16).
//! - [`refine`]: variational refinement per level (Charbonnier brightness + gradient
//!   constancy, normalised; smoothness with a per-pixel weight plane; red-black SOR).
//! - [`consistency`]: forward-backward round trip → confidence `exp(−e²/σ²)·exp(−ρ/σ_p)` and
//!   occlusion (Sundaram: `e² > 0.01 (|w|² + |ŵ|²) + 0.5`, or leaving the frame), both directions.
//! - [`estimate`]: the full pipeline with [`FlowOpts`]; **[`FlowOpts::hash`] is the cache-key
//!   contract** (stable FNV-1a of every setting in order, pinned by a test).
//! - [`size`]: the working size depends only on the source (long side ≤ 1920, even), never
//!   on the preview buffer, so every resolution of a pair shares one field; scale it with
//!   [`FlowField::scaled_to`].
//!
//! - [`fuse`]: per-pixel fusion of motion candidates (refined DIS, GMFlow, the camera's
//!   homography) by photometric + forward-backward cost, mode-filtered labels, then refined: the
//!   Quality ▸ Best field.
//! - [`matching`]: which segment of drawing B each segment of A became (colour, area,
//!   shape, position under the global motion; [`hungarian`] assignment with a cost gate);
//!   [`anchors`]: an affine per matched pair and the dense anchor field, which seeds DIS
//!   ([`FlowOpts::anchored`]) and is the fusion's `Anchored` candidate. Warp Fix carries
//!   its regions through a shot by the same pairs.
//! - [`synth`]: in-betweens from a field: **Cel Synth** (bidirectional softmax forward
//!   [`splat`], [`fill`] pull-push for holes) and **Motion Weighted** (a backward gather), both
//!   finished by the [`failsafe`] hold (unmatchable tiles show the nearer drawing).
//!   [`estimate_draft`] is the Draft tier's field (block matching + the consistency stage).
//!
//! - [`smooth`]: edge-aware smoothness weights (the refinement's `ω`, Tracking
//!   Prep ▸ Lines); fusion's line-alignment term ([`FuseOpts::lines`]); Cel Synth's
//!   [`line_layer`] (outlines warped from one drawing, redrawn at their width) and [`palette`]
//!   snap (flat areas back to the drawings' colours).
//!
//! - [`warp_detect`]: per-pixel warp evidence (fold-over, shear, round trip,
//!   background dragged by the subject), per-segment deformation beyond the match and the pair's
//!   warp score; [`rigidity`]: Auto Rigidity (flagged segments move as one rigid / affine piece).
//!
//! - [`events`]: shot events on the drawings analysis' thumbs (cuts, dissolves,
//!   flashes, smears, static overlays) that Flow Retime holds, blends or protects.
//!
//! - [`regions`]: per-region cadence (camera-compensated tile residuals, the tiles
//!   clustered by when they change, each region's own drawings): Drawings ▸ Per region.
//!
//! - [`guides`]: points and paths the user names (a guide term in the refinement of
//!   every level, DIS starting from them, a thin-plate correction of neural / fused flows inside
//!   the guide's segment).
//!
//! - [`fix`]: Warp Fix (a region named by seed points and a behaviour, propagated
//!   through the shot by the segment matches, applied after Auto Rigidity).
//!
//! - [`layers`]: FG mattes split a pair into layers, each solved with the others'
//!   pixels at data weight 0 and synthesised from its own pixels, then composited.
//!
//! - [`vblur`]: vector motion blur (an output frame blurred along its own motion
//!   over a shutter in one pass: a reconstruction filter with speed as depth).
//!
//! - [`tuning`]: the named constants the retime bench's sweeps tune ([`Tuning`]:
//!   the fail-safe hold's rule and threshold, Cel Synth's look and the occlusion rule for new
//!   instances).
//!
//! This crate is the CPU reference: the GPU kernels (`crates/gpu`) are checked against it,
//! and it is the fallback when a kernel is unavailable.
//!
//! **Determinism rule.** The same input gives the same bits on any thread count: rayon only maps
//! (every result is gathered by index), no reduction depends on thread order, RANSAC has a fixed
//! seed, and red-black passes read only the other colour. Tests hold 1 vs 8 threads to
//! bit equality.
//!
//! Layer: L2, with the same-layer edge `flow → track` (it reuses `track`'s planes, KLT and
//! RANSAC rather than copying them) and `effects → flow`.

#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]

// Refinement, consistency, the full estimate and the working size.
pub mod consistency;
pub mod dis;
pub mod estimate;
pub mod field;
pub mod global;
// Illum — pairwise illumination normalization for flow estimation.
pub mod illum;
pub mod pyramid;
pub mod refine;
pub mod size;
pub mod structure;
// Cel Synth (splat, hole fill, fail-safe hold) and Motion Weighted.
pub mod failsafe;
pub mod fill;
pub mod splat;
pub mod synth;
// Flow fusion (Quality ▸ Best).
pub mod fuse;
// The line map, colour quantisation and segments.
pub mod lines;
pub mod quantize;
pub mod segments;
// Segment matching, its assignment and the anchors.
pub mod anchors;
pub mod hungarian;
pub mod matching;
// edge-aware smoothness, the line layer and the palette snap.
pub mod line_layer;
pub mod palette;
pub mod smooth;
// The warp detector and Auto Rigidity.
pub mod rigidity;
pub mod warp_detect;
// Shot events (cuts, dissolves, flashes, smears, static overlays).
pub mod events;
// per-region cadence.
pub mod regions;
// Warp Fix (the fix model, resolution, propagation, behaviours).
pub mod fix;
// Warp Fix ▸ Soft (as-rigid-as-possible).
pub mod arap;
// Warp Fix pins (snapping, suggestions, the drag) and the loose outline.
pub mod outline;
pub mod pins;
// Flow guides (points and paths the flow honours).
pub mod guides;
// Layered flow (FG mattes: per-layer solve and synthesis).
pub mod layers;
// Vector motion blur.
pub mod vblur;
// The tunable constants (the retime bench's sweeps).
pub mod tuning;

#[cfg(test)]
mod tests_support;

pub use anchors::{Anchor, Anchored, anchor_field, anchors_of, segment_anchors};
pub use consistency::{OCC_VERSION, OccOpts, consistency, consistency_with};
pub use dis::{DisOpts, dis_pair, estimate_dis};
pub use estimate::{FlowOpts, Seed, estimate, estimate_anchored, estimate_draft, estimate_guided, estimate_seeded, seed, structure_pair};
pub use events::{EVENTS_VERSION, Event, EventKind, EventOpts, OverlayMask};
pub use field::{Dir, FLOW_VERSION, FlowField, Packed};
pub use fix::{Behaviour as FixBehaviour, FIX_VERSION, Fix, FixOpts, Fixes};
pub use fuse::{Candidate, FuseOpts, Kind as CandidateKind, fuse, homography_field};
pub use global::global_motion;
pub use guides::{GUIDES_VERSION, Guide, Guides};
pub use hungarian::{Assignment, assign};
pub use layers::{LAYERS_VERSION, LayeredFlow, Matte as LayerMatte, estimate_layered, estimate_masked, synth_layered};
pub use lines::{LINE_MAP_VERSION, LineMap, LineOpts, line_map};
pub use matching::{MATCH_VERSION, MatchOpts, Pair, match_segments};
pub use pyramid::{Level, Pyramid};
pub use quantize::{QuantOpts, Quantized, quantize};
pub use refine::{RefineOpts, refine};
pub use regions::{REGIONS_VERSION, Region, RegionMask, Role};
pub use rigidity::{Fit as RigidFit, Fixed, RIGIDITY_VERSION, RigidOpts, auto_rigidity};
pub use segments::{Cel, CelOpts, LINE, Segment, Segments, cel, segments};
pub use size::{to_working, working_size};
pub use smooth::{SMOOTH_VERSION, SmoothOpts, smooth_weight};
pub use structure::{CONTRAST_SIGMA, Prep, PrepKind, SENSITIVITY_RANGE, StructureOpts, contrast_normalise, structure};
pub use synth::{CEL_SYNTH_VERSION, DrawingPrep, SynthOpts, cel_synth, cel_synth_prepped, drawing_prep, motion_weighted};
pub use tuning::{HoldRule, Tuning};
pub use vblur::{Motion, VBLUR_VERSION, VblurOpts, vblur};
pub use warp_detect::{Evidence, SegWarp, WARP_VERSION, WarpOpts, WarpScore, detect as detect_warp};

/// Why a flow couldn't be estimated.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FlowError {
    /// The two frames differ in size.
    Size { a: (u32, u32), b: (u32, u32) },
}

impl std::fmt::Display for FlowError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FlowError::Size { a, b } => write!(f, "flow: frames differ in size ({}x{} vs {}x{})", a.0, a.1, b.0, b.1),
        }
    }
}

impl std::error::Error for FlowError {}

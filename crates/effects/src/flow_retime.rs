//! Flow Retime's host access: the
//! effect's id and what the renderer tells it about its layer's source frames
//! ([`crate::EffectHost::source_position`], [`crate::EffectHost::self_frame`],
//! [`crate::EffectHost::ai_inbetween`]).
//!
//! **Flow Retime** (`ec.time.flowRetime`):
//! Effects & Presets ▸ Time (and ▸ AI, [`ALSO_LISTED`]). One frame for every comp frame from the
//! layer's own timing:
//!
//! - **Time:** Layer timing (the default) follows Time Remap and Time Stretch
//!   ([`crate::EffectHost::source_position`]); Speed and Source Frame are effect-only time like
//!   Timewarp's ([`crate::time_fx::timewarp_source_time`] in source frames: Time Remap ignored, the
//!   sound can't follow). The position is clamped to the frames the layer can show (before the
//!   start / past the end the first / last frame holds).
//! - **Interp:** Hold shows the frame at or before the position (what Frame Blending ▸ Off shows),
//!   Blend cross-fades it with the next one, Neural asks the AI interpolation model for the
//!   in-between ([`crate::EffectHost::ai_inbetween`]): the same code, cache and pixels as Frame
//!   Blending ▸ AI. Pairs are always `(i, i + 1)`, lower frame first, so playing backwards reuses
//!   the forward in-betweens.
//! - **Neural Model:** Auto (the AI Engine's model: pixels and cache keys exactly Frame Blending ▸
//!   AI's) or one of [`NEURAL_MODELS`]; **Hold at Cuts:** Auto (the AI Engine's scene-cut guard),
//!   On (its threshold, or the default when it is off), Off.
//! - Flow Retime reads its layer with **0** effects (unlike upstream's time effects, which see the
//!   effects before them): it needs the source frames' identity and the AI frame cache. Effects
//!   above it in the stack aren't seen; effects after it see the retimed frames.
//! - Layers without source frames (solids, text, shapes, adjustment layers) pass through
//!   unchanged.
//!
//! The **Drawings** group: Flow
//! Retime interpolates between drawings, not frames. Drawings ▸ Auto / On 2's / 3's / 4's keeps
//! one frame per drawing ([`DrawingsSettings`]: First Drawing pins the phase, Keep Extra
//! Drawings, Follow ▸ Box measures inside a box); the in-betweens go between the kept drawings
//! ([`drawing_pair`]). The kept list ([`Drawings`]) is derived data the host keeps
//! ([`crate::EffectHost::drawings`], the renderer's `flow_drawings`): never stored in the
//! project. While it is being found the effect renders like Every frame.
//!
//! The Drawings controls: Follow ▸
//! Matte layer (`followMatte`), Show ▸ Drawings Only ([`Settings::drawings_only`]); the strip, the
//! First Drawing row and the viewer badge live in `ui-egui`, the Follow box handle in
//! [`crate::handles`].
//!
//! Interp ▸ **Motion Weighted** and ▸ **Cel Synth**:
//! Flow Retime's own synthesis on a dense flow (`effectcraft_flow`), at a **Quality** of Draft
//! (block matching) or Good (the refined flow), with the fail-safe **Hold Below Confidence**
//! ([`classic`]).
//!
//! Quality ▸ **Best**: the pair's Good flow,
//! the ML worker's neural flow and the camera's homography fused per pixel
//! ([`classic::best_flow`]); without the flow model a viewer shows Good (the header says so) and
//! a final render stops. **Neural Flow** ▸ Fused hands that flow to Interp ▸ Neural's
//! two-graph models ([`InbetweenOpts::fused`]).
//!
//! **Tracking Prep**: what the flow is
//! computed on besides luma (None; Edge: the gradient channel; Lines: the line map,
//! `effectcraft_flow::Prep`), for Motion Weighted / Cel Synth's Good and Best flows. Flow input
//! only, never output pixels. **Show ▸ Lines / Segments** ([`CelView`]): the nearer drawing's line
//! map in red over it, or its segments in stable pseudo-colours with the lines black
//! ([`crate::flow_cels`]); no interpolator request.
//!
//! Cel Synth's **Line Layer** (the outlines warped from one drawing and redrawn at
//! their width over the fill) and **Palette Snap** (flat areas back to the drawings' colours within
//! a ΔE); Tracking Prep ▸ Lines also turns on the
//! edge-aware smoothness and Best's line-alignment term. New defaults (Line Layer on, Palette Snap
//! 6) apply to every Cel Synth instance, saved ones included: their pixels change, and
//! `effectcraft_flow::CEL_SYNTH_VERSION` moves their keys.
//!
//! **Auto Rigidity** (0-100, default
//! 50, Motion Weighted / Cel Synth at Good / Best): every drawing pair's flow gets a warp score
//! and the segments it bends badly move as one rigid / affine piece ([`crate::flow_warp`]); on by
//! default for every instance, saved ones included (their pixels change). **Show ▸
//! Warp**: the pair's warp evidence as a heatmap over the in-between (green → red), the segments
//! Auto Rigidity replaced outlined in white; no interpolator request.
//!
//! **shot events**: the drawings analysis also
//! finds cuts, flashes, dissolves, smears and static overlays ([`Drawings::events`]). Neural, Motion
//! Weighted and Cel Synth hold across a cut or a flash, cross-fades through a dissolve and holds (**Smears** ▸
//! Hold) or cross-fades (▸ Blend) a smeared pair ([`event_plan`]): no flow and no model request
//! there. **Protect Overlays** (default on) shows the nearer drawing's pixels where a static
//! overlay (hard subtitles, logos) sits, in every in-between ([`protect_overlays`]; a layer's own
//! AI Protected Regions still apply on top).
//!
//! Drawings ▸ **Per region**: the analysis
//! also finds the parts of each shot that change on their own schedule (a pan on 1's, a character
//! on 2's; [`Drawings::regions`], `effectcraft_flow::regions`); each region is made between its
//! own drawings ([`region_plans`], the shot events per region pair) and the results are blended by
//! the regions' feathered masks ([`composite_regions`]); regions on the same pair share one
//! in-between. With Follow ▸ Box / Matte layer, Follow's area is one region and the rest the other
//! (Follow stays the manual override). The depth effects after Flow Retime and the Show
//! views follow the whole frame's drawings.
//!
//! **Timing** (shown with Drawings ▸ Per region or
//! Follow ▸ Box / Matte layer): Smooth (the default) makes every region as an earlier version does; **Keep drawn
//! feel** smooths only the regions that move with the camera (`effectcraft_flow::Role::Camera`)
//! and holds each drawn region's drawing, moved by the camera from its drawing's time to the
//! output time (`Region::held_map`), over them by its mask ([`keep_plans`], [`composite_keep`]).
//! With Follow set outside Per region, Keep has the analysis find Follow's two regions
//! ([`DrawingsSettings::regions`]). Where a shot has no drawn region Keep is Smooth.
//!
//! **Motion Blur** (group `motionBlur`) and **Show ▸ Flow** ([`motion`]): each
//! Motion Weighted / Cel Synth frame blurred along its own motion in one pass; the motion as an
//! image; Pixel Motion Blur after a Flow Retime in a flow mode blurs with it.

use std::sync::Arc;

use effectcraft_keyframe::Value;
use effectcraft_project::ParamUi;
use serde::{Deserialize, Serialize};

use crate::{Buf, EffectCtx, EffectHost, EffectSpec, Params, p, popup, slider};
/// Per region's regions (for the UI, which doesn't use the flow crate).
pub use effectcraft_flow::{Region, RegionMask};

/// The Flow Retime effect's id (Reset Time removes exactly this id).
pub const ID: &str = "ec.time.flowRetime";

/// The Segment Anchors parameter's id.
pub const SEGMENT_ANCHORS: &str = "segmentAnchors";

/// The Time popup. Every popup list here is append-only: saved instances store
/// the index.
pub const TIME_MODES: &[&str] = &["Layer timing", "Speed", "Source Frame"];

/// The Interp popup (Motion Weighted and Cel Synth appended).
pub const INTERPS: &[&str] = &["Hold", "Blend", "Neural", "Motion Weighted", "Cel Synth"];

/// The Quality popup of Motion Weighted / Cel Synth (append only;
/// Best appended).
pub const QUALITIES: &[&str] = &["Draft", "Good", "Best"];

/// The Neural Flow popup of Interp ▸ Neural (append only): the model's own flow, or
/// Quality ▸ Best's fused flow handed to the model's synthesis (two-graph models only,
/// [`TWO_GRAPH_MODELS`]).
pub const NEURAL_FLOWS: &[&str] = &["Model's own", "Fused"];

/// The interpolation models that run a flow graph and a synthesis graph (GMFSS
/// Fortuna union; `ml_protocol::INTERP_TWO_GRAPH`, which an aibridge test holds equal): Neural
/// Flow ▸ Fused hands them our flow, other models ignore it.
pub const TWO_GRAPH_MODELS: &[&str] = &["gmfss-union"];

/// Whether interpolation model `model` (wire name) takes a flow of ours.
pub fn two_graph(model: &str) -> bool {
    TWO_GRAPH_MODELS.contains(&model)
}

/// Hold Below Confidence's default.
pub const HOLD_BELOW: f64 = 0.35;

/// Interp ▸ Neural's index, the default.
pub const NEURAL: u32 = 2;

/// Interp ▸ Cel Synth's index.
pub const CEL_SYNTH: u32 = 4;

/// Interp ▸ Motion Weighted's index.
pub const MOTION_WEIGHTED: u32 = 3;

/// Palette Snap's default (ΔE76) and its range. 12 (was 6:
/// `flow::Tuning::DEFAULT`, retuned on the retime bench; instances saved with 6 keep it).
pub const PALETTE_SNAP: f64 = 12.0;

/// Tracking Prep's index for new instances: Lines (`flow::Tuning::DEFAULT`; an
/// instance saved before Tracking Prep existed reads None, `migrate::legacy_default`).
pub const TRACKING_PREP: u32 = 2;
pub const PALETTE_SNAP_MAX: f64 = 20.0;

/// The interpolation models (wire name, label) after Auto in the Neural Model
/// popup: the ML worker's `INTERP_MODELS` in their order with `effectcraft_aibridge::model_label`'s
/// names (`effectcraft-aibridge` checks both).
pub const NEURAL_MODELS: &[(&str, &str)] = &[("rife4.22", "RIFE 4.22"), ("rife4.25", "RIFE 4.25"), ("gmfss-union", "GMFSS Fortuna (animation)")];

/// The Neural Model labels of the ten deleted RIFE versions. The popup stores
/// an index, so an instance saved with the 13-row list is brought up to date by `migrate`'s remap
/// by label: the kept models find their new index, a deleted one opens on Auto.
pub const REMOVED_NEURAL_LABELS: &[&str] = &[
    "RIFE 4.22-lite",
    "RIFE 4.25-lite",
    "RIFE 4.25-heavy",
    "RIFE 4.21",
    "RIFE 4.20",
    "RIFE 4.18",
    "RIFE 4.17",
    "RIFE 4.16-lite",
    "RIFE 4.15-lite",
    "RIFE 4.6",
];

/// The new label of a saved Neural Model option `label` of effect `fx`'s parameter
/// `pid` ([`REMOVED_NEURAL_LABELS`] → Auto), `None`: unchanged.
pub fn label_alias(fx: &str, pid: &str, label: &str) -> Option<&'static str> {
    (fx == ID && pid == "neuralModel" && REMOVED_NEURAL_LABELS.contains(&label)).then_some("Auto")
}

/// The Neural Model popup in earlier versions (Auto first). A look stores the
/// index without its label, so `effectcraft-looks` reads a look made then through this list.
pub const OLD_NEURAL_OPTIONS: [&str; 14] = [
    "Auto",
    "RIFE 4.22",
    "RIFE 4.22-lite",
    "RIFE 4.25",
    "RIFE 4.25-lite",
    "RIFE 4.25-heavy",
    "RIFE 4.21",
    "RIFE 4.20",
    "RIFE 4.18",
    "RIFE 4.17",
    "RIFE 4.16-lite",
    "RIFE 4.15-lite",
    "RIFE 4.6",
    "GMFSS Fortuna (animation)",
];

/// The Neural Model index today of index `i` of
/// [`OLD_NEURAL_OPTIONS`]: a kept model's new index; Auto, a deleted version or an index
/// past the old list: 0 (Auto).
pub fn old_neural_index(i: u32) -> u32 {
    let Some(label) = usize::try_from(i).ok().and_then(|i| OLD_NEURAL_OPTIONS.get(i)) else { return 0 };
    NEURAL_MODELS.iter().position(|m| m.1 == *label).and_then(|k| u32::try_from(k + 1).ok()).unwrap_or(0)
}

/// The Hold at Cuts popup (Auto = the AI Engine's scene-cut guard).
pub const HOLD_AT_CUTS: &[&str] = &["Auto", "On", "Off"];

/// The Drawings popup (append only; Per region appended).
pub const DRAWINGS: &[&str] = &["Every frame", "Auto", "On 2's", "On 3's", "On 4's", "Per region"];

/// Drawings ▸ Per region's index.
pub const DRAWINGS_PER_REGION: u32 = 5;

/// The Timing popup (append only).
pub const TIMINGS: &[&str] = &["Smooth", "Keep drawn feel"];

/// Timing ▸ Keep drawn feel's index.
pub const TIMING_KEEP: u32 = 1;

/// The Follow popup (Matte layer appended).
pub const FOLLOW: &[&str] = &["Whole frame", "Box", "Matte layer"];

/// The Show popup (append only; later views: Flow, Confidence, Warp).
pub const SHOW: &[&str] = &["Result", "Drawings Only", "Lines", "Segments", "Warp", "Confidence", "Flow"]; // Lines, Segments; Warp; Confidence; Flow

/// Show's Drawings Only index.
pub const SHOW_DRAWINGS_ONLY: u32 = 1;

/// Show's Lines and Segments indices (appended to [`SHOW`]).
pub const SHOW_LINES: u32 = 2;
pub const SHOW_SEGMENTS: u32 = 3;

/// Show's Warp index (appended to [`SHOW`]).
pub const SHOW_WARP: u32 = 4;
/// Show ▸ Confidence's index.
pub const SHOW_CONFIDENCE: u32 = 5;
/// Show ▸ Flow's index (the output frame's motion as an image, [`motion`]).
pub const SHOW_FLOW: u32 = 6;

/// The Smears popup (append only): what a drawing pair the analysis found smeared
/// shows between its drawings.
pub const SMEARS: &[&str] = &["Hold", "Blend"];

/// The Override popup (hold-keyed: an animated popup switches at its keys): Auto is
/// the effect's Interp and events; the others make every output frame that way, before anything
/// else (the shot events and the marker events don't apply).
pub const OVERRIDES: &[&str] = &["Auto", "Hold", "Blend", "Motion Weighted", "Cel Synth", "Neural"];

/// What a layer marker's comment asks Flow Retime for (`cut` or `hold`,
/// case-insensitive, trimmed).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MarkerEvent {
    Cut,
    Hold,
}

/// The event a layer marker with `comment` forces, if any.
pub fn marker_event(comment: &str) -> Option<MarkerEvent> {
    let c = comment.trim();
    if c.eq_ignore_ascii_case("cut") {
        Some(MarkerEvent::Cut)
    } else if c.eq_ignore_ascii_case("hold") {
        Some(MarkerEvent::Hold)
    } else {
        None
    }
}

/// Auto Rigidity's default (0-100; 0: off).
pub const AUTO_RIGIDITY: f64 = 50.0;

/// The Tracking Prep popup (append only; `effectcraft_flow::Prep` in this order).
/// Contrast appended (live action: the luma's local contrast normalised).
pub const TRACKING_PREPS: &[&str] = &["None", "Edge", "Lines", "Contrast"];

/// Tracking Prep ▸ Contrast's index.
pub const TRACKING_PREP_CONTRAST: u32 = 3;

/// The Motion Sensitivity parameter's id, its default (the flow in earlier versions) and
/// range (0-100: `effectcraft_flow::FlowOpts::sensitive` of `value − 50`).
pub const MOTION_SENSITIVITY: &str = "motionSensitivity";
pub const MOTION_SENSITIVITY_DEFAULT: f64 = 50.0;

/// Effects Effects & Presets also lists under another category (effect id,
/// category): Flow Retime is a Time effect, and an AI one too (decision AE1). The Effect menu and
/// the registry keep the effect's own category.
pub const ALSO_LISTED: &[(&str, &str)] = &[(ID, "AI")];

/// The effects [`ALSO_LISTED`] under `category`.
pub fn also_listed(category: &str) -> impl Iterator<Item = &'static str> + '_ {
    ALSO_LISTED.iter().filter(move |(_, c)| *c == category).map(|(id, _)| *id)
}

/// A warning or note under Flow Retime's header readout: a stable id (the header translates by it) and its English
/// text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Note {
    pub id: &'static str,
    pub text: &'static str,
}

/// Every note, in the order the header lists them (the engine decides which apply,
/// `layer.flowRetimeInfo`; the header translates by id).
pub const NOTES: &[Note] = &[
    Note { id: "verySlow", text: "Very slow: over 25 frames per drawing; in-betweens may smear (GMFSS Fortuna (animation) copes better)" },
    Note { id: "pastEnd", text: "Past the end of the source: the last frame holds" },
    Note { id: "beforeStart", text: "Before the start of the source: the first frame holds" },
    Note { id: "audio", text: "Sound isn't retimed by Speed / Source Frame; use Layer timing" },
    Note { id: "needsSource", text: "Flow Retime needs a footage or precomp layer" },
    Note { id: "frameBlending", text: "The layer's Frame Blending switch is skipped (Flow Retime makes its own frames)" },
    Note { id: "effectsAbove", text: "Effects above Flow Retime aren't seen (it reads the source): move them below" },
    Note { id: "otherModel", text: "Another model is loaded for this layer; switching models costs a reload" },
    Note { id: "precompDrawings", text: "Precomps play every frame (no drawings analysis)" },
    Note { id: "bestNeedsModel", text: "Best needs the GMFSS union model; showing Good" },
    Note { id: "fusedOwnFlow", text: "Neural Flow ▸ Fused needs GMFSS Fortuna; this model uses its own flow" },
    Note { id: "perRegionFollow", text: "Per region uses Follow's area as the subject" },
    Note { id: "fixesOtherSource", text: "Warp fixes were made for another source" },
    Note { id: "fixesUnreadable", text: "Warp fixes saved by a newer version are ignored" },
    Note { id: "fixesNeedModel", text: "Warp fixes need Cel Synth, Motion Weighted or a GMFSS model" },
    Note { id: "guidePathResampled", text: "A guide path has different vertex counts on its keys: its points are matched by length" },
    Note { id: "fgMattePending", text: "Auto FG's matte is pending: showing the unseparated in-between" },
    Note { id: motion::NEEDS_FLOW_NOTE, text: "Motion Blur needs Motion Weighted or Cel Synth" },
];

/// Hollistic: Flow Retime isn't in the registry any more (no menu row, no Effects & Presets
/// entry, `effect.apply` refuses it); `crate::find` still answers its id through this spec, so
/// an old project's instance and Fill frames' implicit one render as before.
pub fn spec() -> Option<&'static EffectSpec> {
    static SPEC: std::sync::OnceLock<Vec<EffectSpec>> = std::sync::OnceLock::new();
    SPEC.get_or_init(|| {
        let mut v = specs();
        for s in v.iter_mut() {
            s.gpu = crate::GPU_EFFECTS.contains(&s.id); // as `crate::registry` marks its effects
        }
        v
    })
    .first()
}

pub fn specs() -> Vec<EffectSpec> {
    let mut models = vec!["Auto"];
    models.extend(NEURAL_MODELS.iter().map(|(_, l)| *l));
    vec![EffectSpec {
        id: ID,
        name: "Flow Retime",
        category: "Time",
        // The guides group follows the rest.
        params: [
            vec![
                p("time", "Time", Value::Enum(0), popup(TIME_MODES)),
                p("speed", "Speed", Value::Scalar(100.0), slider(-10000.0, 10000.0, 0.0, 200.0, 1)),
                p("sourceFrame", "Source Frame", Value::Scalar(0.0), slider(-100000.0, 100000.0, 0.0, 300.0, 1)),
                p("interp", "Interp", Value::Enum(NEURAL), popup(INTERPS)),
                p("neuralModel", "Neural Model", Value::Enum(0), popup(&models)),
                // GMFSS synthesis on Quality ▸ Best's fused flow.
                p("neuralFlow", "Neural Flow", Value::Enum(0), popup(NEURAL_FLOWS)),
                p("holdAtCuts", "Hold at Cuts", Value::Enum(0), popup(HOLD_AT_CUTS)),
                // Motion Weighted / Cel Synth's flow quality and fail-safe.
                p("quality", "Quality", Value::Enum(1), popup(QUALITIES)),
                p("holdBelow", "Hold Below Confidence", Value::Scalar(HOLD_BELOW), slider(0.0, 1.0, 0.0, 1.0, 2)),
                // The flow's structure image. Lines for new
                // instances (the retime bench's sweeps, docs/retime-bench.md).
                p("trackingPrep", "Tracking Prep", Value::Enum(TRACKING_PREP), popup(TRACKING_PREPS)),
                // Good / Best's segment anchors (on for new instances; instances
                // saved before it read off: `migrate::legacy_default`, so their renders don't move).
                p(SEGMENT_ANCHORS, "Segment Anchors", Value::Bool(true), ParamUi::Checkbox),
                // How readily the flow follows motion of its own (50: the flow
                // in earlier versions; instances saved before it read 50).
                p(MOTION_SENSITIVITY, "Motion Sensitivity", Value::Scalar(MOTION_SENSITIVITY_DEFAULT), slider(0.0, 100.0, 0.0, 100.0, 0)),
                // Cel Synth's line layer and palette snap (shown for Cel Synth).
                p("lineLayer", "Line Layer", Value::Bool(true), ParamUi::Checkbox),
                p("paletteSnap", "Palette Snap", Value::Scalar(PALETTE_SNAP), slider(0.0, PALETTE_SNAP_MAX, 0.0, PALETTE_SNAP_MAX, 1)),
                // Motion Weighted / Cel Synth's Auto Rigidity (shown for both).
                p("autoRigidity", "Auto Rigidity", Value::Scalar(AUTO_RIGIDITY), slider(0.0, 100.0, 0.0, 100.0, 0)),
                // The Drawings group.
                p("drawings", "Drawings", Value::Enum(1), popup(DRAWINGS)),
                p("firstDrawing", "First Drawing", Value::Scalar(-1.0), slider(-1.0, 1_000_000.0, -1.0, 1000.0, 0)),
                p("keepExtra", "Keep Extra Drawings", Value::Bool(true), ParamUi::Checkbox),
                p("follow", "Follow", Value::Enum(0), popup(FOLLOW)),
                p("followBox/center", "Center", Value::Vec2([0.5, 0.5]), ParamUi::Point),
                p("followBox/size", "Size", Value::Vec2([0.5, 0.5]), ParamUi::Point),
                // Follow ▸ Matte layer's layer, and the Show popup.
                p("followMatte", "Follow Matte", Value::Layer(None), ParamUi::Layer),
                p("show", "Show", Value::Enum(0), popup(SHOW)),
                // Shot events: a smeared pair's handling, and static overlays kept exact.
                p("smears", "Smears", Value::Enum(0), popup(SMEARS)),
                p("protectOverlays", "Protect Overlays", Value::Bool(true), ParamUi::Checkbox),
                // Smooth / Keep drawn feel (Per region's regions, or Follow's).
                p("timing", "Timing", Value::Enum(0), popup(TIMINGS)),
                // Warp Fix: the fixes (JSON, `flowRetime.fix.*` commands) and the
                // source they were made for.
                p(crate::flow_fix::FIXES, "Warp Fixes", Value::Str(String::new()), ParamUi::Hidden),
                p(crate::flow_fix::FIXES_KEY, "Warp Fixes Key", Value::Str(String::new()), ParamUi::Hidden),
            ],
            crate::flow_guides::params(),
            crate::flow_layers::params(),
            vec![p("override", "Override", Value::Enum(0), popup(OVERRIDES))],
            motion::params(),
        ]
        .into_iter()
        .flatten()
        .collect(),
        render,
        gpu: false,
        float: true,
    }]
}

/// Where the frames come from in time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TimeMode {
    /// The layer's own timing (Time Remap, Time Stretch).
    Layer,
    /// Timewarp's Speed (% of the layer time), effect-only.
    Speed,
    /// Timewarp's Source Frame (comp frames), effect-only.
    SourceFrame,
}

/// How a frame between two source frames is made.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Interp {
    Hold,
    Blend,
    Neural,
    /// Both drawings warped toward the in-between along the flow and blended.
    MotionWeighted,
    /// The bidirectional, occlusion-aware forward splat.
    CelSynth,
}

impl Interp {
    /// Motion Weighted and Cel Synth: Flow Retime's own synthesis on a flow.
    pub fn classic(self) -> bool {
        matches!(self, Interp::MotionWeighted | Interp::CelSynth)
    }
}

/// The flow Motion Weighted / Cel Synth run on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Quality {
    /// Block matching (Pixel Motion's), densified at the working size.
    Draft,
    /// The refined dense flow (`effectcraft_flow::estimate`, `FlowOpts::good`).
    Good,
    /// Good, the ML worker's neural flow and the camera's homography fused per
    /// pixel (`effectcraft_flow::fuse`, `FuseOpts::best`; [`classic::best_flow`]).
    Best,
}

/// Flow Retime's settings from its parameters.
#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    pub time: TimeMode,
    /// Speed in % (Speed mode).
    pub speed: f64,
    /// Source Frame in comp frames (Source Frame mode).
    pub source_frame: f64,
    pub interp: Interp,
    /// The Neural Model popup's model; `None` = Auto (the AI Engine's).
    pub model: Option<&'static str>,
    /// Hold at Cuts: `None` = Auto, else On / Off.
    pub cut_guard: Option<bool>,
    /// Show ▸ Drawings Only: the kept drawing at or before the position, whatever
    /// the Interp mode (no requests).
    pub drawings_only: bool,
    /// Motion Weighted / Cel Synth's flow.
    pub quality: Quality,
    /// Hold Below Confidence (0…1; 0: never hold).
    pub hold_below: f32,
    /// Neural Flow ▸ Fused: Interp ▸ Neural's two-graph models synthesise on the
    /// fused flow.
    pub fused_flow: bool,
    /// Tracking Prep (Motion Weighted / Cel Synth's Good and Best flows);
    /// with Segment Anchors folded in (`Prep::anchored`).
    pub prep: effectcraft_flow::Prep,
    /// Show ▸ Lines / Segments.
    pub cel_view: Option<CelView>,
    /// Cel Synth's Line Layer (missing in older instances: on).
    pub line_layer: bool,
    /// Cel Synth's Palette Snap, ΔE76 0…20 (missing: 6; 0: off).
    pub palette_snap: f32,
    /// Auto Rigidity, 0…100 (missing: 50; 0: off).
    pub auto_rigidity: f32,
    /// Show ▸ Warp.
    pub show_warp: bool,
    /// Smears ▸ Blend (missing: Hold): a smeared drawing pair cross-fades.
    pub smear_blend: bool,
    /// Protect Overlays (missing: on): static overlays the analysis found show the
    /// nearer drawing's pixels in every in-between.
    pub protect_overlays: bool,
    /// Timing ▸ Keep drawn feel where it applies ([`timing_enabled`]; missing:
    /// Smooth): drawn regions hold their drawings, moved by the camera.
    pub keep_drawn: bool,
    /// The Warp Fix fixes (`None`: none, or unreadable).
    pub fixes: Option<Arc<crate::flow_fix::Set>>,
    /// The guides on (`None`: none; the unguided flow).
    pub guides: Option<crate::flow_guides::Spec>,
    /// FG mattes, Auto FG, Track Layer, Vectors In (missing: none).
    pub layers: crate::flow_layers::LayerSettings,
    /// Show ▸ Confidence.
    pub show_confidence: bool,
    /// Override is not Auto here: `interp` is its mode and the events don't apply.
    pub overridden: bool,
    /// Motion Blur's shutter (`None`: off; applies to Motion Weighted / Cel Synth).
    pub motion_blur: Option<effectcraft_flow::VblurOpts>,
    /// Show ▸ Flow.
    pub show_flow: bool,
}

/// Show's views of what the flow engine sees in a drawing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CelView {
    /// The binary line map in red over the drawing.
    Lines,
    /// Each segment in a stable pseudo-colour by id, the lines black.
    Segments,
}

impl Settings {
    /// What Neural asks the host with (`near`: the cut guard's neighbours, `a − 1` / `b + 1`).
    pub fn inbetween_opts(&self) -> InbetweenOpts {
        InbetweenOpts { model: self.model.map(str::to_string), cut_guard: self.cut_guard, near: [None, None], fused: self.fused_flow, guides: None }
    }
}

/// Whether Effect Controls shows parameter (or group) `param` of a Flow Retime
/// instance whose Follow popup is `e("follow")`: the Follow Box rows only with Follow ▸ Box, the
/// matte layer only with Follow ▸ Matte layer. Every parameter stays animatable and addressable.
pub fn shown(param: &str, e: &dyn Fn(&str) -> u32) -> bool {
    match param {
        "followMatte" => e("follow") == FOLLOW_MATTE,
        // Cel Synth's own controls.
        "lineLayer" | "paletteSnap" => e("interp") == CEL_SYNTH,
        // Motion Weighted's and Cel Synth's; and their Segment Anchors.
        // And Motion Sensitivity.
        "autoRigidity" | SEGMENT_ANCHORS | MOTION_SENSITIVITY => e("interp") == MOTION_WEIGHTED || e("interp") == CEL_SYNTH,
        "followBox" => e("follow") == FOLLOW_BOX,
        // The layers group: Motion Weighted's and Cel Synth's.
        "fgMatte1" | "fgMatte2" | "autoFg" | "trackLayer" | "vectorsIn" | "vectorsScale" | "vectorsEncoding" => {
            e("interp") == MOTION_WEIGHTED || e("interp") == CEL_SYNTH
        }
        p if p.starts_with("followBox/") => e("follow") == FOLLOW_BOX,
        // Timing, where there are regions to time.
        "timing" => timing_enabled(e("drawings"), e("follow")),
        _ => true,
    }
}

/// Whether Timing applies to an instance whose Drawings popup is `drawings` and
/// Follow popup `follow`: with Drawings ▸ Per region, or Follow ▸ Box / Matte layer (Follow's area
/// and the rest are the regions) unless Drawings is Every frame (no analysis).
pub fn timing_enabled(drawings: u32, follow: u32) -> bool {
    drawings == DRAWINGS_PER_REGION || (follow != 0 && drawings != 0)
}

/// The Follow popup's indices ([`FOLLOW`]).
const FOLLOW_BOX: u32 = 1;
const FOLLOW_MATTE: u32 = 2;

/// [`Settings`] from an instance's parameters (an index past a list, from a later
/// version, takes the parameter's default).
pub fn settings(pr: &Params) -> Settings {
    let time = match pr.e("time") {
        1 => TimeMode::Speed,
        2 => TimeMode::SourceFrame,
        _ => TimeMode::Layer,
    };
    let interp = match pr.e("interp") {
        0 => Interp::Hold,
        1 => Interp::Blend,
        3 => Interp::MotionWeighted,
        4 => Interp::CelSynth,
        _ => Interp::Neural,
    };
    // Override (missing, Auto or an unknown index: the Interp popup).
    let forced = match pr.get("override").map(Value::as_enum) {
        Some(1) => Some(Interp::Hold),
        Some(2) => Some(Interp::Blend),
        Some(3) => Some(Interp::MotionWeighted),
        Some(4) => Some(Interp::CelSynth),
        Some(5) => Some(Interp::Neural),
        _ => None,
    };
    let interp = forced.unwrap_or(interp);
    // Missing in instances saved before it: the defaults.
    let quality = match pr.get("quality").map(Value::as_enum) {
        Some(0) => Quality::Draft,
        Some(2) => Quality::Best,
        _ => Quality::Good,
    };
    // Missing before it: Model's own.
    let fused_flow = pr.get("neuralFlow").is_some_and(|v| v.as_enum() == 1);
    let hold_below = pr.get("holdBelow").map_or(HOLD_BELOW, Value::as_f64);
    let hold_below = if hold_below.is_finite() { hold_below.clamp(0.0, 1.0) as f32 } else { HOLD_BELOW as f32 };
    let model = match pr.e("neuralModel") as usize {
        0 => None,
        i => NEURAL_MODELS.get(i - 1).map(|m| m.0),
    };
    let cut_guard = match pr.e("holdAtCuts") {
        1 => Some(true),
        2 => Some(false),
        _ => None,
    };
    let speed = pr.get("speed").map_or(100.0, Value::as_f64);
    let drawings_only = pr.get("show").is_some_and(|v| v.as_enum() == SHOW_DRAWINGS_ONLY);
    // Missing before it: None / no view.
    let prep = match pr.get("trackingPrep").map(Value::as_enum) {
        Some(1) => effectcraft_flow::Prep::Edge,
        Some(2) => effectcraft_flow::Prep::Lines,
        Some(TRACKING_PREP_CONTRAST) => effectcraft_flow::Prep::Contrast,
        _ => effectcraft_flow::Prep::None,
    };
    // Motion Sensitivity (missing before it: 50, the flow as it was).
    let prep = prep.with_sensitivity(motion_sensitivity(pr));
    // Segment Anchors (missing: off, the flow in earlier versions) for Good / Best: the
    // segment anchors seed the flow (`Prep::with_anchors`; Draft's block matching has none).
    let prep = prep.with_anchors(quality != Quality::Draft && pr.get(SEGMENT_ANCHORS).is_some_and(Value::as_bool));
    let cel_view = match pr.get("show").map(Value::as_enum) {
        Some(SHOW_LINES) => Some(CelView::Lines),
        Some(SHOW_SEGMENTS) => Some(CelView::Segments),
        _ => None,
    };
    // Missing before it: the defaults (on, 6).
    let line_layer = pr.get("lineLayer").is_none_or(Value::as_bool);
    let palette_snap = pr.get("paletteSnap").map_or(PALETTE_SNAP, Value::as_f64);
    let palette_snap = if palette_snap.is_finite() { palette_snap.clamp(0.0, PALETTE_SNAP_MAX) as f32 } else { PALETTE_SNAP as f32 };
    // Missing before it: the default (on).
    let auto_rigidity = pr.get("autoRigidity").map_or(AUTO_RIGIDITY, Value::as_f64);
    let auto_rigidity = if auto_rigidity.is_finite() { auto_rigidity.clamp(0.0, 100.0) as f32 } else { AUTO_RIGIDITY as f32 };
    let show_warp = pr.get("show").is_some_and(|v| v.as_enum() == SHOW_WARP);
    // Missing before it: Hold, on.
    let smear_blend = pr.get("smears").is_some_and(|v| v.as_enum() == 1);
    let protect_overlays = pr.get("protectOverlays").is_none_or(Value::as_bool);
    // Missing before it: Smooth.
    let keep_drawn = keep_timing(pr);
    Settings {
        time,
        speed,
        source_frame: pr.f("sourceFrame"),
        interp,
        model,
        cut_guard,
        drawings_only,
        quality,
        hold_below,
        fused_flow,
        prep,
        cel_view,
        line_layer,
        palette_snap,
        auto_rigidity,
        show_warp,
        smear_blend,
        protect_overlays,
        keep_drawn,
        fixes: crate::flow_fix::from_params(pr),
        guides: crate::flow_guides::spec(pr),
        layers: crate::flow_layers::settings(pr),
        show_confidence: pr.get("show").is_some_and(|v| v.as_enum() == SHOW_CONFIDENCE),
        overridden: forced.is_some(),
        motion_blur: motion::opts(pr),
        show_flow: pr.get("show").is_some_and(|v| v.as_enum() == SHOW_FLOW),
    }
}

/// Motion Sensitivity as `Prep`'s offset: the parameter (0-100, rounded; missing
/// or not a number: 50) − 50.
pub fn motion_sensitivity(pr: &Params) -> i8 {
    let v = pr.get(MOTION_SENSITIVITY).map_or(MOTION_SENSITIVITY_DEFAULT, Value::as_f64);
    let v = if v.is_finite() { v.clamp(0.0, 100.0) } else { MOTION_SENSITIVITY_DEFAULT };
    (v.round() - MOTION_SENSITIVITY_DEFAULT) as i8
}

/// Timing ▸ Keep drawn feel, where it applies ([`timing_enabled`]).
fn keep_timing(pr: &Params) -> bool {
    let e = |k: &str| pr.get(k).map_or(0, Value::as_enum);
    pr.get("timing").is_some_and(|v| v.as_enum() == TIMING_KEEP) && timing_enabled(pr.get("drawings").map_or(1, Value::as_enum), e("follow"))
}

/// A position this close to a whole frame is that frame (as `ai_weight` treats a
/// weight within it as 0 or 1): float noise in a speed or a remap never holds the frame before.
const SNAP: f64 = 1e-6;

/// The source seconds Speed / Source Frame show at layer time `t` (`fps`: the
/// comp's rate); `None` for Layer timing, which the layer's own timing decides.
pub fn effect_seconds(t: f64, s: &Settings, fps: f64) -> Option<f64> {
    match s.time {
        TimeMode::Layer => None,
        TimeMode::Speed | TimeMode::SourceFrame => Some(crate::time_fx::timewarp_source_time(t, s.time == TimeMode::SourceFrame, s.speed, s.source_frame, fps)),
    }
}

/// The source frame `i` and the fraction `w` (0 ≤ w < 1) towards `i + 1` the
/// effect shows at layer time `t` (`fps`: the comp's rate, for Source Frame), clamped to the
/// layer's frames `0..sp.frames` (`w` is 0 at the last frame). `None`: no frames, or a position
/// that isn't a number.
pub fn position(t: f64, s: &Settings, sp: &SourcePos, fps: f64) -> Option<(i64, f64)> {
    position_at(t, s, sp, fps, |_| None)
}

/// [`position`] with `at_seconds`, the (virtual) frame position the source shows
/// at a number of its own seconds (`None`: seconds × [`SourcePos::rate`]; the host's
/// [`crate::EffectHost::source_frame_at_seconds`]): Speed / Source Frame count in the frames
/// Layer timing does, a timed duplicate-frame map's kept drawings included.
pub fn position_at(t: f64, s: &Settings, sp: &SourcePos, fps: f64, at_seconds: impl Fn(f64) -> Option<f64>) -> Option<(i64, f64)> {
    let p = match s.time {
        TimeMode::Layer => sp.frame,
        TimeMode::Speed | TimeMode::SourceFrame => {
            let secs = crate::time_fx::timewarp_source_time(t, s.time == TimeMode::SourceFrame, s.speed, s.source_frame, fps);
            at_seconds(secs).unwrap_or(secs * sp.rate)
        }
    };
    if !p.is_finite() || sp.frames <= 0 {
        return None;
    }
    let p = p.clamp(0.0, (sp.frames - 1) as f64);
    let p = if (p - p.round()).abs() < SNAP { p.round() } else { p };
    let i = p.floor();
    Some((i as i64, p - i))
}

/// The cross-fade `w` of the way from `a` to `b` (`raster::flow::mix`); buffers
/// placed differently can't be mixed: the nearer one.
pub fn blend(a: Buf, b: Buf, w: f64) -> Buf {
    if a.offset != b.offset || a.scale != b.scale || a.img.width != b.img.width || a.img.height != b.img.height {
        return if w < 0.5 { a } else { b };
    }
    Buf { img: effectcraft_raster::flow::mix(&a.img, &b.img, w as f32), offset: a.offset, scale: a.scale, draw_scale: a.draw_scale }
}

/// The frame Flow Retime shows with host `h` at layer time `t`; `None`: the input
/// passes through (no source frames).
pub fn retimed(h: &dyn EffectHost, s: &Settings, t: f64, fps: f64) -> Option<Buf> {
    retimed_with(h, s, &DrawingsState::EveryFrame, t, fps)
}

/// What Flow Retime shows at a layer time: a (virtual) source frame held, or the
/// in-between `w` (0 < w < 1) of the way from frame `a` to `b` (`near`: the frames before `a` and
/// after `b`, the cut guard's neighbours). The position math of [`retimed_with`], shared with the
/// GPU compositor's Motion Weighted / Cel Synth and the depth effects after it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Plan {
    Frame(i64),
    Pair {
        a: i64,
        b: i64,
        w: f64,
        near: [Option<i64>; 2],
    },
    /// The cross-fade `w` of the way from drawing `a` to `b`, never a flow or a
    /// model (a dissolve, a smear with Smears ▸ Blend: [`event_plan`]).
    Blend {
        a: i64,
        b: i64,
        w: f64,
    },
}

/// What the shot events `events` (the analysis', [`Drawings::events`]) make of the
/// in-between `w` of the way from drawing `a` to `b` (`None`: no event there, or Interp ▸ Hold /
/// Blend, which never morph; Interp makes it). For Neural, Motion Weighted and Cel Synth:
///
/// - a **Cut** (`a < cut ≤ b`; not with Hold at Cuts ▸ Off) or a **Flash** touching `a..=b`:
///   held — `a` before the event, the event's frames as drawn, `b` after it;
/// - inside a **Dissolve** (the pair overlaps its frames): [`Plan::Blend`], never a flow;
/// - a **Smear** pair: the nearer drawing (Smears ▸ Hold) or [`Plan::Blend`] (▸ Blend).
pub fn event_plan(events: &[effectcraft_flow::Event], s: &Settings, a: i64, b: i64, w: f64) -> Option<Plan> {
    use effectcraft_flow::EventKind as K;
    // Hold and Blend never morph: they show what they always did.
    // An Override ignores the events on every path (Per region's, Keep's
    // and the Neural prefetch's too, not only `plan_at`'s).
    if s.overridden || events.is_empty() || b <= a || !w.is_finite() || !(s.interp == Interp::Neural || s.interp.classic()) {
        return None;
    }
    let span = |e: &effectcraft_flow::Event| (i64::from(e.from), i64::from(e.to));
    let holds: Vec<(i64, i64)> = events
        .iter()
        .filter(|e| match e.kind {
            K::Cut => s.cut_guard != Some(false) && a < i64::from(e.from) && i64::from(e.from) <= b,
            K::Flash => a <= i64::from(e.to) && b >= i64::from(e.from),
            _ => false,
        })
        .map(span)
        .collect();
    if let (Some(lo), Some(hi)) = (holds.iter().map(|h| h.0).min(), holds.iter().map(|h| h.1).max()) {
        let k = (a as f64 + w * (b - a) as f64 + SNAP).floor() as i64;
        return Some(Plan::Frame(if k < lo {
            a
        } else if k > hi {
            b
        } else {
            k.clamp(a, b)
        }));
    }
    // A `hold` marker's span: its in-betweens show the drawing before them.
    let at = a as f64 + w * (b - a) as f64;
    if events.iter().any(|e| e.kind == K::Hold && f64::from(e.from) <= at + SNAP && at < f64::from(e.to) + 1.0 - SNAP) {
        return Some(Plan::Frame(a));
    }
    if events.iter().any(|e| matches!(e.kind, K::Dissolve { .. }) && a < i64::from(e.to) && b > i64::from(e.from)) {
        return Some(Plan::Blend { a, b, w });
    }
    if events.iter().any(|e| e.kind == K::Smear && span(e) == (a, b)) {
        return Some(if s.smear_blend { Plan::Blend { a, b, w } } else { Plan::Frame(if w < 0.5 { a } else { b }) });
    }
    None
}

/// [`retimed_with`]'s plan with host `h` at layer time `t`: the layer's source
/// position and what it shows there (Show ▸ Drawings Only: always a frame). `None`: no source
/// frames.
pub fn plan_at(h: &dyn EffectHost, s: &Settings, d: &DrawingsState, t: f64, fps: f64) -> Option<(SourcePos, Plan)> {
    let sp = h.source_position(t)?;
    let (i, w) = position_at(t, s, &sp, fps, |secs| h.source_frame_at_seconds(secs))?;
    let shown = match d {
        DrawingsState::Ready(dr) => drawing_pair(&dr.kept, i as f64 + w),
        _ => None,
    };
    // Show ▸ Drawings Only: the drawing at or before the position (the first one
    // before it; the frame itself while the drawings aren't known), whatever Interp says.
    if s.drawings_only {
        let k = match (shown, d) {
            (Some(Shown::Frame(k)), _) | (Some(Shown::Pair { a: k, .. }), _) => k,
            (None, DrawingsState::Ready(dr)) => dr.kept.first().map_or(i, |f| i64::from(*f)),
            _ => i,
        };
        return Some((sp, Plan::Frame(k)));
    }
    let plan = match shown {
        Some(Shown::Frame(k)) => Plan::Frame(k),
        Some(Shown::Pair { a, b, w, near }) => Plan::Pair { a, b, w, near },
        None if w <= 0.0 => Plan::Frame(i),
        None => Plan::Pair { a: i, b: i.saturating_add(1), w, near: [None, None] },
    };
    // The shot events found with the drawings hold or cross-fade the pair.
    // Not under an Override.
    let plan = match (plan, d) {
        (Plan::Pair { a, b, w, .. }, DrawingsState::Ready(dr)) if !s.overridden => event_plan(&dr.events, s, a, b, w).unwrap_or(plan),
        _ => plan,
    };
    Some((sp, plan))
}

/// [`retimed`] between the kept drawings of `d` (`Ready`; anything else: between
/// consecutive frames, as Every frame).
pub fn retimed_with(h: &dyn EffectHost, s: &Settings, d: &DrawingsState, t: f64, fps: f64) -> Option<Buf> {
    retimed_blurred(h, s, d, t, fps, false)
}

/// [`retimed_with`], with Motion Blur (`blur`: [`motion::blurs`]) on the frame
/// shown: Per region's and Keep drawn feel's parts each blurred by their own regions' motion
/// before the composite ([`motion::blurred_parts`]), any other frame by the whole frame's.
fn retimed_blurred(h: &dyn EffectHost, s: &Settings, d: &DrawingsState, t: f64, fps: f64, blur: bool) -> Option<Buf> {
    let (sp, plan) = plan_at(h, s, d, t, fps)?;
    // Show ▸ Warp: the pair's warp evidence over the in-between.
    if s.show_warp {
        return warp_view(h, s, &sp, plan);
    }
    // Show ▸ Confidence: the pair's confidence and occlusion over the in-between.
    if s.show_confidence {
        return crate::flow_layers::confidence_view(h, s, &sp, plan);
    }
    // Show ▸ Lines / Segments: the nearer drawing as the flow engine sees it.
    if let Some(view) = s.cel_view {
        let k = match plan {
            Plan::Frame(k) => k,
            Plan::Pair { a, b, w, .. } | Plan::Blend { a, b, w } => {
                if w < 0.5 {
                    a
                } else {
                    b
                }
            }
        };
        let frame = h.self_frame(k, 0)?;
        let cel = crate::flow_cels::cel(&classic::HostFrames { h, source: sp.id }, k, &effectcraft_flow::CelOpts::default());
        return Some(match cel {
            Some(c) => cel_view(frame, &c, view),
            None => frame,
        });
    }
    // Timing ▸ Keep drawn feel: the camera regions as below, the drawn ones held
    // and moved by the camera over them.
    if s.keep_drawn
        && let Some(out) = keep_at(h, s, d, &sp, t, fps, blur)
    {
        return Some(out);
    }
    // Drawings ▸ Per region: each region between its own drawings, composited by
    // the regions' masks (regions on the same pair share one in-between).
    if let Some(parts) = region_plans_at(h, s, d, t, fps) {
        if let [(only, _)] = parts.as_slice()
            && !blur
        {
            return shown_plan(h, s, d, &sp, *only);
        }
        let made: Option<Vec<(Buf, Vec<&effectcraft_flow::RegionMask>)>> =
            parts.into_iter().map(|(p, m)| shown_plan(h, s, d, &sp, p).map(|b| (b, m))).collect();
        // Each region blurred along its own pairs.
        let made = made.map(|m| if blur { motion::blurred_parts(h, s, d, t, fps, m) } else { m });
        if let Some(out) = made.and_then(composite_regions) {
            return Some(out);
        }
    }
    let out = shown_plan(h, s, d, &sp, plan);
    if blur { out.map(|out| motion::blurred(h, s, d, t, fps, out)) } else { out }
}

/// [`retimed_with`]'s frame for `plan` (a drawing, a cross-fade or an in-between
/// made by Interp), with Protect Overlays over a pair.
fn shown_plan(h: &dyn EffectHost, s: &Settings, d: &DrawingsState, sp: &SourcePos, plan: Plan) -> Option<Buf> {
    let (a, b, w, near) = match plan {
        Plan::Frame(k) => return h.self_frame(k, 0),
        Plan::Blend { a, b, w } => return blend_pair(h, a, b, w),
        Plan::Pair { a, b, w, near } => (a, b, w, near),
    };
    let hold = || h.self_frame(a, 0);
    let out = match s.interp {
        Interp::Hold => hold(),
        Interp::Blend => blend_pair(h, a, b, w),
        // A failed model call already comes back as the nearer frame (uncached); no answer at
        // all (no host access) holds. Between drawings the scene-cut guard compares the pair with
        // the drawings on each side (`near`).
        // Fused: on the pair's guided fused flow.
        Interp::Neural => h.ai_inbetween(a, b, w as f32, &InbetweenOpts { near, guides: neural_guides(h, s, a, b), ..s.inbetween_opts() }).or_else(hold),
        // Flow Retime's own synthesis (no flow, no answer: the drawing holds).
        Interp::MotionWeighted | Interp::CelSynth => classic::inbetween(h, s, sp, a, b, w).or_else(hold),
    };
    // Warp Fix's Hold / Cross-fade masks over the pair (Motion Weighted, Cel Synth;
    // And Neural, after the model's in-between).
    let out = match (out, (s.interp.classic() || s.interp == Interp::Neural).then(|| crate::flow_fix::active(s, h)).flatten()) {
        (Some(out), Some(set)) => Some(fix_masks(h, d, sp, set, out, a, b, w)),
        (out, _) => out,
    };
    // Protect Overlays: the static overlays over the pair show the nearer drawing.
    match (out, d) {
        (Some(out), DrawingsState::Ready(dr)) if s.protect_overlays && s.interp != Interp::Hold && overlays_over(&dr.events, a, b).next().is_some() => {
            let near = h.self_frame(if w < 0.5 { a } else { b }, 0);
            let other = h.self_frame(if w < 0.5 { b } else { a }, 0);
            Some(match (near, other) {
                (Some(n), Some(o)) => protect_overlays(out, &n, &o, overlays_over(&dr.events, a, b)),
                _ => out,
            })
        }
        (out, _) => out,
    }
}

/// Drawings ▸ Per region at layer time `t`: [`region_plans`] at the layer's source
/// position. `None` without regions there, and for the Show views (they show the whole frame's
/// drawings).
pub fn region_plans_at<'d>(
    h: &dyn EffectHost,
    s: &Settings,
    d: &'d DrawingsState,
    t: f64,
    fps: f64,
) -> Option<Vec<(Plan, Vec<&'d effectcraft_flow::RegionMask>)>> {
    let (dr, p) = region_position(h, s, d, t, fps)?;
    region_plans(dr, s, p)
}

/// The drawings with regions and the source position at layer time `t`
/// ([`region_plans_at`]'s conditions).
fn region_position<'d>(h: &dyn EffectHost, s: &Settings, d: &'d DrawingsState, t: f64, fps: f64) -> Option<(&'d Drawings, f64)> {
    let DrawingsState::Ready(dr) = d else { return None };
    if dr.regions.is_empty() || s.drawings_only || s.cel_view.is_some() || s.show_warp || s.show_flow {
        return None;
    }
    let sp = h.source_position(t)?;
    let (i, w) = position_at(t, s, &sp, fps, |secs| h.source_frame_at_seconds(secs))?;
    Some((dr, i as f64 + w))
}

/// A drawn region under Timing ▸ Keep drawn feel at a source position: the
/// drawing it holds, where each pixel of the output was in that drawing (normalised coordinates,
/// `Region::held_map`), and its mask.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Held<'d> {
    pub frame: i64,
    pub back: effectcraft_track::solve::Homography,
    pub mask: &'d effectcraft_flow::RegionMask,
}

/// What the regions of the shot at source position `p` show with Timing ▸ Keep
/// drawn feel: the Camera regions' plans as [`region_plans`] makes them (the drawn ones left out)
/// and each Drawn region held at its drawing at or before `p`, moved by the camera to the time
/// the camera regions show (`p`; Interp ▸ Hold, or a shot event holding them: the frame they hold;
/// or not at all). `None` without Keep, or where no drawn region (with a camera) covers `p`:
/// there Keep is Smooth.
pub fn keep_plans<'d>(dr: &'d Drawings, s: &Settings, p: f64) -> Option<KeepPlans<'d>> {
    if !s.keep_drawn || !p.is_finite() {
        return None;
    }
    let f = (p + SNAP).floor();
    // (index, region, its drawing, the camera to `p`)
    let drawn: Vec<(usize, &effectcraft_flow::Region, i64, effectcraft_track::solve::Homography)> = dr
        .regions
        .iter()
        .enumerate()
        .filter(|(_, r)| r.role == effectcraft_flow::Role::Drawn && f >= f64::from(r.from) && f <= f64::from(r.to))
        .filter_map(|(i, r)| {
            let k = match drawing_pair(&r.kept, p) {
                Some(Shown::Frame(k) | Shown::Pair { a: k, .. }) => k,
                None => f as i64,
            };
            let back = r.held_map(u32::try_from(k).ok()?, p)?;
            Some((i, r, k, back))
        })
        .collect();
    if drawn.is_empty() {
        return None;
    }
    let parts = region_parts(dr, s, p, |i| !drawn.iter().any(|(j, ..)| *j == i)).unwrap_or_default();
    // The camera where the camera regions show it.
    let camera_at = keep_camera_time(&parts, s, p, f);
    let held = drawn
        .into_iter()
        .map(|(_, r, k, back)| {
            let back = if (camera_at - p).abs() > SNAP { u32::try_from(k).ok().and_then(|k| r.held_map(k, camera_at)).unwrap_or(back) } else { back };
            Held { frame: k, back, mask: &r.mask }
        })
        .collect();
    Some((parts, held))
}

/// The source time the camera regions' `parts` show at position `p` (`f` its
/// frame): a held frame's (an event's, or Interp ▸ Hold's drawing), else `p` (an in-between or a
/// cross-fade; parts showing different times: `p`).
fn keep_camera_time(parts: &[(Plan, Vec<&effectcraft_flow::RegionMask>)], s: &Settings, p: f64, f: f64) -> f64 {
    let shown = |plan: &Plan| match *plan {
        Plan::Frame(k) => k as f64,
        Plan::Pair { a, .. } if s.interp == Interp::Hold => a as f64,
        Plan::Pair { .. } | Plan::Blend { .. } => p,
    };
    let mut times = parts.iter().map(|(plan, _)| shown(plan));
    match times.next() {
        None if s.interp == Interp::Hold => f,
        None => p,
        Some(t) if times.all(|u| (u - t).abs() <= SNAP) => t,
        Some(_) => p,
    }
}

/// [`keep_plans`]' answer: the camera regions' parts and the held drawn regions.
pub type KeepPlans<'d> = (Vec<(Plan, Vec<&'d effectcraft_flow::RegionMask>)>, Vec<Held<'d>>);

/// Timing ▸ Keep drawn feel at layer time `t`: [`keep_plans`] made and composited
/// ([`composite_keep`]), with Protect Overlays over the result. `None`: no drawn region there
/// (or frames placed differently): the caller makes it as Smooth. `blur`: the
/// camera regions' parts with Motion Blur, each along its own pairs; the held drawn regions stay
/// sharp (moved by the camera only).
fn keep_at(h: &dyn EffectHost, s: &Settings, d: &DrawingsState, sp: &SourcePos, t: f64, fps: f64, blur: bool) -> Option<Buf> {
    let (dr, p) = region_position(h, s, d, t, fps)?;
    let (parts, held) = keep_plans(dr, s, p)?;
    let made: Vec<(Buf, Vec<&effectcraft_flow::RegionMask>)> =
        parts.into_iter().map(|(plan, m)| shown_plan(h, s, d, sp, plan).map(|b| (b, m))).collect::<Option<_>>()?;
    let made = if blur { motion::blurred_parts(h, s, d, t, fps, made) } else { made };
    let held: Vec<(Buf, Held)> = held.into_iter().map(|x| h.self_frame(x.frame, 0).map(|b| (b, x))).collect::<Option<_>>()?;
    let out = composite_keep(made, held)?;
    // The static overlays over the position show the nearer frame (a held drawing is moved).
    let (a, b) = ((p + SNAP).floor() as i64, (p - SNAP).ceil() as i64);
    if s.protect_overlays && s.interp != Interp::Hold && overlays_over(&dr.events, a, b).next().is_some() {
        let w = p - a as f64;
        if let (Some(n), Some(o)) = (h.self_frame(if w < 0.5 { a } else { b }, 0), h.self_frame(if w < 0.5 { b } else { a }, 0)) {
            return Some(protect_overlays(out, &n, &o, overlays_over(&dr.events, a, b)));
        }
    }
    Some(out)
}

/// The header's Timing line for the regions `regions` (the shot's at the frame
/// shown) with Timing ▸ Keep drawn feel (`keep`): "Keep drawn feel: 1 region on 2's kept, camera
/// smoothed". `None` for Smooth.
pub fn timing_text(keep: bool, regions: &[&effectcraft_flow::Region]) -> Option<String> {
    if !keep {
        return None;
    }
    let drawn: Vec<&&effectcraft_flow::Region> = regions.iter().filter(|r| r.role == effectcraft_flow::Role::Drawn).collect();
    if drawn.is_empty() {
        return Some("Keep drawn feel: no drawn region here, it plays as Smooth".to_string());
    }
    // Each region's commonest gap between its drawings (the shorter on a tie; one drawing: held).
    let gap = |kept: &[u32]| {
        let mut count: std::collections::BTreeMap<u32, usize> = std::collections::BTreeMap::new();
        for w in kept.windows(2) {
            *count.entry(w[1].saturating_sub(w[0])).or_default() += 1;
        }
        count.into_iter().max_by(|a, b| a.1.cmp(&b.1).then(b.0.cmp(&a.0))).map(|(g, _)| g)
    };
    let mut steps: Vec<u32> = drawn.iter().filter_map(|r| gap(&r.kept)).collect();
    let held = drawn.len() - steps.len();
    steps.sort_unstable();
    steps.dedup();
    let words: Vec<String> = steps.iter().map(|s| format!("{s}'s")).collect();
    let on = match words.as_slice() {
        [] => String::new(),
        [one] => one.clone(),
        [rest @ .., last] => format!("{} and {last}", rest.join(", ")),
    };
    let regions = |n: usize| if n == 1 { "1 region".to_string() } else { format!("{n} regions") };
    let mut what = vec![];
    if !on.is_empty() {
        what.push(format!("{} on {on} kept", regions(drawn.len() - held)));
    }
    if held > 0 {
        what.push(format!("{} held", regions(held)));
    }
    Some(format!("Keep drawn feel: {}, camera smoothed", what.join(", ")))
}

/// The camera regions' frames `parts` (each with its regions' masks) and the drawn
/// regions' held drawings `held`, each sampled where [`Held::back`] says its pixels were (bilinear;
/// a pixel it doesn't cover leaves it out), blended by their masks at every pixel as
/// [`composite_regions`] does: where no held mask weighs, exactly `composite_regions(parts)`.
/// `None` for nothing to blend, or frames placed differently.
pub fn composite_keep(parts: Vec<(Buf, Vec<&effectcraft_flow::RegionMask>)>, held: Vec<(Buf, Held)>) -> Option<Buf> {
    let first = parts.first().map(|p| &p.0).or_else(|| held.first().map(|h| &h.0))?;
    let (w, h, offset, scale, draw_scale) = (first.img.width, first.img.height, first.offset, first.scale, first.draw_scale);
    let same = |b: &Buf| b.offset == offset && b.scale == scale && b.img.width == w && b.img.height == h;
    if !parts.iter().all(|(b, _)| same(b)) || !held.iter().all(|(b, _)| same(b)) {
        return None;
    }
    let (wu, hu) = (w as usize, h as usize);
    let mut img = first.img.clone();
    use rayon::prelude::*;
    img.data.par_iter_mut().enumerate().for_each(|(i, px)| {
        let (u, v) = (((i % wu.max(1)) as f64 + 0.5) / wu.max(1) as f64, ((i / wu.max(1)) as f64 + 0.5) / hu.max(1) as f64);
        let mut acc = [0.0f32; 4];
        let mut total = 0.0f32;
        for (b, masks) in &parts {
            let k: f32 = masks.iter().map(|m| m.at(u, v)).sum();
            if k <= 0.0 {
                continue;
            }
            let Some(q) = b.img.data.get(i) else { continue };
            for c in 0..4 {
                acc[c] += q[c] * k;
            }
            total += k;
        }
        for (b, x) in &held {
            let k = x.mask.at(u, v);
            if k <= 0.0 {
                continue;
            }
            let s = x.back.apply([u, v]);
            let Some(q) = sample(&b.img, s[0] * wu as f64 - 0.5, s[1] * hu as f64 - 0.5) else { continue };
            for c in 0..4 {
                acc[c] += q[c] * k;
            }
            total += k;
        }
        if total > 0.0 {
            *px = [acc[0] / total, acc[1] / total, acc[2] / total, acc[3] / total];
        }
    });
    Some(Buf { img, offset, scale, draw_scale })
}

/// `img` bilinear at pixel position (`x`, `y`) (pixel centres at whole numbers),
/// clamped at the edges within half a pixel; `None` farther out.
fn sample(img: &effectcraft_raster::Image, x: f64, y: f64) -> Option<[f32; 4]> {
    let (w, h) = (f64::from(img.width), f64::from(img.height));
    if !(x >= -0.5 && y >= -0.5 && x <= w - 0.5 && y <= h - 0.5) || img.width == 0 || img.height == 0 {
        return None;
    }
    let (x, y) = (x.clamp(0.0, w - 1.0), y.clamp(0.0, h - 1.0));
    let (x0, y0) = (x.floor(), y.floor());
    let (tx, ty) = ((x - x0) as f32, (y - y0) as f32);
    let (x0, y0) = (x0 as i64, y0 as i64);
    let (x1, y1) = ((x0 + 1).min(i64::from(img.width) - 1), (y0 + 1).min(i64::from(img.height) - 1));
    let (a, b, c, d) = (img.get(x0, y0), img.get(x1, y0), img.get(x0, y1), img.get(x1, y1));
    let mut out = [0.0f32; 4];
    for i in 0..4 {
        let top = a[i] + (b[i] - a[i]) * tx;
        let bot = c[i] + (d[i] - c[i]) * tx;
        out[i] = top + (bot - top) * ty;
    }
    Some(out)
}

/// What the regions of the shot at source position `p` show: each region's plan
/// between its own drawings (the shot events applied to its pair, [`event_plan`]), one entry per
/// distinct plan with the masks of the regions that share it. `None` where no region covers `p`
/// (the shot plays by [`Drawings::kept`]).
pub fn region_plans<'d>(dr: &'d Drawings, s: &Settings, p: f64) -> Option<Vec<(Plan, Vec<&'d effectcraft_flow::RegionMask>)>> {
    region_parts(dr, s, p, |_| true)
}

/// [`region_plans`] of the regions whose index `take` accepts.
fn region_parts<'d>(dr: &'d Drawings, s: &Settings, p: f64, take: impl Fn(usize) -> bool) -> Option<Vec<(Plan, Vec<&'d effectcraft_flow::RegionMask>)>> {
    if !p.is_finite() {
        return None;
    }
    let f = (p + SNAP).floor();
    let mut out: Vec<(Plan, Vec<&effectcraft_flow::RegionMask>)> = vec![];
    for (_, r) in dr.regions.iter().enumerate().filter(|(i, r)| take(*i) && f >= f64::from(r.from) && f <= f64::from(r.to)) {
        let plan = match drawing_pair(&r.kept, p) {
            Some(Shown::Frame(k)) => Plan::Frame(k),
            Some(Shown::Pair { a, b, w, near }) => event_plan(&dr.events, s, a, b, w).unwrap_or(Plan::Pair { a, b, w, near }),
            None => Plan::Frame(f as i64),
        };
        match out.iter_mut().find(|(q, _)| *q == plan) {
            Some((_, masks)) => masks.push(&r.mask),
            None => out.push((plan, vec![&r.mask])),
        }
    }
    (!out.is_empty()).then_some(out)
}

/// The frames `parts` (each with the masks of the regions that show it) blended by
/// their masks at every pixel (normalised: the feathered masks of a shot add up to one; where
/// none weighs, the first frame). `None` for no parts; frames placed differently: the one whose
/// regions weigh most.
pub fn composite_regions(parts: Vec<(Buf, Vec<&effectcraft_flow::RegionMask>)>) -> Option<Buf> {
    let first = parts.first()?;
    let (w, h, offset, scale, draw_scale) = (first.0.img.width, first.0.img.height, first.0.offset, first.0.scale, first.0.draw_scale);
    let same = parts.iter().all(|(b, _)| b.offset == offset && b.scale == scale && b.img.width == w && b.img.height == h);
    if !same {
        let weight = |m: &[&effectcraft_flow::RegionMask]| {
            m.iter().map(|m| m.weights.iter().map(|v| u64::from(*v)).sum::<u64>() / m.weights.len().max(1) as u64).sum::<u64>()
        };
        return parts.into_iter().max_by_key(|(_, m)| weight(m)).map(|(b, _)| b);
    }
    let (wu, hu) = (w as usize, h as usize);
    let mut img = first.0.img.clone();
    use rayon::prelude::*;
    img.data.par_iter_mut().enumerate().for_each(|(i, p)| {
        let (u, v) = (((i % wu.max(1)) as f64 + 0.5) / wu.max(1) as f64, ((i / wu.max(1)) as f64 + 0.5) / hu.max(1) as f64);
        let mut acc = [0.0f32; 4];
        let mut total = 0.0f32;
        for (b, masks) in &parts {
            let k: f32 = masks.iter().map(|m| m.at(u, v)).sum();
            if k <= 0.0 {
                continue;
            }
            let Some(q) = b.img.data.get(i) else { continue };
            for c in 0..4 {
                acc[c] += q[c] * k;
            }
            total += k;
        }
        if total > 0.0 {
            *p = [acc[0] / total, acc[1] / total, acc[2] / total, acc[3] / total];
        }
    });
    Some(Buf { img, offset, scale, draw_scale })
}

/// The masks of the static overlays that span the whole pair `a` → `b`.
pub fn overlays_over(events: &[effectcraft_flow::Event], a: i64, b: i64) -> impl Iterator<Item = &effectcraft_flow::OverlayMask> {
    events.iter().filter_map(move |e| match &e.kind {
        effectcraft_flow::EventKind::Overlay { mask } if i64::from(e.from) <= a && b <= i64::from(e.to) => Some(mask),
        _ => None,
    })
}

/// The overlay level: a pixel of the two drawings differing by at most this
/// (any channel) belongs to a static overlay inside its thumb mask.
pub const OVERLAY_TOL: f32 = 2.0 / 255.0;
/// The protection's feather outside the refined mask (pixels).
pub const OVERLAY_FEATHER: u32 = 2;

/// Protect Overlays (the AI Protected Regions rule): `out` with the nearer drawing
/// `near` shown where an overlay sits, the thumb `masks` refined at `out`'s size to the pixels
/// within [`OVERLAY_TOL`] in both drawings (`near`, `other`) and feathered [`OVERLAY_FEATHER`] px
/// outwards; inside the refined mask the pixels are exactly `near`'s. Buffers placed differently:
/// `out` as it is.
pub fn protect_overlays<'m>(out: Buf, near: &Buf, other: &Buf, masks: impl Iterator<Item = &'m effectcraft_flow::OverlayMask>) -> Buf {
    let Buf { mut img, offset, scale, draw_scale } = out;
    let (w, h) = (img.width as usize, img.height as usize);
    let same = |b: &Buf| b.offset == offset && b.scale == scale && b.img.width == img.width && b.img.height == img.height;
    if !same(near) || !same(other) || w == 0 || h == 0 {
        return Buf { img, offset, scale, draw_scale };
    }
    let masks: Vec<&effectcraft_flow::OverlayMask> = masks.collect();
    // Distance (chamfer, 8-neighbour) to the refined mask, capped past the feather.
    let cap = OVERLAY_FEATHER + 1;
    let mut dist: Vec<u32> = (0..w * h)
        .map(|i| {
            let (u, v) = (((i % w) as f64 + 0.5) / w as f64, ((i / w) as f64 + 0.5) / h as f64);
            let (Some(p), Some(q)) = (near.img.data.get(i), other.img.data.get(i)) else { return cap };
            let still = (0..4).all(|c| (p[c] - q[c]).abs() <= OVERLAY_TOL);
            if still && masks.iter().any(|m| m.at(u, v)) { 0 } else { cap }
        })
        .collect();
    for pass in 0..2 {
        let order: Box<dyn Iterator<Item = usize>> = if pass == 0 { Box::new(0..w * h) } else { Box::new((0..w * h).rev()) };
        for i in order {
            let (x, y) = (i % w, i / w);
            let Some(mut d) = dist.get(i).copied() else { continue };
            for (dx, dy) in [(-1i64, -1i64), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)] {
                let (nx, ny) = (x as i64 + dx, y as i64 + dy);
                if nx >= 0 && ny >= 0 && (nx as usize) < w && (ny as usize) < h {
                    d = d.min(dist.get(ny as usize * w + nx as usize).map_or(cap, |v| v.saturating_add(1)));
                }
            }
            if let Some(v) = dist.get_mut(i) {
                *v = d.min(cap);
            }
        }
    }
    for (i, (p, d)) in img.data.iter_mut().zip(&dist).enumerate() {
        let Some(n) = near.img.data.get(i).copied() else { continue };
        match *d {
            0 => *p = n,
            d if d < cap => {
                let k = 1.0 - d as f32 / cap as f32;
                for c in 0..4 {
                    p[c] = p[c] * (1.0 - k) + n[c] * k;
                }
            }
            _ => {}
        }
    }
    Buf { img, offset, scale, draw_scale }
}

/// `out` (the in-between `w` of `a` → `b`) with `set`'s Hold / Cross-fade masks.
#[allow(clippy::too_many_arguments)]
fn fix_masks(h: &dyn EffectHost, d: &DrawingsState, sp: &SourcePos, set: &crate::flow_fix::Set, out: Buf, a: i64, b: i64, w: f64) -> Buf {
    let shot = crate::flow_fix::Shot::of(d, sp.frames);
    let masks = crate::flow_fix::masks(&classic::HostFrames { h, source: sp.id }, &shot, set, a, b);
    if masks.is_empty() {
        return out;
    }
    let (Some(fa), Some(fb)) = (h.self_frame(a, 0), h.self_frame(b, 0)) else { return out };
    let near = if w < 0.5 { fa.clone() } else { fb.clone() };
    let fade = blend(fa, fb, w);
    crate::flow_fix::apply_masks(out, &masks, &near, &fade)
}

/// Drawings `a` and `b` cross-faded `w` of the way (`a` alone when `b` is missing).
fn blend_pair(h: &dyn EffectHost, a: i64, b: i64, w: f64) -> Option<Buf> {
    match (h.self_frame(a, 0), h.self_frame(b, 0)) {
        (Some(fa), Some(fb)) => Some(blend(fa, fb, w)),
        (fa, _) => fa,
    }
}

/// A stable pseudo-colour for segment `id` (bright, saturated, never black).
pub fn segment_colour(id: u32) -> [f32; 3] {
    let mut v = u64::from(id).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x1250;
    v ^= v >> 31;
    v = v.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    v ^= v >> 29;
    let c = |s: u32| 0.25 + 0.7 * (((v >> s) & 0xff) as f32 / 255.0);
    [c(0), c(8), c(16)]
}

/// `frame` (any resolution: the cel's working-size maps are sampled nearest) as
/// Show ▸ Lines / Segments draws it; the frame's alpha is kept.
pub fn cel_view(frame: Buf, cel: &effectcraft_flow::Cel, view: CelView) -> Buf {
    let Buf { mut img, offset, scale, draw_scale } = frame;
    let (cw, ch) = (cel.segments.w, cel.segments.h);
    let (w, h) = (img.width as usize, img.height as usize);
    if cw == 0 || ch == 0 || w == 0 || h == 0 || cel.lines.binary.len() != cw * ch || cel.segments.labels.len() != cw * ch {
        return Buf { img, offset, scale, draw_scale };
    }
    for y in 0..h {
        let sy = ((y as f64 + 0.5) * ch as f64 / h as f64) as usize;
        for x in 0..w {
            let sx = ((x as f64 + 0.5) * cw as f64 / w as f64) as usize;
            let j = sy.min(ch - 1) * cw + sx.min(cw - 1);
            let i = y * w + x;
            let Some(p) = img.data.get_mut(i) else { continue };
            let a = if p[3].is_finite() { p[3].clamp(0.0, 1.0) } else { 0.0 };
            let line = cel.lines.binary[j];
            let c = match view {
                CelView::Lines if line => [1.0, 0.0, 0.0],
                CelView::Lines => continue,
                CelView::Segments if line => [0.0, 0.0, 0.0],
                CelView::Segments => segment_colour(cel.segments.labels[j]),
            };
            *p = [c[0] * a, c[1] * a, c[2] * a, a];
        }
    }
    Buf { img, offset, scale, draw_scale }
}

/// Show ▸ Warp at `plan`: the in-between (Motion Weighted / Cel Synth's; any other
/// Interp: the nearer drawing, no interpolator request) with the pair's per-pixel warp evidence
/// moved to it as a heatmap and the segments Auto Rigidity replaced outlined. A drawing (no pair)
/// or a pair without a flow (a draft before it is measured): the frame as it is.
fn warp_view(h: &dyn EffectHost, s: &Settings, sp: &SourcePos, plan: Plan) -> Option<Buf> {
    let (a, b, w) = match plan {
        Plan::Frame(k) => return h.self_frame(k, 0),
        Plan::Blend { a, b, w } => return h.self_frame(if w < 0.5 { a } else { b }, 0),
        Plan::Pair { a, b, w, .. } => (a, b, w),
    };
    let frame = if s.interp.classic() { classic::inbetween(h, s, sp, a, b, w) } else { None };
    let frame = frame.or_else(|| h.self_frame(if w < 0.5 { a } else { b }, 0))?;
    let (quality, prep) = if s.interp.classic() { (s.quality, s.prep) } else { (Quality::Good, effectcraft_flow::Prep::None) };
    let est = crate::flow_lib::estimator();
    // The guided flow the in-between was made on (Motion Weighted / Cel Synth).
    let guides = if s.interp.classic() { crate::flow_guides::pair(h, s, a, b) } else { None };
    let Some((pf, swapped)) = classic::host_flow_guided(h, sp.id, a, b, quality, prep, &*est, h.draft(), guides.as_ref()) else { return Some(frame) };
    let src = classic::HostFrames { h, source: sp.id };
    let strength = if s.interp.classic() { s.auto_rigidity } else { 0.0 };
    let Some((ev, cel, fixed)) = crate::flow_warp::evidence(&src, a, b, &pf, strength) else { return Some(frame) };
    let t = (if swapped { 1.0 - w } else { w }) as f32;
    Some(warp_heat(frame, &ev, &cel.segments, &fixed, &pf.field, t))
}

/// `frame` (any resolution) with the evidence `ev` of field `f` (the working grid)
/// moved `t` of the way along `fw` (a nearest splat, the larger value where several land) as a
/// green → red tint, and the line pixels next to the `fixed` segments of `sa` in white; pixels
/// nothing lands on stay as they are.
pub fn warp_heat(frame: Buf, ev: &effectcraft_flow::Evidence, sa: &effectcraft_flow::Segments, fixed: &[u32], f: &effectcraft_flow::FlowField, t: f32) -> Buf {
    let Buf { mut img, offset, scale, draw_scale } = frame;
    let (fw, fh) = (f.w, f.h);
    let n = fw * fh;
    let (w, h) = (img.width as usize, img.height as usize);
    if n == 0 || w == 0 || h == 0 || f.fw.len() != n || ev.fold.len() != n || sa.labels.len() != n || !t.is_finite() {
        return Buf { img, offset, scale, draw_scale };
    }
    let outline = |i: usize| -> bool {
        if sa.labels[i] != effectcraft_flow::LINE || fixed.is_empty() {
            return false;
        }
        let (x, y) = (i % fw, i / fw);
        let nb = [(x > 0).then(|| i - 1), (x + 1 < fw).then(|| i + 1), (y > 0).then(|| i - fw), (y + 1 < fh).then(|| i + fw)];
        nb.into_iter().flatten().any(|j| fixed.contains(&sa.labels[j]))
    };
    // The splat: -1 nothing landed, 0..1 heat, 2 an outline.
    let mut grid = vec![-1.0f32; n];
    for i in 0..n {
        let v = f.fw[i];
        let (qx, qy) = ((i % fw) as f32 + 0.5 + t * v[0], (i / fw) as f32 + 0.5 + t * v[1]);
        if !(qx >= 0.0 && qy >= 0.0 && qx < fw as f32 && qy < fh as f32) {
            continue;
        }
        let c = (qy as usize).min(fh - 1) * fw + (qx as usize).min(fw - 1);
        let val = if outline(i) { 2.0 } else { ev.heat(i) };
        if val > grid[c] {
            grid[c] = val;
        }
    }
    for y in 0..h {
        let sy = (((y as f64 + 0.5) * fh as f64 / h as f64) as usize).min(fh - 1);
        for x in 0..w {
            let sx = (((x as f64 + 0.5) * fw as f64 / w as f64) as usize).min(fw - 1);
            let g = grid[sy * fw + sx];
            let Some(p) = img.data.get_mut(y * w + x) else { continue };
            if g < 0.0 {
                continue;
            }
            let a = if p[3].is_finite() { p[3].clamp(0.0, 1.0) } else { 0.0 };
            let (c, k) = if g > 1.5 { ([1.0, 1.0, 1.0], 1.0) } else { ([g, 1.0 - g, 0.0], 0.45) };
            *p = [p[0] * (1.0 - k) + c[0] * a * k, p[1] * (1.0 - k) + c[1] * a * k, p[2] * (1.0 - k) + c[2] * a * k, p[3]];
        }
    }
    Buf { img, offset, scale, draw_scale }
}

fn render(ctx: &EffectCtx, b: Buf) -> Buf {
    // An adjustment layer has no source of its own (the host reports none either).
    let Some(h) = ctx.env.host.filter(|_| !ctx.adjustment) else { return b };
    let (s, d) = (settings(ctx.params), drawings_state(h, ctx.params));
    // Show ▸ Flow, and Motion Blur over the frame shown.
    if s.show_flow {
        return motion::flow_view(h, &s, &d, ctx.time, ctx.fps()).unwrap_or(b);
    }
    // Per region / Keep drawn feel blur each part before the composite.
    retimed_blurred(h, &s, &d, ctx.time, ctx.fps(), motion::blurs(&s)).unwrap_or(b)
}

/// The kept drawings of the running instance (`params`), unless every frame is
/// One (shared with the GPU compositor's path).
pub fn drawings_state(h: &dyn EffectHost, params: &Params) -> DrawingsState {
    if drawings_settings(params).mode == DrawingsMode::EveryFrame { DrawingsState::EveryFrame } else { h.drawings() }
}

// ---------------------------------------------------------------- Drawings

/// The Drawings popup.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DrawingsMode {
    /// Every source frame is a drawing (no analysis).
    EveryFrame,
    /// Twos or threes, found around each frame.
    Auto,
    /// On 2's / 3's / 4's.
    Step(u32),
    /// Auto, and each part of the shot that changes on its own schedule with its own
    /// drawings ([`Drawings::regions`]).
    PerRegion,
}

/// The Follow popup: where the change between frames is measured.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Follow {
    Whole,
    /// Inside `followBox/center` ± `followBox/size` / 2 (layer pixels, read where each source
    /// frame first shows).
    Box,
    /// Weighted by the alpha of the layer `followMatte` names, rendered at thumb
    /// size where each source frame first shows (a layer without one: the whole frame).
    Matte,
}

/// The Drawings group's settings.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DrawingsSettings {
    pub mode: DrawingsMode,
    /// First Drawing: a source frame that starts a drawing (it pins the phase); `None` = found.
    pub first: Option<u32>,
    /// Keep Extra Drawings (cuts, flashes, a drawing held for one frame).
    pub keep_extra: bool,
    pub follow: Follow,
    /// Follow Matte's layer id (read whatever Follow says; only Matte uses it).
    pub matte: Option<u64>,
    /// The analysis finds the regions (`effectcraft_flow::regions`): Drawings ▸ Per
    /// region, or Timing ▸ Keep drawn feel with Follow ▸ Box / Matte layer (Follow's area and the
    /// rest).
    pub regions: bool,
}

impl DrawingsSettings {
    /// The step `effectcraft_raster::cadence::kept_with` is asked for (`None`: Auto).
    pub fn step(&self) -> Option<u32> {
        match self.mode {
            DrawingsMode::Step(s) => Some(s),
            _ => None,
        }
    }
}

/// [`DrawingsSettings`] from an instance's parameters (an unknown popup index
/// takes the default: Auto, Whole frame).
pub fn drawings_settings(pr: &Params) -> DrawingsSettings {
    let mode = match pr.get("drawings").map(Value::as_enum) {
        Some(0) => DrawingsMode::EveryFrame,
        Some(2) => DrawingsMode::Step(2),
        Some(3) => DrawingsMode::Step(3),
        Some(4) => DrawingsMode::Step(4),
        Some(DRAWINGS_PER_REGION) => DrawingsMode::PerRegion,
        _ => DrawingsMode::Auto,
    };
    let first = pr.get("firstDrawing").map(Value::as_f64).filter(|v| v.is_finite() && *v >= -0.5).map(|v| v.round().min(f64::from(u32::MAX)) as u32);
    let follow = match pr.e("follow") {
        1 => Follow::Box,
        2 => Follow::Matte,
        _ => Follow::Whole,
    };
    let matte = pr.get("followMatte").and_then(Value::as_layer);
    // Per region with FG Matte 1 (Follow ▸ Whole frame): the matte is Follow's area
    // (its region, always Drawn under Keep drawn feel), the rest the other.
    let fg = pr.get(crate::flow_layers::FG_MATTE_1).and_then(Value::as_layer).filter(|_| mode == DrawingsMode::PerRegion && follow == Follow::Whole);
    let (follow, matte) = if fg.is_some() { (Follow::Matte, fg) } else { (follow, matte) };
    let regions = mode == DrawingsMode::PerRegion || (follow != Follow::Whole && mode != DrawingsMode::EveryFrame && keep_timing(pr));
    DrawingsSettings { mode, first, keep_extra: pr.get("keepExtra").is_none_or(Value::as_bool), follow, matte, regions }
}

/// The kept drawings of a Flow Retime instance: derived data (the renderer's
/// `flow_drawings` caches it under a key of everything it depends on), never stored in the
/// project.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Drawings {
    /// The (virtual) source frames that start a drawing, ascending.
    pub kept: Vec<u32>,
    /// The step found or set (2, 3, 4).
    pub step: u32,
    /// Every drawing but the first and the last lasts exactly `step` frames.
    pub exact: bool,
    /// The shot events found with the drawings (cuts, flashes, dissolves, smears,
    /// static overlays; `effectcraft_flow::events`), in (virtual) source frames.
    #[serde(default)]
    pub events: Vec<effectcraft_flow::Event>,
    /// Drawings ▸ Per region: the parts of each shot with drawings of their own
    /// (`effectcraft_flow::regions`); empty otherwise, and where a shot is one region (it plays
    /// by [`Drawings::kept`]).
    #[serde(default)]
    pub regions: Vec<effectcraft_flow::Region>,
}

impl Drawings {
    /// `kept` with its step, and whether every inner gap equals it.
    pub fn new(kept: Vec<u32>, step: u32) -> Drawings {
        let gaps: Vec<u32> = kept.windows(2).map(|w| w[1].saturating_sub(w[0])).collect();
        let inner = gaps.get(1..gaps.len().saturating_sub(1)).unwrap_or_default();
        let exact = inner.iter().all(|g| *g == step);
        Drawings { kept, step, exact, events: vec![], regions: vec![] }
    }

    /// These drawings with the shot events `events`.
    pub fn with_events(mut self, events: Vec<effectcraft_flow::Event>) -> Drawings {
        self.events = events;
        self
    }

    /// These drawings with the regions `regions`.
    pub fn with_regions(mut self, regions: Vec<effectcraft_flow::Region>) -> Drawings {
        self.regions = regions;
        self
    }

    /// The JSON the disk cache keeps (`cachestore` `Kind::Drawings`).
    pub fn to_json(&self) -> Vec<u8> {
        serde_json::to_vec(self).unwrap_or_default()
    }

    /// [`Drawings::to_json`] read back; `None` for anything else (a kept list that isn't
    /// ascending included; or a malformed event).
    pub fn from_json(bytes: &[u8]) -> Option<Drawings> {
        let d: Drawings = serde_json::from_slice(bytes).ok()?;
        (d.kept.windows(2).all(|w| w[0] < w[1]) && d.events.iter().all(effectcraft_flow::Event::valid) && d.regions.iter().all(effectcraft_flow::Region::valid))
            .then_some(d)
    }
}

/// What [`crate::EffectHost::drawings`] says about a Flow Retime instance.
#[derive(Clone, Debug, PartialEq)]
pub enum DrawingsState {
    /// Drawings ▸ Every frame (or a source the analysis doesn't cover: a precomp): consecutive
    /// frames.
    EveryFrame,
    /// Being found; renders like Every frame meanwhile.
    Pending,
    /// The footage has a Remove Dead Frames map: its (virtual) frames are the drawings already.
    FromFootage,
    Ready(Arc<Drawings>),
}

/// What Flow Retime shows at a (virtual) source position between kept drawings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Shown {
    /// A drawing, held.
    Frame(i64),
    /// `w` (0 < w < 1) of the way from drawing `a` to the next drawing `b`; `near`: the drawings
    /// before `a` and after `b` (the scene-cut guard compares the pair with them).
    Pair { a: i64, b: i64, w: f64, near: [Option<i64>; 2] },
}

/// Position `p` between the kept drawings `kept`: `d_k ≤ p < d_{k+1}` gives
/// `w = (p − d_k) / (d_{k+1} − d_k)`; after the last drawing it holds. `None`: before the first
/// drawing (or none), where the frames play as they are.
pub fn drawing_pair(kept: &[u32], p: f64) -> Option<Shown> {
    if !p.is_finite() {
        return None;
    }
    let k = kept.partition_point(|d| f64::from(*d) <= p + SNAP);
    let a = *kept.get(k.checked_sub(1)?)?;
    let Some(&b) = kept.get(k) else { return Some(Shown::Frame(i64::from(a))) };
    let w = (p - f64::from(a)) / f64::from(b.saturating_sub(a).max(1));
    if w <= SNAP {
        return Some(Shown::Frame(i64::from(a)));
    }
    let before = k.checked_sub(2).and_then(|i| kept.get(i)).map(|d| i64::from(*d));
    let after = kept.get(k + 1).map(|d| i64::from(*d));
    Some(Shown::Pair { a: i64::from(a), b: i64::from(b), w: w.min(1.0), near: [before, after] })
}

/// Where the layer's timing lands in its source at a layer time: after Time Remap and Time
/// Stretch, before frame blending.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SourcePos {
    /// The (virtual) source frame and the fraction towards the next one: footage frames after
    /// duplicate removal (a cadence map's kept drawings), or a precomp's nested comp frames.
    pub frame: f64,
    /// Source frames per second.
    pub rate: f64,
    /// Frames the layer can show (virtual frames `0..frames`).
    pub frames: i64,
    /// The decoded file's (or nested comp's content) identity: changes when the file, its
    /// interpretation or the proxy used change.
    pub id: u64,
    /// The source is a precomp (its frames are nested comp renders).
    pub precomp: bool,
}

/// How [`crate::EffectHost::ai_inbetween`] makes an in-between.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct InbetweenOpts {
    /// The interpolation model (`None`: the AI Engine's default).
    pub model: Option<String>,
    /// The scene-cut guard on or off (`None`: the AI Engine's setting).
    pub cut_guard: Option<bool>,
    /// The (virtual) frame before `a` and the one after `b` that the cut guard compares the pair
    /// with (`None`: `a − 1` / `b + 1`).
    pub near: [Option<i64>; 2],
    /// Neural Flow ▸ Fused: a two-graph model synthesises on the pair's fused flow
    /// (Quality ▸ Best's, [`classic::best_flow`]); other models ignore it.
    pub fused: bool,
    /// Fused: the pair's guides ([`crate::flow_guides::pair`], `a` → `b`; `None`:
    /// none), the fused flow honours them as Motion Weighted / Cel Synth's flow does.
    pub guides: Option<Arc<crate::flow_guides::PairGuides>>,
}

// ---------------------------------------------------------------- the in-between for depth

/// The frame a Flow Retime shows, for a depth effect after it
/// ([`crate::EffectHost::flow_inbetween`]): `w` (rounded to
/// 1/64, strictly between 0 and 1) of the way from (virtual) drawing `a` to `b` of the source
/// `source` ([`SourcePos::id`]), and the flow quality its depth is warped with (Motion Weighted /
/// Cel Synth: theirs; Blend / Neural: Good, the entry Cel Synth Good would use).
#[derive(Clone, Debug, PartialEq)]
pub struct Inbetween {
    pub source: u64,
    pub a: i64,
    pub b: i64,
    pub w: f32,
    pub quality: Quality,
    /// The flow's Tracking Prep (Motion Weighted / Cel Synth's; Neural: None).
    pub prep: effectcraft_flow::Prep,
    /// The flow's Auto Rigidity (Motion Weighted / Cel Synth's; others: 0).
    pub rigidity: f32,
    /// Warp Fix's fixes the picture renders the pair with (Motion Weighted / Cel
    /// Synth / Neural, as `shown_plan` applies them; `None`: none, or made for another source).
    pub fixes: Option<Arc<InbetweenFix>>,
    /// The pair's guides the picture's flow honours (Motion Weighted / Cel Synth,
    /// Neural ▸ Fused: [`crate::flow_guides::pair`]; `None`: none, the unguided flow).
    pub guides: Option<Arc<crate::flow_guides::PairGuides>>,
    /// Hold at Cuts as the picture's pair honours it (Motion Weighted / Cel Synth:
    /// theirs, `classic::pair_field`'s guard; Blend cross-fades and Neural's guard is the AI
    /// Engine's own test: `Some(false)`, no guard here).
    pub cut_guard: Option<bool>,
    /// Vectors In's, Track Layer's or the FG mattes' layered field the picture is
    /// made on ([`crate::flow_layers::fields`], Motion Weighted / Cel Synth; `None`: none applies,
    /// or a draft's isn't made yet: the pair's flow, as the picture).
    pub layers: Option<Arc<crate::flow_layers::LayerFields>>,
    /// Neural: the AI Engine held the picture's pair at a scene cut (its kept
    /// verdict, [`crate::EffectHost::ai_cut`]): the depth holds too. `false`: no cut, or no verdict
    /// yet (the depth warps), and every other mode.
    pub ai_cut: bool,
}

/// The guides Neural asks drawings `a` → `b` with: the pair's under Neural Flow ▸
/// Fused (its fused flow is guided like Best's), none otherwise (the model's own flow).
pub fn neural_guides(h: &dyn EffectHost, s: &Settings, a: i64, b: i64) -> Option<Arc<crate::flow_guides::PairGuides>> {
    (s.interp == Interp::Neural && s.fused_flow).then(|| crate::flow_guides::pair(h, s, a, b)).flatten().map(Arc::new)
}

/// The fixes an [`Inbetween`]'s depth is warped with: the instance's active set,
/// the drawings they propagate over (Flow Retime's own [`crate::flow_fix::Shot`]) and whether
/// In front / Behind order the splat (Cel Synth's, as its picture).
#[derive(Clone, Debug, PartialEq)]
pub struct InbetweenFix {
    pub set: Arc<crate::flow_fix::Set>,
    pub shot: crate::flow_fix::Shot,
    pub depth_order: bool,
}

/// The steps an in-between's weight is rounded to.
pub const WEIGHT_STEPS: f32 = 64.0;

/// The in-between Flow Retime instance `params` shows with host `h` at layer time
/// `t` (`fps`: the comp's rate): [`plan_at`]'s pair, the same position math the effect renders
/// with. `None` when it shows a drawing (a whole position, `w` 0 or 1 after rounding, Hold,
/// Drawings Only) or the layer has no source position.
pub fn inbetween_for(h: &dyn EffectHost, params: &Params, t: f64, fps: f64) -> Option<Inbetween> {
    let s = settings(params);
    // Show ▸ Lines / Segments show a drawing.
    if s.drawings_only || s.cel_view.is_some() || s.show_warp || s.show_flow || s.interp == Interp::Hold {
        return None;
    }
    let (sp, plan) = plan_at(h, &s, &drawings_state(h, params), t, fps)?;
    let Plan::Pair { a, b, w, near } = plan else { return None };
    let w = ((w as f32) * WEIGHT_STEPS).round() / WEIGHT_STEPS;
    if !(w > 0.0 && w < 1.0) {
        return None;
    }
    // Neural on the fused flow: Best's entry.
    let quality = if s.interp.classic() {
        s.quality
    } else if s.interp == Interp::Neural && s.fused_flow {
        Quality::Best
    } else {
        Quality::Good
    };
    let prep = if s.interp.classic() { s.prep } else { effectcraft_flow::Prep::None };
    let rigidity = if s.interp.classic() { s.auto_rigidity } else { 0.0 };
    // The fixes the picture applies to the pair, resolved here (the depth effect's
    // host can't see Flow Retime's parameters or drawings).
    let fixes = (s.interp.classic() || s.interp == Interp::Neural).then(|| crate::flow_fix::active(&s, h)).flatten().map(|set| {
        Arc::new(InbetweenFix { set: set.clone(), shot: crate::flow_fix::Shot::of(&h.drawings(), sp.frames), depth_order: s.interp == Interp::CelSynth })
    });
    // And the pair's guides (Flow Retime's parameters at its drawings' times).
    let guides = if s.interp.classic() { crate::flow_guides::pair(h, &s, a, b).map(Arc::new) } else { neural_guides(h, &s, a, b) };
    // The cut guard the picture's pair holds with (Motion Weighted / Cel Synth).
    let cut_guard = if s.interp.classic() { s.cut_guard } else { Some(false) };
    // And the field the picture is made on when the layers group gives one.
    let layers = crate::flow_layers::fields(h, &s, &sp, a, b, &*crate::flow_lib::estimator()).map(Arc::new);
    // Neural's cut guard is the AI Engine's: its verdict on the request `shown_plan` makes.
    let ai_cut = s.interp == Interp::Neural && h.ai_cut(a, b, &InbetweenOpts { near, guides: guides.clone(), ..s.inbetween_opts() }) == Some(true);
    Some(Inbetween { source: sp.id, a, b, w, quality, prep, rigidity, fixes, guides, cut_guard, layers, ai_cut })
}

/// Motion Weighted / Cel Synth: the flow, its RAM cache, the cut guard, the synthesis.
#[path = "flow_retime_classic.rs"]
pub mod classic;

/// Motion Blur and Show ▸ Flow: the output frame's motion and its vector blur.
#[path = "flow_retime_motion.rs"]
pub mod motion;

#[cfg(test)]
#[path = "flow_retime_tests.rs"]
mod tests;

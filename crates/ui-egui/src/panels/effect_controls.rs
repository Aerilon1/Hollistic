//! Effect Controls: the selected layer's effects with all parameters, in After Effects'
//! conventions:
//!
//! - effect headers with the fx switch, twirl, Reset and About…; click selects the effect
//!   (Edit ▸ Copy / Paste / Duplicate and Delete then act on it), drag reorders the stack, the
//!   context menu copies, pastes, duplicates, resets and removes;
//! - stopwatch per parameter and a keyframe navigator (◀ ◆ ▶) on animated ones;
//! - sliders and angle dials twirl down; angles read `0x+45.0°`;
//! - point parameters have the crosshair button (then click in the Composition viewer) and an
//!   on-viewer ⊕ control while their effect is selected (see [`viewer_hook`]);
//! - colour parameters have a swatch and an eyedropper that samples the composited frame;
//! - layer parameters have a layer popup and a Source / Masks / Effects & Masks popup; mask
//!   ("Path") parameters list the layer's masks;
//! - Curves has its graph editor, Levels its histogram with input/output triangles, Auto
//!   Levels a histogram; Lumetri's curves, Colorama's output cycle, Glow's colour map and
//!   Reshape's correspondence points have visual editors ([`super::fx_editors`]).

use effectcraft_engine::geom::Mat3;
use effectcraft_engine::keyframe::Value;
use effectcraft_engine::project::{GroupKind, Layer, Node, ParamUi, PropGroup, Property};
use effectcraft_engine::render::EvalCtx;
use egui::{Align2, Color32, Rect, Sense, Stroke, pos2, vec2};
use serde_json::json;

use super::fx_widgets as fw;
use crate::icons::{self, Icon};
use crate::state::FxPick;
use crate::theme::Tokens;
use crate::{EffectcraftApp, widgets};

mod audio_layer;
mod common;
mod editors;
mod layer_groups;
mod panel;
mod reveal;
mod rows;
mod viewer;

pub(crate) use common::gesture_key;
pub use common::{choose_files_after_apply, reveal_applied};
pub(crate) use layer_groups::start_rename as start_group_rename;
pub(crate) use panel::handle_disclosure_key;
pub use panel::{empty_hint, show, start_rename};
pub(crate) use reveal::{PROPS_SCROLL, apply_scroll, reveal_prop, scroll_here};
pub use viewer::viewer_hook;
// The slider painter the Render Queue's settings share (`render_queue_settings.rs`).
pub(crate) use rows::paint_slider;
pub(crate) use rows::{color_merge_key, note_drag, text_merge_key};

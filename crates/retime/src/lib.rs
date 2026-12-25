//! The retiming logic below the engine's command modules.
//!
//! The engine's `ai_retime`, `retime` and `curves` command modules keep their specs, parameter
//! parsers, background jobs and `Session` code; everything that needs only project, keyframe,
//! raster and time types lives here and is re-exported where callers expect it:
//!
//! * [`ease`]: the cubic-bezier presets of `keys.easePreset` and their conversion to temporal ease.
//! * [`dead_frames`]: Remove Dead Frames' detection modes, its similarity / cadence analysis over a
//!   frame source, applying the maps to a project, and the kept-frames copy.
//! * [`curves`]: the Curve Editor's built-in presets, the user preset library and the curve maths.
//! * [`speed`]: Time Remap maths of Stretch to Playhead, Add Speed Point and Reset Time.

pub mod curves;
pub mod dead_frames;
pub mod ease;
pub mod speed;

/// What a cancelled analysis ends with: the text of the engine's `render_queue::CANCELLED`
/// (a test in the engine's `it` binary keeps them equal).
pub const CANCELLED: &str = "cancelled";

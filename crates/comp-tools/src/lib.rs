//! Scale Composition's maths and the composition AI options' patch logic, moved
//! down out of `effectcraft-engine` (`commands/comp_scale.rs` and `comp_ai.rs` keep the specs, the
//! `*_p` parsers and the `Session` code):
//!
//! - [`scale`]: `scale_comp` (resize a composition and scale everything in it), `factor_for`,
//!   the footage an upscale touches.
//! - [`ai`]: the Composition Settings ▸ AI patch, the model an option resolves to, the Render
//!   Queue's At-render default.

pub mod ai;
pub mod scale;
pub mod versions; // Linked aspect-ratio versions (Make Versions)

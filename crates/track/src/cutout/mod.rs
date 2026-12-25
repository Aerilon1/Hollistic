//! Remove Background's project data: the
//! objects a layer is cut into, the anchors (frames the user prompted) with their points, boxes
//! and strokes, and the segments between neighbouring anchors that the masks are keyed by. The
//! effect keeps it as JSON in a hidden parameter, so undo works through the parameter.
//! The paint overrides ([`overrides`]) and the problem frames ([`confidence`]).
//! The animation assist and All Characters ([`animation`]), the J&F scores ([`score`]).

pub mod animation;
pub mod confidence;
pub mod edges;
pub mod model;
pub mod overrides;
pub mod score;

pub use model::{Anchor, CutoutData, Object, Override, Prompt, Segment, Stroke};
pub use overrides::OverrideKind;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_assist;
#[cfg(test)]
mod tests_overrides;

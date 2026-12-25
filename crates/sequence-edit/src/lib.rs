//! The Edit view's clip logic, moved out of `engine/src/commands/edit_tracks/` so the
//! engine (one serial compile funnel) stays small. Everything here works on a [`Project`] /
//! [`Comp`] and nothing else: no `Session`, no undo history, no command parsing. The engine's
//! `edit_tracks` modules keep the command specs, the `*_p` parsers and the `Session` code, and
//! re-export these names so callers (the cut engine, `edit_clips`, `audio`, the Edit timeline)
//! keep using `edit_tracks::split_at`, `with_seq`, `expand_links`, … unchanged.
//!
//! Errors are [`EditError`]; the engine converts it (`From<EditError> for EngineError`).
//!
//! [`Project`]: effectcraft_project::Project
//! [`Comp`]: effectcraft_project::Comp

use std::fmt;

mod clips;
mod fit;
pub mod footage_marks;
mod handles;
mod hold;
mod insert;
mod levels;
mod locked;
mod names;
mod ripple;
mod seq;
pub mod speaker_cut;
mod split;
pub mod string_out;
pub mod title_styles; // Hollistic
pub mod titles;

pub use clips::*;
pub use fit::*;
pub use handles::*;
pub use hold::*;
pub use insert::*;
pub use levels::*;
pub use locked::*;
pub use names::*;
pub use ripple::*;
pub use seq::*;
pub use split::*;

/// Why an edit was refused: the engine's `NoComp` and `BadParams` without the engine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EditError {
    /// The composition is gone.
    NoComp,
    /// A refusal naming the command and the reason (`EngineError::BadParams`).
    Bad { cmd: String, msg: String },
}

impl fmt::Display for EditError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EditError::NoComp => f.write_str("no sequence or composition is open"),
            EditError::Bad { cmd, msg } => write!(f, "invalid parameters for `{cmd}`: {msg}"),
        }
    }
}

impl std::error::Error for EditError {}

/// A refusal of command `cmd` (the engine's `commands::bad`).
pub fn bad(cmd: &str, msg: impl Into<String>) -> EditError {
    EditError::Bad { cmd: cmd.to_string(), msg: msg.into() }
}

//! No edit moves part of a link group while a locked part of it stays behind (SEQ
//! decision 1: a picture pushed right by a ripple left its locked sound where it was, out of
//! sync). The logic is in `effectcraft-sequence-edit`; this keeps the engine's error type.

use super::*;

pub(in crate::cmd) use effectcraft_sequence_edit::{insert_push, insert_refusal, left_behind, left_behind_by, unlocked};

/// The refusal for a clip [`left_behind`] names.
pub(in crate::cmd) fn left_behind_error(cmd: &str, name: &str) -> EngineError {
    effectcraft_sequence_edit::left_behind_error(cmd, name).into()
}

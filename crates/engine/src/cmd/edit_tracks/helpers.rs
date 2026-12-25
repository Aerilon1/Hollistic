//! Clip helpers (split out of `commands/edit_tracks.rs`); the logic lives in
//! `effectcraft-sequence-edit` and these names are re-exported, so callers (`cuts`, `edit_clips`,
//! `audio`, `auto_clip`, the Layer-view edits) and the cut engine keep using
//! `edit_tracks::{with_seq, split_at, expand_links, ripple_close, …}` unchanged. What stays here
//! needs a `Session` or the command parameters.

use super::*;

pub(in crate::cmd) use effectcraft_sequence_edit::{
    Edge, apply_shifts_over, ceil_frame, cuts_transition, expand_links, followable_shift, frame_span, has_caption, insert_crossing, insert_hits_locked,
    inside_transition, lands_on_locked, lane_room, lanes, link_of, locked_follower, locked_hit, locked_track, merge, regroup, relink_tails, resolve,
    ripple_close, ripple_shift, shift_layer, split_at,
};

impl From<effectcraft_sequence_edit::EditError> for EngineError {
    fn from(e: effectcraft_sequence_edit::EditError) -> Self {
        match e {
            effectcraft_sequence_edit::EditError::NoComp => EngineError::NoComp,
            effectcraft_sequence_edit::EditError::Bad { cmd, msg } => EngineError::BadParams { cmd, msg },
        }
    }
}

/// Store virtual lanes of every non-FX layer, then run `f` on the comp, then normalise.
/// `settle`: the end of a gesture (or a one-shot command): transitions whose overlap is gone are
/// cleared. Drag steps pass false so a clip passing over its partner keeps its transition.
/// (A fixed-error shim over `effectcraft_sequence_edit::with_seq`, so closures need no annotation.)
pub(in crate::cmd) fn with_seq<T>(proj: &mut Project, cid: ItemId, settle: bool, f: impl FnOnce(&Project, &mut Comp, &mut u64) -> Result<T>) -> Result<T> {
    effectcraft_sequence_edit::with_seq(proj, cid, settle, f)
}

/// [`with_seq`] that keeps the sequence's length (a layer made full-length, then placed).
pub(in crate::cmd) fn with_seq_keep_length<T>(
    proj: &mut Project,
    cid: ItemId,
    settle: bool,
    f: impl FnOnce(&Project, &mut Comp, &mut u64) -> Result<T>,
) -> Result<T> {
    effectcraft_sequence_edit::with_seq_keep_length(proj, cid, settle, f)
}

/// A gesture step (a merged edit that isn't the drop at its end).
pub(in crate::cmd) fn drag_step(p: &Value) -> bool {
    super::merge_p(p).is_some() && !b_p(p, "resolve").unwrap_or(false)
}

/// Selected (or given) clips, link-expanded unless `alt`, without locked ones.
pub(super) fn targets(s: &Session, p: &Value, cid: ItemId, cmd: &str) -> Result<Vec<LayerId>> {
    let (_, ids) = layers_p(s, p)?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let ids = if b_p(p, "unlinked").unwrap_or(false) { ids } else { expand_links(comp, &ids) };
    // Bus layers are never clips.
    let ids: Vec<LayerId> = ids.into_iter().filter(|id| comp.layer(*id).is_some_and(|l| !l.switches.locked && !edit_sequence::is_bus(l))).collect();
    if ids.is_empty() {
        return Err(bad(cmd, "select an unlocked clip"));
    }
    Ok(ids)
}

/// The `d` an edit can take without running a clip onto a locked clip
/// (`effectcraft_sequence_edit::clear_of_locked`).
pub(in crate::cmd) fn clear_of_locked(c: &Comp, d: Tick, drag: bool, cmd: &str, apply: impl Fn(&mut Comp, Tick)) -> Result<Tick> {
    Ok(effectcraft_sequence_edit::clear_of_locked(c, d, drag, cmd, apply)?)
}

/// Nothing edits while a linked part of `ids` is locked.
pub(in crate::cmd) fn refuse_locked_links(comp: &Comp, ids: &[LayerId], cmd: &str) -> Result<()> {
    Ok(effectcraft_sequence_edit::refuse_locked_links(comp, ids, cmd)?)
}

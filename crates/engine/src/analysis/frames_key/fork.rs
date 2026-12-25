//! The fork's Warp Stabilizer and 3D Camera Tracker keys (the layer's frames,
//! [`crate::warp::frames_signature`]) on upstream's analysis input: an analysis also
//! follows the layer's masks, the effects above it (with the Effects switch) and a precomp's
//! contents. The saved key keeps its form (so saved analyses, a relink or move and the
//! migration keep working, and an analysis still lands without an undo step); like upstream's
//! keys saved by older versions, it is taken to be for the input the layer had, and holds while each
//! edit keeps that input. Keys an upstream build saved are recognised too.
//!
//! The input is written in the fork's form ([`Text::fork`]): a precomp's footage by its frames and
//! file name, not its path, so a relink or move inside a precomp keeps the analysis, as it does on
//! the layer itself. A finished analysis lands only on the input it was made from
//! (`warp_keep::land`, the tracker's landing).

use effectcraft_project::{Footage, ItemId, Layer, Project, Uid};

use super::{ANALYSIS_VERSION, Text, analysis_key_matches};

/// What instance `uid` of `layer` analyses besides the layer's frames: [`super::analysis_key`]'s
/// text without the signature, in the fork's form.
pub(crate) fn input_text(p: &Project, comp: ItemId, layer: &Layer, uid: Uid) -> String {
    let mut t = Text::fork();
    t.word(ANALYSIS_VERSION);
    if layer.effects().and_then(|fx| fx.groups().next()).is_some_and(|g| g.uid != uid) {
        t.field("effectsSwitch", layer.switches.effects);
    }
    t.inputs_above(layer, uid, layer.switches.effects);
    t.precomp(p, comp, layer);
    t.0
}

/// A footage path's file name, as [`crate::warp::frames_signature`] names it (a resolved, moved or
/// relinked path keeps it).
pub(super) fn file_name(path: &str) -> String {
    path.rsplit(['/', '\\']).next().unwrap_or_default().to_lowercase()
}

/// Whether one of the fork's fields that change the footage's frames is set (Remove Duplicate
/// Frames, AI Processing, a depth bake): an upstream build never wrote a key with them.
pub(super) fn changes_frames(f: &Footage) -> bool {
    f.dedup.is_some() || !f.ai.is_empty() || f.depth_bake.is_some()
}

/// Whether `saved`, the key saved with the analysis of instance `uid` of `layer` in `after`, still
/// holds after an edit from `before`. `frames` is the fork's key for the layer's frames now (a
/// tracker's with its Detailed Analysis); `key` makes the saved form from an upstream input key or
/// frames signature (see [`analysis_key_matches`]).
#[allow(clippy::too_many_arguments)]
pub(crate) fn analysis_holds(
    before: &Project,
    after: &Project,
    comp: ItemId,
    layer: &Layer,
    uid: Uid,
    saved: &str,
    frames: &str,
    key: impl Fn(String) -> String,
) -> bool {
    if saved == frames {
        // A layer or instance new in `after` (pasted, duplicated) keeps it while its frames match.
        let old = before.comp(comp).and_then(|c| c.layer(layer.id)).filter(|l| l.props.find_group(uid).is_some());
        return old.is_none_or(|old| input_text(before, comp, old, uid) == input_text(after, comp, layer, uid));
    }
    analysis_key_matches(before, after, comp, layer, uid, saved, key)
}

//! Sequence geometry shared by every edit: the lanes a clip occupies, link groups, the source span
//! a clip can reach, the frame grid and [`with_seq`], which runs an edit on a sequence's comp.

use std::collections::{HashMap, HashSet};

use effectcraft_project::edit_sequence::{self, EditLayout};
use effectcraft_project::{Comp, FootageKind, ItemId, ItemKind, Layer, LayerId, LayerSource, Project};
use effectcraft_time::{FrameRate, Tick};

use crate::EditError;

/// Store virtual lanes of every non-FX layer, then run `f` on the comp, then normalise.
/// `settle`: the end of a gesture (or a one-shot command): transitions whose overlap is gone are
/// cleared. Drag steps pass false so a clip passing over its partner keeps its transition.
pub fn with_seq<T, E: From<EditError>>(
    proj: &mut Project,
    cid: ItemId,
    settle: bool,
    f: impl FnOnce(&Project, &mut Comp, &mut u64) -> Result<T, E>,
) -> Result<T, E> {
    with_seq_in(proj, cid, settle, true, f)
}

/// [`with_seq`] that never shortens the sequence to its content: for a command that
/// made a layer at the sequence's full length (New Solid, Add Title) and places it in `f`.
pub fn with_seq_keep_length<T, E: From<EditError>>(
    proj: &mut Project,
    cid: ItemId,
    settle: bool,
    f: impl FnOnce(&Project, &mut Comp, &mut u64) -> Result<T, E>,
) -> Result<T, E> {
    with_seq_in(proj, cid, settle, false, f)
}

fn with_seq_in<T, E: From<EditError>>(
    proj: &mut Project,
    cid: ItemId,
    settle: bool,
    shrink: bool,
    f: impl FnOnce(&Project, &mut Comp, &mut u64) -> Result<T, E>,
) -> Result<T, E> {
    let snap = proj.clone();
    let mut next = proj.next_id;
    let comp = proj.comp_mut(cid).ok_or(EditError::NoComp)?;
    // A sequence that ended where its content did follows the content's end. Read
    // before `persist` gives every layer clip meta: a layer a command just made at the full length
    // (a New Solid, before it is placed) isn't content yet.
    // Decided once per gesture (at its first step), so a drag that takes the last
    // clip to the sequence's end and back doesn't cut the tail on the way back.
    let follows = shrink && comp.edit.as_ref().and_then(|e| e.gesture_follows.0).unwrap_or_else(|| follows_content(comp));
    let ids: Vec<LayerId> = comp.layers.iter().map(|l| l.id).collect();
    edit_sequence::persist(&snap, comp, &ids);
    if let Some(e) = comp.edit.as_mut() {
        e.gesture_follows.0 = (shrink && !settle).then_some(follows);
    }
    let outs: HashMap<LayerId, Tick> = comp.layers.iter().map(|l| (l.id, l.out_point)).collect();
    let r = f(&snap, comp, &mut next)?;
    if settle {
        edit_sequence::drop_lost_transitions(comp);
    }
    edit_sequence::normalise(comp);
    grow_for_edit(comp, &outs);
    if follows {
        shrink_to_content(comp);
    }
    proj.next_id = next;
    Ok(r)
}

/// Chunk E review: `edit_sequence::grow` for the clips this edit made or moved later
/// (`outs`: every layer's out point before it). A layer that already ran past the end, common
/// in a composition converted from Layer view, no longer lengthens the composition (and its
/// render) on the first Edit-view command, even Add Track. Split pieces end where a layer did,
/// so they don't count either.
fn grow_for_edit(comp: &mut Comp, outs: &HashMap<LayerId, Tick>) {
    let grew = |l: &Layer| match outs.get(&l.id) {
        Some(o) => l.out_point > *o,
        None => !outs.values().any(|o| *o == l.out_point),
    };
    let end = comp.layers.iter().filter(|l| l.clip.is_some() && grew(l)).map(|l| l.out_point).max().unwrap_or(Tick::ZERO);
    if end > comp.duration {
        if comp.work_area.1 >= comp.duration {
            comp.work_area.1 = end;
        }
        comp.duration = end;
    }
}

/// Where the clips end (buses span the sequence and don't count); zero without any.
fn content_end(comp: &Comp) -> Tick {
    comp.layers.iter().filter(|l| l.clip.is_some() && !edit_sequence::is_bus(l)).map(|l| l.out_point).max().unwrap_or(Tick::ZERO)
}

/// Whether the sequence ends exactly where its clips do and its length wasn't set by
/// hand (`EditLayout::length_by_hand`): then an edit that moves the content's end moves its own.
/// A tail added on purpose (the length is longer than the content) stays.
fn follows_content(comp: &Comp) -> bool {
    let end = content_end(comp);
    end > Tick::ZERO && end == comp.duration && !comp.edit.as_ref().is_some_and(|e| e.length_by_hand)
}

/// [`follows_content`]'s shrink: the sequence ends at its last clip (not before a
/// frame, and never when the edit left no clip), and a work area that ran to the old end follows.
fn shrink_to_content(comp: &mut Comp) {
    let end = content_end(comp).max(comp.frame_rate.frame_duration());
    if content_end(comp) == Tick::ZERO || end >= comp.duration {
        return;
    }
    if comp.work_area.1 >= comp.duration {
        comp.work_area.1 = end;
    }
    comp.work_area.1 = comp.work_area.1.min(end);
    comp.work_area.0 = comp.work_area.0.min(end - comp.frame_rate.frame_duration()).max(Tick::ZERO);
    comp.duration = end;
}

/// The (audio?, lane) pairs a clip occupies.
pub fn lanes(l: &Layer) -> Vec<(bool, u16)> {
    let Some(c) = &l.clip else { return vec![] };
    c.video.map(|v| (false, v)).into_iter().chain(c.audio.map(|a| (true, a))).collect()
}

pub fn link_of(l: &Layer) -> Option<u64> {
    l.clip.as_ref().and_then(|c| c.link)
}

/// The lane change (least, most) every clip of `ids` can take on its video (or
/// audio) track, tracks 1 to 65; unbounded when none has one.
pub fn lane_room(comp: &Comp, ids: &[LayerId], audio: bool) -> (i64, i64) {
    // A caption clip stays on its lane (the sync puts it back), so a
    // selection holding one keeps its video lanes; time moves still work.
    if !audio && has_caption(comp, ids) {
        return (0, 0);
    }
    let ls: Vec<i64> = ids.iter().filter_map(|id| comp.layer(*id)).filter_map(|l| l.clip.as_ref()?.lane(audio)).map(i64::from).collect();
    match (ls.iter().min(), ls.iter().max()) {
        (Some(lo), Some(hi)) => ((-lo).min(0), (64 - hi).max(0)),
        _ => (i64::MIN, i64::MAX),
    }
}

/// Whether one of `ids` is a caption layer.
pub fn has_caption(comp: &Comp, ids: &[LayerId]) -> bool {
    ids.iter().filter_map(|id| comp.layer(*id)).any(|l| l.caption.is_some())
}

/// The name of video (or audio) track `lane` when it is locked.
pub fn locked_track(edit: &EditLayout, audio: bool, lane: Option<u16>) -> Option<String> {
    let lane = lane?;
    let t = edit.tracks(audio).get(lane as usize).filter(|t| t.locked)?;
    Some(if t.name.is_empty() { format!("{}{}", if audio { "A" } else { "V" }, u32::from(lane) + 1) } else { t.name.clone() })
}

/// `ids` plus every layer sharing a link with one of them.
pub fn expand_links(comp: &Comp, ids: &[LayerId]) -> Vec<LayerId> {
    let links: HashSet<u64> = ids.iter().filter_map(|id| comp.layer(*id)).filter_map(link_of).collect();
    let mut out: Vec<LayerId> = ids.to_vec();
    for l in &comp.layers {
        if link_of(l).is_some_and(|k| links.contains(&k)) && !out.contains(&l.id) {
            out.push(l.id);
        }
    }
    out
}

/// The source's span in comp time `[lo, hi]` (infinite for stills, solids, text, time-remapped
/// layers…).
pub fn source_span(p: &Project, l: &Layer) -> (Tick, Tick) {
    if l.props.get("timeRemap").is_some() {
        return (Tick::MIN, Tick::MAX);
    }
    let dur = match &l.source {
        LayerSource::Footage { item } => match p.item(*item).map(|i| &i.kind) {
            Some(ItemKind::Footage(f)) if f.kind != FootageKind::Still => Some(Tick(f.play_duration().0.saturating_mul(f.loop_count.max(1) as i64))),
            _ => None,
        },
        LayerSource::Comp { item } => p.comp(*item).map(|c| c.duration),
        _ => None,
    };
    match dur {
        Some(d) => {
            let (a, b) = (l.comp_time(Tick::ZERO), l.comp_time(d));
            (a.min(b), a.max(b))
        }
        None => (Tick::MIN, Tick::MAX),
    }
}

pub fn shift_layer(l: &mut Layer, d: Tick) {
    l.start_time += d;
    l.in_point += d;
    l.out_point += d;
}

/// `t` moved up to the next frame boundary (unchanged on one).
pub fn ceil_frame(fr: FrameRate, t: Tick) -> Tick {
    if fr.snap(t) == t { t } else { fr.tick_of(fr.frame_at(t).saturating_add(1)) }
}

/// A source span ([`source_span`]) with its ends moved inward onto the frame grid,
/// so an edge clamped to the source's end stays on a frame (23.976 footage in a 30 fps sequence
/// ends between frames). The infinite ends of stills and solids stay.
///
/// An end within [`GRID_SLACK`] of a frame counts as on it (a speed-changed
/// clip's source end, computed in floating point, fell a tick short of its frame, so a trim
/// stopped a whole frame before the out point Speed / Duration gave it).
pub fn grid_span(fr: FrameRate, (lo, hi): (Tick, Tick)) -> (Tick, Tick) {
    let lo = if lo == Tick::MIN { lo } else { ceil_frame(fr, lo - GRID_SLACK) };
    let hi = if hi == Tick::MAX { hi } else { fr.snap(hi + GRID_SLACK) };
    (lo, hi)
}

/// Rounding noise in a source end (about 4 ns).
const GRID_SLACK: Tick = Tick(1_000);

/// The span a clip's edges can reach in its source: [`source_span`] on the
/// frame grid ([`grid_span`]). A reversed clip's is a frame later: Time-Reverse shows the source's
/// last frame at the frame starting just after `comp_time(duration)` and its first at the frame
/// starting at `comp_time(0)`, so a slip or trim went a frame past the source's end and stopped a
/// frame short of its start.
pub fn frame_span(fr: FrameRate, p: &Project, l: &Layer) -> (Tick, Tick) {
    let (lo, hi) = source_span(p, l);
    if l.stretch < 0.0 && lo != Tick::MIN && hi != Tick::MAX {
        let next = fr.tick_of(fr.frame_at(lo + GRID_SLACK).saturating_add(1));
        return grid_span(fr, (next, hi + fr.frame_duration()));
    }
    grid_span(fr, (lo, hi))
}

pub fn overlaps(a: &Layer, b: &Layer) -> bool {
    a.in_point < b.out_point && b.in_point < a.out_point
}

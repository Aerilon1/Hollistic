//! Layer view ↔ Edit view consistency. Edits made to a sequence outside the Edit
//! view follow the clip rules:
//!
//! - Layer ▸ Pre-compose takes the selection's linked parts along, spans the selection's time,
//!   makes the new layer a clip on the first clip's tracks and the moved clips a sequence of
//!   their own (their track overrides given back); moved captioned clips keep feeding the
//!   comp's captions (`Captions::nested`).
//! - Layer-view trims, moves (`layer.timing`, Alt+Page Up / Down, Move In / Out Point) and Time
//!   Stretch that run a clip onto the next one on its track ripple it (ripple on) or stop there
//!   (ripple off), as `clip.stretch` does.
//! - Keyframe Assistant ▸ Sequence Layers keeps a clip's hand-made Opacity keys outside its
//!   new ramps.
//!
//! New layers and stack reorders are `edit_sequence::sync`'s (they need no command hook).

use std::collections::HashSet;

use effectcraft_keyframe::Keyframe;
use effectcraft_project::edit_sequence::{self, BarKind, ClipMeta, RippleMode};
use effectcraft_project::{Comp, ItemId, Layer, LayerId, LayerSource, Project};
use effectcraft_time::Tick;

use super::bad;
use super::edit_tracks::{Edge, expand_links, fit_retimed, lanes, left_behind, left_behind_error, locked_hit, ripple_shift, unlocked, with_seq};
use crate::{EngineError, Result};

// ---------------------------------------------------------------- Pre-compose

/// The layers Pre-compose ("Move all attributes") nests, and whether the new comp spans them
/// (`adjustDuration`): in a sequence, the selection plus its linked parts (detached sound, a
/// group), always spanning their time.
pub(super) fn precompose_selection(comp: &Comp, ids: Vec<LayerId>, adjust: bool) -> (Vec<LayerId>, bool) {
    if comp.edit.is_none() {
        return (ids, adjust);
    }
    (expand_links(comp, &ids), true)
}

/// After Pre-compose moved `ids` of `outer` (the comp before the edit) into comp `inner` and put
/// precomp layer `lid` in their place in comp `cid`. In a sequence: the moved clips get their
/// own switches back (no track of theirs is hidden, muted or locked any more) and `inner` becomes
/// a sequence with their tracks ([`edit_sequence::nested_layout`]); `lid` becomes a clip on the
/// video and audio tracks of the earliest moved clip (the nearest free ones above when its time is
/// taken), and the stack follows the lanes. In a captioned comp, `lid` keeps feeding the captions
/// with the moved footage's words.
pub(super) fn after_precompose(proj: &mut Project, cid: ItemId, inner: ItemId, lid: LayerId, outer: &Comp, ids: &[LayerId]) -> Result<()> {
    nest_captions(proj, cid, lid, outer, ids)?;
    let Some(edit) = outer.edit.as_ref() else { return Ok(()) };
    // The lanes the moved clips showed on (stored, or virtual for layers never edited as clips).
    let lay = edit_sequence::layout(proj, outer);
    let mut moved: Vec<(usize, &Layer)> = outer.layers.iter().enumerate().filter(|(_, l)| ids.contains(&l.id)).collect();
    moved.sort_by_key(|(i, l)| (l.in_point, *i));
    let video = moved.iter().find_map(|(_, l)| lay.bar(l.id, BarKind::Video).map(|b| b.lane));
    let audio = moved.iter().find_map(|(_, l)| lay.bar(l.id, BarKind::Audio).map(|b| b.lane));
    {
        let ic = proj.comp_mut(inner).ok_or(EngineError::NoComp)?;
        for l in &mut ic.layers {
            edit_sequence::restore_own_switches(l);
        }
        ic.edit = Some(edit_sequence::nested_layout(edit, &ic.layers.to_vec())); // `Layers` is no slice
    }
    let c = proj.comp_mut(cid).ok_or(EngineError::NoComp)?;
    let Some((a, b)) = c.layer(lid).map(|l| (l.in_point, l.out_point)) else { return Ok(()) };
    let video = video.map(|v| edit_sequence::free_lane_from(c, false, v, a, b, lid));
    let audio = audio.map(|v| edit_sequence::free_lane_from(c, true, v, a, b, lid));
    if video.is_none() && audio.is_none() {
        return Ok(());
    }
    if let Some(e) = c.edit.as_mut() {
        for (aud, v) in [(false, video), (true, audio)] {
            if let Some(v) = v {
                e.ensure(aud, v);
            }
        }
    }
    if let Some(l) = c.layer_mut(lid) {
        l.clip = Some(ClipMeta { video, audio, ..ClipMeta::default() });
    }
    edit_sequence::normalise(c);
    Ok(())
}

/// W15: Pre-compose (either mode) put footage `ids` of captioned comp `outer` (the comp before
/// the edit) inside precomp layer `lid` of comp `cid`: the captions keep reading their words
/// through it (`Captions::nested`) instead of losing every caption of those clips.
pub(super) fn nest_captions(proj: &mut Project, cid: ItemId, lid: LayerId, outer: &Comp, ids: &[LayerId]) -> Result<()> {
    let captioned = outer.captions.as_ref().is_some_and(|c| !c.tracks.is_empty())
        && ids.iter().filter_map(|id| outer.layer(*id)).any(|l| l.caption.is_none() && matches!(l.source, LayerSource::Footage { .. }));
    if captioned
        && let Some(caps) = proj.comp_mut(cid).ok_or(EngineError::NoComp)?.captions.as_mut()
        && !caps.nested.contains(&lid)
    {
        caps.nested.push(lid);
    }
    Ok(())
}

// ---------------------------------------------------------------- trims, moves, stretches

/// Each of `ids`' (start, in, out) before a Layer-view timing edit of comp `comp` (nothing when
/// it isn't a sequence).
pub(super) fn spans(comp: &Comp, ids: &[LayerId]) -> Vec<(LayerId, Tick, Tick, Tick)> {
    if comp.edit.is_none() {
        return vec![];
    }
    comp.layers.iter().filter(|l| ids.contains(&l.id)).map(|l| (l.id, l.start_time, l.in_point, l.out_point)).collect()
}

/// Whether clip `id` (spanning `[a0, b0)` before the edit) now runs onto a clip on one of its
/// tracks that it didn't overlap before (`group`: the layers the edit changed, which move
/// together).
fn ran_onto(c: &Comp, id: LayerId, a0: Tick, b0: Tick, group: &HashSet<LayerId>) -> bool {
    let Some(l) = c.layer(id).filter(|l| l.clip.is_some() && l.caption.is_none() && !edit_sequence::is_fx(l)) else { return false };
    let ln = lanes(l);
    c.layers.iter().any(|o| {
        !group.contains(&o.id)
            && o.clip.is_some()
            && !edit_sequence::is_fx(o)
            && lanes(o).iter().any(|k| ln.contains(k))
            && edit_sequence::clashes(l, o)
            && !(o.in_point < b0 && a0 < o.out_point)
    })
}

/// A Layer-view `layer.timing` edit of a sequence's clips (`before`: [`spans`]): a trim or a
/// move that ran a clip onto the next (or previous) clip on its track follows the clip rules.
/// Trims go through [`fit_retimed`] (the out point ripples the clips after it with ripple on,
/// stops at the next clip with it off; the in point stops at the clip before it); moves later
/// push the clips they ran onto (ripple on) or stop at them, moves earlier stop at the clip
/// before. Nothing happens unless a clip ran onto another (the Layer view's stack stays as it is).
///
/// `drag` (a step of a drag, not its drop): with ripple off a move is not stopped
/// at the next clip, so a drag can pass a neighbour; [`fit_drop`] resolves it at the drop.
pub(super) fn fit_timing(proj: &mut Project, cid: ItemId, before: &[(LayerId, Tick, Tick, Tick)], drag: bool) -> Result<()> {
    if before.is_empty() {
        return Ok(());
    }
    let group: HashSet<LayerId> = before.iter().map(|b| b.0).collect();
    let (trims, moves) = {
        let c = proj.comp(cid).ok_or(EngineError::NoComp)?;
        if c.edit.is_none() {
            return Ok(());
        }
        let mut trims: Vec<(LayerId, Tick, Tick)> = vec![];
        let mut moves: Vec<(LayerId, Tick, Tick, Tick)> = vec![];
        for &(id, st, a, b) in before {
            let Some(l) = c.layer(id) else { continue };
            let d = l.in_point - a;
            if l.start_time - st == d && l.out_point - b == d {
                if d != Tick::ZERO {
                    moves.push((id, a, b, d));
                }
            } else if (l.in_point, l.out_point) != (a, b) {
                trims.push((id, a, b));
            }
        }
        let trims = if trims.iter().any(|&(id, a, b)| ran_onto(c, id, a, b, &group)) { trims } else { vec![] };
        let moves = if moves.iter().any(|&(id, a, b, _)| ran_onto(c, id, a, b, &group)) { moves } else { vec![] };
        let moves = if drag && c.edit.as_ref().is_some_and(|e| e.ripple == RippleMode::Off) { vec![] } else { moves };
        (trims, moves)
    };
    if !trims.is_empty() {
        fit_retimed(proj, cid, &trims)?;
    }
    if !moves.is_empty() {
        fit_moves(proj, cid, &moves, &group)?;
    }
    Ok(())
}

/// Layer-view Time Stretch of a sequence's clips (`before`: each one's in and out point): a clip
/// it ran onto the next clip on its track follows [`fit_retimed`] (ripple, or a stop there).
pub(super) fn fit_stretch(proj: &mut Project, cid: ItemId, before: &[(LayerId, Tick, Tick)]) -> Result<()> {
    let group: HashSet<LayerId> = before.iter().map(|b| b.0).collect();
    let ran = proj.comp(cid).is_some_and(|c| c.edit.is_some() && before.iter().any(|&(id, a, b)| ran_onto(c, id, a, b, &group)));
    if ran { fit_retimed(proj, cid, before) } else { Ok(()) }
}

/// How far the clips `ids` of a Layer-view drag, dropped overlapping clips on their
/// tracks with ripple off, slide to leave them: the shift (all of them together) to the nearer edge
/// of what they overlap that clears every clip, later when equally near. `None`: nothing overlaps
/// (or ripple is on, or no shift clears them).
///
/// An overlap through a transition (a crossfade, [`edit_sequence::clashes`]) is
/// no overlap (the drop slid a crossfaded clip out of its transition, even after a drag of no
/// frames), and with no room next to what they overlap they go to the nearest edge of any clip on
/// their tracks that has room (they stayed stacked on the clips).
pub(super) fn drop_shift(c: &Comp, ids: &[LayerId]) -> Option<Tick> {
    if c.edit.as_ref().is_none_or(|e| e.ripple != RippleMode::Off) {
        return None;
    }
    let group: HashSet<LayerId> = ids.iter().copied().collect();
    let clip = |l: &Layer| l.clip.is_some() && !edit_sequence::is_fx(l);
    // Each dropped clip with the other clips on its tracks.
    let mine: Vec<(&Layer, Vec<&Layer>)> = ids
        .iter()
        .filter_map(|id| c.layer(*id))
        .filter(|l| clip(l) && l.caption.is_none())
        .map(|l| {
            let ln = lanes(l);
            (l, c.layers.iter().filter(|o| !group.contains(&o.id) && clip(o) && lanes(o).iter().any(|k| ln.contains(k))).collect())
        })
        .collect();
    let has_in = |l: &Layer| l.clip.as_ref().is_some_and(|m| m.transition_in.is_some());
    // `l` moved by `d` can't share a track with `o` (`clashes` on the moved span).
    let hit = |l: &Layer, o: &Layer, d: Tick| {
        let (a, b) = (l.in_point + d, l.out_point + d);
        let through = |e0: Tick, e1: Tick, l0: Tick, l1: Tick, later: &Layer| has_in(later) && e0 < l0 && e1 > l0 && e1 <= l1;
        a < o.out_point && o.in_point < b && !through(a, b, o.in_point, o.out_point, o) && !through(o.in_point, o.out_point, a, b, l)
    };
    if !mine.iter().any(|(l, near)| near.iter().any(|o| hit(l, o, Tick::ZERO))) {
        return None;
    }
    let mut candidates: Vec<Tick> = mine.iter().flat_map(|(l, near)| near.iter().flat_map(|o| [o.in_point - l.out_point, o.out_point - l.in_point])).collect();
    candidates.sort_by_key(|d| (d.0.abs(), d.0 < 0));
    candidates.into_iter().find(|&d| mine.iter().all(|(l, near)| l.in_point + d >= Tick::ZERO && !near.iter().any(|o| hit(l, o, d))))
}

/// The drop of a Layer-view drag (`layer.timing` with `resolve: true`): the clips
/// `ids` that overlap a clip on their tracks (ripple off) slide to the nearer edge ([`drop_shift`]),
/// as far as a drag step used to stop them. Ripple on pushed the clips at every step.
pub(super) fn fit_drop(proj: &mut Project, cid: ItemId, ids: &[LayerId]) -> Result<()> {
    with_seq(proj, cid, true, |_, c, _| {
        if let Some(d) = drop_shift(c, ids) {
            for l in c.layers.iter_mut().filter(|l| ids.contains(&l.id)) {
                l.start_time += d;
                l.in_point += d;
                l.out_point += d;
            }
        }
        Ok(())
    })
}

/// The moves of [`fit_timing`] (`moves`: id, in and out before, shift). like
/// [`fit_retimed`], a push that runs a clip onto a locked clip, or leaves a locked part of a pushed
/// clip's link group behind, is refused (the project stays as it was).
fn fit_moves(proj: &mut Project, cid: ItemId, moves: &[(LayerId, Tick, Tick, Tick)], group: &HashSet<LayerId>) -> Result<()> {
    with_seq(proj, cid, true, |_, c, _| {
        // The sequence before the moves, and once more with nothing locked (only with a locked
        // clip in it): to find a clip run onto a locked one, or a locked part left behind.
        let locked = c.layers.iter().any(|l| l.switches.locked);
        let mut free = locked.then(|| unlocked(c));
        let orig = locked.then(|| {
            let mut o = c.clone();
            for &(id, a, b, d) in moves {
                if let Some(l) = o.layer_mut(id) {
                    l.start_time -= d;
                    (l.in_point, l.out_point) = (a, b);
                }
            }
            o
        });
        shove_moves(c, moves, group);
        if let Some(u) = free.as_mut() {
            shove_moves(u, moves, group);
        }
        if let Some(orig) = orig {
            if let Some((name, _)) = locked_hit(&orig, c) {
                return Err(bad("layer.timing", format!("the locked clip `{name}` is in the way: unlock it first")));
            }
            if let Some(name) = free.and_then(|u| left_behind(&orig, c, || u)) {
                return Err(left_behind_error("layer.timing", &name));
            }
        }
        Ok(())
    })
}

/// [`fit_moves`]' shoves on `c` (the sequence with `moves` made): each moved clip stops where it
/// may, the clips it ran onto are pushed (ripple on).
fn shove_moves(c: &mut Comp, moves: &[(LayerId, Tick, Tick, Tick)], group: &HashSet<LayerId>) {
    let ripple = c.edit.as_ref().map(|e| e.ripple).unwrap_or_default();
    // How far each one may go (between 0 and its shift), and how far the clips it ran onto
    // are pushed.
    let mut room: Vec<(LayerId, Tick, Tick)> = vec![];
    let mut push = Tick::ZERO;
    let mut edges: Vec<Edge> = vec![];
    for &(id, a0, b0, d) in moves {
        let Some(l) = c.layer(id) else { continue };
        let mut allowed = d;
        if l.clip.is_some() && l.caption.is_none() && !edit_sequence::is_fx(l) {
            let ln = lanes(l);
            let hits: Vec<&Layer> = c
                .layers
                .iter()
                .filter(|o| {
                    !group.contains(&o.id)
                        && o.clip.is_some()
                        && !edit_sequence::is_fx(o)
                        && lanes(o).iter().any(|k| ln.contains(k))
                        && edit_sequence::clashes(l, o)
                        && !(o.in_point < b0 && a0 < o.out_point)
                })
                .collect();
            if d > Tick::ZERO {
                if let Some(first) = hits.iter().filter(|o| o.in_point >= b0).map(|o| o.in_point).min() {
                    if ripple == RippleMode::Off {
                        allowed = (first - b0).max(Tick::ZERO).min(d);
                    } else {
                        push = push.max(l.out_point - first);
                        edges.push(Edge { lanes: ln, t0: b0, after_in: a0 });
                    }
                }
            } else if let Some(last) = hits.iter().filter(|o| o.out_point <= a0).map(|o| o.out_point).max() {
                // Earlier: nothing ripples backwards; it stops at the clip before.
                allowed = Tick::ZERO - (a0 - last).max(Tick::ZERO).min(Tick::ZERO - d);
            }
        }
        room.push((id, d, allowed));
    }
    // One shift for every layer (Alt+Page Down, a drag): they keep their places to each other.
    let same = room.windows(2).all(|w| w[0].1 == w[1].1);
    let least = room.iter().map(|r| r.2).min_by_key(|x| x.0.abs());
    for &(id, d, allowed) in &room {
        let allowed = if same { least.unwrap_or(allowed) } else { allowed };
        let back = d - allowed;
        if back != Tick::ZERO
            && let Some(l) = c.layer_mut(id)
        {
            l.start_time -= back;
            l.in_point -= back;
            l.out_point -= back;
        }
    }
    if push > Tick::ZERO {
        ripple_shift(c, ripple, &edges, push, group);
    }
}

// ---------------------------------------------------------------- Sequence Layers

/// Keyframe Assistant ▸ Sequence Layers with a transition writes a layer's Opacity ramps over
/// its old keys. A sequence's clip (`seq`) keeps the keys made by hand outside the new ramps
/// (`ramps`, layer time): the bake only ever removes its own keys (`ClipMeta::baked`), so these
/// would be lost for good. Elsewhere every key goes, as in After Effects.
pub(super) fn clear_opacity(keys: &mut Vec<Keyframe>, seq: bool, ramps: [Option<(Tick, Tick)>; 2]) {
    if !seq {
        keys.clear();
        return;
    }
    keys.retain(|k| ramps.iter().flatten().all(|&(x, y)| k.time < x.min(y) || k.time > x.max(y)));
}

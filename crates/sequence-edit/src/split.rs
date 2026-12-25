//! Splitting and overlap resolution: [`split_at`], [`resolve`] (a mover overwrites or crossfades
//! what it lands on) and the link bookkeeping that goes with them.

use std::collections::{HashMap, HashSet};

use effectcraft_project::edit_sequence::{self, Transition, TransitionKind};
use effectcraft_project::{Comp, Layer, LayerId, TrackMatte};
use effectcraft_time::Tick;

use crate::seq::{lanes, link_of, overlaps};

/// Fresh ids for a copied layer (and its property uids). (A copy of the engine's `edit::reid`.)
pub fn reid(layer: &mut Layer, next: &mut u64) {
    layer.id = LayerId(*next);
    *next += 1;
    layer.props.reassign_uids(next);
    *next += 1;
}

/// Copied layers keep their parent and track matte: the copy of that layer when it was copied
/// too, else the layer itself when it is in `comp`, else none. `map`: (original, copy). (A copy of
/// the engine's `edit::relink_copies`.)
pub fn relink_copies(comp: &mut Comp, map: &[(LayerId, LayerId)]) {
    let present: Vec<LayerId> = comp.layers.iter().map(|l| l.id).collect();
    let link = |id: LayerId| map.iter().find(|(o, _)| *o == id).map(|(_, c)| *c).or(present.contains(&id).then_some(id));
    for l in comp.layers.iter_mut().filter(|l| map.iter().any(|(_, c)| *c == l.id)) {
        l.parent = l.parent.and_then(link);
        l.track_matte = l.track_matte.and_then(|m| link(m.layer).map(|layer| TrackMatte { layer, ..m }));
        l.switches.ai_protect = l.switches.ai_protect.and_then(link);
    }
}

/// Make room for `moved` clips on their lanes: an overlap at a clip edge shorter than half the
/// shorter clip becomes a crossfade (`crossfade`), anything else overwrites the other clip
/// (trimmed, split or removed). Locked clips are left alone.
pub fn resolve(comp: &mut Comp, moved: &HashSet<LayerId>, crossfade: bool, next: &mut u64) {
    let edit = comp.edit.clone().unwrap_or_default();
    let movers: Vec<Layer> = comp.layers.iter().filter(|l| moved.contains(&l.id)).cloned().collect();
    for m in &movers {
        // The mover may itself have been trimmed by an earlier mover; use its current span.
        let Some(m) = comp.layer(m.id).cloned() else { continue };
        let mlanes = lanes(&m);
        let mut i = 0;
        while i < comp.layers.len() {
            let o = &comp.layers[i];
            if moved.contains(&o.id) || o.switches.locked || !overlaps(&m, o) || !lanes(o).iter().any(|k| mlanes.contains(k)) {
                i += 1;
                continue;
            }
            let (oin, oout) = (o.in_point, o.out_point);
            let half = Tick((m.out_point - m.in_point).min(oout - oin).0 / 2);
            // A crossfade the user already has is kept even with Auto Crossfade off.
            let m_has = comp.layer(m.id).and_then(|l| l.clip.as_ref()).is_some_and(|c| c.transition_in.is_some());
            let o_has = comp.layers[i].clip.as_ref().is_some_and(|c| c.transition_in.is_some());
            let head_over_tail = oin < m.in_point && oout <= m.out_point && oout - m.in_point <= half;
            let tail_over_head = m.in_point < oin && m.out_point <= oout && m.out_point - oin <= half;
            if crossfade && ((head_over_tail && m_has) || (tail_over_head && o_has)) {
                i += 1;
                continue;
            }
            // Adjustment clips take no transition: one dropped over another trims it.
            if crossfade && edit.auto_crossfade && !edit_sequence::is_adjustment_clip(&m) && !edit_sequence::is_adjustment_clip(&comp.layers[i]) {
                // The mover's head over the other's tail, or its tail over the other's head.
                if oin < m.in_point && oout <= m.out_point && oout - m.in_point <= half {
                    if let Some(c) = comp.layer_mut(m.id).and_then(|l| l.clip.as_mut())
                        && c.transition_in.is_none()
                    {
                        c.transition_in = Some(Transition { kind: TransitionKind::Dissolve, curve: edit.default_fade_curve, ..Default::default() });
                        c.fade_in = None;
                    }
                    i += 1;
                    continue;
                }
                if m.in_point < oin && m.out_point <= oout && m.out_point - oin <= half {
                    if let Some(c) = comp.layers[i].clip.as_mut()
                        && c.transition_in.is_none()
                    {
                        c.transition_in = Some(Transition { kind: TransitionKind::Dissolve, curve: edit.default_fade_curve, ..Default::default() });
                        c.fade_in = None;
                    }
                    i += 1;
                    continue;
                }
            }
            // Only part of a joined clip is under the mover (a still over its picture): its other
            // part is detached first and stays whole.
            let olanes = lanes(&comp.layers[i]);
            if olanes.iter().any(|k| !mlanes.contains(k)) && olanes.len() > 1 {
                let link = *next;
                *next += 1;
                let group = link_of(&comp.layers[i]);
                let mut keep = comp.layers[i].clone();
                reid(&mut keep, next);
                let covered_audio = mlanes.iter().any(|k| k.0 && olanes.contains(k));
                // `keep` gets the uncovered part; the original keeps the covered one.
                split_part(&mut keep, !covered_audio, link);
                split_part(&mut comp.layers[i], covered_audio, link);
                comp.layers.insert(i + 1, keep);
                if let Some(k) = group {
                    regroup(comp, k, link);
                }
            }
            if oin >= m.in_point && oout <= m.out_point {
                comp.layers.remove(i);
                continue;
            }
            if oin < m.in_point && oout > m.out_point {
                let mut tail = comp.layers[i].clone();
                reid(&mut tail, next);
                tail.in_point = m.out_point;
                if let Some(c) = tail.clip.as_mut() {
                    c.fade_in = None;
                    c.transition_in = None;
                    c.anim_in = None; // Hollistic (In / Out animations): the In stays at the head's start
                }
                let head = &mut comp.layers[i];
                head.out_point = m.in_point;
                if let Some(c) = head.clip.as_mut() {
                    c.fade_out = None;
                    c.anim_out = None; // Hollistic (In / Out animations): the Out goes with the tail
                }
                comp.layers.insert(i + 1, tail);
                i += 2;
                continue;
            }
            if oin < m.in_point {
                comp.layers[i].out_point = m.in_point;
            } else {
                comp.layers[i].in_point = m.out_point;
            }
            i += 1;
        }
    }
}

/// The clips of link group `from` join `to`. A joined clip split into its picture and
/// sound stays in its group this way: the new part can't carry the old id, which the sequence
/// sync gives a pasted copy's new layers a group of their own for (`fix_links`).
pub fn regroup(comp: &mut Comp, from: u64, to: u64) {
    for m in comp.layers.iter_mut().filter_map(|l| l.clip.as_mut()) {
        if m.link == Some(from) {
            m.link = Some(to);
        }
    }
}

/// Whether `t` falls inside the overlap of a transition one of `ids` takes part in
/// (a cut there leaves the pieces after it without the transition). its start
/// counts (a cut exactly there dropped the transition and stacked the outgoing tail under the
/// incoming clip); its end doesn't.
pub fn inside_transition(comp: &Comp, ids: &[LayerId], t: Tick) -> bool {
    cuts_transition(comp, ids, t, true)
}

/// [`inside_transition`], where a cut exactly at the transition's start counts only
/// with `at_start` (Lift / Extract Work Area remove the pieces after their start, transition
/// included, so nothing is left under the incoming clip there).
pub fn cuts_transition(comp: &Comp, ids: &[LayerId], t: Tick, at_start: bool) -> bool {
    comp.layers.iter().enumerate().filter(|(_, l)| l.clip.as_ref().is_some_and(|c| c.transition_in.is_some())).any(|(i, b)| {
        [false, true].into_iter().any(|audio| {
            edit_sequence::partner(comp, i, audio).and_then(|j| comp.layers.get(j)).is_some_and(|a| {
                (ids.contains(&b.id) || ids.contains(&a.id)) && (t > b.in_point || (at_start && t == b.in_point)) && t < a.out_point.min(b.out_point)
            })
        })
    })
}

/// Keep only the sound (`audio`) or only the picture of a joined clip, linked as `link`.
fn split_part(l: &mut Layer, audio: bool, link: u64) {
    if audio {
        l.switches.video = false;
    } else {
        l.switches.audio = false;
    }
    if let Some(m) = l.clip.as_mut() {
        if audio {
            m.video = None;
            m.own_video = None;
        } else {
            m.audio = None;
            m.own_audio = None;
        }
        m.link = Some(link);
        for f in [&mut m.fade_in, &mut m.fade_out].into_iter().flatten() {
            if audio {
                f.video = false;
            } else {
                f.audio = false;
            }
        }
    }
}

/// Split `ids` at `t`; the tails are new layers (returned). Tails lose the head's fade in and
/// transition; heads lose their fade out. Hollistic: and the In / Out animations the same way.
///
/// Chunk E review: a tail's track matte, parent and AI protect mask are the tail of
/// that layer when it was split too (`relink_copies`): the head ends at `t`, and a matte
/// layer that isn't active hides everything it mattes (splitting a converted composition's
/// footage and its matte made the footage vanish after the cut).
pub fn split_at(comp: &mut Comp, ids: &[LayerId], t: Tick, next: &mut u64) -> Vec<LayerId> {
    let mut created = vec![];
    let mut map = vec![];
    for id in ids {
        let Some(i) = comp.layers.iter().position(|l| l.id == *id) else { continue };
        let l = &comp.layers[i];
        // Never a bus (it spans the sequence; a tail was an inert duplicate).
        if !(t > l.in_point && t < l.out_point) || edit_sequence::is_bus(l) {
            continue;
        }
        let mut tail = l.clone();
        reid(&mut tail, next);
        tail.in_point = t;
        if let Some(c) = tail.clip.as_mut() {
            c.fade_in = None;
            c.transition_in = None;
            c.anim_in = None; // Hollistic (In / Out animations): the In stays on the head
        }
        let head = &mut comp.layers[i];
        head.out_point = t;
        if let Some(c) = head.clip.as_mut() {
            c.fade_out = None;
            c.anim_out = None; // Hollistic (In / Out animations): the Out goes with the tail
        }
        created.push(tail.id);
        map.push((*id, tail.id));
        comp.layers.insert(i, tail);
    }
    relink_copies(comp, &map);
    created
}

/// The `tails` of a split (from [`split_at`]) linked among themselves, not to
/// their heads: an insert's ripple moved a tail's whole group, its head included, onto the
/// inserted clip.
pub fn relink_tails(comp: &mut Comp, tails: &[LayerId], next: &mut u64) {
    let mut fresh: HashMap<u64, u64> = HashMap::new();
    for l in comp.layers.iter_mut().filter(|l| tails.contains(&l.id)) {
        if let Some(m) = l.clip.as_mut()
            && let Some(k) = m.link
        {
            m.link = Some(*fresh.entry(k).or_insert_with(|| {
                *next += 1;
                *next - 1
            }));
        }
    }
}

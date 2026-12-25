//! Inserts: what an insert at a time splits and pushes, and the refusals when a locked clip is in
//! the way ([`insert_push`], [`insert_refusal`]).

use std::collections::HashSet;

use effectcraft_project::edit_sequence::RippleMode;
use effectcraft_project::{Comp, Layer, LayerId};
use effectcraft_time::Tick;

use crate::locked::{left_behind_by, locked_hit};
use crate::ripple::{Edge, ripple_shift};
use crate::seq::{expand_links, lanes};
use crate::split::{relink_tails, split_at};

/// The name of a locked clip an insert of `dur` at `t` on the tracks `mine` would run
/// onto: the inserted clips land on it, or a clip the insert pushes right (on `mine`, or on every
/// track with ripple All) runs into it, since locked clips stay where they are. Insert and Paste
/// Insert refuse then instead of overlapping it. A locked track's clips all stay, so nothing runs
/// onto them.
pub fn insert_hits_locked(comp: &Comp, mode: RippleMode, mine: &[(bool, u16)], t: Tick, dur: Tick) -> Option<String> {
    for o in comp.layers.iter().filter(|o| o.switches.locked && o.out_point > t) {
        for k in lanes(o) {
            let lands = mine.contains(&k) && o.in_point < t + dur;
            let pushed = (mode == RippleMode::All || mine.contains(&k))
                && comp.layers.iter().any(|m| {
                    !m.switches.locked
                        && m.caption.is_none()
                        && m.out_point > t
                        && m.in_point < o.in_point
                        && m.out_point + dur > o.in_point
                        && lanes(m).contains(&k)
                });
            if lands || pushed {
                return Some(o.name.clone());
            }
        }
    }
    None
}

/// What an insert at `t` on the tracks `mine` splits: the unlocked clips crossing `t`
/// there (on every track with ripple All) and their linked parts that cross `t` too, with the
/// tracks the insert then ripples (`mine` and those parts' tracks, so the tails move together). A
/// picture-only insert through a clip with detached sound split the picture alone and pushed its
/// tail away from the sound; a joined clip splits on both tracks.
pub fn insert_crossing(comp: &Comp, mode: RippleMode, mine: &[(bool, u16)], t: Tick) -> (Vec<LayerId>, Vec<(bool, u16)>) {
    let crosses = |o: &Layer| o.in_point < t && o.out_point > t;
    let direct: Vec<LayerId> = comp
        .layers
        .iter()
        .filter(|o| !o.switches.locked && crosses(o) && (mode == RippleMode::All || lanes(o).iter().any(|k| mine.contains(k))))
        .map(|o| o.id)
        .collect();
    let parts: Vec<&Layer> = expand_links(comp, &direct).into_iter().filter_map(|id| comp.layer(id)).filter(|o| crosses(o)).collect();
    let mut edge = mine.to_vec();
    for k in parts.iter().flat_map(|o| lanes(o)) {
        if !edge.contains(&k) {
            edge.push(k);
        }
    }
    (parts.iter().filter(|o| !o.switches.locked).map(|o| o.id).collect(), edge)
}

/// The unlocked linked parts of the clips an insert at `t` splits
/// (`crossing`, from [`insert_crossing`]) that start at or after `t` (an L-cut's sound): they
/// belong to the tails, so they are relinked with them ([`relink_tails`]) and move with them. They
/// stayed linked to the heads, and where their track doesn't ripple, where they were: the tail
/// played early sound.
pub fn insert_followers(comp: &Comp, crossing: &[LayerId], t: Tick) -> Vec<LayerId> {
    expand_links(comp, crossing)
        .into_iter()
        .filter(|id| !crossing.contains(id) && comp.layer(*id).is_some_and(|o| !o.switches.locked && o.in_point >= t))
        .collect()
}

/// The name of a locked clip that new clips (`spans`: their tracks, in and out
/// points) would land on. An overwrite refuses then: it leaves locked clips alone, so both stayed
/// stacked on the track.
pub fn lands_on_locked(comp: &Comp, spans: &[(Vec<(bool, u16)>, Tick, Tick)]) -> Option<String> {
    comp.layers
        .iter()
        .filter(|o| o.switches.locked)
        .find(|o| spans.iter().any(|(ln, a, b)| o.in_point < *b && *a < o.out_point && lanes(o).iter().any(|k| ln.contains(k))))
        .map(|o| o.name.clone())
}

/// An insert's split and ripple of the clips already there, before the inserted clips go in: what
/// crosses `t` on the tracks `mine` (and its linked parts) splits, the linked parts after `t` join
/// the tails, and everything after moves `dur` later (`skip` stays). Shared by Insert, Paste
/// Insert and New ▸ … with ripple on, and by [`insert_refusal`]'s copies.
pub fn insert_push(c: &mut Comp, ripple: RippleMode, mine: &[(bool, u16)], t: Tick, dur: Tick, skip: &HashSet<LayerId>, next: &mut u64) {
    let (crossing, edge_lanes) = insert_crossing(c, ripple, mine, t);
    let mode = if ripple == RippleMode::All { RippleMode::All } else { RippleMode::Track };
    let after = insert_followers(c, &crossing, t);
    let mut tails = split_at(c, &crossing, t, next);
    tails.extend(after);
    relink_tails(c, &tails, next);
    ripple_shift(c, mode, &[Edge { lanes: edge_lanes, t0: t, after_in: Tick::MAX }], dur, skip);
}

/// Why an insert ([`insert_push`]) is refused once [`insert_hits_locked`] let it through: a clip it
/// pushes (a linked part on a track that doesn't ripple, or what that part pushes) runs onto a
/// locked clip, or it leaves a locked part of a group behind (an L-cut's locked sound after the
/// insert point) while the rest moves on. Tried on a copy, only with a locked clip in the sequence.
pub fn insert_refusal(c: &Comp, ripple: RippleMode, mine: &[(bool, u16)], t: Tick, dur: Tick, skip: &HashSet<LayerId>, next: u64) -> Option<String> {
    if !c.layers.iter().any(|l| l.switches.locked) {
        return None;
    }
    let (mut a, mut n) = (c.clone(), next);
    insert_push(&mut a, ripple, mine, t, dur, skip, &mut n);
    if let Some((name, _)) = locked_hit(c, &a) {
        return Some(format!("the locked clip `{name}` is in the way"));
    }
    let mut n = next;
    left_behind_by(c, &a, |u| insert_push(u, ripple, mine, t, dur, skip, &mut n))
        .map(|name| format!("the locked clip `{name}` is linked to a clip the insert moves"))
}

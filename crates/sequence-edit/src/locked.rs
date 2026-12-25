//! Locked clips: the overlap an edit would make with one ([`locked_hit`], [`clear_of_locked`]) and
//! the link groups an edit would leave a locked part of behind ([`left_behind`]).

use std::collections::{HashMap, HashSet};

use effectcraft_project::{Comp, Layer, LayerId};
use effectcraft_time::Tick;

use crate::seq::{expand_links, lanes, link_of, overlaps};
use crate::{EditError, bad};

/// The overlap with a locked clip an edit made: in `after` (`before` with the edit
/// made; locked clips stay put) a clip overlaps a locked clip on a track they share, and more than
/// it did in `before`. The locked clip's name, and how much less the edit has to move for none:
/// a clip whose out point moved later onto the locked clip, the part past its start; one whose in
/// point moved earlier onto it, the part before its end. `None` for an overlap less movement
/// can't undo (a track change onto it). The worst overlap wins.
pub fn locked_hit(before: &Comp, after: &Comp) -> Option<(String, Option<Tick>)> {
    let locked: Vec<&Layer> = before.layers.iter().filter(|o| o.switches.locked).collect();
    let mut worst: Option<(String, Option<Tick>)> = None;
    if locked.is_empty() {
        return None;
    }
    // One lookup per clip (`before.layer` per clip made every drag step
    // quadratic in the sequence's length).
    let by_id: HashMap<LayerId, &Layer> = before.layers.iter().map(|l| (l.id, l)).collect();
    let track = |l: &Layer| l.clip.as_ref().map(|m| (m.video, m.audio));
    for a in after.layers.iter().filter(|a| !a.switches.locked) {
        let Some(b) = by_id.get(&a.id).copied() else { continue };
        if (a.in_point, a.out_point) == (b.in_point, b.out_point) && track(a) == track(b) {
            continue;
        }
        let (la, lb) = (lanes(a), lanes(b));
        for o in locked.iter().filter(|o| o.id != a.id && overlaps(a, o)) {
            let lo = lanes(o);
            if !la.iter().any(|k| lo.contains(k)) {
                continue;
            }
            let excess = if la == lb {
                let right = if a.out_point > b.out_point && o.in_point > b.in_point && o.out_point > b.out_point {
                    a.out_point - o.in_point.max(b.out_point)
                } else {
                    Tick::ZERO
                };
                let left = if a.in_point < b.in_point && o.in_point < b.in_point && o.out_point < b.out_point {
                    o.out_point.min(b.in_point) - a.in_point
                } else {
                    Tick::ZERO
                };
                let e = right.max(left);
                // Not deeper than before (clips already stacked on it, or a transition with it).
                if e <= Tick::ZERO {
                    continue;
                }
                Some(e)
            } else {
                // A track change: on a track it already overlapped the locked clip on, by no more.
                let len = |x: &Layer| x.out_point.min(o.out_point) - x.in_point.max(o.in_point);
                if lb.iter().any(|k| lo.contains(k)) && overlaps(b, o) && len(a) <= len(b) {
                    continue;
                }
                None
            };
            let worse = match (&worst, excess) {
                (None, _) => true,
                (Some((_, Some(w))), Some(e)) => e > *w,
                (Some((_, Some(_))), None) => true,
                (Some((_, None)), _) => false,
            };
            if worse {
                worst = Some((o.name.clone(), excess));
            }
        }
    }
    worst
}

/// The `d` an edit (`apply`, made with `d` on a copy of `c`) can take without running
/// a clip onto a locked clip ([`locked_hit`]; ripples, moves and trims leave locked clips where
/// they are): a drag step stops at the locked clip, anything else is refused. Every clip such an
/// edit moves goes by `d`, so one step back clears the overlap.
pub fn clear_of_locked(c: &Comp, d: Tick, drag: bool, cmd: &str, apply: impl Fn(&mut Comp, Tick)) -> Result<Tick, EditError> {
    if !c.layers.iter().any(|l| l.switches.locked) {
        return Ok(d);
    }
    let mut d = d;
    let mut name = String::new();
    for i in 0..3 {
        let mut t = c.clone();
        apply(&mut t, d);
        match locked_hit(c, &t) {
            // Nor leave a locked part of a moved clip's group behind (a rippled trim
            // pushed the picture right, its locked sound stayed): refused, a drag step too.
            None => match left_behind_by(c, &t, |u| apply(u, d)) {
                Some(n) => return Err(left_behind_error(cmd, &n)),
                None => return Ok(d),
            },
            Some((_, Some(e))) if drag && d != Tick::ZERO && i < 2 => d = if d > Tick::ZERO { (d - e).max(Tick::ZERO) } else { (d + e).min(Tick::ZERO) },
            Some((n, _)) => {
                name = n;
                break;
            }
        }
    }
    Err(bad(cmd, format!("the locked clip `{name}` is in the way: unlock it first")))
}

/// Nothing edits while a linked part of `ids` is locked (the other parts moved,
/// trimmed or split without it, so picture and sound went out of sync). A3's trim refusal, shared.
pub fn refuse_locked_links(comp: &Comp, ids: &[LayerId], cmd: &str) -> Result<(), EditError> {
    if expand_links(comp, ids).iter().any(|id| comp.layer(*id).is_some_and(|l| l.switches.locked)) {
        return Err(bad(cmd, "a linked clip is locked"));
    }
    Ok(())
}

/// `c` with no clip locked: what an edit does when nothing holds it back.
pub fn unlocked(c: &Comp) -> Comp {
    let mut u = c.clone();
    for l in &mut u.layers {
        l.switches.locked = false;
    }
    u
}

/// Whether layer `b` of the comp before an edit is somewhere else after it (`a`: gone, moved,
/// trimmed, split or on another track).
fn changed(a: Option<&Layer>, b: &Layer) -> bool {
    let track = |l: &Layer| l.clip.as_ref().map(|m| (m.video, m.audio));
    a.is_none_or(|a| (a.start_time, a.in_point, a.out_point) != (b.start_time, b.in_point, b.out_point) || track(a) != track(b))
}

/// The name of a locked clip the edit `after` (made on `before`) leaves behind while it changes
/// another clip of its link group, when the same edit with nothing locked (`free()`: `before`
/// edited with every lock off) would have changed it too. A locked part the edit leaves alone
/// anyway counts for nothing: one ending at or before the edit point stays where it is,
/// so such a group still trims and ripples. `free` runs only when a locked clip's group changed.
pub fn left_behind(before: &Comp, after: &Comp, free: impl FnOnce() -> Comp) -> Option<String> {
    let now: HashMap<LayerId, &Layer> = after.layers.iter().map(|l| (l.id, l)).collect();
    let moved: HashSet<u64> = before.layers.iter().filter(|b| !b.switches.locked && changed(now.get(&b.id).copied(), b)).filter_map(link_of).collect();
    let held: Vec<&Layer> = before.layers.iter().filter(|o| o.switches.locked && link_of(o).is_some_and(|k| moved.contains(&k))).collect();
    if held.is_empty() {
        return None;
    }
    let u = free();
    let wanted: HashMap<LayerId, &Layer> = u.layers.iter().map(|l| (l.id, l)).collect();
    held.into_iter().find(|o| changed(wanted.get(&o.id).copied(), o)).map(|o| o.name.clone())
}

/// [`left_behind`] where `redo` makes the same edit again on a copy of `before` with every lock off.
pub fn left_behind_by(before: &Comp, after: &Comp, redo: impl FnOnce(&mut Comp)) -> Option<String> {
    left_behind(before, after, || {
        let mut u = unlocked(before);
        redo(&mut u);
        u
    })
}

/// The refusal for a clip [`left_behind`] names.
pub fn left_behind_error(cmd: &str, name: &str) -> EditError {
    bad(cmd, format!("the locked clip `{name}` is linked to a clip this edit moves: unlock it first"))
}

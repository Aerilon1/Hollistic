//! Ripple: moving the clips after an edit (`apply_shifts_over`), closing the gaps cuts leave
//! (`ripple_close`) and pushing later clips right (`ripple_shift`).

use std::collections::{HashMap, HashSet};

use effectcraft_project::edit_sequence::{self, RippleMode};
use effectcraft_project::{Comp, Layer, LayerId};
use effectcraft_time::{FrameRate, Tick};

use crate::seq::{ceil_frame, lanes, link_of, shift_layer};

/// Move layers by `shifts`, one amount per link group (the member's largest), so detached audio
/// and grouped clips stay together. `skip` and locked layers stay put.
fn apply_shifts(comp: &mut Comp, shifts: &HashMap<LayerId, Tick>, skip: &HashSet<LayerId>) {
    apply_shifts_over(comp, shifts, skip, &HashSet::new());
}

/// [`apply_shifts`] where the moving groups may run onto `pass` (a transition's
/// outgoing clip and its linked parts): a linked clip moved left to overlap the clip it touches
/// used to stop at it, so the transition made no overlap.
pub fn apply_shifts_over(comp: &mut Comp, shifts: &HashMap<LayerId, Tick>, skip: &HashSet<LayerId>, pass: &HashSet<LayerId>) {
    let mut by_link: HashMap<u64, Tick> = HashMap::new();
    for l in &comp.layers {
        if let (Some(k), Some(d)) = (link_of(l), shifts.get(&l.id)) {
            let e = by_link.entry(k).or_insert(Tick::ZERO);
            if d.abs() > e.abs() {
                *e = *d;
            }
        }
    }
    // A group moves left only as far as each member can: not before the start, not
    // onto a clip that stays on the member's tracks (an earlier member used to follow a later
    // member's gap there).
    let moves = |l: &Layer| !skip.contains(&l.id) && !l.switches.locked && (shifts.contains_key(&l.id) || link_of(l).is_some_and(|k| by_link.contains_key(&k)));
    let mut room: HashMap<u64, Tick> = HashMap::new();
    // Nor at all with a locked part (a clip's locked detached sound): Close
    // Gap and ripple closes moved the rest of the group without it, out of sync.
    for l in comp.layers.iter().filter(|l| l.switches.locked && !skip.contains(&l.id)) {
        if let Some(k) = link_of(l).filter(|k| by_link.get(k).is_some_and(|e| *e < Tick::ZERO)) {
            room.insert(k, Tick::ZERO);
        }
    }
    for l in comp.layers.iter().filter(|l| moves(l)) {
        let Some(k) = link_of(l).filter(|k| by_link.get(k).is_some_and(|e| *e < Tick::ZERO)) else { continue };
        let ln = lanes(l);
        let floor = comp
            .layers
            .iter()
            .filter(|o| !moves(o) && !pass.contains(&o.id) && o.out_point <= l.in_point && lanes(o).iter().any(|x| ln.contains(x)))
            .map(|o| o.out_point)
            .fold(Tick::ZERO, Tick::max);
        let r = room.entry(k).or_insert(Tick::MAX);
        *r = (*r).min((l.in_point - floor).max(Tick::ZERO));
    }
    let mut own = shifts.clone();
    // So does a clip without a link: Close All Gaps jumped it over a locked
    // clip, and Extract (ripple All) ran it onto one.
    for l in comp.layers.iter().filter(|l| moves(l) && link_of(l).is_none()) {
        let Some(d) = own.get(&l.id).copied().filter(|d| *d < Tick::ZERO) else { continue };
        let ln = lanes(l);
        let floor = comp
            .layers
            .iter()
            .filter(|o| !moves(o) && !pass.contains(&o.id) && o.out_point <= l.in_point && lanes(o).iter().any(|x| ln.contains(x)))
            .map(|o| o.out_point)
            .fold(Tick::ZERO, Tick::max);
        own.insert(l.id, d.max(Tick::ZERO - (l.in_point - floor).max(Tick::ZERO)));
    }
    for (k, r) in room {
        if let Some(e) = by_link.get_mut(&k) {
            *e = (*e).max(Tick::ZERO - r);
        }
    }
    hold_back_followers(comp, &mut by_link, &mut own, skip);
    for l in comp.layers.iter_mut().filter(|l| !skip.contains(&l.id) && !l.switches.locked) {
        let d = link_of(l).and_then(|k| by_link.get(&k).copied()).or_else(|| own.get(&l.id).copied()).unwrap_or(Tick::ZERO);
        if d != Tick::ZERO {
            shift_layer(l, d);
        }
    }
}

/// How far the clips of `shifts` can move left by `shift` (negative) through
/// [`apply_shifts_over`] with every clip and link group that moves following by the full amount.
/// A group that can't (a leftover part of an earlier clip under it, "P8a") is held back there, so
/// the clips that did move left used to leave a gap before it. Returns `shift` when everything
/// follows (and for a push right); else the largest smaller one they all follow, with `anchor +`
/// it on a frame of `fr`; `Tick::ZERO` when none does.
pub fn followable_shift(
    comp: &Comp,
    shifts: &HashMap<LayerId, Tick>,
    shift: Tick,
    skip: &HashSet<LayerId>,
    pass: &HashSet<LayerId>,
    fr: FrameRate,
    anchor: Tick,
) -> Tick {
    if shift >= Tick::ZERO {
        return shift;
    }
    let links: HashSet<u64> = shifts.keys().filter_map(|id| comp.layer(*id)).filter_map(link_of).collect();
    let mut cand = shift;
    for _ in 0..=comp.layers.len() + 1 {
        let probe: HashMap<LayerId, Tick> = shifts.keys().map(|id| (*id, cand)).collect();
        let mut t = comp.clone();
        apply_shifts_over(&mut t, &probe, skip, pass);
        let got = comp
            .layers
            .iter()
            // A locked clip of `shifts` (or of a moving group) counts too: it
            // stays, so the clips before it on its track used to leave black in front of it.
            .filter(|l| !skip.contains(&l.id) && (probe.contains_key(&l.id) || link_of(l).is_some_and(|k| links.contains(&k))))
            .filter_map(|l| t.layer(l.id).map(|n| n.in_point - l.in_point))
            .fold(Tick::MIN, Tick::max);
        if got <= cand {
            return cand;
        }
        let next = ceil_frame(fr, anchor + got) - anchor;
        if next >= Tick::ZERO || next <= cand {
            return Tick::ZERO;
        }
        cand = next;
    }
    Tick::ZERO
}

/// The name of a locked clip that would have to follow a left move of
/// `shifts` (one of them, or a part of their link groups, outside `skip`): then
/// [`followable_shift`] finds no room because of it.
pub fn locked_follower(comp: &Comp, shifts: &HashMap<LayerId, Tick>, skip: &HashSet<LayerId>) -> Option<String> {
    let links: HashSet<u64> = shifts.keys().filter_map(|id| comp.layer(*id)).filter_map(link_of).collect();
    comp.layers
        .iter()
        .find(|l| l.switches.locked && !skip.contains(&l.id) && (shifts.contains_key(&l.id) || link_of(l).is_some_and(|k| links.contains(&k))))
        .map(|l| l.name.clone())
}

/// A clip moving left stops where the clip before it on its tracks now ends
/// (or keeps their overlap, through a transition): a group held back above, or a clip on two
/// tracks that closed the smaller gap, used to be run over by the clips after it. Shifts only
/// shrink; groups move together.
fn hold_back_followers(comp: &Comp, by_link: &mut HashMap<u64, Tick>, own: &mut HashMap<LayerId, Tick>, skip: &HashSet<LayerId>) {
    let moving: Vec<&Layer> = comp
        .layers
        .iter()
        .filter(|l| !skip.contains(&l.id) && !l.switches.locked && (own.contains_key(&l.id) || link_of(l).is_some_and(|k| by_link.contains_key(&k))))
        .collect();
    let mut per_lane: HashMap<(bool, u16), Vec<&Layer>> = HashMap::new();
    for l in &moving {
        for k in lanes(l) {
            per_lane.entry(k).or_default().push(l);
        }
    }
    for v in per_lane.values_mut() {
        v.sort_by_key(|l| (l.in_point, l.id));
    }
    let shift = |l: &Layer, by_link: &HashMap<u64, Tick>, own: &HashMap<LayerId, Tick>| {
        link_of(l).and_then(|k| by_link.get(&k).copied()).or_else(|| own.get(&l.id).copied()).unwrap_or(Tick::ZERO)
    };
    // Each pass settles at least one more clip of a chain.
    for _ in 0..=moving.len() {
        let mut changed = false;
        for v in per_lane.values() {
            for (i, o) in v.iter().enumerate() {
                let d = shift(o, by_link, own);
                if d >= Tick::ZERO {
                    continue;
                }
                let need = v[..i]
                    .iter()
                    .filter(|l| l.in_point < o.in_point)
                    .map(|l| shift(l, by_link, own) + (l.out_point - o.in_point).min(Tick::ZERO))
                    .fold(Tick::MIN, Tick::max)
                    .min(Tick::ZERO);
                if need > d {
                    match link_of(o).filter(|k| by_link.contains_key(k)) {
                        Some(k) => {
                            by_link.insert(k, need);
                        }
                        None => {
                            own.insert(o.id, need);
                        }
                    }
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
}

/// Lane keys for ripple: a clip's lanes, the FX lane for one without any.
fn ripple_lanes(l: &Layer) -> Vec<(bool, u16)> {
    // A bus spans the sequence: it neither moves nor holds the FX lane back.
    if edit_sequence::is_bus(l) {
        return vec![];
    }
    let v = lanes(l);
    if v.is_empty() { vec![(false, u16::MAX)] } else { v }
}

/// Merge overlapping `[a, b)` spans.
pub fn merge(mut v: Vec<(Tick, Tick)>) -> Vec<(Tick, Tick)> {
    v.retain(|(a, b)| b > a);
    v.sort();
    let mut out: Vec<(Tick, Tick)> = vec![];
    for (a, b) in v {
        match out.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => out.push((a, b)),
        }
    }
    out
}

/// How far a clip starting at `t` moves left when `cuts` close.
fn closed_before(cuts: &[(Tick, Tick)], t: Tick) -> Tick {
    cuts.iter().map(|&(a, b)| (b.min(t).max(a) - a).max(Tick::ZERO)).fold(Tick::ZERO, |x, y| x + y)
}

/// Close the gaps `cuts` leaves (comp time) on the lanes they were cut from (`RippleMode::Track`)
/// or everywhere (`All`, markers too). `skip`: layers that don't move.
///
/// Track: each clip closes up by the cuts on its own lanes (lanes without cuts don't hold it
/// back). All: for each cut, every lane closes up by as much as it can without overlapping
/// (the cut's length, less on a lane whose next clip starts inside the cut; nothing on a lane
/// where a clip spans the cut's start), so clips never land on each other. Markers move as far as
/// the clips that close up the most.
pub fn ripple_close(comp: &mut Comp, mode: RippleMode, by_lane: &HashMap<(bool, u16), Vec<(Tick, Tick)>>, skip: &HashSet<LayerId>) {
    let by_lane: HashMap<(bool, u16), Vec<(Tick, Tick)>> = by_lane.iter().map(|(k, v)| (*k, merge(v.clone()))).collect();
    // Captions aren't rippled; their sync re-places them from their words.
    let movable = |l: &Layer| !skip.contains(&l.id) && !l.switches.locked && l.caption.is_none();
    let mut shifts: HashMap<LayerId, Tick> = HashMap::new();
    match mode {
        RippleMode::Off => return,
        RippleMode::Track => {
            for l in comp.layers.iter().filter(|l| movable(l)) {
                let d = lanes(l).iter().filter_map(|k| by_lane.get(k)).map(|c| closed_before(c, l.in_point)).min().unwrap_or(Tick::ZERO);
                if d > Tick::ZERO {
                    shifts.insert(l.id, Tick::ZERO - d);
                }
            }
        }
        RippleMode::All => {
            let all = merge(by_lane.values().flatten().copied().collect());
            for &(a, b) in all.iter().rev() {
                let len = b - a;
                let mut per_lane: HashMap<(bool, u16), Tick> = HashMap::new();
                for l in comp.layers.iter().filter(|l| !skip.contains(&l.id) && l.caption.is_none()) {
                    for k in ripple_lanes(l) {
                        let e = per_lane.entry(k).or_insert(len);
                        if l.in_point < a && l.out_point > a {
                            *e = Tick::ZERO;
                        } else if l.in_point >= a {
                            *e = (*e).min(l.in_point - a);
                        }
                    }
                }
                // The most a clip after the cut closes up by: the markers
                // there go along by as much. They used to move by the whole cut also when every track
                // was held back, away from the picture they mark. Nothing after it: the whole cut.
                let mut follow = if comp.layers.iter().any(|l| l.in_point >= a && l.caption.is_none() && !edit_sequence::is_bus(l)) { Tick::ZERO } else { len };
                for l in comp.layers.iter().filter(|l| movable(l) && l.in_point >= a) {
                    let d = ripple_lanes(l).iter().map(|k| per_lane.get(k).copied().unwrap_or(len)).min().unwrap_or(Tick::ZERO);
                    if d > Tick::ZERO {
                        *shifts.entry(l.id).or_insert(Tick::ZERO) -= d;
                        follow = follow.max(d);
                    }
                }
                for m in comp.markers.iter_mut().filter(|m| m.time >= a) {
                    m.time -= (m.time - a).min(follow);
                }
            }
        }
    }
    apply_shifts(comp, &shifts, skip);
}

/// An edit later clips ripple from: the edited clip's lanes, the edit point `t0`, and its in
/// point (on its lanes, a clip starting after that and ending past `t0` follows too: the clip
/// overlapping it through a transition).
pub struct Edge {
    pub lanes: Vec<(bool, u16)>,
    pub t0: Tick,
    pub after_in: Tick,
}

/// Move the clips after `edges` by `d` (each once), on the edges' lanes (`Track`) or everywhere
/// (`All`, markers too).
pub fn ripple_shift(comp: &mut Comp, mode: RippleMode, edges: &[Edge], d: Tick, skip: &HashSet<LayerId>) {
    if mode == RippleMode::Off || d == Tick::ZERO || edges.is_empty() {
        return;
    }
    let mut shifts: HashMap<LayerId, Tick> = HashMap::new();
    for l in comp.layers.iter().filter(|l| !skip.contains(&l.id) && !l.switches.locked && l.caption.is_none()) {
        let ln = lanes(l);
        let follows = edges.iter().any(|e| {
            let same_lane = ln.iter().any(|k| e.lanes.contains(k));
            let later = l.in_point >= e.t0 || (same_lane && l.in_point > e.after_in && l.out_point > e.t0);
            later && (mode == RippleMode::All || same_lane)
        });
        if follows {
            shifts.insert(l.id, d);
        }
    }
    // A clip linked to one that follows, but ending at or before the edit point,
    // stays (a group with a clip on each side of an insert or a rippled trim dragged the earlier
    // one onto the inserted clip, or along with the trim).
    let t0 = edges.iter().map(|e| e.t0).min().unwrap_or(Tick::MAX);
    if mode == RippleMode::Track && d > Tick::ZERO {
        push_unrippled(comp, edges, &mut shifts, d, skip, t0);
    }
    let moving: HashSet<u64> = comp.layers.iter().filter(|l| shifts.contains_key(&l.id)).filter_map(link_of).collect();
    let mut skip = skip.clone();
    skip.extend(
        comp.layers.iter().filter(|l| !shifts.contains_key(&l.id) && l.out_point <= t0 && link_of(l).is_some_and(|k| moving.contains(&k))).map(|l| l.id),
    );
    apply_shifts(comp, &shifts, &skip);
    if mode == RippleMode::All {
        for m in comp.markers.iter_mut().filter(|m| m.time >= t0) {
            m.time += d;
        }
    }
}

/// A clip a Track ripple pushes right takes its linked parts along (and a joined
/// clip its other track), also on tracks that don't ripple: what is after such a part there moves
/// too, from the part's in point on, as if that track rippled from it (a detached sound ran onto
/// the next sound clip). Repeated until nothing more joins; parts ending at or before the edit
/// point `t0` stay ([`ripple_shift`]) and push nothing.
fn push_unrippled(comp: &Comp, edges: &[Edge], shifts: &mut HashMap<LayerId, Tick>, d: Tick, skip: &HashSet<LayerId>, t0: Tick) {
    let rippled: HashSet<(bool, u16)> = edges.iter().flat_map(|e| e.lanes.iter().copied()).collect();
    let free = |l: &Layer| !skip.contains(&l.id) && !l.switches.locked && l.caption.is_none();
    let mut from: HashMap<(bool, u16), Tick> = HashMap::new();
    for _ in 0..=comp.layers.len() {
        let links: HashSet<u64> = comp.layers.iter().filter(|l| shifts.contains_key(&l.id)).filter_map(link_of).collect();
        let mut changed = false;
        for m in comp.layers.iter().filter(|l| free(l) && (shifts.contains_key(&l.id) || (l.out_point > t0 && link_of(l).is_some_and(|k| links.contains(&k)))))
        {
            for k in lanes(m).into_iter().filter(|k| !rippled.contains(k)) {
                let f = from.entry(k).or_insert(Tick::MAX);
                if m.in_point < *f {
                    *f = m.in_point;
                    changed = true;
                }
            }
        }
        let pushed: Vec<LayerId> = comp
            .layers
            .iter()
            .filter(|l| free(l) && !shifts.contains_key(&l.id) && lanes(l).iter().any(|k| from.get(k).is_some_and(|f| l.in_point >= *f)))
            .map(|l| l.id)
            .collect();
        for id in pushed {
            shifts.insert(id, d);
            changed = true;
        }
        if !changed {
            break;
        }
    }
}

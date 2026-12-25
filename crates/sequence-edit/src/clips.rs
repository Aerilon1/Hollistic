//! Clip queries and span arithmetic: the clip after another on a track, the gap around a time,
//! span subtraction and the transition a clip's linked parts share.

use std::collections::HashSet;

use effectcraft_project::edit_sequence::{self, BarKind, Transition};
use effectcraft_project::{Comp, Layer, LayerId, Project};
use effectcraft_time::Tick;

use crate::seq::lanes;
use crate::{EditError, bad};

/// `spans` minus `holes` (both merged).
pub fn subtract(spans: &[(Tick, Tick)], holes: &[(Tick, Tick)]) -> Vec<(Tick, Tick)> {
    let mut out = vec![];
    for &(a, b) in spans {
        let mut cur = a;
        for &(h0, h1) in holes.iter().filter(|(h0, h1)| *h1 > a && *h0 < b) {
            if h0 > cur {
                out.push((cur, h0.min(b)));
            }
            cur = cur.max(h1);
        }
        if cur < b {
            out.push((cur, b));
        }
    }
    out
}

/// The clip after `id` on one of its tracks: it starts after `id` does, at or before
/// its end (touching it, or overlapping it through a transition).
pub fn next_on_track(comp: &Comp, id: LayerId) -> Option<LayerId> {
    let l = comp.layer(id)?;
    let ln = lanes(l);
    comp.layers
        .iter()
        .filter(|o| o.id != id && o.in_point > l.in_point && o.in_point <= l.out_point && lanes(o).iter().any(|k| ln.contains(k)))
        .min_by_key(|o| (o.in_point, o.id))
        .map(|o| o.id)
}

/// `transition` on each of `mates` (the parts linked to a transition's clip)
/// that overlaps a part of the outgoing clip (`hold`) on its track; `None` removes it, ending
/// that part at the mate's in point as Remove Transition does.
pub fn set_mate_transitions(c: &mut Comp, mates: &[LayerId], hold: &HashSet<LayerId>, transition: Option<Transition>) {
    for id in mates {
        let Some(i) = c.layers.iter().position(|l| l.id == *id) else { continue };
        let partners: Vec<usize> = [false, true]
            .into_iter()
            .filter_map(|audio| edit_sequence::partner(c, i, audio))
            .filter(|j| c.layers.get(*j).is_some_and(|l| hold.contains(&l.id)))
            .collect();
        if partners.is_empty() {
            continue;
        }
        let cut = c.layers[i].in_point;
        let Some(m) = c.layers[i].clip.as_mut() else { continue };
        match transition {
            Some(t) => {
                m.transition_in = Some(t);
                m.fade_in = None;
            }
            None if m.transition_in.is_some() => {
                m.transition_in = None;
                for j in partners {
                    if let Some(l) = c.layers.get_mut(j) {
                        l.out_point = cut;
                    }
                }
            }
            None => {}
        }
    }
}

/// The gap on video track `lane` around comp time `t`: (start, end, the clip ending at its start).
pub fn gap_at(p: &Project, comp: &Comp, lane: u16, t: Tick, cmd: &str) -> Result<(Tick, Tick, Option<LayerId>), EditError> {
    let lay = edit_sequence::layout(p, comp);
    let on: Vec<&Layer> = lay.bars.iter().filter(|b| b.kind == BarKind::Video && b.lane == lane).filter_map(|b| comp.layer(b.layer)).collect();
    if on.iter().any(|l| l.in_point <= t && l.out_point > t) {
        return Err(bad(cmd, "the time is inside a clip, not a gap"));
    }
    if t >= comp.duration {
        return Err(bad(cmd, "the time is at the end of the sequence: nothing to fill"));
    }
    let prev = on.iter().filter(|l| l.out_point <= t).max_by_key(|l| (l.out_point, l.in_point));
    let a = prev.map(|l| l.out_point).unwrap_or(Tick::ZERO);
    // With no clip after it the gap runs to the sequence end (an empty track: time 0 to the end).
    let b = on.iter().map(|l| l.in_point).filter(|i| *i >= t).min().unwrap_or(comp.duration);
    if b <= a {
        return Err(bad(cmd, "no gap there"));
    }
    Ok((a, b, prev.map(|l| l.id)))
}

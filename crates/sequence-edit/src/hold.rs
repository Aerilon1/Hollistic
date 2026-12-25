//! Hold Last Frame: which clips can be held and by how much ([`hold_picks`], [`hold_plan`]).

use std::collections::HashSet;

use effectcraft_project::edit_sequence::{self, BarKind, RippleMode};
use effectcraft_project::{Comp, FootageKind, ItemKind, Layer, LayerId, LayerSource, Project};
use effectcraft_time::Tick;

use crate::locked::left_behind_by;
use crate::ripple::{Edge, ripple_shift};
use crate::seq::{expand_links, lanes, overlaps};

/// A clip with a picture that Hold Last Frame can hold: footage with video (not a
/// still, which already holds) or a composition.
pub fn holdable(p: &Project, l: &Layer) -> bool {
    match &l.source {
        LayerSource::Comp { .. } => true,
        LayerSource::Footage { item } => matches!(p.item(*item).map(|i| &i.kind), Some(ItemKind::Footage(f)) if f.has_video && f.kind != FootageKind::Still),
        _ => false,
    }
}

/// The free time after `l` on its video track, up to the next clip there (`None`
/// when nothing follows). `Err`: a clip starts inside the clip's tail (a transition into it).
fn gap_after(comp: &Comp, lay: &edit_sequence::Layout, l: &Layer) -> std::result::Result<Option<Tick>, String> {
    let Some(lane) = lay.bar(l.id, BarKind::Video).map(|b| b.lane) else { return Err("the clip has no picture".into()) };
    let mut next: Option<Tick> = None;
    for o in lay.bars.iter().filter(|b| b.kind == BarKind::Video && b.lane == lane && b.layer != l.id).filter_map(|b| comp.layer(b.layer)) {
        if o.in_point > l.in_point && o.in_point < l.out_point {
            return Err("the clip's out point is under a transition: remove it first".into());
        }
        if o.in_point >= l.out_point {
            next = Some(next.map_or(o.in_point, |n| n.min(o.in_point)));
        }
    }
    Ok(next.map(|n| n - l.out_point))
}

/// How long Hold Last Frame makes `l` and how far the clips after it move: (length,
/// push). Up to the next clip by default, `want` when given (clamped to the gap with ripple off);
/// `dflt` at the end of the track; with ripple on and no gap, `want` or `dflt` inserted.
pub fn hold_plan(
    comp: &Comp,
    lay: &edit_sequence::Layout,
    l: &Layer,
    want: Option<Tick>,
    ripple: RippleMode,
    fd: Tick,
    dflt: Tick,
) -> std::result::Result<(Tick, Tick), String> {
    let gap = gap_after(comp, lay, l)?;
    let on = ripple != RippleMode::Off;
    let len = match (want, gap) {
        (Some(w), Some(g)) if !on => w.min(g),
        (Some(w), _) => w,
        (None, Some(g)) if g > Tick::ZERO || !on => g,
        (None, _) => dflt,
    };
    if len < fd {
        return Err("no room after the clip: turn ripple on, or make room first".into());
    }
    let push = match gap {
        Some(g) if on => (len - g).max(Tick::ZERO),
        _ => Tick::ZERO,
    };
    // Locked clips stay where a ripple leaves them: refuse instead of running
    // the held clip, or a clip it pushes, onto one (tried on a copy, only when one could be hit).
    if push > Tick::ZERO && comp.layers.iter().any(|o| o.switches.locked && o.out_point > l.out_point) {
        let (lanes_, skip) = hold_edge(comp, l);
        let hold = |c: &mut Comp| {
            if let Some(x) = c.layer_mut(l.id) {
                x.out_point = l.out_point + len;
            }
            ripple_shift(c, ripple, &[Edge { lanes: lanes_.clone(), t0: l.out_point, after_in: l.in_point }], push, &skip);
        };
        let mut c = comp.clone();
        hold(&mut c);
        // Nor leave a locked part of a pushed clip's group behind.
        if let Some(name) = left_behind_by(comp, &c, hold) {
            return Err(format!("the locked clip `{name}` is linked to a clip the hold pushes: unlock it first"));
        }
        for o in c.layers.iter().filter(|o| o.switches.locked) {
            let hit = c.layers.iter().find(|x| {
                x.id != o.id
                    && overlaps(x, o)
                    && lanes(x).iter().any(|k| lanes(o).contains(k))
                    && !comp.layer(x.id).zip(comp.layer(o.id)).is_some_and(|(a, b)| overlaps(a, b))
            });
            if hit.is_some() {
                return Err(format!("the locked clip `{}` is in the way: unlock it first", o.name));
            }
        }
    }
    Ok((len, push))
}

/// The tracks a Hold Last Frame ripples from (the clip's own and those of its
/// linked parts that start before its end: its sound, joined or detached, as a rippled trim of it
/// does) and the clips that stay put (the clip and those parts).
pub fn hold_edge(comp: &Comp, l: &Layer) -> (Vec<(bool, u16)>, HashSet<LayerId>) {
    let parts: Vec<&Layer> =
        expand_links(comp, &[l.id]).into_iter().filter_map(|id| comp.layer(id)).filter(|x| x.id == l.id || x.in_point < l.out_point).collect();
    let mut ln: Vec<(bool, u16)> = parts.iter().flat_map(|x| lanes(x)).collect();
    ln.sort_unstable();
    ln.dedup();
    (ln, parts.iter().map(|x| x.id).collect())
}

/// Why Hold Last Frame (default length) would change none of `ids`, `None`
/// when it holds at least one: the clip menu's row is disabled with this as its tip.
pub fn hold_refusal(p: &Project, comp: &Comp, ids: &[LayerId]) -> Option<String> {
    hold_picks(p, comp, ids, None).err()
}

/// The clips of `ids` Hold Last Frame changes (with `want` as its length), or
/// why none (a locked clip, no picture, no room, a transition at the out point).
pub fn hold_picks<'a>(p: &Project, comp: &'a Comp, ids: &[LayerId], want: Option<Tick>) -> std::result::Result<Vec<&'a Layer>, String> {
    let fr = comp.frame_rate;
    let fd = fr.frame_duration();
    let dflt = fr.snap_nearest(Tick::from_seconds_f64(2.0)).max(fd);
    let ripple = comp.edit.as_ref().map(|e| e.ripple).unwrap_or_default();
    let lay = edit_sequence::layout(p, comp);
    let mut picks: Vec<&Layer> = vec![];
    let (mut locked, mut why) = (false, None);
    for l in ids.iter().filter_map(|id| comp.layer(*id)).filter(|l| lay.bar(l.id, BarKind::Video).is_some() && holdable(p, l)) {
        if l.switches.locked {
            locked = true;
            continue;
        }
        match hold_plan(comp, &lay, l, want, ripple, fd, dflt) {
            Ok(_) => picks.push(l),
            Err(e) => why = Some(e),
        }
    }
    if picks.is_empty() {
        return Err(why.unwrap_or_else(|| {
            if locked { "the clip is locked".into() } else { "select a footage or composition clip with a picture (a still already holds)".into() }
        }));
    }
    Ok(picks)
}

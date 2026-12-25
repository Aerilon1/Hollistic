//! A transition made from the clips' handles (their spare source frames), for
//! `clip.transition` with Ripple off: the outgoing clip plays on past the cut and the incoming one
//! starts before it, so the overlap needs no clip to move. (The ripple form moved the incoming
//! clip and every later one left by the overlap: a cut-to-music edit lost its sync.)

use std::collections::HashSet;

use effectcraft_project::{Comp, Layer, LayerId, Project};
use effectcraft_time::{FrameRate, Tick};

use crate::seq::{ceil_frame, frame_span, lanes};

/// Where the overlap sits against the cut.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Align {
    /// Half from the outgoing clip's tail, half from the incoming clip's head.
    Centre,
    /// The transition starts at the cut: all of it from the outgoing clip's tail.
    Start,
    /// The transition ends at the cut: all of it from the incoming clip's head.
    End,
}

impl Align {
    /// `centre | center | start | end`.
    pub fn from_id(s: &str) -> Option<Align> {
        match s {
            "centre" | "center" => Some(Align::Centre),
            "start" => Some(Align::Start),
            "end" => Some(Align::End),
            _ => None,
        }
    }
}

/// The edges a handle transition sets: the outgoing side's parts end at `a_out`, the incoming
/// side's parts start at `b_in`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HandlePlan {
    pub a_out: Tick,
    pub b_in: Tick,
    /// The cut the overlap stands on (for [`effectcraft_project::edit_sequence::Transition::cut`]).
    pub cut: Tick,
    a_parts: Vec<LayerId>,
    b_parts: Vec<LayerId>,
}

/// The cut an overlap `[b_in, a_out]` stands for when it is centred: the frame `floor(n / 2)`
/// after `b_in` (an `n`-frame centred transition takes `floor(n / 2)` frames from the incoming
/// clip's head), so a centred transition changed again keeps its cut.
pub fn overlap_cut(fr: FrameRate, b_in: Tick, a_out: Tick) -> Tick {
    let (fb, fa) = (fr.frame_at(b_in), fr.frame_at(a_out));
    if fa <= fb { b_in } else { fr.tick_of(fb.saturating_add((fa - fb) / 2)) }
}

/// The overlap of `want` (whole frames) between `a` (outgoing) and `b` (incoming) built from their
/// handles, moving no clip. `a_group`: `a`'s linked parts that stay put (their tails that end with
/// `a`'s follow it); `b_mates`: `b`'s linked parts (their heads that start with `b`'s follow it).
/// `align` `None` centres the transition on the cut when both handles allow it, else as near the
/// centre as they do (all from one side when the other has none). Err: why there is no room.
#[allow(clippy::too_many_arguments)]
pub fn handle_overlap(
    p: &Project,
    c: &Comp,
    a: &Layer,
    b: &Layer,
    a_group: &HashSet<LayerId>,
    b_mates: &[LayerId],
    want: Tick,
    align: Option<Align>,
) -> Result<HandlePlan, String> {
    plan_overlap(p, c, a, b, a_group, b_mates, want, align).map_err(|r| r.msg)
}

/// Why [`handle_overlap`] found no room: the text, and which side's handle was too
/// short (so "Use a frame hold" knows what to hold).
#[derive(Clone, Debug)]
pub struct Refusal {
    pub msg: String,
    pub tail_short: bool,
    pub head_short: bool,
}

impl Refusal {
    fn other(msg: String) -> Refusal {
        Refusal { msg, tail_short: false, head_short: false }
    }
}

/// [`handle_overlap`] with a structured refusal.
#[allow(clippy::too_many_arguments)]
fn plan_overlap(
    p: &Project,
    c: &Comp,
    a: &Layer,
    b: &Layer,
    a_group: &HashSet<LayerId>,
    b_mates: &[LayerId],
    want: Tick,
    align: Option<Align>,
) -> Result<HandlePlan, Refusal> {
    let fr = c.frame_rate;
    let frame = fr.frame_duration();
    let n = ((want.0 as f64 / frame.0.max(1) as f64).round() as i64).max(1);
    let cur = a.out_point - b.in_point;
    // The cut a handle transition recorded (re-centring an off-centre one,
    // made when one side's handles were short, moved its cut on every new length).
    let cut = match (cur > Tick::ZERO, recorded_cut(a, b), align) {
        (false, ..) => b.in_point,
        (true, Some(t), _) => t,
        (true, None, None | Some(Align::Centre)) => overlap_cut(fr, b.in_point, a.out_point),
        (true, None, Some(Align::Start)) => b.in_point,
        (true, None, Some(Align::End)) => a.out_point,
    };
    let ft = fr.frame_at(cut);
    let a_parts: Vec<LayerId> =
        std::iter::once(a.id).chain(a_group.iter().copied().filter(|x| *x != a.id && c.layer(*x).is_some_and(|l| l.out_point == a.out_point))).collect();
    let b_parts: Vec<LayerId> =
        std::iter::once(b.id).chain(b_mates.iter().copied().filter(|x| *x != b.id && c.layer(*x).is_some_and(|l| l.in_point == b.in_point))).collect();
    let side_set: HashSet<LayerId> = a_group.iter().chain(b_mates).copied().chain([a.id, b.id]).collect();
    let side = &side_set;
    let others = |l: &Layer| {
        let ln = lanes(l);
        c.layers.iter().filter(move |o| !side.contains(&o.id) && lanes(o).iter().any(|k| ln.contains(k)))
    };
    // How far past the cut the outgoing side can play: its source, the next clip on its tracks,
    // a frame before the incoming clip's end; a locked part not at all past its out point.
    let mut a_hi = b.out_point - frame;
    for l in a_parts.iter().filter_map(|x| c.layer(*x)) {
        let mut hi = if l.switches.locked { l.out_point } else { frame_span(fr, p, l).1 };
        for o in others(l).filter(|o| o.in_point >= l.out_point) {
            hi = hi.min(o.in_point);
        }
        a_hi = a_hi.min(hi);
    }
    // How far before the cut the incoming side can start: its source, the comp's start, the clip
    // before it on its tracks, a frame after the outgoing clip's start.
    let mut b_lo = (a.in_point + frame).max(Tick::ZERO);
    for l in b_parts.iter().filter_map(|x| c.layer(*x)) {
        let mut lo = if l.switches.locked { l.in_point } else { frame_span(fr, p, l).0 };
        for o in others(l).filter(|o| o.out_point <= l.in_point) {
            lo = lo.max(o.out_point);
        }
        b_lo = b_lo.max(lo);
    }
    let ra = fr.frame_at(a_hi).saturating_sub(ft).max(0);
    let rb = ft.saturating_sub(fr.frame_at(ceil_frame(fr, b_lo))).max(0);
    let centre = n - n / 2;
    let (lo, hi) = ((n - rb).max(0), ra.min(n));
    let ha = match align {
        None if lo <= hi => centre.clamp(lo, hi),
        Some(al) => {
            let ha = match al {
                Align::Centre => centre,
                Align::Start => n,
                Align::End => 0,
            };
            if ha < lo || ha > hi {
                return Err(Refusal { msg: short(fr, a, b, ra, rb, Some((ha, n - ha))), tail_short: ha > ra, head_short: n - ha > rb });
            }
            ha
        }
        None => {
            return Err(Refusal { msg: short(fr, a, b, ra, rb, None), tail_short: ra < centre, head_short: rb < n - centre });
        }
    };
    let plan = HandlePlan { a_out: fr.tick_of(ft.saturating_add(ha)), b_in: fr.tick_of(ft.saturating_sub(n - ha)), cut: fr.tick_of(ft), a_parts, b_parts };
    // A locked part keeps its edges (a shorter transition would trim it back).
    for (ids, edge, to) in [(&plan.a_parts, true, plan.a_out), (&plan.b_parts, false, plan.b_in)] {
        if let Some(l) = ids.iter().filter_map(|x| c.layer(*x)).find(|l| l.switches.locked && (if edge { l.out_point } else { l.in_point }) != to) {
            return Err(Refusal::other(format!("the locked clip `{}` is in the way: unlock it first", l.name)));
        }
    }
    Ok(plan)
}

/// "Shorten to fit": the longest overlap up to `want` the handles allow for
/// `align` (a frame at least), else the refusal of the one-frame try.
#[allow(clippy::too_many_arguments)]
pub fn fit_overlap(
    p: &Project,
    c: &Comp,
    a: &Layer,
    b: &Layer,
    a_group: &HashSet<LayerId>,
    b_mates: &[LayerId],
    want: Tick,
    align: Option<Align>,
) -> Result<HandlePlan, String> {
    let frame = c.frame_rate.frame_duration();
    let n = ((want.0 as f64 / frame.0.max(1) as f64).round() as i64).max(1);
    let mut last = None;
    for k in (1..=n).rev() {
        match plan_overlap(p, c, a, b, a_group, b_mates, Tick(frame.0 * k), align) {
            Ok(plan) => return Ok(plan),
            // Locked clips and the like: a shorter overlap doesn't help.
            Err(r) if !r.tail_short && !r.head_short => return Err(r.msg),
            Err(r) => last = Some(r.msg),
        }
    }
    Err(last.unwrap_or_else(|| "no room for the transition".into()))
}

/// "Use a frame hold": like [`handle_overlap`], but the side whose handle is too
/// short has its clips' first / last frame held through Time Remap ([`hold_remap`]) first, so the
/// source no longer ends there. Edits `c` (the caller works on a copy it can drop).
#[allow(clippy::too_many_arguments)]
pub fn hold_overlap(
    p: &Project,
    c: &mut Comp,
    next: &mut u64,
    a: &Layer,
    b: &Layer,
    a_group: &HashSet<LayerId>,
    b_mates: &[LayerId],
    want: Tick,
    align: Option<Align>,
) -> Result<HandlePlan, String> {
    let r = match plan_overlap(p, c, a, b, a_group, b_mates, want, align) {
        Ok(plan) => return Ok(plan),
        Err(r) => r,
    };
    let mut held = false;
    let ends =
        |id: LayerId, edge_out: bool, c: &Comp| c.layer(id).is_some_and(|l| if edge_out { l.out_point == a.out_point } else { l.in_point == b.in_point });
    let mut ids: Vec<LayerId> = vec![];
    if r.tail_short {
        ids.extend(std::iter::once(a.id).chain(a_group.iter().copied()).filter(|x| ends(*x, true, c)));
    }
    if r.head_short {
        ids.extend(std::iter::once(b.id).chain(b_mates.iter().copied()).filter(|x| ends(*x, false, c)));
    }
    for id in ids {
        held |= hold_remap(p, c, next, id);
    }
    if !held {
        return Err(r.msg);
    }
    plan_overlap(p, c, a, b, a_group, b_mates, want, align).map_err(|r| r.msg)
}

/// Time Remap on layer `id` that plays its source as it did, holding the first
/// frame before its in point and the last after its out point (so the source has no end for a
/// transition to run out of). False (nothing changed) for a layer with Time Remap already, a
/// reversed or speed-changed one, or one that has no end (a still).
pub fn hold_remap(p: &Project, c: &mut Comp, next: &mut u64, id: LayerId) -> bool {
    use effectcraft_keyframe::{Interp, Keyframe, Value as KV};
    use effectcraft_project::{Node, ParamUi, build};
    let fd = c.frame_rate.frame_duration();
    let Some(l) = c.layer_mut(id) else { return false };
    if l.props.get("timeRemap").is_some() || (l.stretch - 100.0).abs() > 1e-9 || crate::seq::source_span(p, l) == (Tick::MIN, Tick::MAX) {
        return false;
    }
    let (first, last) = (l.layer_time(l.in_point), l.layer_time(l.out_point - fd));
    let mut ids = build::Ids(&mut *next);
    let mut pr = ids.prop("timeRemap", "Time Remap", KV::Scalar(last.seconds())).with_ui(ParamUi::Number);
    pr.ui = ParamUi::Number;
    let mut end = Keyframe::new(last, KV::Scalar(last.seconds()));
    end.out_interp = Interp::Hold;
    pr.keys = vec![Keyframe::new(first, KV::Scalar(first.seconds())), end];
    pr.keys.dedup_by_key(|k| k.time);
    l.props.children.insert(0, Node::Prop(pr));
    true
}

/// The refusal of [`handle_overlap`]: the spare frames each side has (and needs, for a given
/// alignment).
fn short(fr: FrameRate, a: &Layer, b: &Layer, ra: i64, rb: i64, need: Option<(i64, i64)>) -> String {
    let secs = |f: i64| format!("{:.2} s", (fr.tick_of(f) - fr.tick_of(0)).seconds());
    let has = |f: i64| if f <= 0 { "no spare frames".to_string() } else { format!("only {} spare", secs(f)) };
    let tail = format!("`{}` has {} after its end", a.name, has(ra));
    let head = format!("`{}` has {} before its start", b.name, has(rb));
    let why = match need {
        Some((na, nb)) if na > ra && nb > rb => format!("{tail} and {head}"),
        Some((na, _)) if na > ra => tail,
        Some(_) => head,
        None => format!("{tail} and {head}"),
    };
    format!("no room for the transition without moving clips: {why}. Use a shorter transition, hold the first / last frame (fit: hold), or turn Ripple on")
}

/// The cut `b`'s handle transition stands on ([`effectcraft_project::edit_sequence::Transition::cut`], within the
/// overlap), `None` for one made by moving the clips or by a drop.
pub fn recorded_cut(a: &Layer, b: &Layer) -> Option<Tick> {
    let d = b.clip.as_ref()?.transition_in?.cut?;
    (a.out_point > b.in_point).then(|| (b.in_point + d).clamp(b.in_point, a.out_point))
}

/// Remove Transition on a handle transition: the outgoing parts that end with
/// `a` and the incoming parts that start with `b` go back to its cut (cutting the outgoing clip at
/// the incoming in point left the cut `floor(n / 2)` frames early). False (nothing changed) for a
/// transition with no recorded cut.
pub fn restore_cut(c: &mut Comp, a: LayerId, b: LayerId, a_group: &HashSet<LayerId>, b_mates: &[LayerId]) -> bool {
    let (Some(la), Some(lb)) = (c.layer(a), c.layer(b)) else { return false };
    let Some(cut) = recorded_cut(la, lb) else { return false };
    let (a_out, b_in) = (la.out_point, lb.in_point);
    for l in c.layers.iter_mut() {
        if (l.id == a || a_group.contains(&l.id)) && l.out_point == a_out && l.id != b {
            l.out_point = cut;
        }
        if (l.id == b || b_mates.contains(&l.id)) && l.in_point == b_in && l.id != a {
            l.in_point = cut;
        }
    }
    true
}

/// Set the edges of `plan`: the outgoing parts' out points and the incoming parts' in points.
pub fn apply_handle_overlap(c: &mut Comp, plan: &HandlePlan) {
    for l in c.layers.iter_mut() {
        if plan.a_parts.contains(&l.id) {
            l.out_point = plan.a_out;
        }
        if plan.b_parts.contains(&l.id) {
            l.in_point = plan.b_in;
        }
    }
}

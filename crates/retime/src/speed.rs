//! Time Remap maths of Layer ▸ Time ▸ Stretch to Playhead, Add Speed Point and Reset Time:
//! turning a layer's Time Remap on, rescaling its keys, inserting a key that leaves the curve
//! unchanged (the exact split of a Bezier segment) and measuring the source range a layer shows.
//! The engine's `retime` module owns the commands and the sequence-aware shells around them.

use effectcraft_keyframe::curve::{SegmentEase, segment_ease};
use effectcraft_keyframe::{Ease, Interp, Keyframe, Value as KV};
use effectcraft_project::build::Ids;
use effectcraft_project::{Layer, LayerSource, Node, ParamUi, Property};
use effectcraft_time::{FrameRate, Tick};

/// Layers whose source has its own time (precomps and footage) can be remapped.
pub fn remappable(l: &Layer) -> bool {
    matches!(l.source, LayerSource::Comp { .. } | LayerSource::Footage { .. })
}

/// `d` scaled by `k`, to the nearest tick.
pub fn scale(d: Tick, k: f64) -> Tick {
    Tick((d.0 as f64 * k).round() as i64)
}

/// Turn Time Remap on with the keys `layer.enableTimeRemap` gives it (in and out point showing
/// what they showed, the last key holding the source end exclusive; a layer extended past its
/// source's end ends its remap there; a reversed layer keeps showing what it showed). False when
/// it was already on.
pub fn ensure_remap(l: &mut Layer, src_end: Option<Tick>, next: &mut u64) -> bool {
    if l.props.get("timeRemap").is_some() {
        return false;
    }
    let mut pr = Ids(next).prop("timeRemap", "Time Remap", KV::Scalar(0.0)).with_ui(ParamUi::Number);
    let (lin, lout) = (l.layer_time(l.in_point), l.layer_time(l.out_point));
    let (a, mut b) = (lin.min(lout), lin.max(lout));
    if let Some(end) = src_end
        && lin <= lout
        && end > a
    {
        b = b.min(end);
    }
    pr.value = KV::Scalar(lin.seconds());
    // Identity keys for a reversed layer too (as `layer.enableTimeRemap`); the last
    // frame's source time at the out point's key shifted the frames between by part of a frame.
    pr.keys = vec![Keyframe::new(a, KV::Scalar(a.seconds())), Keyframe::new(b, KV::Scalar(b.seconds()))];
    pr.keys.dedup_by_key(|k| k.time);
    l.props.children.insert(0, Node::Prop(pr));
    true
}

/// Every key of `pr` scaled in time about `anchor` (layer time) by `k`; temporal ease speeds are
/// divided by `k` and influences kept, so the curve keeps its shape.
pub fn scale_keys(pr: &mut Property, anchor: Tick, k: f64) {
    for key in &mut pr.keys {
        key.time = anchor + scale(key.time - anchor, k);
        for e in key.in_ease.iter_mut().chain(key.out_ease.iter_mut()) {
            e.speed /= k;
        }
    }
    pr.keys.sort_by_key(|k| k.time);
    pr.keys.dedup_by_key(|k| k.time);
}

/// The parameter u (0..1) where the cubic with control x values `px` (increasing) reaches `x`.
fn solve_u(px: [f64; 4], x: f64) -> f64 {
    let (mut lo, mut hi) = (0.0, 1.0);
    for _ in 0..80 {
        let mid = (lo + hi) * 0.5;
        if cubic(px, mid) < x {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    (lo + hi) * 0.5
}

fn cubic(p: [f64; 4], u: f64) -> f64 {
    let v = 1.0 - u;
    v * v * v * p[0] + 3.0 * v * v * u * p[1] + 3.0 * v * u * u * p[2] + u * u * u * p[3]
}

/// De Casteljau: the control points of the parts `0..u` and `u..1` of a 1-D cubic.
fn split(p: [f64; 4], u: f64) -> ([f64; 4], [f64; 4]) {
    let l = |a: f64, b: f64| a + (b - a) * u;
    let (a, b, c) = (l(p[0], p[1]), l(p[1], p[2]), l(p[2], p[3]));
    let (d, e) = (l(a, b), l(b, c));
    let m = l(d, e);
    ([p[0], a, d, m], [m, e, c, p[3]])
}

/// A key side whose handle is `dx` (fraction of the whole segment) and `dy` (value) away from its
/// key, on a part `span` (fraction) of a segment `dt` seconds long.
fn side(dx: f64, dy: f64, span: f64, dt: f64) -> Ease {
    if dx <= 1e-12 || span <= 1e-12 {
        return Ease { speed: 0.0, influence: effectcraft_keyframe::curve::MIN_INFLUENCE };
    }
    Ease { speed: dy / (dx * dt), influence: (dx / span).clamp(0.0, 1.0) }
}

/// Insert a key at `t` that leaves the curve's values unchanged: linear inside a linear segment,
/// the exact split of a Bezier one, a hold inside a hold, flat before the first key and after the
/// last. False when a key is already there.
pub fn insert_point(keys: &mut Vec<Keyframe>, t: Tick) -> bool {
    if keys.iter().any(|k| k.time == t) {
        return false;
    }
    let i = keys.partition_point(|k| k.time < t);
    let (Some(first), Some(last)) = (keys.first(), keys.last()) else { return false };
    if i == 0 {
        let k = Keyframe::new(t, first.value.clone()).hold();
        // An end key plays its stored eases even when auto-Bezier; between two keys it would take
        // its neighbours' slope instead, so it keeps what it plays now.
        if let Some(f) = keys.first_mut() {
            f.auto_bezier = false;
        }
        keys.insert(0, k);
        return true;
    }
    if i >= keys.len() {
        let v = last.value.clone();
        if let Some(l) = keys.last_mut() {
            if l.out_interp == Interp::Bezier {
                // Its out side only shapes the new (flat) segment.
                l.out_interp = Interp::Linear;
            }
            // As above: no longer an end key.
            l.auto_bezier = false;
        }
        keys.push(Keyframe::new(t, v));
        return true;
    }
    let a = i - 1;
    // Auto-Bezier neighbours take their slope from their neighbours, which change: freeze what
    // they play now.
    for j in [a, i] {
        if keys.get(j).is_some_and(|k| k.auto_bezier) {
            let ins = effectcraft_keyframe::side_ease(keys, j, 0, false, false);
            let outs = effectcraft_keyframe::side_ease(keys, j, 0, false, true);
            if let Some(k) = keys.get_mut(j) {
                if let (Interp::Bezier, Some(e)) = (k.in_interp, ins) {
                    k.in_ease = vec![e];
                }
                if let (Interp::Bezier, Some(e)) = (k.out_interp, outs) {
                    k.out_ease = vec![e];
                }
                k.auto_bezier = false;
            }
        }
    }
    let Some(v) = effectcraft_keyframe::evaluate(keys, t, false) else { return false };
    let (Some(ka), Some(kb)) = (keys.get(a), keys.get(i)) else { return false };
    let mut key = Keyframe::new(t, v);
    let lin = ka.out_interp == Interp::Linear && kb.in_interp != Interp::Bezier;
    match segment_ease(keys, a, 0, false) {
        // A hold (or a value that doesn't interpolate): the new key holds too.
        None => key.out_interp = Interp::Hold,
        Some(_) if lin => {}
        Some(se) => {
            if let (KV::Scalar(v0), KV::Scalar(v1)) = (&ka.value, &kb.value) {
                let x = (t - ka.time).seconds() / se.dt;
                let (out_a, in_m, out_m, in_b, vm) = split_segment(se, *v0, *v1, x);
                key = Keyframe::new(t, KV::Scalar(vm));
                key.in_interp = Interp::Bezier;
                key.out_interp = Interp::Bezier;
                key.in_ease = vec![in_m];
                key.out_ease = vec![out_m];
                key.continuous = true;
                if let Some(k) = keys.get_mut(a) {
                    k.out_interp = Interp::Bezier;
                    k.out_ease = vec![out_a];
                }
                if let Some(k) = keys.get_mut(i) {
                    k.in_interp = Interp::Bezier;
                    k.in_ease = vec![in_b];
                }
            }
        }
    }
    keys.insert(i, key);
    true
}

/// The Bezier segment `se` from `v0` to `v1` split at time fraction `x`: the first key's out
/// ease, the new key's in and out eases, the second key's in ease and the new key's value.
pub fn split_segment(se: SegmentEase, v0: f64, v1: f64, x: f64) -> (Ease, Ease, Ease, Ease, f64) {
    let dt = se.dt;
    let (i0, i1) = (se.out.influence.clamp(0.0, 1.0), se.inn.influence.clamp(0.0, 1.0));
    let px = [0.0, i0, 1.0 - i1, 1.0];
    let py = [v0, v0 + se.out.speed * i0 * dt, v1 - se.inn.speed * i1 * dt, v1];
    let u = solve_u(px, x);
    let ((lx, rx), (ly, ry)) = (split(px, u), split(py, u));
    let vm = ly[3];
    let (xl, xr) = (lx[3], 1.0 - lx[3]);
    (
        side(lx[1] - lx[0], ly[1] - ly[0], xl, dt),
        side(lx[3] - lx[2], ly[3] - ly[2], xl, dt),
        side(rx[1] - rx[0], ry[1] - ry[0], xr, dt),
        side(rx[3] - rx[2], ry[3] - ry[2], xr, dt),
        vm,
    )
}

/// The source range `[s0, s1)` a layer shows over its in..out (sampled per comp frame), one comp
/// frame past the last time shown; a held remap (Freeze Frame) gives the layer's span without it.
pub fn shown_range(l: &Layer, fr: FrameRate, source_time: &dyn Fn(Tick) -> Tick) -> Option<(Tick, Tick)> {
    let fd = fr.frame_duration();
    if fd <= Tick::ZERO {
        return None;
    }
    let (f0, f1) = (fr.frame_at(l.in_point), fr.frame_at(l.out_point - Tick(1)));
    let (mut lo, mut hi) = (Tick::MAX, Tick::MIN);
    // Long layers are sampled at most this many times (a 9-hour layer at 60 fps).
    const MAX_SAMPLES: i64 = 2_000_000;
    let step = ((f1 - f0 + 1) / MAX_SAMPLES).max(1);
    let mut f = f0;
    while f <= f1 {
        let st = source_time(fr.tick_of(f).max(l.in_point));
        lo = lo.min(st);
        hi = hi.max(st);
        f = f.saturating_add(step);
    }
    if lo > hi {
        return None;
    }
    let tol = Tick(fd.0 / 1000);
    if l.props.get("timeRemap").is_some() && hi - lo <= tol {
        let (a, b) = (l.layer_time(l.in_point), l.layer_time(l.out_point));
        return Some((a.min(b), a.max(b)));
    }
    let frames = (hi - lo + tol).0 / fd.0 + 1;
    Some((lo, lo + Tick(fd.0.saturating_mul(frames))))
}

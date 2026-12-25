//! Hollistic: transition curve presets for one side of a keyframe (right-click a keyframe ▸
//! Curve After Keyframe / Curve Before Keyframe / Curve on Both Sides, `keys.curve`).
//!
//! A preset shapes the change *leaving* a key ([`Side::After`], its outgoing side, toward the next
//! key), *arriving* at it ([`Side::Before`], its incoming side, from the previous key) or both.
//! Nothing is a fixed speed: each Bezier preset is a handle in the segment's normalised progress
//! square, `(influence, speed ÷ average speed)`, and the stored [`Ease`] is computed from the
//! neighbouring key on that side: its time spacing gives the average speed's duration and its value
//! change (per dimension, or the motion-path length for spatial values, or 1 for shapes and
//! gradients eased as overall progress) gives the change. So the same preset plays the same shape
//! on opacity 0–100, an angle, a 2D position, a colour or a mask path, and at any key spacing.
//!
//! | Preset | Influence | Speed ÷ average | Plays like |
//! |---|---|---|---|
//! | Linear | — | — | a straight change (Linear side) |
//! | Smooth | 33.3 % | 0 | Easy Ease: starts or stops gently |
//! | Slow | 50 % | 0.25 | a long, gentle start or stop |
//! | Very Slow | 75 % | 0 | a very long start or stop |
//! | Fast | 33.3 % | 2.25 | leaves or arrives quickly, then slows |
//! | Very Fast | 20 % | 4.5 | a sharp jump next to the key |
//! | Overshoot | 50 % | −1.2 | after: pulls back first; before: passes the key and settles back |
//! | Hold | — | — | after: keeps this value until the next key; before: keeps the previous key's value until this one |
//!
//! Bounce and Elastic need several wiggles per segment, which one cubic segment can't play, so
//! they are not presets here (the Curves panel's Ease tab bakes them into extra keys).
//!
//! Spatial values (a Position on its motion path) move along the path and can't leave it, so
//! Overshoot there arrives early and waits (or waits, then leaves) instead of passing the key.

use crate::{Ease, Interp, Keyframe, Value, secs, side_ease, spatial_segment_length};

/// A transition curve preset for a keyframe side.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Curve {
    Linear,
    Smooth,
    Slow,
    VerySlow,
    Fast,
    VeryFast,
    Overshoot,
    Hold,
}

impl Curve {
    /// Every preset, in menu order.
    pub const ALL: [Curve; 8] = [Curve::Linear, Curve::Smooth, Curve::Slow, Curve::VerySlow, Curve::Fast, Curve::VeryFast, Curve::Overshoot, Curve::Hold];

    /// The `keys.curve` id.
    pub fn id(self) -> &'static str {
        match self {
            Curve::Linear => "linear",
            Curve::Smooth => "smooth",
            Curve::Slow => "slow",
            Curve::VerySlow => "verySlow",
            Curve::Fast => "fast",
            Curve::VeryFast => "veryFast",
            Curve::Overshoot => "overshoot",
            Curve::Hold => "hold",
        }
    }

    /// The menu label.
    pub fn label(self) -> &'static str {
        match self {
            Curve::Linear => "Linear",
            Curve::Smooth => "Smooth",
            Curve::Slow => "Slow",
            Curve::VerySlow => "Very Slow",
            Curve::Fast => "Fast",
            Curve::VeryFast => "Very Fast",
            Curve::Overshoot => "Overshoot",
            Curve::Hold => "Hold",
        }
    }

    /// A preset by id or label, ignoring case, spaces, `-` and `_` (`veryFast`, `very fast`,
    /// `very-fast`). `easyEase` and `ease` are Smooth.
    pub fn parse(s: &str) -> Option<Curve> {
        let k: String = s.chars().filter(|c| !matches!(c, ' ' | '-' | '_')).flat_map(char::to_lowercase).collect();
        if matches!(k.as_str(), "easyease" | "ease") {
            return Some(Curve::Smooth);
        }
        Curve::ALL.into_iter().find(|c| c.id().to_ascii_lowercase() == k)
    }

    /// The Bezier handle of the preset, `(influence 0..1, speed ÷ the segment's average speed)`;
    /// `None` for Linear and Hold, which aren't Bezier sides.
    pub fn handle(self) -> Option<(f64, f64)> {
        Some(match self {
            Curve::Linear | Curve::Hold => return None,
            Curve::Smooth => (1.0 / 3.0, 0.0),
            Curve::Slow => (0.5, 0.25),
            Curve::VerySlow => (0.75, 0.0),
            Curve::Fast => (1.0 / 3.0, 2.25),
            Curve::VeryFast => (0.2, 4.5),
            Curve::Overshoot => (0.5, -1.2),
        })
    }
}

/// Which side of a keyframe a preset shapes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Side {
    /// The incoming side: the change from the previous key.
    Before,
    /// The outgoing side: the change toward the next key.
    After,
    Both,
}

impl Side {
    pub const ALL: [Side; 3] = [Side::After, Side::Before, Side::Both];

    pub fn id(self) -> &'static str {
        match self {
            Side::Before => "before",
            Side::After => "after",
            Side::Both => "both",
        }
    }

    /// `before` (or `in`), `after` (or `out`), `both`.
    pub fn parse(s: &str) -> Option<Side> {
        match s.trim().to_ascii_lowercase().as_str() {
            "before" | "in" | "incoming" => Some(Side::Before),
            "after" | "out" | "outgoing" => Some(Side::After),
            "both" => Some(Side::Both),
            _ => None,
        }
    }

    fn before(self) -> bool {
        matches!(self, Side::Before | Side::Both)
    }

    fn after(self) -> bool {
        matches!(self, Side::After | Side::Both)
    }
}

/// The average speed per ease dimension of the segment between `keys[a]` and `keys[a + 1]` (value
/// units per second; the motion-path length for spatial values, progress for shapes), or `None`
/// when the segment is missing or has no duration.
fn average_speeds(keys: &[Keyframe], a: usize, spatial: bool, n: usize) -> Option<Vec<f64>> {
    let (ka, kb) = (keys.get(a)?, keys.get(a.checked_add(1)?)?);
    let dt = secs(kb.time) - secs(ka.time);
    if !(dt > 0.0 && dt.is_finite()) {
        return None;
    }
    if spatial {
        return Some(vec![spatial_segment_length(keys, a) / dt]);
    }
    let (ca, cb) = (ka.value.components(), kb.value.components());
    if ca.is_empty() || ca.len() != cb.len() {
        // Shapes and gradients ease their overall progress (0 → 1).
        return Some(vec![1.0 / dt; n]);
    }
    Some((0..n).map(|d| (cb.get(d).unwrap_or(&0.0) - ca.get(d).unwrap_or(&0.0)) / dt).collect())
}

/// The eases of a Bezier preset side for a segment with these average speeds; non-finite results
/// (a hostile value) become a still ease.
fn preset_eases(handle: (f64, f64), avg: &[f64]) -> Vec<Ease> {
    let (influence, ratio) = handle;
    avg.iter()
        .map(|a| {
            let speed = ratio * a;
            Ease { speed: if speed.is_finite() { speed } else { 0.0 }, influence }
        })
        .collect()
}

/// Apply `curve` to `side` of `keys[i]` (a property's sorted keys; `spatial` is the property's
/// flag). Returns how many sides now shape a segment: a side without a neighbouring key is set
/// too (so later neighbours inherit it) but not counted; 0 when `i` is missing or the value doesn't
/// interpolate (text, checkboxes, menus always hold).
///
/// - An auto-Bezier key first keeps the eases it plays on both sides (they become ordinary Bezier
///   sides), so changing one side leaves the other as it was; continuous is turned off (the sides
///   now differ).
/// - Hold *after* sets the key's outgoing side to Hold. Hold *before* holds the previous key's
///   value until this key: the previous key's outgoing side and this key's incoming side become
///   Hold.
/// - Any other preset *before* a previous key that holds turns that hold off (to Linear), or the
///   preset would have no segment to shape; *after*, a held incoming side of the next key becomes
///   Linear too, so the icons match what plays.
pub fn apply_curve(keys: &mut [Keyframe], i: usize, spatial: bool, curve: Curve, side: Side) -> usize {
    let Some(k) = keys.get(i) else { return 0 };
    if !k.value.interpolates() {
        return 0;
    }
    let is_spatial = spatial && matches!(k.value, Value::Vec2(_) | Value::Vec3(_));
    let n = if is_spatial { 1 } else { k.value.dims().max(1) };
    let has_prev = i > 0;
    let has_next = i.checked_add(1).is_some_and(|j| j < keys.len());
    // Keep what an auto-Bezier key plays before it stops being one.
    if k.auto_bezier {
        let ins: Vec<Ease> = (0..n).filter_map(|d| side_ease(keys, i, d, spatial, false)).collect();
        let outs: Vec<Ease> = (0..n).filter_map(|d| side_ease(keys, i, d, spatial, true)).collect();
        if let Some(k) = keys.get_mut(i) {
            if ins.len() == n {
                k.in_ease = ins;
            }
            if outs.len() == n {
                k.out_ease = outs;
            }
            k.auto_bezier = false;
        }
    }
    let before_avg = if has_prev { average_speeds(keys, i - 1, is_spatial, n) } else { None };
    let after_avg = if has_next { average_speeds(keys, i, is_spatial, n) } else { None };
    let mut changed = 0;
    if side.before() {
        if has_prev {
            changed += 1;
            if let Some(prev) = keys.get_mut(i - 1) {
                if curve == Curve::Hold {
                    prev.out_interp = Interp::Hold;
                } else if prev.out_interp == Interp::Hold {
                    prev.out_interp = Interp::Linear;
                }
            }
        }
        if let Some(k) = keys.get_mut(i) {
            set_side(k, false, curve, before_avg.as_deref().unwrap_or(&vec![0.0; n]));
        }
    }
    if side.after() {
        if has_next {
            changed += 1;
            if let Some(next) = keys.get_mut(i + 1)
                && curve != Curve::Hold
                && next.in_interp == Interp::Hold
            {
                next.in_interp = Interp::Linear;
            }
        }
        if let Some(k) = keys.get_mut(i) {
            set_side(k, true, curve, after_avg.as_deref().unwrap_or(&vec![0.0; n]));
        }
    }
    if let Some(k) = keys.get_mut(i) {
        k.continuous = false;
    }
    changed
}

/// One side of `k` (`out` = outgoing) to `curve`, for a segment with average speeds `avg`.
fn set_side(k: &mut Keyframe, out: bool, curve: Curve, avg: &[f64]) {
    let (interp, ease) = match curve.handle() {
        None if curve == Curve::Hold => (Interp::Hold, None),
        None => (Interp::Linear, Some(vec![])),
        Some(h) => (Interp::Bezier, Some(preset_eases(h, avg))),
    };
    if out {
        k.out_interp = interp;
        if let Some(e) = ease {
            k.out_ease = e;
        }
    } else {
        k.in_interp = interp;
        if let Some(e) = ease {
            k.in_ease = e;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{evaluate, segment_value};
    use effectcraft_time::Tick;

    fn key(t: f64, v: Value) -> Keyframe {
        Keyframe::new(Tick::from_seconds_f64(t), v)
    }

    fn scalar(keys: &[Keyframe], t: f64) -> f64 {
        match evaluate(keys, Tick::from_seconds_f64(t), false) {
            Some(Value::Scalar(v)) => v,
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn parse_accepts_ids_labels_and_aliases() {
        for c in Curve::ALL {
            assert_eq!(Curve::parse(c.id()), Some(c));
            assert_eq!(Curve::parse(c.label()), Some(c));
        }
        assert_eq!(Curve::parse("very-fast"), Some(Curve::VeryFast));
        assert_eq!(Curve::parse("easyEase"), Some(Curve::Smooth));
        assert_eq!(Curve::parse("bounce"), None);
        assert_eq!(Side::parse("in"), Some(Side::Before));
        assert_eq!(Side::parse("OUT"), Some(Side::After));
        assert_eq!(Side::parse("sideways"), None);
    }

    /// The same preset plays the same progress on any range and any spacing: the speeds come from
    /// the neighbour, not from fixed numbers.
    #[test]
    fn presets_scale_with_value_change_and_spacing() {
        for curve in [Curve::Smooth, Curve::Slow, Curve::VerySlow, Curve::Fast, Curve::VeryFast, Curve::Overshoot] {
            let progress = |dv: f64, dt: f64| {
                let mut keys = vec![key(0.0, Value::Scalar(10.0)), key(dt, Value::Scalar(10.0 + dv))];
                assert_eq!(apply_curve(&mut keys, 0, false, curve, Side::After), 1);
                (scalar(&keys, dt * 0.3) - 10.0) / dv
            };
            let a = progress(1.0, 1.0);
            for (dv, dt) in [(100.0, 1.0), (-360.0, 0.25), (0.01, 7.0)] {
                assert!((progress(dv, dt) - a).abs() < 1e-6, "{curve:?} dv {dv} dt {dt}: {} vs {a}", progress(dv, dt));
            }
        }
    }

    #[test]
    fn fast_moves_further_early_than_smooth_and_slow() {
        let at = |curve: Curve| {
            let mut keys = vec![key(0.0, Value::Scalar(0.0)), key(2.0, Value::Scalar(100.0))];
            apply_curve(&mut keys, 0, false, curve, Side::After);
            scalar(&keys, 0.4)
        };
        let (vf, f, l, sm, sl, vs) = (at(Curve::VeryFast), at(Curve::Fast), at(Curve::Linear), at(Curve::Smooth), at(Curve::Slow), at(Curve::VerySlow));
        assert!(vf > f && f > l && l > sm && l > sl && sm > vs, "{vf} {f} {l} {sm} {sl} {vs}");
        assert!((l - 20.0).abs() < 1e-6);
        // Overshoot after a key pulls back first.
        assert!(at(Curve::Overshoot) < 0.0);
    }

    #[test]
    fn overshoot_before_a_key_passes_it_and_settles_back() {
        let mut keys = vec![key(0.0, Value::Scalar(0.0)), key(1.0, Value::Scalar(50.0))];
        apply_curve(&mut keys, 1, false, Curve::Overshoot, Side::Before);
        let peak = (1..100).map(|j| scalar(&keys, j as f64 / 100.0)).fold(f64::MIN, f64::max);
        assert!(peak > 52.0, "{peak}");
        assert!((scalar(&keys, 1.0) - 50.0).abs() < 1e-9);
    }

    #[test]
    fn sides_touch_only_their_segment() {
        let mut keys = vec![key(0.0, Value::Scalar(0.0)), key(1.0, Value::Scalar(100.0)), key(2.0, Value::Scalar(0.0))];
        let lin_before = scalar(&keys, 0.5);
        assert_eq!(apply_curve(&mut keys, 1, false, Curve::Smooth, Side::After), 1);
        assert_eq!((keys[1].in_interp, keys[1].out_interp), (Interp::Linear, Interp::Bezier));
        assert!((scalar(&keys, 0.5) - lin_before).abs() < 1e-9);
        // Smooth after a key: still at the start; the falling segment's speed is relative to it.
        assert_eq!(keys[1].out_ease[0], Ease { speed: 0.0, influence: 1.0 / 3.0 });
        apply_curve(&mut keys, 1, false, Curve::Fast, Side::Before);
        assert!((keys[1].in_ease[0].speed - 225.0).abs() < 1e-9, "{:?}", keys[1].in_ease);
        apply_curve(&mut keys, 1, false, Curve::Fast, Side::After);
        assert!((keys[1].out_ease[0].speed + 225.0).abs() < 1e-9, "falling segment: {:?}", keys[1].out_ease);
        assert_eq!(apply_curve(&mut keys, 1, false, Curve::Linear, Side::Both), 2);
        assert!(keys[1].in_ease.is_empty() && keys[1].out_interp == Interp::Linear);
    }

    #[test]
    fn hold_before_holds_the_previous_value_and_any_other_preset_releases_it() {
        let mut keys = vec![key(0.0, Value::Scalar(0.0)), key(1.0, Value::Scalar(100.0))];
        apply_curve(&mut keys, 1, false, Curve::Hold, Side::Before);
        assert_eq!(keys[0].out_interp, Interp::Hold);
        assert_eq!(scalar(&keys, 0.9), 0.0);
        apply_curve(&mut keys, 1, false, Curve::Smooth, Side::Before);
        assert_eq!(keys[0].out_interp, Interp::Linear);
        assert!(scalar(&keys, 0.5) > 0.0);
        apply_curve(&mut keys, 0, false, Curve::Hold, Side::After);
        assert_eq!(scalar(&keys, 0.9), 0.0);
    }

    #[test]
    fn missing_neighbours_count_nothing() {
        let mut keys = vec![key(0.0, Value::Scalar(0.0)), key(1.0, Value::Scalar(1.0))];
        assert_eq!(apply_curve(&mut keys, 0, false, Curve::Smooth, Side::Before), 0);
        assert_eq!(apply_curve(&mut keys, 1, false, Curve::Smooth, Side::After), 0);
        assert_eq!(apply_curve(&mut keys, 0, false, Curve::Smooth, Side::Both), 1);
        assert_eq!(apply_curve(&mut keys, 9, false, Curve::Smooth, Side::Both), 0);
        let mut text = vec![key(0.0, Value::Bool(false)), key(1.0, Value::Bool(true))];
        assert_eq!(apply_curve(&mut text, 0, false, Curve::Smooth, Side::After), 0);
    }

    /// Colours and 2D values: one ease per dimension, each scaled by its own change, so every
    /// channel follows the same progress; a still channel stays still.
    #[test]
    fn multi_dimensional_values_ease_every_dimension_alike() {
        let mut keys = vec![key(0.0, Value::Color([0.0, 1.0, 0.5, 1.0])), key(1.0, Value::Color([1.0, 0.0, 0.5, 1.0]))];
        apply_curve(&mut keys, 0, false, Curve::Fast, Side::After);
        assert_eq!(keys[0].out_ease.len(), 4);
        let Value::Color(c) = segment_value(&keys, 0, Tick::from_seconds_f64(0.25), false) else { panic!() };
        assert!((c[0] - (1.0 - c[1])).abs() < 1e-9, "{c:?}");
        assert!((c[2] - 0.5).abs() < 1e-12 && (c[3] - 1.0).abs() < 1e-12);
        assert!(c[0] > 0.25);
    }

    /// A spatial Position eases along its path with one ease; an auto-Bezier key keeps the other
    /// side's ease when one side changes.
    #[test]
    fn spatial_and_auto_bezier_keys() {
        let mut keys = vec![key(0.0, Value::Vec2([0.0, 0.0])), key(1.0, Value::Vec2([300.0, 400.0])), key(3.0, Value::Vec2([300.0, 0.0]))];
        keys[1].auto_bezier = true;
        keys[1].in_interp = Interp::Bezier;
        keys[1].out_interp = Interp::Bezier;
        let before = evaluate(&keys, Tick::from_seconds_f64(0.5), true);
        apply_curve(&mut keys, 1, true, Curve::Fast, Side::After);
        assert!(!keys[1].auto_bezier);
        assert_eq!(keys[1].out_ease.len(), 1);
        assert!(keys[1].out_ease[0].speed > 0.0);
        assert_eq!(evaluate(&keys, Tick::from_seconds_f64(0.5), true), before, "the incoming side plays as it did");
    }
}

//! A clip's Audio Levels as one number, and shifting them (`clip.gain`, `audio.normalize`).

use effectcraft_keyframe::Value as KV;
use effectcraft_project::Layer;
use effectcraft_project::edit_sequence;
use effectcraft_time::Tick;

/// A layer's Audio Levels as one number (dB, the left channel), `None` without the
/// property.
pub fn level_db(l: &Layer) -> Option<f64> {
    l.props.prop(edit_sequence::LEVELS).map(|pr| match &pr.value {
        KV::Vec2(v) => v[0],
        KV::Scalar(v) => *v,
        _ => 0.0,
    })
}

/// Shift a layer's Audio Levels by `d` dB: the value and every key but the baked
/// fade keys (the sync re-bakes those from the new level), each channel kept within
/// `SILENT_DB … 24 dB`. `clip.gain` and `audio.normalize` share it.
pub fn shift_levels(l: &mut Layer, d: f64) {
    let baked: Vec<Tick> = l.clip.as_ref().map(|m| m.baked.iter().filter(|b| b.path == edit_sequence::LEVELS).map(|b| b.time).collect()).unwrap_or_default();
    let Some(pr) = l.props.prop_mut(edit_sequence::LEVELS) else { return };
    let to = |v: f64| (v + d).clamp(edit_sequence::SILENT_DB, 24.0);
    if !shift_value(&mut pr.value, to) {
        pr.value = KV::Vec2([to(0.0); 2]);
    }
    for k in pr.keys.iter_mut().filter(|k| !baked.contains(&k.time)) {
        shift_value(&mut k.value, to);
    }
}

/// Change a levels value, one number or left and right. False: it is neither.
fn shift_value(v: &mut KV, to: impl Fn(f64) -> f64) -> bool {
    match v {
        KV::Vec2(v) => *v = [to(v[0]), to(v[1])],
        KV::Scalar(v) => *v = to(*v),
        _ => return false,
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_number_and_two_channel_levels_both_shift_and_stop_at_the_limits() {
        let to = |v: f64| (v + 6.0).clamp(edit_sequence::SILENT_DB, 24.0);
        let mut one = KV::Scalar(-3.0);
        assert!(shift_value(&mut one, to));
        assert_eq!(one, KV::Scalar(3.0));
        let mut two = KV::Vec2([20.0, -10.0]);
        assert!(shift_value(&mut two, to));
        assert_eq!(two, KV::Vec2([24.0, -4.0]));
    }
}

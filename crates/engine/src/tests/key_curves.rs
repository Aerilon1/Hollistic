//! Hollistic: `keys.curve`, the transition curve presets for one side of a keyframe (Clip ▸
//! Keyframes ▸ Curve After Keyframe / Curve Before Keyframe / Curve on Both Sides).

use effectcraft_keyframe::{Interp, Value as KV};
use effectcraft_time::Tick;
use serde_json::json;

use super::timeline::{animate, prop, setup};

fn opacity_at(s: &crate::Session, l: u64, t: f64) -> f64 {
    let p = prop(s, l, "transform/opacity");
    match effectcraft_keyframe::evaluate(&p.keys, Tick::from_seconds_f64(t), false) {
        Some(KV::Scalar(v)) => v,
        other => panic!("{other:?}"),
    }
}

fn select(s: &mut crate::Session, l: u64, path: &str, times: &[f64]) {
    let keys: Vec<_> = times.iter().map(|t| json!({"layer": l, "prop": path, "time": t})).collect();
    s.execute("keys.select", json!({"keys": keys})).unwrap();
}

/// One side, one undo step; the curve is computed from the neighbour (Fast leaves quickly whatever
/// the range); undo and redo restore it.
#[test]
fn keys_curve_shapes_one_side_in_one_undo_step() {
    let (mut s, l) = setup();
    animate(&mut s, l, "transform/opacity", &[(0.0, json!(0)), (1.0, json!(100)), (3.0, json!(20))]);
    select(&mut s, l, "transform/opacity", &[1.0]);
    let linear_mid_before = opacity_at(&s, l, 0.5);
    let r = s.execute("keys.curve", json!({"curve": "fast", "side": "after"})).unwrap();
    assert_eq!(r, json!({"curve": "fast", "side": "after", "keys": 1, "sides": 1}));
    let p = prop(&s, l, "transform/opacity");
    assert_eq!((p.keys[1].in_interp, p.keys[1].out_interp), (Interp::Linear, Interp::Bezier));
    // The falling segment (100 → 20 over 2 s, average -40/s): Fast leaves at 2.25× that.
    assert!((p.keys[1].out_ease[0].speed + 90.0).abs() < 1e-9, "{:?}", p.keys[1].out_ease);
    assert!((opacity_at(&s, l, 0.5) - linear_mid_before).abs() < 1e-9, "the side before is untouched");
    let linear = 100.0 - 40.0 * 0.5;
    assert!(opacity_at(&s, l, 1.5) < linear, "Fast drops further early: {}", opacity_at(&s, l, 1.5));
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(prop(&s, l, "transform/opacity").keys[1].out_interp, Interp::Linear);
    s.execute("edit.redo", json!({})).unwrap();
    assert_eq!(prop(&s, l, "transform/opacity").keys[1].out_interp, Interp::Bezier);
}

/// Hold before a key keeps the previous value until it; Smooth on both sides is Easy Ease; a key
/// without a neighbour on the asked side is refused with a reason and changes nothing.
#[test]
fn keys_curve_hold_before_both_sides_and_refusals() {
    let (mut s, l) = setup();
    animate(&mut s, l, "transform/opacity", &[(0.0, json!(0)), (1.0, json!(100)), (2.0, json!(50))]);
    select(&mut s, l, "transform/opacity", &[1.0]);
    s.execute("keys.curve", json!({"curve": "hold", "side": "before"})).unwrap();
    assert_eq!(opacity_at(&s, l, 0.9), 0.0);
    s.execute("keys.curve", json!({"curve": "Smooth"})).unwrap();
    let k = &prop(&s, l, "transform/opacity").keys;
    assert_eq!(k[0].out_interp, Interp::Linear, "the hold before was released");
    assert_eq!((k[1].in_ease[0].speed, k[1].out_ease[0].speed), (0.0, 0.0));
    assert!((k[1].in_ease[0].influence - 1.0 / 3.0).abs() < 1e-12);
    // The last key has nothing after it.
    select(&mut s, l, "transform/opacity", &[2.0]);
    let before = prop(&s, l, "transform/opacity");
    let e = s.execute("keys.curve", json!({"curve": "fast", "side": "after"})).unwrap_err().to_string();
    assert!(e.contains("after it"), "{e}");
    assert_eq!(prop(&s, l, "transform/opacity"), before);
    // Bad parameters say what is accepted.
    let e = s.execute("keys.curve", json!({"curve": "bounce"})).unwrap_err().to_string();
    assert!(e.contains("smooth") && e.contains("overshoot"), "{e}");
    let e = s.execute("keys.curve", json!({"curve": "fast", "side": "left"})).unwrap_err().to_string();
    assert!(e.contains("after | before | both"), "{e}");
}

/// Presets work on any value: a 2D position moving along its path, a colour, and keys of several
/// properties at once.
#[test]
fn keys_curve_works_on_position_and_several_properties() {
    let (mut s, l) = setup();
    animate(&mut s, l, "transform/position", &[(0.0, json!([0, 0])), (2.0, json!([300, 400]))]);
    animate(&mut s, l, "transform/scale", &[(0.0, json!([100, 100])), (2.0, json!([50, 200]))]);
    let keys = vec![
        json!({"layer": l, "prop": "transform/position", "time": 0.0}),
        json!({"layer": l, "prop": "transform/scale", "time": 0.0}),
        json!({"layer": l, "prop": "transform/scale", "time": 2.0}),
    ];
    s.execute("keys.select", json!({"keys": keys})).unwrap();
    let r = s.execute("keys.curve", json!({"curve": "veryFast", "side": "both"})).unwrap();
    assert_eq!(r["keys"], json!(3));
    assert_eq!(r["sides"], json!(3));
    let pos = prop(&s, l, "transform/position");
    assert_eq!(pos.keys[0].out_ease.len(), 1, "one ease along the motion path");
    assert!((pos.keys[0].out_ease[0].speed - 4.5 * 250.0).abs() < 1e-6, "{:?}", pos.keys[0].out_ease);
    let sc = prop(&s, l, "transform/scale");
    assert_eq!(sc.keys[0].out_ease.len(), sc.keys[0].value.dims());
    // Each dimension is scaled by its own change: x shrinks while y grows.
    assert!(sc.keys[0].out_ease[0].speed < 0.0 && sc.keys[0].out_ease[1].speed > 0.0);
    assert!(sc.keys[1].in_ease[0].speed < 0.0 && sc.keys[1].in_ease[1].speed > 0.0);
}

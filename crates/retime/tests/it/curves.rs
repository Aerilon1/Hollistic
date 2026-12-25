//! The Curve Editor's logic: the unit conversions moved from `engine`'s `tests_curves`, and
//! the preset library and curve maths exercised without a `Session`.

use effectcraft_keyframe::curve::{self, Bezier};
use effectcraft_keyframe::{Interp, Keyframe, Value as KV};
use effectcraft_retime::curves::{
    BuiltIn, Shape, UserPreset, apply_pair, builtin_presets, find_builtin, flow_json, influence_fraction, influence_percent, merge_presets, parse_library,
    stretch_range,
};
use effectcraft_retime::ease::bezier_eases;
use effectcraft_time::Tick;

fn near(a: Bezier, b: Bezier, tol: f64) -> bool {
    a.iter().zip(b).all(|(x, y)| (x - y).abs() <= tol)
}

/// `keys.easePreset`'s conversion and `keyframe::curve`'s are the same, so curves read back
/// exactly whichever command applied them.
#[test]
fn ease_preset_and_curve_conversions_agree() {
    let mut x: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut next = || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x >> 11) as f64 / (1u64 << 53) as f64
    };
    for _ in 0..5000 {
        let b = [next(), next() * 3.0 - 1.0, next(), next() * 3.0 - 1.0];
        let (dv, dt) = (next() * 400.0 - 200.0, 0.05 + next() * 10.0);
        let (o1, i1) = bezier_eases(b, dv, dt);
        let (o2, i2) = curve::bezier_to_eases(b, dv, dt);
        assert_eq!((o1, i1), (o2, i2));
        if dv.abs() > 1e-6 && (0.001..=0.999).contains(&b[0]) && (0.001..=0.999).contains(&b[2]) {
            assert!(near(curve::ease_to_bezier(o1, i1, dv, dt).unwrap(), b, 1e-9));
        }
    }
    assert!((influence_percent(influence_fraction(42.0)) - 42.0).abs() < 1e-12);
    assert_eq!(influence_fraction(0.0), 0.001);
}

#[test]
fn built_ins_start_with_the_ease_presets_and_end_with_bounce_and_elastic() {
    let all: &[BuiltIn] = builtin_presets();
    assert_eq!(all.first().map(|b| b.id), Some("linear"));
    assert!(matches!(all.last().map(|b| b.shape), Some(Shape::Function(_))));
    // Ids and names compare loosely: letters and digits, any case.
    for name in ["ease-in-out-cubic", "Cubic In Out", "easeInOutCubic", "m3 standard"] {
        assert!(find_builtin(name).is_some(), "{name}");
    }
    assert!(find_builtin("  ").is_none() && find_builtin("my own").is_none());
}

fn preset(name: &str, b: Bezier) -> UserPreset {
    UserPreset { name: name.into(), bezier: b, tags: vec![], favourite: false }
}

#[test]
fn merging_skips_built_in_duplicates_and_numbers_clashing_names() {
    let mut lib = vec![preset("Snap", [0.2, 0.9, 0.3, 1.0])];
    let incoming = vec![
        // Equal to a built-in: skipped.
        preset("Ease In Out Cubic", [0.65, 0.0, 0.35, 1.0]),
        // A built-in's name with another curve: numbered.
        preset("Ease In Out Cubic", [0.1, 0.2, 0.3, 0.4]),
        // A user preset's name with another curve: numbered, or replaced.
        preset("snap", [0.5, 0.0, 0.5, 1.0]),
    ];
    let m = merge_presets(&mut lib, incoming.clone(), false);
    assert_eq!((m.added, m.replaced, m.skipped), (2, 0, 1));
    let names: Vec<&str> = lib.iter().map(|u| u.name.as_str()).collect();
    assert_eq!(names, ["Snap", "Ease In Out Cubic 2", "snap 2"]);
    assert_eq!(m.renamed.len(), 2);

    let mut lib = vec![preset("Snap", [0.2, 0.9, 0.3, 1.0])];
    let m = merge_presets(&mut lib, vec![preset("snap", [0.5, 0.0, 0.5, 1.0])], true);
    assert_eq!((m.added, m.replaced, m.skipped), (0, 1, 0));
    assert_eq!(lib[0].bezier, [0.5, 0.0, 0.5, 1.0]);
}

#[test]
fn a_library_round_trips_through_flow_json() {
    let lib = vec![UserPreset { name: "Snap".into(), bezier: [0.2, 0.9, 0.3, 1.0], tags: vec!["ui".into()], favourite: true }];
    assert_eq!(parse_library(&flow_json(&lib)), lib);
    assert!(parse_library("not json").is_empty());
    assert_eq!(parse_library(r#"{"presets": {"A": [0.1, 0.2, 0.3, 0.4]}}"#)[0].name, "A");
}

fn keys(times: &[f64], values: &[f64]) -> Vec<Keyframe> {
    times.iter().zip(values).map(|(t, v)| Keyframe::new(Tick::from_seconds_f64(*t), KV::Scalar(*v))).collect()
}

#[test]
fn a_straight_curve_makes_both_sides_linear_and_others_bezier() {
    let mut k = keys(&[0.0, 2.0], &[0.0, 10.0]);
    assert!(apply_pair(&mut k, 0, [0.0, 0.0, 1.0, 1.0], None, false));
    assert_eq!((k[0].out_interp, k[1].in_interp), (Interp::Linear, Interp::Linear));
    assert!(apply_pair(&mut k, 0, [0.65, 0.0, 0.35, 1.0], None, false));
    assert_eq!((k[0].out_interp, k[1].in_interp), (Interp::Bezier, Interp::Bezier));
    assert!(near(curve::segment_bezier(&k, 0, 0, false).unwrap(), [0.65, 0.0, 0.35, 1.0], 1e-9));
    // No second key, no duration, a value that doesn't change nothing to ease.
    assert!(!apply_pair(&mut k, 1, [0.0, 0.0, 1.0, 1.0], None, false));
    let mut same_time = keys(&[1.0, 1.0], &[0.0, 1.0]);
    assert!(!apply_pair(&mut same_time, 0, [0.4, 0.0, 0.2, 1.0], None, false));
}

#[test]
fn stretching_refuses_a_span_that_would_pass_the_next_key() {
    let mut k = keys(&[0.0, 1.0, 1.5], &[0.0, 5.0, 9.0]);
    let err = stretch_range(&mut k, 0, 1, Tick::from_seconds_f64(2.0).0).unwrap_err();
    assert!(err.contains("would pass the next one at 1.500 s"), "{err}");
    assert_eq!(stretch_range(&mut k, 0, 1, 0).unwrap_err(), "stretch: the duration must be positive");
    stretch_range(&mut k, 0, 1, Tick::from_seconds_f64(1.25).0).unwrap();
    assert_eq!(k[1].time, Tick::from_seconds_f64(1.25));
}

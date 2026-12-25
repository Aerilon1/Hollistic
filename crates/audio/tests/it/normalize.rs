use effectcraft_audio::Fault;
use effectcraft_audio::normalize::{Mode, check_levels, plan_gain, summary};
use effectcraft_effects::loudness::Snapshot;
use effectcraft_project::LayerId;
use serde_json::json;

#[test]
fn plan_gain_follows_the_mode_and_the_ceiling() {
    let snap = |integrated: Option<f64>, tp: Option<f64>, sp: Option<f64>| Snapshot { integrated, true_peak: tp, sample_peak: sp, ..Default::default() };
    // Loudness: the difference to the target, held back when the true peak would pass the ceiling.
    assert_eq!(plan_gain(Mode::Loudness, -16.0, -1.0, true, &snap(Some(-30.0), Some(-20.0), None)), Ok((-30.0, 14.0, false)));
    assert_eq!(plan_gain(Mode::Loudness, -16.0, -1.0, true, &snap(Some(-30.0), Some(-6.0), None)), Ok((-30.0, 5.0, true)));
    assert!(plan_gain(Mode::Loudness, -16.0, -1.0, true, &snap(None, Some(-6.0), None)).is_err());
    // Peak: true peak by default, sample peak without; silence can't be measured.
    assert_eq!(plan_gain(Mode::Peak, -1.0, -1.0, true, &snap(None, Some(-10.0), Some(-11.0))), Ok((-10.0, 9.0, false)));
    assert_eq!(plan_gain(Mode::Peak, -1.0, -1.0, false, &snap(None, Some(-10.0), Some(-11.0))), Ok((-11.0, 10.0, false)));
    assert!(plan_gain(Mode::Peak, -1.0, -1.0, true, &snap(None, None, None)).is_err());
    assert!(plan_gain(Mode::Peak, -1.0, -1.0, true, &snap(None, Some(-120.0), Some(-120.0))).is_err());
}

#[test]
fn modes_parse_by_name() {
    assert_eq!(Mode::parse("loudness"), Some(Mode::Loudness));
    assert_eq!(Mode::parse("peak"), Some(Mode::Peak));
    assert_eq!(Mode::parse("rms"), None);
    assert_eq!(Mode::Peak.name(), "peak");
}

#[test]
fn target_and_ceiling_are_range_checked() {
    assert!(check_levels(-16.0, -1.0).is_ok());
    assert!(check_levels(0.0, -30.0).is_ok());
    for (t, c) in [(3.0, -1.0), (-90.0, -1.0), (-16.0, -31.0), (-16.0, 2.0), (f64::NAN, -1.0), (-16.0, f64::INFINITY)] {
        assert!(matches!(check_levels(t, c), Err(Fault::Bad(_))), "{t} {c}");
    }
    assert_eq!(check_levels(-90.0, -1.0), Err(Fault::bad("target: a number from -70 to 0")));
}

#[test]
fn the_summary_lists_layers_skips_and_says_what_limited_them() {
    let plans = vec![(vec![LayerId(1), LayerId(2)], -30.0, 14.0, false), (vec![LayerId(3)], -20.0, 4.0, true)];
    let unmeasurable = vec![(vec![LayerId(4)], "silent")];
    let r = summary(Mode::Loudness, -16.0, true, false, &plans, &unmeasurable, vec![json!({"layer": 9, "reason": "no audio"})]);
    assert_eq!(r["mode"], json!("loudness"));
    assert_eq!(r["layers"].as_array().map(Vec::len), Some(3));
    assert_eq!(r["layers"][2]["limited"], json!(true));
    assert!(r["layers"][0].get("limited").is_none());
    assert_eq!(r["skipped"], json!([{"layer": 9, "reason": "no audio"}, {"layer": 4, "reason": "silent"}]));
    assert_eq!(r["toast"], json!("Normalized 2 clips to -16.0 LUFS (limited by the ceiling), 2 skipped"));
    let none = summary(Mode::Peak, -1.0, false, false, &[], &[], vec![]);
    assert_eq!(none["toast"], json!("Nothing to normalize"));
}

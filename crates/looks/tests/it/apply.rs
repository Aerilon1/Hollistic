//! `apply_to_group` / `payload_from_group` maths and the playback rule, without a session.

use effectcraft_keyframe::{Ease, Keyframe, Value as KV};
use effectcraft_looks::*;
use effectcraft_project::PropGroup;
use effectcraft_time::Tick;
use serde_json::json;

const BLUR: &str = "ec.blur.gaussian";
const GLOW: &str = "ec.stylize.radiantglow";

fn lp(path: &str, value: KV) -> LookParam {
    LookParam { path: path.into(), value, keys: vec![], expression: None, unit: None }
}

fn glow_look(params: Vec<LookParam>, reference: Option<f64>) -> Look {
    let mut payload = json!({"params": params});
    if let Some(h) = reference {
        payload["referenceHeight"] = json!(h);
    }
    Look {
        id: "test/glow".into(),
        kind: LookKind::EffectLook,
        name: "Glow".into(),
        tags: vec![],
        effect: Some(GLOW.into()),
        version: 1,
        payload,
        source: Source::User,
    }
}

fn fresh(effect: &str, size: [f64; 2]) -> (&'static effectcraft_effects::EffectSpec, PropGroup) {
    let spec = effectcraft_effects::find(effect).unwrap();
    let mut next = 1;
    (spec, effectcraft_effects::instantiate(spec, &mut effectcraft_project::build::Ids(&mut next), spec.name, size))
}

#[test]
fn pixel_keys_and_their_ease_speed_scale_too() {
    let mut a = Keyframe::new(Tick::ZERO, KV::Scalar(60.0));
    a.out_ease = vec![Ease { speed: 10.0, influence: 0.25 }];
    let b = Keyframe::new(Tick::from_seconds_f64(1.0), KV::Scalar(4.0));
    let radius = LookParam { unit: Some("px".into()), keys: vec![a, b], ..lp("radius", KV::Scalar(60.0)) };
    let l = Look { id: "test/pull".into(), name: "Pull".into(), ..glow_look(vec![radius], Some(1080.0)) };
    let (spec, mut g) = fresh(GLOW, [3840.0, 2160.0]);
    let r = apply_to_group(&mut g, spec, &l, [3840.0, 2160.0], Tick::ZERO);
    assert_eq!((r.set, r.skipped.len()), (1, 0));
    let pr = g.prop("radius").unwrap();
    assert_eq!(pr.value, KV::Scalar(120.0));
    assert_eq!(pr.keys.iter().map(|k| k.value.clone()).collect::<Vec<_>>(), [KV::Scalar(120.0), KV::Scalar(8.0)]);
    assert_eq!((pr.keys[0].out_ease[0].speed, pr.keys[0].out_ease[0].influence), (20.0, 0.25));
}

#[test]
fn a_pixel_param_scales_with_the_layer_height_and_a_look_without_one_applies_as_written() {
    let radius = LookParam { unit: Some("px".into()), ..lp("radius", KV::Scalar(120.0)) };
    let after = |l: &Look, w: f64, h: f64| {
        let (spec, mut g) = fresh(GLOW, [w, h]);
        apply_to_group(&mut g, spec, l, [w, h], Tick::ZERO);
        (g.prop("radius").unwrap().value.clone(), g.prop("amount").unwrap().value.clone())
    };
    let l = glow_look(vec![radius.clone(), lp("amount", KV::Scalar(60.0))], Some(1080.0));
    assert_eq!(after(&l, 3840.0, 2160.0), (KV::Scalar(240.0), KV::Scalar(60.0)), "a size doubles, an Amount stays");
    assert_eq!(after(&l, 1920.0, 1080.0).0, KV::Scalar(120.0), "the reference height itself: as written");
    assert_eq!(after(&l, 320.0, 180.0).0, KV::Scalar(20.0));
    // A px look without a height, a look from earlier versions, and a height without a unit.
    assert_eq!(after(&glow_look(vec![radius], None), 3840.0, 2160.0).0, KV::Scalar(120.0));
    assert_eq!(after(&glow_look(vec![lp("radius", KV::Scalar(120.0))], None), 3840.0, 2160.0).0, KV::Scalar(120.0));
    assert_eq!(after(&glow_look(vec![lp("radius", KV::Scalar(120.0))], Some(1080.0)), 3840.0, 2160.0).0, KV::Scalar(120.0));
}

#[test]
fn a_payload_marks_pixel_params_and_applies_back_to_the_same_values() {
    let (spec, mut g) = fresh(GLOW, [1920.0, 1080.0]);
    g.prop_mut("radius").unwrap().value = KV::Scalar(90.0);
    g.prop_mut("amount").unwrap().value = KV::Scalar(70.0);
    let payload = payload_from_group(&g, spec, Some([1920.0, 1080.0]));
    let l = Look { payload, ..glow_look(vec![], None) };
    assert_eq!(l.reference_height(), Some(1080.0));
    let marked: Vec<(String, bool)> = l.params().into_iter().map(|p| (p.path.clone(), p.is_px())).collect();
    assert!(marked.contains(&("radius".into(), true)) && marked.contains(&("amount".into(), false)), "{marked:?}");
    let (_, mut other) = fresh(GLOW, [1920.0, 1080.0]);
    let r = apply_to_group(&mut other, spec, &l, [1920.0, 1080.0], Tick::ZERO);
    assert!(r.skipped.is_empty(), "{:?}", r.skipped);
    assert_eq!(other.prop("radius").unwrap().value, KV::Scalar(90.0));
    // An effect with no pixel-sized param records no height.
    let (bs, bg) = fresh(BLUR, [1920.0, 1080.0]);
    assert_eq!(Look { payload: payload_from_group(&bg, bs, Some([1920.0, 1080.0])), ..glow_look(vec![], None) }.reference_height(), None);
}

/// A look needs playback only when its effect reads other times and
/// it sets one of the stateful modes. Nothing in the library does today.
#[test]
fn only_a_stateful_mode_of_a_time_reading_effect_needs_playback() {
    let jolt = effectcraft_effects::READS_OTHER_TIMES[0];
    let mk = |effect: &str, value: KV| Look {
        id: "t".into(),
        kind: LookKind::EffectLook,
        name: "T".into(),
        tags: vec![],
        effect: Some(effect.into()),
        version: 1,
        payload: json!({"params": [lp("mode", value)]}),
        source: Source::User,
    };
    let table: &[(&str, &str, &[i64])] = &[(jolt, "mode", &[2]), (BLUR, "mode", &[2])];
    assert!(needs_playback_in(&mk(jolt, KV::Enum(2)), table));
    assert!(!needs_playback_in(&mk(jolt, KV::Enum(1)), table), "another mode");
    assert!(!needs_playback_in(&mk(BLUR, KV::Enum(2)), table), "an effect that reads only its own frame");
    assert!(!needs_playback_in(&mk(jolt, KV::Enum(2)), &[]));
    assert!(STATEFUL_MODES.is_empty() || STATEFUL_MODES.iter().all(|(e, _, _)| effectcraft_effects::READS_OTHER_TIMES.contains(e)));
}

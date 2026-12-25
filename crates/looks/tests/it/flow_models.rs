//! Flow Retime's Neural Model popup lost ten RIFE versions. A look
//! stores popup indices without their labels, so a look made before (look version 1: user looks,
//! imports, `looks.export` files) is read through the 13-row list; a look made now keeps its
//! indices; an `.ecpreset`'s effect group is read by the labels it was saved with.

use effectcraft_effects::EffectSpec;
use effectcraft_effects::flow_retime::{self, NEURAL_MODELS};
use effectcraft_keyframe::{Keyframe, Value as KV};
use effectcraft_looks::*;
use effectcraft_project::{ParamUi, PropGroup};
use effectcraft_time::Tick;
use serde_json::json;

/// The popup's wire names in earlier versions, Auto first (`None`).
const OLD: [Option<&str>; 14] = [
    None,
    Some("rife4.22"),
    Some("rife4.22-lite"),
    Some("rife4.25"),
    Some("rife4.25-lite"),
    Some("rife4.25-heavy"),
    Some("rife4.21"),
    Some("rife4.20"),
    Some("rife4.18"),
    Some("rife4.17"),
    Some("rife4.16-lite"),
    Some("rife4.15-lite"),
    Some("rife4.6"),
    Some("gmfss-union"),
];

fn fresh() -> (&'static EffectSpec, PropGroup) {
    let spec = flow_retime::spec().unwrap();
    let mut next = 1;
    (spec, effectcraft_effects::instantiate(spec, &mut effectcraft_project::build::Ids(&mut next), spec.name, EXPORT_SIZE))
}

/// The model a current popup index means (`None`: Auto).
fn model_of(i: u32) -> Option<&'static str> {
    (i as usize).checked_sub(1).and_then(|k| NEURAL_MODELS.get(k)).map(|m| m.0)
}

/// What a kept model was saved as (a deleted one: Auto).
fn kept(old: Option<&'static str>) -> Option<&'static str> {
    old.filter(|m| NEURAL_MODELS.iter().any(|n| n.0 == *m))
}

fn look(version: u32, value: u32, keys: &[u32]) -> Look {
    let keys: Vec<Keyframe> = keys.iter().enumerate().map(|(i, k)| Keyframe::new(Tick::from_seconds_f64(i as f64), KV::Enum(*k)).hold()).collect();
    let p = LookParam { path: "neuralModel".into(), value: KV::Enum(value), keys, expression: None, unit: None };
    Look {
        id: "user/flow".into(),
        kind: LookKind::EffectLook,
        name: "Flow".into(),
        tags: vec![],
        effect: Some(flow_retime::ID.into()),
        version,
        payload: json!({"params": [p]}),
        source: Source::User,
    }
}

/// Neural Model's value and key values after `l` is applied to a new instance.
fn applied(l: &Look) -> (u32, Vec<u32>) {
    let (spec, mut g) = fresh();
    apply_to_group(&mut g, spec, l, EXPORT_SIZE, Tick::ZERO);
    let pr = g.prop("neuralModel").unwrap();
    (pr.value.as_enum(), pr.keys.iter().map(|k| k.value.as_enum()).collect())
}

#[test]
fn a_look_made_earlier_keeps_its_neural_model() {
    for (i, old) in OLD.iter().enumerate() {
        let (v, _) = applied(&look(1, i as u32, &[]));
        assert_eq!(model_of(v), kept(*old), "old index {i} ({old:?})");
    }
    // Keyed: RIFE 4.25, then GMFSS Fortuna and RIFE 4.22 (an index past the new list's end).
    let (v, keys) = applied(&look(1, 3, &[13, 1]));
    assert_eq!(model_of(v), Some("rife4.25"));
    assert_eq!(keys.into_iter().map(model_of).collect::<Vec<_>>(), [Some("gmfss-union"), Some("rife4.22")]);
}

#[test]
fn a_look_saved_now_keeps_its_indices() {
    for i in 0..=NEURAL_MODELS.len() as u32 {
        let (spec, mut g) = fresh();
        g.prop_mut("neuralModel").unwrap().value = KV::Enum(i);
        let l = Look { payload: payload_from_group(&g, spec, Some(EXPORT_SIZE)), ..look(effect_version(flow_retime::ID), 0, &[]) };
        assert_eq!(applied(&l).0, i, "{:?}", model_of(i));
        // Its JSON form (the user store, `looks.export`) says so.
        let back = Look::from_json(&l.to_json(), Source::User).unwrap();
        assert_eq!(applied(&back).0, i);
        // A look object written without a version (an agent's `effect.applyLook`) is one for now.
        let mut bare = l.to_json();
        bare.as_object_mut().unwrap().remove("version");
        assert_eq!(applied(&Look::from_json(&bare, Source::User).unwrap()).0, i, "no version");
    }
}

#[test]
fn an_old_preset_group_reads_by_its_saved_labels() {
    let (_, mut g) = fresh();
    let labels: Vec<String> = OLD
        .iter()
        .map(|m| match m {
            None => "Auto".to_string(),
            Some("gmfss-union") => "GMFSS Fortuna (animation)".to_string(),
            Some(m) => format!("RIFE {}", m.trim_start_matches("rife")),
        })
        .collect();
    {
        let pr = g.prop_mut("neuralModel").unwrap();
        pr.ui = ParamUi::Popup { options: labels };
        pr.value = KV::Enum(3);
        pr.keys = vec![Keyframe::new(Tick::ZERO, KV::Enum(13)).hold()];
    }
    let doc = json!({PRESET_TAG: 1, "name": "Old flow", "effects": [g], "properties": []});
    let l = look_from_preset(&doc, "file/old", "Old flow", Source::User).unwrap();
    let (v, keys) = applied(&l);
    assert_eq!((model_of(v), keys.into_iter().map(model_of).collect::<Vec<_>>()), (Some("rife4.25"), vec![Some("gmfss-union")]));
}

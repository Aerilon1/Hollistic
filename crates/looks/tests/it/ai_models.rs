//! AI Restore and AI Upscale lost the models without weights from their Model
//! popups (hidden entries). A look stores popup indices without their labels, so a look made
//! before (look version 1) is read through the old list: a kept model keeps its model, a retired
//! one opens on the effect's default (AI Restore: the first model; AI Upscale: Auto); a look made
//! now keeps its indices; an `.ecpreset`'s effect group is read by its saved labels.

use effectcraft_effects::EffectSpec;
use effectcraft_effects::{ai_filters, ai_upscale};
use effectcraft_keyframe::{Keyframe, Value as KV};
use effectcraft_looks::*;
use effectcraft_project::{ParamUi, PropGroup};
use effectcraft_time::Tick;
use serde_json::json;

/// AI Restore's popup in earlier versions (wire names, in its order).
const OLD_RESTORE: [&str; 11] =
    ["scunet", "dpir", "nafnet", "real-plksr", "anime1080fixer", "gater3", "deepdeband", "deh264_real", "deh264_span", "hurrdeblur", "dehalo"];
/// AI Upscale's popup in earlier versions (Auto first: `None`).
const OLD_UPSCALE: [Option<&str>; 6] = [None, Some("compact"), Some("span"), Some("cugan"), Some("rtmosr"), Some("animesr")];

fn fresh(fx: &str) -> (&'static EffectSpec, PropGroup) {
    let spec = effectcraft_effects::find(fx).unwrap();
    let mut next = 1;
    (spec, effectcraft_effects::instantiate(spec, &mut effectcraft_project::build::Ids(&mut next), spec.name, EXPORT_SIZE))
}

fn look(fx: &str, version: u32, value: u32, keys: &[u32]) -> Look {
    let keys: Vec<Keyframe> = keys.iter().enumerate().map(|(i, k)| Keyframe::new(Tick::from_seconds_f64(i as f64), KV::Enum(*k)).hold()).collect();
    let p = LookParam { path: "model".into(), value: KV::Enum(value), keys, expression: None, unit: None };
    Look {
        id: "user/ai".into(),
        kind: LookKind::EffectLook,
        name: "AI".into(),
        tags: vec![],
        effect: Some(fx.into()),
        version,
        payload: json!({"params": [p]}),
        source: Source::User,
    }
}

fn applied(fx: &str, l: &Look) -> (u32, Vec<u32>) {
    let (spec, mut g) = fresh(fx);
    apply_to_group(&mut g, spec, l, EXPORT_SIZE, Tick::ZERO);
    let pr = g.prop("model").unwrap();
    (pr.value.as_enum(), pr.keys.iter().map(|k| k.value.as_enum()).collect())
}

fn restore_model(i: u32) -> &'static str {
    ai_filters::MODELS[i as usize].0
}

fn upscale_model(i: u32) -> Option<&'static str> {
    (i as usize).checked_sub(1).map(|k| ai_upscale::MODELS[k].0)
}

#[test]
fn an_ai_look_made_earlier_keeps_its_model_or_opens_on_the_default() {
    assert_eq!(effect_version(ai_filters::RESTORE_ID), 2);
    assert_eq!(effect_version(ai_upscale::ID), 2);
    for (i, old) in OLD_RESTORE.iter().enumerate() {
        let (v, _) = applied(ai_filters::RESTORE_ID, &look(ai_filters::RESTORE_ID, 1, i as u32, &[]));
        let kept = ai_filters::MODELS.iter().any(|m| m.0 == *old);
        assert_eq!(restore_model(v), if kept { old } else { "scunet" }, "AI Restore old index {i} ({old})");
    }
    for (i, old) in OLD_UPSCALE.iter().enumerate() {
        let (v, _) = applied(ai_upscale::ID, &look(ai_upscale::ID, 1, i as u32, &[]));
        let want = old.filter(|m| ai_upscale::MODELS.iter().any(|n| n.0 == *m));
        assert_eq!(upscale_model(v), want, "AI Upscale old index {i} ({old:?})");
    }
    // HurrDeblur (old 9) is offered again, appended.
    let (v, _) = applied(ai_filters::RESTORE_ID, &look(ai_filters::RESTORE_ID, 1, 9, &[]));
    assert_eq!(restore_model(v), "hurrdeblur");
    // Keyed: Dehalo (old 10), then DeH264 SPAN (8) and NAFNet (2, retired).
    let (v, keys) = applied(ai_filters::RESTORE_ID, &look(ai_filters::RESTORE_ID, 1, 10, &[8, 2]));
    assert_eq!((restore_model(v), keys.into_iter().map(restore_model).collect::<Vec<_>>()), ("dehalo", vec!["deh264_span", "scunet"]));
}

#[test]
fn an_ai_look_saved_now_keeps_its_indices() {
    for (fx, n) in [(ai_filters::RESTORE_ID, ai_filters::MODELS.len()), (ai_upscale::ID, ai_upscale::MODELS.len() + 1)] {
        for i in 0..n as u32 {
            let (spec, mut g) = fresh(fx);
            g.prop_mut("model").unwrap().value = KV::Enum(i);
            let l = Look { payload: payload_from_group(&g, spec, Some(EXPORT_SIZE)), ..look(fx, effect_version(fx), 0, &[]) };
            assert_eq!(applied(fx, &l).0, i, "{fx} {i}");
        }
    }
}

#[test]
fn an_old_ai_preset_group_reads_by_its_saved_labels() {
    let (_, mut g) = fresh(ai_upscale::ID);
    {
        let pr = g.prop_mut("model").unwrap();
        pr.ui = ParamUi::Popup { options: ai_upscale::OLD_MODEL_OPTIONS.iter().map(|s| s.to_string()).collect() };
        pr.value = KV::Enum(1); // Compact
        pr.keys = vec![Keyframe::new(Tick::ZERO, KV::Enum(3)).hold()]; // CUGAN
    }
    let doc = json!({PRESET_TAG: 1, "name": "Old upscale", "effects": [g], "properties": []});
    let l = look_from_preset(&doc, "file/old", "Old upscale", Source::User).unwrap();
    let (v, keys) = applied(ai_upscale::ID, &l);
    assert_eq!((upscale_model(v), keys), (Some("compact"), vec![0]));
}

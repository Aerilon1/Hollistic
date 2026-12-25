//! Ten RIFE versions are deleted. Flow Retime's Neural Model popup stores an
//! index, so a project saved with the 13-row list opens on the same models (remapped by label when
//! it opens), and an instance saved on a deleted version opens on Auto.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use effectcraft_effects::flow_retime::{self, NEURAL_MODELS};
use effectcraft_effects::{instantiate, migrate};
use effectcraft_project::build::Ids;
use effectcraft_project::{Keyframe, ParamUi, Value};

/// The Neural Model popup's wire names as the builds in earlier versions saved them (Auto first).
const OLD_IDS: [&str; 13] = [
    "rife4.22",
    "rife4.22-lite",
    "rife4.25",
    "rife4.25-lite",
    "rife4.25-heavy",
    "rife4.21",
    "rife4.20",
    "rife4.18",
    "rife4.17",
    "rife4.16-lite",
    "rife4.15-lite",
    "rife4.6",
    "gmfss-union",
];

/// Their labels (what the popup stored), Auto first.
fn old_options() -> Vec<String> {
    let label = |id: &str| match id {
        "gmfss-union" => "GMFSS Fortuna (animation)".to_string(),
        m => format!("RIFE {}", m.strip_prefix("rife").unwrap()),
    };
    std::iter::once("Auto".to_string()).chain(OLD_IDS.iter().map(|m| label(m))).collect()
}

/// A Flow Retime instance as the earlier project saved it with Neural Model on old index `saved`
/// (keyed too), brought up to date as `file.open` does; the new index of its value and key.
fn reopened(saved: u32) -> (u32, u32) {
    let spec = flow_retime::spec().unwrap();
    let mut next = 1;
    let mut g = instantiate(spec, &mut Ids(&mut next), spec.name, [16.0, 9.0]);
    {
        let pr = g.get_mut("neuralModel").unwrap();
        pr.ui = ParamUi::Popup { options: old_options() };
        pr.value = Value::Enum(saved);
        pr.keys = vec![Keyframe::new(Default::default(), Value::Enum(saved)).hold()];
    }
    migrate::upgrade_instance(spec, &mut g, &mut Ids(&mut next), [16.0, 9.0]);
    let pr = g.get("neuralModel").unwrap();
    (pr.value.as_enum(), pr.keys[0].value.as_enum())
}

/// The model a new-list popup index means (`None`: Auto).
fn model_of(i: u32) -> Option<&'static str> {
    (i as usize).checked_sub(1).and_then(|k| NEURAL_MODELS.get(k)).map(|m| m.0)
}

#[test]
fn the_neural_popup_lists_auto_422_425_gmfss() {
    let spec = flow_retime::spec().unwrap();
    let ParamUi::Popup { options } = &spec.params.iter().find(|p| p.id == "neuralModel").unwrap().ui else { panic!("a popup") };
    assert_eq!(options, &["Auto", "RIFE 4.22", "RIFE 4.25", "GMFSS Fortuna (animation)"]);
    let ids: Vec<&str> = NEURAL_MODELS.iter().map(|m| m.0).collect();
    assert_eq!(ids, ["rife4.22", "rife4.25", "gmfss-union"]);
}

#[test]
fn old_neural_indices_remap_gmfss_keeps_its_model() {
    assert_eq!(model_of(reopened(0).0), None, "Auto stays Auto");
    for (old, id) in OLD_IDS.iter().enumerate() {
        let (v, k) = reopened(old as u32 + 1);
        assert_eq!(v, k, "{id}: the key follows the value");
        let want = matches!(*id, "rife4.22" | "rife4.25" | "gmfss-union").then_some(*id);
        assert_eq!(model_of(v), want, "saved on {id} (old index {})", old + 1);
    }
    // The three kept ones named in the plan, and a deleted version.
    assert_eq!(model_of(reopened(13).0), Some("gmfss-union"));
    assert_eq!(model_of(reopened(1).0), Some("rife4.22"));
    assert_eq!(model_of(reopened(3).0), Some("rife4.25"));
    assert_eq!(model_of(reopened(12).0), None, "rife4.6 opens on Auto");
}

/// A project saved by this build (the 4-row list) is left as it is.
#[test]
fn a_current_project_keeps_its_indices() {
    let spec = flow_retime::spec().unwrap();
    for i in 0..=NEURAL_MODELS.len() as u32 {
        let mut next = 1;
        let mut g = instantiate(spec, &mut Ids(&mut next), spec.name, [16.0, 9.0]);
        g.get_mut("neuralModel").unwrap().value = Value::Enum(i);
        migrate::upgrade_instance(spec, &mut g, &mut Ids(&mut next), [16.0, 9.0]);
        assert_eq!(g.get("neuralModel").unwrap().value, Value::Enum(i));
    }
}

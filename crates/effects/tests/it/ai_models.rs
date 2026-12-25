//! AI Restore and AI Upscale lost the models without weights from their Model
//! popups (hidden entries; the worker still knows them). The popups store an index, so a project
//! saved with the old lists opens on the same kept models (remapped by label when it opens), and
//! an instance saved on a retired model opens on the effect's default: AI Restore's first model,
//! AI Upscale's Auto. No popup lists a retired model.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use effectcraft_effects::{ai_filters, ai_upscale, find, instantiate, migrate};
use effectcraft_project::build::Ids;
use effectcraft_project::{ParamUi, Value};

// HurrDeblur is offered again (appended), so it is not retired.
const RETIRED_RESTORE: [&str; 6] = [
    "Deblock (DRUNet)",
    "Deblur (NAFNet)",
    "JPEG artefacts (RealPLKSR)",
    "Anime clean-up (Anime1080Fixer)",
    "Anime artefacts (GateR v3)",
    "Deband (deepDeband)",
];
const RETIRED_UPSCALE: [&str; 4] = ["SPAN", "CUGAN", "RTMoSR", "AnimeSR"];

/// An instance of `fx` saved with the popup `old`, its Model on index `saved` (keyed at `key`),
/// brought up to date as `file.open` does: its new value and key, and its popup's options.
fn reopened(fx: &str, old: &[&str], saved: u32, key: u32) -> (u32, u32, Vec<String>) {
    let spec = find(fx).unwrap();
    let mut next = 1;
    let mut g = instantiate(spec, &mut Ids(&mut next), spec.name, [16.0, 9.0]);
    {
        let pr = g.get_mut("model").unwrap();
        pr.ui = ParamUi::Popup { options: old.iter().map(|s| s.to_string()).collect() };
        pr.value = Value::Enum(saved);
        pr.keys = vec![effectcraft_project::Keyframe::new(Default::default(), Value::Enum(key)).hold()];
    }
    migrate::upgrade_instance(spec, &mut g, &mut Ids(&mut next), [16.0, 9.0]);
    let pr = g.get("model").unwrap();
    let ParamUi::Popup { options } = &pr.ui else { panic!("{fx}: Model is a popup") };
    (pr.value.as_enum(), pr.keys[0].value.as_enum(), options.clone())
}

#[test]
fn retired_restore_and_upscale_models_are_hidden() {
    for (fx, retired) in [(ai_filters::RESTORE_ID, &RETIRED_RESTORE[..]), (ai_upscale::ID, &RETIRED_UPSCALE[..])] {
        let spec = find(fx).unwrap();
        let p = spec.params.iter().find(|p| p.id == "model").unwrap();
        let ParamUi::Popup { options } = &p.ui else { panic!("{fx}: Model is a popup") };
        for r in retired {
            assert!(!options.iter().any(|o| o == r), "{fx} still lists {r}: {options:?}");
        }
    }
    let restore: Vec<&str> = ai_filters::MODELS.iter().map(|m| m.0).collect();
    assert_eq!(restore, ["scunet", "deh264_real", "deh264_span", "dehalo", "restormer_defocus", "hurrdeblur"]);
    let upscale: Vec<&str> = ai_upscale::MODELS.iter().map(|m| m.0).collect();
    assert_eq!(
        upscale,
        ["compact", "public_realplksr", "bhi_realplksr", "animesharp4", "anisd_realplksr", "vhs2hd", "liveaction_span", "anisd_span", "realviformer"]
    ); // appended
}

#[test]
fn an_old_save_on_a_retired_model_opens_on_the_default() {
    let old = ai_filters::OLD_MODEL_OPTIONS;
    for (i, label) in old.iter().enumerate() {
        let (v, k, options) = reopened(ai_filters::RESTORE_ID, &old, i as u32, i as u32);
        assert_eq!(v, k, "{label}: the key follows the value");
        let want = if RETIRED_RESTORE.contains(label) { "Denoise (SCUNet)" } else { label };
        assert_eq!(options[v as usize], want, "AI Restore saved on {label}");
    }
    let old = ai_upscale::OLD_MODEL_OPTIONS;
    for (i, label) in old.iter().enumerate() {
        let (v, k, options) = reopened(ai_upscale::ID, &old, i as u32, i as u32);
        assert_eq!(v, k, "{label}: the key follows the value");
        let want = if RETIRED_UPSCALE.contains(label) { "Auto" } else { label };
        assert_eq!(options[v as usize], want, "AI Upscale saved on {label}");
    }
    // The settings the render reads: an old NAFNet instance runs SCUNet, an old CUGAN one Auto.
    assert_eq!(ai_filters::old_model_index(2), 0);
    assert_eq!(ai_upscale::old_model_index(3), 0);
    assert_eq!(ai_filters::old_model_index(10), 3, "Dehalo moved from 10 to 3");
    assert_eq!(ai_filters::old_model_index(9), 5, "HurrDeblur moved from 9 to 5 (2480)");
    assert_eq!(ai_upscale::old_model_index(1), 1, "Compact stays");
}

/// A project saved with the 5-model popup opens on the
/// same model at every index: HurrDeblur is appended, so Dehalo / Restormer keep 3 / 4.
#[test]
fn an_older_save_keeps_its_models_after_hurrdeblur_is_appended() {
    let old = ["Denoise (SCUNet)", "H.264 artefacts (RealPLKSR)", "H.264 artefacts (SPAN)", "Dehalo", "Deblur, out of focus · Best (Restormer)"];
    for (i, label) in old.iter().enumerate() {
        let (v, k, options) = reopened(ai_filters::RESTORE_ID, &old, i as u32, i as u32);
        assert_eq!((v, k), (i as u32, i as u32), "{label} keeps its index");
        assert_eq!(options[v as usize], *label);
        assert_eq!(options.len(), ai_filters::MODELS.len());
    }
    assert_eq!((ai_filters::MODELS[3].0, ai_filters::MODELS[4].0), ("dehalo", "restormer_defocus"));
}

/// A project saved by this build is left as it is.
#[test]
fn a_current_ai_project_keeps_its_indices() {
    for (fx, n) in [(ai_filters::RESTORE_ID, ai_filters::MODELS.len()), (ai_upscale::ID, ai_upscale::MODELS.len() + 1)] {
        let spec = find(fx).unwrap();
        for i in 0..n as u32 {
            let mut next = 1;
            let mut g = instantiate(spec, &mut Ids(&mut next), spec.name, [16.0, 9.0]);
            g.get_mut("model").unwrap().value = Value::Enum(i);
            migrate::upgrade_instance(spec, &mut g, &mut Ids(&mut next), [16.0, 9.0]);
            assert_eq!(g.get("model").unwrap().value, Value::Enum(i), "{fx} {i}");
        }
    }
}

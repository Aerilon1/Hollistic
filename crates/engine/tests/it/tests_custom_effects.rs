//! Preview Resolution ▸ Adaptive and Cache Frames When Idle as defaults:
//! the new variant round-trips, old settings load unchanged but for the one-time switch, and a
//! choice made after it sticks.

use serde_json::{Value, json};

use effectcraft_engine::prefs::Prefs;
use effectcraft_engine::preview::{PreviewPreset, PreviewResolution, PreviewSettings, PreviewShortcut};

#[test]
fn adaptive_round_trips_and_is_appended() {
    assert_eq!(serde_json::to_value(PreviewResolution::Adaptive).unwrap(), json!("adaptive"));
    assert_eq!(serde_json::from_value::<PreviewResolution>(json!("adaptive")).unwrap(), PreviewResolution::Adaptive);
    for (id, r) in
        [("auto", PreviewResolution::Auto), ("full", PreviewResolution::Full), ("quarter", PreviewResolution::Quarter), ("custom", PreviewResolution::Custom)]
    {
        assert_eq!(serde_json::from_value::<PreviewResolution>(json!(id)).unwrap(), r);
    }
    assert_eq!(PreviewResolution::ALL.last(), Some(&PreviewResolution::Adaptive));
    assert_eq!(PreviewResolution::Adaptive.label(), "Adaptive");
    assert_eq!(PreviewResolution::Adaptive.factor(3), None, "it picks its own while playing");
}

#[test]
fn the_built_in_shortcuts_default_to_adaptive_but_shift_numpad0_keeps_half() {
    for s in [PreviewShortcut::Spacebar, PreviewShortcut::ShiftSpacebar, PreviewShortcut::Numpad0, PreviewShortcut::AltNumpad0] {
        assert_eq!(PreviewPreset::default_for(s).resolution, PreviewResolution::Adaptive, "{s:?}");
    }
    assert_eq!(PreviewPreset::default_for(PreviewShortcut::ShiftNumpad0).resolution, PreviewResolution::Half);
    assert_eq!(PreviewPreset::default().resolution, PreviewResolution::Adaptive, "new presets");
    assert!(Prefs::default().previews.cache_frames_when_idle);
    assert!(Prefs::default().previews.defaults_1920, "a new install has nothing to switch");
}

/// Settings saved by an earlier version: Cache Frames When Idle off, every shortcut written
/// whole, some left at Auto and some chosen.
fn old_settings() -> Value {
    let mut v = serde_json::to_value(Prefs::default()).unwrap();
    let p = v["previews"].as_object_mut().unwrap();
    p.remove("defaults1920");
    p.insert("cacheFramesWhenIdle".into(), json!(false));
    for k in ["spacebar", "shiftSpacebar", "numpad0", "altNumpad0"] {
        v["preview"][k]["resolution"] = json!("auto");
    }
    v["preview"]["numpad0"]["resolution"] = json!("third");
    v["preview"]["shiftNumpad0"]["resolution"] = json!("auto");
    v
}

#[test]
fn settings_saved_before_are_switched_once() {
    let p = Prefs::from_json(&old_settings().to_string());
    assert!(p.previews.cache_frames_when_idle, "switched on once (D21)");
    assert!(p.previews.defaults_1920);
    assert_eq!(p.preview.spacebar.resolution, PreviewResolution::Adaptive, "left at the old default");
    assert_eq!(p.preview.shift_spacebar.resolution, PreviewResolution::Adaptive);
    assert_eq!(p.preview.alt_numpad0.resolution, PreviewResolution::Adaptive);
    assert_eq!(p.preview.numpad0.resolution, PreviewResolution::Third, "a chosen Resolution stays");
    assert_eq!(p.preview.shift_numpad0.resolution, PreviewResolution::Auto, "Auto chosen over its factory Half stays");
    // Everything else as saved.
    let mut expect = Prefs::default();
    expect.preview.numpad0.resolution = PreviewResolution::Third;
    expect.preview.shift_numpad0.resolution = PreviewResolution::Auto;
    assert_eq!(p, expect);
}

#[test]
fn turned_off_after_the_switch_it_stays_off() {
    let mut p = Prefs::from_json(&old_settings().to_string());
    p.previews.cache_frames_when_idle = false;
    p.preview.spacebar.resolution = PreviewResolution::Auto;
    let again = Prefs::from_json(&p.to_json());
    assert!(!again.previews.cache_frames_when_idle, "the user's off sticks");
    assert_eq!(again.preview.spacebar.resolution, PreviewResolution::Auto, "and Auto chosen after the switch");
    assert_eq!(Prefs::from_json(&again.to_json()), again);
    // And on stays on.
    let on = Prefs::from_json(&Prefs::default().to_json());
    assert!(on.previews.cache_frames_when_idle);
}

#[test]
fn an_empty_or_unreadable_document_is_a_new_install() {
    for doc in ["", "{}", "not json"] {
        let p = Prefs::from_json(doc);
        assert_eq!(p, Prefs::default(), "{doc:?}");
    }
}

#[test]
fn settings_without_a_previews_page_are_switched_too() {
    let p = Prefs::from_json(r#"{"version": 2, "preview": {"spacebar": {"resolution": "auto"}}}"#);
    assert!(p.previews.cache_frames_when_idle);
    assert_eq!(p.preview.spacebar.resolution, PreviewResolution::Adaptive);
    assert_eq!(PreviewSettings::default().spacebar.resolution, PreviewResolution::Adaptive);
}

#[test]
fn the_preview_command_takes_adaptive() {
    let mut s = effectcraft_engine::Session::default();
    s.execute("playback.settings.set", json!({"shortcut": "numpad0", "resolution": "adaptive"})).unwrap();
    assert_eq!(s.prefs.preview.numpad0.resolution, PreviewResolution::Adaptive);
    s.execute("playback.settings.set", json!({"shortcut": "numpad0", "resolution": "full"})).unwrap();
    assert_eq!(s.prefs.preview.numpad0.resolution, PreviewResolution::Full);
}

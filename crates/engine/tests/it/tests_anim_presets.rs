//! The built-in animation preset library is parsed once, not on every listing
//! (the Effects & Presets panel lists it every frame).

use effectcraft_engine::commands::builtin_preset_list;
use effectcraft_engine::test_support::builtin_preset_library;

#[test]
fn the_preset_library_is_parsed_once() {
    let first = builtin_preset_library();
    assert!(!first.is_empty());
    for _ in 0..3 {
        let _ = builtin_preset_list();
        assert!(std::ptr::eq(first, builtin_preset_library()), "a listing parsed the JSON again");
    }
    assert_eq!(builtin_preset_list().len(), first.len());
}

/// Every built-in preset has a description for its hover text. (the
/// Opacity Blink preset went with the other Behaviors but Shake.)
#[test]
fn every_builtin_preset_has_a_description() {
    for (id, name, _) in builtin_preset_list() {
        assert!(effectcraft_engine::builtin_preset_description(&id).is_some_and(|d| !d.is_empty()), "{name} has no description");
    }
}

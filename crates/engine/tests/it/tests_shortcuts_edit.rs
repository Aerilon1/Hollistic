//! The Edit Timeline and Footage shortcut scopes (`shortcuts_edit.rs`): their rows are
//! bindables with their own keys that overlap only their own scope.

use effectcraft_engine::Session;
use effectcraft_engine::shortcuts::APP_SCOPE;
use effectcraft_engine::shortcuts_edit::{EDIT_SCOPE, FOOTAGE_SCOPE, ROWS, row_of};
use serde_json::{Value, json};

#[test]
fn every_row_is_a_bindable_of_its_scope_with_its_defaults() {
    let s = Session::default();
    let t = s.shortcuts();
    let mut keys = std::collections::HashSet::new();
    for r in ROWS {
        assert!(keys.insert(r.key()), "{} is listed twice", r.key());
        let b = t.find(&r.key()).unwrap_or_else(|| panic!("{} is not bindable", r.key()));
        assert_eq!((b.scope.as_str(), b.command.as_str()), (r.scope, r.command));
        assert_eq!(b.path, vec![r.scope.to_string()]);
        // The Rolling Edit tool has no default key (N is Set Work Area End); it is bindable.
        // Hollistic: rows declared without keys are bound only by the Premiere Pro and Filmora
        // layouts (`shortcuts::layouts`).
        if r.defaults.is_empty() || (r.command == "timeline.editTool" && r.params.contains("roll")) {
            assert!(b.defaults.is_empty(), "{} is unbound by default", r.key());
            assert!(row_of(&b.key).is_some());
            continue;
        }
        assert!(!b.defaults.is_empty(), "{} has no default key", r.key());
        assert_eq!(t.keys.get(&b.key), Some(&b.defaults), "{}", r.key());
        assert!(row_of(&b.key).is_some());
    }
    assert!(ROWS.iter().any(|r| r.scope == EDIT_SCOPE) && ROWS.iter().any(|r| r.scope == FOOTAGE_SCOPE));
}

/// The scopes overlap only themselves: the same key in the Edit view and in the application is not a conflict,
/// in the same scope it is.
#[test]
fn edit_scope_never_conflicts_with_application() {
    let s = Session::default();
    let t = s.shortcuts();
    assert!(t.all_conflicts().is_empty(), "{:?}", t.all_conflicts());
    // Ctrl+C is Edit ▸ Copy (application) and Copy Clips (Edit Timeline).
    assert!(t.bindables.iter().any(|b| b.scope == APP_SCOPE && t.keys.get(&b.key).is_some_and(|k| k.iter().any(|k| k == "Cmd+C"))));
    let copy = t.find(&ROWS.iter().find(|r| r.command == "clip.copy").unwrap().key()).unwrap();
    assert!(t.conflicts(copy, "Cmd+C").is_empty(), "{:?}", t.conflicts(copy, "Cmd+C"));
    // Within the scope a taken key conflicts.
    let cut = t.find(&ROWS.iter().find(|r| r.command == "clip.cut").unwrap().key()).unwrap();
    let c = t.conflicts(cut, "Cmd+C");
    assert_eq!(c.len(), 1, "{c:?}");
    assert_eq!(c[0].scope, EDIT_SCOPE);
    // And an application command taking an Edit Timeline key is no conflict either.
    let save = t.find("file.save").unwrap();
    assert!(t.conflicts(save, "S").is_empty());
    assert!(t.conflicts(save, "Cmd+C").iter().all(|c| c.scope == APP_SCOPE));
}

/// Rebinding a row changes only that row; the global command keeps its key.
#[test]
fn rebinding_a_scope_row_leaves_the_global_command_alone() {
    let mut s = Session::default();
    let copy_key = ROWS.iter().find(|r| r.command == "clip.copy").unwrap().key();
    let r = s.execute("shortcuts.set", json!({"command": copy_key, "keys": ["Alt+Q"]})).unwrap();
    assert_eq!(r["keys"], json!(["Alt+Q"]));
    let t = s.shortcuts();
    assert_eq!(t.shortcut_of("edit.copy", &Value::Null), Some("Cmd+C"));
    assert_eq!(effectcraft_engine::shortcuts_edit::shortcut_in(t, EDIT_SCOPE, "clip.copy", &Value::Null), Some("Alt+Q"));
    // The Footage scope keeps its own copy of J / K / L.
    assert_eq!(effectcraft_engine::shortcuts_edit::shortcut_in(t, FOOTAGE_SCOPE, "footage.setIn", &Value::Null), Some("I"));
    assert_eq!(effectcraft_engine::shortcuts_edit::bindings_in(t, FOOTAGE_SCOPE).iter().filter(|(_, b)| b.command == "footage.setIn").count(), 1);
}

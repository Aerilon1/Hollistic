//! Binding, conflicts, reset, persistence and import/export of keyboard shortcuts.

use std::path::PathBuf;
use std::sync::Arc;

use serde_json::{Value, json};

use super::*;
use crate::Session;
use crate::config::DirConfig;

fn keys(s: &Session, key: &str) -> Vec<String> {
    s.shortcuts().keys.get(key).cloned().unwrap_or_default()
}

fn tmp(name: &str) -> PathBuf {
    use std::sync::atomic::{AtomicU32, Ordering};
    static N: AtomicU32 = AtomicU32::new(0);
    let root = std::env::temp_dir().join(format!("ec-shortcuts-{}-{}-{name}", std::process::id(), N.fetch_add(1, Ordering::Relaxed)));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    root
}

fn session_at(dir: &std::path::Path) -> Session {
    let mut s = Session { config: Some(Arc::new(DirConfig::new(dir.join("settings")))), ..Default::default() };
    s.load_settings();
    s
}

/// Apply an [`ShortcutTable::assign_plan`] the way the editor does: one `shortcuts.set` each.
fn apply(s: &mut Session, plan: Vec<(Bindable, Vec<String>)>) {
    for (b, k) in plan {
        s.execute("shortcuts.set", json!({"command": b.key, "keys": k})).unwrap();
    }
}

#[test]
fn bind_several_keys_then_clear_and_reset() {
    let mut s = Session::default();
    assert_eq!(keys(&s, "file.save"), vec!["Cmd+S"]);
    s.execute("shortcuts.set", json!({"command": "file.save", "keys": ["Cmd+S", "Alt+F9"]})).unwrap();
    assert_eq!(keys(&s, "file.save"), vec!["Cmd+S", "Alt+F9"], "a second key");
    assert_ne!(s.keymaps.active, DEFAULT_PRESET, "editing the default makes a custom preset");
    // Remove one of the two.
    s.execute("shortcuts.set", json!({"command": "file.save", "keys": ["Alt+F9"]})).unwrap();
    assert_eq!(keys(&s, "file.save"), vec!["Alt+F9"]);
    // Clear.
    s.execute("shortcuts.set", json!({"command": "file.save", "keys": null})).unwrap();
    assert!(keys(&s, "file.save").is_empty());
    // An action with no default key can be bound too.
    let none = s.shortcuts().bindables.iter().find(|b| b.defaults.is_empty() && b.params.is_null()).cloned().expect("an unbound action");
    s.execute("shortcuts.set", json!({"command": none.key, "keys": "Cmd+Alt+Shift+F12"})).unwrap();
    assert_eq!(keys(&s, &none.key), vec!["Cmd+Alt+Shift+F12"]);
    // Reset one action, then all.
    s.execute("shortcuts.reset", json!({"command": "file.save"})).unwrap();
    assert_eq!(keys(&s, "file.save"), vec!["Cmd+S"]);
    s.execute("shortcuts.reset", json!({})).unwrap();
    assert!(keys(&s, &none.key).is_empty());
}

#[test]
fn a_clash_can_be_swapped_or_replaced() {
    let mut s = Session::default();
    let save = s.shortcuts().find("file.save").cloned().unwrap();
    let undo = s.shortcuts().find("edit.undo").cloned().unwrap();
    assert!(keys(&s, "edit.undo").contains(&"Cmd+Z".to_string()));
    // Cmd+Z is Undo's: the clash is reported.
    let clash = s.shortcuts().clashes(&save, "Cmd+Z");
    assert_eq!(clash.iter().map(|c| c.key.as_str()).collect::<Vec<_>>(), vec!["edit.undo"]);
    // Swap: Save takes Cmd+Z in place of Cmd+S, Undo gets Cmd+S.
    let plan = s.shortcuts().assign_plan(&save, Some("Cmd+S"), "Cmd+Z", Some(OnConflict::Swap)).unwrap();
    apply(&mut s, plan);
    assert_eq!(keys(&s, "file.save"), vec!["Cmd+Z"]);
    assert!(keys(&s, "edit.undo").contains(&"Cmd+S".to_string()) && !keys(&s, "edit.undo").contains(&"Cmd+Z".to_string()));
    assert!(s.shortcuts().clashes(&save, "Cmd+Z").is_empty());
    // Replace: Undo takes Cmd+Z back (added), Save loses it.
    let plan = s.shortcuts().assign_plan(&undo, None, "Cmd+Z", Some(OnConflict::Replace)).unwrap();
    apply(&mut s, plan);
    assert!(keys(&s, "edit.undo").contains(&"Cmd+Z".to_string()));
    assert!(keys(&s, "file.save").is_empty(), "{:?}", keys(&s, "file.save"));
    // Swap with nothing to give is a replace.
    s.execute("shortcuts.reset", json!({})).unwrap();
    let plan = s.shortcuts().assign_plan(&save, None, "Cmd+Z", Some(OnConflict::Swap)).unwrap();
    apply(&mut s, plan);
    assert_eq!(keys(&s, "file.save"), vec!["Cmd+S", "Cmd+Z"]);
    assert!(!keys(&s, "edit.undo").contains(&"Cmd+Z".to_string()));
    // Bad key text is an error, not a panic.
    assert!(s.shortcuts().assign_plan(&save, None, "", None).is_err());
}

#[test]
fn shortcuts_survive_a_restart() {
    let dir = tmp("persist");
    {
        let mut s = session_at(&dir);
        s.execute("shortcuts.set", json!({"command": "file.save", "keys": ["Cmd+S", "F9"]})).unwrap();
        s.execute("shortcuts.set", json!({"command": "edit.undo", "keys": null})).unwrap();
    }
    let s = session_at(&dir);
    assert_eq!(keys(&s, "file.save"), vec!["Cmd+S", "F9"]);
    assert!(keys(&s, "edit.undo").is_empty());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn export_then_import_gives_the_same_keys() {
    let dir = tmp("roundtrip");
    let mut a = Session::default();
    a.execute("shortcuts.set", json!({"command": "file.save", "keys": ["Alt+F9", "F10"]})).unwrap();
    a.execute("shortcuts.set", json!({"command": "clip.split", "keys": null})).unwrap();
    let path = dir.join("mine.json");
    a.execute("shortcuts.export", json!({"path": path.to_string_lossy()})).unwrap();
    let mut b = Session::default();
    let r = b.execute("shortcuts.import", json!({"path": path.to_string_lossy()})).unwrap();
    assert_eq!(r["skipped"], json!(0), "{r}");
    assert_eq!(keys(&b, "file.save"), vec!["Alt+F9", "F10"]);
    assert!(keys(&b, "clip.split").is_empty());
    assert_eq!(a.keymaps.active_preset().map(|p| &p.overrides), b.keymaps.active_preset().map(|p| &p.overrides));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn hostile_import_files_are_refused_or_cleaned() {
    let dir = tmp("hostile");
    let mut s = Session::default();
    let write = |name: &str, bytes: &[u8]| {
        let p = dir.join(name);
        std::fs::write(&p, bytes).unwrap();
        p.to_string_lossy().to_string()
    };
    // Not JSON, not an object, the wrong shape: errors.
    for (name, bytes) in
        [("garbage.json", &b"\x00\xff not json {{{"[..]), ("list.json", b"[1, 2, 3]"), ("num.json", b"42"), ("shape.json", br#"{"overrides": [1, 2]}"#)]
    {
        let p = write(name, bytes);
        assert!(s.execute("shortcuts.import", json!({"path": p})).is_err(), "{name}");
    }
    // Too large: refused before parsing.
    let p = write("huge.json", &vec![b' '; MAX_IMPORT_BYTES + 10]);
    assert!(s.execute("shortcuts.import", json!({"path": p})).is_err());
    // Unknown ids, bad keys, absurd sizes and a hostile name: cleaned.
    let mut overrides = serde_json::Map::new();
    overrides.insert("file.save".into(), json!(["F9", "Shift+", 7, "F9", "", "x".repeat(10_000)]));
    overrides.insert("no.such.command".into(), json!(["F10"]));
    overrides.insert("edit.undo".into(), json!("F11"));
    overrides.insert("clip.split".into(), Value::Array((0..1000).map(|i| json!(format!("Cmd+F{}", i % 30))).collect()));
    for i in 0..20_000 {
        overrides.insert(format!("junk.{i}"), json!(["F1"]));
    }
    let doc = json!({"name": "Evil\u{0007}\nName".repeat(50), "overrides": overrides});
    let p = write("evil.json", serde_json::to_string(&doc).unwrap().as_bytes());
    let r = s.execute("shortcuts.import", json!({"path": p})).unwrap();
    assert!(r["skipped"].as_u64().unwrap() >= 20_001, "{r}");
    let name = r["preset"].as_str().unwrap();
    assert!(!name.chars().any(char::is_control) && name.chars().count() <= 64, "{name:?}");
    assert_eq!(keys(&s, "file.save"), vec!["F9"]);
    assert_eq!(keys(&s, "edit.undo"), vec!["F11"]);
    assert!(keys(&s, "clip.split").len() <= MAX_KEYS_PER_ACTION);
    let p = s.keymaps.active_preset().unwrap();
    assert!(!p.overrides.contains_key("no.such.command"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_corrupt_saved_file_loads_cleaned() {
    let mut presets = vec![];
    for i in 0..500 {
        presets.push(json!({"name": format!("P{}", i % 300), "overrides": {"file.save": ["F9", "F9", "F9"]}}));
    }
    presets.push(json!({"name": "", "overrides": {}}));
    presets.push(json!({"name": DEFAULT_PRESET, "overrides": {}}));
    let text = json!({"active": "P3", "presets": presets}).to_string();
    let k = Keymaps::from_json(&text);
    assert!(k.presets.len() <= MAX_PRESETS);
    assert!(k.presets.iter().all(|p| !p.name.is_empty() && p.name != DEFAULT_PRESET));
    assert_eq!(k.active, "P3");
    assert_eq!(k.presets[3].overrides.get("file.save"), Some(&vec!["F9".to_string()]));
    for text in ["", "null", "[]", "{\"presets\": 5}", "\u{0}"] {
        let k = Keymaps::from_json(text);
        assert_eq!(k.active, DEFAULT_PRESET, "{text:?}");
    }
}

/// Hollistic: every line of the built-in layouts names a real action and a valid key, and a
/// layout adds no conflict the default doesn't have (it takes each key from the action that had it
/// in the same place).
#[test]
fn built_in_layouts_name_real_actions_and_add_no_conflicts() {
    let conflicts = |k: &Keymaps| -> std::collections::BTreeSet<(String, String, String)> {
        ShortcutTable::build(k, &[]).all_conflicts().into_iter().map(|(a, c)| (a, c.key, c.keys)).collect()
    };
    let base = conflicts(&Keymaps::default());
    let table = ShortcutTable::build(&Keymaps::default(), &[]);
    assert_eq!(layouts::all().len(), 2);
    for l in layouts::all() {
        assert!(is_builtin(&l.name));
        assert!(!l.overrides.is_empty());
        for (key, keys) in &l.overrides {
            // `timeline.*` frontend commands are bindable through their Edit Timeline rows.
            assert!(table.find(key).is_some(), "{}: `{key}` is not a bindable action", l.name);
            for k in keys {
                assert_eq!(normalize(k).as_deref(), Some(k.as_str()), "{}: `{k}` is written in canonical form", l.name);
            }
        }
        let mut k = Keymaps::default();
        k.select(&l.name).unwrap();
        let extra: Vec<_> = conflicts(&k).difference(&base).cloned().collect();
        assert!(extra.is_empty(), "{} adds conflicts: {extra:?}", l.name);
    }
}

/// Hollistic: choosing a layout changes the keys, survives a restart, can't be edited in place
/// (a change makes a copy, whose Reset goes back to the layout), and can't be renamed or deleted.
#[test]
fn a_built_in_layout_persists_and_stays_read_only() {
    let dir = tmp("layouts");
    let split = "Edit Timeline: clip.split";
    {
        let mut s = session_at(&dir);
        assert_eq!(keys(&s, split), vec!["S", "Cmd+Shift+D"]);
        let r = s.execute("shortcuts.preset", json!({"op": "select", "name": layouts::PREMIERE})).unwrap();
        assert!(r["presets"].as_array().unwrap().iter().any(|n| n == layouts::FILMORA), "{r}");
        assert_eq!(keys(&s, split), vec!["Cmd+K"]);
        assert_eq!(keys(&s, "Edit Timeline: view.snapping"), vec!["S"]);
        assert_eq!(keys(&s, "file.save"), vec!["Cmd+S"], "what the layout doesn't name keeps its key");
        assert!(s.execute("shortcuts.preset", json!({"op": "delete", "name": layouts::PREMIERE})).is_err());
        assert!(s.execute("shortcuts.preset", json!({"op": "rename", "name": layouts::PREMIERE, "newName": "Mine"})).is_err());
    }
    // A restart keeps the choice.
    let mut s = session_at(&dir);
    assert_eq!(s.keymaps.active, layouts::PREMIERE);
    assert_eq!(keys(&s, split), vec!["Cmd+K"]);
    // Changing a key makes a copy of the layout.
    s.execute("shortcuts.set", json!({"command": "file.save", "keys": ["F9"]})).unwrap();
    assert_eq!(s.keymaps.active, "Custom");
    assert_eq!(keys(&s, split), vec!["Cmd+K"], "the copy has the layout's keys");
    assert_eq!(keys(&s, "file.save"), vec!["F9"]);
    assert_eq!(layouts::find(layouts::PREMIERE).unwrap().overrides.get("file.save"), None, "the layout itself is unchanged");
    // Reset All goes back to the layout.
    s.execute("shortcuts.reset", json!({})).unwrap();
    assert_eq!(s.keymaps.active, layouts::PREMIERE);
    assert_eq!(keys(&s, "file.save"), vec!["Cmd+S"]);
    // Filmora: Ctrl+B splits, Ctrl+Y redoes and no longer makes a Color Clip.
    s.execute("shortcuts.preset", json!({"op": "select", "name": layouts::FILMORA})).unwrap();
    assert_eq!(keys(&s, split), vec!["Cmd+B"]);
    assert!(keys(&s, "edit.redo").contains(&"Cmd+Y".to_string()));
    assert!(keys(&s, "layer.newSolid").is_empty());
    // A duplicate of a layout and an export of one carry its keys; custom presets keep working.
    s.execute("shortcuts.preset", json!({"op": "duplicate", "from": layouts::FILMORA, "name": "Mine"})).unwrap();
    assert_eq!(keys(&s, split), vec!["Cmd+B"]);
    let doc = s.keymaps.export(Some(layouts::FILMORA)).unwrap();
    assert_eq!(doc["overrides"][split], json!(["Cmd+B"]));
    // A saved file can't take a built-in name for a custom preset.
    let k = Keymaps::from_json(&json!({"active": layouts::FILMORA, "presets": [{"name": layouts::FILMORA, "overrides": {}}]}).to_string());
    assert!(k.presets.is_empty());
    assert_eq!(k.active, layouts::FILMORA);
    let _ = std::fs::remove_dir_all(&dir);
}
